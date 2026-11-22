use crate::aarch64::{AReg, Arm64Assembler, Arm64RegAlloc, ArmBranchTarget, ArmCond, ArmVarLoc};
use crate::micro_ir::{MicroCallPayload, MicroFunction, MicroOpKind, MicroReverseRegAlloc, VReg};
use rustc_hash::{FxHashMap, FxHashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum RegAllocMode {
    Baseline,
    Arch3DeathCounters,
    Arch2MicroIR,
    #[default]
    Adaptive,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArmDest {
    Reg(AReg),
    Stack(i32),
    Return,
    Branch {
        on_true: ArmBranchTarget,
        on_false: ArmBranchTarget,
    },
    Ignore,
}
use crate::ast::*;

pub const RET_REGS_ARM: [AReg; 8] = [
    AReg::X0,
    AReg::X1,
    AReg::X2,
    AReg::X3,
    AReg::X4,
    AReg::X5,
    AReg::X6,
    AReg::X7,
];
use crate::compiler::{CompiledModule, StringArena};
use crate::lexer::Lexer;
use crate::parser::Parser;
use crate::sema::{SemType, Sema, TableAccessMask};
use crate::token::{SourceMap, Tokens};
use crate::x86_64::Assembler;

struct LoopContext {
    break_patches: Vec<usize>,
    continue_target: Option<usize>,
    continue_patches: Vec<usize>,
    scope_cleanup_depth: usize,
}

#[derive(Clone, Debug)]
pub struct ArmScopeExitCleanup {
    pub exit_fid: u32,
    pub receiver_expr: ExprId,
    pub token_stack_offset: Option<i32>,
}

#[derive(Clone, Debug)]
pub enum ArmScopeCleanup {
    ScopeWith(ArmScopeExitCleanup),
    DropVar {
        var_name: (u32, u32),
        drop_fid: u32,
        flag_offset: i32,
    },
    Defer(ExprId),
}

#[derive(Clone, Copy)]
enum ArmJump {
    Cond(usize, ArmCond),
    Uncond(usize),
}

#[inline(always)]
fn fast_var_hash(s: &str) -> u32 {
    let bytes = s.as_bytes();
    let len = bytes.len();
    if len <= 4 {
        let mut val = 0u32;
        for &b in bytes {
            val = (val << 8) | (b as u32);
        }
        val ^ ((len as u32) << 28)
    } else if len <= 8 {
        let n = unsafe { (bytes.as_ptr() as *const u64).read_unaligned() };
        let mask = if len == 8 {
            !0u64
        } else {
            (1u64 << (len * 8)) - 1
        };
        let word = n & mask;
        let h = word.wrapping_mul(0x517cc1b727220a95);
        ((h ^ (h >> 32)) as u32) ^ ((len as u32) << 28)
    } else {
        crate::sema::hash_name(bytes)
    }
}

#[derive(Clone, Debug)]
pub struct FlatVarMap<K: PartialEq, V> {
    entries: Vec<(u32, K, V)>,
}

impl<K: PartialEq, V> FlatVarMap<K, V> {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            entries: Vec::with_capacity(32),
        }
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.entries.clear();
    }
}

impl<K: PartialEq + std::borrow::Borrow<str>, V> FlatVarMap<K, V> {
    #[inline(always)]
    pub fn insert(&mut self, key: K, val: V) {
        let h = fast_var_hash(std::borrow::Borrow::<str>::borrow(&key));
        for (kh, k, v) in self.entries.iter_mut().rev() {
            if *kh == h && *k == key {
                *v = val;
                return;
            }
        }
        self.entries.push((h, key, val));
    }

    #[inline(always)]
    pub fn get(&self, key: &str) -> Option<&V> {
        let h = fast_var_hash(key);
        for (kh, k, v) in self.entries.iter().rev() {
            if *kh == h && std::borrow::Borrow::<str>::borrow(k) == key {
                return Some(v);
            }
        }
        None
    }

    #[inline(always)]
    pub fn contains_key(&self, key: &str) -> bool {
        self.get(key).is_some()
    }
}

impl<K: PartialEq, V> Default for FlatVarMap<K, V> {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug)]
pub struct ArmActiveFieldUnroll {
    pub var_name: String,
    pub field_name: String,
    pub field_offset: u32,
    pub field_size: u32,
    pub field_ty: SemType,
    pub base_loc: Option<ArmVarLoc>,
}

#[derive(Clone, Copy, Debug)]
pub struct ArmFunctionFramePlan {
    pub is_leaf: bool,
    pub num_pairs: u8,
    pub omit_frame_pointer: bool,
    pub sub_sp_patch_offset: Option<usize>,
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
    pub errors: Vec<String>,
    pub validator: crate::sema::FunctionValidator,
    pub tokens: Option<&'a [crate::token::Token]>,
    pub owned_tokens: Option<Tokens>,
    pub source_map: Option<&'a SourceMap>,
    pub file_name: Option<String>,
    pub reachability: bool,
    pub parallel: Option<bool>,
    pub direct_jit: bool,
    pub reflection_enabled: bool,
    pub profiling_enabled: bool,
    pub auto_profile_functions: bool,
    pub record_asm: bool,
    pub regalloc_mode: RegAllocMode,
    current_func_span_id: Option<u32>,
    current_frame_plan: Option<ArmFunctionFramePlan>,
    pub active_field_unrolls: Vec<ArmActiveFieldUnroll>,
    var_map: FlatVarMap<&'a str, ArmVarLoc>,
    var_types: FlatVarMap<&'a str, SemType>,
    var_states: FlatVarMap<&'a str, (crate::sema::VarState, u32)>,
    reg_alloc: Arm64RegAlloc,
    var_use_counts: FxHashMap<&'a str, u32>,
    loop_carried_vars: FxHashSet<&'a str>,
    reassigned_vars: FxHashSet<&'a str>,
    scratch_stack: [AReg; 4],
    scratch_top: usize,
    loop_stack: Vec<LoopContext>,
    scope_cleanups: Vec<ArmScopeCleanup>,
    drop_flags: FlatVarMap<&'a str, i32>,
    scope_tasks: Vec<i32>,
    #[allow(dead_code)]
    scratch_tokens: Tokens,
    lazy_parser: Parser<'a>,
    pub current_func_id: Option<u32>,
    sret_slot: Option<i32>,
    current_sret_buffer: Option<i32>,
    pub string_arena: StringArena,
    pub string_map: FxHashMap<&'static str, *const u8>,
    pub rt_print_i64_calls: Vec<usize>,
    pub rt_print_newline_calls: Vec<usize>,
}

enum ArmSetCallRoot {
    Direct(List<ExprId>),
    Method(ExprId, List<ExprId>),
}

#[inline(always)]
fn add_unique_name<'a>(names: &mut [&'a str; 16], count: &mut usize, name: &'a str) {
    for &existing in &names[..*count] {
        if existing == name {
            return;
        }
    }
    if *count < 16 {
        names[*count] = name;
        *count += 1;
    }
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
            host_symbols: FxHashMap::default(),
            errors: Vec::new(),
            validator: crate::sema::FunctionValidator::new(),
            tokens: None,
            owned_tokens: None,
            source_map: None,
            file_name: None,
            reachability: false,
            parallel: None,
            direct_jit: false,
            reflection_enabled: false,
            profiling_enabled: false,
            auto_profile_functions: false,
            record_asm: false,
            current_func_span_id: None,
            current_frame_plan: None,
            active_field_unrolls: Vec::new(),
            string_arena: StringArena::new(),
            string_map: FxHashMap::default(),
            rt_print_i64_calls: Vec::new(),
            rt_print_newline_calls: Vec::new(),
            var_map: FlatVarMap::new(),
            var_types: FlatVarMap::new(),
            var_states: FlatVarMap::new(),
            reg_alloc: Arm64RegAlloc::new(),
            regalloc_mode: RegAllocMode::Adaptive,
            var_use_counts: FxHashMap::default(),
            loop_carried_vars: FxHashSet::default(),
            reassigned_vars: FxHashSet::default(),
            scratch_stack: [AReg::X12, AReg::X13, AReg::X14, AReg::X15],
            scratch_top: 0,
            loop_stack: Vec::new(),
            scope_cleanups: Vec::new(),
            drop_flags: FlatVarMap::new(),
            scope_tasks: Vec::new(),
            scratch_tokens: Tokens::with_capacity(256),
            lazy_parser: Parser::new(&[], src),
            current_func_id: None,
            sret_slot: None,
            current_sret_buffer: None,
        }
    }

    pub fn with_regalloc_mode(mut self, mode: RegAllocMode) -> Self {
        self.regalloc_mode = mode;
        self
    }

    pub fn with_tokens(mut self, tokens: &'a Tokens) -> Self {
        self.tokens = Some(tokens.as_slice());
        self.source_map = Some(&tokens.source_map);
        self.lazy_parser.reset(tokens.as_slice(), self.src);
        self
    }

    pub fn with_source_map(mut self, source_map: &'a SourceMap) -> Self {
        self.validator.source_map = Some(source_map.clone());
        self.source_map = Some(source_map);
        self
    }

    pub fn with_file_name(mut self, file_name: impl Into<String>) -> Self {
        let f = file_name.into();
        self.validator.file_name = Some(f.clone());
        self.file_name = Some(f);
        self
    }

    pub fn with_token_slice(mut self, tokens: &'a [crate::token::Token]) -> Self {
        self.tokens = Some(tokens);
        self.lazy_parser.reset(tokens, self.src);
        self
    }

    pub fn with_reachability(mut self, reachability: bool) -> Self {
        self.reachability = reachability;
        self
    }

    pub fn with_direct_jit(mut self, direct: bool) -> Self {
        self.direct_jit = direct;
        self
    }

    pub fn with_reflection(mut self, enabled: bool) -> Self {
        self.reflection_enabled = enabled;
        self
    }

    pub fn with_profiling(mut self, enabled: bool) -> Self {
        self.profiling_enabled = enabled;
        self
    }

    pub fn with_auto_profile_functions(mut self, enabled: bool) -> Self {
        self.auto_profile_functions = enabled;
        self
    }

    pub fn with_asm_recording(mut self, enabled: bool) -> Self {
        self.record_asm = enabled;
        self.asm.record_asm = enabled;
        self
    }

    #[inline(always)]
    pub fn find_active_unroll(&self, name: &str) -> Option<&ArmActiveFieldUnroll> {
        self.active_field_unrolls
            .iter()
            .rev()
            .find(|u| u.var_name == name)
    }

    #[inline(always)]
    pub fn active_field_unroll(&self) -> Option<&ArmActiveFieldUnroll> {
        self.active_field_unrolls.last()
    }

    pub fn with_parallel(mut self, parallel: bool) -> Self {
        self.parallel = Some(parallel);
        self
    }

    pub fn ensure_tokens(&mut self) -> &[crate::token::Token] {
        if self.tokens.is_none() && self.owned_tokens.is_none() {
            let toks = if self.src.len() >= 64 * 1024 {
                Lexer::lex_parallel(self.src, 0)
            } else {
                let mut toks = Tokens::with_capacity(1024);
                let mut lexer = Lexer::new(self.src);
                lexer.lex(&mut toks);
                toks
            };
            self.owned_tokens = Some(toks);
        }
        if let Some(toks) = self.tokens {
            toks
        } else {
            self.owned_tokens.as_ref().unwrap().as_slice()
        }
    }

    #[inline(always)]
    fn get_host_symbol(&self, name: &str) -> Option<usize> {
        self.host_symbols
            .get(name)
            .copied()
            .or_else(|| crate::runtime::lookup_runtime_symbol(name))
    }

    #[inline]
    fn is_simd_type(&self, ty: Option<SemType>) -> bool {
        if let Some(SemType::Struct(sid)) = ty {
            if let Some(sdef) = self.sema.structs.get(sid as usize) {
                return sdef.is_simd;
            }
        }
        false
    }

    fn infer_expr_sem_type(&self, expr_id: ExprId) -> Option<SemType> {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return None;
        }
        if matches!(
            self.arena.exprs[expr_id.0 as usize],
            ExprKind::MethodCall(..) | ExprKind::Call(..)
        ) {
            if let Some((_, fid, _)) = self.try_unravel_set_call(expr_id) {
                return Some(self.sema.functions[fid as usize].ret_type);
            }
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Ident(s, l) => {
                let name = &self.src[s as usize..s as usize + l as usize];
                if let Some(&ty) = self.var_types.get(name) {
                    return Some(ty);
                }
                if let Some(unroll) = self.find_active_unroll(name) {
                    return Some(unroll.field_ty);
                }
                if let Some(&sid) = self.sema.struct_map.get(name) {
                    return Some(SemType::Struct(sid));
                }
                if let Some(&eid) = self.sema.enum_map.get(name) {
                    return Some(SemType::Enum(eid));
                }
                if let Some(&fid) = self.sema.flag_map.get(name) {
                    return Some(SemType::Flags(fid));
                }
                if let Some(&tid) = self.sema.table_map.get(name) {
                    return Some(SemType::Table(tid));
                }
                if let Some(&cid) = self.sema.const_map.get(name) {
                    return Some(self.sema.constants[cid as usize].ty);
                }
                None
            }
            ExprKind::Path(spans) => {
                let slice = self.arena.span_slice(spans);
                if slice.len() == 1 {
                    let name =
                        &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    if let Some(&ty) = self.var_types.get(name) {
                        return Some(ty);
                    }
                    if let Some(&cid) = self.sema.const_map.get(name) {
                        return Some(self.sema.constants[cid as usize].ty);
                    }
                } else if slice.len() == 2 {
                    let bname =
                        &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    let fname =
                        &self.src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                    if let Some(unroll) = self.find_active_unroll(bname).cloned() {
                        match fname {
                            "name" => return Some(SemType::Str),
                            "offset" | "size" => return Some(SemType::I32),
                            "type_id" => return Some(SemType::U32),
                            "value" => return Some(unroll.field_ty),
                            _ => {}
                        }
                    }
                    if let Some(&SemType::FieldRef(sid)) = self.var_types.get(bname) {
                        match fname {
                            "name" => return Some(SemType::Str),
                            "offset" | "size" => return Some(SemType::I32),
                            "type_id" => return Some(SemType::U32),
                            "value" => {
                                if (sid as usize) < self.sema.structs.len()
                                    && !self.sema.structs[sid as usize].fields.is_empty()
                                {
                                    return Some(self.sema.structs[sid as usize].fields[0].ty);
                                }
                                return Some(SemType::I64);
                            }
                            _ => {}
                        }
                    }
                    if let Some(&fid) = self.sema.flag_map.get(bname) {
                        return Some(SemType::Flags(fid));
                    }
                    if let Some(&eid) = self.sema.enum_map.get(bname) {
                        return Some(SemType::Enum(eid));
                    }
                }
                if slice.len() >= 2 {
                    let bname =
                        &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    if let Some(&var_ty) = self.var_types.get(bname) {
                        let mut curr_ty = var_ty;
                        let mut i = 1;
                        while i < slice.len() {
                            if let SemType::Struct(sid) = curr_ty {
                                let f_name = &self.src[slice[i].0 as usize
                                    ..slice[i].0 as usize + slice[i].1 as usize];
                                let sdef = self.sema.structs.get(sid as usize)?;
                                if let Some(f) = sdef.get_field(f_name) {
                                    curr_ty = f.ty;
                                    i += 1;
                                } else {
                                    return None;
                                }
                            } else {
                                break;
                            }
                        }
                        if i < slice.len() {
                            if let SemType::Table(tid) = curr_ty {
                                let tdef = self.sema.tables.get(tid as usize)?;
                                let remaining = &slice[i..];
                                if remaining.len() == 1 {
                                    let col_name = &self.src[remaining[0].0 as usize
                                        ..remaining[0].0 as usize + remaining[0].1 as usize];
                                    if col_name == "rows"
                                        || col_name == "count"
                                        || col_name == "capacity"
                                        || col_name == "len"
                                    {
                                        return Some(SemType::I32);
                                    }
                                }
                                if let Some(col) = tdef.find_column_by_spans(self.src, remaining) {
                                    let elem_id = self.sema.type_id_of(col.ty);
                                    return Some(SemType::Slice(elem_id));
                                } else if let Some(sid) =
                                    tdef.find_struct_column_by_spans(self.src, remaining)
                                {
                                    let elem_id = self.sema.type_id_of(SemType::Struct(sid));
                                    return Some(SemType::Slice(elem_id));
                                } else if remaining.len() > 1 {
                                    let last_sp = remaining.last().unwrap();
                                    let last = &self.src[last_sp.0 as usize
                                        ..last_sp.0 as usize + last_sp.1 as usize];
                                    if (last == "len" || last == "ptr")
                                        && tdef
                                            .find_column_by_spans(
                                                self.src,
                                                &remaining[..remaining.len() - 1],
                                            )
                                            .is_some()
                                    {
                                        return if last == "len" {
                                            Some(SemType::I32)
                                        } else {
                                            Some(SemType::I64)
                                        };
                                    }
                                }
                            } else if let SemType::Slice(_) = curr_ty {
                                let f_name = &self.src[slice[i].0 as usize
                                    ..slice[i].0 as usize + slice[i].1 as usize];
                                if f_name == "ptr" {
                                    return Some(SemType::I64);
                                } else if f_name == "len" {
                                    return Some(SemType::I32);
                                }
                            }
                        } else {
                            return Some(curr_ty);
                        }
                    }
                }
                None
            }
            ExprKind::Call(callee, args) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs.get(callee.0 as usize)? {
                    let name = &self.src[*s as usize..*s as usize + *l as usize];
                    if name == "alloc_bytes"
                        || name == "neolang_alloc_bytes"
                        || name == "neolang_alloc"
                    {
                        return Some(SemType::Slice(crate::sema::TYPE_U8));
                    }
                    if name == "neolang_window_framebuffer" {
                        return Some(SemType::Slice(crate::sema::TYPE_U32));
                    }
                    if crate::sema::is_len_intrinsic(name) {
                        return Some(SemType::I32);
                    }
                    if let Some(_intrinsic) = crate::sema::match_math_intrinsic(name) {
                        let actual_args = self.arena.expr_slice(args);
                        if !actual_args.is_empty() {
                            return self.infer_expr_sem_type(actual_args[0]);
                        }
                    }
                    if let Some(intrinsic) = crate::sema::match_reflect_intrinsic(name) {
                        if intrinsic == crate::sema::ReflectIntrinsic::FieldsOf {
                            let actual = self.arena.expr_slice(args);
                            if !actual.is_empty() {
                                if let Some(SemType::Struct(sid)) =
                                    self.resolve_expr_reflect_target(actual[0])
                                {
                                    return Some(SemType::FieldRef(sid));
                                }
                            }
                        }
                        return Some(crate::sema::reflect_intrinsic_return_type(intrinsic));
                    }
                    if name == "alloc_slice" || name == "neolang_alloc_slice" {
                        let actual_args = self.arena.expr_slice(args);
                        if actual_args.len() >= 2 {
                            if let ExprKind::Ident(ts, tl) =
                                self.arena.exprs[actual_args[0].0 as usize]
                            {
                                let tname = &self.src[ts as usize..ts as usize + tl as usize];
                                if let Some(elem_ty) = self.sema.resolve_type_name(tname) {
                                    let tid = self.sema.type_id_of(elem_ty);
                                    return Some(SemType::Slice(tid));
                                }
                            }
                        }
                        return Some(SemType::Slice(crate::sema::TYPE_I32));
                    }
                    if let Some(&sid) = self.sema.struct_map.get(name) {
                        return Some(SemType::Struct(sid));
                    }
                    if let Some(&tid) = self.sema.table_map.get(name) {
                        return Some(SemType::Table(tid));
                    }
                    if let Some(&fid) = self.sema.fn_map.get(name) {
                        return Some(self.sema.functions[fid as usize].ret_type);
                    }
                    if crate::sema::is_runtime_builtin(name) {
                        return Some(crate::sema::runtime_builtin_return_type(name));
                    }
                }
                if let ExprKind::GenericInst(inst_base, _) =
                    self.arena.exprs.get(callee.0 as usize)?
                {
                    if let ExprKind::Ident(s, l) = self.arena.exprs.get(inst_base.0 as usize)? {
                        let fname = &self.src[*s as usize..*s as usize + *l as usize];
                        if let Some(intrinsic) = crate::sema::match_reflect_intrinsic(fname) {
                            return Some(crate::sema::reflect_intrinsic_return_type(intrinsic));
                        }
                    }
                }
                if let ExprKind::FieldAccess(base, field_span) =
                    self.arena.exprs.get(callee.0 as usize)?
                {
                    let fname = &self.src
                        [field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                    let bname_opt = match *self.arena.exprs.get(base.0 as usize)? {
                        ExprKind::Ident(bs, bl) => {
                            Some(&self.src[bs as usize..bs as usize + bl as usize])
                        }
                        ExprKind::Path(spans) => {
                            let sl = self.arena.span_slice(spans);
                            if sl.len() == 1 {
                                Some(
                                    &self.src
                                        [sl[0].0 as usize..sl[0].0 as usize + sl[0].1 as usize],
                                )
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(bname) = bname_opt {
                        let combined = format!("{}.{}", bname, fname);
                        if let Some(&sid) = self.sema.struct_map.get(&combined) {
                            return Some(SemType::Struct(sid));
                        }
                    }
                }
                None
            }
            ExprKind::NamedCall(callee, _) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs.get(callee.0 as usize)? {
                    let name = &self.src[*s as usize..*s as usize + *l as usize];
                    if let Some(&sid) = self.sema.struct_map.get(name) {
                        return Some(SemType::Struct(sid));
                    }
                    if let Some(&tid) = self.sema.table_map.get(name) {
                        return Some(SemType::Table(tid));
                    }
                    if let Some(&fid) = self.sema.fn_map.get(name) {
                        return Some(self.sema.functions[fid as usize].ret_type);
                    }
                    if crate::sema::is_runtime_builtin(name) {
                        return Some(crate::sema::runtime_builtin_return_type(name));
                    }
                }
                if let ExprKind::GenericInst(inst_base, _) =
                    self.arena.exprs.get(callee.0 as usize)?
                {
                    if let ExprKind::Ident(s, l) = self.arena.exprs.get(inst_base.0 as usize)? {
                        let fname = &self.src[*s as usize..*s as usize + *l as usize];
                        if let Some(intrinsic) = crate::sema::match_reflect_intrinsic(fname) {
                            return Some(crate::sema::reflect_intrinsic_return_type(intrinsic));
                        }
                    }
                }
                if let ExprKind::FieldAccess(base, field_span) =
                    self.arena.exprs.get(callee.0 as usize)?
                {
                    let fname = &self.src
                        [field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                    let bname_opt = match *self.arena.exprs.get(base.0 as usize)? {
                        ExprKind::Ident(bs, bl) => {
                            Some(&self.src[bs as usize..bs as usize + bl as usize])
                        }
                        ExprKind::Path(spans) => {
                            let sl = self.arena.span_slice(spans);
                            if sl.len() == 1 {
                                Some(
                                    &self.src
                                        [sl[0].0 as usize..sl[0].0 as usize + sl[0].1 as usize],
                                )
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(bname) = bname_opt {
                        let combined = format!("{}.{}", bname, fname);
                        if let Some(&sid) = self.sema.struct_map.get(&combined) {
                            return Some(SemType::Struct(sid));
                        }
                    }
                }
                None
            }
            ExprKind::MethodCall(_base, field_span, args) => {
                let mname =
                    &self.src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                let bname_opt = match self.arena.exprs[_base.0 as usize] {
                    ExprKind::Ident(bs, bl) => {
                        let (s, l) = (bs as usize, bl as usize);
                        Some(&self.src[s..s + l])
                    }
                    ExprKind::Path(spans) => {
                        let sl = self.arena.span_slice(spans);
                        if sl.len() == 1 {
                            Some(&self.src[sl[0].0 as usize..sl[0].0 as usize + sl[0].1 as usize])
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(bname) = bname_opt {
                    if let Some(&eid) = self.sema.enum_map.get(bname) {
                        let edef = &self.sema.enums[eid as usize];
                        if edef.variant_map.contains_key(mname) {
                            return Some(SemType::Enum(eid));
                        }
                    }
                    if !self.var_map.contains_key(bname) && !self.sema.const_map.contains_key(bname)
                    {
                        if let Some(&fid) = self.sema.fn_map.get(&format!("{}.{}", bname, mname)) {
                            return Some(self.sema.functions[fid as usize].ret_type);
                        }
                    }
                }
                if mname == "alloc_bytes" {
                    return Some(SemType::Slice(crate::sema::TYPE_U8));
                }
                if mname == "alloc_slice" {
                    let actual_args = self.arena.expr_slice(args);
                    if actual_args.len() >= 2 {
                        if let ExprKind::Ident(ts, tl) = self.arena.exprs[actual_args[0].0 as usize]
                        {
                            let tname = &self.src[ts as usize..ts as usize + tl as usize];
                            if let Some(elem_ty) = self.sema.resolve_type_name(tname) {
                                let tid = self.sema.type_id_of(elem_ty);
                                return Some(SemType::Slice(tid));
                            }
                        }
                    }
                    return Some(SemType::Slice(crate::sema::TYPE_I32));
                }
                if mname == "spawn" {
                    return Some(SemType::I64);
                }
                if mname == "destroy" {
                    return Some(SemType::Bool);
                }
                if mname == "push"
                    || mname == "len"
                    || mname == "count"
                    || mname == "rows"
                    || mname == "capacity"
                {
                    return Some(SemType::I32);
                }
                if let Some(_intrinsic) = crate::sema::match_math_intrinsic(mname) {
                    return self.infer_expr_sem_type(_base);
                }
                if let Some(intrinsic) = crate::sema::match_reflect_intrinsic(mname) {
                    if intrinsic == crate::sema::ReflectIntrinsic::FieldsOf {
                        if let Some(SemType::Struct(sid)) = self.resolve_expr_reflect_target(_base)
                        {
                            return Some(SemType::FieldRef(sid));
                        }
                    }
                    return Some(crate::sema::reflect_intrinsic_return_type(intrinsic));
                }
                let ufcs_fid = self
                    .infer_expr_sem_type(_base)
                    .and_then(|ty| self.sema.type_name_of(ty))
                    .and_then(|tn| self.sema.fn_map.get(&format!("{}.{}", tn, mname)).copied())
                    .or_else(|| self.sema.fn_map.get(mname).copied());
                if let Some(fid) = ufcs_fid {
                    return Some(self.sema.functions[fid as usize].ret_type);
                }
                let mut walk = _base;
                loop {
                    match self.arena.exprs[walk.0 as usize] {
                        ExprKind::MethodCall(ib, imspan, _) => {
                            let imname =
                                &self.src[imspan.0 as usize..imspan.0 as usize + imspan.1 as usize];
                            if let ExprKind::Ident(bs, bl) = self.arena.exprs[ib.0 as usize] {
                                let bn = &self.src[bs as usize..bs as usize + bl as usize];
                                if !self.var_map.contains_key(bn)
                                    && !self.sema.const_map.contains_key(bn)
                                {
                                    if let Some(&fid) =
                                        self.sema.fn_map.get(&format!("{}.{}", bn, imname))
                                    {
                                        if self.sema.functions[fid as usize]
                                            .set_params
                                            .iter()
                                            .any(|p| p.name == mname)
                                        {
                                            return Some(
                                                self.sema.functions[fid as usize].ret_type,
                                            );
                                        }
                                    }
                                }
                            }
                            if let Some(&fid) = self.sema.fn_map.get(imname) {
                                if self.sema.functions[fid as usize]
                                    .set_params
                                    .iter()
                                    .any(|p| p.name == mname)
                                {
                                    return Some(self.sema.functions[fid as usize].ret_type);
                                }
                            }
                            walk = ib;
                        }
                        ExprKind::Call(callee, _) => {
                            if let ExprKind::Ident(cs, cl) = self.arena.exprs[callee.0 as usize] {
                                let cname = &self.src[cs as usize..cs as usize + cl as usize];
                                if let Some(&fid) = self.sema.fn_map.get(cname) {
                                    if self.sema.functions[fid as usize]
                                        .set_params
                                        .iter()
                                        .any(|p| p.name == mname)
                                    {
                                        return Some(self.sema.functions[fid as usize].ret_type);
                                    }
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                None
            }
            ExprKind::FieldAccess(base, field_span) => {
                let fname =
                    &self.src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                if let ExprKind::Ident(s, l) = self.arena.exprs[base.0 as usize] {
                    let bname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(unroll) = self.find_active_unroll(bname).cloned() {
                        match fname {
                            "name" => return Some(SemType::Str),
                            "offset" | "size" => return Some(SemType::I32),
                            "type_id" => return Some(SemType::U32),
                            "value" => return Some(unroll.field_ty),
                            _ => {}
                        }
                    }
                    if let Some(&ty) = self.var_types.get(bname) {
                        match ty {
                            SemType::Struct(sid) => {
                                let sdef = self.sema.structs.get(sid as usize)?;
                                if let Some(f) = sdef.get_field(fname) {
                                    return Some(f.ty);
                                }
                            }
                            SemType::FieldRef(sid) => match fname {
                                "name" => return Some(SemType::Str),
                                "offset" | "size" => return Some(SemType::I32),
                                "type_id" => return Some(SemType::U32),
                                "value" => {
                                    if (sid as usize) < self.sema.structs.len()
                                        && !self.sema.structs[sid as usize].fields.is_empty()
                                    {
                                        return Some(self.sema.structs[sid as usize].fields[0].ty);
                                    }
                                    return Some(SemType::I64);
                                }
                                _ => {}
                            },
                            SemType::Slice(_) => {
                                if fname == "len" {
                                    return Some(SemType::I32);
                                } else if fname == "ptr" {
                                    return Some(SemType::I64);
                                }
                            }
                            SemType::Table(tid) => {
                                if fname == "count"
                                    || fname == "rows"
                                    || fname == "capacity"
                                    || fname == "len"
                                {
                                    return Some(SemType::I32);
                                }
                                if let Some(tdef) = self.sema.tables.get(tid as usize) {
                                    if let Some(col) = tdef.columns.iter().find(|c| c.name == fname)
                                    {
                                        let elem_id = self.sema.type_id_of(col.ty);
                                        return Some(SemType::Slice(elem_id));
                                    } else if let Some(&sid) = tdef.struct_columns.get(fname) {
                                        let elem_id = self.sema.type_id_of(SemType::Struct(sid));
                                        return Some(SemType::Slice(elem_id));
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                    if let Some(&fid) = self.sema.flag_map.get(bname) {
                        return Some(SemType::Flags(fid));
                    }
                    if let Some(&eid) = self.sema.enum_map.get(bname) {
                        return Some(SemType::Enum(eid));
                    }
                }
                match self.infer_expr_sem_type(base) {
                    Some(SemType::Struct(sid)) => {
                        let sdef = self.sema.structs.get(sid as usize)?;
                        if let Some(f) = sdef.get_field(fname) {
                            return Some(f.ty);
                        }
                    }
                    Some(SemType::FieldRef(sid)) => match fname {
                        "name" => return Some(SemType::Str),
                        "offset" | "size" => return Some(SemType::I32),
                        "type_id" => return Some(SemType::U32),
                        "value" => {
                            if (sid as usize) < self.sema.structs.len()
                                && !self.sema.structs[sid as usize].fields.is_empty()
                            {
                                return Some(self.sema.structs[sid as usize].fields[0].ty);
                            }
                            return Some(SemType::I64);
                        }
                        _ => {}
                    },
                    Some(SemType::Slice(_)) => {
                        if fname == "len" {
                            return Some(SemType::I32);
                        } else if fname == "ptr" {
                            return Some(SemType::I64);
                        }
                    }
                    Some(SemType::Table(tid)) => {
                        if fname == "count"
                            || fname == "rows"
                            || fname == "capacity"
                            || fname == "len"
                        {
                            return Some(SemType::I32);
                        }
                        if let Some(tdef) = self.sema.tables.get(tid as usize) {
                            if let Some(col) = tdef.columns.iter().find(|c| c.name == fname) {
                                let elem_id = self.sema.type_id_of(col.ty);
                                return Some(SemType::Slice(elem_id));
                            } else if let Some(&sid) = tdef.struct_columns.get(fname) {
                                let elem_id = self.sema.type_id_of(SemType::Struct(sid));
                                return Some(SemType::Slice(elem_id));
                            }
                        }
                    }
                    _ => {}
                }
                None
            }
            ExprKind::IndexAccess(base, idx) => {
                if (idx.0 as usize) < self.arena.exprs.len() {
                    if let ExprKind::Binary(BinaryOp::Range, _, _) =
                        self.arena.exprs[idx.0 as usize]
                    {
                        return self.infer_expr_sem_type(base);
                    }
                }
                if let Some(SemType::Slice(elem_id)) = self.infer_expr_sem_type(base) {
                    return self.sema.types.get(elem_id as usize).copied();
                }
                Some(SemType::I32)
            }
            ExprKind::IntLit(val) => {
                if (i32::MIN as i128..=i32::MAX as i128).contains(&val) {
                    Some(SemType::I32)
                } else if (0..=u32::MAX as i128).contains(&val) {
                    Some(SemType::U32)
                } else if (i64::MIN as i128..=i64::MAX as i128).contains(&val) {
                    Some(SemType::I64)
                } else {
                    Some(SemType::U64)
                }
            }
            ExprKind::FloatLit(_) => Some(SemType::F32),
            ExprKind::StringLit(_, _) => Some(SemType::Str),
            ExprKind::BoolLit(_) => Some(SemType::Bool),
            ExprKind::Binary(op, lhs, rhs) => match op {
                BinaryOp::LogicalAnd | BinaryOp::LogicalOr => Some(SemType::Bool),
                BinaryOp::Eq
                | BinaryOp::NotEq
                | BinaryOp::Lt
                | BinaryOp::Gt
                | BinaryOp::LtEq
                | BinaryOp::GtEq => Some(SemType::Bool),
                _ => {
                    let l_ty = self.infer_expr_sem_type(lhs);
                    let r_ty = self.infer_expr_sem_type(rhs);
                    if self.is_simd_type(l_ty) {
                        return l_ty;
                    }
                    if self.is_simd_type(r_ty) {
                        return r_ty;
                    }
                    if l_ty == Some(SemType::F64) || r_ty == Some(SemType::F64) {
                        Some(SemType::F64)
                    } else if l_ty == Some(SemType::F32) || r_ty == Some(SemType::F32) {
                        Some(SemType::F32)
                    } else if l_ty == Some(SemType::I64) || r_ty == Some(SemType::I64) {
                        Some(SemType::I64)
                    } else {
                        l_ty.or(r_ty).or(Some(SemType::I32))
                    }
                }
            },
            ExprKind::Unary(op, sub) => match op {
                UnaryOp::Not => Some(SemType::Bool),
                _ => self.infer_expr_sem_type(sub),
            },
            ExprKind::Cast(_sub, target_ty) => {
                let to_ty = self.sema.resolve_ast_type(self.arena, self.src, target_ty);
                if to_ty != SemType::Error {
                    Some(to_ty)
                } else {
                    None
                }
            }
            ExprKind::OrReturn { expr, .. } => {
                if let Some(SemType::Enum(eid)) = self.infer_expr_sem_type(expr) {
                    let edef = &self.sema.enums[eid as usize];
                    edef.variant_map
                        .get("Ok")
                        .and_then(|&idx| edef.variants.get(idx as usize))
                        .and_then(|v| v.payload_types.first().copied())
                        .or(Some(SemType::I64))
                } else {
                    Some(SemType::I64)
                }
            }
            ExprKind::OrElse { fallback, .. } => self.infer_expr_sem_type(fallback),
            ExprKind::If(_, then_branch, else_branch)
            | ExprKind::IfLet(_, _, then_branch, else_branch) => {
                self.infer_branch_group_sem_type([then_branch, else_branch])
            }
            ExprKind::Match(_, arms) => self.infer_branch_group_sem_type(
                self.arena.match_arm_slice(arms).iter().map(|a| a.body),
            ),
            _ => None,
        }
    }

    fn infer_branch_group_sem_type(
        &self,
        branches: impl IntoIterator<Item = List<StmtId>>,
    ) -> Option<SemType> {
        let mut non_lit: Option<SemType> = None;
        let mut fallback: Option<SemType> = None;
        for stmts in branches {
            let Some(&StmtKind::Expr(e)) = self
                .arena
                .stmt_slice(stmts)
                .last()
                .and_then(|s| self.arena.stmts.get(s.0 as usize))
            else {
                continue;
            };
            let Some(ty) = self.infer_expr_sem_type(e) else {
                continue;
            };
            let is_lit = matches!(
                self.arena.exprs.get(e.0 as usize),
                Some(ExprKind::IntLit(_) | ExprKind::FloatLit(_))
            );
            if is_lit {
                fallback = fallback.or(Some(ty));
            } else {
                non_lit = Some(match non_lit {
                    Some(prev) if prev.can_implicitly_widen_to(ty, self.sema) => ty,
                    Some(prev) => prev,
                    None => ty,
                });
            }
        }
        non_lit.or(fallback)
    }

    fn resolve_expr_struct_name(&self, expr_id: ExprId) -> Option<&str> {
        if let Some(SemType::Struct(sid)) = self.infer_expr_sem_type(expr_id) {
            self.sema.structs.get(sid as usize).map(|s| s.name.as_str())
        } else {
            None
        }
    }

    fn infer_slice_elem_size(&self, base: ExprId) -> usize {
        if let Some(SemType::Slice(elem_id)) = self.infer_expr_sem_type(base) {
            if let Some(&elem_ty) = self.sema.types.get(elem_id as usize) {
                return elem_ty.size_bytes(self.sema);
            }
        }
        4
    }

    pub fn eval_const_expr_u64(&self, expr_id: ExprId) -> Option<u64> {
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(v) => Some(v as u64),
            ExprKind::FieldAccess(base, field_span) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[base.0 as usize] {
                    let bname = &self.src[s as usize..s as usize + l as usize];
                    let fname = &self.src
                        [field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                    if let Some(&fid) = self.sema.flag_map.get(bname) {
                        return self.sema.flags[fid as usize]
                            .variant_map
                            .get(fname)
                            .copied();
                    }
                    if let Some(&eid) = self.sema.enum_map.get(bname) {
                        return self.sema.enums[eid as usize]
                            .variant_discriminant(fname)
                            .map(|d| d as u64);
                    }
                }
                None
            }
            ExprKind::Path(spans) => {
                let slice = self.arena.span_slice(spans);
                if slice.len() == 2 {
                    let bname =
                        &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    let fname =
                        &self.src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                    if let Some(&fid) = self.sema.flag_map.get(bname) {
                        return self.sema.flags[fid as usize]
                            .variant_map
                            .get(fname)
                            .copied();
                    }
                    if let Some(&eid) = self.sema.enum_map.get(bname) {
                        return self.sema.enums[eid as usize]
                            .variant_discriminant(fname)
                            .map(|d| d as u64);
                    }
                }
                None
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let l = self.eval_const_expr_u64(lhs)?;
                let r = self.eval_const_expr_u64(rhs)?;
                match op {
                    BinaryOp::Add => Some(l.wrapping_add(r)),
                    BinaryOp::Sub => Some(l.wrapping_sub(r)),
                    BinaryOp::Mul => Some(l.wrapping_mul(r)),
                    BinaryOp::BitOr => Some(l | r),
                    BinaryOp::BitAnd => Some(l & r),
                    BinaryOp::BitXor => Some(l ^ r),
                    BinaryOp::Shl => Some(l.wrapping_shl(r as u32)),
                    BinaryOp::Shr => Some(l.wrapping_shr(r as u32)),
                    _ => None,
                }
            }
            ExprKind::Unary(UnaryOp::BitNot, sub) => {
                let v = self.eval_const_expr_u64(sub)?;
                Some(!v)
            }
            _ => None,
        }
    }

    #[inline(always)]
    pub fn checkpoint(&self) -> ArenaCheckpoint {
        self.arena.checkpoint()
    }

    #[inline(always)]
    pub fn restore(&mut self, cp: &ArenaCheckpoint) {
        unsafe {
            (&mut *self.arena_mut).restore(cp);
        }
    }

    fn parse_lazy_tokens(&mut self, start_token: u32, token_count: u32) -> List<StmtId> {
        if token_count == 0 {
            return List::empty();
        }
        self.ensure_tokens();
        let (tok_ptr, tok_len) = if let Some(t) = self.tokens {
            (t.as_ptr(), t.len())
        } else {
            let t = self.owned_tokens.as_ref().unwrap();
            (t.as_ptr(), t.len())
        };
        let start = start_token as usize;
        let count = token_count as usize;
        let slice = unsafe {
            let actual_len = if start < tok_len {
                count.min(tok_len - start)
            } else {
                0
            };
            std::slice::from_raw_parts(tok_ptr.add(start), actual_len)
        };
        let arena = unsafe { &mut *self.arena_mut };
        let res = self.lazy_parser.parse_block_from_tokens(arena, slice);
        if !self.lazy_parser.diagnostics.is_empty() {
            let default_sm = crate::token::SourceMap::new();
            let sm = self.source_map.unwrap_or(&default_sm);
            let fname = self.file_name.as_deref();
            for diag in self.lazy_parser.diagnostics.drain(..) {
                self.errors.push(diag.format(self.src, sm, fname));
            }
        }
        res
    }

    pub fn compile_program(&mut self, decls: List<DeclId>) -> CompiledModule {
        if !self.sema.errors.is_empty() {
            self.errors.extend(self.sema.errors.clone());
        }
        let decl_slice = self.arena.decl_slice(decls);
        let est_code = (decl_slice.len() * 256).max(4096);
        if self.asm.code.capacity() < est_code {
            self.asm.code.reserve(est_code - self.asm.code.capacity());
        }

        // Protocol bind checks (Phase 3)
        for (i, _) in self.sema.binds.iter().enumerate() {
            if let Err(e) =
                self.sema
                    .check_bind_with_context(i, Some(self.arena), Some(self.src), self.tokens)
            {
                if !self.errors.contains(&e) {
                    self.errors.push(e);
                }
            }
        }

        let reachable_set = if self.reachability {
            Some(self.compute_reachable_functions(decls))
        } else {
            None
        };

        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        let use_parallel = self.parallel.unwrap_or(decl_slice.len() >= 256);
        if use_parallel && num_threads > 1 {
            return self.compile_program_parallel(decls, reachable_set.as_ref());
        }

        let num_decls = decls.len as usize;
        let decl_start = decls.start as usize;
        for i in 0..num_decls {
            let decl_id = self.arena.decl_list[decl_start + i];
            match self.arena.decls[decl_id.0 as usize] {
                DeclKind::Function {
                    owner_type,
                    name,
                    params,
                    body,
                    ..
                } => {
                    let fname = crate::sema::Sema::qualified_fn_name(self.src, owner_type, name);
                    let func_id = *self.sema.fn_map.get(fname.as_ref()).unwrap_or(&0);
                    if let Some(ref r) = reachable_set {
                        if !r.contains(&func_id) {
                            continue;
                        }
                    }
                    match body {
                        crate::ast::FunctionBody::Parsed(stmts) => {
                            self.validator
                                .validate_function(self.sema, self.arena, self.src, func_id, stmts);
                            if !self.validator.errors.is_empty() {
                                for err in self.validator.errors.drain(..) {
                                    if !self.errors.contains(&err) {
                                        self.errors.push(err);
                                    }
                                }
                            } else {
                                self.compile_function(func_id, params, stmts);
                            }
                        }
                        crate::ast::FunctionBody::LazyTokens {
                            start_token,
                            token_count,
                        } => {
                            let cp = self.arena.checkpoint();
                            let body_stmts = self.parse_lazy_tokens(start_token, token_count);
                            self.validator.validate_function(
                                self.sema, self.arena, self.src, func_id, body_stmts,
                            );
                            if !self.validator.errors.is_empty() {
                                for err in self.validator.errors.drain(..) {
                                    if !self.errors.contains(&err) {
                                        self.errors.push(err);
                                    }
                                }
                            } else {
                                self.compile_function(func_id, params, body_stmts);
                            }
                            unsafe {
                                (&mut *self.arena_mut).restore(&cp);
                            }
                        }
                    }
                }
                DeclKind::Sys { name, params, body } => {
                    let sname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                    let sys_id = *self.sema.sys_map.get(sname).unwrap_or(&0);
                    let mask = self.sema.get_or_compute_sys_mask(
                        sys_id,
                        self.arena,
                        self.src,
                        self.tokens,
                    );
                    match body {
                        crate::ast::FunctionBody::Parsed(stmts) => {
                            self.compile_sys(sys_id, params, stmts, Some(mask));
                        }
                        crate::ast::FunctionBody::LazyTokens {
                            start_token,
                            token_count,
                        } => {
                            let cp = self.arena.checkpoint();
                            let body_stmts = self.parse_lazy_tokens(start_token, token_count);
                            self.compile_sys(sys_id, params, body_stmts, Some(mask));
                            unsafe {
                                (&mut *self.arena_mut).restore(&cp);
                            }
                        }
                    }
                }
                DeclKind::Pipeline { name, params, body } => {
                    let pname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                    if let Some(&pipe_id) = self.sema.pipeline_map.get(pname) {
                        let mut batches = self.sema.pipelines[pipe_id as usize].batches.clone();
                        if batches.is_empty() {
                            if let crate::ast::FunctionBody::LazyTokens {
                                start_token,
                                token_count,
                            } = body
                            {
                                let body_stmts = self.parse_lazy_tokens(start_token, token_count);
                                batches = self
                                    .sema
                                    .compute_pipeline_batches(self.arena, self.src, body_stmts);
                            }
                        }
                        self.compile_pipeline(pipe_id, params, &batches);
                    }
                }
                _ => {}
            }
        }

        let rt_print_i64_offset = if !self.rt_print_i64_calls.is_empty() {
            let off = self.asm.code.len();
            self.asm.emit_rt_print_i64();
            for &call_offset in &self.rt_print_i64_calls {
                self.asm.patch_bl(call_offset, off);
            }
            Some(off)
        } else {
            None
        };

        let rt_print_newline_offset = if !self.rt_print_newline_calls.is_empty() {
            let off = self.asm.code.len();
            self.asm.emit_rt_print_newline();
            for &call_offset in &self.rt_print_newline_calls {
                self.asm.patch_bl(call_offset, off);
            }
            Some(off)
        } else {
            None
        };

        self.asm.backpatch(&self.func_offsets);
        self.asm.backpatch_sys(&self.sys_offsets);

        let entry = self
            .sema
            .fn_map
            .get("main")
            .copied()
            .and_then(|id| self.func_offsets.get(id as usize).copied().flatten());
        let mut symbols = crate::compiler::build_symbols(
            self.sema,
            &self.func_offsets,
            &self.sys_offsets,
            self.asm.code.len(),
        );

        if let Some(off) = rt_print_i64_offset {
            symbols.push(crate::compiler::SymbolInfo {
                name: "print".into(),
                offset: off,
                size: 0,
                is_sys: true,
            });
        }
        if let Some(off) = rt_print_newline_offset {
            symbols.push(crate::compiler::SymbolInfo {
                name: "neolang_print_newline".into(),
                offset: off,
                size: 0,
                is_sys: true,
            });
        }

        CompiledModule {
            asm: Assembler {
                code: std::mem::take(&mut self.asm.code),
                relocs: Vec::new(),
                sys_relocs: Vec::new(),
                labels: Vec::new(),
                asm_entries: std::mem::take(&mut self.asm.asm_entries),
                asm_text: std::mem::take(&mut self.asm.asm_text),
                record_asm: self.record_asm,
            },
            func_offsets: std::mem::take(&mut self.func_offsets),
            sys_offsets: std::mem::take(&mut self.sys_offsets),
            entry_point: entry,
            errors: std::mem::take(&mut self.errors),
            jit: None,
            string_arena: std::mem::take(&mut self.string_arena),
            reflection_data: if self.reflection_enabled || self.sema.has_debug_calls {
                crate::reflection::NeoReflBuilder::build_from_sema(self.sema, None)
            } else {
                Vec::new()
            },
            symbols,
        }
    }

    fn compile_program_parallel(
        &mut self,
        decls: List<DeclId>,
        reachable: Option<&FxHashSet<u32>>,
    ) -> CompiledModule {
        self.ensure_tokens();
        let tokens: &[crate::token::Token] = if let Some(t) = self.tokens {
            t
        } else {
            self.owned_tokens.as_ref().unwrap().as_slice()
        };

        let decl_slice = self.arena.decl_slice(decls);
        let num_threads = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(decl_slice.len())
            .max(1);

        let sema = self.sema;
        let src = self.src;

        enum CodegenWorkItem {
            Function {
                func_id: u32,
                params: List<crate::ast::Param>,
                body: crate::ast::FunctionBody,
            },
            Sys {
                sys_id: u32,
                params: List<crate::ast::Param>,
                body: crate::ast::FunctionBody,
                mask: crate::sema::TableAccessMask,
            },
            Pipeline {
                pipe_id: u32,
                params: List<crate::ast::Param>,
                batches: Vec<crate::sema::PipelineBatch>,
            },
            Skip,
        }

        let mut work_items = Vec::with_capacity(decl_slice.len());
        for &did in decl_slice {
            match self.arena.decls[did.0 as usize] {
                DeclKind::Function {
                    owner_type,
                    name,
                    params,
                    body,
                    ..
                } => {
                    let fname = crate::sema::Sema::qualified_fn_name(src, owner_type, name);
                    if let Some(&func_id) = sema.fn_map.get(fname.as_ref()) {
                        if let Some(r) = reachable {
                            if !r.contains(&func_id) {
                                work_items.push(CodegenWorkItem::Skip);
                                continue;
                            }
                        }
                        work_items.push(CodegenWorkItem::Function {
                            func_id,
                            params,
                            body,
                        });
                    } else {
                        work_items.push(CodegenWorkItem::Skip);
                    }
                }
                DeclKind::Sys { name, params, body } => {
                    let sname = &src[name.0 as usize..name.0 as usize + name.1 as usize];
                    if let Some(&sys_id) = sema.sys_map.get(sname) {
                        let mask =
                            sema.get_or_compute_sys_mask(sys_id, self.arena, src, Some(tokens));
                        work_items.push(CodegenWorkItem::Sys {
                            sys_id,
                            params,
                            body,
                            mask,
                        });
                    } else {
                        work_items.push(CodegenWorkItem::Skip);
                    }
                }
                DeclKind::Pipeline { name, params, body } => {
                    let pname = &src[name.0 as usize..name.0 as usize + name.1 as usize];
                    if let Some(&pipe_id) = sema.pipeline_map.get(pname) {
                        let mut batches = sema.pipelines[pipe_id as usize].batches.clone();
                        if batches.is_empty() {
                            if let crate::ast::FunctionBody::LazyTokens {
                                start_token,
                                token_count,
                            } = body
                            {
                                let mut scratch_arena = AstArena::new();
                                let start = start_token as usize;
                                let count = token_count as usize;
                                let slice = if start + count <= tokens.len() {
                                    &tokens[start..start + count]
                                } else {
                                    &tokens[start..]
                                };
                                let mut p = Parser::new(slice, src);
                                let body_stmts =
                                    p.parse_block_from_tokens(&mut scratch_arena, slice);
                                batches =
                                    sema.compute_pipeline_batches(&scratch_arena, src, body_stmts);
                            }
                        }
                        work_items.push(CodegenWorkItem::Pipeline {
                            pipe_id,
                            params,
                            batches,
                        });
                    } else {
                        work_items.push(CodegenWorkItem::Skip);
                    }
                }
                _ => {
                    work_items.push(CodegenWorkItem::Skip);
                }
            }
        }
        let work_items_ref = &work_items;

        struct ThreadOutput {
            code: Vec<u8>,
            relocs: Vec<crate::aarch64::ArmReloc>,
            sys_relocs: Vec<crate::aarch64::ArmReloc>,
            func_offsets: Vec<(u32, usize)>,
            sys_offsets: Vec<(u32, usize)>,
            errors: Vec<String>,
            string_arena: StringArena,
            asm_entries: Vec<crate::disasm::AsmEntry>,
            asm_text: String,
        }

        let next_chunk = std::sync::atomic::AtomicUsize::new(0);
        const STEAL_CHUNK: usize = 128;
        let mut thread_outputs: Vec<ThreadOutput> = Vec::with_capacity(num_threads);
        let arena_ref = self.arena;

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads);
            for _ in 0..num_threads {
                let handle = s.spawn(|| {
                    let mut local_arena = arena_ref.clone_for_body_worker();
                    let mut local_compiler = Arm64Compiler::new(&mut local_arena, src, sema)
                        .with_token_slice(tokens)
                        .with_asm_recording(self.record_asm);
                    let est_per_thread = work_items_ref.len() / num_threads + 64;
                    local_compiler.asm.code.reserve(est_per_thread * 140);
                    local_compiler.asm.relocs.reserve(est_per_thread * 4);
                    let mut func_offsets = Vec::with_capacity(est_per_thread);
                    let mut sys_offsets = Vec::with_capacity(est_per_thread / 8 + 4);
                    let mut errors = Vec::new();

                    loop {
                        let start_idx =
                            next_chunk.fetch_add(STEAL_CHUNK, std::sync::atomic::Ordering::Relaxed);
                        if start_idx >= work_items_ref.len() {
                            break;
                        }
                        let end_idx = (start_idx + STEAL_CHUNK).min(work_items_ref.len());

                        for i in start_idx..end_idx {
                            match &work_items_ref[i] {
                                CodegenWorkItem::Function {
                                    func_id,
                                    params,
                                    body,
                                } => {
                                    let func_id = *func_id;
                                    let params = *params;
                                    let cp = local_compiler.checkpoint();

                                    let body_stmts = match body {
                                        crate::ast::FunctionBody::Parsed(stmts) => *stmts,
                                        crate::ast::FunctionBody::LazyTokens {
                                            start_token,
                                            token_count,
                                        } => local_compiler
                                            .parse_lazy_tokens(*start_token, *token_count),
                                    };

                                    let func_off = local_compiler.asm.code.len();
                                    func_offsets.push((func_id, func_off));
                                    local_compiler.compile_function(func_id, params, body_stmts);
                                    if !local_compiler.errors.is_empty() {
                                        errors.extend(local_compiler.errors.drain(..));
                                    }

                                    local_compiler.restore(&cp);
                                }
                                CodegenWorkItem::Sys {
                                    sys_id,
                                    params,
                                    body,
                                    mask,
                                } => {
                                    let sys_id = *sys_id;
                                    let params = *params;
                                    let mask = *mask;
                                    let cp = local_compiler.checkpoint();
                                    let body_stmts = match body {
                                        crate::ast::FunctionBody::Parsed(stmts) => *stmts,
                                        crate::ast::FunctionBody::LazyTokens {
                                            start_token,
                                            token_count,
                                        } => local_compiler
                                            .parse_lazy_tokens(*start_token, *token_count),
                                    };

                                    let sys_off = local_compiler.asm.code.len();
                                    sys_offsets.push((sys_id, sys_off));
                                    local_compiler.compile_sys(
                                        sys_id,
                                        params,
                                        body_stmts,
                                        Some(mask),
                                    );
                                    if !local_compiler.errors.is_empty() {
                                        errors.extend(local_compiler.errors.drain(..));
                                    }

                                    local_compiler.restore(&cp);
                                }
                                CodegenWorkItem::Pipeline {
                                    pipe_id,
                                    params,
                                    batches,
                                } => {
                                    let pipe_id = *pipe_id;
                                    let params = *params;
                                    let pdef = &sema.pipelines[pipe_id as usize];
                                    let func_id = *sema.fn_map.get(&pdef.name).unwrap();
                                    let func_off = local_compiler.asm.code.len();
                                    func_offsets.push((func_id, func_off));
                                    local_compiler.compile_pipeline(pipe_id, params, batches);
                                    if !local_compiler.errors.is_empty() {
                                        errors.extend(local_compiler.errors.drain(..));
                                    }
                                }
                                CodegenWorkItem::Skip => {}
                            }
                        }
                    }

                    ThreadOutput {
                        code: local_compiler.asm.code,
                        relocs: local_compiler.asm.relocs,
                        sys_relocs: local_compiler.asm.sys_relocs,
                        func_offsets,
                        sys_offsets,
                        errors,
                        string_arena: local_compiler.string_arena,
                        asm_entries: local_compiler.asm.asm_entries,
                        asm_text: local_compiler.asm.asm_text,
                    }
                });
                handles.push(handle);
            }

            for handle in handles {
                if let Ok(out) = handle.join() {
                    thread_outputs.push(out);
                }
            }
        });

        let total_code_len: usize = thread_outputs.iter().map(|o| o.code.len()).sum();

        let mut base_offsets = Vec::with_capacity(thread_outputs.len());
        let mut curr_off = 0;
        for out in &thread_outputs {
            base_offsets.push(curr_off);
            curr_off += out.code.len();
        }

        let mut func_offsets = vec![None; self.sema.functions.len()];
        let mut sys_offsets = vec![None; self.sema.sys_funcs.len()];
        let mut total_errors = self.sema.errors.clone();
        total_errors.extend(std::mem::take(&mut self.errors));
        let mut total_string_arena = std::mem::take(&mut self.string_arena);
        let mut total_asm_entries = Vec::new();
        let mut total_asm_text = String::new();

        for (i, out) in thread_outputs.iter_mut().enumerate() {
            let base_offset = base_offsets[i];
            let base_text_len = total_asm_text.len() as u32;
            for &(fid, off) in &out.func_offsets {
                if (fid as usize) < func_offsets.len() {
                    func_offsets[fid as usize] = Some(base_offset + off);
                }
            }
            for &(sid, off) in &out.sys_offsets {
                if (sid as usize) < sys_offsets.len() {
                    sys_offsets[sid as usize] = Some(base_offset + off);
                }
            }
            for mut entry in out.asm_entries.drain(..) {
                entry.offset += base_offset;
                entry.operands_offset += base_text_len;
                if entry.comment_len > 0 {
                    entry.comment_offset += base_text_len;
                }
                total_asm_entries.push(entry);
            }
            total_asm_text.push_str(&out.asm_text);
            total_errors.extend(out.errors.clone());
            total_string_arena.merge(std::mem::take(&mut out.string_arena));
        }
        total_asm_entries.sort_by_key(|e| e.offset);

        let func_offsets_ref = &func_offsets;
        let sys_offsets_ref = &sys_offsets;
        let (total_code, jit) = if self.direct_jit {
            let mut jit_opt = crate::jit::JitEngine::allocate(total_code_len);
            if let Some(ref mut jit) = jit_opt {
                jit.begin_write();
                let dst_ptr = jit.write_ptr();
                for (i, out) in thread_outputs.iter().enumerate() {
                    let base = base_offsets[i];
                    unsafe {
                        let dst = dst_ptr.add(base);
                        std::ptr::copy_nonoverlapping(out.code.as_ptr(), dst, out.code.len());

                        for r in &out.relocs {
                            if let Some(&Some(target_off)) =
                                func_offsets_ref.get(r.symbol_id as usize)
                            {
                                let patch_off = r.patch_offset;
                                let diff = (target_off as i64) - ((base + patch_off) as i64);
                                let insn_ptr = dst.add(patch_off) as *mut u32;
                                let current_insn = insn_ptr.read_unaligned().to_le();
                                if (current_insn & 0x1F000000) == 0x10000000 {
                                    // adr Xd, <diff>
                                    let rd = current_insn & 0x1F;
                                    let imm21 = (diff as u32) & 0x1FFFFF;
                                    let insn = 0x10000000
                                        | ((imm21 & 3) << 29)
                                        | (((imm21 >> 2) & 0x7FFFF) << 5)
                                        | rd;
                                    insn_ptr.write_unaligned(insn.to_le());
                                } else {
                                    // bl <diff>
                                    let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
                                    let insn = 0x94000000 | imm26;
                                    insn_ptr.write_unaligned(insn.to_le());
                                }
                            }
                        }

                        for r in &out.sys_relocs {
                            if let Some(&Some(target_off)) =
                                sys_offsets_ref.get(r.symbol_id as usize)
                            {
                                let patch_off = r.patch_offset;
                                let diff = (target_off as i64) - ((base + patch_off) as i64);
                                let insn_ptr = dst.add(patch_off) as *mut u32;
                                let current_insn = u32::from_le(insn_ptr.read_unaligned());
                                if (current_insn & 0x1F000000) == 0x10000000 {
                                    let rd = current_insn & 0x1F;
                                    let imm21 = (diff as u32) & 0x1FFFFF;
                                    let insn = 0x10000000
                                        | ((imm21 & 3) << 29)
                                        | (((imm21 >> 2) & 0x7FFFF) << 5)
                                        | rd;
                                    insn_ptr.write_unaligned(insn.to_le());
                                } else {
                                    let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
                                    let insn = 0x94000000 | imm26;
                                    insn_ptr.write_unaligned(insn.to_le());
                                }
                            }
                        }
                    }
                }
                jit.end_write_and_protect(total_code_len);
            }
            (Vec::new(), jit_opt)
        } else {
            let mut total_code: Vec<u8> = Vec::with_capacity(total_code_len);
            unsafe {
                total_code.set_len(total_code_len);
            }
            let dst_ptr = total_code.as_mut_ptr() as usize;
            std::thread::scope(|s| {
                for (i, out) in thread_outputs.iter().enumerate() {
                    let base = base_offsets[i];
                    s.spawn(move || unsafe {
                        let dst = (dst_ptr as *mut u8).add(base);
                        std::ptr::copy_nonoverlapping(out.code.as_ptr(), dst, out.code.len());

                        for r in &out.relocs {
                            if let Some(&Some(target_off)) =
                                func_offsets_ref.get(r.symbol_id as usize)
                            {
                                let patch_off = r.patch_offset;
                                let diff = (target_off as i64) - ((base + patch_off) as i64);
                                let insn_ptr = dst.add(patch_off) as *mut u32;
                                let current_insn = insn_ptr.read_unaligned().to_le();
                                if (current_insn & 0x1F000000) == 0x10000000 {
                                    let rd = current_insn & 0x1F;
                                    let imm21 = (diff as u32) & 0x1FFFFF;
                                    let insn = 0x10000000
                                        | ((imm21 & 3) << 29)
                                        | (((imm21 >> 2) & 0x7FFFF) << 5)
                                        | rd;
                                    insn_ptr.write_unaligned(insn.to_le());
                                } else {
                                    let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
                                    let insn = 0x94000000 | imm26;
                                    insn_ptr.write_unaligned(insn.to_le());
                                }
                            }
                        }

                        for r in &out.sys_relocs {
                            if let Some(&Some(target_off)) =
                                sys_offsets_ref.get(r.symbol_id as usize)
                            {
                                let patch_off = r.patch_offset;
                                let diff = (target_off as i64) - ((base + patch_off) as i64);
                                let insn_ptr = dst.add(patch_off) as *mut u32;
                                let current_insn = u32::from_le(insn_ptr.read_unaligned());
                                if (current_insn & 0x1F000000) == 0x10000000 {
                                    let rd = current_insn & 0x1F;
                                    let imm21 = (diff as u32) & 0x1FFFFF;
                                    let insn = 0x10000000
                                        | ((imm21 & 3) << 29)
                                        | (((imm21 >> 2) & 0x7FFFF) << 5)
                                        | rd;
                                    insn_ptr.write_unaligned(insn.to_le());
                                } else {
                                    let imm26 = ((diff / 4) as u32) & 0x03FFFFFF;
                                    let insn = 0x94000000 | imm26;
                                    insn_ptr.write_unaligned(insn.to_le());
                                }
                            }
                        }
                    });
                }
            });
            (total_code, None)
        };

        let entry = self
            .sema
            .fn_map
            .get("main")
            .copied()
            .and_then(|id| func_offsets.get(id as usize).copied().flatten());
        let symbols = crate::compiler::build_symbols(
            self.sema,
            &func_offsets,
            &sys_offsets,
            total_code.len(),
        );

        CompiledModule {
            asm: Assembler {
                code: total_code,
                relocs: Vec::new(),
                sys_relocs: Vec::new(),
                labels: Vec::new(),
                asm_entries: total_asm_entries,
                asm_text: total_asm_text,
                record_asm: self.record_asm,
            },
            func_offsets,
            sys_offsets,
            entry_point: entry,
            errors: total_errors,
            jit,
            string_arena: total_string_arena,
            reflection_data: if self.reflection_enabled || self.sema.has_debug_calls {
                crate::reflection::NeoReflBuilder::build_from_sema(self.sema, None)
            } else {
                Vec::new()
            },
            symbols,
        }
    }

    fn compute_reachable_functions(&mut self, decls: List<DeclId>) -> FxHashSet<u32> {
        let mut reachable = FxHashSet::default();
        if let Some(&main_id) = self.sema.fn_map.get("main") {
            reachable.insert(main_id);
        } else {
            for (i, _) in self.sema.functions.iter().enumerate() {
                reachable.insert(i as u32);
            }
            return reachable;
        }

        let mut queue = std::collections::VecDeque::new();
        for &id in &reachable {
            queue.push_back(id);
        }

        let decl_slice = self.arena.decl_slice(decls);
        let mut fn_bodies: FxHashMap<u32, FunctionBody> = FxHashMap::default();
        for &did in decl_slice {
            if let DeclKind::Function {
                owner_type,
                name,
                body,
                ..
            } = self.arena.decls[did.0 as usize]
            {
                let fname = crate::sema::Sema::qualified_fn_name(self.src, owner_type, name);
                if let Some(&fid) = self.sema.fn_map.get(fname.as_ref()) {
                    fn_bodies.insert(fid, body);
                }
            }
        }

        while let Some(fid) = queue.pop_front() {
            if let Some(&body) = fn_bodies.get(&fid) {
                let cp = self.arena.checkpoint();
                let stmts = match body {
                    FunctionBody::Parsed(s) => s,
                    FunctionBody::LazyTokens {
                        start_token,
                        token_count,
                    } => self.parse_lazy_tokens(start_token, token_count),
                };
                let mut called_funcs = Vec::new();
                self.collect_calls_in_stmts(stmts, &mut called_funcs);
                for callee_name in called_funcs {
                    if let Some(&callee_id) = self.sema.fn_map.get(&callee_name) {
                        if reachable.insert(callee_id) {
                            queue.push_back(callee_id);
                        }
                    }
                }
                unsafe {
                    (&mut *self.arena_mut).restore(&cp);
                }
            }
        }
        reachable
    }

    fn collect_calls_in_stmts(&self, stmts: List<StmtId>, called: &mut Vec<String>) {
        for &s in self.arena.stmt_slice(stmts) {
            self.collect_calls_in_stmt(s, called);
        }
    }

    fn collect_calls_in_stmt(&self, stmt_id: StmtId, called: &mut Vec<String>) {
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { init, .. } => {
                if let Some(ie) = init {
                    self.collect_calls_in_expr(ie, called);
                }
            }
            StmtKind::Assign { value, .. } => {
                self.collect_calls_in_expr(value, called);
            }
            StmtKind::MultiAssign { values, .. } => {
                for &v in self.arena.expr_slice(values) {
                    self.collect_calls_in_expr(v, called);
                }
            }
            StmtKind::Return(expr_list) => {
                for &e in self.arena.expr_slice(expr_list) {
                    self.collect_calls_in_expr(e, called);
                }
            }
            StmtKind::Expr(e) | StmtKind::Defer(e) => {
                self.collect_calls_in_expr(e, called);
            }
            StmtKind::Scope { body }
            | StmtKind::Parallel { body }
            | StmtKind::Profile { body, .. } => {
                self.collect_calls_in_stmts(body, called);
            }
            StmtKind::With { target, body, .. } => {
                self.collect_calls_in_expr(target, called);
                let (recv_expr, enter_fname) = self.extract_scope_info(target);
                if let Some(exit_fid) = self.resolve_scope_exit(recv_expr, enter_fname) {
                    called.push(self.sema.functions[exit_fid as usize].name.clone());
                }
                self.collect_calls_in_stmts(body, called);
            }
            StmtKind::Loop {
                where_cond,
                body,
                range,
                ..
            } => {
                self.collect_calls_in_expr(range, called);
                if let Some(wc) = where_cond {
                    self.collect_calls_in_expr(wc, called);
                }
                self.collect_calls_in_stmts(body, called);
            }
            _ => {}
        }
    }

    fn collect_calls_in_expr(&self, expr_id: ExprId, called: &mut Vec<String>) {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return;
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Call(callee, args) => {
                if let ExprKind::Ident(cs, cl) = self.arena.exprs[callee.0 as usize] {
                    called.push(self.src[cs as usize..cs as usize + cl as usize].to_string());
                } else {
                    self.collect_calls_in_expr(callee, called);
                }
                for &a in self.arena.expr_slice(args) {
                    self.collect_calls_in_expr(a, called);
                }
            }
            ExprKind::Binary(_, lhs, rhs) => {
                self.collect_calls_in_expr(lhs, called);
                self.collect_calls_in_expr(rhs, called);
            }
            ExprKind::Unary(_, sub)
            | ExprKind::Spawn(sub)
            | ExprKind::FieldAccess(sub, _)
            | ExprKind::GenericInst(sub, _) => {
                self.collect_calls_in_expr(sub, called);
            }
            ExprKind::OrReturn {
                expr,
                error_override,
            } => {
                self.collect_calls_in_expr(expr, called);
                if let Some(oe) = error_override {
                    self.collect_calls_in_expr(oe, called);
                }
            }
            ExprKind::OrElse { expr, fallback } => {
                self.collect_calls_in_expr(expr, called);
                self.collect_calls_in_expr(fallback, called);
            }
            ExprKind::IndexAccess(base, idx) => {
                self.collect_calls_in_expr(base, called);
                self.collect_calls_in_expr(idx, called);
            }
            ExprKind::MethodCall(base, mspan, args) => {
                let mname = &self.src[mspan.0 as usize..mspan.0 as usize + mspan.1 as usize];
                if let ExprKind::Ident(s, l) = self.arena.exprs[base.0 as usize] {
                    let bname = &self.src[s as usize..s as usize + l as usize];
                    let qualified = format!("{}.{}", bname, mname);
                    if self.sema.fn_map.contains_key(&qualified) {
                        called.push(qualified);
                    }
                }
                if self.sema.fn_map.contains_key(mname) {
                    called.push(mname.to_string());
                }
                self.collect_calls_in_expr(base, called);
                for &a in self.arena.expr_slice(args) {
                    self.collect_calls_in_expr(a, called);
                }
            }
            ExprKind::If(c, then_b, else_b) | ExprKind::IfLet(_, c, then_b, else_b) => {
                self.collect_calls_in_expr(c, called);
                self.collect_calls_in_stmts(then_b, called);
                self.collect_calls_in_stmts(else_b, called);
            }
            _ => {}
        }
    }

    fn block_terminates(&self, stmts: List<StmtId>) -> bool {
        let slice = self.arena.stmt_slice(stmts);
        for &s in slice {
            match self.arena.stmts[s.0 as usize] {
                StmtKind::Return(_) | StmtKind::Break | StmtKind::Continue => return true,
                StmtKind::Expr(e) => {
                    if self.expr_terminates(e) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn expr_terminates(&self, expr_id: ExprId) -> bool {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return false;
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::If(_, then_b, else_b) => {
                let else_slice = self.arena.stmt_slice(else_b);
                if else_slice.is_empty() {
                    false
                } else {
                    self.block_terminates(then_b) && self.block_terminates(else_b)
                }
            }
            ExprKind::Match(_, arms) => {
                let arm_slice = self.arena.match_arm_slice(arms);
                if arm_slice.is_empty() {
                    return false;
                }
                arm_slice.iter().all(|arm| self.block_terminates(arm.body))
            }
            _ => false,
        }
    }

    #[inline(always)]
    fn is_function_leaf(&self, body: List<StmtId>) -> bool {
        if self.profiling_enabled && self.auto_profile_functions {
            return false;
        }
        !self.has_calls_in_stmts(body)
    }

    fn has_calls_in_stmts(&self, stmts: List<StmtId>) -> bool {
        for &s in self.arena.stmt_slice(stmts) {
            if self.has_calls_in_stmt(s) {
                return true;
            }
        }
        false
    }

    fn has_calls_in_stmt(&self, stmt_id: StmtId) -> bool {
        if (stmt_id.0 as usize) >= self.arena.stmts.len() {
            return false;
        }
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { init, .. } => init.map_or(false, |ie| self.has_calls_in_expr(ie)),
            StmtKind::Assign { value, .. } => self.has_calls_in_expr(value),
            StmtKind::MultiAssign { values, .. } => self
                .arena
                .expr_slice(values)
                .iter()
                .any(|&v| self.has_calls_in_expr(v)),
            StmtKind::Return(expr_list) => self
                .arena
                .expr_slice(expr_list)
                .iter()
                .any(|&e| self.has_calls_in_expr(e)),
            StmtKind::Expr(e) | StmtKind::Defer(e) => self.has_calls_in_expr(e),
            StmtKind::Scope { body } | StmtKind::Profile { body, .. } => {
                self.has_calls_in_stmts(body)
            }
            StmtKind::Parallel { .. } | StmtKind::ParallelLoop { .. } => true,
            StmtKind::With { target, body, .. } => {
                if self.has_calls_in_expr(target) {
                    return true;
                }
                let (recv_expr, enter_fname) = self.extract_scope_info(target);
                if self.resolve_scope_exit(recv_expr, enter_fname).is_some() {
                    return true;
                }
                self.has_calls_in_stmts(body)
            }
            StmtKind::Loop {
                where_cond,
                body,
                range,
                ..
            } => {
                if self.has_calls_in_expr(range) {
                    return true;
                }
                if let Some(wc) = where_cond {
                    if self.has_calls_in_expr(wc) {
                        return true;
                    }
                }
                self.has_calls_in_stmts(body)
            }
            _ => false,
        }
    }

    fn has_calls_in_expr(&self, expr_id: ExprId) -> bool {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return false;
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Call(..) | ExprKind::MethodCall(..) => true,
            ExprKind::Binary(_, lhs, rhs) => {
                self.has_calls_in_expr(lhs) || self.has_calls_in_expr(rhs)
            }
            ExprKind::Unary(_, sub)
            | ExprKind::Spawn(sub)
            | ExprKind::FieldAccess(sub, _)
            | ExprKind::GenericInst(sub, _) => self.has_calls_in_expr(sub),
            ExprKind::OrReturn {
                expr,
                error_override,
            } => {
                self.has_calls_in_expr(expr)
                    || error_override.map_or(false, |oe| self.has_calls_in_expr(oe))
            }
            ExprKind::OrElse { expr, fallback } => {
                self.has_calls_in_expr(expr) || self.has_calls_in_expr(fallback)
            }
            ExprKind::IndexAccess(base, idx) => {
                self.has_calls_in_expr(base) || self.has_calls_in_expr(idx)
            }
            ExprKind::If(c, then_b, else_b) | ExprKind::IfLet(_, c, then_b, else_b) => {
                self.has_calls_in_expr(c)
                    || self.has_calls_in_stmts(then_b)
                    || self.has_calls_in_stmts(else_b)
            }
            ExprKind::Match(scrutinee, arms) => {
                if self.has_calls_in_expr(scrutinee) {
                    return true;
                }
                for arm in self.arena.match_arm_slice(arms) {
                    if self.has_calls_in_stmts(arm.body) {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn is_pure_arithmetic_expr(&self, expr_id: ExprId) -> bool {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return false;
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Ident(..)
            | ExprKind::IntLit(..)
            | ExprKind::FloatLit(..)
            | ExprKind::BoolLit(..) => true,
            ExprKind::Binary(_, lhs, rhs) => {
                self.is_pure_arithmetic_expr(lhs) && self.is_pure_arithmetic_expr(rhs)
            }
            ExprKind::Unary(_, sub) => self.is_pure_arithmetic_expr(sub),
            _ => false,
        }
    }

    fn analyze_var_usage(&mut self, body: List<StmtId>) {
        self.var_use_counts.clear();
        self.loop_carried_vars.clear();
        self.reassigned_vars.clear();
        let mut loop_depth = 0;
        self.scan_stmts_usage(body, &mut loop_depth);
    }

    fn scan_stmts_usage(&mut self, stmts: List<StmtId>, loop_depth: &mut usize) {
        for &s in self.arena.stmt_slice(stmts) {
            self.scan_stmt_usage(s, loop_depth);
        }
    }

    fn scan_stmt_usage(&mut self, stmt_id: StmtId, loop_depth: &mut usize) {
        if (stmt_id.0 as usize) >= self.arena.stmts.len() {
            return;
        }
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { init, .. } => {
                if let Some(ie) = init {
                    self.scan_expr_usage(ie, loop_depth);
                }
            }
            StmtKind::Assign { target, op, value } => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[target.0 as usize] {
                    let vname = &self.src[s as usize..s as usize + l as usize];
                    self.reassigned_vars.insert(vname);
                    if op.is_some() {
                        *self.var_use_counts.entry(vname).or_insert(0) += 1;
                        if *loop_depth > 0 {
                            self.loop_carried_vars.insert(vname);
                        }
                    }
                } else {
                    self.scan_expr_usage(target, loop_depth);
                }
                self.scan_expr_usage(value, loop_depth);
            }
            StmtKind::MultiAssign { targets, values } => {
                for target in self.arena.multi_target_slice(targets) {
                    if !target.is_wildcard && target.name.1 > 0 {
                        let vname = &self.src[target.name.0 as usize
                            ..target.name.0 as usize + target.name.1 as usize];
                        self.reassigned_vars.insert(vname);
                    }
                }
                for &v in self.arena.expr_slice(values) {
                    self.scan_expr_usage(v, loop_depth);
                }
            }
            StmtKind::Return(expr_list) => {
                for &e in self.arena.expr_slice(expr_list) {
                    self.scan_expr_usage(e, loop_depth);
                }
            }
            StmtKind::Expr(e) | StmtKind::Defer(e) => {
                self.scan_expr_usage(e, loop_depth);
            }
            StmtKind::Loop {
                where_cond,
                body,
                range,
                ..
            }
            | StmtKind::ParallelLoop {
                where_cond,
                body,
                range,
                ..
            } => {
                *loop_depth += 1;
                self.scan_expr_usage(range, loop_depth);
                if let Some(wc) = where_cond {
                    self.scan_expr_usage(wc, loop_depth);
                }
                self.scan_stmts_usage(body, loop_depth);
                *loop_depth -= 1;
            }
            StmtKind::Scope { body }
            | StmtKind::Parallel { body }
            | StmtKind::Profile { body, .. } => {
                self.scan_stmts_usage(body, loop_depth);
            }
            StmtKind::With { target, body, .. } => {
                self.scan_expr_usage(target, loop_depth);
                let (recv, _) = self.extract_scope_info(target);
                if let Some(r) = recv {
                    self.scan_expr_usage(r, loop_depth);
                }
                self.scan_stmts_usage(body, loop_depth);
            }
            _ => {}
        }
    }

    fn scan_expr_usage(&mut self, expr_id: ExprId, loop_depth: &mut usize) {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return;
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Ident(s, l) => {
                let vname = &self.src[s as usize..s as usize + l as usize];
                *self.var_use_counts.entry(vname).or_insert(0) += 1;
                if *loop_depth > 0 {
                    self.loop_carried_vars.insert(vname);
                }
            }
            ExprKind::Path(spans) => {
                let slice = self.arena.span_slice(spans);
                if !slice.is_empty() {
                    let s0 = slice[0].0;
                    let l0 = slice[0].1;
                    let vname = &self.src[s0 as usize..s0 as usize + l0 as usize];
                    *self.var_use_counts.entry(vname).or_insert(0) += 1;
                    if *loop_depth > 0 {
                        self.loop_carried_vars.insert(vname);
                    }
                }
            }
            ExprKind::Binary(_, lhs, rhs) => {
                self.scan_expr_usage(lhs, loop_depth);
                self.scan_expr_usage(rhs, loop_depth);
            }
            ExprKind::Unary(_, sub)
            | ExprKind::Spawn(sub)
            | ExprKind::FieldAccess(sub, _)
            | ExprKind::GenericInst(sub, _)
            | ExprKind::Cast(sub, _) => {
                self.scan_expr_usage(sub, loop_depth);
            }
            ExprKind::OrReturn {
                expr,
                error_override,
            } => {
                self.scan_expr_usage(expr, loop_depth);
                if let Some(oe) = error_override {
                    self.scan_expr_usage(oe, loop_depth);
                }
            }
            ExprKind::OrElse { expr, fallback } => {
                self.scan_expr_usage(expr, loop_depth);
                self.scan_expr_usage(fallback, loop_depth);
            }
            ExprKind::IndexAccess(base, idx) => {
                self.scan_expr_usage(base, loop_depth);
                self.scan_expr_usage(idx, loop_depth);
            }
            ExprKind::Call(callee, args) => {
                self.scan_expr_usage(callee, loop_depth);
                for &a in self.arena.expr_slice(args) {
                    self.scan_expr_usage(a, loop_depth);
                }
            }
            ExprKind::NamedCall(callee, named_args) => {
                self.scan_expr_usage(callee, loop_depth);
                for na in self.arena.named_arg_slice(named_args) {
                    self.scan_expr_usage(na.value, loop_depth);
                }
            }
            ExprKind::MethodCall(base, _, args) => {
                self.scan_expr_usage(base, loop_depth);
                for &a in self.arena.expr_slice(args) {
                    self.scan_expr_usage(a, loop_depth);
                }
            }
            ExprKind::If(c, then_b, else_b) | ExprKind::IfLet(_, c, then_b, else_b) => {
                self.scan_expr_usage(c, loop_depth);
                self.scan_stmts_usage(then_b, loop_depth);
                self.scan_stmts_usage(else_b, loop_depth);
            }
            ExprKind::Match(scrutinee, arms) => {
                self.scan_expr_usage(scrutinee, loop_depth);
                for arm in self.arena.match_arm_slice(arms) {
                    self.scan_stmts_usage(arm.body, loop_depth);
                }
            }
            _ => {}
        }
    }

    #[inline(always)]
    fn alloc_var(&mut self) -> ArmVarLoc {
        if self.regalloc_mode == RegAllocMode::Baseline {
            self.reg_alloc.alloc_var_bounded(6)
        } else {
            self.reg_alloc.alloc_var()
        }
    }

    #[inline(always)]
    fn record_var_read(&mut self, vname: &str, loc: ArmVarLoc) {
        if self.var_use_counts.is_empty() {
            return;
        }
        if let Some(cnt) = self.var_use_counts.get_mut(vname) {
            if *cnt > 0 {
                *cnt -= 1;
                if *cnt == 0
                    && !self.loop_carried_vars.contains(vname)
                    && !self.reassigned_vars.contains(vname)
                    && self.scope_cleanups.is_empty()
                {
                    self.reg_alloc.free_var(loc);
                }
            }
        }
    }

    #[allow(dead_code)]
    fn count_vars_in_stmts(&self, stmts: List<StmtId>) -> usize {
        let mut names: [&'a str; 16] = [""; 16];
        let mut name_count = 0;
        let mut anon_count = 0;
        self.collect_vars_in_stmts(stmts, &mut names, &mut name_count, &mut anon_count);
        name_count + anon_count
    }

    fn count_total_vars(
        &self,
        params: List<Param>,
        set_params: &[crate::sema::SetParamDef],
        set_struct_bindings: &[crate::sema::SetStructBinding],
        body: List<StmtId>,
    ) -> (usize, usize) {
        let mut names: [&'a str; 16] = [""; 16];
        let mut name_count = 0;
        for p in self.arena.param_slice(params) {
            let pname = &self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
            add_unique_name(&mut names, &mut name_count, pname);
        }
        for sp in set_params {
            if sp.hidden_in_body {
                continue;
            }
            let sp_name = &self.src[sp.span.0 as usize..sp.span.0 as usize + sp.span.1 as usize];
            add_unique_name(&mut names, &mut name_count, sp_name);
        }
        for b in set_struct_bindings {
            let b_name = &self.src[b.span.0 as usize..b.span.0 as usize + b.span.1 as usize];
            add_unique_name(&mut names, &mut name_count, b_name);
        }
        let param_count = name_count;
        let mut anon_count = 0;
        self.collect_vars_in_stmts(body, &mut names, &mut name_count, &mut anon_count);
        let total = name_count + anon_count;
        let vars_in_body = total.saturating_sub(param_count);
        (vars_in_body, total)
    }

    fn collect_vars_in_stmts(
        &self,
        stmts: List<StmtId>,
        names: &mut [&'a str; 16],
        name_count: &mut usize,
        anon_count: &mut usize,
    ) {
        for &s in self.arena.stmt_slice(stmts) {
            self.collect_vars_in_stmt(s, names, name_count, anon_count);
        }
    }

    fn collect_vars_in_stmt(
        &self,
        stmt_id: StmtId,
        names: &mut [&'a str; 16],
        name_count: &mut usize,
        anon_count: &mut usize,
    ) {
        if (stmt_id.0 as usize) >= self.arena.stmts.len() {
            return;
        }
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { name, .. } => {
                let vname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                add_unique_name(names, name_count, vname);
            }
            StmtKind::Assign { target, .. } => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[target.0 as usize] {
                    let vname = &self.src[s as usize..s as usize + l as usize];
                    add_unique_name(names, name_count, vname);
                }
            }
            StmtKind::MultiAssign { targets, values } => {
                for target in self.arena.multi_target_slice(targets) {
                    if !target.is_wildcard && target.name.1 > 0 {
                        let vname = &self.src[target.name.0 as usize
                            ..target.name.0 as usize + target.name.1 as usize];
                        add_unique_name(names, name_count, vname);
                    }
                }
                for &v in self.arena.expr_slice(values) {
                    self.collect_vars_in_expr(v, names, name_count, anon_count);
                }
            }
            StmtKind::Scope { body }
            | StmtKind::Parallel { body }
            | StmtKind::Profile { body, .. } => {
                self.collect_vars_in_stmts(body, names, name_count, anon_count);
            }
            StmtKind::With { alias, body, .. } => {
                if let Some(a) = alias {
                    let aname = &self.src[a.0 as usize..a.0 as usize + a.1 as usize];
                    add_unique_name(names, name_count, aname);
                }
                self.collect_vars_in_stmts(body, names, name_count, anon_count);
            }
            StmtKind::Loop {
                var, body, range, ..
            }
            | StmtKind::ParallelLoop {
                var, body, range, ..
            } => {
                if var.1 > 0 {
                    let vname = &self.src[var.0 as usize..var.0 as usize + var.1 as usize];
                    add_unique_name(names, name_count, vname);
                    let loop_vars = match self.infer_expr_sem_type(range) {
                        Some(SemType::Slice(_)) => 3,
                        _ => 1,
                    };
                    *anon_count += loop_vars;
                }
                self.collect_vars_in_stmts(body, names, name_count, anon_count);
            }
            StmtKind::Expr(e) | StmtKind::Defer(e) => {
                self.collect_vars_in_expr(e, names, name_count, anon_count)
            }
            _ => {}
        }
    }

    fn collect_vars_in_expr(
        &self,
        expr_id: ExprId,
        names: &mut [&'a str; 16],
        name_count: &mut usize,
        anon_count: &mut usize,
    ) {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return;
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::If(_, then_b, else_b) => {
                self.collect_vars_in_stmts(then_b, names, name_count, anon_count);
                self.collect_vars_in_stmts(else_b, names, name_count, anon_count);
            }
            ExprKind::IfLet(pat, _, then_b, else_b) => {
                if let PatternKind::Ident(span) = self.arena.patterns[pat.0 as usize] {
                    let iname = &self.src[span.0 as usize..span.0 as usize + span.1 as usize];
                    add_unique_name(names, name_count, iname);
                } else {
                    *anon_count += 1;
                }
                self.collect_vars_in_stmts(then_b, names, name_count, anon_count);
                self.collect_vars_in_stmts(else_b, names, name_count, anon_count);
            }
            ExprKind::Match(_, arms) => {
                for arm in self.arena.match_arm_slice(arms) {
                    if let PatternKind::Ident(span) = self.arena.patterns[arm.pat.0 as usize] {
                        let iname = &self.src[span.0 as usize..span.0 as usize + span.1 as usize];
                        add_unique_name(names, name_count, iname);
                    } else {
                        *anon_count += 1;
                    }
                    self.collect_vars_in_stmts(arm.body, names, name_count, anon_count);
                }
            }
            _ => {}
        }
    }

    fn is_pure_leaf_candidate_rest(&self, func_id: u32, body: List<StmtId>) -> bool {
        if let Some(fdef) = self.sema.functions.get(func_id as usize) {
            match fdef.ret_type {
                SemType::I32
                | SemType::I64
                | SemType::U32
                | SemType::U64
                | SemType::U8
                | SemType::I8
                | SemType::I16
                | SemType::U16
                | SemType::F32
                | SemType::F64
                | SemType::Bool
                | SemType::Void => {}
                _ => return false,
            }
        } else {
            return false;
        }

        for &s in self.arena.stmt_slice(body) {
            if !self.is_pure_leaf_stmt(s) {
                return false;
            }
        }
        true
    }

    fn is_pure_leaf_stmt(&self, stmt_id: StmtId) -> bool {
        if (stmt_id.0 as usize) >= self.arena.stmts.len() {
            return false;
        }
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::Return(expr_list) => {
                let slice = self.arena.expr_slice(expr_list);
                slice.len() <= 1 && slice.iter().all(|&e| self.is_pure_leaf_expr(e))
            }
            StmtKind::Expr(e) => self.is_pure_leaf_expr(e),
            _ => false,
        }
    }

    fn is_pure_leaf_expr(&self, expr_id: ExprId) -> bool {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return false;
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(_)
            | ExprKind::FloatLit(_)
            | ExprKind::BoolLit(_)
            | ExprKind::Ident(..) => true,
            ExprKind::Binary(_, lhs, rhs) => {
                self.is_pure_leaf_expr(lhs) && self.is_pure_leaf_expr(rhs)
            }
            ExprKind::Unary(_, sub) => self.is_pure_leaf_expr(sub),
            ExprKind::If(c, then_b, else_b) => {
                self.is_pure_leaf_expr(c)
                    && self
                        .arena
                        .stmt_slice(then_b)
                        .iter()
                        .all(|&s| self.is_pure_leaf_stmt(s))
                    && self
                        .arena
                        .stmt_slice(else_b)
                        .iter()
                        .all(|&s| self.is_pure_leaf_stmt(s))
            }
            _ => false,
        }
    }

    fn can_compile_with_micro_ir(
        &self,
        func_id: u32,
        params: List<Param>,
        body: List<StmtId>,
    ) -> bool {
        if let Some(fdef) = self.sema.functions.get(func_id as usize) {
            if !fdef.set_params.is_empty() {
                return false;
            }
            if !matches!(
                fdef.ret_type,
                SemType::I32
                    | SemType::I64
                    | SemType::U32
                    | SemType::U64
                    | SemType::Bool
                    | SemType::Void
            ) {
                return false;
            }
            if fdef.ret_type != SemType::Void && !self.block_terminates(body) {
                return false;
            }
        }
        let param_slice = self.arena.param_slice(params);
        if param_slice.len() > 8 {
            return false;
        }
        for p in param_slice {
            let resolved = self.sema.resolve_ast_type(self.arena, self.src, p.ty);
            if !matches!(
                resolved,
                SemType::I32 | SemType::I64 | SemType::U32 | SemType::U64 | SemType::Bool
            ) {
                return false;
            }
        }
        self.can_stmts_lower_micro(body)
    }

    fn can_stmts_lower_micro(&self, body: List<StmtId>) -> bool {
        for &s in self.arena.stmt_slice(body) {
            if !self.can_stmt_lower_micro(s) {
                return false;
            }
        }
        true
    }

    fn can_stmt_lower_micro(&self, stmt_id: StmtId) -> bool {
        if (stmt_id.0 as usize) >= self.arena.stmts.len() {
            return false;
        }
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { init, ty, .. } => {
                if let Some(tid) = ty {
                    let resolved = self.sema.resolve_ast_type(self.arena, self.src, tid);
                    if !matches!(
                        resolved,
                        SemType::I32 | SemType::I64 | SemType::U32 | SemType::U64 | SemType::Bool
                    ) {
                        return false;
                    }
                }
                if let Some(ie) = init {
                    if !self.can_expr_lower_micro(ie) {
                        return false;
                    }
                }
                true
            }
            StmtKind::Assign { target, value, .. } => {
                if !matches!(self.arena.exprs[target.0 as usize], ExprKind::Ident(..)) {
                    return false;
                }
                self.can_expr_lower_micro(value)
            }
            StmtKind::Loop {
                var, range, body, ..
            } => {
                if var.1 > 0 {
                    return false;
                }
                self.can_cond_lower_micro(range) && self.can_stmts_lower_micro(body)
            }
            StmtKind::Return(value) => {
                let slice = self.arena.expr_slice(value);
                slice.len() <= 1 && slice.iter().all(|&v| self.can_expr_lower_micro(v))
            }
            StmtKind::Expr(e) => {
                if let ExprKind::If(cond, then_b, else_b) = self.arena.exprs[e.0 as usize] {
                    self.can_cond_lower_micro(cond)
                        && self.can_stmts_lower_micro(then_b)
                        && self.can_stmts_lower_micro(else_b)
                } else if let ExprKind::Call(..) = self.arena.exprs[e.0 as usize] {
                    self.can_expr_lower_micro(e)
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    fn can_cond_lower_micro(&self, cond_expr: ExprId) -> bool {
        if (cond_expr.0 as usize) >= self.arena.exprs.len() {
            return false;
        }
        match self.arena.exprs[cond_expr.0 as usize] {
            ExprKind::Binary(bop, lhs, rhs) => {
                matches!(
                    bop,
                    BinaryOp::Eq
                        | BinaryOp::NotEq
                        | BinaryOp::Lt
                        | BinaryOp::LtEq
                        | BinaryOp::Gt
                        | BinaryOp::GtEq
                ) && self.can_expr_lower_micro(lhs)
                    && self.can_expr_lower_micro(rhs)
            }
            ExprKind::Ident(..) => true,
            _ => false,
        }
    }

    fn can_expr_lower_micro(&self, expr_id: ExprId) -> bool {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return false;
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(_) | ExprKind::Ident(..) => true,
            ExprKind::Binary(op, lhs, rhs) => {
                matches!(
                    op,
                    BinaryOp::Add
                        | BinaryOp::Sub
                        | BinaryOp::Mul
                        | BinaryOp::Div
                        | BinaryOp::BitAnd
                        | BinaryOp::BitOr
                        | BinaryOp::BitXor
                        | BinaryOp::Shl
                        | BinaryOp::Shr
                ) && self.can_expr_lower_micro(lhs)
                    && self.can_expr_lower_micro(rhs)
            }
            ExprKind::Call(callee, args) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[callee.0 as usize] {
                    let fname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(&fid) = self.sema.fn_map.get(fname) {
                        let ret_ty = self.sema.functions[fid as usize].ret_type;
                        if !matches!(
                            ret_ty,
                            SemType::I32
                                | SemType::I64
                                | SemType::U32
                                | SemType::U64
                                | SemType::Bool
                                | SemType::Void
                        ) {
                            return false;
                        }
                        let actual_args = self.arena.expr_slice(args);
                        if actual_args.len() > 6 {
                            return false;
                        }
                        for (i, &a) in actual_args.iter().enumerate() {
                            if let Some(param_ty) =
                                self.sema.functions[fid as usize].params.get(i).map(|p| p.1)
                            {
                                if !matches!(
                                    param_ty,
                                    SemType::I32
                                        | SemType::I64
                                        | SemType::U32
                                        | SemType::U64
                                        | SemType::Bool
                                ) {
                                    return false;
                                }
                            }
                            if !self.can_expr_lower_micro(a) {
                                return false;
                            }
                        }
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    fn compile_function_via_micro_ir(
        &mut self,
        _func_id: u32,
        params: List<Param>,
        body: List<StmtId>,
    ) -> bool {
        let is_leaf = self.is_function_leaf(body);
        let mut mfunc = MicroFunction::new(is_leaf);
        let mut var_map: FxHashMap<&'a str, VReg> = FxHashMap::default();

        let param_slice = self.arena.param_slice(params);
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
        for (i, p) in param_slice.iter().enumerate() {
            let pname = &self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
            let v = mfunc.alloc_vreg(false);
            var_map.insert(pname, v);
            if i < param_regs.len() {
                mfunc.emit(MicroOpKind::Mov(v, VReg::Phys(param_regs[i])));
            }
        }

        for &s in self.arena.stmt_slice(body) {
            self.lower_stmt_to_micro(s, &mut mfunc, &mut var_map);
        }

        let mut alloc = MicroReverseRegAlloc::new(mfunc.num_vregs);
        alloc.run(&mfunc);
        alloc.optimize(&mut mfunc);

        let is_pure_leaf = mfunc.is_leaf && alloc.max_callee_pairs == 0 && !alloc.has_spills();
        if !is_pure_leaf {
            let patch_offset = self.asm.prologue_shrink_wrapped(alloc.max_callee_pairs);
            let aligned_stack = (alloc.total_stack_bytes + 15) & !15;
            self.asm.patch_stack_size(patch_offset, aligned_stack);
        }

        alloc.emit_arm64(&mfunc, &mut self.asm);

        if !self.block_terminates(body) {
            if is_pure_leaf {
                self.asm.ret();
            } else {
                self.asm.epilogue_shrink_wrapped(alloc.max_callee_pairs);
            }
        }

        true
    }

    fn lower_stmt_to_micro(
        &self,
        stmt_id: StmtId,
        mfunc: &mut MicroFunction,
        var_map: &mut FxHashMap<&'a str, VReg>,
    ) {
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { name, init, .. } => {
                let vname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                let v = if let Some(&existing) = var_map.get(vname) {
                    existing
                } else {
                    let new_v = mfunc.alloc_vreg(false);
                    var_map.insert(vname, new_v);
                    new_v
                };
                if let Some(init_expr) = init {
                    if let ExprKind::IntLit(val) = self.arena.exprs[init_expr.0 as usize] {
                        mfunc.emit(MicroOpKind::MovImm(v, val as i64));
                    } else {
                        let init_v = self.lower_expr_to_micro(init_expr, mfunc, var_map);
                        mfunc.emit(MicroOpKind::Mov(v, init_v));
                    }
                }
            }
            StmtKind::Assign { target, op, value } => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[target.0 as usize] {
                    let vname = &self.src[s as usize..s as usize + l as usize];
                    let tgt_v = if let Some(&v) = var_map.get(vname) {
                        v
                    } else {
                        let v = mfunc.alloc_vreg(false);
                        var_map.insert(vname, v);
                        v
                    };
                    if let Some(bop) = op {
                        let val_v = self.lower_expr_to_micro(value, mfunc, var_map);
                        let op_kind = self.micro_op_from_binop(bop, tgt_v, tgt_v, val_v);
                        mfunc.emit(op_kind);
                    } else if let ExprKind::IntLit(val) = self.arena.exprs[value.0 as usize] {
                        mfunc.emit(MicroOpKind::MovImm(tgt_v, val as i64));
                    } else {
                        let val_v = self.lower_expr_to_micro(value, mfunc, var_map);
                        mfunc.emit(MicroOpKind::Mov(tgt_v, val_v));
                    }
                }
            }
            StmtKind::Loop { range, body, .. } => {
                let body_lbl = mfunc.alloc_label();
                let test_lbl = mfunc.alloc_label();
                mfunc.emit(MicroOpKind::Jmp(test_lbl));
                mfunc.emit(MicroOpKind::Label(body_lbl));
                for &s in self.arena.stmt_slice(body) {
                    self.lower_stmt_to_micro(s, mfunc, var_map);
                }
                mfunc.emit(MicroOpKind::Label(test_lbl));
                self.lower_cond_to_micro(range, body_lbl, true, mfunc, var_map);
            }
            StmtKind::Return(value) => {
                let slice = self.arena.expr_slice(value);
                let ret_v = slice
                    .first()
                    .map(|&v| self.lower_expr_to_micro(v, mfunc, var_map));
                mfunc.emit(MicroOpKind::Ret(ret_v));
            }
            StmtKind::Expr(e) => {
                if let ExprKind::If(cond, then_b, else_b) = self.arena.exprs[e.0 as usize] {
                    let else_lbl = mfunc.alloc_label();
                    let end_lbl = mfunc.alloc_label();
                    self.lower_cond_to_micro(cond, else_lbl, false, mfunc, var_map);
                    for &s in self.arena.stmt_slice(then_b) {
                        self.lower_stmt_to_micro(s, mfunc, var_map);
                    }
                    let else_slice = self.arena.stmt_slice(else_b);
                    if !else_slice.is_empty() {
                        mfunc.emit(MicroOpKind::Jmp(end_lbl));
                        mfunc.emit(MicroOpKind::Label(else_lbl));
                        for &s in else_slice {
                            self.lower_stmt_to_micro(s, mfunc, var_map);
                        }
                        mfunc.emit(MicroOpKind::Label(end_lbl));
                    } else {
                        mfunc.emit(MicroOpKind::Label(else_lbl));
                    }
                } else {
                    let _ = self.lower_expr_to_micro(e, mfunc, var_map);
                }
            }
            _ => {}
        }
    }

    fn lower_cond_to_micro(
        &self,
        cond_expr: ExprId,
        target_lbl: u32,
        jump_if_true: bool,
        mfunc: &mut MicroFunction,
        var_map: &mut FxHashMap<&'a str, VReg>,
    ) {
        match self.arena.exprs[cond_expr.0 as usize] {
            ExprKind::Binary(bop, lhs, rhs) => {
                let (cond_true, cond_false) = match bop {
                    BinaryOp::Eq => (
                        crate::micro_ir::MicroCond::Eq,
                        crate::micro_ir::MicroCond::NotEq,
                    ),
                    BinaryOp::NotEq => (
                        crate::micro_ir::MicroCond::NotEq,
                        crate::micro_ir::MicroCond::Eq,
                    ),
                    BinaryOp::Lt => (
                        crate::micro_ir::MicroCond::Lt,
                        crate::micro_ir::MicroCond::GtEq,
                    ),
                    BinaryOp::LtEq => (
                        crate::micro_ir::MicroCond::LtEq,
                        crate::micro_ir::MicroCond::Gt,
                    ),
                    BinaryOp::Gt => (
                        crate::micro_ir::MicroCond::Gt,
                        crate::micro_ir::MicroCond::LtEq,
                    ),
                    BinaryOp::GtEq => (
                        crate::micro_ir::MicroCond::GtEq,
                        crate::micro_ir::MicroCond::Lt,
                    ),
                    _ => return,
                };
                let branch_cond = if jump_if_true { cond_true } else { cond_false };

                let l_v = self.lower_expr_to_micro(lhs, mfunc, var_map);
                if let ExprKind::IntLit(val) = self.arena.exprs[rhs.0 as usize] {
                    mfunc.emit(MicroOpKind::CmpImm(l_v, val as i64));
                } else {
                    let r_v = self.lower_expr_to_micro(rhs, mfunc, var_map);
                    mfunc.emit(MicroOpKind::Cmp(l_v, r_v));
                }
                mfunc.emit(MicroOpKind::Jcc(branch_cond, target_lbl));
            }
            ExprKind::Ident(s, l) => {
                let vname = &self.src[s as usize..s as usize + l as usize];
                if let Some(&v) = var_map.get(vname) {
                    mfunc.emit(MicroOpKind::CmpImm(v, 0));
                    let branch_cond = if jump_if_true {
                        crate::micro_ir::MicroCond::NotEq
                    } else {
                        crate::micro_ir::MicroCond::Eq
                    };
                    mfunc.emit(MicroOpKind::Jcc(branch_cond, target_lbl));
                }
            }
            _ => {}
        }
    }

    fn lower_expr_to_micro(
        &self,
        expr_id: ExprId,
        mfunc: &mut MicroFunction,
        var_map: &mut FxHashMap<&'a str, VReg>,
    ) -> VReg {
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(val) => {
                let v = mfunc.alloc_vreg(true);
                mfunc.emit(MicroOpKind::MovImm(v, val as i64));
                v
            }
            ExprKind::Ident(s, l) => {
                let vname = &self.src[s as usize..s as usize + l as usize];
                if let Some(&v) = var_map.get(vname) {
                    v
                } else {
                    mfunc.alloc_vreg(true)
                }
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let l_v = self.lower_expr_to_micro(lhs, mfunc, var_map);
                if let ExprKind::IntLit(val) = self.arena.exprs[rhs.0 as usize] {
                    let dst = mfunc.alloc_vreg(true);
                    match op {
                        BinaryOp::Add => {
                            mfunc.emit(MicroOpKind::AddImm(dst, l_v, val as i64));
                            return dst;
                        }
                        BinaryOp::Sub => {
                            mfunc.emit(MicroOpKind::SubImm(dst, l_v, val as i64));
                            return dst;
                        }
                        BinaryOp::BitAnd => {
                            mfunc.emit(MicroOpKind::BitAndImm(dst, l_v, val as u64));
                            return dst;
                        }
                        BinaryOp::Shr => {
                            mfunc.emit(MicroOpKind::LsrImm(dst, l_v, val as u32));
                            return dst;
                        }
                        _ => {}
                    }
                }
                let r_v = self.lower_expr_to_micro(rhs, mfunc, var_map);
                let dst = mfunc.alloc_vreg(true);
                let op_kind = self.micro_op_from_binop(op, dst, l_v, r_v);
                mfunc.emit(op_kind);
                dst
            }
            ExprKind::Call(callee, args) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[callee.0 as usize] {
                    let fname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(&fid) = self.sema.fn_map.get(fname) {
                        let actual_args = self.arena.expr_slice(args);
                        let mut arg_vregs = [VReg::Virt(0); 6];
                        let count = actual_args.len().min(6);
                        for i in 0..count {
                            arg_vregs[i] = self.lower_expr_to_micro(actual_args[i], mfunc, var_map);
                        }
                        let dst = mfunc.alloc_vreg(true);
                        mfunc.emit(MicroOpKind::Call(Box::new(MicroCallPayload {
                            func_id: fid,
                            args: arg_vregs,
                            num_args: count as u8,
                            dst: Some(dst),
                        })));
                        return dst;
                    }
                }
                mfunc.alloc_vreg(true)
            }
            _ => mfunc.alloc_vreg(true),
        }
    }

    fn micro_op_from_binop(&self, op: BinaryOp, dst: VReg, lhs: VReg, rhs: VReg) -> MicroOpKind {
        match op {
            BinaryOp::Add => MicroOpKind::Add(dst, lhs, rhs),
            BinaryOp::Sub => MicroOpKind::Sub(dst, lhs, rhs),
            BinaryOp::Mul => MicroOpKind::Mul(dst, lhs, rhs),
            BinaryOp::Div => MicroOpKind::SDiv(dst, lhs, rhs),
            BinaryOp::BitAnd => MicroOpKind::BitAnd(dst, lhs, rhs),
            BinaryOp::BitOr => MicroOpKind::BitOr(dst, lhs, rhs),
            BinaryOp::BitXor => MicroOpKind::BitXor(dst, lhs, rhs),
            BinaryOp::Shl => MicroOpKind::Lsl(dst, lhs, rhs),
            BinaryOp::Shr => MicroOpKind::Lsr(dst, lhs, rhs),
            _ => MicroOpKind::Add(dst, lhs, rhs),
        }
    }

    fn compile_function(&mut self, func_id: u32, params: List<Param>, body: List<StmtId>) {
        self.current_func_id = Some(func_id);
        let offset = self.asm.code.len();
        if self.parallel != Some(true) {
            if (func_id as usize) >= self.func_offsets.len() {
                self.func_offsets.resize(func_id as usize + 1, None);
            }
            self.func_offsets[func_id as usize] = Some(offset);
        }

        let param_slice = self.arena.param_slice(params);
        let fdef = &self.sema.functions[func_id as usize];
        let set_params = &fdef.set_params;
        let set_struct_bindings = &fdef.set_struct_bindings;
        let (vars_in_body, total_vars) =
            self.count_total_vars(params, set_params, set_struct_bindings, body);

        let should_use_micro_ir = match self.regalloc_mode {
            RegAllocMode::Arch2MicroIR => self.can_compile_with_micro_ir(func_id, params, body),
            RegAllocMode::Adaptive => {
                total_vars > 0
                    && total_vars <= crate::aarch64::ARM64_GP_REGISTER_POOL.len()
                    && self.can_compile_with_micro_ir(func_id, params, body)
            }
            _ => false,
        };

        if should_use_micro_ir {
            if self.compile_function_via_micro_ir(func_id, params, body) {
                return;
            }
        }

        self.var_map.clear();
        self.var_types.clear();
        self.var_states.clear();
        self.loop_stack.clear();
        self.scope_cleanups.clear();
        self.drop_flags.clear();
        self.scope_tasks.clear();
        self.reg_alloc.reset();
        self.scratch_top = 0;
        self.sret_slot = None;
        self.current_sret_buffer = None;

        let pool_size = if self.regalloc_mode == RegAllocMode::Baseline {
            6
        } else {
            crate::aarch64::ARM64_GP_REGISTER_POOL.len()
        };

        if self.regalloc_mode != RegAllocMode::Baseline && total_vars > pool_size {
            self.analyze_var_usage(body);
        } else {
            self.var_use_counts.clear();
            self.loop_carried_vars.clear();
            self.reassigned_vars.clear();
        }

        let func_span_id = if self.profiling_enabled && self.auto_profile_functions {
            let fname = self
                .sema
                .functions
                .get(func_id as usize)
                .map(|f| f.name.clone())
                .unwrap_or_else(|| format!("fn_{}", func_id));
            Some(
                crate::profiler::GLOBAL_REGISTRY.register(
                    fname,
                    self.file_name
                        .clone()
                        .unwrap_or_else(|| "unknown".to_string()),
                    0,
                    0,
                ),
            )
        } else {
            None
        };
        self.current_func_span_id = func_span_id;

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

        let is_pure_leaf = param_slice.is_empty()
            && set_params.is_empty()
            && vars_in_body == 0
            && self.is_function_leaf(body)
            && self.is_pure_leaf_candidate_rest(func_id, body);
        let plan = if is_pure_leaf {
            ArmFunctionFramePlan {
                is_leaf: true,
                num_pairs: 0,
                omit_frame_pointer: true,
                sub_sp_patch_offset: None,
            }
        } else {
            let used_callee_regs = total_vars.min(pool_size);
            let max_pairs = if self.regalloc_mode == RegAllocMode::Baseline {
                3
            } else {
                5
            };
            let num_pairs = ((used_callee_regs + 1) / 2).min(max_pairs) as u8;
            let patch_offset = self.asm.prologue_shrink_wrapped(num_pairs);
            ArmFunctionFramePlan {
                is_leaf: false,
                num_pairs,
                omit_frame_pointer: false,
                sub_sp_patch_offset: Some(patch_offset),
            }
        };
        self.current_frame_plan = Some(plan);

        if let Some(fdef) = self.sema.functions.get(func_id as usize) {
            if fdef.ret_types.len() > 8 {
                let slot = self.reg_alloc.alloc_stack_bytes(8);
                self.asm.mov_mem_reg(AReg::X29, -slot, AReg::X8);
                self.sret_slot = Some(slot);
            }
        }

        if is_pure_leaf {
            for (i, p) in param_slice.iter().enumerate() {
                let pname = &self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
                let reg = param_regs[i];
                self.var_map.insert(pname, ArmVarLoc::Register(reg));
                self.var_states
                    .insert(pname, (crate::sema::VarState::Init, 0));
                if let Some(fdef) = self.sema.functions.get(func_id as usize) {
                    if let Some(param_def) = fdef.params.get(i) {
                        self.var_types.insert(pname, param_def.1);
                    }
                }
            }
        } else {
            for (i, p) in param_slice.iter().enumerate() {
                let pname = &self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
                let param_ty = self
                    .sema
                    .functions
                    .get(func_id as usize)
                    .and_then(|f| f.params.get(i).map(|pd| pd.1));
                let is_simd = self.is_simd_type(param_ty);
                let loc = if is_simd {
                    let off = self.reg_alloc.alloc_stack_bytes(16);
                    ArmVarLoc::Stack(off)
                } else {
                    self.alloc_var()
                };
                self.var_map.insert(pname, loc);
                self.var_states
                    .insert(pname, (crate::sema::VarState::Init, 0));
                if let Some(ty) = param_ty {
                    self.var_types.insert(pname, ty);
                }

                if i < param_regs.len() {
                    if is_simd {
                        if let ArmVarLoc::Stack(off) = loc {
                            self.asm.neon_load_128_offset(0, param_regs[i], 0);
                            self.asm.neon_store_128_offset(0, AReg::X29, -off);
                        }
                    } else {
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
                } else {
                    // Stack parameter passed by caller at [X29 + 16 + (i - 8) * 8]
                    let caller_arg_off = 16 + ((i - param_regs.len()) as i32 * 8);
                    self.asm.mov_reg_mem(AReg::X10, AReg::X29, caller_arg_off);
                    if is_simd {
                        if let ArmVarLoc::Stack(off) = loc {
                            self.asm.neon_load_128_offset(0, AReg::X10, 0);
                            self.asm.neon_store_128_offset(0, AReg::X29, -off);
                        }
                    } else {
                        match loc {
                            ArmVarLoc::Register(r) => {
                                self.asm.mov_reg_reg(r, AReg::X10);
                            }
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10);
                            }
                        }
                    }
                }
            }

            if !set_params.is_empty() {
                let cfg_reg = if param_slice.len() < param_regs.len() {
                    param_regs[param_slice.len()]
                } else {
                    let caller_arg_off = 16 + ((param_slice.len() - param_regs.len()) as i32 * 8);
                    self.asm.mov_reg_mem(AReg::X10, AReg::X29, caller_arg_off);
                    AReg::X10
                };
                if cfg_reg != AReg::X16 {
                    self.asm.mov_reg_reg(AReg::X16, cfg_reg);
                }
                let cfg_base = AReg::X16;
                for sp in set_params {
                    if sp.hidden_in_body {
                        continue;
                    }
                    let loc = self.alloc_var();
                    let sp_name =
                        &self.src[sp.span.0 as usize..sp.span.0 as usize + sp.span.1 as usize];
                    self.var_map.insert(sp_name, loc);
                    self.var_types.insert(sp_name, sp.ty);
                    match loc {
                        ArmVarLoc::Register(r) => {
                            self.asm.mov_reg_mem(r, cfg_base, sp.offset as i32);
                        }
                        ArmVarLoc::Stack(off) => {
                            self.asm.mov_reg_mem(AReg::X9, cfg_base, sp.offset as i32);
                            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X9);
                        }
                    }
                }
                let bindings = set_struct_bindings.clone();
                let set_params_owned = set_params.clone();
                for binding in &bindings {
                    let sdef = &self.sema.structs[binding.struct_id as usize];
                    let struct_size = (sdef.total_size.max(8) + 15) as u32;
                    let struct_off = self.reg_alloc.alloc_stack_bytes(struct_size);
                    let fields_info: Vec<(i32, SemType, usize)> = sdef
                        .fields
                        .iter()
                        .map(|f| (f.offset as i32, f.ty, f.ty.size_bytes(self.sema)))
                        .collect();
                    for (fi, (foff, fty, fsize)) in fields_info.into_iter().enumerate() {
                        if let Some(sp) = set_params_owned.get(binding.first_param_idx + fi) {
                            self.asm.mov_reg_mem(AReg::X9, cfg_base, sp.offset as i32);
                            self.asm.lea_reg_mem(AReg::X10, AReg::X29, -struct_off);
                            self.emit_store_struct_field(AReg::X10, foff, fty, fsize, AReg::X9);
                        }
                    }
                    let loc = self.alloc_var();
                    let alias_name = &self.src[binding.span.0 as usize
                        ..binding.span.0 as usize + binding.span.1 as usize];
                    self.var_map.insert(alias_name, loc);
                    self.var_types
                        .insert(alias_name, SemType::Struct(binding.struct_id));
                    self.var_states
                        .insert(alias_name, (crate::sema::VarState::Init, 0));
                    match loc {
                        ArmVarLoc::Register(r) => {
                            self.asm.lea_reg_mem(r, AReg::X29, -struct_off);
                        }
                        ArmVarLoc::Stack(off) => {
                            self.asm.lea_reg_mem(AReg::X9, AReg::X29, -struct_off);
                            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X9);
                        }
                    }
                }
            }
        }

        if let Some(span_id) = self.current_func_span_id {
            let enter_addr = self.get_host_symbol("neolang_profile_enter").unwrap_or(0);
            self.asm.mov_reg_imm64(AReg::X0, span_id as u64);
            self.asm.mov_reg_imm64(AReg::X11, enter_addr as u64);
            self.asm.call_reg(AReg::X11);
        }

        let stmts = self.arena.stmt_slice(body);
        let returned = self.block_terminates(body);
        for &s in stmts {
            self.compile_stmt(s);
        }

        if !returned {
            let ret_ty = self
                .current_func_id
                .and_then(|fid| self.sema.functions.get(fid as usize))
                .map(|f| f.ret_type);
            let is_two_word = ret_ty.map_or(false, |t| self.sema.is_two_word_type(t));
            if !self.scope_cleanups.is_empty() {
                self.asm.push_reg(AReg::X0);
                if is_two_word {
                    self.asm.push_reg(AReg::X1);
                }
                for cleanup in self.scope_cleanups.clone().iter().rev() {
                    self.emit_cleanup(cleanup);
                }
                if is_two_word {
                    self.asm.pop_reg(AReg::X1);
                }
                self.asm.pop_reg(AReg::X0);
            }
            if is_two_word {
                self.asm.mov_reg_mem(AReg::X1, AReg::X0, 8);
                self.asm.mov_reg_mem(AReg::X0, AReg::X0, 0);
            } else if ret_ty == Some(SemType::Void) || ret_ty.is_none() {
                self.asm.mov_reg_imm64(AReg::X0, 0);
            }
            if let Some(span_id) = self.current_func_span_id {
                let exit_addr = self.get_host_symbol("neolang_profile_exit").unwrap_or(0);
                self.asm.push_reg(AReg::X0);
                if is_two_word {
                    self.asm.push_reg(AReg::X1);
                }
                self.asm.mov_reg_imm64(AReg::X0, span_id as u64);
                self.asm.mov_reg_imm64(AReg::X11, exit_addr as u64);
                self.asm.call_reg(AReg::X11);
                if is_two_word {
                    self.asm.pop_reg(AReg::X1);
                }
                self.asm.pop_reg(AReg::X0);
            }
            self.emit_epilogue();
        }

        if let Some(plan) = self.current_frame_plan {
            if let Some(patch_offset) = plan.sub_sp_patch_offset {
                let aligned = (self.reg_alloc.total_stack_bytes() + 15) & !15;
                self.asm.patch_stack_size(patch_offset, aligned);
            }
        }
        self.current_frame_plan = None;
        self.current_func_span_id = None;
    }

    fn emit_epilogue(&mut self) {
        if let Some(plan) = self.current_frame_plan {
            if plan.omit_frame_pointer {
                self.asm.ret();
                return;
            }
            self.asm.epilogue_shrink_wrapped(plan.num_pairs);
        } else {
            self.asm.epilogue(16384);
        }
    }

    fn compile_sys(
        &mut self,
        sys_id: u32,
        params: List<Param>,
        body: List<StmtId>,
        opt_mask: Option<TableAccessMask>,
    ) {
        let offset = self.asm.code.len();
        if self.parallel != Some(true) {
            if (sys_id as usize) >= self.sys_offsets.len() {
                self.sys_offsets.resize(sys_id as usize + 1, None);
            }
            self.sys_offsets[sys_id as usize] = Some(offset);
        }

        self.asm.prologue(512);

        let sys_def = &self.sema.sys_funcs[sys_id as usize];
        let is_int_table = self
            .sema
            .tables
            .get(sys_def.table_id as usize)
            .map(|t| {
                t.columns
                    .iter()
                    .all(|c| matches!(c.ty, SemType::I32 | SemType::U32))
            })
            .unwrap_or(false);

        let param_slice = self.arena.param_slice(params);
        let mut scalar_neon = FxHashMap::default();
        let mut scalar_stack_map = FxHashMap::default();
        let scalar_in_regs = [AReg::X1, AReg::X2, AReg::X3, AReg::X4, AReg::X5];

        for (i, p) in param_slice.iter().skip(1).enumerate() {
            let pname =
                self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize].to_string();
            let neon_idx = (i + 1) as u8;
            let stack_off = 56 + 16 + (i as i32) * 8;
            scalar_stack_map.insert(pname.clone(), stack_off);
            if i < scalar_in_regs.len() {
                self.asm
                    .mov_mem_reg(AReg::X29, -stack_off, scalar_in_regs[i]);
                self.asm.neon_dup_scalar(neon_idx, scalar_in_regs[i]);
                scalar_neon.insert(pname, neon_idx);
            }
        }

        self.asm.mov_reg_mem(AReg::X1, AReg::X0, 32);
        self.asm.mov_mem_reg(AReg::X29, -64, AReg::X1);

        let mut loop_count_expr = None;
        for &sid in self.arena.stmt_slice(body) {
            if let StmtKind::Loop { range, .. } | StmtKind::ParallelLoop { range, .. } =
                self.arena.stmts[sid.0 as usize]
            {
                if (range.0 as usize) < self.arena.exprs.len() {
                    if let ExprKind::Binary(BinaryOp::Range, _start, end_expr) =
                        self.arena.exprs[range.0 as usize]
                    {
                        loop_count_expr = Some(end_expr);
                        break;
                    }
                }
            }
        }

        if let Some(end_expr) = loop_count_expr {
            self.asm.push_reg(AReg::X1);
            let count_reg = self.compile_expr(end_expr);
            self.asm.mov_mem_reg(AReg::X29, -56, count_reg);
            self.asm.pop_reg(AReg::X1);
        } else {
            self.asm.mov_reg_mem32(AReg::X10, AReg::X0, 0);
            self.asm.mov_mem_reg(AReg::X29, -56, AReg::X10);
        }

        let mask_def = opt_mask.unwrap_or(sys_def.access_mask);
        let mask = mask_def.read_mask | mask_def.write_mask;
        let mut used_cols: Vec<u8> = Vec::new();
        for bit in 0..64 {
            if (mask & (1u64 << bit)) != 0 {
                used_cols.push(bit as u8);
            }
        }

        let gp_pool = [
            AReg::X19,
            AReg::X20,
            AReg::X21,
            AReg::X22,
            AReg::X23,
            AReg::X24,
        ];
        let mut col_reg_map: FxHashMap<u8, AReg> = FxHashMap::default();
        for (i, &col_bit) in used_cols.iter().enumerate() {
            if i < gp_pool.len() {
                let r = gp_pool[i];
                col_reg_map.insert(col_bit, r);
                self.asm.mov_reg_mem(r, AReg::X1, (col_bit as i32) * 8);
            }
        }

        self.asm.mov_reg_imm64(AReg::X12, 0);
        self.asm.mov_reg_imm64(AReg::X13, 0);

        self.asm.mov_reg_mem(AReg::X10, AReg::X29, -56);
        self.asm.cmp_reg_imm32(AReg::X10, 4);
        let jb_to_scalar = self.asm.code.len();
        self.asm.jcc_rel32(ArmCond::Lt, 0);

        self.asm.sub_reg_imm(AReg::X10, AReg::X10, 4);
        self.asm.mov_mem_reg(AReg::X29, -40, AReg::X10);

        let vec_loop_start = self.asm.code.len();
        self.asm.mov_reg_mem(AReg::X10, AReg::X29, -40);
        self.asm.cmp_reg_reg(AReg::X12, AReg::X10);
        let ja_to_scalar = self.asm.code.len();
        self.asm.jcc_rel32(ArmCond::Gt, 0);

        let mut local_neon: FxHashMap<String, u8> = FxHashMap::default();
        let mut next_local_reg = 8u8;

        for &sid in self.arena.stmt_slice(body) {
            if let StmtKind::Loop {
                where_cond,
                body: lbody,
                ..
            }
            | StmtKind::ParallelLoop {
                where_cond,
                body: lbody,
                ..
            } = self.arena.stmts[sid.0 as usize]
            {
                let mask_v = if let Some(wc) = where_cond {
                    let m = self.compile_sys_expr(
                        wc,
                        &sys_def.table_param,
                        &col_reg_map,
                        &scalar_neon,
                        &local_neon,
                        0,
                        is_int_table,
                    );
                    self.asm.neon_zero(0);
                    self.asm.neon_fcmgt(31, m, 0);
                    Some(31u8)
                } else {
                    None
                };

                for &lsid in self.arena.stmt_slice(lbody) {
                    if let StmtKind::Assign { target, op, value } =
                        self.arena.stmts[lsid.0 as usize]
                    {
                        if let Some(tgt_bit) = self.sema.extract_table_column(
                            self.arena,
                            self.src,
                            &sys_def.table_param,
                            target,
                        ) {
                            let res_v = self.compile_sys_expr(
                                value,
                                &sys_def.table_param,
                                &col_reg_map,
                                &scalar_neon,
                                &local_neon,
                                0,
                                is_int_table,
                            );
                            let tgt_reg = if let Some(&r) = col_reg_map.get(&tgt_bit) {
                                r
                            } else {
                                self.asm.mov_reg_mem(AReg::X1, AReg::X29, -64);
                                self.asm
                                    .mov_reg_mem(AReg::X10, AReg::X1, (tgt_bit as i32) * 8);
                                AReg::X10
                            };
                            match op {
                                Some(BinaryOp::Add) => {
                                    self.asm.neon_load_128_indexed(2, tgt_reg, AReg::X13);
                                    if is_int_table {
                                        self.asm.neon_add_i32(7, 2, res_v);
                                    } else {
                                        self.asm.neon_fadd(7, 2, res_v);
                                    }
                                    if let Some(mask) = mask_v {
                                        self.asm.neon_mov(30, mask);
                                        self.asm.neon_bsl(30, 7, 2);
                                        self.asm.neon_store_128_indexed(30, tgt_reg, AReg::X13);
                                    } else {
                                        self.asm.neon_store_128_indexed(7, tgt_reg, AReg::X13);
                                    }
                                }
                                Some(BinaryOp::Sub) => {
                                    self.asm.neon_load_128_indexed(2, tgt_reg, AReg::X13);
                                    if is_int_table {
                                        self.asm.neon_sub_i32(7, 2, res_v);
                                    } else {
                                        self.asm.neon_fsub(7, 2, res_v);
                                    }
                                    if let Some(mask) = mask_v {
                                        self.asm.neon_mov(30, mask);
                                        self.asm.neon_bsl(30, 7, 2);
                                        self.asm.neon_store_128_indexed(30, tgt_reg, AReg::X13);
                                    } else {
                                        self.asm.neon_store_128_indexed(7, tgt_reg, AReg::X13);
                                    }
                                }
                                Some(BinaryOp::Mul) => {
                                    self.asm.neon_load_128_indexed(2, tgt_reg, AReg::X13);
                                    if is_int_table {
                                        self.asm.neon_mul_i32(7, 2, res_v);
                                    } else {
                                        self.asm.neon_fmul(7, 2, res_v);
                                    }
                                    if let Some(mask) = mask_v {
                                        self.asm.neon_mov(30, mask);
                                        self.asm.neon_bsl(30, 7, 2);
                                        self.asm.neon_store_128_indexed(30, tgt_reg, AReg::X13);
                                    } else {
                                        self.asm.neon_store_128_indexed(7, tgt_reg, AReg::X13);
                                    }
                                }
                                None => {
                                    if let Some(mask) = mask_v {
                                        self.asm.neon_load_128_indexed(2, tgt_reg, AReg::X13);
                                        self.asm.neon_mov(30, mask);
                                        self.asm.neon_bsl(30, res_v, 2);
                                        self.asm.neon_store_128_indexed(30, tgt_reg, AReg::X13);
                                    } else {
                                        self.asm.neon_store_128_indexed(res_v, tgt_reg, AReg::X13);
                                    }
                                }
                                _ => {}
                            }
                        } else if let ExprKind::Ident(s, l) = self.arena.exprs[target.0 as usize] {
                            let vname = self.src[s as usize..s as usize + l as usize].to_string();
                            let res_v = self.compile_sys_expr(
                                value,
                                &sys_def.table_param,
                                &col_reg_map,
                                &scalar_neon,
                                &local_neon,
                                0,
                                is_int_table,
                            );
                            let loc_reg = if let Some(&r) = local_neon.get(&vname) {
                                r
                            } else if next_local_reg <= 15 {
                                let r = next_local_reg;
                                next_local_reg += 1;
                                local_neon.insert(vname, r);
                                r
                            } else {
                                res_v
                            };
                            if loc_reg != res_v {
                                self.asm.neon_mov(loc_reg, res_v);
                            }
                        }
                    }
                }
            }
        }

        self.asm.mov_reg_imm64(AReg::X9, 4);
        self.asm.add_reg_reg(AReg::X12, AReg::X9);
        self.asm.mov_reg_imm64(AReg::X9, 16);
        self.asm.add_reg_reg(AReg::X13, AReg::X9);

        let back_diff = (vec_loop_start as i64) - (self.asm.code.len() as i64);
        self.asm.jmp_rel32(back_diff as i32);

        let scalar_loop_start = self.asm.code.len();
        self.asm
            .patch_b_cond(jb_to_scalar, scalar_loop_start, ArmCond::Lt);
        self.asm
            .patch_b_cond(ja_to_scalar, scalar_loop_start, ArmCond::Gt);

        self.asm.mov_reg_mem(AReg::X10, AReg::X29, -56);
        self.asm.cmp_reg_reg(AReg::X12, AReg::X10);
        let bge_offset = self.asm.code.len();
        self.asm.jcc_rel32(ArmCond::Ge, 0);

        let mut local_scalar_map: FxHashMap<String, i32> = FxHashMap::default();
        let mut next_local_slot = 128i32;

        for &sid in self.arena.stmt_slice(body) {
            if let StmtKind::Loop {
                where_cond,
                body: lbody,
                ..
            }
            | StmtKind::ParallelLoop {
                where_cond,
                body: lbody,
                ..
            } = self.arena.stmts[sid.0 as usize]
            {
                let skip_label = if let Some(wc) = where_cond {
                    if is_int_table {
                        let cond_reg = self.compile_sys_scalar_int(
                            wc,
                            &sys_def.table_param,
                            &col_reg_map,
                            &scalar_stack_map,
                            &local_scalar_map,
                            0,
                        );
                        self.asm.cmp_reg_imm32(cond_reg, 0);
                        let skip = self.asm.code.len();
                        self.asm.jcc_rel32(ArmCond::Eq, 0);
                        Some(skip)
                    } else {
                        let cond_s = self.compile_sys_scalar_float(
                            wc,
                            &sys_def.table_param,
                            &col_reg_map,
                            &scalar_stack_map,
                            &local_scalar_map,
                            0,
                        );
                        self.asm.fmov_w_s(AReg::X10, cond_s);
                        self.asm.cmp_reg_imm32(AReg::X10, 0);
                        let skip = self.asm.code.len();
                        self.asm.jcc_rel32(ArmCond::Eq, 0);
                        Some(skip)
                    }
                } else {
                    None
                };

                for &lsid in self.arena.stmt_slice(lbody) {
                    if let StmtKind::Assign { target, op, value } =
                        self.arena.stmts[lsid.0 as usize]
                    {
                        if let Some(tgt_bit) = self.sema.extract_table_column(
                            self.arena,
                            self.src,
                            &sys_def.table_param,
                            target,
                        ) {
                            if is_int_table {
                                let res_reg = self.compile_sys_scalar_int(
                                    value,
                                    &sys_def.table_param,
                                    &col_reg_map,
                                    &scalar_stack_map,
                                    &local_scalar_map,
                                    0,
                                );
                                let tgt_reg = if let Some(&r) = col_reg_map.get(&tgt_bit) {
                                    r
                                } else {
                                    self.asm.mov_reg_mem(AReg::X1, AReg::X29, -64);
                                    self.asm
                                        .mov_reg_mem(AReg::X10, AReg::X1, (tgt_bit as i32) * 8);
                                    AReg::X10
                                };
                                match op {
                                    Some(BinaryOp::Add) => {
                                        self.asm.mov_reg_mem32_indexed(
                                            AReg::X14,
                                            tgt_reg,
                                            AReg::X13,
                                        );
                                        self.asm.add_reg_reg(AReg::X14, res_reg);
                                        self.asm.mov_mem32_reg_indexed(
                                            tgt_reg,
                                            AReg::X13,
                                            AReg::X14,
                                        );
                                    }
                                    Some(BinaryOp::Sub) => {
                                        self.asm.mov_reg_mem32_indexed(
                                            AReg::X14,
                                            tgt_reg,
                                            AReg::X13,
                                        );
                                        self.asm.sub_reg_reg(AReg::X14, res_reg);
                                        self.asm.mov_mem32_reg_indexed(
                                            tgt_reg,
                                            AReg::X13,
                                            AReg::X14,
                                        );
                                    }
                                    Some(BinaryOp::Mul) => {
                                        self.asm.mov_reg_mem32_indexed(
                                            AReg::X14,
                                            tgt_reg,
                                            AReg::X13,
                                        );
                                        self.asm.imul_reg_reg(AReg::X14, res_reg);
                                        self.asm.mov_mem32_reg_indexed(
                                            tgt_reg,
                                            AReg::X13,
                                            AReg::X14,
                                        );
                                    }
                                    None => {
                                        self.asm.mov_mem32_reg_indexed(tgt_reg, AReg::X13, res_reg);
                                    }
                                    _ => {}
                                }
                            } else {
                                let res_s = self.compile_sys_scalar_float(
                                    value,
                                    &sys_def.table_param,
                                    &col_reg_map,
                                    &scalar_stack_map,
                                    &local_scalar_map,
                                    0,
                                );
                                let tgt_reg = if let Some(&r) = col_reg_map.get(&tgt_bit) {
                                    r
                                } else {
                                    self.asm.mov_reg_mem(AReg::X1, AReg::X29, -64);
                                    self.asm
                                        .mov_reg_mem(AReg::X10, AReg::X1, (tgt_bit as i32) * 8);
                                    AReg::X10
                                };
                                match op {
                                    Some(BinaryOp::Add) => {
                                        self.asm.neon_load_32_indexed(1, tgt_reg, AReg::X13);
                                        self.asm.fadd_s(1, 1, res_s);
                                        self.asm.neon_store_32_indexed(1, tgt_reg, AReg::X13);
                                    }
                                    Some(BinaryOp::Sub) => {
                                        self.asm.neon_load_32_indexed(1, tgt_reg, AReg::X13);
                                        self.asm.fsub_s(1, 1, res_s);
                                        self.asm.neon_store_32_indexed(1, tgt_reg, AReg::X13);
                                    }
                                    Some(BinaryOp::Mul) => {
                                        self.asm.neon_load_32_indexed(1, tgt_reg, AReg::X13);
                                        self.asm.fmul_s(1, 1, res_s);
                                        self.asm.neon_store_32_indexed(1, tgt_reg, AReg::X13);
                                    }
                                    None => {
                                        self.asm.neon_store_32_indexed(res_s, tgt_reg, AReg::X13);
                                    }
                                    _ => {}
                                }
                            }
                        } else if let ExprKind::Ident(s, l) = self.arena.exprs[target.0 as usize] {
                            let vname = self.src[s as usize..s as usize + l as usize].to_string();
                            let slot = if let Some(&sl) = local_scalar_map.get(&vname) {
                                sl
                            } else {
                                let sl = next_local_slot;
                                next_local_slot += 8;
                                local_scalar_map.insert(vname, sl);
                                sl
                            };
                            if is_int_table {
                                let res = self.compile_sys_scalar_int(
                                    value,
                                    &sys_def.table_param,
                                    &col_reg_map,
                                    &scalar_stack_map,
                                    &local_scalar_map,
                                    0,
                                );
                                self.asm.mov_mem_reg32(AReg::X29, -slot, res);
                            } else {
                                let res = self.compile_sys_scalar_float(
                                    value,
                                    &sys_def.table_param,
                                    &col_reg_map,
                                    &scalar_stack_map,
                                    &local_scalar_map,
                                    0,
                                );
                                self.asm.fmov_w_s(AReg::X9, res);
                                self.asm.mov_mem_reg32(AReg::X29, -slot, AReg::X9);
                            }
                        }
                    }
                }

                if let Some(skip) = skip_label {
                    let target = self.asm.code.len();
                    self.asm.patch_b_cond(skip, target, ArmCond::Eq);
                }
            }
        }

        self.asm.mov_reg_imm64(AReg::X9, 1);
        self.asm.add_reg_reg(AReg::X12, AReg::X9);
        self.asm.mov_reg_imm64(AReg::X9, 4);
        self.asm.add_reg_reg(AReg::X13, AReg::X9);

        let back_diff = (scalar_loop_start as i64) - (self.asm.code.len() as i64);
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
        local_neon: &FxHashMap<String, u8>,
        depth: u8,
        is_int: bool,
    ) -> u8 {
        let curr_reg = 3 + (depth & 3);
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Binary(op, lhs, rhs) => {
                let l_v = self.compile_sys_expr(
                    lhs,
                    table_param,
                    col_reg_map,
                    scalar_neon,
                    local_neon,
                    depth,
                    is_int,
                );
                let r_v = self.compile_sys_expr(
                    rhs,
                    table_param,
                    col_reg_map,
                    scalar_neon,
                    local_neon,
                    depth + 1,
                    is_int,
                );
                let dst = curr_reg;
                if is_int {
                    match op {
                        BinaryOp::Add => self.asm.neon_add_i32(dst, l_v, r_v),
                        BinaryOp::Sub => self.asm.neon_sub_i32(dst, l_v, r_v),
                        BinaryOp::Mul => self.asm.neon_mul_i32(dst, l_v, r_v),
                        _ => {}
                    }
                } else {
                    match op {
                        BinaryOp::Add => self.asm.neon_fadd(dst, l_v, r_v),
                        BinaryOp::Sub => self.asm.neon_fsub(dst, l_v, r_v),
                        BinaryOp::Mul => self.asm.neon_fmul(dst, l_v, r_v),
                        BinaryOp::Div => self.asm.neon_fdiv(dst, l_v, r_v),
                        _ => {}
                    }
                }
                dst
            }
            ExprKind::Ident(s, l) => {
                let name = &self.src[s as usize..s as usize + l as usize];
                if let Some(&v) = local_neon.get(name) {
                    v
                } else if let Some(&v) = scalar_neon.get(name) {
                    v
                } else {
                    curr_reg
                }
            }
            ExprKind::FloatLit(f) => {
                let dst = curr_reg;
                let bits = (f as f32).to_bits();
                self.asm.mov_reg_imm64(AReg::X9, bits as u64);
                self.asm.neon_dup_scalar(dst, AReg::X9);
                dst
            }
            ExprKind::IntLit(n) => {
                let dst = curr_reg;
                self.asm.mov_reg_imm64(AReg::X9, n as u64);
                self.asm.neon_dup_scalar(dst, AReg::X9);
                dst
            }
            _ => {
                if let Some(col_bit) =
                    self.sema
                        .extract_table_column(self.arena, self.src, table_param, expr_id)
                {
                    let col_reg = if let Some(&r) = col_reg_map.get(&col_bit) {
                        r
                    } else {
                        self.asm.mov_reg_mem(AReg::X1, AReg::X29, -64);
                        self.asm
                            .mov_reg_mem(AReg::X10, AReg::X1, (col_bit as i32) * 8);
                        AReg::X10
                    };
                    let dst = curr_reg;
                    self.asm.neon_load_128_indexed(dst, col_reg, AReg::X13);
                    return dst;
                }
                curr_reg
            }
        }
    }

    fn compile_sys_scalar_float(
        &mut self,
        expr_id: ExprId,
        table_param: &str,
        col_reg_map: &FxHashMap<u8, AReg>,
        scalar_stack_map: &FxHashMap<String, i32>,
        local_scalar_map: &FxHashMap<String, i32>,
        depth: u8,
    ) -> u8 {
        let curr_s = (depth & 7) + 2;
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Binary(op, lhs, rhs) => {
                let l = self.compile_sys_scalar_float(
                    lhs,
                    table_param,
                    col_reg_map,
                    scalar_stack_map,
                    local_scalar_map,
                    depth,
                );
                let r = self.compile_sys_scalar_float(
                    rhs,
                    table_param,
                    col_reg_map,
                    scalar_stack_map,
                    local_scalar_map,
                    depth + 1,
                );
                match op {
                    BinaryOp::Add => self.asm.fadd_s(curr_s, l, r),
                    BinaryOp::Sub => self.asm.fsub_s(curr_s, l, r),
                    BinaryOp::Mul => self.asm.fmul_s(curr_s, l, r),
                    BinaryOp::Div => self.asm.fdiv_s(curr_s, l, r),
                    _ => {}
                }
                curr_s
            }
            ExprKind::Ident(s, l) => {
                let name = &self.src[s as usize..s as usize + l as usize];
                if let Some(&off) = local_scalar_map.get(name) {
                    self.asm.mov_reg_mem32(AReg::X9, AReg::X29, -off);
                    self.asm.neon_dup_scalar(curr_s, AReg::X9);
                } else if let Some(&off) = scalar_stack_map.get(name) {
                    self.asm.mov_reg_mem32(AReg::X9, AReg::X29, -off);
                    self.asm.neon_dup_scalar(curr_s, AReg::X9);
                }
                curr_s
            }
            ExprKind::FloatLit(f) => {
                let bits = (f as f32).to_bits();
                self.asm.mov_reg_imm64(AReg::X9, bits as u64);
                self.asm.neon_dup_scalar(curr_s, AReg::X9);
                curr_s
            }
            _ => {
                if let Some(col_bit) =
                    self.sema
                        .extract_table_column(self.arena, self.src, table_param, expr_id)
                {
                    let col_reg = if let Some(&r) = col_reg_map.get(&col_bit) {
                        r
                    } else {
                        self.asm.mov_reg_mem(AReg::X1, AReg::X29, -64);
                        self.asm
                            .mov_reg_mem(AReg::X10, AReg::X1, (col_bit as i32) * 8);
                        AReg::X10
                    };
                    self.asm.neon_load_32_indexed(curr_s, col_reg, AReg::X13);
                    return curr_s;
                }
                curr_s
            }
        }
    }

    fn compile_sys_scalar_int(
        &mut self,
        expr_id: ExprId,
        table_param: &str,
        col_reg_map: &FxHashMap<u8, AReg>,
        scalar_stack_map: &FxHashMap<String, i32>,
        local_scalar_map: &FxHashMap<String, i32>,
        depth: u8,
    ) -> AReg {
        let curr_reg = if (depth & 1) == 0 {
            AReg::X11
        } else {
            AReg::X14
        };
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Binary(op, lhs, rhs) => {
                let l = self.compile_sys_scalar_int(
                    lhs,
                    table_param,
                    col_reg_map,
                    scalar_stack_map,
                    local_scalar_map,
                    depth,
                );
                self.asm.push_reg(l);
                let r = self.compile_sys_scalar_int(
                    rhs,
                    table_param,
                    col_reg_map,
                    scalar_stack_map,
                    local_scalar_map,
                    depth + 1,
                );
                self.asm.pop_reg(AReg::X11);
                match op {
                    BinaryOp::Add => self.asm.add_reg_reg(AReg::X11, r),
                    BinaryOp::Sub => self.asm.sub_reg_reg(AReg::X11, r),
                    BinaryOp::Mul => self.asm.imul_reg_reg(AReg::X11, r),
                    _ => {}
                }
                AReg::X11
            }
            ExprKind::Ident(s, l) => {
                let name = &self.src[s as usize..s as usize + l as usize];
                if let Some(&off) = local_scalar_map.get(name) {
                    self.asm.mov_reg_mem32(curr_reg, AReg::X29, -off);
                } else if let Some(&off) = scalar_stack_map.get(name) {
                    self.asm.mov_reg_mem32(curr_reg, AReg::X29, -off);
                }
                curr_reg
            }
            ExprKind::IntLit(n) => {
                self.asm.mov_reg_imm64(curr_reg, n as u64);
                curr_reg
            }
            _ => {
                if let Some(col_bit) =
                    self.sema
                        .extract_table_column(self.arena, self.src, table_param, expr_id)
                {
                    let col_reg = if let Some(&r) = col_reg_map.get(&col_bit) {
                        r
                    } else {
                        self.asm.mov_reg_mem(AReg::X1, AReg::X29, -64);
                        self.asm
                            .mov_reg_mem(AReg::X10, AReg::X1, (col_bit as i32) * 8);
                        AReg::X10
                    };
                    self.asm.mov_reg_mem32_indexed(curr_reg, col_reg, AReg::X13);
                    return curr_reg;
                }
                curr_reg
            }
        }
    }

    fn emit_store_struct_field(
        &mut self,
        dest_reg: AReg,
        offset: i32,
        f_ty: SemType,
        size: usize,
        val_reg: AReg,
    ) {
        if let SemType::Struct(_) = f_ty {
            let scratch = if val_reg != AReg::X11 && dest_reg != AReg::X11 {
                AReg::X11
            } else if val_reg != AReg::X10 && dest_reg != AReg::X10 {
                AReg::X10
            } else {
                AReg::X9
            };
            let chunks = (size / 8) as i32;
            for c in 0..chunks {
                self.asm.mov_reg_mem(scratch, val_reg, c * 8);
                self.asm.mov_mem_reg(dest_reg, offset + c * 8, scratch);
            }
            let rem = size % 8;
            if rem >= 4 {
                self.asm
                    .mov_reg_mem32(scratch, val_reg, (chunks * 8) as i32);
                self.asm
                    .mov_mem_reg32(dest_reg, offset + (chunks * 8), scratch);
            }
            if rem % 4 >= 2 {
                let roff = (chunks * 8) + if rem >= 4 { 4 } else { 0 };
                self.asm.mov_reg_mem16(scratch, val_reg, roff as i32);
                self.asm.mov_mem_reg16(dest_reg, offset + roff, scratch);
            }
            if rem % 2 == 1 {
                let roff = (size - 1) as i32;
                self.asm.mov_reg_mem8(scratch, val_reg, roff);
                self.asm.mov_mem_reg8(dest_reg, offset + roff, scratch);
            }
        } else if size == 16 {
            let scratch = if val_reg != AReg::X11 && dest_reg != AReg::X11 {
                AReg::X11
            } else if val_reg != AReg::X10 && dest_reg != AReg::X10 {
                AReg::X10
            } else {
                AReg::X9
            };
            self.asm.mov_reg_mem(scratch, val_reg, 0);
            self.asm.mov_mem_reg(dest_reg, offset, scratch);
            self.asm.mov_reg_mem(scratch, val_reg, 8);
            self.asm.mov_mem_reg(dest_reg, offset + 8, scratch);
        } else if size == 1 {
            self.asm.mov_mem_reg8(dest_reg, offset, val_reg);
        } else if size == 2 {
            self.asm.mov_mem_reg16(dest_reg, offset, val_reg);
        } else if size <= 4 {
            self.asm.mov_mem_reg32(dest_reg, offset, val_reg);
        } else {
            self.asm.mov_mem_reg(dest_reg, offset, val_reg);
        }
    }

    fn emit_assign_op_to_mem(
        &mut self,
        dest_reg: AReg,
        offset: i32,
        op: Option<BinaryOp>,
        target_ty: Option<SemType>,
        size: usize,
        val_reg: AReg,
    ) {
        let is_f64 = target_ty == Some(SemType::F64);
        let is_f32 = target_ty == Some(SemType::F32);
        match op {
            Some(bop) => {
                let cur = if val_reg != AReg::X11 && dest_reg != AReg::X11 {
                    AReg::X11
                } else if val_reg != AReg::X10 && dest_reg != AReg::X10 {
                    AReg::X10
                } else {
                    AReg::X9
                };
                if size == 1 {
                    self.asm.mov_reg_mem8(cur, dest_reg, offset);
                } else if size == 2 {
                    self.asm.mov_reg_mem16(cur, dest_reg, offset);
                } else if size <= 4 {
                    self.asm.mov_reg_mem32(cur, dest_reg, offset);
                } else {
                    self.asm.mov_reg_mem(cur, dest_reg, offset);
                }
                if is_f64 {
                    self.asm.fmov_d_x(0, cur);
                    self.asm.fmov_d_x(1, val_reg);
                    match bop {
                        BinaryOp::Add => self.asm.fadd_d(0, 0, 1),
                        BinaryOp::Sub => self.asm.fsub_d(0, 0, 1),
                        BinaryOp::Mul => self.asm.fmul_d(0, 0, 1),
                        BinaryOp::Div => self.asm.fdiv_d(0, 0, 1),
                        _ => {}
                    }
                    self.asm.fmov_x_d(cur, 0);
                    self.asm.mov_mem_reg(dest_reg, offset, cur);
                } else if is_f32 {
                    self.asm.fmov_s_w(0, cur);
                    self.asm.fmov_s_w(1, val_reg);
                    match bop {
                        BinaryOp::Add => self.asm.fadd_s(0, 0, 1),
                        BinaryOp::Sub => self.asm.fsub_s(0, 0, 1),
                        BinaryOp::Mul => self.asm.fmul_s(0, 0, 1),
                        BinaryOp::Div => self.asm.fdiv_s(0, 0, 1),
                        _ => {}
                    }
                    self.asm.fmov_w_s(cur, 0);
                    self.asm.mov_mem_reg32(dest_reg, offset, cur);
                } else {
                    match bop {
                        BinaryOp::Add => self.asm.add_reg_reg(cur, val_reg),
                        BinaryOp::Sub => self.asm.sub_reg_reg(cur, val_reg),
                        BinaryOp::Mul => self.asm.imul_reg_reg(cur, val_reg),
                        BinaryOp::Div => {
                            self.asm.sdiv_reg_reg(cur, cur, val_reg);
                        }
                        BinaryOp::BitAnd => self.asm.and_reg_reg(cur, val_reg),
                        BinaryOp::BitOr => self.asm.orr_reg_reg(cur, val_reg),
                        BinaryOp::BitXor => self.asm.eor_reg_reg(cur, val_reg),
                        _ => {}
                    }
                    if size == 1 {
                        self.asm.mov_mem_reg8(dest_reg, offset, cur);
                    } else if size == 2 {
                        self.asm.mov_mem_reg16(dest_reg, offset, cur);
                    } else if size <= 4 {
                        self.asm.mov_mem_reg32(dest_reg, offset, cur);
                    } else {
                        self.asm.mov_mem_reg(dest_reg, offset, cur);
                    }
                }
            }
            None => {
                let f_ty = target_ty.unwrap_or(SemType::I64);
                self.emit_store_struct_field(dest_reg, offset, f_ty, size, val_reg);
            }
        }
    }

    fn copy_struct_to_stack(&mut self, src_reg: AReg, sid: u32, dst_reg: AReg) -> AReg {
        let sdef = &self.sema.structs[sid as usize];
        let copy_size = ((sdef.total_size.max(8) + 15) as u32) & !15;
        let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
        self.asm.lea_reg_mem(dst_reg, AReg::X29, -struct_off);
        let chunks = (copy_size / 8) as i32;
        for c in 0..chunks {
            self.asm.mov_reg_mem(AReg::X16, src_reg, c * 8);
            self.asm.mov_mem_reg(dst_reg, c * 8, AReg::X16);
        }
        dst_reg
    }

    fn store_multi_target(
        &mut self,
        target: &MultiTarget,
        src_reg: AReg,
        simd_slot: Option<i32>,
        q_reg: u8,
        expected_ty: Option<SemType>,
        copy_struct: bool,
    ) {
        if target.is_wildcard || target.name.1 == 0 {
            return;
        }
        let vname =
            &self.src[target.name.0 as usize..target.name.0 as usize + target.name.1 as usize];
        if vname == "_" {
            return;
        }

        if let Some(ty) = expected_ty {
            if !self.var_types.contains_key(vname) {
                self.var_types.insert(vname, ty);
            }
        }

        let is_simd = self.is_simd_type(expected_ty);
        let loc = if let Some(&loc) = self.var_map.get(vname) {
            loc
        } else {
            let l = if is_simd {
                let off = self.reg_alloc.alloc_stack_bytes(16);
                ArmVarLoc::Stack(off)
            } else {
                self.alloc_var()
            };
            self.var_map.insert(vname, l);
            l
        };

        self.var_states
            .insert(vname, (crate::sema::VarState::Init, 0));

        if is_simd {
            if let ArmVarLoc::Stack(off) = loc {
                if let Some(simd_off) = simd_slot {
                    self.asm.neon_load_128_offset(0, AReg::X29, -simd_off);
                    self.asm.neon_store_128_offset(0, AReg::X29, -off);
                } else {
                    self.asm.neon_store_128_offset(q_reg, AReg::X29, -off);
                }
            }
            return;
        }

        let actual_reg = if copy_struct {
            if let Some(SemType::Struct(sid)) = expected_ty {
                self.copy_struct_to_stack(src_reg, sid, AReg::X11)
            } else {
                src_reg
            }
        } else {
            src_reg
        };

        match loc {
            ArmVarLoc::Register(r) => {
                if r != actual_reg {
                    self.asm.mov_reg_reg(r, actual_reg);
                }
            }
            ArmVarLoc::Stack(off) => {
                self.asm.mov_mem_reg(AReg::X29, -off, actual_reg);
            }
        }

        if let Some(&flag_off) = self.drop_flags.get(vname) {
            self.asm.mov_reg_imm64(AReg::X16, 1);
            self.asm.mov_mem_reg(AReg::X29, -flag_off, AReg::X16);
        } else if let Some(ty) = expected_ty {
            if let Some(tname) = self.sema.type_name_of(ty) {
                if let Some(bind) = self.sema.find_drop_binding(tname) {
                    if let Some(drop_fn_name) = bind
                        .resolve_exit_for_method(Some("drop"))
                        .or_else(|| bind.resolve_exit_for_method(None))
                    {
                        if let Some(&drop_fid) = self.sema.fn_map.get(drop_fn_name) {
                            let flag_offset = self.reg_alloc.alloc_stack_bytes(8);
                            self.drop_flags.insert(vname, flag_offset);
                            self.asm.mov_reg_imm64(AReg::X16, 1);
                            self.asm.mov_mem_reg(AReg::X29, -flag_offset, AReg::X16);
                            self.scope_cleanups.push(ArmScopeCleanup::DropVar {
                                var_name: target.name,
                                drop_fid,
                                flag_offset,
                            });
                        }
                    }
                }
            }
        }
    }

    fn compile_multi_assign(&mut self, targets: List<MultiTarget>, values: List<ExprId>) {
        let targets_slice = self.arena.multi_target_slice(targets);
        let val_slice = self.arena.expr_slice(values);
        let n = targets_slice.len();

        if val_slice.len() > 1 {
            let buf_off = self.reg_alloc.alloc_stack_bytes((n as u32) * 8);
            let mut elem_types: Vec<Option<SemType>> = Vec::with_capacity(n);
            let mut simd_slots: Vec<Option<i32>> = vec![None; n];
            for (i, &val_expr) in val_slice.iter().enumerate() {
                let target_ty = targets_slice.get(i).and_then(|t| {
                    if !t.is_wildcard && t.name.1 > 0 {
                        let vname =
                            &self.src[t.name.0 as usize..t.name.0 as usize + t.name.1 as usize];
                        self.var_types.get(vname).copied().or_else(|| {
                            t.ty.map(|tid| self.sema.resolve_ast_type(self.arena, self.src, tid))
                        })
                    } else {
                        None
                    }
                });
                let expected_ty = target_ty.or_else(|| self.infer_expr_sem_type(val_expr));
                elem_types.push(expected_ty);
                let is_simd = self.is_simd_type(expected_ty);
                let val_reg = self.compile_expr_with_type(val_expr, target_ty);
                if is_simd {
                    let simd_off = self.reg_alloc.alloc_stack_bytes(16);
                    self.asm.neon_store_128_offset(0, AReg::X29, -simd_off);
                    simd_slots[i] = Some(simd_off);
                } else {
                    let stored_reg = if let Some(SemType::Struct(sid)) = expected_ty {
                        self.copy_struct_to_stack(val_reg, sid, AReg::X11)
                    } else {
                        val_reg
                    };
                    self.asm
                        .mov_mem_reg(AReg::X29, -buf_off + (i as i32) * 8, stored_reg);
                }
            }

            for (i, target) in targets_slice.iter().enumerate() {
                let expected_ty = elem_types.get(i).copied().flatten();
                if simd_slots[i].is_none() {
                    self.asm
                        .mov_reg_mem(AReg::X10, AReg::X29, -buf_off + (i as i32) * 8);
                }
                self.store_multi_target(target, AReg::X10, simd_slots[i], 0, expected_ty, false);
            }
            return;
        }

        let Some(&value) = val_slice.first() else {
            return;
        };

        let rhs_ty = self.infer_expr_sem_type(value);
        let is_sincos = if (value.0 as usize) < self.arena.exprs.len() {
            match self.arena.exprs[value.0 as usize] {
                ExprKind::Call(callee, _) => {
                    matches!(self.arena.exprs[callee.0 as usize], ExprKind::Ident(s, l) if &self.src[s as usize..s as usize + l as usize] == "sincos")
                }
                ExprKind::MethodCall(_, mspan, _) => {
                    &self.src[mspan.0 as usize..mspan.0 as usize + mspan.1 as usize] == "sincos"
                }
                _ => false,
            }
        } else {
            false
        };
        let ret_types: Vec<SemType> = match rhs_ty {
            Some(SemType::Multi(fid)) => self
                .sema
                .functions
                .get(fid as usize)
                .map(|f| f.ret_types.clone())
                .unwrap_or_default(),
            _ if is_sincos => {
                let ty = rhs_ty.unwrap_or(SemType::F64);
                vec![ty, ty]
            }
            _ => Vec::new(),
        };

        let buf_off = if n > 8 {
            let off = self.reg_alloc.alloc_stack_bytes((n as u32) * 8);
            self.current_sret_buffer = Some(off);
            Some(off)
        } else {
            None
        };
        self.compile_expr(value);

        for (i, target) in targets_slice.iter().enumerate() {
            let expected_ty = ret_types.get(i).copied().or_else(|| {
                target
                    .ty
                    .map(|tid| self.sema.resolve_ast_type(self.arena, self.src, tid))
            });
            let src_reg = if let Some(off) = buf_off {
                if !self.is_simd_type(expected_ty) {
                    self.asm
                        .mov_reg_mem(AReg::X10, AReg::X29, -off + (i as i32) * 8);
                }
                AReg::X10
            } else {
                RET_REGS_ARM[i]
            };
            self.store_multi_target(target, src_reg, None, i as u8, expected_ty, true);
        }
    }

    fn match_table_struct_column_base(&self, base: ExprId) -> Option<(u32, String)> {
        match self.arena.exprs[base.0 as usize] {
            ExprKind::FieldAccess(tbl_expr, field_span) => {
                let fname =
                    &self.src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                if let Some(SemType::Table(tid)) = self.infer_expr_sem_type(tbl_expr) {
                    let tdef = self.sema.tables.get(tid as usize)?;
                    if tdef.struct_columns.contains_key(fname) {
                        return Some((tid, fname.to_string()));
                    }
                }
                None
            }
            ExprKind::Path(spans) => {
                let slice = self.arena.span_slice(spans);
                if slice.len() < 2 {
                    return None;
                }
                let bname =
                    &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                let mut curr_ty = *self.var_types.get(bname)?;
                let mut i = 1;
                while i < slice.len() {
                    if let SemType::Struct(sid) = curr_ty {
                        let f_name = &self.src
                            [slice[i].0 as usize..slice[i].0 as usize + slice[i].1 as usize];
                        let sdef = self.sema.structs.get(sid as usize)?;
                        curr_ty = sdef.get_field(f_name)?.ty;
                        i += 1;
                    } else {
                        break;
                    }
                }
                if i < slice.len() {
                    if let SemType::Table(tid) = curr_ty {
                        let tdef = self.sema.tables.get(tid as usize)?;
                        let remaining = &slice[i..];
                        if tdef
                            .find_struct_column_by_spans(self.src, remaining)
                            .is_some()
                        {
                            let mut col_prefix = String::new();
                            for (idx, sp) in remaining.iter().enumerate() {
                                if idx > 0 {
                                    col_prefix.push('.');
                                }
                                col_prefix.push_str(
                                    &self.src[sp.0 as usize..sp.0 as usize + sp.1 as usize],
                                );
                            }
                            return Some((tid, col_prefix));
                        }
                    }
                }
                None
            }
            _ => None,
        }
    }

    fn compile_table_struct_column_table_ptr(&mut self, base: ExprId) -> AReg {
        match self.arena.exprs[base.0 as usize] {
            ExprKind::FieldAccess(tbl_expr, _) => self.compile_expr(tbl_expr),
            ExprKind::Path(spans) => {
                let slice = self.arena.span_slice(spans);
                let bname =
                    &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                let mut b_reg = match *self.var_map.get(bname).unwrap() {
                    ArmVarLoc::Register(r) => r,
                    ArmVarLoc::Stack(off) => {
                        self.asm.mov_reg_mem(AReg::X11, AReg::X29, -off);
                        AReg::X11
                    }
                };
                let mut curr_ty = self.var_types.get(bname).copied();
                let mut i = 1;
                while i < slice.len() {
                    if let Some(SemType::Struct(sid)) = curr_ty {
                        let fname = &self.src
                            [slice[i].0 as usize..slice[i].0 as usize + slice[i].1 as usize];
                        let (offset, _) = self.sema.find_field_by_id(sid, fname);
                        if let Some(f) = self
                            .sema
                            .structs
                            .get(sid as usize)
                            .and_then(|s| s.get_field(fname))
                        {
                            curr_ty = Some(f.ty);
                            match f.ty {
                                SemType::Struct(_) => {
                                    self.asm.lea_reg_mem(AReg::X11, b_reg, offset as i32);
                                    b_reg = AReg::X11;
                                    i += 1;
                                }
                                SemType::Table(_) => {
                                    self.asm.mov_reg_mem(AReg::X11, b_reg, offset as i32);
                                    b_reg = AReg::X11;
                                    break;
                                }
                                _ => break,
                            }
                        } else {
                            break;
                        }
                    } else {
                        break;
                    }
                }
                b_reg
            }
            _ => AReg::X0,
        }
    }

    fn compile_stmt(&mut self, stmt_id: StmtId) {
        match self.arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { name, ty, init, .. } => {
                let vname = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                let mut expected_ty = None;
                if let Some(type_id) = ty {
                    let resolved = self.sema.resolve_ast_type(self.arena, self.src, type_id);
                    self.var_types.insert(vname, resolved);
                    expected_ty = Some(resolved);
                } else if let Some(init_expr) = init {
                    if let Some(inferred) = self.infer_expr_sem_type(init_expr) {
                        self.var_types.insert(vname, inferred);
                        expected_ty = Some(inferred);
                    }
                }

                let is_simd = self.is_simd_type(expected_ty);
                let loc = if is_simd {
                    let off = self.reg_alloc.alloc_stack_bytes(16);
                    ArmVarLoc::Stack(off)
                } else {
                    self.alloc_var()
                };
                self.var_map.insert(vname, loc);
                self.var_states
                    .insert(vname, (crate::sema::VarState::Init, 0));

                if let Some(init_expr) = init {
                    let dest = match loc {
                        ArmVarLoc::Register(r) => ArmDest::Reg(r),
                        ArmVarLoc::Stack(off) => ArmDest::Stack(off),
                    };
                    self.compile_expr_to(init_expr, dest, expected_ty);
                }

                if let Some(ty) = expected_ty {
                    if let Some(tname) = self.sema.type_name_of(ty) {
                        if let Some(bind) = self.sema.find_drop_binding(tname) {
                            if let Some(drop_fn_name) = bind
                                .resolve_exit_for_method(Some("drop"))
                                .or_else(|| bind.resolve_exit_for_method(None))
                            {
                                if let Some(&drop_fid) = self.sema.fn_map.get(drop_fn_name) {
                                    let flag_offset = self.reg_alloc.alloc_stack_bytes(8);
                                    self.drop_flags.insert(vname, flag_offset);
                                    self.asm.mov_reg_imm64(AReg::X16, 1);
                                    self.asm.mov_mem_reg(AReg::X29, -flag_offset, AReg::X16);
                                    self.scope_cleanups.push(ArmScopeCleanup::DropVar {
                                        var_name: name,
                                        drop_fid,
                                        flag_offset,
                                    });
                                }
                            }
                        }
                    }
                }
            }
            StmtKind::Assign { target, op, value } => {
                let target_ty = self.infer_expr_sem_type(target);
                let val_reg = self.compile_expr_with_type(value, target_ty);
                if let ExprKind::Ident(s, l) = self.arena.exprs[target.0 as usize] {
                    let vname = &self.src[s as usize..s as usize + l as usize];
                    if op.is_none() {
                        self.var_states
                            .insert(vname, (crate::sema::VarState::Init, 0));
                        if let Some(&flag_off) = self.drop_flags.get(vname) {
                            self.asm.mov_reg_imm64(AReg::X16, 1);
                            self.asm.mov_mem_reg(AReg::X29, -flag_off, AReg::X16);
                        }
                    }
                    if !self.var_types.contains_key(vname) {
                        if let Some(val_ty) = target_ty.or_else(|| self.infer_expr_sem_type(value))
                        {
                            self.var_types.insert(vname, val_ty);
                        }
                    }
                    let vty = self.var_types.get(vname).copied().or(target_ty);
                    let is_simd = self.is_simd_type(vty);
                    let loc = if let Some(&loc) = self.var_map.get(vname) {
                        loc
                    } else {
                        let l = if is_simd {
                            let off = self.reg_alloc.alloc_stack_bytes(16);
                            ArmVarLoc::Stack(off)
                        } else {
                            self.alloc_var()
                        };
                        self.var_map.insert(vname, l);
                        l
                    };
                    let is_f64 = vty == Some(SemType::F64);
                    let is_f32 = vty == Some(SemType::F32);
                    match (loc, op) {
                        (ArmVarLoc::Register(r), None) => {
                            if r != val_reg {
                                self.asm.mov_reg_reg(r, val_reg);
                            }
                        }
                        (ArmVarLoc::Register(r), Some(bop)) => {
                            if is_f64 {
                                self.asm.fmov_d_x(0, r);
                                self.asm.fmov_d_x(1, val_reg);
                                match bop {
                                    BinaryOp::Add => self.asm.fadd_d(0, 0, 1),
                                    BinaryOp::Sub => self.asm.fsub_d(0, 0, 1),
                                    BinaryOp::Mul => self.asm.fmul_d(0, 0, 1),
                                    BinaryOp::Div => self.asm.fdiv_d(0, 0, 1),
                                    _ => {}
                                }
                                self.asm.fmov_x_d(r, 0);
                            } else if is_f32 {
                                self.asm.fmov_s_w(0, r);
                                self.asm.fmov_s_w(1, val_reg);
                                match bop {
                                    BinaryOp::Add => self.asm.fadd_s(0, 0, 1),
                                    BinaryOp::Sub => self.asm.fsub_s(0, 0, 1),
                                    BinaryOp::Mul => self.asm.fmul_s(0, 0, 1),
                                    BinaryOp::Div => self.asm.fdiv_s(0, 0, 1),
                                    _ => {}
                                }
                                self.asm.fmov_w_s(r, 0);
                            } else {
                                match bop {
                                    BinaryOp::Add => self.asm.add_reg_reg(r, val_reg),
                                    BinaryOp::Sub => self.asm.sub_reg_reg(r, val_reg),
                                    BinaryOp::Mul => self.asm.imul_reg_reg(r, val_reg),
                                    BinaryOp::Div => self.asm.sdiv_reg_reg(r, r, val_reg),
                                    _ => {}
                                }
                            }
                        }
                        (ArmVarLoc::Stack(off), None) => {
                            if is_simd {
                                self.asm.neon_store_128_offset(0, AReg::X29, -off);
                            } else {
                                self.asm.mov_mem_reg(AReg::X29, -off, val_reg);
                            }
                        }
                        (ArmVarLoc::Stack(off), Some(bop)) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off);
                            if is_f64 {
                                self.asm.fmov_d_x(0, AReg::X10);
                                self.asm.fmov_d_x(1, val_reg);
                                match bop {
                                    BinaryOp::Add => self.asm.fadd_d(0, 0, 1),
                                    BinaryOp::Sub => self.asm.fsub_d(0, 0, 1),
                                    BinaryOp::Mul => self.asm.fmul_d(0, 0, 1),
                                    BinaryOp::Div => self.asm.fdiv_d(0, 0, 1),
                                    _ => {}
                                }
                                self.asm.fmov_x_d(AReg::X10, 0);
                            } else if is_f32 {
                                self.asm.fmov_s_w(0, AReg::X10);
                                self.asm.fmov_s_w(1, val_reg);
                                match bop {
                                    BinaryOp::Add => self.asm.fadd_s(0, 0, 1),
                                    BinaryOp::Sub => self.asm.fsub_s(0, 0, 1),
                                    BinaryOp::Mul => self.asm.fmul_s(0, 0, 1),
                                    BinaryOp::Div => self.asm.fdiv_s(0, 0, 1),
                                    _ => {}
                                }
                                self.asm.fmov_w_s(AReg::X10, 0);
                            } else {
                                match bop {
                                    BinaryOp::Add => self.asm.add_reg_reg(AReg::X10, val_reg),
                                    BinaryOp::Sub => self.asm.sub_reg_reg(AReg::X10, val_reg),
                                    BinaryOp::Mul => self.asm.imul_reg_reg(AReg::X10, val_reg),
                                    BinaryOp::Div => {
                                        self.asm.sdiv_reg_reg(AReg::X10, AReg::X10, val_reg)
                                    }
                                    _ => {}
                                }
                            }
                            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10);
                        }
                    }
                } else if let ExprKind::Path(spans) = self.arena.exprs[target.0 as usize] {
                    let slice = self.arena.span_slice(spans);
                    if slice.len() >= 2 {
                        let bname = &self.src
                            [slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                        if let Some(&loc) = self.var_map.get(bname) {
                            let is_simd = self.is_simd_type(self.var_types.get(bname).copied());
                            let mut b_reg = match loc {
                                ArmVarLoc::Register(r) => r,
                                ArmVarLoc::Stack(off) => {
                                    if is_simd {
                                        self.asm.lea_reg_mem(AReg::X11, AReg::X29, -off);
                                    } else {
                                        self.asm.mov_reg_mem(AReg::X11, AReg::X29, -off);
                                    }
                                    AReg::X11
                                }
                            };
                            let mut curr_ty = self.var_types.get(bname).copied();
                            if curr_ty.is_none() && slice.len() == 2 {
                                let fname = &self.src[slice[1].0 as usize
                                    ..slice[1].0 as usize + slice[1].1 as usize];
                                let (offset, size) = self.sema.find_field(None, fname);
                                self.emit_assign_op_to_mem(
                                    b_reg,
                                    offset as i32,
                                    op,
                                    target_ty,
                                    size,
                                    val_reg,
                                );
                                return;
                            }
                            let mut i = 1;
                            while i + 1 < slice.len() {
                                if let Some(SemType::Struct(sid)) = curr_ty {
                                    let fname = &self.src[slice[i].0 as usize
                                        ..slice[i].0 as usize + slice[i].1 as usize];
                                    let (offset, _) = self.sema.find_field_by_id(sid, fname);
                                    if let Some(sdef) = self.sema.structs.get(sid as usize) {
                                        if let Some(f) = sdef.get_field(fname) {
                                            curr_ty = Some(f.ty);
                                            match f.ty {
                                                SemType::Struct(_) => {
                                                    self.asm.lea_reg_mem(
                                                        AReg::X11,
                                                        b_reg,
                                                        offset as i32,
                                                    );
                                                    b_reg = AReg::X11;
                                                    i += 1;
                                                }
                                                _ => {
                                                    i += 1;
                                                    break;
                                                }
                                            }
                                        } else {
                                            break;
                                        }
                                    } else {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            }
                            if i + 1 == slice.len() {
                                if let Some(SemType::Struct(sid)) = curr_ty {
                                    let fname = &self.src[slice[i].0 as usize
                                        ..slice[i].0 as usize + slice[i].1 as usize];
                                    let (offset, size) = self.sema.find_field_by_id(sid, fname);
                                    self.emit_assign_op_to_mem(
                                        b_reg,
                                        offset as i32,
                                        op,
                                        target_ty,
                                        size,
                                        val_reg,
                                    );
                                }
                            }
                        }
                    }
                } else if let ExprKind::FieldAccess(base, field_span) =
                    self.arena.exprs[target.0 as usize]
                {
                    let fname = &self.src
                        [field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                    let mut handled = false;
                    if let ExprKind::Ident(bs, bl) = self.arena.exprs[base.0 as usize] {
                        let bname = &self.src[bs as usize..bs as usize + bl as usize];
                        if let Some(&SemType::Struct(sid)) = self.var_types.get(bname) {
                            if let Some(sdef) = self.sema.structs.get(sid as usize) {
                                if let Some(field) = sdef.get_field(fname) {
                                    handled = true;
                                    let b_reg = if let Some(&loc) = self.var_map.get(bname) {
                                        match loc {
                                            ArmVarLoc::Register(r) => r,
                                            ArmVarLoc::Stack(off) => {
                                                if sdef.is_simd {
                                                    self.asm.lea_reg_mem(
                                                        AReg::X11,
                                                        AReg::X29,
                                                        -off,
                                                    );
                                                } else {
                                                    self.asm.mov_reg_mem(
                                                        AReg::X11,
                                                        AReg::X29,
                                                        -off,
                                                    );
                                                }
                                                AReg::X11
                                            }
                                        }
                                    } else {
                                        AReg::X11
                                    };
                                    let size = field.size;
                                    let offset = field.offset;
                                    self.emit_assign_op_to_mem(
                                        b_reg,
                                        offset as i32,
                                        op,
                                        target_ty,
                                        size,
                                        val_reg,
                                    );
                                }
                            }
                        }
                    }
                    if !handled {
                        let (offset, size) =
                            if let Some(SemType::Struct(sid)) = self.infer_expr_sem_type(base) {
                                self.sema.find_field_by_id(sid, fname)
                            } else {
                                let sname = self.resolve_expr_struct_name(base);
                                self.sema.find_field(sname, fname)
                            };
                        self.asm.push_reg(val_reg);
                        let b_reg = self.compile_expr(base);
                        self.asm.pop_reg(AReg::X10);
                        let is_f64 = target_ty == Some(SemType::F64);
                        let is_f32 = target_ty == Some(SemType::F32);
                        match op {
                            Some(bop) => {
                                if size == 1 {
                                    self.asm.mov_reg_mem8(AReg::X11, b_reg, offset as i32);
                                } else if size == 2 {
                                    self.asm.mov_reg_mem16(AReg::X11, b_reg, offset as i32);
                                } else if size <= 4 {
                                    self.asm.mov_reg_mem32(AReg::X11, b_reg, offset as i32);
                                } else {
                                    self.asm.mov_reg_mem(AReg::X11, b_reg, offset as i32);
                                }
                                if is_f64 {
                                    self.asm.fmov_d_x(0, AReg::X11);
                                    self.asm.fmov_d_x(1, AReg::X10);
                                    match bop {
                                        BinaryOp::Add => self.asm.fadd_d(0, 0, 1),
                                        BinaryOp::Sub => self.asm.fsub_d(0, 0, 1),
                                        BinaryOp::Mul => self.asm.fmul_d(0, 0, 1),
                                        BinaryOp::Div => self.asm.fdiv_d(0, 0, 1),
                                        _ => {}
                                    }
                                    self.asm.fmov_x_d(AReg::X11, 0);
                                    self.asm.mov_mem_reg(b_reg, offset as i32, AReg::X11);
                                } else if is_f32 {
                                    self.asm.fmov_s_w(0, AReg::X11);
                                    self.asm.fmov_s_w(1, AReg::X10);
                                    match bop {
                                        BinaryOp::Add => self.asm.fadd_s(0, 0, 1),
                                        BinaryOp::Sub => self.asm.fsub_s(0, 0, 1),
                                        BinaryOp::Mul => self.asm.fmul_s(0, 0, 1),
                                        BinaryOp::Div => self.asm.fdiv_s(0, 0, 1),
                                        _ => {}
                                    }
                                    self.asm.fmov_w_s(AReg::X11, 0);
                                    self.asm.mov_mem_reg32(b_reg, offset as i32, AReg::X11);
                                } else {
                                    match bop {
                                        BinaryOp::Add => self.asm.add_reg_reg(AReg::X11, AReg::X10),
                                        BinaryOp::Sub => self.asm.sub_reg_reg(AReg::X11, AReg::X10),
                                        BinaryOp::Mul => {
                                            self.asm.imul_reg_reg(AReg::X11, AReg::X10)
                                        }
                                        BinaryOp::Div => {
                                            self.asm.sdiv_reg_reg(AReg::X11, AReg::X11, AReg::X10)
                                        }
                                        _ => {}
                                    }
                                    if size == 1 {
                                        self.asm.mov_mem_reg8(b_reg, offset as i32, AReg::X11);
                                    } else if size == 2 {
                                        self.asm.mov_mem_reg16(b_reg, offset as i32, AReg::X11);
                                    } else if size <= 4 {
                                        self.asm.mov_mem_reg32(b_reg, offset as i32, AReg::X11);
                                    } else {
                                        self.asm.mov_mem_reg(b_reg, offset as i32, AReg::X11);
                                    }
                                }
                            }
                            None => {
                                if size == 16 {
                                    self.asm.mov_reg_mem(AReg::X11, AReg::X10, 0);
                                    self.asm.mov_mem_reg(b_reg, offset as i32, AReg::X11);
                                    self.asm.mov_reg_mem(AReg::X11, AReg::X10, 8);
                                    self.asm.mov_mem_reg(b_reg, (offset + 8) as i32, AReg::X11);
                                } else if size == 1 {
                                    self.asm.mov_mem_reg8(b_reg, offset as i32, AReg::X10);
                                } else if size == 2 {
                                    self.asm.mov_mem_reg16(b_reg, offset as i32, AReg::X10);
                                } else if size <= 4 {
                                    self.asm.mov_mem_reg32(b_reg, offset as i32, AReg::X10);
                                } else {
                                    self.asm.mov_mem_reg(b_reg, offset as i32, AReg::X10);
                                }
                            }
                        }
                    }
                } else if let ExprKind::IndexAccess(base, idx) = self.arena.exprs[target.0 as usize]
                {
                    let struct_elem_sid = if let Some(SemType::Slice(elem_id)) =
                        self.infer_expr_sem_type(base)
                    {
                        if let Some(SemType::Struct(sid)) = self.sema.types.get(elem_id as usize) {
                            Some(*sid)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(sid) = struct_elem_sid {
                        if let Some((tid, col_prefix)) = self.match_table_struct_column_base(base) {
                            let sdef = &self.sema.structs[sid as usize];
                            let val_ptr_off = if sdef.is_simd {
                                let off = self.reg_alloc.alloc_stack_bytes(16);
                                self.asm.neon_store_128_offset(0, AReg::X29, -off);
                                Some(off)
                            } else {
                                None
                            };
                            if val_ptr_off.is_none() {
                                self.asm.push_reg(val_reg);
                            }
                            let tbl_reg = self.compile_table_struct_column_table_ptr(base);
                            self.asm.push_reg(tbl_reg);
                            let i_reg = self.compile_expr(idx);
                            if i_reg != AReg::X3 {
                                self.asm.mov_reg_reg(AReg::X3, i_reg);
                            }
                            self.asm.pop_reg(AReg::X1); // tbl_reg
                            if let Some(off) = val_ptr_off {
                                self.asm.lea_reg_mem(AReg::X10, AReg::X29, -off);
                            } else {
                                self.asm.pop_reg(AReg::X10); // val_reg
                            }
                            // Bounds check against TableHeader.count at [X1 + 0]
                            self.asm.mov_reg_mem32(AReg::X4, AReg::X1, 0);
                            self.asm.cmp_reg_reg(AReg::X3, AReg::X4);
                            self.asm.b_cond(ArmCond::Lo, 2);
                            self.asm.brk(1);
                            // Load TableHeader.columns at [X1 + 32]
                            self.asm.mov_reg_mem(AReg::X5, AReg::X1, 32);
                            let leaves =
                                self.sema
                                    .collect_struct_column_leaves(tid, sid, &col_prefix, 0);
                            for (bit_idx, sub_off, elem_size) in leaves {
                                self.asm
                                    .mov_reg_mem(AReg::X2, AReg::X5, (bit_idx as i32) * 8);
                                self.asm.mov_reg_imm64(AReg::X9, elem_size as u64);
                                self.asm.imul_reg_reg(AReg::X9, AReg::X3);
                                self.asm.add_reg_reg(AReg::X2, AReg::X9);
                                if elem_size == 1 {
                                    self.asm.mov_reg_mem8(AReg::X9, AReg::X10, sub_off as i32);
                                    self.asm.mov_mem_reg8(AReg::X2, 0, AReg::X9);
                                } else if elem_size == 2 {
                                    self.asm.mov_reg_mem16(AReg::X9, AReg::X10, sub_off as i32);
                                    self.asm.mov_mem_reg16(AReg::X2, 0, AReg::X9);
                                } else if elem_size <= 4 {
                                    self.asm.mov_reg_mem32(AReg::X9, AReg::X10, sub_off as i32);
                                    self.asm.mov_mem_reg32(AReg::X2, 0, AReg::X9);
                                } else {
                                    self.asm.mov_reg_mem(AReg::X9, AReg::X10, sub_off as i32);
                                    self.asm.mov_mem_reg(AReg::X2, 0, AReg::X9);
                                }
                            }
                            return;
                        }
                    }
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
                    // Bounds check: cmp X3 (index) with len at [X1 + 8]
                    self.asm.mov_reg_mem(AReg::X4, AReg::X1, 8);
                    self.asm.cmp_reg_reg(AReg::X3, AReg::X4);
                    self.asm.b_cond(ArmCond::Lo, 2); // branch over brk #1
                    self.asm.brk(1);
                    let elem_size = self.infer_slice_elem_size(base);
                    self.asm.mov_reg_imm64(AReg::X9, elem_size as u64);
                    self.asm.imul_reg_reg(AReg::X9, AReg::X3);
                    self.asm.add_reg_reg(AReg::X2, AReg::X9);
                    let is_struct_elem =
                        if let Some(SemType::Slice(elem_id)) = self.infer_expr_sem_type(base) {
                            matches!(
                                self.sema.types.get(elem_id as usize),
                                Some(SemType::Struct(_))
                            )
                        } else {
                            false
                        };
                    if is_struct_elem {
                        let chunks = ((elem_size + 7) / 8) as i32;
                        for c in 0..chunks {
                            self.asm.mov_reg_mem(AReg::X9, AReg::X10, c * 8);
                            self.asm.mov_mem_reg(AReg::X2, c * 8, AReg::X9);
                        }
                    } else {
                        let elem_ty = target_ty.or_else(|| {
                            self.infer_expr_sem_type(base).and_then(|t| {
                                if let SemType::Slice(id) = t {
                                    self.sema.types.get(id as usize).copied()
                                } else {
                                    None
                                }
                            })
                        });
                        self.emit_assign_op_to_mem(AReg::X2, 0, op, elem_ty, elem_size, AReg::X10);
                    }
                }
            }
            StmtKind::Return(expr_list) => {
                let ret_exprs = self.arena.expr_slice(expr_list);
                let fdef = self
                    .current_func_id
                    .and_then(|fid| self.sema.functions.get(fid as usize));
                let is_multi = fdef.map_or(false, |f| f.ret_types.len() > 1);

                if is_multi {
                    let n = ret_exprs.len();
                    let mut temp_slots = Vec::with_capacity(n);
                    for (i, &e) in ret_exprs.iter().enumerate() {
                        let expected_ty = fdef.and_then(|f| f.ret_types.get(i).copied());
                        let r = self.compile_expr_with_type(e, expected_ty);
                        if self.is_simd_type(expected_ty) {
                            let slot = self.reg_alloc.alloc_stack_bytes(16);
                            self.asm.neon_store_128_offset(0, AReg::X29, -slot);
                            temp_slots.push((slot, true));
                        } else {
                            let slot = self.reg_alloc.alloc_stack_bytes(8);
                            self.asm.mov_mem_reg(AReg::X29, -slot, r);
                            temp_slots.push((slot, false));
                        }
                    }
                    if n <= 8 {
                        for (i, &(slot, is_simd)) in temp_slots.iter().enumerate() {
                            if is_simd {
                                self.asm.neon_load_128_offset(i as u8, AReg::X29, -slot);
                            } else {
                                self.asm.mov_reg_mem(RET_REGS_ARM[i], AReg::X29, -slot);
                            }
                        }
                        if !self.scope_cleanups.is_empty() {
                            for i in 0..n {
                                self.asm.push_reg(RET_REGS_ARM[i]);
                            }
                            for cleanup in self.scope_cleanups.clone().iter().rev() {
                                self.emit_cleanup(cleanup);
                            }
                            for i in (0..n).rev() {
                                self.asm.pop_reg(RET_REGS_ARM[i]);
                            }
                        }
                        if let Some(span_id) = self.current_func_span_id {
                            let exit_addr =
                                self.get_host_symbol("neolang_profile_exit").unwrap_or(0);
                            for i in 0..n {
                                self.asm.push_reg(RET_REGS_ARM[i]);
                            }
                            self.asm.mov_reg_imm64(AReg::X0, span_id as u64);
                            self.asm.mov_reg_imm64(AReg::X11, exit_addr as u64);
                            self.asm.call_reg(AReg::X11);
                            for i in (0..n).rev() {
                                self.asm.pop_reg(RET_REGS_ARM[i]);
                            }
                        }
                    } else {
                        // Sret mode: pointer is in sret_slot
                        if let Some(slot) = self.sret_slot {
                            self.asm.mov_reg_mem(AReg::X8, AReg::X29, -slot);
                            for (i, &(tslot, _)) in temp_slots.iter().enumerate() {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -tslot);
                                self.asm.mov_mem_reg(AReg::X8, (i as i32) * 8, AReg::X10);
                            }
                        }
                        if !self.scope_cleanups.is_empty() {
                            for cleanup in self.scope_cleanups.clone().iter().rev() {
                                self.emit_cleanup(cleanup);
                            }
                        }
                        if let Some(span_id) = self.current_func_span_id {
                            let exit_addr =
                                self.get_host_symbol("neolang_profile_exit").unwrap_or(0);
                            self.asm.mov_reg_imm64(AReg::X0, span_id as u64);
                            self.asm.mov_reg_imm64(AReg::X11, exit_addr as u64);
                            self.asm.call_reg(AReg::X11);
                        }
                    }
                } else {
                    let ret_ty = fdef.map(|f| f.ret_type);
                    let is_two_word = ret_ty.map_or(false, |t| self.sema.is_two_word_type(t));
                    if let Some(&e) = ret_exprs.first() {
                        if is_two_word {
                            let res_reg = self.compile_expr_with_type(e, ret_ty);
                            self.asm.mov_reg_mem(AReg::X1, res_reg, 8);
                            self.asm.mov_reg_mem(AReg::X0, res_reg, 0);
                        } else {
                            self.compile_expr_to(e, ArmDest::Return, ret_ty);
                        }
                    } else {
                        self.asm.mov_reg_imm64(AReg::X0, 0);
                    }
                    if !self.scope_cleanups.is_empty() {
                        self.asm.push_reg(AReg::X0);
                        if is_two_word {
                            self.asm.push_reg(AReg::X1);
                        }
                        for cleanup in self.scope_cleanups.clone().iter().rev() {
                            self.emit_cleanup(cleanup);
                        }
                        if is_two_word {
                            self.asm.pop_reg(AReg::X1);
                        }
                        self.asm.pop_reg(AReg::X0);
                    }
                    if let Some(span_id) = self.current_func_span_id {
                        let exit_addr = self.get_host_symbol("neolang_profile_exit").unwrap_or(0);
                        self.asm.push_reg(AReg::X0);
                        if is_two_word {
                            self.asm.push_reg(AReg::X1);
                        }
                        self.asm.mov_reg_imm64(AReg::X0, span_id as u64);
                        self.asm.mov_reg_imm64(AReg::X11, exit_addr as u64);
                        self.asm.call_reg(AReg::X11);
                        if is_two_word {
                            self.asm.pop_reg(AReg::X1);
                        }
                        self.asm.pop_reg(AReg::X0);
                    }
                }
                self.emit_epilogue();
            }
            StmtKind::MultiAssign { targets, values } => {
                self.compile_multi_assign(targets, values);
            }
            StmtKind::Expr(expr_id) => {
                let r = self.compile_expr(expr_id);
                if r != AReg::X0 {
                    self.asm.mov_reg_reg(AReg::X0, r);
                }
            }
            StmtKind::Break => {
                if let Some(ctx) = self.loop_stack.last() {
                    if self.scope_cleanups.len() > ctx.scope_cleanup_depth {
                        for cleanup in self.scope_cleanups[ctx.scope_cleanup_depth..]
                            .to_vec()
                            .iter()
                            .rev()
                        {
                            self.emit_cleanup(cleanup);
                        }
                    }
                }
                let patch = self.asm.code.len();
                self.asm.jmp_rel32(0);
                if let Some(ctx) = self.loop_stack.last_mut() {
                    ctx.break_patches.push(patch);
                }
            }
            StmtKind::Continue => {
                if let Some(ctx) = self.loop_stack.last() {
                    if self.scope_cleanups.len() > ctx.scope_cleanup_depth {
                        for cleanup in self.scope_cleanups[ctx.scope_cleanup_depth..]
                            .to_vec()
                            .iter()
                            .rev()
                        {
                            self.emit_cleanup(cleanup);
                        }
                    }
                }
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
            StmtKind::Loop {
                var,
                range,
                body,
                where_cond,
            } => {
                if var.1 == 0 && range.0 == u32::MAX {
                    let loop_start = self.asm.code.len();
                    self.loop_stack.push(LoopContext {
                        break_patches: Vec::new(),
                        continue_target: Some(loop_start),
                        continue_patches: Vec::new(),
                        scope_cleanup_depth: self.scope_cleanups.len(),
                    });

                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }

                    while self.scope_cleanups.len()
                        > self
                            .loop_stack
                            .last()
                            .map(|c| c.scope_cleanup_depth)
                            .unwrap_or(0)
                    {
                        let cleanup = self.scope_cleanups.pop().unwrap();
                        self.emit_cleanup(&cleanup);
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
                    let loop_start = self.asm.new_label();
                    let loop_exit = self.asm.new_label();
                    self.asm.bind_label(loop_start);

                    self.compile_expr_to(
                        range,
                        ArmDest::Branch {
                            on_true: ArmBranchTarget::Fallthrough,
                            on_false: ArmBranchTarget::Jump(loop_exit),
                        },
                        Some(SemType::Bool),
                    );

                    let continue_offset = self.asm.code.len();
                    self.loop_stack.push(LoopContext {
                        break_patches: Vec::new(),
                        continue_target: Some(continue_offset),
                        continue_patches: Vec::new(),
                        scope_cleanup_depth: self.scope_cleanups.len(),
                    });

                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }

                    while self.scope_cleanups.len()
                        > self
                            .loop_stack
                            .last()
                            .map(|c| c.scope_cleanup_depth)
                            .unwrap_or(0)
                    {
                        let cleanup = self.scope_cleanups.pop().unwrap();
                        self.emit_cleanup(&cleanup);
                    }

                    self.asm.emit_b_to(ArmBranchTarget::Jump(loop_start));
                    self.asm.bind_label(loop_exit);
                    let loop_end = self.asm.code.len();
                    if let Some(ctx) = self.loop_stack.pop() {
                        for p in ctx.break_patches {
                            self.asm.patch_b(p, loop_end);
                        }
                    }
                } else {
                    let vname = &self.src[var.0 as usize..var.0 as usize + var.1 as usize];

                    let opt_field_unroll = match self.infer_expr_sem_type(range) {
                        Some(SemType::FieldRef(sid)) => {
                            let opt_tgt = if (range.0 as usize) < self.arena.exprs.len() {
                                match self.arena.exprs[range.0 as usize] {
                                    ExprKind::Call(_, args) => {
                                        let act = self.arena.expr_slice(args);
                                        if !act.is_empty() { Some(act[0]) } else { None }
                                    }
                                    ExprKind::MethodCall(base, _, _) => Some(base),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            Some((sid, opt_tgt))
                        }
                        _ => {
                            if (range.0 as usize) < self.arena.exprs.len() {
                                match self.arena.exprs[range.0 as usize] {
                                    ExprKind::Call(callee, args) => {
                                        let actual = self.arena.expr_slice(args);
                                        if !actual.is_empty() {
                                            if let ExprKind::Ident(cs, cl) =
                                                self.arena.exprs[callee.0 as usize]
                                            {
                                                let cname = &self.src
                                                    [cs as usize..cs as usize + cl as usize];
                                                if cname == "fields_of" {
                                                    match self
                                                        .resolve_expr_reflect_target(actual[0])
                                                    {
                                                        Some(SemType::Struct(sid)) => {
                                                            Some((sid, Some(actual[0])))
                                                        }
                                                        _ => None,
                                                    }
                                                } else {
                                                    None
                                                }
                                            } else {
                                                None
                                            }
                                        } else {
                                            None
                                        }
                                    }
                                    ExprKind::MethodCall(base, field_span, _) => {
                                        let mname = &self.src[field_span.0 as usize
                                            ..field_span.0 as usize + field_span.1 as usize];
                                        if mname == "fields_of" {
                                            match self.resolve_expr_reflect_target(base) {
                                                Some(SemType::Struct(sid)) => {
                                                    Some((sid, Some(base)))
                                                }
                                                _ => None,
                                            }
                                        } else {
                                            None
                                        }
                                    }
                                    _ => None,
                                }
                            } else {
                                None
                            }
                        }
                    };

                    if let Some((sid, opt_target_expr)) = opt_field_unroll {
                        if (sid as usize) < self.sema.structs.len() {
                            let base_loc = if let Some(target) = opt_target_expr {
                                if let Some(SemType::Struct(_)) = self.infer_expr_sem_type(target) {
                                    if let ExprKind::Ident(s, l) =
                                        self.arena.exprs[target.0 as usize]
                                    {
                                        let tname = &self.src[s as usize..s as usize + l as usize];
                                        if let Some(&loc) = self.var_map.get(tname) {
                                            Some(loc)
                                        } else {
                                            let b_reg = self.compile_expr(target);
                                            let loc = self.alloc_var();
                                            match loc {
                                                ArmVarLoc::Register(r) => {
                                                    self.asm.mov_reg_reg(r, b_reg)
                                                }
                                                ArmVarLoc::Stack(off) => {
                                                    self.asm.mov_mem_reg(AReg::X29, -off, b_reg)
                                                }
                                            }
                                            Some(loc)
                                        }
                                    } else {
                                        let b_reg = self.compile_expr(target);
                                        let loc = self.alloc_var();
                                        match loc {
                                            ArmVarLoc::Register(r) => {
                                                self.asm.mov_reg_reg(r, b_reg)
                                            }
                                            ArmVarLoc::Stack(off) => {
                                                self.asm.mov_mem_reg(AReg::X29, -off, b_reg)
                                            }
                                        }
                                        Some(loc)
                                    }
                                } else {
                                    None
                                }
                            } else {
                                None
                            };

                            let sdef = &self.sema.structs[sid as usize];
                            let fields: Vec<(String, u32, u32, SemType)> = sdef
                                .fields
                                .iter()
                                .map(|f| {
                                    (
                                        f.name.to_string(),
                                        f.offset as u32,
                                        f.ty.size_bytes(self.sema) as u32,
                                        f.ty,
                                    )
                                })
                                .collect();
                            for f in &fields {
                                self.active_field_unrolls.push(ArmActiveFieldUnroll {
                                    var_name: vname.to_string(),
                                    field_name: f.0.clone(),
                                    field_offset: f.1,
                                    field_size: f.2,
                                    field_ty: f.3,
                                    base_loc,
                                });
                                for &b in self.arena.stmt_slice(body) {
                                    self.compile_stmt(b);
                                }
                                self.active_field_unrolls.pop();
                            }
                            return;
                        }
                    }

                    let loc = self.alloc_var();
                    self.var_map.insert(vname, loc);
                    self.var_states
                        .insert(vname, (crate::sema::VarState::Init, 0));

                    let opt_slice_elem_ty = match self.infer_expr_sem_type(range) {
                        Some(SemType::Slice(elem_id)) => Some(
                            self.sema
                                .types
                                .get(elem_id as usize)
                                .copied()
                                .unwrap_or(SemType::I32),
                        ),
                        Some(SemType::Struct(sid)) => {
                            if let Some(sdef) = self.sema.structs.get(sid as usize) {
                                if sdef.name.contains("Slice")
                                    || (sdef.fields.len() == 2
                                        && sdef.fields[0].name.as_ref() == "ptr")
                                {
                                    Some(SemType::I32)
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };

                    if let ExprKind::Binary(BinaryOp::Range, start_expr, end_expr) =
                        self.arena.exprs[range.0 as usize]
                    {
                        self.var_types.insert(vname, SemType::I32);
                        let start_reg = self.compile_expr(start_expr);
                        match loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, start_reg),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_mem_reg(AReg::X29, -off, start_reg)
                            }
                        }

                        let end_reg = self.compile_expr(end_expr);
                        let end_loc = self.alloc_var();
                        match end_loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, end_reg),
                            ArmVarLoc::Stack(off) => self.asm.mov_mem_reg(AReg::X29, -off, end_reg),
                        }

                        let loop_start = self.asm.code.len();
                        match (loc, end_loc) {
                            (ArmVarLoc::Register(r), ArmVarLoc::Register(er)) => {
                                self.asm.cmp_reg_reg(r, er)
                            }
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

                        let mut skip_where_patches: Vec<(usize, ArmCond)> = Vec::new();
                        if let Some(wc) = where_cond {
                            let (skip, cond) = self.compile_cond_branch_if_false(wc);
                            skip_where_patches.push((skip, cond));
                        }

                        self.loop_stack.push(LoopContext {
                            break_patches: Vec::new(),
                            continue_target: None,
                            continue_patches: Vec::new(),
                            scope_cleanup_depth: self.scope_cleanups.len(),
                        });

                        for &b in self.arena.stmt_slice(body) {
                            self.compile_stmt(b);
                        }

                        while self.scope_cleanups.len()
                            > self
                                .loop_stack
                                .last()
                                .map(|c| c.scope_cleanup_depth)
                                .unwrap_or(0)
                        {
                            let cleanup = self.scope_cleanups.pop().unwrap();
                            self.emit_cleanup(&cleanup);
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
                        self.asm.patch_b_cond(jge_offset, loop_end, ArmCond::Ge);
                        if let Some(ctx) = self.loop_stack.pop() {
                            for p in ctx.break_patches {
                                self.asm.patch_b(p, loop_end);
                            }
                            for p in ctx.continue_patches {
                                self.asm.patch_b(p, cont_target);
                            }
                        }
                        for (p, cond) in skip_where_patches {
                            self.asm.patch_b_cond(p, cont_target, cond);
                        }
                    } else if let Some(elem_ty) = opt_slice_elem_ty {
                        self.var_types.insert(vname, elem_ty);
                        let elem_size = elem_ty.size_bytes(self.sema).max(1);
                        let is_struct_elem = matches!(elem_ty, SemType::Struct(_));

                        let slice_ptr_reg = self.compile_expr(range);
                        let buf_loc = self.alloc_var();
                        let len_loc = self.alloc_var();
                        let idx_loc = self.alloc_var();

                        self.asm.mov_reg_mem(AReg::X12, slice_ptr_reg, 0); // buffer ptr
                        self.asm.mov_reg_mem(AReg::X13, slice_ptr_reg, 8); // len

                        match buf_loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X12),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_mem_reg(AReg::X29, -off, AReg::X12)
                            }
                        }
                        match len_loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X13),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_mem_reg(AReg::X29, -off, AReg::X13)
                            }
                        }
                        self.asm.mov_reg_imm64(AReg::X12, 0);
                        match idx_loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X12),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_mem_reg(AReg::X29, -off, AReg::X12)
                            }
                        }

                        let loop_start = self.asm.code.len();
                        match (idx_loc, len_loc) {
                            (ArmVarLoc::Register(ir), ArmVarLoc::Register(lr)) => {
                                self.asm.cmp_reg_reg(ir, lr)
                            }
                            (ArmVarLoc::Register(ir), ArmVarLoc::Stack(loff)) => {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -loff);
                                self.asm.cmp_reg_reg(ir, AReg::X10);
                            }
                            (ArmVarLoc::Stack(ioff), ArmVarLoc::Register(lr)) => {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -ioff);
                                self.asm.cmp_reg_reg(AReg::X10, lr);
                            }
                            (ArmVarLoc::Stack(ioff), ArmVarLoc::Stack(loff)) => {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -ioff);
                                self.asm.mov_reg_mem(AReg::X11, AReg::X29, -loff);
                                self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                            }
                        }

                        let jge_offset = self.asm.code.len();
                        self.asm.jcc_rel32(ArmCond::Ge, 0);

                        // Load current element into `loc`
                        match idx_loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(AReg::X10, r),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off)
                            }
                        }
                        self.asm.mov_reg_imm64(AReg::X11, elem_size as u64);
                        self.asm.imul_reg_reg(AReg::X10, AReg::X11);
                        match buf_loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(AReg::X11, r),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_reg_mem(AReg::X11, AReg::X29, -off)
                            }
                        }
                        self.asm.add_reg_reg(AReg::X11, AReg::X10); // X11 = buf_ptr + idx * elem_size

                        if is_struct_elem {
                            match loc {
                                ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X11),
                                ArmVarLoc::Stack(off) => {
                                    self.asm.mov_mem_reg(AReg::X29, -off, AReg::X11)
                                }
                            }
                        } else {
                            if elem_size == 1 {
                                self.asm.mov_reg_mem8(AReg::X10, AReg::X11, 0);
                            } else if elem_size == 2 {
                                self.asm.mov_reg_mem16(AReg::X10, AReg::X11, 0);
                            } else if elem_size <= 4 {
                                self.asm.mov_reg_mem32(AReg::X10, AReg::X11, 0);
                            } else {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X11, 0);
                            }
                            match loc {
                                ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X10),
                                ArmVarLoc::Stack(off) => {
                                    self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10)
                                }
                            }
                        }

                        let mut skip_where_patches: Vec<(usize, ArmCond)> = Vec::new();
                        if let Some(wc) = where_cond {
                            let (skip, cond) = self.compile_cond_branch_if_false(wc);
                            skip_where_patches.push((skip, cond));
                        }

                        self.loop_stack.push(LoopContext {
                            break_patches: Vec::new(),
                            continue_target: None,
                            continue_patches: Vec::new(),
                            scope_cleanup_depth: self.scope_cleanups.len(),
                        });

                        for &b in self.arena.stmt_slice(body) {
                            self.compile_stmt(b);
                        }

                        while self.scope_cleanups.len()
                            > self
                                .loop_stack
                                .last()
                                .map(|c| c.scope_cleanup_depth)
                                .unwrap_or(0)
                        {
                            let cleanup = self.scope_cleanups.pop().unwrap();
                            self.emit_cleanup(&cleanup);
                        }

                        let cont_target = self.asm.code.len();
                        self.asm.mov_reg_imm64(AReg::X11, 1);
                        match idx_loc {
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
                        self.asm.patch_b_cond(jge_offset, loop_end, ArmCond::Ge);
                        if let Some(ctx) = self.loop_stack.pop() {
                            for p in ctx.break_patches {
                                self.asm.patch_b(p, loop_end);
                            }
                            for p in ctx.continue_patches {
                                self.asm.patch_b(p, cont_target);
                            }
                        }
                        for (p, cond) in skip_where_patches {
                            self.asm.patch_b_cond(p, cont_target, cond);
                        }
                    } else {
                        self.var_types.insert(vname, SemType::I32);
                        self.asm.mov_reg_imm64(AReg::X10, 0);
                        match loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X10),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10)
                            }
                        }

                        let end_reg = self.compile_expr(range);
                        let end_loc = self.alloc_var();
                        match end_loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, end_reg),
                            ArmVarLoc::Stack(off) => self.asm.mov_mem_reg(AReg::X29, -off, end_reg),
                        }

                        let loop_start = self.asm.code.len();
                        match (loc, end_loc) {
                            (ArmVarLoc::Register(r), ArmVarLoc::Register(er)) => {
                                self.asm.cmp_reg_reg(r, er)
                            }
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

                        let mut skip_where_patches: Vec<(usize, ArmCond)> = Vec::new();
                        if let Some(wc) = where_cond {
                            let (skip, cond) = self.compile_cond_branch_if_false(wc);
                            skip_where_patches.push((skip, cond));
                        }

                        self.loop_stack.push(LoopContext {
                            break_patches: Vec::new(),
                            continue_target: None,
                            continue_patches: Vec::new(),
                            scope_cleanup_depth: self.scope_cleanups.len(),
                        });

                        for &b in self.arena.stmt_slice(body) {
                            self.compile_stmt(b);
                        }

                        while self.scope_cleanups.len()
                            > self
                                .loop_stack
                                .last()
                                .map(|c| c.scope_cleanup_depth)
                                .unwrap_or(0)
                        {
                            let cleanup = self.scope_cleanups.pop().unwrap();
                            self.emit_cleanup(&cleanup);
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
                        self.asm.patch_b_cond(jge_offset, loop_end, ArmCond::Ge);
                        if let Some(ctx) = self.loop_stack.pop() {
                            for p in ctx.break_patches {
                                self.asm.patch_b(p, loop_end);
                            }
                            for p in ctx.continue_patches {
                                self.asm.patch_b(p, cont_target);
                            }
                        }
                        for (p, cond) in skip_where_patches {
                            self.asm.patch_b_cond(p, cont_target, cond);
                        }
                    }
                }
            }
            StmtKind::Scope { body } => {
                let prev_cleanups = self.scope_cleanups.len();
                let prev_tasks = self.scope_tasks.len();
                for &b in self.arena.stmt_slice(body) {
                    self.compile_stmt(b);
                }
                while self.scope_cleanups.len() > prev_cleanups {
                    let cleanup = self.scope_cleanups.pop().unwrap();
                    self.emit_cleanup(&cleanup);
                }
                let host_join = self.get_host_symbol("neolang_join_task").unwrap_or(0);
                for i in prev_tasks..self.scope_tasks.len() {
                    let off = self.scope_tasks[i];
                    self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                    self.asm.mov_reg_imm64(AReg::X11, host_join as u64);
                    self.asm.call_reg(AReg::X11);
                }
                self.scope_tasks.truncate(prev_tasks);
            }
            StmtKind::Profile { name, body } => {
                let span_name = if name.1 > 0 {
                    let raw = &self.src[name.0 as usize..name.0 as usize + name.1 as usize];
                    raw.trim_matches('"').to_string()
                } else {
                    format!("profile_span_{}", name.0)
                };
                let span_id = crate::profiler::GLOBAL_REGISTRY.register(
                    span_name,
                    self.file_name
                        .clone()
                        .unwrap_or_else(|| "unknown".to_string()),
                    0,
                    0,
                );

                if self.profiling_enabled {
                    let enter_addr = self.get_host_symbol("neolang_profile_enter").unwrap_or(0);
                    self.asm.mov_reg_imm64(AReg::X0, span_id as u64);
                    self.asm.mov_reg_imm64(AReg::X11, enter_addr as u64);
                    self.asm.call_reg(AReg::X11);

                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }

                    let exit_addr = self.get_host_symbol("neolang_profile_exit").unwrap_or(0);
                    self.asm.mov_reg_imm64(AReg::X0, span_id as u64);
                    self.asm.mov_reg_imm64(AReg::X11, exit_addr as u64);
                    self.asm.call_reg(AReg::X11);
                } else {
                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }
                }
            }
            StmtKind::Parallel { body } => {
                for (_, k, (_, bc)) in &self.var_states.entries {
                    if *bc > 0 {
                        self.errors.push(format!(
                            "Active borrow of {} cannot cross suspension point",
                            k
                        ));
                        break;
                    }
                }
                let stmts = self.arena.stmt_slice(body);
                let mut dispatched_sys: Vec<(&str, TableAccessMask)> = Vec::new();
                for &b in stmts {
                    let call_expr = match self.arena.stmts[b.0 as usize] {
                        StmtKind::Expr(e) => Some(e),
                        _ => None,
                    };
                    if let Some(e) = call_expr {
                        let inner_call = match self.arena.exprs[e.0 as usize] {
                            ExprKind::Call(callee, _) => Some(callee),
                            ExprKind::Spawn(sub) => match self.arena.exprs[sub.0 as usize] {
                                ExprKind::Call(callee, _) => Some(callee),
                                _ => None,
                            },
                            _ => None,
                        };
                        if let Some(callee) = inner_call {
                            if let ExprKind::Ident(cs, cl) = self.arena.exprs[callee.0 as usize] {
                                let cname = &self.src[cs as usize..cs as usize + cl as usize];
                                if let Some(&sys_id) = self.sema.sys_map.get(cname) {
                                    let mask = self.sema.get_or_compute_sys_mask(
                                        sys_id,
                                        self.arena,
                                        self.src,
                                        self.tokens,
                                    );
                                    dispatched_sys.push((cname, mask));
                                }
                            }
                        }
                    }
                }
                for i in 0..dispatched_sys.len() {
                    for j in (i + 1)..dispatched_sys.len() {
                        let (name_a, mask_a) = dispatched_sys[i];
                        let (name_b, mask_b) = dispatched_sys[j];
                        if mask_a.conflicts_with(mask_b) {
                            self.errors.push(format!(
                                "Concurrency race hazard detected between sys '{}' and '{}' in parallel block",
                                name_a, name_b
                            ));
                        }
                    }
                }

                let prev_tasks = self.scope_tasks.len();
                let stmts = self.arena.stmt_slice(body);
                for &b in stmts {
                    match self.arena.stmts[b.0 as usize] {
                        StmtKind::Expr(e)
                            if matches!(self.arena.exprs[e.0 as usize], ExprKind::Call(..)) =>
                        {
                            self.compile_spawn(e);
                        }
                        _ => self.compile_stmt(b),
                    }
                }
                let host_join = self.get_host_symbol("neolang_join_task").unwrap_or(0);
                for i in prev_tasks..self.scope_tasks.len() {
                    let off = self.scope_tasks[i];
                    self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                    self.asm.mov_reg_imm64(AReg::X11, host_join as u64);
                    self.asm.call_reg(AReg::X11);
                }
                self.scope_tasks.truncate(prev_tasks);
            }
            StmtKind::ParallelLoop {
                var, range, body, ..
            } => {
                let vname = &self.src[var.0 as usize..var.0 as usize + var.1 as usize];

                if let ExprKind::Binary(BinaryOp::Range, start_expr, end_expr) =
                    self.arena.exprs[range.0 as usize]
                {
                    let mut spilled_regs: Vec<(&'a str, AReg, i32)> = Vec::new();
                    for (_, k, v) in self.var_map.entries.iter_mut() {
                        if let ArmVarLoc::Register(r) = *v {
                            let off = self.reg_alloc.alloc_stack_bytes(16);
                            self.asm.mov_mem_reg(AReg::X29, -off, r);
                            spilled_regs.push((*k, r, off));
                            *v = ArmVarLoc::Stack(off);
                        }
                    }

                    let sp_slot = self.reg_alloc.alloc_stack_bytes(8);
                    let idx_slot = self.reg_alloc.alloc_stack_bytes(8);
                    let chunk_end_slot = self.reg_alloc.alloc_stack_bytes(8);
                    let parent_slot = self.reg_alloc.alloc_stack_bytes(8);
                    let next_slot = self.reg_alloc.alloc_stack_bytes(8);
                    let chunk_slot = self.reg_alloc.alloc_stack_bytes(8);
                    let end_slot = self.reg_alloc.alloc_stack_bytes(8);
                    let worker_fp_slot = self.reg_alloc.alloc_stack_bytes(8);

                    let host_par_loop = self.get_host_symbol("neolang_par_loop").unwrap_or(0);

                    let s_reg = self.compile_expr(start_expr);
                    self.asm.push_reg(s_reg);

                    let e_reg = self.compile_expr(end_expr);
                    if e_reg != AReg::X1 {
                        self.asm.mov_reg_reg(AReg::X1, e_reg);
                    }
                    self.asm.pop_reg(AReg::X0);

                    self.asm.emit_u32(0x910003EA);
                    self.asm.mov_mem_reg(AReg::X29, -sp_slot, AReg::X10);
                    self.asm.mov_reg_reg(AReg::X2, AReg::X29);

                    let adr_patch = self.asm.code.len();
                    self.asm.emit_u32(0x10000000 | 3);

                    self.asm.mov_reg_imm64(AReg::X11, host_par_loop as u64);
                    self.asm.call_reg(AReg::X11);

                    let jmp_after = self.asm.code.len();
                    self.asm.jmp_rel32(0);

                    let worker_entry = self.asm.code.len();
                    let diff = (worker_entry as i64) - (adr_patch as i64);
                    let imm21 = (diff as u32) & 0x1FFFFF;
                    let adr_insn =
                        0x10000000 | ((imm21 & 3) << 29) | (((imm21 >> 2) & 0x7FFFF) << 5) | 3;
                    self.asm.code[adr_patch..adr_patch + 4]
                        .copy_from_slice(&adr_insn.to_le_bytes());

                    self.asm.prologue_shrink_wrapped(5);
                    self.asm.mov_reg_reg(AReg::X19, AReg::X0);
                    self.asm.mov_reg_reg(AReg::X20, AReg::X1);
                    self.asm.mov_reg_reg(AReg::X21, AReg::X2);
                    self.asm.mov_reg_reg(AReg::X22, AReg::X3);
                    self.asm.mov_reg_reg(AReg::X23, AReg::X29);

                    self.asm.mov_reg_mem(AReg::X11, AReg::X19, -sp_slot);
                    self.asm.sub_reg_reg_3(AReg::X9, AReg::X19, AReg::X11);
                    self.asm.add_reg_imm(AReg::X9, AReg::X9, 15);
                    self.asm.emit_u32(0x927CED29);

                    self.asm.emit_u32(0x910003F8);
                    self.asm.emit_u32(0xCB2963FF);

                    self.asm.sub_reg_reg_3(AReg::X10, AReg::X19, AReg::X9);
                    self.asm.emit_u32(0x910003EB);
                    self.asm.mov_reg_reg(AReg::X12, AReg::X9);

                    let copy_loop = self.asm.code.len();
                    self.asm.cmp_reg_imm32(AReg::X12, 0);
                    let copy_done_b = self.asm.code.len();
                    self.asm.jcc_rel32(ArmCond::Le, 0);
                    self.asm.mov_reg_mem(AReg::X13, AReg::X10, 0);
                    self.asm.mov_mem_reg(AReg::X11, 0, AReg::X13);
                    self.asm.add_reg_imm(AReg::X10, AReg::X10, 8);
                    self.asm.add_reg_imm(AReg::X11, AReg::X11, 8);
                    self.asm.sub_reg_imm(AReg::X12, AReg::X12, 8);
                    let copy_back = (copy_loop as i64) - (self.asm.code.len() as i64);
                    self.asm.jmp_rel32(copy_back as i32);
                    let copy_end = self.asm.code.len();
                    self.asm.patch_b_cond(copy_done_b, copy_end, ArmCond::Le);

                    self.asm.mov_reg_reg(AReg::X29, AReg::X24);
                    self.asm.mov_mem_reg(AReg::X29, -parent_slot, AReg::X19);
                    self.asm.mov_mem_reg(AReg::X29, -next_slot, AReg::X20);
                    self.asm.mov_mem_reg(AReg::X29, -chunk_slot, AReg::X21);
                    self.asm.mov_mem_reg(AReg::X29, -end_slot, AReg::X22);
                    self.asm.mov_mem_reg(AReg::X29, -worker_fp_slot, AReg::X23);

                    let chunk_loop = self.asm.code.len();
                    self.asm.mov_reg_mem(AReg::X10, AReg::X29, -next_slot);
                    self.asm.mov_reg_mem(AReg::X11, AReg::X29, -chunk_slot);
                    self.asm.emit_u32(0xC85FFD4C);
                    self.asm.add_reg_reg_3(AReg::X13, AReg::X12, AReg::X11);
                    self.asm.emit_u32(0xC80EFD4D);
                    self.asm.emit_u32(0x35FFFFAE);

                    self.asm.mov_reg_mem(AReg::X14, AReg::X29, -end_slot);
                    self.asm.cmp_reg_reg(AReg::X12, AReg::X14);
                    let exit_bge = self.asm.code.len();
                    self.asm.jcc_rel32(ArmCond::Ge, 0);

                    self.asm.cmp_reg_reg(AReg::X13, AReg::X14);
                    let skip_clamp = self.asm.code.len();
                    self.asm.jcc_rel32(ArmCond::Le, 0);
                    self.asm.mov_reg_reg(AReg::X13, AReg::X14);
                    let after_clamp = self.asm.code.len();
                    self.asm.patch_b_cond(skip_clamp, after_clamp, ArmCond::Le);

                    self.asm.mov_mem_reg(AReg::X29, -idx_slot, AReg::X12);
                    self.asm.mov_mem_reg(AReg::X29, -chunk_end_slot, AReg::X13);

                    let loop_start = self.asm.code.len();
                    self.asm.mov_reg_mem(AReg::X10, AReg::X29, -idx_slot);
                    self.asm.mov_reg_mem(AReg::X11, AReg::X29, -chunk_end_slot);
                    self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                    let chunk_done_bge = self.asm.code.len();
                    self.asm.jcc_rel32(ArmCond::Ge, 0);
                    self.asm.patch_b_cond(chunk_done_bge, chunk_loop, ArmCond::Ge);

                    self.loop_stack.push(LoopContext {
                        break_patches: vec![exit_bge],
                        continue_target: None,
                        continue_patches: Vec::new(),
                        scope_cleanup_depth: self.scope_cleanups.len(),
                    });

                    let prev_loc = self.var_map.get(vname).copied();
                    self.var_map.insert(vname, ArmVarLoc::Stack(idx_slot));

                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }

                    while self.scope_cleanups.len()
                        > self
                            .loop_stack
                            .last()
                            .map(|c| c.scope_cleanup_depth)
                            .unwrap_or(0)
                    {
                        let cleanup = self.scope_cleanups.pop().unwrap();
                        self.emit_cleanup(&cleanup);
                    }

                    if let Some(ploc) = prev_loc {
                        self.var_map.insert(vname, ploc);
                    }

                    let cont_target = self.asm.code.len();
                    self.asm.mov_reg_mem(AReg::X10, AReg::X29, -idx_slot);
                    self.asm.add_reg_imm(AReg::X10, AReg::X10, 1);
                    self.asm.mov_mem_reg(AReg::X29, -idx_slot, AReg::X10);

                    let back_diff = (loop_start as i64) - (self.asm.code.len() as i64);
                    self.asm.jmp_rel32(back_diff as i32);

                    let worker_loop_end = self.asm.code.len();
                    if let Some(ctx) = self.loop_stack.pop() {
                        for p in ctx.break_patches {
                            self.asm.patch_b_cond(p, worker_loop_end, ArmCond::Ge);
                        }
                        for p in ctx.continue_patches {
                            self.asm.patch_b(p, cont_target);
                        }
                    }

                    self.asm.mov_reg_mem(AReg::X29, AReg::X29, -worker_fp_slot);
                    self.asm.epilogue_shrink_wrapped(5);

                    let after_worker = self.asm.code.len();
                    self.asm.patch_b(jmp_after, after_worker);

                    for (k, r, off) in spilled_regs {
                        self.asm.mov_reg_mem(r, AReg::X29, -off);
                        self.var_map.insert(k, ArmVarLoc::Register(r));
                    }
                }
            }
            StmtKind::With {
                is_mut,
                target,
                alias,
                body,
            } => {
                let is_bare_ident =
                    matches!(self.arena.exprs[target.0 as usize], ExprKind::Ident(..));
                let mut curr = target;
                let mut is_place = false;
                let mut root_name: Option<&str> = None;
                loop {
                    match self.arena.exprs[curr.0 as usize] {
                        ExprKind::Ident(s, l) => {
                            is_place = true;
                            root_name = Some(&self.src[s as usize..s as usize + l as usize]);
                            break;
                        }
                        ExprKind::Path(spans) => {
                            is_place = true;
                            let sl = self.arena.span_slice(spans);
                            if let Some(&first) = sl.first() {
                                root_name = Some(
                                    &self.src
                                        [first.0 as usize..first.0 as usize + first.1 as usize],
                                );
                            }
                            break;
                        }
                        ExprKind::FieldAccess(base, _) | ExprKind::IndexAccess(base, _) => {
                            curr = base;
                        }
                        _ => break,
                    }
                }
                let is_borrow_block = if is_bare_ident {
                    let tname = root_name.unwrap();
                    let var_ty = self.var_types.get(tname).copied();
                    let type_name = var_ty.and_then(|ty| self.sema.type_name_of(ty));
                    let has_scope = type_name
                        .and_then(|tn| self.sema.find_scope_binding(tn))
                        .is_some();
                    !has_scope
                } else if is_place {
                    let target_ty = self.infer_expr_sem_type(target);
                    let type_name = target_ty.and_then(|ty| self.sema.type_name_of(ty));
                    let has_scope = type_name
                        .and_then(|tn| self.sema.find_scope_binding(tn))
                        .is_some();
                    !has_scope
                } else {
                    false
                };

                if is_borrow_block {
                    if let Some(tname) = root_name {
                        if let Some(&(st, bc)) = self.var_states.get(tname) {
                            if is_mut && bc > 0 {
                                self.errors.push(format!(
                                    "Active mutable borrow of {} already exists",
                                    tname
                                ));
                            }
                            self.var_states.insert(tname, (st, bc + 1));
                        }
                    }
                    let mut saved_alias: Option<(
                        &str,
                        Option<SemType>,
                        Option<(crate::sema::VarState, u32)>,
                    )> = None;
                    if let Some(a) = alias {
                        let aname = &self.src[a.0 as usize..a.0 as usize + a.1 as usize];
                        let target_ty = self.infer_expr_sem_type(target);
                        let val_reg = self.compile_expr(target);
                        let prev_ty = self.var_types.get(aname).copied();
                        let prev_state = self.var_states.get(aname).copied();
                        saved_alias = Some((aname, prev_ty, prev_state));
                        if let Some(tty) = target_ty {
                            self.var_types.insert(aname, tty);
                        }
                        self.var_states
                            .insert(aname, (crate::sema::VarState::Init, 0));
                        let loc = if let Some(&loc) = self.var_map.get(aname) {
                            loc
                        } else {
                            let l = self.alloc_var();
                            self.var_map.insert(aname, l);
                            l
                        };
                        match loc {
                            ArmVarLoc::Register(r) => {
                                if r != val_reg {
                                    self.asm.mov_reg_reg(r, val_reg);
                                }
                            }
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_mem_reg(AReg::X29, -off, val_reg);
                            }
                        }
                    }
                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }
                    if let Some((aname, prev_ty, prev_state)) = saved_alias {
                        if let Some(pt) = prev_ty {
                            self.var_types.insert(aname, pt);
                        }
                        if let Some(ps) = prev_state {
                            self.var_states.insert(aname, ps);
                        }
                    }
                    if let Some(tname) = root_name {
                        if let Some(&(st, bc)) = self.var_states.get(tname) {
                            self.var_states.insert(tname, (st, bc.saturating_sub(1)));
                        }
                    }
                } else {
                    // Scoped Container Protocol
                    let (receiver_expr, enter_fname) = self.extract_scope_info(target);
                    let enter_res = self.compile_expr(target);

                    let cleanup = if let Some(exit_fid) =
                        self.resolve_scope_exit(receiver_expr, enter_fname)
                    {
                        let recv_expr = receiver_expr.unwrap_or(target);
                        let mut token_stack_offset = None;
                        if self.sema.functions[exit_fid as usize].params.len() >= 2 {
                            let off = self.reg_alloc.alloc_stack_bytes(8);
                            self.asm.mov_mem_reg(AReg::X29, -off, enter_res);
                            token_stack_offset = Some(off);
                        }
                        Some(ArmScopeExitCleanup {
                            exit_fid,
                            receiver_expr: recv_expr,
                            token_stack_offset,
                        })
                    } else {
                        None
                    };

                    if let Some(ref c) = cleanup {
                        self.scope_cleanups
                            .push(ArmScopeCleanup::ScopeWith(c.clone()));
                    }

                    for &b in self.arena.stmt_slice(body) {
                        self.compile_stmt(b);
                    }

                    if let Some(_) = cleanup {
                        let c = self.scope_cleanups.pop().unwrap();
                        self.emit_cleanup(&c);
                    }
                }
            }
            StmtKind::Defer(expr) => {
                self.scope_cleanups.push(ArmScopeCleanup::Defer(expr));
            }
        }
    }

    fn extract_scope_info(&self, expr_id: ExprId) -> (Option<ExprId>, Option<&'a str>) {
        if matches!(
            self.arena.exprs[expr_id.0 as usize],
            ExprKind::MethodCall(..) | ExprKind::Call(..)
        ) {
            if let Some((root, fid, _)) = self.try_unravel_set_call(expr_id) {
                let fname = self.sema.functions[fid as usize].name.as_str();
                match root {
                    ArmSetCallRoot::Method(base, _) => return (Some(base), Some(fname)),
                    ArmSetCallRoot::Direct(_) => return (None, Some(fname)),
                }
            }
        }
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::MethodCall(base, mspan, _) => {
                let mname = &self.src[mspan.0 as usize..mspan.0 as usize + mspan.1 as usize];
                (Some(base), Some(mname))
            }
            ExprKind::Call(callee, _) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[callee.0 as usize] {
                    let fname = &self.src[s as usize..s as usize + l as usize];
                    (None, Some(fname))
                } else {
                    (None, None)
                }
            }
            ExprKind::Ident(..) => (Some(expr_id), None),
            _ => (None, None),
        }
    }

    fn resolve_scope_exit(
        &self,
        receiver_expr: Option<ExprId>,
        enter_fname: Option<&str>,
    ) -> Option<u32> {
        if let Some(rexpr) = receiver_expr {
            if let Some(ty) = self.infer_expr_sem_type(rexpr) {
                if let Some(tname) = self.sema.type_name_of(ty) {
                    if let Some(bind) = self.sema.find_scope_binding(tname) {
                        if let Some(exit_fn) = bind.resolve_exit_for_method(enter_fname) {
                            if let Some(&fid) = self.sema.fn_map.get(exit_fn) {
                                return Some(fid);
                            }
                        }
                    }
                }
            }
        }
        if let Some(fname) = enter_fname {
            for bind in &self.sema.binds {
                if bind.proto_name.eq_ignore_ascii_case("scope") {
                    if let Some(exit_fn) = bind.resolve_exit_for_method(Some(fname)) {
                        if let Some(&fid) = self.sema.fn_map.get(exit_fn) {
                            return Some(fid);
                        }
                    }
                }
            }
        }
        for bind in &self.sema.binds {
            if bind.proto_name.eq_ignore_ascii_case("scope") {
                if let Some(exit_fn) = bind.resolve_exit_for_method(None) {
                    if let Some(&fid) = self.sema.fn_map.get(exit_fn) {
                        return Some(fid);
                    }
                }
            }
        }
        None
    }

    fn emit_scope_exit(&mut self, cleanup: &ArmScopeExitCleanup) {
        let r = self.compile_expr(cleanup.receiver_expr);
        if r != AReg::X0 {
            self.asm.mov_reg_reg(AReg::X0, r);
        }
        if let Some(off) = cleanup.token_stack_offset {
            self.asm.mov_reg_mem(AReg::X1, AReg::X29, -off);
        }
        self.asm.call_rel32(cleanup.exit_fid);
    }

    fn emit_cleanup(&mut self, cleanup: &ArmScopeCleanup) {
        match cleanup {
            ArmScopeCleanup::ScopeWith(c) => self.emit_scope_exit(c),
            ArmScopeCleanup::DropVar {
                var_name,
                drop_fid,
                flag_offset,
            } => {
                let skip_lbl = self.asm.new_label();
                self.asm.mov_reg_mem(AReg::X16, AReg::X29, -*flag_offset);
                self.asm.cmp_reg_imm32(AReg::X16, 0);
                self.asm
                    .emit_b_cond_to(ArmCond::Eq, ArmBranchTarget::Jump(skip_lbl));
                let vname =
                    &self.src[var_name.0 as usize..var_name.0 as usize + var_name.1 as usize];
                if let Some(&loc) = self.var_map.get(vname) {
                    match loc {
                        ArmVarLoc::Register(r) => {
                            if r != AReg::X0 {
                                self.asm.mov_reg_reg(AReg::X0, r);
                            }
                        }
                        ArmVarLoc::Stack(off) => {
                            self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                        }
                    }
                }
                self.asm.call_rel32(*drop_fid);
                self.asm.bind_label(skip_lbl);
            }
            ArmScopeCleanup::Defer(expr) => {
                self.compile_expr(*expr);
            }
        }
    }

    fn try_unravel_set_call(
        &self,
        expr_id: ExprId,
    ) -> Option<(ArmSetCallRoot, u32, Vec<(&'a str, ExprId)>)> {
        let mut curr = expr_id;
        let mut setters = Vec::new();

        loop {
            match self.arena.exprs[curr.0 as usize] {
                ExprKind::MethodCall(base, mspan, margs) => {
                    let mname = &self.src[mspan.0 as usize..mspan.0 as usize + mspan.1 as usize];

                    let static_fid = match self.arena.exprs[base.0 as usize] {
                        ExprKind::Ident(s, l) => {
                            let bname = &self.src[s as usize..s as usize + l as usize];
                            if !self.var_map.contains_key(bname)
                                && !self.sema.const_map.contains_key(bname)
                            {
                                self.sema
                                    .fn_map
                                    .get(&format!("{}.{}", bname, mname))
                                    .copied()
                            } else {
                                None
                            }
                        }
                        ExprKind::Path(spans) => {
                            let sl = self.arena.span_slice(spans);
                            if sl.len() == 1 {
                                let bname = &self.src
                                    [sl[0].0 as usize..sl[0].0 as usize + sl[0].1 as usize];
                                if !self.var_map.contains_key(bname)
                                    && !self.sema.const_map.contains_key(bname)
                                {
                                    self.sema
                                        .fn_map
                                        .get(&format!("{}.{}", bname, mname))
                                        .copied()
                                } else {
                                    None
                                }
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(fid) = static_fid {
                        let fdef = &self.sema.functions[fid as usize];
                        if !fdef.set_params.is_empty() {
                            let all_match = setters
                                .iter()
                                .all(|(s, _)| fdef.set_params.iter().any(|p| p.name == *s));
                            if all_match {
                                setters.reverse();
                                return Some((ArmSetCallRoot::Direct(margs), fid, setters));
                            }
                        }
                    }

                    let ufcs_fid = self
                        .infer_expr_sem_type(base)
                        .and_then(|ty| self.sema.type_name_of(ty))
                        .and_then(|tn| self.sema.fn_map.get(&format!("{}.{}", tn, mname)).copied())
                        .or_else(|| self.sema.fn_map.get(mname).copied());
                    if let Some(fid) = ufcs_fid {
                        let fdef = &self.sema.functions[fid as usize];
                        if !fdef.set_params.is_empty() {
                            let all_match = setters
                                .iter()
                                .all(|(s, _)| fdef.set_params.iter().any(|p| p.name == *s));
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
                                let all_match = setters
                                    .iter()
                                    .all(|(s, _)| fdef.set_params.iter().any(|p| p.name == *s));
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

    fn compile_direct_fn_call(&mut self, fid: u32, args: &[ExprId]) -> AReg {
        let param_types: Vec<Option<SemType>> = self.sema.functions[fid as usize]
            .params
            .iter()
            .map(|p| Some(p.1))
            .collect();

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
        let total_args = args.len();
        let num_stack_args = total_args.saturating_sub(param_regs.len());
        let stack_bytes = ((num_stack_args * 8 + 15) & !15) as u32;

        let mut arg_slots: Vec<i32> = Vec::with_capacity(total_args);
        for (i, &arg) in args.iter().enumerate() {
            let pty = param_types.get(i).copied().flatten();
            let r = self.compile_expr_with_type(arg, pty);
            let slot = self.reg_alloc.alloc_stack_bytes(8);
            self.asm.mov_mem_reg(AReg::X29, -slot, r);
            arg_slots.push(slot);
        }

        if stack_bytes > 0 {
            self.asm.sub_sp_imm(stack_bytes);
            for i in param_regs.len()..total_args {
                let arg_off = ((i - param_regs.len()) * 8) as i32;
                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -arg_slots[i]);
                self.asm.mov_mem_reg(AReg::Sp, arg_off, AReg::X10);
            }
        }
        for i in 0..total_args.min(param_regs.len()) {
            self.asm
                .mov_reg_mem(param_regs[i], AReg::X29, -arg_slots[i]);
        }

        let fdef = &self.sema.functions[fid as usize];
        for (i, &arg) in args.iter().enumerate() {
            if let Some(param) = fdef.params.get(i) {
                if param.2 == crate::sema::PassMode::Own {
                    if let ExprKind::Ident(aspan, alen) = self.arena.exprs[arg.0 as usize] {
                        let aname = &self.src[aspan as usize..aspan as usize + alen as usize];
                        if let Some(&(st, bc)) = self.var_states.get(aname) {
                            if st == crate::sema::VarState::Moved {
                                self.errors.push(format!("Use of moved value: {}", aname));
                            } else if st == crate::sema::VarState::ConditionallyMoved {
                                self.errors
                                    .push(format!("Use of conditionally moved value: {}", aname));
                            } else if bc > 0 {
                                self.errors.push(format!(
                                    "Cannot move out of borrowed variable '{}'",
                                    aname
                                ));
                            } else {
                                self.var_states
                                    .insert(aname, (crate::sema::VarState::Moved, 0));
                                if let Some(&flag_off) = self.drop_flags.get(aname) {
                                    self.asm.mov_reg_imm64(AReg::X16, 0);
                                    self.asm.mov_mem_reg(AReg::X29, -flag_off, AReg::X16);
                                }
                            }
                        }
                    }
                }
            }
        }
        if let Some(buf_off) = self.current_sret_buffer.take() {
            self.asm.lea_reg_mem(AReg::X8, AReg::X29, -buf_off);
        }
        self.asm.call_rel32(fid);
        if stack_bytes > 0 {
            self.asm.add_sp_imm(stack_bytes);
        }
        let ret_ty = self.sema.functions[fid as usize].ret_type;
        if self.sema.is_two_word_type(ret_ty) {
            if let SemType::Enum(eid) = ret_ty {
                if (eid as usize) < self.sema.enums.len() {
                    let edef = &self.sema.enums[eid as usize];
                    for v in &edef.variants {
                        if let Some(SemType::Struct(sid)) = v.payload_types.first() {
                            let sdef = &self.sema.structs[*sid as usize];
                            let copy_size = ((sdef.total_size.max(8) + 15) as u32) & !15;
                            let next_lbl = self.asm.new_label();
                            self.asm.cmp_reg_imm32(AReg::X0, v.discriminant as i32);
                            self.asm
                                .emit_b_cond_to(ArmCond::Ne, ArmBranchTarget::Jump(next_lbl));

                            let payload_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                            self.asm.lea_reg_mem(AReg::X3, AReg::X29, -payload_off);
                            let chunks = (copy_size / 8) as i32;
                            for c in 0..chunks {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X1, c * 8);
                                self.asm.mov_mem_reg(AReg::X3, c * 8, AReg::X10);
                            }
                            self.asm.mov_reg_reg(AReg::X1, AReg::X3);
                            self.asm.bind_label(next_lbl);
                        }
                    }
                }
            }
            let struct_off = self.reg_alloc.alloc_stack_bytes(16);
            self.asm.lea_reg_mem(AReg::X2, AReg::X29, -struct_off);
            self.asm.mov_mem_reg(AReg::X2, 0, AReg::X0);
            self.asm.mov_mem_reg(AReg::X2, 8, AReg::X1);
            self.asm.mov_reg_reg(AReg::X0, AReg::X2);
        } else {
            let (copy_size, is_composite) = match ret_ty {
                SemType::Struct(sid) => {
                    let sdef = &self.sema.structs[sid as usize];
                    ((sdef.total_size.max(8) + 15) as u32, true)
                }
                _ => (0, false),
            };
            if is_composite {
                let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                let chunks = (copy_size / 8) as i32;
                for c in 0..chunks {
                    self.asm.mov_reg_mem(AReg::X10, AReg::X0, c * 8);
                    self.asm.mov_mem_reg(AReg::X1, c * 8, AReg::X10);
                }
                self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
            }
        }
        AReg::X0
    }

    fn compile_set_call(
        &mut self,
        root: ArmSetCallRoot,
        fid: u32,
        setters: &[(&str, ExprId)],
    ) -> AReg {
        let (desc_size, set_params, param_types) = {
            let f = &self.sema.functions[fid as usize];
            let p_tys: Vec<SemType> = f.params.iter().map(|p| p.1).collect();
            (f.set_block_size.max(16), f.set_params.clone(), p_tys)
        };
        let desc_off = self.reg_alloc.alloc_stack_bytes(desc_size);

        // 1. Emit defaults
        for sp in &set_params {
            let val_reg = if sp.ty.is_integer()
                && matches!(
                    self.infer_expr_sem_type(sp.default_expr),
                    Some(SemType::Enum(_))
                ) {
                self.compile_enum_discriminant(sp.default_expr)
            } else {
                self.compile_expr_with_type(sp.default_expr, Some(sp.ty))
            };
            let off_in_frame = -desc_off + (sp.offset as i32);
            self.asm.mov_mem_reg(AReg::X29, off_in_frame, val_reg);
        }

        // 2. Emit setters (overrides)
        for (s_name, arg_expr) in setters {
            if let Some(sp) = set_params.iter().find(|p| p.name == *s_name) {
                let val_reg = if sp.ty.is_integer()
                    && matches!(self.infer_expr_sem_type(*arg_expr), Some(SemType::Enum(_)))
                {
                    self.compile_enum_discriminant(*arg_expr)
                } else {
                    self.compile_expr_with_type(*arg_expr, Some(sp.ty))
                };
                let off_in_frame = -desc_off + (sp.offset as i32);
                self.asm.mov_mem_reg(AReg::X29, off_in_frame, val_reg);
            }
        }

        // 3. Evaluate positional arguments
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
        let mut arg_slots: Vec<i32> = Vec::new();

        match root {
            ArmSetCallRoot::Direct(args) => {
                let actual_args = self.arena.expr_slice(args);
                for (i, &arg) in actual_args.iter().enumerate() {
                    let p_ty = param_types.get(i).copied();
                    let r = if p_ty.map_or(false, |t| t.is_integer())
                        && matches!(self.infer_expr_sem_type(arg), Some(SemType::Enum(_)))
                    {
                        self.compile_enum_discriminant(arg)
                    } else {
                        self.compile_expr_with_type(arg, p_ty)
                    };
                    let slot = self.reg_alloc.alloc_stack_bytes(8);
                    self.asm.mov_mem_reg(AReg::X29, -slot, r);
                    arg_slots.push(slot);
                }
            }
            ArmSetCallRoot::Method(base, args) => {
                let p0_ty = param_types.first().copied();
                let b_reg = self.compile_expr_with_type(base, p0_ty);
                let slot0 = self.reg_alloc.alloc_stack_bytes(8);
                self.asm.mov_mem_reg(AReg::X29, -slot0, b_reg);
                arg_slots.push(slot0);

                let actual_args = self.arena.expr_slice(args);
                for (i, &arg) in actual_args.iter().enumerate() {
                    let p_ty = param_types.get(i + 1).copied();
                    let r = if p_ty.map_or(false, |t| t.is_integer())
                        && matches!(self.infer_expr_sem_type(arg), Some(SemType::Enum(_)))
                    {
                        self.compile_enum_discriminant(arg)
                    } else {
                        self.compile_expr_with_type(arg, p_ty)
                    };
                    let slot = self.reg_alloc.alloc_stack_bytes(8);
                    self.asm.mov_mem_reg(AReg::X29, -slot, r);
                    arg_slots.push(slot);
                }
            }
        }

        let pos_count = arg_slots.len();
        let total_args = pos_count + 1; // Positional args + config descriptor pointer
        let num_stack_args = total_args.saturating_sub(param_regs.len());
        let stack_bytes = ((num_stack_args * 8 + 15) & !15) as u32;

        if stack_bytes > 0 {
            self.asm.sub_sp_imm(stack_bytes);
            for i in param_regs.len()..pos_count {
                let arg_off = ((i - param_regs.len()) * 8) as i32;
                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -arg_slots[i]);
                self.asm.mov_mem_reg(AReg::Sp, arg_off, AReg::X10);
            }
            if pos_count >= param_regs.len() {
                let desc_arg_off = ((pos_count - param_regs.len()) * 8) as i32;
                self.asm.lea_reg_mem(AReg::X10, AReg::X29, -desc_off);
                self.asm.mov_mem_reg(AReg::Sp, desc_arg_off, AReg::X10);
            }
        }

        for i in 0..pos_count.min(param_regs.len()) {
            self.asm
                .mov_reg_mem(param_regs[i], AReg::X29, -arg_slots[i]);
        }

        // 4. Pass the config descriptor pointer in register if pos_count < 8
        if pos_count < param_regs.len() {
            self.asm
                .lea_reg_mem(param_regs[pos_count], AReg::X29, -desc_off);
        }

        if let Some(buf_off) = self.current_sret_buffer.take() {
            self.asm.lea_reg_mem(AReg::X8, AReg::X29, -buf_off);
        }

        // 5. Emit call
        self.asm.call_rel32(fid);

        if stack_bytes > 0 {
            self.asm.add_sp_imm(stack_bytes);
        }

        if let SemType::Struct(sid) = self.sema.functions[fid as usize].ret_type {
            let sdef = &self.sema.structs[sid as usize];
            let copy_size = (sdef.total_size.max(8) + 15) as u32;
            let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
            let chunks = (copy_size / 8) as i32;
            for c in 0..chunks {
                self.asm.mov_reg_mem(AReg::X10, AReg::X0, c * 8);
                self.asm.mov_mem_reg(AReg::X1, c * 8, AReg::X10);
            }
            self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
        }

        AReg::X0
    }

    pub fn intern_string_literal(&mut self, s: &str) -> u64 {
        if let Some(&ptr) = self.string_map.get(s) {
            return ptr as u64;
        }
        let (ptr, key) = self.string_arena.alloc_c_str(s);
        self.string_map.insert(key, ptr);
        ptr as u64
    }

    pub fn resolve_expr_reflect_target(&self, expr_id: ExprId) -> Option<SemType> {
        if let ExprKind::Ident(s, l) = self.arena.exprs[expr_id.0 as usize] {
            let name = &self.src[s as usize..s as usize + l as usize];
            if let Some(ty) = self.sema.resolve_type_name(name) {
                return Some(ty);
            }
            if let Some(&sid) = self.sema.struct_map.get(name) {
                return Some(SemType::Struct(sid));
            }
            if let Some(&eid) = self.sema.enum_map.get(name) {
                return Some(SemType::Enum(eid));
            }
            if let Some(&fid) = self.sema.flag_map.get(name) {
                return Some(SemType::Flags(fid));
            }
            if let Some(&tid) = self.sema.table_map.get(name) {
                return Some(SemType::Table(tid));
            }
        }
        self.infer_expr_sem_type(expr_id)
    }

    pub fn eval_const_int(&self, expr_id: ExprId) -> Option<i64> {
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(val) => Some(val as i64),
            _ => None,
        }
    }

    pub fn compile_reflect_intrinsic_for_type(
        &mut self,
        intrinsic: crate::sema::ReflectIntrinsic,
        target_ty: SemType,
        args: &[ExprId],
    ) -> AReg {
        use crate::sema::ReflectIntrinsic;
        match intrinsic {
            ReflectIntrinsic::TypeName => {
                let name_str: &str = match target_ty {
                    SemType::Struct(sid) => &self.sema.structs[sid as usize].name,
                    SemType::Enum(eid) => &self.sema.enums[eid as usize].name,
                    SemType::Flags(fid) => &self.sema.flags[fid as usize].name,
                    SemType::Table(tid) => &self.sema.tables[tid as usize].name,
                    SemType::I8 => "i8",
                    SemType::I16 => "i16",
                    SemType::I32 => "i32",
                    SemType::I64 => "i64",
                    SemType::U8 => "u8",
                    SemType::U16 => "u16",
                    SemType::U32 => "u32",
                    SemType::U64 => "u64",
                    SemType::F32 => "f32",
                    SemType::F64 => "f64",
                    SemType::Bool => "bool",
                    SemType::Str => "str",
                    SemType::Void => "void",
                    _ => "unknown",
                };
                let ptr = self.intern_string_literal(name_str);
                self.asm.mov_reg_imm64(AReg::X0, ptr);
                AReg::X0
            }
            ReflectIntrinsic::TypeId => {
                let tid = self.sema.type_id_of(target_ty);
                self.asm.mov_reg_imm64(AReg::X0, tid as u64);
                AReg::X0
            }
            ReflectIntrinsic::SizeOf => {
                let sz = target_ty.size_bytes(self.sema);
                self.asm.mov_reg_imm64(AReg::X0, sz as u64);
                AReg::X0
            }
            ReflectIntrinsic::AlignOf => {
                let align = match target_ty {
                    SemType::I8 | SemType::U8 | SemType::Bool => 1,
                    SemType::I16 | SemType::U16 => 2,
                    SemType::I32 | SemType::U32 | SemType::F32 => 4,
                    _ => 8,
                };
                self.asm.mov_reg_imm64(AReg::X0, align);
                AReg::X0
            }
            ReflectIntrinsic::FieldCount => {
                let count = match target_ty {
                    SemType::Struct(sid) => self.sema.structs[sid as usize].fields.len() as u64,
                    SemType::Table(tid) => self.sema.tables[tid as usize].columns.len() as u64,
                    _ => 0,
                };
                self.asm.mov_reg_imm64(AReg::X0, count);
                AReg::X0
            }
            ReflectIntrinsic::FieldName => {
                let idx = if args.len() > 1 {
                    self.eval_const_int(args[1]).unwrap_or(0) as usize
                } else {
                    0
                };
                let fname: &str = match target_ty {
                    SemType::Struct(sid) => self.sema.structs[sid as usize]
                        .fields
                        .get(idx)
                        .map(|f| f.name.as_ref())
                        .unwrap_or(""),
                    SemType::Table(tid) => self.sema.tables[tid as usize]
                        .columns
                        .get(idx)
                        .map(|c| c.name.as_str())
                        .unwrap_or(""),
                    _ => "",
                };
                let ptr = self.intern_string_literal(fname);
                self.asm.mov_reg_imm64(AReg::X0, ptr);
                AReg::X0
            }
            ReflectIntrinsic::FieldOffset => {
                let idx = if args.len() > 1 {
                    self.eval_const_int(args[1]).unwrap_or(0) as usize
                } else {
                    0
                };
                let off = match target_ty {
                    SemType::Struct(sid) => self.sema.structs[sid as usize]
                        .fields
                        .get(idx)
                        .map(|f| f.offset)
                        .unwrap_or(0),
                    _ => 0,
                };
                self.asm.mov_reg_imm64(AReg::X0, off as u64);
                AReg::X0
            }
            ReflectIntrinsic::FieldType => {
                let idx = if args.len() > 1 {
                    self.eval_const_int(args[1]).unwrap_or(0) as usize
                } else {
                    0
                };
                let elem_tid = match target_ty {
                    SemType::Struct(sid) => self.sema.structs[sid as usize]
                        .fields
                        .get(idx)
                        .map(|f| self.sema.type_id_of(f.ty))
                        .unwrap_or(0),
                    _ => 0,
                };
                self.asm.mov_reg_imm64(AReg::X0, elem_tid as u64);
                AReg::X0
            }
            ReflectIntrinsic::VariantCount => {
                let count = match target_ty {
                    SemType::Enum(eid) => self.sema.enums[eid as usize].variants.len() as u64,
                    SemType::Flags(fid) => self.sema.flags[fid as usize].variants.len() as u64,
                    _ => 0,
                };
                self.asm.mov_reg_imm64(AReg::X0, count);
                AReg::X0
            }
            ReflectIntrinsic::VariantName => {
                let idx = if args.len() > 1 {
                    self.eval_const_int(args[1]).unwrap_or(0) as usize
                } else {
                    0
                };
                let vname: &str = match target_ty {
                    SemType::Enum(eid) => self.sema.enums[eid as usize]
                        .variants
                        .get(idx)
                        .map(|v| v.name.as_str())
                        .unwrap_or(""),
                    SemType::Flags(fid) => self.sema.flags[fid as usize]
                        .variants
                        .get(idx)
                        .map(|v| v.name.as_str())
                        .unwrap_or(""),
                    _ => "",
                };
                let ptr = self.intern_string_literal(vname);
                self.asm.mov_reg_imm64(AReg::X0, ptr);
                AReg::X0
            }
            ReflectIntrinsic::VariantValue => {
                let idx = if args.len() > 1 {
                    self.eval_const_int(args[1]).unwrap_or(0) as usize
                } else {
                    0
                };
                let val = match target_ty {
                    SemType::Enum(eid) => self.sema.enums[eid as usize]
                        .variants
                        .get(idx)
                        .map(|v| v.discriminant as u64)
                        .unwrap_or(0),
                    SemType::Flags(fid) => self.sema.flags[fid as usize]
                        .variants
                        .get(idx)
                        .map(|v| v.value)
                        .unwrap_or(0),
                    _ => 0,
                };
                self.asm.mov_reg_imm64(AReg::X0, val);
                AReg::X0
            }
            ReflectIntrinsic::ColumnCount => {
                let count = match target_ty {
                    SemType::Table(tid) => self.sema.tables[tid as usize].columns.len() as u64,
                    _ => 0,
                };
                self.asm.mov_reg_imm64(AReg::X0, count);
                AReg::X0
            }
            ReflectIntrinsic::ColumnName => {
                let idx = if args.len() > 1 {
                    self.eval_const_int(args[1]).unwrap_or(0) as usize
                } else {
                    0
                };
                let cname: &str = match target_ty {
                    SemType::Table(tid) => self.sema.tables[tid as usize]
                        .columns
                        .get(idx)
                        .map(|c| c.name.as_str())
                        .unwrap_or(""),
                    _ => "",
                };
                let ptr = self.intern_string_literal(cname);
                self.asm.mov_reg_imm64(AReg::X0, ptr);
                AReg::X0
            }
            ReflectIntrinsic::ColumnSize => {
                let idx = if args.len() > 1 {
                    self.eval_const_int(args[1]).unwrap_or(0) as usize
                } else {
                    0
                };
                let sz = match target_ty {
                    SemType::Table(tid) => self.sema.tables[tid as usize]
                        .columns
                        .get(idx)
                        .map(|c| c.ty.size_bytes(self.sema))
                        .unwrap_or(0),
                    _ => 0,
                };
                self.asm.mov_reg_imm64(AReg::X0, sz as u64);
                AReg::X0
            }
            ReflectIntrinsic::FieldsOf => {
                self.asm.mov_reg_imm64(AReg::X0, 0);
                AReg::X0
            }
        }
    }

    pub fn compile_reflect_intrinsic(
        &mut self,
        intrinsic: crate::sema::ReflectIntrinsic,
        args: &[ExprId],
    ) -> AReg {
        if args.is_empty() {
            self.asm.mov_reg_imm64(AReg::X0, 0);
            return AReg::X0;
        }
        let target_ty = self
            .resolve_expr_reflect_target(args[0])
            .unwrap_or(SemType::Void);
        self.compile_reflect_intrinsic_for_type(intrinsic, target_ty, args)
    }

    fn compile_print_or_write(&mut self, args: &[ExprId], is_print: bool) -> AReg {
        if args.is_empty() {
            if is_print {
                if let Some(nl_addr) = self.get_host_symbol("neolang_print_newline") {
                    self.asm.mov_reg_imm64(AReg::X11, nl_addr as u64);
                    self.asm.call_reg(AReg::X11);
                }
            }
            return AReg::X0;
        }

        // Check if args[0] is a StringLit with % placeholders
        let (is_format_template, raw_str) =
            if let ExprKind::StringLit(start, len) = self.arena.exprs[args[0].0 as usize] {
                let raw = &self.src[start as usize..start as usize + len as usize];
                let inner = if raw.starts_with('"') && raw.ends_with('"') && raw.len() >= 2 {
                    &raw[1..raw.len() - 1]
                } else {
                    raw
                };
                let parts = crate::sema::parse_format_parts(inner);
                let phs = crate::sema::format_placeholders(&parts);
                (!phs.is_empty(), inner)
            } else {
                (false, "")
            };

        if is_format_template {
            let parts = crate::sema::parse_format_parts(raw_str);
            let mut arg_idx = 1;
            for part in parts {
                match part {
                    crate::sema::FormatPart::Literal(chunk) => {
                        if !chunk.is_empty() {
                            let chunk_ptr = self.intern_string_literal(&chunk);
                            let chunk_len = chunk.len();
                            if let Some(chunk_addr) =
                                self.get_host_symbol("neolang_print_str_chunk")
                            {
                                self.asm.mov_reg_imm64(AReg::X0, chunk_ptr);
                                self.asm.mov_reg_imm64(AReg::X1, chunk_len as u64);
                                self.asm.mov_reg_imm64(AReg::X11, chunk_addr as u64);
                                self.asm.call_reg(AReg::X11);
                            }
                        }
                    }
                    crate::sema::FormatPart::Placeholder(spec) => {
                        if arg_idx < args.len() {
                            let arg = args[arg_idx];
                            arg_idx += 1;
                            let arg_ty = self.infer_expr_sem_type(arg).unwrap_or(SemType::I64);
                            if spec == crate::sema::FormatSpec::Debug {
                                let is_scalar = match arg_ty {
                                    SemType::Struct(_)
                                    | SemType::Slice(_)
                                    | SemType::Flags(_)
                                    | SemType::Table(_) => 0,
                                    SemType::Enum(_) => if self.sema.is_unit_enum(arg_ty) { 1 } else { 0 },
                                    _ => 1,
                                };
                                let type_id = self.sema.type_id_of(arg_ty);
                                let val_reg = self.compile_expr(arg);
                                if let Some(dbg_addr) =
                                    self.get_host_symbol("neolang_format_debug_part")
                                {
                                    if val_reg != AReg::X0 {
                                        self.asm.mov_reg_reg(AReg::X0, val_reg);
                                    }
                                    self.asm.mov_reg_imm64(AReg::X1, type_id as u64);
                                    self.asm.mov_reg_imm64(AReg::X2, is_scalar as u64);
                                    self.asm.mov_reg_imm64(AReg::X11, dbg_addr as u64);
                                    self.asm.call_reg(AReg::X11);
                                }
                            } else {
                                let mut flags = 0u32;
                                match spec {
                                    crate::sema::FormatSpec::HexLower => {
                                        flags |= crate::runtime::PRINT_FLAG_HEX;
                                    }
                                    crate::sema::FormatSpec::HexUpper => {
                                        flags |= crate::runtime::PRINT_FLAG_HEX_UPPER;
                                    }
                                    crate::sema::FormatSpec::Binary => {
                                        flags |= crate::runtime::PRINT_FLAG_BINARY;
                                    }
                                    crate::sema::FormatSpec::Float { precision } => {
                                        flags |= ((precision as u32) & 0xFF) << 16;
                                    }
                                    crate::sema::FormatSpec::ZeroPad { width, is_hex } => {
                                        flags |= crate::runtime::PRINT_FLAG_ZERO_PAD;
                                        flags |= ((width as u32) & 0xFF) << 8;
                                        if is_hex {
                                            flags |= crate::runtime::PRINT_FLAG_HEX;
                                        }
                                    }
                                    crate::sema::FormatSpec::Align { width, left } => {
                                        flags |= ((width as u32) & 0xFF) << 8;
                                        if left {
                                            flags |= crate::runtime::PRINT_FLAG_ALIGN_LEFT;
                                        }
                                    }
                                    _ => {}
                                }

                                let type_tag = match arg_ty {
                                    SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64 => {
                                        crate::runtime::TYPE_TAG_I64
                                    }
                                    SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64 => {
                                        crate::runtime::TYPE_TAG_U64
                                    }
                                    SemType::F64 => crate::runtime::TYPE_TAG_F64,
                                    SemType::F32 => crate::runtime::TYPE_TAG_F32,
                                    SemType::Bool => crate::runtime::TYPE_TAG_BOOL,
                                    SemType::Str => crate::runtime::TYPE_TAG_STR,
                                    _ => crate::runtime::TYPE_TAG_I64,
                                };

                                let val_reg = self.compile_expr(arg);
                                if let Some(print_addr) =
                                    self.get_host_symbol("neolang_print_scalar")
                                {
                                    if val_reg != AReg::X0 {
                                        self.asm.mov_reg_reg(AReg::X0, val_reg);
                                    }
                                    self.asm.mov_reg_imm64(AReg::X1, type_tag as u64);
                                    self.asm.mov_reg_imm64(AReg::X2, flags as u64);
                                    self.asm.mov_reg_imm64(AReg::X11, print_addr as u64);
                                    self.asm.call_reg(AReg::X11);
                                }
                            }
                        }
                    }
                }
            }
            if is_print {
                if let Some(nl_addr) = self.get_host_symbol("neolang_print_newline") {
                    self.asm.mov_reg_imm64(AReg::X11, nl_addr as u64);
                    self.asm.call_reg(AReg::X11);
                }
            }
        } else {
            // Sequential mode
            for (i, &arg) in args.iter().enumerate() {
                let arg_ty = self.infer_expr_sem_type(arg).unwrap_or(SemType::I64);
                let type_tag = match arg_ty {
                    SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64 => {
                        crate::runtime::TYPE_TAG_I64
                    }
                    SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64 => {
                        crate::runtime::TYPE_TAG_U64
                    }
                    SemType::F64 => crate::runtime::TYPE_TAG_F64,
                    SemType::F32 => crate::runtime::TYPE_TAG_F32,
                    SemType::Bool => crate::runtime::TYPE_TAG_BOOL,
                    SemType::Str => crate::runtime::TYPE_TAG_STR,
                    _ => crate::runtime::TYPE_TAG_I64,
                };

                let mut flags = 0u32;
                if i > 0 {
                    flags |= crate::runtime::PRINT_FLAG_SPACE;
                }
                if is_print && i == args.len() - 1 {
                    flags |= crate::runtime::PRINT_FLAG_NEWLINE;
                }

                let val_reg = self.compile_expr(arg);
                if let Some(print_addr) = self.get_host_symbol("neolang_print_scalar") {
                    if val_reg != AReg::X0 {
                        self.asm.mov_reg_reg(AReg::X0, val_reg);
                    }
                    self.asm.mov_reg_imm64(AReg::X1, type_tag as u64);
                    self.asm.mov_reg_imm64(AReg::X2, flags as u64);
                    self.asm.mov_reg_imm64(AReg::X11, print_addr as u64);
                    self.asm.call_reg(AReg::X11);
                }
            }
        }

        AReg::X0
    }

    fn compile_debug(&mut self, arg: ExprId, byte_offset: u32) -> AReg {
        let arg_ty = self.infer_expr_sem_type(arg).unwrap_or(SemType::I64);
        let is_scalar = match arg_ty {
            SemType::Struct(_)
            | SemType::Slice(_)
            | SemType::Flags(_)
            | SemType::Table(_) => 0,
            SemType::Enum(_) => if self.sema.is_unit_enum(arg_ty) { 1 } else { 0 },
            _ => 1,
        };
        let type_id = self.sema.type_id_of(arg_ty);

        // 1. Evaluate the expression
        let val_reg = self.compile_expr(arg);

        // 2. Save the expression result to a stack slot
        let saved_slot = self.reg_alloc.alloc_stack_bytes(16);
        self.asm.mov_mem_reg(AReg::X29, -saved_slot, val_reg);

        // 3. Resolve location
        let (file_ptr, file_len, line, col) = {
            let offset = byte_offset;
            let (fname, line, col) = if let Some(sm) = self.source_map {
                let loc = sm.lookup(self.src, offset);
                let fname = self
                    .file_name
                    .as_deref()
                    .or_else(|| sm.lookup_file(offset))
                    .unwrap_or("main.neo")
                    .to_string();
                (fname, loc.line as u32, loc.col as u32)
            } else {
                let true_start = self.src[..offset.min(self.src.len() as u32) as usize]
                    .rfind('\n')
                    .map(|i| i + 1)
                    .unwrap_or(0);
                let line = self.src[..true_start]
                    .chars()
                    .filter(|&c| c == '\n')
                    .count()
                    + 1;
                let col = (offset as usize).saturating_sub(true_start) + 1;
                let fname = self.file_name.as_deref().unwrap_or("main.neo").to_string();
                (fname, line as u32, col as u32)
            };
            let flen = fname.len();
            let fptr = self.intern_string_literal(&fname);
            (fptr, flen, line, col)
        };

        // 4. Call neolang_debug_value
        self.asm.mov_reg_mem(AReg::X0, AReg::X29, -saved_slot);
        self.asm.mov_reg_imm64(AReg::X1, type_id as u64);
        self.asm.mov_reg_imm64(AReg::X2, is_scalar as u64);
        self.asm.mov_reg_imm64(AReg::X3, file_ptr);
        self.asm.mov_reg_imm64(AReg::X4, file_len as u64);
        self.asm.mov_reg_imm64(AReg::X5, line as u64);
        self.asm.mov_reg_imm64(AReg::X6, col as u64);

        if let Some(host_addr) = self.get_host_symbol("neolang_debug_value") {
            self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
            self.asm.call_reg(AReg::X11);
        }

        // 5. Restore saved value into X0
        self.asm.mov_reg_mem(AReg::X0, AReg::X29, -saved_slot);
        AReg::X0
    }

    fn compile_math_intrinsic(
        &mut self,
        intrinsic: crate::sema::MathIntrinsic,
        args: &[ExprId],
        expected_ty: Option<SemType>,
    ) -> AReg {
        use crate::aarch64::ArmCond;
        use crate::sema::MathIntrinsic;
        match intrinsic {
            MathIntrinsic::Sqrt => {
                let op_ty = expected_ty
                    .or_else(|| self.infer_expr_sem_type(args[0]))
                    .unwrap_or(SemType::F32);
                let r = self.compile_expr_with_type(args[0], Some(op_ty));
                if op_ty == SemType::F64 {
                    self.asm.fmov_d_x(0, r);
                    self.asm.fsqrt_d(0, 0);
                    self.asm.fmov_x_d(AReg::X0, 0);
                } else {
                    self.asm.fmov_s_w(0, r);
                    self.asm.fsqrt_s(0, 0);
                    self.asm.fmov_w_s(AReg::X0, 0);
                }
                AReg::X0
            }
            MathIntrinsic::Min | MathIntrinsic::Max => {
                let op_ty = expected_ty
                    .or_else(|| self.infer_expr_sem_type(args[0]))
                    .or_else(|| self.infer_expr_sem_type(args[1]))
                    .unwrap_or(SemType::I32);
                let r0 = self.compile_expr_with_type(args[0], Some(op_ty));
                self.asm.push_reg(r0);
                let r1 = self.compile_expr_with_type(args[1], Some(op_ty));
                self.asm.pop_reg(AReg::X10);

                if op_ty == SemType::F64 {
                    self.asm.fmov_d_x(0, AReg::X10);
                    self.asm.fmov_d_x(1, r1);
                    if intrinsic == MathIntrinsic::Min {
                        self.asm.fmin_d(0, 0, 1);
                    } else {
                        self.asm.fmax_d(0, 0, 1);
                    }
                    self.asm.fmov_x_d(AReg::X0, 0);
                } else if op_ty == SemType::F32 {
                    self.asm.fmov_s_w(0, AReg::X10);
                    self.asm.fmov_s_w(1, r1);
                    if intrinsic == MathIntrinsic::Min {
                        self.asm.fmin_s(0, 0, 1);
                    } else {
                        self.asm.fmax_s(0, 0, 1);
                    }
                    self.asm.fmov_w_s(AReg::X0, 0);
                } else {
                    self.asm.cmp_reg_reg(AReg::X10, r1);
                    let is_signed = op_ty.is_signed_int();
                    let cond = match (intrinsic, is_signed) {
                        (MathIntrinsic::Min, true) => ArmCond::Le,
                        (MathIntrinsic::Min, false) => ArmCond::Ls,
                        (MathIntrinsic::Max, true) => ArmCond::Ge,
                        (MathIntrinsic::Max, false) => ArmCond::Hs,
                        _ => unreachable!(),
                    };
                    self.asm.csel_reg(AReg::X0, AReg::X10, r1, cond);
                }
                AReg::X0
            }
            MathIntrinsic::Abs => {
                let op_ty = expected_ty
                    .or_else(|| self.infer_expr_sem_type(args[0]))
                    .unwrap_or(SemType::I32);
                let r = self.compile_expr_with_type(args[0], Some(op_ty));
                if op_ty == SemType::F64 {
                    self.asm.fmov_d_x(0, r);
                    self.asm.fabs_d(0, 0);
                    self.asm.fmov_x_d(AReg::X0, 0);
                } else if op_ty == SemType::F32 {
                    self.asm.fmov_s_w(0, r);
                    self.asm.fabs_s(0, 0);
                    self.asm.fmov_w_s(AReg::X0, 0);
                } else {
                    self.asm.cmp_reg_imm32(r, 0);
                    self.asm.mov_reg_reg(AReg::X11, r);
                    self.asm.neg_reg(AReg::X11);
                    self.asm.csel_reg(AReg::X0, AReg::X11, r, ArmCond::Mi);
                }
                AReg::X0
            }
            MathIntrinsic::Clamp => {
                let op_ty = expected_ty
                    .or_else(|| self.infer_expr_sem_type(args[0]))
                    .or_else(|| self.infer_expr_sem_type(args[1]))
                    .or_else(|| self.infer_expr_sem_type(args[2]))
                    .unwrap_or(SemType::I32);
                let max_args = [args[0], args[1]];
                let max_reg =
                    self.compile_math_intrinsic(MathIntrinsic::Max, &max_args, Some(op_ty));
                self.asm.push_reg(max_reg);
                let high_reg = self.compile_expr_with_type(args[2], Some(op_ty));
                self.asm.pop_reg(AReg::X10);

                if op_ty == SemType::F64 {
                    self.asm.fmov_d_x(0, AReg::X10);
                    self.asm.fmov_d_x(1, high_reg);
                    self.asm.fmin_d(0, 0, 1);
                    self.asm.fmov_x_d(AReg::X0, 0);
                } else if op_ty == SemType::F32 {
                    self.asm.fmov_s_w(0, AReg::X10);
                    self.asm.fmov_s_w(1, high_reg);
                    self.asm.fmin_s(0, 0, 1);
                    self.asm.fmov_w_s(AReg::X0, 0);
                } else {
                    self.asm.cmp_reg_reg(AReg::X10, high_reg);
                    let is_signed = op_ty.is_signed_int();
                    let cond = if is_signed { ArmCond::Le } else { ArmCond::Ls };
                    self.asm.csel_reg(AReg::X0, AReg::X10, high_reg, cond);
                }
                AReg::X0
            }
            MathIntrinsic::Sin
            | MathIntrinsic::Cos
            | MathIntrinsic::Tan
            | MathIntrinsic::Asin
            | MathIntrinsic::Acos
            | MathIntrinsic::Atan => {
                let op_ty = expected_ty
                    .or_else(|| self.infer_expr_sem_type(args[0]))
                    .unwrap_or(SemType::F64);
                let is_f64 = op_ty == SemType::F64;
                let sym_name = match (intrinsic, is_f64) {
                    (MathIntrinsic::Sin, true) => "neolang_sin_f64",
                    (MathIntrinsic::Sin, false) => "neolang_sin_f32",
                    (MathIntrinsic::Cos, true) => "neolang_cos_f64",
                    (MathIntrinsic::Cos, false) => "neolang_cos_f32",
                    (MathIntrinsic::Tan, true) => "neolang_tan_f64",
                    (MathIntrinsic::Tan, false) => "neolang_tan_f32",
                    (MathIntrinsic::Asin, true) => "neolang_asin_f64",
                    (MathIntrinsic::Asin, false) => "neolang_asin_f32",
                    (MathIntrinsic::Acos, true) => "neolang_acos_f64",
                    (MathIntrinsic::Acos, false) => "neolang_acos_f32",
                    (MathIntrinsic::Atan, true) => "neolang_atan_f64",
                    (MathIntrinsic::Atan, false) => "neolang_atan_f32",
                    _ => unreachable!(),
                };
                let host_addr = self
                    .get_host_symbol(sym_name)
                    .expect("trig symbol registered");
                let r = self.compile_expr_with_type(args[0], Some(op_ty));
                if is_f64 {
                    self.asm.fmov_d_x(0, r);
                } else {
                    self.asm.fmov_s_w(0, r);
                }
                self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                self.asm.call_reg(AReg::X11);
                if is_f64 {
                    self.asm.fmov_x_d(AReg::X0, 0);
                } else {
                    self.asm.fmov_w_s(AReg::X0, 0);
                }
                AReg::X0
            }
            MathIntrinsic::Atan2 => {
                let op_ty = expected_ty
                    .or_else(|| self.infer_expr_sem_type(args[0]))
                    .or_else(|| self.infer_expr_sem_type(args[1]))
                    .unwrap_or(SemType::F64);
                let is_f64 = op_ty == SemType::F64;
                let sym_name = if is_f64 {
                    "neolang_atan2_f64"
                } else {
                    "neolang_atan2_f32"
                };
                let host_addr = self
                    .get_host_symbol(sym_name)
                    .expect("atan2 symbol registered");
                let r0 = self.compile_expr_with_type(args[0], Some(op_ty));
                self.asm.push_reg(r0);
                let r1 = self.compile_expr_with_type(args[1], Some(op_ty));
                self.asm.pop_reg(AReg::X10);
                if is_f64 {
                    self.asm.fmov_d_x(0, AReg::X10);
                    self.asm.fmov_d_x(1, r1);
                } else {
                    self.asm.fmov_s_w(0, AReg::X10);
                    self.asm.fmov_s_w(1, r1);
                }
                self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                self.asm.call_reg(AReg::X11);
                if is_f64 {
                    self.asm.fmov_x_d(AReg::X0, 0);
                } else {
                    self.asm.fmov_w_s(AReg::X0, 0);
                }
                AReg::X0
            }
            MathIntrinsic::SinCos => {
                let op_ty = expected_ty
                    .or_else(|| self.infer_expr_sem_type(args[0]))
                    .unwrap_or(SemType::F64);
                let is_f64 = op_ty == SemType::F64;
                let sym_name = if is_f64 {
                    "neolang_sincos_f64"
                } else {
                    "neolang_sincos_f32"
                };
                let host_addr = self
                    .get_host_symbol(sym_name)
                    .expect("sincos symbol registered");
                let r = self.compile_expr_with_type(args[0], Some(op_ty));
                if is_f64 {
                    self.asm.fmov_d_x(0, r);
                } else {
                    self.asm.fmov_s_w(0, r);
                }
                self.asm.sub_sp_imm(16);
                self.asm.mov_reg_reg(AReg::X0, AReg::Sp);
                self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                self.asm.call_reg(AReg::X11);
                if is_f64 {
                    self.asm.fmov_x_d(AReg::X0, 0);
                    self.asm.mov_reg_mem(AReg::X1, AReg::Sp, 0);
                } else {
                    self.asm.fmov_w_s(AReg::X0, 0);
                    self.asm.mov_reg_mem32(AReg::X1, AReg::Sp, 0);
                }
                self.asm.add_sp_imm(16);
                AReg::X0
            }
        }
    }

    fn compile_len_intrinsic(&mut self, arg: ExprId) -> AReg {
        let arg_ty = self.infer_expr_sem_type(arg);
        match arg_ty {
            Some(SemType::Str) => {
                let b_reg = self.compile_expr(arg);
                if b_reg != AReg::X0 {
                    self.asm.mov_reg_reg(AReg::X0, b_reg);
                }
                let host_addr = self
                    .get_host_symbol("neolang_str_len")
                    .expect("neolang_str_len found");
                self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                self.asm.call_reg(AReg::X11);
                AReg::X0
            }
            Some(SemType::Slice(_)) => {
                let b_reg = self.compile_expr(arg);
                self.asm.mov_reg_mem(AReg::X0, b_reg, 8);
                AReg::X0
            }
            Some(SemType::Table(_)) | Some(SemType::View(_)) => {
                let b_reg = self.compile_expr(arg);
                self.asm.mov_reg_mem32(AReg::X0, b_reg, 0);
                AReg::X0
            }
            Some(SemType::Struct(sid)) => {
                if (sid as usize) < self.sema.structs.len() {
                    let sdef = &self.sema.structs[sid as usize];
                    if let Some(f) = sdef.fields.iter().find(|f| f.name.as_ref() == "len") {
                        let (offset, size) = self.sema.find_field_by_id(sid, &f.name);
                        let b_reg = self.compile_expr(arg);
                        if size <= 4 {
                            self.asm.mov_reg_mem32(AReg::X0, b_reg, offset as i32);
                        } else {
                            self.asm.mov_reg_mem(AReg::X0, b_reg, offset as i32);
                        }
                        return AReg::X0;
                    }
                }
                let b_reg = self.compile_expr(arg);
                self.asm.mov_reg_mem(AReg::X0, b_reg, 8);
                AReg::X0
            }
            _ => {
                let b_reg = self.compile_expr(arg);
                self.asm.mov_reg_mem(AReg::X0, b_reg, 8);
                AReg::X0
            }
        }
    }

    fn compile_int_binary_op(&mut self, op: BinaryOp, l_op_reg: AReg, r_op_reg: AReg) -> AReg {
        match op {
            BinaryOp::Add => {
                self.asm.add_reg_reg_3(AReg::X0, l_op_reg, r_op_reg);
            }
            BinaryOp::Sub => {
                self.asm.sub_reg_reg_3(AReg::X0, l_op_reg, r_op_reg);
            }
            BinaryOp::Mul => {
                self.asm.mul_reg_reg_3(AReg::X0, l_op_reg, r_op_reg);
            }
            BinaryOp::Div => {
                self.asm.sdiv_reg_reg(AReg::X0, l_op_reg, r_op_reg);
            }
            BinaryOp::Mod => {
                // X9 = l_op_reg / r_op_reg
                self.asm.sdiv_reg_reg(AReg::X9, l_op_reg, r_op_reg);
                // X0 = l_op_reg - (X9 * r_op_reg)
                self.asm
                    .msub_reg_reg(AReg::X0, AReg::X9, r_op_reg, l_op_reg);
            }
            BinaryOp::Eq => {
                self.asm.cmp_reg_reg(l_op_reg, r_op_reg);
                self.asm.cset_reg(AReg::X0, ArmCond::Eq);
            }
            BinaryOp::NotEq => {
                self.asm.cmp_reg_reg(l_op_reg, r_op_reg);
                self.asm.cset_reg(AReg::X0, ArmCond::Ne);
            }
            BinaryOp::Lt => {
                self.asm.cmp_reg_reg(l_op_reg, r_op_reg);
                self.asm.cset_reg(AReg::X0, ArmCond::Lt);
            }
            BinaryOp::LtEq => {
                self.asm.cmp_reg_reg(l_op_reg, r_op_reg);
                self.asm.cset_reg(AReg::X0, ArmCond::Le);
            }
            BinaryOp::Gt => {
                self.asm.cmp_reg_reg(l_op_reg, r_op_reg);
                self.asm.cset_reg(AReg::X0, ArmCond::Gt);
            }
            BinaryOp::GtEq => {
                self.asm.cmp_reg_reg(l_op_reg, r_op_reg);
                self.asm.cset_reg(AReg::X0, ArmCond::Ge);
            }
            BinaryOp::BitOr => {
                self.asm.orr_reg_reg_3(AReg::X0, l_op_reg, r_op_reg);
            }
            BinaryOp::BitAnd => {
                self.asm.and_reg_reg_3(AReg::X0, l_op_reg, r_op_reg);
            }
            BinaryOp::BitXor => {
                self.asm.eor_reg_reg_3(AReg::X0, l_op_reg, r_op_reg);
            }
            BinaryOp::Shl => {
                self.asm.lslv_reg_reg_3(AReg::X0, l_op_reg, r_op_reg);
            }
            BinaryOp::Shr => {
                self.asm.lsrv_reg_reg_3(AReg::X0, l_op_reg, r_op_reg);
            }
            _ => {
                self.asm.mov_reg_reg(AReg::X0, l_op_reg);
            }
        }
        AReg::X0
    }

    fn compile_enum_discriminant(&mut self, expr: ExprId) -> AReg {
        if let ExprKind::FieldAccess(base, field_span) = self.arena.exprs[expr.0 as usize] {
            if let ExprKind::Ident(s, l) = self.arena.exprs[base.0 as usize] {
                let bname = &self.src[s as usize..s as usize + l as usize];
                let fname =
                    &self.src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                if let Some(&eid) = self.sema.enum_map.get(bname) {
                    if let Some(disc) = self.sema.enums[eid as usize].variant_discriminant(fname) {
                        self.asm.mov_reg_imm64(AReg::X0, disc as u64);
                        return AReg::X0;
                    }
                }
            }
        }
        let val_reg = self.compile_expr_with_type(expr, None);
        if self.infer_expr_sem_type(expr).map_or(false, |t| self.sema.is_unit_enum(t)) {
            return val_reg;
        }
        self.asm.mov_reg_mem(AReg::X0, val_reg, 0);
        AReg::X0
    }

    fn compile_cond_branch_if_false(&mut self, cond_expr: ExprId) -> (usize, ArmCond) {
        if (cond_expr.0 as usize) < self.arena.exprs.len() {
            if let ExprKind::Binary(bop, lhs, rhs) = self.arena.exprs[cond_expr.0 as usize] {
                let opt_inv = match bop {
                    BinaryOp::Eq => Some(ArmCond::Ne),
                    BinaryOp::NotEq => Some(ArmCond::Eq),
                    BinaryOp::Lt => Some(ArmCond::Ge),
                    BinaryOp::LtEq => Some(ArmCond::Gt),
                    BinaryOp::Gt => Some(ArmCond::Le),
                    BinaryOp::GtEq => Some(ArmCond::Lt),
                    _ => None,
                };
                if let Some(inv_cond) = opt_inv {
                    let l_sem_ty = self.infer_expr_sem_type(lhs);
                    let r_sem_ty = self.infer_expr_sem_type(rhs);
                    let is_float = l_sem_ty == Some(SemType::F64)
                        || r_sem_ty == Some(SemType::F64)
                        || l_sem_ty == Some(SemType::F32)
                        || r_sem_ty == Some(SemType::F32)
                        || matches!(self.arena.exprs[lhs.0 as usize], ExprKind::FloatLit(_))
                        || matches!(self.arena.exprs[rhs.0 as usize], ExprKind::FloatLit(_));

                    let l_is_enum = matches!(l_sem_ty, Some(SemType::Enum(_)));
                    let r_is_enum = matches!(r_sem_ty, Some(SemType::Enum(_)));
                    if l_is_enum || r_is_enum {
                        let l_reg = if l_is_enum {
                            self.compile_enum_discriminant(lhs)
                        } else {
                            self.compile_expr_with_type(lhs, l_sem_ty)
                        };
                        let is_callee_saved = matches!(
                            l_reg,
                            AReg::X19
                                | AReg::X20
                                | AReg::X21
                                | AReg::X22
                                | AReg::X23
                                | AReg::X24
                                | AReg::X25
                                | AReg::X26
                                | AReg::X27
                                | AReg::X28
                        );
                        if is_callee_saved {
                            let r_reg = if r_is_enum {
                                self.compile_enum_discriminant(rhs)
                            } else {
                                self.compile_expr_with_type(rhs, r_sem_ty)
                            };
                            self.asm.cmp_reg_reg(l_reg, r_reg);
                        } else {
                            self.asm.push_reg(l_reg);
                            let r_reg = if r_is_enum {
                                self.compile_enum_discriminant(rhs)
                            } else {
                                self.compile_expr_with_type(rhs, r_sem_ty)
                            };
                            self.asm.pop_reg(AReg::X10);
                            self.asm.cmp_reg_reg(AReg::X10, r_reg);
                        }
                        let jcc = self.asm.code.len();
                        self.asm.jcc_rel32(inv_cond, 0);
                        return (jcc, inv_cond);
                    }

                    if !is_float {
                        match self.arena.exprs[rhs.0 as usize] {
                            ExprKind::IntLit(val) => {
                                let l_reg = self.compile_expr(lhs);
                                self.asm.cmp_reg_imm64(l_reg, val as u64);
                            }
                            ExprKind::Ident(s, l) => {
                                let vname = &self.src[s as usize..s as usize + l as usize];
                                let l_reg = self.compile_expr(lhs);
                                if let Some(&loc) = self.var_map.get(vname) {
                                    self.record_var_read(vname, loc);
                                    match loc {
                                        ArmVarLoc::Register(r) => {
                                            self.asm.cmp_reg_reg(l_reg, r);
                                        }
                                        ArmVarLoc::Stack(off) => {
                                            self.asm.mov_reg_mem(AReg::X11, AReg::X29, -off);
                                            self.asm.cmp_reg_reg(l_reg, AReg::X11);
                                        }
                                    }
                                } else {
                                    let r_reg = self.compile_expr(rhs);
                                    self.asm.cmp_reg_reg(l_reg, r_reg);
                                }
                            }
                            _ => {
                                let l_reg = self.compile_expr(lhs);
                                let is_callee_saved = matches!(
                                    l_reg,
                                    AReg::X19
                                        | AReg::X20
                                        | AReg::X21
                                        | AReg::X22
                                        | AReg::X23
                                        | AReg::X24
                                        | AReg::X25
                                        | AReg::X26
                                        | AReg::X27
                                        | AReg::X28
                                );
                                if is_callee_saved {
                                    let r_reg = self.compile_expr(rhs);
                                    self.asm.cmp_reg_reg(l_reg, r_reg);
                                } else {
                                    self.asm.push_reg(l_reg);
                                    let r_reg = self.compile_expr(rhs);
                                    self.asm.pop_reg(AReg::X10);
                                    self.asm.cmp_reg_reg(AReg::X10, r_reg);
                                }
                            }
                        }
                        let jcc = self.asm.code.len();
                        self.asm.jcc_rel32(inv_cond, 0);
                        return (jcc, inv_cond);
                    }
                }
            }
        }

        let cond_reg = self.compile_expr(cond_expr);
        self.asm.test_reg_reg(cond_reg, cond_reg);
        let jcc = self.asm.code.len();
        self.asm.jcc_rel32(ArmCond::Eq, 0);
        (jcc, ArmCond::Eq)
    }

    #[inline]
    fn emit_cond_branch(
        &mut self,
        cond: ArmCond,
        on_true: ArmBranchTarget,
        on_false: ArmBranchTarget,
    ) {
        match (on_true, on_false) {
            (ArmBranchTarget::Fallthrough, ArmBranchTarget::Fallthrough) => {}
            (ArmBranchTarget::Fallthrough, target) => {
                self.asm.emit_b_cond_to(cond.invert(), target);
            }
            (target, ArmBranchTarget::Fallthrough) => {
                self.asm.emit_b_cond_to(cond, target);
            }
            (true_tgt, false_tgt) => {
                self.asm.emit_b_cond_to(cond, true_tgt);
                self.asm.emit_b_to(false_tgt);
            }
        }
    }

    #[inline]
    fn place_in_dest(&mut self, val_reg: AReg, dest: ArmDest) -> Option<AReg> {
        match dest {
            ArmDest::Reg(r) => {
                if r != val_reg {
                    self.asm.mov_reg_reg(r, val_reg);
                }
                Some(r)
            }
            ArmDest::Stack(off) => {
                self.asm.mov_mem_reg(AReg::X29, -off, val_reg);
                None
            }
            ArmDest::Return => {
                if val_reg != AReg::X0 {
                    self.asm.mov_reg_reg(AReg::X0, val_reg);
                }
                Some(AReg::X0)
            }
            ArmDest::Branch { on_true, on_false } => {
                self.asm.test_reg_reg(val_reg, val_reg);
                self.emit_cond_branch(ArmCond::Ne, on_true, on_false);
                None
            }
            ArmDest::Ignore => None,
        }
    }

    #[inline]
    fn place_cond_in_dest(&mut self, cond: ArmCond, dest: ArmDest) -> Option<AReg> {
        match dest {
            ArmDest::Branch { on_true, on_false } => {
                self.emit_cond_branch(cond, on_true, on_false);
                None
            }
            ArmDest::Reg(r) => {
                self.asm.cset_reg(r, cond);
                Some(r)
            }
            ArmDest::Return => {
                self.asm.cset_reg(AReg::X0, cond);
                Some(AReg::X0)
            }
            ArmDest::Stack(off) => {
                self.asm.cset_reg(AReg::X10, cond);
                self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10);
                None
            }
            ArmDest::Ignore => None,
        }
    }

    fn compile_expr_to(
        &mut self,
        expr_id: ExprId,
        dest: ArmDest,
        expected_ty: Option<SemType>,
    ) -> Option<AReg> {
        if (expr_id.0 as usize) >= self.arena.exprs.len() {
            return self.place_in_dest(AReg::X0, dest);
        }

        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::BoolLit(b) => match dest {
                ArmDest::Branch { on_true, on_false } => {
                    if b {
                        self.asm.emit_b_to(on_true);
                    } else {
                        self.asm.emit_b_to(on_false);
                    }
                    None
                }
                _ => {
                    self.asm.mov_reg_imm64(AReg::X0, if b { 1 } else { 0 });
                    self.place_in_dest(AReg::X0, dest)
                }
            },
            ExprKind::Binary(BinaryOp::LogicalAnd, lhs, rhs) => match dest {
                ArmDest::Branch { on_true, on_false } => {
                    let (lhs_false, else_lbl) = match on_false {
                        ArmBranchTarget::Jump(_) => (on_false, None),
                        ArmBranchTarget::Fallthrough => {
                            let lbl = self.asm.new_label();
                            (ArmBranchTarget::Jump(lbl), Some(lbl))
                        }
                    };
                    self.compile_expr_to(
                        lhs,
                        ArmDest::Branch {
                            on_true: ArmBranchTarget::Fallthrough,
                            on_false: lhs_false,
                        },
                        Some(SemType::Bool),
                    );
                    self.compile_expr_to(
                        rhs,
                        ArmDest::Branch { on_true, on_false },
                        Some(SemType::Bool),
                    );
                    if let Some(lbl) = else_lbl {
                        self.asm.bind_label(lbl);
                    }
                    None
                }
                _ => {
                    let true_lbl = self.asm.new_label();
                    let false_lbl = self.asm.new_label();
                    let done_lbl = self.asm.new_label();
                    self.compile_expr_to(
                        expr_id,
                        ArmDest::Branch {
                            on_true: ArmBranchTarget::Jump(true_lbl),
                            on_false: ArmBranchTarget::Jump(false_lbl),
                        },
                        Some(SemType::Bool),
                    );
                    self.asm.bind_label(true_lbl);
                    let r_target = match dest {
                        ArmDest::Reg(r) => r,
                        _ => AReg::X0,
                    };
                    self.asm.mov_reg_imm64(r_target, 1);
                    self.asm.emit_b_to(ArmBranchTarget::Jump(done_lbl));
                    self.asm.bind_label(false_lbl);
                    self.asm.mov_reg_imm64(r_target, 0);
                    self.asm.bind_label(done_lbl);
                    self.place_in_dest(r_target, dest)
                }
            },
            ExprKind::Binary(BinaryOp::LogicalOr, lhs, rhs) => match dest {
                ArmDest::Branch { on_true, on_false } => {
                    let (lhs_true, then_lbl) = match on_true {
                        ArmBranchTarget::Jump(_) => (on_true, None),
                        ArmBranchTarget::Fallthrough => {
                            let lbl = self.asm.new_label();
                            (ArmBranchTarget::Jump(lbl), Some(lbl))
                        }
                    };
                    self.compile_expr_to(
                        lhs,
                        ArmDest::Branch {
                            on_true: lhs_true,
                            on_false: ArmBranchTarget::Fallthrough,
                        },
                        Some(SemType::Bool),
                    );
                    self.compile_expr_to(
                        rhs,
                        ArmDest::Branch { on_true, on_false },
                        Some(SemType::Bool),
                    );
                    if let Some(lbl) = then_lbl {
                        self.asm.bind_label(lbl);
                    }
                    None
                }
                _ => {
                    let true_lbl = self.asm.new_label();
                    let false_lbl = self.asm.new_label();
                    let done_lbl = self.asm.new_label();
                    self.compile_expr_to(
                        expr_id,
                        ArmDest::Branch {
                            on_true: ArmBranchTarget::Jump(true_lbl),
                            on_false: ArmBranchTarget::Jump(false_lbl),
                        },
                        Some(SemType::Bool),
                    );
                    self.asm.bind_label(true_lbl);
                    let r_target = match dest {
                        ArmDest::Reg(r) => r,
                        _ => AReg::X0,
                    };
                    self.asm.mov_reg_imm64(r_target, 1);
                    self.asm.emit_b_to(ArmBranchTarget::Jump(done_lbl));
                    self.asm.bind_label(false_lbl);
                    self.asm.mov_reg_imm64(r_target, 0);
                    self.asm.bind_label(done_lbl);
                    self.place_in_dest(r_target, dest)
                }
            },
            ExprKind::Binary(op, lhs, rhs)
                if matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::NotEq
                        | BinaryOp::Lt
                        | BinaryOp::LtEq
                        | BinaryOp::Gt
                        | BinaryOp::GtEq
                ) =>
            {
                let cond = match op {
                    BinaryOp::Eq => ArmCond::Eq,
                    BinaryOp::NotEq => ArmCond::Ne,
                    BinaryOp::Lt => ArmCond::Lt,
                    BinaryOp::LtEq => ArmCond::Le,
                    BinaryOp::Gt => ArmCond::Gt,
                    BinaryOp::GtEq => ArmCond::Ge,
                    _ => ArmCond::Eq,
                };

                if let Some(r) = self.compile_simd_binary_op(op, lhs, rhs, expected_ty) {
                    return self.place_in_dest(r, dest);
                }

                let l_sem_ty = self.infer_expr_sem_type(lhs);
                let r_sem_ty = self.infer_expr_sem_type(rhs);
                let l_is_enum = matches!(l_sem_ty, Some(SemType::Enum(_)));
                let r_is_enum = matches!(r_sem_ty, Some(SemType::Enum(_)));
                if l_is_enum || r_is_enum {
                    let l_reg = if l_is_enum {
                        self.compile_enum_discriminant(lhs)
                    } else {
                        self.compile_expr_with_type(lhs, l_sem_ty)
                    };
                    let is_callee_saved = matches!(
                        l_reg,
                        AReg::X19
                            | AReg::X20
                            | AReg::X21
                            | AReg::X22
                            | AReg::X23
                            | AReg::X24
                            | AReg::X25
                            | AReg::X26
                            | AReg::X27
                            | AReg::X28
                    );
                    if is_callee_saved {
                        let r_reg = if r_is_enum {
                            self.compile_enum_discriminant(rhs)
                        } else {
                            self.compile_expr_with_type(rhs, r_sem_ty)
                        };
                        self.asm.cmp_reg_reg(l_reg, r_reg);
                    } else {
                        self.asm.push_reg(l_reg);
                        let r_reg = if r_is_enum {
                            self.compile_enum_discriminant(rhs)
                        } else {
                            self.compile_expr_with_type(rhs, r_sem_ty)
                        };
                        self.asm.pop_reg(AReg::X10);
                        self.asm.cmp_reg_reg(AReg::X10, r_reg);
                    }
                    return self.place_cond_in_dest(cond, dest);
                }

                // Fast path 1: RHS is small integer constant
                if let ExprKind::IntLit(val) = self.arena.exprs[rhs.0 as usize] {
                    if val >= 0
                        && val <= 4095
                        && !matches!(self.arena.exprs[lhs.0 as usize], ExprKind::FloatLit(_))
                    {
                        let l_reg = self.compile_expr_with_type(lhs, expected_ty);
                        self.asm.cmp_reg_imm32(l_reg, val as i32);
                        return self.place_cond_in_dest(cond, dest);
                    }
                }

                // Fast path 2: RHS is integer variable
                if let ExprKind::Ident(s, l) = self.arena.exprs[rhs.0 as usize] {
                    let vname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(&loc) = self.var_map.get(vname) {
                        let vty = self.var_types.get(vname).copied();
                        if vty != Some(SemType::F64) && vty != Some(SemType::F32) {
                            let l_reg = self.compile_expr_with_type(lhs, expected_ty);
                            match loc {
                                ArmVarLoc::Register(r) => self.asm.cmp_reg_reg(l_reg, r),
                                ArmVarLoc::Stack(off) => {
                                    self.asm.mov_reg_mem(AReg::X11, AReg::X29, -off);
                                    self.asm.cmp_reg_reg(l_reg, AReg::X11);
                                }
                            }
                            return self.place_cond_in_dest(cond, dest);
                        }
                    }
                }

                let l_sem_ty = self.infer_expr_sem_type(lhs);
                let r_sem_ty = self.infer_expr_sem_type(rhs);
                let is_float = l_sem_ty == Some(SemType::F64)
                    || r_sem_ty == Some(SemType::F64)
                    || l_sem_ty == Some(SemType::F32)
                    || r_sem_ty == Some(SemType::F32)
                    || matches!(self.arena.exprs[lhs.0 as usize], ExprKind::FloatLit(_))
                    || matches!(self.arena.exprs[rhs.0 as usize], ExprKind::FloatLit(_));

                if is_float {
                    let is_f64 = expected_ty == Some(SemType::F64)
                        || l_sem_ty == Some(SemType::F64)
                        || r_sem_ty == Some(SemType::F64);
                    let operand_ty = if is_f64 {
                        Some(SemType::F64)
                    } else {
                        Some(SemType::F32)
                    };
                    let l_reg = self.compile_expr_with_type(lhs, operand_ty);
                    self.asm.push_reg(l_reg);
                    let r_reg = self.compile_expr_with_type(rhs, operand_ty);
                    self.asm.pop_reg(AReg::X10);
                    if is_f64 {
                        self.asm.fmov_d_x(0, AReg::X10);
                        self.asm.fmov_d_x(1, r_reg);
                        self.asm.fcmp_d(0, 1);
                    } else {
                        self.asm.fmov_s_w(0, AReg::X10);
                        self.asm.fmov_s_w(1, r_reg);
                        self.asm.fcmp_s(0, 1);
                    }
                    let float_cond = match op {
                        BinaryOp::Eq => ArmCond::Eq,
                        BinaryOp::NotEq => ArmCond::Ne,
                        BinaryOp::Lt => ArmCond::Mi,
                        BinaryOp::LtEq => ArmCond::Ls,
                        BinaryOp::Gt => ArmCond::Gt,
                        BinaryOp::GtEq => ArmCond::Ge,
                        _ => ArmCond::Eq,
                    };
                    return self.place_cond_in_dest(float_cond, dest);
                }

                // General binary comparison: push/pop without permanent stack leaks
                let l_reg = self.compile_expr_with_type(lhs, expected_ty);
                let is_callee_saved = matches!(
                    l_reg,
                    AReg::X19
                        | AReg::X20
                        | AReg::X21
                        | AReg::X22
                        | AReg::X23
                        | AReg::X24
                        | AReg::X25
                        | AReg::X26
                        | AReg::X27
                        | AReg::X28
                );
                if is_callee_saved {
                    let r_reg = self.compile_expr_with_type(rhs, expected_ty);
                    self.asm.cmp_reg_reg(l_reg, r_reg);
                } else if self.regalloc_mode != RegAllocMode::Baseline
                    && !self.has_calls_in_expr(rhs)
                    && self.scratch_top < self.scratch_stack.len()
                {
                    let scratch = self.scratch_stack[self.scratch_top];
                    self.scratch_top += 1;
                    self.asm.mov_reg_reg(scratch, l_reg);
                    let r_reg = self.compile_expr_with_type(rhs, expected_ty);
                    self.scratch_top -= 1;
                    self.asm.cmp_reg_reg(scratch, r_reg);
                } else {
                    self.asm.push_reg(l_reg);
                    let r_reg = self.compile_expr_with_type(rhs, expected_ty);
                    self.asm.pop_reg(AReg::X10);
                    self.asm.cmp_reg_reg(AReg::X10, r_reg);
                }
                self.place_cond_in_dest(cond, dest)
            }
            _ => {
                let r = self.compile_expr_with_type(expr_id, expected_ty);
                if self.is_simd_type(expected_ty) {
                    if let ArmDest::Stack(off) = dest {
                        self.asm.neon_store_128_offset(0, AReg::X29, -off);
                        return None;
                    }
                }
                self.place_in_dest(r, dest)
            }
        }
    }

    fn compile_simd_binary_op(
        &mut self,
        op: BinaryOp,
        lhs: ExprId,
        rhs: ExprId,
        expected_ty: Option<SemType>,
    ) -> Option<AReg> {
        let l_sem_ty = self.infer_expr_sem_type(lhs);
        let r_sem_ty = self.infer_expr_sem_type(rhs);
        let is_l_simd = self.is_simd_type(l_sem_ty);
        let is_r_simd = self.is_simd_type(r_sem_ty);

        if !is_l_simd && !is_r_simd {
            return None;
        }

        // Case 1: Equality / Inequality between two SIMD structs
        if (op == BinaryOp::Eq || op == BinaryOp::NotEq) && is_l_simd && is_r_simd {
            let l_reg = self.compile_expr_with_type(lhs, l_sem_ty);
            self.asm.push_reg(l_reg);
            let r_reg = self.compile_expr_with_type(rhs, r_sem_ty);
            self.asm.pop_reg(AReg::X10); // l_reg
            self.asm.mov_reg_reg(AReg::X11, r_reg);

            // Compare 16 bytes: two 64-bit comparisons
            self.asm.mov_reg_mem(AReg::X12, AReg::X10, 0);
            self.asm.mov_reg_mem(AReg::X13, AReg::X11, 0);
            self.asm.sub_reg_reg(AReg::X12, AReg::X13);
            self.asm.mov_reg_mem(AReg::X14, AReg::X10, 8);
            self.asm.mov_reg_mem(AReg::X15, AReg::X11, 8);
            self.asm.sub_reg_reg(AReg::X14, AReg::X15);
            self.asm.orr_reg_reg(AReg::X12, AReg::X14);
            self.asm.cmp_reg_imm64(AReg::X12, 0);
            if op == BinaryOp::Eq {
                self.asm.cset_reg(AReg::X0, ArmCond::Eq);
            } else {
                self.asm.cset_reg(AReg::X0, ArmCond::Ne);
            }
            return Some(AReg::X0);
        }

        // Case 2: Vector op Vector
        if is_l_simd && is_r_simd {
            let s_ty = l_sem_ty.or(r_sem_ty).or(expected_ty);
            let sid = match s_ty {
                Some(SemType::Struct(id)) => id,
                _ => return None,
            };
            let sdef = &self.sema.structs[sid as usize];
            let lane_ty = sdef.simd_lane_type.unwrap_or(SemType::F32);

            let _l_reg = self.compile_expr_with_type(lhs, s_ty);
            let tmp_slot = self.reg_alloc.alloc_stack_bytes(16);
            self.asm.neon_store_128_offset(0, AReg::X29, -tmp_slot);

            let _r_reg = self.compile_expr_with_type(rhs, s_ty);
            self.asm.neon_mov(1, 0); // V1 = rhs
            self.asm.neon_load_128_offset(0, AReg::X29, -tmp_slot); // V0 = lhs

            match lane_ty {
                SemType::F32 => match op {
                    BinaryOp::Add => self.asm.neon_fadd(0, 0, 1),
                    BinaryOp::Sub => self.asm.neon_fsub(0, 0, 1),
                    BinaryOp::Mul => self.asm.neon_fmul(0, 0, 1),
                    BinaryOp::Div => self.asm.neon_fdiv(0, 0, 1),
                    _ => {}
                },
                SemType::I32 | SemType::U32 => match op {
                    BinaryOp::Add => self.asm.neon_add_i32(0, 0, 1),
                    BinaryOp::Sub => self.asm.neon_sub_i32(0, 0, 1),
                    BinaryOp::Mul => self.asm.neon_mul_i32(0, 0, 1),
                    _ => {}
                },
                _ => {}
            }

            let res_slot = self.reg_alloc.alloc_stack_bytes(16);
            self.asm.neon_store_128_offset(0, AReg::X29, -res_slot);
            self.asm.lea_reg_mem(AReg::X0, AReg::X29, -res_slot);
            return Some(AReg::X0);
        }

        // Case 3: Vector op Scalar (e.g. rect * 2.0 or rect / 2.0)
        if is_l_simd && !is_r_simd {
            let sid = match l_sem_ty {
                Some(SemType::Struct(id)) => id,
                _ => return None,
            };
            let sdef = &self.sema.structs[sid as usize];
            let lane_ty = sdef.simd_lane_type.unwrap_or(SemType::F32);

            let _l_reg = self.compile_expr_with_type(lhs, l_sem_ty);
            let tmp_slot = self.reg_alloc.alloc_stack_bytes(16);
            self.asm.neon_store_128_offset(0, AReg::X29, -tmp_slot);

            let r_reg = self.compile_expr_with_type(rhs, Some(lane_ty));
            self.asm.neon_dup_scalar(1, r_reg);
            self.asm.neon_load_128_offset(0, AReg::X29, -tmp_slot);

            match lane_ty {
                SemType::F32 => match op {
                    BinaryOp::Mul => self.asm.neon_fmul(0, 0, 1),
                    BinaryOp::Div => self.asm.neon_fdiv(0, 0, 1),
                    _ => {}
                },
                SemType::I32 | SemType::U32 => match op {
                    BinaryOp::Mul => self.asm.neon_mul_i32(0, 0, 1),
                    _ => {}
                },
                _ => {}
            }

            let res_slot = self.reg_alloc.alloc_stack_bytes(16);
            self.asm.neon_store_128_offset(0, AReg::X29, -res_slot);
            self.asm.lea_reg_mem(AReg::X0, AReg::X29, -res_slot);
            return Some(AReg::X0);
        }

        // Case 4: Scalar * Vector (e.g. 2.0 * rect)
        if !is_l_simd && is_r_simd && op == BinaryOp::Mul {
            let sid = match r_sem_ty {
                Some(SemType::Struct(id)) => id,
                _ => return None,
            };
            let sdef = &self.sema.structs[sid as usize];
            let lane_ty = sdef.simd_lane_type.unwrap_or(SemType::F32);

            let l_reg = self.compile_expr_with_type(lhs, Some(lane_ty));
            self.asm.push_reg(l_reg);

            let _r_reg = self.compile_expr_with_type(rhs, r_sem_ty);
            self.asm.neon_mov(1, 0); // V1 = rhs
            self.asm.pop_reg(AReg::X10);
            self.asm.neon_dup_scalar(0, AReg::X10);

            match lane_ty {
                SemType::F32 => self.asm.neon_fmul(0, 0, 1),
                SemType::I32 | SemType::U32 => self.asm.neon_mul_i32(0, 0, 1),
                _ => {}
            }

            let res_slot = self.reg_alloc.alloc_stack_bytes(16);
            self.asm.neon_store_128_offset(0, AReg::X29, -res_slot);
            self.asm.lea_reg_mem(AReg::X0, AReg::X29, -res_slot);
            return Some(AReg::X0);
        }

        None
    }

    #[inline(always)]
    fn compile_expr(&mut self, expr_id: ExprId) -> AReg {
        self.compile_expr_with_type(expr_id, None)
    }

    fn compile_expr_with_type(&mut self, expr_id: ExprId, expected_ty: Option<SemType>) -> AReg {
        if matches!(
            self.arena.exprs[expr_id.0 as usize],
            ExprKind::MethodCall(..) | ExprKind::Call(..)
        ) {
            if let Some((root, fid, setters)) = self.try_unravel_set_call(expr_id) {
                return self.compile_set_call(root, fid, &setters);
            }
        }
        let res_reg = match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::StringLit(start, _len) => {
                let ptr = (self.src.as_ptr() as usize + start as usize) as u64;
                self.asm.mov_reg_imm64(AReg::X0, ptr);
                AReg::X0
            }
            ExprKind::IntLit(val) => {
                let imm = if expected_ty == Some(SemType::F32) {
                    (val as f32).to_bits() as u64
                } else if expected_ty == Some(SemType::F64) {
                    (val as f64).to_bits()
                } else {
                    val as u64
                };
                self.asm.mov_reg_imm64(AReg::X0, imm);
                AReg::X0
            }
            ExprKind::FloatLit(f) => {
                let bits = if expected_ty == Some(SemType::F64) {
                    (f as f64).to_bits()
                } else {
                    (f as f32).to_bits() as u64
                };
                self.asm.mov_reg_imm64(AReg::X0, bits);
                AReg::X0
            }
            ExprKind::BoolLit(b) => {
                self.asm.mov_reg_imm64(AReg::X0, if b { 1 } else { 0 });
                AReg::X0
            }
            ExprKind::Ident(s, l) => {
                let vname = &self.src[s as usize..s as usize + l as usize];
                if let Some(unroll) = self.find_active_unroll(vname).cloned() {
                    if let Some(loc) = unroll.base_loc {
                        match loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(AReg::X10, r),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off)
                            }
                        }
                        if unroll.field_size == 1 {
                            self.asm
                                .mov_reg_mem8(AReg::X0, AReg::X10, unroll.field_offset as i32);
                        } else if unroll.field_size == 2 {
                            self.asm
                                .mov_reg_mem16(AReg::X0, AReg::X10, unroll.field_offset as i32);
                        } else if unroll.field_size <= 4 {
                            self.asm
                                .mov_reg_mem32(AReg::X0, AReg::X10, unroll.field_offset as i32);
                        } else {
                            self.asm
                                .mov_reg_mem(AReg::X0, AReg::X10, unroll.field_offset as i32);
                        }
                        return AReg::X0;
                    }
                }
                if let Some(&(crate::sema::VarState::Moved, _)) = self.var_states.get(vname) {
                    self.errors.push(format!("Use of moved value: {}", vname));
                }
                if let Some(&loc) = self.var_map.get(vname) {
                    self.record_var_read(vname, loc);
                    let vty = self.var_types.get(vname).copied().or(expected_ty);
                    if self.is_simd_type(vty) {
                        if let ArmVarLoc::Stack(off) = loc {
                            self.asm.neon_load_128_offset(0, AReg::X29, -off);
                            self.asm.lea_reg_mem(AReg::X0, AReg::X29, -off);
                            return AReg::X0;
                        }
                    }
                    match loc {
                        ArmVarLoc::Register(r) => r,
                        ArmVarLoc::Stack(off) => {
                            self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                            AReg::X0
                        }
                    }
                } else if let Some(&cid) = self.sema.const_map.get(vname) {
                    let cdef = &self.sema.constants[cid as usize];
                    match &cdef.val {
                        crate::sema::ConstValue::Int(val) => {
                            self.asm.mov_reg_imm64(AReg::X0, *val as u64);
                            AReg::X0
                        }
                        crate::sema::ConstValue::Float(f) => {
                            let bits =
                                if cdef.ty == SemType::F64 || expected_ty == Some(SemType::F64) {
                                    (*f as f64).to_bits()
                                } else {
                                    (*f as f32).to_bits() as u64
                                };
                            self.asm.mov_reg_imm64(AReg::X0, bits);
                            AReg::X0
                        }
                        crate::sema::ConstValue::Bool(b) => {
                            self.asm.mov_reg_imm64(AReg::X0, if *b { 1 } else { 0 });
                            AReg::X0
                        }
                        crate::sema::ConstValue::Str(_) => {
                            let ptr = (self.src.as_ptr() as usize + cdef.span.0 as usize) as u64;
                            self.asm.mov_reg_imm64(AReg::X0, ptr);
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
                        self.record_var_read(vname, loc);
                        let vty = self.var_types.get(vname).copied().or(expected_ty);
                        if self.is_simd_type(vty) {
                            if let ArmVarLoc::Stack(off) = loc {
                                self.asm.neon_load_128_offset(0, AReg::X29, -off);
                                self.asm.lea_reg_mem(AReg::X0, AReg::X29, -off);
                                return AReg::X0;
                            }
                        }
                        match loc {
                            ArmVarLoc::Register(r) => r,
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                                AReg::X0
                            }
                        }
                    } else if let Some(&cid) = self.sema.const_map.get(vname) {
                        let cdef = &self.sema.constants[cid as usize];
                        match &cdef.val {
                            crate::sema::ConstValue::Int(val) => {
                                self.asm.mov_reg_imm64(AReg::X0, *val as u64);
                                AReg::X0
                            }
                            crate::sema::ConstValue::Float(f) => {
                                let bits = if cdef.ty == SemType::F64
                                    || expected_ty == Some(SemType::F64)
                                {
                                    (*f as f64).to_bits()
                                } else {
                                    (*f as f32).to_bits() as u64
                                };
                                self.asm.mov_reg_imm64(AReg::X0, bits);
                                AReg::X0
                            }
                            crate::sema::ConstValue::Bool(b) => {
                                self.asm.mov_reg_imm64(AReg::X0, if *b { 1 } else { 0 });
                                AReg::X0
                            }
                            crate::sema::ConstValue::Str(_) => {
                                let ptr =
                                    (self.src.as_ptr() as usize + cdef.span.0 as usize) as u64;
                                self.asm.mov_reg_imm64(AReg::X0, ptr);
                                AReg::X0
                            }
                        }
                    } else {
                        self.asm.mov_reg_imm64(AReg::X0, 0);
                        AReg::X0
                    }
                } else if slice.len() >= 2 {
                    let ename =
                        &self.src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    let vname =
                        &self.src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                    if slice.len() == 2 {
                        if let Some(unroll) = self.find_active_unroll(ename).cloned() {
                            let fname_copy = unroll.field_name.clone();
                            let foff = unroll.field_offset;
                            let fsz = unroll.field_size;
                            let fty = unroll.field_ty;
                            let bloc = unroll.base_loc;
                            match vname {
                                "name" => {
                                    let str_ptr = self.intern_string_literal(&fname_copy);
                                    self.asm.mov_reg_imm64(AReg::X0, str_ptr as u64);
                                    return AReg::X0;
                                }
                                "offset" => {
                                    self.asm.mov_reg_imm64(AReg::X0, foff as u64);
                                    return AReg::X0;
                                }
                                "size" => {
                                    self.asm.mov_reg_imm64(AReg::X0, fsz as u64);
                                    return AReg::X0;
                                }
                                "type_id" => {
                                    let tid = self.sema.type_id_of(fty);
                                    self.asm.mov_reg_imm64(AReg::X0, tid as u64);
                                    return AReg::X0;
                                }
                                "value" => {
                                    if let Some(loc) = bloc {
                                        match loc {
                                            ArmVarLoc::Register(r) => {
                                                self.asm.mov_reg_reg(AReg::X10, r)
                                            }
                                            ArmVarLoc::Stack(off) => {
                                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off)
                                            }
                                        }
                                        if fsz == 1 {
                                            self.asm.mov_reg_mem8(AReg::X0, AReg::X10, foff as i32);
                                        } else if fsz == 2 {
                                            self.asm.mov_reg_mem16(
                                                AReg::X0,
                                                AReg::X10,
                                                foff as i32,
                                            );
                                        } else if fsz <= 4 {
                                            self.asm.mov_reg_mem32(
                                                AReg::X0,
                                                AReg::X10,
                                                foff as i32,
                                            );
                                        } else {
                                            self.asm.mov_reg_mem(AReg::X0, AReg::X10, foff as i32);
                                        }
                                        return AReg::X0;
                                    }
                                }
                                _ => {}
                            }
                        }
                        if let Some(&fid) = self.sema.flag_map.get(ename) {
                            let fdef = &self.sema.flags[fid as usize];
                            if let Some(&val) = fdef.variant_map.get(vname) {
                                self.asm.mov_reg_imm64(AReg::X0, val);
                                return AReg::X0;
                            }
                        }
                        if let Some(&eid) = self.sema.enum_map.get(ename) {
                            let edef = &self.sema.enums[eid as usize];
                            if let Some(disc) = edef.variant_discriminant(vname) {
                                if edef.is_unit() || expected_ty.map_or(false, |t| t.is_integer()) {
                                    self.asm.mov_reg_imm64(AReg::X0, disc as u64);
                                    return AReg::X0;
                                }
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
                    if let Some(&loc) = self.var_map.get(ename) {
                        let is_simd = self.is_simd_type(self.var_types.get(ename).copied());
                        let mut b_reg = match loc {
                            ArmVarLoc::Register(r) => r,
                            ArmVarLoc::Stack(off) => {
                                if is_simd {
                                    self.asm.lea_reg_mem(AReg::X11, AReg::X29, -off);
                                } else {
                                    self.asm.mov_reg_mem(AReg::X11, AReg::X29, -off);
                                }
                                AReg::X11
                            }
                        };
                        let mut curr_ty = self.var_types.get(ename).copied();
                        if curr_ty.is_none() && slice.len() == 2 {
                            let fname = &self.src
                                [slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                            let (offset, size) = self.sema.find_field(None, fname);
                            if size == 16 {
                                self.asm.lea_reg_mem(AReg::X0, b_reg, offset as i32);
                            } else if size == 1 {
                                self.asm.mov_reg_mem8(AReg::X0, b_reg, offset as i32);
                            } else if size == 2 {
                                self.asm.mov_reg_mem16(AReg::X0, b_reg, offset as i32);
                            } else if size <= 4 {
                                self.asm.mov_reg_mem32(AReg::X0, b_reg, offset as i32);
                            } else {
                                self.asm.mov_reg_mem(AReg::X0, b_reg, offset as i32);
                            }
                            return AReg::X0;
                        }
                        let mut i = 1;
                        while i < slice.len() {
                            if let Some(SemType::Struct(sid)) = curr_ty {
                                let fname = &self.src[slice[i].0 as usize
                                    ..slice[i].0 as usize + slice[i].1 as usize];
                                let (offset, size) = self.sema.find_field_by_id(sid, fname);
                                if let Some(sdef) = self.sema.structs.get(sid as usize) {
                                    if let Some(f) = sdef.get_field(fname) {
                                        curr_ty = Some(f.ty);
                                        match f.ty {
                                            SemType::Struct(_) => {
                                                self.asm.lea_reg_mem(
                                                    AReg::X11,
                                                    b_reg,
                                                    offset as i32,
                                                );
                                                b_reg = AReg::X11;
                                                i += 1;
                                            }
                                            SemType::Table(_) => {
                                                self.asm.mov_reg_mem(
                                                    AReg::X11,
                                                    b_reg,
                                                    offset as i32,
                                                );
                                                b_reg = AReg::X11;
                                                i += 1;
                                                break;
                                            }
                                            SemType::Slice(_) => {
                                                self.asm.lea_reg_mem(
                                                    AReg::X11,
                                                    b_reg,
                                                    offset as i32,
                                                );
                                                b_reg = AReg::X11;
                                                i += 1;
                                                break;
                                            }
                                            _ => {
                                                if i + 1 == slice.len() {
                                                    if size == 16 {
                                                        self.asm.lea_reg_mem(
                                                            AReg::X0,
                                                            b_reg,
                                                            offset as i32,
                                                        );
                                                    } else if size == 1 {
                                                        self.asm.mov_reg_mem8(
                                                            AReg::X0,
                                                            b_reg,
                                                            offset as i32,
                                                        );
                                                    } else if size == 2 {
                                                        self.asm.mov_reg_mem16(
                                                            AReg::X0,
                                                            b_reg,
                                                            offset as i32,
                                                        );
                                                    } else if size <= 4 {
                                                        self.asm.mov_reg_mem32(
                                                            AReg::X0,
                                                            b_reg,
                                                            offset as i32,
                                                        );
                                                    } else {
                                                        self.asm.mov_reg_mem(
                                                            AReg::X0,
                                                            b_reg,
                                                            offset as i32,
                                                        );
                                                    }
                                                    return AReg::X0;
                                                }
                                                i += 1;
                                                break;
                                            }
                                        }
                                    } else {
                                        break;
                                    }
                                } else {
                                    break;
                                }
                            } else {
                                break;
                            }
                        }
                        if i < slice.len() {
                            if let Some(SemType::Table(tid)) = curr_ty {
                                let tdef = self.sema.tables.get(tid as usize);
                                let remaining = &slice[i..];
                                if remaining.len() == 1 {
                                    let col_name = &self.src[remaining[0].0 as usize
                                        ..remaining[0].0 as usize + remaining[0].1 as usize];
                                    if col_name == "count"
                                        || col_name == "rows"
                                        || col_name == "len"
                                    {
                                        self.asm.mov_reg_mem32(AReg::X0, b_reg, 0);
                                        return AReg::X0;
                                    } else if col_name == "capacity" {
                                        self.asm.mov_reg_mem32(AReg::X0, b_reg, 4);
                                        return AReg::X0;
                                    }
                                }
                                if let Some(tdef) = tdef {
                                    let (col, is_slice_prop, is_slice_len) = if let Some(col) =
                                        tdef.find_column_by_spans(self.src, remaining)
                                    {
                                        (Some(col), false, false)
                                    } else if remaining.len() > 1 {
                                        let last_sp = remaining.last().unwrap();
                                        let last = &self.src[last_sp.0 as usize
                                            ..last_sp.0 as usize + last_sp.1 as usize];
                                        if last == "len" || last == "ptr" {
                                            let col_opt = tdef.find_column_by_spans(
                                                self.src,
                                                &remaining[..remaining.len() - 1],
                                            );
                                            (col_opt, true, last == "len")
                                        } else {
                                            (None, false, false)
                                        }
                                    } else {
                                        (None, false, false)
                                    };
                                    if let Some(col) = col {
                                        if is_slice_prop {
                                            if is_slice_len {
                                                self.asm.mov_reg_mem32(AReg::X0, b_reg, 4);
                                                return AReg::X0;
                                            } else {
                                                let col_bit = col.bit_idx;
                                                self.asm.mov_reg_mem(AReg::X10, b_reg, 32);
                                                self.asm.mov_reg_mem(
                                                    AReg::X0,
                                                    AReg::X10,
                                                    (col_bit as i32) * 8,
                                                );
                                                return AReg::X0;
                                            }
                                        }
                                        let col_bit = col.bit_idx;
                                        self.asm.mov_reg_mem(AReg::X10, b_reg, 32);
                                        self.asm.mov_reg_mem(
                                            AReg::X10,
                                            AReg::X10,
                                            (col_bit as i32) * 8,
                                        );
                                        self.asm.mov_reg_mem32(AReg::X11, b_reg, 4);
                                        let off = self.reg_alloc.alloc_stack_bytes(16);
                                        self.asm.lea_reg_mem(AReg::X1, AReg::X29, -off);
                                        self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                                        self.asm.mov_mem_reg(AReg::X1, 8, AReg::X11);
                                        self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                                        return AReg::X0;
                                    }
                                }
                            } else if let Some(SemType::Slice(_)) = curr_ty {
                                let fname = &self.src[slice[i].0 as usize
                                    ..slice[i].0 as usize + slice[i].1 as usize];
                                if fname == "ptr" {
                                    self.asm.mov_reg_mem(AReg::X0, b_reg, 0);
                                    return AReg::X0;
                                } else if fname == "len" {
                                    self.asm.mov_reg_mem(AReg::X0, b_reg, 8);
                                    return AReg::X0;
                                }
                            }
                        } else {
                            if b_reg != AReg::X0 {
                                self.asm.mov_reg_reg(AReg::X0, b_reg);
                            }
                            return AReg::X0;
                        }
                    }
                    self.asm.mov_reg_imm64(AReg::X0, 0);
                    AReg::X0
                } else {
                    self.asm.mov_reg_imm64(AReg::X0, 0);
                    AReg::X0
                }
            }
            ExprKind::Binary(BinaryOp::LogicalAnd, lhs, rhs) => {
                let l_reg = self.compile_expr_with_type(lhs, Some(SemType::Bool));
                self.asm.test_reg_reg(l_reg, l_reg);
                let false_jcc = self.asm.code.len();
                self.asm.jcc_rel32(ArmCond::Eq, 0);

                let r_reg = self.compile_expr_with_type(rhs, Some(SemType::Bool));
                self.asm.test_reg_reg(r_reg, r_reg);
                let false_jcc2 = self.asm.code.len();
                self.asm.jcc_rel32(ArmCond::Eq, 0);

                self.asm.mov_reg_imm64(AReg::X0, 1);
                let end_jmp = self.asm.code.len();
                self.asm.jmp_rel32(0);

                let false_target = self.asm.code.len();
                self.asm.patch_b_cond(false_jcc, false_target, ArmCond::Eq);
                self.asm.patch_b_cond(false_jcc2, false_target, ArmCond::Eq);
                self.asm.mov_reg_imm64(AReg::X0, 0);

                let end_target = self.asm.code.len();
                self.asm.patch_b(end_jmp, end_target);
                return AReg::X0;
            }
            ExprKind::Binary(BinaryOp::LogicalOr, lhs, rhs) => {
                let l_reg = self.compile_expr_with_type(lhs, Some(SemType::Bool));
                self.asm.test_reg_reg(l_reg, l_reg);
                let true_jcc = self.asm.code.len();
                self.asm.jcc_rel32(ArmCond::Ne, 0);

                let r_reg = self.compile_expr_with_type(rhs, Some(SemType::Bool));
                self.asm.test_reg_reg(r_reg, r_reg);
                let true_jcc2 = self.asm.code.len();
                self.asm.jcc_rel32(ArmCond::Ne, 0);

                self.asm.mov_reg_imm64(AReg::X0, 0);
                let end_jmp = self.asm.code.len();
                self.asm.jmp_rel32(0);

                let true_target = self.asm.code.len();
                self.asm.patch_b_cond(true_jcc, true_target, ArmCond::Ne);
                self.asm.patch_b_cond(true_jcc2, true_target, ArmCond::Ne);
                self.asm.mov_reg_imm64(AReg::X0, 1);

                let end_target = self.asm.code.len();
                self.asm.patch_b(end_jmp, end_target);
                return AReg::X0;
            }
            ExprKind::Binary(op, lhs, rhs) => {
                if let Some(r) = self.compile_simd_binary_op(op, lhs, rhs, expected_ty) {
                    return r;
                }
                let is_known_int = matches!(
                    expected_ty,
                    Some(
                        SemType::I32
                            | SemType::I64
                            | SemType::U32
                            | SemType::U64
                            | SemType::I16
                            | SemType::U16
                            | SemType::I8
                            | SemType::U8
                    )
                );
                let (is_f64, is_f32) = if is_known_int {
                    (false, false)
                } else {
                    if matches!(self.arena.exprs[lhs.0 as usize], ExprKind::IntLit(_))
                        && matches!(self.arena.exprs[rhs.0 as usize], ExprKind::IntLit(_))
                    {
                        if let Some(c) = self.eval_const_expr_u64(expr_id) {
                            self.asm.mov_reg_imm64(AReg::X0, c);
                            return AReg::X0;
                        }
                    }
                    let l_sem_ty = self.infer_expr_sem_type(lhs);
                    let r_sem_ty = self.infer_expr_sem_type(rhs);
                    let f64 = expected_ty == Some(SemType::F64)
                        || l_sem_ty == Some(SemType::F64)
                        || r_sem_ty == Some(SemType::F64);
                    let f32 = !f64
                        && (expected_ty == Some(SemType::F32)
                            || l_sem_ty == Some(SemType::F32)
                            || r_sem_ty == Some(SemType::F32)
                            || matches!(self.arena.exprs[lhs.0 as usize], ExprKind::FloatLit(_))
                            || matches!(self.arena.exprs[rhs.0 as usize], ExprKind::FloatLit(_)));
                    (f64, f32)
                };

                let operand_ty = if is_f64 {
                    Some(SemType::F64)
                } else if is_f32 {
                    Some(SemType::F32)
                } else {
                    expected_ty
                };

                let l_sem_ty = self.infer_expr_sem_type(lhs);
                let r_sem_ty = self.infer_expr_sem_type(rhs);
                if matches!(
                    op,
                    BinaryOp::Eq
                        | BinaryOp::NotEq
                        | BinaryOp::Lt
                        | BinaryOp::LtEq
                        | BinaryOp::Gt
                        | BinaryOp::GtEq
                ) && (matches!(l_sem_ty, Some(SemType::Enum(_)))
                    || matches!(r_sem_ty, Some(SemType::Enum(_))))
                {
                    let l_is_enum = matches!(l_sem_ty, Some(SemType::Enum(_)));
                    let r_is_enum = matches!(r_sem_ty, Some(SemType::Enum(_)));
                    let l_reg = if l_is_enum {
                        self.compile_enum_discriminant(lhs)
                    } else {
                        self.compile_expr_with_type(lhs, l_sem_ty)
                    };
                    let is_callee_saved = matches!(
                        l_reg,
                        AReg::X19
                            | AReg::X20
                            | AReg::X21
                            | AReg::X22
                            | AReg::X23
                            | AReg::X24
                            | AReg::X25
                            | AReg::X26
                            | AReg::X27
                            | AReg::X28
                    );
                    if is_callee_saved {
                        let r_reg = if r_is_enum {
                            self.compile_enum_discriminant(rhs)
                        } else {
                            self.compile_expr_with_type(rhs, r_sem_ty)
                        };
                        return self.compile_int_binary_op(op, l_reg, r_reg);
                    } else {
                        self.asm.push_reg(l_reg);
                        let r_reg = if r_is_enum {
                            self.compile_enum_discriminant(rhs)
                        } else {
                            self.compile_expr_with_type(rhs, r_sem_ty)
                        };
                        self.asm.pop_reg(AReg::X10);
                        return self.compile_int_binary_op(op, AReg::X10, r_reg);
                    }
                }

                if !is_f64 && !is_f32 {
                    match self.arena.exprs[rhs.0 as usize] {
                        ExprKind::IntLit(val) => {
                            let l_reg = self.compile_expr_with_type(lhs, operand_ty);
                            if op == BinaryOp::Add && val >= 0 && val <= 4095 {
                                self.asm.add_reg_imm(AReg::X0, l_reg, val as u32);
                                return AReg::X0;
                            } else if op == BinaryOp::Sub && val >= 0 && val <= 4095 {
                                self.asm.sub_reg_imm(AReg::X0, l_reg, val as u32);
                                return AReg::X0;
                            } else {
                                self.asm.mov_reg_imm64(AReg::X11, val as u64);
                                return self.compile_int_binary_op(op, l_reg, AReg::X11);
                            }
                        }
                        ExprKind::Ident(s, l) => {
                            let vname = &self.src[s as usize..s as usize + l as usize];
                            if let Some(&loc) = self.var_map.get(vname) {
                                self.record_var_read(vname, loc);
                                let l_reg = self.compile_expr_with_type(lhs, operand_ty);
                                match loc {
                                    ArmVarLoc::Register(r) => {
                                        return self.compile_int_binary_op(op, l_reg, r);
                                    }
                                    ArmVarLoc::Stack(off) => {
                                        self.asm.mov_reg_mem(AReg::X11, AReg::X29, -off);
                                        return self.compile_int_binary_op(op, l_reg, AReg::X11);
                                    }
                                }
                            }
                            let l_reg = self.compile_expr_with_type(lhs, operand_ty);
                            let is_callee_saved = matches!(
                                l_reg,
                                AReg::X19
                                    | AReg::X20
                                    | AReg::X21
                                    | AReg::X22
                                    | AReg::X23
                                    | AReg::X24
                                    | AReg::X25
                                    | AReg::X26
                                    | AReg::X27
                                    | AReg::X28
                            );
                            if is_callee_saved {
                                let r_reg = self.compile_expr_with_type(rhs, operand_ty);
                                return self.compile_int_binary_op(op, l_reg, r_reg);
                            } else if self.regalloc_mode != RegAllocMode::Baseline
                                && self.is_pure_arithmetic_expr(rhs)
                                && self.scratch_top < self.scratch_stack.len()
                            {
                                let scratch = self.scratch_stack[self.scratch_top];
                                self.scratch_top += 1;
                                self.asm.mov_reg_reg(scratch, l_reg);
                                let r_reg = self.compile_expr_with_type(rhs, operand_ty);
                                self.scratch_top -= 1;
                                return self.compile_int_binary_op(op, scratch, r_reg);
                            } else {
                                self.asm.push_reg(l_reg);
                                let r_reg = self.compile_expr_with_type(rhs, operand_ty);
                                self.asm.pop_reg(AReg::X10);
                                return self.compile_int_binary_op(op, AReg::X10, r_reg);
                            }
                        }
                        _ => {
                            let l_reg = self.compile_expr_with_type(lhs, operand_ty);
                            let is_callee_saved = matches!(
                                l_reg,
                                AReg::X19
                                    | AReg::X20
                                    | AReg::X21
                                    | AReg::X22
                                    | AReg::X23
                                    | AReg::X24
                                    | AReg::X25
                                    | AReg::X26
                                    | AReg::X27
                                    | AReg::X28
                            );
                            if is_callee_saved {
                                let r_reg = self.compile_expr_with_type(rhs, operand_ty);
                                return self.compile_int_binary_op(op, l_reg, r_reg);
                            } else if self.regalloc_mode != RegAllocMode::Baseline
                                && self.is_pure_arithmetic_expr(rhs)
                                && self.scratch_top < self.scratch_stack.len()
                            {
                                let scratch = self.scratch_stack[self.scratch_top];
                                self.scratch_top += 1;
                                self.asm.mov_reg_reg(scratch, l_reg);
                                let r_reg = self.compile_expr_with_type(rhs, operand_ty);
                                self.scratch_top -= 1;
                                return self.compile_int_binary_op(op, scratch, r_reg);
                            } else {
                                self.asm.push_reg(l_reg);
                                let r_reg = self.compile_expr_with_type(rhs, operand_ty);
                                self.asm.pop_reg(AReg::X10);
                                return self.compile_int_binary_op(op, AReg::X10, r_reg);
                            }
                        }
                    }
                }

                let l_reg = self.compile_expr_with_type(lhs, operand_ty);
                self.asm.push_reg(l_reg);
                let r_reg = self.compile_expr_with_type(rhs, operand_ty);
                self.asm.pop_reg(AReg::X10);
                let (l_op_reg, r_op_reg) = (AReg::X10, r_reg);

                if is_f64 {
                    self.asm.fmov_d_x(0, l_op_reg);
                    self.asm.fmov_d_x(1, r_op_reg);
                    match op {
                        BinaryOp::Add => {
                            self.asm.fadd_d(0, 0, 1);
                            self.asm.fmov_x_d(AReg::X0, 0);
                        }
                        BinaryOp::Sub => {
                            self.asm.fsub_d(0, 0, 1);
                            self.asm.fmov_x_d(AReg::X0, 0);
                        }
                        BinaryOp::Mul => {
                            self.asm.fmul_d(0, 0, 1);
                            self.asm.fmov_x_d(AReg::X0, 0);
                        }
                        BinaryOp::Div => {
                            self.asm.fdiv_d(0, 0, 1);
                            self.asm.fmov_x_d(AReg::X0, 0);
                        }
                        BinaryOp::Eq => {
                            self.asm.fcmp_d(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Eq);
                        }
                        BinaryOp::NotEq => {
                            self.asm.fcmp_d(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Ne);
                        }
                        BinaryOp::Lt => {
                            self.asm.fcmp_d(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Mi);
                        }
                        BinaryOp::LtEq => {
                            self.asm.fcmp_d(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Ls);
                        }
                        BinaryOp::Gt => {
                            self.asm.fcmp_d(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Gt);
                        }
                        BinaryOp::GtEq => {
                            self.asm.fcmp_d(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Ge);
                        }
                        _ => {
                            self.asm.mov_reg_reg(AReg::X0, l_op_reg);
                        }
                    }
                    return AReg::X0;
                }

                if is_f32 {
                    self.asm.fmov_s_w(0, l_op_reg);
                    self.asm.fmov_s_w(1, r_op_reg);
                    match op {
                        BinaryOp::Add => {
                            self.asm.fadd_s(0, 0, 1);
                            self.asm.fmov_w_s(AReg::X0, 0);
                        }
                        BinaryOp::Sub => {
                            self.asm.fsub_s(0, 0, 1);
                            self.asm.fmov_w_s(AReg::X0, 0);
                        }
                        BinaryOp::Mul => {
                            self.asm.fmul_s(0, 0, 1);
                            self.asm.fmov_w_s(AReg::X0, 0);
                        }
                        BinaryOp::Div => {
                            self.asm.fdiv_s(0, 0, 1);
                            self.asm.fmov_w_s(AReg::X0, 0);
                        }
                        BinaryOp::Eq => {
                            self.asm.fcmp_s(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Eq);
                        }
                        BinaryOp::NotEq => {
                            self.asm.fcmp_s(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Ne);
                        }
                        BinaryOp::Lt => {
                            self.asm.fcmp_s(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Mi);
                        }
                        BinaryOp::LtEq => {
                            self.asm.fcmp_s(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Ls);
                        }
                        BinaryOp::Gt => {
                            self.asm.fcmp_s(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Gt);
                        }
                        BinaryOp::GtEq => {
                            self.asm.fcmp_s(0, 1);
                            self.asm.cset_reg(AReg::X0, ArmCond::Ge);
                        }
                        _ => {
                            self.asm.mov_reg_reg(AReg::X0, l_op_reg);
                        }
                    }
                    return AReg::X0;
                }

                self.compile_int_binary_op(op, l_op_reg, r_op_reg)
            }
            ExprKind::Unary(op, sub) => {
                let sub_sem = self.infer_expr_sem_type(sub);
                let is_f64 = expected_ty == Some(SemType::F64) || sub_sem == Some(SemType::F64);
                let is_f32 = !is_f64
                    && (expected_ty == Some(SemType::F32)
                        || sub_sem == Some(SemType::F32)
                        || matches!(self.arena.exprs[sub.0 as usize], ExprKind::FloatLit(_)));
                let sub_ty = if is_f64 {
                    Some(SemType::F64)
                } else if is_f32 {
                    Some(SemType::F32)
                } else {
                    expected_ty
                };
                let r = self.compile_expr_with_type(sub, sub_ty);
                match op {
                    UnaryOp::Neg => {
                        if is_f64 {
                            self.asm.fmov_d_x(0, r);
                            self.asm.fneg_d(0, 0);
                            self.asm.fmov_x_d(AReg::X0, 0);
                            AReg::X0
                        } else if is_f32 {
                            self.asm.fmov_s_w(0, r);
                            self.asm.fneg_s(0, 0);
                            self.asm.fmov_w_s(AReg::X0, 0);
                            AReg::X0
                        } else {
                            self.asm.neg_reg(r);
                            r
                        }
                    }
                    UnaryOp::Not => {
                        self.asm.cmp_reg_imm32(r, 0);
                        self.asm.cset_reg(AReg::X0, ArmCond::Eq);
                        AReg::X0
                    }
                    UnaryOp::BitNot => {
                        self.asm.mvn_reg_reg(r, r);
                        r
                    }
                    UnaryOp::Ref | UnaryOp::Mut => r,
                }
            }
            ExprKind::OrReturn {
                expr,
                error_override,
            } => {
                let ok_lbl = self.asm.new_label();
                let r = self.compile_expr(expr);
                self.asm.mov_reg_mem(AReg::X10, r, 0);
                self.asm.test_reg_reg(AReg::X10, AReg::X10);
                self.asm
                    .emit_b_cond_to(ArmCond::Eq, ArmBranchTarget::Jump(ok_lbl));

                let ret_ty = self
                    .current_func_id
                    .and_then(|fid| self.sema.functions.get(fid as usize))
                    .map(|f| f.ret_type);
                let is_two_word = ret_ty.map_or(false, |t| self.sema.is_two_word_type(t));

                if is_two_word {
                    if let Some(override_expr) = error_override {
                        let err_reg = self.compile_expr(override_expr);
                        if err_reg != AReg::X1 {
                            self.asm.mov_reg_reg(AReg::X1, err_reg);
                        }
                        self.asm.mov_reg_imm64(AReg::X0, 1);
                    } else {
                        self.asm.mov_reg_mem(AReg::X1, r, 8);
                        self.asm.mov_reg_mem(AReg::X0, r, 0);
                    }
                } else {
                    self.asm.mov_reg_reg(AReg::X0, r);
                }

                if !self.scope_cleanups.is_empty() {
                    self.asm.push_reg(AReg::X0);
                    if is_two_word {
                        self.asm.push_reg(AReg::X1);
                    }
                    for cleanup in self.scope_cleanups.clone().iter().rev() {
                        self.emit_cleanup(cleanup);
                    }
                    if is_two_word {
                        self.asm.pop_reg(AReg::X1);
                    }
                    self.asm.pop_reg(AReg::X0);
                }
                if let Some(span_id) = self.current_func_span_id {
                    let exit_addr = self.get_host_symbol("neolang_profile_exit").unwrap_or(0);
                    self.asm.push_reg(AReg::X0);
                    if is_two_word {
                        self.asm.push_reg(AReg::X1);
                    }
                    self.asm.mov_reg_imm64(AReg::X0, span_id as u64);
                    self.asm.mov_reg_imm64(AReg::X11, exit_addr as u64);
                    self.asm.call_reg(AReg::X11);
                    if is_two_word {
                        self.asm.pop_reg(AReg::X1);
                    }
                    self.asm.pop_reg(AReg::X0);
                }
                self.emit_epilogue();

                self.asm.bind_label(ok_lbl);
                self.asm.mov_reg_mem(AReg::X0, r, 8);
                AReg::X0
            }
            ExprKind::OrElse { expr, fallback } => {
                let ok_lbl = self.asm.new_label();
                let done_lbl = self.asm.new_label();
                let r = self.compile_expr(expr);
                self.asm.mov_reg_mem(AReg::X10, r, 0);
                self.asm.test_reg_reg(AReg::X10, AReg::X10);
                self.asm
                    .emit_b_cond_to(ArmCond::Eq, ArmBranchTarget::Jump(ok_lbl));

                let fb_reg = self.compile_expr(fallback);
                if fb_reg != AReg::X0 {
                    self.asm.mov_reg_reg(AReg::X0, fb_reg);
                }
                self.asm.emit_b_to(ArmBranchTarget::Jump(done_lbl));

                self.asm.bind_label(ok_lbl);
                self.asm.mov_reg_mem(AReg::X0, r, 8);

                self.asm.bind_label(done_lbl);
                AReg::X0
            }
            ExprKind::If(cond_expr, then_stmts, else_stmts) => {
                let else_lbl = self.asm.new_label();
                let end_lbl = self.asm.new_label();
                let else_slice = self.arena.stmt_slice(else_stmts);

                if !else_slice.is_empty() {
                    self.compile_expr_to(
                        cond_expr,
                        ArmDest::Branch {
                            on_true: ArmBranchTarget::Fallthrough,
                            on_false: ArmBranchTarget::Jump(else_lbl),
                        },
                        Some(SemType::Bool),
                    );

                    let before_states = self.var_states.clone();
                    for &s in self.arena.stmt_slice(then_stmts) {
                        self.compile_stmt(s);
                    }
                    let then_states = self.var_states.clone();

                    self.asm.emit_b_to(ArmBranchTarget::Jump(end_lbl));
                    self.asm.bind_label(else_lbl);

                    self.var_states = before_states.clone();
                    for &s in else_slice {
                        self.compile_stmt(s);
                    }
                    let else_states = self.var_states.clone();

                    self.asm.bind_label(end_lbl);

                    self.var_states = before_states;
                    for (_, k, (tst, _)) in &then_states.entries {
                        let est = else_states
                            .get(k)
                            .map(|(st, _)| *st)
                            .unwrap_or(crate::sema::VarState::Init);
                        if *tst == crate::sema::VarState::Moved
                            && est == crate::sema::VarState::Moved
                        {
                            self.var_states.insert(k, (crate::sema::VarState::Moved, 0));
                        } else if *tst == crate::sema::VarState::Moved
                            || *tst == crate::sema::VarState::ConditionallyMoved
                            || est == crate::sema::VarState::Moved
                            || est == crate::sema::VarState::ConditionallyMoved
                        {
                            self.var_states
                                .insert(k, (crate::sema::VarState::ConditionallyMoved, 0));
                        }
                    }
                } else {
                    self.compile_expr_to(
                        cond_expr,
                        ArmDest::Branch {
                            on_true: ArmBranchTarget::Fallthrough,
                            on_false: ArmBranchTarget::Jump(end_lbl),
                        },
                        Some(SemType::Bool),
                    );

                    let before_states = self.var_states.clone();
                    for &s in self.arena.stmt_slice(then_stmts) {
                        self.compile_stmt(s);
                    }
                    let then_states = self.var_states.clone();

                    self.asm.bind_label(end_lbl);

                    self.var_states = before_states;
                    for (_, k, (tst, _)) in &then_states.entries {
                        if *tst == crate::sema::VarState::Moved
                            || *tst == crate::sema::VarState::ConditionallyMoved
                        {
                            self.var_states
                                .insert(k, (crate::sema::VarState::ConditionallyMoved, 0));
                        }
                    }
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
                        let loc = self.alloc_var();
                        self.var_map.insert(vname, loc);
                        match loc {
                            ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X0),
                            ArmVarLoc::Stack(off) => {
                                self.asm.mov_mem_reg(AReg::X29, -off, AReg::X0)
                            }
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
                    let is_bool =
                        if let PatternKind::Ident(ispan) = self.arena.patterns[pat.0 as usize] {
                            let iname =
                                &self.src[ispan.0 as usize..ispan.0 as usize + ispan.1 as usize];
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
                        let expr_ty = self.infer_expr_sem_type(expr);
                        let val_reg = self.compile_expr(expr);
                        let mut expected_disc = 0u32;
                        let mut bind_var = None;
                        let mut bind_ty = None;

                        match self.arena.patterns[pat.0 as usize] {
                            PatternKind::Path(first, second) => {
                                let ename = &self.src
                                    [first.0 as usize..first.0 as usize + first.1 as usize];
                                let vname = &self.src
                                    [second.0 as usize..second.0 as usize + second.1 as usize];
                                if let Some(&eid) = self.sema.enum_map.get(ename) {
                                    if let Some(d) =
                                        self.sema.enums[eid as usize].variant_discriminant(vname)
                                    {
                                        expected_disc = d;
                                    }
                                } else {
                                    for e in &self.sema.enums {
                                        if let Some(d) = e.variant_discriminant(vname) {
                                            expected_disc = d;
                                            break;
                                        }
                                    }
                                }
                            }
                            PatternKind::TupleOrCall(vname_span, sub_pats) => {
                                let raw = &self.src[vname_span.0 as usize
                                    ..vname_span.0 as usize + vname_span.1 as usize];
                                let vname = if let Some(dot_idx) = raw.rfind('.') {
                                    &raw[dot_idx + 1..]
                                } else {
                                    raw
                                };
                                if let Some(SemType::Enum(eid)) = expr_ty {
                                    if (eid as usize) < self.sema.enums.len() {
                                        let edef = &self.sema.enums[eid as usize];
                                        if let Some(&vidx) = edef.variant_map.get(vname) {
                                            expected_disc =
                                                edef.variants[vidx as usize].discriminant;
                                            bind_ty = edef.variants[vidx as usize]
                                                .payload_types
                                                .first()
                                                .copied();
                                        }
                                    }
                                }
                                if bind_ty.is_none() {
                                    for e in &self.sema.enums {
                                        if let Some(&vidx) = e.variant_map.get(vname) {
                                            expected_disc = e.variants[vidx as usize].discriminant;
                                            bind_ty = e.variants[vidx as usize]
                                                .payload_types
                                                .first()
                                                .copied();
                                            break;
                                        }
                                    }
                                }
                                let subs = self.arena.pattern_slice(sub_pats);
                                if !subs.is_empty() {
                                    if let PatternKind::Ident(ispan) =
                                        self.arena.patterns[subs[0].0 as usize]
                                    {
                                        bind_var = Some(
                                            &self.src[ispan.0 as usize
                                                ..ispan.0 as usize + ispan.1 as usize],
                                        );
                                    }
                                }
                            }
                            PatternKind::Ident(span) => {
                                let vname =
                                    &self.src[span.0 as usize..span.0 as usize + span.1 as usize];
                                for e in &self.sema.enums {
                                    if let Some(d) = e.variant_discriminant(vname) {
                                        expected_disc = d;
                                        break;
                                    }
                                }
                            }
                            _ => {}
                        }

                        if expr_ty.map_or(false, |t| self.sema.is_tagged_enum(t)) {
                            self.asm.mov_reg_mem(AReg::X10, val_reg, 0);
                        } else {
                            self.asm.mov_reg_reg(AReg::X10, val_reg);
                        }
                        self.asm.cmp_reg_imm32(AReg::X10, expected_disc as i32);
                        let jne_off = self.asm.code.len();
                        self.asm.jcc_rel32(ArmCond::Ne, 0);

                        if let Some(bv) = bind_var {
                            self.asm.mov_reg_mem(AReg::X0, val_reg, 8);
                            if bind_ty.map_or(false, |t| self.sema.is_tagged_enum(t)) {
                                let e_slot = self.reg_alloc.alloc_stack_bytes(16);
                                self.asm.lea_reg_mem(AReg::X1, AReg::X29, -e_slot);
                                self.asm.mov_mem_reg(AReg::X1, 0, AReg::X0);
                                self.asm.mov_reg_imm64(AReg::X11, 0);
                                self.asm.mov_mem_reg(AReg::X1, 8, AReg::X11);
                                self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                            }
                            let loc = self.alloc_var();
                            self.var_map.insert(bv, loc);
                            if let Some(ty) = bind_ty {
                                self.var_types.insert(bv, ty);
                            }
                            match loc {
                                ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X0),
                                ArmVarLoc::Stack(off) => {
                                    self.asm.mov_mem_reg(AReg::X29, -off, AReg::X0)
                                }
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
                let match_expr_ty = self.infer_expr_sem_type(expr);
                let val_reg = self.compile_expr(expr);
                let temp_off = self.reg_alloc.alloc_stack_bytes(16);
                self.asm.mov_mem_reg(AReg::X29, -temp_off, val_reg);

                let arm_slice = self.arena.match_arm_slice(arms);
                let mut end_patches = Vec::new();

                for arm in arm_slice {
                    let reg_cp = self.reg_alloc.checkpoint();
                    let mut arm_skips: Vec<ArmJump> = Vec::new();

                    match self.arena.patterns[arm.pat.0 as usize] {
                        PatternKind::Wildcard => {}
                        PatternKind::LitInt(v) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                            self.asm.mov_reg_imm64(AReg::X11, v as u64);
                            self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                            let skip = self.asm.code.len();
                            self.asm.jcc_rel32(ArmCond::Ne, 0);
                            arm_skips.push(ArmJump::Cond(skip, ArmCond::Ne));
                        }
                        PatternKind::LitBool(b) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                            self.asm.cmp_reg_imm32(AReg::X10, if b { 1 } else { 0 });
                            let skip = self.asm.code.len();
                            self.asm.jcc_rel32(ArmCond::Ne, 0);
                            arm_skips.push(ArmJump::Cond(skip, ArmCond::Ne));
                        }
                        PatternKind::Range(start, end) => {
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                            self.asm.mov_reg_imm64(AReg::X11, start as u64);
                            self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                            let skip1 = self.asm.code.len();
                            self.asm.jcc_rel32(ArmCond::Lt, 0);
                            arm_skips.push(ArmJump::Cond(skip1, ArmCond::Lt));

                            self.asm.mov_reg_imm64(AReg::X11, end as u64);
                            self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                            let skip2 = self.asm.code.len();
                            self.asm.jcc_rel32(ArmCond::Gt, 0);
                            arm_skips.push(ArmJump::Cond(skip2, ArmCond::Gt));
                        }
                        PatternKind::Path(first, second) => {
                            let ename =
                                &self.src[first.0 as usize..first.0 as usize + first.1 as usize];
                            let vname =
                                &self.src[second.0 as usize..second.0 as usize + second.1 as usize];
                            let mut disc = 0u32;
                            if let Some(&eid) = self.sema.enum_map.get(ename) {
                                if let Some(d) =
                                    self.sema.enums[eid as usize].variant_discriminant(vname)
                                {
                                    disc = d;
                                }
                            } else {
                                for e in &self.sema.enums {
                                    if let Some(d) = e.variant_discriminant(vname) {
                                        disc = d;
                                        break;
                                    }
                                }
                            }
                            if match_expr_ty.map_or(false, |t| self.sema.is_tagged_enum(t)) {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                                self.asm.mov_reg_mem(AReg::X11, AReg::X10, 0);
                            } else {
                                self.asm.mov_reg_mem(AReg::X11, AReg::X29, -temp_off);
                            }
                            self.asm.cmp_reg_imm32(AReg::X11, disc as i32);
                            let jne_off = self.asm.code.len();
                            self.asm.jcc_rel32(ArmCond::Ne, 0);
                            arm_skips.push(ArmJump::Cond(jne_off, ArmCond::Ne));
                        }
                        PatternKind::TupleOrCall(vname_span, sub_pats) => {
                            let raw = &self.src[vname_span.0 as usize
                                ..vname_span.0 as usize + vname_span.1 as usize];
                            let vname = if let Some(dot_idx) = raw.rfind('.') {
                                &raw[dot_idx + 1..]
                            } else {
                                raw
                            };
                            let mut disc = 0u32;
                            let mut payload_tys: Option<&Vec<SemType>> = None;
                            if let Some(SemType::Enum(eid)) = match_expr_ty {
                                if (eid as usize) < self.sema.enums.len() {
                                    let edef = &self.sema.enums[eid as usize];
                                    if let Some(&vidx) = edef.variant_map.get(vname) {
                                        disc = edef.variants[vidx as usize].discriminant;
                                        payload_tys =
                                            Some(&edef.variants[vidx as usize].payload_types);
                                    }
                                }
                            }
                            if payload_tys.is_none() {
                                for e in &self.sema.enums {
                                    if let Some(&vidx) = e.variant_map.get(vname) {
                                        disc = e.variants[vidx as usize].discriminant;
                                        payload_tys =
                                            Some(&e.variants[vidx as usize].payload_types);
                                        break;
                                    }
                                }
                            }
                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                            self.asm.mov_reg_mem(AReg::X11, AReg::X10, 0);
                            self.asm.cmp_reg_imm32(AReg::X11, disc as i32);
                            let jne_off = self.asm.code.len();
                            self.asm.jcc_rel32(ArmCond::Ne, 0);
                            arm_skips.push(ArmJump::Cond(jne_off, ArmCond::Ne));

                            let subs = self.arena.pattern_slice(sub_pats);
                            for (i, &sub) in subs.iter().enumerate() {
                                if let PatternKind::Ident(ispan) =
                                    self.arena.patterns[sub.0 as usize]
                                {
                                    let iname = &self.src
                                        [ispan.0 as usize..ispan.0 as usize + ispan.1 as usize];
                                    if iname != "_" {
                                        self.asm.mov_reg_mem(AReg::X0, AReg::X10, 8 + i as i32 * 8);
                                        let pty_opt =
                                            payload_tys.and_then(|pts| pts.get(i).copied());
                                        if pty_opt.map_or(false, |t| self.sema.is_tagged_enum(t)) {
                                            let e_slot = self.reg_alloc.alloc_stack_bytes(16);
                                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -e_slot);
                                            self.asm.mov_mem_reg(AReg::X1, 0, AReg::X0);
                                            self.asm.mov_reg_imm64(AReg::X11, 0);
                                            self.asm.mov_mem_reg(AReg::X1, 8, AReg::X11);
                                            self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                                        }
                                        let loc = self.alloc_var();
                                        self.var_map.insert(iname, loc);
                                        if let Some(pty) = pty_opt {
                                            self.var_types.insert(iname, pty);
                                        }
                                        match loc {
                                            ArmVarLoc::Register(r) => {
                                                self.asm.mov_reg_reg(r, AReg::X0)
                                            }
                                            ArmVarLoc::Stack(off) => {
                                                self.asm.mov_mem_reg(AReg::X29, -off, AReg::X0)
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        PatternKind::Ident(span) => {
                            let vname =
                                &self.src[span.0 as usize..span.0 as usize + span.1 as usize];
                            if vname == "_" {
                                // Wildcard
                            } else {
                                let mut disc = None;
                                for e in &self.sema.enums {
                                    if let Some(d) = e.variant_discriminant(vname) {
                                        disc = Some(d);
                                        break;
                                    }
                                }
                                if let Some(d) = disc {
                                    if match_expr_ty.map_or(false, |t| self.sema.is_tagged_enum(t)) {
                                        self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                                        self.asm.mov_reg_mem(AReg::X11, AReg::X10, 0);
                                    } else {
                                        self.asm.mov_reg_mem(AReg::X11, AReg::X29, -temp_off);
                                    }
                                    self.asm.cmp_reg_imm32(AReg::X11, d as i32);
                                    let jne_off = self.asm.code.len();
                                    self.asm.jcc_rel32(ArmCond::Ne, 0);
                                    arm_skips.push(ArmJump::Cond(jne_off, ArmCond::Ne));
                                } else {
                                    self.asm.mov_reg_mem(AReg::X0, AReg::X29, -temp_off);
                                    let loc = self.alloc_var();
                                    self.var_map.insert(vname, loc);
                                    if let Some(ty) = match_expr_ty {
                                        self.var_types.insert(vname, ty);
                                    }
                                    match loc {
                                        ArmVarLoc::Register(r) => self.asm.mov_reg_reg(r, AReg::X0),
                                        ArmVarLoc::Stack(off) => {
                                            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X0)
                                        }
                                    }
                                }
                            }
                        }
                        PatternKind::Or(sub_pats) => {
                            let mut body_jumps = Vec::new();
                            let subs = self.arena.pattern_slice(sub_pats);
                            for &sub in subs {
                                match self.arena.patterns[sub.0 as usize] {
                                    PatternKind::LitInt(v) => {
                                        self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                                        self.asm.mov_reg_imm64(AReg::X11, v as u64);
                                        self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                                        let j = self.asm.code.len();
                                        self.asm.jcc_rel32(ArmCond::Eq, 0);
                                        body_jumps.push(ArmJump::Cond(j, ArmCond::Eq));
                                    }
                                    PatternKind::LitBool(b) => {
                                        self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                                        self.asm.cmp_reg_imm32(AReg::X10, if b { 1 } else { 0 });
                                        let j = self.asm.code.len();
                                        self.asm.jcc_rel32(ArmCond::Eq, 0);
                                        body_jumps.push(ArmJump::Cond(j, ArmCond::Eq));
                                    }
                                    PatternKind::Range(start, end) => {
                                        self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                                        self.asm.mov_reg_imm64(AReg::X11, start as u64);
                                        self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                                        let skip_sub = self.asm.code.len();
                                        self.asm.jcc_rel32(ArmCond::Lt, 0);

                                        self.asm.mov_reg_imm64(AReg::X11, end as u64);
                                        self.asm.cmp_reg_reg(AReg::X10, AReg::X11);
                                        let j = self.asm.code.len();
                                        self.asm.jcc_rel32(ArmCond::Le, 0);
                                        body_jumps.push(ArmJump::Cond(j, ArmCond::Le));

                                        let next_sub = self.asm.code.len();
                                        self.asm.patch_b_cond(skip_sub, next_sub, ArmCond::Lt);
                                    }
                                    PatternKind::Wildcard => {
                                        let j = self.asm.code.len();
                                        self.asm.jmp_rel32(0);
                                        body_jumps.push(ArmJump::Uncond(j));
                                    }
                                    PatternKind::Path(first, second) => {
                                        let ename = &self.src
                                            [first.0 as usize..first.0 as usize + first.1 as usize];
                                        let vname = &self.src[second.0 as usize
                                            ..second.0 as usize + second.1 as usize];
                                        let mut disc = 0u32;
                                        if let Some(&eid) = self.sema.enum_map.get(ename) {
                                            if let Some(d) = self.sema.enums[eid as usize]
                                                .variant_discriminant(vname)
                                            {
                                                disc = d;
                                            }
                                        } else {
                                            for e in &self.sema.enums {
                                                if let Some(d) = e.variant_discriminant(vname) {
                                                    disc = d;
                                                    break;
                                                }
                                            }
                                        }
                                        if match_expr_ty.map_or(false, |t| self.sema.is_tagged_enum(t)) {
                                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -temp_off);
                                            self.asm.mov_reg_mem(AReg::X11, AReg::X10, 0);
                                        } else {
                                            self.asm.mov_reg_mem(AReg::X11, AReg::X29, -temp_off);
                                        }
                                        self.asm.cmp_reg_imm32(AReg::X11, disc as i32);
                                        let j = self.asm.code.len();
                                        self.asm.jcc_rel32(ArmCond::Eq, 0);
                                        body_jumps.push(ArmJump::Cond(j, ArmCond::Eq));
                                    }
                                    PatternKind::Ident(span) => {
                                        let vname = &self.src
                                            [span.0 as usize..span.0 as usize + span.1 as usize];
                                        if vname == "_" {
                                            let j = self.asm.code.len();
                                            self.asm.jmp_rel32(0);
                                            body_jumps.push(ArmJump::Uncond(j));
                                        } else {
                                            for e in &self.sema.enums {
                                                if let Some(d) = e.variant_discriminant(vname) {
                                                    if match_expr_ty.map_or(false, |t| self.sema.is_tagged_enum(t)) {
                                                        self.asm.mov_reg_mem(
                                                            AReg::X10,
                                                            AReg::X29,
                                                            -temp_off,
                                                        );
                                                        self.asm.mov_reg_mem(AReg::X11, AReg::X10, 0);
                                                    } else {
                                                        self.asm.mov_reg_mem(
                                                            AReg::X11,
                                                            AReg::X29,
                                                            -temp_off,
                                                        );
                                                    }
                                                    self.asm.cmp_reg_imm32(AReg::X11, d as i32);
                                                    let j = self.asm.code.len();
                                                    self.asm.jcc_rel32(ArmCond::Eq, 0);
                                                    body_jumps.push(ArmJump::Cond(j, ArmCond::Eq));
                                                    break;
                                                }
                                            }
                                        }
                                    }
                                    _ => {}
                                }
                            }
                            let none_matched = self.asm.code.len();
                            self.asm.jmp_rel32(0);
                            arm_skips.push(ArmJump::Uncond(none_matched));

                            let body_start = self.asm.code.len();
                            for j in body_jumps {
                                match j {
                                    ArmJump::Cond(off, cond) => {
                                        self.asm.patch_b_cond(off, body_start, cond)
                                    }
                                    ArmJump::Uncond(off) => self.asm.patch_b(off, body_start),
                                }
                            }
                        }
                        _ => {}
                    }

                    if let Some(guard) = arm.guard {
                        let (g_skip, g_cond) = self.compile_cond_branch_if_false(guard);
                        arm_skips.push(ArmJump::Cond(g_skip, g_cond));
                    }

                    let arm_terminated = self.block_terminates(arm.body);
                    for &s in self.arena.stmt_slice(arm.body) {
                        self.compile_stmt(s);
                    }

                    if !arm_terminated {
                        let end_jmp = self.asm.code.len();
                        self.asm.jmp_rel32(0);
                        end_patches.push(end_jmp);
                    }

                    let next_arm = self.asm.code.len();
                    for skip in arm_skips {
                        match skip {
                            ArmJump::Cond(off, cond) => self.asm.patch_b_cond(off, next_arm, cond),
                            ArmJump::Uncond(off) => self.asm.patch_b(off, next_arm),
                        }
                    }
                    self.reg_alloc.restore(reg_cp);
                }

                let has_wildcard = arm_slice.iter().any(|a| {
                    matches!(self.arena.patterns[a.pat.0 as usize], PatternKind::Wildcard)
                });
                if !has_wildcard {
                    self.asm.brk(0);
                }

                let end_target = self.asm.code.len();
                for p in end_patches {
                    self.asm.patch_b(p, end_target);
                }
                AReg::X0
            }
            ExprKind::FieldAccess(base, field_span) => {
                let fname =
                    &self.src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                if let ExprKind::Ident(s, l) = self.arena.exprs[base.0 as usize] {
                    let bname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(unroll) = self.find_active_unroll(bname).cloned() {
                        let fname_copy = unroll.field_name.clone();
                        let foff = unroll.field_offset;
                        let fsz = unroll.field_size;
                        let fty = unroll.field_ty;
                        let bloc = unroll.base_loc;
                        match fname {
                            "name" => {
                                let str_ptr = self.intern_string_literal(&fname_copy);
                                self.asm.mov_reg_imm64(AReg::X0, str_ptr as u64);
                                return AReg::X0;
                            }
                            "offset" => {
                                self.asm.mov_reg_imm64(AReg::X0, foff as u64);
                                return AReg::X0;
                            }
                            "size" => {
                                self.asm.mov_reg_imm64(AReg::X0, fsz as u64);
                                return AReg::X0;
                            }
                            "type_id" => {
                                let tid = self.sema.type_id_of(fty);
                                self.asm.mov_reg_imm64(AReg::X0, tid as u64);
                                return AReg::X0;
                            }
                            "value" => {
                                if let Some(loc) = bloc {
                                    match loc {
                                        ArmVarLoc::Register(r) => {
                                            self.asm.mov_reg_reg(AReg::X10, r)
                                        }
                                        ArmVarLoc::Stack(off) => {
                                            self.asm.mov_reg_mem(AReg::X10, AReg::X29, -off)
                                        }
                                    }
                                    if fsz == 1 {
                                        self.asm.mov_reg_mem8(AReg::X0, AReg::X10, foff as i32);
                                    } else if fsz == 2 {
                                        self.asm.mov_reg_mem16(AReg::X0, AReg::X10, foff as i32);
                                    } else if fsz <= 4 {
                                        self.asm.mov_reg_mem32(AReg::X0, AReg::X10, foff as i32);
                                    } else {
                                        self.asm.mov_reg_mem(AReg::X0, AReg::X10, foff as i32);
                                    }
                                    return AReg::X0;
                                }
                            }
                            _ => {}
                        }
                    }
                }
                if let ExprKind::Ident(s, l) = self.arena.exprs[base.0 as usize] {
                    let bname = &self.src[s as usize..s as usize + l as usize];
                    if let Some(&fid) = self.sema.flag_map.get(bname) {
                        let fdef = &self.sema.flags[fid as usize];
                        if let Some(&val) = fdef.variant_map.get(fname) {
                            self.asm.mov_reg_imm64(AReg::X0, val);
                            return AReg::X0;
                        }
                    }
                    if let Some(&eid) = self.sema.enum_map.get(bname) {
                        let edef = &self.sema.enums[eid as usize];
                        if let Some(disc) = edef.variant_discriminant(fname) {
                            if edef.is_unit() || expected_ty.map_or(false, |t| t.is_integer()) {
                                self.asm.mov_reg_imm64(AReg::X0, disc as u64);
                                return AReg::X0;
                            }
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
                if let Some(SemType::Table(tid)) = self.infer_expr_sem_type(base) {
                    let b_reg = self.compile_expr(base);
                    if fname == "count" || fname == "rows" || fname == "len" {
                        self.asm.mov_reg_mem32(AReg::X0, b_reg, 0);
                        return AReg::X0;
                    } else if fname == "capacity" {
                        self.asm.mov_reg_mem32(AReg::X0, b_reg, 4);
                        return AReg::X0;
                    }
                    if let Some(tdef) = self.sema.tables.get(tid as usize) {
                        if let Some(col) = tdef.columns.iter().find(|c| c.name == fname) {
                            let col_bit = col.bit_idx;
                            self.asm.mov_reg_mem(AReg::X10, b_reg, 32);
                            self.asm
                                .mov_reg_mem(AReg::X10, AReg::X10, (col_bit as i32) * 8);
                            self.asm.mov_reg_mem32(AReg::X11, b_reg, 4);
                            let off = self.reg_alloc.alloc_stack_bytes(16);
                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -off);
                            self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                            self.asm.mov_mem_reg(AReg::X1, 8, AReg::X11);
                            self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                            return AReg::X0;
                        } else {
                            let off = self.reg_alloc.alloc_stack_bytes(16);
                            self.asm.mov_reg_imm64(AReg::X10, 0);
                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -off);
                            self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                            self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                            self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                            return AReg::X0;
                        }
                    }
                }
                if let Some(SemType::Slice(_)) = self.infer_expr_sem_type(base) {
                    let b_reg = self.compile_expr(base);
                    if fname == "ptr" {
                        self.asm.mov_reg_mem(AReg::X0, b_reg, 0);
                        return AReg::X0;
                    } else if fname == "len" {
                        self.asm.mov_reg_mem(AReg::X0, b_reg, 8);
                        return AReg::X0;
                    }
                }
                let (offset, size) =
                    if let Some(SemType::Struct(sid)) = self.infer_expr_sem_type(base) {
                        self.sema.find_field_by_id(sid, fname)
                    } else {
                        let sname = self.resolve_expr_struct_name(base);
                        self.sema.find_field(sname, fname)
                    };
                let b_reg = self.compile_expr(base);
                if size == 16 {
                    self.asm.lea_reg_mem(AReg::X0, b_reg, offset as i32);
                } else if size == 1 {
                    self.asm.mov_reg_mem8(AReg::X0, b_reg, offset as i32);
                } else if size == 2 {
                    self.asm.mov_reg_mem16(AReg::X0, b_reg, offset as i32);
                } else if size <= 4 {
                    self.asm.mov_reg_mem32(AReg::X0, b_reg, offset as i32);
                } else {
                    self.asm.mov_reg_mem(AReg::X0, b_reg, offset as i32);
                }
                AReg::X0
            }
            ExprKind::IndexAccess(base, idx) => {
                if let ExprKind::Binary(BinaryOp::Range, start_expr, end_expr) =
                    self.arena.exprs[idx.0 as usize]
                {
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
                    let elem_size = self.infer_slice_elem_size(base);
                    self.asm.mov_reg_imm64(AReg::X9, elem_size as u64);
                    self.asm.imul_reg_reg(AReg::X5, AReg::X9); // start * elem_size
                    self.asm.add_reg_reg(AReg::X4, AReg::X5); // buffer + start * elem_size

                    let off = self.reg_alloc.alloc_stack_bytes(16);
                    self.asm.lea_reg_mem(AReg::X1, AReg::X29, -off);
                    self.asm.mov_mem_reg(AReg::X1, 0, AReg::X4);
                    self.asm.mov_mem_reg(AReg::X1, 8, AReg::X3);
                    self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                    AReg::X0
                } else {
                    let struct_elem_sid = if let Some(SemType::Slice(elem_id)) =
                        self.infer_expr_sem_type(base)
                    {
                        if let Some(SemType::Struct(sid)) = self.sema.types.get(elem_id as usize) {
                            Some(*sid)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    if let Some(sid) = struct_elem_sid {
                        if let Some((tid, col_prefix)) = self.match_table_struct_column_base(base) {
                            let sdef = &self.sema.structs[sid as usize];
                            let struct_size = (sdef.total_size.max(8) + 15) & !15;
                            let is_simd = sdef.is_simd;
                            let tbl_reg = self.compile_table_struct_column_table_ptr(base);
                            self.asm.push_reg(tbl_reg);
                            let i_reg = self.compile_expr(idx);
                            if i_reg != AReg::X3 {
                                self.asm.mov_reg_reg(AReg::X3, i_reg);
                            }
                            self.asm.pop_reg(AReg::X1); // tbl_reg
                            // Bounds check against TableHeader.count at [X1 + 0]
                            self.asm.mov_reg_mem32(AReg::X4, AReg::X1, 0);
                            self.asm.cmp_reg_reg(AReg::X3, AReg::X4);
                            self.asm.b_cond(ArmCond::Lo, 2);
                            self.asm.brk(1);
                            let out_off = self.reg_alloc.alloc_stack_bytes(struct_size as u32);
                            self.asm.lea_reg_mem(AReg::X10, AReg::X29, -out_off);
                            self.asm.mov_reg_mem(AReg::X5, AReg::X1, 32); // TableHeader.columns
                            let leaves =
                                self.sema
                                    .collect_struct_column_leaves(tid, sid, &col_prefix, 0);
                            for (bit_idx, sub_off, elem_size) in leaves {
                                self.asm
                                    .mov_reg_mem(AReg::X2, AReg::X5, (bit_idx as i32) * 8);
                                self.asm.mov_reg_imm64(AReg::X9, elem_size as u64);
                                self.asm.imul_reg_reg(AReg::X9, AReg::X3);
                                self.asm.add_reg_reg(AReg::X2, AReg::X9);
                                if elem_size == 1 {
                                    self.asm.mov_reg_mem8(AReg::X9, AReg::X2, 0);
                                    self.asm.mov_mem_reg8(AReg::X10, sub_off as i32, AReg::X9);
                                } else if elem_size == 2 {
                                    self.asm.mov_reg_mem16(AReg::X9, AReg::X2, 0);
                                    self.asm.mov_mem_reg16(AReg::X10, sub_off as i32, AReg::X9);
                                } else if elem_size <= 4 {
                                    self.asm.mov_reg_mem32(AReg::X9, AReg::X2, 0);
                                    self.asm.mov_mem_reg32(AReg::X10, sub_off as i32, AReg::X9);
                                } else {
                                    self.asm.mov_reg_mem(AReg::X9, AReg::X2, 0);
                                    self.asm.mov_mem_reg(AReg::X10, sub_off as i32, AReg::X9);
                                }
                            }
                            if is_simd {
                                self.asm.neon_load_128_offset(0, AReg::X29, -out_off);
                            }
                            self.asm.lea_reg_mem(AReg::X0, AReg::X29, -out_off);
                            return AReg::X0;
                        }
                    }
                    let b_reg = self.compile_expr(base);
                    self.asm.push_reg(b_reg);
                    let i_reg = self.compile_expr(idx);
                    if i_reg != AReg::X3 {
                        self.asm.mov_reg_reg(AReg::X3, i_reg);
                    }
                    self.asm.pop_reg(AReg::X1); // b_reg
                    self.asm.mov_reg_mem(AReg::X2, AReg::X1, 0); // buffer ptr
                    self.asm.mov_reg_mem(AReg::X4, AReg::X1, 8); // len
                    self.asm.cmp_reg_reg(AReg::X3, AReg::X4);
                    self.asm.b_cond(ArmCond::Lo, 2);
                    self.asm.brk(1);
                    let elem_size = self.infer_slice_elem_size(base);
                    self.asm.mov_reg_imm64(AReg::X9, elem_size as u64);
                    self.asm.imul_reg_reg(AReg::X9, AReg::X3);
                    self.asm.add_reg_reg(AReg::X2, AReg::X9);
                    let is_struct_elem =
                        if let Some(SemType::Slice(elem_id)) = self.infer_expr_sem_type(base) {
                            matches!(
                                self.sema.types.get(elem_id as usize),
                                Some(SemType::Struct(_))
                            )
                        } else {
                            false
                        };
                    if is_struct_elem {
                        self.asm.mov_reg_reg(AReg::X0, AReg::X2);
                        return AReg::X0;
                    }
                    if elem_size == 1 {
                        self.asm.mov_reg_mem8(AReg::X0, AReg::X2, 0);
                    } else if elem_size == 2 {
                        self.asm.mov_reg_mem16(AReg::X0, AReg::X2, 0);
                    } else if elem_size <= 4 {
                        self.asm.mov_reg_mem32(AReg::X0, AReg::X2, 0);
                    } else {
                        self.asm.mov_reg_mem(AReg::X0, AReg::X2, 0);
                    }
                    AReg::X0
                }
            }
            ExprKind::MethodCall(base, method_span, args) => {
                let mname = &self.src
                    [method_span.0 as usize..method_span.0 as usize + method_span.1 as usize];
                let bname = match self.arena.exprs[base.0 as usize] {
                    ExprKind::Ident(s, l) => Some(&self.src[s as usize..s as usize + l as usize]),
                    ExprKind::Path(spans) => {
                        let slice = self.arena.span_slice(spans);
                        if slice.len() == 1 {
                            Some(
                                &self.src[slice[0].0 as usize
                                    ..slice[0].0 as usize + slice[0].1 as usize],
                            )
                        } else {
                            None
                        }
                    }
                    _ => None,
                };

                if let Some(bname) = bname {
                    if let Some(&eid) = self.sema.enum_map.get(bname) {
                        let edef = &self.sema.enums[eid as usize];
                        if let Some(disc) = edef.variant_discriminant(mname) {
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
                            let is_enum_payload = !actual_args.is_empty()
                                && self
                                    .infer_expr_sem_type(actual_args[0])
                                    .map_or(false, |t| self.sema.is_tagged_enum(t));
                            if is_enum_payload {
                                self.asm.mov_reg_mem(AReg::X10, payload_reg, 0);
                                self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                            } else {
                                self.asm.mov_mem_reg(AReg::X1, 8, payload_reg);
                            }
                            self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                            return AReg::X0;
                        } else if let Some(&fid) =
                            self.sema.fn_map.get(&format!("{}.{}", bname, mname))
                        {
                            let actual_args = self.arena.expr_slice(args);
                            return self.compile_direct_fn_call(fid, actual_args);
                        } else {
                            let off = self.reg_alloc.alloc_stack_bytes(16);
                            self.asm.mov_reg_imm64(AReg::X10, 0);
                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -off);
                            self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                            self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                            self.asm.mov_reg_reg(AReg::X0, AReg::X1);
                            return AReg::X0;
                        }
                    }
                    if !self.var_map.contains_key(bname) && !self.sema.const_map.contains_key(bname)
                    {
                        if let Some(&fid) = self.sema.fn_map.get(&format!("{}.{}", bname, mname)) {
                            let actual_args = self.arena.expr_slice(args);
                            return self.compile_direct_fn_call(fid, actual_args);
                        }
                    }
                }

                if mname == "alloc_bytes" {
                    let actual_args = self.arena.expr_slice(args);
                    let count_expr = if !actual_args.is_empty() {
                        actual_args[0]
                    } else {
                        base
                    };
                    let count_reg = self.compile_expr(count_expr);
                    if count_reg != AReg::X0 {
                        self.asm.mov_reg_reg(AReg::X0, count_reg);
                    }
                    let host_addr = self.get_host_symbol("neolang_alloc_bytes").unwrap();
                    self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                    self.asm.call_reg(AReg::X11);

                    let copy_size = 16u32;
                    let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                    self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                    self.asm.mov_reg_mem(AReg::X10, AReg::X0, 0);
                    self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                    self.asm.mov_reg_mem(AReg::X10, AReg::X0, 8);
                    self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                    self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                    return AReg::X0;
                }

                if mname == "alloc_slice" {
                    let actual_args = self.arena.expr_slice(args);
                    let (elem_size, align) = if actual_args.len() >= 2 {
                        let type_expr = actual_args[0];
                        if let ExprKind::Ident(ts, tl) = self.arena.exprs[type_expr.0 as usize] {
                            let tname = &self.src[ts as usize..ts as usize + tl as usize];
                            if let Some(elem_ty) = self.sema.resolve_type_name(tname) {
                                (
                                    elem_ty.size_bytes(self.sema),
                                    match elem_ty {
                                        SemType::I8 | SemType::U8 | SemType::Bool => 1,
                                        SemType::I16 | SemType::U16 => 2,
                                        SemType::I32 | SemType::U32 | SemType::F32 => 4,
                                        _ => 8,
                                    },
                                )
                            } else {
                                (4, 4)
                            }
                        } else {
                            (4, 4)
                        }
                    } else {
                        (4, 4)
                    };

                    let count_expr = if actual_args.len() >= 2 {
                        actual_args[1]
                    } else if !actual_args.is_empty() {
                        actual_args[0]
                    } else {
                        base
                    };
                    let count_reg = self.compile_expr(count_expr);
                    if count_reg != AReg::X0 {
                        self.asm.mov_reg_reg(AReg::X0, count_reg);
                    }
                    self.asm.mov_reg_imm64(AReg::X1, elem_size as u64);
                    self.asm.mov_reg_imm64(AReg::X2, align as u64);

                    let host_addr = self.get_host_symbol("neolang_alloc_slice").unwrap();
                    self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                    self.asm.call_reg(AReg::X11);

                    let copy_size = 16u32;
                    let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                    self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                    self.asm.mov_reg_mem(AReg::X10, AReg::X0, 0);
                    self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                    self.asm.mov_reg_mem(AReg::X10, AReg::X0, 8);
                    self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                    self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                    return AReg::X0;
                }

                if let Some(SemType::Table(tid)) = self.infer_expr_sem_type(base) {
                    if mname == "push" {
                        let actual_args = self.arena.expr_slice(args);
                        let tdef = &self.sema.tables[tid as usize];
                        let b_reg = self.compile_expr(base);
                        let scratch_off = self.reg_alloc.alloc_stack_bytes(32);
                        self.asm.mov_mem_reg(AReg::X29, -scratch_off, b_reg);

                        if b_reg != AReg::X0 {
                            self.asm.mov_reg_reg(AReg::X0, b_reg);
                        }
                        let host_addr = self
                            .get_host_symbol("neolang_table_push")
                            .expect("neolang_table_push found");
                        self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                        self.asm.call_reg(AReg::X11);

                        // Save returned idx
                        self.asm
                            .mov_mem_reg(AReg::X29, -(scratch_off + 8), AReg::X0);

                        // Compile row argument
                        let row_reg = self.compile_expr_with_type(
                            actual_args[0],
                            Some(SemType::Struct(tdef.row_struct_id)),
                        );
                        self.asm
                            .mov_mem_reg(AReg::X29, -(scratch_off + 16), row_reg);

                        // Copy each column into table SoA columns
                        for (c, col) in tdef.columns.iter().enumerate() {
                            let elem_size = col.ty.size_bytes(&self.sema);
                            let row_off = tdef.row_offsets[c] as i32;

                            self.asm.mov_reg_mem(AReg::X1, AReg::X29, -scratch_off);
                            self.asm.mov_reg_mem(AReg::X2, AReg::X1, 32);
                            self.asm.mov_reg_mem(AReg::X2, AReg::X2, (c as i32) * 8);

                            self.asm
                                .mov_reg_mem32(AReg::X3, AReg::X29, -(scratch_off + 8));
                            self.asm.mov_reg_imm64(AReg::X9, elem_size as u64);
                            self.asm.imul_reg_reg(AReg::X3, AReg::X9);
                            self.asm.add_reg_reg(AReg::X2, AReg::X3);

                            self.asm
                                .mov_reg_mem(AReg::X4, AReg::X29, -(scratch_off + 16));

                            if elem_size == 1 {
                                self.asm.mov_reg_mem8(AReg::X5, AReg::X4, row_off);
                                self.asm.mov_mem_reg8(AReg::X2, 0, AReg::X5);
                            } else if elem_size == 2 {
                                self.asm.mov_reg_mem16(AReg::X5, AReg::X4, row_off);
                                self.asm.mov_mem_reg16(AReg::X2, 0, AReg::X5);
                            } else if elem_size == 4 {
                                self.asm.mov_reg_mem32(AReg::X5, AReg::X4, row_off);
                                self.asm.mov_mem_reg32(AReg::X2, 0, AReg::X5);
                            } else if elem_size == 8 {
                                self.asm.mov_reg_mem(AReg::X5, AReg::X4, row_off);
                                self.asm.mov_mem_reg(AReg::X2, 0, AReg::X5);
                            } else if elem_size == 16 {
                                self.asm.mov_reg_mem(AReg::X5, AReg::X4, row_off);
                                self.asm.mov_mem_reg(AReg::X2, 0, AReg::X5);
                                self.asm.mov_reg_mem(AReg::X5, AReg::X4, row_off + 8);
                                self.asm.mov_mem_reg(AReg::X2, 8, AReg::X5);
                            }
                        }

                        self.asm
                            .mov_reg_mem32(AReg::X0, AReg::X29, -(scratch_off + 8));
                        return AReg::X0;
                    }
                    if mname == "len" || mname == "count" || mname == "rows" {
                        let b_reg = self.compile_expr(base);
                        self.asm.mov_reg_mem32(AReg::X0, b_reg, 0);
                        return AReg::X0;
                    }
                    if mname == "capacity" {
                        let b_reg = self.compile_expr(base);
                        self.asm.mov_reg_mem32(AReg::X0, b_reg, 4);
                        return AReg::X0;
                    }
                    if mname == "spawn" {
                        let b_reg = self.compile_expr(base);
                        if b_reg != AReg::X0 {
                            self.asm.mov_reg_reg(AReg::X0, b_reg);
                        }
                        let host_addr = self.get_host_symbol("neolang_table_spawn").unwrap();
                        self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                        self.asm.call_reg(AReg::X11);
                        return AReg::X0;
                    }
                    if mname == "destroy" {
                        let actual_args = self.arena.expr_slice(args);
                        let b_reg = self.compile_expr(base);
                        self.asm.push_reg(b_reg);
                        let h_reg = if !actual_args.is_empty() {
                            self.compile_expr(actual_args[0])
                        } else {
                            AReg::X1
                        };
                        if h_reg != AReg::X1 {
                            self.asm.mov_reg_reg(AReg::X1, h_reg);
                        }
                        self.asm.pop_reg(AReg::X0);
                        let host_addr = self.get_host_symbol("neolang_table_destroy").unwrap();
                        self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                        self.asm.call_reg(AReg::X11);
                        return AReg::X0;
                    }
                    if mname == "append_all" || mname == "splice" {
                        let actual_args = self.arena.expr_slice(args);
                        let b_reg = self.compile_expr(base);
                        self.asm.push_reg(b_reg);
                        let other_reg = if !actual_args.is_empty() {
                            self.compile_expr(actual_args[0])
                        } else {
                            AReg::X1
                        };
                        if other_reg != AReg::X1 {
                            self.asm.mov_reg_reg(AReg::X1, other_reg);
                        }
                        self.asm.pop_reg(AReg::X0);
                        let host_addr = self.get_host_symbol("neolang_table_append_all").unwrap();
                        self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                        self.asm.call_reg(AReg::X11);
                        return AReg::X0;
                    }
                }

                if crate::sema::is_len_intrinsic(mname) {
                    return self.compile_len_intrinsic(base);
                }

                if mname == "sum" || mname == "min" || mname == "max" || mname == "any" {
                    let tbl_and_col = match self.arena.exprs[base.0 as usize] {
                        ExprKind::Path(spans) => {
                            let slice = self.arena.span_slice(spans);
                            if slice.len() == 2 {
                                let tname = &self.src[slice[0].0 as usize
                                    ..slice[0].0 as usize + slice[0].1 as usize];
                                let cname = &self.src[slice[1].0 as usize
                                    ..slice[1].0 as usize + slice[1].1 as usize];
                                Some((tname, cname))
                            } else {
                                None
                            }
                        }
                        ExprKind::FieldAccess(tbl_expr, col_span) => {
                            let cname = &self.src
                                [col_span.0 as usize..col_span.0 as usize + col_span.1 as usize];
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
                        self.asm.mov_reg_mem(AReg::X2, tbl_reg, 32); // columns
                        self.asm
                            .mov_reg_mem(AReg::X2, AReg::X2, (col_bit as i32) * 8); // column buffer ptr
                        self.asm.mov_reg_imm64(AReg::X3, 0); // loop index i

                        match mname {
                            "sum" => {
                                self.asm.mov_reg_imm64(AReg::X10, !3u64);
                                self.asm.and_reg_reg(AReg::X10, AReg::X1); // X10 = X1 & ~3
                                self.asm.mov_reg_imm64(AReg::X0, 0);

                                self.asm.cmp_reg_reg(AReg::X3, AReg::X10);
                                let skip_vec_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                // NEON 4-lane vector loop
                                self.asm.neon_zero(0); // v0 = 0
                                let vec_loop_s = self.asm.code.len();
                                self.asm.neon_load_128_offset(1, AReg::X2, 0); // ldr q1, [x2]
                                self.asm.neon_add_i32(0, 0, 1); // add v0.4s, v0.4s, v1.4s
                                self.asm.mov_reg_imm64(AReg::X9, 16);
                                self.asm.add_reg_reg(AReg::X2, AReg::X9);
                                self.asm.mov_reg_imm64(AReg::X9, 4);
                                self.asm.add_reg_reg(AReg::X3, AReg::X9);
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X10);
                                let back_diff = (vec_loop_s as i64) - (self.asm.code.len() as i64);
                                self.asm.jcc_rel32(ArmCond::Lt, back_diff as i32);

                                // Across-lane sum
                                self.asm.neon_addv_i32(0, 0);
                                self.asm.neon_umov_w(AReg::X0, 0, 0);
                                self.asm.sxtw(AReg::X0, AReg::X0);

                                let vec_done_pos = self.asm.code.len();
                                self.asm.patch_b_cond(skip_vec_j, vec_done_pos, ArmCond::Ge);

                                // Scalar remainder loop
                                let loop_s = self.asm.code.len();
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X1);
                                let exit_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                self.asm.mov_reg_mem32(AReg::X4, AReg::X2, 0);
                                self.asm.sxtw(AReg::X4, AReg::X4);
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
                                self.asm.mov_reg_imm64(AReg::X10, !3u64);
                                self.asm.and_reg_reg(AReg::X10, AReg::X1); // X10 = X1 & ~3
                                self.asm.mov_reg_imm64(AReg::X0, 0x7FFFFFFF);

                                self.asm.cmp_reg_reg(AReg::X3, AReg::X10);
                                let skip_vec_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                // NEON 4-lane vector loop initialized to 0x7FFFFFFF
                                self.asm.mov_reg_imm64(AReg::X4, 0x7FFFFFFF);
                                self.asm.neon_dup_scalar(0, AReg::X4);

                                let vec_loop_s = self.asm.code.len();
                                self.asm.neon_load_128_offset(1, AReg::X2, 0); // ldr q1, [x2]
                                self.asm.neon_smin_i32(0, 0, 1); // smin v0.4s, v0.4s, v1.4s
                                self.asm.mov_reg_imm64(AReg::X9, 16);
                                self.asm.add_reg_reg(AReg::X2, AReg::X9);
                                self.asm.mov_reg_imm64(AReg::X9, 4);
                                self.asm.add_reg_reg(AReg::X3, AReg::X9);
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X10);
                                let back_diff = (vec_loop_s as i64) - (self.asm.code.len() as i64);
                                self.asm.jcc_rel32(ArmCond::Lt, back_diff as i32);

                                // Across-lane min
                                self.asm.neon_sminv_i32(0, 0);
                                self.asm.neon_umov_w(AReg::X0, 0, 0);
                                self.asm.sxtw(AReg::X0, AReg::X0);

                                let vec_done_pos = self.asm.code.len();
                                self.asm.patch_b_cond(skip_vec_j, vec_done_pos, ArmCond::Ge);

                                // Scalar remainder loop
                                let loop_s = self.asm.code.len();
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X1);
                                let exit_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                self.asm.mov_reg_mem32(AReg::X4, AReg::X2, 0);
                                self.asm.sxtw(AReg::X4, AReg::X4);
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
                                self.asm.mov_reg_imm64(AReg::X10, !3u64);
                                self.asm.and_reg_reg(AReg::X10, AReg::X1); // X10 = X1 & ~3
                                self.asm.mov_reg_imm64(AReg::X0, (-2147483648i64) as u64);

                                self.asm.cmp_reg_reg(AReg::X3, AReg::X10);
                                let skip_vec_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                // NEON 4-lane vector loop initialized to -2147483648
                                self.asm.mov_reg_imm64(AReg::X4, (-2147483648i64) as u64);
                                self.asm.neon_dup_scalar(0, AReg::X4);

                                let vec_loop_s = self.asm.code.len();
                                self.asm.neon_load_128_offset(1, AReg::X2, 0); // ldr q1, [x2]
                                self.asm.neon_smax_i32(0, 0, 1); // smax v0.4s, v0.4s, v1.4s
                                self.asm.mov_reg_imm64(AReg::X9, 16);
                                self.asm.add_reg_reg(AReg::X2, AReg::X9);
                                self.asm.mov_reg_imm64(AReg::X9, 4);
                                self.asm.add_reg_reg(AReg::X3, AReg::X9);
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X10);
                                let back_diff = (vec_loop_s as i64) - (self.asm.code.len() as i64);
                                self.asm.jcc_rel32(ArmCond::Lt, back_diff as i32);

                                // Across-lane max
                                self.asm.neon_smaxv_i32(0, 0);
                                self.asm.neon_umov_w(AReg::X0, 0, 0);
                                self.asm.sxtw(AReg::X0, AReg::X0);

                                let vec_done_pos = self.asm.code.len();
                                self.asm.patch_b_cond(skip_vec_j, vec_done_pos, ArmCond::Ge);

                                // Scalar remainder loop
                                let loop_s = self.asm.code.len();
                                self.asm.cmp_reg_reg(AReg::X3, AReg::X1);
                                let exit_j = self.asm.code.len();
                                self.asm.jcc_rel32(ArmCond::Ge, 0);

                                self.asm.mov_reg_mem32(AReg::X4, AReg::X2, 0);
                                self.asm.sxtw(AReg::X4, AReg::X4);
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

                let actual_args = self.arena.expr_slice(args);
                if let Some(intrinsic) = crate::sema::match_math_intrinsic(mname) {
                    let mut all_args = [base; 4];
                    let total_len = 1 + actual_args.len();
                    if total_len <= 4 {
                        for (i, &arg) in actual_args.iter().enumerate() {
                            all_args[1 + i] = arg;
                        }
                        return self.compile_math_intrinsic(
                            intrinsic,
                            &all_args[..total_len],
                            expected_ty,
                        );
                    }
                }

                if let Some(intrinsic) = crate::sema::match_reflect_intrinsic(mname) {
                    let mut all_args = [base; 4];
                    let total_len = 1 + actual_args.len();
                    if total_len <= 4 {
                        for (i, &arg) in actual_args.iter().enumerate() {
                            all_args[1 + i] = arg;
                        }
                        return self.compile_reflect_intrinsic(intrinsic, &all_args[..total_len]);
                    }
                }

                if (mname == "print" || mname == "write") && !self.sema.fn_map.contains_key(mname) {
                    let mut all_args = Vec::with_capacity(1 + actual_args.len());
                    all_args.push(base);
                    all_args.extend_from_slice(actual_args);
                    return self.compile_print_or_write(&all_args, mname == "print");
                }

                if mname == "debug" && !self.sema.fn_map.contains_key(mname) {
                    return self.compile_debug(base, method_span.0);
                }
                let total_args = 1 + actual_args.len();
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
                let num_stack_args = total_args.saturating_sub(param_regs.len());
                let stack_bytes = ((num_stack_args * 8 + 15) & !15) as u32;

                let mut arg_slots: Vec<i32> = Vec::with_capacity(total_args);

                let ufcs_fid = self
                    .infer_expr_sem_type(base)
                    .and_then(|ty| self.sema.type_name_of(ty))
                    .and_then(|tn| self.sema.fn_map.get(&format!("{}.{}", tn, mname)).copied())
                    .or_else(|| self.sema.fn_map.get(mname).copied());

                // Arg 0: receiver (base)
                let b_reg = self.compile_expr(base);
                let slot0 = self.reg_alloc.alloc_stack_bytes(8);
                self.asm.mov_mem_reg(AReg::X29, -slot0, b_reg);
                arg_slots.push(slot0);

                // Args 1..N: actual_args
                let param_types: Vec<Option<SemType>> = if let Some(fid) = ufcs_fid {
                    self.sema.functions[fid as usize]
                        .params
                        .iter()
                        .skip(1)
                        .map(|p| Some(p.1))
                        .collect()
                } else {
                    Vec::new()
                };

                for (i, &arg) in actual_args.iter().enumerate() {
                    let pty = param_types.get(i).copied().flatten();
                    let r = self.compile_expr_with_type(arg, pty);
                    let slot = self.reg_alloc.alloc_stack_bytes(8);
                    self.asm.mov_mem_reg(AReg::X29, -slot, r);
                    arg_slots.push(slot);
                }

                if stack_bytes > 0 {
                    self.asm.sub_sp_imm(stack_bytes);
                    for i in param_regs.len()..total_args {
                        let arg_off = ((i - param_regs.len()) * 8) as i32;
                        self.asm.mov_reg_mem(AReg::X10, AReg::X29, -arg_slots[i]);
                        self.asm.mov_mem_reg(AReg::Sp, arg_off, AReg::X10);
                    }
                }

                for i in 0..total_args.min(param_regs.len()) {
                    self.asm
                        .mov_reg_mem(param_regs[i], AReg::X29, -arg_slots[i]);
                }

                if let Some(fid) = ufcs_fid {
                    let fdef = &self.sema.functions[fid as usize];
                    if let Some(param0) = fdef.params.first() {
                        if param0.2 == crate::sema::PassMode::Own {
                            if let ExprKind::Ident(bspan, blen) = self.arena.exprs[base.0 as usize]
                            {
                                let bname =
                                    &self.src[bspan as usize..bspan as usize + blen as usize];
                                self.var_states
                                    .insert(bname, (crate::sema::VarState::Moved, 0));
                                if let Some(&flag_off) = self.drop_flags.get(bname) {
                                    self.asm.mov_reg_imm64(AReg::X16, 0);
                                    self.asm.mov_mem_reg(AReg::X29, -flag_off, AReg::X16);
                                }
                            }
                        }
                    }
                    if let Some(buf_off) = self.current_sret_buffer.take() {
                        self.asm.lea_reg_mem(AReg::X8, AReg::X29, -buf_off);
                    }
                    self.asm.call_rel32(fid);
                    if stack_bytes > 0 {
                        self.asm.add_sp_imm(stack_bytes);
                    }
                    let ret_ty = self.sema.functions[fid as usize].ret_type;
                    if self.sema.is_two_word_type(ret_ty) {
                        if let SemType::Enum(eid) = ret_ty {
                            if (eid as usize) < self.sema.enums.len() {
                                let edef = &self.sema.enums[eid as usize];
                                for v in &edef.variants {
                                    if let Some(SemType::Struct(sid)) = v.payload_types.first() {
                                        let sdef = &self.sema.structs[*sid as usize];
                                        let copy_size =
                                            ((sdef.total_size.max(8) + 15) as u32) & !15;
                                        let next_lbl = self.asm.new_label();
                                        self.asm.cmp_reg_imm32(AReg::X0, v.discriminant as i32);
                                        self.asm.emit_b_cond_to(
                                            ArmCond::Ne,
                                            ArmBranchTarget::Jump(next_lbl),
                                        );

                                        let payload_off =
                                            self.reg_alloc.alloc_stack_bytes(copy_size);
                                        self.asm.lea_reg_mem(AReg::X3, AReg::X29, -payload_off);
                                        let chunks = (copy_size / 8) as i32;
                                        for c in 0..chunks {
                                            self.asm.mov_reg_mem(AReg::X10, AReg::X1, c * 8);
                                            self.asm.mov_mem_reg(AReg::X3, c * 8, AReg::X10);
                                        }
                                        self.asm.mov_reg_reg(AReg::X1, AReg::X3);
                                        self.asm.bind_label(next_lbl);
                                    }
                                }
                            }
                        }
                        let struct_off = self.reg_alloc.alloc_stack_bytes(16);
                        self.asm.lea_reg_mem(AReg::X2, AReg::X29, -struct_off);
                        self.asm.mov_mem_reg(AReg::X2, 0, AReg::X0);
                        self.asm.mov_mem_reg(AReg::X2, 8, AReg::X1);
                        self.asm.mov_reg_reg(AReg::X0, AReg::X2);
                    } else {
                        let (copy_size, is_composite) = match ret_ty {
                            SemType::Struct(sid) => {
                                let sdef = &self.sema.structs[sid as usize];
                                ((sdef.total_size.max(8) + 15) as u32, true)
                            }
                            _ => (0, false),
                        };
                        if is_composite {
                            let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                            let chunks = (copy_size / 8) as i32;
                            for c in 0..chunks {
                                self.asm.mov_reg_mem(AReg::X10, AReg::X0, c * 8);
                                self.asm.mov_mem_reg(AReg::X1, c * 8, AReg::X10);
                            }
                            self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                        }
                    }
                } else if let Some(host_addr) = self.get_host_symbol(mname) {
                    self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                    self.asm.call_reg(AReg::X11);
                    if stack_bytes > 0 {
                        self.asm.add_sp_imm(stack_bytes);
                    }

                    if mname == "alloc_bytes"
                        || mname == "neolang_alloc_bytes"
                        || mname == "neolang_alloc"
                        || mname == "neolang_window_framebuffer"
                    {
                        let copy_size = 16u32;
                        let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                        self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                        self.asm.mov_reg_mem(AReg::X10, AReg::X0, 0);
                        self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                        self.asm.mov_reg_mem(AReg::X10, AReg::X0, 8);
                        self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                        self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                    }
                }
                AReg::X0
            }
            ExprKind::Call(callee, args) => {
                if let ExprKind::Ident(s, l) = self.arena.exprs[callee.0 as usize] {
                    let fname = &self.src[s as usize..s as usize + l as usize];

                    if crate::sema::is_len_intrinsic(fname) {
                        let actual_args = self.arena.expr_slice(args);
                        if !actual_args.is_empty() {
                            return self.compile_len_intrinsic(actual_args[0]);
                        }
                    }

                    if let Some(intrinsic) = crate::sema::match_math_intrinsic(fname) {
                        let actual_args = self.arena.expr_slice(args);
                        return self.compile_math_intrinsic(intrinsic, actual_args, expected_ty);
                    }

                    if let Some(intrinsic) = crate::sema::match_reflect_intrinsic(fname) {
                        let actual_args = self.arena.expr_slice(args);
                        return self.compile_reflect_intrinsic(intrinsic, actual_args);
                    }

                    if (fname == "print" || fname == "write")
                        && !self.sema.fn_map.contains_key(fname)
                    {
                        let actual_args = self.arena.expr_slice(args);
                        return self.compile_print_or_write(actual_args, fname == "print");
                    }

                    if fname == "debug" && !self.sema.fn_map.contains_key(fname) {
                        let actual_args = self.arena.expr_slice(args);
                        let callee_span = self.validator.expr_span(self.arena, callee);
                        return self.compile_debug(actual_args[0], callee_span.0);
                    }

                    if let Some(&tid) = self.sema.table_map.get(fname) {
                        let tdef = &self.sema.tables[tid as usize];
                        let actual_args = self.arena.expr_slice(args);
                        if !actual_args.is_empty() {
                            let r = self.compile_expr(actual_args[0]);
                            if r != AReg::X0 {
                                self.asm.mov_reg_reg(AReg::X0, r);
                            }
                        } else {
                            let cap = tdef.cap.unwrap_or(64);
                            self.asm.mov_reg_imm64(AReg::X0, cap);
                        }

                        let col_sizes: Vec<u64> = tdef
                            .columns
                            .iter()
                            .map(|c| c.ty.size_bytes(&self.sema) as u64)
                            .collect();
                        let num_cols = col_sizes.len() as u64;
                        let col_bytes = (num_cols as u32) * 8;
                        let stack_off = self.reg_alloc.alloc_stack_bytes(col_bytes.max(16));
                        self.asm.lea_reg_mem(AReg::X2, AReg::X29, -stack_off);
                        for (i, &sz) in col_sizes.iter().enumerate() {
                            self.asm.mov_reg_imm64(AReg::X10, sz);
                            self.asm.mov_mem_reg(AReg::X2, (i as i32) * 8, AReg::X10);
                        }
                        self.asm.mov_reg_imm64(AReg::X1, num_cols);

                        let host_addr = self
                            .get_host_symbol("neolang_table_create")
                            .expect("neolang_table_create found");
                        self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                        self.asm.call_reg(AReg::X11);
                        return AReg::X0;
                    }

                    if let Some(&sid) = self.sema.struct_map.get(fname) {
                        let sdef = &self.sema.structs[sid as usize];
                        let struct_size = (sdef.total_size.max(8) + 15) as u32;
                        let struct_off = self.reg_alloc.alloc_stack_bytes(struct_size);
                        let actual_args = self.arena.expr_slice(args);
                        for (i, &arg) in actual_args.iter().enumerate() {
                            if i < sdef.fields.len() {
                                let f = &sdef.fields[i];
                                let size = f.ty.size_bytes(&self.sema);
                                let val_reg = self.compile_expr_with_type(arg, Some(f.ty));
                                self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                self.emit_store_struct_field(
                                    AReg::X1,
                                    f.offset as i32,
                                    f.ty,
                                    size,
                                    val_reg,
                                );
                            }
                        }
                        if sdef.is_simd {
                            self.asm.neon_load_128_offset(0, AReg::X29, -struct_off);
                        }
                        self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                        return AReg::X0;
                    }

                    let arg_slice = self.arena.expr_list.as_slice();
                    let actual_args =
                        &arg_slice[args.start as usize..args.start as usize + args.len as usize];

                    let param_types: Vec<Option<SemType>> =
                        if let Some(&fid) = self.sema.fn_map.get(fname) {
                            self.sema.functions[fid as usize]
                                .params
                                .iter()
                                .map(|p| Some(p.1))
                                .collect()
                        } else if fname == "print_f64" {
                            vec![Some(SemType::F64)]
                        } else if fname == "print_f32" {
                            vec![Some(SemType::F32)]
                        } else {
                            Vec::new()
                        };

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
                    let total_args = actual_args.len();
                    let num_stack_args = total_args.saturating_sub(param_regs.len());
                    let stack_bytes = ((num_stack_args * 8 + 15) & !15) as u32;

                    if total_args == 1 {
                        let pty = param_types.first().copied().flatten();
                        let r = self.compile_expr_with_type(actual_args[0], pty);
                        if r != AReg::X0 {
                            self.asm.mov_reg_reg(AReg::X0, r);
                        }
                    } else if total_args > 1 {
                        let mut arg_slots: Vec<i32> = Vec::with_capacity(total_args);
                        for (i, &arg) in actual_args.iter().enumerate() {
                            let pty = param_types.get(i).copied().flatten();
                            let r = self.compile_expr_with_type(arg, pty);
                            let slot = self.reg_alloc.alloc_stack_bytes(8);
                            self.asm.mov_mem_reg(AReg::X29, -slot, r);
                            arg_slots.push(slot);
                        }

                        if stack_bytes > 0 {
                            self.asm.sub_sp_imm(stack_bytes);
                            for i in param_regs.len()..total_args {
                                let arg_off = ((i - param_regs.len()) * 8) as i32;
                                self.asm.mov_reg_mem(AReg::X10, AReg::X29, -arg_slots[i]);
                                self.asm.mov_mem_reg(AReg::Sp, arg_off, AReg::X10);
                            }
                        }
                        for i in 0..total_args.min(param_regs.len()) {
                            self.asm
                                .mov_reg_mem(param_regs[i], AReg::X29, -arg_slots[i]);
                        }
                    }

                    if fname == "alloc_slice" || fname == "neolang_alloc_slice" {
                        let (elem_size, align) = if actual_args.len() >= 2 {
                            let type_expr = actual_args[0];
                            if let ExprKind::Ident(ts, tl) = self.arena.exprs[type_expr.0 as usize]
                            {
                                let tname = &self.src[ts as usize..ts as usize + tl as usize];
                                if let Some(elem_ty) = self.sema.resolve_type_name(tname) {
                                    (
                                        elem_ty.size_bytes(self.sema),
                                        match elem_ty {
                                            SemType::I8 | SemType::U8 | SemType::Bool => 1,
                                            SemType::I16 | SemType::U16 => 2,
                                            SemType::I32 | SemType::U32 | SemType::F32 => 4,
                                            _ => 8,
                                        },
                                    )
                                } else {
                                    (4, 4)
                                }
                            } else {
                                (4, 4)
                            }
                        } else {
                            (4, 4)
                        };

                        let count_expr = if actual_args.len() >= 2 {
                            actual_args[1]
                        } else {
                            actual_args[0]
                        };
                        let count_reg = self.compile_expr(count_expr);
                        if count_reg != AReg::X0 {
                            self.asm.mov_reg_reg(AReg::X0, count_reg);
                        }
                        self.asm.mov_reg_imm64(AReg::X1, elem_size as u64);
                        self.asm.mov_reg_imm64(AReg::X2, align as u64);

                        let host_addr = self.get_host_symbol("neolang_alloc_slice").unwrap();
                        self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                        self.asm.call_reg(AReg::X11);

                        let copy_size = 16u32;
                        let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                        self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                        self.asm.mov_reg_mem(AReg::X10, AReg::X0, 0);
                        self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                        self.asm.mov_reg_mem(AReg::X10, AReg::X0, 8);
                        self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                        self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                        return AReg::X0;
                    }

                    if let Some(&fid) = self.sema.fn_map.get(fname) {
                        let fdef = &self.sema.functions[fid as usize];
                        for (i, &arg) in actual_args.iter().enumerate() {
                            if let Some(param) = fdef.params.get(i) {
                                if param.2 == crate::sema::PassMode::Own {
                                    if let ExprKind::Ident(aspan, alen) =
                                        self.arena.exprs[arg.0 as usize]
                                    {
                                        let aname = &self.src
                                            [aspan as usize..aspan as usize + alen as usize];
                                        if let Some(&(st, bc)) = self.var_states.get(aname) {
                                            if st == crate::sema::VarState::Moved {
                                                self.errors
                                                    .push(format!("Use of moved value: {}", aname));
                                            } else if st
                                                == crate::sema::VarState::ConditionallyMoved
                                            {
                                                self.errors.push(format!(
                                                    "Use of conditionally moved value: {}",
                                                    aname
                                                ));
                                            } else if bc > 0 {
                                                self.errors.push(format!(
                                                    "Cannot move out of borrowed variable '{}'",
                                                    aname
                                                ));
                                            } else {
                                                self.var_states.insert(
                                                    aname,
                                                    (crate::sema::VarState::Moved, 0),
                                                );
                                                if let Some(&flag_off) = self.drop_flags.get(aname)
                                                {
                                                    self.asm.mov_reg_imm64(AReg::X16, 0);
                                                    self.asm.mov_mem_reg(
                                                        AReg::X29,
                                                        -flag_off,
                                                        AReg::X16,
                                                    );
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        if let Some(buf_off) = self.current_sret_buffer.take() {
                            self.asm.lea_reg_mem(AReg::X8, AReg::X29, -buf_off);
                        }
                        self.asm.call_rel32(fid);
                        if stack_bytes > 0 {
                            self.asm.add_sp_imm(stack_bytes);
                        }
                        let ret_ty = self.sema.functions[fid as usize].ret_type;
                        if self.sema.is_two_word_type(ret_ty) {
                            if let SemType::Enum(eid) = ret_ty {
                                if (eid as usize) < self.sema.enums.len() {
                                    let edef = &self.sema.enums[eid as usize];
                                    for v in &edef.variants {
                                        if let Some(SemType::Struct(sid)) = v.payload_types.first()
                                        {
                                            let sdef = &self.sema.structs[*sid as usize];
                                            let copy_size =
                                                ((sdef.total_size.max(8) + 15) as u32) & !15;
                                            let next_lbl = self.asm.new_label();
                                            self.asm.cmp_reg_imm32(AReg::X0, v.discriminant as i32);
                                            self.asm.emit_b_cond_to(
                                                ArmCond::Ne,
                                                ArmBranchTarget::Jump(next_lbl),
                                            );

                                            let payload_off =
                                                self.reg_alloc.alloc_stack_bytes(copy_size);
                                            self.asm.lea_reg_mem(AReg::X3, AReg::X29, -payload_off);
                                            let chunks = (copy_size / 8) as i32;
                                            for c in 0..chunks {
                                                self.asm.mov_reg_mem(AReg::X10, AReg::X1, c * 8);
                                                self.asm.mov_mem_reg(AReg::X3, c * 8, AReg::X10);
                                            }
                                            self.asm.mov_reg_reg(AReg::X1, AReg::X3);
                                            self.asm.bind_label(next_lbl);
                                        }
                                    }
                                }
                            }
                            let struct_off = self.reg_alloc.alloc_stack_bytes(16);
                            self.asm.lea_reg_mem(AReg::X2, AReg::X29, -struct_off);
                            self.asm.mov_mem_reg(AReg::X2, 0, AReg::X0);
                            self.asm.mov_mem_reg(AReg::X2, 8, AReg::X1);
                            self.asm.mov_reg_reg(AReg::X0, AReg::X2);
                        } else {
                            let (copy_size, is_composite) = match ret_ty {
                                SemType::Struct(sid) => {
                                    let sdef = &self.sema.structs[sid as usize];
                                    ((sdef.total_size.max(8) + 15) as u32, true)
                                }
                                _ => (0, false),
                            };
                            if is_composite {
                                let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                                self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                let chunks = (copy_size / 8) as i32;
                                for c in 0..chunks {
                                    self.asm.mov_reg_mem(AReg::X10, AReg::X0, c * 8);
                                    self.asm.mov_mem_reg(AReg::X1, c * 8, AReg::X10);
                                }
                                self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                            }
                        }
                    } else if let Some(&sys_id) = self.sema.sys_map.get(fname) {
                        self.asm.call_rel32_sys(sys_id);
                        if stack_bytes > 0 {
                            self.asm.add_sp_imm(stack_bytes);
                        }
                        return AReg::X0;
                    } else if (fname == "print" || fname == "neolang_print_newline")
                        && total_args == 0
                    {
                        let call_offset = self.asm.code.len();
                        self.asm.emit_u32(0x94000000);
                        self.rt_print_newline_calls.push(call_offset);
                        if stack_bytes > 0 {
                            self.asm.add_sp_imm(stack_bytes);
                        }
                        return AReg::X0;
                    } else if (fname == "print" || fname == "print_i64")
                        && total_args == 1
                        && self.infer_expr_sem_type(actual_args[0]) != Some(SemType::Str)
                    {
                        let call_offset = self.asm.code.len();
                        self.asm.emit_u32(0x94000000);
                        self.rt_print_i64_calls.push(call_offset);
                        if stack_bytes > 0 {
                            self.asm.add_sp_imm(stack_bytes);
                        }
                        return AReg::X0;
                    } else if let Some(host_addr) = self.get_host_symbol(fname) {
                        if fname == "print" && total_args == 0 {
                            if let Some(nl_addr) = self.get_host_symbol("neolang_print_newline") {
                                self.asm.mov_reg_imm64(AReg::X11, nl_addr as u64);
                                self.asm.call_reg(AReg::X11);
                                return AReg::X0;
                            }
                        }
                        if fname == "print" && total_args == 1 {
                            let arg_ty = self.infer_expr_sem_type(actual_args[0]);
                            if arg_ty == Some(SemType::Str) {
                                if let Some(str_addr) =
                                    self.get_host_symbol("neolang_print_str_auto")
                                {
                                    self.asm.mov_reg_imm64(AReg::X11, str_addr as u64);
                                    self.asm.call_reg(AReg::X11);
                                    return AReg::X0;
                                }
                            }
                        }
                        if fname == "print_f64" {
                            self.asm.fmov_d_x(0, AReg::X0);
                        } else if fname == "print_f32" {
                            self.asm.fmov_s_w(0, AReg::X0);
                        }
                        self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                        self.asm.call_reg(AReg::X11);
                        if stack_bytes > 0 {
                            self.asm.add_sp_imm(stack_bytes);
                        }

                        if fname == "alloc_bytes"
                            || fname == "neolang_alloc_bytes"
                            || fname == "neolang_alloc"
                            || fname == "neolang_window_framebuffer"
                        {
                            let copy_size = 16u32;
                            let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                            self.asm.mov_reg_mem(AReg::X10, AReg::X0, 0);
                            self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                            self.asm.mov_reg_mem(AReg::X10, AReg::X0, 8);
                            self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                            self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                        }
                    }
                } else if let ExprKind::GenericInst(inst_base, inst_types) =
                    self.arena.exprs[callee.0 as usize]
                {
                    if let ExprKind::Ident(s, l) = self.arena.exprs[inst_base.0 as usize] {
                        let fname = &self.src[s as usize..s as usize + l as usize];
                        if let Some(intrinsic) = crate::sema::match_reflect_intrinsic(fname) {
                            let g_slice = self.arena.type_slice(inst_types);
                            let target_ty = if !g_slice.is_empty() {
                                self.sema.resolve_ast_type(self.arena, self.src, g_slice[0])
                            } else {
                                SemType::Void
                            };
                            let actual_args = self.arena.expr_slice(args);
                            return self.compile_reflect_intrinsic_for_type(
                                intrinsic,
                                target_ty,
                                actual_args,
                            );
                        }
                        if fname == "alloc_slice" || fname == "neolang_alloc_slice" {
                            let g_slice = self.arena.type_slice(inst_types);
                            let (elem_size, align) = if !g_slice.is_empty() {
                                let elem_ty =
                                    self.sema.resolve_ast_type(self.arena, self.src, g_slice[0]);
                                (
                                    elem_ty.size_bytes(self.sema),
                                    match elem_ty {
                                        SemType::I8 | SemType::U8 | SemType::Bool => 1,
                                        SemType::I16 | SemType::U16 => 2,
                                        SemType::I32 | SemType::U32 | SemType::F32 => 4,
                                        _ => 8,
                                    },
                                )
                            } else {
                                (4, 4)
                            };

                            let actual_args = self.arena.expr_slice(args);
                            if !actual_args.is_empty() {
                                let count_reg = self.compile_expr(actual_args[0]);
                                if count_reg != AReg::X0 {
                                    self.asm.mov_reg_reg(AReg::X0, count_reg);
                                }
                            } else {
                                self.asm.mov_reg_imm64(AReg::X0, 0);
                            }
                            self.asm.mov_reg_imm64(AReg::X1, elem_size as u64);
                            self.asm.mov_reg_imm64(AReg::X2, align as u64);

                            let host_addr = self.get_host_symbol("neolang_alloc_slice").unwrap();
                            self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                            self.asm.call_reg(AReg::X11);

                            let copy_size = 16u32;
                            let struct_off = self.reg_alloc.alloc_stack_bytes(copy_size);
                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                            self.asm.mov_reg_mem(AReg::X10, AReg::X0, 0);
                            self.asm.mov_mem_reg(AReg::X1, 0, AReg::X10);
                            self.asm.mov_reg_mem(AReg::X10, AReg::X0, 8);
                            self.asm.mov_mem_reg(AReg::X1, 8, AReg::X10);
                            self.asm.lea_reg_mem(AReg::X0, AReg::X29, -struct_off);
                            return AReg::X0;
                        }
                    }
                }
                AReg::X0
            }
            ExprKind::NamedCall(callee, named_args) => {
                if let ExprKind::FieldAccess(base, field_span) = self.arena.exprs[callee.0 as usize]
                {
                    let fname = &self.src
                        [field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                    let bname_opt = match self.arena.exprs[base.0 as usize] {
                        ExprKind::Ident(bs, bl) => {
                            Some(&self.src[bs as usize..bs as usize + bl as usize])
                        }
                        ExprKind::Path(spans) => {
                            let sl = self.arena.span_slice(spans);
                            if sl.len() == 1 {
                                Some(
                                    &self.src
                                        [sl[0].0 as usize..sl[0].0 as usize + sl[0].1 as usize],
                                )
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(bname) = bname_opt {
                        let combined = format!("{}.{}", bname, fname);
                        if let Some(&sid) = self.sema.struct_map.get(&combined) {
                            let sdef = &self.sema.structs[sid as usize];
                            let struct_size = (sdef.total_size.max(8) + 15) as u32;
                            let struct_off = self.reg_alloc.alloc_stack_bytes(struct_size);
                            self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                            self.asm.mov_reg_imm64(AReg::X10, 0);
                            let chunks = (struct_size / 8) as i32;
                            for c in 0..chunks {
                                self.asm.mov_mem_reg(AReg::X1, c * 8, AReg::X10);
                            }
                            if let Some(&tid) = self.sema.table_map.get(bname) {
                                let tdef = &self.sema.tables[tid as usize];
                                for (col_idx, col) in tdef.columns.iter().enumerate() {
                                    if let Some(def_expr) = col.default_val {
                                        let val_reg =
                                            self.compile_expr_with_type(def_expr, Some(col.ty));
                                        let offset = tdef.row_offsets[col_idx] as i32;
                                        let size = col.ty.size_bytes(&self.sema);
                                        self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                        if size == 1 {
                                            self.asm.mov_mem_reg8(AReg::X1, offset, val_reg);
                                        } else if size == 2 {
                                            self.asm.mov_mem_reg16(AReg::X1, offset, val_reg);
                                        } else if size <= 4 {
                                            self.asm.mov_mem_reg32(AReg::X1, offset, val_reg);
                                        } else if size == 8 {
                                            self.asm.mov_mem_reg(AReg::X1, offset, val_reg);
                                        }
                                    }
                                }
                            }
                            let args = self.arena.named_arg_slice(named_args);
                            let mut pos_idx = 0usize;
                            for a in args {
                                if a.name.1 == 0 {
                                    if let Some(f) = sdef.fields.get(pos_idx) {
                                        let size = f.ty.size_bytes(&self.sema);
                                        let val_reg =
                                            self.compile_expr_with_type(a.value, Some(f.ty));
                                        self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                        if size == 16 {
                                            self.asm.mov_reg_mem(AReg::X10, val_reg, 0);
                                            self.asm.mov_mem_reg(
                                                AReg::X1,
                                                f.offset as i32,
                                                AReg::X10,
                                            );
                                            self.asm.mov_reg_mem(AReg::X10, val_reg, 8);
                                            self.asm.mov_mem_reg(
                                                AReg::X1,
                                                (f.offset + 8) as i32,
                                                AReg::X10,
                                            );
                                        } else if size == 1 {
                                            self.asm.mov_mem_reg8(
                                                AReg::X1,
                                                f.offset as i32,
                                                val_reg,
                                            );
                                        } else if size == 2 {
                                            self.asm.mov_mem_reg16(
                                                AReg::X1,
                                                f.offset as i32,
                                                val_reg,
                                            );
                                        } else if size <= 4 {
                                            self.asm.mov_mem_reg32(
                                                AReg::X1,
                                                f.offset as i32,
                                                val_reg,
                                            );
                                        } else {
                                            self.asm.mov_mem_reg(
                                                AReg::X1,
                                                f.offset as i32,
                                                val_reg,
                                            );
                                        }
                                    }
                                    pos_idx += 1;
                                    continue;
                                }
                                let aname = &self.src
                                    [a.name.0 as usize..a.name.0 as usize + a.name.1 as usize];
                                if aname.starts_with("..") {
                                    continue;
                                }
                                if let Some(f) = sdef.get_field(aname) {
                                    let size = f.size;
                                    let val_reg = self.compile_expr_with_type(a.value, Some(f.ty));
                                    self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                    if size == 16 {
                                        self.asm.mov_reg_mem(AReg::X10, val_reg, 0);
                                        self.asm.mov_mem_reg(AReg::X1, f.offset as i32, AReg::X10);
                                        self.asm.mov_reg_mem(AReg::X10, val_reg, 8);
                                        self.asm.mov_mem_reg(
                                            AReg::X1,
                                            (f.offset + 8) as i32,
                                            AReg::X10,
                                        );
                                    } else if size == 1 {
                                        self.asm.mov_mem_reg8(AReg::X1, f.offset as i32, val_reg);
                                    } else if size == 2 {
                                        self.asm.mov_mem_reg16(AReg::X1, f.offset as i32, val_reg);
                                    } else if size <= 4 {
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
                }
                if let ExprKind::Ident(s, l) = self.arena.exprs[callee.0 as usize] {
                    let fname = &self.src[s as usize..s as usize + l as usize];

                    if let Some(&tid) = self.sema.table_map.get(fname) {
                        let tdef = &self.sema.tables[tid as usize];
                        let args = self.arena.named_arg_slice(named_args);
                        if !args.is_empty() {
                            let r = self.compile_expr(args[0].value);
                            if r != AReg::X0 {
                                self.asm.mov_reg_reg(AReg::X0, r);
                            }
                        } else {
                            let cap = tdef.cap.unwrap_or(64);
                            self.asm.mov_reg_imm64(AReg::X0, cap);
                        }

                        let col_sizes: Vec<u64> = tdef
                            .columns
                            .iter()
                            .map(|c| c.ty.size_bytes(&self.sema) as u64)
                            .collect();
                        let num_cols = col_sizes.len() as u64;
                        let col_bytes = (num_cols as u32) * 8;
                        let stack_off = self.reg_alloc.alloc_stack_bytes(col_bytes.max(16));
                        self.asm.lea_reg_mem(AReg::X2, AReg::X29, -stack_off);
                        for (i, &sz) in col_sizes.iter().enumerate() {
                            self.asm.mov_reg_imm64(AReg::X10, sz);
                            self.asm.mov_mem_reg(AReg::X2, (i as i32) * 8, AReg::X10);
                        }
                        self.asm.mov_reg_imm64(AReg::X1, num_cols);

                        let host_addr = self
                            .get_host_symbol("neolang_table_create")
                            .expect("neolang_table_create found");
                        self.asm.mov_reg_imm64(AReg::X11, host_addr as u64);
                        self.asm.call_reg(AReg::X11);
                        return AReg::X0;
                    }

                    if let Some(&sid) = self.sema.struct_map.get(fname) {
                        let sdef = &self.sema.structs[sid as usize];
                        let struct_size = (sdef.total_size.max(8) + 15) as u32;
                        let struct_off = self.reg_alloc.alloc_stack_bytes(struct_size);
                        self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                        self.asm.mov_reg_imm64(AReg::X10, 0);
                        let chunks = (struct_size / 8) as i32;
                        for c in 0..chunks {
                            self.asm.mov_mem_reg(AReg::X1, c * 8, AReg::X10);
                        }
                        for f in &sdef.fields {
                            if let Some(def_expr) = f.default_val {
                                let val_reg = self.compile_expr_with_type(def_expr, Some(f.ty));
                                let offset = f.offset as i32;
                                let size = f.ty.size_bytes(&self.sema);
                                self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                self.emit_store_struct_field(AReg::X1, offset, f.ty, size, val_reg);
                            }
                        }
                        let args = self.arena.named_arg_slice(named_args);
                        let mut pos_idx = 0usize;
                        for a in args {
                            if a.name.1 == 0 {
                                if let Some(f) = sdef.fields.get(pos_idx) {
                                    let size = f.ty.size_bytes(&self.sema);
                                    let val_reg = self.compile_expr_with_type(a.value, Some(f.ty));
                                    self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                    self.emit_store_struct_field(
                                        AReg::X1,
                                        f.offset as i32,
                                        f.ty,
                                        size,
                                        val_reg,
                                    );
                                }
                                pos_idx += 1;
                                continue;
                            }
                            let aname =
                                &self.src[a.name.0 as usize..a.name.0 as usize + a.name.1 as usize];
                            if aname.starts_with("..") {
                                continue;
                            }
                            if let Some(f) = sdef.get_field(aname) {
                                let size = f.size;
                                let val_reg = self.compile_expr_with_type(a.value, Some(f.ty));
                                self.asm.lea_reg_mem(AReg::X1, AReg::X29, -struct_off);
                                self.emit_store_struct_field(
                                    AReg::X1,
                                    f.offset as i32,
                                    f.ty,
                                    size,
                                    val_reg,
                                );
                            }
                        }
                        if sdef.is_simd {
                            self.asm.neon_load_128_offset(0, AReg::X29, -struct_off);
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
                        let ename = &self.src
                            [slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                        let vname = &self.src
                            [slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                        if let Some(&eid) = self.sema.enum_map.get(ename) {
                            let edef = &self.sema.enums[eid as usize];
                            if let Some(disc) = edef.variant_discriminant(vname) {
                                if edef.is_unit() || expected_ty.map_or(false, |t| t.is_integer()) {
                                    self.asm.mov_reg_imm64(AReg::X0, disc as u64);
                                    return AReg::X0;
                                }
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
            ExprKind::Spawn(call_expr) => self.compile_spawn(call_expr),
            ExprKind::Cast(sub, target_ty) => {
                let to_ty = self.sema.resolve_ast_type(self.arena, self.src, target_ty);
                let from_ty = self.infer_expr_sem_type(sub).unwrap_or(SemType::I32);
                let r = self.compile_expr_with_type(sub, Some(from_ty));
                return self.compile_cast_ops(r, from_ty, to_ty);
            }
            #[allow(unreachable_patterns)]
            _ => {
                self.asm.mov_reg_imm64(AReg::X0, 0);
                AReg::X0
            }
        };
        match self.arena.exprs[expr_id.0 as usize] {
            ExprKind::Ident(..)
            | ExprKind::Path(..)
            | ExprKind::FieldAccess(..)
            | ExprKind::IndexAccess(..)
            | ExprKind::Call(..)
            | ExprKind::MethodCall(..) => {
                if let Some(exp) = expected_ty {
                    if let Some(act) = self.infer_expr_sem_type(expr_id) {
                        if act != exp && act.can_implicitly_widen_to(exp, self.sema) {
                            return self.compile_cast_ops(res_reg, act, exp);
                        }
                    }
                }
            }
            _ => {}
        }
        res_reg
    }

    fn compile_cast_ops(&mut self, reg: AReg, from: SemType, to: SemType) -> AReg {
        if from == to || to == SemType::Error {
            return reg;
        }

        let from = if let SemType::Flags(fid) = from {
            if (fid as usize) < self.sema.flags.len() {
                self.sema.flags[fid as usize].underlying_ty
            } else {
                SemType::I32
            }
        } else if let SemType::Enum(_) = from {
            if to.is_integer() { SemType::U32 } else { from }
        } else {
            from
        };

        if from == to || to == SemType::Error {
            return reg;
        }

        if from == SemType::Bool && to.is_integer() {
            return reg;
        }

        if from.is_integer() && to.is_integer() {
            match to {
                SemType::U8 => {
                    self.asm.and_reg_imm32(reg, 0xFF);
                }
                SemType::I8 => {
                    self.asm.sxtb(reg, reg);
                }
                SemType::U16 => {
                    self.asm.and_reg_imm32(reg, 0xFFFF);
                }
                SemType::I16 => {
                    self.asm.sxth(reg, reg);
                }
                SemType::U32 => {
                    self.asm.uxtw(reg, reg);
                }
                SemType::I32 => match from {
                    SemType::I8 => self.asm.sxtb(reg, reg),
                    SemType::I16 => self.asm.sxth(reg, reg),
                    SemType::U8 => self.asm.and_reg_imm32(reg, 0xFF),
                    SemType::U16 => self.asm.and_reg_imm32(reg, 0xFFFF),
                    SemType::U32 | SemType::I64 | SemType::U64 => self.asm.sxtw(reg, reg),
                    _ => {}
                },
                SemType::I64 => match from {
                    SemType::I8 => self.asm.sxtb(reg, reg),
                    SemType::I16 => self.asm.sxth(reg, reg),
                    SemType::I32 => self.asm.sxtw(reg, reg),
                    SemType::U8 => self.asm.and_reg_imm32(reg, 0xFF),
                    SemType::U16 => self.asm.and_reg_imm32(reg, 0xFFFF),
                    SemType::U32 => self.asm.uxtw(reg, reg),
                    _ => {}
                },
                SemType::U64 => match from {
                    SemType::U8 => self.asm.and_reg_imm32(reg, 0xFF),
                    SemType::U16 => self.asm.and_reg_imm32(reg, 0xFFFF),
                    SemType::U32 => self.asm.uxtw(reg, reg),
                    SemType::I8 => self.asm.sxtb(reg, reg),
                    SemType::I16 => self.asm.sxth(reg, reg),
                    SemType::I32 => self.asm.sxtw(reg, reg),
                    _ => {}
                },
                _ => {}
            }
            return reg;
        }

        if from == SemType::F32 && to == SemType::F64 {
            self.asm.fmov_s_w(0, reg);
            self.asm.fcvt_d_s(0, 0);
            self.asm.fmov_x_d(AReg::X0, 0);
            return AReg::X0;
        }

        if from == SemType::F64 && to == SemType::F32 {
            self.asm.fmov_d_x(0, reg);
            self.asm.fcvt_s_d(0, 0);
            self.asm.fmov_w_s(AReg::X0, 0);
            return AReg::X0;
        }

        if from.is_integer() && to.is_float() {
            match from {
                SemType::I8 => self.asm.sxtb(reg, reg),
                SemType::I16 => self.asm.sxth(reg, reg),
                SemType::U8 => self.asm.and_reg_imm32(reg, 0xFF),
                SemType::U16 => self.asm.and_reg_imm32(reg, 0xFFFF),
                SemType::U32 => self.asm.uxtw(reg, reg),
                _ => {}
            }
            if to == SemType::F32 {
                if from == SemType::U64 {
                    self.asm.ucvtf_s_x(0, reg);
                } else if from == SemType::U32 {
                    self.asm.ucvtf_s_w(0, reg);
                } else if from == SemType::I64 {
                    self.asm.scvtf_s_x(0, reg);
                } else {
                    self.asm.scvtf_s_w(0, reg);
                }
                self.asm.fmov_w_s(AReg::X0, 0);
            } else {
                if from == SemType::U64 {
                    self.asm.ucvtf_d_x(0, reg);
                } else if from == SemType::U32 {
                    self.asm.ucvtf_d_w(0, reg);
                } else if from == SemType::I64 {
                    self.asm.scvtf_d_x(0, reg);
                } else {
                    self.asm.scvtf_d_w(0, reg);
                }
                self.asm.fmov_x_d(AReg::X0, 0);
            }
            return AReg::X0;
        }

        if from.is_float() && to.is_integer() {
            if from == SemType::F32 {
                self.asm.fmov_s_w(0, reg);
                if to == SemType::U64 {
                    self.asm.fcvtzu_x_s(AReg::X0, 0);
                } else if to == SemType::I64 {
                    self.asm.fcvtzs_x_s(AReg::X0, 0);
                } else if to == SemType::U32 {
                    self.asm.fcvtzu_w_s(AReg::X0, 0);
                } else {
                    self.asm.fcvtzs_w_s(AReg::X0, 0);
                }
            } else {
                self.asm.fmov_d_x(0, reg);
                if to == SemType::U64 {
                    self.asm.fcvtzu_x_d(AReg::X0, 0);
                } else if to == SemType::I64 {
                    self.asm.fcvtzs_x_d(AReg::X0, 0);
                } else if to == SemType::U32 {
                    self.asm.fcvtzu_w_d(AReg::X0, 0);
                } else {
                    self.asm.fcvtzs_w_d(AReg::X0, 0);
                }
            }
            match to {
                SemType::U8 => self.asm.and_reg_imm32(AReg::X0, 0xFF),
                SemType::I8 => self.asm.sxtb(AReg::X0, AReg::X0),
                SemType::U16 => self.asm.and_reg_imm32(AReg::X0, 0xFFFF),
                SemType::I16 => self.asm.sxth(AReg::X0, AReg::X0),
                SemType::I32 => self.asm.sxtw(AReg::X0, AReg::X0),
                SemType::U32 => self.asm.uxtw(AReg::X0, AReg::X0),
                _ => {}
            }
            return AReg::X0;
        }

        reg
    }

    fn compile_spawn(&mut self, call_expr: ExprId) -> AReg {
        let host_spawn = self.get_host_symbol("neolang_spawn_task").unwrap_or(0);
        if let ExprKind::Call(callee, args) = self.arena.exprs[call_expr.0 as usize] {
            let arg_slice = self.arena.expr_slice(args);
            let mut arg_count = 0;
            for &a in arg_slice {
                let r = self.compile_expr(a);
                self.asm.push_reg(r);
                arg_count += 1;
            }

            // Args passed to task entry: arg0 in X1, arg1 in X2, arg2 in X3, arg3 in X4
            let param_regs = [AReg::X1, AReg::X2, AReg::X3, AReg::X4];
            for i in (0..arg_count).rev() {
                if i < param_regs.len() {
                    self.asm.pop_reg(param_regs[i]);
                } else {
                    self.asm.pop_reg(AReg::X10);
                }
            }
            for i in arg_count..param_regs.len() {
                self.asm.mov_reg_imm64(param_regs[i], 0);
            }

            let fname = match self.arena.exprs[callee.0 as usize] {
                ExprKind::Ident(s, l) => Some(&self.src[s as usize..s as usize + l as usize]),
                ExprKind::Path(spans) => {
                    let slice = self.arena.span_slice(spans);
                    slice
                        .last()
                        .map(|sp| &self.src[sp.0 as usize..sp.0 as usize + sp.1 as usize])
                }
                _ => None,
            };

            // Task fn pointer in X0
            if let Some(name) = fname {
                if let Some(&fid) = self.sema.fn_map.get(name) {
                    self.asm.adr_reg_rel21(AReg::X0, fid);
                } else if let Some(&sid) = self.sema.sys_map.get(name) {
                    self.asm.adr_reg_rel21_sys(AReg::X0, sid);
                } else {
                    self.asm.mov_reg_imm64(AReg::X0, 0);
                }
            } else {
                self.asm.mov_reg_imm64(AReg::X0, 0);
            }

            // Call neolang_spawn_task(X0, X1, X2, X3, X4) -> result in X0
            self.asm.mov_reg_imm64(AReg::X11, host_spawn as u64);
            self.asm.call_reg(AReg::X11);

            let off = self.reg_alloc.alloc_stack_bytes(16);
            self.asm.mov_mem_reg(AReg::X29, -off, AReg::X0);
            self.scope_tasks.push(off);
        }
        AReg::X0
    }

    fn compile_pipeline(
        &mut self,
        pipe_id: u32,
        params: List<Param>,
        batches: &[crate::sema::PipelineBatch],
    ) {
        let pipe_def = &self.sema.pipelines[pipe_id as usize];
        let func_id = *self
            .sema
            .fn_map
            .get(&pipe_def.name)
            .expect("Pipeline registered in fn_map");
        self.current_func_id = Some(func_id);

        let offset = self.asm.code.len();
        if self.parallel != Some(true) {
            if (func_id as usize) >= self.func_offsets.len() {
                self.func_offsets.resize(func_id as usize + 1, None);
            }
            self.func_offsets[func_id as usize] = Some(offset);
        }

        self.var_map.clear();
        self.var_types.clear();
        self.var_states.clear();
        self.loop_stack.clear();
        self.scope_cleanups.clear();
        self.drop_flags.clear();
        self.scope_tasks.clear();
        self.reg_alloc.reset();
        self.scratch_top = 0;
        self.sret_slot = None;
        self.current_sret_buffer = None;

        let func_span_id = if self.profiling_enabled && self.auto_profile_functions {
            let fname = self
                .sema
                .functions
                .get(func_id as usize)
                .map(|f| f.name.clone())
                .unwrap_or_else(|| format!("fn_{}", func_id));
            Some(
                crate::profiler::GLOBAL_REGISTRY.register(
                    fname,
                    self.file_name
                        .clone()
                        .unwrap_or_else(|| "unknown".to_string()),
                    0,
                    0,
                ),
            )
        } else {
            None
        };
        self.current_func_span_id = func_span_id;

        let param_slice = self.arena.param_slice(params);
        let used_callee_regs = param_slice
            .len()
            .min(crate::aarch64::ARM64_GP_REGISTER_POOL.len());
        let num_pairs = ((used_callee_regs + 1) / 2).max(1).min(5) as u8;
        let patch_offset = self.asm.prologue_shrink_wrapped(num_pairs);
        let plan = ArmFunctionFramePlan {
            is_leaf: false,
            num_pairs,
            omit_frame_pointer: false,
            sub_sp_patch_offset: Some(patch_offset),
        };
        self.current_frame_plan = Some(plan);

        if let Some(fdef) = self.sema.functions.get(func_id as usize) {
            if fdef.ret_types.len() > 8 {
                let slot = self.reg_alloc.alloc_stack_bytes(8);
                self.asm.mov_mem_reg(AReg::X29, -slot, AReg::X8);
                self.sret_slot = Some(slot);
            }
        }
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

        for (i, p) in param_slice.iter().enumerate() {
            let pname = &self.src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
            let loc = self.alloc_var();
            self.var_map.insert(pname, loc);
            self.var_states
                .insert(pname, (crate::sema::VarState::Init, 0));
            if let Some(param_def) = pipe_def.params.get(i) {
                self.var_types.insert(pname, param_def.1);
            }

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
            } else {
                let caller_arg_off = 16 + ((i - param_regs.len()) as i32 * 8);
                self.asm.mov_reg_mem(AReg::X10, AReg::X29, caller_arg_off);
                match loc {
                    ArmVarLoc::Register(r) => {
                        self.asm.mov_reg_reg(r, AReg::X10);
                    }
                    ArmVarLoc::Stack(off) => {
                        self.asm.mov_mem_reg(AReg::X29, -off, AReg::X10);
                    }
                }
            }
        }

        for batch in batches {
            if batch.call_stmts.len() == 1 {
                self.compile_stmt(batch.call_stmts[0]);
            } else if batch.call_stmts.len() > 1 {
                let prev_tasks = self.scope_tasks.len();
                for &sid in &batch.call_stmts {
                    match self.arena.stmts[sid.0 as usize] {
                        StmtKind::Expr(e) => {
                            self.compile_spawn(e);
                        }
                        _ => self.compile_stmt(sid),
                    }
                }
                let host_join = self.get_host_symbol("neolang_join_task").unwrap_or(0);
                for i in prev_tasks..self.scope_tasks.len() {
                    let off = self.scope_tasks[i];
                    self.asm.mov_reg_mem(AReg::X0, AReg::X29, -off);
                    self.asm.mov_reg_imm64(AReg::X11, host_join as u64);
                    self.asm.call_reg(AReg::X11);
                }
                self.scope_tasks.truncate(prev_tasks);
            }
        }

        let aligned_stack = (self.reg_alloc.total_stack_bytes() + 15) & !15;
        self.asm.patch_stack_size(patch_offset, aligned_stack);

        self.emit_epilogue();
    }
}
