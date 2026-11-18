use std::marker::PhantomData;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ExprId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct StmtId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DeclId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct TypeId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PatternId(pub u32);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct List<T> {
    pub start: u32,
    pub len: u32,
    _marker: PhantomData<fn() -> T>,
}

impl<T> List<T> {
    pub const EMPTY: Self = Self {
        start: 0,
        len: 0,
        _marker: PhantomData,
    };

    pub fn new(start: u32, len: u32) -> Self {
        Self {
            start,
            len,
            _marker: PhantomData,
        }
    }

    #[inline(always)]
    pub fn empty() -> Self {
        Self::new(0, 0)
    }

    pub fn is_empty(self) -> bool {
        self.len == 0
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinaryOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Eq,
    NotEq,
    Lt,
    Gt,
    LtEq,
    GtEq,
    Range,
    LogicalAnd,
    LogicalOr,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UnaryOp {
    Neg,
    Not,
    Ref,
    Mut,
    BitNot,
}

#[derive(Debug, Clone, Copy)]
pub struct Param {
    pub is_ref: bool,
    pub is_mut: bool,
    pub is_own: bool,
    pub name: (u32, u32),
    pub ty: TypeId,
    pub default_val: Option<ExprId>,
}

#[derive(Debug, Clone, Copy)]
pub struct TableField {
    pub name: (u32, u32),
    pub ty: TypeId,
    pub default_val: Option<ExprId>,
}

#[derive(Debug, Clone, Copy)]
pub struct SetOverride {
    pub name: (u32, u32),
    pub value: ExprId,
}

#[derive(Debug, Clone, Copy)]
pub enum SetParam {
    Field {
        name: (u32, u32),
        ty: TypeId,
        default_val: ExprId,
    },
    StructSpread {
        name: (u32, u32),
        overrides: List<SetOverride>,
    },
}

#[derive(Debug, Clone, Copy)]
pub struct ProtoSlot {
    pub name: (u32, u32),
    pub params: List<Param>,
    pub return_type: Option<TypeId>,
    pub reads: List<(u32, u32)>,
    pub writes: List<(u32, u32)>,
}

#[derive(Debug, Clone, Copy)]
pub struct BindMapping {
    pub slot: (u32, u32),
    pub sys_fn: (u32, u32),
}

#[derive(Debug, Clone, Copy)]
pub struct EnumVariant {
    pub name: (u32, u32),
    pub payload: Option<List<TypeId>>,
}

#[derive(Debug, Clone, Copy)]
pub struct FlagVariant {
    pub name: (u32, u32),
    pub value: Option<ExprId>,
}

#[derive(Debug, Clone, Copy)]
pub struct NamedArg {
    pub name: (u32, u32),
    pub value: ExprId,
}

#[derive(Debug, Clone, Copy)]
pub struct MatchArm {
    pub pat: PatternId,
    pub guard: Option<ExprId>,
    pub body: List<StmtId>,
}

#[derive(Debug, Clone, Copy)]
pub enum ExprKind {
    IntLit(i128),
    FloatLit(f64),
    StringLit(u32, u32),
    BoolLit(bool),
    Ident(u32, u32),
    Path(List<(u32, u32)>),
    Binary(BinaryOp, ExprId, ExprId),
    Unary(UnaryOp, ExprId),
    Call(ExprId, List<ExprId>),
    NamedCall(ExprId, List<NamedArg>),
    FieldAccess(ExprId, (u32, u32)),
    IndexAccess(ExprId, ExprId),
    OrReturn {
        expr: ExprId,
        error_override: Option<ExprId>,
    },
    OrElse {
        expr: ExprId,
        fallback: ExprId,
    },
    MethodCall(ExprId, (u32, u32), List<ExprId>),
    If(ExprId, List<StmtId>, List<StmtId>),
    IfLet(PatternId, ExprId, List<StmtId>, List<StmtId>),
    Match(ExprId, List<MatchArm>),
    GenericInst(ExprId, List<TypeId>),
    Spawn(ExprId),
    Cast(ExprId, TypeId),
}

#[derive(Debug, Clone, Copy)]
pub struct MultiTarget {
    pub name: (u32, u32),
    pub is_wildcard: bool,
    pub is_mut: bool,
    pub is_ref: bool,
    pub ty: Option<TypeId>,
}

#[derive(Debug, Clone, Copy)]
pub enum StmtKind {
    VarDecl {
        is_mut: bool,
        is_ref: bool,
        name: (u32, u32),
        ty: Option<TypeId>,
        init: Option<ExprId>,
    },
    Assign {
        target: ExprId,
        op: Option<BinaryOp>,
        value: ExprId,
    },
    MultiAssign {
        targets: List<MultiTarget>,
        value: ExprId,
    },
    Expr(ExprId),
    Return(List<ExprId>),
    Loop {
        var: (u32, u32),
        range: ExprId,
        where_cond: Option<ExprId>,
        body: List<StmtId>,
    },
    Scope {
        body: List<StmtId>,
    },
    Profile {
        name: (u32, u32),
        body: List<StmtId>,
    },
    Parallel {
        body: List<StmtId>,
    },
    ParallelLoop {
        is_gpu: bool,
        var: (u32, u32),
        range: ExprId,
        where_cond: Option<ExprId>,
        body: List<StmtId>,
    },
    With {
        is_mut: bool,
        target: ExprId,
        body: List<StmtId>,
    },
    Break,
    Continue,
    Defer(ExprId),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FunctionBody {
    Parsed(List<StmtId>),
    LazyTokens {
        start_token: u32,
        token_count: u32,
    },
}

impl FunctionBody {
    #[inline(always)]
    pub fn is_lazy(&self) -> bool {
        matches!(self, FunctionBody::LazyTokens { .. })
    }

    #[inline(always)]
    pub fn as_parsed(&self) -> Option<List<StmtId>> {
        match self {
            FunctionBody::Parsed(stmts) => Some(*stmts),
            FunctionBody::LazyTokens { .. } => None,
        }
    }

    #[inline(always)]
    pub fn lazy_tokens(&self) -> Option<(u32, u32)> {
        match self {
            FunctionBody::Parsed(_) => None,
            FunctionBody::LazyTokens { start_token, token_count } => Some((*start_token, *token_count)),
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub enum DeclKind {
    Use((u32, u32)),
    Const {
        name: (u32, u32),
        ty: Option<TypeId>,
        value: ExprId,
    },
    Struct {
        name: (u32, u32),
        fields: List<Param>,
    },
    Enum {
        name: (u32, u32),
        variants: List<EnumVariant>,
    },
    Flags {
        name: (u32, u32),
        underlying_type: Option<TypeId>,
        variants: List<FlagVariant>,
    },
    Function {
        name: (u32, u32),
        params: List<Param>,
        return_types: List<TypeId>,
        from_source: Option<(u32, u32)>,
        set_params: List<SetParam>,
        body: FunctionBody,
    },
    Table {
        name: (u32, u32),
        cap: Option<u64>,
        fields: List<TableField>,
    },
    Sys {
        name: (u32, u32),
        params: List<Param>,
        body: FunctionBody,
    },
    View {
        name: (u32, u32),
        fields: List<Param>,
    },
    Proto {
        name: (u32, u32),
        slots: List<ProtoSlot>,
    },
    Bind {
        name: (u32, u32),
        proto: (u32, u32),
        mappings: List<BindMapping>,
    },
    Pipeline {
        name: (u32, u32),
        params: List<Param>,
        body: FunctionBody,
    },
}

#[derive(Debug, Clone, Copy)]
pub enum TypeKind {
    Named((u32, u32)),
    Generic((u32, u32), List<TypeId>),
    Slice(TypeId),
}

#[derive(Debug, Clone, Copy)]
pub enum PatternKind {
    Wildcard,
    LitInt(i128),
    LitString(u32, u32),
    LitBool(bool),
    Range(i128, i128),
    Ident((u32, u32)),
    Path((u32, u32), (u32, u32)),
    TupleOrCall((u32, u32), List<PatternId>),
    Typed((u32, u32), TypeId),
    Or(List<PatternId>),
}

#[derive(Debug, Clone, Default)]
pub struct AstArena {
    pub exprs: Vec<ExprKind>,
    pub stmts: Vec<StmtKind>,
    pub decls: Vec<DeclKind>,
    pub types: Vec<TypeKind>,
    pub patterns: Vec<PatternKind>,
    pub expr_list: Vec<ExprId>,
    pub stmt_list: Vec<StmtId>,
    pub decl_list: Vec<DeclId>,
    pub type_list: Vec<TypeId>,
    pub pattern_list: Vec<PatternId>,
    pub span_list: Vec<(u32, u32)>,
    pub named_args: Vec<NamedArg>,
    pub params: Vec<Param>,
    pub set_params: Vec<SetParam>,
    pub set_overrides: Vec<SetOverride>,
    pub variants: Vec<EnumVariant>,
    pub flag_variants: Vec<FlagVariant>,
    pub match_arms: Vec<MatchArm>,
    pub proto_slots: Vec<ProtoSlot>,
    pub bind_mappings: Vec<BindMapping>,
    pub table_fields: Vec<TableField>,
    pub multi_targets: Vec<MultiTarget>,
}

fn alloc_list<T>(buf: &mut Vec<T>, items: impl IntoIterator<Item = T>) -> List<T> {
    let start = buf.len() as u32;
    buf.extend(items);
    List::new(start, buf.len() as u32 - start)
}

fn list_slice<T>(buf: &[T], list: List<T>) -> &[T] {
    let start = list.start as usize;
    &buf[start..start + list.len as usize]
}

#[derive(Debug, Clone, Copy)]
pub struct ArenaCheckpoint {
    pub exprs: usize,
    pub stmts: usize,
    pub types: usize,
    pub patterns: usize,
    pub expr_list: usize,
    pub stmt_list: usize,
    pub type_list: usize,
    pub pattern_list: usize,
    pub span_list: usize,
    pub named_args: usize,
    pub match_arms: usize,
    pub multi_targets: usize,
}

impl AstArena {
    #[inline(always)]
    pub fn checkpoint(&self) -> ArenaCheckpoint {
        ArenaCheckpoint {
            exprs: self.exprs.len(),
            stmts: self.stmts.len(),
            types: self.types.len(),
            patterns: self.patterns.len(),
            expr_list: self.expr_list.len(),
            stmt_list: self.stmt_list.len(),
            type_list: self.type_list.len(),
            pattern_list: self.pattern_list.len(),
            span_list: self.span_list.len(),
            named_args: self.named_args.len(),
            match_arms: self.match_arms.len(),
            multi_targets: self.multi_targets.len(),
        }
    }

    #[inline(always)]
    pub fn restore(&mut self, cp: &ArenaCheckpoint) {
        self.exprs.truncate(cp.exprs);
        self.stmts.truncate(cp.stmts);
        self.types.truncate(cp.types);
        self.patterns.truncate(cp.patterns);
        self.expr_list.truncate(cp.expr_list);
        self.stmt_list.truncate(cp.stmt_list);
        self.type_list.truncate(cp.type_list);
        self.pattern_list.truncate(cp.pattern_list);
        self.span_list.truncate(cp.span_list);
        self.named_args.truncate(cp.named_args);
        self.match_arms.truncate(cp.match_arms);
        self.multi_targets.truncate(cp.multi_targets);
    }

    pub fn merge(&mut self, local: AstArena) -> (u32, u32) {
        self.merge_with_token_offset(local, 0)
    }

    pub fn merge_with_token_offset(&mut self, mut local: AstArena, base_token_offset: u32) -> (u32, u32) {
        let base_decls = self.decls.len() as u32;
        let base_types = self.types.len() as u32;
        let base_type_list = self.type_list.len() as u32;
        let base_params = self.params.len() as u32;
        let base_set_params = self.set_params.len() as u32;
        let base_set_overrides = self.set_overrides.len() as u32;
        let base_variants = self.variants.len() as u32;
        let base_flag_variants = self.flag_variants.len() as u32;
        let base_proto_slots = self.proto_slots.len() as u32;
        let base_bind_mappings = self.bind_mappings.len() as u32;
        let base_table_fields = self.table_fields.len() as u32;
        let base_exprs = self.exprs.len() as u32;
        let _base_expr_list = self.expr_list.len() as u32;
        let base_span_list = self.span_list.len() as u32;
        let _base_stmts = self.stmts.len() as u32;
        let _base_stmt_list = self.stmt_list.len() as u32;

        for d in &mut local.decls {
            match d {
                DeclKind::Use(_) => {}
                DeclKind::Const { ty, value, .. } => {
                    if let Some(t) = ty {
                        t.0 += base_types;
                    }
                    value.0 += base_exprs;
                }
                DeclKind::Struct { fields, .. } => {
                    fields.start += base_params;
                }
                DeclKind::Enum { variants, .. } => {
                    variants.start += base_variants;
                }
                DeclKind::Flags { variants, underlying_type, .. } => {
                    variants.start += base_flag_variants;
                    if let Some(uty) = underlying_type {
                        uty.0 += base_types;
                    }
                }
                DeclKind::Function { params, return_types, set_params, body, .. } => {
                    params.start += base_params;
                    return_types.start += base_type_list;
                    set_params.start += base_set_params;
                    if base_token_offset > 0 {
                        if let FunctionBody::LazyTokens { start_token, .. } = body {
                            *start_token += base_token_offset;
                        }
                    }
                }
                DeclKind::Table { fields, .. } => {
                    fields.start += base_table_fields;
                }
                DeclKind::Sys { params, body, .. } => {
                    params.start += base_params;
                    if base_token_offset > 0 {
                        if let FunctionBody::LazyTokens { start_token, .. } = body {
                            *start_token += base_token_offset;
                        }
                    }
                }
                DeclKind::View { fields, .. } => {
                    fields.start += base_params;
                }
                DeclKind::Proto { slots, .. } => {
                    slots.start += base_proto_slots;
                }
                DeclKind::Bind { mappings, .. } => {
                    mappings.start += base_bind_mappings;
                }
                DeclKind::Pipeline { params, body, .. } => {
                    params.start += base_params;
                    if base_token_offset > 0 {
                        if let FunctionBody::LazyTokens { start_token, .. } = body {
                            *start_token += base_token_offset;
                        }
                    }
                }
            }
        }

        for tf in &mut local.table_fields {
            tf.ty.0 += base_types;
            if let Some(dv) = &mut tf.default_val {
                dv.0 += base_exprs;
            }
        }

        for p in &mut local.params {
            p.ty.0 += base_types;
            if let Some(dv) = &mut p.default_val {
                dv.0 += base_exprs;
            }
        }

        for sp in &mut local.set_params {
            match sp {
                SetParam::Field { ty, default_val, .. } => {
                    ty.0 += base_types;
                    default_val.0 += base_exprs;
                }
                SetParam::StructSpread { overrides, .. } => {
                    overrides.start += base_set_overrides;
                }
            }
        }

        for so in &mut local.set_overrides {
            so.value.0 += base_exprs;
        }

        for v in &mut local.variants {
            if let Some(pl) = &mut v.payload {
                pl.start += base_type_list;
            }
        }

        for fv in &mut local.flag_variants {
            if let Some(v) = &mut fv.value {
                v.0 += base_exprs;
            }
        }

        for ps in &mut local.proto_slots {
            ps.params.start += base_params;
            if let Some(rty) = &mut ps.return_type {
                rty.0 += base_types;
            }
            ps.reads.start += base_span_list;
            ps.writes.start += base_span_list;
        }

        for tk in &mut local.types {
            match tk {
                TypeKind::Named(_) => {}
                TypeKind::Generic(_, args) => {
                    args.start += base_type_list;
                }
                TypeKind::Slice(inner) => {
                    inner.0 += base_types;
                }
            }
        }

        for tid in &mut local.type_list {
            tid.0 += base_types;
        }

        for did in &mut local.decl_list {
            did.0 += base_decls;
        }

        let local_decls_count = local.decls.len() as u32;

        self.decls.append(&mut local.decls);
        self.decl_list.append(&mut local.decl_list);
        self.types.append(&mut local.types);
        self.type_list.append(&mut local.type_list);
        self.params.append(&mut local.params);
        self.set_params.append(&mut local.set_params);
        self.set_overrides.append(&mut local.set_overrides);
        self.variants.append(&mut local.variants);
        self.flag_variants.append(&mut local.flag_variants);
        self.proto_slots.append(&mut local.proto_slots);
        self.bind_mappings.append(&mut local.bind_mappings);
        self.table_fields.append(&mut local.table_fields);
        self.exprs.append(&mut local.exprs);
        self.expr_list.append(&mut local.expr_list);
        self.span_list.append(&mut local.span_list);
        self.stmts.append(&mut local.stmts);
        self.stmt_list.append(&mut local.stmt_list);
        self.patterns.append(&mut local.patterns);
        self.pattern_list.append(&mut local.pattern_list);
        self.named_args.append(&mut local.named_args);
        self.match_arms.append(&mut local.match_arms);
        self.multi_targets.append(&mut local.multi_targets);

        (base_decls, local_decls_count)
    }

    pub fn new() -> Self {
        Self {
            exprs: Vec::with_capacity(512),
            stmts: Vec::with_capacity(512),
            decls: Vec::with_capacity(128),
            types: Vec::with_capacity(128),
            patterns: Vec::with_capacity(128),
            expr_list: Vec::with_capacity(256),
            stmt_list: Vec::with_capacity(256),
            decl_list: Vec::with_capacity(64),
            type_list: Vec::with_capacity(64),
            pattern_list: Vec::with_capacity(64),
            span_list: Vec::with_capacity(64),
            named_args: Vec::with_capacity(64),
            params: Vec::with_capacity(64),
            set_params: Vec::with_capacity(32),
            set_overrides: Vec::with_capacity(32),
            variants: Vec::with_capacity(64),
            flag_variants: Vec::with_capacity(32),
            match_arms: Vec::with_capacity(64),
            proto_slots: Vec::with_capacity(32),
            bind_mappings: Vec::with_capacity(32),
            table_fields: Vec::with_capacity(32),
            multi_targets: Vec::with_capacity(32),
        }
    }

    #[inline(always)]
    pub fn with_decl_capacity(decl_cap: usize) -> Self {
        Self {
            exprs: Vec::new(),
            stmts: Vec::new(),
            decls: Vec::with_capacity(decl_cap),
            types: Vec::with_capacity(decl_cap * 2),
            patterns: Vec::new(),
            expr_list: Vec::new(),
            stmt_list: Vec::new(),
            decl_list: Vec::with_capacity(decl_cap),
            type_list: Vec::with_capacity(decl_cap * 2),
            pattern_list: Vec::new(),
            span_list: Vec::with_capacity(decl_cap * 2),
            named_args: Vec::new(),
            params: Vec::with_capacity(decl_cap * 2),
            set_params: Vec::new(),
            set_overrides: Vec::new(),
            variants: Vec::with_capacity(decl_cap),
            flag_variants: Vec::with_capacity(decl_cap),
            match_arms: Vec::new(),
            proto_slots: Vec::new(),
            bind_mappings: Vec::new(),
            table_fields: Vec::new(),
            multi_targets: Vec::new(),
        }
    }

    pub fn clone_for_body_worker(&self) -> Self {
        Self {
            exprs: self.exprs.clone(),
            stmts: self.stmts.clone(),
            decls: Vec::new(),
            types: self.types.clone(),
            patterns: self.patterns.clone(),
            expr_list: self.expr_list.clone(),
            stmt_list: self.stmt_list.clone(),
            decl_list: Vec::new(),
            type_list: self.type_list.clone(),
            pattern_list: self.pattern_list.clone(),
            span_list: self.span_list.clone(),
            named_args: self.named_args.clone(),
            params: self.params.clone(),
            set_params: self.set_params.clone(),
            set_overrides: self.set_overrides.clone(),
            variants: self.variants.clone(),
            flag_variants: self.flag_variants.clone(),
            match_arms: self.match_arms.clone(),
            proto_slots: self.proto_slots.clone(),
            bind_mappings: self.bind_mappings.clone(),
            table_fields: self.table_fields.clone(),
            multi_targets: self.multi_targets.clone(),
        }
    }

    pub fn alloc_expr(&mut self, kind: ExprKind) -> ExprId {
        let id = ExprId(self.exprs.len() as u32);
        self.exprs.push(kind);
        id
    }

    pub fn alloc_stmt(&mut self, kind: StmtKind) -> StmtId {
        let id = StmtId(self.stmts.len() as u32);
        self.stmts.push(kind);
        id
    }

    pub fn alloc_decl(&mut self, kind: DeclKind) -> DeclId {
        let id = DeclId(self.decls.len() as u32);
        self.decls.push(kind);
        id
    }

    pub fn alloc_type(&mut self, kind: TypeKind) -> TypeId {
        let id = TypeId(self.types.len() as u32);
        self.types.push(kind);
        id
    }

    pub fn alloc_pattern(&mut self, kind: PatternKind) -> PatternId {
        let id = PatternId(self.patterns.len() as u32);
        self.patterns.push(kind);
        id
    }

    pub fn alloc_expr_list(&mut self, items: impl IntoIterator<Item = ExprId>) -> List<ExprId> {
        alloc_list(&mut self.expr_list, items)
    }

    pub fn alloc_expr_slice(&mut self, items: &[ExprId]) -> List<ExprId> {
        let start = self.expr_list.len() as u32;
        self.expr_list.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_stmt_list(&mut self, items: impl IntoIterator<Item = StmtId>) -> List<StmtId> {
        alloc_list(&mut self.stmt_list, items)
    }

    pub fn alloc_stmt_slice(&mut self, items: &[StmtId]) -> List<StmtId> {
        let start = self.stmt_list.len() as u32;
        self.stmt_list.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_decl_list(&mut self, items: impl IntoIterator<Item = DeclId>) -> List<DeclId> {
        alloc_list(&mut self.decl_list, items)
    }

    pub fn alloc_decl_slice(&mut self, items: &[DeclId]) -> List<DeclId> {
        let start = self.decl_list.len() as u32;
        self.decl_list.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_type_list(&mut self, items: impl IntoIterator<Item = TypeId>) -> List<TypeId> {
        alloc_list(&mut self.type_list, items)
    }

    pub fn alloc_type_slice(&mut self, items: &[TypeId]) -> List<TypeId> {
        let start = self.type_list.len() as u32;
        self.type_list.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_pattern_list(
        &mut self,
        items: impl IntoIterator<Item = PatternId>,
    ) -> List<PatternId> {
        alloc_list(&mut self.pattern_list, items)
    }

    pub fn alloc_pattern_slice(&mut self, items: &[PatternId]) -> List<PatternId> {
        let start = self.pattern_list.len() as u32;
        self.pattern_list.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_span_list(
        &mut self,
        items: impl IntoIterator<Item = (u32, u32)>,
    ) -> List<(u32, u32)> {
        alloc_list(&mut self.span_list, items)
    }

    pub fn alloc_span_slice(&mut self, items: &[(u32, u32)]) -> List<(u32, u32)> {
        let start = self.span_list.len() as u32;
        self.span_list.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_named_args(
        &mut self,
        items: impl IntoIterator<Item = NamedArg>,
    ) -> List<NamedArg> {
        alloc_list(&mut self.named_args, items)
    }

    pub fn alloc_named_arg_slice(&mut self, items: &[NamedArg]) -> List<NamedArg> {
        let start = self.named_args.len() as u32;
        self.named_args.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_params(&mut self, items: impl IntoIterator<Item = Param>) -> List<Param> {
        alloc_list(&mut self.params, items)
    }

    pub fn alloc_param_slice(&mut self, items: &[Param]) -> List<Param> {
        let start = self.params.len() as u32;
        self.params.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_set_params(&mut self, items: impl IntoIterator<Item = SetParam>) -> List<SetParam> {
        alloc_list(&mut self.set_params, items)
    }

    pub fn alloc_set_param_slice(&mut self, items: &[SetParam]) -> List<SetParam> {
        let start = self.set_params.len() as u32;
        self.set_params.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_set_overrides(
        &mut self,
        items: impl IntoIterator<Item = SetOverride>,
    ) -> List<SetOverride> {
        alloc_list(&mut self.set_overrides, items)
    }

    pub fn alloc_set_override_slice(&mut self, items: &[SetOverride]) -> List<SetOverride> {
        let start = self.set_overrides.len() as u32;
        self.set_overrides.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn set_override_slice(&self, list: List<SetOverride>) -> &[SetOverride] {
        list_slice(&self.set_overrides, list)
    }

    pub fn alloc_table_field_slice(&mut self, items: &[TableField]) -> List<TableField> {
        let start = self.table_fields.len() as u32;
        self.table_fields.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    #[inline(always)]
    pub fn table_field_slice(&self, list: List<TableField>) -> &[TableField] {
        list_slice(&self.table_fields, list)
    }

    pub fn alloc_variants(
        &mut self,
        items: impl IntoIterator<Item = EnumVariant>,
    ) -> List<EnumVariant> {
        alloc_list(&mut self.variants, items)
    }

    pub fn alloc_variant_slice(&mut self, items: &[EnumVariant]) -> List<EnumVariant> {
        let start = self.variants.len() as u32;
        self.variants.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_flag_variant_slice(&mut self, items: &[FlagVariant]) -> List<FlagVariant> {
        let start = self.flag_variants.len() as u32;
        self.flag_variants.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_match_arms(
        &mut self,
        items: impl IntoIterator<Item = MatchArm>,
    ) -> List<MatchArm> {
        alloc_list(&mut self.match_arms, items)
    }

    pub fn alloc_match_arm_slice(&mut self, items: &[MatchArm]) -> List<MatchArm> {
        let start = self.match_arms.len() as u32;
        self.match_arms.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_proto_slots(
        &mut self,
        items: impl IntoIterator<Item = ProtoSlot>,
    ) -> List<ProtoSlot> {
        alloc_list(&mut self.proto_slots, items)
    }

    pub fn alloc_proto_slot_slice(&mut self, items: &[ProtoSlot]) -> List<ProtoSlot> {
        let start = self.proto_slots.len() as u32;
        self.proto_slots.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn alloc_bind_mappings(
        &mut self,
        items: impl IntoIterator<Item = BindMapping>,
    ) -> List<BindMapping> {
        alloc_list(&mut self.bind_mappings, items)
    }

    pub fn alloc_bind_mapping_slice(&mut self, items: &[BindMapping]) -> List<BindMapping> {
        let start = self.bind_mappings.len() as u32;
        self.bind_mappings.extend_from_slice(items);
        List::new(start, items.len() as u32)
    }

    pub fn expr_slice(&self, list: List<ExprId>) -> &[ExprId] {
        list_slice(&self.expr_list, list)
    }

    pub fn stmt_slice(&self, list: List<StmtId>) -> &[StmtId] {
        list_slice(&self.stmt_list, list)
    }

    pub fn decl_slice(&self, list: List<DeclId>) -> &[DeclId] {
        list_slice(&self.decl_list, list)
    }

    pub fn type_slice(&self, list: List<TypeId>) -> &[TypeId] {
        list_slice(&self.type_list, list)
    }

    pub fn pattern_slice(&self, list: List<PatternId>) -> &[PatternId] {
        list_slice(&self.pattern_list, list)
    }

    pub fn span_slice(&self, list: List<(u32, u32)>) -> &[(u32, u32)] {
        list_slice(&self.span_list, list)
    }

    pub fn named_arg_slice(&self, list: List<NamedArg>) -> &[NamedArg] {
        list_slice(&self.named_args, list)
    }

    pub fn param_slice(&self, list: List<Param>) -> &[Param] {
        list_slice(&self.params, list)
    }

    pub fn set_param_slice(&self, list: List<SetParam>) -> &[SetParam] {
        list_slice(&self.set_params, list)
    }

    pub fn variant_slice(&self, list: List<EnumVariant>) -> &[EnumVariant] {
        list_slice(&self.variants, list)
    }

    pub fn flag_variant_slice(&self, list: List<FlagVariant>) -> &[FlagVariant] {
        list_slice(&self.flag_variants, list)
    }

    pub fn match_arm_slice(&self, list: List<MatchArm>) -> &[MatchArm] {
        list_slice(&self.match_arms, list)
    }

    pub fn proto_slot_slice(&self, list: List<ProtoSlot>) -> &[ProtoSlot] {
        list_slice(&self.proto_slots, list)
    }

    pub fn bind_mapping_slice(&self, list: List<BindMapping>) -> &[BindMapping] {
        list_slice(&self.bind_mappings, list)
    }

    pub fn alloc_multi_targets(
        &mut self,
        items: impl IntoIterator<Item = MultiTarget>,
    ) -> List<MultiTarget> {
        alloc_list(&mut self.multi_targets, items)
    }

    pub fn alloc_multi_target_slice(&mut self, items: &[MultiTarget]) -> List<MultiTarget> {
        self.alloc_multi_targets(items.iter().copied())
    }

    pub fn multi_target_slice(&self, list: List<MultiTarget>) -> &[MultiTarget] {
        list_slice(&self.multi_targets, list)
    }

    pub fn clear(&mut self) {
        self.exprs.clear();
        self.stmts.clear();
        self.decls.clear();
        self.types.clear();
        self.patterns.clear();
        self.expr_list.clear();
        self.stmt_list.clear();
        self.decl_list.clear();
        self.type_list.clear();
        self.pattern_list.clear();
        self.span_list.clear();
        self.named_args.clear();
        self.params.clear();
        self.set_params.clear();
        self.set_overrides.clear();
        self.variants.clear();
        self.flag_variants.clear();
        self.match_arms.clear();
        self.proto_slots.clear();
        self.bind_mappings.clear();
        self.table_fields.clear();
        self.multi_targets.clear();
    }
}
