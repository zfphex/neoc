//! Flat arena AST (`AstArena`) using compact 4-byte indices (`ExprId`, `StmtId`, etc.).
//! Reusable per-worker inside `WorkerScratch` via `clear()`.

pub use crate::lexer::LitSuffix;
use crate::span::{Span, SymId};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct ExprId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StmtId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PatId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TypeRefId(pub u32);

/// Contiguous slice `[start, start + len)` inside an arena pool vector.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub struct IdRange {
    pub start: u32,
    pub len: u32,
}

impl IdRange {
    pub const EMPTY: Self = Self { start: 0, len: 0 };

    #[inline]
    pub const fn new(start: u32, len: u32) -> Self {
        Self { start, len }
    }

    #[inline]
    pub fn as_usize(self) -> std::ops::Range<usize> {
        self.start as usize..(self.start + self.len) as usize
    }
}

// ---------------------------------------------------------------------------
// Top-Level Declarations (Pass 1)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ParamMode {
    Borrow,
    Mut,
    Own,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Attr {
    pub name: SymId,
    pub args: Vec<AttrArg>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttrOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    WrappingAdd,
    WrappingSub,
    WrappingMul,
    SaturatingAdd,
    SaturatingSub,
    SaturatingMul,
    BitAnd,
    BitOr,
    BitXor,
    BitNot,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ContractCmp {
    Lt,
    Le,
    Gt,
    Ge,
    Eq,
    Ne,
}

impl ContractCmp {
    #[inline]
    pub const fn swap(self) -> Self {
        match self {
            Self::Lt => Self::Gt,
            Self::Le => Self::Ge,
            Self::Gt => Self::Lt,
            Self::Ge => Self::Le,
            Self::Eq => Self::Eq,
            Self::Ne => Self::Ne,
        }
    }
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Lt => "<",
            Self::Le => "<=",
            Self::Gt => ">",
            Self::Ge => ">=",
            Self::Eq => "==",
            Self::Ne => "!=",
        }
    }
}

/// Restricted value contract predicate in `@requires(...)` / `@ensures(...)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RawContract {
    CmpConst { param: SymId, is_len: bool, op: ContractCmp, val: i64 },
    CmpBool { op: ContractCmp, val: bool },
    ModPow2 { param: SymId, pow2: u64 },
    Aligned { param: SymId, align: u64 },
    CmpLen { param: SymId, off: i32, op: ContractCmp, seq: SymId },
    SumLeLen { a: SymId, b: SymId, off: i32, seq: SymId },
    LenRel { lhs: SymId, op: ContractCmp, rhs: SymId },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum AttrArg {
    Ident(SymId),
    Path(Vec<SymId>),
    Str(String),
    Op(AttrOp),
    Int(i64),
    KeyInt(SymId, i64),
    Call(SymId, Box<AttrArg>),
    Contract(RawContract),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TypeRef {
    pub kind: TypeRefKind,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ArrayLen {
    Lit(u32),
    Const(SymId),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnPtrTypeRef {
    pub params: Vec<(ParamMode, TypeRef)>,
    pub ret: Option<Box<TypeRef>>,
    pub is_extern: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TypeRefKind {
    Named(SymId),
    Qualified(SymId, SymId),
    ConstInt(u32),
    Generic(SymId, Box<[TypeRef]>),
    Slice(Box<TypeRef>),
    MutSlice(Box<TypeRef>),
    MutPtr(Box<TypeRef>),
    Array(Box<TypeRef>, ArrayLen),
    Tuple(Box<[TypeRef]>),
    FnPtr(Box<FnPtrTypeRef>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ParamDecl {
    pub mode: ParamMode,
    pub name: SymId,
    pub ty: TypeRef,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LeadingSetHint {
    None,
    /// Single simple `set name: Type = rhs` line pre-scanned in parallel Pass 1.
    SingleSimple {
        name: SymId,
        ty: SymId,
        rhs_span: Span,
    },
    /// Multi-line, block `set:`, spread `set ..`, or complex expression.
    Complex,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AsmTarget {
    Arm64,
    X64,
    Avx2,
}

impl AsmTarget {
    pub fn from_str(s: &str) -> Option<Self> {
        match s {
            "arm64" => Some(Self::Arm64),
            "x64" => Some(Self::X64),
            "avx2" => Some(Self::Avx2),
            _ => None,
        }
    }

    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Arm64 => "arm64",
            Self::X64 => "x64",
            Self::Avx2 => "avx2",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FnKind {
    #[default]
    Normal,
    Kernel,
    Asm(AsmTarget),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FnHeader {
    pub kind: FnKind,
    pub attrs: Vec<Attr>,
    /// Optional `Type` in `fn Type.name(...)`, or target namespace in `asm arm64.name(...)`.
    pub owner_type: Option<SymId>,
    pub name: SymId,
    pub params: Vec<ParamDecl>,
    pub ret_ty: Option<TypeRef>,
    /// Optional `from param_name` or `from (p1, p2, ...)` origin tracking (`items.fn.from`).
    pub origin_params: Vec<SymId>,
    pub header_span: Span,
    /// Raw byte span of the indented body (NOT tokenized in Pass 1!).
    pub body_span: Span,
    /// Parallel Pass 1 pre-scan hint for leading `set` parameters.
    pub leading_set: LeadingSetHint,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructFieldDecl {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub ty: TypeRef,
    /// Optional raw byte span of the default expression (parsed in Pass 1.5/const-eval).
    pub default_span: Option<Span>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StructHeader {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub fields: Vec<StructFieldDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumVariantDecl {
    pub name: SymId,
    pub payload: Vec<TypeRef>,
    pub explicit_value_span: Option<Span>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EnumHeader {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub repr_ty: Option<TypeRef>,
    pub variants: Vec<EnumVariantDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlagVariantDecl {
    pub name: SymId,
    pub value_span: Option<Span>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FlagsHeader {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub repr_ty: Option<TypeRef>,
    pub variants: Vec<FlagVariantDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewFieldDecl {
    pub is_mut: bool,
    pub is_packed: bool,
    pub path: Vec<SymId>,
    pub ty: TypeRef,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ViewHeader {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub embeds: Vec<(SymId, Span)>,
    pub fields: Vec<ViewFieldDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConstHeader {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub ty: Option<TypeRef>,
    pub expr_span: Span,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UseForm {
    /// `use a.b`
    Default,
    /// `use a.b as alias`
    Alias(SymId),
    /// `use a.b.*`
    Glob,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct UseHeader {
    pub path: Vec<SymId>,
    pub form: UseForm,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DerivedLenProp {
    Len,
    ByteLen,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternParamDecl {
    pub mode: ParamMode,
    pub name: SymId,
    pub ty: TypeRef,
    pub derived_len: Option<(SymId, DerivedLenProp)>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternFnDecl {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub params: Vec<ExternParamDecl>,
    pub ret_ty: Option<TypeRef>,
    pub from_params: Vec<SymId>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternStaticDecl {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub ty: TypeRef,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExternBlockHeader {
    pub attrs: Vec<Attr>,
    pub fns: Vec<ExternFnDecl>,
    pub statics: Vec<ExternStaticDecl>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum VtableMember {
    Field {
        attrs: Vec<Attr>,
        name: SymId,
        ty: TypeRef,
        span: Span,
    },
    Method(ExternFnDecl),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VtableHeader {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub base: Option<SymId>,
    pub members: Vec<VtableMember>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ObjcMember {
    ExternMethod(ExternFnDecl),
    Method(FnHeader),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObjcHeader {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub super_cls: Option<SymId>,
    pub members: Vec<ObjcMember>,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DistinctTypeHeader {
    pub attrs: Vec<Attr>,
    pub name: SymId,
    pub underlying: TypeRef,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StaticAssertHeader {
    pub expr_span: Span,
    pub span: Span,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TopItem {
    FileAttr(Attr),
    Use(UseHeader),
    Const(ConstHeader),
    DistinctType(DistinctTypeHeader),
    Struct(StructHeader),
    Enum(EnumHeader),
    Flags(FlagsHeader),
    View(ViewHeader),
    Vtable(VtableHeader),
    Objc(ObjcHeader),
    Callable(FnHeader),
    ExternBlock(ExternBlockHeader),
    StaticAssert(StaticAssertHeader),
}

/// Remaps all Pass 1 `SymId`s in a `TopItem` after merging parallel chunk interners.
pub fn remap_top_item(item: &mut TopItem, remap: &[SymId]) {
    #[inline]
    fn remap_sym(s: &mut SymId, remap: &[SymId]) {
        if *s != SymId::INVALID {
            *s = remap[s.0 as usize];
        }
    }
    let r = |s: &mut SymId| remap_sym(s, remap);
    fn remap_attr_arg(arg: &mut AttrArg, remap: &[SymId]) {
        match arg {
            AttrArg::Ident(id) | AttrArg::KeyInt(id, _) => remap_sym(id, remap),
            AttrArg::Path(segs) => {
                for s in segs {
                    remap_sym(s, remap);
                }
            }
            AttrArg::Call(id, inner) => {
                remap_sym(id, remap);
                remap_attr_arg(inner, remap);
            }
            AttrArg::Contract(c) => match c {
                RawContract::CmpConst { param, .. }
                | RawContract::ModPow2 { param, .. }
                | RawContract::Aligned { param, .. } => remap_sym(param, remap),
                RawContract::CmpLen { param, seq, .. } => {
                    remap_sym(param, remap);
                    remap_sym(seq, remap);
                }
                RawContract::SumLeLen { a, b, seq, .. } => {
                    remap_sym(a, remap);
                    remap_sym(b, remap);
                    remap_sym(seq, remap);
                }
                RawContract::LenRel { lhs, rhs, .. } => {
                    remap_sym(lhs, remap);
                    remap_sym(rhs, remap);
                }
                RawContract::CmpBool { .. } => {}
            },
            AttrArg::Str(_) | AttrArg::Op(_) | AttrArg::Int(_) => {}
        }
    }
    let remap_attrs = |attrs: &mut [Attr]| {
        for a in attrs {
            r(&mut a.name);
            for arg in &mut a.args {
                remap_attr_arg(arg, remap);
            }
        }
    };
    fn remap_tr(tr: &mut TypeRef, remap: &[SymId]) {
        match &mut tr.kind {
            TypeRefKind::Named(s) => remap_sym(s, remap),
            TypeRefKind::Qualified(p, s) => {
                remap_sym(p, remap);
                remap_sym(s, remap);
            }
            TypeRefKind::ConstInt(_) => {}
            TypeRefKind::Generic(s, args) => {
                remap_sym(s, remap);
                for a in args.iter_mut() {
                    remap_tr(a, remap);
                }
            }
            TypeRefKind::Slice(inner) | TypeRefKind::MutSlice(inner) | TypeRefKind::MutPtr(inner) => {
                remap_tr(inner, remap)
            }
            TypeRefKind::Array(inner, len) => {
                remap_tr(inner, remap);
                if let ArrayLen::Const(s) = len {
                    remap_sym(s, remap);
                }
            }
            TypeRefKind::Tuple(elems) => {
                for e in elems.iter_mut() {
                    remap_tr(e, remap);
                }
            }
            TypeRefKind::FnPtr(fp) => {
                for (_, p) in &mut fp.params {
                    remap_tr(p, remap);
                }
                if let Some(r) = &mut fp.ret {
                    remap_tr(r, remap);
                }
            }
        }
    }

    let remap_extern_fn = |ef: &mut ExternFnDecl| {
        remap_attrs(&mut ef.attrs);
        r(&mut ef.name);
        for p in &mut ef.params {
            r(&mut p.name);
            remap_tr(&mut p.ty, remap);
            if let Some((s, _)) = &mut p.derived_len {
                r(s);
            }
        }
        if let Some(rt) = &mut ef.ret_ty {
            remap_tr(rt, remap);
        }
        for fp in &mut ef.from_params {
            r(fp);
        }
    };
    let remap_fn_header = |h: &mut FnHeader| {
        remap_attrs(&mut h.attrs);
        if let Some(ot) = &mut h.owner_type {
            r(ot);
        }
        r(&mut h.name);
        for p in &mut h.params {
            r(&mut p.name);
            remap_tr(&mut p.ty, remap);
        }
        if let Some(rt) = &mut h.ret_ty {
            remap_tr(rt, remap);
        }
        for op in &mut h.origin_params {
            r(op);
        }
        if let LeadingSetHint::SingleSimple { name, ty, .. } = &mut h.leading_set {
            r(name);
            r(ty);
        }
    };
    match item {
        TopItem::FileAttr(a) => {
            r(&mut a.name);
            for arg in &mut a.args {
                remap_attr_arg(arg, remap);
            }
        }
        TopItem::Use(u) => {
            for s in &mut u.path {
                r(s);
            }
            if let UseForm::Alias(a) = &mut u.form {
                r(a);
            }
        }
        TopItem::Const(c) => {
            remap_attrs(&mut c.attrs);
            r(&mut c.name);
            if let Some(tr) = &mut c.ty {
                remap_tr(tr, remap);
            }
        }
        TopItem::DistinctType(dt) => {
            remap_attrs(&mut dt.attrs);
            r(&mut dt.name);
            remap_tr(&mut dt.underlying, remap);
        }
        TopItem::Struct(s) => {
            remap_attrs(&mut s.attrs);
            r(&mut s.name);
            for f in &mut s.fields {
                remap_attrs(&mut f.attrs);
                r(&mut f.name);
                remap_tr(&mut f.ty, remap);
            }
        }
        TopItem::Enum(e) => {
            remap_attrs(&mut e.attrs);
            r(&mut e.name);
            if let Some(tr) = &mut e.repr_ty {
                remap_tr(tr, remap);
            }
            for v in &mut e.variants {
                r(&mut v.name);
                for pt in &mut v.payload {
                    remap_tr(pt, remap);
                }
            }
        }
        TopItem::Flags(f) => {
            remap_attrs(&mut f.attrs);
            r(&mut f.name);
            if let Some(tr) = &mut f.repr_ty {
                remap_tr(tr, remap);
            }
            for v in &mut f.variants {
                r(&mut v.name);
            }
        }
        TopItem::View(v) => {
            remap_attrs(&mut v.attrs);
            r(&mut v.name);
            for (emb, _) in &mut v.embeds {
                r(emb);
            }
            for f in &mut v.fields {
                for seg in &mut f.path {
                    r(seg);
                }
                remap_tr(&mut f.ty, remap);
            }
        }
        TopItem::Vtable(vt) => {
            remap_attrs(&mut vt.attrs);
            r(&mut vt.name);
            if let Some(b) = &mut vt.base {
                r(b);
            }
            for m in &mut vt.members {
                match m {
                    VtableMember::Field { attrs, name, ty, .. } => {
                        remap_attrs(attrs);
                        r(name);
                        remap_tr(ty, remap);
                    }
                    VtableMember::Method(ef) => remap_extern_fn(ef),
                }
            }
        }
        TopItem::Objc(ob) => {
            remap_attrs(&mut ob.attrs);
            r(&mut ob.name);
            if let Some(sup) = &mut ob.super_cls {
                r(sup);
            }
            for m in &mut ob.members {
                match m {
                    ObjcMember::ExternMethod(ef) => remap_extern_fn(ef),
                    ObjcMember::Method(h) => remap_fn_header(h),
                }
            }
        }
        TopItem::Callable(h) => remap_fn_header(h),
        TopItem::ExternBlock(eb) => {
            remap_attrs(&mut eb.attrs);
            for ef in &mut eb.fns {
                remap_extern_fn(ef);
            }
            for es in &mut eb.statics {
                remap_attrs(&mut es.attrs);
                r(&mut es.name);
                remap_tr(&mut es.ty, remap);
            }
        }
        TopItem::StaticAssert(_) => {}
    }
}

// ---------------------------------------------------------------------------
// Function Body AST (Pass 1.5, Arena-Allocated in WorkerScratch)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum UnOp {
    Neg,
    Not,
    BitNot,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    WrappingAdd,
    WrappingSub,
    WrappingMul,
    SaturatingAdd,
    SaturatingSub,
    SaturatingMul,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    Range,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AssignOp {
    Assign,
    AddAssign,
    SubAssign,
    MulAssign,
    DivAssign,
    RemAssign,
    WrappingAddAssign,
    WrappingSubAssign,
    WrappingMulAssign,
    SaturatingAddAssign,
    SaturatingSubAssign,
    SaturatingMulAssign,
    BitAndAssign,
    BitOrAssign,
    BitXorAssign,
    ShlAssign,
    ShrAssign,
}

#[derive(Clone, Debug)]
pub struct Expr {
    pub kind: ExprKind,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StructSpread {
    Default,
    Base(ExprId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CastKind {
    Normal,
    Wrap,
    Sat,
}

#[derive(Clone, Debug)]
pub enum ExprKind {
    Int(u64, LitSuffix),
    IntWide(u32, LitSuffix), // into `wide_ints`
    Float(f64, LitSuffix),
    Bool(bool),
    Char(u32),
    Byte(u8),
    Str(Span),
    Ident(SymId),
    Unary(UnOp, ExprId),
    Binary(BinOp, ExprId, ExprId),
    Call {
        callee: ExprId,
        args: IdRange, // into `call_args`
        spread: Option<StructSpread>,
    },
    /// Generic built-in container constructor: `Vec[T]()`, `Map[K, V]()`, `Table[T]()`, `Channel[T]()`.
    GenericInit {
        type_ref: TypeRefId,
        method: Option<SymId>,
        args: IdRange, // into `call_args`
    },
    /// Explicit parenthesized expression `(expr)` — forces `set` builder finalization (`items.fn.set.finalize`).
    Paren(ExprId),
    Field(ExprId, SymId),
    Index(ExprId, ExprId),
    /// Half-open or full slice range inside `[...]`: `[..hi]`, `[lo..]`, `[..]`.
    SliceRange {
        lo: Option<ExprId>,
        hi: Option<ExprId>,
    },
    Cast(ExprId, TypeRefId, CastKind),
    Try(ExprId),
    Coalesce(ExprId, ExprId),
    CoalesceBlock(ExprId, IdRange),
    Is {
        scrutinee: ExprId,
        pat: PatId,
    },
    Unsafe {
        body: IdRange,
    },
    With {
        is_mut: bool,
        expr: ExprId,
        alias: Option<SymId>,
        body: IdRange,
    },
    Spawn(ExprId),
    Tuple(IdRange), // into `expr_ids`
    /// Fixed-size array literal `[e1, e2, ...]`.
    ArrayLit(IdRange), // into `expr_ids`
    If {
        cond: ExprId,
        then_stmts: IdRange,
        else_stmts: IdRange,
        uniform_skip: bool,
    },
    Match {
        scrutinee: ExprId,
        arms: IdRange, // into `match_arms`
    },
}

#[derive(Clone, Copy, Debug)]
pub struct CallArg {
    pub name: Option<SymId>,
    pub mode: ParamMode,
    pub expr: ExprId,
    pub span: Span,
}

#[derive(Clone, Copy, Debug)]
pub struct MatchArm {
    pub pat: PatId,
    pub guard: Option<ExprId>,
    pub body: IdRange, // into `stmt_ids`
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct Pat {
    pub kind: PatKind,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum PatKind {
    Wildcard,
    Int(i64),
    IntRange(u32), // into `pat_int_ranges`
    Bool(bool),
    Str(Span),
    Ident(SymId),
    Qualified(SymId, SymId),
    Call(u32),      // into `pat_calls`: `(head, variant, sub_pats)`
    Tuple(IdRange), // `(p1, p2, ...)` into `pat_ids`
    Or(IdRange),    // into `pat_ids`
}

#[derive(Clone, Copy, Debug)]
pub struct MultiTarget {
    pub is_wildcard: bool,
    pub is_mut: bool,
    pub name: SymId,
    pub ty: Option<TypeRefId>,
    pub span: Span,
}

#[derive(Clone, Copy, Debug)]
pub struct StructFieldTarget {
    pub field: SymId,
    pub binding: SymId,
    pub is_mut: bool,
    pub is_wildcard: bool,
    pub span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ReduceOp {
    Sum,
    Prod,
    Min,
    Max,
    BitOr,
    BitAnd,
    Collect,
}

#[derive(Clone, Copy, Debug)]
pub struct ReductionSpec {
    pub op: ReduceOp,
    pub var: SymId,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub enum SetParam {
    Field {
        name: SymId,
        ty: TypeRefId,
        default_expr: ExprId,
        span: Span,
    },
    Spread {
        struct_name: SymId,
        has_parens: bool,
        has_default: bool,
        overrides: IdRange, // into `call_args`
        alias: Option<SymId>,
        span: Span,
    },
}

#[derive(Clone, Copy, Debug)]
pub struct ForLoopData {
    pub is_simd: bool,
    pub is_stream: bool,
    pub uniform_skip: bool,
    pub simd_width: u8,
    pub var: SymId,
    pub extra_vars: IdRange, // into `loop_vars` (empty for single-var loops)
    pub iter: ExprId,
    pub filter: Option<ExprId>,
    pub body: IdRange,
}

#[derive(Clone, Copy, Debug)]
pub struct ParLoopData {
    pub is_simd: bool,
    pub is_stream: bool,
    pub uniform_skip: bool,
    pub simd_width: u8,
    pub index_var: Option<SymId>,
    pub var_mut: bool,
    pub var: SymId,
    pub iter: ExprId,
    pub filter: Option<ExprId>,
    pub reductions: IdRange, // into `reductions`
    pub body: IdRange,
}

#[derive(Clone, Debug)]
pub struct Stmt {
    pub kind: StmtKind,
    pub span: Span,
    pub is_cold: bool,
    pub is_wrapping: bool,
}

#[derive(Clone, Debug)]
pub enum StmtKind {
    VarDecl {
        is_mut: bool,
        name: SymId,
        ty: Option<TypeRefId>,
        init: ExprId,
        align: Option<u32>,
    },
    Assign {
        op: AssignOp,
        target: ExprId,
        value: ExprId,
        is_stream: bool,
    },
    MultiAssign {
        targets: IdRange, // into `multi_targets`
        values: IdRange,  // into `expr_ids`
    },
    StructDestruct {
        pkg_alias: Option<SymId>,
        struct_name: SymId,
        targets: IdRange, // into `struct_targets`
        has_rest: bool,
        value: ExprId,
    },
    Return(IdRange), // 0, 1, or N values into `expr_ids`
    LoopInfinite {
        body: IdRange,
    },
    LoopCond {
        cond: ExprId,
        body: IdRange,
    },
    LoopFor(u32), // into `for_loops`
    ParLoop(u32), // into `par_loops`
    Parallel {
        body: IdRange,
    },
    With {
        is_mut: bool,
        expr: ExprId,
        alias: Option<SymId>,
        body: IdRange,
    },
    Unsafe {
        body: IdRange,
    },
    Profile {
        tag: Span,
        body: IdRange,
    },
    Defer(ExprId),
    Break,
    Continue,
    Expr(ExprId),
}

/// Parsed function body inside `WorkerScratch`.
#[derive(Clone, Copy, Debug, Default)]
pub struct ParsedBody {
    pub set_params: IdRange, // into `ast.set_params`
    pub stmts: IdRange,      // into `ast.stmt_ids`
}

/// Reusable arena storing all AST nodes for a single function body.
#[derive(Debug, Default)]
pub struct AstArena {
    pub exprs: Vec<Expr>,
    pub stmts: Vec<Stmt>,
    pub pats: Vec<Pat>,
    pub type_refs: Vec<TypeRef>,
    pub expr_ids: Vec<ExprId>,
    pub stmt_ids: Vec<StmtId>,
    pub pat_ids: Vec<PatId>,
    pub call_args: Vec<CallArg>,
    pub match_arms: Vec<MatchArm>,
    pub multi_targets: Vec<MultiTarget>,
    pub struct_targets: Vec<StructFieldTarget>,
    pub loop_vars: Vec<SymId>,
    pub reductions: Vec<ReductionSpec>,
    pub set_params: Vec<SetParam>,
    pub loop_requirements: Vec<(StmtId, u8)>,
    pub wide_ints: Vec<i128>,
    pub pat_int_ranges: Vec<(i128, Option<i128>)>,
    pub pat_calls: Vec<(SymId, Option<SymId>, IdRange)>,
    pub for_loops: Vec<ForLoopData>,
    pub par_loops: Vec<ParLoopData>,
    /// True iff any control-flow block expression (`If`, `Match`, `With`, `Unsafe`, `CoalesceBlock`)
    /// appears nested inside another expression (e.g. call arg, binary op, index).
    pub has_subexpr_control: bool,
}

pub const LOOP_REQ_NO_CALLS: u8 = 1 << 0;
pub const LOOP_REQ_NO_CHECKS: u8 = 1 << 1;
pub const LOOP_REQ_NO_SPILLS: u8 = 1 << 2;

impl AstArena {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.exprs.clear();
        self.stmts.clear();
        self.pats.clear();
        self.type_refs.clear();
        self.expr_ids.clear();
        self.stmt_ids.clear();
        self.pat_ids.clear();
        self.call_args.clear();
        self.match_arms.clear();
        self.multi_targets.clear();
        self.struct_targets.clear();
        self.loop_vars.clear();
        self.reductions.clear();
        self.set_params.clear();
        self.loop_requirements.clear();
        self.wide_ints.clear();
        self.pat_int_ranges.clear();
        self.pat_calls.clear();
        self.for_loops.clear();
        self.par_loops.clear();
        self.has_subexpr_control = false;
    }

    #[inline]
    pub fn alloc_expr(&mut self, kind: ExprKind, span: Span) -> ExprId {
        let id = ExprId(self.exprs.len() as u32);
        self.exprs.push(Expr { kind, span });
        id
    }

    #[inline]
    pub fn alloc_stmt(&mut self, kind: StmtKind, span: Span) -> StmtId {
        let id = StmtId(self.stmts.len() as u32);
        self.stmts.push(Stmt {
            kind,
            span,
            is_cold: false,
            is_wrapping: false,
        });
        id
    }

    #[inline]
    pub fn alloc_pat(&mut self, kind: PatKind, span: Span) -> PatId {
        let id = PatId(self.pats.len() as u32);
        self.pats.push(Pat { kind, span });
        id
    }

    #[inline]
    pub fn alloc_type_ref(&mut self, tr: TypeRef) -> TypeRefId {
        let id = TypeRefId(self.type_refs.len() as u32);
        self.type_refs.push(tr);
        id
    }

    pub fn push_expr_ids(&mut self, ids: &[ExprId]) -> IdRange {
        let start = self.expr_ids.len() as u32;
        self.expr_ids.extend_from_slice(ids);
        IdRange::new(start, ids.len() as u32)
    }

    pub fn push_stmt_ids(&mut self, ids: &[StmtId]) -> IdRange {
        let start = self.stmt_ids.len() as u32;
        self.stmt_ids.extend_from_slice(ids);
        IdRange::new(start, ids.len() as u32)
    }

    pub fn push_pat_ids(&mut self, ids: &[PatId]) -> IdRange {
        let start = self.pat_ids.len() as u32;
        self.pat_ids.extend_from_slice(ids);
        IdRange::new(start, ids.len() as u32)
    }

    pub fn push_call_args(&mut self, args: &[CallArg]) -> IdRange {
        let start = self.call_args.len() as u32;
        self.call_args.extend_from_slice(args);
        IdRange::new(start, args.len() as u32)
    }

    pub fn push_match_arms(&mut self, arms: &[MatchArm]) -> IdRange {
        let start = self.match_arms.len() as u32;
        self.match_arms.extend_from_slice(arms);
        IdRange::new(start, arms.len() as u32)
    }

    pub fn push_multi_targets(&mut self, targets: &[MultiTarget]) -> IdRange {
        let start = self.multi_targets.len() as u32;
        self.multi_targets.extend_from_slice(targets);
        IdRange::new(start, targets.len() as u32)
    }

    pub fn push_struct_targets(&mut self, targets: &[StructFieldTarget]) -> IdRange {
        let start = self.struct_targets.len() as u32;
        self.struct_targets.extend_from_slice(targets);
        IdRange::new(start, targets.len() as u32)
    }

    pub fn push_reductions(&mut self, reds: &[ReductionSpec]) -> IdRange {
        let start = self.reductions.len() as u32;
        self.reductions.extend_from_slice(reds);
        IdRange::new(start, reds.len() as u32)
    }

    pub fn push_set_params(&mut self, params: &[SetParam]) -> IdRange {
        let start = self.set_params.len() as u32;
        self.set_params.extend_from_slice(params);
        IdRange::new(start, params.len() as u32)
    }

    #[inline]
    pub fn expr(&self, id: ExprId) -> &Expr {
        &self.exprs[id.0 as usize]
    }

    #[inline]
    pub fn as_slice_range(&self, id: ExprId) -> Option<(Option<ExprId>, Option<ExprId>)> {
        match self.expr(id).kind {
            ExprKind::Binary(BinOp::Range, lo, hi) => Some((Some(lo), Some(hi))),
            ExprKind::SliceRange { lo, hi } => Some((lo, hi)),
            _ => None,
        }
    }

    #[inline]
    pub fn stmt(&self, id: StmtId) -> &Stmt {
        &self.stmts[id.0 as usize]
    }

    #[inline]
    pub fn pat(&self, id: PatId) -> &Pat {
        &self.pats[id.0 as usize]
    }

    #[inline]
    pub fn type_ref(&self, id: TypeRefId) -> &TypeRef {
        &self.type_refs[id.0 as usize]
    }
}

const _: () = {
    assert!(std::mem::size_of::<ExprKind>() <= 24);
    assert!(std::mem::size_of::<Expr>() <= 40);
    assert!(std::mem::size_of::<PatKind>() <= 16);
    assert!(std::mem::size_of::<Pat>() <= 32);
    assert!(std::mem::size_of::<StmtKind>() <= 28);
    assert!(std::mem::size_of::<Stmt>() <= 44);
    assert!(std::mem::size_of::<TypeRefKind>() <= 24);
    assert!(std::mem::size_of::<TypeRef>() <= 40);
};
