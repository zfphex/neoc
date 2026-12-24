//! Semantic analysis (`sema.rs`) — strictly implementing `spec/` Core v1 (Chapters 1–9):
//! - Pass 1 (`ProgramIndex`): immutable `TypeMeta` table, struct layouts (default reordered,
//!   `@repr(c)`, `@simd`), `enum` (implicit-tag & explicit-discriminant), `flags` bitmasks,
//!   `const` eval, `Table[T]` <=64 column flattening, `view` definitions, `set` param headers,
//!   `@drop`/`@with`/`@profile` hooks, and O(1) symbol maps.
//! - Pass 1.5 (`check_body`): type checking, UFCS, `set` chains, `match` exhaustiveness,
//!   affine ownership & drop flags, lexical borrow + `from` origin checking, `sys` masks,
//!   `parallel:` hazard checks, and `sandbox`/`native` profile enforcement.

use crate::ast::*;
use crate::config::CompileProfile;
use crate::diag::find_best_match;
use crate::lexer::Tokens;
use crate::parser::{ParserScratch, parse_body_with_scratch, parse_expr_span};
use crate::runtime::RuntimeFn;
use crate::span::{
    DiagBag, Diagnostic, FileId, Interner, LocalInterner, Span, SymId, SymInterner,
};
use rustc_hash::FxHashMap;

// ---------------------------------------------------------------------------
// Type System (`TypeId` & `TypeMeta`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TypeId(pub u32);

impl TypeId {
    pub const VOID: Self = Self(0);
    pub const BOOL: Self = Self(1);
    pub const I8: Self = Self(2);
    pub const I16: Self = Self(3);
    pub const I32: Self = Self(4);
    pub const I64: Self = Self(5);
    pub const U8: Self = Self(6);
    pub const U16: Self = Self(7);
    pub const U32: Self = Self(8);
    pub const U64: Self = Self(9);
    pub const F32: Self = Self(10);
    pub const F64: Self = Self(11);
    pub const STR: Self = Self(12);
    pub const REGION: Self = Self(13);
    pub const ERROR: Self = Self(14);
    pub const NEVER: Self = Self(15);
    pub const STRING: Self = Self(16);
    pub const ORDERING: Self = Self(17);
    pub const UTF8_ERROR: Self = Self(18);

    #[inline]
    pub const fn is_signed_int(self) -> bool {
        matches!(self, Self::I8 | Self::I16 | Self::I32 | Self::I64)
    }

    #[inline]
    pub const fn is_unsigned_int(self) -> bool {
        matches!(self, Self::U8 | Self::U16 | Self::U32 | Self::U64)
    }

    #[inline]
    pub const fn is_int(self) -> bool {
        self.is_signed_int() || self.is_unsigned_int()
    }

    #[inline]
    pub const fn is_float(self) -> bool {
        matches!(self, Self::F32 | Self::F64)
    }

    #[inline]
    pub const fn is_numeric(self) -> bool {
        self.is_int() || self.is_float()
    }

    /// `types.prim.widening`: lossless implicit numeric widening.
    pub const fn can_widen_to(self, target: Self) -> bool {
        if self.0 == target.0 {
            return true;
        }
        matches!(
            (self, target),
            (Self::I8, Self::I16 | Self::I32 | Self::I64)
                | (Self::I16, Self::I32 | Self::I64)
                | (Self::I32, Self::I64)
                | (Self::U8, Self::U16 | Self::U32 | Self::U64)
                | (Self::U16, Self::U32 | Self::U64)
                | (Self::U32, Self::U64)
                | (Self::F32, Self::F64)
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ConstVal {
    Int(i64),
    Float(f64),
    Bool(bool),
    /// Raw string literal span in `full_src` (`Span::DUMMY` denotes empty `""`).
    Str(Span),
    /// Index into `ProgramIndex::const_aggregates` (fields in `StructMeta.fields` order, or `[T, N]` elements).
    Aggregate(u32),
}

#[derive(Clone, Debug)]
pub struct TypeMeta {
    pub name: SymId,
    pub size: u32,
    pub align: u32,
    pub is_copy: bool,
    pub kind: TypeKind,
}

#[derive(Clone, Debug)]
pub enum TypeKind {
    Primitive,
    Region,
    String,
    Struct(StructMeta),
    Enum(EnumMeta),
    Flags(FlagsMeta),
    View(ViewMeta),
    Slice { elem: TypeId, is_mut: bool },
    Array { elem: TypeId, len: u32 },
    Distinct { underlying: TypeId, is_simd: bool },
    /// Built-in SIMD lane predicate mask `Mask[N]` (`types.simd.mask`).
    Mask(u8),
    /// Lazy compile-time column predicate over a `Table[T]` or `View` (`table.col == val`).
    ColMask { owner_ty: TypeId, is_view: bool },
    /// Structural register-resident SIMD vector of `len` scalar lanes (used by `Soa[T, N]` channels).
    SimdVec { elem: TypeId, len: u8 },
    /// Built-in stack/register-resident Structure-of-Arrays block `Soa[T, N]` (`types.simd.soa`).
    Soa { elem: TypeId, len: u8 },
    /// Statically verified memory cursor for `asm <target>.<name>` kernels (`slice.cursor()`).
    Cursor { elem: TypeId, is_mut: bool },
    /// Register-resident SSA vector (`V128` / `V256`) inside `asm <target>.<name>` kernels.
    AsmVec(crate::ir::IrType),
    Vec(TypeId),
    Table(TableMeta),
    Map(TypeId, TypeId),
    Option(TypeId),
    Result(TypeId, TypeId),
    Handle(TypeId),
    RowId(TypeId),
    Task(TypeId),
    Atomic(TypeId),
    RingTx(TypeId),
    RingRx(TypeId),
    TripleWriter(TypeId),
    TripleReader(TypeId),
    Ordering,
    Utf8Error,
    Ptr(TypeId),
    GpuPtr { elem: TypeId, is_rw: bool },
    GpuSlice { elem: TypeId, is_rw: bool },
    GpuBuffer(TypeId),
    Tuple(Vec<TypeId>),
    FnPtr(FnPtrMeta),
    Error,
    Never,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct FnPtrMeta {
    pub params: Vec<(ParamMode, TypeId)>,
    pub ret: TypeId,
    pub is_extern: bool,
}

#[derive(Clone, Debug)]
pub struct StructFieldMeta {
    pub name: SymId,
    pub ty: TypeId,
    pub offset: u32,
    pub decl_index: u32,
    pub is_packed: bool,
    pub default_val: Option<ConstVal>,
    pub default_span: Option<Span>,
}

#[derive(Clone, Copy, Debug)]
pub struct StructOpBinding {
    pub op: AttrOp,
    pub is_unary: bool,
    pub rhs_ty: TypeId,
    pub ret_ty: TypeId,
    pub fn_id: FnId,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct StructMeta {
    pub fields: Vec<StructFieldMeta>,
    pub repr_c: bool,
    pub is_simd: bool,
    pub is_swizzle: bool,
    pub simd_lane: Option<TypeId>,
    pub simd_lanes: u8,
    pub drop_fn: Option<FnId>,
    pub ops: Vec<StructOpBinding>,
}

#[derive(Clone, Debug)]
pub struct EnumVariantMeta {
    pub name: SymId,
    pub tag: i64,
    pub payload: Vec<TypeId>,
    pub payload_offsets: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct EnumMeta {
    pub repr_ty: TypeId,
    pub option_ty: TypeId,
    pub has_explicit_discriminants: bool,
    pub has_payload: bool,
    pub payload_offset: u32,
    pub variants: Vec<EnumVariantMeta>,
}

#[derive(Clone, Debug)]
pub struct FlagsMeta {
    pub repr_ty: TypeId,
    pub variants: Vec<(SymId, i64)>,
}

#[derive(Clone, Debug)]
pub struct FlatCol {
    pub path: Vec<SymId>,
    pub ty: TypeId,
    pub struct_offset: u32,
    pub elem_size: u32,
}

#[derive(Clone, Debug)]
pub struct TableMeta {
    pub row_ty: TypeId,
    pub cols: Vec<FlatCol>,
}

#[derive(Clone, Debug)]
pub struct ViewColMeta {
    pub path: Vec<SymId>,
    pub ty: TypeId,
    pub is_mut: bool,
    pub group_ty: Option<TypeId>,
    pub struct_offset: u32,
}

#[derive(Clone, Debug)]
pub struct ViewMeta {
    pub columns: Vec<ViewColMeta>,
}

impl ViewMeta {
    #[inline]
    pub fn has_mut(&self) -> bool {
        self.columns.iter().any(|c| c.is_mut)
    }
}

// ---------------------------------------------------------------------------
// Pass 1 Immutable ProgramIndex
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct FnId(pub u32);

#[derive(Clone, Debug)]
pub struct ParamSig {
    pub mode: ParamMode,
    pub name: SymId,
    pub ty: TypeId,
    pub span: Span,
}

#[derive(Clone, Debug)]
pub struct SetFieldSig {
    pub name: SymId,
    pub ty: TypeId,
    pub default_val: ConstVal,
    pub spread_alias: Option<SymId>,
    pub spread_struct: Option<TypeId>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuStage {
    Helper,
    Compute([u16; 3]),
    Vertex,
    Fragment,
}

#[derive(Clone, Debug)]
pub enum CompiledShader {
    Msl(String),
    Spirv(Vec<u8>),
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CodegenContracts {
    pub assert_no_calls: bool,
    pub assert_no_spills: bool,
    pub assert_no_checks: bool,
    pub assert_no_tail: bool,
    pub max_bytes: Option<u32>,
    pub max_live_gp: Option<u32>,
    pub max_live_vec: Option<u32>,
    pub is_cold: bool,
}

impl CodegenContracts {
    #[inline]
    pub const fn needs_inspect(self) -> bool {
        self.assert_no_calls
            || self.assert_no_spills
            || self.assert_no_checks
            || self.assert_no_tail
            || self.max_bytes.is_some()
            || self.max_live_gp.is_some()
            || self.max_live_vec.is_some()
    }

    #[inline]
    pub const fn needs_meta(self) -> bool {
        self.assert_no_spills
            || self.assert_no_checks
            || self.assert_no_tail
            || self.max_live_gp.is_some()
            || self.max_live_vec.is_some()
    }
}

#[derive(Clone, Debug)]
pub struct FnSig {
    pub id: FnId,
    pub kind: crate::ast::FnKind,
    pub owner_type: Option<TypeId>,
    pub name: SymId,
    pub params: Vec<ParamSig>,
    pub set_fields: Vec<SetFieldSig>,
    pub ret_ty: TypeId,
    pub origin_params: Vec<u32>,
    pub is_extern: bool,
    pub is_c_abi: bool,
    pub is_inline_always: bool,
    pub is_wrapping: bool,
    pub is_offthread: bool,
    pub requires_offthread: bool,
    pub requires_with: bool,
    pub scope_exit_fn: Option<FnId>,
    pub profile_tag: Option<String>,
    pub test_name: Option<String>,
    pub bench_name: Option<String>,
    pub bench_iters: Option<u64>,
    pub contracts: CodegenContracts,
    pub gpu_stage: Option<GpuStage>,
    pub allow_set_collision: bool,
    pub allow_unused: bool,
    pub header_span: Span,
    pub body_span: Span,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct PackageId(pub u32);

impl PackageId {
    pub const GLOBAL: Self = Self(u32::MAX);
}

#[derive(Debug)]
pub struct ProgramIndex {
    pub interner: Interner,
    pub types: Vec<TypeMeta>,
    pub type_by_name: FxHashMap<SymId, TypeId>,
    pub consts: FxHashMap<SymId, (TypeId, ConstVal)>,
    pub const_aggregates: Vec<Vec<ConstVal>>,
    pub fns: Vec<FnSig>,
    pub fn_by_name: FxHashMap<SymId, FnId>,
    pub method_by_key: FxHashMap<(TypeId, SymId), FnId>,
    /// Target-namespaced structured-asm functions (`asm arm64.foo`, `asm avx2.foo`, `asm x86_64.foo`).
    pub asm_by_target_name: FxHashMap<(crate::ast::AsmTarget, SymId), FnId>,
    /// Mapping from `kernel <name>` `FnId` to its registered `(AsmTarget, asm_fn_id)` specializations.
    pub kernel_impls: FxHashMap<FnId, Vec<(crate::ast::AsmTarget, FnId)>>,
    /// Multi-package Go-style import tables (`items.use.package`, `items.use.forms`).
    pub multi_package: bool,
    pub file_pkgs: Vec<PackageId>,
    pub std_files: Vec<bool>,
    pub file_names: Vec<String>,
    pub file_line_starts: Vec<Vec<u32>>,
    pub file_import_entries: Vec<(SymId, PackageId)>,
    pub file_import_ranges: Vec<(u32, u32)>,
    pub type_pkgs: Vec<PackageId>,
    pub pkg_types: FxHashMap<(PackageId, SymId), TypeId>,
    pub pkg_fns: FxHashMap<(PackageId, SymId), FnId>,
    pub pkg_consts: FxHashMap<(PackageId, SymId), (TypeId, ConstVal)>,
    /// Dense O(1) lookup tables indexed by `SymId.0` (`u32::MAX` = absent), built at end of Pass 1.
    type_by_sym: Vec<u32>,
    fn_by_sym: Vec<u32>,
    /// Precomputed `BorrowPresence` (mut_only = false) indexed by global `TypeId.0`.
    borrow_presence: Vec<u8>,
    pub entry_fn: Option<FnId>,
    pub test_fns: Vec<(FnId, String)>,
    pub bench_fns: Vec<(FnId, String)>,
    pub has_gpu_fns: bool,
    pub gpu_shaders: Vec<(FnId, CompiledShader)>,
    pub profile: CompileProfile,
    /// Target hardware SIMD vector width in bytes (`16`, `32`, or `64`).
    pub target_simd_bytes: u32,
    /// Composite type deduplication cache (Option[T], Result[T,E], Slice[T], etc.).
    composite_cache: FxHashMap<CompositeKey, TypeId>,
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
enum CompositeKey {
    Slice(TypeId, bool),
    Array(TypeId, u32),
    Vec(TypeId),
    Table(TypeId),
    Map(TypeId, TypeId),
    Option(TypeId),
    Result(TypeId, TypeId),
    Handle(TypeId),
    RowId(TypeId),
    Task(TypeId),
    Atomic(TypeId),
    RingTx(TypeId),
    RingRx(TypeId),
    TripleWriter(TypeId),
    TripleReader(TypeId),
    FnPtr(FnPtrMeta),
    Ptr(TypeId),
    GpuPtr(TypeId, bool),
    GpuSlice(TypeId, bool),
    GpuBuffer(TypeId),
    Mask(u8),
    SimdVec(TypeId, u8),
    Soa(TypeId, u8),
}

impl ProgramIndex {
    pub fn new(mut interner: Interner, profile: CompileProfile, target_simd_bytes: u32) -> Self {
        let mut types = Vec::with_capacity(64);
        let mut type_by_name = FxHashMap::default();
        let target_simd_bytes = target_simd_bytes.max(16);

        let builtins: [(&str, u32, u32, bool, TypeKind); 19] = [
            ("void", 0, 1, true, TypeKind::Primitive),
            ("bool", 1, 1, true, TypeKind::Primitive),
            ("i8", 1, 1, true, TypeKind::Primitive),
            ("i16", 2, 2, true, TypeKind::Primitive),
            ("i32", 4, 4, true, TypeKind::Primitive),
            ("i64", 8, 8, true, TypeKind::Primitive),
            ("u8", 1, 1, true, TypeKind::Primitive),
            ("u16", 2, 2, true, TypeKind::Primitive),
            ("u32", 4, 4, true, TypeKind::Primitive),
            ("u64", 8, 8, true, TypeKind::Primitive),
            ("f32", 4, 4, true, TypeKind::Primitive),
            ("f64", 8, 8, true, TypeKind::Primitive),
            ("str", 16, 8, true, TypeKind::Primitive),
            ("Region", 8, 8, false, TypeKind::Region),
            ("<error>", 0, 1, true, TypeKind::Error),
            ("<never>", 0, 1, true, TypeKind::Never),
            ("String", 24, 8, false, TypeKind::String),
            ("Ordering", 1, 1, true, TypeKind::Ordering),
            ("Utf8Error", 4, 4, true, TypeKind::Utf8Error),
        ];

        for (i, (name, size, align, is_copy, kind)) in builtins.into_iter().enumerate() {
            let sym = interner.intern(name);
            types.push(TypeMeta {
                name: sym,
                size,
                align,
                is_copy,
                kind,
            });
            if i != 14 && i != 15 {
                type_by_name.insert(sym, TypeId(i as u32));
            }
        }

        let mut consts = FxHashMap::default();
        let sym_simd_bytes = interner.intern("TARGET_SIMD_BYTES");
        consts.insert(sym_simd_bytes, (TypeId::U32, ConstVal::Int(target_simd_bytes as i64)));

        let type_pkgs = vec![PackageId::GLOBAL; types.len()];

        Self {
            interner,
            types,
            type_by_name,
            consts,
            const_aggregates: Vec::new(),
            fns: Vec::new(),
            fn_by_name: FxHashMap::default(),
            method_by_key: FxHashMap::default(),
            asm_by_target_name: FxHashMap::default(),
            kernel_impls: FxHashMap::default(),
            multi_package: false,
            file_pkgs: Vec::new(),
            std_files: Vec::new(),
            file_names: Vec::new(),
            file_line_starts: Vec::new(),
            file_import_entries: Vec::new(),
            file_import_ranges: Vec::new(),
            type_pkgs,
            pkg_types: FxHashMap::default(),
            pkg_fns: FxHashMap::default(),
            pkg_consts: FxHashMap::default(),
            type_by_sym: Vec::new(),
            fn_by_sym: Vec::new(),
            borrow_presence: Vec::new(),
            entry_fn: None,
            test_fns: Vec::new(),
            bench_fns: Vec::new(),
            has_gpu_fns: false,
            gpu_shaders: Vec::new(),
            profile,
            target_simd_bytes,
            composite_cache: FxHashMap::default(),
        }
    }

    /// Resolves a `kernel <name>` `FnId` to the best matching `asm <target>.<name>`
    /// for `(arch, enable_avx2)`, falling back to `kernel_fid` if none is defined.
    pub fn resolve_kernel_target(
        &self,
        kernel_fid: FnId,
        arch: crate::config::TargetArch,
        enable_avx2: bool,
    ) -> FnId {
        let Some(impls) = self.kernel_impls.get(&kernel_fid) else {
            return kernel_fid;
        };
        let find = |t: crate::ast::AsmTarget| impls.iter().find(|&&(it, _)| it == t).map(|&(_, f)| f);
        match arch {
            crate::config::TargetArch::AArch64 => find(crate::ast::AsmTarget::Arm64).unwrap_or(kernel_fid),
            crate::config::TargetArch::X86_64 => {
                if enable_avx2 {
                    if let Some(f) = find(crate::ast::AsmTarget::Avx2) {
                        return f;
                    }
                }
                find(crate::ast::AsmTarget::X64).unwrap_or(kernel_fid)
            }
        }
    }

    /// Returns `(lane_scalar_ty, lane_count)` if `ty` is a `@simd` struct or `@simd` distinct array.
    pub fn simd_shape(&self, ty: TypeId) -> Option<(TypeId, u8)> {
        match &self.type_meta(ty).kind {
            TypeKind::Struct(sm) if sm.is_simd && sm.simd_lane.is_some() => {
                Some((sm.simd_lane.unwrap(), sm.simd_lanes))
            }
            TypeKind::Distinct {
                underlying,
                is_simd: true,
            } => match self.type_meta(*underlying).kind {
                TypeKind::Array { elem, len } if elem.is_numeric() && len >= 2 && len <= 64 => {
                    Some((elem, len as u8))
                }
                _ => None,
            },
            TypeKind::SimdVec { elem, len } => Some((*elem, *len)),
            _ => None,
        }
    }

    /// Returns the exact hardware vector register count for a `@simd` type on the active target.
    pub fn simd_registers(&self, ty: TypeId) -> Option<u32> {
        self.simd_shape(ty)?;
        let sz = self.type_meta(ty).size;
        let w = self.target_simd_bytes.max(16);
        Some(sz.div_ceil(w).max(1))
    }

    /// Configures multi-package Go-style import tables before calling `register_items_multi`.
    pub fn configure_packages(
        &mut self,
        file_pkgs: Vec<PackageId>,
        file_imports: &[Vec<(SymId, PackageId)>],
    ) {
        self.multi_package = true;
        self.file_pkgs = file_pkgs;
        let total: usize = file_imports.iter().map(|v| v.len()).sum();
        self.file_import_entries.clear();
        self.file_import_entries.reserve(total);
        self.file_import_ranges.clear();
        self.file_import_ranges.reserve(file_imports.len());
        for entries in file_imports {
            let start = self.file_import_entries.len() as u32;
            self.file_import_entries.extend_from_slice(entries);
            self.file_import_ranges.push((start, entries.len() as u32));
        }
        self.pkg_types.clear();
        self.pkg_fns.clear();
        self.pkg_consts.clear();
    }

    #[inline]
    pub fn is_std_file(&self, f: FileId) -> bool {
        self.std_files.get(f.0 as usize).copied().unwrap_or(false)
    }

    #[inline]
    pub fn file_pkg(&self, f: FileId) -> PackageId {
        self.file_pkgs
            .get(f.0 as usize)
            .copied()
            .unwrap_or(PackageId(0))
    }

    #[inline]
    pub fn type_pkg(&self, tid: TypeId) -> Option<PackageId> {
        self.type_pkgs
            .get(tid.0 as usize)
            .copied()
            .filter(|&p| p != PackageId::GLOBAL)
    }

    #[inline]
    pub fn resolve_import(&self, f: FileId, alias: SymId) -> Option<PackageId> {
        let &(start, len) = self.file_import_ranges.get(f.0 as usize)?;
        let slice = &self.file_import_entries[start as usize..(start + len) as usize];
        for &(a, pid) in slice {
            if a == alias {
                return Some(pid);
            }
        }
        None
    }

    pub(crate) fn reinterpret_target(&self, ast: &AstArena, target: ExprId) -> Option<TypeId> {
        let file = ast.expr(target).span.file;
        match ast.expr(target).kind {
            ExprKind::Ident(sym) => self.resolve_type_in_file(file, sym),
            ExprKind::Field(pkg, sym) => match ast.expr(pkg).kind {
                ExprKind::Ident(alias) => self.resolve_qualified_type(file, alias, sym),
                _ => None,
            },
            _ => None,
        }
    }

    pub fn resolve_type_in_file(&self, f: FileId, sym: SymId) -> Option<TypeId> {
        if !self.multi_package {
            return self.get_type_fast(sym);
        }
        let pkg = self.file_pkg(f);
        if let Some(&tid) = self.pkg_types.get(&(pkg, sym)) {
            return Some(tid);
        }
        // Built-in types (`i32`, `str`, `String`, `Region`, etc.) are always visible.
        self.type_by_name
            .get(&sym)
            .copied()
            .filter(|t| t.0 <= TypeId::UTF8_ERROR.0)
    }

    pub fn resolve_qualified_type(
        &self,
        f: FileId,
        pkg_alias: SymId,
        ty_sym: SymId,
    ) -> Option<TypeId> {
        let pkg = self.resolve_import(f, pkg_alias)?;
        self.pkg_types.get(&(pkg, ty_sym)).copied()
    }

    pub fn resolve_fn_in_file(&self, f: FileId, sym: SymId) -> Option<FnId> {
        if !self.multi_package {
            return self.get_fn_fast(sym);
        }
        let pkg = self.file_pkg(f);
        self.pkg_fns.get(&(pkg, sym)).copied()
    }

    pub fn resolve_qualified_fn(
        &self,
        f: FileId,
        pkg_alias: SymId,
        fn_sym: SymId,
    ) -> Option<FnId> {
        let pkg = self.resolve_import(f, pkg_alias)?;
        self.pkg_fns.get(&(pkg, fn_sym)).copied()
    }

    pub fn resolve_const_in_file(&self, f: FileId, sym: SymId) -> Option<(TypeId, ConstVal)> {
        if !self.multi_package {
            return self.consts.get(&sym).copied();
        }
        let pkg = self.file_pkg(f);
        self.pkg_consts.get(&(pkg, sym)).copied()
    }

    pub fn resolve_qualified_const(
        &self,
        f: FileId,
        pkg_alias: SymId,
        c_sym: SymId,
    ) -> Option<(TypeId, ConstVal)> {
        let pkg = self.resolve_import(f, pkg_alias)?;
        self.pkg_consts.get(&(pkg, c_sym)).copied()
    }

    #[inline]
    pub fn lookup_type_by_str(&self, name: &str) -> Option<TypeId> {
        let sym = self.interner.lookup(name)?;
        if let Some(tid) = self.get_type_fast(sym) {
            return Some(tid);
        }
        if self.multi_package {
            for (&(_, s), &tid) in &self.pkg_types {
                if s == sym {
                    return Some(tid);
                }
            }
        }
        None
    }

    #[inline]
    pub fn get_type_fast(&self, sym: SymId) -> Option<TypeId> {
        let idx = sym.0 as usize;
        if !self.type_by_sym.is_empty() {
            if idx < self.type_by_sym.len() {
                let v = self.type_by_sym[idx];
                return if v != u32::MAX {
                    Some(TypeId(v))
                } else {
                    None
                };
            }
            return None;
        }
        self.type_by_name.get(&sym).copied()
    }

    #[inline]
    pub fn get_fn_fast(&self, sym: SymId) -> Option<FnId> {
        let idx = sym.0 as usize;
        if !self.fn_by_sym.is_empty() {
            if idx < self.fn_by_sym.len() {
                let v = self.fn_by_sym[idx];
                return if v != u32::MAX {
                    Some(FnId(v))
                } else {
                    None
                };
            }
            return None;
        }
        self.fn_by_name.get(&sym).copied()
    }

    #[inline]
    pub fn get_method_fast(&self, ty: TypeId, sym: SymId) -> Option<FnId> {
        if self.method_by_key.is_empty() {
            return None;
        }
        self.method_by_key.get(&(ty, sym)).copied()
    }

    #[inline]
    pub fn type_meta(&self, id: TypeId) -> &TypeMeta {
        &self.types[id.0 as usize]
    }

    /// Formats a `TypeId` as a human-readable Neolang type name (e.g. `i32`, `mut [f32]`, `Option[Player]`).
    pub fn format_type(&self, typed: Option<&TypedBody>, tid: TypeId) -> String {
        let meta = match typed {
            Some(tb) => tb.type_meta(self, tid),
            None => {
                if (tid.0 as usize) < self.types.len() {
                    self.type_meta(tid)
                } else {
                    return "<unknown>".to_string();
                }
            }
        };
        match &meta.kind {
            TypeKind::Primitive
            | TypeKind::Region
            | TypeKind::String
            | TypeKind::Ordering
            | TypeKind::Utf8Error
            | TypeKind::Struct(_)
            | TypeKind::Enum(_)
            | TypeKind::Flags(_)
            | TypeKind::Distinct { .. }
            | TypeKind::View(_) => self.interner.resolve(meta.name).to_string(),
            TypeKind::Array { elem, len } => {
                format!("[{}, {}]", self.format_type(typed, *elem), len)
            }
            TypeKind::Slice { elem, is_mut } => {
                if *is_mut {
                    format!("mut [{}]", self.format_type(typed, *elem))
                } else {
                    format!("[{}]", self.format_type(typed, *elem))
                }
            }
            TypeKind::Vec(e) => format!("Vec[{}]", self.format_type(typed, *e)),
            TypeKind::Table(tm) => format!("Table[{}]", self.format_type(typed, tm.row_ty)),
            TypeKind::Map(k, v) => format!(
                "Map[{}, {}]",
                self.format_type(typed, *k),
                self.format_type(typed, *v)
            ),
            TypeKind::Option(e) => format!("Option[{}]", self.format_type(typed, *e)),
            TypeKind::Result(ok, err) => format!(
                "Result[{}, {}]",
                self.format_type(typed, *ok),
                self.format_type(typed, *err)
            ),
            TypeKind::Handle(e) => format!("Handle[{}]", self.format_type(typed, *e)),
            TypeKind::RowId(e) => format!("RowId[{}]", self.format_type(typed, *e)),
            TypeKind::Mask(n) => format!("Mask[{n}]"),
            TypeKind::ColMask { owner_ty, .. } => {
                format!("ColMask[{}]", self.format_type(typed, *owner_ty))
            }
            TypeKind::SimdVec { elem, len } => {
                format!("@simd [{}, {len}]", self.format_type(typed, *elem))
            }
            TypeKind::Soa { elem, len } => {
                format!("Soa[{}, {len}]", self.format_type(typed, *elem))
            }
            TypeKind::Cursor { elem, is_mut } => {
                let m = if *is_mut { "mut " } else { "" };
                format!("{m}Cursor[{}]", self.format_type(typed, *elem))
            }
            TypeKind::AsmVec(it) => format!("{it:?}"),
            TypeKind::Task(e) => format!("Task[{}]", self.format_type(typed, *e)),
            TypeKind::Atomic(e) => format!("Atomic[{}]", self.format_type(typed, *e)),
            TypeKind::RingTx(e) => format!("RingTx[{}]", self.format_type(typed, *e)),
            TypeKind::RingRx(e) => format!("RingRx[{}]", self.format_type(typed, *e)),
            TypeKind::TripleWriter(c) => format!("TripleWriter[{}]", self.format_type(typed, *c)),
            TypeKind::TripleReader(c) => format!("TripleReader[{}]", self.format_type(typed, *c)),
            TypeKind::Ptr(e) => format!("Ptr[{}]", self.format_type(typed, *e)),
            TypeKind::GpuPtr { elem, is_rw } => {
                if *is_rw {
                    format!("GpuRw[{}]", self.format_type(typed, *elem))
                } else {
                    format!("Gpu[{}]", self.format_type(typed, *elem))
                }
            }
            TypeKind::GpuSlice { elem, is_rw } => {
                if *is_rw {
                    format!("GpuSliceRw[{}]", self.format_type(typed, *elem))
                } else {
                    format!("GpuSlice[{}]", self.format_type(typed, *elem))
                }
            }
            TypeKind::GpuBuffer(e) => format!("GpuBuffer[{}]", self.format_type(typed, *e)),
            TypeKind::FnPtr(fp) => {
                let prefix = if fp.is_extern { "extern fn(" } else { "fn(" };
                let params: Vec<String> = fp
                    .params
                    .iter()
                    .map(|(m, t)| {
                        let ts = self.format_type(typed, *t);
                        match m {
                            ParamMode::Borrow => ts,
                            ParamMode::Mut => format!("mut {ts}"),
                            ParamMode::Own => format!("own {ts}"),
                        }
                    })
                    .collect();
                if fp.ret == TypeId::VOID {
                    format!("{prefix}{})", params.join(", "))
                } else {
                    format!(
                        "{prefix}{}) -> {}",
                        params.join(", "),
                        self.format_type(typed, fp.ret)
                    )
                }
            }
            TypeKind::Tuple(elems) => {
                let parts: Vec<String> = elems
                    .iter()
                    .map(|&e| self.format_type(typed, e))
                    .collect();
                format!("({})", parts.join(", "))
            }
            TypeKind::Error => "<error>".to_string(),
            TypeKind::Never => "!".to_string(),
        }
    }

    /// Dynamically formats the signature of a built-in container/method `ResolvedCall`
    /// from its resolved `TypeId`s. Shared as the single source of truth by both
    /// compiler diagnostics and LSP hover.
    pub fn format_resolved_call_sig(
        &self,
        typed: &TypedBody,
        call: ResolvedCall,
    ) -> Option<String> {
        let fmt = |tid: TypeId| self.format_type(Some(typed), tid);
        match call {
            ResolvedCall::VecMethod { elem_ty, op, .. } => {
                let t = fmt(elem_ty);
                Some(match op {
                    VecOp::Push => format!("fn Vec[{t}].push(mut self, val: {t})"),
                    VecOp::Pop => format!("fn Vec[{t}].pop(mut self) -> Option[{t}]"),
                    VecOp::Insert => format!("fn Vec[{t}].insert(mut self, idx: u64, val: {t})"),
                    VecOp::Remove => format!("fn Vec[{t}].remove(mut self, idx: u64) -> {t}"),
                    VecOp::SwapRemove => format!("fn Vec[{t}].swap_remove(mut self, idx: u64) -> {t}"),
                    VecOp::Retain => format!("fn Vec[{t}].retain(mut self, pred: fn({t}) -> bool)"),
                    VecOp::RemoveFirst => format!("fn Vec[{t}].remove_first(mut self, pred: fn({t}) -> bool) -> bool"),
                    VecOp::IndexOf => format!("fn Vec[{t}].index_of(self, val: {t}) -> Option[u64]"),
                    VecOp::Contains => format!("fn Vec[{t}].contains(self, val: {t}) -> bool"),
                    VecOp::Position => format!("fn Vec[{t}].position(self, pred: fn({t}) -> bool) -> Option[u64]"),
                    VecOp::Any => format!("fn Vec[{t}].any(self, pred: fn({t}) -> bool) -> bool"),
                    VecOp::All => format!("fn Vec[{t}].all(self, pred: fn({t}) -> bool) -> bool"),
                    VecOp::Count => format!("fn Vec[{t}].count(self, pred: fn({t}) -> bool) -> u64"),
                    VecOp::Find => format!("fn Vec[{t}].find(self, pred: fn({t}) -> bool) -> Option[{t}]"),
                    VecOp::Len => format!("fn Vec[{t}].len(self) -> u64"),
                    VecOp::Clear => format!("fn Vec[{t}].clear(mut self)"),
                    VecOp::Reserve => format!("fn Vec[{t}].reserve(mut self, cap: u64)"),
                    VecOp::Resize => format!("fn Vec[{t}].resize(mut self, len: u64, val: {t})"),
                    VecOp::SortBy => format!("fn Vec[{t}].sort_by(mut self, cmp: fn({t}, {t}) -> bool)"),
                    VecOp::Sort => format!("fn Vec[{t}].sort(mut self)"),
                    VecOp::SortByKey(kt) => {
                        let k = fmt(kt);
                        format!("fn Vec[{t}].sort_by_key(mut self, key_fn: fn({t}) -> {k})")
                    }
                    VecOp::AsSlice => format!("fn Vec[{t}].as_mut_slice(mut self) -> mut [{t}]"),
                    VecOp::AsPtr => format!("fn Vec[{t}].as_ptr(self) -> Ptr[{t}]"),
                    VecOp::AsMutPtr => format!("fn Vec[{t}].as_mut_ptr(mut self) -> Ptr[{t}]"),
                    VecOp::GetUnchecked => format!("fn Vec[{t}].get_unchecked(self, idx: u64) -> {t}"),
                    VecOp::SetUnchecked => format!("fn Vec[{t}].set_unchecked(mut self, idx: u64, val: {t})"),
                })
            }
            ResolvedCall::MapMethod {
                key_ty, val_ty, op, ..
            } => {
                let k = fmt(key_ty);
                let v = fmt(val_ty);
                Some(match op {
                    MapOp::Insert => format!("fn Map[{k}, {v}].insert(mut self, key: {k}, val: {v})"),
                    MapOp::Get => format!("fn Map[{k}, {v}].get(self, key: {k}) -> Option[{v}]"),
                    MapOp::Contains => format!("fn Map[{k}, {v}].contains(self, key: {k}) -> bool"),
                    MapOp::Remove => format!("fn Map[{k}, {v}].remove(mut self, key: {k}) -> bool"),
                    MapOp::Len => format!("fn Map[{k}, {v}].len(self) -> u64"),
                })
            }
            ResolvedCall::StringMethod { op, .. } | ResolvedCall::StringStatic(op) => Some(match op {
                StringOp::New => "fn String.new() -> String".to_string(),
                StringOp::WithCapacity => "fn String.with_capacity(cap: u64) -> String".to_string(),
                StringOp::FromStr => "fn String.from(s: str) -> String".to_string(),
                StringOp::FromUtf8 => "fn String.from_utf8(own bytes: Vec[u8]) -> Result[String, Utf8Error]".to_string(),
                StringOp::Len => "fn String.len(self) -> u64".to_string(),
                StringOp::Cap => "fn String.cap(self) -> u64".to_string(),
                StringOp::IsEmpty => "fn String.is_empty(self) -> bool".to_string(),
                StringOp::PushStr => "fn String.push_str(mut self, s: str)".to_string(),
                StringOp::Push => "fn String.push(mut self, b: u8)".to_string(),
                StringOp::Pop => "fn String.pop(mut self) -> Option[u8]".to_string(),
                StringOp::Truncate => "fn String.truncate(mut self, new_len: u64)".to_string(),
                StringOp::PushFmt => {
                    "fn String.push_fmt(mut self, template: str, args...)".to_string()
                }
                StringOp::Reserve => "fn String.reserve(mut self, cap: u64)".to_string(),
                StringOp::Clear => "fn String.clear(mut self)".to_string(),
                StringOp::AsStr => "fn String.as_str(self) -> str".to_string(),
                StringOp::AsBytes => "fn String.as_bytes(self) -> [u8]".to_string(),
                StringOp::IntoBytes => "fn String.into_bytes(own self) -> Vec[u8]".to_string(),
            }),
            ResolvedCall::StrMethod { op, .. } => Some(match op {
                StrOp::Hash => "fn str.hash(self) -> u64".to_string(),
                StrOp::CmpIgnoreAsciiCase => {
                    "fn str.cmp_ignore_ascii_case(self, other: str) -> i32".to_string()
                }
                StrOp::EqIgnoreAsciiCase => {
                    "fn str.eq_ignore_ascii_case(self, other: str) -> bool".to_string()
                }
            }),
            ResolvedCall::AsciiMethod { op, .. } => Some(match op {
                AsciiOp::ToAsciiLower => "fn u8.to_ascii_lower(self) -> u8".to_string(),
                AsciiOp::ToAsciiUpper => "fn u8.to_ascii_upper(self) -> u8".to_string(),
            }),
            ResolvedCall::RegionMethod { op, .. } => Some(match op {
                RegionOp::Checkpoint => "fn Region.checkpoint(self) -> u64".to_string(),
                RegionOp::Format => {
                    "fn Region.format(self, template: str, args...) -> str".to_string()
                }
                RegionOp::Alloc(et) => {
                    let t = fmt(et);
                    format!("fn Region.alloc[{t}](self, len: u64) -> mut [{t}]")
                }
            }),
            ResolvedCall::ArrayLen(n) => Some(format!("fn [T, {n}].len(self) -> u64")),
            ResolvedCall::ArrayAsSlice { elem_ty, len, .. } => {
                let t = fmt(elem_ty);
                Some(format!("fn [{t}, {len}].as_mut_slice(mut self) -> mut [{t}]"))
            }
            ResolvedCall::SliceMethod { elem_ty, op, .. } => {
                let t = fmt(elem_ty);
                Some(match op {
                    SliceOp::Len => format!("fn [{t}].len(self) -> u64"),
                    SliceOp::AsPtr => format!("fn [{t}].as_ptr(self) -> Ptr[{t}]"),
                    SliceOp::AsMutPtr => format!("fn mut [{t}].as_mut_ptr(mut self) -> Ptr[{t}]"),
                    SliceOp::SplitAt => format!("fn [{t}].split_at(self, mid: u64) -> ([{t}], [{t}])"),
                    SliceOp::Fill => format!("fn mut [{t}].fill(mut self, val: {t})"),
                    SliceOp::CopyFrom => format!("fn mut [{t}].copy_from(mut self, src: [{t}])"),
                    SliceOp::AsBytes => format!("fn [{t}].as_bytes(self) -> [u8]"),
                    SliceOp::GetUnchecked => format!("fn [{t}].get_unchecked(self, idx: u64) -> {t}"),
                    SliceOp::SetUnchecked => format!("fn mut [{t}].set_unchecked(mut self, idx: u64, val: {t})"),
                    SliceOp::IndexOf => format!("fn [{t}].index_of(self, val: {t}) -> Option[u64]"),
                    SliceOp::Contains => format!("fn [{t}].contains(self, val: {t}) -> bool"),
                    SliceOp::Position => format!("fn [{t}].position(self, pred: fn({t}) -> bool) -> Option[u64]"),
                    SliceOp::Any => format!("fn [{t}].any(self, pred: fn({t}) -> bool) -> bool"),
                    SliceOp::All => format!("fn [{t}].all(self, pred: fn({t}) -> bool) -> bool"),
                    SliceOp::Count => format!("fn [{t}].count(self, pred: fn({t}) -> bool) -> u64"),
                    SliceOp::Find => format!("fn [{t}].find(self, pred: fn({t}) -> bool) -> Option[{t}]"),
                })
            }
            ResolvedCall::GpuPtrMethod { elem_ty, op, .. } => {
                let t = fmt(elem_ty);
                Some(match op {
                    GpuPtrOp::Addr => format!("fn Gpu[{t}].addr(self) -> u64"),
                    GpuPtrOp::Add => format!("fn Gpu[{t}].add(self, offset: u64) -> Gpu[{t}]"),
                    GpuPtrOp::AsRw => format!("fn Gpu[{t}].as_rw(self) -> GpuRw[{t}]"),
                    GpuPtrOp::AsRo => format!("fn GpuRw[{t}].as_ro(self) -> Gpu[{t}]"),
                    GpuPtrOp::AtomicAdd => format!("fn GpuRw[{t}].atomic_add(self, offset: u64, val: {t}) -> {t}"),
                    GpuPtrOp::AtomicSub => format!("fn GpuRw[{t}].atomic_sub(self, offset: u64, val: {t}) -> {t}"),
                    GpuPtrOp::AtomicMin => format!("fn GpuRw[{t}].atomic_min(self, offset: u64, val: {t}) -> {t}"),
                    GpuPtrOp::AtomicMax => format!("fn GpuRw[{t}].atomic_max(self, offset: u64, val: {t}) -> {t}"),
                    GpuPtrOp::AtomicAnd => format!("fn GpuRw[{t}].atomic_and(self, offset: u64, val: {t}) -> {t}"),
                    GpuPtrOp::AtomicOr => format!("fn GpuRw[{t}].atomic_or(self, offset: u64, val: {t}) -> {t}"),
                    GpuPtrOp::AtomicXor => format!("fn GpuRw[{t}].atomic_xor(self, offset: u64, val: {t}) -> {t}"),
                    GpuPtrOp::AtomicExchange => format!("fn GpuRw[{t}].atomic_exchange(self, offset: u64, val: {t}) -> {t}"),
                    GpuPtrOp::AtomicCas => format!("fn GpuRw[{t}].atomic_cas(self, offset: u64, expected: {t}, desired: {t}) -> {t}"),
                })
            }
            ResolvedCall::GpuSliceMethod { elem_ty, op, .. } => {
                let t = fmt(elem_ty);
                Some(match op {
                    GpuSliceOp::AsRo => format!("fn GpuSliceRw[{t}].as_ro(self) -> GpuSlice[{t}]"),
                    GpuSliceOp::Len => format!("fn GpuSlice[{t}].len(self) -> u64"),
                    GpuSliceOp::Ptr => format!("fn GpuSlice[{t}].ptr(self) -> Gpu[{t}]"),
                })
            }
            ResolvedCall::GpuBufferMethod { elem_ty, op, .. } => {
                let t = fmt(elem_ty);
                Some(match op {
                    GpuBufferOp::Ptr => format!("fn GpuBuffer[{t}].ptr(self) -> Gpu[{t}]"),
                    GpuBufferOp::PtrRw => format!("fn GpuBuffer[{t}].ptr_rw(self) -> GpuRw[{t}]"),
                    GpuBufferOp::Slice => format!("fn GpuBuffer[{t}].slice(self) -> GpuSlice[{t}]"),
                    GpuBufferOp::SliceRw => {
                        format!("fn GpuBuffer[{t}].slice_rw(self) -> GpuSliceRw[{t}]")
                    }
                    GpuBufferOp::Len => format!("fn GpuBuffer[{t}].len(self) -> u64"),
                    GpuBufferOp::Block => format!("fn GpuBuffer[{t}].block(self) -> u32"),
                    GpuBufferOp::Write => {
                        format!("fn GpuBuffer[{t}].write(self, offset: u64, data: [{t}])")
                    }
                    GpuBufferOp::Read => format!("fn GpuBuffer[{t}].read(self) -> Vec[{t}]"),
                    GpuBufferOp::Free => format!("fn GpuBuffer[{t}].free(self, ctx: GpuContext)"),
                })
            }
            ResolvedCall::TableMethod { tbl_ty, op, .. } => {
                let row = match &typed.type_meta(self, tbl_ty).kind {
                    TypeKind::Table(tm) => fmt(tm.row_ty),
                    _ => "T".to_string(),
                };
                Some(match op {
                    TableOp::Push => format!("fn Table[{row}].push(mut self, row: {row}) -> u32"),
                    TableOp::Spawn => {
                        format!("fn Table[{row}].spawn(mut self, row: {row}) -> Handle[{row}]")
                    }
                    TableOp::Destroy => {
                        format!("fn Table[{row}].destroy(mut self, handle: Handle[{row}]) -> bool")
                    }
                    TableOp::SwapRemove => {
                        format!("fn Table[{row}].swap_remove(mut self, row: RowId[{row}]) -> bool")
                    }
                    TableOp::Clear => format!("fn Table[{row}].clear(mut self)"),
                    TableOp::Reserve => format!("fn Table[{row}].reserve(mut self, cap: u32)"),
                    TableOp::Append => {
                        format!("fn Table[{row}].append(mut self, other: Table[{row}])")
                    }
                    TableOp::Get => format!("fn Table[{row}].get(self, idx: u32) -> {row}"),
                    TableOp::Set => format!("fn Table[{row}].set(mut self, idx: u32, row: {row})"),
                    TableOp::Count => format!("fn Table[{row}].count(self) -> u32"),
                    TableOp::Row => format!("fn Table[{row}].row(self, idx: u64) -> Option[RowId[{row}]]"),
                    TableOp::RowAssert => format!("fn Table[{row}].row_assert(self, idx: u64) -> RowId[{row}]"),
                })
            }
            ResolvedCall::AtomicMethod { elem_ty, op, .. } => {
                let t = fmt(elem_ty);
                Some(match op {
                    AtomicOp::Load => format!("fn Atomic[{t}].load(self, ord: Ordering) -> {t}"),
                    AtomicOp::Store => format!("fn Atomic[{t}].store(self, val: {t}, ord: Ordering)"),
                    AtomicOp::Swap => format!("fn Atomic[{t}].swap(self, val: {t}, ord: Ordering) -> {t}"),
                    AtomicOp::FetchAdd => format!("fn Atomic[{t}].fetch_add(self, delta: {t}, ord: Ordering) -> {t}"),
                    AtomicOp::FetchSub => format!("fn Atomic[{t}].fetch_sub(self, delta: {t}, ord: Ordering) -> {t}"),
                    AtomicOp::CompareExchange => format!(
                        "fn Atomic[{t}].compare_exchange(self, expected: {t}, new: {t}, success: Ordering, failure: Ordering) -> bool"
                    ),
                    AtomicOp::Share => format!("fn Atomic[{t}].share(self) -> Atomic[{t}]"),
                    AtomicOp::Wait => "fn Atomic[u32].wait(self, expected: u32)".to_string(),
                    AtomicOp::NotifyOne => "fn Atomic[u32].notify_one(self)".to_string(),
                    AtomicOp::NotifyAll => "fn Atomic[u32].notify_all(self)".to_string(),
                    AtomicOp::RawPtr => format!("fn Atomic[{t}].raw_ptr(self) -> Ptr[u8]"),
                    AtomicOp::WakeFn => "fn Atomic[u32].wake_fn(self) -> Ptr[u8]".to_string(),
                })
            }
            ResolvedCall::RingBufferInit { elem_ty, .. } => {
                let t = fmt(elem_ty);
                Some(format!("fn RingBuffer[{t}](cap: u64) -> (RingTx[{t}], RingRx[{t}])"))
            }
            ResolvedCall::RingMethod { elem_ty, op, .. } => {
                let t = fmt(elem_ty);
                Some(match op {
                    RingOp::WriteSlice => format!("fn RingTx[{t}].write_slice(self, max: u64) -> mut [{t}]"),
                    RingOp::Commit => format!("fn RingTx[{t}].commit(self, count: u64)"),
                    RingOp::AvailableWrite => format!("fn RingTx[{t}].available_write(self) -> u64"),
                    RingOp::ReadSlice => format!("fn RingRx[{t}].read_slice(self, max: u64) -> [{t}]"),
                    RingOp::Consume => format!("fn RingRx[{t}].consume(self, count: u64)"),
                    RingOp::AvailableRead => format!("fn RingRx[{t}].available_read(self) -> u64"),
                    RingOp::Capacity => format!("fn Ring[{t}].capacity(self) -> u64"),
                })
            }
            ResolvedCall::TripleBufferInit { container_ty, .. } => {
                let c = fmt(container_ty);
                Some(format!(
                    "fn TripleBuffer[{c}]() -> (TripleWriter[{c}], TripleReader[{c}])"
                ))
            }
            ResolvedCall::TripleMethod {
                container_ty, op, ..
            } => {
                let c = fmt(container_ty);
                Some(match op {
                    TripleOp::Back => format!("fn TripleWriter[{c}].back(self) -> mut {c}"),
                    TripleOp::Publish => format!("fn TripleWriter[{c}].publish(self)"),
                    TripleOp::Front => format!("fn TripleReader[{c}].front(self) -> {c}"),
                    TripleOp::Swap => format!("fn TripleReader[{c}].swap(self) -> bool"),
                })
            }
            ResolvedCall::TaskJoin(recv)
            | ResolvedCall::TaskTryTake(recv)
            | ResolvedCall::TaskCancel(recv) => {
                let rty = typed.expr_types.get(recv.0 as usize).copied().unwrap_or(TypeId::ERROR);
                let inner = match typed.type_meta(self, rty).kind {
                    TypeKind::Task(t) => fmt(t),
                    _ => "T".to_string(),
                };
                Some(match call {
                    ResolvedCall::TaskJoin(_) => format!("fn Task[{inner}].join(own self) -> {inner}"),
                    ResolvedCall::TaskTryTake(_) => {
                        format!("fn Task[{inner}].try_take(self) -> Option[{inner}]")
                    }
                    _ => format!("fn Task[{inner}].cancel(self)"),
                })
            }
            ResolvedCall::FlagsBits(recv) => {
                let rty = typed.expr_types.get(recv.0 as usize).copied().unwrap_or(TypeId::ERROR);
                let fs = fmt(rty);
                let repr = match &typed.type_meta(self, rty).kind {
                    TypeKind::Flags(fm) => fmt(fm.repr_ty),
                    _ => "u32".to_string(),
                };
                Some(format!("fn {fs}.bits(self) -> {repr}"))
            }
            ResolvedCall::FlagsHas(recv) => {
                let rty = typed.expr_types.get(recv.0 as usize).copied().unwrap_or(TypeId::ERROR);
                let fs = fmt(rty);
                Some(format!("fn {fs}.has(self, flag: {fs}) -> bool"))
            }
            _ => None,
        }
    }

    /// Unwraps nested `TypeKind::Distinct` to its underlying representation `TypeId`.
    pub fn peel_distinct(&self, mut ty: TypeId) -> TypeId {
        let mut guard = 0;
        while let TypeKind::Distinct { underlying, .. } = self.type_meta(ty).kind {
            if underlying == TypeId::ERROR || underlying == ty || guard > 32 {
                break;
            }
            ty = underlying;
            guard += 1;
        }
        ty
    }

    pub fn find_unzeroable_type(&self, ty: TypeId) -> Option<TypeId> {
        match &self.type_meta(ty).kind {
            TypeKind::Table(_)
            | TypeKind::Map(_, _)
            | TypeKind::Region
            | TypeKind::Atomic(_)
            | TypeKind::Task(_)
            | TypeKind::RingTx(_)
            | TypeKind::RingRx(_)
            | TypeKind::TripleWriter(_)
            | TypeKind::TripleReader(_)
            | TypeKind::FnPtr(_) => Some(ty),
            TypeKind::Struct(nsm) => {
                for nf in &nsm.fields {
                    if nf.default_val.is_none() {
                        if let Some(bt) = self.find_unzeroable_type(nf.ty) {
                            return Some(bt);
                        }
                    }
                }
                None
            }
            TypeKind::Array { elem, .. } => self.find_unzeroable_type(*elem),
            TypeKind::Tuple(elems) => {
                for &et in elems {
                    if let Some(bt) = self.find_unzeroable_type(et) {
                        return Some(bt);
                    }
                }
                None
            }
            TypeKind::Distinct { underlying, .. } => self.find_unzeroable_type(*underlying),
            _ => None,
        }
    }

    /// True if `ty` lives in a single scalar SSA register (no `StackSlot` needed).
    pub fn is_scalar_ir(&self, ty: TypeId) -> bool {
        let ty = self.peel_distinct(ty);
        if ty.is_numeric()
            || ty == TypeId::BOOL
            || ty == TypeId::VOID
            || ty == TypeId::REGION
            || ty == TypeId::ORDERING
            || ty == TypeId::UTF8_ERROR
        {
            return true;
        }
        match &self.type_meta(ty).kind {
            TypeKind::Enum(em) => !em.has_payload,
            TypeKind::Flags(_)
            | TypeKind::Mask(_)
            | TypeKind::Handle(_)
            | TypeKind::RowId(_)
            | TypeKind::AsmVec(_)
            | TypeKind::Ptr(_)
            | TypeKind::FnPtr(_)
            | TypeKind::GpuPtr { .. }
            | TypeKind::Table(_)
            | TypeKind::Map(..)
            | TypeKind::Task(_)
            | TypeKind::Atomic(_)
            | TypeKind::RingTx(_)
            | TypeKind::RingRx(_)
            | TypeKind::TripleWriter(_)
            | TypeKind::TripleReader(_)
            | TypeKind::Region => true,
            _ => false,
        }
    }

    /// True if `tid` is a POD type safe to place in GPU device memory (no CPU pointers or heap handles).
    pub fn is_gpu_pod_type(&self, tid: TypeId) -> bool {
        if tid == TypeId::BOOL || tid.is_numeric() {
            return true;
        }
        match &self.type_meta(tid).kind {
            TypeKind::Enum(em) => !em.has_payload,
            TypeKind::Flags(_) | TypeKind::GpuPtr { .. } | TypeKind::GpuSlice { .. } => true,
            TypeKind::Distinct { underlying, .. } if *underlying != TypeId::ERROR => {
                self.is_gpu_pod_type(*underlying)
            }
            TypeKind::Array { elem, .. } => self.is_gpu_pod_type(*elem),
            TypeKind::Struct(sm) => {
                sm.drop_fn.is_none() && sm.fields.iter().all(|f| self.is_gpu_pod_type(f.ty))
            }
            _ => false,
        }
    }

    /// True if `ty` is a slice (`[T]` or `mut [T]`) or `view` (lexically borrowed).
    pub fn is_borrowed_type(&self, ty: TypeId) -> bool {
        matches!(
            self.type_meta(ty).kind,
            TypeKind::Slice { .. } | TypeKind::View(_)
        )
    }

    /// Pass 1 registration: populates `TypeMeta`, `consts`, and `FnSig` tables in O(N).
    pub fn register_items(&mut self, full_src: &str, items: &[TopItem], diags: &mut DiagBag) {
        self.register_items_multi(&[full_src], items, diags);
    }

    /// Multi-file / multi-package Pass 1 registration (`items.use.package`, `items.use.forms`).
    pub fn register_items_multi(
        &mut self,
        file_srcs: &[&str],
        items: &[TopItem],
        diags: &mut DiagBag,
    ) {
        let src_for = |f: FileId| -> &str {
            file_srcs
                .get(f.0 as usize)
                .copied()
                .unwrap_or_else(|| file_srcs.first().copied().unwrap_or(""))
        };
        // Pre-reserve tables once to eliminate 15+ huge hash-table rehashes on large codebases!
        let est_types = (items.len() / 5).max(64);
        let est_fns = items.len();
        self.types.reserve(est_types);
        self.type_pkgs.reserve(est_types);
        self.type_by_name.reserve(est_types);
        self.fns.reserve(est_fns);
        self.fn_by_name.reserve(est_fns);

        // Sub-pass 1a: Register named type shells (forward references per `intro.compile.forward-ref`).
        for item in items {
            match item {
                TopItem::DistinctType(dt) => {
                    let tid = TypeId(self.types.len() as u32);
                    let pkg = self.file_pkg(dt.span.file);
                    self.types.push(TypeMeta {
                        name: dt.name,
                        size: 0,
                        align: 1,
                        is_copy: true,
                        kind: TypeKind::Distinct {
                            underlying: TypeId::ERROR,
                            is_simd: false,
                        },
                    });
                    self.type_pkgs.push(pkg);
                    if self.multi_package {
                        self.pkg_types.insert((pkg, dt.name), tid);
                    } else {
                        self.type_by_name.insert(dt.name, tid);
                    }
                }
                TopItem::Struct(s) => {
                    let tid = TypeId(self.types.len() as u32);
                    let pkg = self.file_pkg(s.span.file);
                    let repr_c = has_attr_arg(&s.attrs, &self.interner, "repr", Some("c"));
                    let is_simd = has_attr_arg(&s.attrs, &self.interner, "simd", None);
                    let is_swizzle = has_attr_arg(&s.attrs, &self.interner, "swizzle", None);
                    let has_drop = find_attr_ident(&s.attrs, &self.interner, "drop").is_some();
                    self.types.push(TypeMeta {
                        name: s.name,
                        size: 0,
                        align: 1,
                        is_copy: !has_drop,
                        kind: TypeKind::Struct(StructMeta {
                            fields: Vec::new(),
                            repr_c,
                            is_simd,
                            is_swizzle,
                            simd_lane: None,
                            simd_lanes: 0,
                            drop_fn: None,
                            ops: Vec::new(),
                        }),
                    });
                    self.type_pkgs.push(pkg);
                    if self.multi_package {
                        self.pkg_types.insert((pkg, s.name), tid);
                    } else {
                        self.type_by_name.insert(s.name, tid);
                    }
                }
                TopItem::Enum(e) => {
                    let tid = TypeId(self.types.len() as u32);
                    let pkg = self.file_pkg(e.span.file);
                    self.types.push(TypeMeta {
                        name: e.name,
                        size: 4,
                        align: 4,
                        is_copy: true,
                        kind: TypeKind::Enum(EnumMeta {
                            repr_ty: TypeId::I32,
                            option_ty: TypeId::ERROR,
                            has_explicit_discriminants: false,
                            has_payload: false,
                            payload_offset: 4,
                            variants: Vec::new(),
                        }),
                    });
                    self.type_pkgs.push(pkg);
                    if self.multi_package {
                        self.pkg_types.insert((pkg, e.name), tid);
                    } else {
                        self.type_by_name.insert(e.name, tid);
                    }
                }
                TopItem::Flags(f) => {
                    let tid = TypeId(self.types.len() as u32);
                    let pkg = self.file_pkg(f.span.file);
                    self.types.push(TypeMeta {
                        name: f.name,
                        size: 4,
                        align: 4,
                        is_copy: true,
                        kind: TypeKind::Flags(FlagsMeta {
                            repr_ty: TypeId::I32,
                            variants: Vec::new(),
                        }),
                    });
                    self.type_pkgs.push(pkg);
                    if self.multi_package {
                        self.pkg_types.insert((pkg, f.name), tid);
                    } else {
                        self.type_by_name.insert(f.name, tid);
                    }
                }
                TopItem::View(v) => {
                    let tid = TypeId(self.types.len() as u32);
                    let pkg = self.file_pkg(v.span.file);
                    self.types.push(TypeMeta {
                        name: v.name,
                        size: 16,
                        align: 8,
                        is_copy: true,
                        kind: TypeKind::View(ViewMeta {
                            columns: Vec::new(),
                        }),
                    });
                    self.type_pkgs.push(pkg);
                    if self.multi_package {
                        self.pkg_types.insert((pkg, v.name), tid);
                    } else {
                        self.type_by_name.insert(v.name, tid);
                    }
                }
                _ => {}
            }
        }

        // Sub-pass 1b: Evaluate top-level `const` items.
        let mut scratch_toks = Tokens::with_capacity(32);
        let mut scratch_ast = AstArena::new();
        let mut scratch_parser = ParserScratch::new();
        for item in items {
            if let TopItem::Const(c) = item {
                let ann = c.ty.as_ref().map(|tr| self.resolve_type_ref(tr, diags));
                scratch_ast.clear();
                if let Some(eid) = parse_expr_span(
                    src_for(c.span.file),
                    c.expr_span,
                    &mut scratch_toks,
                    &mut scratch_ast,
                    &mut self.interner,
                    diags,
                ) {
                    if let Some((ty, val)) =
                        eval_const_expr(self, &scratch_ast, eid, ann, &FxHashMap::default())
                    {
                        let pkg = self.file_pkg(c.span.file);
                        if self.multi_package {
                            self.pkg_consts.insert((pkg, c.name), (ann.unwrap_or(ty), val));
                        } else {
                            self.consts.insert(c.name, (ann.unwrap_or(ty), val));
                        }
                    } else {
                        diags.error(
                            c.span,
                            "items.const",
                            "const initializer must be a compile-time constant",
                        );
                    }
                }
            }
        }

        // Sub-pass 1c: Resolve enums, flags, distinct types, structs, and views.
        for item in items {
            match item {
                TopItem::Enum(e) => {
                    self.finish_enum(src_for(e.span.file), e, &mut scratch_toks, &mut scratch_ast, diags);
                }
                TopItem::Flags(f) => {
                    self.finish_flags(src_for(f.span.file), f, &mut scratch_toks, &mut scratch_ast, diags);
                }
                _ => {}
            }
        }
        for item in items {
            if let TopItem::DistinctType(dt) = item {
                self.finish_distinct_type(dt, diags);
            }
        }
        for item in items {
            if let TopItem::Struct(s) = item {
                self.finish_struct(s, diags);
            }
        }
        // Re-layout all composite types (structs, payload enums, distinct types, arrays,
        // options, results, tuples) to fixed-point convergence so arbitrary forward
        // references (`struct Outer { inner: Inner }` before `struct Inner`, `type MyPt = Point`,
        // `enum Shape: At(Point)`, and `@drop` non-Copy propagation) all resolve identically.
        self.recompute_all_layouts();
        // Evaluate struct field defaults after all struct fields and layouts have converged,
        // resolving nested struct types recursively so forward-referenced and cross-module
        // struct defaults (e.g. `field: Scroll = Scroll(..default)`) see finalized fields.
        self.resolve_all_struct_defaults(&src_for, &mut scratch_toks, &mut scratch_ast, diags);
        let view_decls: FxHashMap<SymId, &ViewHeader> = items
            .iter()
            .filter_map(|it| match it {
                TopItem::View(v) => Some((v.name, v)),
                _ => None,
            })
            .collect();
        let mut resolved_views: FxHashMap<SymId, Vec<ViewColMeta>> = FxHashMap::default();
        let mut visiting_views: Vec<SymId> = Vec::new();
        for item in items {
            if let TopItem::View(v) = item {
                let cols = self.resolve_view_cols(
                    v.name,
                    &view_decls,
                    &mut resolved_views,
                    &mut visiting_views,
                    diags,
                );
                let tid = self
                    .resolve_type_in_file(v.span.file, v.name)
                    .unwrap_or(TypeId::ERROR);
                let size = 8 + (cols.len() as u32) * 8;
                let has_mut = cols.iter().any(|c| c.is_mut);
                let meta = &mut self.types[tid.0 as usize];
                meta.size = size;
                meta.align = 8;
                meta.is_copy = !has_mut;
                if let TypeKind::View(vm) = &mut meta.kind {
                    vm.columns = cols;
                }
            }
        }

        // Sub-pass 1f: Evaluate top-level `static_assert(cond, "msg"?)` declarations (`test.assert`).
        for item in items {
            if let TopItem::StaticAssert(sa) = item {
                scratch_toks.clear();
                scratch_ast.clear();
                let mut parser_scratch = ParserScratch::default();
                let mut local_int = LocalInterner::new(&self.interner);
                let mut sa_diags = DiagBag::new();
                let body = parse_body_with_scratch(
                    src_for(sa.span.file),
                    sa.expr_span,
                    &mut scratch_toks,
                    &mut scratch_ast,
                    &mut parser_scratch,
                    &mut local_int,
                    &mut sa_diags,
                );
                if sa_diags.has_errors() {
                    diags.extend(sa_diags);
                    continue;
                }
                let stmts = &scratch_ast.stmt_ids[body.stmts.as_usize()];
                if let Some(&sid) = stmts.first() {
                    if let StmtKind::Expr(call_eid) = scratch_ast.stmts[sid.0 as usize].kind {
                        if let ExprKind::Call { args, .. } = scratch_ast.expr(call_eid).kind {
                            let call_args: Vec<CallArg> =
                                scratch_ast.call_args[args.as_usize()].to_vec();
                            eval_static_assert(
                                self,
                                &local_int,
                                src_for(sa.span.file),
                                &scratch_ast,
                                &call_args,
                                sa.span,
                                diags,
                            );
                        }
                    }
                }
            }
        }

        // Sub-pass 1d: Register all function and extern signatures.
        let main_sym = self.interner.lookup("main");
        let mut pending_with_exits: Vec<(FnId, SymId, Span)> = Vec::new();
        for item in items {
            match item {
                TopItem::Callable(hdr) => {
                    let fid = FnId(self.fns.len() as u32);
                    let owner_type = if matches!(hdr.kind, crate::ast::FnKind::Asm(_)) {
                        None
                    } else {
                        match hdr.owner_type {
                            Some(sym) => match self.resolve_type_in_file(hdr.header_span.file, sym) {
                                Some(tid) => Some(tid),
                                None => {
                                    let tname = self.interner.resolve(sym).to_string();
                                    let mut diag = Diagnostic::error(
                                        hdr.header_span,
                                        format!("unknown type `{tname}` in method declaration"),
                                    )
                                    .with_rule("types.resolve")
                                    .with_primary_label(format!("type `{tname}` not found in this scope"));
                                    let mut cands: Vec<&str> = Vec::new();
                                    if self.multi_package {
                                        let pkg = self.file_pkg(hdr.header_span.file);
                                        for (&(p, s), _) in &self.pkg_types {
                                            if p == pkg {
                                                cands.push(self.interner.resolve(s));
                                            }
                                        }
                                    } else {
                                        for &s in self.type_by_name.keys() {
                                            cands.push(self.interner.resolve(s));
                                        }
                                    }
                                    if let Some(best) = find_best_match(&tname, cands) {
                                        diag = diag.with_help(format!(
                                            "a type with a similar name exists: `{best}`"
                                        ));
                                    }
                                    diags.emit(diag);
                                    Some(TypeId::ERROR)
                                }
                            },
                            None => None,
                        }
                    };
                    let mut params = Vec::with_capacity(hdr.params.len());
                    for p in &hdr.params {
                        let pty = self.resolve_type_ref(&p.ty, diags);
                        if p.mode == ParamMode::Mut
                            && matches!(self.type_meta(pty).kind, TypeKind::View(_))
                        {
                            diags.error(
                                p.span,
                                "data.view.usage",
                                "`view` parameters must not be prefixed with `mut`; declare `mut` on individual `view` fields",
                            );
                        }
                        params.push(ParamSig {
                            mode: p.mode,
                            name: p.name,
                            ty: pty,
                            span: p.span,
                        });
                    }
                    let ret_ty = match &hdr.ret_ty {
                        Some(tr) => self.resolve_type_ref(tr, diags),
                        None => TypeId::VOID,
                    };
                    let mut origin_params = Vec::with_capacity(hdr.origin_params.len());
                    for &orig in &hdr.origin_params {
                        match params.iter().position(|p| p.name == orig) {
                            Some(idx) => {
                                let idx = idx as u32;
                                if origin_params.contains(&idx) {
                                    diags.error(
                                        hdr.header_span,
                                        "items.fn.from",
                                        "duplicate parameter name in `from` clause",
                                    );
                                } else {
                                    origin_params.push(idx);
                                }
                            }
                            None => {
                                diags.error(
                                    hdr.header_span,
                                    "items.fn.from",
                                    "origin parameter in `from` does not match any parameter name",
                                );
                            }
                        }
                    }
                    // `types.slice.scope` & `items.fn.from`: returning a slice requires `from param`.
                    if self.type_contains_slice(ret_ty) && origin_params.is_empty() {
                        diags.error(
                            hdr.header_span,
                            "items.fn.from",
                            "function returning a slice must declare its origin via `-> ... from param_name`",
                        );
                    }
                    // `from` origin parameters cannot be `own` (owned parameters are dropped at function exit).
                    for &pidx in &origin_params {
                        let p = &params[pidx as usize];
                        if p.mode == ParamMode::Own {
                            diags.error(
                                hdr.header_span,
                                "mem.borrow.origin",
                                "cannot return borrow originating from an `own` parameter",
                            );
                        }
                    }
                    // Mutable slice returns require every listed origin parameter to be mutable.
                    if self.type_contains_mut_slice(ret_ty) {
                        for &pidx in &origin_params {
                            let p = &params[pidx as usize];
                            let param_is_mut = p.mode == ParamMode::Mut
                                || matches!(
                                    self.type_meta(p.ty).kind,
                                    TypeKind::Slice { is_mut: true, .. }
                                )
                                || matches!(&self.type_meta(p.ty).kind, TypeKind::View(vm) if vm.has_mut());
                            if !param_is_mut {
                                diags.error(
                                    hdr.header_span,
                                    "mem.borrow.origin",
                                    "returning a mutable slice requires every `from` origin parameter to be mutable",
                                );
                            }
                        }
                    }

                    let profile_tag = extract_profile_tag(&hdr.attrs, &self.interner, hdr.name);
                    let test_name = extract_test_name(&hdr.attrs, &self.interner, hdr.name);
                    if let Some(ref tname) = test_name {
                        if owner_type.is_some() || !params.is_empty() {
                            diags.error(
                                hdr.header_span,
                                "test.attr",
                                "`@test` function must be a top-level zero-parameter function",
                            );
                        }
                        let valid_ret = ret_ty == TypeId::VOID
                            || matches!(
                                self.type_meta(ret_ty).kind,
                                TypeKind::Result(ok, _) if ok == TypeId::VOID
                            );
                        if !valid_ret {
                            diags.error(
                                hdr.header_span,
                                "test.attr",
                                "`@test` function must return `void` or `Result[void, E]`",
                            );
                        }
                        self.test_fns.push((fid, tname.clone()));
                    }
                    let bench_spec =
                        extract_bench_spec(&hdr.attrs, &self.interner, hdr.name, diags);
                    let (bench_name, bench_iters) = match bench_spec {
                        Some((name, iters)) => (Some(name), iters),
                        None => (None, None),
                    };
                    if let Some(ref bname) = bench_name {
                        if owner_type.is_some() || !params.is_empty() {
                            diags.error(
                                hdr.header_span,
                                "bench.attr",
                                "`@bench` function must be a top-level zero-parameter function",
                            );
                        }
                        if ret_ty != TypeId::VOID && ret_ty != TypeId::I32 && ret_ty != TypeId::I64 {
                            diags.error(
                                hdr.header_span,
                                "bench.attr",
                                "`@bench` function must return `void`, `i32`, or `i64`",
                            );
                        }
                        self.bench_fns.push((fid, bname.clone()));
                    }
                    let contracts =
                        extract_codegen_contracts(&hdr.attrs, &self.interner, diags);
                    let gpu_stage =
                        extract_gpu_stage(&hdr.attrs, &self.interner, hdr.header_span, diags);
                    if gpu_stage.is_some() {
                        self.has_gpu_fns = true;
                    }
                    let allow_set_collision =
                        has_attr_arg(&hdr.attrs, &self.interner, "allow", Some("set_collision"));
                    let allow_unused =
                        has_attr_arg(&hdr.attrs, &self.interner, "allow", Some("unused"));
                    let is_inline_always =
                        has_attr_arg(&hdr.attrs, &self.interner, "inline", None);
                    let is_wrapping =
                        has_attr_arg(&hdr.attrs, &self.interner, "wrapping", None);
                    if is_wrapping && self.profile == CompileProfile::Sandbox {
                        diags.error(
                            hdr.header_span,
                            "expr.arith.overflow",
                            "`@wrapping` is forbidden in the `sandbox` profile",
                        );
                    }
                    let is_offthread =
                        has_attr_arg(&hdr.attrs, &self.interner, "offthread", None);
                    let requires_offthread =
                        has_attr_arg(&hdr.attrs, &self.interner, "requires", Some("offthread"));
                    let mut requires_with = false;
                    for a in &hdr.attrs {
                        if self.interner.resolve(a.name) == "with" {
                            requires_with = true;
                            match a.args.as_slice() {
                                [] => {}
                                [AttrArg::Ident(sym)] => {
                                    pending_with_exits.push((fid, *sym, a.span));
                                }
                                _ => {
                                    diags.error(
                                        a.span,
                                        "stmt.with.required",
                                        "`@with` expects either no arguments or a single exit function name: `@with` or `@with(fn_name)`",
                                    );
                                }
                            }
                        }
                    }
                    if is_offthread {
                        let is_main = owner_type.is_none()
                            && main_sym == Some(hdr.name);
                        if !is_main || !params.is_empty() {
                            diags.error(
                                hdr.header_span,
                                "offthread.attr",
                                "`@offthread` is only allowed on top-level zero-parameter `fn main`",
                            );
                        }
                        if ret_ty != TypeId::VOID && ret_ty != TypeId::I32 {
                            diags.error(
                                hdr.header_span,
                                "offthread.attr",
                                "`@offthread fn main` must return `void` or `i32`",
                            );
                        }
                    }
                    let is_c_abi = has_attr_arg(&hdr.attrs, &self.interner, "extern", None);
                    for attr in &hdr.attrs {
                        let aname = self.interner.resolve(attr.name);
                        match aname {
                            "inline" | "cold" | "requires" | "profile" | "test" | "bench"
                            | "gpu" | "allow" | "offthread" | "extern" | "with" | "wrapping" => {}
                            _ => {
                                diags.error(
                                    attr.span,
                                    "items.attr.unknown",
                                    format!("unknown function attribute `@{aname}`"),
                                );
                            }
                        }
                    }
                    if is_c_abi {
                        if self.profile == CompileProfile::Sandbox
                            && !self.is_std_file(hdr.header_span.file)
                        {
                            diags.error(
                                hdr.header_span,
                                "ffi.profiles",
                                "`@extern` functions are forbidden in the `sandbox` profile",
                            );
                        }
                        for p in &params {
                            if !self.is_c_abi_compatible(p.ty) {
                                diags.error(
                                    p.span,
                                    "ffi.extern.abi",
                                    "`@extern` parameter must be C-ABI-compatible",
                                );
                            }
                        }
                        if !self.is_c_abi_compatible(ret_ty) {
                            diags.error(
                                hdr.header_span,
                                "ffi.extern.abi",
                                "`@extern` return type must be C-ABI-compatible",
                            );
                        }
                    }

                    // Fast Pass 1 peek for leading `set` builder declarations in the body!
                    let full_src = src_for(hdr.header_span.file);
                    let set_fields = match hdr.leading_set {
                        crate::ast::LeadingSetHint::None => Vec::new(),
                        crate::ast::LeadingSetHint::SingleSimple { name, ty, rhs_span } => {
                            if let Some(fty) = self.resolve_type_in_file(hdr.header_span.file, ty) {
                                let rhs = &full_src
                                    [rhs_span.start as usize..rhs_span.end as usize];
                                if let Some(val) = fast_eval_simple_const(rhs, fty) {
                                    vec![SetFieldSig {
                                        name,
                                        ty: fty,
                                        default_val: val,
                                        spread_alias: None,
                                        spread_struct: None,
                                    }]
                                } else {
                                    self.scan_leading_set_params(
                                        full_src,
                                        hdr.body_span,
                                        &mut scratch_toks,
                                        &mut scratch_ast,
                                        &mut scratch_parser,
                                        diags,
                                    )
                                }
                            } else {
                                self.scan_leading_set_params(
                                    full_src,
                                    hdr.body_span,
                                    &mut scratch_toks,
                                    &mut scratch_ast,
                                    &mut scratch_parser,
                                    diags,
                                )
                            }
                        }
                        crate::ast::LeadingSetHint::Complex => self.scan_leading_set_params(
                            full_src,
                            hdr.body_span,
                            &mut scratch_toks,
                            &mut scratch_ast,
                            &mut scratch_parser,
                            diags,
                        ),
                    };

                    self.fns.push(FnSig {
                        id: fid,
                        kind: hdr.kind,
                        owner_type,
                        name: hdr.name,
                        params,
                        set_fields,
                        ret_ty,
                        origin_params,
                        is_extern: false,
                        is_c_abi,
                        is_inline_always,
                        is_wrapping,
                        is_offthread,
                        requires_offthread,
                        requires_with,
                        scope_exit_fn: None,
                        profile_tag,
                        test_name,
                        bench_name,
                        bench_iters,
                        contracts,
                        gpu_stage,
                        allow_set_collision,
                        allow_unused,
                        header_span: hdr.header_span,
                        body_span: hdr.body_span,
                    });

                    if let crate::ast::FnKind::Asm(target) = hdr.kind {
                        if self.asm_by_target_name.insert((target, hdr.name), fid).is_some() {
                            let tstr = target.as_str();
                            let fname = self.interner.resolve(hdr.name);
                            diags.error(
                                hdr.header_span,
                                "asm.target.duplicate",
                                format!("duplicate `asm {tstr}.{fname}` definition"),
                            );
                        }
                    } else if let Some(ot) = owner_type {
                        if ot != TypeId::ERROR {
                            // `types.struct.swizzle`: reject method names colliding with valid same-arity swizzles.
                            if let TypeKind::Struct(sm) = &self.types[ot.0 as usize].kind {
                                if sm.is_swizzle && sm.simd_lanes >= 2 {
                                    let mname = self.interner.resolve(hdr.name);
                                    if mname.len() == sm.simd_lanes as usize
                                        && mname.bytes().all(|b| {
                                            sm.fields.iter().any(|f| {
                                                let fnm = self.interner.resolve(f.name);
                                                fnm.len() == 1 && fnm.as_bytes()[0] == b
                                            })
                                        })
                                    {
                                        diags.error(
                                            hdr.header_span,
                                            "types.struct.swizzle",
                                            format!(
                                                "method `{mname}` collides with a valid swizzle on `@swizzle` struct"
                                            ),
                                        );
                                    }
                                }
                            }
                            self.method_by_key.insert((ot, hdr.name), fid);
                        }
                    } else {
                        let pkg = self.file_pkg(hdr.header_span.file);
                        let is_entry = if self.multi_package {
                            self.pkg_fns.insert((pkg, hdr.name), fid);
                            main_sym == Some(hdr.name) && pkg == PackageId(0)
                        } else {
                            self.fn_by_name.insert(hdr.name, fid);
                            main_sym == Some(hdr.name)
                        };
                        if is_entry {
                            self.entry_fn = Some(fid);
                            let sig = &self.fns[fid.0 as usize];
                            if !sig.params.is_empty() {
                                diags.error(
                                    hdr.header_span,
                                    "items.fn.main",
                                    "`fn main` must not take parameters",
                                );
                            }
                            if sig.ret_ty != TypeId::VOID
                                && sig.ret_ty != TypeId::I32
                                && sig.ret_ty != TypeId::I64
                                && sig.ret_ty != TypeId::ERROR
                            {
                                diags.error(
                                    hdr.header_span,
                                    "items.fn.main",
                                    "`fn main` must return `void`, `i32`, or `i64`",
                                );
                            }
                        }
                    }
                }
                TopItem::ExternBlock(fns, sp) => {
                    if self.profile == CompileProfile::Sandbox && !self.is_std_file(sp.file) {
                        diags.error(
                            *sp,
                            "ffi.profiles",
                            "`extern:` declarations are forbidden in the `sandbox` profile",
                        );
                        continue;
                    }
                    for ef in fns {
                        let fid = FnId(self.fns.len() as u32);
                        let params: Vec<ParamSig> = ef
                            .params
                            .iter()
                            .map(|p| {
                                let ty = self.resolve_type_ref(&p.ty, diags);
                                if !self.is_c_abi_compatible(ty) {
                                    diags.error(
                                        p.span,
                                        "ffi.extern.abi",
                                        "extern parameter must be primitive, @repr(c) struct, or Ptr[T]",
                                    );
                                }
                                ParamSig {
                                    mode: p.mode,
                                    name: p.name,
                                    ty,
                                    span: p.span,
                                }
                            })
                            .collect();
                        let ret_ty = ef
                            .ret_ty
                            .as_ref()
                            .map(|tr| {
                                let ty = self.resolve_type_ref(tr, diags);
                                if !self.is_c_abi_compatible(ty) {
                                    diags.error(
                                        tr.span,
                                        "ffi.extern.abi",
                                        "extern return type must be primitive, @repr(c) struct, or Ptr[T]",
                                    );
                                }
                                ty
                            })
                            .unwrap_or(TypeId::VOID);
                        self.fns.push(FnSig {
                            id: fid,
                            kind: crate::ast::FnKind::Normal,
                            owner_type: None,
                            name: ef.name,
                            params,
                            set_fields: Vec::new(),
                            ret_ty,
                            origin_params: Vec::new(),
                            is_extern: true,
                            is_c_abi: true,
                            is_inline_always: false,
                            is_wrapping: false,
                            is_offthread: false,
                            requires_offthread: false,
                            requires_with: false,
                            scope_exit_fn: None,
                            profile_tag: None,
                            test_name: None,
                            bench_name: None,
                            bench_iters: None,
                            contracts: CodegenContracts::default(),
                            gpu_stage: None,
                            allow_set_collision: false,
                            allow_unused: true,
                            header_span: ef.span,
                            body_span: Span::DUMMY,
                        });
                        if self.multi_package {
                            let pkg = self.file_pkg(ef.span.file);
                            self.pkg_fns.insert((pkg, ef.name), fid);
                        } else {
                            self.fn_by_name.insert(ef.name, fid);
                        }
                    }
                }
                _ => {}
            }
        }

        // Sub-pass 1e: Wire `@drop(fn_name)` hooks on structs.
        for item in items {
            if let TopItem::Struct(s) = item {
                let tid = self
                    .resolve_type_in_file(s.span.file, s.name)
                    .unwrap_or(TypeId::ERROR);
                if let Some(drop_sym) = find_attr_ident(&s.attrs, &self.interner, "drop") {
                    if let Some(fid) = self.resolve_fn_in_file(s.span.file, drop_sym) {
                        let sig = &self.fns[fid.0 as usize];
                        let ok = sig.params.len() == 1
                            && sig.params[0].mode == ParamMode::Mut
                            && sig.params[0].ty == tid;
                        if !ok {
                            diags.error(
                                s.span,
                                "items.hooks.drop",
                                "@drop function must have signature `fn(mut x: T)`",
                            );
                        } else if let TypeKind::Struct(sm) = &mut self.types[tid.0 as usize].kind {
                            sm.drop_fn = Some(fid);
                            self.types[tid.0 as usize].is_copy = false;
                            self.fns[fid.0 as usize].allow_unused = true;
                        }
                    } else {
                        diags.error(
                            s.span,
                            "items.hooks.drop",
                            "@drop target function not found",
                        );
                    }
                }
                // Resolve `@op(symbol, fn_name)` explicit operator bindings (`types.struct.op`).
                for attr in &s.attrs {
                    if self.interner.resolve(attr.name) != "op" {
                        continue;
                    }
                    if attr.args.len() != 2 {
                        diags.error(
                            attr.span,
                            "types.struct.op",
                            "@op requires exactly 2 arguments: `@op(symbol, fn_name)`",
                        );
                        continue;
                    }
                    let AttrArg::Op(aop) = attr.args[0] else {
                        diags.error(
                            attr.span,
                            "types.struct.op",
                            "first argument of @op must be an operator symbol",
                        );
                        continue;
                    };
                    let resolved_fid = match &attr.args[1] {
                        AttrArg::Ident(fn_sym) => self
                            .method_by_key
                            .get(&(tid, *fn_sym))
                            .copied()
                            .or_else(|| self.resolve_fn_in_file(s.span.file, *fn_sym)),
                        AttrArg::Path(segs) if segs.len() == 2 => self
                            .resolve_type_in_file(s.span.file, segs[0])
                            .and_then(|ot| self.method_by_key.get(&(ot, segs[1])).copied()),
                        _ => None,
                    };
                    let Some(fid) = resolved_fid else {
                        diags.error(
                            attr.span,
                            "types.struct.op",
                            "@op target function not found",
                        );
                        continue;
                    };
                    let sig = &self.fns[fid.0 as usize];
                    let (is_unary, rhs_ty, ret_ty) = if sig.params.len() == 1
                        && matches!(aop, AttrOp::Sub | AttrOp::BitNot)
                        && sig.params[0].ty == tid
                        && sig.params[0].mode == ParamMode::Borrow
                    {
                        (true, TypeId::VOID, sig.ret_ty)
                    } else if sig.params.len() == 2
                        && aop != AttrOp::BitNot
                        && sig.params[0].ty == tid
                        && sig.params[0].mode == ParamMode::Borrow
                        && sig.params[1].mode == ParamMode::Borrow
                    {
                        (false, sig.params[1].ty, sig.ret_ty)
                    } else {
                        diags.error(
                            attr.span,
                            "types.struct.op",
                            "@op function signature must be `fn(Self, Rhs) -> Ret` (or `fn(Self) -> Ret` for unary `-`/`~`)",
                        );
                        continue;
                    };
                    if let TypeKind::Struct(sm) = &mut self.types[tid.0 as usize].kind {
                        if sm
                            .ops
                            .iter()
                            .any(|b| b.is_unary == is_unary && b.op == aop && b.rhs_ty == rhs_ty)
                        {
                            diags.error(
                                attr.span,
                                "types.struct.op",
                                "duplicate @op binding for the same operator and operand types",
                            );
                        } else {
                            sm.ops.push(StructOpBinding {
                                op: aop,
                                is_unary,
                                rhs_ty,
                                ret_ty,
                                fn_id: fid,
                                span: attr.span,
                            });
                            self.fns[fid.0 as usize].allow_unused = true;
                        }
                    }
                }
            }
        }

        // Resolve per-function `@with(exit_fn)` hooks.
        for (fid, exit_sym, span) in pending_with_exits {
            let (owner_type, first_param_ty) = {
                let sig = &self.fns[fid.0 as usize];
                (sig.owner_type, sig.params.first().map(|p| p.ty))
            };
            let Some(recv_ty) = first_param_ty else {
                diags.error(
                    span,
                    "items.hooks.scope",
                    "`@with(fn_name)` function must take at least one parameter (the receiver passed to the exit hook)",
                );
                continue;
            };
            let resolved_exit = owner_type
                .and_then(|ot| self.method_by_key.get(&(ot, exit_sym)).copied())
                .or_else(|| self.resolve_fn_in_file(span.file, exit_sym));
            if let Some(exit_fid) = resolved_exit {
                let exit_sig = &self.fns[exit_fid.0 as usize];
                let ok = (exit_sig.params.len() == 1 || exit_sig.params.len() == 2)
                    && exit_sig.params[0].mode == ParamMode::Mut
                    && exit_sig.params[0].ty == recv_ty;
                if !ok {
                    diags.error(
                        span,
                        "items.hooks.scope",
                        "`@with(fn_name)` exit function must have signature `fn(mut x: T) -> R` or `fn(mut x: T, s: S) -> R`",
                    );
                } else {
                    self.fns[fid.0 as usize].scope_exit_fn = Some(exit_fid);
                    self.fns[exit_fid.0 as usize].allow_unused = true;
                }
            } else {
                diags.error(
                    span,
                    "items.hooks.scope",
                    "`@with(fn_name)` exit function not found",
                );
            }
        }

        // Build dense O(1) `SymId`-indexed lookup tables for Pass 1.5 parallel Sema.
        let nsyms = self.interner.len();
        self.type_by_sym.clear();
        self.type_by_sym.resize(nsyms, u32::MAX);
        for (&sym, &tid) in &self.type_by_name {
            if (sym.0 as usize) < nsyms {
                self.type_by_sym[sym.0 as usize] = tid.0;
            }
        }
        self.fn_by_sym.clear();
        self.fn_by_sym.resize(nsyms, u32::MAX);
        for (&sym, &fid) in &self.fn_by_name {
            if (sym.0 as usize) < nsyms {
                self.fn_by_sym[sym.0 as usize] = fid.0;
            }
        }
        // Link every `asm <target>.<name>` to its matching `kernel <name>` and verify signatures.
        for (&(target, name), &asm_fid) in &self.asm_by_target_name {
            let asm_sig = &self.fns[asm_fid.0 as usize];
            let pkg = self.file_pkg(asm_sig.header_span.file);
            let kfid_opt = if self.multi_package {
                self.pkg_fns.get(&(pkg, name)).copied()
            } else {
                self.fn_by_name.get(&name).copied()
            };
            let Some(kfid) = kfid_opt else {
                let tstr = target.as_str();
                let fname = self.interner.resolve(name);
                diags.error(
                    asm_sig.header_span,
                    "asm.kernel.missing",
                    format!("`asm {tstr}.{fname}` has no matching `kernel {fname}` declaration"),
                );
                continue;
            };
            let ksig = &self.fns[kfid.0 as usize];
            if ksig.kind != crate::ast::FnKind::Kernel {
                let tstr = target.as_str();
                let fname = self.interner.resolve(name);
                diags.error(
                    asm_sig.header_span,
                    "asm.kernel.missing",
                    format!("`asm {tstr}.{fname}` requires `{fname}` to be declared with `kernel {fname}` (not `fn`)"),
                );
                continue;
            }
            let sig_matches = asm_sig.params.len() == ksig.params.len()
                && asm_sig.ret_ty == ksig.ret_ty
                && asm_sig
                    .params
                    .iter()
                    .zip(ksig.params.iter())
                    .all(|(a, k)| a.mode == k.mode && a.ty == k.ty);
            if !sig_matches {
                let tstr = target.as_str();
                let fname = self.interner.resolve(name);
                diags.error(
                    asm_sig.header_span,
                    "asm.sig.mismatch",
                    format!(
                        "`asm {tstr}.{fname}` signature does not match `kernel {fname}`"
                    ),
                );
                continue;
            }
            self.kernel_impls.entry(kfid).or_default().push((target, asm_fid));
        }
        // Precompute `BorrowPresence` for all global types once (O(N), cycle-safe).
        let ntypes = self.types.len();
        let mut bp = vec![0xFFu8; ntypes];
        fn fill_bp(tid: TypeId, types: &[TypeMeta], bp: &mut [u8]) -> u8 {
            let idx = tid.0 as usize;
            if idx >= types.len() {
                return 0;
            }
            let cur = bp[idx];
            if cur < 3 {
                return cur;
            }
            if cur == 0xFE {
                return 0; // Recursive back-edge
            }
            bp[idx] = 0xFE;
            let res = if tid == TypeId::STR {
                1
            } else {
                match &types[idx].kind {
                    TypeKind::Slice { .. } | TypeKind::View(_) => 2,
                    TypeKind::Array { elem, .. }
                    | TypeKind::Option(elem)
                    | TypeKind::Vec(elem) => fill_bp(*elem, types, bp),
                    TypeKind::Distinct { underlying, .. } if *underlying != TypeId::ERROR => {
                        fill_bp(*underlying, types, bp)
                    }
                    TypeKind::Table(tm) => fill_bp(tm.row_ty, types, bp),
                    TypeKind::Map(a, b) | TypeKind::Result(a, b) => {
                        fill_bp(*a, types, bp).max(fill_bp(*b, types, bp))
                    }
                    TypeKind::Tuple(elems) => {
                        let mut acc = 0u8;
                        for &e in elems {
                            acc = acc.max(fill_bp(e, types, bp));
                            if acc == 2 {
                                break;
                            }
                        }
                        acc
                    }
                    TypeKind::Struct(sm) => {
                        let mut acc = 0u8;
                        for f in &sm.fields {
                            acc = acc.max(fill_bp(f.ty, types, bp));
                            if acc == 2 {
                                break;
                            }
                        }
                        acc
                    }
                    TypeKind::Enum(em) => {
                        let mut acc = 0u8;
                        'variants: for v in &em.variants {
                            for &p in &v.payload {
                                acc = acc.max(fill_bp(p, types, bp));
                                if acc == 2 {
                                    break 'variants;
                                }
                            }
                        }
                        acc
                    }
                    _ => 0,
                }
            };
            bp[idx] = res;
            res
        }
        for i in 0..ntypes {
            if bp[i] == 0xFF {
                fill_bp(TypeId(i as u32), &self.types, &mut bp);
            }
        }
        self.borrow_presence = bp;
    }

    fn finish_enum(
        &mut self,
        full_src: &str,
        e: &EnumHeader,
        toks: &mut Tokens,
        ast: &mut AstArena,
        diags: &mut DiagBag,
    ) {
        let tid = self
            .resolve_type_in_file(e.span.file, e.name)
            .unwrap_or(TypeId::ERROR);
        let has_payload = e.variants.iter().any(|v| !v.payload.is_empty());
        let repr_ty = if let Some(tr) = e.repr_ty.as_ref() {
            let rt = self.resolve_type_ref(tr, diags);
            if has_payload {
                diags.error(
                    tr.span,
                    "types.enum.repr",
                    "explicit underlying integer type is only permitted on fieldless enums",
                );
                TypeId::I32
            } else if rt != TypeId::ERROR && !rt.is_int() {
                diags.error(
                    tr.span,
                    "types.enum.repr",
                    "enum underlying type must be a primitive integer type",
                );
                TypeId::I32
            } else {
                rt
            }
        } else {
            TypeId::I32
        };
        let any_explicit = e.variants.iter().any(|v| v.explicit_value_span.is_some());
        let all_explicit = e.variants.iter().all(|v| v.explicit_value_span.is_some());
        if any_explicit && !all_explicit {
            diags.error(
                e.span,
                "types.enum.repr",
                "if any enum variant has an explicit `= Expr` discriminant, every variant must specify one",
            );
        }
        if any_explicit && has_payload {
            diags.error(
                e.span,
                "types.enum.repr",
                "explicit discriminants are only permitted on fieldless enums",
            );
        }

        let mut variants = Vec::with_capacity(e.variants.len());
        let mut max_payload_size = 0u32;
        let mut max_payload_align = 1u32;
        let mut is_copy = true;

        for (idx, v) in e.variants.iter().enumerate() {
            let tag = if let Some(sp) = v.explicit_value_span {
                ast.clear();
                parse_expr_span(full_src, sp, toks, ast, &mut self.interner, diags)
                    .and_then(|eid| {
                        eval_const_expr(self, ast, eid, Some(repr_ty), &FxHashMap::default())
                    })
                    .and_then(|(_, cv)| match cv {
                        ConstVal::Int(n) => Some(n),
                        _ => None,
                    })
                    .unwrap_or_else(|| {
                        diags.error(
                            v.span,
                            "types.enum.repr",
                            "enum discriminant must be an integer constant",
                        );
                        idx as i64
                    })
            } else {
                idx as i64
            };

            let mut p_tys = Vec::with_capacity(v.payload.len());
            let mut p_offs = Vec::with_capacity(v.payload.len());
            let mut off = 0u32;
            for pt in &v.payload {
                let pty = self.resolve_type_ref(pt, diags);
                if self.type_contains_slice(pty) {
                    diags.error(
                        pt.span,
                        "types.slice.scope",
                        "lexically borrowed slice `[T]` cannot be stored in an `enum` payload",
                    );
                }
                let pm = self.type_meta(pty);
                max_payload_align = max_payload_align.max(pm.align);
                is_copy &= pm.is_copy;
                off = align_up(off, pm.align);
                p_offs.push(off);
                off += pm.size;
                p_tys.push(pty);
            }
            max_payload_size = max_payload_size.max(off);
            variants.push(EnumVariantMeta {
                name: v.name,
                tag,
                payload: p_tys,
                payload_offsets: p_offs,
            });
        }

        let (size, align, payload_offset) = if has_payload {
            let tag_size = 4u32;
            let align = max_payload_align.max(4);
            let p_off = align_up(tag_size, max_payload_align);
            let total = align_up(p_off + max_payload_size, align);
            (total, align, p_off)
        } else {
            let rm = self.type_meta(repr_ty);
            (rm.size, rm.align, 0)
        };

        let is_explicit = all_explicit && !e.variants.is_empty();
        let meta = &mut self.types[tid.0 as usize];
        meta.size = size;
        meta.align = align;
        meta.is_copy = is_copy;
        if let TypeKind::Enum(em) = &mut meta.kind {
            em.repr_ty = repr_ty;
            em.has_explicit_discriminants = is_explicit;
            em.has_payload = has_payload;
            em.payload_offset = payload_offset;
            em.variants = variants;
        }
        if is_explicit {
            let opt_tid = self.intern_option(tid);
            if let TypeKind::Enum(em) = &mut self.types[tid.0 as usize].kind {
                em.option_ty = opt_tid;
            }
        }
    }

    fn finish_flags(
        &mut self,
        full_src: &str,
        f: &FlagsHeader,
        toks: &mut Tokens,
        ast: &mut AstArena,
        diags: &mut DiagBag,
    ) {
        let tid = self
            .resolve_type_in_file(f.span.file, f.name)
            .unwrap_or(TypeId::ERROR);
        let repr_ty = if let Some(tr) = f.repr_ty.as_ref() {
            let rt = self.resolve_type_ref(tr, diags);
            if rt != TypeId::ERROR && !rt.is_int() {
                diags.error(
                    tr.span,
                    "types.flags.values",
                    "flags underlying type must be a primitive integer type",
                );
                TypeId::I32
            } else {
                rt
            }
        } else {
            TypeId::I32
        };
        let mut variants = Vec::with_capacity(f.variants.len());
        let mut prev_vals: FxHashMap<SymId, ConstVal> = FxHashMap::default();
        let mut next_bit = 0u32;

        for fv in &f.variants {
            let val = if let Some(sp) = fv.value_span {
                ast.clear();
                parse_expr_span(full_src, sp, toks, ast, &mut self.interner, diags)
                    .and_then(|eid| eval_const_expr(self, ast, eid, Some(repr_ty), &prev_vals))
                    .and_then(|(_, cv)| match cv {
                        ConstVal::Int(n) => Some(n),
                        _ => None,
                    })
                    .unwrap_or_else(|| {
                        diags.error(
                            fv.span,
                            "types.flags.values",
                            "flag value must be a compile-time integer",
                        );
                        0
                    })
            } else {
                let v = 1i64.wrapping_shl(next_bit);
                next_bit += 1;
                v
            };
            prev_vals.insert(fv.name, ConstVal::Int(val));
            variants.push((fv.name, val));
        }

        let rm = self.type_meta(repr_ty);
        let (sz, al) = (rm.size, rm.align);
        let meta = &mut self.types[tid.0 as usize];
        meta.size = sz;
        meta.align = al;
        meta.is_copy = true;
        if let TypeKind::Flags(fm) = &mut meta.kind {
            fm.repr_ty = repr_ty;
            fm.variants = variants;
        }
    }

    fn finish_distinct_type(&mut self, dt: &DistinctTypeHeader, diags: &mut DiagBag) {
        let tid = self
            .resolve_type_in_file(dt.span.file, dt.name)
            .unwrap_or(TypeId::ERROR);
        let underlying = self.resolve_type_ref(&dt.underlying, diags);
        if underlying == tid {
            diags.error(
                dt.span,
                "types.distinct.decl",
                "distinct type cannot recursively wrap itself",
            );
            return;
        }
        if self.type_contains_slice(underlying) {
            diags.error(
                dt.span,
                "types.slice.scope",
                "lexically borrowed slice `[T]` cannot be wrapped in a `type` declaration",
            );
        }
        let is_simd_attr = dt
            .attrs
            .iter()
            .any(|a| self.interner.resolve(a.name) == "simd");
        let mut is_simd = false;
        let (sz, mut al, cp) = {
            let um = self.type_meta(underlying);
            (um.size, um.align, um.is_copy)
        };
        if is_simd_attr {
            let valid = match self.type_meta(underlying).kind {
                TypeKind::Array { elem, len } => {
                    let elem_sz = self.type_meta(elem).size;
                    elem.is_numeric()
                        && len >= 2
                        && len.is_power_of_two()
                        && len.saturating_mul(elem_sz) <= 64
                }
                _ => false,
            };
            if !valid {
                diags.error(
                    dt.span,
                    "types.struct.simd",
                    "@simd type alias must wrap a fixed-size numeric array `[Scalar, N]` with power-of-two `N >= 2` and total size `<= 64` bytes",
                );
            } else {
                is_simd = true;
                al = sz.min(16).max(1);
            }
        }
        let meta = &mut self.types[tid.0 as usize];
        meta.size = sz;
        meta.align = al;
        meta.is_copy = cp;
        meta.kind = TypeKind::Distinct {
            underlying,
            is_simd,
        };
    }

    fn recompute_all_layouts(&mut self) {
        let n = self.types.len();
        for _ in 0..16 {
            let mut changed = false;
            for ti in 0..n {
                match &self.types[ti].kind {
                    TypeKind::Distinct {
                        underlying,
                        is_simd,
                    } if *underlying != TypeId::ERROR => {
                        let is_simd = *is_simd;
                        let um = &self.types[underlying.0 as usize];
                        let (sz, mut al, cp) = (um.size, um.align, um.is_copy);
                        if is_simd {
                            al = sz.min(16).max(1);
                        }
                        let m = &mut self.types[ti];
                        if m.size != sz || m.align != al || m.is_copy != cp {
                            m.size = sz;
                            m.align = al;
                            m.is_copy = cp;
                            changed = true;
                        }
                    }
                    TypeKind::Array { elem, len } => {
                        let (elem, len) = (*elem, *len);
                        let em = &self.types[elem.0 as usize];
                        let (sz, al, cp) = (em.size.saturating_mul(len), em.align, em.is_copy);
                        let m = &mut self.types[ti];
                        if m.size != sz || m.align != al || m.is_copy != cp {
                            m.size = sz;
                            m.align = al;
                            m.is_copy = cp;
                            changed = true;
                        }
                    }
                    TypeKind::Option(elem) => {
                        let elem = *elem;
                        let em = &self.types[elem.0 as usize];
                        let al = em.align.max(1);
                        let sz = align_up(align_up(1, al) + em.size, al);
                        let cp = em.is_copy;
                        let m = &mut self.types[ti];
                        if m.size != sz || m.align != al || m.is_copy != cp {
                            m.size = sz;
                            m.align = al;
                            m.is_copy = cp;
                            changed = true;
                        }
                    }
                    TypeKind::Result(ok, err) => {
                        let (ok, err) = (*ok, *err);
                        let om = &self.types[ok.0 as usize];
                        let em = &self.types[err.0 as usize];
                        let al = om.align.max(em.align).max(1);
                        let sz = align_up(align_up(1, al) + om.size.max(em.size), al);
                        let cp = om.is_copy && em.is_copy;
                        let m = &mut self.types[ti];
                        if m.size != sz || m.align != al || m.is_copy != cp {
                            m.size = sz;
                            m.align = al;
                            m.is_copy = cp;
                            changed = true;
                        }
                    }
                    TypeKind::Tuple(tids) => {
                        let mut offset = 0u32;
                        let mut max_align = 1u32;
                        let mut is_copy = true;
                        for &t in tids {
                            let fm = &self.types[t.0 as usize];
                            max_align = max_align.max(fm.align);
                            offset = align_up(offset, fm.align) + fm.size;
                            is_copy &= fm.is_copy;
                        }
                        let sz = align_up(offset, max_align);
                        let m = &mut self.types[ti];
                        if m.size != sz || m.align != max_align || m.is_copy != is_copy {
                            m.size = sz;
                            m.align = max_align;
                            m.is_copy = is_copy;
                            changed = true;
                        }
                    }
                    TypeKind::Enum(em) if em.has_payload => {
                        let mut max_payload_align = 1u32;
                        let mut max_payload_size = 0u32;
                        let mut is_copy = true;
                        let mut offsets_changed = false;
                        for v in &em.variants {
                            let mut off = 0u32;
                            for (pi, &pty) in v.payload.iter().enumerate() {
                                let pm = &self.types[pty.0 as usize];
                                max_payload_align = max_payload_align.max(pm.align);
                                is_copy &= pm.is_copy;
                                off = align_up(off, pm.align);
                                if v.payload_offsets.get(pi).copied() != Some(off) {
                                    offsets_changed = true;
                                }
                                off += pm.size;
                            }
                            max_payload_size = max_payload_size.max(off);
                        }
                        let align = max_payload_align.max(4);
                        let p_off = align_up(4, max_payload_align);
                        let total = align_up(p_off + max_payload_size, align);
                        let m = &self.types[ti];
                        if m.size != total
                            || m.align != align
                            || m.is_copy != is_copy
                            || em.payload_offset != p_off
                            || offsets_changed
                        {
                            let mut new_variants = em.variants.clone();
                            for v in &mut new_variants {
                                let mut off = 0u32;
                                v.payload_offsets.clear();
                                for &pty in &v.payload {
                                    let pm = &self.types[pty.0 as usize];
                                    off = align_up(off, pm.align);
                                    v.payload_offsets.push(off);
                                    off += pm.size;
                                }
                            }
                            let meta = &mut self.types[ti];
                            meta.size = total;
                            meta.align = align;
                            meta.is_copy = is_copy;
                            if let TypeKind::Enum(em_mut) = &mut meta.kind {
                                em_mut.payload_offset = p_off;
                                em_mut.variants = new_variants;
                            }
                            changed = true;
                        }
                    }
                    TypeKind::Struct(sm) if !sm.is_simd => {
                        let repr_c = sm.repr_c;
                        let mut fields = sm.fields.clone();
                        if !repr_c {
                            fields.sort_by(|a, b| {
                                let aa = self.types[a.ty.0 as usize].align;
                                let ba = self.types[b.ty.0 as usize].align;
                                ba.cmp(&aa).then(a.decl_index.cmp(&b.decl_index))
                            });
                        }
                        let mut offset = 0u32;
                        let mut max_align = 1u32;
                        let mut is_copy = self.types[ti].is_copy;
                        for f in &mut fields {
                            let fm = &self.types[f.ty.0 as usize];
                            max_align = max_align.max(fm.align);
                            offset = align_up(offset, fm.align);
                            f.offset = offset;
                            offset += fm.size;
                            is_copy &= fm.is_copy;
                        }
                        let total_size = align_up(offset, max_align);
                        let layout_changed = self.types[ti].size != total_size
                            || self.types[ti].align != max_align
                            || self.types[ti].is_copy != is_copy
                            || sm.fields.len() != fields.len()
                            || sm
                                .fields
                                .iter()
                                .zip(fields.iter())
                                .any(|(a, b)| a.name != b.name || a.offset != b.offset);
                        if layout_changed {
                            let meta = &mut self.types[ti];
                            meta.size = total_size;
                            meta.align = max_align;
                            meta.is_copy = is_copy;
                            if let TypeKind::Struct(sm_mut) = &mut meta.kind {
                                sm_mut.fields = fields;
                            }
                            changed = true;
                        }
                    }
                    _ => {}
                }
            }
            if !changed {
                break;
            }
        }
        // Re-flatten `Table[T]` columns now that all forward-referenced structs
        // and their field offsets/sizes have converged.
        for ti in 0..n {
            let row_ty = match &self.types[ti].kind {
                TypeKind::Table(tm) => tm.row_ty,
                _ => continue,
            };
            let mut cols = Vec::new();
            self.flatten_table_columns(row_ty, 0, &mut Vec::new(), &mut cols);
            if let TypeKind::Table(tm) = &mut self.types[ti].kind {
                tm.cols = cols;
            }
        }
    }

    fn finish_struct(&mut self, s: &StructHeader, diags: &mut DiagBag) {
        let tid = self
            .resolve_type_in_file(s.span.file, s.name)
            .unwrap_or(TypeId::ERROR);
        let mut fields = Vec::with_capacity(s.fields.len());
        for (i, f) in s.fields.iter().enumerate() {
            let fty = self.resolve_type_ref(&f.ty, diags);
            // `types.slice.scope`: slices CANNOT be stored in structs!
            if self.type_contains_slice(fty) {
                diags.error(
                    f.span,
                    "types.slice.scope",
                    "lexically borrowed slice `[T]` cannot be stored in a `struct`",
                );
            }
            let is_packed = has_attr_arg(&f.attrs, &self.interner, "packed", None);
            if is_packed
                && !matches!(self.type_meta(fty).kind, TypeKind::Struct(_))
                && fty != TypeId::ERROR
            {
                diags.error(
                    f.span,
                    "data.table.packed",
                    "`@packed` can only be applied to nested `struct` fields",
                );
            }
            fields.push(StructFieldMeta {
                name: f.name,
                ty: fty,
                offset: 0,
                decl_index: i as u32,
                is_packed,
                default_val: None,
                default_span: f.default_span,
            });
        }
        self.compute_struct_layout(tid, fields, s.span, diags);
    }

    fn resolve_all_struct_defaults<'a>(
        &mut self,
        src_for: &impl Fn(FileId) -> &'a str,
        toks: &mut Tokens,
        ast: &mut AstArena,
        diags: &mut DiagBag,
    ) {
        let n = self.types.len();
        let mut state = vec![0u8; n];
        for ti in 0..n {
            if matches!(self.types[ti].kind, TypeKind::Struct(_)) {
                self.resolve_struct_defaults_rec(
                    TypeId(ti as u32),
                    &mut state,
                    src_for,
                    toks,
                    ast,
                    diags,
                );
            }
        }
    }

    fn ensure_type_defaults_resolved<'a>(
        &mut self,
        ty: TypeId,
        state: &mut Vec<u8>,
        src_for: &impl Fn(FileId) -> &'a str,
        toks: &mut Tokens,
        ast: &mut AstArena,
        diags: &mut DiagBag,
    ) {
        let idx = ty.0 as usize;
        if idx >= self.types.len() {
            return;
        }
        if idx >= state.len() {
            state.resize(self.types.len(), 0);
        }
        if state[idx] != 0 {
            return;
        }
        match &self.types[idx].kind {
            TypeKind::Struct(_) => {
                self.resolve_struct_defaults_rec(ty, state, src_for, toks, ast, diags);
                return;
            }
            TypeKind::Distinct { underlying, .. } => {
                state[idx] = 1;
                let u = *underlying;
                self.ensure_type_defaults_resolved(u, state, src_for, toks, ast, diags);
            }
            TypeKind::Array { elem, .. } => {
                state[idx] = 1;
                let e = *elem;
                self.ensure_type_defaults_resolved(e, state, src_for, toks, ast, diags);
            }
            TypeKind::Option(inner) => {
                state[idx] = 1;
                let i = *inner;
                self.ensure_type_defaults_resolved(i, state, src_for, toks, ast, diags);
            }
            TypeKind::Result(ok, err) => {
                state[idx] = 1;
                let (o, e) = (*ok, *err);
                self.ensure_type_defaults_resolved(o, state, src_for, toks, ast, diags);
                self.ensure_type_defaults_resolved(e, state, src_for, toks, ast, diags);
            }
            TypeKind::Tuple(elems) => {
                state[idx] = 1;
                let es = elems.clone();
                for e in es {
                    self.ensure_type_defaults_resolved(e, state, src_for, toks, ast, diags);
                }
            }
            TypeKind::Enum(em) => {
                state[idx] = 1;
                let payload_tys: Vec<TypeId> = em
                    .variants
                    .iter()
                    .flat_map(|v| v.payload.iter().copied())
                    .collect();
                for pt in payload_tys {
                    self.ensure_type_defaults_resolved(pt, state, src_for, toks, ast, diags);
                }
            }
            _ => {}
        }
        state[idx] = 2;
    }

    fn resolve_struct_defaults_rec<'a>(
        &mut self,
        tid: TypeId,
        state: &mut Vec<u8>,
        src_for: &impl Fn(FileId) -> &'a str,
        toks: &mut Tokens,
        ast: &mut AstArena,
        diags: &mut DiagBag,
    ) {
        let idx = tid.0 as usize;
        if idx >= state.len() {
            state.resize(self.types.len(), 0);
        }
        if idx >= state.len() || state[idx] != 0 {
            return;
        }
        state[idx] = 1;
        let (field_info, has_defaults): (Vec<(TypeId, Option<Span>)>, bool) =
            match &self.types[idx].kind {
                TypeKind::Struct(sm) if !sm.fields.is_empty() => {
                    let mut has_def = false;
                    let info = sm
                        .fields
                        .iter()
                        .map(|f| {
                            if f.default_span.is_some() {
                                has_def = true;
                            }
                            (f.ty, f.default_span)
                        })
                        .collect();
                    (info, has_def)
                }
                _ => {
                    state[idx] = 2;
                    return;
                }
            };
        for &(fty, _) in &field_info {
            self.ensure_type_defaults_resolved(fty, state, src_for, toks, ast, diags);
        }
        if has_defaults {
            for (i, &(fty, default_span)) in field_info.iter().enumerate() {
                let Some(sp) = default_span else {
                    continue;
                };
                let full_src = src_for(sp.file);
                let raw = &full_src[sp.start as usize..sp.end as usize];
                let default_val = if let Some(cv) = fast_eval_simple_const(raw, fty) {
                    Some(cv)
                } else {
                    ast.clear();
                    parse_expr_span(full_src, sp, toks, ast, &mut self.interner, diags)
                        .and_then(|eid| {
                            eval_const_expr(self, ast, eid, Some(fty), &FxHashMap::default())
                        })
                        .map(|(_, cv)| cv)
                };
                if let TypeKind::Struct(sm) = &mut self.types[idx].kind {
                    sm.fields[i].default_val = default_val;
                }
            }
        }
        state[idx] = 2;
    }

    fn scan_leading_set_params(
        &mut self,
        full_src: &str,
        body_span: Span,
        toks: &mut Tokens,
        ast: &mut AstArena,
        parser_scratch: &mut ParserScratch,
        diags: &mut DiagBag,
    ) -> Vec<SetFieldSig> {
        let bytes = full_src.as_bytes();
        let mut pos = body_span.start as usize;
        let end = (body_span.end as usize).min(bytes.len());
        let mut out = Vec::new();
        let mut seen: Vec<SymId> = Vec::new();
        let mut body_indent: Option<usize> = None;

        while pos < end {
            let line_start = pos;
            let mut col = 0usize;
            while pos < end {
                match bytes[pos] {
                    b' ' => {
                        col += 1;
                        pos += 1;
                    }
                    b'\t' => {
                        col += 4;
                        pos += 1;
                    }
                    _ => break,
                }
            }
            if pos >= end {
                break;
            }
            if bytes[pos] == b'\n' || bytes[pos] == b'\r' || bytes[pos] == b'#' {
                let nl = crate::lexer::find_newline(bytes, pos);
                pos = if nl < end { nl + 1 } else { end };
                continue;
            }
            let base_col = *body_indent.get_or_insert(col);
            let is_set_line = pos + 4 <= end
                && (&bytes[pos..pos + 4] == b"set " || &bytes[pos..pos + 4] == b"set:");
            if !is_set_line {
                break;
            }

            let nl = crate::lexer::find_newline(bytes, pos);
            let line_end = nl.min(end);

            // Zero-lex fast path for single-line `set name: Type = literal` (99%+ of `set` clauses).
            if &bytes[pos..pos + 4] == b"set " {
                let rest = &full_src[pos + 4..line_end];
                // Strip trailing `#` comment if any (outside quotes, simple check).
                let rest_no_comment = if let Some(h) = rest.find('#') {
                    if !rest[..h].contains('"') {
                        &rest[..h]
                    } else {
                        rest
                    }
                } else {
                    rest
                };
                let rest_trimmed = rest_no_comment.trim();
                if !rest_trimmed.starts_with("..") {
                    if let Some((lhs, rhs)) = rest_trimmed.split_once('=') {
                        if let Some((name_part, ty_part)) = lhs.split_once(':') {
                            let fname_str = name_part.trim();
                            let ty_str = ty_part.trim();
                            let valid_ident = !fname_str.is_empty()
                                && fname_str
                                    .bytes()
                                    .enumerate()
                                    .all(|(i, b)| {
                                        b.is_ascii_alphabetic()
                                            || b == b'_'
                                            || (i > 0 && b.is_ascii_digit())
                                    });
                            if valid_ident && !ty_str.is_empty() {
                                if let Some(ty_sym) = self.interner.lookup(ty_str) {
                                    if let Some(&fty) = self.type_by_name.get(&ty_sym) {
                                        if let Some(val) = fast_eval_simple_const(rhs, fty) {
                                            let fname = self.interner.intern(fname_str);
                                            if seen.contains(&fname) {
                                                diags.error(
                                                    Span::new(
                                                        body_span.file,
                                                        pos as u32,
                                                        line_end as u32,
                                                    ),
                                                    "items.fn.set.errors",
                                                    "duplicate `set` parameter name",
                                                );
                                            } else {
                                                seen.push(fname);
                                                out.push(SetFieldSig {
                                                    name: fname,
                                                    ty: fty,
                                                    default_val: val,
                                                    spread_alias: None,
                                                    spread_struct: None,
                                                });
                                            }
                                            pos = if nl < end { nl + 1 } else { end };
                                            continue;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }

            // Fallback for `set:` blocks, `set ..Struct(...)` spreads, or complex expressions:
            // scan only to the end of the leading `set` region instead of lexing the whole body!
            let mut set_end = if nl < end { nl + 1 } else { end };
            let mut scan = set_end;
            while scan < end {
                let s_line_start = scan;
                let mut scol = 0usize;
                while scan < end {
                    match bytes[scan] {
                        b' ' => {
                            scol += 1;
                            scan += 1;
                        }
                        b'\t' => {
                            scol += 4;
                            scan += 1;
                        }
                        _ => break,
                    }
                }
                if scan >= end {
                    set_end = end;
                    break;
                }
                let snl = crate::lexer::find_newline(bytes, scan);
                let next_scan = if snl < end { snl + 1 } else { end };
                if bytes[scan] == b'\n' || bytes[scan] == b'\r' || bytes[scan] == b'#' {
                    scan = next_scan;
                    continue;
                }
                if scol > base_col
                    || (scol == base_col
                        && scan + 4 <= end
                        && (&bytes[scan..scan + 4] == b"set "
                            || &bytes[scan..scan + 4] == b"set:"))
                {
                    set_end = next_scan;
                    scan = next_scan;
                    continue;
                }
                set_end = s_line_start;
                break;
            }

            ast.clear();
            let mut tmp_diags = DiagBag::default();
            let set_span = Span::new(body_span.file, line_start as u32, set_end as u32);
            let set_range = crate::parser::parse_leading_set_params(
                full_src,
                set_span,
                toks,
                ast,
                parser_scratch,
                &mut self.interner,
                &mut tmp_diags,
            );

            if tmp_diags.has_errors() {
                diags.extend(tmp_diags);
            }

            let empty_consts = FxHashMap::default();
            let params: Vec<SetParam> = ast.set_params[set_range.as_usize()].to_vec();
            for sp in params {
                match sp {
                    SetParam::Field {
                        name,
                        ty,
                        default_expr,
                        span,
                    } => {
                        let fty = self.resolve_type_ref(&ast.type_refs[ty.0 as usize], diags);
                        let default_val = match eval_const_expr(
                            self,
                            ast,
                            default_expr,
                            Some(fty),
                            &empty_consts,
                        ) {
                            Some((got_ty, cv))
                                if fty == TypeId::ERROR
                                    || const_type_compatible(self, got_ty, fty) =>
                            {
                                cv
                            }
                            Some((got_ty, _)) => {
                                diags.error(
                                    span,
                                    "items.fn.set.errors",
                                    format!(
                                        "`set` default value type mismatch: expected `{}`, found `{}`",
                                        self.format_type(None, fty),
                                        self.format_type(None, got_ty)
                                    ),
                                );
                                ConstVal::Int(0)
                            }
                            None => {
                                if fty != TypeId::ERROR {
                                    diags.error(
                                        span,
                                        "items.fn.set.errors",
                                        "`set` default value must be a compile-time constant",
                                    );
                                }
                                ConstVal::Int(0)
                            }
                        };
                        if seen.contains(&name) {
                            diags.error(
                                span,
                                "items.fn.set.errors",
                                "duplicate `set` parameter name",
                            );
                        } else {
                            seen.push(name);
                            out.push(SetFieldSig {
                                name,
                                ty: fty,
                                default_val,
                                spread_alias: None,
                                spread_struct: None,
                            });
                        }
                    }
                    SetParam::Spread {
                        struct_name,
                        has_parens,
                        has_default,
                        overrides,
                        alias,
                        span,
                    } => {
                        let Some(&stid) = self.type_by_name.get(&struct_name) else {
                            continue;
                        };
                        let TypeKind::Struct(sm) = self.type_meta(stid).kind.clone() else {
                            continue;
                        };
                        let ov_args = &ast.call_args[overrides.as_usize()];
                        let sname = self.interner.resolve(struct_name).to_string();
                        let mut seen_ov: Vec<SymId> = Vec::new();
                        for ov in ov_args {
                            match ov.name {
                                None => {
                                    diags.error(
                                        ov.span,
                                        "items.fn.set.errors",
                                        "`set` spread overrides must be named",
                                    );
                                }
                                Some(name) => {
                                    if seen_ov.contains(&name) {
                                        let fname = self.interner.resolve(name);
                                        diags.error(
                                            ov.span,
                                            "items.fn.set.errors",
                                            format!(
                                                "duplicate override for field `{fname}` in `set` spread of `{sname}`"
                                            ),
                                        );
                                    } else {
                                        seen_ov.push(name);
                                        if !sm.fields.iter().any(|sf| sf.name == name) {
                                            let fname = self.interner.resolve(name);
                                            diags.error(
                                                ov.span,
                                                "items.fn.set.errors",
                                                format!(
                                                    "unknown field `{fname}` in `set` spread of `{sname}`"
                                                ),
                                            );
                                        }
                                    }
                                }
                            }
                        }
                        let mut reported_missing_default = false;
                        for sf in &sm.fields {
                            if seen.contains(&sf.name) {
                                diags.error(
                                    span,
                                    "items.fn.set.errors",
                                    "duplicate `set` parameter name exposed by spread",
                                );
                            } else {
                                seen.push(sf.name);
                                let default_val = if let Some(ov) =
                                    ov_args.iter().find(|a| a.name == Some(sf.name))
                                {
                                    match eval_const_expr(
                                        self,
                                        ast,
                                        ov.expr,
                                        Some(sf.ty),
                                        &empty_consts,
                                    ) {
                                        Some((got_ty, cv))
                                            if sf.ty == TypeId::ERROR
                                                || const_type_compatible(self, got_ty, sf.ty) =>
                                        {
                                            cv
                                        }
                                        Some((got_ty, _)) => {
                                            diags.error(
                                                ov.span,
                                                "items.fn.set.errors",
                                                format!(
                                                    "`set` spread override type mismatch: expected `{}`, found `{}`",
                                                    self.format_type(None, sf.ty),
                                                    self.format_type(None, got_ty)
                                                ),
                                            );
                                            sf.default_val.unwrap_or(ConstVal::Int(0))
                                        }
                                        None => {
                                            diags.error(
                                                ov.span,
                                                "items.fn.set.errors",
                                                "`set` spread override default must be a compile-time constant",
                                            );
                                            sf.default_val.unwrap_or(ConstVal::Int(0))
                                        }
                                    }
                                } else if let Some(dv) = sf.default_val {
                                    if has_parens && !has_default && !reported_missing_default {
                                        reported_missing_default = true;
                                        let fname = self.interner.resolve(sf.name);
                                        diags.error(
                                            span,
                                            "items.fn.set.errors",
                                            format!(
                                                "omitted field `{fname}` in `set ..{sname}(...)` requires trailing `..default`"
                                            ),
                                        );
                                    }
                                    dv
                                } else {
                                    let fname = self.interner.resolve(sf.name);
                                    diags.error(
                                        span,
                                        "items.fn.set.errors",
                                        format!(
                                            "field `{fname}` of `{sname}` has no declared default value and cannot be omitted in `set ..{sname}`"
                                        ),
                                    );
                                    ConstVal::Int(0)
                                };
                                out.push(SetFieldSig {
                                    name: sf.name,
                                    ty: sf.ty,
                                    default_val,
                                    spread_alias: alias,
                                    spread_struct: Some(stid),
                                });
                            }
                        }
                    }
                }
            }
            break;
        }
        out
    }

    pub fn type_contains_slice(&self, ty: TypeId) -> bool {
        type_contains_slice_with(ty, false, &|t| self.type_meta(t))
    }

    pub fn type_contains_mut_slice(&self, ty: TypeId) -> bool {
        type_contains_slice_with(ty, true, &|t| self.type_meta(t))
    }

    pub fn is_c_abi_compatible(&self, ty: TypeId) -> bool {
        if ty == TypeId::VOID || ty == TypeId::BOOL || ty.is_numeric() {
            return true;
        }
        match &self.type_meta(ty).kind {
            TypeKind::Ptr(_) => true,
            TypeKind::FnPtr(fp) => fp.is_extern,
            TypeKind::Struct(sm) => {
                sm.repr_c && sm.fields.iter().all(|f| self.is_c_abi_compatible(f.ty))
            }
            TypeKind::Enum(em) => em.has_explicit_discriminants && !em.has_payload,
            TypeKind::Flags(_) => true,
            TypeKind::Array { elem, .. } => self.is_c_abi_compatible(*elem),
            TypeKind::Distinct { underlying, .. } if *underlying != TypeId::ERROR => {
                self.is_c_abi_compatible(*underlying)
            }
            _ => false,
        }
    }

    pub fn intern_option(&mut self, elem: TypeId) -> TypeId {
        let key = CompositeKey::Option(elem);
        if let Some(&tid) = self.composite_cache.get(&key) {
            return tid;
        }
        let m = self.type_meta(elem);
        let align = m.align.max(1);
        let size = align_up(align_up(1, align) + m.size, align);
        let is_copy = m.is_copy;
        let tid = self.intern_composite(TypeKind::Option(elem), size, align, is_copy);
        self.composite_cache.insert(key, tid);
        tid
    }

    pub fn intern_result(&mut self, ok: TypeId, err: TypeId) -> TypeId {
        let key = CompositeKey::Result(ok, err);
        if let Some(&tid) = self.composite_cache.get(&key) {
            return tid;
        }
        let om = self.type_meta(ok);
        let em = self.type_meta(err);
        let align = om.align.max(em.align).max(1);
        let payload = om.size.max(em.size);
        let size = align_up(align_up(1, align) + payload, align);
        let is_copy = om.is_copy && em.is_copy;
        let tid = self.intern_composite(TypeKind::Result(ok, err), size, align, is_copy);
        self.composite_cache.insert(key, tid);
        tid
    }

    pub fn intern_slice(&mut self, elem: TypeId, is_mut: bool) -> TypeId {
        let key = CompositeKey::Slice(elem, is_mut);
        if let Some(&tid) = self.composite_cache.get(&key) {
            return tid;
        }
        let tid = self.intern_composite(TypeKind::Slice { elem, is_mut }, 16, 8, !is_mut);
        self.composite_cache.insert(key, tid);
        tid
    }

    pub fn intern_array(&mut self, elem: TypeId, len: u32) -> TypeId {
        let key = CompositeKey::Array(elem, len);
        if let Some(&tid) = self.composite_cache.get(&key) {
            return tid;
        }
        let m = self.type_meta(elem);
        let size = m.size.saturating_mul(len);
        let align = m.align;
        let is_copy = m.is_copy;
        let tid = self.intern_composite(TypeKind::Array { elem, len }, size, align, is_copy);
        self.composite_cache.insert(key, tid);
        tid
    }

    pub fn intern_fn_ptr(&mut self, meta: FnPtrMeta) -> TypeId {
        let key = CompositeKey::FnPtr(meta.clone());
        if let Some(&tid) = self.composite_cache.get(&key) {
            return tid;
        }
        let tid = self.intern_composite(TypeKind::FnPtr(meta), 8, 8, true);
        self.composite_cache.insert(key, tid);
        tid
    }

    pub fn resolve_array_len_with<I: SymInterner>(
        &self,
        alen: ArrayLen,
        span: Span,
        interner: &I,
        diags: &mut DiagBag,
    ) -> u32 {
        match alen {
            ArrayLen::Lit(n) => n,
            ArrayLen::Const(sym) => match self.consts.get(&sym) {
                Some((_, ConstVal::Int(n))) if *n >= 0 && *n <= u32::MAX as i64 => *n as u32,
                _ => {
                    let name = interner.resolve_sym(sym);
                    diags.error(
                        span,
                        "types.array.layout",
                        format!("array length `{name}` must be a non-negative integer `const`"),
                    );
                    0
                }
            },
        }
    }

    pub fn resolve_array_len(&self, alen: ArrayLen, span: Span, diags: &mut DiagBag) -> u32 {
        self.resolve_array_len_with(alen, span, &self.interner, diags)
    }

    fn resolve_view_cols(
        &mut self,
        name: SymId,
        view_decls: &FxHashMap<SymId, &ViewHeader>,
        resolved: &mut FxHashMap<SymId, Vec<ViewColMeta>>,
        visiting: &mut Vec<SymId>,
        diags: &mut DiagBag,
    ) -> Vec<ViewColMeta> {
        if let Some(cols) = resolved.get(&name) {
            return cols.clone();
        }
        let Some(&v) = view_decls.get(&name) else {
            return Vec::new();
        };
        visiting.push(name);
        let mut cols: Vec<ViewColMeta> = Vec::new();
        let mut merge_col = |c: ViewColMeta, span: Span, diags: &mut DiagBag| {
            if let Some(existing) = cols.iter_mut().find(|e| e.path == c.path) {
                if existing.ty != c.ty && existing.ty != TypeId::ERROR && c.ty != TypeId::ERROR {
                    diags.error(
                        span,
                        "data.view.compose",
                        "conflicting column types when composing `view`",
                    );
                }
                existing.is_mut |= c.is_mut;
            } else {
                cols.push(c);
            }
        };
        for &(base_name, esp) in &v.embeds {
            if visiting.contains(&base_name) {
                let bname = self.interner.resolve(base_name).to_string();
                diags.error(
                    esp,
                    "data.view.compose",
                    format!("cyclic `view` composition involving `{bname}`"),
                );
                continue;
            }
            if !view_decls.contains_key(&base_name) {
                let bname = self.interner.resolve(base_name).to_string();
                diags.error(
                    esp,
                    "data.view.compose",
                    format!("unknown `view` `{bname}` in `..{bname}`"),
                );
                continue;
            }
            let base_cols = self.resolve_view_cols(base_name, view_decls, resolved, visiting, diags);
            for bc in base_cols {
                merge_col(bc, esp, diags);
            }
        }
        for vf in &v.fields {
            let fty = self.resolve_type_ref(&vf.ty, diags);
            if !vf.is_packed && matches!(self.type_meta(fty).kind, TypeKind::Struct(_)) {
                let mut flat = Vec::new();
                let mut prefix = vf.path.clone();
                self.flatten_table_columns(fty, 0, &mut prefix, &mut flat);
                for fc in flat {
                    merge_col(
                        ViewColMeta {
                            path: fc.path,
                            ty: fc.ty,
                            is_mut: vf.is_mut,
                            group_ty: Some(fty),
                            struct_offset: fc.struct_offset,
                        },
                        vf.span,
                        diags,
                    );
                }
            } else {
                merge_col(
                    ViewColMeta {
                        path: vf.path.clone(),
                        ty: fty,
                        is_mut: vf.is_mut,
                        group_ty: None,
                        struct_offset: 0,
                    },
                    vf.span,
                    diags,
                );
            }
        }
        visiting.pop();
        resolved.insert(name, cols.clone());
        cols
    }

    pub fn resolve_type_ref(&mut self, tr: &TypeRef, diags: &mut DiagBag) -> TypeId {
        match &tr.kind {
            TypeRefKind::Named(sym) => {
                if let Some(tid) = self.resolve_type_in_file(tr.span.file, *sym) {
                    tid
                } else {
                    let name = self.interner.resolve(*sym).to_string();
                    diags.error(tr.span, "types.resolve", format!("unknown type `{name}`"));
                    TypeId::ERROR
                }
            }
            TypeRefKind::Qualified(pkg_sym, ty_sym) => {
                if let Some(tid) = self.resolve_qualified_type(tr.span.file, *pkg_sym, *ty_sym) {
                    tid
                } else {
                    let p = self.interner.resolve(*pkg_sym);
                    let t = self.interner.resolve(*ty_sym);
                    diags.error(
                        tr.span,
                        "types.resolve",
                        format!("unknown qualified type `{p}.{t}`"),
                    );
                    TypeId::ERROR
                }
            }
            TypeRefKind::Slice(inner) => {
                let elem = self.resolve_type_ref(inner, diags);
                self.intern_slice(elem, false)
            }
            TypeRefKind::MutSlice(inner) => {
                let elem = self.resolve_type_ref(inner, diags);
                self.intern_slice(elem, true)
            }
            TypeRefKind::Array(inner, alen) => {
                let elem = self.resolve_type_ref(inner, diags);
                if self.type_contains_slice(elem) {
                    diags.error(
                        tr.span,
                        "types.slice.scope",
                        "lexically borrowed slice `[T]` cannot be stored in a fixed-size array",
                    );
                }
                let len = self.resolve_array_len(*alen, tr.span, diags);
                self.intern_array(elem, len)
            }
            TypeRefKind::Tuple(elems) => {
                let tids: Vec<TypeId> = elems
                    .iter()
                    .map(|e| self.resolve_type_ref(e, diags))
                    .collect();
                let mut offset = 0u32;
                let mut max_align = 1u32;
                let mut is_copy = true;
                for &t in &tids {
                    let m = self.type_meta(t);
                    max_align = max_align.max(m.align);
                    offset = align_up(offset, m.align) + m.size;
                    is_copy &= m.is_copy;
                }
                let size = align_up(offset, max_align);
                self.intern_composite(TypeKind::Tuple(tids), size, max_align, is_copy)
            }
            TypeRefKind::FnPtr {
                params,
                ret,
                is_extern,
            } => {
                if *is_extern && self.profile == CompileProfile::Sandbox {
                    diags.error(
                        tr.span,
                        "ffi.profiles",
                        "`extern fn` types are forbidden in the `sandbox` profile",
                    );
                }
                let mut resolved_params = Vec::with_capacity(params.len());
                for (mode, pt) in params {
                    let pty = self.resolve_type_ref(pt, diags);
                    if *is_extern && pty != TypeId::ERROR && !self.is_c_abi_compatible(pty) {
                        diags.error(
                            pt.span,
                            "ffi.extern.abi",
                            "`extern fn` parameter must be C-ABI-compatible",
                        );
                    }
                    resolved_params.push((*mode, pty));
                }
                let ret_ty = ret
                    .as_ref()
                    .map(|r| self.resolve_type_ref(r, diags))
                    .unwrap_or(TypeId::VOID);
                if *is_extern && ret_ty != TypeId::ERROR && !self.is_c_abi_compatible(ret_ty) {
                    diags.error(
                        tr.span,
                        "ffi.extern.abi",
                        "`extern fn` return type must be C-ABI-compatible",
                    );
                }
                self.intern_fn_ptr(FnPtrMeta {
                    params: resolved_params,
                    ret: ret_ty,
                    is_extern: *is_extern,
                })
            }
            TypeRefKind::ConstInt(_) => TypeId::ERROR,
            TypeRefKind::Generic(name, args) => {
                let gname = self.interner.resolve(*name).to_string();
                if gname == "Mask" && args.len() == 1 {
                    let n = match &args[0].kind {
                        TypeRefKind::ConstInt(k) => Some(*k),
                        TypeRefKind::Named(sym) => match self.consts.get(sym) {
                            Some((_, ConstVal::Int(k))) if *k > 0 => Some(*k as u32),
                            _ => None,
                        },
                        _ => None,
                    };
                    if let Some(lanes) = n.filter(|&k| (2..=64).contains(&k)) {
                        let k = CompositeKey::Mask(lanes as u8);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::Mask(lanes as u8), 8, 8, true);
                        self.composite_cache.insert(k, t);
                        return t;
                    }
                    diags.error(
                        tr.span,
                        "types.simd.mask",
                        "`Mask[N]` requires a constant lane count `N` in `2..=64`",
                    );
                    return TypeId::ERROR;
                }
                if gname == "Soa" && args.len() == 2 {
                    let elem = self.resolve_type_ref(&args[0], diags);
                    let n = match &args[1].kind {
                        TypeRefKind::ConstInt(k) => Some(*k),
                        TypeRefKind::Named(sym) => match self.consts.get(sym) {
                            Some((_, ConstVal::Int(k))) if *k > 0 => Some(*k as u32),
                            _ => None,
                        },
                        _ => None,
                    };
                    let Some(lanes) = n.filter(|&k| k >= 2 && k.is_power_of_two() && k <= 64) else {
                        diags.error(
                            tr.span,
                            "types.simd.soa",
                            "`Soa[T, N]` requires a power-of-two lane count `N` in `2..=64`",
                        );
                        return TypeId::ERROR;
                    };
                    let mut total_sz = 0u32;
                    let elem_meta = self.type_meta(elem);
                    let valid_struct = elem_meta.is_copy
                        && match &elem_meta.kind {
                            TypeKind::Struct(sm)
                                if sm.drop_fn.is_none()
                                    && (2..=4).contains(&sm.fields.len())
                                    && sm.fields.iter().all(|f| f.ty.is_numeric())
                                    && sm.fields.iter().all(|f| f.ty == sm.fields[0].ty) =>
                            {
                                let fsz = self.type_meta(sm.fields[0].ty).size;
                                if lanes * fsz <= 64 {
                                    total_sz = (sm.fields.len() as u32) * lanes * fsz;
                                }
                                total_sz > 0
                            }
                            _ => false,
                        };
                    if elem != TypeId::ERROR && !valid_struct {
                        diags.error(
                            tr.span,
                            "types.simd.soa",
                            "`Soa[T, N]` requires a POD struct `T` with 2..=4 homogeneous numeric scalar fields (each channel <= 64 bytes)",
                        );
                        return TypeId::ERROR;
                    }
                    let k = CompositeKey::Soa(elem, lanes as u8);
                    if let Some(&t) = self.composite_cache.get(&k) {
                        return t;
                    }
                    let t = self.intern_composite(
                        TypeKind::Soa {
                            elem,
                            len: lanes as u8,
                        },
                        total_sz.max(1),
                        16,
                        true,
                    );
                    self.composite_cache.insert(k, t);
                    return t;
                }
                let arg_tids: Vec<TypeId> = args
                    .iter()
                    .map(|a| self.resolve_type_ref(a, diags))
                    .collect();
                match gname.as_str() {
                    "Vec" if arg_tids.len() == 1 => {
                        if self.type_contains_slice(arg_tids[0]) {
                            diags.error(
                                tr.span,
                                "types.slice.scope",
                                "lexically borrowed slice `[T]` cannot be stored in `Vec[T]`",
                            );
                        }
                        let k = CompositeKey::Vec(arg_tids[0]);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::Vec(arg_tids[0]), 24, 8, false);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "Table" if arg_tids.len() == 1 => {
                        let k = CompositeKey::Table(arg_tids[0]);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let row_ty = arg_tids[0];
                        if !self.type_meta(row_ty).is_copy {
                            diags.error(
                                tr.span,
                                "data.table.pod",
                                "`Table[T]` element type `T` must be POD with no `@drop` destructor",
                            );
                        }
                        let mut cols = Vec::new();
                        self.flatten_table_columns(row_ty, 0, &mut Vec::new(), &mut cols);
                        if cols.len() > 64 {
                            diags.error(
                                tr.span,
                                "data.table.col-limit",
                                format!(
                                    "`Table[T]` has {} flattened columns (maximum is 64)",
                                    cols.len()
                                ),
                            );
                        }
                        let t = self.intern_composite(
                            TypeKind::Table(TableMeta { row_ty, cols }),
                            8,
                            8,
                            false,
                        );
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "Map" if arg_tids.len() == 2 => {
                        if self.type_contains_slice(arg_tids[0])
                            || self.type_contains_slice(arg_tids[1])
                        {
                            diags.error(
                                tr.span,
                                "types.slice.scope",
                                "lexically borrowed slice `[T]` cannot be stored in `Map[K, V]`",
                            );
                        } else if (arg_tids[0] != TypeId::ERROR
                            && arg_tids[0] != TypeId::STRING
                            && !self.type_meta(arg_tids[0]).is_copy)
                            || (arg_tids[1] != TypeId::ERROR
                                && arg_tids[1] != TypeId::STRING
                                && !self.type_meta(arg_tids[1]).is_copy)
                        {
                            diags.error(
                                tr.span,
                                "mem.own.affine",
                                "`Map[K, V]` requires `Copy` or `String` key and value types",
                            );
                        }
                        let k = CompositeKey::Map(arg_tids[0], arg_tids[1]);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(
                            TypeKind::Map(arg_tids[0], arg_tids[1]),
                            8,
                            8,
                            false,
                        );
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "Option" if arg_tids.len() == 1 => self.intern_option(arg_tids[0]),
                    "Result" if arg_tids.len() == 2 => self.intern_result(arg_tids[0], arg_tids[1]),
                    "Handle" if arg_tids.len() == 1 => {
                        let k = CompositeKey::Handle(arg_tids[0]);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::Handle(arg_tids[0]), 8, 4, true);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "RowId" if arg_tids.len() == 1 => {
                        let k = CompositeKey::RowId(arg_tids[0]);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::RowId(arg_tids[0]), 8, 8, true);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "Task" if arg_tids.len() == 1 => {
                        let k = CompositeKey::Task(arg_tids[0]);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::Task(arg_tids[0]), 8, 8, false);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "Atomic" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        if elem != TypeId::ERROR
                            && !matches!(
                                elem,
                                TypeId::I32
                                    | TypeId::I64
                                    | TypeId::U32
                                    | TypeId::U64
                                    | TypeId::F32
                                    | TypeId::F64
                                    | TypeId::BOOL
                            )
                        {
                            diags.error(
                                tr.span,
                                "conc.atomic.type",
                                "`Atomic[T]` only supports `i32`, `i64`, `u32`, `u64`, `f32`, `f64`, and `bool`",
                            );
                        }
                        let k = CompositeKey::Atomic(elem);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::Atomic(elem), 8, 8, false);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "RingTx" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        let k = CompositeKey::RingTx(elem);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::RingTx(elem), 8, 8, false);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "RingRx" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        let k = CompositeKey::RingRx(elem);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::RingRx(elem), 8, 8, false);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "TripleWriter" if arg_tids.len() == 1 => {
                        let c = arg_tids[0];
                        let k = CompositeKey::TripleWriter(c);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::TripleWriter(c), 8, 8, false);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "TripleReader" if arg_tids.len() == 1 => {
                        let c = arg_tids[0];
                        let k = CompositeKey::TripleReader(c);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::TripleReader(c), 8, 8, false);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "Ptr" if arg_tids.len() == 1 => {
                        if self.profile == CompileProfile::Sandbox
                            && !self.is_std_file(tr.span.file)
                        {
                            diags.error(
                                tr.span,
                                "ffi.profiles",
                                "`Ptr[T]` is forbidden in the `sandbox` profile",
                            );
                        }
                        let k = CompositeKey::Ptr(arg_tids[0]);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::Ptr(arg_tids[0]), 8, 8, true);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "Gpu" | "GpuRw" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        if elem != TypeId::ERROR && !self.is_gpu_pod_type(elem) {
                            diags.error(
                                tr.span,
                                "gpu.types.ptrs",
                                format!("`{gname}[T]` requires a POD element type without CPU pointers or heap containers"),
                            );
                        }
                        let is_rw = gname == "GpuRw";
                        let k = CompositeKey::GpuPtr(elem, is_rw);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(
                            TypeKind::GpuPtr { elem, is_rw },
                            8,
                            8,
                            true,
                        );
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "GpuSlice" | "GpuSliceRw" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        if elem != TypeId::ERROR && !self.is_gpu_pod_type(elem) {
                            diags.error(
                                tr.span,
                                "gpu.types.ptrs",
                                format!("`{gname}[T]` requires a POD element type without CPU pointers or heap containers"),
                            );
                        }
                        let is_rw = gname == "GpuSliceRw";
                        let k = CompositeKey::GpuSlice(elem, is_rw);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(
                            TypeKind::GpuSlice { elem, is_rw },
                            16,
                            8,
                            true,
                        );
                        self.composite_cache.insert(k, t);
                        t
                    }
                    "GpuBuffer" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        if elem != TypeId::ERROR && !self.is_gpu_pod_type(elem) {
                            diags.error(
                                tr.span,
                                "gpu.types.ptrs",
                                "`GpuBuffer[T]` requires a POD element type without CPU pointers or heap containers",
                            );
                        }
                        let k = CompositeKey::GpuBuffer(elem);
                        if let Some(&t) = self.composite_cache.get(&k) {
                            return t;
                        }
                        let t = self.intern_composite(TypeKind::GpuBuffer(elem), 32, 8, true);
                        self.composite_cache.insert(k, t);
                        t
                    }
                    _ => {
                        diags.error(
                            tr.span,
                            "items.generics.builtins",
                            format!("unsupported generic type `{gname}`"),
                        );
                        TypeId::ERROR
                    }
                }
            }
        }
    }

    fn flatten_table_columns(
        &self,
        ty: TypeId,
        base_offset: u32,
        prefix: &mut Vec<SymId>,
        out: &mut Vec<FlatCol>,
    ) {
        if let TypeKind::Struct(sm) = &self.type_meta(ty).kind {
            for f in &sm.fields {
                prefix.push(f.name);
                if f.is_packed {
                    out.push(FlatCol {
                        path: prefix.clone(),
                        ty: f.ty,
                        struct_offset: base_offset + f.offset,
                        elem_size: self.type_meta(f.ty).size,
                    });
                } else {
                    self.flatten_table_columns(f.ty, base_offset + f.offset, prefix, out);
                }
                prefix.pop();
            }
        } else {
            out.push(FlatCol {
                path: prefix.clone(),
                ty,
                struct_offset: base_offset,
                elem_size: self.type_meta(ty).size,
            });
        }
    }

    fn intern_composite(&mut self, kind: TypeKind, size: u32, align: u32, is_copy: bool) -> TypeId {
        let tid = TypeId(self.types.len() as u32);
        self.types.push(TypeMeta {
            name: SymId::INVALID,
            size,
            align,
            is_copy,
            kind,
        });
        self.type_pkgs.push(PackageId::GLOBAL);
        tid
    }

    fn compute_struct_layout(
        &mut self,
        tid: TypeId,
        mut fields: Vec<StructFieldMeta>,
        span: Span,
        diags: &mut DiagBag,
    ) {
        let (repr_c, is_simd, is_swizzle, already_non_copy) = {
            let m = &self.types[tid.0 as usize];
            match &m.kind {
                TypeKind::Struct(sm) => (
                    sm.repr_c,
                    sm.is_simd,
                    sm.is_swizzle,
                    !m.is_copy,
                ),
                _ => return,
            }
        };

        if !repr_c && !is_simd {
            fields.sort_by(|a, b| {
                let aa = self.types[a.ty.0 as usize].align;
                let ba = self.types[b.ty.0 as usize].align;
                ba.cmp(&aa).then(a.decl_index.cmp(&b.decl_index))
            });
        }

        let mut offset = 0u32;
        let mut max_align = 1u32;
        let mut is_copy = !already_non_copy;
        for f in &mut fields {
            let fm = &self.types[f.ty.0 as usize];
            max_align = max_align.max(fm.align);
            offset = align_up(offset, fm.align);
            f.offset = offset;
            offset += fm.size;
            is_copy &= fm.is_copy;
        }
        let mut total_size = align_up(offset, max_align);

        let mut simd_lane = None;
        let mut simd_lanes = 0u8;
        if is_simd {
            let n = fields.len();
            let first_ty = fields.first().map(|f| f.ty);
            let homogeneous =
                first_ty.is_some_and(|ft| ft.is_numeric() && fields.iter().all(|f| f.ty == ft));
            let valid_n = n == 3 || (n >= 2 && n.is_power_of_two());
            let total_ok = first_ty
                .is_some_and(|ft| (n as u32).saturating_mul(self.types[ft.0 as usize].size) <= 64);
            if !homogeneous || !valid_n || !total_ok {
                diags.error(
                    span,
                    "types.struct.simd",
                    "@simd struct must consist of 3 or power-of-two (>= 2) homogeneous numeric scalar fields totaling <= 64 bytes",
                );
            } else {
                let ft = first_ty.unwrap();
                let elem_sz = self.types[ft.0 as usize].size;
                let elem_al = self.types[ft.0 as usize].align;
                simd_lane = Some(ft);
                simd_lanes = n as u8;
                if n == 3 {
                    // Tight 3-lane layout (`size = 3 * size_of(T)`, `align = align_of(T)`).
                    total_size = 3 * elem_sz;
                    max_align = elem_al;
                } else {
                    total_size = (n as u32) * elem_sz;
                    max_align = total_size.min(16);
                }
            }
        }
        if is_swizzle {
            if !is_simd {
                diags.error(
                    span,
                    "types.struct.swizzle",
                    "@swizzle may only be used on a @simd struct",
                );
            } else {
                let all_single_letter = fields.iter().all(|f| {
                    let s = self.interner.resolve(f.name);
                    s.len() == 1 && s.as_bytes()[0].is_ascii_alphabetic()
                });
                if !all_single_letter {
                    diags.error(
                        span,
                        "types.struct.swizzle",
                        "every field of a @swizzle struct must be a single ASCII letter",
                    );
                }
            }
        }

        let meta = &mut self.types[tid.0 as usize];
        meta.size = total_size;
        meta.align = max_align;
        meta.is_copy = is_copy;
        if let TypeKind::Struct(sm) = &mut meta.kind {
            sm.fields = fields;
            sm.simd_lane = simd_lane;
            sm.simd_lanes = simd_lanes;
        }
    }
}

fn const_type_compatible(index: &ProgramIndex, got: TypeId, expected: TypeId) -> bool {
    if got == expected || got == TypeId::ERROR || expected == TypeId::ERROR {
        return true;
    }
    if got.can_widen_to(expected) {
        return true;
    }
    if got.is_int() && expected.is_int() {
        return true;
    }
    if got.is_float() && expected.is_float() {
        return true;
    }
    let gp = index.peel_distinct(got);
    let ep = index.peel_distinct(expected);
    if gp == got && ep == expected {
        return false;
    }
    false
}

fn default_zero_const(
    index: &ProgramIndex,
    ty: TypeId,
    aggs: &mut Vec<Vec<ConstVal>>,
) -> Option<ConstVal> {
    if ty == TypeId::STR {
        return Some(ConstVal::Str(Span::DUMMY));
    }
    if ty == TypeId::BOOL {
        return Some(ConstVal::Bool(false));
    }
    if ty.is_float() {
        return Some(ConstVal::Float(0.0));
    }
    if ty.is_int() {
        return Some(ConstVal::Int(0));
    }
    match &index.type_meta(ty).kind {
        TypeKind::Distinct { underlying, .. } => default_zero_const(index, *underlying, aggs),
        TypeKind::Flags(_) => Some(ConstVal::Int(0)),
        TypeKind::Enum(em) if !em.has_payload => Some(ConstVal::Int(0)),
        TypeKind::Struct(sm) if index.type_meta(ty).is_copy => {
            let mut vals = Vec::with_capacity(sm.fields.len());
            for f in &sm.fields {
                if let Some(dv) = f.default_val {
                    vals.push(dv);
                } else {
                    vals.push(default_zero_const(index, f.ty, aggs)?);
                }
            }
            let idx = aggs.len() as u32;
            aggs.push(vals);
            Some(ConstVal::Aggregate(idx))
        }
        TypeKind::Array { elem, len } if index.type_meta(ty).is_copy => {
            let ev = default_zero_const(index, *elem, aggs)?;
            let idx = aggs.len() as u32;
            aggs.push(vec![ev; *len as usize]);
            Some(ConstVal::Aggregate(idx))
        }
        _ => None,
    }
}

fn eval_const_expr(
    index: &mut ProgramIndex,
    ast: &AstArena,
    eid: ExprId,
    expected: Option<TypeId>,
    local_consts: &FxHashMap<SymId, ConstVal>,
) -> Option<(TypeId, ConstVal)> {
    let mut aggs = std::mem::take(&mut index.const_aggregates);
    let res = eval_const_expr_inner(
        index,
        &index.interner,
        ast,
        eid,
        expected,
        local_consts,
        Some(&mut aggs),
    );
    index.const_aggregates = aggs;
    res
}

fn eval_comptime_reflection_for_type(
    index: &ProgramIndex,
    ast: &AstArena,
    name: &str,
    tid: TypeId,
    extra_arg: Option<ExprId>,
) -> Option<i64> {
    if tid == TypeId::ERROR || (tid.0 as usize) >= index.types.len() {
        return None;
    }
    let meta = index.type_meta(tid);
    match name {
        "size_of" if extra_arg.is_none() => Some(meta.size as i64),
        "align_of" if extra_arg.is_none() => Some(meta.align as i64),
        "type_id" if extra_arg.is_none() => Some(tid.0 as i64),
        "simd_lanes" if extra_arg.is_none() => index.simd_shape(tid).map(|(_, n)| n as i64),
        "simd_registers" if extra_arg.is_none() => index.simd_registers(tid).map(|r| r as i64),
        "field_count" if extra_arg.is_none() => match &meta.kind {
            TypeKind::Struct(sm) => Some(sm.fields.len() as i64),
            _ => None,
        },
        "field_offset" => {
            let arg = extra_arg?;
            let ExprKind::Int(idx) = ast.expr(arg).kind else {
                return None;
            };
            match &meta.kind {
                TypeKind::Struct(sm) => sm
                    .fields
                    .iter()
                    .find(|f| f.decl_index == idx as u32)
                    .map(|f| f.offset as i64),
                _ => None,
            }
        }
        "column_count" if extra_arg.is_none() => match &meta.kind {
            TypeKind::Struct(_) => {
                let mut prefix = Vec::new();
                let mut cols = Vec::new();
                index.flatten_table_columns(tid, 0, &mut prefix, &mut cols);
                Some(cols.len() as i64)
            }
            TypeKind::Table(tm) => Some(tm.cols.len() as i64),
            _ => None,
        },
        "variant_count" if extra_arg.is_none() => match &meta.kind {
            TypeKind::Enum(em) => Some(em.variants.len() as i64),
            TypeKind::Flags(fm) => Some(fm.variants.len() as i64),
            _ => None,
        },
        "variant_value" => {
            let arg = extra_arg?;
            let ExprKind::Int(idx) = ast.expr(arg).kind else {
                return None;
            };
            match &meta.kind {
                TypeKind::Enum(em) => em.variants.get(idx as usize).map(|v| v.tag),
                TypeKind::Flags(fm) => fm.variants.get(idx as usize).map(|(_, v)| *v),
                _ => None,
            }
        }
        _ => None,
    }
}

fn resolve_comptime_type_arg<I: SymInterner>(
    index: &ProgramIndex,
    interner: &I,
    ast: &AstArena,
    expr: ExprId,
) -> Option<TypeId> {
    let ExprKind::Ident(sym) = ast.expr(expr).kind else {
        return None;
    };
    if let Some(&t) = index.type_by_name.get(&sym) {
        Some(t)
    } else {
        let tname = interner.resolve_sym(sym);
        let p1_sym = index.interner.lookup(tname)?;
        index.type_by_name.get(&p1_sym).copied()
    }
}

fn eval_comptime_reflection_call<I: SymInterner>(
    index: &ProgramIndex,
    interner: &I,
    ast: &AstArena,
    name: &str,
    args: &[CallArg],
) -> Option<i64> {
    if args.is_empty() || args.len() > 2 {
        return None;
    }
    let tid = resolve_comptime_type_arg(index, interner, ast, args[0].expr)?;
    let extra = args.get(1).map(|a| a.expr);
    eval_comptime_reflection_for_type(index, ast, name, tid, extra)
}

fn eval_comptime_reflection_str_for_type(
    index: &ProgramIndex,
    ast: &AstArena,
    name: &str,
    tid: TypeId,
    extra_arg: Option<ExprId>,
) -> Option<String> {
    if !matches!(
        name,
        "type_name" | "field_name" | "variant_name" | "column_name"
    ) || tid == TypeId::ERROR
        || (tid.0 as usize) >= index.types.len()
    {
        return None;
    }
    let meta = index.type_meta(tid);
    match name {
        "type_name" if extra_arg.is_none() => {
            if meta.name != SymId::INVALID {
                Some(index.interner.resolve(meta.name).to_string())
            } else {
                Some(index.format_type(None, tid))
            }
        }
        "field_name" => {
            let arg = extra_arg?;
            let ExprKind::Int(idx) = ast.expr(arg).kind else {
                return None;
            };
            match &meta.kind {
                TypeKind::Struct(sm) => sm
                    .fields
                    .iter()
                    .find(|f| f.decl_index == idx as u32)
                    .map(|f| index.interner.resolve(f.name).to_string()),
                _ => None,
            }
        }
        "variant_name" => {
            let arg = extra_arg?;
            let ExprKind::Int(idx) = ast.expr(arg).kind else {
                return None;
            };
            match &meta.kind {
                TypeKind::Enum(em) => em
                    .variants
                    .get(idx as usize)
                    .map(|v| index.interner.resolve(v.name).to_string()),
                TypeKind::Flags(fm) => fm
                    .variants
                    .get(idx as usize)
                    .map(|(v, _)| index.interner.resolve(*v).to_string()),
                _ => None,
            }
        }
        "column_name" => {
            let arg = extra_arg?;
            let ExprKind::Int(idx) = ast.expr(arg).kind else {
                return None;
            };
            let cols = match &meta.kind {
                TypeKind::Struct(_) => {
                    let mut prefix = Vec::new();
                    let mut cols = Vec::new();
                    index.flatten_table_columns(tid, 0, &mut prefix, &mut cols);
                    cols
                }
                TypeKind::Table(tm) => tm.cols.clone(),
                _ => return None,
            };
            cols.get(idx as usize).map(|c| {
                c.path
                    .iter()
                    .map(|&s| index.interner.resolve(s))
                    .collect::<Vec<_>>()
                    .join(".")
            })
        }
        _ => None,
    }
}

fn eval_const_expr_inner<I: SymInterner>(
    index: &ProgramIndex,
    interner: &I,
    ast: &AstArena,
    eid: ExprId,
    expected: Option<TypeId>,
    local_consts: &FxHashMap<SymId, ConstVal>,
    mut aggs: Option<&mut Vec<Vec<ConstVal>>>,
) -> Option<(TypeId, ConstVal)> {
    match &ast.expr(eid).kind {
        ExprKind::Paren(inner) => {
            eval_const_expr_inner(index, interner, ast, *inner, expected, local_consts, aggs)
        }
        ExprKind::Int(v) => {
            if expected.is_some_and(|t| t.is_float()) {
                Some((expected.unwrap(), ConstVal::Float(*v as f64)))
            } else {
                let default_ty = if *v >= i32::MIN as i128 && *v <= i32::MAX as i128 {
                    TypeId::I32
                } else {
                    TypeId::I64
                };
                Some((expected.unwrap_or(default_ty), ConstVal::Int(*v as i64)))
            }
        }
        ExprKind::Float(v) => Some((expected.unwrap_or(TypeId::F64), ConstVal::Float(*v))),
        ExprKind::Bool(b) => Some((TypeId::BOOL, ConstVal::Bool(*b))),
        ExprKind::Byte(b) => Some((TypeId::U8, ConstVal::Int(*b as i64))),
        ExprKind::Str(sp) => Some((TypeId::STR, ConstVal::Str(*sp))),
        ExprKind::Ident(sym) => {
            if let Some(&cv) = local_consts.get(sym) {
                Some((expected.unwrap_or(TypeId::I32), cv))
            } else if let Some(&v) = index.consts.get(sym) {
                Some(v)
            } else {
                let s = interner.resolve_sym(*sym);
                if s == "None"
                    && let Some(exp_ty) = expected
                    && matches!(index.type_meta(exp_ty).kind, TypeKind::Option(_))
                {
                    return Some((exp_ty, ConstVal::Int(0)));
                }
                let p1 = index.interner.lookup(s)?;
                index.consts.get(&p1).copied()
            }
        }
        ExprKind::Field(base, field_sym) => {
            let ExprKind::Ident(base_sym) = ast.expr(*base).kind else {
                return None;
            };
            if interner.resolve_sym(base_sym) == "Option"
                && interner.resolve_sym(*field_sym) == "None"
                && let Some(exp_ty) = expected
                && matches!(index.type_meta(exp_ty).kind, TypeKind::Option(_))
            {
                return Some((exp_ty, ConstVal::Int(0)));
            }
            let b_p1 = index.interner.lookup(interner.resolve_sym(base_sym))?;
            let f_p1 = index.interner.lookup(interner.resolve_sym(*field_sym))?;
            let &tid = index.type_by_name.get(&b_p1)?;
            match &index.type_meta(tid).kind {
                TypeKind::Enum(em) if !em.has_payload => {
                    let v = em.variants.iter().find(|v| v.name == f_p1)?;
                    Some((tid, ConstVal::Int(v.tag)))
                }
                TypeKind::Flags(fm) => {
                    let &(_, val) = fm.variants.iter().find(|(n, _)| *n == f_p1)?;
                    Some((tid, ConstVal::Int(val)))
                }
                _ => None,
            }
        }
        ExprKind::ArrayLit(elems_range) => {
            let arr_tid = expected?;
            let TypeKind::Array { elem, len } = index.type_meta(arr_tid).kind else {
                return None;
            };
            let elems = &ast.expr_ids[elems_range.as_usize()];
            if !index.type_meta(arr_tid).is_copy || elems.len() != len as usize {
                return None;
            }
            let aggs = aggs.as_deref_mut()?;
            let mut vals = Vec::with_capacity(elems.len());
            for &el in elems {
                let (et, cv) = eval_const_expr_inner(
                    index,
                    interner,
                    ast,
                    el,
                    Some(elem),
                    local_consts,
                    Some(&mut *aggs),
                )?;
                if !const_type_compatible(index, et, elem) {
                    return None;
                }
                vals.push(cv);
            }
            let idx = aggs.len() as u32;
            aggs.push(vals);
            Some((arr_tid, ConstVal::Aggregate(idx)))
        }
        ExprKind::Call {
            callee,
            args,
            spread,
            ..
        } => {
            let ExprKind::Ident(sym) = ast.expr(*callee).kind else {
                return None;
            };
            let name = interner.resolve_sym(sym);
            let call_args = &ast.call_args[args.as_usize()];
            if name == "splat" && call_args.len() == 1 && spread.is_none() {
                if let Some(arr_tid) = expected {
                    if let TypeKind::Array { elem, len } = index.type_meta(arr_tid).kind {
                        if index.type_meta(arr_tid).is_copy {
                            let aggs = aggs.as_deref_mut()?;
                            let (et, cv) = eval_const_expr_inner(
                                index,
                                interner,
                                ast,
                                call_args[0].expr,
                                Some(elem),
                                local_consts,
                                Some(&mut *aggs),
                            )?;
                            if !const_type_compatible(index, et, elem) {
                                return None;
                            }
                            let idx = aggs.len() as u32;
                            aggs.push(vec![cv; len as usize]);
                            return Some((arr_tid, ConstVal::Aggregate(idx)));
                        }
                    }
                }
            }
            if let Some(v) = eval_comptime_reflection_call(index, interner, ast, name, call_args) {
                return Some((TypeId::U64, ConstVal::Int(v)));
            }
            let p1_sym = index.interner.lookup(name)?;
            let &tid = index.type_by_name.get(&p1_sym)?;
            match &index.type_meta(tid).kind {
                TypeKind::Distinct { underlying, .. } if call_args.len() == 1 && spread.is_none() => {
                    let (et, cv) = eval_const_expr_inner(
                        index,
                        interner,
                        ast,
                        call_args[0].expr,
                        Some(*underlying),
                        local_consts,
                        aggs,
                    )?;
                    if !const_type_compatible(index, et, *underlying) {
                        return None;
                    }
                    Some((tid, cv))
                }
                TypeKind::Struct(sm)
                    if index.type_meta(tid).is_copy
                        && !matches!(spread, Some(StructSpread::Base(_))) =>
                {
                    let aggs = aggs.as_deref_mut()?;
                    let named = call_args.iter().any(|a| a.name.is_some());
                    // `@simd` scalar splat: `Vec4(1.0)`
                    if sm.is_simd && !named && spread.is_none() && call_args.len() == 1 {
                        let lane_ty = sm.simd_lane?;
                        let (et, cv) = eval_const_expr_inner(
                            index,
                            interner,
                            ast,
                            call_args[0].expr,
                            Some(lane_ty),
                            local_consts,
                            Some(&mut *aggs),
                        )?;
                        if const_type_compatible(index, et, lane_ty) {
                            let idx = aggs.len() as u32;
                            aggs.push(vec![cv; sm.fields.len()]);
                            return Some((tid, ConstVal::Aggregate(idx)));
                        }
                    }
                    // `@simd` sub-vector concatenation: `Vec4(xy, 0.0, 1.0)`
                    if sm.is_simd
                        && !named
                        && spread.is_none()
                        && call_args.len() < sm.fields.len()
                    {
                        let lane_ty = sm.simd_lane?;
                        let mut lanes = Vec::with_capacity(sm.fields.len());
                        let mut ok = true;
                        for ca in call_args {
                            let Some((et, cv)) = eval_const_expr_inner(
                                index,
                                interner,
                                ast,
                                ca.expr,
                                Some(lane_ty),
                                local_consts,
                                Some(&mut *aggs),
                            ) else {
                                ok = false;
                                break;
                            };
                            if let ConstVal::Aggregate(sub_idx) = cv {
                                if let TypeKind::Struct(sub_sm) = &index.type_meta(et).kind {
                                    if sub_sm.is_simd && sub_sm.simd_lane == Some(lane_ty) {
                                        let sub_vals = aggs[sub_idx as usize].clone();
                                        lanes.extend(sub_vals);
                                        continue;
                                    }
                                }
                                ok = false;
                                break;
                            } else if const_type_compatible(index, et, lane_ty) {
                                lanes.push(cv);
                            } else {
                                ok = false;
                                break;
                            }
                        }
                        if ok && lanes.len() == sm.fields.len() {
                            let idx = aggs.len() as u32;
                            aggs.push(lanes);
                            return Some((tid, ConstVal::Aggregate(idx)));
                        }
                    }
                    // Standard positional or named struct construction (with optional `..default`).
                    if !named && call_args.len() > sm.fields.len() {
                        return None;
                    }
                    if named {
                        for ca in call_args {
                            let aname = ca.name?;
                            let aname_p1 = index.interner.lookup(interner.resolve_sym(aname))?;
                            if !sm.fields.iter().any(|f| f.name == aname_p1) {
                                return None;
                            }
                        }
                    }
                    let mut vals = Vec::with_capacity(sm.fields.len());
                    for f in &sm.fields {
                        let provided = if named {
                            call_args.iter().find(|a| {
                                a.name.and_then(|n| {
                                    index.interner.lookup(interner.resolve_sym(n))
                                }) == Some(f.name)
                            })
                        } else {
                            call_args.get(f.decl_index as usize)
                        };
                        let cv = if let Some(ca) = provided {
                            let (et, v) = eval_const_expr_inner(
                                index,
                                interner,
                                ast,
                                ca.expr,
                                Some(f.ty),
                                local_consts,
                                Some(&mut *aggs),
                            )?;
                            if !const_type_compatible(index, et, f.ty) {
                                return None;
                            }
                            v
                        } else if let Some(dv) = f.default_val {
                            dv
                        } else if matches!(spread, Some(StructSpread::Default)) {
                            default_zero_const(index, f.ty, aggs)?
                        } else {
                            return None;
                        };
                        vals.push(cv);
                    }
                    let idx = aggs.len() as u32;
                    aggs.push(vals);
                    Some((tid, ConstVal::Aggregate(idx)))
                }
                _ => None,
            }
        }
        ExprKind::Unary(op, inner) => {
            let (ty, val) = eval_const_expr_inner(
                index,
                interner,
                ast,
                *inner,
                expected,
                local_consts,
                aggs,
            )?;
            match (op, val) {
                (UnOp::Neg, ConstVal::Int(n)) => Some((ty, ConstVal::Int(n.wrapping_neg()))),
                (UnOp::Neg, ConstVal::Float(f)) => Some((ty, ConstVal::Float(-f))),
                (UnOp::BitNot, ConstVal::Int(n)) => Some((ty, ConstVal::Int(!n))),
                (UnOp::Not, ConstVal::Bool(b)) => Some((TypeId::BOOL, ConstVal::Bool(!b))),
                _ => None,
            }
        }
        ExprKind::Binary(op, l, r) => {
            let (lt, lv) = eval_const_expr_inner(
                index,
                interner,
                ast,
                *l,
                None,
                local_consts,
                aggs.as_deref_mut(),
            )?;
            let (_, rv) =
                eval_const_expr_inner(index, interner, ast, *r, Some(lt), local_consts, aggs)?;
            match (lv, rv) {
                (ConstVal::Int(a), ConstVal::Int(b)) => match op {
                    BinOp::Eq => Some((TypeId::BOOL, ConstVal::Bool(a == b))),
                    BinOp::Ne => Some((TypeId::BOOL, ConstVal::Bool(a != b))),
                    BinOp::Lt => Some((TypeId::BOOL, ConstVal::Bool(a < b))),
                    BinOp::Le => Some((TypeId::BOOL, ConstVal::Bool(a <= b))),
                    BinOp::Gt => Some((TypeId::BOOL, ConstVal::Bool(a > b))),
                    BinOp::Ge => Some((TypeId::BOOL, ConstVal::Bool(a >= b))),
                    _ => {
                        let res = match op {
                            BinOp::Add | BinOp::WrappingAdd => a.wrapping_add(b),
                            BinOp::Sub | BinOp::WrappingSub => a.wrapping_sub(b),
                            BinOp::Mul | BinOp::WrappingMul => a.wrapping_mul(b),
                            BinOp::SaturatingAdd => a.saturating_add(b),
                            BinOp::SaturatingSub => a.saturating_sub(b),
                            BinOp::SaturatingMul => a.saturating_mul(b),
                            BinOp::Div if b != 0 => a.wrapping_div(b),
                            BinOp::Rem if b != 0 => a.wrapping_rem(b),
                            BinOp::BitAnd => a & b,
                            BinOp::BitOr => a | b,
                            BinOp::BitXor => a ^ b,
                            BinOp::Shl => a.wrapping_shl(b as u32),
                            BinOp::Shr => a.wrapping_shr(b as u32),
                            _ => return None,
                        };
                        Some((lt, ConstVal::Int(res)))
                    }
                },
                (ConstVal::Float(a), ConstVal::Float(b)) => match op {
                    BinOp::Eq => Some((TypeId::BOOL, ConstVal::Bool(a == b))),
                    BinOp::Ne => Some((TypeId::BOOL, ConstVal::Bool(a != b))),
                    BinOp::Lt => Some((TypeId::BOOL, ConstVal::Bool(a < b))),
                    BinOp::Le => Some((TypeId::BOOL, ConstVal::Bool(a <= b))),
                    BinOp::Gt => Some((TypeId::BOOL, ConstVal::Bool(a > b))),
                    BinOp::Ge => Some((TypeId::BOOL, ConstVal::Bool(a >= b))),
                    BinOp::Add => Some((lt, ConstVal::Float(a + b))),
                    BinOp::Sub => Some((lt, ConstVal::Float(a - b))),
                    BinOp::Mul => Some((lt, ConstVal::Float(a * b))),
                    BinOp::Div => Some((lt, ConstVal::Float(a / b))),
                    _ => None,
                },
                (ConstVal::Bool(a), ConstVal::Bool(b)) => match op {
                    BinOp::Eq => Some((TypeId::BOOL, ConstVal::Bool(a == b))),
                    BinOp::Ne => Some((TypeId::BOOL, ConstVal::Bool(a != b))),
                    BinOp::And => Some((TypeId::BOOL, ConstVal::Bool(a && b))),
                    BinOp::Or => Some((TypeId::BOOL, ConstVal::Bool(a || b))),
                    _ => None,
                },
                _ => None,
            }
        }
        _ => None,
    }
}

fn eval_static_assert<I: SymInterner>(
    index: &ProgramIndex,
    interner: &I,
    full_src: &str,
    ast: &AstArena,
    args: &[CallArg],
    span: Span,
    diags: &mut DiagBag,
) {
    if args.is_empty() || args.len() > 2 {
        diags.error(
            span,
            "test.assert",
            "`static_assert` expects 1 or 2 arguments: `static_assert(cond, \"msg\"?)`",
        );
        return;
    }
    let custom_msg = if args.len() == 2 {
        match ast.expr(args[1].expr).kind {
            ExprKind::Str(sp) => {
                let raw = full_src.get(sp.start as usize..sp.end as usize).unwrap_or("");
                Some(crate::lexer::unescape_string_literal(raw))
            }
            _ => {
                diags.error(
                    args[1].span,
                    "test.assert",
                    "`static_assert` message must be a string literal",
                );
                None
            }
        }
    } else {
        None
    };
    let empty_locals = FxHashMap::default();
    match eval_const_expr_inner(
        index,
        interner,
        ast,
        args[0].expr,
        Some(TypeId::BOOL),
        &empty_locals,
        None,
    ) {
        Some((_, ConstVal::Bool(true))) => {}
        Some((_, ConstVal::Bool(false))) => {
            let msg = match custom_msg {
                Some(m) => format!("static_assert failed: {m}"),
                None => {
                    let cond_sp = ast.expr(args[0].expr).span;
                    let cond_txt = full_src
                        .get(cond_sp.start as usize..cond_sp.end as usize)
                        .unwrap_or("condition");
                    format!("static_assert failed: `{cond_txt}`")
                }
            };
            diags.error(span, "test.assert", msg);
        }
        _ => {
            diags.error(
                args[0].span,
                "test.assert",
                "`static_assert` condition must be a compile-time constant boolean expression",
            );
        }
    }
}

pub fn binop_to_attrop(op: BinOp) -> Option<AttrOp> {
    Some(match op {
        BinOp::Add => AttrOp::Add,
        BinOp::Sub => AttrOp::Sub,
        BinOp::Mul => AttrOp::Mul,
        BinOp::Div => AttrOp::Div,
        BinOp::Rem => AttrOp::Rem,
        BinOp::WrappingAdd => AttrOp::WrappingAdd,
        BinOp::WrappingSub => AttrOp::WrappingSub,
        BinOp::WrappingMul => AttrOp::WrappingMul,
        BinOp::SaturatingAdd => AttrOp::SaturatingAdd,
        BinOp::SaturatingSub => AttrOp::SaturatingSub,
        BinOp::SaturatingMul => AttrOp::SaturatingMul,
        BinOp::BitAnd => AttrOp::BitAnd,
        BinOp::BitOr => AttrOp::BitOr,
        BinOp::BitXor => AttrOp::BitXor,
        BinOp::Shl => AttrOp::Shl,
        BinOp::Shr => AttrOp::Shr,
        BinOp::Eq => AttrOp::Eq,
        BinOp::Ne => AttrOp::Ne,
        BinOp::Lt => AttrOp::Lt,
        BinOp::Le => AttrOp::Le,
        BinOp::Gt => AttrOp::Gt,
        BinOp::Ge => AttrOp::Ge,
        _ => return None,
    })
}

pub fn assignop_to_attrop(op: AssignOp) -> Option<AttrOp> {
    Some(match op {
        AssignOp::AddAssign => AttrOp::Add,
        AssignOp::SubAssign => AttrOp::Sub,
        AssignOp::MulAssign => AttrOp::Mul,
        AssignOp::DivAssign => AttrOp::Div,
        AssignOp::WrappingAddAssign => AttrOp::WrappingAdd,
        AssignOp::WrappingSubAssign => AttrOp::WrappingSub,
        AssignOp::WrappingMulAssign => AttrOp::WrappingMul,
        AssignOp::SaturatingAddAssign => AttrOp::SaturatingAdd,
        AssignOp::SaturatingSubAssign => AttrOp::SaturatingSub,
        AssignOp::SaturatingMulAssign => AttrOp::SaturatingMul,
        AssignOp::Assign => return None,
    })
}

fn has_attr_arg(attrs: &[Attr], interner: &Interner, name: &str, arg: Option<&str>) -> bool {
    attrs.iter().any(|a| {
        if interner.resolve(a.name) != name {
            return false;
        }
        match arg {
            None => true,
            Some(expected) => a.args.iter().any(|aa| match aa {
                AttrArg::Ident(id) => interner.resolve(*id) == expected,
                AttrArg::Str(s) => s == expected,
                AttrArg::Path(_) | AttrArg::Op(_) | AttrArg::Int(_) | AttrArg::KeyInt(_, _) => {
                    false
                }
            }),
        }
    })
}

fn find_attr_ident(attrs: &[Attr], interner: &Interner, name: &str) -> Option<SymId> {
    for a in attrs {
        if interner.resolve(a.name) == name {
            for aa in &a.args {
                if let AttrArg::Ident(id) = aa {
                    return Some(*id);
                }
            }
        }
    }
    None
}

fn extract_profile_tag(attrs: &[Attr], interner: &Interner, fn_name: SymId) -> Option<String> {
    for a in attrs {
        if interner.resolve(a.name) == "profile" {
            for aa in &a.args {
                if let AttrArg::Str(s) = aa {
                    return Some(s.clone());
                }
            }
            return Some(interner.resolve(fn_name).to_string());
        }
    }
    None
}

fn extract_test_name(attrs: &[Attr], interner: &Interner, fn_name: SymId) -> Option<String> {
    for a in attrs {
        if interner.resolve(a.name) == "test" {
            for aa in &a.args {
                if let AttrArg::Str(s) = aa {
                    return Some(s.clone());
                }
            }
            return Some(interner.resolve(fn_name).to_string());
        }
    }
    None
}

fn extract_bench_spec(
    attrs: &[Attr],
    interner: &Interner,
    fn_name: SymId,
    diags: &mut DiagBag,
) -> Option<(String, Option<u64>)> {
    for a in attrs {
        if interner.resolve(a.name) == "bench" {
            let mut name: Option<String> = None;
            let mut iters: Option<u64> = None;
            for aa in &a.args {
                match aa {
                    AttrArg::Str(s) => name = Some(s.clone()),
                    AttrArg::Int(v) => {
                        if *v <= 0 {
                            diags.error(
                                a.span,
                                "bench.attr",
                                "`@bench` iteration count must be positive",
                            );
                        } else {
                            iters = Some(*v as u64);
                        }
                    }
                    AttrArg::KeyInt(k, v) => match interner.resolve(*k) {
                        "iters" | "iterations" => {
                            if *v <= 0 {
                                diags.error(
                                    a.span,
                                    "bench.attr",
                                    "`@bench` iteration count must be positive",
                                );
                            } else {
                                iters = Some(*v as u64);
                            }
                        }
                        other => {
                            diags.error(
                                a.span,
                                "bench.attr",
                                format!("unknown `@bench` option `{other}`; expected `iters`"),
                            );
                        }
                    },
                    _ => {
                        diags.error(
                            a.span,
                            "bench.attr",
                            "unsupported `@bench` argument; expected a string name or `iters(N)`",
                        );
                    }
                }
            }
            return Some((
                name.unwrap_or_else(|| interner.resolve(fn_name).to_string()),
                iters,
            ));
        }
    }
    None
}

#[derive(Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
enum BorrowPresence {
    None = 0,
    StrOnly = 1,
    SliceOrView = 2,
}

impl BorrowPresence {
    #[inline]
    fn from_u8(v: u8) -> Self {
        match v {
            1 => Self::StrOnly,
            2 => Self::SliceOrView,
            _ => Self::None,
        }
    }

    #[inline]
    fn max(self, other: Self) -> Self {
        if (self as u8) >= (other as u8) {
            self
        } else {
            other
        }
    }
}

fn type_borrow_presence_with<'a>(
    ty: TypeId,
    mut_only: bool,
    cached: &[u8],
    meta: &impl Fn(TypeId) -> &'a TypeMeta,
) -> BorrowPresence {
    let mut visiting = [TypeId::ERROR; 32];
    type_borrow_presence_rec(ty, mut_only, cached, meta, &mut visiting, 0)
}

fn type_borrow_presence_rec<'a>(
    ty: TypeId,
    mut_only: bool,
    cached: &[u8],
    meta: &impl Fn(TypeId) -> &'a TypeMeta,
    visiting: &mut [TypeId; 32],
    depth: usize,
) -> BorrowPresence {
    if !mut_only {
        if let Some(&v) = cached.get(ty.0 as usize) {
            return BorrowPresence::from_u8(v);
        }
        if ty == TypeId::STR {
            return BorrowPresence::StrOnly;
        }
    }
    match &meta(ty).kind {
        TypeKind::Slice { is_mut, .. } if !mut_only || *is_mut => BorrowPresence::SliceOrView,
        TypeKind::View(vm) if !mut_only || vm.has_mut() => BorrowPresence::SliceOrView,
        TypeKind::RowId(_) if !mut_only => BorrowPresence::SliceOrView,
        TypeKind::Array { elem, .. } | TypeKind::Option(elem) | TypeKind::Vec(elem) => {
            type_borrow_presence_rec(*elem, mut_only, cached, meta, visiting, depth)
        }
        TypeKind::Distinct { underlying, .. } if *underlying != TypeId::ERROR => {
            type_borrow_presence_rec(*underlying, mut_only, cached, meta, visiting, depth)
        }
        TypeKind::Table(tm) => {
            type_borrow_presence_rec(tm.row_ty, mut_only, cached, meta, visiting, depth)
        }
        TypeKind::Map(a, b) | TypeKind::Result(a, b) => {
            let pa = type_borrow_presence_rec(*a, mut_only, cached, meta, visiting, depth);
            if pa == BorrowPresence::SliceOrView {
                return pa;
            }
            pa.max(type_borrow_presence_rec(
                *b, mut_only, cached, meta, visiting, depth,
            ))
        }
        TypeKind::Tuple(elems) => {
            let mut acc = BorrowPresence::None;
            for &e in elems {
                acc = acc.max(type_borrow_presence_rec(
                    e, mut_only, cached, meta, visiting, depth,
                ));
                if acc == BorrowPresence::SliceOrView {
                    return acc;
                }
            }
            acc
        }
        TypeKind::Struct(sm) => {
            if depth >= visiting.len() || visiting[..depth].contains(&ty) {
                return BorrowPresence::None;
            }
            visiting[depth] = ty;
            let mut acc = BorrowPresence::None;
            for f in &sm.fields {
                acc = acc.max(type_borrow_presence_rec(
                    f.ty,
                    mut_only,
                    cached,
                    meta,
                    visiting,
                    depth + 1,
                ));
                if acc == BorrowPresence::SliceOrView {
                    return acc;
                }
            }
            acc
        }
        TypeKind::Enum(em) => {
            if depth >= visiting.len() || visiting[..depth].contains(&ty) {
                return BorrowPresence::None;
            }
            visiting[depth] = ty;
            let mut acc = BorrowPresence::None;
            for v in &em.variants {
                for &p in &v.payload {
                    acc = acc.max(type_borrow_presence_rec(
                        p,
                        mut_only,
                        cached,
                        meta,
                        visiting,
                        depth + 1,
                    ));
                    if acc == BorrowPresence::SliceOrView {
                        return acc;
                    }
                }
            }
            acc
        }
        _ => BorrowPresence::None,
    }
}

fn type_contains_slice_with<'a>(
    ty: TypeId,
    mut_only: bool,
    meta: &impl Fn(TypeId) -> &'a TypeMeta,
) -> bool {
    type_borrow_presence_with(ty, mut_only, &[], meta) == BorrowPresence::SliceOrView
}

#[derive(Clone, Copy)]
enum AstChild {
    Expr(ExprId),
    Stmts(IdRange),
}

fn any_expr_child(ast: &AstArena, eid: ExprId, mut f: impl FnMut(AstChild) -> bool) -> bool {
    match ast.expr(eid).kind {
        ExprKind::Paren(inner)
        | ExprKind::Unary(_, inner)
        | ExprKind::Field(inner, _)
        | ExprKind::Cast(inner, ..)
        | ExprKind::Try(inner)
        | ExprKind::Spawn(inner) => f(AstChild::Expr(inner)),
        ExprKind::Binary(_, l, r) | ExprKind::Index(l, r) | ExprKind::Coalesce(l, r) => {
            f(AstChild::Expr(l)) || f(AstChild::Expr(r))
        }
        ExprKind::SliceRange { lo, hi } => {
            lo.is_some_and(|l| f(AstChild::Expr(l))) || hi.is_some_and(|r| f(AstChild::Expr(r)))
        }
        ExprKind::Call { callee, args, spread } => {
            if f(AstChild::Expr(callee)) {
                return true;
            }
            for i in args.start..args.start + args.len {
                if f(AstChild::Expr(ast.call_args[i as usize].expr)) {
                    return true;
                }
            }
            matches!(spread, Some(StructSpread::Base(sp)) if f(AstChild::Expr(sp)))
        }
        ExprKind::Tuple(elems) | ExprKind::ArrayLit(elems) => {
            for i in elems.start..elems.start + elems.len {
                if f(AstChild::Expr(ast.expr_ids[i as usize])) {
                    return true;
                }
            }
            false
        }
        ExprKind::If { cond, then_stmts, else_stmts, .. } => {
            f(AstChild::Expr(cond))
                || f(AstChild::Stmts(then_stmts))
                || f(AstChild::Stmts(else_stmts))
        }
        ExprKind::Match { scrutinee, arms } => {
            if f(AstChild::Expr(scrutinee)) {
                return true;
            }
            for i in arms.start..arms.start + arms.len {
                if f(AstChild::Stmts(ast.match_arms[i as usize].body)) {
                    return true;
                }
            }
            false
        }
        ExprKind::Unsafe { body } => f(AstChild::Stmts(body)),
        ExprKind::With { expr, body, .. } => {
            f(AstChild::Expr(expr)) || f(AstChild::Stmts(body))
        }
        ExprKind::CoalesceBlock(inner, body) => {
            f(AstChild::Expr(inner)) || f(AstChild::Stmts(body))
        }
        _ => false,
    }
}

fn for_each_expr_child(ast: &AstArena, eid: ExprId, mut f: impl FnMut(AstChild)) {
    any_expr_child(ast, eid, |child| {
        f(child);
        false
    });
}

fn extract_codegen_contracts(
    attrs: &[Attr],
    interner: &Interner,
    diags: &mut DiagBag,
) -> CodegenContracts {
    let mut c = CodegenContracts::default();
    for a in attrs {
        match interner.resolve(a.name) {
            "cold" => c.is_cold = true,
            "requires" => {
                for arg in &a.args {
                    match arg {
                        AttrArg::Ident(sym) => match interner.resolve(*sym) {
                            "no_calls" => c.assert_no_calls = true,
                            "no_spills" => c.assert_no_spills = true,
                            "no_checks" => c.assert_no_checks = true,
                            "no_tail" => c.assert_no_tail = true,
                            "offthread" => {}
                            other => {
                                diags.error(
                                    a.span,
                                    "codegen.contract",
                                    format!("unknown `@requires` contract `{other}`"),
                                );
                            }
                        },
                        AttrArg::KeyInt(sym, n) => match interner.resolve(*sym) {
                            "max_bytes" => {
                                if *n >= 0 && *n <= u32::MAX as i64 {
                                    c.max_bytes = Some(*n as u32);
                                } else {
                                    diags.error(
                                        a.span,
                                        "codegen.contract",
                                        "`@requires(max_bytes(N))` requires a non-negative byte limit",
                                    );
                                }
                            }
                            "max_live_gp" => {
                                if *n >= 0 && *n <= 64 {
                                    c.max_live_gp = Some(*n as u32);
                                } else {
                                    diags.error(
                                        a.span,
                                        "codegen.contract",
                                        "`@requires(max_live_gp(N))` requires a register count in `0..=64`",
                                    );
                                }
                            }
                            "max_live_vec" => {
                                if *n >= 0 && *n <= 64 {
                                    c.max_live_vec = Some(*n as u32);
                                } else {
                                    diags.error(
                                        a.span,
                                        "codegen.contract",
                                        "`@requires(max_live_vec(N))` requires a register count in `0..=64`",
                                    );
                                }
                            }
                            other => {
                                diags.error(
                                    a.span,
                                    "codegen.contract",
                                    format!("unknown `@requires` contract `{other}`"),
                                );
                            }
                        },
                        _ => {
                            diags.error(
                                a.span,
                                "codegen.contract",
                                "invalid argument inside `@requires(...)`",
                            );
                        }
                    }
                }
            }
            _ => {}
        }
    }
    c
}

fn extract_gpu_stage(
    attrs: &[Attr],
    interner: &Interner,
    span: Span,
    diags: &mut DiagBag,
) -> Option<GpuStage> {
    for a in attrs {
        if interner.resolve(a.name) == "gpu" {
            if a.args.is_empty() {
                return Some(GpuStage::Helper);
            }
            let stage_name = match &a.args[0] {
                AttrArg::Ident(id) => interner.resolve(*id),
                _ => {
                    diags.error(
                        a.span,
                        "gpu.attr.entries",
                        "expected `vertex`, `fragment`, or `compute` inside `@gpu(...)`",
                    );
                    return Some(GpuStage::Helper);
                }
            };
            match stage_name {
                "vertex" => return Some(GpuStage::Vertex),
                "fragment" => return Some(GpuStage::Fragment),
                "compute" => {
                    if a.args.len() == 1 {
                        return Some(GpuStage::Compute([64, 1, 1]));
                    }
                    if a.args.len() == 4 {
                        if let (AttrArg::Int(x), AttrArg::Int(y), AttrArg::Int(z)) =
                            (&a.args[1], &a.args[2], &a.args[3])
                        {
                            let max = u16::MAX as i64;
                            if *x > 0 && *x <= max && *y > 0 && *y <= max && *z > 0 && *z <= max {
                                return Some(GpuStage::Compute([*x as u16, *y as u16, *z as u16]));
                            }
                        }
                    }
                    diags.error(
                        span,
                        "gpu.attr.entries",
                        "`@gpu(compute)` expects either no dimensions or 3 positive integers `@gpu(compute, x, y, z)`",
                    );
                    return Some(GpuStage::Compute([64, 1, 1]));
                }
                _ => {
                    diags.error(
                        a.span,
                        "gpu.attr.entries",
                        format!("unknown `@gpu` stage `{stage_name}` (expected `vertex`, `fragment`, or `compute`)"),
                    );
                    return Some(GpuStage::Helper);
                }
            }
        }
    }
    None
}

#[inline]
pub const fn align_up(val: u32, align: u32) -> u32 {
    if align <= 1 {
        val
    } else {
        (val + align - 1) & !(align - 1)
    }
}

// ---------------------------------------------------------------------------
// Pass 1.5 Per-Function Type, Borrow, Move & Sys Checking (`TypedBody`)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct LocalId(pub u32);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoveState {
    Live,
    Moved,
    MaybeMoved,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BorrowOrigin {
    None,
    Param,
    IsPattern,
    WithAlias,
    LoopItem,
}

#[derive(Clone, Copy, Debug)]
pub struct LocalInfo {
    pub name: SymId,
    pub ty: TypeId,
    pub is_mut: bool,
    pub is_param: bool,
    pub borrow_origin: BorrowOrigin,
    pub needs_drop_flag: bool,
    /// Optional origin param index if this local holds a borrowed slice (`from param`).
    pub slice_origin: Option<u64>,
    /// Lexical scope depth where this local was declared (0 for parameters).
    pub scope_depth: u32,
    /// Deepest lexical scope depth of any local borrowed by this slice-containing local.
    pub borrow_depth: u32,
    pub span: Span,
}

impl LocalInfo {
    #[inline]
    pub fn is_borrowed(&self) -> bool {
        self.borrow_origin != BorrowOrigin::None
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VecOp {
    Push,
    Pop,
    Insert,
    Remove,
    SwapRemove,
    Retain,
    RemoveFirst,
    IndexOf,
    Contains,
    Position,
    Any,
    All,
    Count,
    Find,
    Len,
    Clear,
    Reserve,
    Resize,
    SortBy,
    Sort,
    SortByKey(TypeId),
    AsSlice,
    AsPtr,
    AsMutPtr,
    GetUnchecked,
    SetUnchecked,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MapOp {
    Insert,
    Get,
    Contains,
    Remove,
    Len,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RegionOp {
    Checkpoint,
    Format,
    Alloc(TypeId),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FmtModKind {
    FloatPrec(u8),
    IntPad(u8),
    Hex,
    HexUpper,
    Bin,
    Debug,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StringOp {
    New,
    WithCapacity,
    FromStr,
    FromUtf8,
    Len,
    Cap,
    IsEmpty,
    PushStr,
    Push,
    Pop,
    Truncate,
    PushFmt,
    Reserve,
    Clear,
    AsStr,
    AsBytes,
    IntoBytes,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SliceOp {
    Len,
    AsPtr,
    AsMutPtr,
    AsBytes,
    SplitAt,
    Fill,
    CopyFrom,
    GetUnchecked,
    SetUnchecked,
    IndexOf,
    Contains,
    Position,
    Any,
    All,
    Count,
    Find,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TableOp {
    Push,
    Spawn,
    Destroy,
    SwapRemove,
    Clear,
    Reserve,
    Append,
    Get,
    Set,
    Count,
    Row,
    RowAssert,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockCursorOp {
    Load,
    Store,
    StreamStore,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockOp {
    Fma,
    Min,
    Max,
    Abs,
    Sqrt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AtomicOp {
    Load,
    Store,
    Swap,
    FetchAdd,
    FetchSub,
    CompareExchange,
    Share,
    Wait,
    NotifyOne,
    NotifyAll,
    RawPtr,
    WakeFn,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RingOp {
    WriteSlice,
    Commit,
    AvailableWrite,
    ReadSlice,
    Consume,
    AvailableRead,
    Capacity,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TripleOp {
    Back,
    Publish,
    Front,
    Swap,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PolyMathOp {
    Min,
    Max,
    Abs,
    Clamp,
    Fma,
    Lerp,
    Sign,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BitOp {
    Ctz,
    Clz,
    Popcnt,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum StrOp {
    Hash,
    CmpIgnoreAsciiCase,
    EqIgnoreAsciiCase,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AsciiOp {
    ToAsciiLower,
    ToAsciiUpper,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedCall {
    None,
    DirectFn(FnId),
    /// Indirect call through a function pointer (`types.fnptr.repr`).
    IndirectFn {
        callee: ExprId,
        fn_ty: TypeId,
    },
    /// UFCS method call: receiver expression is prepended as arg 0.
    UfcsFn {
        fid: FnId,
        receiver: ExprId,
    },
    /// `set` parameter builder override: `base.prop(val)` (`items.fn.set.lowering`).
    SetOverride {
        root_fn: FnId,
        field_idx: u16,
        base_expr: ExprId,
    },
    /// `set ..Struct as alias` whole-struct override: `base.alias(struct_val)`.
    SetSpreadOverride {
        root_fn: FnId,
        spread_alias: SymId,
        spread_struct: TypeId,
        base_expr: ExprId,
    },
    /// Built-in container constructor (`Vec[T]()`, `Map[K, V]()`, `Table[T]()`, `Atomic[T](init)`, `RingBuffer[T](cap)`, `TripleBuffer[C]()`, `Region(cap)`).
    ContainerInit(TypeId),
    VecMethod {
        recv: ExprId,
        elem_ty: TypeId,
        op: VecOp,
    },
    MapMethod {
        recv: ExprId,
        key_ty: TypeId,
        val_ty: TypeId,
        op: MapOp,
    },
    RegionMethod {
        recv: ExprId,
        op: RegionOp,
    },
    SliceMethod {
        recv: ExprId,
        elem_ty: TypeId,
        op: SliceOp,
    },
    /// `slice.cursor()` inside `asm <target>.<name>`.
    CursorInit {
        recv: ExprId,
        elem_ty: TypeId,
        is_mut: bool,
    },
    /// `cur.advance(N)` inside `asm <target>.<name>`.
    CursorAdvance {
        recv: ExprId,
        elem_ty: TypeId,
    },
    /// 1-to-1 target hardware instruction (`arm64.*`, `neon.*`, `x86.*`, `sse.*`, `avx2.*`).
    AsmIntrinsic(crate::asm_verify::AsmIntrinsic),
    TableMethod {
        recv: ExprId,
        tbl_ty: TypeId,
        op: TableOp,
    },
    AtomicMethod {
        recv: ExprId,
        elem_ty: TypeId,
        op: AtomicOp,
    },
    RingBufferInit {
        elem_ty: TypeId,
        tuple_ty: TypeId,
    },
    RingMethod {
        recv: ExprId,
        elem_ty: TypeId,
        op: RingOp,
    },
    TripleBufferInit {
        container_ty: TypeId,
        tuple_ty: TypeId,
    },
    TripleMethod {
        recv: ExprId,
        container_ty: TypeId,
        op: TripleOp,
    },
    GpuPtrMethod {
        recv: ExprId,
        elem_ty: TypeId,
        op: GpuPtrOp,
    },
    GpuSliceMethod {
        recv: ExprId,
        elem_ty: TypeId,
        op: GpuSliceOp,
    },
    GpuBufferMethod {
        recv: ExprId,
        elem_ty: TypeId,
        op: GpuBufferOp,
    },
    GpuIntrinsic(GpuIntrinsicOp),
    GpuTexMethod {
        recv: ExprId,
        op: GpuTexOp,
    },
    GpuShaderCompile {
        recv: ExprId,
        fn_id: FnId,
    },
    /// Struct constructor `T(...)`
    StructInit(TypeId),
    /// Distinct newtype constructor `Name(val)`
    DistinctInit(TypeId),
    /// `@simd` distinct array scalar splat `Name(scalar)`
    SimdSplat(TypeId),
    /// `@simd` distinct array slice load `Name.load(slice)`
    SimdLoad(TypeId),
    /// `@simd` distinct array slice store `val.store(mut_slice)`
    SimdStore {
        recv: ExprId,
        ty: TypeId,
    },
    /// `Mask[N]` built-in methods: `.bits()`, `.any()`, `.all()`, `.count()`
    MaskMethod {
        recv: ExprId,
        lanes: u8,
        op: MaskOp,
    },
    /// `@simd` active-lane compaction: `v.compact(mask) -> (Self, u32)`
    SimdCompact {
        recv: ExprId,
        ty: TypeId,
        lanes: u8,
    },
    /// `@simd` hardware value methods: `.dot(b)`, `.avg(b)`, `.rcp_approx()`, `.rsqrt_approx()`
    SimdMethod {
        recv: ExprId,
        ty: TypeId,
        op: SimdMethodOp,
    },
    /// `Soa[T, N].load(slice)` deinterleaving load (`types.simd.soa`)
    SoaLoad {
        soa_ty: TypeId,
        elem_ty: TypeId,
        len: u8,
    },
    /// `block.store(mut_slice)` interleaving store (`types.simd.soa`)
    SoaStore {
        recv: ExprId,
        soa_ty: TypeId,
        elem_ty: TypeId,
        len: u8,
    },
    /// Fixed-size array `.as_mut_slice()` -> `mut [T]`
    ArrayAsSlice {
        recv: ExprId,
        elem_ty: TypeId,
        len: u32,
    },
    /// Fixed-size array `.len()` -> `u64`
    ArrayLen(u64),
    /// Zero-copy read-only byte view `as_bytes(val)` / `val.as_bytes()` -> `[u8]` for POD values.
    AsBytes {
        arg: ExprId,
        arg_ty: TypeId,
    },
    /// Deep value clone `clone(val)` / `val.clone()` -> `T` for cloneable types.
    Clone {
        arg: ExprId,
        arg_ty: TypeId,
    },
    /// Fixed-size array `splat(val)` / `splat(val, N)` -> `[T, N]`
    ArraySplat(TypeId),
    /// Unsafe uninitialized `Copy` value `uninit()` -> `T`
    Uninit(TypeId),
    /// Extract lane sign-bit mask `simd_movemask(v) -> u32`
    SimdMoveMask(TypeId),
    /// Explicit non-temporal streaming store fence `simd_stream_fence()` (`sfence` on x86-64, no-op on AArch64)
    SimdStreamFence,
    /// Integer bit-scan / population count intrinsic: `ctz(x)`, `clz(x)`, `popcnt(x)` -> `u32`
    BitIntrinsic {
        op: BitOp,
        arg_ty: TypeId,
        ufcs_recv: Option<ExprId>,
    },
    /// 2D row-slice iterator `fb.rows_mut(width)` for `par loop (y, mut row) in fb.rows_mut(w):` (`conc.parloop.disjoint`).
    RowsMut {
        recv: ExprId,
        elem_ty: TypeId,
        width_expr: ExprId,
    },
    /// Bit-preserving conversion between equal-sized numeric values.
    Reinterpret,
    /// `slice_from_raw_parts(ptr, len)` / `slice_from_raw_parts_mut(ptr, len)` (`ffi.ptr.quarantine`)
    SliceFromRawParts {
        is_mut: bool,
    },
    /// Enum variant constructor `E.V(...)`
    EnumInit {
        enum_ty: TypeId,
        variant_idx: u32,
    },
    /// `Enum.from_int(val)` -> `Option[Enum]`
    EnumFromInt(TypeId),
    /// Built-in `Option.Some(v)`
    OptionSome(TypeId),
    /// Built-in `Result.Ok(v)` / `Result.Err(e)`
    ResultOk(TypeId),
    ResultErr(TypeId),
    /// Flags `.bits()` or `.has(mask)`
    FlagsBits(ExprId),
    FlagsHas(ExprId),
    /// `Task[T].join()` / `.await()`
    TaskJoin(ExprId),
    /// `Task.join_all(own tasks: Vec[Task[T]]) -> Vec[T]`
    TaskJoinAll {
        elem_ty: TypeId,
    },
    /// `Task[T].try_take() -> Option[T]`
    TaskTryTake(ExprId),
    /// `Task[T].cancel()`
    TaskCancel(ExprId),
    /// `Task.is_cancelled() -> bool`
    TaskIsCancelled,
    /// Math / Clock / IO runtime intrinsic
    Runtime(RuntimeFn),
    /// UFCS math intrinsic (`rad.cos()`, `y.atan2(x)`) where receiver is arg 0
    UfcsRuntime {
        func: RuntimeFn,
        receiver: ExprId,
    },
    /// `sincos(x) -> (f64, f64)` multi-return math intrinsic
    MathSinCos,
    /// UFCS `x.sincos() -> (f64, f64)` multi-return math intrinsic
    UfcsMathSinCos(ExprId),
    /// Built-in polymorphic math intrinsic (`min`, `max`, `abs`, `clamp`),
    /// callable as a free function or via UFCS (`a.min(b)`, `x.clamp(lo, hi)`).
    PolyMath {
        op: PolyMathOp,
        ty: TypeId,
        receiver: Option<ExprId>,
    },
    /// Built-in inline value selector `select(cond, a, b) -> T`.
    Select(TypeId),
    /// `print` / `write` / `debug` / `assert`
    BuiltinPrint {
        newline: bool,
    },
    BuiltinFormat,
    BuiltinFmt,
    FmtMod {
        recv: ExprId,
        kind: FmtModKind,
    },
    StringStatic(StringOp),
    StringMethod {
        recv: ExprId,
        op: StringOp,
    },
    StrMethod {
        recv: ExprId,
        op: StrOp,
    },
    AsciiMethod {
        recv: ExprId,
        op: AsciiOp,
    },
    BuiltinDebug,
    UfcsDebug(ExprId),
    BuiltinAssert,
    /// `t.col.as_slice()` / `t.col.as_mut_slice()` / `v.col.as_slice()` (`data.table.borrowing`)
    TableColAsSlice {
        col_expr: ExprId,
        col_idx: u16,
        col_ty: TypeId,
        is_view: bool,
    },
    /// Column reductions `t.col.sum()` / `.min()` / `.max()` / `.any()` / `.all()` (`data.simd-loop.reductions`)
    ColReduce {
        col_expr: ExprId,
        col_idx: u16,
        col_ty: TypeId,
        is_view: bool,
        op: ColReduceOp,
    },
    ColMaskMethod {
        mask_expr: ExprId,
        owner_ty: TypeId,
        is_view: bool,
        op: ColMaskOp,
    },
    /// Comptime reflection constant result
    ComptimeInt(i64),
    /// Comptime reflection string result (`type_name`, `field_name`, `variant_name`, `column_name`)
    /// indexed into `TypedBody::comptime_strs`.
    ComptimeStr(u32),
    /// Compile-time no-op (e.g. `static_assert`)
    Noop,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SimdMethodOp {
    Dot,
    Avg,
    RcpApprox,
    RsqrtApprox,
    Lookup,
    Slide,
    Shuffle,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MaskOp {
    Bits,
    Any,
    All,
    Count,
    First,
    Select,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColMaskOp {
    Count,
    Any,
    All,
    First,
    CollectIds,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlockMaskOp {
    Any,
    All,
    None,
    Select,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColReduceOp {
    Sum,
    Min,
    Max,
    Any,
    All,
    Count,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuPtrOp {
    Addr,
    Add,
    AsRw,
    AsRo,
    AtomicAdd,
    AtomicSub,
    AtomicMin,
    AtomicMax,
    AtomicAnd,
    AtomicOr,
    AtomicXor,
    AtomicExchange,
    AtomicCas,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuSliceOp {
    AsRo,
    Len,
    Ptr,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuBufferOp {
    Ptr,
    PtrRw,
    Slice,
    SliceRw,
    Len,
    Block,
    Write,
    Read,
    Free,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuIntrinsicOp {
    VertexId,
    InstanceId,
    BaseInstance,
    FragCoord,
    ThreadId,
    GroupId,
    LocalId,
    GroupBarrier,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuTexOp {
    Sample,
    Sample3d,
    Sample2dArray,
    SampleCube,
    Read,
    Write,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedField {
    None,
    StructField {
        offset: u32,
        field_ty: TypeId,
    },
    Swizzle {
        struct_ty: TypeId,
        lane_ty: TypeId,
        lanes: u8,
        perm: [u8; 4],
    },
    EnumUnitVariant {
        enum_ty: TypeId,
        tag: i64,
    },
    FlagVariant {
        flag_ty: TypeId,
        value: i64,
    },
    OptionNone(TypeId),
    OrderingConst(u8),
    TableRows,
    TableRowSlice,
    ZipIter,
    CursorRemaining,
    StrLines(ExprId),
    StrChars(ExprId),
    TableCol {
        tbl_ty: TypeId,
        col_idx: u16,
        col_ty: TypeId,
    },
    TableColGroup {
        root_expr: ExprId,
        is_view: bool,
        owner_ty: TypeId,
        struct_ty: TypeId,
        col_start: u16,
        col_count: u16,
        is_mut: bool,
    },
    ViewCol {
        view_ty: TypeId,
        col_idx: u16,
        col_ty: TypeId,
        is_mut: bool,
    },
    /// `fields_of(...)` static unrolling loop (`refl.unroll`), index into `TypedBody::fields_of_plans`.
    FieldsOfLoop(u32),
    /// `field.name` inside `loop field in fields_of(...)`, index into `TypedBody::comptime_strs`.
    FieldsOfName(u32),
    /// `field.offset` inside `loop field in fields_of(...)`, byte offset (`u64`).
    FieldsOfOffset(u32),
    /// `field.value` inside `loop field in fields_of(val)`.
    FieldsOfValue {
        plan_idx: u32,
        offset: u32,
        field_ty: TypeId,
    },
    /// `m.indices()` bit-scan iterator inside `loop lane in m.indices():` (`types.simd.mask`).
    MaskIndices {
        recv: ExprId,
        lanes: u8,
    },
}

/// Fixed-capacity inline field path for sound nested-field borrow aliasing (`mem.borrow.aliasing`).
/// Two paths are disjoint iff they diverge at some shared prefix index `i < min(a.len, b.len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct FieldPath {
    segs: [SymId; 8],
    len: u8,
}

impl FieldPath {
    const EMPTY: Self = Self {
        segs: [SymId(0); 8],
        len: 0,
    };

    #[inline]
    fn push(mut self, sym: SymId) -> Self {
        if (self.len as usize) < self.segs.len() {
            self.segs[self.len as usize] = sym;
            self.len += 1;
        }
        self
    }

    #[inline]
    fn is_disjoint(self, other: Self) -> bool {
        let n = (self.len as usize).min(other.len as usize);
        for i in 0..n {
            if self.segs[i] != other.segs[i] {
                return true;
            }
        }
        false
    }
}

impl ResolvedCall {
    fn mutated_receiver(&self) -> Option<ExprId> {
        match *self {
            ResolvedCall::VecMethod { recv, op, .. }
                if matches!(
                    op,
                    VecOp::Push
                        | VecOp::Pop
                        | VecOp::Insert
                        | VecOp::Remove
                        | VecOp::SwapRemove
                        | VecOp::Retain
                        | VecOp::RemoveFirst
                        | VecOp::Clear
                        | VecOp::Reserve
                        | VecOp::Resize
                        | VecOp::SortBy
                        | VecOp::Sort
                        | VecOp::SortByKey(_)
                        | VecOp::SetUnchecked
                ) =>
            {
                Some(recv)
            }
            ResolvedCall::MapMethod { recv, op, .. }
                if matches!(op, MapOp::Insert | MapOp::Remove) =>
            {
                Some(recv)
            }
            ResolvedCall::StringMethod { recv, op }
                if matches!(
                    op,
                    StringOp::PushStr
                    | StringOp::Push
                    | StringOp::Pop
                    | StringOp::Truncate
                    | StringOp::PushFmt
                    | StringOp::Reserve
                    | StringOp::Clear
                ) =>
            {
                Some(recv)
            }
            ResolvedCall::TableMethod { recv, op, .. }
                if matches!(
                    op,
                    TableOp::Push
                        | TableOp::Spawn
                        | TableOp::Destroy
                        | TableOp::SwapRemove
                        | TableOp::Clear
                        | TableOp::Reserve
                        | TableOp::Append
                        | TableOp::Set
                ) =>
            {
                Some(recv)
            }
            _ => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BorrowKind {
    Shared,
    Mut,
    /// Prevents moving the local (e.g. referenced by `defer` or non-buffer `origin_params`),
    /// without blocking mutation.
    MoveLock { is_defer: bool },
}

/// Active lexical borrow tracked in `BodyChecker`.
#[derive(Clone, Debug)]
struct ActiveBorrow {
    local: LocalId,
    field: FieldPath,
    kind: BorrowKind,
    scope_depth: usize,
    span: Span,
}

/// Precomputed slice or fixed-size array access inside a `simd loop`.
#[derive(Debug, Clone)]
pub struct SimdSliceAccess {
    /// Base expression (`arr`, `slice`, or struct field chain `ch.pcm_l`).
    pub base_expr: ExprId,
    pub elem_ty: TypeId,
    /// `Some(len)` for fixed-size arrays `[T, N]`; `None` for slices `[T]` / `mut [T]`.
    pub array_len: Option<u64>,
    /// The index expression `idx` in `base[idx]` for unambiguous lookup during lowering.
    pub idx_expr: ExprId,
    /// True when `idx` has a loop-invariant affine offset around the induction variable.
    pub has_offset: bool,
}

/// Precomputed vectorization plan for a `simd loop` or `par simd loop`, built during
/// Pass 1.5 type-checking so `lower.rs` needs no extra AST analysis or pointer-collection walks.
#[derive(Debug, Clone)]
pub struct SimdLoopPlan {
    pub stmt: StmtId,
    /// Whether the induction variable is data, not just an address index.
    pub index_as_value: bool,
    pub step: usize,
    pub cols: Vec<(ExprId, u16, bool, TypeId)>,
    pub slices: Vec<SimdSliceAccess>,
}

/// Per-expression typed metadata snapshot for one statically unrolled `fields_of` iteration.
#[derive(Debug, Clone)]
pub struct FieldsOfExprOverride {
    pub eid: ExprId,
    pub ty: TypeId,
    pub local: Option<LocalId>,
    pub is_move: bool,
    pub const_val: Option<ConstVal>,
    pub call: ResolvedCall,
    pub field: ResolvedField,
}

/// One statically unrolled field iteration inside a `loop field in fields_of(...):` statement.
#[derive(Debug, Clone)]
pub struct FieldsOfIter {
    pub field_idx: u16,
    pub field_offset: u32,
    pub field_ty: TypeId,
    pub expr_overrides: Vec<FieldsOfExprOverride>,
    pub stmt_overrides: Vec<(StmtId, Option<LocalId>)>,
}

/// Static unrolling plan for `loop field in fields_of(val_or_Type):` (`refl.unroll`).
#[derive(Debug, Clone)]
pub struct FieldsOfPlan {
    pub stmt: StmtId,
    pub struct_ty: TypeId,
    pub target_expr: Option<ExprId>,
    pub iterations: Vec<FieldsOfIter>,
}

/// Active `fields_of` iteration context during Pass 1.5 type-checking.
struct ActiveFieldsOfCheck {
    plan_idx: u32,
    var_sym: SymId,
    has_value: bool,
    field_name_idx: u32,
    field_offset: u32,
    field_ty: TypeId,
    touched_exprs: Vec<ExprId>,
    touched_stmts: Vec<StmtId>,
}

/// Reusable typed metadata for a single function body inside `WorkerScratch`.
#[derive(Debug, Default)]
pub struct TypedBody {
    pub expr_types: Vec<TypeId>,
    pub expr_locals: Vec<Option<LocalId>>,
    /// Compact per-expr move flags; empty when a function has no non-Copy moves.
    pub expr_moves: Vec<bool>,
    /// Compact per-expr statically non-zero flags (lazily populated; empty when unused).
    pub expr_nonzero: Vec<bool>,
    /// Compact per-expr statically proven in-bounds index flags (lazily populated; empty when unused).
    pub expr_in_bounds: Vec<bool>,
    pub expr_consts: Vec<Option<ConstVal>>,
    pub pat_consts: Vec<Option<ConstVal>>,
    /// Top-level function reference in expression position (`types.fnptr.repr`).
    pub expr_fn_refs: Vec<Option<FnId>>,
    pub call_targets: Vec<ResolvedCall>,
    pub field_targets: Vec<ResolvedField>,
    pub stmt_locals: Vec<Option<LocalId>>,
    pub multi_target_locals: Vec<Option<LocalId>>,
    pub struct_target_locals: Vec<Option<(LocalId, u32)>>,
    pub locals: Vec<LocalInfo>,
    /// Body-local composite types synthesized without mutating `ProgramIndex`.
    pub extra_types: Vec<TypeMeta>,
    /// Precomputed SIMD plans for `simd loop` / `par simd loop` statements.
    pub simd_plans: Vec<SimdLoopPlan>,
    /// Compile-time reflection strings referenced by `ResolvedCall::ComptimeStr(idx)` / `FieldsOfName(idx)`.
    pub comptime_strs: Vec<String>,
    /// Static unrolling plans for `loop field in fields_of(...):` (`refl.unroll`).
    pub fields_of_plans: Vec<FieldsOfPlan>,
    /// Sparse list of `(StmtId, LocalId)` for `par loop (idx, x)` index variables.
    pub par_loop_index_locals: Vec<(StmtId, LocalId)>,
    /// Sparse list of `(ExprId, LocalId)` for `with ... as alias:` expression aliases.
    pub with_expr_locals: Vec<(ExprId, LocalId)>,
    /// Sparse list of functions referenced (called or taken as fn pointers) in this body.
    pub used_fns: Vec<FnId>,
}

impl TypedBody {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.expr_types.clear();
        self.expr_locals.clear();
        self.expr_moves.clear();
        self.expr_nonzero.clear();
        self.expr_in_bounds.clear();
        self.expr_consts.clear();
        self.pat_consts.clear();
        self.expr_fn_refs.clear();
        self.call_targets.clear();
        self.field_targets.clear();
        self.stmt_locals.clear();
        self.multi_target_locals.clear();
        self.struct_target_locals.clear();
        self.locals.clear();
        self.extra_types.clear();
        self.simd_plans.clear();
        self.comptime_strs.clear();
        self.fields_of_plans.clear();
        self.par_loop_index_locals.clear();
        self.with_expr_locals.clear();
        self.used_fns.clear();
    }

    #[inline]
    pub fn par_loop_index_local(&self, sid: StmtId) -> Option<LocalId> {
        self.par_loop_index_locals
            .iter()
            .find(|(s, _)| *s == sid)
            .map(|(_, lid)| *lid)
    }

    #[inline]
    pub fn with_expr_local(&self, eid: ExprId) -> Option<LocalId> {
        self.with_expr_locals
            .iter()
            .find(|(e, _)| *e == eid)
            .map(|(_, lid)| *lid)
    }

    #[inline]
    pub fn mark_nonzero(&mut self, eid: ExprId) {
        let idx = eid.0 as usize;
        if self.expr_nonzero.len() <= idx {
            self.expr_nonzero.resize(self.expr_types.len().max(idx + 1), false);
        }
        self.expr_nonzero[idx] = true;
    }

    #[inline]
    pub fn is_expr_nonzero(&self, eid: ExprId) -> bool {
        self.expr_nonzero
            .get(eid.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn mark_in_bounds(&mut self, eid: ExprId) {
        let idx = eid.0 as usize;
        if self.expr_in_bounds.len() <= idx {
            self.expr_in_bounds.resize(self.expr_types.len().max(idx + 1), false);
        }
        self.expr_in_bounds[idx] = true;
    }

    #[inline]
    pub fn is_expr_in_bounds(&self, eid: ExprId) -> bool {
        self.expr_in_bounds
            .get(eid.0 as usize)
            .copied()
            .unwrap_or(false)
    }

    #[inline]
    pub fn is_expr_move(&self, eid: ExprId) -> bool {
        self.expr_moves.get(eid.0 as usize).copied().unwrap_or(false)
    }

    pub fn simd_plan(&self, sid: StmtId) -> Option<&SimdLoopPlan> {
        self.simd_plans.iter().find(|p| p.stmt == sid)
    }

    pub fn simd_type_native_lanes(&self, index: &ProgramIndex, ty: TypeId) -> Option<usize> {
        let base = if let TypeKind::Distinct { underlying, .. } = self.type_meta(index, ty).kind {
            underlying
        } else {
            ty
        };
        match base {
            TypeId::F64 | TypeId::I64 | TypeId::U64 => Some(2),
            TypeId::F32 | TypeId::I32 | TypeId::U32 => Some(4),
            TypeId::I16 | TypeId::U16 => Some(8),
            TypeId::I8 | TypeId::U8 | TypeId::BOOL => Some(16),
            _ => match &self.type_meta(index, base).kind {
                TypeKind::Struct(sm)
                    if sm.is_simd
                        && sm.simd_lanes == 4
                        && matches!(sm.simd_lane, Some(TypeId::U8 | TypeId::I8)) =>
                {
                    Some(4)
                }
                TypeKind::Enum(em) => self.simd_type_native_lanes(index, em.repr_ty),
                _ => None,
            },
        }
    }

    #[inline]
    pub fn type_meta<'a>(&'a self, index: &'a ProgramIndex, tid: TypeId) -> &'a TypeMeta {
        let i = tid.0 as usize;
        if i < index.types.len() {
            &index.types[i]
        } else {
            &self.extra_types[i - index.types.len()]
        }
    }

    #[inline]
    pub fn is_scalar_ir(&self, index: &ProgramIndex, tid: TypeId) -> bool {
        if (tid.0 as usize) < index.types.len() {
            index.is_scalar_ir(tid)
        } else {
            matches!(
                self.type_meta(index, tid).kind,
                TypeKind::Handle(_)
                    | TypeKind::RowId(_)
                    | TypeKind::AsmVec(_)
                    | TypeKind::Mask(_)
                    | TypeKind::Table(_)
                    | TypeKind::Map(..)
                    | TypeKind::Task(_)
            | TypeKind::Atomic(_)
            | TypeKind::RingTx(_)
            | TypeKind::RingRx(_)
            | TypeKind::TripleWriter(_)
            | TypeKind::TripleReader(_)
                    | TypeKind::Ptr(_)
                    | TypeKind::FnPtr(_)
                    | TypeKind::GpuPtr { .. }
                    | TypeKind::Region
            )
        }
    }
}

/// Reusable scratch buffers for Pass 1.5 body type/borrow/move checking.
#[derive(Debug, Default)]
pub struct SemaScratch {
    scopes: Vec<(SymId, LocalId)>,
    move_states: Vec<MoveState>,
    move_spans: Vec<Span>,
    borrows: Vec<ActiveBorrow>,
    call_borrows: Vec<(LocalId, FieldPath, bool, Option<(u64, u64)>)>,
    call_borrow_indices: Vec<usize>,
    saved_moves: Vec<MoveState>,
    accesses: Vec<(LocalId, FieldPath, u64, u64)>,
    in_bounds_of: Vec<(u32, u32)>,
    le_len_of: Vec<(u32, u32)>,
    saved_bounds_stack: Vec<(u32, u32)>,
    tmp_bounds: Vec<(u32, u32)>,
    loop_move_buf: Vec<MoveState>,
    loop_move_marks: Vec<(usize, u32)>,
    rowid_origins: FxHashMap<LocalId, LocalId>,
}

impl SemaScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.scopes.clear();
        self.move_states.clear();
        self.move_spans.clear();
        self.borrows.clear();
        self.call_borrows.clear();
        self.call_borrow_indices.clear();
        self.saved_moves.clear();
        self.accesses.clear();
        self.in_bounds_of.clear();
        self.le_len_of.clear();
        self.saved_bounds_stack.clear();
        self.tmp_bounds.clear();
        self.loop_move_buf.clear();
        self.loop_move_marks.clear();
        self.rowid_origins.clear();
    }
}

/// Type-checks, borrow-checks, and validates a parsed function body into `out`.
pub fn check_body<I: SymInterner>(
    full_src: &str,
    index: &ProgramIndex,
    interner: &I,
    fn_id: FnId,
    ast: &AstArena,
    body: ParsedBody,
    out: &mut TypedBody,
    diags: &mut DiagBag,
) {
    let mut scratch = SemaScratch::new();
    check_body_with_scratch(
        full_src,
        index,
        interner,
        fn_id,
        ast,
        body,
        &mut scratch,
        out,
        diags,
    );
}

/// Zero-allocation version of `check_body` reusing `WorkerScratch::sema`.
pub fn check_body_with_scratch<I: SymInterner>(
    full_src: &str,
    index: &ProgramIndex,
    interner: &I,
    fn_id: FnId,
    ast: &AstArena,
    body: ParsedBody,
    scratch: &mut SemaScratch,
    out: &mut TypedBody,
    diags: &mut DiagBag,
) {
    out.clear();
    scratch.clear();
    out.expr_types.resize(ast.exprs.len(), TypeId::ERROR);
    out.expr_locals.resize(ast.exprs.len(), None);
    out.expr_consts.resize(ast.exprs.len(), None);
    out.pat_consts.resize(ast.pats.len(), None);
    out.expr_fn_refs.resize(ast.exprs.len(), None);
    out.call_targets.resize(ast.exprs.len(), ResolvedCall::None);
    out.field_targets
        .resize(ast.exprs.len(), ResolvedField::None);
    out.stmt_locals.resize(ast.stmts.len(), None);
    out.multi_target_locals.resize(ast.multi_targets.len(), None);
    out.struct_target_locals
        .resize(ast.struct_targets.len(), None);

    let sig = &index.fns[fn_id.0 as usize];

    let mut has_non_copy = false;
    for (pi, p) in sig.params.iter().enumerate() {
        let lid = LocalId(out.locals.len() as u32);
        if !index.type_meta(p.ty).is_copy {
            has_non_copy = true;
        }
        out.locals.push(LocalInfo {
            name: p.name,
            ty: p.ty,
            is_mut: p.mode == ParamMode::Mut || p.mode == ParamMode::Own,
            is_param: true,
            borrow_origin: if p.mode != ParamMode::Own {
                BorrowOrigin::Param
            } else {
                BorrowOrigin::None
            },
            needs_drop_flag: false,
            slice_origin: if pi < 64 { Some(1u64 << pi) } else { None },
            scope_depth: 0,
            borrow_depth: 0,
            span: p.span,
        });
        scratch.move_states.push(MoveState::Live);
        scratch.scopes.push((p.name, lid));
    }

    // Bind `set` parameters into local scope inside the function body.
    let mut spread_aliases: Vec<(SymId, TypeId)> = Vec::new();
    for sf in &sig.set_fields {
        let lid = LocalId(out.locals.len() as u32);
        if !index.type_meta(sf.ty).is_copy {
            has_non_copy = true;
        }
        out.locals.push(LocalInfo {
            name: sf.name,
            ty: sf.ty,
            is_mut: false,
            is_param: true,
            borrow_origin: BorrowOrigin::Param,
            needs_drop_flag: false,
            slice_origin: None,
            scope_depth: 0,
            borrow_depth: 0,
            span: sig.header_span,
        });
        scratch.move_states.push(MoveState::Live);
        if sf.spread_alias.is_none() {
            scratch.scopes.push((sf.name, lid));
        } else if let (Some(alias), Some(stid)) = (sf.spread_alias, sf.spread_struct) {
            if !spread_aliases.iter().any(|&(a, _)| a == alias) {
                spread_aliases.push((alias, stid));
            }
        }
    }
    for (alias, stid) in spread_aliases {
        let lid = LocalId(out.locals.len() as u32);
        if !index.type_meta(stid).is_copy {
            has_non_copy = true;
        }
        out.locals.push(LocalInfo {
            name: alias,
            ty: stid,
            is_mut: false,
            is_param: false,
            borrow_origin: BorrowOrigin::Param,
            needs_drop_flag: false,
            slice_origin: None,
            scope_depth: 0,
            borrow_depth: 0,
            span: sig.header_span,
        });
        scratch.move_states.push(MoveState::Live);
        scratch.scopes.push((alias, lid));
    }

    let mut checker = BodyChecker {
        full_src,
        index,
        interner,
        sig,
        ast,
        out,
        scopes: &mut scratch.scopes,
        move_states: &mut scratch.move_states,
        move_spans: &mut scratch.move_spans,
        borrows: &mut scratch.borrows,
        call_borrows: &mut scratch.call_borrows,
        call_borrow_indices: &mut scratch.call_borrow_indices,
        accesses: &mut scratch.accesses,
        track_accesses: false,
        has_non_copy,
        scope_depth: 0,
        loop_depth: 0,
        loop_local_mark: 0,
        simd_loop_depth: 0,
        with_header_expr: None,
        active_simd: None,
        unsafe_depth: 0,
        allow_inline_fn_ref: false,
        nonzero_mask: 0,
        in_bounds_of: &mut scratch.in_bounds_of,
        le_len_of: &mut scratch.le_len_of,
        saved_bounds_stack: &mut scratch.saved_bounds_stack,
        tmp_bounds: &mut scratch.tmp_bounds,
        fields_of_stack: Vec::new(),
        loop_move_buf: &mut scratch.loop_move_buf,
        loop_move_marks: &mut scratch.loop_move_marks,
        rowid_origins: &mut scratch.rowid_origins,
        diags,
    };

    let tail_ty = checker.check_block(body.stmts, Some(sig.ret_ty));
    if sig.ret_ty != TypeId::VOID
        && tail_ty != TypeId::NEVER
        && tail_ty != TypeId::ERROR
        && !checker.types_compatible(tail_ty, sig.ret_ty)
    {
        let expected_s = checker.fmt_ty(sig.ret_ty);
        let found_s = checker.fmt_ty(tail_ty);
        let tail_span = if body.stmts.len > 0 {
            let last_sid = ast.stmt_ids[(body.stmts.start + body.stmts.len - 1) as usize];
            ast.stmt(last_sid).span
        } else {
            sig.header_span
        };
        let mut diag = Diagnostic::error(
            tail_span,
            format!("mismatched return type: expected `{expected_s}`, found `{found_s}`"),
        )
        .with_rule("items.fn.tail-return")
        .with_primary_label(format!("expected `{expected_s}`, found `{found_s}`"));
        if tail_span != sig.header_span {
            diag = diag.with_label(
                sig.header_span,
                format!("expected `{expected_s}` because of return type"),
            );
        }
        checker.diags.emit(diag);
    }
    if sig.ret_ty != TypeId::VOID && tail_ty != TypeId::NEVER && body.stmts.len > 0 {
        let last_sid = ast.stmt_ids[(body.stmts.start + body.stmts.len - 1) as usize];
        if let StmtKind::Expr(tail_e) = ast.stmt(last_sid).kind {
            checker.consume_expr(tail_e);
            if !sig.origin_params.is_empty() || checker.local_type_contains_borrow(sig.ret_ty) {
                checker.verify_slice_origin(tail_e, ast.stmt(last_sid).span);
            }
        }
    }
    if matches!(sig.kind, crate::ast::FnKind::Asm(_)) && !checker.diags.has_errors() {
        crate::asm_verify::verify_asm_body(
            index,
            interner,
            ast,
            checker.out,
            body.stmts,
            sig,
            checker.diags,
        );
    }
}

struct ActiveSimdLoop {
    var_lid: LocalId,
    index_as_value: bool,
    min_lanes: usize,
    saw_any: bool,
    float_lanes: Option<usize>,
    valid: bool,
    cols: Vec<(ExprId, u16, bool, TypeId)>,
    slices: Vec<SimdSliceAccess>,
}

struct BodyChecker<'a, I: SymInterner> {
    full_src: &'a str,
    index: &'a ProgramIndex,
    interner: &'a I,
    sig: &'a FnSig,
    ast: &'a AstArena,
    out: &'a mut TypedBody,
    scopes: &'a mut Vec<(SymId, LocalId)>,
    move_states: &'a mut Vec<MoveState>,
    move_spans: &'a mut Vec<Span>,
    borrows: &'a mut Vec<ActiveBorrow>,
    call_borrows: &'a mut Vec<(LocalId, FieldPath, bool, Option<(u64, u64)>)>,
    call_borrow_indices: &'a mut Vec<usize>,
    accesses: &'a mut Vec<(LocalId, FieldPath, u64, u64)>,
    track_accesses: bool,
    has_non_copy: bool,
    scope_depth: usize,
    loop_depth: u32,
    loop_local_mark: u32,
    simd_loop_depth: u32,
    with_header_expr: Option<ExprId>,
    active_simd: Option<ActiveSimdLoop>,
    unsafe_depth: u32,
    allow_inline_fn_ref: bool,
    /// Bitmask of locals (LocalId < 64) statically known to be non-zero in the current path.
    nonzero_mask: u64,
    /// O(1) local `< len` narrowing: `(idx_local, seq_local)` where unsigned `idx < seq.len`.
    in_bounds_of: &'a mut Vec<(u32, u32)>,
    /// O(1) local `<= len` narrowing: `(bound_local, seq_local)` where unsigned `bound <= seq.len`.
    le_len_of: &'a mut Vec<(u32, u32)>,
    /// Reusable save/restore stack for `(in_bounds_of, le_len_of)` across branches/loops.
    saved_bounds_stack: &'a mut Vec<(u32, u32)>,
    /// Reusable scratch buffer for temporary condition bounds lists.
    tmp_bounds: &'a mut Vec<(u32, u32)>,
    fields_of_stack: Vec<ActiveFieldsOfCheck>,
    /// Flat reusable stack of pre-loop move state snapshots for loop back-edge checks.
    loop_move_buf: &'a mut Vec<MoveState>,
    loop_move_marks: &'a mut Vec<(usize, u32)>,
    /// Tracks which table local a `RowId[T]` (or `Option[RowId[T]]`) originated from (`data.table.rowid`).
    rowid_origins: &'a mut FxHashMap<LocalId, LocalId>,
    diags: &'a mut DiagBag,
}

impl<'a, I: SymInterner> BodyChecker<'a, I> {
    #[inline]
    fn lookup_local(&self, sym: SymId) -> Option<LocalId> {
        for &(s, lid) in self.scopes.iter().rev() {
            if s == sym {
                return Some(lid);
            }
        }
        None
    }

    fn expr_rowid_origin(&self, eid: ExprId) -> Option<LocalId> {
        match self.ast.expr(eid).kind {
            ExprKind::Paren(inner) => self.expr_rowid_origin(inner),
            ExprKind::Ident(sym) => {
                let lid = self.lookup_local(sym)?;
                self.rowid_origins.get(&lid).copied()
            }
            ExprKind::Call { .. } => {
                if let ResolvedCall::TableMethod {
                    recv,
                    op: TableOp::Row | TableOp::RowAssert,
                    ..
                } = self.out.call_targets[eid.0 as usize]
                {
                    self.resolve_place(recv).map(|(lid, _)| lid)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn record_pattern_rowid_origins(&mut self, scrutinee: ExprId, before_locals: usize) {
        if let Some(tbl_lid) = self.expr_rowid_origin(scrutinee) {
            for i in before_locals..self.out.locals.len() {
                if matches!(self.tmeta(self.out.locals[i].ty).kind, TypeKind::RowId(_)) {
                    self.rowid_origins.insert(LocalId(i as u32), tbl_lid);
                }
            }
        }
    }

    fn types_exact_eq(&self, a: TypeId, b: TypeId) -> bool {
        if a == b || a == TypeId::ERROR || b == TypeId::ERROR {
            return true;
        }
        match (&self.tmeta(a).kind, &self.tmeta(b).kind) {
            (TypeKind::FnPtr(fa), TypeKind::FnPtr(fb)) => {
                fa.is_extern == fb.is_extern
                    && fa.params.len() == fb.params.len()
                    && self.types_exact_eq(fa.ret, fb.ret)
                    && fa
                        .params
                        .iter()
                        .zip(fb.params.iter())
                        .all(|((m1, t1), (m2, t2))| m1 == m2 && self.types_exact_eq(*t1, *t2))
            }
            (
                TypeKind::Slice {
                    elem: e1,
                    is_mut: m1,
                },
                TypeKind::Slice {
                    elem: e2,
                    is_mut: m2,
                },
            ) => m1 == m2 && self.types_exact_eq(*e1, *e2),
            (
                TypeKind::Array { elem: e1, len: l1 },
                TypeKind::Array { elem: e2, len: l2 },
            ) => l1 == l2 && self.types_exact_eq(*e1, *e2),
            (TypeKind::Vec(e1), TypeKind::Vec(e2)) => self.types_exact_eq(*e1, *e2),
            (TypeKind::Mask(a), TypeKind::Mask(b)) => a == b,
            (
                TypeKind::ColMask {
                    owner_ty: a,
                    is_view: av,
                },
                TypeKind::ColMask {
                    owner_ty: b,
                    is_view: bv,
                },
            ) => a == b && av == bv,
            (
                TypeKind::SimdVec { elem: e1, len: l1 },
                TypeKind::SimdVec { elem: e2, len: l2 },
            ) => l1 == l2 && self.types_exact_eq(*e1, *e2),
            (
                TypeKind::Soa { elem: e1, len: l1 },
                TypeKind::Soa { elem: e2, len: l2 },
            ) => l1 == l2 && self.types_exact_eq(*e1, *e2),
            (
                TypeKind::Cursor { elem: e1, is_mut: m1 },
                TypeKind::Cursor { elem: e2, is_mut: m2 },
            ) => m1 == m2 && self.types_exact_eq(*e1, *e2),
            (TypeKind::AsmVec(a), TypeKind::AsmVec(b)) => a == b,
            (TypeKind::Map(k1, v1), TypeKind::Map(k2, v2)) => {
                self.types_exact_eq(*k1, *k2) && self.types_exact_eq(*v1, *v2)
            }
            (TypeKind::Option(x), TypeKind::Option(y)) => self.types_exact_eq(*x, *y),
            (TypeKind::Result(o1, e1), TypeKind::Result(o2, e2)) => {
                self.types_exact_eq(*o1, *o2) && self.types_exact_eq(*e1, *e2)
            }
            (TypeKind::Tuple(ta), TypeKind::Tuple(tb)) => {
                ta.len() == tb.len()
                    && ta
                        .iter()
                        .zip(tb.iter())
                        .all(|(&x, &y)| self.types_exact_eq(x, y))
            }
            _ => false,
        }
    }

    fn types_compatible(&self, src: TypeId, dst: TypeId) -> bool {
        if src == dst || src == TypeId::ERROR || dst == TypeId::ERROR || src == TypeId::NEVER {
            return true;
        }
        if src.can_widen_to(dst) {
            return true;
        }
        // `types.string`: `String` implicitly borrows as `str`.
        if src == TypeId::STRING && dst == TypeId::STR {
            return true;
        }
        // Structural equivalence for body-local synthesized composites and `Table[T]` -> `view` coercion!
        match (&self.tmeta(src).kind, &self.tmeta(dst).kind) {
            (
                TypeKind::Slice {
                    elem: e1,
                    is_mut: m1,
                },
                TypeKind::Slice {
                    elem: e2,
                    is_mut: m2,
                },
            ) => self.types_exact_eq(*e1, *e2) && (*m1 == *m2 || (*m1 && !*m2)),
            (
                TypeKind::Array { elem: e1, len: l1 },
                TypeKind::Array { elem: e2, len: l2 },
            ) => self.types_exact_eq(*e1, *e2) && l1 == l2,
            (TypeKind::Array { elem: e1, .. }, TypeKind::Slice { elem: e2, .. }) => {
                self.types_exact_eq(*e1, *e2)
            }
            (TypeKind::Vec(e1), TypeKind::Vec(e2)) => self.types_exact_eq(*e1, *e2),
            (TypeKind::Mask(a), TypeKind::Mask(b)) => a == b,
            (
                TypeKind::ColMask {
                    owner_ty: a,
                    is_view: av,
                },
                TypeKind::ColMask {
                    owner_ty: b,
                    is_view: bv,
                },
            ) => a == b && av == bv,
            (
                TypeKind::SimdVec { elem: e1, len: l1 },
                TypeKind::SimdVec { elem: e2, len: l2 },
            ) => l1 == l2 && self.types_exact_eq(*e1, *e2),
            (
                TypeKind::Soa { elem: e1, len: l1 },
                TypeKind::Soa { elem: e2, len: l2 },
            ) => l1 == l2 && self.types_exact_eq(*e1, *e2),
            (
                TypeKind::Cursor { elem: e1, is_mut: m1 },
                TypeKind::Cursor { elem: e2, is_mut: m2 },
            ) => m1 == m2 && self.types_exact_eq(*e1, *e2),
            (TypeKind::AsmVec(a), TypeKind::AsmVec(b)) => a == b,
            (TypeKind::Map(k1, v1), TypeKind::Map(k2, v2)) => {
                self.types_exact_eq(*k1, *k2) && self.types_exact_eq(*v1, *v2)
            }
            (TypeKind::Option(a), TypeKind::Option(b)) => self.types_exact_eq(*a, *b),
            (TypeKind::Result(o1, e1), TypeKind::Result(o2, e2)) => {
                self.types_exact_eq(*o1, *o2) && self.types_exact_eq(*e1, *e2)
            }
            (TypeKind::FnPtr(_), TypeKind::FnPtr(_)) => self.types_exact_eq(src, dst),
            (TypeKind::Handle(a), TypeKind::Handle(b)) => a == b,
            (TypeKind::RowId(a), TypeKind::RowId(b)) => a == b,
            (TypeKind::Table(t1), TypeKind::Table(t2)) => t1.row_ty == t2.row_ty,
            (TypeKind::Task(a), TypeKind::Task(b)) => self.types_exact_eq(*a, *b),
            (TypeKind::Atomic(a), TypeKind::Atomic(b)) => self.types_exact_eq(*a, *b),
            (TypeKind::RingTx(a), TypeKind::RingTx(b)) => self.types_exact_eq(*a, *b),
            (TypeKind::RingRx(a), TypeKind::RingRx(b)) => self.types_exact_eq(*a, *b),
            (TypeKind::TripleWriter(a), TypeKind::TripleWriter(b)) => self.types_exact_eq(*a, *b),
            (TypeKind::TripleReader(a), TypeKind::TripleReader(b)) => self.types_exact_eq(*a, *b),
            (TypeKind::Ptr(a), TypeKind::Ptr(b)) => self.types_exact_eq(*a, *b) || *b == TypeId::VOID,
            (TypeKind::Tuple(a), TypeKind::Tuple(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(&x, &y)| self.types_compatible(x, y))
            }
            (
                TypeKind::GpuPtr { elem: a, is_rw: ra },
                TypeKind::GpuPtr { elem: b, is_rw: rb },
            ) => self.types_exact_eq(*a, *b) && ra == rb,
            (
                TypeKind::GpuSlice { elem: a, is_rw: ra },
                TypeKind::GpuSlice { elem: b, is_rw: rb },
            ) => self.types_exact_eq(*a, *b) && ra == rb,
            (TypeKind::GpuBuffer(a), TypeKind::GpuBuffer(b)) => self.types_exact_eq(*a, *b),
            (TypeKind::Table(tm), TypeKind::View(vm)) => {
                // `data.view.usage`: structural coercion if table contains all view columns with matching types!
                vm.columns.iter().all(|vcol| {
                    tm.cols
                        .iter()
                        .any(|c| c.path == vcol.path && c.ty == vcol.ty)
                })
            }
            (TypeKind::View(va), TypeKind::View(vb)) => {
                // `data.view.structural`: zero-copy view-to-view narrowing + `mut` -> read-only downgrade.
                vb.columns.iter().all(|bcol| {
                    va.columns.iter().any(|acol| {
                        acol.path == bcol.path
                            && acol.ty == bcol.ty
                            && (!bcol.is_mut || acol.is_mut)
                    })
                })
            }
            _ => false,
        }
    }

    fn check_not_moved(&mut self, lid: LocalId, span: Span) {
        let state = self.move_states[lid.0 as usize];
        if matches!(state, MoveState::Moved | MoveState::MaybeMoved) {
            let loc = self.out.locals[lid.0 as usize];
            let lname = self.interner.resolve_sym(loc.name).to_string();
            let ty_s = self.fmt_ty(loc.ty);
            let title = if state == MoveState::MaybeMoved {
                format!("use of possibly moved value `{lname}`")
            } else {
                format!("use of moved value `{lname}`")
            };
            let mut diag = Diagnostic::error(span, title)
                .with_rule("mem.own.affine")
                .with_primary_label("value used here after move")
                .with_label(
                    loc.span,
                    format!("move occurs because `{lname}` has type `{ty_s}`, which is not `Copy`"),
                )
                .with_help(format!(
                    "re-assign `{lname}` before using it again, or pass it by borrow"
                ));
            if let Some(&mv_sp) = self.move_spans.get(lid.0 as usize) {
                if mv_sp != Span::DUMMY {
                    diag = diag.with_label(mv_sp, "value moved here");
                }
            }
            self.diags.emit(diag);
        }
    }

    fn record_move(&mut self, lid: LocalId, span: Span) {
        let loc = self.out.locals[lid.0 as usize];
        let ty = loc.ty;
        if self.tmeta(ty).is_copy {
            return;
        }
        self.check_not_moved(lid, span);
        if (lid.0 as usize) < self.sig.params.len()
            && self.sig.params[lid.0 as usize].mode != ParamMode::Own
        {
            let lname = self.interner.resolve_sym(loc.name).to_string();
            self.diags.emit(
                Diagnostic::error(
                    span,
                    format!("cannot move out of borrowed parameter `{lname}`"),
                )
                .with_rule("mem.own.affine")
                .with_primary_label("move occurs here")
                .with_label(loc.span, format!("parameter `{lname}` is borrowed here"))
                .with_help(format!("declare parameter `{lname}` as `own` to take ownership")),
            );
        } else if loc.is_borrowed() {
            let lname = self.interner.resolve_sym(loc.name).to_string();
            let help = match loc.borrow_origin {
                BorrowOrigin::IsPattern => format!(
                    "pattern bindings in `is` borrow from the scrutinee; use `match` to move `{lname}`, or pass `{lname}` by borrow"
                ),
                BorrowOrigin::WithAlias => format!(
                    "`with ... as {lname}:` creates a lexical borrow; move the original value after the `with` block or pass `{lname}` by borrow"
                ),
                BorrowOrigin::LoopItem => format!(
                    "loop iteration borrows each element; pass `{lname}` by borrow or copy its contents"
                ),
                BorrowOrigin::Param | BorrowOrigin::None => {
                    format!("pass `{lname}` by borrow or copy its contents")
                }
            };
            self.diags.emit(
                Diagnostic::error(
                    span,
                    format!("cannot move out of borrowed binding `{lname}`"),
                )
                .with_rule("mem.own.affine")
                .with_primary_label("move occurs here")
                .with_label(loc.span, format!("`{lname}` is borrowed here"))
                .with_help(help),
            );
        }
        if let Some(active) = self.borrows.iter().find(|b| b.local == lid) {
            let lname = self.interner.resolve_sym(loc.name).to_string();
            let b_span = active.span;
            match active.kind {
                BorrowKind::MoveLock { is_defer: true } => {
                    self.diags.emit(
                        Diagnostic::error(
                            span,
                            format!("cannot move `{lname}` while it is referenced by a `defer` statement"),
                        )
                        .with_rule("mem.own.affine")
                        .with_primary_label(format!("move out of `{lname}` occurs here"))
                        .with_label(b_span, format!("`{lname}` will be used here on scope exit")),
                    );
                }
                _ => {
                    self.diags.emit(
                        Diagnostic::error(
                            span,
                            format!("cannot move `{lname}` while it is lexically borrowed"),
                        )
                        .with_rule("mem.borrow.aliasing")
                        .with_primary_label(format!("move out of `{lname}` occurs here"))
                        .with_label(b_span, format!("borrow of `{lname}` occurs here")),
                    );
                }
            }
        }
        self.move_states[lid.0 as usize] = MoveState::Moved;
        if self.move_spans.len() <= lid.0 as usize {
            self.move_spans.resize(lid.0 as usize + 1, Span::DUMMY);
        }
        self.move_spans[lid.0 as usize] = span;
        if lid.0 < self.loop_local_mark {
            self.out.locals[lid.0 as usize].needs_drop_flag = true;
        }
    }

    #[inline]
    fn consume_expr(&mut self, mut eid: ExprId) {
        if !self.has_non_copy {
            return;
        }
        while let ExprKind::Paren(inner) = self.ast.expr(eid).kind {
            eid = inner;
        }
        if let Some(lid) = self.out.expr_locals[eid.0 as usize] {
            let ty = self.out.locals[lid.0 as usize].ty;
            if !self.tmeta(ty).is_copy {
                let span = self.ast.expr(eid).span;
                self.record_move(lid, span);
                if self.out.expr_moves.is_empty() {
                    self.out.expr_moves.resize(self.ast.exprs.len(), false);
                }
                self.out.expr_moves[eid.0 as usize] = true;
            }
        } else if let ExprKind::Field(_, field_sym) = self.ast.expr(eid).kind {
            let ty = self.out.expr_types[eid.0 as usize];
            if !self.tmeta(ty).is_copy {
                let span = self.ast.expr(eid).span;
                if let Some((lid, field)) = self.resolve_place(eid) {
                    let loc = self.out.locals[lid.0 as usize];
                    let lname = self.interner.resolve_sym(loc.name).to_string();
                    let fname = self.interner.resolve_sym(field_sym).to_string();
                    let ty_s = self.fmt_ty(ty);
                    if let Some(active) = self
                        .borrows
                        .iter()
                        .find(|b| b.local == lid && !b.field.is_disjoint(field))
                    {
                        let b_span = active.span;
                        self.diags.emit(
                            Diagnostic::error(
                                span,
                                format!("cannot move `{lname}` while it is lexically borrowed"),
                            )
                            .with_rule("mem.borrow.aliasing")
                            .with_primary_label(format!("move out of `{lname}` occurs here"))
                            .with_label(b_span, format!("borrow of `{lname}` occurs here")),
                        );
                    } else {
                        self.diags.emit(
                            Diagnostic::error(
                                span,
                                format!(
                                    "cannot move non-Copy field `{fname}` (type `{ty_s}`) out of `{lname}`"
                                ),
                            )
                            .with_rule("mem.own.affine")
                            .with_primary_label("partial move out of composite is not permitted")
                            .with_help(format!(
                                "destructure `{lname}` to move its fields, borrow with `with {lname}.{fname} as ...:`, or copy its contents"
                            )),
                        );
                    }
                }
                if self.out.expr_moves.is_empty() {
                    self.out.expr_moves.resize(self.ast.exprs.len(), false);
                }
                self.out.expr_moves[eid.0 as usize] = true;
            }
        } else if let ExprKind::Index(base_e, idx_e) = self.ast.expr(eid).kind {
            let ty = self.out.expr_types[eid.0 as usize];
            if !self.tmeta(ty).is_copy
                && self.ast.as_slice_range(idx_e).is_none()
                && !matches!(self.tmeta(ty).kind, TypeKind::Slice { .. })
            {
                let span = self.ast.expr(eid).span;
                let ty_s = self.fmt_ty(ty);
                let base_ty = self.out.expr_types[base_e.0 as usize];
                let help = if matches!(self.tmeta(base_ty).kind, TypeKind::Vec(_)) {
                    "borrow the element with `with <expr> as <name>:`, or remove it with `.pop()` / `.remove()`"
                } else {
                    "borrow the element with `with <expr> as <name>:`, or copy its contents"
                };
                self.diags.emit(
                    Diagnostic::error(
                        span,
                        format!(
                            "cannot move non-Copy element of type `{ty_s}` out of indexed container"
                        ),
                    )
                    .with_rule("mem.own.affine")
                    .with_primary_label("indexed move is not permitted")
                    .with_help(help),
                );
            }
        }
    }

    fn consume_block_tail(&mut self, stmts: IdRange) {
        if !self.has_non_copy || stmts.len == 0 {
            return;
        }
        let last_sid = self.ast.stmt_ids[(stmts.start + stmts.len - 1) as usize];
        if let StmtKind::Expr(tail_e) = self.ast.stmt(last_sid).kind {
            let ty = self.out.expr_types[tail_e.0 as usize];
            if ty != TypeId::VOID && ty != TypeId::NEVER && ty != TypeId::ERROR {
                self.consume_expr(tail_e);
            }
        }
    }

    #[inline]
    fn push_borrow(&mut self, local: LocalId, field: FieldPath, is_mut: bool, span: Span) {
        self.borrows.push(ActiveBorrow {
            local,
            field,
            kind: if is_mut { BorrowKind::Mut } else { BorrowKind::Shared },
            scope_depth: self.scope_depth,
            span,
        });
    }

    #[inline]
    fn push_loop_move_check(&mut self, outer_limit: u32) {
        if self.has_non_copy {
            let start = self.loop_move_buf.len();
            let n = (outer_limit as usize).min(self.move_states.len());
            self.loop_move_buf.extend_from_slice(&self.move_states[..n]);
            self.loop_move_marks.push((start, n as u32));
        }
    }

    fn check_loop_backedge_moves(&mut self, start: usize, len: u32, span: Span, is_continue: bool) {
        let n = (len as usize).min(self.move_states.len());
        for i in 0..n {
            if self.loop_move_buf[start + i] == MoveState::Live
                && matches!(self.move_states[i], MoveState::Moved | MoveState::MaybeMoved)
            {
                let loc = self.out.locals[i];
                if !self.tmeta(loc.ty).is_copy {
                    let lname = self.interner.resolve_sym(loc.name).to_string();
                    if is_continue {
                        self.diags.emit(
                            Diagnostic::error(
                                span,
                                format!("`continue` jumps to next iteration after moving `{lname}`"),
                            )
                            .with_rule("mem.own.affine")
                            .with_primary_label("value would be moved on next iteration"),
                        );
                    } else {
                        let mv_sp = self
                            .move_spans
                            .get(i)
                            .copied()
                            .filter(|&s| s != Span::DUMMY)
                            .unwrap_or(span);
                        self.diags.emit(
                            Diagnostic::error(
                                mv_sp,
                                format!("cannot move `{lname}` inside a loop without reassigning it"),
                            )
                            .with_rule("mem.own.affine")
                            .with_primary_label("value moved inside loop would be used-after-move on next iteration")
                            .with_label(loc.span, format!("`{lname}` declared outside the loop here")),
                        );
                    }
                }
            }
        }
    }

    fn pop_loop_move_check(&mut self, span: Span) {
        if let Some((start, len)) = self.loop_move_marks.pop() {
            self.check_loop_backedge_moves(start, len, span, false);
            self.loop_move_buf.truncate(start);
        }
    }

    fn check_continue_moves(&mut self, span: Span) {
        if let Some(&(start, len)) = self.loop_move_marks.last() {
            self.check_loop_backedge_moves(start, len, span, true);
        }
    }

    fn lock_defer_expr_locals(&mut self, eid: ExprId, defer_span: Span) {
        if !self.has_non_copy {
            return;
        }
        if let ExprKind::Ident(_) = self.ast.expr(eid).kind {
            if let Some(lid) = self.out.expr_locals[eid.0 as usize] {
                if !self.tmeta(self.out.locals[lid.0 as usize].ty).is_copy
                    && !self.borrows.iter().any(|b| {
                        b.local == lid
                            && b.scope_depth == self.scope_depth
                            && matches!(b.kind, BorrowKind::MoveLock { is_defer: true })
                    })
                {
                    self.borrows.push(ActiveBorrow {
                        local: lid,
                        field: FieldPath::EMPTY,
                        kind: BorrowKind::MoveLock { is_defer: true },
                        scope_depth: self.scope_depth,
                        span: defer_span,
                    });
                }
            }
            return;
        }
        for_each_expr_child(self.ast, eid, |child| {
            if let AstChild::Expr(e) = child {
                self.lock_defer_expr_locals(e, defer_span);
            }
        });
    }

    fn check_borrow_conflict(
        &mut self,
        lid: LocalId,
        field: FieldPath,
        is_mut: bool,
        span: Span,
    ) {
        if is_mut {
            self.invalidate_bounds_for(lid);
        }
        if self.borrows.is_empty() {
            return;
        }
        for b in self.borrows.iter() {
            if b.local != lid || matches!(b.kind, BorrowKind::MoveLock { .. }) {
                continue;
            }
            // Disjoint struct fields may be borrowed simultaneously (`mem.borrow.aliasing`).
            let disjoint = b.field.is_disjoint(field);
            let prev_is_mut = b.kind == BorrowKind::Mut;
            if !disjoint && (prev_is_mut || is_mut) {
                let loc = self.out.locals[lid.0 as usize];
                let lname = self.interner.resolve_sym(loc.name).to_string();
                let prev_span = b.span;
                let (title, primary_lbl) = if is_mut {
                    (
                        format!("cannot borrow `{lname}` as mutable because it is already borrowed"),
                        "mutable borrow occurs here",
                    )
                } else {
                    (
                        format!("cannot borrow `{lname}` as immutable because it is also borrowed as mutable"),
                        "immutable borrow occurs here",
                    )
                };
                let prev_lbl = if prev_is_mut {
                    "previous mutable borrow occurs here"
                } else {
                    "previous borrow occurs here"
                };
                self.diags.emit(
                    Diagnostic::error(span, title)
                        .with_rule("mem.borrow.aliasing")
                        .with_primary_label(primary_lbl)
                        .with_label(prev_span, prev_lbl),
                );
                return;
            }
        }
    }

    fn resolve_place(&self, eid: ExprId) -> Option<(LocalId, FieldPath)> {
        match self.ast.expr(eid).kind {
            ExprKind::Ident(sym) => self.lookup_local(sym).map(|l| (l, FieldPath::EMPTY)),
            ExprKind::Paren(inner) => self.resolve_place(inner),
            ExprKind::Field(base, field) => {
                let (l, path) = self.resolve_place(base)?;
                Some((l, path.push(field)))
            }
            ExprKind::Index(base, _) => self.resolve_place(base),
            _ => None,
        }
    }

    fn place_is_mutable(&self, eid: ExprId) -> bool {
        match self.ast.expr(eid).kind {
            ExprKind::Ident(sym) => self
                .lookup_local(sym)
                .is_some_and(|l| self.out.locals[l.0 as usize].is_mut),
            ExprKind::Paren(inner) => self.place_is_mutable(inner),
            ExprKind::Field(base, _) => self.place_is_mutable(base),
            ExprKind::Index(base, _) => {
                let bty = self.out.expr_types[base.0 as usize];
                match self.tmeta(bty).kind {
                    TypeKind::Slice { is_mut, .. } => is_mut,
                    TypeKind::GpuPtr { is_rw, .. } | TypeKind::GpuSlice { is_rw, .. } => is_rw,
                    _ => self.place_is_mutable(base),
                }
            }
            _ => false,
        }
    }

    #[inline]
    fn tmeta(&self, tid: TypeId) -> &TypeMeta {
        self.out.type_meta(self.index, tid)
    }

    fn fmt_ty(&self, tid: TypeId) -> String {
        self.index.format_type(Some(self.out), tid)
    }

    /// Validates argument count for a built-in container/primitive method.
    /// Emits a clear arity error with the dynamically formatted signature from `ResolvedCall`.
    fn check_builtin_arity_impl(
        &mut self,
        span: Span,
        recv_ty: TypeId,
        method: &str,
        expected: usize,
        found: usize,
        at_least: bool,
        call: ResolvedCall,
    ) -> bool {
        if if at_least { found >= expected } else { found == expected } {
            return true;
        }
        let rty = self.fmt_ty(recv_ty);
        let noun = if expected == 1 { "argument" } else { "arguments" };
        let qual = if at_least { "at least " } else { "" };
        let mut diag = Diagnostic::error(
            span,
            format!("`{rty}.{method}` takes {qual}{expected} {noun}, found {found}"),
        )
        .with_rule("items.fn")
        .with_primary_label(format!("expected {qual}{expected} {noun}, found {found}"));
        if let Some(sig) = self.index.format_resolved_call_sig(self.out, call) {
            diag = diag.with_help(format!("expected `{sig}`"));
        }
        self.diags.emit(diag);
        false
    }

    fn check_builtin_arity(
        &mut self,
        span: Span,
        recv_ty: TypeId,
        method: &str,
        expected: usize,
        found: usize,
        call: ResolvedCall,
    ) -> bool {
        self.check_builtin_arity_impl(span, recv_ty, method, expected, found, false, call)
    }

    fn check_builtin_min_arity(
        &mut self,
        span: Span,
        recv_ty: TypeId,
        method: &str,
        min_expected: usize,
        found: usize,
        call: ResolvedCall,
    ) -> bool {
        self.check_builtin_arity_impl(span, recv_ty, method, min_expected, found, true, call)
    }

    fn is_cloneable_type(&self, tid: TypeId) -> bool {
        let mut stack = [TypeId::ERROR; 32];
        let mut depth = 0usize;
        self.is_cloneable_type_inner(tid, &mut stack, &mut depth)
    }

    fn is_cloneable_type_inner(
        &self,
        tid: TypeId,
        seen: &mut [TypeId; 32],
        depth: &mut usize,
    ) -> bool {
        if tid == TypeId::ERROR || self.tmeta(tid).is_copy {
            return true;
        }
        if seen[..*depth].contains(&tid) {
            return false;
        }
        let pushed = *depth < seen.len();
        if pushed {
            seen[*depth] = tid;
            *depth += 1;
        }
        let ok = match &self.tmeta(tid).kind {
            TypeKind::String => true,
            TypeKind::Vec(elem) => self.is_cloneable_type_inner(*elem, seen, depth),
            TypeKind::Map(k, v) => {
                self.is_cloneable_type_inner(*k, seen, depth)
                    && self.is_cloneable_type_inner(*v, seen, depth)
            }
            TypeKind::Table(tm) => self.is_cloneable_type_inner(tm.row_ty, seen, depth),
            TypeKind::Distinct { underlying, .. } if *underlying != TypeId::ERROR => {
                self.is_cloneable_type_inner(*underlying, seen, depth)
            }
            TypeKind::Struct(sm) => {
                sm.drop_fn.is_none()
                    && sm
                        .fields
                        .iter()
                        .all(|f| self.is_cloneable_type_inner(f.ty, seen, depth))
            }
            TypeKind::Enum(em) => em.variants.iter().all(|v| {
                v.payload
                    .iter()
                    .all(|&pt| self.is_cloneable_type_inner(pt, seen, depth))
            }),
            TypeKind::Tuple(elems) => elems
                .iter()
                .all(|&e| self.is_cloneable_type_inner(e, seen, depth)),
            TypeKind::Array { elem, .. } => self.is_cloneable_type_inner(*elem, seen, depth),
            TypeKind::Option(inner) => self.is_cloneable_type_inner(*inner, seen, depth),
            TypeKind::Result(ok, err) => {
                self.is_cloneable_type_inner(*ok, seen, depth)
                    && self.is_cloneable_type_inner(*err, seen, depth)
            }
            _ => false,
        };
        if pushed {
            *depth -= 1;
        }
        ok
    }

    fn finish_clone_call(&mut self, eid: ExprId, arg: ExprId, arg_ty: TypeId, span: Span) -> TypeId {
        if !self.is_cloneable_type(arg_ty) {
            let ty_s = self.fmt_ty(arg_ty);
            self.diags.error(
                span,
                "builtins.clone",
                format!("type `{ty_s}` cannot be cloned"),
            );
            return TypeId::ERROR;
        }
        if let Some((lid, field)) = self.resolve_place(arg) {
            self.check_borrow_conflict(lid, field, false, span);
        }
        self.out.call_targets[eid.0 as usize] = ResolvedCall::Clone { arg, arg_ty };
        arg_ty
    }

    fn is_pod_bytes_type(&self, tid: TypeId) -> bool {
        if tid == TypeId::BOOL || tid.is_numeric() {
            return true;
        }
        match &self.tmeta(tid).kind {
            TypeKind::Enum(em) => !em.has_payload,
            TypeKind::Flags(_) | TypeKind::GpuPtr { .. } | TypeKind::GpuSlice { .. } => true,
            TypeKind::Distinct { underlying, .. } if *underlying != TypeId::ERROR => {
                self.is_pod_bytes_type(*underlying)
            }
            TypeKind::Array { elem, .. } => self.is_pod_bytes_type(*elem),
            TypeKind::Struct(sm) => {
                sm.drop_fn.is_none() && sm.fields.iter().all(|f| self.is_pod_bytes_type(f.ty))
            }
            _ => false,
        }
    }

    fn intern_local_type(
        &mut self,
        kind: TypeKind,
        size: u32,
        align: u32,
        is_copy: bool,
    ) -> TypeId {
        let base = self.index.types.len();
        let tid = TypeId((base + self.out.extra_types.len()) as u32);
        self.out.extra_types.push(TypeMeta {
            name: SymId::INVALID,
            size,
            align,
            is_copy,
            kind,
        });
        tid
    }

    fn intern_local_option(&mut self, inner: TypeId) -> TypeId {
        if let Some(&t) = self.index.composite_cache.get(&CompositeKey::Option(inner)) {
            return t;
        }
        let m = self.tmeta(inner);
        let align = m.align.max(1);
        let size = align_up(align_up(1, align) + m.size, align);
        let is_copy = m.is_copy;
        self.intern_local_type(TypeKind::Option(inner), size, align, is_copy)
    }

    fn intern_local_slice(&mut self, elem: TypeId, is_mut: bool) -> TypeId {
        if let Some(&t) = self
            .index
            .composite_cache
            .get(&CompositeKey::Slice(elem, is_mut))
        {
            return t;
        }
        self.intern_local_type(TypeKind::Slice { elem, is_mut }, 16, 8, !is_mut)
    }

    fn intern_local_gpu_ptr(&mut self, elem: TypeId, is_rw: bool) -> TypeId {
        if let Some(&t) = self
            .index
            .composite_cache
            .get(&CompositeKey::GpuPtr(elem, is_rw))
        {
            return t;
        }
        self.intern_local_type(TypeKind::GpuPtr { elem, is_rw }, 8, 8, true)
    }

    fn intern_local_gpu_slice(&mut self, elem: TypeId, is_rw: bool) -> TypeId {
        if let Some(&t) = self
            .index
            .composite_cache
            .get(&CompositeKey::GpuSlice(elem, is_rw))
        {
            return t;
        }
        self.intern_local_type(TypeKind::GpuSlice { elem, is_rw }, 16, 8, true)
    }

    fn intern_local_gpu_buffer(&mut self, elem: TypeId) -> TypeId {
        if let Some(&t) = self
            .index
            .composite_cache
            .get(&CompositeKey::GpuBuffer(elem))
        {
            return t;
        }
        self.intern_local_type(TypeKind::GpuBuffer(elem), 32, 8, true)
    }

    fn intern_local_fn_ptr(&mut self, meta: FnPtrMeta) -> TypeId {
        if let Some(&t) = self
            .index
            .composite_cache
            .get(&CompositeKey::FnPtr(meta.clone()))
        {
            return t;
        }
        let base = self.index.types.len();
        for (i, m) in self.out.extra_types.iter().enumerate() {
            if let TypeKind::FnPtr(existing) = &m.kind {
                if *existing == meta {
                    return TypeId((base + i) as u32);
                }
            }
        }
        self.intern_local_type(TypeKind::FnPtr(meta), 8, 8, true)
    }

    fn fn_ptr_type_for_fn(&mut self, fid: FnId, span: Span) -> TypeId {
        let sig = &self.index.fns[fid.0 as usize];
        if !sig.set_fields.is_empty() {
            self.diags.error(
                span,
                "types.fnptr.restrictions",
                "cannot take a function pointer to a function with `set` parameters",
            );
            return TypeId::ERROR;
        }
        if sig.is_inline_always && !self.allow_inline_fn_ref {
            self.diags.error(
                span,
                "types.fnptr.restrictions",
                "cannot take a function pointer to an `@inline` function",
            );
            return TypeId::ERROR;
        }
        if !sig.origin_params.is_empty() {
            self.diags.error(
                span,
                "types.fnptr.restrictions",
                "cannot take a function pointer to a function with `from` return origin tracking",
            );
            return TypeId::ERROR;
        }
        if sig.gpu_stage.is_some() || self.sig.gpu_stage.is_some() {
            self.diags.error(
                span,
                "types.fnptr.restrictions",
                "function pointers are forbidden with `@gpu` functions",
            );
            return TypeId::ERROR;
        }
        let params: Vec<(ParamMode, TypeId)> =
            sig.params.iter().map(|p| (p.mode, p.ty)).collect();
        let ret = sig.ret_ty;
        let is_extern = sig.is_c_abi;
        self.intern_local_fn_ptr(FnPtrMeta {
            params,
            ret,
            is_extern,
        })
    }

    fn intern_local_vec(&mut self, elem: TypeId) -> TypeId {
        if let Some(&t) = self.index.composite_cache.get(&CompositeKey::Vec(elem)) {
            return t;
        }
        self.intern_local_type(TypeKind::Vec(elem), 24, 8, false)
    }

    fn intern_local_handle(&mut self, row_ty: TypeId) -> TypeId {
        if let Some(&t) = self
            .index
            .composite_cache
            .get(&CompositeKey::Handle(row_ty))
        {
            return t;
        }
        self.intern_local_type(TypeKind::Handle(row_ty), 8, 4, true)
    }

    fn intern_local_row_id(&mut self, row_ty: TypeId) -> TypeId {
        if let Some(&t) = self
            .index
            .composite_cache
            .get(&CompositeKey::RowId(row_ty))
        {
            return t;
        }
        self.intern_local_type(TypeKind::RowId(row_ty), 8, 8, true)
    }

    fn intern_local_col_mask(&mut self, owner_ty: TypeId, is_view: bool) -> TypeId {
        self.intern_local_type(TypeKind::ColMask { owner_ty, is_view }, 0, 1, true)
    }

    fn is_ord_prim(ty: TypeId) -> bool {
        matches!(
            ty,
            TypeId::I8
                | TypeId::I16
                | TypeId::I32
                | TypeId::I64
                | TypeId::U8
                | TypeId::U16
                | TypeId::U32
                | TypeId::U64
                | TypeId::F32
                | TypeId::F64
        )
    }

    fn check_elem_pred_arg(
        &mut self,
        arg: CallArg,
        elem_ty: TypeId,
        diag_code: &'static str,
        owner_name: &str,
        method_name: &str,
    ) {
        let expected_pred = self.intern_local_fn_ptr(FnPtrMeta {
            params: vec![(ParamMode::Borrow, elem_ty)],
            ret: TypeId::BOOL,
            is_extern: false,
        });
        let prev_allow = self.allow_inline_fn_ref;
        self.allow_inline_fn_ref = true;
        let pt = self.check_expr(arg.expr, Some(expected_pred));
        self.allow_inline_fn_ref = prev_allow;
        if pt != TypeId::ERROR && !self.types_exact_eq(pt, expected_pred) {
            let exp_s = self.fmt_ty(expected_pred);
            let got_s = self.fmt_ty(pt);
            self.diags.error(
                arg.span,
                diag_code,
                format!("`{owner_name}.{method_name}` expects `{exp_s}`, found `{got_s}`"),
            );
        }
    }

    /// Collects a bitmask of integer locals (< 64) compared against 0 in `cond`.
    /// When `want_eq == true`, walks `||` chains for `x == 0` / `0 == x`.
    /// When `want_eq == false`, walks `&&` chains for `x != 0` / `0 != x`.
    fn collect_cmp_zero_mask(&self, eid: ExprId, want_eq: bool) -> u64 {
        match self.ast.expr(eid).kind {
            ExprKind::Binary(BinOp::Or, l, r) if want_eq => {
                self.collect_cmp_zero_mask(l, true) | self.collect_cmp_zero_mask(r, true)
            }
            ExprKind::Binary(BinOp::And, l, r) if !want_eq => {
                self.collect_cmp_zero_mask(l, false) | self.collect_cmp_zero_mask(r, false)
            }
            ExprKind::Binary(op, l, r)
                if (want_eq && op == BinOp::Eq) || (!want_eq && op == BinOp::Ne) =>
            {
                let check_side = |var_e: ExprId, lit_e: ExprId| -> u64 {
                    if matches!(self.ast.expr(lit_e).kind, ExprKind::Int(0))
                        && let Some(lid) = self.out.expr_locals[var_e.0 as usize]
                        && lid.0 < 64
                        && self.out.locals[lid.0 as usize].ty.is_int()
                    {
                        1u64 << lid.0
                    } else {
                        0
                    }
                };
                check_side(l, r) | check_side(r, l)
            }
            _ => 0,
        }
    }

    fn block_diverges(&self, stmts: IdRange) -> bool {
        let sids = &self.ast.stmt_ids[stmts.as_usize()];
        let Some(&last) = sids.last() else {
            return false;
        };
        matches!(
            self.ast.stmt(last).kind,
            StmtKind::Return(_) | StmtKind::Break | StmtKind::Continue
        )
    }

    #[inline]
    fn is_local_nonzero(&self, eid: ExprId) -> bool {
        if let Some(lid) = self.out.expr_locals[eid.0 as usize] {
            lid.0 < 64 && (self.nonzero_mask & (1u64 << lid.0)) != 0
        } else {
            false
        }
    }

    #[inline]
    fn is_seq_type(&self, ty: TypeId) -> bool {
        ty == TypeId::STR
            || matches!(
                self.tmeta(ty).kind,
                TypeKind::Slice { .. } | TypeKind::Vec(_) | TypeKind::Array { .. }
            )
    }

    #[inline]
    fn invalidate_bounds_for(&mut self, lid: LocalId) {
        if !self.in_bounds_of.is_empty() {
            self.in_bounds_of.retain(|&(k, s)| k != lid.0 && s != lid.0);
        }
        if !self.le_len_of.is_empty() {
            self.le_len_of.retain(|&(k, s)| k != lid.0 && s != lid.0);
        }
    }

    #[inline]
    fn add_in_bounds(&mut self, idx: u32, seq: u32) {
        if !self.in_bounds_of.contains(&(idx, seq)) {
            self.in_bounds_of.push((idx, seq));
        }
    }

    #[inline]
    fn add_le_len(&mut self, bound: u32, seq: u32) {
        if !self.le_len_of.contains(&(bound, seq)) {
            self.le_len_of.push((bound, seq));
        }
    }

    #[inline]
    fn is_in_bounds_of(&self, idx: LocalId, seq: LocalId) -> bool {
        self.in_bounds_of.contains(&(idx.0, seq.0))
    }

    #[inline]
    fn is_le_len_of(&self, bound: LocalId, seq: LocalId) -> bool {
        self.le_len_of.contains(&(bound.0, seq.0)) || self.in_bounds_of.contains(&(bound.0, seq.0))
    }

    /// Recognizes `s.len()` where `s` is a local sequence (`Slice` / `Vec` / `Array` / `str`).
    fn expr_seq_len_local(&self, eid: ExprId) -> Option<LocalId> {
        let mut cur = eid;
        while let ExprKind::Paren(inner) = self.ast.expr(cur).kind {
            cur = inner;
        }
        if let ExprKind::Call { callee, args, .. } = self.ast.expr(cur).kind
            && args.len == 0
            && let ExprKind::Field(base, fname) = self.ast.expr(callee).kind
            && self.interner.resolve_sym(fname) == "len"
            && let Some(seq_lid) = self.out.expr_locals[base.0 as usize]
            && self.is_seq_type(self.out.locals[seq_lid.0 as usize].ty)
        {
            Some(seq_lid)
        } else {
            None
        }
    }

    /// Recognizes `select(cond, a, b)` and returns `(a, b)`.
    fn expr_select_arms(&self, eid: ExprId) -> Option<(ExprId, ExprId)> {
        if let ExprKind::Call { callee, args, .. } = self.ast.expr(eid).kind
            && args.len == 3
            && let ExprKind::Ident(sym) = self.ast.expr(callee).kind
            && self.interner.resolve_sym(sym) == "select"
        {
            let a = self.ast.call_args[args.start as usize + 1].expr;
            let b = self.ast.call_args[args.start as usize + 2].expr;
            return Some((a, b));
        }
        None
    }

    /// Recognizes midpoint `lo +% ((hi -% lo) >> 1)` or `lo + ((hi - lo) >> 1)`.
    /// Returns `(lo1, hi, lo2)` with surrounding parentheses stripped.
    fn ast_midpoint_exprs(&self, eid: ExprId) -> Option<(ExprId, ExprId, ExprId)> {
        let peel = |mut e: ExprId| {
            while let ExprKind::Paren(inner) = self.ast.expr(e).kind {
                e = inner;
            }
            e
        };
        let e = peel(eid);
        let ExprKind::Binary(BinOp::Add | BinOp::WrappingAdd, l, r) = self.ast.expr(e).kind else {
            return None;
        };
        let ExprKind::Binary(BinOp::Shr, diff, sh) = self.ast.expr(peel(r)).kind else {
            return None;
        };
        if !matches!(self.ast.expr(peel(sh)).kind, ExprKind::Int(1)) {
            return None;
        }
        let ExprKind::Binary(BinOp::Sub | BinOp::WrappingSub, hi_e, lo2_e) = self.ast.expr(peel(diff)).kind else {
            return None;
        };
        Some((peel(l), peel(hi_e), peel(lo2_e)))
    }

    /// Recognizes midpoint `lo +% ((hi -% lo) >> 1)` or `lo + ((hi - lo) >> 1)`.
    /// Returns `(lo_lid, hi_lid)` when both are unsigned integer locals.
    fn expr_midpoint_locals(&self, eid: ExprId) -> Option<(LocalId, LocalId)> {
        let (lo1_e, hi_e, lo2_e) = self.ast_midpoint_exprs(eid)?;
        let lo_lid = self.out.expr_locals[lo1_e.0 as usize]?;
        let hi_lid = self.out.expr_locals[hi_e.0 as usize]?;
        let lo2_lid = self.out.expr_locals[lo2_e.0 as usize]?;
        if lo_lid == lo2_lid
            && self.out.locals[lo_lid.0 as usize].ty.is_unsigned_int()
            && self.out.locals[hi_lid.0 as usize].ty.is_unsigned_int()
        {
            Some((lo_lid, hi_lid))
        } else {
            None
        }
    }

    /// Applies `(in_bounds_of, le_len_of)` facts implied by assigning `init` to unsigned local `lid`.
    /// Uses fixed stack buffers (zero heap allocation).
    fn apply_bounds_from_expr(&mut self, lid: LocalId, init: ExprId, invalidate_first: bool) {
        if !self.out.locals[lid.0 as usize].ty.is_unsigned_int() {
            if invalidate_first {
                self.invalidate_bounds_for(lid);
            }
            return;
        }
        let mut ib = [0u32; 8];
        let mut ib_n = 0usize;
        let mut le = [0u32; 8];
        let mut le_n = 0usize;
        let push_uniq = |buf: &mut [u32; 8], len: &mut usize, v: u32| {
            if *len < buf.len() && !buf[..*len].contains(&v) {
                buf[*len] = v;
                *len += 1;
            }
        };
        if let Some(seq_lid) = self.expr_seq_len_local(init) {
            push_uniq(&mut le, &mut le_n, seq_lid.0);
        } else if let Some((lo_lid, hi_lid)) = self.expr_midpoint_locals(init) {
            for &(k, s) in self.in_bounds_of.iter() {
                if k == lo_lid.0 && self.is_le_len_of(hi_lid, LocalId(s)) {
                    push_uniq(&mut ib, &mut ib_n, s);
                    push_uniq(&mut le, &mut le_n, s);
                }
            }
        } else if let Some((a, b)) = self.expr_select_arms(init) {
            if let (Some(la), Some(lb)) = (
                self.out.expr_locals[a.0 as usize],
                self.out.expr_locals[b.0 as usize],
            ) {
                for &(k, s) in self.in_bounds_of.iter() {
                    if k == la.0 && self.is_in_bounds_of(lb, LocalId(s)) {
                        push_uniq(&mut ib, &mut ib_n, s);
                    }
                }
                for &(k, s) in self.le_len_of.iter().chain(self.in_bounds_of.iter()) {
                    if k == la.0 && self.is_le_len_of(lb, LocalId(s)) {
                        push_uniq(&mut le, &mut le_n, s);
                    }
                }
            }
        } else if let Some(src_lid) = self.out.expr_locals[init.0 as usize] {
            for &(k, s) in self.in_bounds_of.iter() {
                if k == src_lid.0 {
                    push_uniq(&mut ib, &mut ib_n, s);
                }
            }
            for &(k, s) in self.le_len_of.iter() {
                if k == src_lid.0 {
                    push_uniq(&mut le, &mut le_n, s);
                }
            }
        }
        if invalidate_first {
            self.invalidate_bounds_for(lid);
        }
        for &s in &ib[..ib_n] {
            self.add_in_bounds(lid.0, s);
        }
        for &s in &le[..le_n] {
            self.add_le_len(lid.0, s);
        }
    }

    fn record_bounds_init(&mut self, lid: LocalId, init: ExprId) {
        self.apply_bounds_from_expr(lid, init, false);
    }

    /// Collects `(idx_local, seq_local)` pairs proven `idx < seq.len` by `cond`.
    /// When `negated == false`, walks `&&` for `i < s.len` / `s.len > i` / `lo < hi` (with `hi <= s.len`).
    /// When `negated == true`, walks `||` for `i >= s.len` / `s.len <= i` / `lo >= hi` (with `hi <= s.len`).
    fn collect_lt_bounds(&self, eid: ExprId, negated: bool, out: &mut Vec<(u32, u32)>) {
        match self.ast.expr(eid).kind {
            ExprKind::Paren(inner) => self.collect_lt_bounds(inner, negated, out),
            ExprKind::Binary(BinOp::And, l, r) if !negated => {
                self.collect_lt_bounds(l, false, out);
                self.collect_lt_bounds(r, false, out);
            }
            ExprKind::Binary(BinOp::Or, l, r) if negated => {
                self.collect_lt_bounds(l, true, out);
                self.collect_lt_bounds(r, true, out);
            }
            ExprKind::Binary(op, l, r) => {
                let (idx_e, bound_e) = if (!negated && op == BinOp::Lt) || (negated && op == BinOp::Ge) {
                    (l, r)
                } else if (!negated && op == BinOp::Gt) || (negated && op == BinOp::Le) {
                    (r, l)
                } else {
                    return;
                };
                let Some(idx_lid) = self.out.expr_locals[idx_e.0 as usize] else {
                    return;
                };
                if !self.out.locals[idx_lid.0 as usize].ty.is_unsigned_int() {
                    return;
                }
                if let Some(seq_lid) = self.expr_seq_len_local(bound_e) {
                    if !out.contains(&(idx_lid.0, seq_lid.0)) {
                        out.push((idx_lid.0, seq_lid.0));
                    }
                } else if let Some(hi_lid) = self.out.expr_locals[bound_e.0 as usize] {
                    for &(k, s) in self.le_len_of.iter().chain(self.in_bounds_of.iter()) {
                        if k == hi_lid.0 && !out.contains(&(idx_lid.0, s)) {
                            out.push((idx_lid.0, s));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    #[inline]
    fn save_bounds(&mut self) -> (usize, usize, usize) {
        let mark = self.saved_bounds_stack.len();
        let in_len = self.in_bounds_of.len();
        let le_len = self.le_len_of.len();
        if in_len > 0 {
            self.saved_bounds_stack.extend_from_slice(self.in_bounds_of);
        }
        if le_len > 0 {
            self.saved_bounds_stack.extend_from_slice(self.le_len_of);
        }
        (mark, in_len, le_len)
    }

    #[inline]
    fn restore_bounds(&mut self, saved: (usize, usize, usize)) {
        let (mark, in_len, le_len) = saved;
        self.in_bounds_of.clear();
        if in_len > 0 {
            self.in_bounds_of
                .extend_from_slice(&self.saved_bounds_stack[mark..mark + in_len]);
        }
        self.le_len_of.clear();
        if le_len > 0 {
            self.le_len_of
                .extend_from_slice(&self.saved_bounds_stack[mark + in_len..mark + in_len + le_len]);
        }
    }

    #[inline]
    fn pop_bounds(&mut self, saved: (usize, usize, usize)) {
        self.restore_bounds(saved);
        self.saved_bounds_stack.truncate(saved.0);
    }

    fn collect_lt_bounds_into_tmp(&mut self, eid: ExprId, negated: bool) -> usize {
        let mark = self.tmp_bounds.len();
        let mut tmp = std::mem::take(self.tmp_bounds);
        self.collect_lt_bounds(eid, negated, &mut tmp);
        *self.tmp_bounds = tmp;
        mark
    }

    /// O(|body|) pre-check verifying that `loop lo < hi:` preserves `hi <= seq.len`
    /// across iterations (neither shrinking `seq` nor increasing `hi`).
    fn loop_preserves_le_len(&self, body: IdRange, lo_sym: SymId, hi_sym: SymId, seq_sym: SymId) -> bool {
        let mut mid_syms = [SymId(0); 8];
        let mut mid_len = 0usize;
        let stmts = &self.ast.stmt_ids[body.as_usize()];
        for &sid in stmts {
            match &self.ast.stmt(sid).kind {
                StmtKind::VarDecl { is_mut: false, name, init, .. } => {
                    if self.ast_is_midpoint(*init, lo_sym, hi_sym) && mid_len < mid_syms.len() {
                        mid_syms[mid_len] = *name;
                        mid_len += 1;
                    }
                }
                StmtKind::Assign { op, target, value, .. } => {
                    if let ExprKind::Ident(tsym) = self.ast.expr(*target).kind {
                        if tsym == seq_sym {
                            return false;
                        }
                        if tsym == hi_sym {
                            if *op != AssignOp::Assign {
                                return false;
                            }
                            let arm_ok = |e: ExprId| {
                                matches!(self.ast.expr(e).kind, ExprKind::Ident(s) if s == hi_sym || mid_syms[..mid_len].contains(&s))
                            };
                            let ok = arm_ok(*value)
                                || self
                                    .expr_select_arms(*value)
                                    .is_some_and(|(a, b)| arm_ok(a) && arm_ok(b));
                            if !ok {
                                return false;
                            }
                        } else if *op == AssignOp::Assign
                            && self.ast_is_midpoint(*value, lo_sym, hi_sym)
                            && mid_len < mid_syms.len()
                        {
                            mid_syms[mid_len] = tsym;
                            mid_len += 1;
                        }
                    }
                }
                StmtKind::Expr(e) => {
                    if self.ast_expr_mutates_sym(*e, seq_sym) {
                        return false;
                    }
                    if let ExprKind::If { then_stmts, else_stmts, .. } = self.ast.expr(*e).kind {
                        if self.ast_stmts_modify_sym(then_stmts, hi_sym, seq_sym)
                            || self.ast_stmts_modify_sym(else_stmts, hi_sym, seq_sym)
                        {
                            return false;
                        }
                    }
                }
                StmtKind::LoopCond { body: sub, .. }
                | StmtKind::LoopFor { body: sub, .. }
                | StmtKind::LoopInfinite { body: sub } => {
                    if self.ast_stmts_modify_sym(*sub, hi_sym, seq_sym) {
                        return false;
                    }
                }
                _ => {}
            }
        }
        true
    }

    fn ast_is_midpoint(&self, eid: ExprId, lo_sym: SymId, hi_sym: SymId) -> bool {
        let Some((lo1, hi, lo2)) = self.ast_midpoint_exprs(eid) else {
            return false;
        };
        matches!(self.ast.expr(lo1).kind, ExprKind::Ident(s) if s == lo_sym)
            && matches!(self.ast.expr(hi).kind, ExprKind::Ident(s) if s == hi_sym)
            && matches!(self.ast.expr(lo2).kind, ExprKind::Ident(s) if s == lo_sym)
    }

    fn ast_expr_mutates_sym(&self, eid: ExprId, sym: SymId) -> bool {
        if let ExprKind::Call { callee, .. } = self.ast.expr(eid).kind {
            if let ExprKind::Field(base, m) = self.ast.expr(callee).kind {
                if matches!(self.ast.expr(base).kind, ExprKind::Ident(s) if s == sym) {
                    let mn = self.interner.resolve_sym(m);
                    return matches!(mn, "push" | "pop" | "insert" | "remove" | "swap_remove" | "retain" | "remove_first" | "clear" | "reserve" | "resize" | "sort_by" | "sort" | "sort_by_key");
                }
            }
        }
        false
    }

    fn ast_expr_may_modify_syms(&self, eid: ExprId, hi_sym: SymId, seq_sym: SymId) -> bool {
        if let ExprKind::Ident(s) = self.ast.expr(eid).kind {
            return s == hi_sym || s == seq_sym;
        }
        any_expr_child(self.ast, eid, |child| match child {
            AstChild::Expr(e) => self.ast_expr_may_modify_syms(e, hi_sym, seq_sym),
            AstChild::Stmts(s) => self.ast_stmts_modify_sym(s, hi_sym, seq_sym),
        })
    }

    fn ast_stmts_modify_sym(&self, stmts: IdRange, hi_sym: SymId, seq_sym: SymId) -> bool {
        for &sid in &self.ast.stmt_ids[stmts.as_usize()] {
            match &self.ast.stmt(sid).kind {
                StmtKind::Assign { target, value, .. } => {
                    if matches!(self.ast.expr(*target).kind, ExprKind::Ident(s) if s == hi_sym || s == seq_sym)
                        || self.ast_expr_may_modify_syms(*value, hi_sym, seq_sym)
                    {
                        return true;
                    }
                }
                StmtKind::MultiAssign { targets, values } => {
                    for t in &self.ast.multi_targets[targets.as_usize()] {
                        if !t.is_wildcard && (t.name == hi_sym || t.name == seq_sym) {
                            return true;
                        }
                    }
                    for &ve in &self.ast.expr_ids[values.as_usize()] {
                        if self.ast_expr_may_modify_syms(ve, hi_sym, seq_sym) {
                            return true;
                        }
                    }
                }
                StmtKind::StructDestruct { targets, value, .. } => {
                    for t in &self.ast.struct_targets[targets.as_usize()] {
                        if !t.is_wildcard && (t.binding == hi_sym || t.binding == seq_sym) {
                            return true;
                        }
                    }
                    if self.ast_expr_may_modify_syms(*value, hi_sym, seq_sym) {
                        return true;
                    }
                }
                StmtKind::VarDecl { init, .. } | StmtKind::Expr(init) | StmtKind::Defer(init) => {
                    if self.ast_expr_may_modify_syms(*init, hi_sym, seq_sym) {
                        return true;
                    }
                }
                StmtKind::With { expr, body, .. } => {
                    if self.ast_expr_may_modify_syms(*expr, hi_sym, seq_sym)
                        || self.ast_stmts_modify_sym(*body, hi_sym, seq_sym)
                    {
                        return true;
                    }
                }
                StmtKind::LoopCond { body: sub, .. }
                | StmtKind::LoopFor { body: sub, .. }
                | StmtKind::LoopInfinite { body: sub }
                | StmtKind::ParLoop { body: sub, .. }
                | StmtKind::Unsafe { body: sub }
                | StmtKind::Parallel { body: sub }
                | StmtKind::Profile { body: sub, .. } => {
                    if self.ast_stmts_modify_sym(*sub, hi_sym, seq_sym) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn invalidate_bounds_in_expr(&mut self, eid: ExprId) {
        if self.in_bounds_of.is_empty() && self.le_len_of.is_empty() {
            return;
        }
        if let ExprKind::Call { callee, args, .. } = self.ast.expr(eid).kind {
            if let ExprKind::Field(base, _) = self.ast.expr(callee).kind {
                if let Some((lid, _)) = self.resolve_place(base) {
                    self.invalidate_bounds_for(lid);
                }
            }
            for i in args.start..args.start + args.len {
                let ae = self.ast.call_args[i as usize].expr;
                if let Some((lid, _)) = self.resolve_place(ae) {
                    self.invalidate_bounds_for(lid);
                }
            }
        }
        for_each_expr_child(self.ast, eid, |child| match child {
            AstChild::Expr(e) => self.invalidate_bounds_in_expr(e),
            AstChild::Stmts(s) => self.invalidate_bounds_in_stmts(s),
        });
    }

    fn invalidate_bounds_in_stmts(&mut self, stmts: IdRange) {
        if self.in_bounds_of.is_empty() && self.le_len_of.is_empty() {
            return;
        }
        for i in stmts.start..stmts.start + stmts.len {
            let sid = self.ast.stmt_ids[i as usize];
            match self.ast.stmt(sid).kind {
                StmtKind::Assign { target, value, .. } => {
                    if let Some((lid, _)) = self.resolve_place(target) {
                        self.invalidate_bounds_for(lid);
                    }
                    self.invalidate_bounds_in_expr(value);
                }
                StmtKind::MultiAssign { targets, values } => {
                    let tstart = targets.start as usize;
                    let tlen = targets.len as usize;
                    for j in 0..tlen {
                        if let Some(lid) = self.out.multi_target_locals[tstart + j] {
                            self.invalidate_bounds_for(lid);
                        }
                    }
                    let vstart = values.start as usize;
                    let vlen = values.len as usize;
                    for j in 0..vlen {
                        let ve = self.ast.expr_ids[vstart + j];
                        self.invalidate_bounds_in_expr(ve);
                    }
                }
                StmtKind::StructDestruct { value, .. } => {
                    self.invalidate_bounds_in_expr(value);
                }
                StmtKind::VarDecl { init, .. } | StmtKind::Expr(init) | StmtKind::Defer(init) => {
                    self.invalidate_bounds_in_expr(init);
                }
                StmtKind::With { expr, body, .. } => {
                    if let Some((lid, _)) = self.resolve_place(expr) {
                        self.invalidate_bounds_for(lid);
                    }
                    self.invalidate_bounds_in_expr(expr);
                    self.invalidate_bounds_in_stmts(body);
                }
                StmtKind::LoopCond { body: sub, .. }
                | StmtKind::LoopFor { body: sub, .. }
                | StmtKind::LoopInfinite { body: sub }
                | StmtKind::ParLoop { body: sub, .. }
                | StmtKind::Unsafe { body: sub }
                | StmtKind::Parallel { body: sub }
                | StmtKind::Profile { body: sub, .. } => {
                    self.invalidate_bounds_in_stmts(sub);
                }
                _ => {}
            }
        }
    }

            #[inline]
    fn simd_shape(&self, ty: TypeId) -> Option<(TypeId, u8)> {
        match &self.tmeta(ty).kind {
            TypeKind::Struct(sm) if sm.is_simd && sm.simd_lane.is_some() => {
                Some((sm.simd_lane.unwrap(), sm.simd_lanes))
            }
            TypeKind::Distinct {
                underlying,
                is_simd: true,
            } => match self.tmeta(*underlying).kind {
                TypeKind::Array { elem, len } if elem.is_numeric() && len >= 2 && len <= 64 => {
                    Some((elem, len as u8))
                }
                _ => None,
            },
            TypeKind::SimdVec { elem, len } => Some((*elem, *len)),
            _ => None,
        }
    }

    fn intern_local_mask(&mut self, lanes: u8) -> TypeId {
        if let Some(&t) = self
            .index
            .composite_cache
            .get(&CompositeKey::Mask(lanes))
        {
            return t;
        }
        self.intern_local_type(TypeKind::Mask(lanes), 8, 8, true)
    }

    fn intern_local_simd_vec(&mut self, elem: TypeId, lanes: u8) -> TypeId {
        if let Some(&t) = self
            .index
            .composite_cache
            .get(&CompositeKey::SimdVec(elem, lanes))
        {
            return t;
        }
        let sz = (lanes as u32) * self.tmeta(elem).size;
        self.intern_local_type(
            TypeKind::SimdVec { elem, len: lanes },
            sz,
            sz.min(16).max(1),
            true,
        )
    }

    fn peel_distinct(&self, mut ty: TypeId) -> TypeId {
        let mut guard = 0;
        while let TypeKind::Distinct { underlying, .. } = self.tmeta(ty).kind {
            if underlying == TypeId::ERROR || underlying == ty || guard > 32 {
                break;
            }
            ty = underlying;
            guard += 1;
        }
        ty
    }

    fn intern_local_array(&mut self, elem: TypeId, len: u32) -> TypeId {
        if let Some(&t) = self.index.composite_cache.get(&CompositeKey::Array(elem, len)) {
            return t;
        }
        let (sz, al, cp) = {
            let m = self.tmeta(elem);
            (m.size.saturating_mul(len), m.align, m.is_copy)
        };
        self.intern_local_type(TypeKind::Array { elem, len }, sz, al, cp)
    }

    fn resolve_local_type_ref(&mut self, tid: TypeRefId) -> TypeId {
        let tr = self.ast.type_ref(tid);
        self.resolve_local_type_ref_node(tr)
    }

    fn resolve_local_type_ref_node(&mut self, tr: &TypeRef) -> TypeId {
        match &tr.kind {
            TypeRefKind::Named(sym) => {
                let cur_file = self.sig.header_span.file;
                self.index
                    .resolve_type_in_file(cur_file, *sym)
                    .unwrap_or_else(|| {
                        self.diags
                            .error(tr.span, "types.resolve", "unknown type annotation");
                        TypeId::ERROR
                    })
            }
            TypeRefKind::Qualified(pkg_sym, ty_sym) => {
                let cur_file = self.sig.header_span.file;
                self.index
                    .resolve_qualified_type(cur_file, *pkg_sym, *ty_sym)
                    .unwrap_or_else(|| {
                        self.diags
                            .error(tr.span, "types.resolve", "unknown qualified type annotation");
                        TypeId::ERROR
                    })
            }
            TypeRefKind::Slice(inner) => {
                let elem = self.resolve_local_type_ref_node(inner);
                self.intern_local_slice(elem, false)
            }
            TypeRefKind::MutSlice(inner) => {
                let elem = self.resolve_local_type_ref_node(inner);
                self.intern_local_slice(elem, true)
            }
            TypeRefKind::Array(inner, alen) => {
                let elem = self.resolve_local_type_ref_node(inner);
                if matches!(
                    self.tmeta(elem).kind,
                    TypeKind::Slice { .. } | TypeKind::View(_)
                ) || ((elem.0 as usize) < self.index.types.len()
                    && self.index.type_contains_slice(elem))
                {
                    self.diags.error(
                        tr.span,
                        "types.slice.scope",
                        "lexically borrowed slice `[T]` cannot be stored in a fixed-size array",
                    );
                }
                let len = self
                    .index
                    .resolve_array_len_with(*alen, tr.span, self.interner, self.diags);
                self.intern_local_array(elem, len)
            }
            TypeRefKind::Tuple(elems) => {
                let tids: Vec<TypeId> = elems
                    .iter()
                    .map(|e| self.resolve_local_type_ref_node(e))
                    .collect();
                let mut offset = 0u32;
                let mut max_align = 1u32;
                let mut is_copy = true;
                for &t in &tids {
                    let m = self.tmeta(t);
                    max_align = max_align.max(m.align);
                    offset = align_up(offset, m.align) + m.size;
                    is_copy &= m.is_copy;
                }
                let size = align_up(offset, max_align);
                self.intern_local_type(TypeKind::Tuple(tids), size, max_align, is_copy)
            }
            TypeRefKind::FnPtr {
                params,
                ret,
                is_extern,
            } => {
                if *is_extern && self.index.profile == CompileProfile::Sandbox {
                    self.diags.error(
                        tr.span,
                        "ffi.profiles",
                        "`extern fn` types are forbidden in the `sandbox` profile",
                    );
                }
                let mut resolved_params = Vec::with_capacity(params.len());
                for (mode, pt) in params {
                    let pty = self.resolve_local_type_ref_node(pt);
                    if *is_extern
                        && pty != TypeId::ERROR
                        && !((pty.0 as usize) < self.index.types.len()
                            && self.index.is_c_abi_compatible(pty))
                        && !matches!(
                            self.tmeta(pty).kind,
                            TypeKind::FnPtr(ref fp) if fp.is_extern
                        )
                    {
                        self.diags.error(
                            pt.span,
                            "ffi.extern.abi",
                            "`extern fn` parameter must be C-ABI-compatible",
                        );
                    }
                    resolved_params.push((*mode, pty));
                }
                let ret_ty = ret
                    .as_ref()
                    .map(|r| self.resolve_local_type_ref_node(r))
                    .unwrap_or(TypeId::VOID);
                if *is_extern
                    && ret_ty != TypeId::ERROR
                    && !((ret_ty.0 as usize) < self.index.types.len()
                        && self.index.is_c_abi_compatible(ret_ty))
                    && !matches!(
                        self.tmeta(ret_ty).kind,
                        TypeKind::FnPtr(ref fp) if fp.is_extern
                    )
                {
                    self.diags.error(
                        tr.span,
                        "ffi.extern.abi",
                        "`extern fn` return type must be C-ABI-compatible",
                    );
                }
                self.intern_local_fn_ptr(FnPtrMeta {
                    params: resolved_params,
                    ret: ret_ty,
                    is_extern: *is_extern,
                })
            }
            TypeRefKind::ConstInt(_) => TypeId::ERROR,
            TypeRefKind::Generic(name, args) => {
                let gname = self.interner.resolve_sym(*name).to_string();
                if gname == "Mask" && args.len() == 1 {
                    let n = match &args[0].kind {
                        TypeRefKind::ConstInt(k) => Some(*k),
                        TypeRefKind::Named(sym) => {
                            let cname = self.interner.resolve_sym(*sym);
                            self.index.interner.lookup(cname).and_then(|ps| {
                                match self.index.consts.get(&ps) {
                                    Some((_, ConstVal::Int(k))) if *k > 0 => Some(*k as u32),
                                    _ => None,
                                }
                            })
                        }
                        _ => None,
                    };
                    if let Some(lanes) = n.filter(|&k| (2..=64).contains(&k)) {
                        return self.intern_local_mask(lanes as u8);
                    }
                    self.diags.error(
                        tr.span,
                        "types.simd.mask",
                        "`Mask[N]` requires a constant lane count `N` in `2..=64`",
                    );
                    return TypeId::ERROR;
                }
                if gname == "Soa" && args.len() == 2 {
                    let elem = self.resolve_local_type_ref_node(&args[0]);
                    let n = match &args[1].kind {
                        TypeRefKind::ConstInt(k) => Some(*k),
                        TypeRefKind::Named(sym) => {
                            let cname = self.interner.resolve_sym(*sym);
                            self.index.interner.lookup(cname).and_then(|ps| {
                                match self.index.consts.get(&ps) {
                                    Some((_, ConstVal::Int(k))) if *k > 0 => Some(*k as u32),
                                    _ => None,
                                }
                            })
                        }
                        _ => None,
                    };
                    let Some(lanes) = n.filter(|&k| k >= 2 && k.is_power_of_two() && k <= 64) else {
                        self.diags.error(
                            tr.span,
                            "types.simd.soa",
                            "`Soa[T, N]` requires a power-of-two lane count `N` in `2..=64`",
                        );
                        return TypeId::ERROR;
                    };
                    let mut total_sz = 0u32;
                    let elem_meta = self.tmeta(elem);
                    let valid_struct = elem_meta.is_copy
                        && match &elem_meta.kind {
                            TypeKind::Struct(sm)
                                if sm.drop_fn.is_none()
                                    && (2..=4).contains(&sm.fields.len())
                                    && sm.fields.iter().all(|f| f.ty.is_numeric())
                                    && sm.fields.iter().all(|f| f.ty == sm.fields[0].ty) =>
                            {
                                let fsz = self.tmeta(sm.fields[0].ty).size;
                                if lanes * fsz <= 64 {
                                    total_sz = (sm.fields.len() as u32) * lanes * fsz;
                                }
                                total_sz > 0
                            }
                            _ => false,
                        };
                    if elem != TypeId::ERROR && !valid_struct {
                        self.diags.error(
                            tr.span,
                            "types.simd.soa",
                            "`Soa[T, N]` requires a POD struct `T` with 2..=4 homogeneous numeric scalar fields (each channel <= 64 bytes)",
                        );
                        return TypeId::ERROR;
                    }
                    if let Some(&t) = self
                        .index
                        .composite_cache
                        .get(&CompositeKey::Soa(elem, lanes as u8))
                    {
                        return t;
                    }
                    return self.intern_local_type(
                        TypeKind::Soa {
                            elem,
                            len: lanes as u8,
                        },
                        total_sz.max(1),
                        16,
                        true,
                    );
                }
                let arg_tids: Vec<TypeId> = args
                    .iter()
                    .map(|a| self.resolve_local_type_ref_node(a))
                    .collect();
                match gname.as_str() {
                    "Vec" if arg_tids.len() == 1 => {
                        if let Some(&t) = self
                            .index
                            .composite_cache
                            .get(&CompositeKey::Vec(arg_tids[0]))
                        {
                            return t;
                        }
                        self.intern_local_type(TypeKind::Vec(arg_tids[0]), 24, 8, false)
                    }
                    "Map" if arg_tids.len() == 2 => {
                        if let Some(&t) = self
                            .index
                            .composite_cache
                            .get(&CompositeKey::Map(arg_tids[0], arg_tids[1]))
                        {
                            return t;
                        }
                        if (arg_tids[0] != TypeId::ERROR
                            && arg_tids[0] != TypeId::STRING
                            && !self.tmeta(arg_tids[0]).is_copy)
                            || (arg_tids[1] != TypeId::ERROR
                                && arg_tids[1] != TypeId::STRING
                                && !self.tmeta(arg_tids[1]).is_copy)
                        {
                            self.diags.error(
                                tr.span,
                                "mem.own.affine",
                                "`Map[K, V]` requires `Copy` or `String` key and value types",
                            );
                        }
                        self.intern_local_type(TypeKind::Map(arg_tids[0], arg_tids[1]), 8, 8, false)
                    }
                    "Table" if arg_tids.len() == 1 => {
                        let row_ty = arg_tids[0];
                        if let Some(&t) =
                            self.index.composite_cache.get(&CompositeKey::Table(row_ty))
                        {
                            return t;
                        }
                        if !self.tmeta(row_ty).is_copy {
                            self.diags.error(
                                tr.span,
                                "data.table.pod",
                                "`Table[T]` element type `T` must be POD with no `@drop` destructor",
                            );
                        }
                        let mut cols = Vec::new();
                        self.index
                            .flatten_table_columns(row_ty, 0, &mut Vec::new(), &mut cols);
                        if cols.len() > 64 {
                            self.diags.error(
                                tr.span,
                                "data.table.col-limit",
                                format!(
                                    "`Table[T]` has {} flattened columns (maximum is 64)",
                                    cols.len()
                                ),
                            );
                        }
                        self.intern_local_type(
                            TypeKind::Table(TableMeta { row_ty, cols }),
                            8,
                            8,
                            false,
                        )
                    }
                    "Option" if arg_tids.len() == 1 => self.intern_local_option(arg_tids[0]),
                    "Result" if arg_tids.len() == 2 => {
                        if let Some(&t) = self
                            .index
                            .composite_cache
                            .get(&CompositeKey::Result(arg_tids[0], arg_tids[1]))
                        {
                            return t;
                        }
                        let om = self.tmeta(arg_tids[0]);
                        let em = self.tmeta(arg_tids[1]);
                        let align = om.align.max(em.align).max(1);
                        let payload = om.size.max(em.size);
                        let size = align_up(align_up(1, align) + payload, align);
                        let is_copy = om.is_copy && em.is_copy;
                        self.intern_local_type(
                            TypeKind::Result(arg_tids[0], arg_tids[1]),
                            size,
                            align,
                            is_copy,
                        )
                    }
                    "Handle" if arg_tids.len() == 1 => self.intern_local_handle(arg_tids[0]),
                    "Task" if arg_tids.len() == 1 => {
                        self.intern_local_type(TypeKind::Task(arg_tids[0]), 8, 8, false)
                    }
                    "Atomic" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        if elem != TypeId::ERROR
                            && !matches!(
                                elem,
                                TypeId::I32
                                    | TypeId::I64
                                    | TypeId::U32
                                    | TypeId::U64
                                    | TypeId::F32
                                    | TypeId::F64
                                    | TypeId::BOOL
                            )
                        {
                            self.diags.error(
                                tr.span,
                                "conc.atomic.type",
                                "`Atomic[T]` only supports `i32`, `i64`, `u32`, `u64`, `f32`, `f64`, and `bool`",
                            );
                        }
                        self.intern_local_type(TypeKind::Atomic(elem), 8, 8, false)
                    }
                    "RingTx" if arg_tids.len() == 1 => {
                        self.intern_local_type(TypeKind::RingTx(arg_tids[0]), 8, 8, false)
                    }
                    "RingRx" if arg_tids.len() == 1 => {
                        self.intern_local_type(TypeKind::RingRx(arg_tids[0]), 8, 8, false)
                    }
                    "RingBuffer" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        if elem != TypeId::ERROR && !self.tmeta(elem).is_copy {
                            let es = self.fmt_ty(elem);
                            self.diags.error(
                                tr.span,
                                "conc.ring.copy",
                                format!("`RingBuffer[{es}]` requires a `Copy` element type; use `TripleBuffer[Vec[{es}]]` or recyclable `Task` for owned types"),
                            );
                        }
                        let tx = self.intern_local_type(TypeKind::RingTx(elem), 8, 8, false);
                        let rx = self.intern_local_type(TypeKind::RingRx(elem), 8, 8, false);
                        self.intern_local_type(TypeKind::Tuple(vec![tx, rx]), 16, 8, false)
                    }
                    "TripleWriter" if arg_tids.len() == 1 => {
                        self.intern_local_type(TypeKind::TripleWriter(arg_tids[0]), 8, 8, false)
                    }
                    "TripleReader" if arg_tids.len() == 1 => {
                        self.intern_local_type(TypeKind::TripleReader(arg_tids[0]), 8, 8, false)
                    }
                    "TripleBuffer" if arg_tids.len() == 1 => {
                        let c = arg_tids[0];
                        if c != TypeId::ERROR
                            && !matches!(self.tmeta(c).kind, TypeKind::Vec(_) | TypeKind::Table(_))
                        {
                            let cs = self.fmt_ty(c);
                            self.diags.error(
                                tr.span,
                                "conc.triple.type",
                                format!("`TripleBuffer[{cs}]` only supports `Vec[T]` or `Table[T]`"),
                            );
                        }
                        let w = self.intern_local_type(TypeKind::TripleWriter(c), 8, 8, false);
                        let r = self.intern_local_type(TypeKind::TripleReader(c), 8, 8, false);
                        self.intern_local_type(TypeKind::Tuple(vec![w, r]), 16, 8, false)
                    }
                    "Ptr" if arg_tids.len() == 1 => {
                        if self.index.profile == CompileProfile::Sandbox
                            && !self.index.is_std_file(tr.span.file)
                        {
                            self.diags.error(
                                tr.span,
                                "ffi.profiles",
                                "`Ptr[T]` is forbidden in the `sandbox` profile",
                            );
                        }
                        self.intern_local_type(TypeKind::Ptr(arg_tids[0]), 8, 8, true)
                    }
                    "Gpu" | "GpuRw" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        if elem != TypeId::ERROR && !self.is_pod_bytes_type(elem) {
                            self.diags.error(
                                tr.span,
                                "gpu.types.ptrs",
                                format!("`{gname}[T]` requires a POD element type without CPU pointers or heap containers"),
                            );
                        }
                        self.intern_local_gpu_ptr(elem, gname == "GpuRw")
                    }
                    "GpuSlice" | "GpuSliceRw" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        if elem != TypeId::ERROR && !self.is_pod_bytes_type(elem) {
                            self.diags.error(
                                tr.span,
                                "gpu.types.ptrs",
                                format!("`{gname}[T]` requires a POD element type without CPU pointers or heap containers"),
                            );
                        }
                        self.intern_local_gpu_slice(elem, gname == "GpuSliceRw")
                    }
                    "GpuBuffer" if arg_tids.len() == 1 => {
                        let elem = arg_tids[0];
                        if elem != TypeId::ERROR && !self.is_pod_bytes_type(elem) {
                            self.diags.error(
                                tr.span,
                                "gpu.types.ptrs",
                                "`GpuBuffer[T]` requires a POD element type without CPU pointers or heap containers",
                            );
                        }
                        self.intern_local_gpu_buffer(elem)
                    }
                    _ => {
                        self.diags.error(
                            tr.span,
                            "items.generics.builtins",
                            format!("unsupported generic type `{gname}`"),
                        );
                        TypeId::ERROR
                    }
                }
            }
        }
    }

    fn check_block(&mut self, stmts: IdRange, expected_tail: Option<TypeId>) -> TypeId {
        self.scope_depth += 1;
        let mark = self.scopes.len();
        let start = stmts.start as usize;
        let len = stmts.len as usize;
        let mut last_ty = TypeId::VOID;
        for i in 0..len {
            let sid = self.ast.stmt_ids[start + i];
            let is_last = i + 1 == len;
            last_ty = self.check_stmt(sid, if is_last { expected_tail } else { None });
        }
        self.scopes.truncate(mark);
        if !self.borrows.is_empty() {
            self.borrows.retain(|b| b.scope_depth < self.scope_depth);
        }
        self.scope_depth -= 1;
        last_ty
    }

    fn check_collect_uses_stmts(&mut self, stmts: IdRange, collects: &[LocalId]) {
        for i in 0..stmts.len as usize {
            let sid = self.ast.stmt_ids[stmts.start as usize + i];
            match self.ast.stmt(sid).kind {
                StmtKind::VarDecl { init, .. } | StmtKind::Expr(init) => {
                    self.check_collect_uses_expr(init, collects);
                }
                StmtKind::Assign { target, value, .. } => {
                    self.check_collect_uses_expr(target, collects);
                    self.check_collect_uses_expr(value, collects);
                }
                StmtKind::MultiAssign { values, .. } | StmtKind::Return(values) => {
                    for j in 0..values.len as usize {
                        let e = self.ast.expr_ids[values.start as usize + j];
                        self.check_collect_uses_expr(e, collects);
                    }
                }
                StmtKind::StructDestruct { value, .. } => {
                    self.check_collect_uses_expr(value, collects);
                }
                StmtKind::LoopInfinite { body } | StmtKind::Unsafe { body } | StmtKind::Parallel { body } | StmtKind::Profile { body, .. } => {
                    self.check_collect_uses_stmts(body, collects);
                }
                StmtKind::LoopCond { cond, body } => {
                    self.check_collect_uses_expr(cond, collects);
                    self.check_collect_uses_stmts(body, collects);
                }
                StmtKind::LoopFor { iter, filter, body, .. }
                | StmtKind::ParLoop { iter, filter, body, .. } => {
                    self.check_collect_uses_expr(iter, collects);
                    if let Some(f) = filter {
                        self.check_collect_uses_expr(f, collects);
                    }
                    self.check_collect_uses_stmts(body, collects);
                }
                StmtKind::With { expr, body, .. } => {
                    self.check_collect_uses_expr(expr, collects);
                    self.check_collect_uses_stmts(body, collects);
                }
                StmtKind::Break | StmtKind::Continue => {}
                StmtKind::Defer(e) => self.check_collect_uses_expr(e, collects),
            }
        }
    }

    fn check_par_loop_expr_mutations(
        &mut self,
        eid: ExprId,
        outer_local_limit: u32,
        red_ops: &[(LocalId, ReduceOp)],
        collect_locals: &[LocalId],
    ) {
        if let ExprKind::Call { args, .. } = self.ast.expr(eid).kind {
            let span = self.ast.expr(eid).span;
            let target = self.out.call_targets[eid.0 as usize];
            let check_outer_mut = |this: &mut Self, expr: ExprId| {
                if let Some((lid, _)) = this.resolve_place(expr) {
                    if lid.0 < outer_local_limit
                        && !collect_locals.contains(&lid)
                        && !red_ops.iter().any(|&(l, _)| l == lid)
                    {
                        this.diags.error(
                            span,
                            "conc.parloop.disjoint",
                            "mutating an outer `mut` variable inside `par loop` requires a `with` reduction or `collect` clause",
                        );
                    }
                }
            };
            if let Some(recv) = target.mutated_receiver() {
                check_outer_mut(self, recv);
            } else {
                match target {
                    ResolvedCall::DirectFn(fid) => {
                        for j in 0..args.len as usize {
                            let ae = self.ast.call_args[args.start as usize + j].expr;
                            if self.index.fns[fid.0 as usize]
                                .params
                                .get(j)
                                .is_some_and(|p| p.mode == ParamMode::Mut)
                            {
                                check_outer_mut(self, ae);
                            }
                        }
                    }
                    ResolvedCall::UfcsFn { fid, receiver } => {
                        if self.index.fns[fid.0 as usize]
                            .params
                            .first()
                            .is_some_and(|p| p.mode == ParamMode::Mut)
                        {
                            check_outer_mut(self, receiver);
                        }
                        for j in 0..args.len as usize {
                            let ae = self.ast.call_args[args.start as usize + j].expr;
                            if self.index.fns[fid.0 as usize]
                                .params
                                .get(j + 1)
                                .is_some_and(|p| p.mode == ParamMode::Mut)
                            {
                                check_outer_mut(self, ae);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }
        for_each_expr_child(self.ast, eid, |child| match child {
            AstChild::Expr(e) => {
                self.check_par_loop_expr_mutations(e, outer_local_limit, red_ops, collect_locals);
            }
            AstChild::Stmts(s) => {
                self.check_par_loop_mutations(s, outer_local_limit, red_ops, collect_locals);
            }
        });
    }

    fn check_par_loop_mutations(
        &mut self,
        stmts: IdRange,
        outer_local_limit: u32,
        red_ops: &[(LocalId, ReduceOp)],
        collect_locals: &[LocalId],
    ) {
        for i in 0..stmts.len as usize {
            let bsid = self.ast.stmt_ids[stmts.start as usize + i];
            let span = self.ast.stmt(bsid).span;
            match self.ast.stmt(bsid).kind {
                StmtKind::Assign { target, op, value, .. } => {
                    self.check_par_loop_expr_mutations(value, outer_local_limit, red_ops, collect_locals);
                    if let ExprKind::Ident(_) = self.ast.expr(target).kind {
                        if let Some(alid) = self.out.stmt_locals[bsid.0 as usize] {
                            if alid.0 < outer_local_limit {
                                if let Some(&(_, rop)) = red_ops.iter().find(|&&(l, _)| l == alid) {
                                    let valid = match rop {
                                        ReduceOp::Sum => {
                                            matches!(op, AssignOp::AddAssign | AssignOp::SubAssign)
                                                || (op == AssignOp::Assign
                                                    && matches!(
                                                        self.ast.expr(value).kind,
                                                        ExprKind::Binary(BinOp::Add | BinOp::Sub, ..)
                                                    ))
                                        }
                                        ReduceOp::Prod => {
                                            op == AssignOp::MulAssign
                                                || (op == AssignOp::Assign
                                                    && matches!(
                                                        self.ast.expr(value).kind,
                                                        ExprKind::Binary(BinOp::Mul, ..)
                                                    ))
                                        }
                                        ReduceOp::BitOr => {
                                            op == AssignOp::Assign
                                                && matches!(
                                                    self.ast.expr(value).kind,
                                                    ExprKind::Binary(BinOp::BitOr, ..)
                                                )
                                        }
                                        ReduceOp::BitAnd => {
                                            op == AssignOp::Assign
                                                && matches!(
                                                    self.ast.expr(value).kind,
                                                    ExprKind::Binary(BinOp::BitAnd, ..)
                                                )
                                        }
                                        ReduceOp::Min | ReduceOp::Max => op == AssignOp::Assign,
                                        ReduceOp::Collect => false,
                                    };
                                    if !valid {
                                        self.diags.error(
                                            span,
                                            "conc.parloop.reduce",
                                            "non-associative mutation on `with` reduction variable",
                                        );
                                    }
                                } else if !collect_locals.contains(&alid) {
                                    self.diags.error(
                                        span,
                                        "conc.parloop.disjoint",
                                        "mutating an outer `mut` variable inside `par loop` requires a `with` reduction clause",
                                    );
                                }
                            }
                        }
                    } else if let ExprKind::Field(..) = self.ast.expr(target).kind {
                        if let Some((alid, _)) = self.resolve_place(target) {
                            if alid.0 < outer_local_limit && !collect_locals.contains(&alid) {
                                self.diags.error(
                                    span,
                                    "conc.parloop.disjoint",
                                    "mutating a field of an outer `mut` variable inside `par loop` is a data race",
                                );
                            }
                        }
                    }
                }
                StmtKind::MultiAssign { targets, values } => {
                    let tstart = targets.start as usize;
                    let tlen = targets.len as usize;
                    for j in 0..tlen {
                        if let Some(alid) = self.out.multi_target_locals[tstart + j] {
                            if alid.0 < outer_local_limit && !collect_locals.contains(&alid) {
                                self.diags.error(
                                    span,
                                    "conc.parloop.disjoint",
                                    "mutating an outer `mut` variable inside `par loop` requires a `with` reduction clause",
                                );
                            }
                        }
                    }
                    let vstart = values.start as usize;
                    let vlen = values.len as usize;
                    for j in 0..vlen {
                        let ve = self.ast.expr_ids[vstart + j];
                        self.check_par_loop_expr_mutations(ve, outer_local_limit, red_ops, collect_locals);
                    }
                }
                StmtKind::StructDestruct { value, .. } => {
                    self.check_par_loop_expr_mutations(value, outer_local_limit, red_ops, collect_locals);
                }
                StmtKind::VarDecl { init, .. } | StmtKind::Expr(init) | StmtKind::Defer(init) => {
                    self.check_par_loop_expr_mutations(init, outer_local_limit, red_ops, collect_locals);
                }
                StmtKind::LoopInfinite { body }
                | StmtKind::LoopCond { body, .. }
                | StmtKind::LoopFor { body, .. }
                | StmtKind::ParLoop { body, .. }
                | StmtKind::With { body, .. }
                | StmtKind::Unsafe { body }
                | StmtKind::Parallel { body }
                | StmtKind::Profile { body, .. } => {
                    self.check_par_loop_mutations(body, outer_local_limit, red_ops, collect_locals);
                }
                _ => {}
            }
        }
    }

    fn check_collect_uses_expr(&mut self, eid: ExprId, collects: &[LocalId]) {
        let span = self.ast.expr(eid).span;
        match self.ast.expr(eid).kind {
            ExprKind::Ident(_) => {
                if let Some(lid) = self.out.expr_locals[eid.0 as usize] {
                    if collects.contains(&lid) {
                        self.diags.error(
                            span,
                            "conc.parloop.collect",
                            "`collect` target may only be used with `.push(...)` inside `par loop`",
                        );
                    }
                }
            }
            ExprKind::Call { callee, args, .. } => {
                let is_allowed_push = matches!(
                    self.out.call_targets[eid.0 as usize],
                    ResolvedCall::VecMethod { op: VecOp::Push, .. }
                        | ResolvedCall::TableMethod { op: TableOp::Push, .. }
                );
                if !is_allowed_push {
                    self.check_collect_uses_expr(callee, collects);
                }
                for j in 0..args.len as usize {
                    let a = self.ast.call_args[args.start as usize + j].expr;
                    self.check_collect_uses_expr(a, collects);
                }
            }
            ExprKind::Field(base, _)
            | ExprKind::Unary(_, base)
            | ExprKind::Try(base)
            | ExprKind::Cast(base, _, _)
            | ExprKind::Paren(base)
            | ExprKind::Spawn(base)
            | ExprKind::Is { scrutinee: base, .. } => {
                self.check_collect_uses_expr(base, collects);
            }
            ExprKind::Index(a, b) | ExprKind::Binary(_, a, b) | ExprKind::Coalesce(a, b) => {
                self.check_collect_uses_expr(a, collects);
                self.check_collect_uses_expr(b, collects);
            }
            ExprKind::SliceRange { lo, hi } => {
                if let Some(a) = lo {
                    self.check_collect_uses_expr(a, collects);
                }
                if let Some(b) = hi {
                    self.check_collect_uses_expr(b, collects);
                }
            }
            ExprKind::CoalesceBlock(a, b) => {
                self.check_collect_uses_expr(a, collects);
                self.check_collect_uses_stmts(b, collects);
            }
            ExprKind::Unsafe { body } => {
                self.check_collect_uses_stmts(body, collects);
            }
            ExprKind::With { expr, body, .. } => {
                self.check_collect_uses_expr(expr, collects);
                self.check_collect_uses_stmts(body, collects);
            }
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => {
                self.check_collect_uses_expr(cond, collects);
                self.check_collect_uses_stmts(then_stmts, collects);
                self.check_collect_uses_stmts(else_stmts, collects);
            }
            ExprKind::Match { scrutinee, arms } => {
                self.check_collect_uses_expr(scrutinee, collects);
                for j in 0..arms.len as usize {
                    let arm = self.ast.match_arms[arms.start as usize + j];
                    if let Some(g) = arm.guard {
                        self.check_collect_uses_expr(g, collects);
                    }
                    self.check_collect_uses_stmts(arm.body, collects);
                }
            }
            ExprKind::ArrayLit(es) | ExprKind::Tuple(es) => {
                for j in 0..es.len as usize {
                    let e = self.ast.expr_ids[es.start as usize + j];
                    self.check_collect_uses_expr(e, collects);
                }
            }
            _ => {}
        }
    }

    fn check_zip_iter(&mut self, iter: ExprId, is_simd: bool, span: Span) -> Option<TypeId> {
        let ExprKind::Call { callee, args, .. } = self.ast.expr(iter).kind else {
            return None;
        };
        let ExprKind::Ident(sym) = self.ast.expr(callee).kind else {
            return None;
        };
        if self.interner.resolve_sym(sym) != "zip" {
            return None;
        }
        if !is_simd {
            self.diags.error(
                span,
                "data.simd-loop",
                "`zip(...)` is only valid in `simd loop` or `par simd loop`",
            );
        }
        let astart = args.start as usize;
        let alen = args.len as usize;
        if alen < 2 {
            self.diags.error(
                span,
                "data.simd-loop",
                "`zip(...)` requires at least two iterator sources",
            );
        }
        for i in 0..alen {
            let arg_e = self.ast.call_args[astart + i].expr;
            let aty = self.check_expr(arg_e, None);
            let ok = matches!(
                self.out.field_targets[arg_e.0 as usize],
                ResolvedField::TableRows | ResolvedField::TableRowSlice
            ) || matches!(self.tmeta(aty).kind, TypeKind::Slice { .. });
            if !ok {
                self.diags.error(
                    self.ast.expr(arg_e).span,
                    "data.simd-loop",
                    "`zip(...)` arguments must be `Table.rows`, `view.rows`, row sub-ranges, or slices",
                );
            }
        }
        self.out.expr_types[iter.0 as usize] = TypeId::U32;
        self.out.field_targets[iter.0 as usize] = ResolvedField::ZipIter;
        Some(TypeId::U32)
    }

    fn begin_simd_plan(
        &mut self,
        var_lid: LocalId,
        iter: ExprId,
        iter_ty: TypeId,
        _is_par: bool,
        red_locals: &[LocalId],
    ) -> Option<ActiveSimdLoop> {
        let valid_iter = matches!(
            self.out.field_targets[iter.0 as usize],
            ResolvedField::TableRows | ResolvedField::TableRowSlice | ResolvedField::ZipIter
        ) || matches!(self.tmeta(iter_ty).kind, TypeKind::Slice { .. })
            || matches!(self.ast.expr(iter).kind, ExprKind::Binary(BinOp::Range, ..));
        let mut plan = ActiveSimdLoop {
            var_lid,
            index_as_value: false,
            min_lanes: 16,
            saw_any: false,
            float_lanes: None,
            valid: valid_iter,
            cols: Vec::new(),
            slices: Vec::new(),
        };
        if let TypeKind::Slice { elem, .. } = self.tmeta(iter_ty).kind {
            self.simd_plan_consider_ty(&mut plan, elem);
        }
        for &rlid in red_locals {
            let rty = self.out.locals[rlid.0 as usize].ty;
            self.simd_plan_consider_ty(&mut plan, rty);
        }
        self.active_simd.replace(plan)
    }

    fn simd_plan_consider_ty(&self, plan: &mut ActiveSimdLoop, ty: TypeId) {
        if ty == TypeId::ERROR || ty == TypeId::VOID || ty == TypeId::NEVER {
            return;
        }
        if matches!(
            self.simd_shape(ty),
            Some((TypeId::I16 | TypeId::U16, 2) | (TypeId::I8 | TypeId::U8, 4))
        ) {
            plan.min_lanes = plan.min_lanes.min(4);
            plan.saw_any = true;
            return;
        }
        if let Some(n) = self.out.simd_type_native_lanes(self.index, ty) {
            plan.min_lanes = plan.min_lanes.min(n);
            plan.saw_any = true;
            let base = self.peel_distinct(ty);
            if matches!(base, TypeId::F32 | TypeId::F64) {
                if let Some(prev) = plan.float_lanes {
                    if prev != n {
                        plan.valid = false;
                    }
                } else {
                    plan.float_lanes = Some(n);
                }
            }
        } else {
            plan.valid = false;
        }
    }

    fn finish_simd_plan(&mut self, sid: StmtId, prev: Option<ActiveSimdLoop>) {
        let plan = self.active_simd.take();
        self.active_simd = prev;
        if let Some(p) = plan {
            let step = if p.saw_any { p.min_lanes } else { 4 };
            let float_ok = p.float_lanes.is_none_or(|fl| fl == step);
            if p.valid && float_ok {
                self.out.simd_plans.push(SimdLoopPlan {
                    stmt: sid,
                    index_as_value: p.index_as_value,
                    step,
                    cols: p.cols,
                    slices: p.slices,
                });
            } else if !self.diags.has_errors() {
                self.diags.error(
                    self.ast.stmt(sid).span,
                    "data.simd-loop",
                    if !float_ok {
                        "`simd loop` cannot mix incompatible floating-point and integer vector lane widths"
                    } else {
                        "`simd loop` body cannot be vectorized (unsupported type, operation, or access pattern)"
                    },
                );
            }
        }
    }

    fn record_simd_stmt(&mut self, sid: StmtId) {
        let Some(mut plan) = self.active_simd.take() else {
            return;
        };
        match self.ast.stmt(sid).kind {
            StmtKind::VarDecl { init, .. } => {
                let ty = self.out.expr_types[init.0 as usize];
                self.simd_plan_consider_ty(&mut plan, ty);
            }
            StmtKind::Assign { op, target, value, .. } => {
                let ok_op = matches!(
                    op,
                    AssignOp::Assign
                        | AssignOp::AddAssign
                        | AssignOp::SubAssign
                        | AssignOp::MulAssign
                        | AssignOp::DivAssign
                        | AssignOp::WrappingAddAssign
                        | AssignOp::WrappingSubAssign
                        | AssignOp::WrappingMulAssign
                        | AssignOp::SaturatingAddAssign
                        | AssignOp::SaturatingSubAssign
                );
                if !ok_op {
                    plan.valid = false;
                }
                let tty = self.out.expr_types[target.0 as usize];
                let vty = self.out.expr_types[value.0 as usize];
                self.simd_plan_consider_ty(&mut plan, tty);
                self.simd_plan_consider_ty(&mut plan, vty);
            }
            StmtKind::Expr(e) => {
                let ty = self.out.expr_types[e.0 as usize];
                self.simd_plan_consider_ty(&mut plan, ty);
            }
            _ => {
                plan.valid = false;
            }
        }
        self.active_simd = Some(plan);
    }

    fn expr_uses_ge_local(&self, eid: ExprId, min_lid: LocalId) -> bool {
        if self.out.expr_locals[eid.0 as usize].is_some_and(|l| l.0 >= min_lid.0) {
            return true;
        }
        match self.ast.expr(eid).kind {
            ExprKind::Paren(inner) | ExprKind::Unary(_, inner) | ExprKind::Cast(inner, _, _) => {
                self.expr_uses_ge_local(inner, min_lid)
            }
            ExprKind::Binary(_, l, r) | ExprKind::Index(l, r) => {
                self.expr_uses_ge_local(l, min_lid) || self.expr_uses_ge_local(r, min_lid)
            }
            ExprKind::SliceRange { lo, hi } => {
                lo.is_some_and(|l| self.expr_uses_ge_local(l, min_lid))
                    || hi.is_some_and(|r| self.expr_uses_ge_local(r, min_lid))
            }
            ExprKind::Field(base, _) => self.expr_uses_ge_local(base, min_lid),
            ExprKind::Call { callee, args, .. } => {
                if self.expr_uses_ge_local(callee, min_lid) {
                    return true;
                }
                for a in &self.ast.call_args[args.as_usize()] {
                    if self.expr_uses_ge_local(a.expr, min_lid) {
                        return true;
                    }
                }
                false
            }
            _ => false,
        }
    }

    /// Classifies an index expression inside `simd loop` wrt `var_lid`:
    /// - `0`: loop-invariant (does not reference `var_lid` or any loop-body local)
    /// - `1`: unit-stride affine `+1 * var_lid + invariant`
    /// - `2`: non-affine / invalid
    fn classify_simd_affine_iv(&self, eid: ExprId, var_lid: LocalId) -> u8 {
        match self.ast.expr(eid).kind {
            ExprKind::Ident(_) => match self.out.expr_locals[eid.0 as usize] {
                Some(l) if l == var_lid => 1,
                Some(l) if l.0 > var_lid.0 => 2,
                _ => 0,
            },
            ExprKind::Int(_) | ExprKind::Float(_) | ExprKind::Bool(_) | ExprKind::Byte(_) => 0,
            ExprKind::Paren(inner) => self.classify_simd_affine_iv(inner, var_lid),
            ExprKind::Binary(BinOp::Add | BinOp::WrappingAdd, l, r) => {
                match (
                    self.classify_simd_affine_iv(l, var_lid),
                    self.classify_simd_affine_iv(r, var_lid),
                ) {
                    (0, 0) => 0,
                    (1, 0) | (0, 1) => 1,
                    _ => 2,
                }
            }
            ExprKind::Binary(BinOp::Sub | BinOp::WrappingSub, l, r) => {
                match (
                    self.classify_simd_affine_iv(l, var_lid),
                    self.classify_simd_affine_iv(r, var_lid),
                ) {
                    (0, 0) => 0,
                    (1, 0) => 1,
                    _ => 2,
                }
            }
            _ => {
                if self.expr_uses_ge_local(eid, var_lid) {
                    2
                } else {
                    0
                }
            }
        }
    }

    fn record_simd_expr(&mut self, eid: ExprId, ty: TypeId) {
        let Some(mut plan) = self.active_simd.take() else {
            return;
        };
        match self.ast.expr(eid).kind {
            ExprKind::Int(_)
            | ExprKind::Float(_)
            | ExprKind::Bool(_)
            | ExprKind::Byte(_)
            | ExprKind::Ident(_) => {
                if self.out.expr_locals[eid.0 as usize] == Some(plan.var_lid) {
                    // Subscript expressions are checked with active_simd suspended.
                    plan.index_as_value = true;
                }
                self.simd_plan_consider_ty(&mut plan, ty);
            }
            ExprKind::Index(base, idx) => {
                // Allow bare `var` or arbitrary chained loop-invariant affine `+1 * var + off`
                if self.classify_simd_affine_iv(idx, plan.var_lid) != 1 {
                    plan.valid = false;
                    self.active_simd = Some(plan);
                    return;
                }
                let mut bare = idx;
                while let ExprKind::Paren(inner) = self.ast.expr(bare).kind {
                    bare = inner;
                }
                let has_offset = self.out.expr_locals[bare.0 as usize] != Some(plan.var_lid);
                match self.out.field_targets[base.0 as usize] {
                    ResolvedField::TableCol {
                        col_idx, col_ty, ..
                    }
                    | ResolvedField::ViewCol {
                        col_idx, col_ty, ..
                    } => {
                        let is_table = matches!(
                            self.out.field_targets[base.0 as usize],
                            ResolvedField::TableCol { .. }
                        );
                        let mut tbl_expr = base;
                        while let ExprKind::Field(inner, _) = self.ast.expr(tbl_expr).kind {
                            tbl_expr = inner;
                            if matches!(
                                self.tmeta(self.out.expr_types[tbl_expr.0 as usize]).kind,
                                TypeKind::Table(_) | TypeKind::View(_)
                            ) {
                                break;
                            }
                        }
                        if has_offset {
                            plan.valid = false;
                        } else if let Some((tlid, tpath)) = self.resolve_place(tbl_expr) {
                            let already = plan.cols.iter().any(|c| {
                                c.1 == col_idx
                                    && self.resolve_place(c.0) == Some((tlid, tpath))
                            });
                            if !already {
                                plan.cols.push((tbl_expr, col_idx, is_table, col_ty));
                            }
                            self.simd_plan_consider_ty(&mut plan, col_ty);
                        } else {
                            plan.valid = false;
                        }
                    }
                    _ => {
                        let bty = self.out.expr_types[base.0 as usize];
                        let elem_and_arr = match self.tmeta(bty).kind {
                            TypeKind::Slice { elem, .. } => Some((elem, None)),
                            TypeKind::Array { elem, len } => Some((elem, Some(len as u64))),
                            _ => None,
                        };
                        if let Some((elem, array_len)) = elem_and_arr {
                            if let Some((root_lid, _)) = self.resolve_place(base)
                                && root_lid.0 < plan.var_lid.0
                            {
                                plan.slices.push(SimdSliceAccess {
                                    base_expr: base,
                                    elem_ty: elem,
                                    array_len,
                                    idx_expr: idx,
                                    has_offset,
                                });
                                self.simd_plan_consider_ty(&mut plan, elem);
                            } else {
                                plan.valid = false;
                            }
                        } else {
                            plan.valid = false;
                        }
                    }
                }
            }
            ExprKind::Paren(_) => {}
            ExprKind::Unary(op, _) => {
                if !matches!(op, UnOp::Neg | UnOp::Not | UnOp::BitNot) {
                    plan.valid = false;
                }
                self.simd_plan_consider_ty(&mut plan, ty);
            }
            ExprKind::Binary(op, _, _) => {
                let ok_op = matches!(
                    op,
                    BinOp::Add
                        | BinOp::Sub
                        | BinOp::Mul
                        | BinOp::Div
                        | BinOp::WrappingAdd
                        | BinOp::WrappingSub
                        | BinOp::WrappingMul
                        | BinOp::SaturatingAdd
                        | BinOp::SaturatingSub
                        | BinOp::BitAnd
                        | BinOp::BitOr
                        | BinOp::BitXor
                        | BinOp::Shl
                        | BinOp::Shr
                        | BinOp::Eq
                        | BinOp::Ne
                        | BinOp::Lt
                        | BinOp::Le
                        | BinOp::Gt
                        | BinOp::Ge
                        | BinOp::And
                        | BinOp::Or
                );
                if !ok_op {
                    plan.valid = false;
                }
                self.simd_plan_consider_ty(&mut plan, ty);
            }
            ExprKind::Cast(_, _, _) => {
                self.simd_plan_consider_ty(&mut plan, ty);
            }
            ExprKind::If {
                then_stmts,
                else_stmts,
                ..
            } => {
                let ts = &self.ast.stmt_ids[then_stmts.as_usize()];
                let es = &self.ast.stmt_ids[else_stmts.as_usize()];
                let ok = ts.len() == 1
                    && es.len() == 1
                    && matches!(self.ast.stmt(ts[0]).kind, StmtKind::Expr(_))
                    && matches!(self.ast.stmt(es[0]).kind, StmtKind::Expr(_));
                if !ok {
                    plan.valid = false;
                }
                self.simd_plan_consider_ty(&mut plan, ty);
            }
            ExprKind::Field(..) => {
                self.simd_plan_consider_ty(&mut plan, ty);
            }
            ExprKind::Call { args, .. } => {
                let ok_call = match self.out.call_targets[eid.0 as usize] {
                    ResolvedCall::PolyMath { .. }
                    | ResolvedCall::Select(_)
                    | ResolvedCall::Runtime(RuntimeFn::MathSqrt)
                    | ResolvedCall::UfcsRuntime {
                        func: RuntimeFn::MathSqrt,
                        ..
                    } => true,
                    ResolvedCall::Reinterpret => {
                        let cargs = &self.ast.call_args[args.as_usize()];
                        let ok_ty = |t: TypeId| {
                            t.is_numeric()
                                || matches!(
                                    self.simd_shape(t),
                                    Some((TypeId::I16 | TypeId::U16, 2) | (TypeId::I8 | TypeId::U8, 4))
                                )
                        };
                        cargs.len() == 1
                            && ok_ty(ty)
                            && ok_ty(self.out.expr_types[cargs[0].expr.0 as usize])
                    }
                    ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. } => {
                        self.index.fns[fid.0 as usize].is_inline_always
                    }
                    _ => false,
                };
                if !ok_call {
                    plan.valid = false;
                }
                self.simd_plan_consider_ty(&mut plan, ty);
            }
            _ => {
                plan.valid = false;
            }
        }
        self.active_simd = Some(plan);
    }

    /// Detects and statically unrolls `loop field in fields_of(val_or_Type):` (`refl.unroll`).
    fn try_check_fields_of_loop(
        &mut self,
        sid: StmtId,
        is_simd: bool,
        var: SymId,
        iter: ExprId,
        filter: Option<ExprId>,
        body: IdRange,
        span: Span,
    ) -> bool {
        let ExprKind::Call { callee, args, .. } = self.ast.expr(iter).kind else {
            return false;
        };
        let ExprKind::Ident(csym) = self.ast.expr(callee).kind else {
            return false;
        };
        if self.interner.resolve_sym(csym) != "fields_of" {
            return false;
        }
        if is_simd {
            self.diags.error(
                span,
                "refl.unroll",
                "`fields_of(...)` cannot be used with `simd loop`",
            );
            return true;
        }
        let arg_list = &self.ast.call_args[args.as_usize()];
        if arg_list.len() != 1 || arg_list[0].name.is_some() {
            self.diags.error(
                span,
                "refl.unroll",
                "`fields_of` expects exactly 1 positional argument (a struct value or struct type)",
            );
            return true;
        }
        let arg_expr = arg_list[0].expr;
        let cur_file = self.sig.header_span.file;

        // Distinguish `fields_of(Type)` from `fields_of(val)`.
        let (struct_ty, target_expr) = match self.ast.expr(arg_expr).kind {
            ExprKind::Ident(asym)
                if self.lookup_local(asym).is_none()
                    && !self.fields_of_stack.iter().any(|f| f.var_sym == asym) =>
            {
                if let Some(tid) = self.index.resolve_type_in_file(cur_file, asym) {
                    (tid, None)
                } else {
                    (self.check_expr(arg_expr, None), Some(arg_expr))
                }
            }
            ExprKind::Field(pkg_e, ty_sym) => {
                if let ExprKind::Ident(pkg_sym) = self.ast.expr(pkg_e).kind {
                    if self.lookup_local(pkg_sym).is_none()
                        && !self.fields_of_stack.iter().any(|f| f.var_sym == pkg_sym)
                    {
                        if let Some(tid) =
                            self.index.resolve_qualified_type(cur_file, pkg_sym, ty_sym)
                        {
                            (tid, None)
                        } else {
                            (self.check_expr(arg_expr, None), Some(arg_expr))
                        }
                    } else {
                        (self.check_expr(arg_expr, None), Some(arg_expr))
                    }
                } else {
                    (self.check_expr(arg_expr, None), Some(arg_expr))
                }
            }
            _ => (self.check_expr(arg_expr, None), Some(arg_expr)),
        };

        let fields: Vec<(SymId, u32, TypeId)> = match &self.tmeta(struct_ty).kind {
            TypeKind::Struct(sm) => sm.fields.iter().map(|f| (f.name, f.offset, f.ty)).collect(),
            TypeKind::Error => return true,
            _ => {
                self.diags.error(
                    span,
                    "refl.unroll",
                    "`fields_of(...)` requires a struct value or struct type",
                );
                return true;
            }
        };

        // Reserve plan slot up front so nested `fields_of` loops get distinct indices.
        let plan_idx = self.out.fields_of_plans.len() as u32;
        self.out.fields_of_plans.push(FieldsOfPlan {
            stmt: sid,
            struct_ty,
            target_expr,
            iterations: Vec::with_capacity(fields.len()),
        });
        if let Some(outer) = self.fields_of_stack.last_mut() {
            outer.touched_exprs.push(iter);
        }
        self.out.field_targets[iter.0 as usize] = ResolvedField::FieldsOfLoop(plan_idx);

        let mut iterations = Vec::with_capacity(fields.len());
        for (fi, &(fname, foffset, fty)) in fields.iter().enumerate() {
            let field_name_idx = self.out.comptime_strs.len() as u32;
            self.out
                .comptime_strs
                .push(self.interner.resolve_sym(fname).to_string());

            self.fields_of_stack.push(ActiveFieldsOfCheck {
                plan_idx,
                var_sym: var,
                has_value: target_expr.is_some(),
                field_name_idx,
                field_offset: foffset,
                field_ty: fty,
                touched_exprs: Vec::new(),
                touched_stmts: Vec::new(),
            });

            self.scope_depth += 1;
            let mark = self.scopes.len();
            let prev_loop_mark = self.loop_local_mark;
            self.loop_local_mark = self.out.locals.len() as u32;
            self.loop_depth += 1;
            if let Some(flt) = filter {
                self.check_expr(flt, Some(TypeId::BOOL));
            }
            self.check_block(body, None);
            self.loop_depth -= 1;
            self.loop_local_mark = prev_loop_mark;
            self.scopes.truncate(mark);
            self.borrows.retain(|b| b.scope_depth < self.scope_depth);
            self.scope_depth -= 1;

            let active = self.fields_of_stack.pop().unwrap();
            let mut expr_overrides = Vec::with_capacity(active.touched_exprs.len());
            for eid in active.touched_exprs {
                let i = eid.0 as usize;
                let ov = FieldsOfExprOverride {
                    eid,
                    ty: self.out.expr_types[i],
                    local: self.out.expr_locals[i],
                    is_move: self.out.expr_moves.get(i).copied().unwrap_or(false),
                    const_val: self.out.expr_consts[i],
                    call: self.out.call_targets[i],
                    field: self.out.field_targets[i],
                };
                if let Some(prev) = expr_overrides.iter_mut().find(|e: &&mut FieldsOfExprOverride| e.eid == eid) {
                    *prev = ov;
                } else {
                    expr_overrides.push(ov);
                }
            }
            let mut stmt_overrides = Vec::with_capacity(active.touched_stmts.len());
            for tsid in active.touched_stmts {
                let loc = self.out.stmt_locals[tsid.0 as usize];
                if let Some(prev) = stmt_overrides.iter_mut().find(|(s, _)| *s == tsid) {
                    prev.1 = loc;
                } else {
                    stmt_overrides.push((tsid, loc));
                }
            }
            iterations.push(FieldsOfIter {
                field_idx: fi as u16,
                field_offset: foffset,
                field_ty: fty,
                expr_overrides,
                stmt_overrides,
            });
        }
        self.out.fields_of_plans[plan_idx as usize].iterations = iterations;
        true
    }

    fn is_explicit_option_expr(&self, eid: ExprId) -> bool {
        match self.ast.expr(eid).kind {
            ExprKind::Paren(inner) => self.is_explicit_option_expr(inner),
            ExprKind::Ident(sym) => self.interner.resolve_sym(sym) == "None",
            ExprKind::Field(base, field_sym) => {
                self.interner.resolve_sym(field_sym) == "None"
                    && matches!(
                        self.ast.expr(base).kind,
                        ExprKind::Ident(bs) if self.interner.resolve_sym(bs) == "Option"
                    )
            }
            ExprKind::Call { callee, .. } => match self.ast.expr(callee).kind {
                ExprKind::Ident(sym) => self.interner.resolve_sym(sym) == "Some",
                ExprKind::Field(base, field_sym) => {
                    self.interner.resolve_sym(field_sym) == "Some"
                        && matches!(
                            self.ast.expr(base).kind,
                            ExprKind::Ident(bs) if self.interner.resolve_sym(bs) == "Option"
                        )
                }
                _ => false,
            },
            ExprKind::If {
                then_stmts,
                else_stmts,
                ..
            } => {
                let tail_is_opt = |stmts: IdRange| -> bool {
                    if stmts.len == 0 {
                        return false;
                    }
                    let last = self.ast.stmt_ids[(stmts.start + stmts.len - 1) as usize];
                    matches!(
                        self.ast.stmt(last).kind,
                        StmtKind::Expr(e) if self.is_explicit_option_expr(e)
                    )
                };
                tail_is_opt(then_stmts) || tail_is_opt(else_stmts)
            }
            _ => false,
        }
    }

    fn check_with(
        &mut self,
        is_mut: bool,
        expr: ExprId,
        alias: Option<SymId>,
        body: IdRange,
        span: Span,
        expected: Option<TypeId>,
        alias_target: Result<ExprId, StmtId>,
    ) -> TypeId {
        self.scope_depth += 1;
        let mark = self.scopes.len();
        let mut saved_region_cp: Option<(LocalId, u32)> = None;
        let mut scope_exit_ret_ty: Option<TypeId> = None;
        let record_alias = |out: &mut TypedBody, alid: LocalId| match alias_target {
            Ok(eid) => out.with_expr_locals.push((eid, alid)),
            Err(sid) => out.stmt_locals[sid.0 as usize] = Some(alid),
        };
        if let Some((lid, field)) = self.resolve_place(expr) {
            // Form 1: Lexical borrow block (`stmt.with.modes`)
            self.check_not_moved(lid, span);
            let place_ty = self.check_expr(expr, None);
            if is_mut && !self.place_is_mutable(expr) {
                self.diags.error(
                    span,
                    "stmt.with.modes",
                    "cannot take `with mut` borrow of an immutable binding",
                );
            }
            self.check_borrow_conflict(lid, field, is_mut, span);
            // Lock the original place for `with [mut] x as a:` and immutable `with x:`.
            // For alias-less `with mut x:`, `x` itself is the exclusive handle inside the block.
            if alias.is_some() || !is_mut {
                self.push_borrow(lid, field, is_mut, self.ast.expr(expr).span);
            }
            if let Some(a) = alias {
                let alid = LocalId(self.out.locals.len() as u32);
                self.out.locals.push(LocalInfo {
                    name: a,
                    ty: place_ty,
                    is_mut,
                    is_param: false,
                    borrow_origin: BorrowOrigin::WithAlias,
                    needs_drop_flag: false,
                    slice_origin: None,
                    scope_depth: self.scope_depth as u32,
                    borrow_depth: self.scope_depth as u32,
                    span,
                });
                self.move_states.push(MoveState::Live);
                record_alias(self.out, alid);
                self.scopes.push((a, alid));
            }
        } else {
            // Form 2: Scoped container / `@scope_exit` call
            let prev_with_hdr = self.with_header_expr;
            self.with_header_expr = Some(expr);
            let ret_ty = self.check_expr(expr, None);
            self.with_header_expr = prev_with_hdr;
            let mut is_valid_scoped = ret_ty == TypeId::STR
                || matches!(self.tmeta(ret_ty).kind, TypeKind::Slice { .. })
                || matches!(
                    self.out.call_targets[expr.0 as usize],
                    ResolvedCall::RegionMethod {
                        op: RegionOp::Checkpoint,
                        ..
                    } | ResolvedCall::RingMethod {
                        op: RingOp::WriteSlice | RingOp::ReadSlice,
                        ..
                    } | ResolvedCall::TripleMethod {
                        op: TripleOp::Back | TripleOp::Front,
                        ..
                    }
                );
            let mut scope_root = expr;
            while let ResolvedCall::SetOverride { base_expr, .. }
            | ResolvedCall::SetSpreadOverride { base_expr, .. } =
                self.out.call_targets[scope_root.0 as usize]
            {
                scope_root = base_expr;
            }
            match self.out.call_targets[scope_root.0 as usize] {
                ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. }
                    if self.index.fns[fid.0 as usize].requires_with =>
                {
                    is_valid_scoped = true;
                }
                _ => {}
            }
            let fn_exit_opt = match self.out.call_targets[scope_root.0 as usize] {
                ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. } => {
                    self.index.fns[fid.0 as usize].scope_exit_fn
                }
                _ => None,
            };
            if let ExprKind::Call { callee, args, .. } = self.ast.expr(scope_root).kind {
                let recv_opt = match self.ast.expr(callee).kind {
                    ExprKind::Field(recv, _) => Some(recv),
                    _ => match self.out.call_targets[scope_root.0 as usize] {
                        ResolvedCall::DirectFn(fid)
                            if self.index.fns[fid.0 as usize].requires_with && args.len >= 1 =>
                        {
                            Some(self.ast.call_args[args.start as usize].expr)
                        }
                        _ => None,
                    },
                };
                if let Some(_recv) = recv_opt {
                    if let Some(exit_fn) = fn_exit_opt {
                        is_valid_scoped = true;
                        let exit_ret = self.index.fns[exit_fn.0 as usize].ret_ty;
                        if exit_ret != TypeId::VOID {
                            scope_exit_ret_ty = Some(exit_ret);
                        }
                    }
                }
            }
            if !is_valid_scoped && ret_ty != TypeId::ERROR {
                self.diags.error(
                    span,
                    "stmt.with.modes",
                    "`with` requires a borrowable place or a `@with` scoped container call",
                );
            }
            if let ResolvedCall::RegionMethod {
                recv,
                op: RegionOp::Checkpoint,
            } = self.out.call_targets[expr.0 as usize]
            {
                if let Some((rlid, _)) = self.resolve_place(recv) {
                    let loc = &mut self.out.locals[rlid.0 as usize];
                    saved_region_cp = Some((rlid, loc.borrow_depth));
                    loc.borrow_depth = loc.borrow_depth.max(self.scope_depth as u32);
                }
            }
            let allows_mut_alias = matches!(
                self.tmeta(ret_ty).kind,
                TypeKind::Slice { is_mut: true, .. }
            ) || matches!(
                self.out.call_targets[expr.0 as usize],
                ResolvedCall::RingMethod {
                    op: RingOp::WriteSlice,
                    ..
                } | ResolvedCall::TripleMethod {
                    op: TripleOp::Back,
                    ..
                }
            );
            if is_mut && !allows_mut_alias {
                self.diags.error(
                    span,
                    "stmt.with.modes",
                    "`mut` is not permitted on this scoped `with` expression",
                );
            }
            if let Some(a) = alias {
                let alid = LocalId(self.out.locals.len() as u32);
                self.out.locals.push(LocalInfo {
                    name: a,
                    ty: ret_ty,
                    is_mut: is_mut || allows_mut_alias,
                    is_param: false,
                    borrow_origin: BorrowOrigin::None,
                    needs_drop_flag: false,
                    slice_origin: None,
                    scope_depth: self.scope_depth as u32,
                    borrow_depth: self.scope_depth as u32,
                    span,
                });
                self.move_states.push(MoveState::Live);
                record_alias(self.out, alid);
                self.scopes.push((a, alid));
            }
        }
        let block_expected = if alias_target.is_err() || scope_exit_ret_ty.is_some() {
            None
        } else {
            expected
        };
        let block_ty = self.check_block(body, block_expected);
        if let Some((rlid, prev_depth)) = saved_region_cp {
            self.out.locals[rlid.0 as usize].borrow_depth = prev_depth;
        }
        self.scopes.truncate(mark);
        self.borrows.retain(|b| b.scope_depth < self.scope_depth);
        self.scope_depth -= 1;
        if block_ty == TypeId::NEVER {
            TypeId::NEVER
        } else if alias_target.is_err() {
            TypeId::VOID
        } else if let Some(exit_ret) = scope_exit_ret_ty {
            exit_ret
        } else {
            block_ty
        }
    }

    fn check_stmt(&mut self, sid: StmtId, expected_tail: Option<TypeId>) -> TypeId {
        if let Some(top) = self.fields_of_stack.last_mut() {
            top.touched_stmts.push(sid);
            self.out.stmt_locals[sid.0 as usize] = None;
        }
        let stmt = self.ast.stmt(sid);
        let span = stmt.span;
        if stmt.is_wrapping && self.index.profile == CompileProfile::Sandbox {
            self.diags.error(
                span,
                "expr.arith.overflow",
                "`@wrapping` is forbidden in the `sandbox` profile",
            );
        }
        let res = match &stmt.kind {
            StmtKind::VarDecl {
                is_mut,
                name,
                ty,
                init,
                ..
            } => {
                let borrow_mark = self.borrows.len();
                let annotated = ty.map(|tr| self.resolve_local_type_ref(tr));
                let init_ty = self.check_expr(*init, annotated);
                let is_view_init = annotated.is_some_and(|t| {
                    matches!(self.tmeta(t).kind, TypeKind::View(_))
                        && matches!(self.tmeta(init_ty).kind, TypeKind::Table(_) | TypeKind::View(_))
                });
                let is_borrow_coerce = annotated
                    .is_some_and(|t| self.is_borrow_slice_coercion(init_ty, t));
                if is_view_init {
                    // View projection borrows the table/view rather than moving it.
                } else if is_borrow_coerce {
                    self.register_borrow_coercion(*init, init_ty, annotated.unwrap(), span);
                } else {
                    self.consume_expr(*init);
                }
                let final_ty = match annotated {
                    Some(t) => {
                        if !self.call_arg_compatible(init_ty, t) {
                            let exp_s = self.fmt_ty(t);
                            let got_s = self.fmt_ty(init_ty);
                            self.diags.emit(
                                Diagnostic::error(
                                    span,
                                    format!("cannot initialize variable of type `{exp_s}` with `{got_s}`"),
                                )
                                .with_rule("types.prim.widening")
                                .with_primary_label(format!("expected `{exp_s}`, found `{got_s}`")),
                            );
                        }
                        t
                    }
                    None => {
                        if init_ty == TypeId::VOID {
                            self.diags.emit(
                                Diagnostic::error(
                                    span,
                                    "cannot bind variable to a `void` expression",
                                )
                                .with_rule("stmt.var.immutable")
                                .with_primary_label("expression evaluates to `void`"),
                            );
                            TypeId::ERROR
                        } else {
                            init_ty
                        }
                    }
                };
                if !self.tmeta(final_ty).is_copy {
                    self.has_non_copy = true;
                }
                // Binding a `view` over a `Table` locks only the projected columns for the lexical scope of the view.
                if let TypeKind::View(vm) = self.tmeta(final_ty).kind.clone() {
                    let view_mut = vm.has_mut();
                    let init_ty = self.out.expr_types[init.0 as usize];
                    if matches!(self.tmeta(init_ty).kind, TypeKind::Table(_)) {
                        if let Some((tbl_lid, tbl_field)) = self.resolve_place(*init) {
                            if view_mut && !self.place_is_mutable(*init) {
                                self.diags.error(
                                    span,
                                    "data.view.usage",
                                    "cannot borrow immutable table into `view` with `mut` columns",
                                );
                            }
                            for vcol in &vm.columns {
                                let mut fp = tbl_field;
                                for &seg in &vcol.path {
                                    fp = fp.push(seg);
                                }
                                self.check_borrow_conflict(tbl_lid, fp, vcol.is_mut, span);
                                self.push_borrow(tbl_lid, fp, vcol.is_mut, span);
                            }
                        }
                    }
                }
                let rowid_origin = self.expr_rowid_origin(*init);
                let (slice_origin, bdepth) = if self.local_type_contains_borrow(final_ty) {
                    self.infer_slice_provenance_with_borrows(*init, borrow_mark)
                } else {
                    self.borrows.truncate(borrow_mark);
                    (None, 0)
                };
                let lid = LocalId(self.out.locals.len() as u32);
                if let Some(tbl_lid) = rowid_origin {
                    self.rowid_origins.insert(lid, tbl_lid);
                }
                self.out.locals.push(LocalInfo {
                    name: *name,
                    ty: final_ty,
                    is_mut: *is_mut,
                    is_param: false,
                    borrow_origin: BorrowOrigin::None,
                    needs_drop_flag: false,
                    slice_origin,
                    scope_depth: self.scope_depth as u32,
                    borrow_depth: bdepth,
                    span,
                });
                self.move_states.push(MoveState::Live);
                self.out.stmt_locals[sid.0 as usize] = Some(lid);
                self.scopes.push((*name, lid));
                self.record_bounds_init(lid, *init);
                TypeId::VOID
            }
            StmtKind::Assign {
                op,
                target,
                value,
                is_stream,
            } => {
                if *is_stream && self.active_simd.is_none() {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`@stream` on an assignment is only valid inside a `simd loop` or `par simd loop`",
                    );
                }
                let target_expr = self.ast.expr(*target);
                // `stmt.var.shadowing`: plain `ident = expr` on undeclared ident creates immutable local.
                if *op == AssignOp::Assign {
                    if let ExprKind::Ident(sym) = target_expr.kind {
                        if self.lookup_local(sym).is_none() {
                            let borrow_mark = self.borrows.len();
                            let val_ty = self.check_expr(*value, None);
                            self.consume_expr(*value);
                            let val_ty = if val_ty == TypeId::VOID {
                                self.diags.emit(
                                    Diagnostic::error(
                                        span,
                                        "cannot bind variable to a `void` expression",
                                    )
                                    .with_rule("stmt.var.immutable")
                                    .with_primary_label("expression evaluates to `void`"),
                                );
                                TypeId::ERROR
                            } else {
                                val_ty
                            };
                            if !self.tmeta(val_ty).is_copy {
                                self.has_non_copy = true;
                            }
                            let (slice_origin, bdepth) = if self.local_type_contains_borrow(val_ty) {
                                self.infer_slice_provenance_with_borrows(*value, borrow_mark)
                            } else {
                                self.borrows.truncate(borrow_mark);
                                (None, 0)
                            };
                            let lid = LocalId(self.out.locals.len() as u32);
                            if let Some(tbl_lid) = self.expr_rowid_origin(*value) {
                                self.rowid_origins.insert(lid, tbl_lid);
                            }
                            self.out.locals.push(LocalInfo {
                                name: sym,
                                ty: val_ty,
                                is_mut: false,
                                is_param: false,
                                borrow_origin: BorrowOrigin::None,
                                needs_drop_flag: false,
                                slice_origin,
                                scope_depth: self.scope_depth as u32,
                                borrow_depth: bdepth,
                                span,
                            });
                            self.move_states.push(MoveState::Live);
                            self.out.expr_types[target.0 as usize] = val_ty;
                            self.out.expr_locals[target.0 as usize] = Some(lid);
                            self.out.stmt_locals[sid.0 as usize] = Some(lid);
                            self.scopes.push((sym, lid));
                            self.record_bounds_init(lid, *value);
                            return TypeId::VOID;
                        }
                    }
                }
                let lhs_ty = self.check_lvalue(*target, *op == AssignOp::Assign, span);
                let rhs_borrow_mark = self.borrows.len();
                let rhs_ty = self.check_expr(*value, Some(lhs_ty));
                if let ExprKind::Ident(_) = target_expr.kind
                    && let Some(lid) = self.out.expr_locals[target.0 as usize]
                {
                    if lid.0 < 64 {
                        self.nonzero_mask &= !(1u64 << lid.0);
                    }
                    if *op == AssignOp::Assign {
                        self.apply_bounds_from_expr(lid, *value, true);
                    } else {
                        self.invalidate_bounds_for(lid);
                    }
                }
                let has_op_compound = if *op != AssignOp::Assign {
                    if let (TypeKind::Struct(sm), Some(aop)) =
                        (&self.tmeta(lhs_ty).kind, assignop_to_attrop(*op))
                    {
                        sm.ops.iter().any(|b| {
                            !b.is_unary
                                && b.op == aop
                                && self.types_compatible(rhs_ty, b.rhs_ty)
                                && b.ret_ty == lhs_ty
                        })
                    } else {
                        false
                    }
                } else {
                    false
                };
                if !has_op_compound && !self.types_compatible(rhs_ty, lhs_ty) {
                    let lhs_s = self.fmt_ty(lhs_ty);
                    let rhs_s = self.fmt_ty(rhs_ty);
                    self.diags.emit(
                        Diagnostic::error(
                            span,
                            format!("cannot assign `{rhs_s}` to `{lhs_s}`"),
                        )
                        .with_rule("types.prim.widening")
                        .with_primary_label(format!("expected `{lhs_s}`, found `{rhs_s}`")),
                    );
                } else if !has_op_compound
                    && matches!(
                        op,
                        AssignOp::WrappingAddAssign
                            | AssignOp::WrappingSubAssign
                            | AssignOp::WrappingMulAssign
                            | AssignOp::SaturatingAddAssign
                            | AssignOp::SaturatingSubAssign
                            | AssignOp::SaturatingMulAssign
                    )
                {
                    let base = self.peel_distinct(lhs_ty);
                    let is_int_target = base.is_int()
                        || matches!(
                            &self.tmeta(base).kind,
                            TypeKind::Struct(sm) if sm.is_simd && sm.simd_lane.is_some_and(|l| l.is_int())
                        );
                    if !is_int_target {
                        self.diags.error(
                            span,
                            "expr.arith.overflow",
                            "wrapping/saturating compound assignment requires an integer or integer @simd target",
                        );
                    }
                }
                // Reassigning a moved local re-arms it (`mem.own.affine`).
                if *op == AssignOp::Assign {
                    self.consume_expr(*value);
                    if let ExprKind::Ident(_) = target_expr.kind {
                        if let Some(lid) = self.out.expr_locals[target.0 as usize] {
                            let prev_state = self.move_states[lid.0 as usize];
                            self.move_states[lid.0 as usize] = MoveState::Live;
                            if !self.tmeta(lhs_ty).is_copy
                                && (lid.0 < self.loop_local_mark
                                    || prev_state == MoveState::MaybeMoved)
                            {
                                self.out.locals[lid.0 as usize].needs_drop_flag = true;
                            }
                            if self.local_type_contains_borrow(lhs_ty) {
                                self.check_slice_assign_escape(lid, *value, rhs_borrow_mark, span);
                            }
                            self.out.stmt_locals[sid.0 as usize] = Some(lid);
                        }
                    } else if self.local_type_contains_borrow(lhs_ty) {
                        if let Some((lid, _)) = self.resolve_place(*target) {
                            self.check_slice_assign_escape(lid, *value, rhs_borrow_mark, span);
                        }
                    }
                } else if let Some(lid) = self.out.expr_locals[target.0 as usize] {
                    self.out.stmt_locals[sid.0 as usize] = Some(lid);
                }
                if !self.local_type_contains_borrow(lhs_ty) {
                    self.borrows.truncate(rhs_borrow_mark);
                }
                TypeId::VOID
            }
            StmtKind::MultiAssign { targets, values } => {
                let tlist: Vec<MultiTarget> = self.ast.multi_targets[targets.as_usize()].to_vec();
                let vlist: Vec<ExprId> = self.ast.expr_ids[values.as_usize()].to_vec();
                let rhs_borrow_mark = self.borrows.len();
                let mut rhs_types = Vec::new();
                if vlist.len() == 1 && tlist.len() > 1 {
                    let vt = self.check_expr(vlist[0], None);
                    self.consume_expr(vlist[0]);
                    if let TypeKind::Tuple(elems) = &self.tmeta(vt).kind {
                        rhs_types.extend_from_slice(elems);
                    } else {
                        self.diags.error(
                            span,
                            "items.fn.multi-return",
                            "multi-assign requires a tuple/multi-return expression",
                        );
                    }
                } else {
                    for (i, &ve) in vlist.iter().enumerate() {
                        let expected = tlist.get(i).and_then(|t| {
                            if t.is_wildcard {
                                None
                            } else if let Some(tr) = t.ty {
                                Some(self.resolve_local_type_ref(tr))
                            } else if !t.is_mut {
                                self.lookup_local(t.name)
                                    .map(|lid| self.out.locals[lid.0 as usize].ty)
                            } else {
                                None
                            }
                        });
                        rhs_types.push(self.check_expr(ve, expected));
                        self.consume_expr(ve);
                    }
                }
                if !rhs_types.is_empty() && rhs_types.len() != tlist.len() {
                    self.diags.error(
                        span,
                        "items.fn.multi-return",
                        format!(
                            "multi-assign arity mismatch: {} targets vs {} values",
                            tlist.len(),
                            rhs_types.len()
                        ),
                    );
                }
                for (i, t) in tlist.iter().enumerate() {
                    if t.is_wildcard {
                        continue;
                    }
                    let inferred = rhs_types.get(i).copied().unwrap_or(TypeId::ERROR);
                    if !t.is_mut && t.ty.is_none() {
                        if let Some(lid) = self.lookup_local(t.name) {
                            let info = self.out.locals[lid.0 as usize];
                            if !info.is_mut {
                                let lname = self.interner.resolve_sym(info.name).to_string();
                                self.diags.emit(
                                    Diagnostic::error(
                                        t.span,
                                        format!("cannot assign to immutable binding `{lname}`"),
                                    )
                                    .with_rule("stmt.var.immutable")
                                    .with_primary_label("cannot assign")
                                    .with_label(info.span, format!("`{lname}` declared immutable here"))
                                    .with_help(format!(
                                        "consider making this binding mutable: `mut {lname}`"
                                    )),
                                );
                            }
                            self.check_borrow_conflict(lid, FieldPath::EMPTY, true, t.span);
                            if self.track_accesses {
                                self.accesses.push((lid, FieldPath::EMPTY, 0, u64::MAX));
                            }
                            if !self.types_compatible(inferred, info.ty) {
                                let exp_s = self.fmt_ty(info.ty);
                                let got_s = self.fmt_ty(inferred);
                                self.diags.emit(
                                    Diagnostic::error(
                                        t.span,
                                        format!("cannot assign `{got_s}` to `{exp_s}`"),
                                    )
                                    .with_rule("types.prim.widening")
                                    .with_primary_label(format!("expected `{exp_s}`, found `{got_s}`"))
                                    .with_label(info.span, format!("variable has type `{exp_s}` here")),
                                );
                            }
                            let prev_state = self.move_states[lid.0 as usize];
                            self.move_states[lid.0 as usize] = MoveState::Live;
                            if !self.tmeta(info.ty).is_copy
                                && (lid.0 < self.loop_local_mark
                                    || prev_state == MoveState::MaybeMoved)
                            {
                                self.out.locals[lid.0 as usize].needs_drop_flag = true;
                            }
                            if self.local_type_contains_borrow(info.ty) {
                                let rhs_e = if vlist.len() == 1 && tlist.len() > 1 {
                                    vlist[0]
                                } else {
                                    vlist.get(i).copied().unwrap_or(vlist[0])
                                };
                                self.check_slice_assign_escape(lid, rhs_e, rhs_borrow_mark, t.span);
                            }
                            self.out.multi_target_locals[targets.start as usize + i] = Some(lid);
                            continue;
                        }
                    }
                    let final_ty =
                        t.ty.map(|tr| self.resolve_local_type_ref(tr))
                            .unwrap_or(inferred);
                    if !self.tmeta(final_ty).is_copy {
                        self.has_non_copy = true;
                    }
                    let (slice_origin, bdepth) = if self.local_type_contains_borrow(final_ty) && !vlist.is_empty() {
                        let rhs_e = if vlist.len() == 1 && tlist.len() > 1 {
                            vlist[0]
                        } else {
                            vlist.get(i).copied().unwrap_or(vlist[0])
                        };
                        self.infer_slice_provenance_with_borrows(rhs_e, rhs_borrow_mark)
                    } else {
                        (None, 0)
                    };
                    let lid = LocalId(self.out.locals.len() as u32);
                    self.out.locals.push(LocalInfo {
                        name: t.name,
                        ty: final_ty,
                        is_mut: t.is_mut,
                        is_param: false,
                        borrow_origin: BorrowOrigin::None,
                        needs_drop_flag: false,
                        slice_origin,
                        scope_depth: self.scope_depth as u32,
                        borrow_depth: bdepth,
                        span: t.span,
                    });
                    self.move_states.push(MoveState::Live);
                    self.out.multi_target_locals[targets.start as usize + i] = Some(lid);
                    self.scopes.push((t.name, lid));
                }
                TypeId::VOID
            }
            StmtKind::StructDestruct {
                pkg_alias,
                struct_name,
                targets,
                has_rest,
                value,
            } => {
                let rhs_borrow_mark = self.borrows.len();
                let val_ty = self.check_expr(*value, None);
                self.consume_expr(*value);
                if val_ty == TypeId::ERROR {
                    return TypeId::VOID;
                }
                let (actual_sym, drop_fn, n_fields) = {
                    let tm = self.tmeta(val_ty);
                    match &tm.kind {
                        TypeKind::Struct(sm) => (tm.name, sm.drop_fn, sm.fields.len()),
                        _ => {
                            let ty_s = self.fmt_ty(val_ty);
                            let given_short = self.interner.resolve_sym(*struct_name);
                            let msg = if let Some(pkg) = pkg_alias {
                                format!(
                                    "cannot destructure non-struct type `{ty_s}` as `{}.{given_short}`",
                                    self.interner.resolve_sym(*pkg)
                                )
                            } else {
                                format!(
                                    "cannot destructure non-struct type `{ty_s}` as `{given_short}`"
                                )
                            };
                            self.diags.error(span, "mem.own.affine", msg);
                            return TypeId::VOID;
                        }
                    }
                };
                let resolved_expected = if let Some(pkg) = pkg_alias {
                    self.index
                        .resolve_qualified_type(span.file, *pkg, *struct_name)
                } else {
                    self.index.resolve_type_in_file(span.file, *struct_name)
                };
                let name_matches = match resolved_expected {
                    Some(etid) => {
                        etid == val_ty || {
                            let given_short = self.interner.resolve_sym(*struct_name);
                            let actual_name = self.interner.resolve_sym(actual_sym);
                            actual_name
                                .strip_prefix(given_short)
                                .is_some_and(|rest| rest.starts_with('['))
                        }
                    }
                    None => false,
                };
                if !name_matches {
                    let given_short = self.interner.resolve_sym(*struct_name);
                    let actual_name = self.interner.resolve_sym(actual_sym);
                    let msg = if let Some(pkg) = pkg_alias {
                        format!(
                            "struct destructuring mismatch: expected `{}.{given_short}`, found `{actual_name}`",
                            self.interner.resolve_sym(*pkg)
                        )
                    } else {
                        format!(
                            "struct destructuring mismatch: expected `{given_short}`, found `{actual_name}`"
                        )
                    };
                    self.diags.error(span, "mem.own.affine", msg);
                    return TypeId::VOID;
                }
                if drop_fn.is_some() {
                    let actual_name = self.interner.resolve_sym(actual_sym);
                    self.diags.emit(
                        Diagnostic::error(
                            span,
                            format!(
                                "cannot destructure struct `{actual_name}` because it defines `@drop(...)`"
                            ),
                        )
                        .with_rule("mem.own.affine")
                        .with_primary_label("destructuring a `@drop` struct is not permitted")
                        .with_help("`@drop` destructors require all struct fields to remain intact"),
                    );
                    return TypeId::VOID;
                }
                let mut seen_mask = 0u64;
                let mut seen_extra: Vec<bool> = if n_fields > 64 {
                    vec![false; n_fields]
                } else {
                    Vec::new()
                };
                for (i, t) in self.ast.struct_targets[targets.as_usize()]
                    .iter()
                    .enumerate()
                {
                    let found = match &self.tmeta(val_ty).kind {
                        TypeKind::Struct(sm) => sm
                            .fields
                            .iter()
                            .enumerate()
                            .find(|(_, f)| f.name == t.field)
                            .map(|(fi, f)| (fi, f.ty)),
                        _ => None,
                    };
                    let Some((fi, fty)) = found else {
                        let actual_name = self.interner.resolve_sym(actual_sym);
                        let fname = self.interner.resolve_sym(t.field);
                        self.diags.error(
                            t.span,
                            "types.struct.field",
                            format!("struct `{actual_name}` has no field `{fname}`"),
                        );
                        continue;
                    };
                    let already_seen = if fi < 64 {
                        let bit = 1u64 << fi;
                        let was = (seen_mask & bit) != 0;
                        seen_mask |= bit;
                        was
                    } else {
                        let was = seen_extra[fi];
                        seen_extra[fi] = true;
                        was
                    };
                    if already_seen {
                        let fname = self.interner.resolve_sym(t.field);
                        self.diags.error(
                            t.span,
                            "types.struct.field",
                            format!("field `{fname}` specified more than once in destructuring"),
                        );
                        continue;
                    }
                    if t.is_wildcard {
                        continue;
                    }
                    if !self.tmeta(fty).is_copy {
                        self.has_non_copy = true;
                    }
                    let (slice_origin, bdepth) = if self.local_type_contains_borrow(fty) {
                        self.infer_slice_provenance_with_borrows(*value, rhs_borrow_mark)
                    } else {
                        (None, 0)
                    };
                    let lid = LocalId(self.out.locals.len() as u32);
                    self.out.locals.push(LocalInfo {
                        name: t.binding,
                        ty: fty,
                        is_mut: t.is_mut,
                        is_param: false,
                        borrow_origin: BorrowOrigin::None,
                        needs_drop_flag: false,
                        slice_origin,
                        scope_depth: self.scope_depth as u32,
                        borrow_depth: bdepth,
                        span: t.span,
                    });
                    self.move_states.push(MoveState::Live);
                    self.out.struct_target_locals[targets.start as usize + i] =
                        Some((lid, fi as u32));
                    self.scopes.push((t.binding, lid));
                }
                if !*has_rest {
                    let all_seen = if n_fields <= 64 {
                        let expected_mask = if n_fields == 64 {
                            u64::MAX
                        } else {
                            (1u64 << n_fields) - 1
                        };
                        seen_mask == expected_mask
                    } else {
                        seen_mask == u64::MAX && seen_extra[64..].iter().all(|&s| s)
                    };
                    if !all_seen {
                        let actual_name = self.interner.resolve_sym(actual_sym);
                        let missing: Vec<String> = match &self.tmeta(val_ty).kind {
                            TypeKind::Struct(sm) => sm
                                .fields
                                .iter()
                                .enumerate()
                                .filter(|&(fi, _)| {
                                    if fi < 64 {
                                        (seen_mask & (1u64 << fi)) == 0
                                    } else {
                                        !seen_extra[fi]
                                    }
                                })
                                .map(|(_, f)| format!("`{}`", self.interner.resolve_sym(f.name)))
                                .collect(),
                            _ => Vec::new(),
                        };
                        self.diags.emit(
                            Diagnostic::error(
                                span,
                                format!(
                                    "destructuring of `{actual_name}` does not cover field(s): {}",
                                    missing.join(", ")
                                ),
                            )
                            .with_rule("mem.own.affine")
                            .with_primary_label("missing fields")
                            .with_help(
                                "list all fields or add `..` to drop the remaining fields",
                            ),
                        );
                    }
                }
                TypeId::VOID
            }
            StmtKind::Return(vals) => {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`return` is forbidden inside `simd loop`",
                    );
                }
                let vstart = vals.start as usize;
                let vlen = vals.len as usize;
                if vlen == 0 {
                    if self.sig.ret_ty != TypeId::VOID {
                        self.diags.error(
                            span,
                            "items.fn.tail-return",
                            "missing return value in non-void function",
                        );
                    }
                } else if vlen == 1 {
                    let v0 = self.ast.expr_ids[vstart];
                    let t = self.check_expr(v0, Some(self.sig.ret_ty));
                    self.consume_expr(v0);
                    if !self.types_compatible(t, self.sig.ret_ty) {
                        let exp_s = self.fmt_ty(self.sig.ret_ty);
                        let got_s = self.fmt_ty(t);
                        self.diags.emit(
                            Diagnostic::error(
                                span,
                                format!("mismatched return type: expected `{exp_s}`, found `{got_s}`"),
                            )
                            .with_rule("items.fn.tail-return")
                            .with_primary_label(format!("expected `{exp_s}`, found `{got_s}`"))
                            .with_label(
                                self.sig.header_span,
                                format!("expected `{exp_s}` because of return type"),
                            ),
                        );
                    }
                    // Verify `from param_name` / `from (p1, p2, ...)` origin if declared, or static origin for `str`.
                    if !self.sig.origin_params.is_empty()
                        || self.local_type_contains_borrow(self.sig.ret_ty)
                    {
                        self.verify_slice_origin(v0, span);
                    }
                } else {
                    // Multi-return: `return e1, e2, ...`
                    let expected_elems = match &self.index.type_meta(self.sig.ret_ty).kind {
                        TypeKind::Tuple(es) => es.clone(),
                        _ => {
                            self.diags.error(
                                span,
                                "items.fn.multi-return",
                                "multi-value `return` in function without tuple return type",
                            );
                            Vec::new()
                        }
                    };
                    for i in 0..vlen {
                        let vid = self.ast.expr_ids[vstart + i];
                        let exp = expected_elems.get(i).copied();
                        let t = self.check_expr(vid, exp);
                        self.consume_expr(vid);
                        if let Some(et) = exp {
                            if !self.types_compatible(t, et) {
                                let exp_s = self.fmt_ty(et);
                                let got_s = self.fmt_ty(t);
                                self.diags.emit(
                                    Diagnostic::error(
                                        span,
                                        format!(
                                            "multi-return element {i} mismatch: expected `{exp_s}`, found `{got_s}`"
                                        ),
                                    )
                                    .with_rule("items.fn.multi-return")
                                    .with_label(
                                        self.sig.header_span,
                                        "return types declared here",
                                    ),
                                );
                            }
                        }
                        if (!self.sig.origin_params.is_empty()
                            || self.local_type_contains_borrow(self.sig.ret_ty))
                            && self.local_type_contains_borrow(t)
                        {
                            self.verify_slice_origin(vid, span);
                        }
                    }
                }
                TypeId::NEVER
            }
            StmtKind::LoopInfinite { body } => {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "nested loops are forbidden inside `simd loop`",
                    );
                }
                let prev_loop_mark = self.loop_local_mark;
                self.loop_local_mark = self.out.locals.len() as u32;
                self.push_loop_move_check(self.loop_local_mark);
                self.loop_depth += 1;
                self.check_block(*body, None);
                self.loop_depth -= 1;
                self.pop_loop_move_check(span);
                self.loop_local_mark = prev_loop_mark;
                TypeId::VOID
            }
            StmtKind::LoopCond { cond, body } => {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "nested loops are forbidden inside `simd loop`",
                    );
                }
                self.scope_depth += 1;
                let mark = self.scopes.len();
                let ct = self.check_cond_expr(*cond);
                if ct != TypeId::BOOL && ct != TypeId::ERROR {
                    self.diags.error(
                        self.ast.expr(*cond).span,
                        "stmt.loop.unified",
                        "loop condition must have type `bool`",
                    );
                }
                let prev_loop_mark = self.loop_local_mark;
                self.loop_local_mark = self.out.locals.len() as u32;
                let saved_bounds = self.save_bounds();
                // Loop-entry `< len` narrowing:
                // 1) `loop i < s.len:` is re-checked every iteration -> `(i, s)` valid at loop top.
                // 2) `loop lo < hi:` when `hi <= s.len` and body preserves `hi <= s.len` -> `(lo, s)` valid at loop top.
                let cb_mark = self.collect_lt_bounds_into_tmp(*cond, false);
                let cb_end = self.tmp_bounds.len();
                if cb_end > cb_mark {
                    // Filter `lo < hi` cases through `loop_preserves_le_len` for multi-iteration soundness.
                    let is_direct_len_cmp = matches!(
                        self.ast.expr(*cond).kind,
                        ExprKind::Binary(BinOp::Lt, _, r) if self.expr_seq_len_local(r).is_some()
                    ) || matches!(
                        self.ast.expr(*cond).kind,
                        ExprKind::Binary(BinOp::Gt, l, _) if self.expr_seq_len_local(l).is_some()
                    );
                    if is_direct_len_cmp {
                        for idx in cb_mark..cb_end {
                            let (i, s) = self.tmp_bounds[idx];
                            self.add_in_bounds(i, s);
                        }
                    } else if let ExprKind::Binary(op, l, r) = self.ast.expr(*cond).kind
                        && matches!(op, BinOp::Lt | BinOp::Gt)
                    {
                        let (lo_e, hi_e) = if op == BinOp::Lt { (l, r) } else { (r, l) };
                        if let (Some(lo_lid), Some(hi_lid)) = (
                            self.out.expr_locals[lo_e.0 as usize],
                            self.out.expr_locals[hi_e.0 as usize],
                        ) {
                            let lo_sym = self.out.locals[lo_lid.0 as usize].name;
                            let hi_sym = self.out.locals[hi_lid.0 as usize].name;
                            for idx in cb_mark..cb_end {
                                let (i, s) = self.tmp_bounds[idx];
                                let seq_sym = self.out.locals[s as usize].name;
                                if i == lo_lid.0 && self.loop_preserves_le_len(*body, lo_sym, hi_sym, seq_sym) {
                                    self.add_in_bounds(i, s);
                                }
                            }
                        }
                    }
                    self.tmp_bounds.truncate(cb_mark);
                }
                self.push_loop_move_check(self.loop_local_mark);
                self.loop_depth += 1;
                self.check_block(*body, None);
                self.loop_depth -= 1;
                self.pop_loop_move_check(span);
                self.pop_bounds(saved_bounds);
                // Invalidate any pre-loop bounds facts for locals mutated inside the loop body.
                self.invalidate_bounds_in_stmts(*body);
                self.loop_local_mark = prev_loop_mark;
                self.scopes.truncate(mark);
                self.scope_depth -= 1;
                TypeId::VOID
            }
            StmtKind::LoopFor {
                is_simd,
                var,
                extra_vars,
                iter,
                filter,
                body,
                ..
            } => {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "nested loops are forbidden inside `simd loop`",
                    );
                }
                // Static field unrolling: `loop field in fields_of(val_or_Type):` (`refl.unroll`).
                if self.try_check_fields_of_loop(sid, *is_simd, *var, *iter, *filter, *body, span) {
                    return TypeId::VOID;
                }
                let iter_borrow_mark = self.borrows.len();
                let mut is_str_lines = false;
                let mut is_str_chars = false;
                let mut is_mask_indices = false;
                if let ExprKind::Call { callee, args, .. } = self.ast.expr(*iter).kind {
                    if args.len == 0 {
                        if let ExprKind::Field(recv, sym) = self.ast.expr(callee).kind {
                            let mname = self.interner.resolve_sym(sym);
                            if mname == "lines" {
                                let rty = self.check_expr(recv, None);
                                if matches!(rty, TypeId::STR | TypeId::STRING) {
                                    is_str_lines = true;
                                    self.out.field_targets[iter.0 as usize] =
                                        ResolvedField::StrLines(recv);
                                    self.out.expr_types[iter.0 as usize] = TypeId::STR;
                                }
                            } else if mname == "chars" {
                                let rty = self.check_expr(recv, None);
                                if matches!(rty, TypeId::STR | TypeId::STRING) {
                                    is_str_chars = true;
                                    self.out.field_targets[iter.0 as usize] =
                                        ResolvedField::StrChars(recv);
                                    self.out.expr_types[iter.0 as usize] = TypeId::U32;
                                }
                            } else if mname == "indices" {
                                let rty = self.check_expr(recv, None);
                                if let TypeKind::Mask(lanes) = self.tmeta(rty).kind {
                                    is_mask_indices = true;
                                    self.out.field_targets[iter.0 as usize] =
                                        ResolvedField::MaskIndices { recv, lanes };
                                    self.out.expr_types[iter.0 as usize] = TypeId::U32;
                                }
                            }
                        }
                    }
                }
                let iter_ty = if is_str_lines {
                    TypeId::STR
                } else if is_str_chars || is_mask_indices {
                    TypeId::U32
                } else {
                    self.check_zip_iter(*iter, *is_simd, span)
                        .unwrap_or_else(|| self.check_expr(*iter, None))
                };
                let is_table_rows = matches!(
                    self.out.field_targets[iter.0 as usize],
                    ResolvedField::TableRows
                        | ResolvedField::TableRowSlice
                        | ResolvedField::ZipIter
                );
                let is_slice = matches!(self.tmeta(iter_ty).kind, TypeKind::Slice { .. });
                let is_range = matches!(self.ast.expr(*iter).kind, ExprKind::Binary(BinOp::Range, ..));
                if *is_simd && !is_table_rows && !is_slice && !is_range {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`simd loop` must iterate over `Table.rows`, `view.rows`, row sub-ranges, or `0..n`",
                    );
                }
                let elem_ty = if is_str_lines {
                    TypeId::STR
                } else if is_str_chars || is_mask_indices {
                    TypeId::U32
                } else {
                    match self.tmeta(iter_ty).kind.clone() {
                        TypeKind::Slice { elem, .. }
                        | TypeKind::Array { elem, .. }
                        | TypeKind::Vec(elem) => elem,
                        TypeKind::ColMask { owner_ty, is_view } => {
                            if !is_view {
                                if let TypeKind::Table(tm) = &self.tmeta(owner_ty).kind {
                                    let row_ty = tm.row_ty;
                                    self.intern_local_row_id(row_ty)
                                } else {
                                    TypeId::U64
                                }
                            } else {
                                TypeId::U64
                            }
                        }
                        _ => {
                            if let ExprKind::Binary(BinOp::Range, l, r) = self.ast.expr(*iter).kind {
                                if self.is_local_nonzero(r) {
                                    self.out.mark_nonzero(r);
                                }
                                self.out.expr_types[l.0 as usize]
                            } else if is_table_rows {
                                TypeId::U32
                            } else {
                                TypeId::I32
                            }
                        }
                    }
                };
                self.scope_depth += 1;
                let mark = self.scopes.len();
                let extra_slice: Vec<SymId> = self.ast.loop_vars
                    [extra_vars.start as usize..(extra_vars.start + extra_vars.len) as usize]
                    .to_vec();
                let (first_var_ty, extra_var_tys): (TypeId, Vec<TypeId>) =
                    if !extra_slice.is_empty() {
                        let expected_arity = 1 + extra_slice.len();
                        match self.tmeta(elem_ty).kind.clone() {
                            TypeKind::Tuple(elems) if elems.len() == expected_arity => {
                                (elems[0], elems[1..].to_vec())
                            }
                            TypeKind::Tuple(elems) => {
                                self.diags.error(
                                    span,
                                    "stmt.loop.unified",
                                    format!(
                                        "loop destructuring binds {expected_arity} variables, but element tuple has {} elements",
                                        elems.len()
                                    ),
                                );
                                (TypeId::ERROR, vec![TypeId::ERROR; extra_slice.len()])
                            }
                            _ => {
                                let es = self.fmt_ty(elem_ty);
                                self.diags.error(
                                    span,
                                    "stmt.loop.unified",
                                    format!(
                                        "cannot destructure {expected_arity} loop variables from non-tuple element type `{es}`"
                                    ),
                                );
                                (TypeId::ERROR, vec![TypeId::ERROR; extra_slice.len()])
                            }
                        }
                    } else {
                        (elem_ty, Vec::new())
                    };
                if !self.tmeta(first_var_ty).is_copy {
                    self.has_non_copy = true;
                }
                let (loop_slice_origin, loop_borrow_depth) =
                    if let ResolvedField::StrLines(recv) = self.out.field_targets[iter.0 as usize] {
                        self.infer_slice_provenance_with_borrows(recv, iter_borrow_mark)
                    } else if self.local_type_contains_borrow(first_var_ty) {
                        self.infer_slice_provenance_with_borrows(*iter, iter_borrow_mark)
                    } else {
                        (None, self.scope_depth as u32)
                    };
                let lid = LocalId(self.out.locals.len() as u32);
                self.out.locals.push(LocalInfo {
                    name: *var,
                    ty: first_var_ty,
                    is_mut: false,
                    is_param: false,
                    borrow_origin: if !self.tmeta(first_var_ty).is_copy {
                        BorrowOrigin::LoopItem
                    } else {
                        BorrowOrigin::None
                    },
                    needs_drop_flag: false,
                    slice_origin: loop_slice_origin,
                    scope_depth: self.scope_depth as u32,
                    borrow_depth: loop_borrow_depth,
                    span,
                });
                self.move_states.push(MoveState::Live);
                self.out.stmt_locals[sid.0 as usize] = Some(lid);
                if self.interner.resolve_sym(*var) != "_" {
                    self.scopes.push((*var, lid));
                }
                for (v_extra, v_ty) in extra_slice.into_iter().zip(extra_var_tys.into_iter()) {
                    let lid_extra = LocalId(self.out.locals.len() as u32);
                    self.out.locals.push(LocalInfo {
                        name: v_extra,
                        ty: v_ty,
                        is_mut: false,
                        is_param: false,
                        borrow_origin: if !self.tmeta(v_ty).is_copy {
                            BorrowOrigin::LoopItem
                        } else {
                            BorrowOrigin::None
                        },
                        needs_drop_flag: false,
                        slice_origin: None,
                        scope_depth: self.scope_depth as u32,
                        borrow_depth: self.scope_depth as u32,
                        span,
                    });
                    self.move_states.push(MoveState::Live);
                    if self.interner.resolve_sym(v_extra) != "_" {
                        self.scopes.push((v_extra, lid_extra));
                    }
                }
                // Lock iterated Vec/Array/Slice against structural mutation during iteration (`mem.borrow.aliasing`).
                if matches!(
                    self.tmeta(iter_ty).kind,
                    TypeKind::Vec(_) | TypeKind::Array { .. } | TypeKind::Slice { .. }
                ) {
                    if let Some((ilid, ifield)) = self.resolve_place(*iter) {
                        self.check_borrow_conflict(ilid, ifield, false, self.ast.expr(*iter).span);
                        self.push_borrow(ilid, ifield, false, self.ast.expr(*iter).span);
                    }
                }
                let prev_simd = if *is_simd {
                    self.simd_loop_depth += 1;
                    self.begin_simd_plan(lid, *iter, iter_ty, false, &[])
                } else {
                    None
                };
                if let Some(flt) = filter {
                    self.check_expr(*flt, Some(TypeId::BOOL));
                }
                let prev_loop_mark = self.loop_local_mark;
                self.loop_local_mark = self.out.locals.len() as u32;
                self.push_loop_move_check(self.loop_local_mark);
                self.loop_depth += 1;
                self.check_block(*body, None);
                self.loop_depth -= 1;
                self.pop_loop_move_check(span);
                self.loop_local_mark = prev_loop_mark;
                if *is_simd {
                    self.simd_loop_depth -= 1;
                    self.finish_simd_plan(sid, prev_simd);
                }
                self.scopes.truncate(mark);
                self.borrows.truncate(iter_borrow_mark);
                self.scope_depth -= 1;
                TypeId::VOID
            }
            StmtKind::With {
                is_mut,
                expr,
                alias,
                body,
            } => self.check_with(
                *is_mut,
                *expr,
                *alias,
                *body,
                span,
                None,
                Err(sid),
            ),
            StmtKind::Unsafe { body } => {
                if self.sig.gpu_stage.is_some() {
                    self.diags.error(
                        span,
                        "gpu.restrictions",
                        "`unsafe:` blocks are forbidden inside `@gpu` functions",
                    );
                }
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`unsafe:` blocks are forbidden inside `simd loop`",
                    );
                }
                if self.index.profile == CompileProfile::Sandbox
                    && !self.index.is_std_file(span.file)
                {
                    self.diags.error(
                        span,
                        "ffi.profiles",
                        "`unsafe:` blocks are forbidden in the `sandbox` profile",
                    );
                }
                self.unsafe_depth += 1;
                let block_ty = self.check_block(*body, expected_tail);
                self.unsafe_depth -= 1;
                block_ty
            }
            StmtKind::Profile { body, .. } => {
                let block_ty = self.check_block(*body, None);
                if block_ty == TypeId::NEVER {
                    TypeId::NEVER
                } else {
                    TypeId::VOID
                }
            }
            StmtKind::Defer(e) => {
                if self.sig.gpu_stage.is_some() {
                    self.diags.error(
                        span,
                        "gpu.restrictions",
                        "`defer` is forbidden inside `@gpu` functions",
                    );
                }
                self.check_expr(*e, None);
                self.lock_defer_expr_locals(*e, span);
                TypeId::VOID
            }
            StmtKind::Parallel { body } => {
                // `conc.parallel.safety`: check column/place hazards across branches.
                self.check_parallel_hazards(*body);
                TypeId::VOID
            }
            StmtKind::ParLoop {
                is_simd,
                index_var,
                var_mut,
                var,
                iter,
                filter,
                reductions,
                body,
                ..
            } => {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "nested loops are forbidden inside `simd loop`",
                    );
                }
                if *is_simd && index_var.is_some() {
                    self.diags.error(
                        span,
                        "conc.parloop.disjoint",
                        "`par simd loop` requires a single loop target, not a 2D tuple",
                    );
                }
                // ParLoop does not support str.lines(); keep standard iter check
                let iter_ty = self
                    .check_zip_iter(*iter, *is_simd, span)
                    .unwrap_or_else(|| self.check_expr(*iter, None));
                let is_table_rows = matches!(
                    self.out.field_targets[iter.0 as usize],
                    ResolvedField::TableRows
                        | ResolvedField::TableRowSlice
                        | ResolvedField::ZipIter
                );
                let is_slice = matches!(self.tmeta(iter_ty).kind, TypeKind::Slice { .. });
                let is_range = matches!(self.ast.expr(*iter).kind, ExprKind::Binary(BinOp::Range, ..));
                if *is_simd && !is_table_rows && !is_slice && !is_range {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`par simd loop` must iterate over `Table.rows`, `view.rows`, row sub-ranges, `zip(...)`, or a slice",
                    );
                }
                let elem_ty = if let ResolvedCall::RowsMut { elem_ty: row_elem, .. } =
                    self.out.call_targets[iter.0 as usize]
                {
                    self.intern_local_slice(row_elem, true)
                } else {
                    match self.tmeta(iter_ty).kind {
                        TypeKind::Slice { elem, is_mut } => {
                            if *var_mut && !is_mut {
                                self.diags.error(
                                    span,
                                    "conc.parloop.disjoint",
                                    "`par loop mut elem in slice` requires a `mut [T]` slice",
                                );
                            }
                            elem
                        }
                        _ => {
                            if let ExprKind::Binary(BinOp::Range, l, _) = self.ast.expr(*iter).kind {
                                self.out.expr_types[l.0 as usize]
                            } else if is_table_rows {
                                TypeId::U32
                            } else {
                                TypeId::I32
                            }
                        }
                    }
                };
                // Collect declared reduction and `collect` locals (`conc.parloop.reduce`, `conc.parloop.collect`).
                let mut red_locals: Vec<LocalId> = Vec::new();
                let mut red_ops: Vec<(LocalId, ReduceOp)> = Vec::new();
                let mut collect_locals: Vec<LocalId> = Vec::new();
                for red in &self.ast.reductions[reductions.as_usize()] {
                    if let Some(rlid) = self.lookup_local(red.var) {
                        let is_mut = self.out.locals[rlid.0 as usize].is_mut;
                        let rty = self.out.locals[rlid.0 as usize].ty;
                        if red.op == ReduceOp::Collect {
                            if !is_mut {
                                self.diags.error(
                                    red.span,
                                    "conc.parloop.collect",
                                    "`collect` target variable must be declared `mut`",
                                );
                            }
                            if !matches!(self.tmeta(rty).kind, TypeKind::Vec(_) | TypeKind::Table(_))
                                && rty != TypeId::ERROR
                            {
                                self.diags.error(
                                    red.span,
                                    "conc.parloop.collect",
                                    "`collect` target must be a `Vec[T]` or `Table[T]`",
                                );
                            }
                            collect_locals.push(rlid);
                        } else {
                            if !is_mut {
                                self.diags.error(
                                    red.span,
                                    "conc.parloop.reduce",
                                    "reduction target variable must be declared `mut`",
                                );
                            }
                            red_locals.push(rlid);
                            red_ops.push((rlid, red.op));
                        }
                    } else {
                        self.diags.error(
                            red.span,
                            "conc.parloop.reduce",
                            "unknown reduction variable",
                        );
                    }
                }
                if *is_simd && !collect_locals.is_empty() {
                    self.diags.error(
                        span,
                        "conc.parloop.collect",
                        "`with collect(...)` is not supported on `par simd loop`; use `par loop` instead",
                    );
                }
                let outer_local_limit = self.out.locals.len() as u32;
                self.scope_depth += 1;
                let mark = self.scopes.len();
                if let Some(iv) = index_var {
                    let ilid = LocalId(self.out.locals.len() as u32);
                    self.out.locals.push(LocalInfo {
                        name: *iv,
                        ty: TypeId::U64,
                        is_mut: false,
                        is_param: false,
                        borrow_origin: BorrowOrigin::None,
                        needs_drop_flag: false,
                        slice_origin: None,
                        scope_depth: self.scope_depth as u32,
                        borrow_depth: 0,
                        span,
                    });
                    self.move_states.push(MoveState::Live);
                    self.out.par_loop_index_locals.push((sid, ilid));
                    self.scopes.push((*iv, ilid));
                }
                let vlid = LocalId(self.out.locals.len() as u32);
                self.out.locals.push(LocalInfo {
                    name: *var,
                    ty: elem_ty,
                    is_mut: *var_mut,
                    is_param: false,
                    borrow_origin: if !self.tmeta(elem_ty).is_copy {
                        BorrowOrigin::LoopItem
                    } else {
                        BorrowOrigin::None
                    },
                    needs_drop_flag: false,
                    slice_origin: None,
                    scope_depth: self.scope_depth as u32,
                    borrow_depth: self.scope_depth as u32,
                    span,
                });
                self.move_states.push(MoveState::Live);
                self.out.stmt_locals[sid.0 as usize] = Some(vlid);
                self.scopes.push((*var, vlid));
                let prev_simd = if *is_simd && collect_locals.is_empty() {
                    self.simd_loop_depth += 1;
                    self.begin_simd_plan(vlid, *iter, iter_ty, true, &red_locals)
                } else {
                    None
                };
                if let Some(f) = filter {
                    self.check_expr(*f, Some(TypeId::BOOL));
                }
                let prev_loop_mark = self.loop_local_mark;
                self.loop_local_mark = outer_local_limit;
                self.push_loop_move_check(outer_local_limit);
                self.check_block(*body, None);
                self.pop_loop_move_check(span);
                self.loop_local_mark = prev_loop_mark;
                if *is_simd && collect_locals.is_empty() {
                    self.simd_loop_depth -= 1;
                    self.finish_simd_plan(sid, prev_simd);
                }
                if !collect_locals.is_empty() {
                    self.check_collect_uses_stmts(*body, &collect_locals);
                }
                // `conc.parloop.disjoint` & `conc.parloop.reduce`: recursively check outer `mut`
                // mutations and enforce matching associative operations on reduction targets.
                self.check_par_loop_mutations(*body, outer_local_limit, &red_ops, &collect_locals);
                self.scopes.truncate(mark);
                self.scope_depth -= 1;
                TypeId::VOID
            }
            StmtKind::Break | StmtKind::Continue => {
                if self.loop_depth == 0 {
                    self.diags.error(
                        span,
                        "stmt.loop.unified",
                        "`break`/`continue` outside of loop",
                    );
                }
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`break`/`continue` are forbidden inside `simd loop`",
                    );
                }
                if matches!(stmt.kind, StmtKind::Continue) {
                    self.check_continue_moves(span);
                }
                TypeId::NEVER
            }
            StmtKind::Expr(e) => {
                let borrow_mark = self.borrows.len();
                let ety = self.check_expr(*e, expected_tail);
                if expected_tail.is_none() || !self.local_type_contains_borrow(ety) {
                    self.borrows.truncate(borrow_mark);
                }
                ety
            }
        };
        if self.active_simd.is_some() {
            self.record_simd_stmt(sid);
        }
        res
    }

    /// Computes `(read_mask, write_mask)` for a `Table[T]` coerced to a `ViewMeta` (`data.view.usage`).
    fn view_table_masks(&self, tbl_ty: TypeId, view_ty: TypeId) -> (u64, u64) {
        let (TypeKind::Table(tm), TypeKind::View(vm)) =
            (&self.tmeta(tbl_ty).kind, &self.tmeta(view_ty).kind)
        else {
            return (0, 0);
        };
        let mut rm = 0u64;
        let mut wm = 0u64;
        for vcol in &vm.columns {
            if let Some(ci) = tm.cols.iter().position(|c| c.path == vcol.path) {
                let bit = 1u64 << (ci & 63);
                rm |= bit;
                if vcol.is_mut {
                    wm |= bit;
                }
            }
        }
        (rm, wm)
    }

    /// Single-pass hazard checking for `parallel:` (compile-time error on conflict).
    /// Reuses `self.accesses` populated directly while `check_stmt` runs—zero second AST walk!
    fn check_parallel_hazards(&mut self, body: IdRange) {
        let stmts = body.as_usize();
        let prev_track = self.track_accesses;
        self.track_accesses = true;
        let base = self.accesses.len();
        for i in 0..stmts.len() {
            let sid = self.ast.stmt_ids[stmts.start + i];
            let stmt_start = self.accesses.len();
            self.check_stmt(sid, None);
            let stmt_end = self.accesses.len();
            let mut conflict = false;
            'chk: for p in base..stmt_start {
                let (la, fa, ra, wa) = self.accesses[p];
                for c in stmt_start..stmt_end {
                    let (lb, fb, rb, wb) = self.accesses[c];
                    if la == lb && !fa.is_disjoint(fb) && ((wa & (rb | wb)) | (wb & ra)) != 0 {
                        conflict = true;
                        break 'chk;
                    }
                }
            }
            if conflict {
                self.diags.error(
                    self.ast.stmt(sid).span,
                    "conc.parallel.safety",
                    "data hazard between parallel branches on the same table or mutable binding",
                );
            }
        }
        self.track_accesses = prev_track;
        if !prev_track {
            self.accesses.truncate(base);
        }
    }

    fn check_lvalue(&mut self, target: ExprId, is_plain_assign: bool, span: Span) -> TypeId {
        // Plain reassignment to a moved `mut` local (`f = new_val`) re-initializes it (`mem.own.affine`).
        if is_plain_assign {
            if let ExprKind::Ident(sym) = self.ast.expr(target).kind {
                if let Some(lid) = self.lookup_local(sym) {
                    let info = self.out.locals[lid.0 as usize];
                    self.out.expr_types[target.0 as usize] = info.ty;
                    self.out.expr_locals[target.0 as usize] = Some(lid);
                    if !info.is_mut {
                        let lname = self.interner.resolve_sym(info.name).to_string();
                        self.diags.emit(
                            Diagnostic::error(
                                span,
                                format!("cannot assign to immutable binding `{lname}`"),
                            )
                            .with_rule("stmt.var.immutable")
                            .with_primary_label("cannot assign")
                            .with_label(info.span, format!("`{lname}` declared immutable here"))
                            .with_help(format!(
                                "consider making this binding mutable: `mut {lname}`"
                            )),
                        );
                    }
                    self.check_borrow_conflict(lid, FieldPath::EMPTY, true, span);
                    if self.track_accesses {
                        self.accesses.push((lid, FieldPath::EMPTY, 0, u64::MAX));
                    }
                    return info.ty;
                }
            }
        }
        let lhs_ty = self.check_expr(target, None);
        // Reject non-place assignment targets such as `enemies.get(0) = ...` or `1 + 2 = 3`.
        let mut unwrap_target = target;
        while let ExprKind::Paren(inner) = self.ast.expr(unwrap_target).kind {
            unwrap_target = inner;
        }
        let is_assignable_kind = match self.ast.expr(unwrap_target).kind {
            ExprKind::Ident(_) | ExprKind::Field(_, _) | ExprKind::Index(_, _) => true,
            _ => false,
        };
        if !is_assignable_kind && lhs_ty != TypeId::ERROR {
            let tspan = self.ast.expr(target).span;
            let mut diag = Diagnostic::error(tspan, "cannot assign to this expression")
                .with_rule("stmt.assign.lvalue")
                .with_primary_label("cannot assign to a temporary value");
            if matches!(self.ast.expr(unwrap_target).kind, ExprKind::Call { .. }) {
                diag = diag.with_help(
                    "function and method calls return values by copy; assign to a variable, struct field, or indexed column/element instead",
                );
            }
            self.diags.emit(diag);
            return TypeId::ERROR;
        }
        if let ExprKind::Field(_, _) = self.ast.expr(target).kind {
            if let ResolvedField::Swizzle { lanes, perm, .. } =
                self.out.field_targets[target.0 as usize]
            {
                let mut seen = [false; 4];
                for &idx in &perm[..lanes as usize] {
                    if seen[idx as usize] {
                        self.diags.error(
                            span,
                            "types.struct.swizzle",
                            "write swizzle cannot repeat a lane",
                        );
                        break;
                    }
                    seen[idx as usize] = true;
                }
            }
        }
        // Check per-column `mut` permission on `view` column writes (`data.view.usage`)
        // and upgrade the column access entry from read to write when tracking hazards.
        let mut is_view_col_write = false;
        let mut is_col_write = false;
        if let ExprKind::Index(col_expr, _) = self.ast.expr(target).kind {
            match self.out.field_targets[col_expr.0 as usize] {
                ResolvedField::ViewCol {
                    col_idx, is_mut, ..
                } => {
                    is_view_col_write = true;
                    is_col_write = true;
                    if !is_mut {
                        self.diags.error(
                            span,
                            "data.view.usage",
                            "cannot write to read-only column in `view` (declare field with `mut`)",
                        );
                    }
                    if self.track_accesses {
                        if let Some(last) = self.accesses.last_mut() {
                            let bit = 1u64 << (col_idx & 63);
                            if is_plain_assign {
                                last.2 &= !bit;
                            }
                            last.3 |= bit;
                        }
                    }
                }
                ResolvedField::TableColGroup {
                    is_view,
                    col_start,
                    col_count,
                    is_mut,
                    ..
                } => {
                    is_view_col_write = is_view;
                    is_col_write = true;
                    if is_view && !is_mut {
                        self.diags.error(
                            span,
                            "data.view.usage",
                            "cannot write to read-only column in `view` (declare field with `mut`)",
                        );
                    }
                    if self.track_accesses {
                        if let Some(last) = self.accesses.last_mut() {
                            let mut mask = 0u64;
                            for k in 0..col_count {
                                mask |= 1u64 << ((col_start + k) & 63);
                            }
                            if is_plain_assign {
                                last.2 &= !mask;
                            }
                            last.3 |= mask;
                        }
                    }
                }
                ResolvedField::TableCol { col_idx, .. } => {
                    is_col_write = true;
                    let bit = 1u64 << (col_idx & 63);
                    if self.track_accesses {
                        if let Some(last) = self.accesses.last_mut() {
                            if is_plain_assign {
                                last.2 &= !bit;
                            }
                            last.3 |= bit;
                        }
                    }
                }
                _ => {}
            }
        }
        // Check slice mutability on `s[i] = v` (`types.slice`) and GPU device mutability (`gpu.types.ptrs`).
        let mut is_gpu_rw_write = false;
        let mut is_mut_slice_write = false;
        if let ExprKind::Index(base, _) = self.ast.expr(target).kind {
            let bty = self.out.expr_types[base.0 as usize];
            match self.tmeta(bty).kind {
                TypeKind::Slice { is_mut: false, .. } => {
                    self.diags.error(
                        span,
                        "types.slice",
                        "cannot mutate elements through an immutable slice `[T]` (requires `mut [T]`)",
                    );
                }
                TypeKind::Slice { is_mut: true, .. } => {
                    is_mut_slice_write = true;
                }
                TypeKind::GpuPtr { is_rw: false, .. }
                | TypeKind::GpuSlice { is_rw: false, .. } => {
                    self.diags.error(
                        span,
                        "gpu.types.ptrs",
                        "cannot write through read-only GPU device memory (requires `GpuRw[T]` or `GpuSliceRw[T]`)",
                    );
                }
                TypeKind::GpuPtr { is_rw: true, .. }
                | TypeKind::GpuSlice { is_rw: true, .. } => {
                    is_gpu_rw_write = true;
                }
                _ => {}
            }
        }
        if let Some((lid, field)) = self.resolve_place(target) {
            if !is_view_col_write
                && !is_gpu_rw_write
                && !is_mut_slice_write
                && !self.out.locals[lid.0 as usize].is_mut
            {
                let loc = self.out.locals[lid.0 as usize];
                let lname = self.interner.resolve_sym(loc.name).to_string();
                self.diags.emit(
                    Diagnostic::error(
                        span,
                        format!("cannot assign to immutable binding `{lname}`"),
                    )
                    .with_rule("stmt.var.immutable")
                    .with_primary_label("cannot assign")
                    .with_label(loc.span, format!("`{lname}` declared immutable here"))
                    .with_help(format!(
                        "consider making this binding mutable: `mut {lname}`"
                    )),
                );
            }
            if !is_plain_assign {
                self.check_not_moved(lid, span);
            }
            self.check_borrow_conflict(lid, field, true, span);
            if self.track_accesses && !is_col_write {
                self.accesses.push((
                    lid,
                    field,
                    if is_plain_assign { 0 } else { u64::MAX },
                    u64::MAX,
                ));
            }
        }
        lhs_ty
    }

    fn verify_slice_origin(&mut self, eid: ExprId, span: Span) {
        let mut allowed_mask = 0u64;
        for &p in &self.sig.origin_params {
            if p < 64 {
                allowed_mask |= 1u64 << p;
            }
        }
        match self.infer_slice_provenance(eid).0 {
            Some(mask) if (mask & !allowed_mask) == 0 => {}
            _ => {
                self.diags.error(
                    span,
                    "mem.borrow.origin",
                    "returned borrow does not originate from the declared `from` parameter(s)",
                );
            }
        }
    }

    #[inline]
    fn local_borrow_presence(&self, ty: TypeId) -> BorrowPresence {
        if let Some(&v) = self.index.borrow_presence.get(ty.0 as usize) {
            return BorrowPresence::from_u8(v);
        }
        type_borrow_presence_with(ty, false, &self.index.borrow_presence, &|t| self.tmeta(t))
    }

    #[inline]
    fn local_type_contains_borrow(&self, ty: TypeId) -> bool {
        self.local_borrow_presence(ty) != BorrowPresence::None
    }

    fn type_owns_buffer(&self, ty: TypeId) -> bool {
        match &self.tmeta(ty).kind {
            TypeKind::Vec(_)
            | TypeKind::Array { .. }
            | TypeKind::String
            | TypeKind::Table(_)
            | TypeKind::Region => true,
            TypeKind::Struct(sm) => sm.fields.iter().any(|f| self.type_owns_buffer(f.ty)),
            TypeKind::Tuple(es) => es.iter().any(|&e| self.type_owns_buffer(e)),
            TypeKind::Distinct { underlying, .. } if *underlying != TypeId::ERROR => {
                self.type_owns_buffer(*underlying)
            }
            _ => false,
        }
    }

    /// Argument and typed-binding compatibility: extends `types_compatible` with zero-copy
    /// `Vec[T]` -> `[T]` / `mut [T]` slice coercion (kept lexically borrow-checked so
    /// temporaries and local returns cannot produce dangling slices).
    fn call_arg_compatible(&self, src: TypeId, dst: TypeId) -> bool {
        if self.types_compatible(src, dst) {
            return true;
        }
        matches!(
            (&self.tmeta(src).kind, &self.tmeta(dst).kind),
            (TypeKind::Vec(e1), TypeKind::Slice { elem: e2, .. }) if self.types_exact_eq(*e1, *e2)
        )
    }

    fn is_borrow_slice_coercion(&self, src: TypeId, dst: TypeId) -> bool {
        if src == TypeId::STRING && dst == TypeId::STR {
            return true;
        }
        matches!(
            (&self.tmeta(src).kind, &self.tmeta(dst).kind),
            (
                TypeKind::Vec(e1) | TypeKind::Array { elem: e1, .. },
                TypeKind::Slice { elem: e2, .. }
            ) if self.types_exact_eq(*e1, *e2)
        )
    }

    fn register_borrow_coercion(
        &mut self,
        expr: ExprId,
        src_ty: TypeId,
        dst_ty: TypeId,
        span: Span,
    ) {
        let want_mut = matches!(self.tmeta(dst_ty).kind, TypeKind::Slice { is_mut: true, .. });
        if let Some((lid, field)) = self.resolve_place(expr) {
            if want_mut && !self.place_is_mutable(expr) {
                let (rule, what) = if matches!(self.tmeta(src_ty).kind, TypeKind::Vec(_)) {
                    ("types.vec", "`Vec`")
                } else {
                    ("types.array.ops", "array")
                };
                self.diags.error(
                    span,
                    rule,
                    format!("cannot implicitly borrow immutable {what} as `mut [T]`"),
                );
            }
            self.check_borrow_conflict(lid, field, want_mut, span);
            self.push_borrow(lid, field, want_mut, span);
        } else if matches!(self.tmeta(src_ty).kind, TypeKind::Vec(_) | TypeKind::String) {
            self.diags.error(
                span,
                "mem.borrow.origin",
                "cannot borrow temporary owned buffer as slice; bind it to a variable first",
            );
        }
    }

    fn block_tail_expr(&self, stmts: IdRange) -> Option<ExprId> {
        if stmts.len == 0 {
            return None;
        }
        let last_sid = self.ast.stmt_ids[(stmts.start + stmts.len - 1) as usize];
        match self.ast.stmt(last_sid).kind {
            StmtKind::Expr(e) => Some(e),
            _ => None,
        }
    }

    #[inline]
    fn merge_provenance(a: (Option<u64>, u32), b: (Option<u64>, u32)) -> (Option<u64>, u32) {
        (a.0.zip(b.0).map(|(m1, m2)| m1 | m2), a.1.max(b.1))
    }

    fn infer_block_slice_provenance(&self, stmts: IdRange) -> (Option<u64>, u32) {
        if stmts.len == 0 {
            return (Some(0), 0);
        }
        let last_sid = self.ast.stmt_ids[(stmts.start + stmts.len - 1) as usize];
        match self.ast.stmt(last_sid).kind {
            StmtKind::Expr(e) => self.infer_slice_provenance(e),
            // Diverging statements (`return`, `break`, `continue`) don't yield a value to this branch.
            StmtKind::Return(_) | StmtKind::Break | StmtKind::Continue => (Some(0), 0),
            _ => (None, 0),
        }
    }

    /// Computes `(origin_param_mask, deepest_borrowed_scope_depth)` in a single AST pass.
    fn infer_slice_provenance(&self, eid: ExprId) -> (Option<u64>, u32) {
        if self.out.expr_consts[eid.0 as usize].is_some() {
            return (Some(0), 0);
        }
        match self.ast.expr(eid).kind {
            // String literals have static storage duration and outlive all lexical scopes.
            ExprKind::Str(_) => (Some(0), 0),
            ExprKind::Ident(sym) => {
                if matches!(
                    self.out.field_targets[eid.0 as usize],
                    ResolvedField::OptionNone(_) | ResolvedField::EnumUnitVariant { .. }
                ) {
                    return (Some(0), 0);
                }
                let Some(lid) = self.lookup_local(sym) else {
                    return (None, 0);
                };
                let loc = self.out.locals[lid.0 as usize];
                let depth = if self.local_type_contains_borrow(loc.ty) {
                    loc.borrow_depth
                } else if loc.ty == TypeId::REGION {
                    loc.scope_depth.max(loc.borrow_depth)
                } else {
                    loc.scope_depth
                };
                (loc.slice_origin, depth)
            }
            ExprKind::Field(inner, _) => {
                if matches!(
                    self.out.field_targets[eid.0 as usize],
                    ResolvedField::OptionNone(_) | ResolvedField::EnumUnitVariant { .. }
                ) {
                    (Some(0), 0)
                } else {
                    self.infer_slice_provenance(inner)
                }
            }
            ExprKind::Tuple(elems) | ExprKind::ArrayLit(elems) => {
                let mut acc = (Some(0u64), 0u32);
                for &e in &self.ast.expr_ids[elems.as_usize()] {
                    if self.local_type_contains_borrow(self.out.expr_types[e.0 as usize]) {
                        acc = Self::merge_provenance(acc, self.infer_slice_provenance(e));
                    }
                }
                acc
            }
            ExprKind::Paren(inner)
            | ExprKind::Index(inner, _)
            | ExprKind::Try(inner) => self.infer_slice_provenance(inner),
            ExprKind::Coalesce(inner, fb) => Self::merge_provenance(
                self.infer_slice_provenance(inner),
                self.infer_slice_provenance(fb),
            ),
            ExprKind::CoalesceBlock(inner, stmts) => Self::merge_provenance(
                self.infer_slice_provenance(inner),
                self.infer_block_slice_provenance(stmts),
            ),
            ExprKind::Unsafe { body } => self.infer_block_slice_provenance(body),
            ExprKind::With { body, .. } => self.infer_block_slice_provenance(body),
            ExprKind::If {
                then_stmts,
                else_stmts,
                ..
            } => Self::merge_provenance(
                self.infer_block_slice_provenance(then_stmts),
                self.infer_block_slice_provenance(else_stmts),
            ),
            ExprKind::Match { arms, .. } => {
                let mut acc = (Some(0u64), 0u32);
                for arm in &self.ast.match_arms[arms.as_usize()] {
                    acc = Self::merge_provenance(acc, self.infer_block_slice_provenance(arm.body));
                }
                acc
            }
            ExprKind::Call { args, spread, .. } => {
                let arg_list = &self.ast.call_args[args.as_usize()];
                match self.out.call_targets[eid.0 as usize] {
                    ResolvedCall::SliceFromRawParts { .. } => (Some(0), 0),
                    ResolvedCall::StructInit(_) | ResolvedCall::EnumInit { .. } => {
                        let mut acc = (Some(0u64), 0u32);
                        for a in arg_list {
                            let aty = self.out.expr_types[a.expr.0 as usize];
                            if self.local_type_contains_borrow(aty) {
                                acc = Self::merge_provenance(acc, self.infer_slice_provenance(a.expr));
                            }
                        }
                        if let Some(StructSpread::Base(base_e)) = spread {
                            let bty = self.out.expr_types[base_e.0 as usize];
                            if self.local_type_contains_borrow(bty) {
                                acc = Self::merge_provenance(acc, self.infer_slice_provenance(base_e));
                            }
                        }
                        acc
                    }
                    ResolvedCall::DirectFn(fid) => {
                        let tsig = &self.index.fns[fid.0 as usize];
                        if tsig.origin_params.is_empty() {
                            return if !tsig.is_extern
                                && self.local_type_contains_borrow(tsig.ret_ty)
                            {
                                (Some(0), 0)
                            } else {
                                (None, 0)
                            };
                        }
                        let mut acc = (Some(0u64), 0u32);
                        for &pidx in &tsig.origin_params {
                            let p = arg_list
                                .get(pidx as usize)
                                .map_or((None, 0), |a| self.infer_slice_provenance(a.expr));
                            acc = Self::merge_provenance(acc, p);
                        }
                        acc
                    }
                    ResolvedCall::UfcsFn { fid, receiver } => {
                        let tsig = &self.index.fns[fid.0 as usize];
                        if tsig.origin_params.is_empty() {
                            return if !tsig.is_extern
                                && self.local_type_contains_borrow(tsig.ret_ty)
                            {
                                (Some(0), 0)
                            } else {
                                (None, 0)
                            };
                        }
                        let mut acc = (Some(0u64), 0u32);
                        for &pidx in &tsig.origin_params {
                            let ae = if pidx == 0 {
                                Some(receiver)
                            } else {
                                arg_list.get((pidx - 1) as usize).map(|a| a.expr)
                            };
                            let p = ae.map_or((None, 0), |e| self.infer_slice_provenance(e));
                            acc = Self::merge_provenance(acc, p);
                        }
                        acc
                    }
                    ResolvedCall::ArrayAsSlice { recv, .. }
                    | ResolvedCall::VecMethod { recv, .. }
                    | ResolvedCall::StringMethod { recv, .. }
                    | ResolvedCall::RegionMethod { recv, .. }
                    | ResolvedCall::SliceMethod { recv, .. }
                    | ResolvedCall::TableMethod {
                        recv,
                        op: TableOp::Row | TableOp::RowAssert,
                        ..
                    } => self.infer_slice_provenance(recv),
                    ResolvedCall::TableColAsSlice { col_expr, .. } => {
                        self.infer_slice_provenance(col_expr)
                    }
                    ResolvedCall::OptionSome(_)
                    | ResolvedCall::ResultOk(_)
                    | ResolvedCall::ResultErr(_) => arg_list.first().map_or((Some(0), 0), |a| {
                        let aty = self.out.expr_types[a.expr.0 as usize];
                        if self.local_type_contains_borrow(aty) {
                            self.infer_slice_provenance(a.expr)
                        } else {
                            (Some(0), 0)
                        }
                    }),
                    ResolvedCall::ContainerInit(cty) => {
                        if self.local_type_contains_borrow(cty) {
                            (Some(0), 0)
                        } else {
                            (None, 0)
                        }
                    }
                    _ => (None, 0),
                }
            }
            _ => (None, 0),
        }
    }

    fn infer_slice_provenance_with_borrows(
        &self,
        eid: ExprId,
        borrow_mark: usize,
    ) -> (Option<u64>, u32) {
        let (origin, mut depth) = self.infer_slice_provenance(eid);
        if borrow_mark < self.borrows.len() {
            for b in &self.borrows[borrow_mark..] {
                depth = depth.max(self.out.locals[b.local.0 as usize].scope_depth);
            }
        }
        (origin, depth)
    }

    fn check_slice_assign_escape(
        &mut self,
        target_lid: LocalId,
        rhs_expr: ExprId,
        rhs_borrow_mark: usize,
        span: Span,
    ) {
        let target_loc = self.out.locals[target_lid.0 as usize];
        let target_depth = target_loc.scope_depth;
        let (new_orig, rhs_depth) =
            self.infer_slice_provenance_with_borrows(rhs_expr, rhs_borrow_mark);
        let is_mut_param_place = target_loc.is_mut
            && (target_loc.borrow_origin == BorrowOrigin::Param
                || (target_loc.borrow_origin == BorrowOrigin::WithAlias
                    && target_loc.slice_origin.is_some_and(|m| m != 0)));
        if is_mut_param_place {
            let same_param_or_static = match (new_orig, target_loc.slice_origin) {
                (Some(0), _) => rhs_depth == 0,
                (Some(m), Some(tm)) => rhs_depth == 0 && (m & !tm) == 0,
                _ => false,
            };
            if !same_param_or_static {
                self.diags.error(
                    span,
                    "mem.borrow.origin",
                    "cannot store borrowed value in `mut` parameter without a lifetime link",
                );
            }
        } else if rhs_depth > target_depth {
            self.diags.error(
                span,
                "mem.borrow.origin",
                "borrowed slice does not live long enough to be assigned to outer binding",
            );
        } else if (target_depth as usize) < self.scope_depth {
            for b in &mut self.borrows[rhs_borrow_mark..] {
                b.scope_depth = b.scope_depth.min(target_depth as usize);
            }
        }
        let loc = &mut self.out.locals[target_lid.0 as usize];
        loc.borrow_depth = loc.borrow_depth.max(rhs_depth);
        loc.slice_origin = match (loc.slice_origin, new_orig) {
            (_, None) => None,
            (Some(old), Some(m)) if self.scope_depth > (loc.scope_depth as usize) => Some(old | m),
            (_, Some(m)) => Some(m),
        };
    }

    fn check_container_store_borrow(
        &mut self,
        recv: ExprId,
        val_expr: ExprId,
        val_ty: TypeId,
        val_borrow_mark: usize,
        span: Span,
    ) {
        if self.local_type_contains_borrow(val_ty) {
            if let Some((lid, _)) = self.resolve_place(recv) {
                self.check_slice_assign_escape(lid, val_expr, val_borrow_mark, span);
            }
        }
    }

    fn check_expr(&mut self, eid: ExprId, expected: Option<TypeId>) -> TypeId {
        if let Some(top) = self.fields_of_stack.last_mut() {
            top.touched_exprs.push(eid);
            let idx = eid.0 as usize;
            self.out.expr_locals[idx] = None;
            self.out.expr_consts[idx] = None;
            self.out.expr_fn_refs[idx] = None;
            self.out.call_targets[idx] = ResolvedCall::None;
            self.out.field_targets[idx] = ResolvedField::None;
            if let Some(m) = self.out.expr_moves.get_mut(idx) {
                *m = false;
            }
        }
        let expr = self.ast.expr(eid);
        let span = expr.span;
        let ty = match &expr.kind {
            ExprKind::Int(val) => match expected {
                Some(t) if t.is_numeric() => t,
                _ => {
                    if *val >= i32::MIN as i128 && *val <= i32::MAX as i128 {
                        TypeId::I32
                    } else {
                        TypeId::I64
                    }
                }
            },
            ExprKind::Float(_) => match expected {
                Some(TypeId::F32) => TypeId::F32,
                _ => TypeId::F64,
            },
            ExprKind::Bool(_) => TypeId::BOOL,
            ExprKind::Byte(_) => TypeId::U8,
            ExprKind::Str(_) => TypeId::STR,
            ExprKind::Ident(sym) => {
                let cur_file = self.sig.header_span.file;
                if self.fields_of_stack.iter().rev().any(|f| f.var_sym == *sym) {
                    self.diags.error(
                        span,
                        "refl.unroll",
                        "`fields_of` loop variable can only be accessed via `.name`, `.offset`, or `.value`",
                    );
                    TypeId::ERROR
                } else if let Some(lid) = self.lookup_local(*sym) {
                    self.check_not_moved(lid, span);
                    self.out.expr_locals[eid.0 as usize] = Some(lid);
                    let lty = self.out.locals[lid.0 as usize].ty;
                    if self.track_accesses
                        && !matches!(self.tmeta(lty).kind, TypeKind::Table(_) | TypeKind::View(_))
                    {
                        self.accesses.push((lid, FieldPath::EMPTY, u64::MAX, 0));
                    }
                    lty
                } else if self.interner.resolve_sym(*sym) == "None" {
                    let ty = expected.unwrap_or(TypeId::ERROR);
                    self.out.field_targets[eid.0 as usize] =
                        ResolvedField::EnumUnitVariant { enum_ty: ty, tag: 0 };
                    ty
                } else if let Some((cty, cval)) = self.index.resolve_const_in_file(cur_file, *sym) {
                    self.out.expr_consts[eid.0 as usize] = Some(cval);
                    cty
                } else if let Some(tid) = self.index.resolve_type_in_file(cur_file, *sym) {
                    tid
                } else if self.index.resolve_import(cur_file, *sym).is_some() {
                    TypeId::VOID
                } else if let Some(fid) = self.index.resolve_fn_in_file(cur_file, *sym) {
                    self.out.expr_fn_refs[eid.0 as usize] = Some(fid);
                    self.out.used_fns.push(fid);
                    self.fn_ptr_type_for_fn(fid, span)
                } else {
                    let ident_name = self.interner.resolve_sym(*sym).to_string();
                    let mut diag = Diagnostic::error(
                        span,
                        format!("cannot find value `{ident_name}` in this scope"),
                    )
                    .with_rule("sema.resolve")
                    .with_primary_label("not found in this scope");
                    let candidates = self
                        .scopes
                        .iter()
                        .map(|&(s, _)| self.interner.resolve_sym(s))
                        .chain(
                            self.index
                                .consts
                                .keys()
                                .map(|&s| self.index.interner.resolve(s)),
                        );
                    if let Some(best) = find_best_match(&ident_name, candidates) {
                        diag = diag.with_help(format!(
                            "a local or constant with a similar name exists: `{best}`"
                        ));
                    }
                    self.diags.emit(diag);
                    TypeId::ERROR
                }
            }
            ExprKind::Unary(op, inner) => {
                let it = self.check_expr(*inner, expected);
                if let TypeKind::Struct(sm) = &self.tmeta(it).kind {
                    let want = match op {
                        UnOp::Neg => Some(AttrOp::Sub),
                        UnOp::BitNot => Some(AttrOp::BitNot),
                        UnOp::Not => None,
                    };
                    if let Some(aop) = want {
                        if let Some(b) = sm.ops.iter().find(|b| b.is_unary && b.op == aop) {
                            let fid = b.fn_id;
                            let rty = b.ret_ty;
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::DirectFn(fid);
                            self.out.used_fns.push(fid);
                            return rty;
                        }
                    }
                }
                match op {
                    UnOp::Neg => it,
                    UnOp::Not => {
                        if matches!(self.tmeta(it).kind, TypeKind::ColMask { .. }) {
                            it
                        } else {
                            TypeId::BOOL
                        }
                    }
                    UnOp::BitNot => it,
                }
            }
            ExprKind::Binary(BinOp::Range, l, r) => {
                if matches!(self.ast.expr(*l).kind, ExprKind::Int(_)) {
                    let rt = self.check_expr(*r, None);
                    if rt.is_int() {
                        self.check_expr(*l, Some(rt));
                        return rt;
                    }
                }
                let lt = self.check_expr(*l, None);
                self.check_expr(*r, Some(lt));
                lt
            }
            ExprKind::Binary(op, lhs, rhs) => {
                self.check_binary(eid, *op, *lhs, *rhs, expected, span)
            }
            ExprKind::SliceRange { lo, hi } => {
                if let Some(l) = lo {
                    self.check_expr(*l, Some(TypeId::U64));
                }
                if let Some(r) = hi {
                    self.check_expr(*r, Some(TypeId::U64));
                }
                self.diags.error(
                    span,
                    "types.slice.ops",
                    "open-ended range `..` is only valid inside slice indexing `[...]`",
                );
                TypeId::ERROR
            }
            ExprKind::Field(base, field_sym) => {
                let saved_simd = self.active_simd.take();
                let acc_mark = self.accesses.len();
                let res = self.check_field(eid, *base, *field_sym, expected, span);
                if self.track_accesses {
                    if let Some((lid, fpath)) = self.resolve_place(eid) {
                        if self.accesses.len() > acc_mark
                            && self.accesses[acc_mark].0 == lid
                            && !matches!(self.ast.expr(*base).kind, ExprKind::Index(..))
                        {
                            self.accesses.truncate(acc_mark);
                            if !matches!(
                                self.tmeta(res).kind,
                                TypeKind::Table(_) | TypeKind::View(_)
                            ) && !matches!(
                                self.out.field_targets[eid.0 as usize],
                                ResolvedField::TableCol { .. }
                                    | ResolvedField::ViewCol { .. }
                                    | ResolvedField::TableColGroup { .. }
                                    | ResolvedField::TableRows
                            ) {
                                self.accesses.push((lid, fpath, u64::MAX, 0));
                            }
                        }
                    }
                }
                self.active_simd = saved_simd;
                res
            }
            ExprKind::Paren(inner) => self.check_expr(*inner, expected),
            ExprKind::GenericInit { type_ref, method: _, args } => {
                let tid = self.resolve_local_type_ref(*type_ref);
                if let TypeKind::Soa { elem, len } = self.tmeta(tid).kind {
                    if self.sig.gpu_stage.is_some() {
                        self.diags.error(
                            span,
                            "gpu.types.math",
                            "`Soa[T, N]` is CPU-only and forbidden inside `@gpu` functions",
                        );
                    }
                    let astart = args.start as usize;
                    let alen = args.len as usize;
                    if alen != 1 {
                        self.diags.error(
                            span,
                            "types.simd.soa",
                            "`Soa[T, N].load(slice)` expects exactly 1 argument",
                        );
                    } else {
                        let a = self.ast.call_args[astart];
                        let at = self.check_expr(a.expr, None);
                        let ok = at == TypeId::ERROR
                            || matches!(
                                self.tmeta(at).kind,
                                TypeKind::Slice { elem: e, .. }
                                    | TypeKind::Array { elem: e, .. }
                                    | TypeKind::Vec(e)
                                    if self.types_exact_eq(e, elem)
                            );
                        if !ok {
                            let es = self.fmt_ty(elem);
                            self.diags.error(
                                a.span,
                                "types.simd.soa",
                                format!("`Soa[{es}, {len}].load(...)` expects a `[{es}]` slice or array"),
                            );
                        }
                    }
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::SoaLoad {
                        soa_ty: tid,
                        elem_ty: elem,
                        len,
                    };
                    return tid;
                }
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "allocations are forbidden inside `simd loop`",
                    );
                }
                if self.sig.gpu_stage.is_some() {
                    self.diags.error(
                        span,
                        "gpu.restrictions",
                        "heap container allocation is forbidden inside `@gpu` functions",
                    );
                }
                let astart = args.start as usize;
                let alen = args.len as usize;
                let atomic_elem = if let TypeKind::Atomic(elem) = self.tmeta(tid).kind {
                    Some(elem)
                } else {
                    None
                };
                let mut arg_tys = Vec::with_capacity(alen);
                for i in 0..alen {
                    let a = self.ast.call_args[astart + i];
                    let exp = if i == 0 { atomic_elem } else { None };
                    arg_tys.push(self.check_expr(a.expr, exp));
                }
                if let TypeKind::Tuple(ref elems) = self.tmeta(tid).kind.clone() {
                    if elems.len() == 2 {
                        if let TypeKind::RingTx(elem_ty) = self.tmeta(elems[0]).kind {
                            if alen != 1 {
                                self.diags.error(
                                    span,
                                    "conc.ring.init",
                                    "`RingBuffer[T](cap: N)` expects exactly 1 capacity argument",
                                );
                            } else if arg_tys[0] != TypeId::ERROR && !arg_tys[0].is_int() {
                                let gs = self.fmt_ty(arg_tys[0]);
                                self.diags.error(
                                    self.ast.call_args[astart].span,
                                    "conc.ring.init",
                                    format!("`RingBuffer` capacity must be an integer, got `{gs}`"),
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::RingBufferInit {
                                elem_ty,
                                tuple_ty: tid,
                            };
                            self.out.expr_types[eid.0 as usize] = tid;
                            return tid;
                        }
                        if let TypeKind::TripleWriter(container_ty) = self.tmeta(elems[0]).kind {
                            if alen > 1 {
                                self.diags.error(
                                    span,
                                    "conc.triple.init",
                                    "`TripleBuffer[C]()` takes 0 arguments (or 1 optional initial capacity for `Table[T]`)",
                                );
                            } else if alen == 1 && arg_tys[0] != TypeId::ERROR && !arg_tys[0].is_int() {
                                let gs = self.fmt_ty(arg_tys[0]);
                                self.diags.error(
                                    self.ast.call_args[astart].span,
                                    "conc.triple.init",
                                    format!("`TripleBuffer` capacity must be an integer, got `{gs}`"),
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::TripleBufferInit {
                                container_ty,
                                tuple_ty: tid,
                            };
                            self.out.expr_types[eid.0 as usize] = tid;
                            return tid;
                        }
                    }
                }
                if let TypeKind::Atomic(elem) = self.tmeta(tid).kind {
                    if alen != 1 {
                        self.diags.error(
                            span,
                            "conc.atomic.init",
                            "`Atomic[T](init)` expects exactly 1 initial value argument",
                        );
                    } else {
                        let init_ty = arg_tys[0];
                        if init_ty != TypeId::ERROR
                            && elem != TypeId::ERROR
                            && !self.types_compatible(init_ty, elem)
                        {
                            let es = self.fmt_ty(elem);
                            let gs = self.fmt_ty(init_ty);
                            self.diags.error(
                                self.ast.call_args[astart].span,
                                "conc.atomic.init",
                                format!("`Atomic[{es}]` initial value expects `{es}`, got `{gs}`"),
                            );
                        }
                    }
                }
                if let TypeKind::GpuBuffer(elem) = self.tmeta(tid).kind.clone() {
                    if alen != 2 {
                        self.diags.error(
                            span,
                            "gpu.types.ptrs",
                            "`GpuBuffer[T](gpu, len_or_data)` expects 2 arguments: `(gpu, count)` or `(gpu, data)`",
                        );
                    } else {
                        let data_ty = arg_tys[1];
                        let ok_data = data_ty == TypeId::ERROR
                            || data_ty.is_int()
                            || match self.tmeta(data_ty).kind {
                                TypeKind::Slice { elem: e, .. }
                                | TypeKind::Array { elem: e, .. }
                                | TypeKind::Vec(e) => self.types_compatible(e, elem),
                                _ => false,
                            };
                        if !ok_data {
                            self.diags.error(
                                span,
                                "gpu.types.ptrs",
                                "`GpuBuffer[T]` second argument must be an element count (integer) or `[T]` / `[T, N]` / `Vec[T]`",
                            );
                        }
                    }
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::ContainerInit(tid);
                tid
            }
            ExprKind::Index(base, idx) => {
                let saved_simd = self.active_simd.take();
                let bty = self.check_expr(*base, None);
                // Table / View column indexing: `t.col[i]` or `v.col[i]`!
                let res = match self.out.field_targets[base.0 as usize] {
                    ResolvedField::TableRows => {
                        if let ExprKind::Binary(BinOp::Range, lo, hi) = self.ast.expr(*idx).kind {
                            self.check_expr(lo, Some(TypeId::U32));
                            self.check_expr(hi, Some(TypeId::U32));
                            self.out.field_targets[eid.0 as usize] = ResolvedField::TableRowSlice;
                            TypeId::U32
                        } else {
                            self.check_expr(*idx, None);
                            self.diags.error(
                                span,
                                "data.table.access",
                                "`.rows` can only be sliced with a range `start..end`",
                            );
                            TypeId::ERROR
                        }
                    }
                    ResolvedField::TableColGroup {
                        root_expr,
                        struct_ty,
                        col_start,
                        col_count,
                        ..
                    } => {
                        let it = self.check_expr(*idx, None);
                        if !it.is_int() && it != TypeId::ERROR && !matches!(self.tmeta(it).kind, TypeKind::RowId(_)) {
                            self.diags.error(
                                span,
                                "data.table.access",
                                "table column index must be an integer or `RowId[T]`",
                            );
                        }
                        if struct_ty == TypeId::ERROR {
                            self.diags.error(
                                span,
                                "data.view.usage",
                                "cannot index partial column group; access its leaf columns directly",
                            );
                            return TypeId::ERROR;
                        }
                        if self.track_accesses {
                            if let Some((lid, fpath)) = self.resolve_place(root_expr) {
                                let mut mask = 0u64;
                                for k in 0..col_count {
                                    mask |= 1u64 << ((col_start + k) & 63);
                                }
                                self.accesses.push((lid, fpath, mask, 0));
                            }
                        }
                        struct_ty
                    }
                    ResolvedField::TableCol {
                        col_idx, col_ty, ..
                    }
                    | ResolvedField::ViewCol {
                        col_idx, col_ty, ..
                    } => {
                        let is_view = matches!(
                            self.out.field_targets[base.0 as usize],
                            ResolvedField::ViewCol { .. }
                        );
                        if let Some((lo_e, hi_e)) = self.ast.as_slice_range(*idx) {
                            if let Some(l) = lo_e {
                                self.check_expr(l, Some(TypeId::U64));
                            }
                            if let Some(r) = hi_e {
                                self.check_expr(r, Some(TypeId::U64));
                            }
                            if !is_view {
                                if let Some((lid, field)) = self.resolve_place(*base) {
                                    self.check_borrow_conflict(lid, field, false, span);
                                    self.push_borrow(lid, field, false, span);
                                    if self.track_accesses {
                                        self.accesses
                                            .push((lid, field, 1u64 << (col_idx & 63), 0));
                                    }
                                }
                            } else if self.track_accesses {
                                if let ExprKind::Field(tbl_base, _) = self.ast.expr(*base).kind {
                                    if let Some((lid, fpath)) = self.resolve_place(tbl_base) {
                                        self.accesses
                                            .push((lid, fpath, 1u64 << (col_idx & 63), 0));
                                    }
                                }
                            }
                            self.intern_local_slice(col_ty, false)
                        } else {
                            let it = self.check_expr(*idx, None);
                            if let TypeKind::RowId(row_ty) = self.tmeta(it).kind {
                                if let ExprKind::Field(tbl_base, _) = self.ast.expr(*base).kind {
                                    let tbl_ty = self.out.expr_types[tbl_base.0 as usize];
                                    if let TypeKind::Table(tm) = &self.tmeta(tbl_ty).kind
                                        && tm.row_ty != row_ty
                                    {
                                        self.diags.error(
                                            span,
                                            "data.table.rowid",
                                            "`RowId[T]` row type does not match this table",
                                        );
                                    } else if let Some(origin_tbl) = self.expr_rowid_origin(*idx)
                                        && let Some((cur_tbl, _)) = self.resolve_place(tbl_base)
                                        && origin_tbl != cur_tbl
                                    {
                                        self.diags.error(
                                            span,
                                            "data.table.rowid",
                                            "`RowId[T]` belongs to a different table binding",
                                        );
                                    }
                                }
                            } else if !it.is_int() && it != TypeId::ERROR {
                                self.diags.error(
                                    span,
                                    "data.table.access",
                                    "table column index must be an integer or `RowId[T]`",
                                );
                            }
                            if self.simd_loop_depth > 0
                                && matches!(self.ast.expr(*idx).kind, ExprKind::Index(..))
                            {
                                self.diags.error(
                                    span,
                                    "data.simd-loop",
                                    "indirect indexing (gather/scatter) is forbidden inside `simd loop`",
                                );
                            }
                            if self.track_accesses {
                                if let ExprKind::Field(tbl_base, _) = self.ast.expr(*base).kind {
                                    if let Some((lid, fpath)) = self.resolve_place(tbl_base) {
                                        self.accesses.push((lid, fpath, 1u64 << (col_idx & 63), 0));
                                    }
                                }
                            }
                            col_ty
                        }
                    }
                    _ => {
                        if let TypeKind::Table(tm) = self.tmeta(bty).kind.clone() {
                            let it = self.check_expr(*idx, None);
                            if it.is_int() {
                                // `data.table.access`: bare `t[i]` with integer index is disallowed!
                                self.diags.error(
                                    span,
                                    "data.table.access",
                                    "bare integer indexing `t[i]` on `Table[T]` is disallowed; use `t.col[i]` or `t.get(i)`",
                                );
                                TypeId::ERROR
                            } else {
                                if it != TypeId::ERROR
                                    && !matches!(self.tmeta(it).kind, TypeKind::Handle(r) if r == tm.row_ty)
                                {
                                    self.diags.error(
                                        span,
                                        "data.table.push-vs-spawn",
                                        "table indexing `t[h]` requires a `Handle[T]` matching the table row type",
                                    );
                                }
                                if self.simd_loop_depth > 0 {
                                    self.diags.error(
                                        span,
                                        "data.simd-loop",
                                        "handle lookup `t[h]` is forbidden inside `simd loop`",
                                    );
                                }
                                self.intern_local_option(tm.row_ty)
                            }
                        } else if let TypeKind::Map(key_ty, val_ty) = self.tmeta(bty).kind {
                            let expected_key = if key_ty == TypeId::STRING {
                                None
                            } else {
                                Some(key_ty)
                            };
                            let kt = self.check_expr(*idx, expected_key);
                            let key_ok = if key_ty == TypeId::STRING {
                                kt == TypeId::STRING || kt == TypeId::STR || kt == TypeId::ERROR
                            } else {
                                self.types_compatible(kt, key_ty) || kt == TypeId::ERROR
                            };
                            if !key_ok {
                                self.diags.error(
                                    span,
                                    "types.map",
                                    "`Map` index key type does not match map key type",
                                );
                            }
                            let ret_inner = if val_ty == TypeId::STRING {
                                TypeId::STR
                            } else {
                                val_ty
                            };
                            self.intern_local_option(ret_inner)
                        } else if matches!(self.tmeta(bty).kind, TypeKind::View(_)) {
                            self.check_expr(*idx, None);
                            self.diags.error(
                                span,
                                "data.view.usage",
                                "handle or row indexing is forbidden on a `view`; use `v.col[i]`",
                            );
                            TypeId::ERROR
                        } else if let Some((lo_e, hi_e)) = self.ast.as_slice_range(*idx) {
                            if let Some(l) = lo_e {
                                self.check_expr(l, Some(TypeId::U64));
                            }
                            if let Some(r) = hi_e {
                                self.check_expr(r, Some(TypeId::U64));
                            }
                            if matches!(
                                self.tmeta(bty).kind,
                                TypeKind::Vec(_) | TypeKind::Array { .. } | TypeKind::String
                            ) {
                                if let Some((lid, field)) = self.resolve_place(*base) {
                                    self.check_borrow_conflict(lid, field, false, span);
                                    self.push_borrow(lid, field, false, span);
                                } else if matches!(
                                    self.tmeta(bty).kind,
                                    TypeKind::Vec(_) | TypeKind::String
                                ) {
                                    self.diags.error(
                                        span,
                                        "mem.borrow.origin",
                                        "cannot slice a temporary owned buffer; bind it to a variable first",
                                    );
                                }
                            }
                            match self.tmeta(bty).kind {
                                TypeKind::Vec(elem) | TypeKind::Array { elem, .. } => {
                                    self.intern_local_slice(elem, false)
                                }
                                TypeKind::String => TypeId::STR,
                                _ => bty,
                            }
                        } else {
                            self.check_expr(*idx, Some(TypeId::U64));
                            if let (Some(seq_lid), Some(idx_lid)) = (
                                self.out.expr_locals[base.0 as usize],
                                self.out.expr_locals[idx.0 as usize],
                            ) && self.is_in_bounds_of(idx_lid, seq_lid)
                            {
                                self.out.mark_in_bounds(eid);
                            }
                            if self.simd_loop_depth > 0
                                && matches!(self.ast.expr(*idx).kind, ExprKind::Index(..))
                            {
                                self.diags.error(
                                    span,
                                    "data.simd-loop",
                                    "indirect indexing (gather/scatter) is forbidden inside `simd loop`",
                                );
                            }
                            match self.tmeta(bty).kind {
                                TypeKind::Slice { elem, .. }
                                | TypeKind::Array { elem, .. }
                                | TypeKind::Vec(elem)
                                | TypeKind::SimdVec { elem, .. } => elem,
                                TypeKind::Distinct {
                                    underlying,
                                    is_simd: true,
                                } => match self.tmeta(underlying).kind {
                                    TypeKind::Array { elem, .. } => elem,
                                    _ => TypeId::ERROR,
                                },
                                TypeKind::GpuPtr { elem, .. } => {
                                    if self.sig.gpu_stage.is_none() {
                                        self.diags.error(
                                            span,
                                            "gpu.types.ptrs",
                                            "cannot dereference or index GPU device memory on the host CPU",
                                        );
                                        TypeId::ERROR
                                    } else if self.index.profile == CompileProfile::Sandbox {
                                        self.diags.error(
                                            span,
                                            "gpu.profiles.safety",
                                            "unbounded `Gpu[T]` indexing is forbidden in `sandbox` profile; use `GpuSlice[T]`",
                                        );
                                        elem
                                    } else {
                                        elem
                                    }
                                }
                                TypeKind::GpuSlice { elem, .. } => {
                                    if self.sig.gpu_stage.is_none() {
                                        self.diags.error(
                                            span,
                                            "gpu.types.ptrs",
                                            "cannot dereference or index GPU device memory on the host CPU",
                                        );
                                        TypeId::ERROR
                                    } else {
                                        elem
                                    }
                                }
                                TypeKind::Primitive if bty == TypeId::STR => TypeId::U8,
                                TypeKind::Error => TypeId::ERROR,
                                _ => TypeId::I32,
                            }
                        }
                    }
                };
                self.active_simd = saved_simd;
                res
            }
            ExprKind::Cast(inner, tr, _kind) => {
                let dst_ty = self.resolve_local_type_ref(*tr);
                let inner_expected = match self.ast.expr(*inner).kind {
                    ExprKind::Int(v) if dst_ty.is_int() => {
                        let fits = match dst_ty {
                            TypeId::I8 => (i8::MIN as i128..=i8::MAX as i128).contains(&v),
                            TypeId::U8 => (0..=u8::MAX as i128).contains(&v),
                            TypeId::I16 => (i16::MIN as i128..=i16::MAX as i128).contains(&v),
                            TypeId::U16 => (0..=u16::MAX as i128).contains(&v),
                            TypeId::I32 => (i32::MIN as i128..=i32::MAX as i128).contains(&v),
                            TypeId::U32 => (0..=u32::MAX as i128).contains(&v),
                            TypeId::I64 => (i64::MIN as i128..=i64::MAX as i128).contains(&v),
                            TypeId::U64 => (0..=u64::MAX as i128).contains(&v),
                            _ => false,
                        };
                        fits.then_some(dst_ty)
                    }
                    _ => None,
                };
                let src_ty = self.check_expr(*inner, inner_expected);
                // `types.enum.cast`: check enum cast rules strictly!
                if let TypeKind::Enum(em) = &self.tmeta(src_ty).kind {
                    if !em.has_explicit_discriminants || em.has_payload {
                        self.diags.error(
                            span,
                            "types.enum.cast",
                            "only fieldless explicit-discriminant enums may be cast to integers",
                        );
                    }
                }
                if matches!(self.tmeta(dst_ty).kind, TypeKind::Enum(_)) {
                    self.diags.error(
                        span,
                        "types.enum.cast",
                        "raw integer-to-enum casts are forbidden; use `EnumName.from_int(val)`",
                    );
                }
                if let (
                    TypeKind::Distinct { underlying: su, .. },
                    TypeKind::Distinct { underlying: du, .. },
                ) = (&self.tmeta(src_ty).kind, &self.tmeta(dst_ty).kind)
                {
                    let simd_match = matches!(
                        (self.simd_shape(src_ty), self.simd_shape(dst_ty)),
                        (Some((_, sl)), Some((_, dl))) if sl == dl
                    );
                    if src_ty != dst_ty && *su != dst_ty && *du != src_ty && !simd_match {
                        self.diags.error(
                            span,
                            "types.distinct.typing",
                            "cannot cast directly between unrelated distinct types; cast via the underlying type",
                        );
                    }
                }
                // `types.fnptr.restrictions`: forbid casting function pointers to/from integers in safe code.
                let src_is_fn = matches!(self.tmeta(src_ty).kind, TypeKind::FnPtr(_));
                let dst_is_fn = matches!(self.tmeta(dst_ty).kind, TypeKind::FnPtr(_));
                if src_is_fn || dst_is_fn {
                    let distinct_wrap_or_unwrap = matches!(
                        (&self.tmeta(src_ty).kind, &self.tmeta(dst_ty).kind),
                        (TypeKind::Distinct { underlying, .. }, _) if self.types_exact_eq(*underlying, dst_ty)
                    ) || matches!(
                        (&self.tmeta(src_ty).kind, &self.tmeta(dst_ty).kind),
                        (_, TypeKind::Distinct { underlying, .. }) if self.types_exact_eq(src_ty, *underlying)
                    );
                    let unsafe_ptr_cast = self.unsafe_depth > 0
                        && self.index.profile == CompileProfile::Native
                        && matches!(
                            (&self.tmeta(src_ty).kind, &self.tmeta(dst_ty).kind),
                            (TypeKind::FnPtr(_), TypeKind::Ptr(p)) if *p == TypeId::VOID
                        );
                    if !self.types_exact_eq(src_ty, dst_ty)
                        && !distinct_wrap_or_unwrap
                        && !unsafe_ptr_cast
                    {
                        self.diags.error(
                            span,
                            "types.fnptr.restrictions",
                            "cannot cast function pointer to or from this type",
                        );
                    }
                }
                dst_ty
            }
            ExprKind::Call {
                callee,
                args,
                spread,
                ..
            } => self.check_call(eid, *callee, *args, *spread, expected, span),
            ExprKind::Try(inner) => self.check_error_prop(*inner, None, span),
            ExprKind::Coalesce(inner, fallback) => {
                let ity = self.check_expr(*inner, None);
                self.consume_expr(*inner);
                let ok_ty = match self.tmeta(ity).kind {
                    TypeKind::Option(t) | TypeKind::Result(t, _) => t,
                    _ => {
                        self.diags.error(
                            span,
                            "expr.error.propagate",
                            "`or` requires an `Option[T]` or `Result[T, E]` operand",
                        );
                        TypeId::ERROR
                    }
                };
                let ft = self.check_expr(*fallback, Some(ok_ty));
                self.consume_expr(*fallback);
                if ft != TypeId::NEVER && !self.types_compatible(ft, ok_ty) {
                    self.diags.error(
                        span,
                        "expr.error.propagate",
                        "`or` fallback type must match success payload type",
                    );
                }
                ok_ty
            }
            ExprKind::CoalesceBlock(inner, stmts) => {
                let ity = self.check_expr(*inner, None);
                self.consume_expr(*inner);
                let ok_ty = match self.tmeta(ity).kind {
                    TypeKind::Option(t) | TypeKind::Result(t, _) => t,
                    _ => {
                        self.diags.error(
                            span,
                            "expr.error.propagate",
                            "`or` requires an `Option[T]` or `Result[T, E]` operand",
                        );
                        TypeId::ERROR
                    }
                };
                let ft = if self.has_non_copy {
                    let saved_moves = self.move_states.clone();
                    let ft = self.check_block(*stmts, Some(ok_ty));
                    if ft != TypeId::NEVER {
                        self.consume_block_tail(*stmts);
                        for i in 0..saved_moves.len().min(self.move_states.len()) {
                            if saved_moves[i] != self.move_states[i] {
                                self.move_states[i] = MoveState::MaybeMoved;
                                self.out.locals[i].needs_drop_flag = true;
                            }
                        }
                    } else {
                        for (i, st) in saved_moves.into_iter().enumerate() {
                            self.move_states[i] = st;
                        }
                    }
                    ft
                } else {
                    self.check_block(*stmts, Some(ok_ty))
                };
                if ft != TypeId::NEVER && !self.types_compatible(ft, ok_ty) {
                    self.diags.error(
                        span,
                        "expr.error.propagate",
                        "`or:` block must either yield the success payload type or diverge (`break`, `continue`, `return`)",
                    );
                }
                ok_ty
            }
            ExprKind::Is { scrutinee, pat } => {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`is` pattern matching is forbidden inside `simd loop`",
                    );
                }
                let sty = self.check_expr(*scrutinee, None);
                let sprov = self.infer_slice_provenance(*scrutinee);
                self.scope_depth += 1;
                let mark = self.scopes.len();
                let before = self.out.locals.len();
                self.bind_pattern(*pat, sty, self.resolve_place(*scrutinee).is_some(), sprov);
                self.record_pattern_rowid_origins(*scrutinee, before);
                self.scopes.truncate(mark);
                self.scope_depth -= 1;
                TypeId::BOOL
            }
            ExprKind::Unsafe { body } => {
                if self.sig.gpu_stage.is_some() {
                    self.diags.error(
                        span,
                        "gpu.restrictions",
                        "`unsafe:` expressions are forbidden inside `@gpu` functions",
                    );
                }
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`unsafe:` expressions are forbidden inside `simd loop`",
                    );
                }
                if self.index.profile == CompileProfile::Sandbox
                    && !self.index.is_std_file(span.file)
                {
                    self.diags.error(
                        span,
                        "ffi.profiles",
                        "`unsafe:` expressions are forbidden in the `sandbox` profile",
                    );
                }
                self.unsafe_depth += 1;
                let block_ty = self.check_block(*body, expected);
                self.unsafe_depth -= 1;
                block_ty
            }
            ExprKind::With {
                is_mut,
                expr,
                alias,
                body,
            } => self.check_with(
                *is_mut,
                *expr,
                *alias,
                *body,
                span,
                expected,
                Ok(eid),
            ),
            ExprKind::Spawn(inner) => {
                let inner_ty = self.check_expr(*inner, None);
                // `conc.spawn.owned`: verify no lexical borrows, `mut` params, or non-owned non-Copy
                // captures escape into `spawn` (across direct, UFCS, indirect, and general exprs).
                self.check_spawn_captures(*inner, false);
                self.intern_local_type(TypeKind::Task(inner_ty), 8, 8, false)
            }
            ExprKind::Tuple(elems) => {
                let mut elem_tys = Vec::with_capacity(elems.len as usize);
                for &e in &self.ast.expr_ids[elems.as_usize()] {
                    elem_tys.push(self.check_expr(e, None));
                    self.consume_expr(e);
                }
                if let Some(exp) = expected {
                    exp
                } else {
                    let mut offset = 0u32;
                    let mut max_align = 1u32;
                    let mut is_copy = true;
                    for &t in &elem_tys {
                        let m = self.tmeta(t);
                        max_align = max_align.max(m.align);
                        offset = align_up(offset, m.align) + m.size;
                        is_copy &= m.is_copy;
                    }
                    let sz = align_up(offset, max_align);
                    self.intern_local_type(TypeKind::Tuple(elem_tys), sz, max_align, is_copy)
                }
            }
            ExprKind::ArrayLit(elems_range) => {
                let exp_elem = expected.and_then(|t| match self.tmeta(t).kind {
                    TypeKind::Array { elem, .. } | TypeKind::Slice { elem, .. } => Some(elem),
                    _ => None,
                });
                let n = elems_range.len;
                if n == 0 {
                    if let Some(et) = exp_elem {
                        self.intern_local_array(et, 0)
                    } else {
                        self.diags.error(
                            span,
                            "types.array.ops",
                            "cannot infer element type of empty array literal `[]`",
                        );
                        TypeId::ERROR
                    }
                } else {
                    let start = elems_range.start as usize;
                    let first_eid = self.ast.expr_ids[start];
                    let first_ty = self.check_expr(first_eid, exp_elem);
                    self.consume_expr(first_eid);
                    let elem_ty = exp_elem.unwrap_or(first_ty);
                    if !self.types_compatible(first_ty, elem_ty) {
                        let exp_s = self.fmt_ty(elem_ty);
                        let got_s = self.fmt_ty(first_ty);
                        self.diags.error(
                            self.ast.expr(first_eid).span,
                            "types.array.ops",
                            format!("array element type mismatch: expected `{exp_s}`, found `{got_s}`"),
                        );
                    }
                    for i in 1..(n as usize) {
                        let eeid = self.ast.expr_ids[start + i];
                        let ety = self.check_expr(eeid, Some(elem_ty));
                        self.consume_expr(eeid);
                        if !self.types_compatible(ety, elem_ty) {
                            let exp_s = self.fmt_ty(elem_ty);
                            let got_s = self.fmt_ty(ety);
                            self.diags.error(
                                self.ast.expr(eeid).span,
                                "types.array.ops",
                                format!("array element type mismatch: expected `{exp_s}`, found `{got_s}`"),
                            );
                        }
                    }
                    self.intern_local_array(elem_ty, n)
                }
            }
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => {
                if self.simd_loop_depth > 0 {
                    let then_s = &self.ast.stmt_ids[then_stmts.as_usize()];
                    let else_s = &self.ast.stmt_ids[else_stmts.as_usize()];
                    let is_pure_select = then_s.len() == 1
                        && matches!(self.ast.stmt(then_s[0]).kind, StmtKind::Expr(_))
                        && else_s.len() == 1
                        && matches!(self.ast.stmt(else_s[0]).kind, StmtKind::Expr(_));
                    if !is_pure_select {
                        self.diags.error(
                            span,
                            "data.simd-loop",
                            "statement-level `if` branching is forbidden inside `simd loop`; use `where` or `select(cond, a, b)`",
                        );
                    }
                }
                self.check_if(*cond, *then_stmts, *else_stmts, expected)
            }
            ExprKind::Match { scrutinee, arms } => {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`match` branching is forbidden inside `simd loop`",
                    );
                }
                self.check_match(*scrutinee, *arms, expected, span)
            }
        };
        self.out.expr_types[eid.0 as usize] = ty;
        if self.active_simd.is_some() {
            self.record_simd_expr(eid, ty);
        }
        ty
    }

    fn check_spawn_captures(&mut self, eid: ExprId, in_mut_arg: bool) {
        let span = self.ast.expr(eid).span;
        let ty = self.out.expr_types[eid.0 as usize];
        if ty != TypeId::ERROR {
            let bad_borrow = match self.local_borrow_presence(ty) {
                BorrowPresence::SliceOrView => true,
                BorrowPresence::StrOnly => !matches!(self.infer_slice_provenance(eid), (Some(0), 0)),
                BorrowPresence::None => false,
            };
            if bad_borrow {
                self.diags.error(
                    span,
                    "conc.spawn.owned",
                    "lexical borrows cannot be passed to `spawn` (arguments must be `own`, `Copy`, or `Handle[T]`)",
                );
                return;
            }
        }
        match self.ast.expr(eid).kind {
            ExprKind::Ident(_) => {
                if let Some(lid) = self.out.expr_locals[eid.0 as usize] {
                    let lty = self.out.locals[lid.0 as usize].ty;
                    if lty != TypeId::ERROR
                        && (in_mut_arg || (!self.tmeta(lty).is_copy && !self.out.is_expr_move(eid)))
                    {
                        self.diags.error(
                            span,
                            "conc.spawn.owned",
                            "lexical borrows cannot be passed to `spawn` (arguments must be `own`, `Copy`, or `Handle[T]`)",
                        );
                    }
                }
            }
            ExprKind::Call { callee, args, spread } => {
                let target = self.out.call_targets[eid.0 as usize];
                let astart = args.start as usize;
                let alen = args.len as usize;
                match target {
                    ResolvedCall::DirectFn(fid) => {
                        for ai in 0..alen {
                            let ae = self.ast.call_args[astart + ai].expr;
                            let is_mut = self.index.fns[fid.0 as usize]
                                .params
                                .get(ai)
                                .is_some_and(|p| p.mode == ParamMode::Mut);
                            self.check_spawn_captures(ae, is_mut);
                        }
                    }
                    ResolvedCall::UfcsFn { fid, receiver } => {
                        let recv_mut = self.index.fns[fid.0 as usize]
                            .params
                            .first()
                            .is_some_and(|p| p.mode == ParamMode::Mut);
                        self.check_spawn_captures(receiver, recv_mut);
                        for ai in 0..alen {
                            let ae = self.ast.call_args[astart + ai].expr;
                            let is_mut = self.index.fns[fid.0 as usize]
                                .params
                                .get(ai + 1)
                                .is_some_and(|p| p.mode == ParamMode::Mut);
                            self.check_spawn_captures(ae, is_mut);
                        }
                    }
                    ResolvedCall::IndirectFn { callee: c, fn_ty } => {
                        self.check_spawn_captures(c, false);
                        for ai in 0..alen {
                            let ae = self.ast.call_args[astart + ai].expr;
                            let is_mut = matches!(
                                &self.tmeta(fn_ty).kind,
                                TypeKind::FnPtr(fp)
                                    if fp.params.get(ai).is_some_and(|(m, _)| *m == ParamMode::Mut)
                            );
                            self.check_spawn_captures(ae, is_mut);
                        }
                    }
                    _ => {
                        if let ExprKind::Field(base, _) = self.ast.expr(callee).kind {
                            self.check_spawn_captures(base, false);
                        } else {
                            self.check_spawn_captures(callee, false);
                        }
                        for ai in 0..alen {
                            let ae = self.ast.call_args[astart + ai].expr;
                            self.check_spawn_captures(ae, false);
                        }
                    }
                }
                if let Some(StructSpread::Base(sp)) = spread {
                    self.check_spawn_captures(sp, false);
                }
            }
            ExprKind::Paren(inner)
            | ExprKind::Unary(_, inner)
            | ExprKind::Field(inner, _)
            | ExprKind::Cast(inner, ..)
            | ExprKind::Try(inner) => {
                self.check_spawn_captures(inner, in_mut_arg);
            }
            _ => {
                for_each_expr_child(self.ast, eid, |child| {
                    if let AstChild::Expr(e) = child {
                        self.check_spawn_captures(e, false);
                    }
                });
            }
        }
    }

    fn find_struct_op(&self, lhs_ty: TypeId, op: BinOp, rhs_ty: TypeId) -> Option<(FnId, TypeId)> {
        let aop = binop_to_attrop(op)?;
        if let TypeKind::Struct(sm) = &self.tmeta(lhs_ty).kind {
            if let Some(b) = sm
                .ops
                .iter()
                .find(|b| !b.is_unary && b.op == aop && self.types_compatible(rhs_ty, b.rhs_ty))
            {
                return Some((b.fn_id, b.ret_ty));
            }
        }
        None
    }

    fn is_untyped_float_lit(&self, eid: ExprId) -> bool {
        match self.ast.expr(eid).kind {
            ExprKind::Float(_) => true,
            ExprKind::Unary(UnOp::Neg, inner) => {
                matches!(self.ast.expr(inner).kind, ExprKind::Float(_))
            }
            _ => false,
        }
    }

    fn is_untyped_int_lit(&self, eid: ExprId) -> bool {
        match self.ast.expr(eid).kind {
            ExprKind::Int(_) => true,
            ExprKind::Unary(UnOp::Neg, inner) => {
                matches!(self.ast.expr(inner).kind, ExprKind::Int(_))
            }
            _ => false,
        }
    }

    fn check_binary(
        &mut self,
        eid: ExprId,
        op: BinOp,
        lhs: ExprId,
        rhs: ExprId,
        expected: Option<TypeId>,
        span: Span,
    ) -> TypeId {
        match op {
            BinOp::And => {
                self.scope_depth += 1;
                let mark = self.scopes.len();
                self.check_cond_expr(lhs);
                if self.has_non_copy {
                    let saved = self.move_states.clone();
                    self.check_expr(rhs, Some(TypeId::BOOL));
                    for i in 0..saved.len().min(self.move_states.len()) {
                        if saved[i] != self.move_states[i] {
                            self.move_states[i] = MoveState::MaybeMoved;
                            self.out.locals[i].needs_drop_flag = true;
                        }
                    }
                } else {
                    self.check_expr(rhs, Some(TypeId::BOOL));
                }
                self.scopes.truncate(mark);
                self.scope_depth -= 1;
                TypeId::BOOL
            }
            BinOp::Or => {
                self.check_expr(lhs, Some(TypeId::BOOL));
                if self.has_non_copy {
                    let saved = self.move_states.clone();
                    self.check_expr(rhs, Some(TypeId::BOOL));
                    for i in 0..saved.len().min(self.move_states.len()) {
                        if saved[i] != self.move_states[i] {
                            self.move_states[i] = MoveState::MaybeMoved;
                            self.out.locals[i].needs_drop_flag = true;
                        }
                    }
                } else {
                    self.check_expr(rhs, Some(TypeId::BOOL));
                }
                TypeId::BOOL
            }
            BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                let mut lt = self.check_expr(lhs, None);
                // Lazy column predicate: `table.col == val` (or `table.col_a < table.col_b`).
                let lhs_col = match self.out.field_targets[lhs.0 as usize] {
                    ResolvedField::TableCol {
                        tbl_ty, col_ty, ..
                    } => Some((tbl_ty, col_ty, false)),
                    ResolvedField::ViewCol {
                        view_ty, col_ty, ..
                    } => Some((view_ty, col_ty, true)),
                    _ => None,
                };
                if let Some((owner_ty, col_ty, is_view)) = lhs_col {
                    let rt = self.check_expr(rhs, Some(col_ty));
                    let rhs_col = match self.out.field_targets[rhs.0 as usize] {
                        ResolvedField::TableCol {
                            tbl_ty,
                            col_ty: rct,
                            ..
                        } => Some((tbl_ty, rct, false)),
                        ResolvedField::ViewCol {
                            view_ty,
                            col_ty: rct,
                            ..
                        } => Some((view_ty, rct, true)),
                        _ => None,
                    };
                    if let Some((r_owner, r_col_ty, r_is_view)) = rhs_col {
                        if r_owner != owner_ty || r_is_view != is_view {
                            self.diags.error(
                                span,
                                "types.table",
                                "column comparison requires both columns to belong to the same `Table` or `view`",
                            );
                        } else if !self.types_compatible(r_col_ty, col_ty) {
                            let a_s = self.fmt_ty(col_ty);
                            let b_s = self.fmt_ty(r_col_ty);
                            self.diags.error(
                                span,
                                "types.table",
                                format!("column comparison type mismatch: `{a_s}` vs `{b_s}`"),
                            );
                        }
                    } else if rt != TypeId::ERROR && !self.types_compatible(rt, col_ty) {
                        let c_s = self.fmt_ty(col_ty);
                        let r_s = self.fmt_ty(rt);
                        self.diags.error(
                            span,
                            "types.table",
                            format!("column comparison expects `{c_s}`, found `{r_s}`"),
                        );
                    }
                    return self.intern_local_col_mask(owner_ty, is_view);
                }
                // Allow `(flags & mask) != 0` per `types.flags.typing`!
                let rhs_exp = if matches!(self.tmeta(lt).kind, TypeKind::Flags(_) if matches!(op, BinOp::Eq | BinOp::Ne))
                {
                    if let ExprKind::Int(0) = self.ast.expr(rhs).kind {
                        Some(match &self.tmeta(lt).kind {
                            TypeKind::Flags(fm) => fm.repr_ty,
                            _ => lt,
                        })
                    } else {
                        Some(lt)
                    }
                } else {
                    Some(lt)
                };
                let rt = self.check_expr(rhs, rhs_exp);
                if lt == TypeId::F64 && rt == TypeId::F32 && self.is_untyped_float_lit(lhs) {
                    lt = self.check_expr(lhs, Some(TypeId::F32));
                } else if rt.is_float() && self.is_untyped_int_lit(lhs) {
                    lt = self.check_expr(lhs, Some(rt));
                }
                if let Some((fid, rty)) = self.find_struct_op(lt, op, rt) {
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::DirectFn(fid);
                    self.out.used_fns.push(fid);
                    return rty;
                }
                // `@simd` lane-wise comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`) return `Mask[N]`,
                // supporting both vector-vector and scalar broadcast (`chunk == '"'`, `v < 0.0`).
                if let Some((lane, lanes)) = self.simd_shape(lt) {
                    let mut rt_eff = rt;
                    if rt_eff != lt
                        && rt_eff != lane
                        && matches!(
                            self.ast.expr(rhs).kind,
                            ExprKind::Int(_) | ExprKind::Float(_)
                        )
                    {
                        rt_eff = self.check_expr(rhs, Some(lane));
                    }
                    if rt_eff == lt || rt_eff == lane {
                        return self.intern_local_mask(lanes);
                    }
                    if rt_eff != TypeId::ERROR {
                        self.diags.error(
                            span,
                            "types.struct.simd",
                            "invalid `@simd` comparison operands",
                        );
                    }
                    return self.intern_local_mask(lanes);
                }
                if let Some((lane, lanes)) = self.simd_shape(rt) {
                    let mut lt_eff = lt;
                    if lt_eff != lane
                        && matches!(
                            self.ast.expr(lhs).kind,
                            ExprKind::Int(_) | ExprKind::Float(_)
                        )
                    {
                        lt_eff = self.check_expr(lhs, Some(lane));
                    }
                    if lt_eff == lane {
                        return self.intern_local_mask(lanes);
                    }
                    if lt_eff != TypeId::ERROR {
                        self.diags.error(
                            span,
                            "types.struct.simd",
                            "invalid `@simd` comparison operands",
                        );
                    }
                    return self.intern_local_mask(lanes);
                }
                if lt != TypeId::ERROR
                    && rt != TypeId::ERROR
                    && (matches!(self.tmeta(lt).kind, TypeKind::Flags(_))
                        || matches!(self.tmeta(rt).kind, TypeKind::Flags(_)))
                    && lt != rt
                {
                    let is_zero_test = matches!(op, BinOp::Eq | BinOp::Ne)
                        && matches!(self.tmeta(lt).kind, TypeKind::Flags(_))
                        && matches!(self.ast.expr(rhs).kind, ExprKind::Int(0));
                    if !is_zero_test {
                        self.diags.error(
                            span,
                            "types.flags.typing",
                            "cannot compare `flags` with a different type (use `.bits()` or an explicit cast)",
                        );
                    }
                }
                if lt != TypeId::ERROR
                    && rt != TypeId::ERROR
                    && (matches!(self.tmeta(lt).kind, TypeKind::Distinct { .. })
                        || matches!(self.tmeta(rt).kind, TypeKind::Distinct { .. }))
                    && lt != rt
                {
                    self.diags.error(
                        span,
                        "types.distinct.typing",
                        "cannot compare distinct type with a different type (use an explicit cast)",
                    );
                }
                if let (
                    TypeKind::Array { elem: e1, len: l1 },
                    TypeKind::Array { elem: e2, len: l2 },
                ) = (&self.tmeta(lt).kind, &self.tmeta(rt).kind)
                {
                    if !matches!(op, BinOp::Eq | BinOp::Ne) || e1 != e2 || l1 != l2 {
                        self.diags.error(
                            span,
                            "types.array.ops",
                            "arrays only support `==` and `!=` between identical `[T, N]` types",
                        );
                    }
                }
                if matches!(self.tmeta(lt).kind, TypeKind::FnPtr(_))
                    || matches!(self.tmeta(rt).kind, TypeKind::FnPtr(_))
                {
                    if !matches!(op, BinOp::Eq | BinOp::Ne) || !self.types_exact_eq(lt, rt) {
                        self.diags.error(
                            span,
                            "types.fnptr.repr",
                            "function pointers only support `==` and `!=` between identical function pointer types",
                        );
                    }
                }
                TypeId::BOOL
            }
            BinOp::BitAnd | BinOp::BitOr | BinOp::BitXor => {
                let mut lt = self.check_expr(lhs, expected);
                let rt = self.check_expr(rhs, Some(lt));
                // A leading literal must not force a signed type on a typed bit mask.
                if lt != rt && rt.is_int() && self.is_untyped_int_lit(lhs) {
                    lt = self.check_expr(lhs, Some(rt));
                }
                if let Some((fid, rty)) = self.find_struct_op(lt, op, rt) {
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::DirectFn(fid);
                    self.out.used_fns.push(fid);
                    return rty;
                }
                if let Some((lane, _)) = self.simd_shape(lt) {
                    if lt == rt && lane.is_int() {
                        return lt;
                    }
                }
                if matches!(self.tmeta(lt).kind, TypeKind::Mask(_)) {
                    if !self.types_exact_eq(lt, rt) {
                        self.diags.error(
                            span,
                            "types.simd.mask",
                            "bitwise operators on `Mask[N]` require matching lane counts",
                        );
                        return TypeId::ERROR;
                    }
                    return lt;
                }
                if let TypeKind::ColMask {
                    owner_ty: lo,
                    is_view: lv,
                } = self.tmeta(lt).kind
                {
                    if matches!(op, BinOp::BitAnd | BinOp::BitOr) {
                        if let TypeKind::ColMask {
                            owner_ty: ro,
                            is_view: rv,
                        } = self.tmeta(rt).kind
                        {
                            if lo == ro && lv == rv {
                                return lt;
                            }
                        }
                        self.diags.error(
                            span,
                            "types.table",
                            "`&` / `|` on column masks require predicates from the same `Table` or `view`",
                        );
                        return TypeId::ERROR;
                    }
                }
                if matches!(self.tmeta(lt).kind, TypeKind::Flags(_)) {
                    if rt != lt {
                        self.diags.error(
                            span,
                            "types.flags.typing",
                            "bitwise operators on `flags` require matching `flags` types (no implicit int coercion)",
                        );
                        return TypeId::ERROR;
                    }
                    return lt;
                }
                if matches!(self.tmeta(lt).kind, TypeKind::Distinct { .. })
                    || matches!(self.tmeta(rt).kind, TypeKind::Distinct { .. })
                {
                    let base = self.peel_distinct(lt);
                    if lt != rt || !base.is_int() {
                        self.diags.error(
                            span,
                            "types.distinct.typing",
                            "bitwise operators on distinct types require matching integer-backed distinct types",
                        );
                        return TypeId::ERROR;
                    }
                    return lt;
                }
                match common_numeric(lt, rt) {
                    Some(t) if t.is_int() => t,
                    _ => {
                        if lt != TypeId::ERROR && rt != TypeId::ERROR {
                            self.diags.error(span, "expr.bitwise.operands",
                                "bitwise operands must have compatible integer types");
                        }
                        TypeId::ERROR
                    }
                }
            }
            _ => {
                let mut lt = self.check_expr(lhs, expected);
                let is_broadcast_op = matches!(
                    op,
                    BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div
                );
                let is_int_only_simd_op = matches!(
                    op,
                    BinOp::Rem
                        | BinOp::Shl
                        | BinOp::Shr
                        | BinOp::WrappingAdd
                        | BinOp::WrappingSub
                        | BinOp::WrappingMul
                        | BinOp::SaturatingAdd
                        | BinOp::SaturatingSub
                        | BinOp::SaturatingMul
                );
                let rhs_exp = if let TypeKind::Struct(sm) = &self.tmeta(lt).kind {
                    if sm.is_simd && is_broadcast_op {
                        Some(lt)
                    } else {
                        Some(lt)
                    }
                } else {
                    Some(lt)
                };
                let mut rt = self.check_expr(rhs, rhs_exp);
                // Contextual float/int literal typing (`lex.lit.float`, `lex.lit.int`):
                // `1.0 / x_f32` -> `f32`, `1 + x_f64` -> `f64`.
                if expected.is_none()
                    && lt == TypeId::F64
                    && rt == TypeId::F32
                    && self.is_untyped_float_lit(lhs)
                {
                    lt = self.check_expr(lhs, Some(TypeId::F32));
                } else if expected.is_none()
                    && (rt.is_float() || (rt.is_int() && lt != rt))
                    && self.is_untyped_int_lit(lhs)
                {
                    lt = self.check_expr(lhs, Some(rt));
                }
                // Re-type untyped literal on RHS for `@simd` scalar broadcast (`v * 2.0`, `v + 1.0`).
                if let Some((lane, _)) = self.simd_shape(lt) {
                    if is_broadcast_op || (is_int_only_simd_op && lane.is_int()) {
                        if rt != lt
                            && rt != lane
                            && matches!(
                                self.ast.expr(rhs).kind,
                                ExprKind::Int(_) | ExprKind::Float(_)
                            )
                        {
                            rt = self.check_expr(rhs, Some(lane));
                        }
                    }
                }
                // Handle commutative `@simd` scalar-on-left (`0.5 * vec4`, `1.0 + vec4`).
                if let Some((lane, _)) = self.simd_shape(rt) {
                    if is_broadcast_op || (is_int_only_simd_op && lane.is_int()) {
                        if lt != lane
                            && matches!(
                                self.ast.expr(lhs).kind,
                                ExprKind::Int(_) | ExprKind::Float(_)
                            )
                        {
                            lt = self.check_expr(lhs, Some(lane));
                        }
                    }
                }
                if lt == TypeId::ERROR || rt == TypeId::ERROR {
                    TypeId::ERROR
                } else if let Some((fid, rty)) = self.find_struct_op(lt, op, rt) {
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::DirectFn(fid);
                    self.out.used_fns.push(fid);
                    rty
                } else if let Some((lane, _)) = self.simd_shape(lt) {
                    let lane_ok = !is_int_only_simd_op || lane.is_int();
                    if lane_ok
                        && (rt == lt
                            || ((is_broadcast_op || (is_int_only_simd_op && lane.is_int()))
                                && rt == lane))
                    {
                        lt
                    } else {
                        self.diags.error(
                            span,
                            "types.struct.simd",
                            "invalid @simd binary operands",
                        );
                        TypeId::ERROR
                    }
                } else if let Some((lane, _)) = self.simd_shape(rt) {
                    let lane_ok = !is_int_only_simd_op || lane.is_int();
                    if lane_ok
                        && (is_broadcast_op || (is_int_only_simd_op && lane.is_int()))
                        && lt == lane
                    {
                        rt
                    } else {
                        self.diags.error(
                            span,
                            "types.struct.simd",
                            "invalid @simd scalar broadcast operands",
                        );
                        TypeId::ERROR
                    }
                } else if matches!(self.tmeta(lt).kind, TypeKind::Distinct { .. })
                    || matches!(self.tmeta(rt).kind, TypeKind::Distinct { .. })
                {
                    let base = self.peel_distinct(lt);
                    let int_only = matches!(
                        op,
                        BinOp::Shl
                            | BinOp::Shr
                            | BinOp::Rem
                            | BinOp::WrappingAdd
                            | BinOp::WrappingSub
                            | BinOp::WrappingMul
                            | BinOp::SaturatingAdd
                            | BinOp::SaturatingSub
                            | BinOp::SaturatingMul
                    );
                    let valid = lt == rt && if int_only { base.is_int() } else { base.is_numeric() };
                    if valid {
                        lt
                    } else {
                        self.diags.error(
                            span,
                            if int_only { "expr.arith.overflow" } else { "types.distinct.typing" },
                            "arithmetic on distinct types requires two values of the same numeric distinct type",
                        );
                        TypeId::ERROR
                    }
                } else {
                    let res = common_numeric(lt, rt);
                    let int_only = matches!(
                        op,
                        BinOp::Shl
                            | BinOp::Shr
                            | BinOp::Rem
                            | BinOp::WrappingAdd
                            | BinOp::WrappingSub
                            | BinOp::WrappingMul
                            | BinOp::SaturatingAdd
                            | BinOp::SaturatingSub
                            | BinOp::SaturatingMul
                    );
                    match res {
                        Some(t) if !int_only || t.is_int() => {
                            if matches!(op, BinOp::Div | BinOp::Rem)
                                && t.is_unsigned_int()
                                && self.is_local_nonzero(rhs)
                            {
                                self.out.mark_nonzero(rhs);
                            }
                            t
                        }
                        Some(_) => {
                            self.diags.error(
                                span,
                                "expr.arith.overflow",
                                "wrapping, saturating, modulo, and shift operators require integer operands",
                            );
                            TypeId::ERROR
                        }
                        None => {
                            let lt_s = self.fmt_ty(lt);
                            let rt_s = self.fmt_ty(rt);
                            self.diags.emit(
                                Diagnostic::error(
                                    span,
                                    format!("incompatible binary operand types `{lt_s}` and `{rt_s}`"),
                                )
                                .with_rule("types.prim.widening")
                                .with_primary_label(format!("no matching operator for `{lt_s}` and `{rt_s}`")),
                            );
                            TypeId::ERROR
                        }
                    }
                }
            }
        }
    }

    fn check_field(
        &mut self,
        eid: ExprId,
        base: ExprId,
        field_sym: SymId,
        expected: Option<TypeId>,
        span: Span,
    ) -> TypeId {
        let field_name = self.interner.resolve_sym(field_sym);

        // Check `fields_of` loop variable properties: `field.name`, `field.offset`, `field.value` (`refl.unroll`).
        if let ExprKind::Ident(bsym) = self.ast.expr(base).kind {
            if let Some(active) = self.fields_of_stack.iter().rev().find(|f| f.var_sym == bsym) {
                let plan_idx = active.plan_idx;
                let has_value = active.has_value;
                let field_name_idx = active.field_name_idx;
                let field_offset = active.field_offset;
                let field_ty = active.field_ty;
                return match field_name {
                    "name" => {
                        self.out.field_targets[eid.0 as usize] =
                            ResolvedField::FieldsOfName(field_name_idx);
                        TypeId::STR
                    }
                    "offset" => {
                        self.out.field_targets[eid.0 as usize] =
                            ResolvedField::FieldsOfOffset(field_offset);
                        TypeId::U64
                    }
                    "value" => {
                        if !has_value {
                            self.diags.error(
                                span,
                                "refl.unroll",
                                "`field.value` is only available when iterating over a value with `fields_of(val)`, not a type",
                            );
                            return TypeId::ERROR;
                        }
                        self.out.field_targets[eid.0 as usize] = ResolvedField::FieldsOfValue {
                            plan_idx,
                            offset: field_offset,
                            field_ty,
                        };
                        field_ty
                    }
                    _ => {
                        self.diags.error(
                            span,
                            "refl.unroll",
                            format!(
                                "unknown `fields_of` property `.{field_name}`; expected `.name`, `.offset`, or `.value`"
                            ),
                        );
                        TypeId::ERROR
                    }
                };
            }
        }

        // Check `Option.None`, package-qualified `pkg.CONST` / `pkg.Type`, and `EnumName.Variant`
        let cur_file = self.sig.header_span.file;
        if let ExprKind::Ident(bsym) = self.ast.expr(base).kind {
            if self.interner.resolve_sym(bsym) == "Option" && field_name == "None" {
                let ty = expected.unwrap_or(TypeId::ERROR);
                self.out.field_targets[eid.0 as usize] = ResolvedField::OptionNone(ty);
                return ty;
            }
            if self.interner.resolve_sym(bsym) == "Ordering" {
                let ord_val = match field_name {
                    "Relaxed" => Some(0u8),
                    "Acquire" => Some(1u8),
                    "Release" => Some(2u8),
                    "AcqRel" => Some(3u8),
                    "SeqCst" => Some(4u8),
                    _ => None,
                };
                if let Some(v) = ord_val {
                    self.out.field_targets[eid.0 as usize] = ResolvedField::OrderingConst(v);
                    return TypeId::ORDERING;
                }
                self.diags.error(
                    span,
                    "conc.atomic.ordering",
                    format!(
                        "unknown `Ordering` variant `.{field_name}`; expected `Relaxed`, `Acquire`, `Release`, `AcqRel`, or `SeqCst`"
                    ),
                );
                return TypeId::ERROR;
            }
            if let Some((cty, cval)) =
                self.index.resolve_qualified_const(cur_file, bsym, field_sym)
            {
                self.out.expr_consts[eid.0 as usize] = Some(cval);
                return cty;
            }
            if let Some(tid) = self.index.resolve_qualified_type(cur_file, bsym, field_sym) {
                return tid;
            }
            if let Some(fid) = self.index.resolve_qualified_fn(cur_file, bsym, field_sym) {
                self.out.expr_fn_refs[eid.0 as usize] = Some(fid);
                self.out.used_fns.push(fid);
                return self.fn_ptr_type_for_fn(fid, span);
            }
            // Check `EnumName.Variant`, `FlagsName.Bit`, or `Type.method` function pointer
            if let Some(tid) = self.index.resolve_type_in_file(cur_file, bsym) {
                if let Some(&fid) = self.index.method_by_key.get(&(tid, field_sym)) {
                    self.out.expr_fn_refs[eid.0 as usize] = Some(fid);
                    self.out.used_fns.push(fid);
                    return self.fn_ptr_type_for_fn(fid, span);
                }
                match &self.index.type_meta(tid).kind {
                    TypeKind::Enum(em) => {
                        if let Some(v) = em.variants.iter().find(|v| v.name == field_sym) {
                            self.out.field_targets[eid.0 as usize] =
                                ResolvedField::EnumUnitVariant {
                                    enum_ty: tid,
                                    tag: v.tag,
                                };
                            return tid;
                        }
                    }
                    TypeKind::Flags(fm) => {
                        if let Some(&(_, val)) = fm.variants.iter().find(|(n, _)| *n == field_sym) {
                            self.out.field_targets[eid.0 as usize] = ResolvedField::FlagVariant {
                                flag_ty: tid,
                                value: val,
                            };
                            return tid;
                        }
                    }
                    _ => {}
                }
            }
        }

        let bty = self.check_expr(base, None);
        if let ResolvedField::TableColGroup {
            is_view,
            owner_ty,
            col_start,
            col_count,
            ..
        } = self.out.field_targets[base.0 as usize]
        {
            let resolved = if is_view {
                if let TypeKind::View(vm) = &self.tmeta(owner_ty).kind {
                    let end = ((col_start + col_count) as usize).min(vm.columns.len());
                    ((col_start as usize)..end).find_map(|ci| {
                        let vcol = &vm.columns[ci];
                        (vcol.path.last() == Some(&field_sym)).then_some((
                            ResolvedField::ViewCol {
                                view_ty: owner_ty,
                                col_idx: ci as u16,
                                col_ty: vcol.ty,
                                is_mut: vcol.is_mut,
                            },
                            vcol.ty,
                        ))
                    })
                } else {
                    None
                }
            } else if let TypeKind::Table(tm) = &self.tmeta(owner_ty).kind {
                let end = ((col_start + col_count) as usize).min(tm.cols.len());
                ((col_start as usize)..end).find_map(|ci| {
                    let col = &tm.cols[ci];
                    (col.path.last() == Some(&field_sym)).then_some((
                        ResolvedField::TableCol {
                            tbl_ty: owner_ty,
                            col_idx: ci as u16,
                            col_ty: col.ty,
                        },
                        col.ty,
                    ))
                })
            } else {
                None
            };
            if let Some((rf, ty)) = resolved {
                self.out.field_targets[eid.0 as usize] = rf;
                return ty;
            }
            self.diags.error(
                span,
                "data.table.access",
                format!("unknown nested column `{field_name}`"),
            );
            return TypeId::ERROR;
        }
        if matches!(
            self.out.field_targets[base.0 as usize],
            ResolvedField::TableCol { .. } | ResolvedField::ViewCol { .. }
        ) {
            self.diags.error(
                span,
                "data.table.packed",
                "cannot access dotted sub-column on a `@packed` column; index the column first (`t.col[i].field`)",
            );
            return TypeId::ERROR;
        }
        let eff_bty = if self.sig.gpu_stage.is_some() {
            match self.tmeta(bty).kind {
                TypeKind::GpuPtr { elem, .. } => elem,
                _ => bty,
            }
        } else {
            bty
        };
        let found_res: Option<(ResolvedField, TypeId)> = match &self.tmeta(eff_bty).kind {
            TypeKind::Soa { elem, len } => {
                let (elem, len) = (*elem, *len);
                let field_info = match &self.tmeta(elem).kind {
                    TypeKind::Struct(sm) => {
                        let mut off = 0u32;
                        let mut found = None;
                        for f in &sm.fields {
                            let chan_sz = (len as u32) * self.tmeta(f.ty).size;
                            if f.name == field_sym {
                                found = Some((off, f.ty));
                                break;
                            }
                            off += chan_sz;
                        }
                        found
                    }
                    _ => None,
                };
                field_info.map(|(off, fty)| {
                    let vty = self.intern_local_simd_vec(fty, len);
                    (
                        ResolvedField::StructField {
                            offset: off,
                            field_ty: vty,
                        },
                        vty,
                    )
                })
            }
            TypeKind::Struct(sm) => {
                if let Some(f) = sm.fields.iter().find(|f| f.name == field_sym) {
                    Some((
                        ResolvedField::StructField {
                            offset: f.offset,
                            field_ty: f.ty,
                        },
                        f.ty,
                    ))
                } else if sm.is_swizzle
                    && sm.simd_lanes >= 2
                    && field_name.len() == sm.simd_lanes as usize
                {
                    let mut perm = [0u8; 4];
                    let mut ok = true;
                    for (idx, b) in field_name.bytes().enumerate() {
                        if let Some((fi, _)) = sm.fields.iter().enumerate().find(|(_, f)| {
                            let fnm = self.interner.resolve_sym(f.name);
                            fnm.len() == 1 && fnm.as_bytes()[0] == b
                        }) {
                            perm[idx] = fi as u8;
                        } else {
                            ok = false;
                            break;
                        }
                    }
                    if ok {
                        Some((
                            ResolvedField::Swizzle {
                                struct_ty: bty,
                                lane_ty: sm.simd_lane.unwrap(),
                                lanes: sm.simd_lanes,
                                perm,
                            },
                            bty,
                        ))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            TypeKind::Cursor { .. } => {
                if field_name == "remaining" {
                    Some((ResolvedField::CursorRemaining, TypeId::U64))
                } else {
                    None
                }
            }
            TypeKind::Table(tm) => {
                if field_name == "rows" {
                    Some((ResolvedField::TableRows, TypeId::U32))
                } else if let Some((ci, col)) = tm
                    .cols
                    .iter()
                    .enumerate()
                    .find(|(_, c)| c.path.len() == 1 && c.path[0] == field_sym)
                {
                    Some((
                        ResolvedField::TableCol {
                            tbl_ty: bty,
                            col_idx: ci as u16,
                            col_ty: col.ty,
                        },
                        col.ty,
                    ))
                } else if let Some(first_ci) = tm
                    .cols
                    .iter()
                    .position(|c| c.path.len() > 1 && c.path[0] == field_sym)
                {
                    let mut count = 0u16;
                    while (first_ci + count as usize) < tm.cols.len()
                        && tm.cols[first_ci + count as usize].path.first() == Some(&field_sym)
                    {
                        count += 1;
                    }
                    let struct_ty = if let TypeKind::Struct(sm) = &self.tmeta(tm.row_ty).kind {
                        sm.fields
                            .iter()
                            .find(|f| f.name == field_sym)
                            .map(|f| f.ty)
                            .unwrap_or(TypeId::ERROR)
                    } else {
                        TypeId::ERROR
                    };
                    Some((
                        ResolvedField::TableColGroup {
                            root_expr: base,
                            is_view: false,
                            owner_ty: bty,
                            struct_ty,
                            col_start: first_ci as u16,
                            col_count: count,
                            is_mut: true,
                        },
                        struct_ty,
                    ))
                } else {
                    None
                }
            }
            TypeKind::View(vm) => {
                if field_name == "rows" {
                    Some((ResolvedField::TableRows, TypeId::U32))
                } else if let Some((ci, vcol)) = vm
                    .columns
                    .iter()
                    .enumerate()
                    .find(|(_, vcol)| vcol.path.len() == 1 && vcol.path[0] == field_sym)
                {
                    Some((
                        ResolvedField::ViewCol {
                            view_ty: bty,
                            col_idx: ci as u16,
                            col_ty: vcol.ty,
                            is_mut: vcol.is_mut,
                        },
                        vcol.ty,
                    ))
                } else if let Some(first_ci) = vm
                    .columns
                    .iter()
                    .position(|vcol| vcol.path.len() > 1 && vcol.path[0] == field_sym)
                {
                    let mut count = 0u16;
                    let mut all_mut = true;
                    while (first_ci + count as usize) < vm.columns.len()
                        && vm.columns[first_ci + count as usize].path.first() == Some(&field_sym)
                    {
                        all_mut &= vm.columns[first_ci + count as usize].is_mut;
                        count += 1;
                    }
                    let struct_ty = vm.columns[first_ci].group_ty.unwrap_or(TypeId::ERROR);
                    Some((
                        ResolvedField::TableColGroup {
                            root_expr: base,
                            is_view: true,
                            owner_ty: bty,
                            struct_ty,
                            col_start: first_ci as u16,
                            col_count: count,
                            is_mut: all_mut,
                        },
                        struct_ty,
                    ))
                } else {
                    None
                }
            }
            TypeKind::Tuple(elems) => {
                if let Ok(target_idx) = field_name.parse::<usize>()
                    && target_idx < elems.len()
                {
                    let mut offset = 0u32;
                    let mut found = None;
                    for (idx, &t) in elems.iter().enumerate() {
                        let m = self.tmeta(t);
                        offset = align_up(offset, m.align);
                        if idx == target_idx {
                            found = Some((
                                ResolvedField::StructField {
                                    offset,
                                    field_ty: t,
                                },
                                t,
                            ));
                            break;
                        }
                        offset += m.size;
                    }
                    found
                } else {
                    None
                }
            }
            _ => None,
        };
        if let Some((rf, rty)) = found_res {
            self.out.field_targets[eid.0 as usize] = rf;
            return rty;
        }
        match &self.tmeta(bty).kind {
            TypeKind::Struct(sm) => {
                let struct_name = self.fmt_ty(bty);
                let mut diag = Diagnostic::error(
                    span,
                    format!("no field `{field_name}` on type `{struct_name}`"),
                )
                .with_rule("types.struct.layout")
                .with_primary_label("unknown field");
                let cands = sm
                    .fields
                    .iter()
                    .map(|f| self.index.interner.resolve(f.name));
                if let Some(best) = find_best_match(field_name, cands) {
                    diag = diag.with_help(format!("a field with a similar name exists: `{best}`"));
                }
                self.diags.emit(diag);
            }
            TypeKind::Table(_) => {
                if field_name == "count" || field_name == "len" {
                    let diag = Diagnostic::error(
                        span,
                        format!("`Table` does not expose `.{field_name}` as a field; call `.len()` instead"),
                    )
                    .with_rule("data.table.access")
                    .with_help("replace with `.len()`");
                    self.diags.emit(diag);
                } else {
                    self.diags.error(
                        span,
                        "data.table.access",
                        format!("unknown column `{field_name}` on `Table`"),
                    );
                }
            }
            TypeKind::View(_) => {
                if field_name == "count" || field_name == "len" {
                    let diag = Diagnostic::error(
                        span,
                        format!("`view` does not expose `.{field_name}` as a field; call `.len()` instead"),
                    )
                    .with_rule("data.view.usage")
                    .with_help("replace with `.len()`");
                    self.diags.emit(diag);
                } else {
                    self.diags.error(
                        span,
                        "data.view.usage",
                        format!("column `{field_name}` is not declared in `view`"),
                    );
                }
            }
            _ => {
                let bty_s = self.fmt_ty(bty);
                let mut diag = Diagnostic::error(
                    span,
                    format!("type `{bty_s}` has no field `{field_name}`"),
                )
                .with_rule("sema.field");
                let method_hint = match &self.tmeta(bty).kind {
                    TypeKind::Slice { .. }
                    | TypeKind::Vec(_)
                    | TypeKind::Array { .. }
                    | TypeKind::String
                    | TypeKind::GpuSlice { .. }
                    | TypeKind::GpuBuffer(_)
                        if field_name == "len" =>
                    {
                        Some("len()")
                    }
                    TypeKind::Primitive if bty == TypeId::STR && field_name == "len" => {
                        Some("len()")
                    }
                    TypeKind::GpuSlice { .. } if field_name == "ptr" => Some("ptr()"),
                    TypeKind::GpuBuffer(_) if field_name == "block" => Some("block()"),
                    _ => None,
                };
                if let Some(m) = method_hint {
                    diag = diag.with_help(format!("use `.{m}` instead"));
                }
                self.diags.emit(diag);
            }
        }
        TypeId::ERROR
    }

    fn check_asm_intrinsic(
        &mut self,
        eid: ExprId,
        op: crate::asm_verify::AsmIntrinsic,
        target: crate::ast::AsmTarget,
        arg_list: &[CallArg],
        span: Span,
    ) -> TypeId {
        use crate::asm_verify::AsmIntrinsic as AI;
        if !op.is_allowed_on(target) {
            self.diags.error(
                span,
                "asm.target",
                format!(
                    "intrinsic `{op:?}` is not available on target `{}`",
                    target.as_str()
                ),
            );
        }
        self.out.call_targets[eid.0 as usize] = ResolvedCall::AsmIntrinsic(op);

        let u8x16 = self.intern_local_type(
            TypeKind::AsmVec(crate::ir::IrType::V128(crate::ir::V128Lane::I8x16)),
            16,
            16,
            true,
        );
        let u16x8 = self.intern_local_type(
            TypeKind::AsmVec(crate::ir::IrType::V128(crate::ir::V128Lane::I16x8)),
            16,
            16,
            true,
        );
        let u32x4 = self.intern_local_type(
            TypeKind::AsmVec(crate::ir::IrType::V128(crate::ir::V128Lane::I32x4)),
            16,
            16,
            true,
        );
        let i32x4 = u32x4;
        let f32x4 = self.intern_local_type(
            TypeKind::AsmVec(crate::ir::IrType::V128(crate::ir::V128Lane::F32x4)),
            16,
            16,
            true,
        );
        let u8x32 = self.intern_local_type(
            TypeKind::AsmVec(crate::ir::IrType::V256(crate::ir::V256Lane::I8x32)),
            32,
            32,
            true,
        );
        let u32x8 = self.intern_local_type(
            TypeKind::AsmVec(crate::ir::IrType::V256(crate::ir::V256Lane::I32x8)),
            32,
            32,
            true,
        );
        let i32x8 = u32x8;
        let f32x8 = self.intern_local_type(
            TypeKind::AsmVec(crate::ir::IrType::V256(crate::ir::V256Lane::F32x8)),
            32,
            32,
            true,
        );

        let check_arity = |this: &mut Self, want: usize| -> bool {
            if arg_list.len() != want {
                this.diags.error(
                    span,
                    "asm.intrinsic",
                    format!("intrinsic expects {want} argument(s), found {}", arg_list.len()),
                );
                false
            } else {
                true
            }
        };

        let check_cursor_arg = |this: &mut Self, idx: usize| {
            let ct = this.check_expr(arg_list[idx].expr, None);
            if !matches!(this.tmeta(ct).kind, TypeKind::Cursor { .. }) && ct != TypeId::ERROR {
                this.diags.error(
                    arg_list[idx].span,
                    "asm.intrinsic",
                    "expected a `Cursor[T]` argument",
                );
            }
        };

        let check_typed = |this: &mut Self, idx: usize, want: TypeId| {
            let got = this.check_expr(arg_list[idx].expr, Some(want));
            if got != TypeId::ERROR && !this.types_compatible(got, want) {
                let ws = this.fmt_ty(want);
                let gs = this.fmt_ty(got);
                this.diags.error(
                    arg_list[idx].span,
                    "asm.intrinsic",
                    format!("expected `{ws}`, found `{gs}`"),
                );
            }
        };

        match op {
            // 0-arg
            AI::X86Sfence => {
                check_arity(self, 0);
                TypeId::VOID
            }
            // Scalar loads: (cur, off) -> T
            AI::Arm64LdrU8 | AI::X86LdrU8 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                TypeId::U8
            }
            AI::Arm64LdrU32 | AI::X86LdrU32 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                TypeId::U32
            }
            AI::Arm64LdrF32 | AI::X86LdrF32 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                TypeId::F32
            }
            AI::Arm64LdrU64 | AI::X86LdrU64 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                TypeId::U64
            }
            // Scalar stores: (cur, off, val) -> void
            AI::Arm64StrU8 | AI::X86StrU8 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, TypeId::U8);
                }
                TypeId::VOID
            }
            AI::Arm64StrU32 | AI::X86StrU32 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, TypeId::U32);
                }
                TypeId::VOID
            }
            AI::Arm64StrF32 | AI::X86StrF32 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, TypeId::F32);
                }
                TypeId::VOID
            }
            AI::Arm64StrU64 | AI::X86StrU64 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, TypeId::U64);
                }
                TypeId::VOID
            }
            // Scalar float math
            AI::Arm64FabsF32 | AI::Arm64FsqrtF32 => {
                if check_arity(self, 1) {
                    check_typed(self, 0, TypeId::F32);
                }
                TypeId::F32
            }
            AI::Arm64FmaxnmF32 | AI::Arm64FminnmF32 => {
                if check_arity(self, 2) {
                    check_typed(self, 0, TypeId::F32);
                    check_typed(self, 1, TypeId::F32);
                }
                TypeId::F32
            }
            AI::Arm64FmaddF32 => {
                if check_arity(self, 3) {
                    check_typed(self, 0, TypeId::F32);
                    check_typed(self, 1, TypeId::F32);
                    check_typed(self, 2, TypeId::F32);
                }
                TypeId::F32
            }
            AI::Arm64CselU32 => {
                if check_arity(self, 3) {
                    check_typed(self, 0, TypeId::BOOL);
                    check_typed(self, 1, TypeId::U32);
                    check_typed(self, 2, TypeId::U32);
                }
                TypeId::U32
            }
            AI::Arm64CselI32 => {
                if check_arity(self, 3) {
                    check_typed(self, 0, TypeId::BOOL);
                    check_typed(self, 1, TypeId::I32);
                    check_typed(self, 2, TypeId::I32);
                }
                TypeId::I32
            }
            AI::Arm64CselF32 => {
                if check_arity(self, 3) {
                    check_typed(self, 0, TypeId::BOOL);
                    check_typed(self, 1, TypeId::F32);
                    check_typed(self, 2, TypeId::F32);
                }
                TypeId::F32
            }

            // V128 loads
            AI::NeonLd1U8 | AI::SseMovdquLoadU8 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                u8x16
            }
            AI::NeonLd1U32 | AI::SseMovdquLoadU32 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                u32x4
            }
            AI::NeonLd1F32 | AI::SseMovdquLoadF32 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                f32x4
            }
            // V128 stores
            AI::NeonSt1U8 | AI::SseMovdquStoreU8 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, u8x16);
                }
                TypeId::VOID
            }
            AI::NeonSt1U32 | AI::SseMovdquStoreU32 | AI::SseMovntdqStoreU32 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, u32x4);
                }
                TypeId::VOID
            }
            AI::NeonSt1F32 | AI::SseMovdquStoreF32 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, f32x4);
                }
                TypeId::VOID
            }
            // ARM64 stnp (pair store, 32 bytes)
            AI::NeonStnpU32 => {
                if check_arity(self, 4) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, u32x4);
                    check_typed(self, 3, u32x4);
                }
                TypeId::VOID
            }
            // ARM64 ld4 / st4 (64 bytes RGBA de-interleave / re-interleave)
            AI::NeonLd4U8 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                self.intern_local_type(
                    TypeKind::Tuple(vec![u8x16, u8x16, u8x16, u8x16]),
                    64,
                    16,
                    true,
                )
            }
            AI::NeonSt4U8 => {
                if check_arity(self, 6) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, u8x16);
                    check_typed(self, 3, u8x16);
                    check_typed(self, 4, u8x16);
                    check_typed(self, 5, u8x16);
                }
                TypeId::VOID
            }
            // V128 splats
            AI::NeonDupU8 | AI::SseSet1U8 => {
                if check_arity(self, 1) {
                    check_typed(self, 0, TypeId::U8);
                }
                u8x16
            }
            AI::NeonDupU16 => {
                if check_arity(self, 1) {
                    check_typed(self, 0, TypeId::U16);
                }
                u16x8
            }
            AI::NeonDupU32 | AI::SseSet1U32 => {
                if check_arity(self, 1) {
                    check_typed(self, 0, TypeId::U32);
                }
                u32x4
            }
            AI::NeonDupF32 | AI::SseSet1F32 => {
                if check_arity(self, 1) {
                    check_typed(self, 0, TypeId::F32);
                }
                f32x4
            }
            AI::NeonConstF32x4 => {
                if check_arity(self, 4) {
                    for i in 0..4 {
                        check_typed(self, i, TypeId::F32);
                    }
                }
                f32x4
            }
            AI::NeonLaneF32 => {
                if check_arity(self, 2) {
                    check_typed(self, 0, f32x4);
                    check_typed(self, 1, TypeId::I64);
                }
                TypeId::F32
            }
            AI::NeonLaneU32 => {
                if check_arity(self, 2) {
                    check_typed(self, 0, u32x4);
                    check_typed(self, 1, TypeId::I64);
                }
                TypeId::U32
            }
            // V128 u32 ALU
            AI::NeonAddU32
            | AI::NeonSubU32
            | AI::NeonMulU32
            | AI::NeonAndU32
            | AI::NeonOrU32
            | AI::NeonXorU32
            | AI::SsePaddd
            | AI::SsePsubd
            | AI::SsePmulld
            | AI::SsePand
            | AI::SsePor
            | AI::SsePxor => {
                if check_arity(self, 2) {
                    check_typed(self, 0, u32x4);
                    check_typed(self, 1, u32x4);
                }
                u32x4
            }
            AI::NeonShrU32Imm | AI::NeonShlU32Imm | AI::SsePsrldImm | AI::SsePslldImm => {
                if check_arity(self, 2) {
                    check_typed(self, 0, u32x4);
                    check_typed(self, 1, TypeId::I64);
                }
                u32x4
            }
            AI::NeonCmeqU8 | AI::NeonTblU8 | AI::SsePcmpeqb | AI::SsePshufb => {
                if check_arity(self, 2) {
                    check_typed(self, 0, u8x16);
                    check_typed(self, 1, u8x16);
                }
                u8x16
            }
            AI::SsePmovmskb => {
                if check_arity(self, 1) {
                    check_typed(self, 0, u8x16);
                }
                TypeId::U32
            }
            // NEON widening multiply-add & narrowing shift
            AI::NeonUmlalLoU8 | AI::NeonUmlalHiU8 => {
                if check_arity(self, 3) {
                    check_typed(self, 0, u16x8);
                    check_typed(self, 1, u8x16);
                    check_typed(self, 2, u8x16);
                }
                u16x8
            }
            AI::NeonShrnLoU16 => {
                if check_arity(self, 2) {
                    check_typed(self, 0, u16x8);
                    check_typed(self, 1, TypeId::I64);
                }
                u8x16
            }
            AI::NeonShrnHiU16 => {
                if check_arity(self, 3) {
                    check_typed(self, 0, u8x16);
                    check_typed(self, 1, u16x8);
                    check_typed(self, 2, TypeId::I64);
                }
                u8x16
            }
            // V128 f32 ALU
            AI::NeonFaddF32
            | AI::NeonFsubF32
            | AI::NeonFmulF32
            | AI::NeonFdivF32
            | AI::NeonFmaxnmF32
            | AI::NeonFminnmF32
            | AI::SseAddps
            | AI::SseSubps
            | AI::SseMulps
            | AI::SseMinps
            | AI::SseMaxps => {
                if check_arity(self, 2) {
                    check_typed(self, 0, f32x4);
                    check_typed(self, 1, f32x4);
                }
                f32x4
            }
            AI::NeonFabsF32 | AI::NeonFsqrtF32 | AI::SseSqrtps => {
                if check_arity(self, 1) {
                    check_typed(self, 0, f32x4);
                }
                f32x4
            }
            AI::NeonFmlaF32 => {
                if check_arity(self, 3) {
                    check_typed(self, 0, f32x4);
                    check_typed(self, 1, f32x4);
                    check_typed(self, 2, f32x4);
                }
                f32x4
            }
            AI::NeonFcvtzsI32 | AI::SseCvttps2dq => {
                if check_arity(self, 1) {
                    check_typed(self, 0, f32x4);
                }
                i32x4
            }
            AI::NeonFcvtzuU32 => {
                if check_arity(self, 1) {
                    check_typed(self, 0, f32x4);
                }
                u32x4
            }
            AI::NeonScvtfF32 => {
                if check_arity(self, 1) {
                    check_typed(self, 0, i32x4);
                }
                f32x4
            }

            // AVX2 V256 loads/stores
            AI::Avx2VmovdquLoadU8 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                u8x32
            }
            AI::Avx2VmovdquLoadU32 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                u32x8
            }
            AI::Avx2VmovdquLoadF32 => {
                if check_arity(self, 2) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                }
                f32x8
            }
            AI::Avx2VmovdquStoreU8 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, u8x32);
                }
                TypeId::VOID
            }
            AI::Avx2VmovdquStoreU32 | AI::Avx2VmovntdqStoreU32 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, u32x8);
                }
                TypeId::VOID
            }
            AI::Avx2VmovdquStoreF32 => {
                if check_arity(self, 3) {
                    check_cursor_arg(self, 0);
                    check_typed(self, 1, TypeId::I64);
                    check_typed(self, 2, f32x8);
                }
                TypeId::VOID
            }
            // AVX2 splats
            AI::Avx2Vpbroadcastb => {
                if check_arity(self, 1) {
                    check_typed(self, 0, TypeId::U8);
                }
                u8x32
            }
            AI::Avx2Vpbroadcastd => {
                if check_arity(self, 1) {
                    check_typed(self, 0, TypeId::U32);
                }
                u32x8
            }
            AI::Avx2Vbroadcastss => {
                if check_arity(self, 1) {
                    check_typed(self, 0, TypeId::F32);
                }
                f32x8
            }
            // AVX2 u32 ALU
            AI::Avx2Vpaddd
            | AI::Avx2Vpsubd
            | AI::Avx2Vpmulld
            | AI::Avx2Vpand
            | AI::Avx2Vpor
            | AI::Avx2Vpxor => {
                if check_arity(self, 2) {
                    check_typed(self, 0, u32x8);
                    check_typed(self, 1, u32x8);
                }
                u32x8
            }
            AI::Avx2VpsrldImm | AI::Avx2VpslldImm => {
                if check_arity(self, 2) {
                    check_typed(self, 0, u32x8);
                    check_typed(self, 1, TypeId::I64);
                }
                u32x8
            }
            AI::Avx2Vpcmpeqb => {
                if check_arity(self, 2) {
                    check_typed(self, 0, u8x32);
                    check_typed(self, 1, u8x32);
                }
                u8x32
            }
            AI::Avx2Vpmovmskb => {
                if check_arity(self, 1) {
                    check_typed(self, 0, u8x32);
                }
                TypeId::U32
            }
            // AVX2 f32 ALU
            AI::Avx2Vaddps | AI::Avx2Vsubps | AI::Avx2Vmulps | AI::Avx2Vminps | AI::Avx2Vmaxps => {
                if check_arity(self, 2) {
                    check_typed(self, 0, f32x8);
                    check_typed(self, 1, f32x8);
                }
                f32x8
            }
            AI::Avx2Vsqrtps => {
                if check_arity(self, 1) {
                    check_typed(self, 0, f32x8);
                }
                f32x8
            }
            AI::Avx2Vfmadd231ps => {
                if check_arity(self, 3) {
                    check_typed(self, 0, f32x8);
                    check_typed(self, 1, f32x8);
                    check_typed(self, 2, f32x8);
                }
                f32x8
            }
            AI::Avx2Vcvttps2dq => {
                if check_arity(self, 1) {
                    check_typed(self, 0, f32x8);
                }
                i32x8
            }
        }
    }

    fn check_call(
        &mut self,
        eid: ExprId,
        callee: ExprId,
        args: IdRange,
        spread: Option<StructSpread>,
        expected: Option<TypeId>,
        span: Span,
    ) -> TypeId {
        let arg_list: &[CallArg] = &self.ast.call_args[args.as_usize()];

        // `s.blocks[N]()`, `s.blocks_mut[N]()`, `s.strided_blocks[N](off, rows, stride)`,
        // `s.strided_blocks_mut[N](off, rows, stride)` parse as a call with an indexed Field callee.
        if let ExprKind::Index(base, n_expr) = self.ast.expr(callee).kind
            && let ExprKind::Field(recv, msym) = self.ast.expr(base).kind
        {
            let mname = self.interner.resolve_sym(msym);
            if mname == "alloc" {
                let rty = self.check_expr(recv, None);
                if rty == TypeId::REGION {
                    let elem_ty = match self.ast.expr(n_expr).kind {
                        ExprKind::Ident(sym) => self
                            .index
                            .resolve_type_in_file(self.sig.header_span.file, sym)
                            .unwrap_or(TypeId::ERROR),
                        _ => TypeId::ERROR,
                    };
                    if elem_ty == TypeId::ERROR {
                        self.diags.error(
                            span,
                            "mem.region.no-escape",
                            "`Region.alloc[T](len)` requires a valid element type `T`",
                        );
                        return TypeId::ERROR;
                    }
                    if !self.tmeta(elem_ty).is_copy
                        || self.index.find_unzeroable_type(elem_ty).is_some()
                    {
                        self.diags.error(
                            span,
                            "mem.region.no-escape",
                            "`Region.alloc[T](len)` requires a zero-initializable `Copy` element type `T`",
                        );
                    }
                    let call = ResolvedCall::RegionMethod {
                        recv,
                        op: RegionOp::Alloc(elem_ty),
                    };
                    self.out.call_targets[eid.0 as usize] = call;
                    if let Some((lid, field)) = self.resolve_place(recv) {
                        self.check_borrow_conflict(lid, field, false, span);
                        self.push_borrow(lid, field, false, span);
                    }
                    if self.check_builtin_arity(span, rty, "alloc", 1, arg_list.len(), call) {
                        let lt = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                        if !lt.is_int() && lt != TypeId::ERROR {
                            self.diags.error(
                                arg_list[0].span,
                                "mem.region.no-escape",
                                "`Region.alloc[T](len)` expects an integer element count",
                            );
                        }
                    }
                    return self.intern_local_slice(elem_ty, true);
                }
            }
        }

        // `reinterpret[T](x)` parses as a call with an indexed callee.
        if let ExprKind::Index(base, target) = self.ast.expr(callee).kind
            && let ExprKind::Ident(name) = self.ast.expr(base).kind
            && self.interner.resolve_sym(name) == "reinterpret"
        {
            let Some(dst) = self.index.reinterpret_target(self.ast, target) else {
                self.diags.error(
                    span,
                    "expr.reinterpret",
                    "expected a numeric or SIMD type in `reinterpret[T]`",
                );
                return TypeId::ERROR;
            };
            if arg_list.len() != 1
                || arg_list[0].name.is_some()
                || spread.is_some()
                || arg_list[0].mode != ParamMode::Borrow
            {
                self.diags
                    .error(span, "expr.reinterpret", "expected `reinterpret[T](value)`");
                return TypeId::ERROR;
            }
            let src = self.check_expr(arg_list[0].expr, None);
            let valid = |t: TypeId| {
                t.is_numeric()
                    || self
                        .simd_shape(t)
                        .is_some_and(|(lane, _)| lane.is_numeric())
            };
            if !valid(src) || !valid(dst) || self.tmeta(src).size != self.tmeta(dst).size {
                self.diags.error(
                    span,
                    "expr.reinterpret",
                    "reinterpret requires equal-sized numeric scalars or numeric SIMD types",
                );
                return TypeId::ERROR;
            }
            self.out.call_targets[eid.0 as usize] = ResolvedCall::Reinterpret;
            return dst;
        }

        // Case 1: Qualified call `Base.method(args...)` (enum ctor, from_int, Option/Result, Type.fn, UFCS!)
        if let ExprKind::Field(base, method_sym) = self.ast.expr(callee).kind {
            let mname = self.interner.resolve_sym(method_sym);
            if let ExprKind::Ident(bsym) = self.ast.expr(base).kind {
                let bname = self.interner.resolve_sym(bsym);
                let cur_file = self.sig.header_span.file;
                // Go-style package-qualified calls: `pkg.func(...)` or `pkg.Type(...)` (`items.use.forms`).
                if let Some(target_pkg) = self.index.resolve_import(cur_file, bsym) {
                    if let Some(&fid) = self.index.pkg_fns.get(&(target_pkg, method_sym)) {
                        return self.check_direct_fn_call(eid, fid, None, &arg_list, span);
                    }
                    if let Some(&tid) = self.index.pkg_types.get(&(target_pkg, method_sym)) {
                        return self.check_type_ctor_call(eid, tid, &arg_list, spread, span);
                    }
                    self.diags.error(
                        span,
                        "items.use.forms",
                        format!("unknown item `{bname}.{mname}`"),
                    );
                    return TypeId::ERROR;
                }
                // Structured-asm ISA intrinsics (`arm64.*`, `neon.*`, `x64.*`, `sse.*`, `avx2.*`)
                // and direct target-namespaced calls (`arm64.foo(...)`, `x64.foo(...)`, `avx2.foo(...)`).
                if matches!(bname, "arm64" | "neon" | "x64" | "sse" | "avx2") {
                    if let crate::ast::FnKind::Asm(target) = self.sig.kind {
                        if let Some(op) = crate::asm_verify::AsmIntrinsic::from_ns_name(bname, mname) {
                            return self.check_asm_intrinsic(eid, op, target, arg_list, span);
                        }
                        if matches!(bname, "neon" | "sse") {
                            self.diags.error(
                                span,
                                "asm.intrinsic",
                                format!("unknown asm intrinsic `{bname}.{mname}`"),
                            );
                            return TypeId::ERROR;
                        }
                    }
                    if let Some(target) = crate::ast::AsmTarget::from_str(bname) {
                        if let Some(&asm_fid) = self.index.asm_by_target_name.get(&(target, method_sym)) {
                            return self.check_direct_fn_call(eid, asm_fid, None, arg_list, span);
                        }
                    }
                }
                // Built-in `String.with_capacity`, `String.from`, `String.from_utf8` (`types.string`)
                if bname == "String" {
                    if mname == "with_capacity" && arg_list.len() == 1 {
                        self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                        self.out.call_targets[eid.0 as usize] =
                            ResolvedCall::StringStatic(StringOp::WithCapacity);
                        return TypeId::STRING;
                    }
                    if mname == "from" && arg_list.len() == 1 {
                        let at = self.check_expr(arg_list[0].expr, Some(TypeId::STR));
                        if !self.types_compatible(at, TypeId::STR) {
                            self.diags.error(
                                arg_list[0].span,
                                "types.string",
                                "`String.from` expects a `str` argument",
                            );
                        }
                        self.out.call_targets[eid.0 as usize] =
                            ResolvedCall::StringStatic(StringOp::FromStr);
                        return TypeId::STRING;
                    }
                    if mname == "from_utf8" && arg_list.len() == 1 {
                        let at = self.check_expr(arg_list[0].expr, None);
                        if !matches!(self.tmeta(at).kind, TypeKind::Vec(TypeId::U8))
                            && at != TypeId::ERROR
                        {
                            self.diags.error(
                                arg_list[0].span,
                                "types.string",
                                "`String.from_utf8` expects an owned `Vec[u8]` argument",
                            );
                        }
                        self.consume_expr(arg_list[0].expr);
                        self.out.call_targets[eid.0 as usize] =
                            ResolvedCall::StringStatic(StringOp::FromUtf8);
                        return self.intern_local_type(
                            TypeKind::Result(TypeId::STRING, TypeId::UTF8_ERROR),
                            32,
                            8,
                            false,
                        );
                    }
                }
                // Built-in `Task.is_cancelled() -> bool` (`conc.task.ops`)
                if bname == "Task" && mname == "is_cancelled" && arg_list.is_empty() {
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::TaskIsCancelled;
                    return TypeId::BOOL;
                }
                // Built-in `Task.join_all(own tasks: Vec[Task[T]]) -> Vec[T]` (or `void` for `Task[void]`) (`conc.task.ops`)
                if bname == "Task" && mname == "join_all" && arg_list.len() == 1 {
                    let arg_ty = self.check_expr(arg_list[0].expr, None);
                    let inner_ty = match self.tmeta(arg_ty).kind {
                        TypeKind::Vec(elem) => match self.tmeta(elem).kind {
                            TypeKind::Task(t) => Some(t),
                            _ => None,
                        },
                        _ => None,
                    };
                    let Some(elem_ty) = inner_ty else {
                        self.diags.error(
                            arg_list[0].span,
                            "conc.task.ops",
                            "`Task.join_all` expects a `Vec[Task[T]]` argument",
                        );
                        return TypeId::ERROR;
                    };
                    self.consume_expr(arg_list[0].expr);
                    self.out.call_targets[eid.0 as usize] =
                        ResolvedCall::TaskJoinAll { elem_ty };
                    if elem_ty == TypeId::VOID {
                        return TypeId::VOID;
                    }
                    let out_vec_ty =
                        self.intern_local_type(TypeKind::Vec(elem_ty), 24, 8, false);
                    return out_vec_ty;
                }
                // Built-in `Option.Some(v)`, `Result.Ok(v)`, `Result.Err(e)`
                if bname == "Option" && mname == "Some" && arg_list.len() == 1 {
                    let inner_exp = expected.and_then(|t| match self.tmeta(t).kind {
                        TypeKind::Option(inner) => Some(inner),
                        _ => None,
                    });
                    self.check_expr(arg_list[0].expr, inner_exp);
                    self.consume_expr(arg_list[0].expr);
                    let opt_ty = expected.unwrap_or(TypeId::ERROR);
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::OptionSome(opt_ty);
                    return opt_ty;
                }
                let is_user_result = self.index.get_type_fast(bsym).is_some();
                if bname == "Result"
                    && ((mname == "Ok" && arg_list.len() <= 1)
                        || (mname == "Err" && arg_list.len() == 1))
                    && (!is_user_result
                        || matches!(
                            expected.map(|t| &self.tmeta(t).kind),
                            Some(TypeKind::Result(..))
                        ))
                {
                    let (ok_exp, err_exp) = match expected.map(|t| &self.tmeta(t).kind) {
                        Some(TypeKind::Result(ok, err)) => (Some(*ok), Some(*err)),
                        _ => (None, None),
                    };
                    if mname == "Ok" {
                        if let Some(arg) = arg_list.first() {
                            self.check_expr(arg.expr, ok_exp);
                            self.consume_expr(arg.expr);
                        }
                        let rt = expected.unwrap_or(TypeId::ERROR);
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::ResultOk(rt);
                        return rt;
                    } else {
                        self.check_expr(arg_list[0].expr, err_exp);
                        self.consume_expr(arg_list[0].expr);
                        let rt = expected.unwrap_or(TypeId::ERROR);
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::ResultErr(rt);
                        return rt;
                    }
                }
                // Built-in `gpu.*` shader intrinsics (`gpu.intrinsics`)
                if bname == "gpu" && self.lookup_local(bsym).is_none() {
                    if self.sig.gpu_stage.is_none() {
                        self.diags.error(
                            span,
                            "gpu.intrinsics",
                            format!("`gpu.{mname}()` can only be called inside `@gpu` functions"),
                        );
                        return TypeId::ERROR;
                    }
                    let intr = match mname {
                        "vertex_id" if arg_list.is_empty() => Some((GpuIntrinsicOp::VertexId, TypeId::U32)),
                        "instance_id" if arg_list.is_empty() => Some((GpuIntrinsicOp::InstanceId, TypeId::U32)),
                        "base_instance" if arg_list.is_empty() => Some((GpuIntrinsicOp::BaseInstance, TypeId::U32)),
                        "frag_coord" if arg_list.is_empty() => Some((
                            GpuIntrinsicOp::FragCoord,
                            self.index.lookup_type_by_str("f32x4").unwrap_or(TypeId::ERROR),
                        )),
                        "thread_id" if arg_list.is_empty() => Some((
                            GpuIntrinsicOp::ThreadId,
                            self.index.lookup_type_by_str("u32x3").unwrap_or(TypeId::ERROR),
                        )),
                        "group_id" if arg_list.is_empty() => Some((
                            GpuIntrinsicOp::GroupId,
                            self.index.lookup_type_by_str("u32x3").unwrap_or(TypeId::ERROR),
                        )),
                        "local_id" if arg_list.is_empty() => Some((
                            GpuIntrinsicOp::LocalId,
                            self.index.lookup_type_by_str("u32x3").unwrap_or(TypeId::ERROR),
                        )),
                        "group_barrier" if arg_list.is_empty() => Some((GpuIntrinsicOp::GroupBarrier, TypeId::VOID)),
                        _ => None,
                    };
                    if let Some((op, rty)) = intr {
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::GpuIntrinsic(op);
                        return rty;
                    }
                }
                // Static type-qualified `Type.method(...)` or `Enum.Variant(...)` or `Enum.from_int(...)`
                if self.lookup_local(bsym).is_none() {
                    if let Some(tid) = self.index.get_type_fast(bsym) {
                        if let Some(fid) = self.index.get_method_fast(tid, method_sym) {
                            return self.check_direct_fn_call(eid, fid, None, &arg_list, span);
                        }
                        // Built-in `SimdType.load(slice)` (`types.struct.simd`)
                        if mname == "load" && arg_list.len() == 1 {
                            if let Some((lane_ty, _)) = self.simd_shape(tid) {
                                let at = self.check_expr(arg_list[0].expr, None);
                                let ok = at == TypeId::ERROR
                                    || matches!(
                                        self.tmeta(at).kind,
                                        TypeKind::Slice { elem, .. }
                                            | TypeKind::Array { elem, .. }
                                            | TypeKind::Vec(elem)
                                            if elem == lane_ty
                                    );
                                if !ok {
                                    let l_s = self.fmt_ty(lane_ty);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.struct.simd",
                                        format!("`@simd` `.load(...)` expects a `[{l_s}]` slice or array"),
                                    );
                                }
                                self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdLoad(tid);
                                return tid;
                            }
                        }
                        if let TypeKind::Enum(em) = &self.index.type_meta(tid).kind {
                            if mname == "from_int"
                                && em.has_explicit_discriminants
                                && arg_list.len() == 1
                            {
                                let repr_ty = em.repr_ty;
                                let opt_ty = em.option_ty;
                                self.check_expr(arg_list[0].expr, Some(repr_ty));
                                self.out.call_targets[eid.0 as usize] =
                                    ResolvedCall::EnumFromInt(tid);
                                return opt_ty;
                            }
                            if let Some((vi, v)) = em
                                .variants
                                .iter()
                                .enumerate()
                                .find(|(_, v)| v.name == method_sym)
                            {
                                for (i, a) in arg_list.iter().enumerate() {
                                    self.check_expr(a.expr, v.payload.get(i).copied());
                                    self.consume_expr(a.expr);
                                }
                                self.out.call_targets[eid.0 as usize] = ResolvedCall::EnumInit {
                                    enum_ty: tid,
                                    variant_idx: vi as u32,
                                };
                                return tid;
                            }
                        }
                    }
                }
            }

            // UFCS, `set` builder chains, or built-in container methods on receiver `base.method(args...)`
            let recv_ty = self.check_expr(base, None);

            // Built-in host shader loader: `g.shader(gpu_entry_fn)` -> `GpuShader`
            if mname == "shader" && arg_list.len() == 1 {
                let cur_file = self.sig.header_span.file;
                let shader_fid = match self.ast.expr(arg_list[0].expr).kind {
                    ExprKind::Ident(fn_sym) => self.index.resolve_fn_in_file(cur_file, fn_sym),
                    ExprKind::Field(pkg_e, fn_sym) => {
                        if let ExprKind::Ident(pkg_sym) = self.ast.expr(pkg_e).kind {
                            self.index.resolve_qualified_fn(cur_file, pkg_sym, fn_sym)
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(fid) = shader_fid {
                    if let Some(st) = self.index.fns[fid.0 as usize].gpu_stage {
                        if matches!(st, GpuStage::Helper) {
                            self.diags.error(
                                arg_list[0].span,
                                "gpu.attr.entries",
                                "`g.shader(...)` requires a `@gpu(vertex)`, `@gpu(fragment)`, or `@gpu(compute)` entry point",
                            );
                        }
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::GpuShaderCompile {
                            recv: base,
                            fn_id: fid,
                        };
                        self.out.used_fns.push(fid);
                        return self
                            .index
                            .lookup_type_by_str("GpuShader")
                            .unwrap_or(TypeId::U32);
                    }
                }
            }

            // Built-in bindless texture intrinsics inside `@gpu` (`Tex2d.sample`, `Tex2dRw.read`/`write`)
            if self.sig.gpu_stage.is_some() {
                let rname = if self.tmeta(recv_ty).name != SymId::INVALID {
                    self.index.interner.resolve(self.tmeta(recv_ty).name)
                } else {
                    ""
                };
                if rname == "Tex2d" && mname == "sample" && arg_list.len() == 2 {
                    self.check_expr(arg_list[0].expr, None);
                    self.check_expr(arg_list[1].expr, None);
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::GpuTexMethod {
                        recv: base,
                        op: GpuTexOp::Sample,
                    };
                    return self.index.lookup_type_by_str("f32x4").unwrap_or(TypeId::ERROR);
                }
                if rname == "Tex3d" && mname == "sample" && arg_list.len() == 2 {
                    self.check_expr(arg_list[0].expr, None);
                    self.check_expr(arg_list[1].expr, None);
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::GpuTexMethod {
                        recv: base,
                        op: GpuTexOp::Sample3d,
                    };
                    return self.index.lookup_type_by_str("f32x4").unwrap_or(TypeId::ERROR);
                }
                if rname == "Tex2dArray" && mname == "sample" && arg_list.len() == 3 {
                    self.check_expr(arg_list[0].expr, None);
                    self.check_expr(arg_list[1].expr, None);
                    self.check_expr(arg_list[2].expr, Some(TypeId::U32));
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::GpuTexMethod {
                        recv: base,
                        op: GpuTexOp::Sample2dArray,
                    };
                    return self.index.lookup_type_by_str("f32x4").unwrap_or(TypeId::ERROR);
                }
                if rname == "TexCube" && mname == "sample" && arg_list.len() == 2 {
                    self.check_expr(arg_list[0].expr, None);
                    self.check_expr(arg_list[1].expr, None);
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::GpuTexMethod {
                        recv: base,
                        op: GpuTexOp::SampleCube,
                    };
                    return self.index.lookup_type_by_str("f32x4").unwrap_or(TypeId::ERROR);
                }
                if rname == "Tex2dRw" && mname == "read" && arg_list.len() == 1 {
                    self.check_expr(arg_list[0].expr, None);
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::GpuTexMethod {
                        recv: base,
                        op: GpuTexOp::Read,
                    };
                    return self.index.lookup_type_by_str("f32x4").unwrap_or(TypeId::ERROR);
                }
                if rname == "Tex2dRw" && mname == "write" && arg_list.len() == 2 {
                    self.check_expr(arg_list[0].expr, None);
                    self.check_expr(arg_list[1].expr, None);
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::GpuTexMethod {
                        recv: base,
                        op: GpuTexOp::Write,
                    };
                    return TypeId::VOID;
                }
            }

            // Check `set` builder chain (`items.fn.set.lowering`, `items.fn.set.finalize`, `items.fn.set.errors`).
            // Note: `ExprKind::Paren(...)` breaks the chain and forces finalization!
            let mut set_chain_root: Option<FnId> = None;
            if !matches!(self.ast.expr(base).kind, ExprKind::Paren(_)) {
                let chain_root = match self.out.call_targets[base.0 as usize] {
                    ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. } => {
                        if !self.index.fns[fid.0 as usize].set_fields.is_empty() {
                            Some(fid)
                        } else {
                            None
                        }
                    }
                    ResolvedCall::SetOverride { root_fn, .. }
                    | ResolvedCall::SetSpreadOverride { root_fn, .. } => Some(root_fn),
                    _ => None,
                };
                set_chain_root = chain_root;
                if let Some(root_fid) = chain_root {
                    let root_sig = &self.index.fns[root_fid.0 as usize];
                    if let Some((fi, sf)) = root_sig
                        .set_fields
                        .iter()
                        .enumerate()
                        .find(|(_, f)| f.name == method_sym)
                    {
                        // Check duplicate override in chain (`items.fn.set.errors`)
                        let mut cur = base;
                        loop {
                            match self.out.call_targets[cur.0 as usize] {
                                ResolvedCall::SetOverride {
                                    field_idx,
                                    base_expr,
                                    ..
                                } => {
                                    if field_idx == fi as u16 {
                                        self.diags.error(
                                            span,
                                            "items.fn.set.errors",
                                            format!(
                                                "duplicate `set` override `.{mname}(...)` in call chain"
                                            ),
                                        );
                                        break;
                                    }
                                    cur = base_expr;
                                }
                                ResolvedCall::SetSpreadOverride { base_expr, .. } => {
                                    cur = base_expr;
                                }
                                _ => break,
                            }
                        }
                        // Warn on `set_collision` if return type also has a method with this name.
                        if !root_sig.allow_set_collision
                            && self
                                .index
                                .method_by_key
                                .contains_key(&(root_sig.ret_ty, method_sym))
                        {
                            self.diags.warning(
                                span,
                                "items.fn.set.finalize",
                                format!(
                                    "`.{mname}(...)` collides with a method on the return type; wrap call in parentheses to invoke the method"
                                ),
                            );
                        }
                        if arg_list.is_empty() && sf.ty == TypeId::BOOL {
                            // 0-arg bool `set` flag shorthand: `.clip()` == `.clip(true)`
                        } else if arg_list.len() != 1 {
                            self.diags.error(
                                span,
                                "items.fn.set.errors",
                                format!(
                                    "`set` override `.{mname}(...)` expects exactly 1 argument"
                                ),
                            );
                        } else {
                            let opt_inner = match self.tmeta(sf.ty).kind {
                                TypeKind::Option(inner) => Some(inner),
                                _ => None,
                            };
                            let arg_expr = arg_list[0].expr;
                            let check_expected = match opt_inner {
                                Some(inner_ty) if !self.is_explicit_option_expr(arg_expr) => {
                                    Some(inner_ty)
                                }
                                _ => Some(sf.ty),
                            };
                            let at = self.check_expr(arg_expr, check_expected);
                            let ok = self.types_compatible(at, sf.ty)
                                || opt_inner.is_some_and(|inner_ty| {
                                    self.types_compatible(at, inner_ty)
                                });
                            if !ok {
                                let exp_s = self.fmt_ty(sf.ty);
                                let got_s = self.fmt_ty(at);
                                self.diags.error(
                                    arg_list[0].span,
                                    "items.fn.set.errors",
                                    format!(
                                        "`set` override type mismatch: expected `{exp_s}`, found `{got_s}`"
                                    ),
                                );
                            }
                        }
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::SetOverride {
                            root_fn: root_fid,
                            field_idx: fi as u16,
                            base_expr: base,
                        };
                        return root_sig.ret_ty;
                    }
                    // Check `set ..Struct as alias` whole-struct override: `call().alias(struct_val)`.
                    if let Some(spread_struct) = root_sig.set_fields.iter().find_map(|sf| {
                        if sf.spread_alias == Some(method_sym) {
                            sf.spread_struct
                        } else {
                            None
                        }
                    }) {
                        let mut cur = base;
                        loop {
                            match self.out.call_targets[cur.0 as usize] {
                                ResolvedCall::SetSpreadOverride {
                                    spread_alias,
                                    base_expr,
                                    ..
                                } => {
                                    if spread_alias == method_sym {
                                        self.diags.error(
                                            span,
                                            "items.fn.set.errors",
                                            format!(
                                                "duplicate `set` spread override `.{mname}(...)` in call chain"
                                            ),
                                        );
                                        break;
                                    }
                                    cur = base_expr;
                                }
                                ResolvedCall::SetOverride { base_expr, .. } => {
                                    cur = base_expr;
                                }
                                _ => break,
                            }
                        }
                        if !root_sig.allow_set_collision
                            && self
                                .index
                                .method_by_key
                                .contains_key(&(root_sig.ret_ty, method_sym))
                        {
                            self.diags.warning(
                                span,
                                "items.fn.set.finalize",
                                format!(
                                    "`.{mname}(...)` collides with a method on the return type; wrap call in parentheses to invoke the method"
                                ),
                            );
                        }
                        if arg_list.len() != 1 {
                            self.diags.error(
                                span,
                                "items.fn.set.errors",
                                format!(
                                    "`set` spread override `.{mname}(...)` expects exactly 1 argument"
                                ),
                            );
                        } else {
                            let at = self.check_expr(arg_list[0].expr, Some(spread_struct));
                            if !self.types_compatible(at, spread_struct) {
                                let exp_s = self.fmt_ty(spread_struct);
                                let got_s = self.fmt_ty(at);
                                self.diags.error(
                                    arg_list[0].span,
                                    "items.fn.set.errors",
                                    format!(
                                        "`set` spread override type mismatch: expected `{exp_s}`, found `{got_s}`"
                                    ),
                                );
                            }
                        }
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::SetSpreadOverride {
                            root_fn: root_fid,
                            spread_alias: method_sym,
                            spread_struct,
                            base_expr: base,
                        };
                        return root_sig.ret_ty;
                    }
                }
            }

            // Table / View column slices (`t.col.as_slice()`, `t.col.as_mut_slice()`) and
            // deterministic column reductions (`col.sum()`, `col.min()`, `col.max()`, `col.any()`, `col.all()`).
            if let ResolvedField::TableCol {
                col_idx, col_ty, ..
            }
            | ResolvedField::ViewCol {
                col_idx, col_ty, ..
            } = self.out.field_targets[base.0 as usize]
            {
                let (is_view, view_col_mut) = match self.out.field_targets[base.0 as usize] {
                    ResolvedField::ViewCol { is_mut, .. } => (true, is_mut),
                    _ => (false, true),
                };
                if mname == "as_mut_slice" && arg_list.is_empty() {
                    if is_view {
                        if !view_col_mut {
                            self.diags.error(
                                span,
                                "data.view.usage",
                                "cannot borrow read-only `view` column as `mut [T]`",
                            );
                        }
                    } else if let Some((lid, field)) = self.resolve_place(base) {
                        if !self.out.locals[lid.0 as usize].is_mut {
                            self.diags.error(
                                span,
                                "data.table.borrowing",
                                "cannot borrow immutable `Table` column as `mut [T]`",
                            );
                        }
                        self.check_borrow_conflict(lid, field, true, span);
                        self.push_borrow(lid, field, true, span);
                        if self.track_accesses {
                            let bit = 1u64 << (col_idx & 63);
                            self.accesses.push((lid, field, bit, bit));
                        }
                    }
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::TableColAsSlice {
                        col_expr: base,
                        col_idx,
                        col_ty,
                        is_view,
                    };
                    return self.intern_local_slice(col_ty, true);
                }
                let red_op = match mname {
                    "sum" => Some(ColReduceOp::Sum),
                    "min" => Some(ColReduceOp::Min),
                    "max" => Some(ColReduceOp::Max),
                    "any" => Some(ColReduceOp::Any),
                    "all" => Some(ColReduceOp::All),
                    "count" => Some(ColReduceOp::Count),
                    _ => None,
                };
                if let Some(op) = red_op {
                    if arg_list.is_empty() {
                        let ret_ty = match op {
                            ColReduceOp::Sum | ColReduceOp::Min | ColReduceOp::Max => {
                                if !col_ty.is_numeric() && col_ty != TypeId::ERROR {
                                    self.diags.error(
                                        span,
                                        "data.simd-loop.reductions",
                                        format!("column reduction `.{mname}()` requires a numeric column"),
                                    );
                                }
                                col_ty
                            }
                            ColReduceOp::Any | ColReduceOp::All | ColReduceOp::Count => {
                                if col_ty != TypeId::BOOL && col_ty != TypeId::ERROR {
                                    self.diags.error(
                                        span,
                                        "data.simd-loop.reductions",
                                        format!("column reduction `.{mname}()` requires a `bool` column"),
                                    );
                                }
                                if op == ColReduceOp::Count {
                                    TypeId::U64
                                } else {
                                    TypeId::BOOL
                                }
                            }
                        };
                        if self.track_accesses {
                            if let Some((lid, fpath)) = self.resolve_place(base) {
                                self.accesses.push((lid, fpath, 1u64 << (col_idx & 63), 0));
                            }
                        }
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::ColReduce {
                            col_expr: base,
                            col_idx,
                            col_ty,
                            is_view,
                            op,
                        };
                        return ret_ty;
                    }
                }
            }

            // Built-in container & slice methods (`Vec`, `Map`, `Region`, `Slice`, `Table`, `Channel`)
            match self.tmeta(recv_ty).kind.clone() {
                TypeKind::Vec(elem_ty) => {
                    let is_mut_op = matches!(mname, "push" | "pop" | "insert" | "remove" | "swap_remove" | "retain" | "remove_first" | "clear" | "reserve" | "resize" | "sort_by" | "sort" | "sort_by_key");
                    if is_mut_op {
                        if let Some((lid, field)) = self.resolve_place(base) {
                            if !self.out.locals[lid.0 as usize].is_mut {
                                self.diags.error(
                                    span,
                                    "types.vec",
                                    "mutating `Vec` requires a `mut` binding",
                                );
                            }
                            self.check_borrow_conflict(lid, field, true, span);
                        }
                    }
                    match mname {
                        "push" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Push,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "push", 1, arg_list.len(), call) {
                                let vmark = self.borrows.len();
                                let at = self.check_expr(arg_list[0].expr, Some(elem_ty));
                                self.check_container_store_borrow(base, arg_list[0].expr, elem_ty, vmark, arg_list[0].span);
                                self.consume_expr(arg_list[0].expr);
                                if !self.types_compatible(at, elem_ty) {
                                    let elem_s = self.fmt_ty(elem_ty);
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.vec",
                                        format!("`Vec.push` element type mismatch: expected `{elem_s}`, found `{got_s}`"),
                                    );
                                }
                            }
                            return TypeId::VOID;
                        }
                        "pop" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Pop,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "pop", 0, arg_list.len(), call);
                            return self.intern_local_option(elem_ty);
                        }
                        "insert" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Insert,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "insert", 2, arg_list.len(), call) {
                                let it = self.check_expr(arg_list[0].expr, None);
                                if !it.is_int() && it != TypeId::ERROR {
                                    self.diags.error(arg_list[0].span, "types.index", "index must be an integer");
                                }
                                let vmark = self.borrows.len();
                                let at = self.check_expr(arg_list[1].expr, Some(elem_ty));
                                self.check_container_store_borrow(base, arg_list[1].expr, elem_ty, vmark, arg_list[1].span);
                                self.consume_expr(arg_list[1].expr);
                                if !self.types_compatible(at, elem_ty) {
                                    let elem_s = self.fmt_ty(elem_ty);
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[1].span,
                                        "types.vec",
                                        format!("`Vec.insert` element type mismatch: expected `{elem_s}`, found `{got_s}`"),
                                    );
                                }
                            }
                            return TypeId::VOID;
                        }
                        "remove" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Remove,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "remove", 1, arg_list.len(), call) {
                                let it = self.check_expr(arg_list[0].expr, None);
                                if !it.is_int() && it != TypeId::ERROR {
                                    self.diags.error(arg_list[0].span, "types.index", "index must be an integer");
                                }
                            }
                            return elem_ty;
                        }
                        "swap_remove" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::SwapRemove,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "swap_remove", 1, arg_list.len(), call) {
                                let it = self.check_expr(arg_list[0].expr, None);
                                if !it.is_int() && it != TypeId::ERROR {
                                    self.diags.error(arg_list[0].span, "types.index", "index must be an integer");
                                }
                            }
                            return elem_ty;
                        }
                        "retain" | "remove_first" => {
                            let op = if mname == "retain" { VecOp::Retain } else { VecOp::RemoveFirst };
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, mname, 1, arg_list.len(), call) {
                                self.check_elem_pred_arg(arg_list[0], elem_ty, "types.vec", "Vec", mname);
                            }
                            return if op == VecOp::Retain { TypeId::VOID } else { TypeId::BOOL };
                        }
                        "index_of" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::IndexOf,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "index_of", 1, arg_list.len(), call) {
                                let at = self.check_expr(arg_list[0].expr, Some(elem_ty));
                                if !self.types_compatible(at, elem_ty) {
                                    let elem_s = self.fmt_ty(elem_ty);
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.vec",
                                        format!("`Vec.index_of` element type mismatch: expected `{elem_s}`, found `{got_s}`"),
                                    );
                                }
                            }
                            return self.intern_local_option(TypeId::U64);
                        }
                        "contains" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Contains,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "contains", 1, arg_list.len(), call) {
                                let at = self.check_expr(arg_list[0].expr, Some(elem_ty));
                                if !self.types_compatible(at, elem_ty) {
                                    let elem_s = self.fmt_ty(elem_ty);
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.vec",
                                        format!("`Vec.contains` element type mismatch: expected `{elem_s}`, found `{got_s}`"),
                                    );
                                }
                            }
                            return TypeId::BOOL;
                        }
                        "position" | "any" | "all" | "count" | "find" => {
                            let op = match mname {
                                "position" => VecOp::Position,
                                "any" => VecOp::Any,
                                "all" => VecOp::All,
                                "count" => VecOp::Count,
                                "find" => VecOp::Find,
                                _ => unreachable!(),
                            };
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if op == VecOp::Find && elem_ty != TypeId::ERROR && !self.tmeta(elem_ty).is_copy {
                                self.diags.error(
                                    span,
                                    "mem.own.affine",
                                    "`Vec.find` requires a `Copy` element type",
                                );
                            }
                            if self.check_builtin_arity(span, recv_ty, mname, 1, arg_list.len(), call) {
                                self.check_elem_pred_arg(arg_list[0], elem_ty, "types.vec", "Vec", mname);
                            }
                            return match op {
                                VecOp::Position => self.intern_local_option(TypeId::U64),
                                VecOp::Any | VecOp::All => TypeId::BOOL,
                                VecOp::Count => TypeId::U64,
                                VecOp::Find => self.intern_local_option(elem_ty),
                                _ => unreachable!(),
                            };
                        }
                        "len" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Len,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "len", 0, arg_list.len(), call);
                            return TypeId::U64;
                        }
                        "clear" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Clear,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "clear", 0, arg_list.len(), call);
                            return TypeId::VOID;
                        }
                        "rows_mut" => {
                            if let Some((lid, _)) = self.resolve_place(base) {
                                if !self.out.locals[lid.0 as usize].is_mut {
                                    self.diags.error(
                                        span,
                                        "conc.parloop.disjoint",
                                        "`Vec.rows_mut(width)` requires a `mut` binding",
                                    );
                                }
                            }
                            return self.check_rows_mut(eid, base, elem_ty, &arg_list, span);
                        }
                        "reserve" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Reserve,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "reserve", 1, arg_list.len(), call) {
                                self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                            }
                            return TypeId::VOID;
                        }
                        "resize" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Resize,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if elem_ty != TypeId::ERROR && !self.tmeta(elem_ty).is_copy {
                                self.diags.error(
                                    span,
                                    "mem.own.affine",
                                    "`Vec.resize` requires a `Copy` element type",
                                );
                            }
                            if self.check_builtin_arity(span, recv_ty, "resize", 2, arg_list.len(), call) {
                                self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                                let vmark = self.borrows.len();
                                let vt = self.check_expr(arg_list[1].expr, Some(elem_ty));
                                self.check_container_store_borrow(base, arg_list[1].expr, elem_ty, vmark, arg_list[1].span);
                                if !self.types_compatible(vt, elem_ty) {
                                    let elem_s = self.fmt_ty(elem_ty);
                                    let got_s = self.fmt_ty(vt);
                                    self.diags.error(
                                        arg_list[1].span,
                                        "types.vec",
                                        format!("`Vec.resize` fill type mismatch: expected `{elem_s}`, found `{got_s}`"),
                                    );
                                }
                            }
                            return TypeId::VOID;
                        }
                        "sort_by" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::SortBy,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "sort_by", 1, arg_list.len(), call) {
                                let expected_cmp = self.intern_local_fn_ptr(FnPtrMeta {
                                    params: vec![
                                        (ParamMode::Borrow, elem_ty),
                                        (ParamMode::Borrow, elem_ty),
                                    ],
                                    ret: TypeId::BOOL,
                                    is_extern: false,
                                });
                                let ct = self.check_expr(arg_list[0].expr, Some(expected_cmp));
                                if ct != TypeId::ERROR && !self.types_exact_eq(ct, expected_cmp) {
                                    let exp_s = self.fmt_ty(expected_cmp);
                                    let got_s = self.fmt_ty(ct);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.vec",
                                        format!("`Vec.sort_by` expects `{exp_s}`, found `{got_s}`"),
                                    );
                                }
                            }
                            return TypeId::VOID;
                        }
                        "sort" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::Sort,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "sort", 0, arg_list.len(), call);
                            if elem_ty != TypeId::ERROR && !Self::is_ord_prim(elem_ty) {
                                let elem_s = self.fmt_ty(elem_ty);
                                self.diags.error(
                                    span,
                                    "types.vec",
                                    format!("`Vec.sort` requires an ordered numeric element type (`i8..i64`, `u8..u64`, `f32`, `f64`), found `{elem_s}`"),
                                );
                            }
                            return TypeId::VOID;
                        }
                        "sort_by_key" => {
                            let mut key_ty = TypeId::ERROR;
                            let dummy_call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::SortByKey(TypeId::ERROR),
                            };
                            if self.check_builtin_arity(span, recv_ty, "sort_by_key", 1, arg_list.len(), dummy_call) {
                                let kt = self.check_expr(arg_list[0].expr, None);
                                if kt != TypeId::ERROR {
                                    if let TypeKind::FnPtr(fpm) = self.tmeta(kt).kind.clone() {
                                        if fpm.params.len() != 1
                                            || fpm.params[0].0 != ParamMode::Borrow
                                            || !self.types_exact_eq(fpm.params[0].1, elem_ty)
                                            || fpm.is_extern
                                        {
                                            let elem_s = self.fmt_ty(elem_ty);
                                            let got_s = self.fmt_ty(kt);
                                            self.diags.error(
                                                arg_list[0].span,
                                                "types.vec",
                                                format!("`Vec.sort_by_key` expects `fn({elem_s}) -> K`, found `{got_s}`"),
                                            );
                                        } else if !Self::is_ord_prim(fpm.ret) {
                                            let ret_s = self.fmt_ty(fpm.ret);
                                            self.diags.error(
                                                arg_list[0].span,
                                                "types.vec",
                                                format!("`Vec.sort_by_key` key type must be an ordered numeric type (`i8..i64`, `u8..u64`, `f32`, `f64`), found `{ret_s}`"),
                                            );
                                        } else {
                                            key_ty = fpm.ret;
                                        }
                                    } else {
                                        let elem_s = self.fmt_ty(elem_ty);
                                        let got_s = self.fmt_ty(kt);
                                        self.diags.error(
                                            arg_list[0].span,
                                            "types.vec",
                                            format!("`Vec.sort_by_key` expects `fn({elem_s}) -> K`, found `{got_s}`"),
                                        );
                                    }
                                }
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::SortByKey(key_ty),
                            };
                            return TypeId::VOID;
                        }
                        "as_mut_slice" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::AsSlice,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, mname, 0, arg_list.len(), call);
                            // Live slice locks `Vec` against structural mutation (`types.vec`)!
                            if let Some((lid, field)) = self.resolve_place(base) {
                                if !self.out.locals[lid.0 as usize].is_mut {
                                    self.diags.error(
                                        span,
                                        "types.vec",
                                        "cannot borrow immutable `Vec` as `mut [T]`",
                                    );
                                }
                                self.check_borrow_conflict(lid, field, true, span);
                                self.push_borrow(lid, field, true, span);
                            }
                            return self.intern_local_slice(elem_ty, true);
                        }
                        "as_ptr" | "as_mut_ptr" => {
                            let want_mut = mname == "as_mut_ptr";
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: if want_mut { VecOp::AsMutPtr } else { VecOp::AsPtr },
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, mname, 0, arg_list.len(), call);
                            if want_mut {
                                if let Some((lid, _)) = self.resolve_place(base) {
                                    if !self.out.locals[lid.0 as usize].is_mut {
                                        self.diags.error(
                                            span,
                                            "types.vec",
                                            "cannot take `as_mut_ptr()` of immutable `Vec`",
                                        );
                                    }
                                }
                            }
                            if self.index.profile != CompileProfile::Native
                                && !self.index.is_std_file(span.file)
                            {
                                self.diags.error(
                                    span,
                                    "ffi.profiles",
                                    format!("`Vec.{mname}()` is forbidden in the `sandbox` profile"),
                                );
                            } else if self.unsafe_depth == 0 {
                                self.diags.error(
                                    span,
                                    "ffi.ptr.quarantine",
                                    format!("`Vec.{mname}()` requires an `unsafe:` block"),
                                );
                            }
                            return self.intern_local_type(TypeKind::Ptr(elem_ty), 8, 8, true);
                        }
                        "get_unchecked" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::GetUnchecked,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.unsafe_depth == 0 {
                                self.diags.error(
                                    span,
                                    "ffi.ptr.quarantine",
                                    "`Vec.get_unchecked` requires an `unsafe:` block",
                                );
                            }
                            if self.check_builtin_arity(span, recv_ty, "get_unchecked", 1, arg_list.len(), call) {
                                let it = self.check_expr(arg_list[0].expr, None);
                                if !it.is_int() && it != TypeId::ERROR {
                                    self.diags.error(span, "types.index", "index must be an integer");
                                }
                            }
                            return elem_ty;
                        }
                        "set_unchecked" => {
                            let call = ResolvedCall::VecMethod {
                                recv: base,
                                elem_ty,
                                op: VecOp::SetUnchecked,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.unsafe_depth == 0 {
                                self.diags.error(
                                    span,
                                    "ffi.ptr.quarantine",
                                    "`Vec.set_unchecked` requires an `unsafe:` block",
                                );
                            }
                            if let Some((lid, _)) = self.resolve_place(base) {
                                if !self.out.locals[lid.0 as usize].is_mut {
                                    self.diags.error(
                                        span,
                                        "types.vec",
                                        "cannot mutate immutable `Vec` via `set_unchecked`",
                                    );
                                }
                            }
                            if self.check_builtin_arity(span, recv_ty, "set_unchecked", 2, arg_list.len(), call) {
                                let it = self.check_expr(arg_list[0].expr, None);
                                if !it.is_int() && it != TypeId::ERROR {
                                    self.diags.error(span, "types.index", "index must be an integer");
                                }
                                let vmark = self.borrows.len();
                                self.check_expr(arg_list[1].expr, Some(elem_ty));
                                self.check_container_store_borrow(base, arg_list[1].expr, elem_ty, vmark, arg_list[1].span);
                            }
                            return TypeId::VOID;
                        }
                        _ => {}
                    }
                }
                TypeKind::Map(key_ty, val_ty) => {
                    if matches!(mname, "insert" | "remove") {
                        if let Some((lid, field)) = self.resolve_place(base) {
                            if !self.out.locals[lid.0 as usize].is_mut {
                                self.diags.error(
                                    span,
                                    "types.map",
                                    format!("mutating `Map` via `.{mname}` requires a `mut` binding"),
                                );
                            }
                            self.check_borrow_conflict(lid, field, true, span);
                        }
                    }
                    match mname {
                    "insert" => {
                        let call = ResolvedCall::MapMethod {
                            recv: base,
                            key_ty,
                            val_ty,
                            op: MapOp::Insert,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "insert", 2, arg_list.len(), call) {
                            let expected_key = if key_ty == TypeId::STRING { None } else { Some(key_ty) };
                            let kmark = self.borrows.len();
                            let kt = self.check_expr(arg_list[0].expr, expected_key);
                            if key_ty != TypeId::STRING {
                                self.check_container_store_borrow(base, arg_list[0].expr, key_ty, kmark, arg_list[0].span);
                            }
                            let key_ok = if key_ty == TypeId::STRING {
                                kt == TypeId::STRING || kt == TypeId::STR || kt == TypeId::ERROR
                            } else {
                                self.types_compatible(kt, key_ty) || kt == TypeId::ERROR
                            };
                            if !key_ok {
                                self.diags.error(
                                    arg_list[0].span,
                                    "types.map",
                                    "`Map.insert` key type does not match map key type",
                                );
                            }
                            if kt == TypeId::STRING {
                                self.consume_expr(arg_list[0].expr);
                            }
                            let vmark = self.borrows.len();
                            let vt = self.check_expr(arg_list[1].expr, Some(val_ty));
                            self.check_container_store_borrow(base, arg_list[1].expr, val_ty, vmark, arg_list[1].span);
                            if !self.types_compatible(vt, val_ty) && vt != TypeId::ERROR {
                                self.diags.error(
                                    arg_list[1].span,
                                    "types.map",
                                    "`Map.insert` value type does not match map value type",
                                );
                            }
                            self.consume_expr(arg_list[1].expr);
                        }
                        return TypeId::VOID;
                    }
                    "get" => {
                        let call = ResolvedCall::MapMethod {
                            recv: base,
                            key_ty,
                            val_ty,
                            op: MapOp::Get,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "get", 1, arg_list.len(), call) {
                            let expected_key = if key_ty == TypeId::STRING { None } else { Some(key_ty) };
                            let kt = self.check_expr(arg_list[0].expr, expected_key);
                            let key_ok = if key_ty == TypeId::STRING {
                                kt == TypeId::STRING || kt == TypeId::STR || kt == TypeId::ERROR
                            } else {
                                self.types_compatible(kt, key_ty) || kt == TypeId::ERROR
                            };
                            if !key_ok {
                                self.diags.error(
                                    arg_list[0].span,
                                    "types.map",
                                    "`Map.get` key type does not match map key type",
                                );
                            }
                        }
                        let ret_inner = if val_ty == TypeId::STRING { TypeId::STR } else { val_ty };
                        return self.intern_local_option(ret_inner);
                    }
                    "contains" => {
                        let call = ResolvedCall::MapMethod {
                            recv: base,
                            key_ty,
                            val_ty,
                            op: MapOp::Contains,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "contains", 1, arg_list.len(), call) {
                            let expected_key = if key_ty == TypeId::STRING { None } else { Some(key_ty) };
                            let kt = self.check_expr(arg_list[0].expr, expected_key);
                            let key_ok = if key_ty == TypeId::STRING {
                                kt == TypeId::STRING || kt == TypeId::STR || kt == TypeId::ERROR
                            } else {
                                self.types_compatible(kt, key_ty) || kt == TypeId::ERROR
                            };
                            if !key_ok {
                                self.diags.error(
                                    arg_list[0].span,
                                    "types.map",
                                    "`Map.contains` key type does not match map key type",
                                );
                            }
                        }
                        return TypeId::BOOL;
                    }
                    "remove" => {
                        let call = ResolvedCall::MapMethod {
                            recv: base,
                            key_ty,
                            val_ty,
                            op: MapOp::Remove,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "remove", 1, arg_list.len(), call) {
                            let expected_key = if key_ty == TypeId::STRING { None } else { Some(key_ty) };
                            let kt = self.check_expr(arg_list[0].expr, expected_key);
                            let key_ok = if key_ty == TypeId::STRING {
                                kt == TypeId::STRING || kt == TypeId::STR || kt == TypeId::ERROR
                            } else {
                                self.types_compatible(kt, key_ty) || kt == TypeId::ERROR
                            };
                            if !key_ok {
                                self.diags.error(
                                    arg_list[0].span,
                                    "types.map",
                                    "`Map.remove` key type does not match map key type",
                                );
                            }
                        }
                        return TypeId::BOOL;
                    }
                    "len" => {
                        let call = ResolvedCall::MapMethod {
                            recv: base,
                            key_ty,
                            val_ty,
                            op: MapOp::Len,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "len", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    _ => {}
                }
                }
                TypeKind::String => {
                    let is_mut_op = matches!(
                        mname,
                        "push_str" | "push" | "pop" | "truncate" | "push_fmt" | "reserve" | "clear"
                    );
                    let bmark = self.borrows.len();
                    if is_mut_op {
                        if let Some((lid, field)) = self.resolve_place(base) {
                            if !self.out.locals[lid.0 as usize].is_mut {
                                self.diags.error(
                                    span,
                                    "types.string",
                                    format!("mutating `String` via `.{mname}` requires a `mut` binding"),
                                );
                            }
                            self.check_borrow_conflict(lid, field, true, span);
                            self.push_borrow(lid, field, true, span);
                        }
                    }
                    let mut_ret = match mname {
                        "len" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::Len };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "len", 0, arg_list.len(), call);
                            Some(TypeId::U64)
                        }
                        "cap" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::Cap };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "cap", 0, arg_list.len(), call);
                            Some(TypeId::U64)
                        }
                        "is_empty" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::IsEmpty };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "is_empty", 0, arg_list.len(), call);
                            Some(TypeId::BOOL)
                        }
                        "push_str" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::PushStr };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "push_str", 1, arg_list.len(), call) {
                                let at = self.check_expr(arg_list[0].expr, Some(TypeId::STR));
                                if !self.types_compatible(at, TypeId::STR) {
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.string",
                                        format!("`String.push_str` expects `str`, found `{got_s}`"),
                                    );
                                }
                            }
                            Some(TypeId::VOID)
                        }
                        "push" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::Push };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "push", 1, arg_list.len(), call) {
                                let at = self.check_expr(arg_list[0].expr, Some(TypeId::U8));
                                if !self.types_compatible(at, TypeId::U8) {
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.string",
                                        format!("`String.push` expects `u8`, found `{got_s}`"),
                                    );
                                }
                            }
                            Some(TypeId::VOID)
                        }
                        "pop" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::Pop };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "pop", 0, arg_list.len(), call);
                            Some(self.intern_local_option(TypeId::U8))
                        }
                        "truncate" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::Truncate };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "truncate", 1, arg_list.len(), call) {
                                let at = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                                if !self.types_compatible(at, TypeId::U64) {
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.string",
                                        format!("`String.truncate` expects `u64`, found `{got_s}`"),
                                    );
                                }
                            }
                            Some(TypeId::VOID)
                        }
                        "push_fmt" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::PushFmt };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_min_arity(span, recv_ty, "push_fmt", 1, arg_list.len(), call) {
                                for a in arg_list {
                                    self.check_expr(a.expr, None);
                                }
                            }
                            Some(TypeId::VOID)
                        }
                        "reserve" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::Reserve };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "reserve", 1, arg_list.len(), call) {
                                self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                            }
                            Some(TypeId::VOID)
                        }
                        "clear" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::Clear };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "clear", 0, arg_list.len(), call);
                            Some(TypeId::VOID)
                        }
                        _ => None,
                    };
                    if is_mut_op {
                        self.borrows.truncate(bmark);
                    }
                    if let Some(rt) = mut_ret {
                        return rt;
                    }
                    match mname {
                        "as_str" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::AsStr };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "as_str", 0, arg_list.len(), call);
                            if let Some((lid, field)) = self.resolve_place(base) {
                                self.check_borrow_conflict(lid, field, false, span);
                                self.push_borrow(lid, field, false, span);
                            }
                            return TypeId::STR;
                        }
                        "as_bytes" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::AsBytes };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "as_bytes", 0, arg_list.len(), call);
                            if let Some((lid, field)) = self.resolve_place(base) {
                                self.check_borrow_conflict(lid, field, false, span);
                                self.push_borrow(lid, field, false, span);
                            }
                            return self.intern_local_slice(TypeId::U8, false);
                        }
                        "into_bytes" => {
                            let call = ResolvedCall::StringMethod { recv: base, op: StringOp::IntoBytes };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "into_bytes", 0, arg_list.len(), call);
                            self.consume_expr(base);
                            return self.intern_local_vec(TypeId::U8);
                        }
                        "hash" => {
                            let call = ResolvedCall::StrMethod { recv: base, op: StrOp::Hash };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "hash", 0, arg_list.len(), call);
                            return TypeId::U64;
                        }
                        "cmp_ignore_ascii_case" => {
                            let call = ResolvedCall::StrMethod { recv: base, op: StrOp::CmpIgnoreAsciiCase };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "cmp_ignore_ascii_case", 1, arg_list.len(), call) {
                                let at = self.check_expr(arg_list[0].expr, Some(TypeId::STR));
                                if !self.types_compatible(at, TypeId::STR) {
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.string",
                                        format!("`cmp_ignore_ascii_case` expects `str`, found `{got_s}`"),
                                    );
                                }
                            }
                            return TypeId::I32;
                        }
                        "eq_ignore_ascii_case" => {
                            let call = ResolvedCall::StrMethod { recv: base, op: StrOp::EqIgnoreAsciiCase };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "eq_ignore_ascii_case", 1, arg_list.len(), call) {
                                let at = self.check_expr(arg_list[0].expr, Some(TypeId::STR));
                                if !self.types_compatible(at, TypeId::STR) {
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.string",
                                        format!("`eq_ignore_ascii_case` expects `str`, found `{got_s}`"),
                                    );
                                }
                            }
                            return TypeId::BOOL;
                        }
                        _ => {}
                    }
                }
                TypeKind::Region => {
                    if mname == "checkpoint" {
                        let call = ResolvedCall::RegionMethod { recv: base, op: RegionOp::Checkpoint };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "checkpoint", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    if mname == "format" {
                        let call = ResolvedCall::RegionMethod { recv: base, op: RegionOp::Format };
                        self.out.call_targets[eid.0 as usize] = call;
                        if let Some((lid, field)) = self.resolve_place(base) {
                            self.check_borrow_conflict(lid, field, false, span);
                            self.push_borrow(lid, field, false, span);
                        }
                        if self.check_builtin_min_arity(span, recv_ty, "format", 1, arg_list.len(), call) {
                            for a in arg_list {
                                self.check_expr(a.expr, None);
                            }
                        }
                        return TypeId::STR;
                    }
                }
                TypeKind::Array { elem, len } => match mname {
                    "len" => {
                        let call = ResolvedCall::ArrayLen(len as u64);
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "len", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    "as_mut_slice" => {
                        let call = ResolvedCall::ArrayAsSlice {
                            recv: base,
                            elem_ty: elem,
                            len,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, mname, 0, arg_list.len(), call);
                        if let Some((lid, field)) = self.resolve_place(base) {
                            if !self.out.locals[lid.0 as usize].is_mut {
                                self.diags.error(
                                    span,
                                    "types.array.ops",
                                    "cannot borrow immutable array as `mut [T]`",
                                );
                            }
                            self.check_borrow_conflict(lid, field, true, span);
                            self.push_borrow(lid, field, true, span);
                        }
                        return self.intern_local_slice(elem, true);
                    }
                    _ => {}
                },
                TypeKind::Cursor { elem, .. } => match mname {
                    "advance" => {
                        if arg_list.len() != 1 {
                            self.diags.error(
                                span,
                                "asm.cursor",
                                "`cursor.advance(N)` expects 1 argument",
                            );
                        } else {
                            let nt = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                            if !nt.is_int() && nt != TypeId::ERROR {
                                self.diags.error(
                                    arg_list[0].span,
                                    "asm.cursor",
                                    "`cursor.advance(N)` expects an integer count",
                                );
                            }
                        }
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::CursorAdvance {
                            recv: base,
                            elem_ty: elem,
                        };
                        return TypeId::VOID;
                    }
                    _ => {}
                },
                TypeKind::Slice { elem, is_mut } => match mname {
                    "cursor" => {
                        if !matches!(self.sig.kind, crate::ast::FnKind::Asm(_)) {
                            self.diags.error(
                                span,
                                "asm.cursor",
                                "`.cursor()` is only allowed inside `asm <target>.<name>` functions",
                            );
                        }
                        if !arg_list.is_empty() {
                            self.diags.error(span, "asm.cursor", "`slice.cursor()` expects 0 arguments");
                        }
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::CursorInit {
                            recv: base,
                            elem_ty: elem,
                            is_mut,
                        };
                        return self.intern_local_type(
                            TypeKind::Cursor { elem, is_mut },
                            16,
                            8,
                            false,
                        );
                    }
                    "len" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::Len };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "len", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    "fill" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::Fill };
                        self.out.call_targets[eid.0 as usize] = call;
                        if !is_mut {
                            self.diags.error(span, "types.slice", "`slice.fill` requires `mut [T]`");
                        }
                        if elem != TypeId::ERROR && !self.tmeta(elem).is_copy {
                            self.diags.error(
                                span,
                                "mem.own.affine",
                                "`slice.fill` requires a `Copy` element type",
                            );
                        }
                        if self.check_builtin_arity(span, recv_ty, "fill", 1, arg_list.len(), call) {
                            self.check_expr(arg_list[0].expr, Some(elem));
                        }
                        return TypeId::VOID;
                    }
                    "copy_from" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::CopyFrom };
                        self.out.call_targets[eid.0 as usize] = call;
                        if !is_mut {
                            self.diags.error(span, "types.slice", "`slice.copy_from` requires `mut [T]`");
                        }
                        if self.check_builtin_arity(span, recv_ty, "copy_from", 1, arg_list.len(), call) {
                            self.check_expr(arg_list[0].expr, None);
                        }
                        return TypeId::VOID;
                    }
                    "get_unchecked" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::GetUnchecked };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.unsafe_depth == 0 {
                            self.diags.error(
                                span,
                                "ffi.ptr.quarantine",
                                "`slice.get_unchecked` requires an `unsafe:` block",
                            );
                        }
                        if self.check_builtin_arity(span, recv_ty, "get_unchecked", 1, arg_list.len(), call) {
                            let it = self.check_expr(arg_list[0].expr, None);
                            if !it.is_int() && it != TypeId::ERROR {
                                self.diags.error(span, "types.index", "index must be an integer");
                            }
                        }
                        return elem;
                    }
                    "set_unchecked" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::SetUnchecked };
                        self.out.call_targets[eid.0 as usize] = call;
                        if !is_mut {
                            self.diags.error(span, "types.slice", "`slice.set_unchecked` requires `mut [T]`");
                        }
                        if self.unsafe_depth == 0 {
                            self.diags.error(
                                span,
                                "ffi.ptr.quarantine",
                                "`slice.set_unchecked` requires an `unsafe:` block",
                            );
                        }
                        if self.check_builtin_arity(span, recv_ty, "set_unchecked", 2, arg_list.len(), call) {
                            let it = self.check_expr(arg_list[0].expr, None);
                            if !it.is_int() && it != TypeId::ERROR {
                                self.diags.error(span, "types.index", "index must be an integer");
                            }
                            self.check_expr(arg_list[1].expr, Some(elem));
                        }
                        return TypeId::VOID;
                    }
                    "split_at" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::SplitAt };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "split_at", 1, arg_list.len(), call) {
                            self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                        }
                        let s = self.intern_local_slice(elem, is_mut);
                        return self.intern_local_type(TypeKind::Tuple(vec![s, s]), 32, 8, !is_mut);
                    }
                    "rows_mut" => {
                        if !is_mut {
                            self.diags.error(
                                span,
                                "conc.parloop.disjoint",
                                "`rows_mut(width)` requires a `mut [T]` slice",
                            );
                        }
                        return self.check_rows_mut(eid, base, elem, &arg_list, span);
                    }
                    "index_of" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::IndexOf };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "index_of", 1, arg_list.len(), call) {
                            let at = self.check_expr(arg_list[0].expr, Some(elem));
                            if !self.types_compatible(at, elem) {
                                let elem_s = self.fmt_ty(elem);
                                let got_s = self.fmt_ty(at);
                                self.diags.error(
                                    arg_list[0].span,
                                    "types.slice",
                                    format!("`slice.index_of` element type mismatch: expected `{elem_s}`, found `{got_s}`"),
                                );
                            }
                        }
                        return self.intern_local_option(TypeId::U64);
                    }
                    "contains" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::Contains };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "contains", 1, arg_list.len(), call) {
                            let at = self.check_expr(arg_list[0].expr, Some(elem));
                            if !self.types_compatible(at, elem) {
                                let elem_s = self.fmt_ty(elem);
                                let got_s = self.fmt_ty(at);
                                self.diags.error(
                                    arg_list[0].span,
                                    "types.slice",
                                    format!("`slice.contains` element type mismatch: expected `{elem_s}`, found `{got_s}`"),
                                );
                            }
                        }
                        return TypeId::BOOL;
                    }
                    "position" | "any" | "all" | "count" | "find" => {
                        let op = match mname {
                            "position" => SliceOp::Position,
                            "any" => SliceOp::Any,
                            "all" => SliceOp::All,
                            "count" => SliceOp::Count,
                            "find" => SliceOp::Find,
                            _ => unreachable!(),
                        };
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op };
                        self.out.call_targets[eid.0 as usize] = call;
                        if op == SliceOp::Find && elem != TypeId::ERROR && !self.tmeta(elem).is_copy {
                            self.diags.error(
                                span,
                                "mem.own.affine",
                                "`slice.find` requires a `Copy` element type",
                            );
                        }
                        if self.check_builtin_arity(span, recv_ty, mname, 1, arg_list.len(), call) {
                            self.check_elem_pred_arg(arg_list[0], elem, "types.slice", "slice", mname);
                        }
                        return match op {
                            SliceOp::Position => self.intern_local_option(TypeId::U64),
                            SliceOp::Any | SliceOp::All => TypeId::BOOL,
                            SliceOp::Count => TypeId::U64,
                            SliceOp::Find => self.intern_local_option(elem),
                            _ => unreachable!(),
                        };
                    }
                    "as_ptr" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::AsPtr };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "as_ptr", 0, arg_list.len(), call);
                        if self.index.profile != CompileProfile::Native
                            && !self.index.is_std_file(span.file)
                        {
                            self.diags.error(
                                span,
                                "ffi.profiles",
                                "`slice.as_ptr()` is forbidden in the `sandbox` profile",
                            );
                        } else if self.unsafe_depth == 0 {
                            self.diags.error(
                                span,
                                "ffi.ptr.quarantine",
                                "`slice.as_ptr()` requires an `unsafe:` block",
                            );
                        }
                        return self.intern_local_type(TypeKind::Ptr(elem), 8, 8, true);
                    }
                    "as_mut_ptr" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::AsMutPtr };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "as_mut_ptr", 0, arg_list.len(), call);
                        if !is_mut {
                            self.diags.error(
                                span,
                                "types.slice",
                                "`slice.as_mut_ptr()` requires `mut [T]`",
                            );
                        } else if self.index.profile != CompileProfile::Native
                            && !self.index.is_std_file(span.file)
                        {
                            self.diags.error(
                                span,
                                "ffi.profiles",
                                "`slice.as_mut_ptr()` is forbidden in the `sandbox` profile",
                            );
                        } else if self.unsafe_depth == 0 {
                            self.diags.error(
                                span,
                                "ffi.ptr.quarantine",
                                "`slice.as_mut_ptr()` requires an `unsafe:` block",
                            );
                        }
                        return self.intern_local_type(TypeKind::Ptr(elem), 8, 8, true);
                    }
                    "as_bytes" => {
                        let call = ResolvedCall::SliceMethod { recv: base, elem_ty: elem, op: SliceOp::AsBytes };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "as_bytes", 0, arg_list.len(), call);
                        if !self.is_pod_bytes_type(elem) {
                            self.diags.error(
                                span,
                                "builtins.as_bytes",
                                "`as_bytes` requires a POD element type without pointers or heap handles",
                            );
                            return TypeId::ERROR;
                        }
                        return self.intern_local_slice(TypeId::U8, false);
                    }
                    _ => {}
                },
                TypeKind::GpuPtr { elem, is_rw } => match mname {
                    "addr" => {
                        let call = ResolvedCall::GpuPtrMethod { recv: base, elem_ty: elem, op: GpuPtrOp::Addr };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "addr", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    "add" => {
                        let call = ResolvedCall::GpuPtrMethod { recv: base, elem_ty: elem, op: GpuPtrOp::Add };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "add", 1, arg_list.len(), call) {
                            self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                        }
                        return recv_ty;
                    }
                    "as_rw" if !is_rw => {
                        let call = ResolvedCall::GpuPtrMethod { recv: base, elem_ty: elem, op: GpuPtrOp::AsRw };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "as_rw", 0, arg_list.len(), call);
                        return self.intern_local_gpu_ptr(elem, true);
                    }
                    "as_ro" if is_rw => {
                        let call = ResolvedCall::GpuPtrMethod { recv: base, elem_ty: elem, op: GpuPtrOp::AsRo };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "as_ro", 0, arg_list.len(), call);
                        return self.intern_local_gpu_ptr(elem, false);
                    }
                    "atomic_add"
                    | "atomic_sub"
                    | "atomic_min"
                    | "atomic_max"
                    | "atomic_and"
                    | "atomic_or"
                    | "atomic_xor"
                    | "atomic_exchange"
                    | "atomic_cas"
                        if is_rw =>
                    {
                        let op = match mname {
                            "atomic_add" => GpuPtrOp::AtomicAdd,
                            "atomic_sub" => GpuPtrOp::AtomicSub,
                            "atomic_min" => GpuPtrOp::AtomicMin,
                            "atomic_max" => GpuPtrOp::AtomicMax,
                            "atomic_and" => GpuPtrOp::AtomicAnd,
                            "atomic_or" => GpuPtrOp::AtomicOr,
                            "atomic_xor" => GpuPtrOp::AtomicXor,
                            "atomic_exchange" => GpuPtrOp::AtomicExchange,
                            "atomic_cas" => GpuPtrOp::AtomicCas,
                            _ => unreachable!(),
                        };
                        if self.sig.gpu_stage.is_none() {
                            self.diags.error(
                                span,
                                "gpu.types.ptrs",
                                "GPU device atomics can only be called inside `@gpu` functions",
                            );
                        }
                        if elem != TypeId::U32 && elem != TypeId::I32 && elem != TypeId::ERROR {
                            self.diags.error(
                                span,
                                "gpu.types.ptrs",
                                "GPU device atomics require `GpuRw[u32]` or `GpuRw[i32]`",
                            );
                        }
                        let call = ResolvedCall::GpuPtrMethod { recv: base, elem_ty: elem, op };
                        self.out.call_targets[eid.0 as usize] = call;
                        let expected_args = if op == GpuPtrOp::AtomicCas { 3 } else { 2 };
                        if self.check_builtin_arity(span, recv_ty, mname, expected_args, arg_list.len(), call) {
                            self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                            self.check_expr(arg_list[1].expr, Some(elem));
                            if op == GpuPtrOp::AtomicCas {
                                self.check_expr(arg_list[2].expr, Some(elem));
                            }
                        }
                        return elem;
                    }
                    _ => {}
                },
                TypeKind::GpuSlice { elem, is_rw } => match mname {
                    "as_ro" if is_rw => {
                        let call = ResolvedCall::GpuSliceMethod { recv: base, elem_ty: elem, op: GpuSliceOp::AsRo };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "as_ro", 0, arg_list.len(), call);
                        return self.intern_local_gpu_slice(elem, false);
                    }
                    "len" => {
                        let call = ResolvedCall::GpuSliceMethod { recv: base, elem_ty: elem, op: GpuSliceOp::Len };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "len", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    "ptr" => {
                        let call = ResolvedCall::GpuSliceMethod { recv: base, elem_ty: elem, op: GpuSliceOp::Ptr };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "ptr", 0, arg_list.len(), call);
                        return self.intern_local_gpu_ptr(elem, is_rw);
                    }
                    _ => {}
                },
                TypeKind::ColMask { owner_ty, is_view } => {
                    let row_id_ty = if !is_view {
                        if let TypeKind::Table(tm) = &self.tmeta(owner_ty).kind {
                            let rt = tm.row_ty;
                            self.intern_local_row_id(rt)
                        } else {
                            TypeId::U64
                        }
                    } else {
                        TypeId::U64
                    };
                    let op = match mname {
                        "count" => Some(ColMaskOp::Count),
                        "any" => Some(ColMaskOp::Any),
                        "all" => Some(ColMaskOp::All),
                        "first" => Some(ColMaskOp::First),
                        "collect_ids" => Some(ColMaskOp::CollectIds),
                        _ => None,
                    };
                    if let Some(op) = op {
                        let call = ResolvedCall::ColMaskMethod {
                            mask_expr: base,
                            owner_ty,
                            is_view,
                            op,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, mname, 0, arg_list.len(), call);
                        return match op {
                            ColMaskOp::Count => TypeId::U64,
                            ColMaskOp::Any | ColMaskOp::All => TypeId::BOOL,
                            ColMaskOp::First => self.intern_local_option(row_id_ty),
                            ColMaskOp::CollectIds => self.intern_local_vec(row_id_ty),
                        };
                    }
                }
                TypeKind::Mask(lanes) => match mname {
                    "bits" if arg_list.is_empty() => {
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::MaskMethod {
                            recv: base,
                            lanes,
                            op: MaskOp::Bits,
                        };
                        return if lanes > 32 { TypeId::U64 } else { TypeId::U32 };
                    }
                    "any" if arg_list.is_empty() => {
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::MaskMethod {
                            recv: base,
                            lanes,
                            op: MaskOp::Any,
                        };
                        return TypeId::BOOL;
                    }
                    "all" if arg_list.is_empty() => {
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::MaskMethod {
                            recv: base,
                            lanes,
                            op: MaskOp::All,
                        };
                        return TypeId::BOOL;
                    }
                    "count" if arg_list.is_empty() => {
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::MaskMethod {
                            recv: base,
                            lanes,
                            op: MaskOp::Count,
                        };
                        return TypeId::U32;
                    }
                    "first" if arg_list.is_empty() => {
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::MaskMethod {
                            recv: base,
                            lanes,
                            op: MaskOp::First,
                        };
                        return self.intern_local_option(TypeId::U32);
                    }
                    "select" if arg_list.len() == 2 => {
                        let tty = self.check_expr(arg_list[0].expr, expected);
                        let ety = self.check_expr(arg_list[1].expr, Some(tty));
                        if tty != TypeId::ERROR && ety != TypeId::ERROR {
                            match self.simd_shape(tty) {
                                Some((_, tn)) if tn == lanes => {}
                                Some((_, tn)) => {
                                    self.diags.error(
                                        span,
                                        "expr.simd.ops",
                                        format!("`Mask[{lanes}].select(...)` does not match `@simd` lane count `{tn}`"),
                                    );
                                }
                                None => {
                                    self.diags.error(
                                        arg_list[0].span,
                                        "expr.simd.ops",
                                        "`Mask[N].select(a, b)` requires `@simd` operands",
                                    );
                                }
                            }
                            if !self.types_exact_eq(tty, ety) {
                                self.diags.error(
                                    span,
                                    "expr.simd.ops",
                                    "`Mask[N].select(a, b)` requires matching `@simd` operand types",
                                );
                            }
                        }
                        self.out.call_targets[eid.0 as usize] = ResolvedCall::MaskMethod {
                            recv: base,
                            lanes,
                            op: MaskOp::Select,
                        };
                        return tty;
                    }
                    _ => {}
                },
                TypeKind::Soa { elem, len } if mname == "store" && arg_list.len() == 1 => {
                    let at = self.check_expr(arg_list[0].expr, None);
                    let ok = at == TypeId::ERROR
                        || matches!(
                            self.tmeta(at).kind,
                            TypeKind::Slice { elem: e, is_mut: true }
                                | TypeKind::Array { elem: e, .. }
                                | TypeKind::Vec(e)
                                if self.types_exact_eq(e, elem)
                        );
                    if !ok {
                        let es = self.fmt_ty(elem);
                        self.diags.error(
                            arg_list[0].span,
                            "types.simd.soa",
                            format!("`Soa[{es}, {len}].store(...)` expects a `mut [{es}]` slice or array"),
                        );
                    }
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::SoaStore {
                        recv: base,
                        soa_ty: recv_ty,
                        elem_ty: elem,
                        len,
                    };
                    return TypeId::VOID;
                }
                TypeKind::Distinct { is_simd: true, .. }
                | TypeKind::Struct(_)
                | TypeKind::SimdVec { .. }
                    if matches!(
                        mname,
                        "dot" | "avg" | "rcp_approx" | "rsqrt_approx" | "lookup" | "slide" | "shuffle"
                    ) && self.simd_shape(recv_ty).is_some() =>
                {
                    let (lane_ty, lanes) = self.simd_shape(recv_ty).unwrap();
                    match mname {
                        "lookup" if arg_list.len() == 1 => {
                            let ity = self.check_expr(arg_list[0].expr, Some(recv_ty));
                            let ok = ity == TypeId::ERROR
                                || matches!(
                                    self.simd_shape(ity),
                                    Some((il, in_))
                                        if matches!(lane_ty, TypeId::U8 | TypeId::I8)
                                            && matches!(il, TypeId::U8 | TypeId::I8)
                                            && in_ == lanes
                                            && matches!(lanes, 16 | 32)
                                );
                            if !ok {
                                self.diags.error(
                                    span,
                                    "expr.simd.ops",
                                    "`.lookup(idx)` requires matching 16- or 32-byte `u8`/`i8` `@simd` types",
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdMethod {
                                recv: base,
                                ty: recv_ty,
                                op: SimdMethodOp::Lookup,
                            };
                            return recv_ty;
                        }
                        "slide" if arg_list.len() == 2 => {
                            let at = self.check_expr(arg_list[0].expr, Some(recv_ty));
                            self.check_expr(arg_list[1].expr, Some(TypeId::U32));
                            if at != TypeId::ERROR && !self.types_exact_eq(at, recv_ty) {
                                self.diags.error(
                                    arg_list[0].span,
                                    "expr.simd.ops",
                                    "`.slide(next, k)` requires matching `@simd` types",
                                );
                            }
                            let k_cv = self.out.expr_consts[arg_list[1].expr.0 as usize]
                                .or_else(|| match self.ast.expr(arg_list[1].expr).kind {
                                    ExprKind::Int(v) => Some(ConstVal::Int(v as i64)),
                                    _ => None,
                                });
                            if !matches!(k_cv, Some(ConstVal::Int(k)) if k >= 0 && k <= lanes as i64)
                            {
                                self.diags.error(
                                    arg_list[1].span,
                                    "expr.simd.ops",
                                    format!("`.slide(next, k)` offset `k` must be a compile-time constant in `0..={lanes}`"),
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdMethod {
                                recv: base,
                                ty: recv_ty,
                                op: SimdMethodOp::Slide,
                            };
                            return recv_ty;
                        }
                        "shuffle" => {
                            for a in arg_list {
                                self.check_expr(a.expr, Some(TypeId::U32));
                            }
                            if arg_list.len() != lanes as usize {
                                self.diags.error(
                                    span,
                                    "expr.simd.ops",
                                    format!("`.shuffle(...)` expects {lanes} lane indices, got {}", arg_list.len()),
                                );
                            } else {
                                for a in arg_list {
                                    let cv = self.out.expr_consts[a.expr.0 as usize]
                                        .or_else(|| match self.ast.expr(a.expr).kind {
                                            ExprKind::Int(v) => Some(ConstVal::Int(v as i64)),
                                            _ => None,
                                        });
                                    if !matches!(cv, Some(ConstVal::Int(k)) if k >= 0 && k < lanes as i64)
                                    {
                                        self.diags.error(
                                            a.span,
                                            "expr.simd.ops",
                                            format!("`.shuffle(...)` index must be a compile-time constant in `0..{lanes}`"),
                                        );
                                    }
                                }
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdMethod {
                                recv: base,
                                ty: recv_ty,
                                op: SimdMethodOp::Shuffle,
                            };
                            return recv_ty;
                        }
                        "dot" if arg_list.len() == 1 => {
                            let at = self.check_expr(arg_list[0].expr, Some(recv_ty));
                            if at != TypeId::ERROR && !self.types_exact_eq(at, recv_ty) {
                                self.diags.error(
                                    arg_list[0].span,
                                    "expr.simd.ops",
                                    "`.dot(other)` requires matching `@simd` types",
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdMethod {
                                recv: base,
                                ty: recv_ty,
                                op: SimdMethodOp::Dot,
                            };
                            return lane_ty;
                        }
                        "avg" if arg_list.len() == 1 => {
                            let at = self.check_expr(arg_list[0].expr, Some(recv_ty));
                            if !lane_ty.is_int() {
                                self.diags.error(
                                    span,
                                    "expr.simd.ops",
                                    "`.avg(other)` requires an integer `@simd` type",
                                );
                            } else if at != TypeId::ERROR && !self.types_exact_eq(at, recv_ty) {
                                self.diags.error(
                                    arg_list[0].span,
                                    "expr.simd.ops",
                                    "`.avg(other)` requires matching `@simd` types",
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdMethod {
                                recv: base,
                                ty: recv_ty,
                                op: SimdMethodOp::Avg,
                            };
                            return recv_ty;
                        }
                        "rcp_approx" if arg_list.is_empty() => {
                            if !lane_ty.is_float() {
                                self.diags.error(
                                    span,
                                    "expr.simd.ops",
                                    "`.rcp_approx()` requires a floating-point `@simd` type",
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdMethod {
                                recv: base,
                                ty: recv_ty,
                                op: SimdMethodOp::RcpApprox,
                            };
                            return recv_ty;
                        }
                        "rsqrt_approx" if arg_list.is_empty() => {
                            if !lane_ty.is_float() {
                                self.diags.error(
                                    span,
                                    "expr.simd.ops",
                                    "`.rsqrt_approx()` requires a floating-point `@simd` type",
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdMethod {
                                recv: base,
                                ty: recv_ty,
                                op: SimdMethodOp::RsqrtApprox,
                            };
                            return recv_ty;
                        }
                        _ => {}
                    }
                }
                TypeKind::Distinct { is_simd: true, .. }
                | TypeKind::Struct(_)
                | TypeKind::SimdVec { .. }
                    if mname == "compact"
                        && arg_list.len() == 1
                        && self.simd_shape(recv_ty).is_some() =>
                {
                    let (_, lanes) = self.simd_shape(recv_ty).unwrap();
                    let mty = self.check_expr(arg_list[0].expr, None);
                    let mask_ok = mty == TypeId::ERROR
                        || matches!(self.tmeta(mty).kind, TypeKind::Mask(n) if n == lanes);
                    if !mask_ok {
                        self.diags.error(
                            arg_list[0].span,
                            "types.simd.mask",
                            format!("`.compact(mask)` expects a `Mask[{lanes}]` argument"),
                        );
                    }
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdCompact {
                        recv: base,
                        ty: recv_ty,
                        lanes,
                    };
                    let rm = self.tmeta(recv_ty);
                    let (rsz, ral) = (rm.size, rm.align);
                    let off2 = align_up(rsz, 4);
                    let t_al = ral.max(4);
                    let t_sz = align_up(off2 + 4, t_al);
                    return self.intern_local_type(
                        TypeKind::Tuple(vec![recv_ty, TypeId::U32]),
                        t_sz,
                        t_al,
                        true,
                    );
                }
                TypeKind::Distinct { is_simd: true, .. }
                | TypeKind::Struct(_)
                | TypeKind::SimdVec { .. }
                    if mname == "store"
                        && arg_list.len() == 1
                        && self.simd_shape(recv_ty).is_some() =>
                {
                    let (lane_ty, _) = self.simd_shape(recv_ty).unwrap();
                    let at = self.check_expr(arg_list[0].expr, None);
                    let ok = at == TypeId::ERROR
                        || matches!(
                            self.tmeta(at).kind,
                            TypeKind::Slice { elem, is_mut: true }
                                | TypeKind::Array { elem, .. }
                                | TypeKind::Vec(elem)
                                if elem == lane_ty
                        );
                    if !ok {
                        let l_s = self.fmt_ty(lane_ty);
                        self.diags.error(
                            arg_list[0].span,
                            "types.struct.simd",
                            format!("`@simd` `.store(...)` expects a `mut [{l_s}]` slice or array"),
                        );
                    }
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdStore {
                        recv: base,
                        ty: recv_ty,
                    };
                    return TypeId::VOID;
                }
                TypeKind::GpuBuffer(elem) => match mname {
                    "ptr" => {
                        let call = ResolvedCall::GpuBufferMethod { recv: base, elem_ty: elem, op: GpuBufferOp::Ptr };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "ptr", 0, arg_list.len(), call);
                        return self.intern_local_gpu_ptr(elem, false);
                    }
                    "ptr_rw" => {
                        let call = ResolvedCall::GpuBufferMethod { recv: base, elem_ty: elem, op: GpuBufferOp::PtrRw };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "ptr_rw", 0, arg_list.len(), call);
                        return self.intern_local_gpu_ptr(elem, true);
                    }
                    "slice" => {
                        let call = ResolvedCall::GpuBufferMethod { recv: base, elem_ty: elem, op: GpuBufferOp::Slice };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "slice", 0, arg_list.len(), call);
                        return self.intern_local_gpu_slice(elem, false);
                    }
                    "slice_rw" => {
                        let call = ResolvedCall::GpuBufferMethod { recv: base, elem_ty: elem, op: GpuBufferOp::SliceRw };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "slice_rw", 0, arg_list.len(), call);
                        return self.intern_local_gpu_slice(elem, true);
                    }
                    "len" => {
                        let call = ResolvedCall::GpuBufferMethod { recv: base, elem_ty: elem, op: GpuBufferOp::Len };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "len", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    "block" => {
                        let call = ResolvedCall::GpuBufferMethod { recv: base, elem_ty: elem, op: GpuBufferOp::Block };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "block", 0, arg_list.len(), call);
                        return TypeId::U32;
                    }
                    "write" => {
                        let call = ResolvedCall::GpuBufferMethod { recv: base, elem_ty: elem, op: GpuBufferOp::Write };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "write", 2, arg_list.len(), call) {
                            self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                            let dty = self.check_expr(arg_list[1].expr, None);
                            let ok = dty == TypeId::ERROR
                                || match self.tmeta(dty).kind {
                                    TypeKind::Slice { elem: e, .. }
                                    | TypeKind::Array { elem: e, .. }
                                    | TypeKind::Vec(e) => self.types_compatible(e, elem),
                                    _ => false,
                                };
                            if !ok {
                                self.diags.error(
                                    span,
                                    "gpu.types.ptrs",
                                    "`GpuBuffer[T].write(offset, data)` requires `[T]`, `[T, N]`, or `Vec[T]`",
                                );
                            }
                        }
                        return TypeId::VOID;
                    }
                    "read" => {
                        let call = ResolvedCall::GpuBufferMethod { recv: base, elem_ty: elem, op: GpuBufferOp::Read };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "read", 0, arg_list.len(), call);
                        return self.intern_local_vec(elem);
                    }
                    "free" => {
                        let call = ResolvedCall::GpuBufferMethod { recv: base, elem_ty: elem, op: GpuBufferOp::Free };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "free", 1, arg_list.len(), call) {
                            self.check_expr(arg_list[0].expr, None);
                        }
                        return TypeId::VOID;
                    }
                    _ => {}
                },
                TypeKind::Primitive if recv_ty == TypeId::STR && mname == "len" => {
                    let call = ResolvedCall::SliceMethod { recv: base, elem_ty: TypeId::U8, op: SliceOp::Len };
                    self.out.call_targets[eid.0 as usize] = call;
                    self.check_builtin_arity(span, recv_ty, "len", 0, arg_list.len(), call);
                    return TypeId::U64;
                }
                TypeKind::Primitive if recv_ty == TypeId::STR && mname == "hash" => {
                    let call = ResolvedCall::StrMethod { recv: base, op: StrOp::Hash };
                    self.out.call_targets[eid.0 as usize] = call;
                    self.check_builtin_arity(span, recv_ty, "hash", 0, arg_list.len(), call);
                    return TypeId::U64;
                }
                TypeKind::Primitive if recv_ty == TypeId::STR && mname == "cmp_ignore_ascii_case" => {
                    let call = ResolvedCall::StrMethod { recv: base, op: StrOp::CmpIgnoreAsciiCase };
                    self.out.call_targets[eid.0 as usize] = call;
                    if self.check_builtin_arity(span, recv_ty, "cmp_ignore_ascii_case", 1, arg_list.len(), call) {
                        let at = self.check_expr(arg_list[0].expr, Some(TypeId::STR));
                        if !self.types_compatible(at, TypeId::STR) {
                            let got_s = self.fmt_ty(at);
                            self.diags.error(
                                arg_list[0].span,
                                "types.string",
                                format!("`str.cmp_ignore_ascii_case` expects `str`, found `{got_s}`"),
                            );
                        }
                    }
                    return TypeId::I32;
                }
                TypeKind::Primitive if recv_ty == TypeId::STR && mname == "eq_ignore_ascii_case" => {
                    let call = ResolvedCall::StrMethod { recv: base, op: StrOp::EqIgnoreAsciiCase };
                    self.out.call_targets[eid.0 as usize] = call;
                    if self.check_builtin_arity(span, recv_ty, "eq_ignore_ascii_case", 1, arg_list.len(), call) {
                        let at = self.check_expr(arg_list[0].expr, Some(TypeId::STR));
                        if !self.types_compatible(at, TypeId::STR) {
                            let got_s = self.fmt_ty(at);
                            self.diags.error(
                                arg_list[0].span,
                                "types.string",
                                format!("`str.eq_ignore_ascii_case` expects `str`, found `{got_s}`"),
                            );
                        }
                    }
                    return TypeId::BOOL;
                }
                TypeKind::Primitive if recv_ty == TypeId::U8 && mname == "to_ascii_lower" => {
                    let call = ResolvedCall::AsciiMethod { recv: base, op: AsciiOp::ToAsciiLower };
                    self.out.call_targets[eid.0 as usize] = call;
                    self.check_builtin_arity(span, recv_ty, "to_ascii_lower", 0, arg_list.len(), call);
                    return TypeId::U8;
                }
                TypeKind::Primitive if recv_ty == TypeId::U8 && mname == "to_ascii_upper" => {
                    let call = ResolvedCall::AsciiMethod { recv: base, op: AsciiOp::ToAsciiUpper };
                    self.out.call_targets[eid.0 as usize] = call;
                    self.check_builtin_arity(span, recv_ty, "to_ascii_upper", 0, arg_list.len(), call);
                    return TypeId::U8;
                }
                TypeKind::Primitive if recv_ty == TypeId::STR && mname == "as_ptr" => {
                    let call = ResolvedCall::SliceMethod { recv: base, elem_ty: TypeId::U8, op: SliceOp::AsPtr };
                    self.out.call_targets[eid.0 as usize] = call;
                    self.check_builtin_arity(span, recv_ty, "as_ptr", 0, arg_list.len(), call);
                    if self.index.profile != CompileProfile::Native
                        && !self.index.is_std_file(span.file)
                    {
                        self.diags.error(
                            span,
                            "ffi.profiles",
                            "`str.as_ptr()` is forbidden in the `sandbox` profile",
                        );
                    } else if self.unsafe_depth == 0 {
                        self.diags.error(
                            span,
                            "ffi.ptr.quarantine",
                            "`str.as_ptr()` requires an `unsafe:` block",
                        );
                    }
                    return self.intern_local_type(TypeKind::Ptr(TypeId::U8), 8, 8, true);
                }
                TypeKind::Table(tm) => {
                    let is_structural_mut = matches!(
                        mname,
                        "push" | "spawn" | "destroy" | "swap_remove" | "clear" | "reserve" | "append"
                    );
                    if self.simd_loop_depth > 0 && is_structural_mut {
                        self.diags.error(
                            span,
                            "data.simd-loop",
                            format!("structural table mutation `.{mname}` is forbidden inside `simd loop`"),
                        );
                    }
                    if is_structural_mut || mname == "set" {
                        if let Some((lid, field)) = self.resolve_place(base) {
                            if !self.out.locals[lid.0 as usize].is_mut {
                                self.diags.error(
                                    span,
                                    "data.table.access",
                                    format!("mutating `Table` via `.{mname}` requires a `mut` binding"),
                                );
                            }
                            self.check_borrow_conflict(lid, field, true, span);
                        }
                    }
                    if self.track_accesses {
                        if let Some((lid, fpath)) = self.resolve_place(base) {
                            let wm = if matches!(mname, "count" | "get" | "row" | "row_assert") {
                                0
                            } else {
                                u64::MAX
                            };
                            self.accesses.push((lid, fpath, u64::MAX, wm));
                        }
                    }
                    match mname {
                        "push" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Push };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "push", 1, arg_list.len(), call) {
                                let vmark = self.borrows.len();
                                self.check_expr(arg_list[0].expr, Some(tm.row_ty));
                                self.check_container_store_borrow(base, arg_list[0].expr, tm.row_ty, vmark, arg_list[0].span);
                                self.consume_expr(arg_list[0].expr);
                            }
                            return TypeId::U32;
                        }
                        "spawn" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Spawn };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "spawn", 1, arg_list.len(), call) {
                                let vmark = self.borrows.len();
                                self.check_expr(arg_list[0].expr, Some(tm.row_ty));
                                self.check_container_store_borrow(base, arg_list[0].expr, tm.row_ty, vmark, arg_list[0].span);
                                self.consume_expr(arg_list[0].expr);
                            }
                            return self.intern_local_handle(tm.row_ty);
                        }
                        "destroy" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Destroy };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "destroy", 1, arg_list.len(), call) {
                                let hty = self.check_expr(arg_list[0].expr, None);
                                let valid_handle = hty == TypeId::ERROR
                                    || matches!(self.tmeta(hty).kind, TypeKind::Handle(r) if r == tm.row_ty);
                                if !valid_handle {
                                    let row_s = self.fmt_ty(tm.row_ty);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "data.table.push-vs-spawn",
                                        format!("`Table[{row_s}].destroy(h)` requires a `Handle[{row_s}]`"),
                                    );
                                }
                            }
                            return TypeId::BOOL;
                        }
                        "swap_remove" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::SwapRemove };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "swap_remove", 1, arg_list.len(), call) {
                                let rty = self.check_expr(arg_list[0].expr, None);
                                let valid = rty == TypeId::ERROR
                                    || rty.is_int()
                                    || matches!(self.tmeta(rty).kind, TypeKind::RowId(r) if r == tm.row_ty);
                                if !valid {
                                    let row_s = self.fmt_ty(tm.row_ty);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "data.table.access",
                                        format!("`Table[{row_s}].swap_remove(row)` requires a `RowId[{row_s}]` or integer index"),
                                    );
                                }
                            }
                            return TypeId::BOOL;
                        }
                        "clear" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Clear };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "clear", 0, arg_list.len(), call);
                            return TypeId::VOID;
                        }
                        "reserve" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Reserve };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "reserve", 1, arg_list.len(), call) {
                                self.check_expr(arg_list[0].expr, Some(TypeId::U32));
                            }
                            return TypeId::VOID;
                        }
                        "append" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Append };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "append", 1, arg_list.len(), call) {
                                let vmark = self.borrows.len();
                                self.check_expr(arg_list[0].expr, Some(recv_ty));
                                self.check_container_store_borrow(base, arg_list[0].expr, tm.row_ty, vmark, arg_list[0].span);
                            }
                            return TypeId::VOID;
                        }
                        "get" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Get };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "get", 1, arg_list.len(), call) {
                                self.check_expr(arg_list[0].expr, Some(TypeId::U32));
                            }
                            return tm.row_ty;
                        }
                        "set" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Set };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "set", 2, arg_list.len(), call) {
                                self.check_expr(arg_list[0].expr, Some(TypeId::U32));
                                let vmark = self.borrows.len();
                                self.check_expr(arg_list[1].expr, Some(tm.row_ty));
                                self.check_container_store_borrow(base, arg_list[1].expr, tm.row_ty, vmark, arg_list[1].span);
                            }
                            return TypeId::VOID;
                        }
                        "count" | "len" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Count };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, mname, 0, arg_list.len(), call);
                            return TypeId::U32;
                        }
                        "row" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Row };
                            self.out.call_targets[eid.0 as usize] = call;
                            if let Some((lid, field)) = self.resolve_place(base) {
                                self.check_borrow_conflict(lid, field, false, span);
                                self.push_borrow(lid, field, false, span);
                            }
                            if self.check_builtin_arity(span, recv_ty, "row", 1, arg_list.len(), call) {
                                let it = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                                if !it.is_int() && it != TypeId::ERROR {
                                    self.diags.error(arg_list[0].span, "data.table.rowid", "`table.row(idx)` expects an integer index");
                                }
                            }
                            let rid = self.intern_local_row_id(tm.row_ty);
                            return self.intern_local_option(rid);
                        }
                        "row_assert" => {
                            let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::RowAssert };
                            self.out.call_targets[eid.0 as usize] = call;
                            if let Some((lid, field)) = self.resolve_place(base) {
                                self.check_borrow_conflict(lid, field, false, span);
                                self.push_borrow(lid, field, false, span);
                            }
                            if self.check_builtin_arity(span, recv_ty, "row_assert", 1, arg_list.len(), call) {
                                let it = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                                if !it.is_int() && it != TypeId::ERROR {
                                    self.diags.error(arg_list[0].span, "data.table.rowid", "`table.row_assert(idx)` expects an integer index");
                                }
                            }
                            return self.intern_local_row_id(tm.row_ty);
                        }
                        _ => {}
                    }
                }
                TypeKind::View(_) => {
                    if mname == "len" || mname == "count" {
                        let call = ResolvedCall::TableMethod { recv: base, tbl_ty: recv_ty, op: TableOp::Count };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, mname, 0, arg_list.len(), call);
                        return TypeId::U32;
                    }
                    if matches!(
                        mname,
                        "push" | "spawn" | "destroy" | "clear" | "reserve" | "append"
                    ) {
                        self.diags.error(
                            span,
                            "data.view.usage",
                            format!(
                                "structural table mutation `.{mname}` is forbidden on a `view`"
                            ),
                        );
                        return TypeId::ERROR;
                    }
                }
                TypeKind::Atomic(elem_ty) => {
                    let check_ord = |this: &mut Self, arg_expr: ExprId, arg_span: Span, kind: &str| {
                        let ot = this.check_expr(arg_expr, Some(TypeId::ORDERING));
                        if ot != TypeId::ERROR && ot != TypeId::ORDERING {
                            let gs = this.fmt_ty(ot);
                            this.diags.error(
                                arg_span,
                                "conc.atomic.ordering",
                                format!("expected `Ordering`, got `{gs}`"),
                            );
                            return;
                        }
                        if let ResolvedField::OrderingConst(v) =
                            this.out.field_targets[arg_expr.0 as usize]
                        {
                            let invalid = match kind {
                                "load" | "cas_fail" => v == 2 || v == 3, // Release or AcqRel
                                "store" => v == 1 || v == 3,             // Acquire or AcqRel
                                _ => false,
                            };
                            if invalid {
                                this.diags.error(
                                    arg_span,
                                    "conc.atomic.ordering",
                                    format!("invalid memory ordering for atomic `{kind}`"),
                                );
                            }
                        }
                    };
                    match mname {
                        "load" => {
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op: AtomicOp::Load,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "load", 1, arg_list.len(), call) {
                                check_ord(self, arg_list[0].expr, arg_list[0].span, "load");
                            }
                            return elem_ty;
                        }
                        "store" => {
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op: AtomicOp::Store,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "store", 2, arg_list.len(), call) {
                                let vt = self.check_expr(arg_list[0].expr, Some(elem_ty));
                                if vt != TypeId::ERROR && elem_ty != TypeId::ERROR && !self.types_compatible(vt, elem_ty) {
                                    let es = self.fmt_ty(elem_ty);
                                    let gs = self.fmt_ty(vt);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "conc.atomic.type",
                                        format!("`Atomic[{es}].store` expects `{es}`, got `{gs}`"),
                                    );
                                }
                                check_ord(self, arg_list[1].expr, arg_list[1].span, "store");
                            }
                            return TypeId::VOID;
                        }
                        "swap" => {
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op: AtomicOp::Swap,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "swap", 2, arg_list.len(), call) {
                                let vt = self.check_expr(arg_list[0].expr, Some(elem_ty));
                                if vt != TypeId::ERROR && elem_ty != TypeId::ERROR && !self.types_compatible(vt, elem_ty) {
                                    let es = self.fmt_ty(elem_ty);
                                    let gs = self.fmt_ty(vt);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "conc.atomic.type",
                                        format!("`Atomic[{es}].swap` expects `{es}`, got `{gs}`"),
                                    );
                                }
                                check_ord(self, arg_list[1].expr, arg_list[1].span, "rmw");
                            }
                            return elem_ty;
                        }
                        "fetch_add" | "fetch_sub" => {
                            let op = if mname == "fetch_add" {
                                AtomicOp::FetchAdd
                            } else {
                                AtomicOp::FetchSub
                            };
                            if elem_ty == TypeId::BOOL {
                                self.diags.error(
                                    span,
                                    "conc.atomic.type",
                                    format!("`Atomic[bool]` does not support `.{mname}`"),
                                );
                            }
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, mname, 2, arg_list.len(), call) {
                                let vt = self.check_expr(arg_list[0].expr, Some(elem_ty));
                                if vt != TypeId::ERROR && elem_ty != TypeId::ERROR && !self.types_compatible(vt, elem_ty) {
                                    let es = self.fmt_ty(elem_ty);
                                    let gs = self.fmt_ty(vt);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "conc.atomic.type",
                                        format!("`Atomic[{es}].{mname}` expects `{es}`, got `{gs}`"),
                                    );
                                }
                                check_ord(self, arg_list[1].expr, arg_list[1].span, "rmw");
                            }
                            return elem_ty;
                        }
                        "compare_exchange" => {
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op: AtomicOp::CompareExchange,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(
                                span,
                                recv_ty,
                                "compare_exchange",
                                4,
                                arg_list.len(),
                                call,
                            ) {
                                let e0 = self.check_expr(arg_list[0].expr, Some(elem_ty));
                                let e1 = self.check_expr(arg_list[1].expr, Some(elem_ty));
                                for (vt, sp) in [(e0, arg_list[0].span), (e1, arg_list[1].span)] {
                                    if vt != TypeId::ERROR && elem_ty != TypeId::ERROR && !self.types_compatible(vt, elem_ty) {
                                        let es = self.fmt_ty(elem_ty);
                                        let gs = self.fmt_ty(vt);
                                        self.diags.error(
                                            sp,
                                            "conc.atomic.type",
                                            format!("`Atomic[{es}].compare_exchange` expects `{es}`, got `{gs}`"),
                                        );
                                    }
                                }
                                check_ord(self, arg_list[2].expr, arg_list[2].span, "rmw");
                                check_ord(self, arg_list[3].expr, arg_list[3].span, "cas_fail");
                            }
                            return TypeId::BOOL;
                        }
                        "share" => {
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op: AtomicOp::Share,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "share", 0, arg_list.len(), call);
                            return recv_ty;
                        }
                        "wait" => {
                            if elem_ty != TypeId::U32 && elem_ty != TypeId::ERROR {
                                let es = self.fmt_ty(elem_ty);
                                self.diags.error(
                                    span,
                                    "conc.atomic.wait",
                                    format!("`.wait(...)` is only supported on `Atomic[u32]`, got `Atomic[{es}]`"),
                                );
                            }
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op: AtomicOp::Wait,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            if self.check_builtin_arity(span, recv_ty, "wait", 1, arg_list.len(), call) {
                                let vt = self.check_expr(arg_list[0].expr, Some(TypeId::U32));
                                if vt != TypeId::ERROR && !self.types_compatible(vt, TypeId::U32) {
                                    let gs = self.fmt_ty(vt);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "conc.atomic.wait",
                                        format!("`Atomic[u32].wait` expects `u32`, got `{gs}`"),
                                    );
                                }
                            }
                            return TypeId::VOID;
                        }
                        "notify_one" | "notify_all" => {
                            if elem_ty != TypeId::U32 && elem_ty != TypeId::ERROR {
                                let es = self.fmt_ty(elem_ty);
                                self.diags.error(
                                    span,
                                    "conc.atomic.wait",
                                    format!("`.{mname}()` is only supported on `Atomic[u32]`, got `Atomic[{es}]`"),
                                );
                            }
                            let op = if mname == "notify_one" {
                                AtomicOp::NotifyOne
                            } else {
                                AtomicOp::NotifyAll
                            };
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, mname, 0, arg_list.len(), call);
                            return TypeId::VOID;
                        }
                        "raw_ptr" => {
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op: AtomicOp::RawPtr,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "raw_ptr", 0, arg_list.len(), call);
                            return self.intern_local_type(TypeKind::Ptr(TypeId::U8), 8, 8, true);
                        }
                        "wake_fn" => {
                            if elem_ty != TypeId::U32 && elem_ty != TypeId::ERROR {
                                let es = self.fmt_ty(elem_ty);
                                self.diags.error(
                                    span,
                                    "conc.atomic.wait",
                                    format!("`.wake_fn()` is only supported on `Atomic[u32]`, got `Atomic[{es}]`"),
                                );
                            }
                            let call = ResolvedCall::AtomicMethod {
                                recv: base,
                                elem_ty,
                                op: AtomicOp::WakeFn,
                            };
                            self.out.call_targets[eid.0 as usize] = call;
                            self.check_builtin_arity(span, recv_ty, "wake_fn", 0, arg_list.len(), call);
                            return self.intern_local_type(TypeKind::Ptr(TypeId::U8), 8, 8, true);
                        }
                        _ => {}
                    }
                }
                TypeKind::RingTx(elem_ty) => match mname {
                    "write_slice" => {
                        let call = ResolvedCall::RingMethod {
                            recv: base,
                            elem_ty,
                            op: RingOp::WriteSlice,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "write_slice", 1, arg_list.len(), call) {
                            let mt = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                            if mt != TypeId::ERROR && !mt.is_int() {
                                let gs = self.fmt_ty(mt);
                                self.diags.error(
                                    arg_list[0].span,
                                    "conc.ring.slice",
                                    format!("`write_slice(max)` expects an integer, got `{gs}`"),
                                );
                            }
                        }
                        return self.intern_local_type(
                            TypeKind::Slice {
                                elem: elem_ty,
                                is_mut: true,
                            },
                            16,
                            8,
                            true,
                        );
                    }
                    "commit" => {
                        let call = ResolvedCall::RingMethod {
                            recv: base,
                            elem_ty,
                            op: RingOp::Commit,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "commit", 1, arg_list.len(), call) {
                            let ct = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                            if ct != TypeId::ERROR && !ct.is_int() {
                                let gs = self.fmt_ty(ct);
                                self.diags.error(
                                    arg_list[0].span,
                                    "conc.ring.slice",
                                    format!("`commit(count)` expects an integer, got `{gs}`"),
                                );
                            }
                        }
                        return TypeId::VOID;
                    }
                    "available_write" => {
                        let call = ResolvedCall::RingMethod {
                            recv: base,
                            elem_ty,
                            op: RingOp::AvailableWrite,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "available_write", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    "capacity" => {
                        let call = ResolvedCall::RingMethod {
                            recv: base,
                            elem_ty,
                            op: RingOp::Capacity,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "capacity", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    _ => {}
                },
                TypeKind::RingRx(elem_ty) => match mname {
                    "read_slice" => {
                        let call = ResolvedCall::RingMethod {
                            recv: base,
                            elem_ty,
                            op: RingOp::ReadSlice,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "read_slice", 1, arg_list.len(), call) {
                            let mt = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                            if mt != TypeId::ERROR && !mt.is_int() {
                                let gs = self.fmt_ty(mt);
                                self.diags.error(
                                    arg_list[0].span,
                                    "conc.ring.slice",
                                    format!("`read_slice(max)` expects an integer, got `{gs}`"),
                                );
                            }
                        }
                        return self.intern_local_type(
                            TypeKind::Slice {
                                elem: elem_ty,
                                is_mut: false,
                            },
                            16,
                            8,
                            true,
                        );
                    }
                    "consume" => {
                        let call = ResolvedCall::RingMethod {
                            recv: base,
                            elem_ty,
                            op: RingOp::Consume,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "consume", 1, arg_list.len(), call) {
                            let ct = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
                            if ct != TypeId::ERROR && !ct.is_int() {
                                let gs = self.fmt_ty(ct);
                                self.diags.error(
                                    arg_list[0].span,
                                    "conc.ring.slice",
                                    format!("`consume(count)` expects an integer, got `{gs}`"),
                                );
                            }
                        }
                        return TypeId::VOID;
                    }
                    "available_read" => {
                        let call = ResolvedCall::RingMethod {
                            recv: base,
                            elem_ty,
                            op: RingOp::AvailableRead,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "available_read", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    "capacity" => {
                        let call = ResolvedCall::RingMethod {
                            recv: base,
                            elem_ty,
                            op: RingOp::Capacity,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "capacity", 0, arg_list.len(), call);
                        return TypeId::U64;
                    }
                    _ => {}
                },
                TypeKind::TripleWriter(container_ty) => match mname {
                    "back" => {
                        let call = ResolvedCall::TripleMethod {
                            recv: base,
                            container_ty,
                            op: TripleOp::Back,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "back", 0, arg_list.len(), call);
                        return container_ty;
                    }
                    "publish" => {
                        let call = ResolvedCall::TripleMethod {
                            recv: base,
                            container_ty,
                            op: TripleOp::Publish,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "publish", 0, arg_list.len(), call);
                        return TypeId::VOID;
                    }
                    _ => {}
                },
                TypeKind::TripleReader(container_ty) => match mname {
                    "front" => {
                        let call = ResolvedCall::TripleMethod {
                            recv: base,
                            container_ty,
                            op: TripleOp::Front,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "front", 0, arg_list.len(), call);
                        return container_ty;
                    }
                    "swap" => {
                        let call = ResolvedCall::TripleMethod {
                            recv: base,
                            container_ty,
                            op: TripleOp::Swap,
                        };
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "swap", 0, arg_list.len(), call);
                        return TypeId::BOOL;
                    }
                    _ => {}
                },
                TypeKind::Task(inner) => {
                    if mname == "join" {
                        let call = ResolvedCall::TaskJoin(base);
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, mname, 0, arg_list.len(), call);
                        self.consume_expr(base);
                        return inner;
                    }
                    if mname == "try_take" {
                        let call = ResolvedCall::TaskTryTake(base);
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "try_take", 0, arg_list.len(), call);
                        return self.intern_local_option(inner);
                    }
                    if mname == "cancel" {
                        let call = ResolvedCall::TaskCancel(base);
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "cancel", 0, arg_list.len(), call);
                        return TypeId::VOID;
                    }
                }
                TypeKind::Flags(fm) => {
                    if mname == "bits" {
                        let call = ResolvedCall::FlagsBits(base);
                        self.out.call_targets[eid.0 as usize] = call;
                        self.check_builtin_arity(span, recv_ty, "bits", 0, arg_list.len(), call);
                        return fm.repr_ty;
                    }
                    if mname == "has" {
                        let call = ResolvedCall::FlagsHas(base);
                        self.out.call_targets[eid.0 as usize] = call;
                        if self.check_builtin_arity(span, recv_ty, "has", 1, arg_list.len(), call) {
                            self.check_expr(arg_list[0].expr, Some(recv_ty));
                        }
                        return TypeId::BOOL;
                    }
                }
                _ => {}
            }
            // Check `Type.method(receiver, args...)` first (`items.fn.qualified`),
            // then free `method(receiver, args...)` in current package (`items.fn.ufcs`),
            // then free `method(receiver, args...)` in receiver's defining package (`items.use.ufcs-pkg`).
            let cur_file = self.sig.header_span.file;
            if let Some(fid) = self.index.get_method_fast(recv_ty, method_sym) {
                return self.check_direct_fn_call(eid, fid, Some(base), &arg_list, span);
            }
            if let Some(fid) = self.index.resolve_fn_in_file(cur_file, method_sym) {
                return self.check_direct_fn_call(eid, fid, Some(base), &arg_list, span);
            }
            if let Some(def_pkg) = self.index.type_pkg(recv_ty) {
                if let Some(&fid) = self.index.pkg_fns.get(&(def_pkg, method_sym)) {
                    return self.check_direct_fn_call(eid, fid, Some(base), &arg_list, span);
                }
            }
            if mname == "debug" && arg_list.is_empty() {
                self.out.call_targets[eid.0 as usize] = ResolvedCall::UfcsDebug(base);
                return recv_ty;
            }
            if mname == "clone" {
                if !arg_list.is_empty() {
                    self.diags.error(span, "builtins.clone", "`.clone()` expects 0 arguments");
                }
                return self.finish_clone_call(eid, base, recv_ty, span);
            }
            if mname == "as_bytes" && arg_list.is_empty() {
                if recv_ty == TypeId::STR {
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::SliceMethod {
                        recv: base,
                        elem_ty: TypeId::U8,
                        op: SliceOp::AsBytes,
                    };
                    return self.intern_local_slice(TypeId::U8, false);
                }
                if !self.is_pod_bytes_type(recv_ty) {
                    self.diags.error(
                        span,
                        "builtins.as_bytes",
                        "`as_bytes` requires a POD value without pointers or heap handles",
                    );
                    return TypeId::ERROR;
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::AsBytes {
                    arg: base,
                    arg_ty: recv_ty,
                };
                return self.intern_local_slice(TypeId::U8, false);
            }
            if let Some(op) = lookup_poly_math(mname) {
                return self.check_poly_math_call(eid, op, Some((base, recv_ty)), &arg_list, span);
            }
            if mname == "sincos" && arg_list.is_empty() && recv_ty.is_numeric() {
                let res_ty = if recv_ty == TypeId::F32 {
                    TypeId::F32
                } else {
                    TypeId::F64
                };
                let (sz, al) = if res_ty == TypeId::F32 { (8, 4) } else { (16, 8) };
                self.out.call_targets[eid.0 as usize] = ResolvedCall::UfcsMathSinCos(base);
                return self.intern_local_type(
                    TypeKind::Tuple(vec![res_ty, res_ty]),
                    sz,
                    al,
                    true,
                );
            }
            if let Some(rt) = lookup_math_intrinsic(mname) {
                let res_ty = if recv_ty == TypeId::F32 {
                    TypeId::F32
                } else {
                    TypeId::F64
                };
                for a in arg_list {
                    self.check_expr(a.expr, Some(res_ty));
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::UfcsRuntime {
                    func: rt,
                    receiver: base,
                };
                return res_ty;
            }
            // UFCS bit-scan / popcount intrinsics (`x.ctz()`, `x.clz()`, `x.popcnt()`)
            if let Some(bit_op) = match mname {
                "ctz" => Some(BitOp::Ctz),
                "clz" => Some(BitOp::Clz),
                "popcnt" => Some(BitOp::Popcnt),
                _ => None,
            } {
                if !arg_list.is_empty() {
                    self.diags.error(
                        span,
                        "expr.call",
                        format!("`.{mname}()` expects 0 arguments"),
                    );
                }
                let base_ty = self.index.peel_distinct(recv_ty);
                if recv_ty != TypeId::ERROR && !base_ty.is_int() {
                    self.diags.error(
                        span,
                        "expr.call",
                        format!("`.{mname}()` requires an integer receiver"),
                    );
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::BitIntrinsic {
                    op: bit_op,
                    arg_ty: base_ty,
                    ufcs_recv: Some(base),
                };
                return TypeId::U32;
            }
            // UFCS compile-time reflection intrinsics (`val.size_of()`, `val.field_name(0)`, etc.)
            if arg_list.len() <= 1 {
                let extra = arg_list.first().map(|a| a.expr);
                if let Some(rty) = self.try_emit_comptime_reflection(eid, mname, recv_ty, extra) {
                    return rty;
                }
            }
            if let TypeKind::Struct(sm) = &self.tmeta(recv_ty).kind {
                if let Some((offset, field_ty)) = sm
                    .fields
                    .iter()
                    .find(|f| f.name == method_sym)
                    .map(|f| (f.offset, f.ty))
                {
                    if matches!(self.tmeta(field_ty).kind, TypeKind::FnPtr(_)) {
                        self.out.field_targets[callee.0 as usize] =
                            ResolvedField::StructField { offset, field_ty };
                        self.out.expr_types[callee.0 as usize] = field_ty;
                        return self.check_indirect_fn_call(eid, callee, field_ty, &arg_list, span);
                    }
                }
            }
            if let Some(root_fid) = set_chain_root {
                let root_sig = &self.index.fns[root_fid.0 as usize];
                let root_name = self.index.interner.resolve(root_sig.name);
                // Find closest `set` parameter (prefix/substring match first, then Levenshtein <= 2).
                let mut best: Option<(&str, usize)> = None;
                for sf in &root_sig.set_fields {
                    let cand = self.index.interner.resolve(sf.name);
                    let score = if mname.starts_with(cand) || cand.starts_with(mname) {
                        0
                    } else {
                        let d = crate::diag::edit_distance(mname, cand);
                        if d <= 2 { d + 1 } else { usize::MAX }
                    };
                    if score < best.map_or(usize::MAX, |(_, b)| b) {
                        best = Some((cand, score));
                    }
                }
                let mut diag = Diagnostic::error(
                    span,
                    format!("no `set` parameter or method `{mname}` on `{root_name}`"),
                )
                .with_rule("items.fn.set.errors")
                .with_primary_label(format!("unknown builder parameter `.{mname}(...)`"));
                if let Some((cand, _)) = best {
                    diag = diag.with_help(format!("did you mean `.{cand}(...)`?"));
                }
                self.diags.emit(diag);
                return TypeId::ERROR;
            }
            self.diags.error(
                span,
                "items.fn.ufcs",
                format!("no method or UFCS function `{mname}`"),
            );
            return TypeId::ERROR;
        }

        // Case 2: Simple identifier call `foo(args...)` (local fn ptr, free fn, struct ctor, or builtin intrinsic)
        if let ExprKind::Ident(sym) = self.ast.expr(callee).kind {
            if let Some(lid) = self.lookup_local(sym) {
                let lty = self.out.locals[lid.0 as usize].ty;
                if matches!(self.tmeta(lty).kind, TypeKind::FnPtr(_)) {
                    let cty = self.check_expr(callee, None);
                    return self.check_indirect_fn_call(eid, callee, cty, &arg_list, span);
                }
            }
            let name = self.interner.resolve_sym(sym);

            // Built-in smart `assert(expr, msg...)` (`test.assert`)
            if name == "assert" {
                if arg_list.is_empty() {
                    self.diags.error(
                        span,
                        "test.assert",
                        "`assert` requires at least 1 argument: `assert(cond, msg...)`",
                    );
                    return TypeId::ERROR;
                }
                let cond_ty = self.check_expr(arg_list[0].expr, Some(TypeId::BOOL));
                if cond_ty != TypeId::BOOL && cond_ty != TypeId::ERROR {
                    let got_s = self.fmt_ty(cond_ty);
                    self.diags.error(
                        arg_list[0].span,
                        "test.assert",
                        format!("`assert` condition must be `bool`, found `{got_s}`"),
                    );
                }
                for a in &arg_list[1..] {
                    self.check_expr(a.expr, None);
                }
                self.nonzero_mask |= self.collect_cmp_zero_mask(arg_list[0].expr, false);
                self.out.call_targets[eid.0 as usize] = ResolvedCall::BuiltinAssert;
                return TypeId::VOID;
            }
            // Comptime `static_assert(cond, "msg"?)` inside function bodies (`test.assert`)
            if name == "static_assert" {
                eval_static_assert(
                    self.index,
                    self.interner,
                    self.full_src,
                    self.ast,
                    &arg_list,
                    span,
                    self.diags,
                );
                self.out.call_targets[eid.0 as usize] = ResolvedCall::Noop;
                return TypeId::VOID;
            }
            // Comptime reflection intrinsics (`refl.comptime` — supports both type names and value expressions)
            if matches!(
                name,
                "size_of"
                    | "align_of"
                    | "type_id"
                    | "simd_lanes"
                    | "simd_registers"
                    | "field_count"
                    | "field_offset"
                    | "column_count"
                    | "variant_count"
                    | "variant_value"
                    | "type_name"
                    | "field_name"
                    | "variant_name"
                    | "column_name"
            ) && !arg_list.is_empty()
                && arg_list.len() <= 2
            {
                let extra = arg_list.get(1).map(|a| a.expr);
                if let Some(tid) =
                    resolve_comptime_type_arg(self.index, self.interner, self.ast, arg_list[0].expr)
                {
                    if let Some(rty) = self.try_emit_comptime_reflection(eid, name, tid, extra) {
                        return rty;
                    }
                }
                // Fall back to reflecting on the type of a value expression (`size_of(x)`).
                let vty = self.check_expr(arg_list[0].expr, None);
                if let Some(rty) = self.try_emit_comptime_reflection(eid, name, vty, extra) {
                    return rty;
                }
            }
            // Built-in I/O & Debug (`builtins.io`)
            if name == "zip" {
                self.diags.error(
                    span,
                    "data.simd-loop",
                    "`zip(...)` is only valid as the iterator of `simd loop` or `par simd loop`",
                );
                return TypeId::ERROR;
            }
            if name == "fields_of" {
                self.diags.error(
                    span,
                    "refl.unroll",
                    "`fields_of(...)` is only valid as the iterator of `loop field in fields_of(...)`",
                );
                return TypeId::ERROR;
            }
            if name == "String" && arg_list.is_empty() {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "heap allocation (`String()`) is forbidden inside `simd loop`",
                    );
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::StringStatic(StringOp::New);
                return TypeId::STRING;
            }
            if name == "format" && !arg_list.is_empty() {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "heap allocation (`format`) is forbidden inside `simd loop`",
                    );
                }
                self.check_print_args("format", arg_list);
                self.out.call_targets[eid.0 as usize] = ResolvedCall::BuiltinFormat;
                return TypeId::STRING;
            }
            if name == "fmt" {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "heap allocation (`fmt`) is forbidden inside `simd loop`",
                    );
                }
                for a in arg_list {
                    self.check_fmt_arg("fmt", a.expr, a.span, false);
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::BuiltinFmt;
                return TypeId::STRING;
            }
            if name == "print" || name == "write" {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "I/O (`print`/`write`) is forbidden inside `simd loop`",
                    );
                }
                self.check_print_args(name, arg_list);
                self.out.call_targets[eid.0 as usize] = ResolvedCall::BuiltinPrint {
                    newline: name == "print",
                };
                return TypeId::VOID;
            }
            if name == "debug" && arg_list.len() == 1 {
                let t = self.check_expr(arg_list[0].expr, None);
                self.out.call_targets[eid.0 as usize] = ResolvedCall::BuiltinDebug;
                return t;
            }
            if name == "clone" && arg_list.len() == 1 {
                let arg = arg_list[0].expr;
                let t = self.check_expr(arg, None);
                return self.finish_clone_call(eid, arg, t, span);
            }
            if name == "as_bytes" && arg_list.len() == 1 {
                let arg = arg_list[0].expr;
                let t = self.check_expr(arg, None);
                let slice_elem = match self.tmeta(t).kind {
                    TypeKind::Slice { elem, .. } => Some(elem),
                    TypeKind::Primitive if t == TypeId::STR => Some(TypeId::U8),
                    _ => None,
                };
                if let Some(elem) = slice_elem {
                    if !self.is_pod_bytes_type(elem) {
                        self.diags.error(
                            span,
                            "builtins.as_bytes",
                            "`as_bytes` requires a POD element type without pointers or heap handles",
                        );
                        return TypeId::ERROR;
                    }
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::SliceMethod {
                        recv: arg,
                        elem_ty: elem,
                        op: SliceOp::AsBytes,
                    };
                    return self.intern_local_slice(TypeId::U8, false);
                }
                if !self.is_pod_bytes_type(t) {
                    self.diags.error(
                        span,
                        "builtins.as_bytes",
                        "`as_bytes` requires a POD value without pointers or heap handles",
                    );
                    return TypeId::ERROR;
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::AsBytes {
                    arg,
                    arg_ty: t,
                };
                return self.intern_local_slice(TypeId::U8, false);
            }
            // `Region(cap)` constructor (`mem.region`) and `sincos(x) -> (f64, f64)` intrinsic
            if name == "Region" {
                for a in arg_list {
                    self.check_expr(a.expr, Some(TypeId::U64));
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::ContainerInit(TypeId::REGION);
                return TypeId::REGION;
            }
            if let Some(op) = lookup_poly_math(name) {
                return self.check_poly_math_call(eid, op, None, &arg_list, span);
            }
            // Built-in `Some(v)`, `Ok(v)`, `Err(e)` constructors
            if name == "Some" && arg_list.len() == 1 {
                let inner_exp = expected.and_then(|t| match self.tmeta(t).kind {
                    TypeKind::Option(inner) => Some(inner),
                    _ => None,
                });
                let vty = self.check_expr(arg_list[0].expr, inner_exp);
                self.consume_expr(arg_list[0].expr);
                let opt_ty = expected.unwrap_or_else(|| {
                    let vm = self.tmeta(vty).clone();
                    let align = vm.align.max(1);
                    let p_off = (1u32 + align - 1) & !(align - 1);
                    let size = ((p_off + vm.size) + align - 1) & !(align - 1);
                    self.intern_local_type(TypeKind::Option(vty), size, align, vm.is_copy)
                });
                self.out.call_targets[eid.0 as usize] = ResolvedCall::OptionSome(opt_ty);
                return opt_ty;
            }
            if (name == "Ok" && arg_list.len() <= 1) || (name == "Err" && arg_list.len() == 1) {
                let (ok_exp, err_exp) = match expected.map(|t| &self.tmeta(t).kind) {
                    Some(TypeKind::Result(ok, err)) => (Some(*ok), Some(*err)),
                    _ => (None, None),
                };
                if name == "Ok" {
                    if let Some(arg) = arg_list.first() {
                        self.check_expr(arg.expr, ok_exp);
                        self.consume_expr(arg.expr);
                    }
                    let rt = expected.unwrap_or(TypeId::ERROR);
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::ResultOk(rt);
                    return rt;
                } else {
                    self.check_expr(arg_list[0].expr, err_exp);
                    self.consume_expr(arg_list[0].expr);
                    let rt = expected.unwrap_or(TypeId::ERROR);
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::ResultErr(rt);
                    return rt;
                }
            }
            // Built-in `select(cond, a, b)` -> `T`
            if name == "select" {
                if arg_list.len() != 3 {
                    self.diags.error(
                        span,
                        "expr.control.value",
                        "`select` expects exactly 3 arguments: `select(cond, a, b)`",
                    );
                    return TypeId::ERROR;
                }
                let ct = self.check_expr(arg_list[0].expr, None);
                if ct != TypeId::BOOL && ct != TypeId::ERROR {
                    self.diags.error(
                        self.ast.expr(arg_list[0].expr).span,
                        "expr.control.value",
                        "`select` condition must have type `bool`",
                    );
                }
                let ta = self.check_expr(arg_list[1].expr, expected);
                let tb = self.check_expr(arg_list[2].expr, expected.or(Some(ta)));
                let res_ty = if ta == tb {
                    ta
                } else if expected.is_none()
                    && ta == TypeId::F64
                    && tb == TypeId::F32
                    && self.is_untyped_float_lit(arg_list[1].expr)
                {
                    self.check_expr(arg_list[1].expr, Some(TypeId::F32));
                    TypeId::F32
                } else if expected.is_none()
                    && (ta == TypeId::I32 || ta == TypeId::I64)
                    && tb.is_int()
                    && matches!(self.ast.expr(arg_list[1].expr).kind, ExprKind::Int(_))
                {
                    self.check_expr(arg_list[1].expr, Some(tb));
                    tb
                } else if ta.can_widen_to(tb) {
                    tb
                } else if tb.can_widen_to(ta) {
                    ta
                } else if self.types_compatible(tb, ta) {
                    ta
                } else if self.types_compatible(ta, tb) {
                    tb
                } else {
                    let as_s = self.fmt_ty(ta);
                    let bs_s = self.fmt_ty(tb);
                    self.diags.error(
                        span,
                        "expr.control.value",
                        format!("`select` branch types do not match: `{as_s}` vs `{bs_s}`"),
                    );
                    ta
                };
                self.consume_expr(arg_list[1].expr);
                self.consume_expr(arg_list[2].expr);
                self.out.call_targets[eid.0 as usize] = ResolvedCall::Select(res_ty);
                return res_ty;
            }
            // Built-in `splat(val)` -> `[T, N]` (`types.array.ops`)
            if name == "splat" {
                if arg_list.len() != 1 {
                    self.diags.error(
                        span,
                        "types.array.ops",
                        "`splat` expects exactly 1 argument: `splat(val)`",
                    );
                    return TypeId::ERROR;
                }
                let (exp_elem, resolved_len) = match expected.map(|t| self.tmeta(t).kind.clone()) {
                    Some(TypeKind::Array { elem, len }) => (Some(elem), len),
                    _ => {
                        self.diags.error(
                            span,
                            "types.array.ops",
                            "`splat(val)` requires a known `[T, N]` target type",
                        );
                        (None, 0)
                    }
                };
                let val_expr = arg_list[0].expr;
                let vty = self.check_expr(val_expr, exp_elem);
                let elem_ty = exp_elem.unwrap_or(vty);
                if !self.types_compatible(vty, elem_ty) {
                    let exp_s = self.fmt_ty(elem_ty);
                    let got_s = self.fmt_ty(vty);
                    self.diags.error(
                        self.ast.expr(val_expr).span,
                        "types.array.ops",
                        format!("splat value type mismatch: expected `{exp_s}`, found `{got_s}`"),
                    );
                }
                if elem_ty != TypeId::ERROR && !self.tmeta(elem_ty).is_copy {
                    self.diags.error(
                        span,
                        "types.array.ops",
                        "`splat` requires a `Copy` element type",
                    );
                }
                let arr_ty = self.intern_local_array(elem_ty, resolved_len);
                self.out.call_targets[eid.0 as usize] = ResolvedCall::ArraySplat(arr_ty);
                return arr_ty;
            }
            // Built-in `uninit()` -> `T` (`ffi.ptr.quarantine`, `types.array.ops`)
            if name == "uninit" {
                if !arg_list.is_empty() {
                    self.diags.error(
                        span,
                        "ffi.ptr.quarantine",
                        "`uninit` takes no arguments: `uninit()`",
                    );
                }
                if self.unsafe_depth == 0 {
                    self.diags.error(
                        span,
                        "ffi.ptr.quarantine",
                        "`uninit()` requires an `unsafe:` block or expression",
                    );
                }
                let Some(target_ty) = expected.filter(|&t| t != TypeId::ERROR && t != TypeId::VOID) else {
                    self.diags.error(
                        span,
                        "ffi.ptr.quarantine",
                        "`uninit()` requires a known target type",
                    );
                    return TypeId::ERROR;
                };
                if !self.tmeta(target_ty).is_copy {
                    let ts = self.fmt_ty(target_ty);
                    self.diags.error(
                        span,
                        "ffi.ptr.quarantine",
                        format!("`uninit()` requires a `Copy` type; `{ts}` is affine or has `@drop`"),
                    );
                    return TypeId::ERROR;
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::Uninit(target_ty);
                return target_ty;
            }
            // Built-in `simd_stream_fence()` -> ()
            if name == "simd_stream_fence" {
                if !arg_list.is_empty() {
                    self.diags.error(
                        span,
                        "data.simd-loop",
                        "`simd_stream_fence` takes no arguments",
                    );
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdStreamFence;
                return TypeId::VOID;
            }
            // Built-in `simd_movemask(v)` -> u32
            if name == "simd_movemask" {
                if arg_list.len() != 1 {
                    self.diags.error(
                        span,
                        "types.struct.simd",
                        "`simd_movemask` expects exactly 1 argument: `simd_movemask(v)`",
                    );
                    return TypeId::U32;
                }
                let vty = self.check_expr(arg_list[0].expr, None);
                let is_simd_ty = self.simd_shape(vty).is_some();
                if vty != TypeId::ERROR && !is_simd_ty {
                    self.diags.error(
                        self.ast.expr(arg_list[0].expr).span,
                        "types.struct.simd",
                        "`simd_movemask` requires a `@simd` value argument",
                    );
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::SimdMoveMask(vty);
                return TypeId::U32;
            }
            // Built-in bit-scan / popcount intrinsics: `ctz(x)`, `clz(x)`, `popcnt(x)` -> `u32`
            if let Some(bit_op) = match name {
                "ctz" => Some(BitOp::Ctz),
                "clz" => Some(BitOp::Clz),
                "popcnt" => Some(BitOp::Popcnt),
                _ => None,
            } {
                if arg_list.len() != 1 {
                    self.diags.error(
                        span,
                        "expr.call",
                        format!("`{name}` expects exactly 1 integer argument: `{name}(x)`"),
                    );
                    return TypeId::U32;
                }
                let aty = self.check_expr(arg_list[0].expr, None);
                let base_ty = self.index.peel_distinct(aty);
                if aty != TypeId::ERROR && !base_ty.is_int() {
                    self.diags.error(
                        self.ast.expr(arg_list[0].expr).span,
                        "expr.call",
                        format!("`{name}` requires an integer argument"),
                    );
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::BitIntrinsic {
                    op: bit_op,
                    arg_ty: base_ty,
                    ufcs_recv: None,
                };
                return TypeId::U32;
            }
            if (name == "slice_from_raw_parts" || name == "slice_from_raw_parts_mut")
                && arg_list.len() == 2
            {
                let is_mut = name == "slice_from_raw_parts_mut";
                if self.index.profile != CompileProfile::Native {
                    self.diags.error(
                        span,
                        "ffi.profiles",
                        format!("`{name}` is forbidden in the `sandbox` profile"),
                    );
                } else if self.unsafe_depth == 0 {
                    self.diags.error(
                        span,
                        "ffi.ptr.quarantine",
                        format!("`{name}` requires an `unsafe:` block"),
                    );
                }
                let ptr_ty = self.check_expr(arg_list[0].expr, None);
                self.check_expr(arg_list[1].expr, Some(TypeId::U64));
                let elem_ty = match self.tmeta(ptr_ty).kind {
                    TypeKind::Ptr(e) => e,
                    _ => {
                        if ptr_ty != TypeId::ERROR {
                            self.diags.error(
                                arg_list[0].span,
                                "ffi.ptr.quarantine",
                                format!("`{name}` expects a `Ptr[T]` first argument"),
                            );
                        }
                        return TypeId::ERROR;
                    }
                };
                self.out.call_targets[eid.0 as usize] = ResolvedCall::SliceFromRawParts { is_mut };
                return self.intern_local_slice(elem_ty, is_mut);
            }
            if name == "sincos" && arg_list.len() == 1 {
                let a0 = self.check_expr(arg_list[0].expr, None);
                let res_ty = if a0 == TypeId::F32 {
                    TypeId::F32
                } else {
                    TypeId::F64
                };
                let (sz, al) = if res_ty == TypeId::F32 { (8, 4) } else { (16, 8) };
                self.out.call_targets[eid.0 as usize] = ResolvedCall::MathSinCos;
                return self.intern_local_type(
                    TypeKind::Tuple(vec![res_ty, res_ty]),
                    sz,
                    al,
                    true,
                );
            }
            // Hardware math & clock intrinsics
            if let Some(rt) = lookup_math_intrinsic(name) {
                let mut res_ty = TypeId::F64;
                if let Some(first) = arg_list.first() {
                    let a0 = self.check_expr(first.expr, expected.filter(|t| t.is_float()));
                    if a0 == TypeId::F32 {
                        res_ty = TypeId::F32;
                    }
                    for a in &arg_list[1..] {
                        self.check_expr(a.expr, Some(res_ty));
                    }
                }
                self.out.call_targets[eid.0 as usize] = ResolvedCall::Runtime(rt);
                return res_ty;
            }
            if let Some(rt) = lookup_clock_intrinsic(name) {
                self.out.call_targets[eid.0 as usize] = ResolvedCall::Runtime(rt);
                return if rt == RuntimeFn::ClockSeconds {
                    TypeId::F64
                } else {
                    TypeId::U64
                };
            }
            // Struct or Distinct newtype constructor `T(args...)`
            let cur_file = self.sig.header_span.file;
            if let Some(tid) = self.index.resolve_type_in_file(cur_file, sym) {
                if matches!(
                    self.index.type_meta(tid).kind,
                    TypeKind::Distinct { .. } | TypeKind::Struct(_)
                ) {
                    return self.check_type_ctor_call(eid, tid, &arg_list, spread, span);
                }
            }
            // Direct free function call
            if let Some(fid) = self.index.resolve_fn_in_file(cur_file, sym) {
                return self.check_direct_fn_call(eid, fid, None, &arg_list, span);
            }
        } else {
            let cty = self.check_expr(callee, None);
            if matches!(self.tmeta(cty).kind, TypeKind::FnPtr(_)) {
                return self.check_indirect_fn_call(eid, callee, cty, &arg_list, span);
            }
        }

        let mut diag = if let ExprKind::Ident(sym) = self.ast.expr(callee).kind {
            let cname = self.interner.resolve_sym(sym).to_string();
            let mut d = Diagnostic::error(
                self.ast.expr(callee).span,
                format!("cannot find function or constructor `{cname}` in this scope"),
            )
            .with_rule("sema.resolve")
            .with_primary_label("not found in this scope");
            let cands = self
                .index
                .fns
                .iter()
                .filter(|f| f.owner_type.is_none())
                .map(|f| self.index.interner.resolve(f.name))
                .chain(
                    self.index
                        .types
                        .iter()
                        .filter(|t| {
                            matches!(t.kind, TypeKind::Struct(_) | TypeKind::Distinct { .. })
                        })
                        .map(|t| self.index.interner.resolve(t.name)),
                );
            if let Some(best) = find_best_match(&cname, cands) {
                d = d.with_help(format!(
                    "a function or type with a similar name exists: `{best}`"
                ));
            }
            d
        } else {
            Diagnostic::error(span, "unknown function or constructor").with_rule("sema.resolve")
        };
        if diag.span == Span::DUMMY {
            diag.span = span;
        }
        self.diags.emit(diag);
        TypeId::ERROR
    }

    fn check_type_ctor_call(
        &mut self,
        eid: ExprId,
        tid: TypeId,
        arg_list: &[CallArg],
        spread: Option<StructSpread>,
        span: Span,
    ) -> TypeId {
        {
            {
                if let TypeKind::Distinct { underlying, is_simd } = self.index.type_meta(tid).kind {
                    if arg_list.len() != 1 || arg_list[0].name.is_some() {
                        self.diags.error(
                            span,
                            "types.distinct.typing",
                            "distinct type constructor expects exactly one positional argument",
                        );
                        return tid;
                    }
                    if is_simd {
                        if let TypeKind::Array { elem, .. } = self.tmeta(underlying).kind {
                            let is_array_lit = matches!(
                                self.ast.expr(arg_list[0].expr).kind,
                                ExprKind::ArrayLit(_)
                            );
                            if !is_array_lit {
                                let at = self.check_expr(arg_list[0].expr, Some(elem));
                                self.consume_expr(arg_list[0].expr);
                                if self.types_compatible(at, elem) {
                                    self.out.call_targets[eid.0 as usize] =
                                        ResolvedCall::SimdSplat(tid);
                                    return tid;
                                }
                                if !self.types_compatible(at, underlying) {
                                    let exp_s = self.fmt_ty(elem);
                                    let got_s = self.fmt_ty(at);
                                    self.diags.error(
                                        arg_list[0].span,
                                        "types.struct.simd",
                                        format!(
                                            "@simd splat argument mismatch: expected `{exp_s}`, found `{got_s}`"
                                        ),
                                    );
                                }
                                self.out.call_targets[eid.0 as usize] =
                                    ResolvedCall::DistinctInit(tid);
                                return tid;
                            }
                        }
                    }
                    let at = self.check_expr(arg_list[0].expr, Some(underlying));
                    self.consume_expr(arg_list[0].expr);
                    if !self.types_compatible(at, underlying) {
                        let exp_s = self.fmt_ty(underlying);
                        let got_s = self.fmt_ty(at);
                        self.diags.error(
                            arg_list[0].span,
                            "types.distinct.typing",
                            format!(
                                "distinct constructor argument type mismatch: expected `{exp_s}`, found `{got_s}`"
                            ),
                        );
                    }
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::DistinctInit(tid);
                    return tid;
                }
                if let TypeKind::Struct(sm) = &self.index.type_meta(tid).kind {
                    let named = arg_list.iter().any(|a| a.name.is_some());
                    if matches!(spread, Some(StructSpread::Base(_))) {
                        for a in arg_list {
                            if a.name.is_none() {
                                self.diags.error(
                                    a.span,
                                    "types.struct.construct",
                                    "cannot mix positional arguments with `..base`",
                                );
                            }
                        }
                    }
                    // Check duplicate named fields and type-check explicit override expressions first
                    // (so `T(..base, x: base.x + 1)` reads `base.x` before affine `base` is moved).
                    // `@simd` scalar splat `T(s)` and sub-vector concatenation `Vec4(pos, 1.0)` (`types.struct.simd`)
                    if sm.is_simd && !named && spread.is_none() && arg_list.len() < sm.simd_lanes as usize {
                        let lane_ty = sm.simd_lane.unwrap();
                        if arg_list.len() == 1 {
                            let at = self.check_expr(arg_list[0].expr, Some(lane_ty));
                            if !self.types_compatible(at, lane_ty) {
                                let exp_s = self.fmt_ty(lane_ty);
                                let got_s = self.fmt_ty(at);
                                self.diags.error(
                                    arg_list[0].span,
                                    "types.struct.simd",
                                    format!("@simd splat argument mismatch: expected `{exp_s}`, found `{got_s}`"),
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::StructInit(tid);
                            return tid;
                        } else if !arg_list.is_empty() {
                            let mut total_lanes = 0u32;
                            for a in arg_list {
                                let at = self.check_expr(a.expr, Some(lane_ty));
                                if let TypeKind::Struct(asm) = &self.tmeta(at).kind {
                                    if asm.is_simd && asm.simd_lane == Some(lane_ty) {
                                        total_lanes += asm.simd_lanes as u32;
                                        continue;
                                    }
                                }
                                if self.types_compatible(at, lane_ty) {
                                    total_lanes += 1;
                                } else {
                                    self.diags.error(
                                        a.span,
                                        "types.struct.simd",
                                        "invalid argument in @simd sub-vector concatenation",
                                    );
                                }
                            }
                            if total_lanes != sm.simd_lanes as u32 {
                                self.diags.error(
                                    span,
                                    "types.struct.simd",
                                    format!(
                                        "@simd concatenation expected {} lanes total, got {}",
                                        sm.simd_lanes, total_lanes
                                    ),
                                );
                            }
                            self.out.call_targets[eid.0 as usize] = ResolvedCall::StructInit(tid);
                            return tid;
                        }
                    }
                    let mut seen_fields: Vec<SymId> = Vec::new();
                    for (i, a) in arg_list.iter().enumerate() {
                        if let Some(n) = a.name {
                            if seen_fields.contains(&n) {
                                self.diags.error(
                                    a.span,
                                    "types.struct.construct",
                                    "duplicate field name in struct initializer",
                                );
                            } else {
                                seen_fields.push(n);
                            }
                        }
                        let fty = if let Some(n) = a.name {
                            let found = sm.fields.iter().find(|f| f.name == n).map(|f| f.ty);
                            if found.is_none() {
                                self.diags.error(
                                    a.span,
                                    "types.struct.construct",
                                    "unknown struct field in initializer",
                                );
                            }
                            found
                        } else {
                            sm.fields
                                .iter()
                                .find(|f| f.decl_index == i as u32)
                                .map(|f| f.ty)
                        };
                        let at = self.check_expr(a.expr, fty);
                        self.consume_expr(a.expr);
                        if let Some(ft) = fty {
                            if !self.types_compatible(at, ft) {
                                let exp_s = self.fmt_ty(ft);
                                let got_s = self.fmt_ty(at);
                                self.diags.emit(
                                    Diagnostic::error(
                                        a.span,
                                        format!("struct field type mismatch: expected `{exp_s}`, found `{got_s}`"),
                                    )
                                    .with_rule("types.struct.construct")
                                    .with_primary_label(format!("expected `{exp_s}`, found `{got_s}`")),
                                );
                            }
                        }
                    }
                    if let Some(StructSpread::Base(base_expr)) = spread {
                        if arg_list.is_empty() {
                            self.diags.error(
                                span,
                                "types.struct.construct",
                                "struct update `..base` requires at least one named field override",
                            );
                        }
                        let base_span = self.ast.expr(base_expr).span;
                        let base_ty = self.check_expr(base_expr, Some(tid));
                        if base_ty != tid && base_ty != TypeId::ERROR {
                            let exp_s = self.fmt_ty(tid);
                            let got_s = self.fmt_ty(base_ty);
                            self.diags.error(
                                base_span,
                                "types.struct.construct",
                                format!(
                                    "struct update base type mismatch: expected `{exp_s}`, found `{got_s}`"
                                ),
                            );
                        }
                        let moves_any_omitted = sm.drop_fn.is_some()
                            || sm.fields.iter().any(|f| {
                                !seen_fields.contains(&f.name) && !self.tmeta(f.ty).is_copy
                            });
                        if moves_any_omitted {
                            self.consume_expr(base_expr);
                        } else if let Some((lid, field)) = self.resolve_place(base_expr) {
                            self.check_borrow_conflict(lid, field, false, base_span);
                        }
                    }
                    let is_default_spread = matches!(spread, Some(StructSpread::Default));
                    if spread.is_none() || is_default_spread {
                        for f in &sm.fields {
                            let provided = if named {
                                seen_fields.contains(&f.name)
                            } else {
                                (f.decl_index as usize) < arg_list.len()
                            };
                            if !provided && f.default_val.is_none() {
                                if !is_default_spread {
                                    let fname = self.index.interner.resolve(f.name);
                                    let sname = self.fmt_ty(tid);
                                    self.diags.emit(
                                        Diagnostic::error(
                                            span,
                                            format!("missing field `{fname}` in initializer of `{sname}`"),
                                        )
                                        .with_rule("types.struct.construct")
                                        .with_primary_label(format!("missing `{fname}`"))
                                        .with_help(format!(
                                            "provide `{fname}: ...` or add `..default` if a default value is defined"
                                        )),
                                    );
                                } else if let Some(bt) = self.index.find_unzeroable_type(f.ty) {
                                    let fname = self.index.interner.resolve(f.name);
                                    let sname = self.fmt_ty(tid);
                                    let bname = self.fmt_ty(bt);
                                    self.diags.emit(
                                        Diagnostic::error(
                                            span,
                                            format!("field `{fname}` of `{sname}` cannot be zero-initialized under `..default`"),
                                        )
                                        .with_rule("types.struct.construct")
                                        .with_primary_label(format!("contains `{bname}`, which requires explicit initialization"))
                                        .with_help(format!(
                                            "provide `{fname}: ...` explicitly"
                                        )),
                                    );
                                }
                            }
                        }
                    }
                    self.out.call_targets[eid.0 as usize] = ResolvedCall::StructInit(tid);
                    return tid;
                }
            }
        }
        self.diags
            .error(span, "sema.resolve", "type is not constructible");
        TypeId::ERROR
    }

    fn check_poly_math_call(
        &mut self,
        eid: ExprId,
        op: PolyMathOp,
        receiver: Option<(ExprId, TypeId)>,
        arg_list: &[CallArg],
        span: Span,
    ) -> TypeId {
        let total_expected = match op {
            PolyMathOp::Abs | PolyMathOp::Sign => 1,
            PolyMathOp::Min | PolyMathOp::Max => 2,
            PolyMathOp::Clamp | PolyMathOp::Fma | PolyMathOp::Lerp => 3,
        };
        let extra_expected = if receiver.is_some() {
            total_expected - 1
        } else {
            total_expected
        };
        if arg_list.len() != extra_expected {
            self.diags.error(
                span,
                "items.generics.builtins",
                format!(
                    "expected {} argument(s), got {}",
                    extra_expected,
                    arg_list.len()
                ),
            );
            for a in arg_list {
                self.check_expr(a.expr, None);
            }
            return TypeId::ERROR;
        }

        let first_is_untyped_flt =
            receiver.is_none() && self.is_untyped_float_lit(arg_list[0].expr);
        let mut common_ty = if let Some((_, rty)) = receiver {
            rty
        } else if first_is_untyped_flt {
            let saved = self.active_simd.take();
            let t = self.check_expr(arg_list[0].expr, None);
            self.active_simd = saved;
            t
        } else {
            self.check_expr(arg_list[0].expr, None)
        };

        let start_idx = if receiver.is_some() { 0 } else { 1 };
        let hint = if first_is_untyped_flt {
            None
        } else if common_ty.is_numeric() {
            Some(common_ty)
        } else {
            None
        };
        for a in &arg_list[start_idx..] {
            let aty = self.check_expr(a.expr, hint);
            if common_ty == TypeId::ERROR || aty == TypeId::ERROR {
                return TypeId::ERROR;
            }
            if first_is_untyped_flt && common_ty == TypeId::F64 && aty == TypeId::F32 {
                common_ty = self.check_expr(arg_list[0].expr, Some(TypeId::F32));
            } else if common_ty == aty && self.simd_shape(common_ty).is_some() {
                // Same `@simd` type (component-wise min/max/abs/clamp/fma)
            } else if let Some(merged) = common_numeric(common_ty, aty) {
                common_ty = merged;
            } else {
                let c_s = self.fmt_ty(common_ty);
                let a_s = self.fmt_ty(aty);
                self.diags.error(
                    a.span,
                    "items.generics.builtins",
                    format!("incompatible numeric argument types `{c_s}` and `{a_s}`"),
                );
                return TypeId::ERROR;
            }
        }

        let is_simd_ty = self.simd_shape(common_ty).is_some();
        if !common_ty.is_numeric() && !is_simd_ty {
            if common_ty != TypeId::ERROR {
                self.diags.error(
                    span,
                    "items.generics.builtins",
                    "polymorphic math intrinsic requires numeric operands",
                );
            }
            return TypeId::ERROR;
        }

        self.out.call_targets[eid.0 as usize] = ResolvedCall::PolyMath {
            op,
            ty: common_ty,
            receiver: receiver.map(|(r, _)| r),
        };
        common_ty
    }

    fn check_indirect_fn_call(
        &mut self,
        eid: ExprId,
        callee: ExprId,
        fn_ty: TypeId,
        args: &[CallArg],
        span: Span,
    ) -> TypeId {
        let TypeKind::FnPtr(fp) = self.tmeta(fn_ty).kind.clone() else {
            return TypeId::ERROR;
        };
        if self.sig.gpu_stage.is_some() {
            self.diags.error(
                span,
                "types.fnptr.restrictions",
                "calling function pointers is forbidden inside `@gpu` functions",
            );
        }
        if self.simd_loop_depth > 0 {
            self.diags.error(
                span,
                "types.fnptr.restrictions",
                "calling function pointers is forbidden inside `simd loop`",
            );
        }
        if fp.is_extern && self.unsafe_depth == 0 {
            self.diags.error(
                span,
                "ffi.ptr.quarantine",
                "calling an `extern fn` pointer requires an `unsafe:` block",
            );
        }
        self.out.call_targets[eid.0 as usize] = ResolvedCall::IndirectFn { callee, fn_ty };

        if args.len() != fp.params.len() {
            let exp = fp.params.len();
            let got = args.len();
            let noun = if exp == 1 { "argument" } else { "arguments" };
            self.diags.error(
                span,
                "items.fn",
                format!("this function pointer takes {exp} {noun} but {got} were supplied"),
            );
        }

        let call_borrow_mark = self.borrows.len();
        let cb_mark = self.call_borrows.len();

        for (i, a) in args.iter().enumerate() {
            let param = fp.params.get(i).copied();
            let pt = param.map(|(_, t)| t);
            let at = self.check_expr(a.expr, pt);
            if let Some((mode, pty)) = param {
                self.check_call_arg(a.expr, a.span, at, mode, pty, cb_mark, false, false, None);
            }
        }
        self.call_borrows.truncate(cb_mark);
        self.borrows.truncate(call_borrow_mark);
        fp.ret
    }

    /// Validates type compatibility, mutability, borrow conflicts, and call-scoped
    /// aliasing for a single call argument (shared between direct calls and fn-ptr calls).
    #[allow(clippy::too_many_arguments)]
    fn check_call_arg(
        &mut self,
        aexpr: ExprId,
        aspan: Span,
        at: TypeId,
        mode: ParamMode,
        pty: TypeId,
        cb_mark: usize,
        track_borrow_indices: bool,
        is_origin_param: bool,
        callee_label: Option<(SymId, SymId, Span)>,
    ) {
        let compat = !(mode == ParamMode::Own
            && matches!(self.tmeta(pty).kind, TypeKind::Slice { .. })
            && matches!(self.tmeta(at).kind, TypeKind::Vec(_) | TypeKind::Array { .. }))
            && self.call_arg_compatible(at, pty);
        if !compat {
            let exp_s = self.fmt_ty(pty);
            let got_s = self.fmt_ty(at);
            if let Some((fn_sym, p_sym, header_span)) = callee_label {
                let fn_name = self.index.interner.resolve(fn_sym);
                let p_name = self.index.interner.resolve(p_sym);
                self.diags.emit(
                    Diagnostic::error(
                        aspan,
                        format!("mismatched argument type: expected `{exp_s}`, found `{got_s}`"),
                    )
                    .with_rule("types.prim.widening")
                    .with_primary_label(format!("expected `{exp_s}`, found `{got_s}`"))
                    .with_label(
                        header_span,
                        format!("parameter `{p_name}: {exp_s}` of `{fn_name}` defined here"),
                    ),
                );
            } else {
                self.diags.error(
                    aspan,
                    "types.prim.widening",
                    format!("mismatched argument type: expected `{exp_s}`, found `{got_s}`"),
                );
            }
            return;
        }
        if let Some((lid, field)) = self.resolve_place(aexpr) {
            match mode {
                ParamMode::Own => self.consume_expr(aexpr),
                ParamMode::Mut => {
                    if !self.place_is_mutable(aexpr) {
                        if !self.out.locals[lid.0 as usize].is_mut {
                            let loc = self.out.locals[lid.0 as usize];
                            let lname = self.interner.resolve_sym(loc.name).to_string();
                            let mut diag = Diagnostic::error(
                                aspan,
                                format!("cannot pass immutable binding `{lname}` to `mut` parameter"),
                            )
                            .with_rule("mem.borrow.call-scoped")
                            .with_primary_label("cannot borrow as mutable")
                            .with_label(
                                loc.span,
                                format!("`{lname}` declared immutable here"),
                            );
                            if !loc.is_param {
                                diag = diag.with_help(format!(
                                    "consider making this binding mutable: `mut {lname}`"
                                ));
                            } else {
                                diag = diag.with_help(format!(
                                    "consider marking parameter `{lname}` as `mut`"
                                ));
                            }
                            self.diags.emit(diag);
                        } else {
                            self.diags.error(
                                aspan,
                                "mem.borrow.call-scoped",
                                "cannot mutably borrow element through an immutable slice",
                            );
                        }
                    }
                    self.check_borrow_conflict(lid, field, true, aspan);
                    for &(bl, bf, _, _) in &self.call_borrows[cb_mark..] {
                        if bl == lid && !bf.is_disjoint(field) {
                            self.diags.error(
                                aspan,
                                "mem.borrow.aliasing",
                                "conflicting `mut` borrow in same call expression",
                            );
                        }
                    }
                    if track_borrow_indices {
                        self.call_borrow_indices.push(self.borrows.len());
                    }
                    self.push_borrow(lid, field, false, aspan);
                    self.call_borrows.push((lid, field, true, None));
                    if self.track_accesses {
                        self.accesses.push((lid, field, u64::MAX, u64::MAX));
                    }
                }
                ParamMode::Borrow => {
                    let view_has_mut =
                        matches!(&self.tmeta(pty).kind, TypeKind::View(vm) if vm.has_mut());
                    let slice_is_mut = matches!(
                        self.tmeta(pty).kind,
                        TypeKind::Slice { is_mut: true, .. }
                    );
                    let borrow_is_mut = view_has_mut || slice_is_mut;
                    let by_val_copy =
                        self.tmeta(pty).is_copy && self.out.is_scalar_ir(self.index, pty);
                    let view_mask = if matches!(self.tmeta(at).kind, TypeKind::Table(_))
                        && matches!(self.tmeta(pty).kind, TypeKind::View(_))
                    {
                        Some(self.view_table_masks(at, pty))
                    } else {
                        None
                    };
                    if matches!(
                        self.tmeta(at).kind,
                        TypeKind::Array { .. } | TypeKind::Vec(_)
                    ) && slice_is_mut
                        && !self.place_is_mutable(aexpr)
                    {
                        let (rule, what) = if matches!(self.tmeta(at).kind, TypeKind::Vec(_)) {
                            ("types.vec", "`Vec`")
                        } else {
                            ("types.array.ops", "array")
                        };
                        self.diags.error(
                            aspan,
                            rule,
                            format!("cannot implicitly borrow immutable {what} as `mut [T]`"),
                        );
                    }
                    if view_has_mut
                        && matches!(self.tmeta(at).kind, TypeKind::Table(_))
                        && !self.place_is_mutable(aexpr)
                    {
                        self.diags.error(
                            aspan,
                            "data.view.usage",
                            "cannot pass immutable table to `view` with `mut` columns",
                        );
                    }
                    if !by_val_copy {
                        self.check_borrow_conflict(lid, field, borrow_is_mut, aspan);
                        for &(bl, bf, bmut, bmask) in &self.call_borrows[cb_mark..] {
                            let disjoint = match (bmask, view_mask) {
                                (Some((pr, pw)), Some((rm, wm))) => {
                                    ((wm & (pr | pw)) | (pw & rm)) == 0
                                }
                                _ => bf.is_disjoint(field),
                            };
                            if bl == lid && !disjoint && (bmut || borrow_is_mut) {
                                self.diags.error(
                                    aspan,
                                    "mem.borrow.aliasing",
                                    "cannot pass conflicting borrows of same place in call expression",
                                );
                            }
                        }
                        if view_mask.is_none() {
                            if track_borrow_indices {
                                self.call_borrow_indices.push(self.borrows.len());
                            }
                            self.push_borrow(lid, field, false, aspan);
                        }
                        self.call_borrows
                            .push((lid, field, borrow_is_mut, view_mask));
                    }
                    if self.track_accesses {
                        let (rm, wm) = match view_mask {
                            Some(m) => m,
                            None => match &self.tmeta(pty).kind {
                                TypeKind::View(vm) => {
                                    let mut r = 0u64;
                                    let mut w = 0u64;
                                    for (ci, col) in vm.columns.iter().enumerate() {
                                        let bit = 1u64 << (ci & 63);
                                        r |= bit;
                                        if col.is_mut {
                                            w |= bit;
                                        }
                                    }
                                    (r, w)
                                }
                                _ if slice_is_mut => (u64::MAX, u64::MAX),
                                _ => (u64::MAX, 0),
                            },
                        };
                        self.accesses.push((lid, field, rm, wm));
                    }
                }
            }
        } else if matches!(self.tmeta(at).kind, TypeKind::Vec(_))
            && matches!(self.tmeta(pty).kind, TypeKind::Slice { .. })
            && !is_origin_param
        {
            let rule = if mode == ParamMode::Mut {
                "mem.borrow.call-scoped"
            } else {
                "types.vec"
            };
            self.diags.error(
                aspan,
                rule,
                "cannot implicitly borrow temporary `Vec` as slice; bind it to a local variable first",
            );
        }
    }

    fn check_print_args(&mut self, fn_name: &str, arg_list: &[CallArg]) {
        // Parse format specifiers when `arg_list[0]` is a template string containing `%`.
        let mut specs: Option<Vec<bool>> = None; // true if specifier is `%?`
        if arg_list.len() >= 2
            && let ExprKind::Str(sp) = self.ast.expr(arg_list[0].expr).kind
        {
            let raw = self.full_src.get(sp.start as usize..sp.end as usize).unwrap_or("");
            if raw.contains('%') {
                let tmpl = crate::lexer::unescape_string_literal(raw);
                let mut is_debug = Vec::new();
                crate::lexer::for_each_format_part(&tmpl, |part| {
                    if let crate::lexer::FormatPart::Spec(spec) = part {
                        is_debug.push(spec == "?");
                    }
                });
                specs = Some(is_debug);
            }
        }

        for (i, a) in arg_list.iter().enumerate() {
            if specs.is_some() && i == 0 {
                self.check_expr(a.expr, None);
                continue;
            }
            let allow_debug = specs
                .as_ref()
                .and_then(|v| v.get(i.saturating_sub(1)).copied())
                .unwrap_or(false);
            self.check_fmt_arg(fn_name, a.expr, a.span, allow_debug);
        }
    }

    fn check_fmt_arg(&mut self, fn_name: &str, expr: ExprId, span: Span, allow_debug: bool) {
        if let ExprKind::Call {
            callee,
            args,
            spread: None,
        } = self.ast.expr(expr).kind
            && let ExprKind::Field(base_expr, m_sym) = self.ast.expr(callee).kind
        {
            let mname = self.interner.resolve_sym(m_sym);
            let m_args: Vec<CallArg> = self.ast.call_args[args.as_usize()].to_vec();
            if matches!(mname, "f" | "pad" | "hex" | "HEX" | "bin" | "dbg") {
                let base_ty = self.check_expr(base_expr, None);
                if base_ty == TypeId::ERROR {
                    self.out.expr_types[expr.0 as usize] = TypeId::ERROR;
                    return;
                }
                let base = if (base_ty.0 as usize) < self.index.types.len() {
                    self.index.peel_distinct(base_ty)
                } else {
                    base_ty
                };
                let matched: Option<FmtModKind> = match mname {
                    "f" if base.is_float() => {
                        let mut prec = 2u8;
                        if m_args.len() != 1 {
                            self.diags.error(span, "builtins.fmt", "`.f(n)` expects 1 precision argument");
                        } else {
                            self.check_expr(m_args[0].expr, None);
                            match self.ast.expr(m_args[0].expr).kind {
                                ExprKind::Int(n) if (0..=99).contains(&n) => prec = n as u8,
                                _ => self.diags.error(
                                    m_args[0].span,
                                    "builtins.fmt",
                                    "`.f(n)` precision must be an integer literal in `0..=99`",
                                ),
                            }
                        }
                        Some(FmtModKind::FloatPrec(prec))
                    }
                    "pad" if base.is_int() => {
                        let mut width = 2u8;
                        if m_args.len() != 1 {
                            self.diags.error(span, "builtins.fmt", "`.pad(n)` expects 1 width argument");
                        } else {
                            self.check_expr(m_args[0].expr, None);
                            match self.ast.expr(m_args[0].expr).kind {
                                ExprKind::Int(n) if (1..=99).contains(&n) => width = n as u8,
                                _ => self.diags.error(
                                    m_args[0].span,
                                    "builtins.fmt",
                                    "`.pad(n)` width must be an integer literal in `1..=99`",
                                ),
                            }
                        }
                        Some(FmtModKind::IntPad(width))
                    }
                    "hex" if base.is_int() => {
                        if !m_args.is_empty() {
                            self.diags.error(span, "builtins.fmt", "`.hex()` takes no arguments");
                        }
                        Some(FmtModKind::Hex)
                    }
                    "HEX" if base.is_int() => {
                        if !m_args.is_empty() {
                            self.diags.error(span, "builtins.fmt", "`.HEX()` takes no arguments");
                        }
                        Some(FmtModKind::HexUpper)
                    }
                    "bin" if base.is_int() => {
                        if !m_args.is_empty() {
                            self.diags.error(span, "builtins.fmt", "`.bin()` takes no arguments");
                        }
                        Some(FmtModKind::Bin)
                    }
                    "dbg" if m_args.is_empty() => Some(FmtModKind::Debug),
                    _ => None,
                };
                if let Some(kind) = matched {
                    self.out.call_targets[expr.0 as usize] = ResolvedCall::FmtMod {
                        recv: base_expr,
                        kind,
                    };
                    self.out.expr_types[expr.0 as usize] = TypeId::STR;
                    return;
                }
            }
        }

        let ty = self.check_expr(expr, None);
        if ty == TypeId::ERROR || allow_debug {
            return;
        }
        let base = if (ty.0 as usize) < self.index.types.len() {
            self.index.peel_distinct(ty)
        } else {
            ty
        };
        let is_displayable = base == TypeId::STR
            || base == TypeId::STRING
            || base == TypeId::BOOL
            || base.is_int()
            || base.is_float();
        if !is_displayable {
            let ts = self.fmt_ty(ty);
            self.diags.emit(
                Diagnostic::error(
                    span,
                    format!("cannot print value of type `{ts}` with `{fn_name}`"),
                )
                .with_rule("builtins.print")
                .with_primary_label(format!("`{ts}` is not directly printable"))
                .with_help(format!(
                    "use `x.dbg()` or `{fn_name}(\"%?\", x)` to format structured values"
                )),
            );
        }
    }

    fn is_on_with_header_spine(&self, target: ExprId) -> bool {
        let Some(mut cur) = self.with_header_expr else {
            return false;
        };
        loop {
            if cur == target {
                return true;
            }
            match &self.ast.expr(cur).kind {
                ExprKind::Call { callee, .. } => match self.ast.expr(*callee).kind {
                    ExprKind::Field(recv, _) => cur = recv,
                    _ => return false,
                },
                ExprKind::Paren(inner) => cur = *inner,
                _ => return false,
            }
        }
    }

    fn check_direct_fn_call(
        &mut self,
        eid: ExprId,
        fid: FnId,
        ufcs_recv: Option<ExprId>,
        args: &[CallArg],
        span: Span,
    ) -> TypeId {
        let target_sig = &self.index.fns[fid.0 as usize];
        if self.sig.gpu_stage.is_none() && target_sig.gpu_stage.is_some() {
            self.diags.error(
                span,
                "gpu.attr.entries",
                "cannot call `@gpu` function directly from CPU code; load it with `gpu.shader(fn_name)`",
            );
        }
        if self.sig.gpu_stage.is_some() {
            if fid == self.sig.id {
                self.diags.error(
                    span,
                    "gpu.restrictions",
                    "recursion is forbidden inside `@gpu` functions",
                );
            }
            if target_sig.is_extern {
                self.diags.error(
                    span,
                    "gpu.restrictions",
                    "calling `extern:` functions is forbidden inside `@gpu` functions",
                );
            }
        }
        if self.simd_loop_depth > 0 {
            self.diags.error(
                span,
                "data.simd-loop",
                "function calls are forbidden inside `simd loop` (inline the arithmetic or use `kernel` + `asm <target>.*`)",
            );
        }
        if target_sig.is_extern && self.unsafe_depth == 0 {
            self.diags.error(
                span,
                "ffi.ptr.quarantine",
                "calling an `extern:` function requires an `unsafe:` block",
            );
        }
        if target_sig.requires_with
            && !self.sig.requires_with
            && !self.is_on_with_header_spine(eid)
        {
            let fn_name = self.index.interner.resolve(target_sig.name);
            self.diags.emit(
                Diagnostic::error(
                    span,
                    format!("calling `{fn_name}` requires a `with` statement"),
                )
                .with_rule("stmt.with.required")
                .with_primary_label("must be called as a resource in a `with` statement")
                .with_help("wrap the call in a `with` block, e.g. `with ...:`"),
            );
        }
        if target_sig.requires_offthread && !self.sig.requires_offthread {
            if let Some(main_fid) = self.index.entry_fn {
                let main_sig = &self.index.fns[main_fid.0 as usize];
                if !main_sig.is_offthread {
                    let fn_name = self.index.interner.resolve(target_sig.name);
                    self.diags.emit(
                        Diagnostic::error(
                            span,
                            format!("calling `{fn_name}` requires `@offthread` on `fn main`"),
                        )
                        .with_rule("offthread.required")
                        .with_primary_label("requires `@offthread` on `fn main`")
                        .with_label(
                            main_sig.header_span,
                            "`fn main` declared here without `@offthread`",
                        )
                        .with_help("add `@offthread` above `fn main`"),
                    );
                }
            }
        }
        self.out.call_targets[eid.0 as usize] = match ufcs_recv {
            Some(r) => ResolvedCall::UfcsFn { fid, receiver: r },
            None => ResolvedCall::DirectFn(fid),
        };
        self.out.used_fns.push(fid);

        let total_args = args.len() + usize::from(ufcs_recv.is_some());
        if total_args != target_sig.params.len() {
            let fn_name = self.index.interner.resolve(target_sig.name);
            let exp = target_sig.params.len();
            let noun = if exp == 1 { "argument" } else { "arguments" };
            self.diags.emit(
                Diagnostic::error(
                    span,
                    format!("this function takes {exp} {noun} but {total_args} were supplied"),
                )
                .with_rule("items.fn")
                .with_primary_label(format!("expected {exp} {noun}, found {total_args}"))
                .with_label(target_sig.header_span, format!("`{fn_name}` defined here")),
            );
        }

        // Call-scoped borrow aliasing check across arguments (`mem.borrow.call-scoped`, `mem.borrow.aliasing`).
        let call_borrow_mark = self.borrows.len();
        let cb_mark = self.call_borrows.len();
        let cbi_mark = self.call_borrow_indices.len();
        let has_origins = !target_sig.origin_params.is_empty();
        let n_recv = usize::from(ufcs_recv.is_some());

        for i in 0..(args.len() + n_recv) {
            let (aexpr, aspan) = if i == 0 && ufcs_recv.is_some() {
                let r = ufcs_recv.unwrap();
                (r, self.ast.expr(r).span)
            } else {
                let a = args[i - n_recv];
                (a.expr, a.span)
            };
            let param = target_sig.params.get(i);
            let pt = param.map(|p| p.ty);
            let at = if ufcs_recv == Some(aexpr) {
                self.out.expr_types[aexpr.0 as usize]
            } else {
                self.check_expr(aexpr, pt)
            };
            if let Some(p) = param {
                let is_origin = has_origins && target_sig.origin_params.contains(&(i as u32));
                self.check_call_arg(
                    aexpr,
                    aspan,
                    at,
                    p.mode,
                    p.ty,
                    cb_mark,
                    has_origins,
                    is_origin,
                    Some((target_sig.name, p.name, target_sig.header_span)),
                );
            }
        }

        self.call_borrows.truncate(cb_mark);
        if !has_origins {
            self.borrows.truncate(call_borrow_mark);
        } else {
            for &idx in self.call_borrow_indices[cbi_mark..].iter().rev() {
                if idx < self.borrows.len() {
                    self.borrows.remove(idx);
                }
            }
            self.call_borrow_indices.truncate(cbi_mark);
            for &pidx in &target_sig.origin_params {
                let i = pidx as usize;
                let Some(_p) = target_sig.params.get(i) else {
                    continue;
                };
                if i >= args.len() + n_recv {
                    continue;
                }
                let (aexpr, aspan) = if i == 0 && ufcs_recv.is_some() {
                    let r = ufcs_recv.unwrap();
                    (r, self.ast.expr(r).span)
                } else {
                    let a = args[i - n_recv];
                    (a.expr, a.span)
                };
                let at = self.out.expr_types[aexpr.0 as usize];
                let ret_is_mut = type_borrow_presence_with(
                    target_sig.ret_ty,
                    true,
                    &self.index.borrow_presence,
                    &|t| self.tmeta(t),
                ) != BorrowPresence::None;
                let is_borrow_origin = self.type_owns_buffer(at)
                    || matches!(
                        self.tmeta(at).kind,
                        TypeKind::Slice { .. } | TypeKind::View(_)
                    );
                if is_borrow_origin {
                    if let Some((lid, field)) = self.resolve_place(aexpr) {
                        self.push_borrow(lid, field, ret_is_mut, aspan);
                    } else if self.type_owns_buffer(at)
                        && !matches!(self.infer_slice_provenance(aexpr), (Some(0), 0))
                        && !matches!(
                            self.tmeta(at).kind,
                            TypeKind::Slice { .. } | TypeKind::View(_)
                        )
                        && at != TypeId::STR
                    {
                        self.diags.error(
                            aspan,
                            "mem.borrow.origin",
                            "cannot return borrow originating from a temporary value",
                        );
                    }
                } else if !self.tmeta(at).is_copy {
                    if let Some((lid, field)) = self.resolve_place(aexpr) {
                        self.borrows.push(ActiveBorrow {
                            local: lid,
                            field,
                            kind: BorrowKind::MoveLock { is_defer: false },
                            scope_depth: self.scope_depth,
                            span: aspan,
                        });
                    }
                }
            }
        }
        target_sig.ret_ty
    }

    fn check_rows_mut(
        &mut self,
        eid: ExprId,
        base: ExprId,
        elem_ty: TypeId,
        arg_list: &[CallArg],
        span: Span,
    ) -> TypeId {
        if arg_list.len() != 1 {
            self.diags.error(
                span,
                "conc.parloop.disjoint",
                "`rows_mut(width)` expects exactly 1 integer width argument",
            );
            return self.intern_local_slice(elem_ty, true);
        }
        let wt = self.check_expr(arg_list[0].expr, Some(TypeId::U64));
        if !wt.is_int() && wt != TypeId::ERROR {
            self.diags.error(
                arg_list[0].span,
                "conc.parloop.disjoint",
                "`rows_mut(width)` width must be an integer",
            );
        }
        self.out.call_targets[eid.0 as usize] = ResolvedCall::RowsMut {
            recv: base,
            elem_ty,
            width_expr: arg_list[0].expr,
        };
        self.intern_local_slice(elem_ty, true)
    }

    fn try_emit_comptime_reflection(
        &mut self,
        eid: ExprId,
        name: &str,
        tid: TypeId,
        extra: Option<ExprId>,
    ) -> Option<TypeId> {
        if let Some(val) = eval_comptime_reflection_for_type(self.index, self.ast, name, tid, extra)
        {
            self.out.call_targets[eid.0 as usize] = ResolvedCall::ComptimeInt(val);
            return Some(
                if matches!(name, "type_id" | "simd_lanes" | "simd_registers") {
                    TypeId::U32
                } else {
                    TypeId::U64
                },
            );
        }
        if let Some(s) =
            eval_comptime_reflection_str_for_type(self.index, self.ast, name, tid, extra)
        {
            let idx = self.out.comptime_strs.len() as u32;
            self.out.comptime_strs.push(s);
            self.out.call_targets[eid.0 as usize] = ResolvedCall::ComptimeStr(idx);
            return Some(TypeId::STR);
        }
        None
    }

    fn check_error_prop(
        &mut self,
        inner: ExprId,
        override_err: Option<ExprId>,
        span: Span,
    ) -> TypeId {
        let ity = self.check_expr(inner, None);
        self.consume_expr(inner);
        let ret_kind = self.tmeta(self.sig.ret_ty).kind.clone();
        match self.tmeta(ity).kind.clone() {
            TypeKind::Option(ok) => {
                if let Some(ov) = override_err {
                    match ret_kind {
                        TypeKind::Result(_, ret_err) => {
                            let ov_ty = self.check_expr(ov, Some(ret_err));
                            if !self.types_compatible(ov_ty, ret_err) {
                                let exp_s = self.fmt_ty(ret_err);
                                let got_s = self.fmt_ty(ov_ty);
                                self.diags.error(
                                    self.ast.expr(ov).span,
                                    "expr.error.propagate",
                                    format!(
                                        "`or return` override error type mismatch: expected `{exp_s}`, found `{got_s}`"
                                    ),
                                );
                            }
                        }
                        _ => {
                            self.check_expr(ov, None);
                            self.diags.error(
                                span,
                                "expr.error.propagate",
                                "`Option` `or return err` bridging requires an enclosing function returning `Result[T, E]`",
                            );
                        }
                    }
                } else if !matches!(ret_kind, TypeKind::Option(_))
                    && self.sig.ret_ty != TypeId::ERROR
                {
                    self.diags.error(
                        span,
                        "expr.error.propagate",
                        "propagating `Option[T]` with `?` requires an enclosing function returning `Option[U]` (use `or return Result.Err(err)` to bridge to `Result`)",
                    );
                }
                ok
            }
            TypeKind::Result(ok, err_ty) => {
                if let Some(ov) = override_err {
                    match ret_kind {
                        TypeKind::Result(_, ret_err) => {
                            let ov_ty = self.check_expr(ov, Some(ret_err));
                            if !self.types_compatible(ov_ty, ret_err) {
                                let exp_s = self.fmt_ty(ret_err);
                                let got_s = self.fmt_ty(ov_ty);
                                self.diags.error(
                                    self.ast.expr(ov).span,
                                    "expr.error.propagate",
                                    format!(
                                        "`or return` override error type mismatch: expected `{exp_s}`, found `{got_s}`"
                                    ),
                                );
                            }
                        }
                        _ => {
                            self.check_expr(ov, None);
                            self.diags.error(
                                span,
                                "expr.error.propagate",
                                "`or return err` requires an enclosing function returning `Result[T, E]`",
                            );
                        }
                    }
                } else {
                    match ret_kind {
                        TypeKind::Result(_, ret_err) => {
                            if !self.types_compatible(err_ty, ret_err) {
                                let exp_s = self.fmt_ty(ret_err);
                                let got_s = self.fmt_ty(err_ty);
                                self.diags.emit(
                                    Diagnostic::error(
                                        span,
                                        format!(
                                            "propagated error type mismatch: expected `{exp_s}`, found `{got_s}`"
                                        ),
                                    )
                                    .with_rule("expr.error.propagate")
                                    .with_primary_label(format!("expected `{exp_s}`, found `{got_s}`"))
                                    .with_help("use `or return Result.Err(override_err)` to convert the error type"),
                                );
                            }
                        }
                        _ if self.sig.ret_ty != TypeId::ERROR => {
                            self.diags.error(
                                span,
                                "expr.error.propagate",
                                "propagating `Result[T, E]` requires an enclosing function returning `Result[U, E]`",
                            );
                        }
                        _ => {}
                    }
                }
                ok
            }
            _ => {
                if let Some(ov) = override_err {
                    self.check_expr(ov, None);
                }
                if ity != TypeId::ERROR {
                    self.diags.error(
                        span,
                        "expr.error.propagate",
                        "`?` requires an `Option[T]` or `Result[T, E]` operand",
                    );
                }
                TypeId::ERROR
            }
        }
    }

    /// Type-checks a condition expression (`if cond:` / `loop cond:` / LHS of `&&`),
    /// leaving any `expr is Pat` bindings in `self.scopes` for the caller to truncate.
    fn check_cond_expr(&mut self, eid: ExprId) -> TypeId {
        let expr = self.ast.expr(eid).clone();
        let ty = match &expr.kind {
            ExprKind::Is { scrutinee, pat } => {
                if self.simd_loop_depth > 0 {
                    self.diags.error(
                        expr.span,
                        "data.simd-loop",
                        "`is` pattern matching is forbidden inside `simd loop`",
                    );
                }
                let sty = self.check_expr(*scrutinee, None);
                let sprov = self.infer_slice_provenance(*scrutinee);
                let before = self.out.locals.len();
                self.bind_pattern(*pat, sty, self.resolve_place(*scrutinee).is_some(), sprov);
                self.record_pattern_rowid_origins(*scrutinee, before);
                TypeId::BOOL
            }
            ExprKind::Binary(BinOp::And, lhs, rhs) => {
                self.check_cond_expr(*lhs);
                if self.has_non_copy {
                    let saved = self.move_states.clone();
                    self.check_cond_expr(*rhs);
                    for i in 0..saved.len().min(self.move_states.len()) {
                        if saved[i] != self.move_states[i] {
                            self.move_states[i] = MoveState::MaybeMoved;
                            self.out.locals[i].needs_drop_flag = true;
                        }
                    }
                } else {
                    self.check_cond_expr(*rhs);
                }
                TypeId::BOOL
            }
            ExprKind::Paren(inner) => self.check_cond_expr(*inner),
            _ => {
                let borrow_mark = self.borrows.len();
                let t = self.check_expr(eid, Some(TypeId::BOOL));
                self.borrows.truncate(borrow_mark);
                return t;
            }
        };
        self.out.expr_types[eid.0 as usize] = ty;
        ty
    }

    fn check_if(
        &mut self,
        cond: ExprId,
        then_stmts: IdRange,
        else_stmts: IdRange,
        expected: Option<TypeId>,
    ) -> TypeId {
        self.scope_depth += 1;
        let mark = self.scopes.len();
        let ct = self.check_cond_expr(cond);
        if ct != TypeId::BOOL && ct != TypeId::ERROR {
            self.diags.error(
                self.ast.expr(cond).span,
                "expr.control.value",
                "`if` condition must have type `bool`",
            );
        }
        let saved_nonzero = self.nonzero_mask;
        let then_nonzero_add = self.collect_cmp_zero_mask(cond, false);
        let saved_bounds = self.save_bounds();
        let tb_mark = self.collect_lt_bounds_into_tmp(cond, false);
        let tb_end = self.tmp_bounds.len();
        let saved_moves = self.has_non_copy.then(|| self.move_states.clone());
        self.nonzero_mask = saved_nonzero | then_nonzero_add;
        for idx in tb_mark..tb_end {
            let (i, s) = self.tmp_bounds[idx];
            self.add_in_bounds(i, s);
        }
        self.tmp_bounds.truncate(tb_mark);
        let tt = self.check_block(then_stmts, expected);
        self.nonzero_mask = saved_nonzero;
        self.scopes.truncate(mark);
        self.scope_depth -= 1;
        let mut then_moves_opt = saved_moves.map(|saved| {
            let then_moves = self.move_states.clone();
            for (i, st) in saved.into_iter().enumerate() {
                self.move_states[i] = st;
            }
            then_moves
        });
        let et = if else_stmts.len > 0 {
            self.restore_bounds(saved_bounds);
            self.check_block(else_stmts, expected.or(Some(tt)))
        } else {
            TypeId::VOID
        };
        if else_stmts.len == 0 && self.block_diverges(then_stmts) {
            self.nonzero_mask = saved_nonzero | self.collect_cmp_zero_mask(cond, true);
            self.pop_bounds(saved_bounds);
            let ab_mark = self.collect_lt_bounds_into_tmp(cond, true);
            let ab_end = self.tmp_bounds.len();
            for idx in ab_mark..ab_end {
                let (i, s) = self.tmp_bounds[idx];
                self.add_in_bounds(i, s);
            }
            self.tmp_bounds.truncate(ab_mark);
        } else {
            self.nonzero_mask = saved_nonzero;
            self.pop_bounds(saved_bounds);
        }

        let res_ty = if else_stmts.len == 0 {
            TypeId::VOID
        } else if tt == TypeId::NEVER {
            et
        } else if et == TypeId::NEVER {
            tt
        } else if tt == et {
            if let Some(exp) = expected
                && self.is_borrow_slice_coercion(tt, exp)
            {
                exp
            } else {
                tt
            }
        } else if expected.is_none() && tt == TypeId::F64 && et == TypeId::F32 {
            let last_sid = self.ast.stmt_ids[then_stmts.as_usize()].last().copied();
            let mut chosen = tt;
            if let Some(sid) = last_sid {
                if let StmtKind::Expr(te) = self.ast.stmt(sid).kind {
                    if self.is_untyped_float_lit(te) {
                        self.check_expr(te, Some(TypeId::F32));
                        chosen = TypeId::F32;
                    }
                }
            }
            chosen
        } else if self.is_borrow_slice_coercion(tt, et) {
            et
        } else if self.is_borrow_slice_coercion(et, tt) {
            tt
        } else if let (
            TypeKind::Slice { elem: e1, .. },
            TypeKind::Slice { elem: e2, .. },
        ) = (&self.tmeta(tt).kind, &self.tmeta(et).kind)
            && self.types_exact_eq(*e1, *e2)
        {
            let e = *e1;
            self.intern_local_slice(e, false)
        } else if tt.can_widen_to(et) {
            et
        } else if et.can_widen_to(tt) {
            tt
        } else if tt != TypeId::VOID
            && et != TypeId::VOID
            && tt != TypeId::ERROR
            && et != TypeId::ERROR
        {
            let ts = self.fmt_ty(tt);
            let es = self.fmt_ty(et);
            self.diags.error(
                self.ast.expr(cond).span,
                "expr.control.value",
                format!("`if` and `else` branches have incompatible types: `{ts}` vs `{es}`"),
            );
            TypeId::ERROR
        } else {
            TypeId::VOID
        };

        if else_stmts.len > 0 {
            let then_borrow = self.is_borrow_slice_coercion(tt, res_ty);
            let else_borrow = self.is_borrow_slice_coercion(et, res_ty);
            if then_borrow {
                if let Some(te) = self.block_tail_expr(then_stmts) {
                    self.register_borrow_coercion(te, tt, res_ty, self.ast.expr(te).span);
                }
            } else if let Some(ref mut tm) = then_moves_opt
                && tt != TypeId::VOID
                && tt != TypeId::NEVER
            {
                std::mem::swap(&mut *self.move_states, tm);
                self.consume_block_tail(then_stmts);
                std::mem::swap(&mut *self.move_states, tm);
            }
            if else_borrow {
                if let Some(ee) = self.block_tail_expr(else_stmts) {
                    self.register_borrow_coercion(ee, et, res_ty, self.ast.expr(ee).span);
                }
            } else if then_moves_opt.is_some() && et != TypeId::VOID && et != TypeId::NEVER {
                self.consume_block_tail(else_stmts);
            }
        }
        if let Some(then_moves) = then_moves_opt {
            let then_diverges = tt == TypeId::NEVER || self.block_diverges(then_stmts);
            let else_diverges = else_stmts.len > 0
                && (et == TypeId::NEVER || self.block_diverges(else_stmts));
            if then_diverges && !else_diverges {
                // `then` never reaches the join point; keep `else`/fallthrough move states.
                // Still arm drop flags if a diverging path (e.g. `break`) moved an outer local.
                for i in 0..then_moves.len().min(self.move_states.len()) {
                    if then_moves[i] != self.move_states[i] {
                        self.out.locals[i].needs_drop_flag = true;
                    }
                }
            } else if else_diverges && !then_diverges {
                // `else` never reaches the join point; restore `then` move states.
                for i in 0..then_moves.len().min(self.move_states.len()) {
                    if then_moves[i] != self.move_states[i] {
                        self.out.locals[i].needs_drop_flag = true;
                    }
                    self.move_states[i] = then_moves[i];
                }
            } else {
                // Merge move states (`mem.own.drop-flags`): moved on one path -> `MaybeMoved` + drop flag!
                for i in 0..then_moves.len().min(self.move_states.len()) {
                    if then_moves[i] != self.move_states[i] {
                        self.move_states[i] = MoveState::MaybeMoved;
                        self.out.locals[i].needs_drop_flag = true;
                    }
                }
            }
        }

        res_ty
    }

    fn check_match(
        &mut self,
        scrutinee: ExprId,
        arms: IdRange,
        expected: Option<TypeId>,
        span: Span,
    ) -> TypeId {
        let sty = self.check_expr(scrutinee, None);
        let astart = arms.start as usize;
        let alen = arms.len as usize;
        let scrutinee_non_copy = !self.tmeta(sty).is_copy;
        if scrutinee_non_copy {
            self.has_non_copy = true;
        }
        let consumes_scrutinee = scrutinee_non_copy && (0..alen).any(|i| {
            let p = self.ast.match_arms[astart + i].pat;
            self.pat_has_binding(p)
        });
        let scrutinee_place = self.resolve_place(scrutinee);
        let scrutinee_is_place = scrutinee_place.is_some();
        let borrow_mark = self.borrows.len();
        if consumes_scrutinee {
            self.consume_expr(scrutinee);
        } else if scrutinee_non_copy {
            if let Some((slid, sfield)) = scrutinee_place {
                self.check_borrow_conflict(slid, sfield, false, self.ast.expr(scrutinee).span);
                self.borrows.push(ActiveBorrow {
                    local: slid,
                    field: sfield,
                    kind: BorrowKind::Shared,
                    scope_depth: self.scope_depth + 1,
                    span: self.ast.expr(scrutinee).span,
                });
            }
        }
        let mut has_wildcard = false;
        let mut cov_arr = [SymId::INVALID; 16];
        let mut cov_len = 0usize;
        let mut cov_extra: Vec<SymId> = Vec::new();
        let mut covered_bools = [false; 2];
        let mut result_ty = expected;

        let saved_moves = if self.has_non_copy {
            Some(self.move_states.clone())
        } else {
            None
        };
        let mut merged_moves: Option<Vec<MoveState>> = None;

        let sprov = self.infer_slice_provenance(scrutinee);

        for i in 0..alen {
            let arm = self.ast.match_arms[astart + i];
            if let Some(ref saved) = saved_moves {
                for (idx, &st) in saved.iter().enumerate() {
                    self.move_states[idx] = st;
                }
            }
            self.scope_depth += 1;
            let mark = self.scopes.len();
            let before = self.out.locals.len();
            self.bind_pattern(arm.pat, sty, !consumes_scrutinee && scrutinee_is_place, sprov);
            self.record_pattern_rowid_origins(scrutinee, before);
            if let Some(g) = arm.guard {
                self.check_expr(g, Some(TypeId::BOOL));
            } else {
                self.record_pattern_coverage(
                    arm.pat,
                    &mut has_wildcard,
                    &mut cov_arr,
                    &mut cov_len,
                    &mut cov_extra,
                    &mut covered_bools,
                );
            }
            let aty = self.check_block(arm.body, result_ty);
            if aty != TypeId::VOID && aty != TypeId::NEVER {
                self.consume_block_tail(arm.body);
            }
            if result_ty.is_none() && aty != TypeId::NEVER && aty != TypeId::ERROR {
                result_ty = Some(aty);
            } else if let Some(prev) = result_ty
                && prev != TypeId::VOID
                && prev != TypeId::ERROR
                && aty != TypeId::NEVER
                && aty != TypeId::ERROR
            {
                if self.types_compatible(aty, prev) || self.is_borrow_slice_coercion(aty, prev) {
                    // compatible with existing result type
                } else if expected.is_none()
                    && (prev.can_widen_to(aty) || self.is_borrow_slice_coercion(prev, aty))
                {
                    result_ty = Some(aty);
                } else if aty != TypeId::VOID || expected.is_some() {
                    let ps = self.fmt_ty(prev);
                    let as_ = self.fmt_ty(aty);
                    self.diags.error(
                        self.ast.pat(arm.pat).span,
                        "expr.control.value",
                        format!("`match` arm type mismatch: expected `{ps}`, found `{as_}`"),
                    );
                }
            }
            if aty != TypeId::NEVER {
                if let Some(ref saved) = saved_moves {
                    let n = saved.len();
                    if let Some(ref mut merged) = merged_moves {
                        for idx in 0..n {
                            if merged[idx] != self.move_states[idx] {
                                merged[idx] = MoveState::MaybeMoved;
                                self.out.locals[idx].needs_drop_flag = true;
                            }
                        }
                    } else {
                        merged_moves = Some(self.move_states[..n].to_vec());
                    }
                }
            }
            self.scopes.truncate(mark);
            self.scope_depth -= 1;
        }
        if let Some(merged) = merged_moves {
            for (idx, st) in merged.into_iter().enumerate() {
                self.move_states[idx] = st;
            }
        }
        self.borrows.truncate(borrow_mark);

        // `pat.exhaustiveness`: verify enum/Option/Result/bool exhaustiveness!
        if !has_wildcard {
            let has_cov = |sym: SymId| -> bool {
                cov_arr[..cov_len].contains(&sym) || cov_extra.contains(&sym)
            };
            let has_cov_name = |name: &str| -> bool {
                cov_arr[..cov_len]
                    .iter()
                    .chain(cov_extra.iter())
                    .any(|s| self.interner.resolve_sym(*s) == name)
            };
            let missing_err: Option<String> = match &self.tmeta(sty).kind {
                TypeKind::Enum(em) => em.variants.iter().find(|v| !has_cov(v.name)).map(|v| {
                    let vname = self.index.interner.resolve(v.name);
                    format!("non-exhaustive `match`: missing variant `{vname}`")
                }),
                TypeKind::Option(_) => {
                    if !(has_cov_name("Some") && has_cov_name("None")) {
                        Some("non-exhaustive `match` on `Option[T]`".to_string())
                    } else {
                        None
                    }
                }
                TypeKind::Result(..) => {
                    if !(has_cov_name("Ok") && has_cov_name("Err")) {
                        Some("non-exhaustive `match` on `Result[T, E]`".to_string())
                    } else {
                        None
                    }
                }
                TypeKind::Primitive if sty == TypeId::BOOL => {
                    if !(covered_bools[0] && covered_bools[1]) {
                        Some("non-exhaustive `match` on `bool`".to_string())
                    } else {
                        None
                    }
                }
                _ => None,
            };
            if let Some(msg) = missing_err {
                self.diags.error(span, "pat.exhaustiveness", msg);
            }
        }

        result_ty.unwrap_or(TypeId::VOID)
    }

    fn pat_has_binding(&self, pid: PatId) -> bool {
        match self.ast.pat(pid).kind {
            PatKind::Ident(sym) => {
                self.interner.resolve_sym(sym) != "None"
                    && self.index.resolve_const_in_file(self.sig.header_span.file, sym).is_none()
            }
            PatKind::Call(_, _, sub_range) | PatKind::Tuple(sub_range) => {
                let s = sub_range.start as usize;
                let l = sub_range.len as usize;
                (0..l).any(|i| self.pat_has_binding(self.ast.pat_ids[s + i]))
            }
            PatKind::Or(alts) => {
                let s = alts.start as usize;
                let l = alts.len as usize;
                (0..l).any(|i| self.pat_has_binding(self.ast.pat_ids[s + i]))
            }
            _ => false,
        }
    }

    fn bind_pattern(
        &mut self,
        pid: PatId,
        scrutinee_ty: TypeId,
        scrutinee_is_place: bool,
        scrutinee_prov: (Option<u64>, u32),
    ) {
        let pat = self.ast.pat(pid);
        match pat.kind {
            PatKind::Ident(sym) => {
                let name = self.interner.resolve_sym(sym);
                if name == "None" {
                    return;
                }
                if let Some((cty, cval)) = self.index.resolve_const_in_file(self.sig.header_span.file, sym) {
                    if !matches!(cval, ConstVal::Int(_) | ConstVal::Bool(_) | ConstVal::Float(_)) {
                        self.diags.error(
                            pat.span,
                            "pat.type",
                            "only scalar constants (int, bool, float) can be used in patterns",
                        );
                        return;
                    }
                    if !self.types_compatible(cty, scrutinee_ty) {
                        let got = self.fmt_ty(cty);
                        let exp = self.fmt_ty(scrutinee_ty);
                        self.diags.error(
                            pat.span,
                            "pat.type",
                            format!("constant pattern has type `{got}`, expected `{exp}`"),
                        );
                    }
                    self.out.pat_consts[pid.0 as usize] = Some(cval);
                    return;
                }
                if !self.tmeta(scrutinee_ty).is_copy {
                    self.has_non_copy = true;
                }
                let has_borrow = self.local_type_contains_borrow(scrutinee_ty);
                let lid = LocalId(self.out.locals.len() as u32);
                self.out.locals.push(LocalInfo {
                    name: sym,
                    ty: scrutinee_ty,
                    is_mut: false,
                    is_param: false,
                    borrow_origin: if scrutinee_is_place && !self.tmeta(scrutinee_ty).is_copy {
                        BorrowOrigin::IsPattern
                    } else {
                        BorrowOrigin::None
                    },
                    needs_drop_flag: false,
                    slice_origin: if has_borrow { scrutinee_prov.0 } else { None },
                    scope_depth: self.scope_depth as u32,
                    borrow_depth: if has_borrow {
                        scrutinee_prov.1
                    } else {
                        self.scope_depth as u32
                    },
                    span: pat.span,
                });
                self.move_states.push(MoveState::Live);
                self.scopes.push((sym, lid));
            }
            PatKind::Qualified(a, b) => {
                if let Some((cty, cval)) = self.index.resolve_qualified_const(self.sig.header_span.file, a, b) {
                    if !matches!(cval, ConstVal::Int(_) | ConstVal::Bool(_) | ConstVal::Float(_)) {
                        self.diags.error(
                            pat.span,
                            "pat.type",
                            "only scalar constants (int, bool, float) can be used in patterns",
                        );
                        return;
                    }
                    if !self.types_compatible(cty, scrutinee_ty) {
                        let got = self.fmt_ty(cty);
                        let exp = self.fmt_ty(scrutinee_ty);
                        self.diags.error(
                            pat.span,
                            "pat.type",
                            format!("constant pattern has type `{got}`, expected `{exp}`"),
                        );
                    }
                    self.out.pat_consts[pid.0 as usize] = Some(cval);
                }
            }
            PatKind::Tuple(sub_range) => {
                let mut elem_arr = [TypeId::ERROR; 16];
                let mut elem_len = 0usize;
                let sstart = sub_range.start as usize;
                let slen = sub_range.len as usize;
                if let TypeKind::Tuple(elems) = &self.tmeta(scrutinee_ty).kind {
                    let actual_len = elems.len();
                    elem_len = actual_len.min(16);
                    elem_arr[..elem_len].copy_from_slice(&elems[..elem_len]);
                    if slen != actual_len {
                        self.diags.error(
                            pat.span,
                            "pat.type",
                            format!("tuple pattern has {slen} elements, expected {actual_len}"),
                        );
                    }
                } else if scrutinee_ty != TypeId::ERROR {
                    let got = self.fmt_ty(scrutinee_ty);
                    self.diags.error(
                        pat.span,
                        "pat.type",
                        format!("tuple pattern cannot match non-tuple type `{got}`"),
                    );
                }
                for i in 0..slen {
                    let sp = self.ast.pat_ids[sstart + i];
                    let pt = if i < elem_len {
                        elem_arr[i]
                    } else {
                        TypeId::ERROR
                    };
                    self.bind_pattern(sp, pt, scrutinee_is_place, scrutinee_prov);
                }
            }
            PatKind::Call(first, second, sub_range) => {
                let vname_sym = second.unwrap_or(first);
                let vname = self.interner.resolve_sym(vname_sym);
                let mut payload_arr = [TypeId::ERROR; 8];
                let mut payload_len = 0usize;
                match &self.tmeta(scrutinee_ty).kind {
                    TypeKind::Option(t) if vname == "Some" => {
                        payload_arr[0] = *t;
                        payload_len = 1;
                    }
                    TypeKind::Result(ok, _) if vname == "Ok" => {
                        payload_arr[0] = *ok;
                        payload_len = 1;
                    }
                    TypeKind::Result(_, err) if vname == "Err" => {
                        payload_arr[0] = *err;
                        payload_len = 1;
                    }
                    TypeKind::Enum(em) => {
                        if let Some(v) = em.variants.iter().find(|v| v.name == vname_sym) {
                            payload_len = v.payload.len().min(8);
                            payload_arr[..payload_len].copy_from_slice(&v.payload[..payload_len]);
                        }
                    }
                    _ => {}
                }
                let sstart = sub_range.start as usize;
                let slen = sub_range.len as usize;
                for i in 0..slen {
                    let sp = self.ast.pat_ids[sstart + i];
                    let pt = if i < payload_len {
                        payload_arr[i]
                    } else {
                        TypeId::ERROR
                    };
                    self.bind_pattern(sp, pt, scrutinee_is_place, scrutinee_prov);
                }
            }
            PatKind::Or(alts) => {
                let astart = alts.start as usize;
                let alen = alts.len as usize;
                let first = self.ast.pat_ids[astart];
                self.bind_pattern(first, scrutinee_ty, scrutinee_is_place, scrutinee_prov);
                if alen > 1 {
                    let locals_mark = self.out.locals.len();
                    let scopes_mark = self.scopes.len();
                    let moves_mark = self.move_states.len();
                    for i in 1..alen {
                        let alt = self.ast.pat_ids[astart + i];
                        self.bind_pattern(alt, scrutinee_ty, scrutinee_is_place, scrutinee_prov);
                    }
                    self.out.locals.truncate(locals_mark);
                    self.scopes.truncate(scopes_mark);
                    self.move_states.truncate(moves_mark);
                }
            }
            _ => {}
        }
    }

    fn record_pattern_coverage(
        &self,
        pid: PatId,
        has_wildcard: &mut bool,
        cov_arr: &mut [SymId; 16],
        cov_len: &mut usize,
        cov_extra: &mut Vec<SymId>,
        bools: &mut [bool; 2],
    ) {
        let mut push_sym = |s: SymId| {
            if *cov_len < 16 {
                cov_arr[*cov_len] = s;
                *cov_len += 1;
            } else {
                cov_extra.push(s);
            }
        };
        match &self.ast.pat(pid).kind {
            PatKind::Wildcard => *has_wildcard = true,
            PatKind::Ident(sym) => {
                if self.interner.resolve_sym(*sym) == "None" {
                    push_sym(*sym);
                } else if let Some(cv) = self.out.pat_consts[pid.0 as usize] {
                    if let ConstVal::Bool(b) = cv {
                        bools[b as usize] = true;
                    }
                } else {
                    *has_wildcard = true;
                }
            }
            PatKind::Bool(b) => bools[*b as usize] = true,
            PatKind::Qualified(_, v) => {
                if let Some(cv) = self.out.pat_consts[pid.0 as usize] {
                    if let ConstVal::Bool(b) = cv {
                        bools[b as usize] = true;
                    }
                } else {
                    push_sym(*v);
                }
            }
            PatKind::Call(first, second, _) => push_sym(second.unwrap_or(*first)),
            PatKind::Tuple(sub_range) => {
                let all_wild = self.ast.pat_ids[sub_range.as_usize()].iter().all(|&sp| {
                    matches!(self.ast.pat(sp).kind, PatKind::Wildcard)
                        || (matches!(self.ast.pat(sp).kind, PatKind::Ident(s) if self.interner.resolve_sym(s) != "None")
                            && self.out.pat_consts[sp.0 as usize].is_none())
                });
                if all_wild {
                    *has_wildcard = true;
                }
            }
            PatKind::Or(alts) => {
                for &a in &self.ast.pat_ids[alts.as_usize()] {
                    self.record_pattern_coverage(
                        a,
                        has_wildcard,
                        cov_arr,
                        cov_len,
                        cov_extra,
                        bools,
                    );
                }
            }
            _ => {}
        }
    }
}

/// Zero-allocation fast path for simple literal const defaults (`0`, `-1`, `true`, `false`, `1.0`)
/// used in Pass 1 struct field defaults and `set` parameter defaults.
#[inline]
fn fast_eval_simple_const(raw: &str, expected: TypeId) -> Option<ConstVal> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if expected == TypeId::BOOL {
        return match s {
            "true" => Some(ConstVal::Bool(true)),
            "false" => Some(ConstVal::Bool(false)),
            _ => None,
        };
    }
    if expected.is_float() {
        let bytes = s.as_bytes();
        let first = bytes[0];
        if (first.is_ascii_digit() || first == b'-')
            && bytes
                .iter()
                .all(|&b| b.is_ascii_digit() || matches!(b, b'.' | b'-' | b'+' | b'e' | b'E'))
        {
            return s.parse::<f64>().ok().map(ConstVal::Float);
        }
        return None;
    }
    if expected.is_int() {
        let (neg, digits) = if let Some(rest) = s.strip_prefix('-') {
            (true, rest)
        } else {
            (false, s)
        };
        let bytes = digits.as_bytes();
        if !bytes.is_empty() && bytes.len() <= 18 && bytes.iter().all(|b| b.is_ascii_digit()) {
            let mut acc: i64 = 0;
            for &b in bytes {
                acc = acc * 10 + (b - b'0') as i64;
            }
            return Some(ConstVal::Int(if neg { -acc } else { acc }));
        }
    }
    None
}

fn lookup_poly_math(name: &str) -> Option<PolyMathOp> {
    Some(match name {
        "min" => PolyMathOp::Min,
        "max" => PolyMathOp::Max,
        "abs" => PolyMathOp::Abs,
        "clamp" => PolyMathOp::Clamp,
        "fma" => PolyMathOp::Fma,
        "lerp" => PolyMathOp::Lerp,
        "sign" => PolyMathOp::Sign,
        _ => return None,
    })
}

fn lookup_math_intrinsic(name: &str) -> Option<RuntimeFn> {
    Some(match name {
        "sin" => RuntimeFn::MathSin,
        "cos" => RuntimeFn::MathCos,
        "tan" => RuntimeFn::MathTan,
        "asin" => RuntimeFn::MathAsin,
        "acos" => RuntimeFn::MathAcos,
        "atan" => RuntimeFn::MathAtan,
        "atan2" => RuntimeFn::MathAtan2,
        "sqrt" => RuntimeFn::MathSqrt,
        "pow" => RuntimeFn::MathPow,
        "floor" => RuntimeFn::MathFloor,
        "ceil" => RuntimeFn::MathCeil,
        "round" => RuntimeFn::MathRound,
        "trunc" => RuntimeFn::MathTrunc,
        "exp" => RuntimeFn::MathExp,
        "log" => RuntimeFn::MathLog,
        "log10" => RuntimeFn::MathLog10,
        _ => return None,
    })
}

fn lookup_clock_intrinsic(name: &str) -> Option<RuntimeFn> {
    Some(match name {
        "clock_cycles" => RuntimeFn::ClockCycles,
        "clock_nanos" => RuntimeFn::ClockNanos,
        "clock_seconds" => RuntimeFn::ClockSeconds,
        "clock_frequency" => RuntimeFn::ClockFrequency,
        "timer_overhead" => RuntimeFn::TimerOverhead,
        _ => return None,
    })
}

fn common_numeric(a: TypeId, b: TypeId) -> Option<TypeId> {
    if a == b {
        Some(a)
    } else if a.can_widen_to(b) {
        Some(b)
    } else if b.can_widen_to(a) {
        Some(a)
    } else {
        None
    }
}

/// Records all functions referenced (called or taken as function pointers) by `typed`.
#[inline]
pub fn collect_used_fns(typed: &TypedBody, used: &mut [bool]) {
    for &fid in &typed.used_fns {
        if let Some(slot) = used.get_mut(fid.0 as usize) {
            *slot = true;
        }
    }
}

/// Thread-safe variant of `collect_used_fns` for parallel Pass 1.5 workers.
#[inline]
pub fn collect_used_fns_atomic(typed: &TypedBody, used: &[std::sync::atomic::AtomicBool]) {
    use std::sync::atomic::Ordering;
    for &fid in &typed.used_fns {
        if let Some(slot) = used.get(fid.0 as usize) {
            if !slot.load(Ordering::Relaxed) {
                slot.store(true, Ordering::Relaxed);
            }
        }
    }
}

/// Returns whether `index` has an entry point (main, test, bench, or GPU stage)
/// that enables unused-function warnings for `only_file`.
pub fn has_unused_fn_entry(index: &ProgramIndex, only_file: Option<FileId>) -> bool {
    index.entry_fn.is_some()
        || (only_file.is_none() && (!index.test_fns.is_empty() || !index.bench_fns.is_empty()))
        || index.fns.iter().any(|s| {
            only_file.is_none_or(|f| s.header_span.file == f)
                && (s.test_name.is_some() || s.bench_name.is_some() || s.gpu_stage.is_some())
        })
}

/// Returns whether `sig` is eligible for an `items.lint.unused` warning.
pub fn is_unused_fn_candidate(
    index: &ProgramIndex,
    sig: &FnSig,
    only_file: Option<FileId>,
) -> bool {
    if sig.is_extern
        || sig.is_c_abi
        || sig.allow_unused
        || matches!(sig.kind, crate::ast::FnKind::Asm(_))
        || sig.test_name.is_some()
        || sig.bench_name.is_some()
        || sig.gpu_stage.is_some()
        || index.entry_fn == Some(sig.id)
        || index.is_std_file(sig.header_span.file)
    {
        return false;
    }
    if let Some(f) = only_file {
        if sig.header_span.file != f {
            return false;
        }
    }
    !index.interner.resolve(sig.name).starts_with('_')
}

/// Emits `items.lint.unused` warnings for unreferenced non-entry functions.
/// Suppressed via `@allow(unused)` or a leading `_` in the function name.
pub fn emit_unused_fn_warnings(
    index: &ProgramIndex,
    is_used: impl Fn(usize) -> bool,
    only_file: Option<FileId>,
    diags: &mut DiagBag,
) {
    if !has_unused_fn_entry(index, only_file) {
        return;
    }

    for (fi, sig) in index.fns.iter().enumerate() {
        if is_used(fi) || !is_unused_fn_candidate(index, sig, only_file) {
            continue;
        }
        let name = index.interner.resolve(sig.name);
        diags.warning(
            sig.header_span,
            "items.lint.unused",
            format!("function `{name}` is never used (annotate with `@allow(unused)` to silence)"),
        );
    }
}
