use rustc_hash::{FxHashMap, FxHashSet};
use crate::ast::*;

pub const TYPE_VOID: u32 = 0;
pub const TYPE_BOOL: u32 = 1;
pub const TYPE_I8: u32 = 2;
pub const TYPE_I16: u32 = 3;
pub const TYPE_I32: u32 = 4;
pub const TYPE_I64: u32 = 5;
pub const TYPE_U8: u32 = 6;
pub const TYPE_U16: u32 = 7;
pub const TYPE_U32: u32 = 8;
pub const TYPE_U64: u32 = 9;
pub const TYPE_F32: u32 = 10;
pub const TYPE_F64: u32 = 11;
pub const TYPE_STR: u32 = 12;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum SemType {
    Void,
    Bool,
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Str,
    Slice(u32),
    Handle(u32),
    Struct(u32),
    Enum(u32),
    Table(u32),
    View(u32),
    Flags(u32),
    FieldRef(u32),
    Multi(u32),
    Error,
}

impl SemType {
    pub fn size_bytes(self, sema: &Sema) -> usize {
        match self {
            SemType::Void | SemType::Error => 0,
            SemType::Bool | SemType::I8 | SemType::U8 => 1,
            SemType::I16 | SemType::U16 => 2,
            SemType::I32 | SemType::U32 | SemType::F32 => 4,
            SemType::I64 | SemType::U64 | SemType::F64 | SemType::Str | SemType::FieldRef(_) => 8,
            SemType::Slice(_) => 16,
            SemType::Handle(_) => 8,
            SemType::Struct(id) => {
                let s = &sema.structs[id as usize];
                s.total_size
            }
            SemType::Enum(eid) => {
                if sema.enums.get(eid as usize).map_or(false, |e| e.is_unit()) {
                    4
                } else {
                    16
                }
            }
            SemType::Table(_) => 8,
            SemType::View(_) => 8,
            SemType::Flags(fid) => {
                let f = &sema.flags[fid as usize];
                f.underlying_ty.size_bytes(sema)
            }
            SemType::Multi(fid) => {
                if let Some(f) = sema.functions.get(fid as usize) {
                    f.ret_types.iter().map(|t| t.size_bytes(sema)).sum()
                } else {
                    0
                }
            }
        }
    }

    #[inline(always)]
    pub fn is_integer(self) -> bool {
        matches!(
            self,
            SemType::I8
                | SemType::I16
                | SemType::I32
                | SemType::I64
                | SemType::U8
                | SemType::U16
                | SemType::U32
                | SemType::U64
                | SemType::Flags(_)
        )
    }

    #[inline(always)]
    pub fn is_signed_int(self) -> bool {
        matches!(self, SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64)
    }

    #[inline(always)]
    pub fn is_unsigned_int(self) -> bool {
        matches!(self, SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64)
    }

    #[inline(always)]
    pub fn is_float(self) -> bool {
        matches!(self, SemType::F32 | SemType::F64)
    }

    #[inline(always)]
    pub fn is_numeric(self) -> bool {
        self.is_integer() || self.is_float()
    }

    #[inline(always)]
    pub fn can_cast_to(self, target: SemType) -> bool {
        if self == target {
            return true;
        }
        if self.is_numeric() && target.is_numeric() {
            return true;
        }
        if self == SemType::Bool && target.is_integer() {
            return true;
        }
        if matches!(self, SemType::Enum(_) | SemType::Flags(_)) && target.is_integer() {
            return true;
        }
        false
    }

    pub fn can_implicitly_widen_to(self, target: SemType, sema: &Sema) -> bool {
        if self == target {
            return true;
        }
        if self == SemType::Error || target == SemType::Error {
            return false;
        }

        // Flags coerce to underlying type and then widen
        if let SemType::Flags(fid) = self {
            if (fid as usize) < sema.flags.len() {
                let uty = sema.flags[fid as usize].underlying_ty;
                if uty == target || uty.can_implicitly_widen_to(target, sema) {
                    return true;
                }
                if target.is_integer() && uty.size_bytes(sema) <= target.size_bytes(sema) {
                    return true;
                }
            }
        }

        // Unit Enum (all variants have empty payloads) coerces to integer
        if let SemType::Enum(eid) = self {
            if target.is_integer() && (eid as usize) < sema.enums.len() {
                let edef = &sema.enums[eid as usize];
                if edef.variants.iter().all(|v| v.payload_types.is_empty()) {
                    return true;
                }
            }
        }

        // Signed integer widening: i8 -> i16 -> i32 -> i64
        if self.is_signed_int() && target.is_signed_int() {
            return self.size_bytes(sema) <= target.size_bytes(sema);
        }

        // Unsigned integer widening: u8 -> u16 -> u32 -> u64
        if self.is_unsigned_int() && target.is_unsigned_int() {
            return self.size_bytes(sema) <= target.size_bytes(sema);
        }

        // Unsigned to strictly larger signed integer: u8 -> i16, i32, i64; u16 -> i32, i64; u32 -> i64
        if self.is_unsigned_int() && target.is_signed_int() {
            return self.size_bytes(sema) < target.size_bytes(sema);
        }

        // Integer to floating-point widening: any int -> f32 or f64
        if self.is_integer() && target.is_float() {
            return true;
        }

        // Float widening: f32 -> f64
        if self == SemType::F32 && target == SemType::F64 {
            return true;
        }

        false
    }
}

#[derive(Clone, Copy, Debug)]
pub struct StructFieldInfo {
    pub offset: usize,
    pub size: usize,
    pub ty: SemType,
    pub default_val: Option<ExprId>,
}

pub struct StructField {
    pub name: std::sync::Arc<str>,
    pub span: (u32, u32),
    pub ty: SemType,
    pub offset: usize,
    pub default_val: Option<ExprId>,
}

pub struct StructDef {
    pub name: String,
    pub fields: Vec<StructField>,
    pub field_map: FxHashMap<String, StructFieldInfo>,
    pub total_size: usize,
    pub is_simd: bool,
    pub simd_lane_type: Option<SemType>,
    pub simd_lane_count: usize,
}

impl StructDef {
    #[inline(always)]
    pub fn get_field(&self, name: &str) -> Option<StructFieldInfo> {
        self.field_map.get(name).copied()
    }
}

pub struct EnumVariantDef {
    pub name: String,
    pub discriminant: u32,
    pub payload_types: Vec<SemType>,
}

pub struct EnumDef {
    pub name: String,
    pub variants: Vec<EnumVariantDef>,
    pub variant_map: FxHashMap<String, u32>,
}

impl EnumDef {
    #[inline]
    pub fn variant_discriminant(&self, name: &str) -> Option<u32> {
        self.variant_map
            .get(name)
            .map(|&idx| self.variants[idx as usize].discriminant)
    }

    #[inline]
    pub fn is_unit(&self) -> bool {
        self.variants.iter().all(|v| v.payload_types.is_empty())
    }
}

#[derive(Clone, Debug)]
pub struct FlagVariantDef {
    pub name: String,
    pub value: u64,
}

#[derive(Clone, Debug)]
pub struct FlagDef {
    pub name: String,
    pub underlying_ty: SemType,
    pub variants: Vec<FlagVariantDef>,
    pub variant_map: FxHashMap<String, u64>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum ConstValue {
    Int(i128),
    Float(f64),
    Bool(bool),
    Str(String),
}

#[derive(Clone, Debug)]
pub struct ConstDef {
    pub name: String,
    pub span: (u32, u32),
    pub ty: SemType,
    pub val: ConstValue,
    pub value_expr: ExprId,
}

pub struct TableColumn {
    pub name: String,
    pub ty: SemType,
    pub bit_idx: u8,
    pub default_val: Option<ExprId>,
}

pub struct TableDef {
    pub name: String,
    pub cap: Option<u64>,
    pub columns: Vec<TableColumn>,
    pub column_map: FxHashMap<String, u8>,
    pub struct_columns: FxHashMap<String, u32>,
    pub row_struct_size: usize,
    pub row_offsets: Vec<usize>,
    pub row_struct_id: u32,
}

impl TableDef {
    #[inline]
    pub fn find_column_by_spans<'a>(
        &'a self,
        src: &str,
        spans: &[(u32, u32)],
    ) -> Option<&'a TableColumn> {
        self.columns.iter().find(|c| {
            let col_name = &c.name;
            let mut offset = 0;
            for (idx, &(s, l)) in spans.iter().enumerate() {
                if idx > 0 {
                    if !col_name[offset..].starts_with('.') {
                        return false;
                    }
                    offset += 1;
                }
                let part = &src[s as usize..s as usize + l as usize];
                if !col_name[offset..].starts_with(part) {
                    return false;
                }
                offset += part.len();
            }
            offset == col_name.len()
        })
    }

    #[inline]
    pub fn find_struct_column_by_spans(&self, src: &str, spans: &[(u32, u32)]) -> Option<u32> {
        if spans.is_empty() {
            return None;
        }
        let mut name = String::new();
        for (idx, &(s, l)) in spans.iter().enumerate() {
            if idx > 0 {
                name.push('.');
            }
            name.push_str(&src[s as usize..s as usize + l as usize]);
        }
        self.struct_columns.get(&name).copied()
    }
}

#[derive(Clone, Copy, Default, Debug)]
pub struct TableAccessMask {
    pub read_mask: u64,
    pub write_mask: u64,
}

impl TableAccessMask {
    #[inline(always)]
    pub fn conflicts_with(self, other: TableAccessMask) -> bool {
        let hazard_a = self.write_mask & (other.read_mask | other.write_mask);
        let hazard_b = other.write_mask & self.read_mask;
        (hazard_a | hazard_b) != 0
    }
}

pub struct SysDef {
    pub name: String,
    pub table_param: String,
    pub table_id: u32,
    pub params: Vec<(String, SemType)>,
    pub body: FunctionBody,
    pub access_mask: TableAccessMask,
    pub memoized_mask: std::sync::RwLock<Option<TableAccessMask>>,
}

pub struct ViewDef {
    pub name: String,
    pub fields: Vec<(String, SemType)>,
}

#[derive(Clone, Debug)]
pub struct PipelineBatch {
    pub call_stmts: Vec<StmtId>,
    pub read_mask: u64,
    pub write_mask: u64,
}

pub struct PipelineDef {
    pub name: String,
    pub params: Vec<(String, SemType)>,
    pub body: FunctionBody,
    pub batches: Vec<PipelineBatch>,
}

pub struct ProtoSlotDef {
    pub name: String,
    pub read_cols: Vec<String>,
    pub write_cols: Vec<String>,
}

pub struct ProtoDef {
    pub name: String,
    pub slots: Vec<ProtoSlotDef>,
}

pub struct BindDef {
    pub name: String,
    pub proto_name: String,
    pub mappings: Vec<(String, String)>,
}

impl BindDef {
    pub fn resolve_exit_for_method(&self, method_name: Option<&str>) -> Option<&str> {
        if let Some(m) = method_name {
            if let Some((_, f)) = self.mappings.iter().find(|(slot, _)| slot == m) {
                return Some(f.as_str());
            }
        }
        if let Some((_, f)) = self.mappings.iter().find(|(slot, _)| slot == "exit" || slot == "pop" || slot == "restore" || slot == "unlock") {
            return Some(f.as_str());
        }
        if self.mappings.len() == 1 {
            return Some(self.mappings[0].1.as_str());
        }
        None
    }
}

#[derive(Clone, Debug)]
pub struct SetParamDef {
    pub name: String,
    pub span: (u32, u32),
    pub ty: SemType,
    pub offset: u32,
    pub default_expr: ExprId,
    pub hidden_in_body: bool,
}

#[derive(Clone, Debug)]
pub struct SetStructBinding {
    pub alias: String,
    pub span: (u32, u32),
    pub struct_id: u32,
    pub first_param_idx: usize,
    pub field_count: usize,
}

pub struct FnDef {
    pub name: String,
    pub name_span: (u32, u32),
    pub params: Vec<((u32, u32), SemType, PassMode)>,
    pub ret_type: SemType,
    pub ret_types: Vec<SemType>,
    pub from_source: Option<(u32, u32)>,
    pub set_params: Vec<SetParamDef>,
    pub set_struct_bindings: Vec<SetStructBinding>,
    pub set_block_size: u32,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum PassMode {
    Borrow,
    BorrowMut,
    Own,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum VarState {
    Uninit,
    Init,
    Moved,
    ConditionallyMoved,
}

#[inline(always)]
pub fn hash_name(s: &[u8]) -> u32 {
    use std::hash::Hasher;
    let mut hasher = rustc_hash::FxHasher::default();
    hasher.write(s);
    hasher.finish() as u32
}

#[derive(Clone, Copy, Debug)]
pub struct VarInfo {
    pub span: (u32, u32),
    pub name_hash: u32,
    pub ty: SemType,
    pub mode: PassMode,
    pub state: VarState,
    pub borrow_count: u32,
}

impl VarInfo {
    #[inline(always)]
    pub fn new(src: &str, span: (u32, u32), ty: SemType, mode: PassMode) -> Self {
        let name_bytes = &src.as_bytes()[span.0 as usize..(span.0 + span.1) as usize];
        let name_hash = hash_name(name_bytes);
        Self {
            span,
            name_hash,
            ty,
            mode,
            state: VarState::Init,
            borrow_count: 0,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocalSymbolKind {
    Parameter,
    SetParameter,
    Variable,
    LoopVariable,
    PatternBinding,
}

impl LocalSymbolKind {
    pub fn label(&self) -> &'static str {
        match self {
            LocalSymbolKind::Parameter => "parameter",
            LocalSymbolKind::SetParameter => "set parameter",
            LocalSymbolKind::Variable => "local variable",
            LocalSymbolKind::LoopVariable => "loop variable",
            LocalSymbolKind::PatternBinding => "pattern variable",
        }
    }
}

#[derive(Debug, Clone)]
pub struct LocalSymbol {
    pub name: String,
    pub def_span: (u32, u32),
    pub scope_range: (u32, u32),
    pub ty: SemType,
    pub mode: PassMode,
    pub kind: LocalSymbolKind,
}

pub struct Sema {
    pub types: Vec<SemType>,
    pub structs: Vec<StructDef>,
    pub struct_map: FxHashMap<String, u32>,
    pub enums: Vec<EnumDef>,
    pub enum_map: FxHashMap<String, u32>,
    pub flags: Vec<FlagDef>,
    pub flag_map: FxHashMap<String, u32>,
    pub tables: Vec<TableDef>,
    pub table_map: FxHashMap<String, u32>,
    pub sys_funcs: Vec<SysDef>,
    pub sys_map: FxHashMap<String, u32>,
    pub views: Vec<ViewDef>,
    pub view_map: FxHashMap<String, u32>,
    pub protos: Vec<ProtoDef>,
    pub proto_map: FxHashMap<String, u32>,
    pub binds: Vec<BindDef>,
    pub bind_map: FxHashMap<String, u32>,
    pub pipelines: Vec<PipelineDef>,
    pub pipeline_map: FxHashMap<String, u32>,
    pub functions: Vec<FnDef>,
    pub fn_map: FxHashMap<String, u32>,
    pub constants: Vec<ConstDef>,
    pub const_map: FxHashMap<String, u32>,
    pub field_map: FxHashMap<String, (usize, usize)>,
    pub table_column_map: FxHashMap<String, u8>,
    pub errors: Vec<String>,
    pub file_name: Option<String>,
    pub source_map: Option<crate::token::SourceMap>,
    pub has_debug_calls: bool,
}

impl Sema {
    pub fn collect_struct_column_leaves(
        &self,
        tid: u32,
        sid: u32,
        prefix: &str,
        base_offset: usize,
    ) -> Vec<(u8, usize, usize)> {
        let mut out = Vec::new();
        let tdef = &self.tables[tid as usize];
        let sdef = &self.structs[sid as usize];
        for f in &sdef.fields {
            let sub_name = format!("{}.{}", prefix, f.name);
            let sub_off = base_offset + f.offset;
            if let SemType::Struct(sub_sid) = f.ty {
                out.extend(self.collect_struct_column_leaves(tid, sub_sid, &sub_name, sub_off));
            } else if let Some(&bit_idx) = tdef.column_map.get(&sub_name) {
                out.push((bit_idx, sub_off, f.ty.size_bytes(self)));
            }
        }
        out
    }

    pub fn resolve_view_field_path(&self, vdef: &ViewDef, src: &str, spans: &[(u32, u32)]) -> Option<SemType> {
        if spans.is_empty() {
            return None;
        }
        let mut full = String::new();
        for (idx, &(s, l)) in spans.iter().enumerate() {
            if idx > 0 {
                full.push('.');
            }
            full.push_str(&src[s as usize..s as usize + l as usize]);
        }
        if let Some((_, ty)) = vdef.fields.iter().find(|(name, _)| name == &full) {
            return Some(*ty);
        }
        // Check if the first segment is a struct field in the view (e.g., `rect: Rect` accessed as `rect.x`)
        let first = &src[spans[0].0 as usize..spans[0].0 as usize + spans[0].1 as usize];
        if let Some((_, ty)) = vdef.fields.iter().find(|(name, _)| name == first) {
            let mut curr_ty = *ty;
            for &(s, l) in &spans[1..] {
                let part = &src[s as usize..s as usize + l as usize];
                if let SemType::Struct(sid) = curr_ty {
                    curr_ty = self.structs.get(sid as usize)?.get_field(part)?.ty;
                } else {
                    return None;
                }
            }
            return Some(curr_ty);
        }
        None
    }

    pub fn table_matches_view(&self, tdef: &TableDef, vdef: &ViewDef) -> bool {
        vdef.fields.iter().all(|(vfname, vfty)| {
            if let Some(col) = tdef.columns.iter().find(|c| &c.name == vfname) {
                return col.ty == *vfty;
            }
            if let Some(&sid) = tdef.struct_columns.get(vfname) {
                return SemType::Struct(sid) == *vfty;
            }
            false
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn flatten_struct_table_field(
        &mut self,
        arena: &AstArena,
        src: &str,
        tname: &str,
        table_span: (u32, u32),
        field_span: (u32, u32),
        prefix: &str,
        sid: u32,
        base_row_offset: usize,
        default_val: Option<ExprId>,
        columns: &mut Vec<TableColumn>,
        column_map: &mut FxHashMap<String, u8>,
        struct_columns: &mut FxHashMap<String, u32>,
        row_offsets: &mut Vec<usize>,
        bit_idx: &mut u8,
    ) {
        struct_columns.insert(prefix.to_string(), sid);
        let s_fields: Vec<(String, SemType, usize, Option<ExprId>)> = self.structs[sid as usize]
            .fields
            .iter()
            .map(|f| (f.name.to_string(), f.ty, f.offset, f.default_val))
            .collect();

        let mut field_defaults: Vec<Option<ExprId>> = s_fields.iter().map(|f| f.3).collect();
        if let Some(def_e) = default_val {
            if (def_e.0 as usize) < arena.exprs.len() {
                match arena.exprs[def_e.0 as usize] {
                    ExprKind::NamedCall(_, named_args) => {
                        let args = arena.named_arg_slice(named_args);
                        let mut pos_idx = 0usize;
                        for a in args {
                            if a.name.1 == 0 {
                                if pos_idx < field_defaults.len() {
                                    field_defaults[pos_idx] = Some(a.value);
                                }
                                pos_idx += 1;
                            } else {
                                let aname = &src[a.name.0 as usize..a.name.0 as usize + a.name.1 as usize];
                                if !aname.starts_with("..") {
                                    if let Some(idx) = s_fields.iter().position(|f| f.0 == aname) {
                                        field_defaults[idx] = Some(a.value);
                                    }
                                }
                            }
                        }
                    }
                    ExprKind::Call(_, args) => {
                        for (idx, &val_e) in arena.expr_slice(args).iter().enumerate() {
                            if idx < field_defaults.len() {
                                field_defaults[idx] = Some(val_e);
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        for (i, (sf_name, sf_ty, sf_offset, _)) in s_fields.into_iter().enumerate() {
            let sub_name = format!("{}.{}", prefix, sf_name);
            let sub_row_offset = base_row_offset + sf_offset;
            let sub_default = field_defaults[i];
            if let SemType::Struct(sub_sid) = sf_ty {
                self.flatten_struct_table_field(
                    arena,
                    src,
                    tname,
                    table_span,
                    field_span,
                    &sub_name,
                    sub_sid,
                    sub_row_offset,
                    sub_default,
                    columns,
                    column_map,
                    struct_columns,
                    row_offsets,
                    bit_idx,
                );
            } else {
                if *bit_idx >= 64 {
                    self.push_error_at(src, table_span, format!("Table {} exceeds maximum of 64 columns", tname));
                    break;
                }
                if column_map.contains_key(&sub_name) {
                    self.push_error_at(src, field_span, format!("Duplicate column '{}' in table '{}'", sub_name, tname));
                }
                if !self.table_column_map.contains_key(&sub_name) {
                    self.table_column_map.insert(sub_name.clone(), *bit_idx);
                }
                columns.push(TableColumn {
                    name: sub_name.clone(),
                    ty: sf_ty,
                    bit_idx: *bit_idx,
                    default_val: sub_default,
                });
                column_map.insert(sub_name, *bit_idx);
                row_offsets.push(sub_row_offset);
                *bit_idx += 1;
            }
        }
    }

    pub fn new() -> Self {
        let mut sema = Self {
            types: Vec::with_capacity(64),
            structs: Vec::with_capacity(32),
            struct_map: FxHashMap::default(),
            enums: Vec::with_capacity(32),
            enum_map: FxHashMap::default(),
            flags: Vec::with_capacity(32),
            flag_map: FxHashMap::default(),
            tables: Vec::with_capacity(32),
            table_map: FxHashMap::default(),
            sys_funcs: Vec::with_capacity(32),
            sys_map: FxHashMap::default(),
            views: Vec::with_capacity(32),
            view_map: FxHashMap::default(),
            protos: Vec::with_capacity(32),
            proto_map: FxHashMap::default(),
            binds: Vec::with_capacity(32),
            bind_map: FxHashMap::default(),
            pipelines: Vec::with_capacity(16),
            pipeline_map: FxHashMap::default(),
            functions: Vec::with_capacity(64),
            fn_map: FxHashMap::default(),
            constants: Vec::with_capacity(32),
            const_map: FxHashMap::default(),
            field_map: FxHashMap::default(),
            table_column_map: FxHashMap::default(),
            errors: Vec::new(),
            file_name: None,
            source_map: None,
            has_debug_calls: false,
        };

        sema.types.push(SemType::Void);
        sema.types.push(SemType::Bool);
        sema.types.push(SemType::I8);
        sema.types.push(SemType::I16);
        sema.types.push(SemType::I32);
        sema.types.push(SemType::I64);
        sema.types.push(SemType::U8);
        sema.types.push(SemType::U16);
        sema.types.push(SemType::U32);
        sema.types.push(SemType::U64);
        sema.types.push(SemType::F32);
        sema.types.push(SemType::F64);
        sema.types.push(SemType::Str);

        let opt_variants = vec![
            EnumVariantDef { name: "None".to_string(), discriminant: 0, payload_types: Vec::new() },
            EnumVariantDef { name: "Some".to_string(), discriminant: 1, payload_types: vec![SemType::I64] },
        ];
        let mut opt_map = FxHashMap::default();
        opt_map.insert("None".to_string(), 0);
        opt_map.insert("Some".to_string(), 1);
        let opt_id = sema.enums.len() as u32;
        sema.enums.push(EnumDef { name: "Option".to_string(), variants: opt_variants, variant_map: opt_map });
        sema.enum_map.insert("Option".to_string(), opt_id);

        let res_variants = vec![
            EnumVariantDef { name: "Ok".to_string(), discriminant: 0, payload_types: vec![SemType::I64] },
            EnumVariantDef { name: "Err".to_string(), discriminant: 1, payload_types: vec![SemType::I64] },
        ];
        let mut res_map = FxHashMap::default();
        res_map.insert("Ok".to_string(), 0);
        res_map.insert("Err".to_string(), 1);
        let res_id = sema.enums.len() as u32;
        sema.enums.push(EnumDef { name: "Result".to_string(), variants: res_variants, variant_map: res_map });
        sema.enum_map.insert("Result".to_string(), res_id);

        // Built-in prelude protocols
        let scope_slots = vec![
            ProtoSlotDef {
                name: "exit".to_string(),
                read_cols: Vec::new(),
                write_cols: Vec::new(),
            },
        ];
        let scope_id = sema.protos.len() as u32;
        sema.protos.push(ProtoDef {
            name: "Scope".to_string(),
            slots: scope_slots,
        });
        sema.proto_map.insert("Scope".to_string(), scope_id);
        sema.proto_map.insert("scope".to_string(), scope_id);

        let drop_slots = vec![
            ProtoSlotDef {
                name: "drop".to_string(),
                read_cols: Vec::new(),
                write_cols: Vec::new(),
            },
        ];
        let drop_id = sema.protos.len() as u32;
        sema.protos.push(ProtoDef {
            name: "Drop".to_string(),
            slots: drop_slots,
        });
        sema.proto_map.insert("Drop".to_string(), drop_id);
        sema.proto_map.insert("drop".to_string(), drop_id);

        sema
    }

    pub fn with_file_name(mut self, file_name: impl Into<String>) -> Self {
        self.file_name = Some(file_name.into());
        self
    }

    pub fn with_source_map(mut self, source_map: crate::token::SourceMap) -> Self {
        self.source_map = Some(source_map);
        self
    }

    pub fn push_error_at(&mut self, src: &str, span: (u32, u32), msg: impl Into<String>) {
        let msg = msg.into();
        if span.1 == 0 {
            if !self.errors.contains(&msg) {
                self.errors.push(msg);
            }
            return;
        }
        let diag = crate::diagnostic::Diagnostic::error(&msg, span);
        let default_sm = crate::token::SourceMap::new();
        let sm = self.source_map.as_ref().unwrap_or(&default_sm);
        let formatted = diag.format(src, sm, self.file_name.as_deref());
        if !self.errors.contains(&formatted) {
            self.errors.push(formatted);
        }
    }

    pub fn resolve_type_name(&self, name: &str) -> Option<SemType> {
        match name {
            "void" => Some(SemType::Void),
            "bool" => Some(SemType::Bool),
            "i8" => Some(SemType::I8),
            "i16" => Some(SemType::I16),
            "i32" => Some(SemType::I32),
            "i64" => Some(SemType::I64),
            "u8" => Some(SemType::U8),
            "u16" => Some(SemType::U16),
            "u32" => Some(SemType::U32),
            "u64" => Some(SemType::U64),
            "f32" => Some(SemType::F32),
            "f64" => Some(SemType::F64),
            "str" => Some(SemType::Str),
            _ => {
                if let Some(&id) = self.struct_map.get(name) {
                    Some(SemType::Struct(id))
                } else if let Some(&id) = self.enum_map.get(name) {
                    Some(SemType::Enum(id))
                } else if let Some(&id) = self.table_map.get(name) {
                    Some(SemType::Table(id))
                } else if let Some(&id) = self.view_map.get(name) {
                    Some(SemType::View(id))
                } else if let Some(&id) = self.flag_map.get(name) {
                    Some(SemType::Flags(id))
                } else {
                    None
                }
            }
        }
    }

    pub fn find_scope_binding(&self, type_name: &str) -> Option<&BindDef> {
        self.binds.iter().find(|b| {
            if !b.proto_name.eq_ignore_ascii_case("scope") {
                return false;
            }
            if b.name == type_name {
                return true;
            }
            if let Some(stripped) = b.name.strip_prefix("&mut ") {
                if stripped == type_name {
                    return true;
                }
            }
            false
        })
    }

    pub fn find_drop_binding(&self, type_name: &str) -> Option<&BindDef> {
        self.binds.iter().find(|b| {
            if !b.proto_name.eq_ignore_ascii_case("drop") {
                return false;
            }
            if b.name == type_name {
                return true;
            }
            if let Some(stripped) = b.name.strip_prefix("&mut ") {
                if stripped == type_name {
                    return true;
                }
            }
            false
        })
    }

    #[inline]
    pub fn is_unit_enum(&self, ty: SemType) -> bool {
        matches!(ty, SemType::Enum(eid) if self.enums.get(eid as usize).map_or(false, |e| e.is_unit()))
    }

    #[inline]
    pub fn is_tagged_enum(&self, ty: SemType) -> bool {
        matches!(ty, SemType::Enum(eid) if self.enums.get(eid as usize).map_or(true, |e| !e.is_unit()))
    }

    #[inline]
    pub fn is_two_word_type(&self, ty: SemType) -> bool {
        self.is_tagged_enum(ty) || matches!(ty, SemType::Slice(_))
    }

    pub fn type_name_of(&self, ty: SemType) -> Option<&str> {
        match ty {
            SemType::Struct(sid) => self.structs.get(sid as usize).map(|s| s.name.as_str()),
            SemType::Enum(eid) => self.enums.get(eid as usize).map(|e| e.name.as_str()),
            SemType::Flags(fid) => self.flags.get(fid as usize).map(|f| f.name.as_str()),
            SemType::Table(tid) => self.tables.get(tid as usize).map(|t| t.name.as_str()),
            SemType::View(vid) => self.views.get(vid as usize).map(|v| v.name.as_str()),
            SemType::I8 => Some("i8"),
            SemType::I16 => Some("i16"),
            SemType::I32 => Some("i32"),
            SemType::I64 => Some("i64"),
            SemType::U8 => Some("u8"),
            SemType::U16 => Some("u16"),
            SemType::U32 => Some("u32"),
            SemType::U64 => Some("u64"),
            SemType::F32 => Some("f32"),
            SemType::F64 => Some("f64"),
            SemType::Bool => Some("bool"),
            SemType::Str => Some("str"),
            _ => None,
        }
    }

    pub fn qualified_fn_name<'a>(
        src: &'a str,
        owner_type: Option<(u32, u32)>,
        name: (u32, u32),
    ) -> std::borrow::Cow<'a, str> {
        let fname = &src[name.0 as usize..name.0 as usize + name.1 as usize];
        if let Some(ot) = owner_type {
            let tname = &src[ot.0 as usize..ot.0 as usize + ot.1 as usize];
            std::borrow::Cow::Owned(format!("{}.{}", tname, fname))
        } else {
            std::borrow::Cow::Borrowed(fname)
        }
    }

    pub fn validate_fn_owner(
        &self,
        src: &str,
        owner_type: (u32, u32),
        name: (u32, u32),
    ) -> Option<String> {
        let tname = &src[owner_type.0 as usize..owner_type.0 as usize + owner_type.1 as usize];
        let fname = &src[name.0 as usize..name.0 as usize + name.1 as usize];
        if self.resolve_type_name(tname).is_none() {
            return Some(format!(
                "Function '{}.{}' references unknown type '{}'",
                tname, fname, tname
            ));
        }
        if let Some(&eid) = self.enum_map.get(tname) {
            if self.enums[eid as usize].variant_map.contains_key(fname) {
                return Some(format!(
                    "Function '{}.{}' collides with enum variant '{}.{}'",
                    tname, fname, tname, fname
                ));
            }
        }
        if let Some(&fid) = self.flag_map.get(tname) {
            if self.flags[fid as usize].variant_map.contains_key(fname) {
                return Some(format!(
                    "Function '{}.{}' collides with flag variant '{}.{}'",
                    tname, fname, tname, fname
                ));
            }
        }
        if self.table_map.contains_key(tname) && fname == "Row" {
            return Some(format!(
                "Function '{}.Row' collides with table row type '{}.Row'",
                tname, tname
            ));
        }
        None
    }

    pub fn type_display_name(&self, ty: SemType) -> String {
        match ty {
            SemType::Void => "void".to_string(),
            SemType::Bool => "bool".to_string(),
            SemType::I8 => "i8".to_string(),
            SemType::I16 => "i16".to_string(),
            SemType::I32 => "i32".to_string(),
            SemType::I64 => "i64".to_string(),
            SemType::U8 => "u8".to_string(),
            SemType::U16 => "u16".to_string(),
            SemType::U32 => "u32".to_string(),
            SemType::U64 => "u64".to_string(),
            SemType::F32 => "f32".to_string(),
            SemType::F64 => "f64".to_string(),
            SemType::Str => "str".to_string(),
            SemType::Slice(elem_id) => {
                if let Some(&elem_ty) = self.types.get(elem_id as usize) {
                    format!("[{}]", self.type_display_name(elem_ty))
                } else {
                    "[]".to_string()
                }
            }
            SemType::Handle(inner_id) => {
                if let Some(&inner_ty) = self.types.get(inner_id as usize) {
                    format!("Handle[{}]", self.type_display_name(inner_ty))
                } else {
                    "Handle".to_string()
                }
            }
            SemType::Struct(sid) => {
                self.structs.get(sid as usize).map(|s| s.name.clone()).unwrap_or_else(|| "struct".to_string())
            }
            SemType::Enum(eid) => {
                self.enums.get(eid as usize).map(|e| e.name.clone()).unwrap_or_else(|| "enum".to_string())
            }
            SemType::Table(tid) => {
                self.tables.get(tid as usize).map(|t| t.name.clone()).unwrap_or_else(|| "table".to_string())
            }
            SemType::View(vid) => {
                self.views.get(vid as usize).map(|v| v.name.clone()).unwrap_or_else(|| "view".to_string())
            }
            SemType::Flags(fid) => {
                self.flags.get(fid as usize).map(|f| f.name.clone()).unwrap_or_else(|| "flags".to_string())
            }
            SemType::FieldRef(sid) => {
                if let Some(sdef) = self.structs.get(sid as usize) {
                    format!("FieldRef[{}]", sdef.name)
                } else {
                    "FieldRef".to_string()
                }
            }
            SemType::Multi(fid) => {
                if let Some(fdef) = self.functions.get(fid as usize) {
                    let parts: Vec<_> = fdef.ret_types.iter().map(|&t| self.type_display_name(t)).collect();
                    format!("({})", parts.join(", "))
                } else {
                    "(...)".to_string()
                }
            }
            SemType::Error => "<error>".to_string(),
        }
    }

    pub fn resolve_ast_type(&self, arena: &AstArena, src: &str, ty_id: TypeId) -> SemType {
        match arena.types[ty_id.0 as usize] {
            TypeKind::Named(span) => {
                let name = &src[span.0 as usize..span.0 as usize + span.1 as usize];
                self.resolve_type_name(name).unwrap_or(SemType::Error)
            }
            TypeKind::Generic(span, args) => {
                let name = &src[span.0 as usize..span.0 as usize + span.1 as usize];
                let arg_slice = arena.type_slice(args);
                if name == "Handle" && !arg_slice.is_empty() {
                    let inner = self.resolve_ast_type(arena, src, arg_slice[0]);
                    let inner_id = self.type_id_of(inner);
                    SemType::Handle(inner_id)
                } else if (name == "Slice" || name == "Vec") && !arg_slice.is_empty() {
                    let inner = self.resolve_ast_type(arena, src, arg_slice[0]);
                    let inner_id = self.type_id_of(inner);
                    SemType::Slice(inner_id)
                } else if name == "Result" && !arg_slice.is_empty() {
                    let t = self.resolve_ast_type(arena, src, arg_slice[0]);
                    let e = if arg_slice.len() >= 2 {
                        self.resolve_ast_type(arena, src, arg_slice[1])
                    } else {
                        SemType::I64
                    };
                    let key = format!("Result[{}, {}]", self.type_display_name(t), self.type_display_name(e));
                    if let Some(&eid) = self.enum_map.get(&key) {
                        SemType::Enum(eid)
                    } else {
                        self.resolve_type_name("Result").unwrap_or(SemType::Error)
                    }
                } else {
                    self.resolve_type_name(name).unwrap_or(SemType::Error)
                }
            }
            TypeKind::Slice(inner_id) => {
                let inner = self.resolve_ast_type(arena, src, inner_id);
                let id = self.type_id_of(inner);
                SemType::Slice(id)
            }
        }
    }

    pub fn type_id_of(&self, ty: SemType) -> u32 {
        for (i, &t) in self.types.iter().enumerate() {
            if t == ty {
                return i as u32;
            }
        }
        self.types.len() as u32
    }

    pub fn register_decls(&mut self, arena: &AstArena, src: &str, decls: List<DeclId>) {
        self.register_signatures(arena, src, decls);
        self.validate_all_functions(arena, src, decls);
        for i in 0..self.binds.len() {
            if let Err(e) = self.check_bind_with_context(i, Some(arena), Some(src), None) {
                let bname = &self.binds[i].name;
                self.push_error_at(src, (0, 0), format!("Binding '{}': {}", bname, e));
            }
        }
    }

    pub fn register_generic_types(&mut self, arena: &AstArena, src: &str) {
        // Pre-register common primitive slices so they have stable reflection IDs
        for prim_tid in 1..=12 {
            let slice_ty = SemType::Slice(prim_tid);
            if !self.types.contains(&slice_ty) {
                self.types.push(slice_ty);
            }
        }

        for ty in &arena.types {
            match ty {
                TypeKind::Slice(inner_id) => {
                    let inner = self.resolve_ast_type(arena, src, *inner_id);
                    let inner_tid = self.type_id_of(inner);
                    let slice_ty = SemType::Slice(inner_tid);
                    if !self.types.contains(&slice_ty) {
                        self.types.push(slice_ty);
                    }
                }
                TypeKind::Generic(span, args) => {
                    let name = &src[span.0 as usize..span.0 as usize + span.1 as usize];
                    if (name == "Slice" || name == "Vec") && !args.is_empty() {
                        let arg_slice = arena.type_slice(*args);
                        let inner = self.resolve_ast_type(arena, src, arg_slice[0]);
                        let inner_tid = self.type_id_of(inner);
                        let slice_ty = SemType::Slice(inner_tid);
                        if !self.types.contains(&slice_ty) {
                            self.types.push(slice_ty);
                        }
                    } else if name == "Result" {
                        let arg_slice = arena.type_slice(*args);
                        if !arg_slice.is_empty() {
                            let t = self.resolve_ast_type(arena, src, arg_slice[0]);
                            let e = if arg_slice.len() >= 2 {
                                self.resolve_ast_type(arena, src, arg_slice[1])
                            } else {
                                SemType::I64
                            };
                            let type_key = format!("Result[{}, {}]", self.type_display_name(t), self.type_display_name(e));
                            if t != SemType::Error && e != SemType::Error && !self.enum_map.contains_key(&type_key) {
                                let eid = self.enums.len() as u32;
                                let mut vmap = FxHashMap::default();
                                vmap.insert("Ok".to_string(), 0);
                                vmap.insert("Err".to_string(), 1);
                                self.enums.push(EnumDef {
                                    name: type_key.clone(),
                                    variants: vec![
                                        EnumVariantDef {
                                            name: "Ok".to_string(),
                                            discriminant: 0,
                                            payload_types: vec![t],
                                        },
                                        EnumVariantDef {
                                            name: "Err".to_string(),
                                            discriminant: 1,
                                            payload_types: vec![e],
                                        },
                                    ],
                                    variant_map: vmap,
                                });
                                self.enum_map.insert(type_key, eid);
                                self.types.push(SemType::Enum(eid));
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    pub fn eval_const_expr(
        &self,
        arena: &AstArena,
        src: &str,
        expr_id: ExprId,
    ) -> Result<ConstValue, String> {
        if (expr_id.0 as usize) >= arena.exprs.len() {
            return Err("Invalid expression ID in constant".to_string());
        }
        match arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(val) => Ok(ConstValue::Int(val)),
            ExprKind::FloatLit(f) => Ok(ConstValue::Float(f)),
            ExprKind::BoolLit(b) => Ok(ConstValue::Bool(b)),
            ExprKind::StringLit(s, l) => {
                let raw = &src[s as usize..s as usize + l as usize];
                let clean = raw.trim_matches('"');
                Ok(ConstValue::Str(clean.to_string()))
            }
            ExprKind::Ident(s, l) => {
                let name = &src[s as usize..s as usize + l as usize];
                if let Some(&cid) = self.const_map.get(name) {
                    Ok(self.constants[cid as usize].val.clone())
                } else {
                    Err(format!("Unknown or unresolvable identifier '{}' in constant expression", name))
                }
            }
            ExprKind::Unary(op, sub) => {
                let sub_val = self.eval_const_expr(arena, src, sub)?;
                match (op, sub_val) {
                    (crate::ast::UnaryOp::Neg, ConstValue::Int(i)) => Ok(ConstValue::Int(-i)),
                    (crate::ast::UnaryOp::Neg, ConstValue::Float(f)) => Ok(ConstValue::Float(-f)),
                    (crate::ast::UnaryOp::Not, ConstValue::Bool(b)) => Ok(ConstValue::Bool(!b)),
                    (crate::ast::UnaryOp::BitNot, ConstValue::Int(i)) => Ok(ConstValue::Int(!i)),
                    _ => Err("Invalid unary operator on constant value".to_string()),
                }
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let l_val = self.eval_const_expr(arena, src, lhs)?;
                let r_val = self.eval_const_expr(arena, src, rhs)?;
                use crate::ast::BinaryOp;
                match (l_val, r_val) {
                    (ConstValue::Int(a), ConstValue::Int(b)) => match op {
                        BinaryOp::Add => Ok(ConstValue::Int(a + b)),
                        BinaryOp::Sub => Ok(ConstValue::Int(a - b)),
                        BinaryOp::Mul => Ok(ConstValue::Int(a * b)),
                        BinaryOp::Div => {
                            if b == 0 {
                                Err("Division by zero in constant expression".to_string())
                            } else {
                                Ok(ConstValue::Int(a / b))
                            }
                        }
                        BinaryOp::Mod => {
                            if b == 0 {
                                Err("Division by zero in constant expression".to_string())
                            } else {
                                Ok(ConstValue::Int(a % b))
                            }
                        }
                        BinaryOp::BitAnd => Ok(ConstValue::Int(a & b)),
                        BinaryOp::BitOr => Ok(ConstValue::Int(a | b)),
                        BinaryOp::BitXor => Ok(ConstValue::Int(a ^ b)),
                        BinaryOp::Shl => Ok(ConstValue::Int(a << (b as u32))),
                        BinaryOp::Shr => Ok(ConstValue::Int(a >> (b as u32))),
                        BinaryOp::Eq => Ok(ConstValue::Bool(a == b)),
                        BinaryOp::NotEq => Ok(ConstValue::Bool(a != b)),
                        BinaryOp::Lt => Ok(ConstValue::Bool(a < b)),
                        BinaryOp::LtEq => Ok(ConstValue::Bool(a <= b)),
                        BinaryOp::Gt => Ok(ConstValue::Bool(a > b)),
                        BinaryOp::GtEq => Ok(ConstValue::Bool(a >= b)),
                        _ => Err(format!("Unsupported binary operator {:?} on constant integers", op)),
                    },
                    (ConstValue::Float(a), ConstValue::Float(b)) => match op {
                        BinaryOp::Add => Ok(ConstValue::Float(a + b)),
                        BinaryOp::Sub => Ok(ConstValue::Float(a - b)),
                        BinaryOp::Mul => Ok(ConstValue::Float(a * b)),
                        BinaryOp::Div => Ok(ConstValue::Float(a / b)),
                        BinaryOp::Eq => Ok(ConstValue::Bool(a == b)),
                        BinaryOp::NotEq => Ok(ConstValue::Bool(a != b)),
                        BinaryOp::Lt => Ok(ConstValue::Bool(a < b)),
                        BinaryOp::LtEq => Ok(ConstValue::Bool(a <= b)),
                        BinaryOp::Gt => Ok(ConstValue::Bool(a > b)),
                        BinaryOp::GtEq => Ok(ConstValue::Bool(a >= b)),
                        _ => Err(format!("Unsupported binary operator {:?} on constant floats", op)),
                    },
                    (ConstValue::Int(a), ConstValue::Float(b)) => {
                        let a = a as f64;
                        match op {
                            BinaryOp::Add => Ok(ConstValue::Float(a + b)),
                            BinaryOp::Sub => Ok(ConstValue::Float(a - b)),
                            BinaryOp::Mul => Ok(ConstValue::Float(a * b)),
                            BinaryOp::Div => Ok(ConstValue::Float(a / b)),
                            BinaryOp::Eq => Ok(ConstValue::Bool(a == b)),
                            BinaryOp::NotEq => Ok(ConstValue::Bool(a != b)),
                            BinaryOp::Lt => Ok(ConstValue::Bool(a < b)),
                            BinaryOp::LtEq => Ok(ConstValue::Bool(a <= b)),
                            BinaryOp::Gt => Ok(ConstValue::Bool(a > b)),
                            BinaryOp::GtEq => Ok(ConstValue::Bool(a >= b)),
                            _ => Err(format!("Unsupported binary operator {:?} on mixed constant numbers", op)),
                        }
                    }
                    (ConstValue::Float(a), ConstValue::Int(b)) => {
                        let b = b as f64;
                        match op {
                            BinaryOp::Add => Ok(ConstValue::Float(a + b)),
                            BinaryOp::Sub => Ok(ConstValue::Float(a - b)),
                            BinaryOp::Mul => Ok(ConstValue::Float(a * b)),
                            BinaryOp::Div => Ok(ConstValue::Float(a / b)),
                            BinaryOp::Eq => Ok(ConstValue::Bool(a == b)),
                            BinaryOp::NotEq => Ok(ConstValue::Bool(a != b)),
                            BinaryOp::Lt => Ok(ConstValue::Bool(a < b)),
                            BinaryOp::LtEq => Ok(ConstValue::Bool(a <= b)),
                            BinaryOp::Gt => Ok(ConstValue::Bool(a > b)),
                            BinaryOp::GtEq => Ok(ConstValue::Bool(a >= b)),
                            _ => Err(format!("Unsupported binary operator {:?} on mixed constant numbers", op)),
                        }
                    }
                    (ConstValue::Bool(a), ConstValue::Bool(b)) => match op {
                        BinaryOp::LogicalAnd => Ok(ConstValue::Bool(a && b)),
                        BinaryOp::LogicalOr => Ok(ConstValue::Bool(a || b)),
                        BinaryOp::Eq => Ok(ConstValue::Bool(a == b)),
                        BinaryOp::NotEq => Ok(ConstValue::Bool(a != b)),
                        _ => Err(format!("Unsupported binary operator {:?} on constant booleans", op)),
                    },
                    (ConstValue::Str(a), ConstValue::Str(b)) => match op {
                        BinaryOp::Add => Ok(ConstValue::Str(format!("{}{}", a, b))),
                        BinaryOp::Eq => Ok(ConstValue::Bool(a == b)),
                        BinaryOp::NotEq => Ok(ConstValue::Bool(a != b)),
                        _ => Err(format!("Unsupported binary operator {:?} on constant strings", op)),
                    },
                    _ => Err("Incompatible operand types in constant expression".to_string()),
                }
            }
            ExprKind::Cast(sub, target_type_id) => {
                let sub_val = self.eval_const_expr(arena, src, sub)?;
                let target_ty = self.resolve_ast_type(arena, src, target_type_id);
                match (sub_val, target_ty) {
                    (ConstValue::Int(i), SemType::F32 | SemType::F64) => Ok(ConstValue::Float(i as f64)),
                    (ConstValue::Float(f), t) if t.is_integer() => Ok(ConstValue::Int(f as i128)),
                    (ConstValue::Float(f), SemType::F32 | SemType::F64) => Ok(ConstValue::Float(f)),
                    (ConstValue::Int(i), t) if t.is_integer() => Ok(ConstValue::Int(i)),
                    (ConstValue::Int(i), SemType::Bool) => Ok(ConstValue::Bool(i != 0)),
                    (ConstValue::Bool(b), t) if t.is_integer() => Ok(ConstValue::Int(if b { 1 } else { 0 })),
                    _ => Err(format!("Unsupported cast to {:?} in constant expression", target_ty)),
                }
            }
            _ => Err("Constant expression must be evaluatable at compile time".to_string()),
        }
    }

    pub fn expand_set_params(
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        fname: &str,
        set_slice: &[SetParam],
        fset_params: &mut Vec<SetParamDef>,
        fset_struct_bindings: &mut Vec<SetStructBinding>,
        set_offset: &mut usize,
        out_errors: &mut Vec<String>,
        validator: &mut FunctionValidator,
    ) {
        let push_err = |out_errors: &mut Vec<String>, msg: String, span: (u32, u32)| {
            let diag = crate::diagnostic::Diagnostic::error(msg, span);
            let default_sm = crate::token::SourceMap::new();
            let sm = sema.source_map.as_ref().unwrap_or(&default_sm);
            out_errors.push(diag.format(src, sm, sema.file_name.as_deref()));
        };

        for sp in set_slice {
            match sp {
                SetParam::Field { name, ty, default_val } => {
                    let sp_name = &src[name.0 as usize..name.0 as usize + name.1 as usize];
                    let sp_ty = sema.resolve_ast_type(arena, src, *ty);
                    if fset_params.iter().any(|p: &SetParamDef| p.name.as_str() == sp_name) {
                        push_err(out_errors, format!("Duplicate set parameter '{}' in function '{}'", sp_name, fname), *name);
                        continue;
                    }
                    if (default_val.0 as usize) < arena.exprs.len() {
                        let dty = validator.infer_expr_type_with_expected(sema, arena, src, *default_val, Some(sp_ty));
                        if dty != SemType::Error && !validator.types_compatible(sema, dty, sp_ty) {
                            push_err(out_errors, format!("Default value for setter '{}' has type {:?}, expected {:?}", sp_name, dty, sp_ty), validator.expr_span(arena, *default_val));
                        }
                        if !validator.errors.is_empty() {
                            out_errors.extend(validator.errors.drain(..));
                        }
                    }
                    fset_params.push(SetParamDef {
                        name: sp_name.to_string(),
                        span: *name,
                        ty: sp_ty,
                        offset: *set_offset as u32,
                        default_expr: *default_val,
                        hidden_in_body: false,
                    });
                    *set_offset += 8;
                }
                SetParam::StructSpread { name, overrides, alias } => {
                    let sname = &src[name.0 as usize..name.0 as usize + name.1 as usize];
                    if let Some(&struct_id) = sema.struct_map.get(sname) {
                        let st = &sema.structs[struct_id as usize];
                        let override_slice = arena.named_arg_slice(*overrides);

                        // 1. Verify all overrides exist as fields in the struct
                        for ov in override_slice {
                            let ov_name = &src[ov.name.0 as usize..ov.name.0 as usize + ov.name.1 as usize];
                            if !st.fields.iter().any(|f| f.name.as_ref() == ov_name) {
                                push_err(out_errors, format!("Struct '{}' has no field '{}' to override in set block", sname, ov_name), ov.name);
                            }
                        }

                        let first_param_idx = fset_params.len();
                        let hidden_in_body = alias.is_some();

                        // 2. Expand each struct field into fset_params
                        for sf in &st.fields {
                            let sf_name = sf.name.as_ref();
                            if fset_params.iter().any(|p: &SetParamDef| p.name.as_str() == sf_name) {
                                push_err(out_errors, format!("Duplicate set parameter '{}' in function '{}'", sf_name, fname), *name);
                                continue;
                            }

                            let ov_opt = override_slice.iter().find(|ov| {
                                &src[ov.name.0 as usize..ov.name.0 as usize + ov.name.1 as usize] == sf_name
                            });

                            let def_expr = match ov_opt {
                                Some(ov) => ov.value,
                                None => match sf.default_val {
                                    Some(d) => d,
                                    None => {
                                        push_err(out_errors, format!("Field '{}' of struct '{}' has no default value and was not overridden in set block", sf_name, sname), *name);
                                        continue;
                                    }
                                }
                            };

                            if (def_expr.0 as usize) < arena.exprs.len() {
                                let dty = validator.infer_expr_type_with_expected(sema, arena, src, def_expr, Some(sf.ty));
                                if dty != SemType::Error && !validator.types_compatible(sema, dty, sf.ty) {
                                    let err_span = if let Some(ov) = ov_opt {
                                        validator.expr_span(arena, ov.value)
                                    } else {
                                        validator.expr_span(arena, def_expr)
                                    };
                                    push_err(out_errors, format!("Default value for setter '{}' has type {:?}, expected {:?}", sf_name, dty, sf.ty), err_span);
                                }
                                if !validator.errors.is_empty() {
                                    out_errors.extend(validator.errors.drain(..));
                                }
                            }

                            let field_span = ov_opt.map(|ov| ov.name).unwrap_or(sf.span);
                            fset_params.push(SetParamDef {
                                name: sf.name.to_string(),
                                span: field_span,
                                ty: sf.ty,
                                offset: *set_offset as u32,
                                default_expr: def_expr,
                                hidden_in_body,
                            });
                            *set_offset += 8;
                        }

                        if let Some(alias_span) = alias {
                            let alias_name = &src[alias_span.0 as usize..alias_span.0 as usize + alias_span.1 as usize];
                            if fset_struct_bindings.iter().any(|b| b.alias.as_str() == alias_name)
                                || fset_params.iter().any(|p| !p.hidden_in_body && p.name.as_str() == alias_name)
                            {
                                push_err(out_errors, format!("Duplicate set binding '{}' in function '{}'", alias_name, fname), *alias_span);
                            } else {
                                fset_struct_bindings.push(SetStructBinding {
                                    alias: alias_name.to_string(),
                                    span: *alias_span,
                                    struct_id,
                                    first_param_idx,
                                    field_count: fset_params.len().saturating_sub(first_param_idx),
                                });
                            }
                        }
                    } else {
                        push_err(out_errors, format!("Undefined struct '{}' in set declaration", sname), *name);
                    }
                }
            }
        }
    }

    pub fn register_signatures(&mut self, arena: &AstArena, src: &str, decls: List<DeclId>) {
        let decl_slice = arena.decl_slice(decls);
        let n = decl_slice.len();
        self.structs.reserve(n / 4);
        self.struct_map.reserve(n / 4);
        self.enums.reserve(n / 4);
        self.enum_map.reserve(n / 4);
        self.functions.reserve(n / 2);
        self.fn_map.reserve(n / 2);
        self.field_map.reserve(n);

        let mut func_decls = Vec::with_capacity(n / 2);
        let mut const_decls = Vec::new();
        let mut field_interner: FxHashMap<&str, std::sync::Arc<str>> = FxHashMap::default();

        for &decl_id in decl_slice {
            match arena.decls[decl_id.0 as usize] {
                DeclKind::Const { name, ty, value } => {
                    const_decls.push((name, ty, value));
                }
                DeclKind::Function { .. } => {
                    func_decls.push(decl_id);
                }
                DeclKind::Struct { name, fields, is_simd } => {
                    let sname_str = &src[name.0 as usize..name.0 as usize + name.1 as usize];
                    if let Some(&_prev) = self.struct_map.get(sname_str) {
                        self.push_error_at(src, name, format!("Struct '{}' is already defined", sname_str));
                        continue;
                    }
                    let field_slice = arena.param_slice(fields);
                    let mut sfields = Vec::with_capacity(field_slice.len());
                    let mut offset = 0;
                    for p in field_slice {
                        let fname_str = &src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
                        if sfields.iter().any(|sf: &StructField| sf.name.as_ref() == fname_str) {
                            self.push_error_at(src, p.name, format!("Duplicate field '{}' in struct '{}'", fname_str, sname_str));
                        }
                        if p.is_ref || p.is_mut {
                            self.push_error_at(src, p.name, format!("Struct {} field {} cannot be a borrow", sname_str, fname_str));
                        }
                        let fty = self.resolve_ast_type(arena, src, p.ty);
                        if fty == SemType::Error {
                            self.push_error_at(src, p.name, format!("Struct '{}' field '{}' has unknown type", sname_str, fname_str));
                        }
                        let size = fty.size_bytes(self);
                        if let Some(def_e) = p.default_val {
                            let mut val = FunctionValidator::new();
                            val.file_name = self.file_name.clone();
                            val.source_map = self.source_map.clone();
                            let dty = val.infer_expr_type_with_expected(self, arena, src, def_e, Some(fty));
                            if dty != SemType::Error && !val.types_compatible(self, dty, fty) {
                                self.push_error_at(src, val.expr_span(arena, def_e), format!("Default value for field '{}' has type {:?}, expected {:?}", fname_str, dty, fty));
                            }
                            self.errors.extend(val.errors);
                        }
                        let align = match fty {
                            SemType::I8 | SemType::U8 | SemType::Bool => 1,
                            SemType::I16 | SemType::U16 => 2,
                            SemType::I32 | SemType::U32 | SemType::F32 => 4,
                            _ => 8,
                        };
                        offset = (offset + align - 1) & !(align - 1);
                        let mut is_new = false;
                        let fname_arc = field_interner
                            .entry(fname_str)
                            .or_insert_with(|| {
                                is_new = true;
                                std::sync::Arc::from(fname_str)
                            })
                            .clone();
                        if is_new {
                            self.field_map.insert(fname_str.to_string(), (offset, size));
                        }
                        sfields.push(StructField {
                            name: fname_arc,
                            span: p.name,
                            ty: fty,
                            offset,
                            default_val: p.default_val,
                        });
                        offset += size;
                    }
                    let mut simd_lane_type = None;
                    let mut simd_lane_count = 0;
                    if is_simd {
                        if sfields.is_empty() {
                            self.push_error_at(src, name, format!("@simd struct '{}' must have at least one field", sname_str));
                        } else {
                            let first_ty = sfields[0].ty;
                            let is_valid_primitive = matches!(
                                first_ty,
                                SemType::F32
                                    | SemType::I32
                                    | SemType::U32
                                    | SemType::F64
                                    | SemType::I64
                                    | SemType::U64
                                    | SemType::I16
                                    | SemType::U16
                                    | SemType::I8
                                    | SemType::U8
                            );
                            if !is_valid_primitive {
                                self.push_error_at(
                                    src,
                                    sfields[0].span,
                                    format!("@simd struct '{}' fields must be scalar numeric primitives, found {:?}", sname_str, first_ty),
                                );
                            }
                            for sf in &sfields {
                                if sf.ty != first_ty {
                                    self.push_error_at(
                                        src,
                                        sf.span,
                                        format!(
                                            "@simd struct '{}' must consist of homogeneous primitive types (found {:?} and {:?})",
                                            sname_str, first_ty, sf.ty
                                        ),
                                    );
                                }
                            }
                            if offset != 8 && offset != 16 {
                                self.push_error_at(
                                    src,
                                    name,
                                    format!(
                                        "@simd struct '{}' has {} fields ({} bytes); @simd requires 8 or 16 bytes total size",
                                        sname_str,
                                        sfields.len(),
                                        offset
                                    ),
                                );
                            }
                            simd_lane_type = Some(first_ty);
                            simd_lane_count = sfields.len();
                        }
                    }
                    let sid = self.structs.len() as u32;
                    let sname = sname_str.to_string();
                    let mut sfield_map = FxHashMap::default();
                    sfield_map.reserve(sfields.len());
                    for sf in &sfields {
                        let sz = sf.ty.size_bytes(self);
                        sfield_map.insert(sf.name.to_string(), StructFieldInfo {
                            offset: sf.offset,
                            size: sz,
                            ty: sf.ty,
                            default_val: sf.default_val,
                        });
                    }
                    self.structs.push(StructDef {
                        name: sname.clone(),
                        fields: sfields,
                        field_map: sfield_map,
                        total_size: offset,
                        is_simd,
                        simd_lane_type,
                        simd_lane_count,
                    });
                    self.struct_map.insert(sname, sid);
                    self.types.push(SemType::Struct(sid));
                }
                DeclKind::Enum { name, variants } => {
                    let ename = src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                    let var_slice = arena.variant_slice(variants);
                    let mut evariants = Vec::with_capacity(var_slice.len());
                    let mut variant_map = FxHashMap::default();
                    let mut disc_map: FxHashMap<String, u64> = FxHashMap::default();
                    let mut next_disc: u64 = 0;
                    for (i, v) in var_slice.iter().enumerate() {
                        let vname = src[v.name.0 as usize..v.name.0 as usize + v.name.1 as usize].to_string();
                        if variant_map.contains_key(&vname) {
                            self.push_error_at(src, v.name, format!("Duplicate variant '{}' in enum '{}'", vname, ename));
                        }
                        let mut payload_types = Vec::new();
                        if let Some(payload_list) = v.payload {
                            for &ty_id in arena.type_slice(payload_list) {
                                let pty = self.resolve_ast_type(arena, src, ty_id);
                                if pty == SemType::Error {
                                    self.push_error_at(src, v.name, format!("Enum '{}' variant '{}' payload has unknown type", ename, vname));
                                }
                                payload_types.push(pty);
                            }
                        }
                        let disc = if let Some(expr_id) = v.value {
                            if !payload_types.is_empty() {
                                self.push_error_at(src, v.name, format!("Enum '{}' variant '{}' cannot have both a payload and an explicit discriminant", ename, vname));
                            }
                            if let Some(val) = self.eval_flag_const_expr(arena, src, expr_id, &disc_map) {
                                if val > u32::MAX as u64 {
                                    self.push_error_at(src, v.name, format!("Enum '{}' variant '{}' discriminant {} exceeds u32 range", ename, vname, val));
                                }
                                next_disc = val.wrapping_add(1);
                                val as u32
                            } else {
                                self.push_error_at(src, v.name, format!("Enum '{}' variant '{}' discriminant must be a constant integer expression", ename, vname));
                                let d = next_disc as u32;
                                next_disc = next_disc.wrapping_add(1);
                                d
                            }
                        } else {
                            let d = next_disc as u32;
                            next_disc = next_disc.wrapping_add(1);
                            d
                        };
                        disc_map.insert(vname.clone(), disc as u64);
                        evariants.push(EnumVariantDef {
                            name: vname.clone(),
                            discriminant: disc,
                            payload_types,
                        });
                        variant_map.insert(vname, i as u32);
                    }
                    if let Some(&_prev) = self.enum_map.get(&ename) {
                        if _prev >= 2 {
                            self.push_error_at(src, name, format!("Enum '{}' is already defined", ename));
                            continue;
                        }
                        self.enums[_prev as usize] = EnumDef {
                            name: ename,
                            variants: evariants,
                            variant_map,
                        };
                        continue;
                    }
                    let eid = self.enums.len() as u32;
                    self.enums.push(EnumDef {
                        name: ename.clone(),
                        variants: evariants,
                        variant_map,
                    });
                    self.enum_map.insert(ename, eid);
                    self.types.push(SemType::Enum(eid));
                }
                DeclKind::Flags { name, underlying_type, variants } => {
                    let fname = src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                    if let Some(&_prev) = self.flag_map.get(&fname) {
                        self.push_error_at(src, name, format!("Flags '{}' is already defined", fname));
                        continue;
                    }
                    let uty = if let Some(uty_id) = underlying_type {
                        let ty = self.resolve_ast_type(arena, src, uty_id);
                        if ty == SemType::Error {
                            self.push_error_at(src, name, format!("Flags '{}' has unknown underlying type", fname));
                        }
                        ty
                    } else {
                        SemType::I32
                    };
                    let var_slice = arena.flag_variant_slice(variants);
                    let mut fvariants = Vec::with_capacity(var_slice.len());
                    let mut variant_map = FxHashMap::default();
                    for (i, v) in var_slice.iter().enumerate() {
                        let vname = src[v.name.0 as usize..v.name.0 as usize + v.name.1 as usize].to_string();
                        let val = if let Some(expr_id) = v.value {
                            self.eval_flag_const_expr(arena, src, expr_id, &variant_map).unwrap_or(1u64 << (i as u64))
                        } else {
                            1u64 << (i as u64)
                        };
                        fvariants.push(FlagVariantDef {
                            name: vname.clone(),
                            value: val,
                        });
                        variant_map.insert(vname, val);
                    }
                    let fid = self.flags.len() as u32;
                    self.flags.push(FlagDef {
                        name: fname.clone(),
                        underlying_ty: uty,
                        variants: fvariants,
                        variant_map,
                    });
                    self.flag_map.insert(fname, fid);
                    self.types.push(SemType::Flags(fid));
                }
                DeclKind::Table { name, cap, fields } => {
                    let tname = src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                    if let Some(&_prev) = self.table_map.get(&tname) {
                        self.push_error_at(src, name, format!("Table '{}' is already defined", tname));
                        continue;
                    }
                    let field_slice = arena.table_field_slice(fields);
                    let mut columns = Vec::new();
                    let mut column_map = FxHashMap::default();
                    let mut struct_columns = FxHashMap::default();
                    let mut bit_idx = 0;

                    let mut row_sfields = Vec::with_capacity(field_slice.len());
                    let mut row_sfield_map = FxHashMap::default();
                    let mut row_curr_offset = 0usize;
                    let mut row_offsets = Vec::new();

                    for p in field_slice {
                        let fname = src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize].to_string();
                        let fty = self.resolve_ast_type(arena, src, p.ty);
                        if fty == SemType::Error {
                            self.push_error_at(src, p.name, format!("Table '{}' column '{}' has unknown type", tname, fname));
                        }
                        if let Some(def_e) = p.default_val {
                            let mut val = FunctionValidator::new();
                            val.file_name = self.file_name.clone();
                            val.source_map = self.source_map.clone();
                            let dty = val.infer_expr_type_with_expected(self, arena, src, def_e, Some(fty));
                            if dty != SemType::Error && !val.types_compatible(self, dty, fty) {
                                self.push_error_at(src, val.expr_span(arena, def_e), format!("Default value for column '{}' has type {:?}, expected {:?}", fname, dty, fty));
                            }
                            self.errors.extend(val.errors);
                        }

                        let f_size = fty.size_bytes(self);
                        let f_align = match fty {
                            SemType::Struct(sid) if self.structs[sid as usize].is_simd => 16,
                            SemType::Struct(_) => 8,
                            _ => f_size.clamp(1, 8),
                        };
                        row_curr_offset = (row_curr_offset + f_align - 1) & !(f_align - 1);
                        let field_row_offset = row_curr_offset;
                        row_curr_offset += f_size;

                        row_sfields.push(StructField {
                            name: std::sync::Arc::from(fname.as_str()),
                            span: p.name,
                            ty: fty,
                            offset: field_row_offset,
                            default_val: p.default_val,
                        });
                        row_sfield_map.insert(fname.clone(), StructFieldInfo {
                            offset: field_row_offset,
                            size: f_size,
                            ty: fty,
                            default_val: p.default_val,
                        });

                        if let SemType::Struct(sid) = fty {
                            self.flatten_struct_table_field(
                                arena,
                                src,
                                &tname,
                                name,
                                p.name,
                                &fname,
                                sid,
                                field_row_offset,
                                p.default_val,
                                &mut columns,
                                &mut column_map,
                                &mut struct_columns,
                                &mut row_offsets,
                                &mut bit_idx,
                            );
                        } else {
                            if bit_idx >= 64 {
                                self.push_error_at(src, name, format!("Table {} exceeds maximum of 64 columns", tname));
                                break;
                            }
                            if column_map.contains_key(&fname) {
                                self.push_error_at(src, p.name, format!("Duplicate column '{}' in table '{}'", fname, tname));
                            }
                            if !self.table_column_map.contains_key(&fname) {
                                self.table_column_map.insert(fname.clone(), bit_idx);
                            }
                            columns.push(TableColumn {
                                name: fname.clone(),
                                ty: fty,
                                bit_idx,
                                default_val: p.default_val,
                            });
                            column_map.insert(fname, bit_idx);
                            row_offsets.push(field_row_offset);
                            bit_idx += 1;
                        }
                    }

                    let row_struct_size = (row_curr_offset + 15) & !15;
                    let row_struct_name = format!("{}.Row", tname);
                    let sid = self.structs.len() as u32;
                    self.structs.push(StructDef {
                        name: row_struct_name.clone(),
                        fields: row_sfields,
                        field_map: row_sfield_map,
                        total_size: row_struct_size,
                        is_simd: false,
                        simd_lane_type: None,
                        simd_lane_count: 0,
                    });
                    self.struct_map.insert(row_struct_name, sid);
                    self.struct_map.insert(format!("{}Row", tname), sid);
                    self.types.push(SemType::Struct(sid));

                    let tid = self.tables.len() as u32;
                    self.tables.push(TableDef {
                        name: tname.clone(),
                        cap,
                        columns,
                        column_map,
                        struct_columns,
                        row_struct_size,
                        row_offsets,
                        row_struct_id: sid,
                    });
                    self.table_map.insert(tname, tid);
                    self.types.push(SemType::Table(tid));
                }
                DeclKind::View { name, fields } => {
                    let vname = src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                    let field_slice = arena.param_slice(fields);
                    let mut vfields = Vec::with_capacity(field_slice.len());
                    for p in field_slice {
                        let fname = src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize].to_string();
                        let fty = self.resolve_ast_type(arena, src, p.ty);
                        if fty == SemType::Error {
                            self.push_error_at(src, p.name, format!("View '{}' field '{}' has unknown type", vname, fname));
                        }
                        vfields.push((fname, fty));
                    }
                    let vid = self.views.len() as u32;
                    self.views.push(ViewDef {
                        name: vname.clone(),
                        fields: vfields,
                    });
                    self.view_map.insert(vname, vid);
                }
                DeclKind::Proto { name, slots } => {
                    let pname = src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                    let slot_slice = arena.proto_slot_slice(slots);
                    let mut pslots = Vec::with_capacity(slot_slice.len());
                    for s in slot_slice {
                        let sname = src[s.name.0 as usize..s.name.0 as usize + s.name.1 as usize].to_string();
                        let read_slice = arena.span_slice(s.reads);
                        let write_slice = arena.span_slice(s.writes);
                        let rcols = read_slice.iter().map(|sp| src[sp.0 as usize..sp.0 as usize + sp.1 as usize].to_string()).collect();
                        let wcols = write_slice.iter().map(|sp| src[sp.0 as usize..sp.0 as usize + sp.1 as usize].to_string()).collect();
                        pslots.push(ProtoSlotDef {
                            name: sname,
                            read_cols: rcols,
                            write_cols: wcols,
                        });
                    }
                    if let Some(&existing_id) = self.proto_map.get(&pname) {
                        self.protos[existing_id as usize] = ProtoDef {
                            name: pname.clone(),
                            slots: pslots,
                        };
                    } else {
                        let pid = self.protos.len() as u32;
                        self.protos.push(ProtoDef {
                            name: pname.clone(),
                            slots: pslots,
                        });
                        self.proto_map.insert(pname, pid);
                    }
                }
                DeclKind::Sys { name, params, body } => {
                    let sys_name = src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                    if let Some(&_prev) = self.sys_map.get(&sys_name) {
                        self.push_error_at(src, name, format!("Sys '{}' is already defined", sys_name));
                        continue;
                    }
                    let param_slice = arena.param_slice(params);
                    let mut table_param = String::new();
                    let mut table_id = 0;
                    let mut view_id = None;
                    let mut sparams = Vec::with_capacity(param_slice.len());
                    for (i, p) in param_slice.iter().enumerate() {
                        let pname = src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize].to_string();
                        let pty = self.resolve_ast_type(arena, src, p.ty);
                        if pty == SemType::Error {
                            self.push_error_at(src, p.name, format!("System '{}' parameter '{}' has unknown type", sys_name, pname));
                        }
                        if i == 0 {
                            table_param = pname.clone();
                            if let SemType::Table(tid) = pty {
                                table_id = tid;
                            } else if let SemType::View(vid) = pty {
                                view_id = Some(vid);
                                if (vid as usize) < self.views.len() {
                                    let vdef = &self.views[vid as usize];
                                    for (tid_candidate, t) in self.tables.iter().enumerate() {
                                        if self.table_matches_view(t, vdef) {
                                            table_id = tid_candidate as u32;
                                            break;
                                        }
                                    }
                                }
                            }
                        }
                        sparams.push((pname, pty));
                    }

                    let (mask, memoized) = match body {
                        crate::ast::FunctionBody::Parsed(stmts) => {
                            let m = self.compute_sys_mask(arena, src, table_id, &table_param, stmts);
                            (m, Some(m))
                        }
                        crate::ast::FunctionBody::LazyTokens { .. } => (TableAccessMask::default(), None),
                    };

                    if let Some(vid) = view_id {
                        let mut view_mask: u64 = 0;
                        if (vid as usize) < self.views.len() && (table_id as usize) < self.tables.len() {
                            let vdef = &self.views[vid as usize];
                            let tdef = &self.tables[table_id as usize];
                            for (vfname, _) in &vdef.fields {
                                for (col_idx, col) in tdef.columns.iter().enumerate() {
                                    if &col.name == vfname || col.name.starts_with(&(format!("{}.", vfname))) {
                                        let bit = self.table_column_map.get(&col.name).copied().unwrap_or(col_idx as u8);
                                        view_mask |= 1u64 << bit;
                                    }
                                }
                            }
                        }
                        let touched = mask.read_mask | mask.write_mask;
                        if (touched & !view_mask) != 0 {
                            let vname = if (vid as usize) < self.views.len() {
                                &self.views[vid as usize].name
                            } else {
                                "View"
                            };
                            self.push_error_at(
                                src,
                                name,
                                format!(
                                    "System '{}' accesses table columns outside of declared view '{}'",
                                    sys_name, vname
                                ),
                            );
                        }
                    }

                    let sys_id = self.sys_funcs.len() as u32;
                    self.sys_funcs.push(SysDef {
                        name: sys_name.clone(),
                        table_param,
                        table_id,
                        params: sparams,
                        body,
                        access_mask: mask,
                        memoized_mask: std::sync::RwLock::new(memoized),
                    });
                    self.sys_map.insert(sys_name, sys_id);
                }
                DeclKind::Bind { name, proto, mappings } => {
                    let bname = src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                    let pname = src[proto.0 as usize..proto.0 as usize + proto.1 as usize].to_string();
                    let map_slice = arena.bind_mapping_slice(mappings);
                    let mut bmappings = Vec::with_capacity(map_slice.len());
                    for m in map_slice {
                        let slot_name = src[m.slot.0 as usize..m.slot.0 as usize + m.slot.1 as usize].to_string();
                        let sys_name = src[m.sys_fn.0 as usize..m.sys_fn.0 as usize + m.sys_fn.1 as usize].to_string();
                        bmappings.push((slot_name, sys_name));
                    }
                    let bid = self.binds.len() as u32;
                    self.binds.push(BindDef {
                        name: bname.clone(),
                        proto_name: pname,
                        mappings: bmappings,
                    });
                    self.bind_map.insert(bname, bid);
                }
                DeclKind::Pipeline { name, params, body } => {
                    let pipe_name = src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                    if let Some(&_prev) = self.pipeline_map.get(&pipe_name) {
                        self.push_error_at(src, name, format!("Pipeline '{}' is already defined", pipe_name));
                        continue;
                    }
                    if let Some(&_prev) = self.fn_map.get(&pipe_name) {
                        self.push_error_at(src, name, format!("Pipeline '{}' is already defined", pipe_name));
                        continue;
                    }
                    let param_slice = arena.param_slice(params);
                    let mut sparams = Vec::with_capacity(param_slice.len());
                    let mut fparams = Vec::with_capacity(param_slice.len());
                    for p in param_slice {
                        let pname = src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize].to_string();
                        let pty = self.resolve_ast_type(arena, src, p.ty);
                        sparams.push((pname, pty));
                        fparams.push((p.name, pty, PassMode::Borrow));
                    }
                    let batches = match body {
                        crate::ast::FunctionBody::Parsed(stmts) => {
                            self.compute_pipeline_batches(arena, src, stmts)
                        }
                        crate::ast::FunctionBody::LazyTokens { .. } => Vec::new(),
                    };
                    let pipe_id = self.pipelines.len() as u32;
                    self.pipelines.push(PipelineDef {
                        name: pipe_name.clone(),
                        params: sparams,
                        body,
                        batches,
                    });
                    self.pipeline_map.insert(pipe_name.clone(), pipe_id);

                    let fid = self.functions.len() as u32;
                    self.functions.push(FnDef {
                        name: pipe_name.clone(),
                        name_span: name,
                        params: fparams,
                        ret_type: SemType::Void,
                        ret_types: vec![SemType::Void],
                        from_source: None,
                        set_params: Vec::new(),
                        set_struct_bindings: Vec::new(),
                        set_block_size: 16,
                    });
                    self.fn_map.insert(pipe_name, fid);
                }
                _ => {}
            }
        }

        self.register_generic_types(arena, src);

        // Resolve constant declarations
        let mut pending = const_decls;
        let mut made_progress = true;
        let mut last_error_map: FxHashMap<String, String> = FxHashMap::default();

        while !pending.is_empty() && made_progress {
            made_progress = false;
            let mut still_pending = Vec::new();
            for (name, ty, value) in pending {
                let cname_str = &src[name.0 as usize..name.0 as usize + name.1 as usize];
                if self.const_map.contains_key(cname_str) {
                    self.push_error_at(src, name, format!("Constant '{}' is already defined", cname_str));
                    continue;
                }
                match self.eval_const_expr(arena, src, value) {
                    Ok(cval) => {
                        let inferred_ty = match &cval {
                            ConstValue::Int(_) => SemType::I32,
                            ConstValue::Float(_) => SemType::F64,
                            ConstValue::Bool(_) => SemType::Bool,
                            ConstValue::Str(_) => SemType::Str,
                        };
                        let final_ty = if let Some(annotated_ty_id) = ty {
                            let annot_ty = self.resolve_ast_type(arena, src, annotated_ty_id);
                            if annot_ty == SemType::Error {
                                self.push_error_at(src, name, format!("Constant '{}' has unknown type", cname_str));
                                annot_ty
                            } else {
                                let is_compat = match (&cval, annot_ty) {
                                    (ConstValue::Float(_), t) if t.is_float() => true,
                                    (ConstValue::Int(_), t) if t.is_integer() => true,
                                    (ConstValue::Bool(_), SemType::Bool) => true,
                                    (ConstValue::Str(_), SemType::Str) => true,
                                    _ => false,
                                };
                                if !is_compat {
                                    self.push_error_at(src, name, format!("Type mismatch in constant '{}': declared as {:?}, but value is {:?}", cname_str, annot_ty, inferred_ty));
                                }
                                annot_ty
                            }
                        } else {
                            inferred_ty
                        };

                        let cid = self.constants.len() as u32;
                        self.constants.push(ConstDef {
                            name: cname_str.to_string(),
                            span: name,
                            ty: final_ty,
                            val: cval,
                            value_expr: value,
                        });
                        self.const_map.insert(cname_str.to_string(), cid);
                        made_progress = true;
                    }
                    Err(e) => {
                        last_error_map.insert(cname_str.to_string(), e);
                        still_pending.push((name, ty, value));
                    }
                }
            }
            pending = still_pending;
        }

        for (name, _, _) in pending {
            let cname_str = &src[name.0 as usize..name.0 as usize + name.1 as usize];
            let err = last_error_map.get(cname_str).cloned().unwrap_or_else(|| "Cycle or unresolvable expression in constant definition".to_string());
            self.push_error_at(src, name, format!("Failed to evaluate constant '{}': {}", cname_str, err));
        }

        // Pass 1B: Function Signatures (Parallel across worker threads when large)
        let num_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4).min(func_decls.len()).max(1);
        if func_decls.len() >= 128 && num_threads > 1 {
            let next_chunk = std::sync::atomic::AtomicUsize::new(0);
            const CHUNK_SIZE: usize = 256;
            let sema_ref = &*self;
            let func_decls_ref = &func_decls;

            struct WorkerOutput {
                funcs: Vec<(usize, FnDef)>,
                errors: Vec<String>,
            }

            let mut worker_outputs = Vec::with_capacity(num_threads);

            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(num_threads);
                for _ in 0..num_threads {
                    let handle = s.spawn(|| {
                        let mut local_funcs = Vec::with_capacity(func_decls_ref.len() / num_threads + 32);
                        let mut local_errors = Vec::new();
                        let mut validator = FunctionValidator::new();
                        validator.file_name = sema_ref.file_name.clone();
                        validator.source_map = sema_ref.source_map.clone();

                        loop {
                            let start_idx = next_chunk.fetch_add(CHUNK_SIZE, std::sync::atomic::Ordering::Relaxed);
                            if start_idx >= func_decls_ref.len() {
                                break;
                            }
                            let end_idx = (start_idx + CHUNK_SIZE).min(func_decls_ref.len());

                            for idx in start_idx..end_idx {
                                let decl_id = func_decls_ref[idx];
                                if let DeclKind::Function { owner_type, name, params, return_types, from_source, set_params, body: _ } = arena.decls[decl_id.0 as usize] {
                                    if let Some(ot) = owner_type {
                                        if let Some(err_msg) = sema_ref.validate_fn_owner(src, ot, name) {
                                            let diag = crate::diagnostic::Diagnostic::error(err_msg, name);
                                            let default_sm = crate::token::SourceMap::new();
                                            let sm = sema_ref.source_map.as_ref().unwrap_or(&default_sm);
                                            local_errors.push(diag.format(src, sm, sema_ref.file_name.as_deref()));
                                        }
                                    }
                                    let fname = Sema::qualified_fn_name(src, owner_type, name).into_owned();
                                    let param_slice = arena.param_slice(params);
                                    let mut fparams = Vec::with_capacity(param_slice.len());
                                    for p in param_slice {
                                        let pty = sema_ref.resolve_ast_type(arena, src, p.ty);
                                        let mode = if p.is_own {
                                            PassMode::Own
                                        } else if p.is_mut {
                                            PassMode::BorrowMut
                                        } else {
                                            PassMode::Borrow
                                        };
                                        if pty == SemType::Error {
                                            let pname = &src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
                                            let diag = crate::diagnostic::Diagnostic::error(format!("Function {} parameter {} has unknown type", fname, pname), p.name);
                                            let default_sm = crate::token::SourceMap::new();
                                            let sm = sema_ref.source_map.as_ref().unwrap_or(&default_sm);
                                            local_errors.push(diag.format(src, sm, sema_ref.file_name.as_deref()));
                                        }
                                        fparams.push((p.name, pty, mode));
                                    }
                                    let ret_types_slice = arena.type_slice(return_types);
                                    let mut f_ret_types = Vec::with_capacity(ret_types_slice.len());
                                    for &rt in ret_types_slice {
                                        let ty = sema_ref.resolve_ast_type(arena, src, rt);
                                        if ty == SemType::Error {
                                            let diag = crate::diagnostic::Diagnostic::error(format!("Function {} has unknown return type", fname), name);
                                            let default_sm = crate::token::SourceMap::new();
                                            let sm = sema_ref.source_map.as_ref().unwrap_or(&default_sm);
                                            local_errors.push(diag.format(src, sm, sema_ref.file_name.as_deref()));
                                        }
                                        f_ret_types.push(ty);
                                    }
                                    let ret_ty = if f_ret_types.is_empty() {
                                        SemType::Void
                                    } else if f_ret_types.len() == 1 {
                                        f_ret_types[0]
                                    } else {
                                        SemType::Multi(0)
                                    };
                                    let from_src = from_source;
                                    let has_slice_return = match ret_ty {
                                        SemType::Slice(_) => true,
                                        SemType::Struct(sid) => {
                                            if (sid as usize) < sema_ref.structs.len() {
                                                sema_ref.structs[sid as usize].fields.iter().any(|f| matches!(f.ty, SemType::Slice(_)))
                                            } else {
                                                false
                                            }
                                        }
                                        _ => false,
                                    };
                                    if has_slice_return && from_src.is_none() {
                                        let diag = crate::diagnostic::Diagnostic::error(format!("Function {} returning a slice must declare its source parameter via 'from <param>'", fname), name);
                                        let default_sm = crate::token::SourceMap::new();
                                        let sm = sema_ref.source_map.as_ref().unwrap_or(&default_sm);
                                        local_errors.push(diag.format(src, sm, sema_ref.file_name.as_deref()));
                                    }

                                    let set_slice = arena.set_param_slice(set_params);
                                    let mut fset_params = Vec::with_capacity(set_slice.len());
                                    let mut fset_struct_bindings = Vec::new();
                                    let mut set_offset = 0;
                                    Self::expand_set_params(sema_ref, arena, src, &fname, set_slice, &mut fset_params, &mut fset_struct_bindings, &mut set_offset, &mut local_errors, &mut validator);
                                    let total_set_size = ((set_offset + 15) & !15) as u32;
                                    let set_block_size = total_set_size.max(16);

                                    if fparams.len() > 64 {
                                        let diag = crate::diagnostic::Diagnostic::error(
                                            format!("Function '{}' has {} parameters (maximum supported is 64). Group parameters into a struct or table.", fname, fparams.len()),
                                            name,
                                        );
                                        let default_sm = crate::token::SourceMap::new();
                                        let sm = sema_ref.source_map.as_ref().unwrap_or(&default_sm);
                                        local_errors.push(diag.format(src, sm, sema_ref.file_name.as_deref()));
                                    }

                                    local_funcs.push((idx, FnDef {
                                        name: fname,
                                        name_span: name,
                                        params: fparams,
                                        ret_type: ret_ty,
                                        ret_types: f_ret_types,
                                        from_source: from_src,
                                        set_params: fset_params,
                                        set_struct_bindings: fset_struct_bindings,
                                        set_block_size,
                                    }));
                                }
                            }
                        }

                        WorkerOutput {
                            funcs: local_funcs,
                            errors: local_errors,
                        }
                    });
                    handles.push(handle);
                }

                for handle in handles {
                    if let Ok(out) = handle.join() {
                        worker_outputs.push(out);
                    }
                }
            });

            let mut sorted_funcs: Vec<Option<FnDef>> = (0..func_decls.len()).map(|_| None).collect();
            for out in worker_outputs {
                self.errors.extend(out.errors);
                for (idx, fdef) in out.funcs {
                    sorted_funcs[idx] = Some(fdef);
                }
            }

            for opt in sorted_funcs {
                if let Some(mut fdef) = opt {
                    if let Some(&_prev_fid) = self.fn_map.get(&fdef.name) {
                        self.push_error_at(src, fdef.name_span, format!("Function '{}' is already defined", fdef.name));
                        continue;
                    }
                    let fid = self.functions.len() as u32;
                    if fdef.ret_types.len() > 1 {
                        fdef.ret_type = SemType::Multi(fid);
                    }
                    self.fn_map.insert(fdef.name.clone(), fid);
                    self.functions.push(fdef);
                }
            }
        } else {
            let mut validator = FunctionValidator::new();
            validator.file_name = self.file_name.clone();
            validator.source_map = self.source_map.clone();
            let mut set_errors = Vec::new();
            for &decl_id in &func_decls {
                if let DeclKind::Function { owner_type, name, params, return_types, from_source, set_params, body: _ } = arena.decls[decl_id.0 as usize] {
                    if let Some(ot) = owner_type {
                        if let Some(err_msg) = self.validate_fn_owner(src, ot, name) {
                            self.push_error_at(src, name, err_msg);
                        }
                    }
                    let fname = Sema::qualified_fn_name(src, owner_type, name).into_owned();
                    if let Some(&_prev_fid) = self.fn_map.get(&fname) {
                        self.push_error_at(src, name, format!("Function '{}' is already defined", fname));
                        continue;
                    }
                    let param_slice = arena.param_slice(params);
                    let mut fparams = Vec::with_capacity(param_slice.len());
                    for p in param_slice {
                        let pty = self.resolve_ast_type(arena, src, p.ty);
                        let mode = if p.is_own {
                            PassMode::Own
                        } else if p.is_mut {
                            PassMode::BorrowMut
                        } else {
                            PassMode::Borrow
                        };
                        if pty == SemType::Error {
                            let pname = &src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
                            self.push_error_at(src, p.name, format!("Function {} parameter {} has unknown type", fname, pname));
                        }
                        fparams.push((p.name, pty, mode));
                    }
                    let ret_types_slice = arena.type_slice(return_types);
                    let mut f_ret_types = Vec::with_capacity(ret_types_slice.len());
                    for &rt in ret_types_slice {
                        let ty = self.resolve_ast_type(arena, src, rt);
                        if ty == SemType::Error {
                            self.push_error_at(src, name, format!("Function {} has unknown return type", fname));
                        }
                        f_ret_types.push(ty);
                    }
                    let fid = self.functions.len() as u32;
                    let ret_ty = if f_ret_types.is_empty() {
                        SemType::Void
                    } else if f_ret_types.len() == 1 {
                        f_ret_types[0]
                    } else {
                        SemType::Multi(fid)
                    };
                    let from_src = from_source;
                    let has_slice_return = match ret_ty {
                        SemType::Slice(_) => true,
                        SemType::Struct(sid) => {
                            if (sid as usize) < self.structs.len() {
                                self.structs[sid as usize].fields.iter().any(|f| matches!(f.ty, SemType::Slice(_)))
                            } else {
                                false
                            }
                        }
                        _ => false,
                    };
                    if has_slice_return && from_src.is_none() {
                        self.push_error_at(src, name, format!("Function {} returning a slice must declare its source parameter via 'from <param>'", fname));
                    }

                    let set_slice = arena.set_param_slice(set_params);
                    let mut fset_params = Vec::with_capacity(set_slice.len());
                    let mut fset_struct_bindings = Vec::new();
                    let mut set_offset = 0;
                    set_errors.clear();
                    Self::expand_set_params(self, arena, src, &fname, set_slice, &mut fset_params, &mut fset_struct_bindings, &mut set_offset, &mut set_errors, &mut validator);
                    self.errors.extend(set_errors.drain(..));
                    let total_set_size = ((set_offset + 15) & !15) as u32;
                    let set_block_size = total_set_size.max(16);

                    if fparams.len() > 64 {
                        self.push_error_at(
                            src,
                            name,
                            format!(
                                "Function '{}' has {} parameters (maximum supported is 64). Group parameters into a struct or table.",
                                fname,
                                fparams.len()
                            ),
                        );
                    }

                    self.functions.push(FnDef {
                        name: fname.clone(),
                        name_span: name,
                        params: fparams,
                        ret_type: ret_ty,
                        ret_types: f_ret_types,
                        from_source: from_src,
                        set_params: fset_params,
                        set_struct_bindings: fset_struct_bindings,
                        set_block_size,
                    });
                    self.fn_map.insert(fname, fid);
                }
            }
        }
    }

    fn eval_flag_const_expr(&self, arena: &AstArena, src: &str, expr_id: ExprId, current_variants: &FxHashMap<String, u64>) -> Option<u64> {
        match arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(v) => Some(v as u64),
            ExprKind::Ident(s, l) => {
                let name = &src[s as usize..s as usize + l as usize];
                current_variants.get(name).copied()
            }
            ExprKind::FieldAccess(base, field_span) => {
                let fname = &src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                if let ExprKind::Ident(s, l) = arena.exprs[base.0 as usize] {
                    let bname = &src[s as usize..s as usize + l as usize];
                    if let Some(&fid) = self.flag_map.get(bname) {
                        return self.flags[fid as usize].variant_map.get(fname).copied();
                    }
                    if let Some(&eid) = self.enum_map.get(bname) {
                        return self.enums[eid as usize].variant_discriminant(fname).map(|d| d as u64);
                    }
                }
                current_variants.get(fname).copied()
            }
            ExprKind::Path(spans) => {
                let slice = arena.span_slice(spans);
                if slice.len() == 2 {
                    let bname = &src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    let fname = &src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                    if let Some(&fid) = self.flag_map.get(bname) {
                        return self.flags[fid as usize].variant_map.get(fname).copied();
                    }
                    if let Some(&eid) = self.enum_map.get(bname) {
                        return self.enums[eid as usize].variant_discriminant(fname).map(|d| d as u64);
                    }
                    return current_variants.get(fname).copied();
                } else if slice.len() == 1 {
                    let name = &src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    return current_variants.get(name).copied();
                }
                None
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let l = self.eval_flag_const_expr(arena, src, lhs, current_variants)?;
                let r = self.eval_flag_const_expr(arena, src, rhs, current_variants)?;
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
                let v = self.eval_flag_const_expr(arena, src, sub, current_variants)?;
                Some(!v)
            }
            _ => None,
        }
    }

    pub fn validate_all_functions(&mut self, arena: &AstArena, src: &str, decls: List<DeclId>) {
        let mut validator = FunctionValidator::new();
        validator.file_name = self.file_name.clone();
        validator.source_map = self.source_map.clone();
        let decl_slice = arena.decl_slice(decls);
        for &decl_id in decl_slice {
            match arena.decls[decl_id.0 as usize] {
                DeclKind::Function { owner_type, name, body, .. } => {
                    if let crate::ast::FunctionBody::Parsed(stmts) = body {
                        let fname = Sema::qualified_fn_name(src, owner_type, name);
                        if let Some(&fid) = self.fn_map.get(fname.as_ref()) {
                            validator.validate_function(self, arena, src, fid, stmts);
                        }
                    }
                }
                DeclKind::Sys { name, params, body } => {
                    if let crate::ast::FunctionBody::Parsed(stmts) = body {
                        let sys_name = &src[name.0 as usize..name.0 as usize + name.1 as usize];
                        validator.vars.clear();
                        let param_slice = arena.param_slice(params);
                        for p in param_slice {
                            let pty = self.resolve_ast_type(arena, src, p.ty);
                            let mode = if p.is_own {
                                PassMode::Own
                            } else if p.is_mut {
                                PassMode::BorrowMut
                            } else {
                                PassMode::Borrow
                            };
                            validator.vars.push(VarInfo::new(src, p.name, pty, mode));
                        }
                        validator.current_ret_type = Some(SemType::Void);
                        let _ = validator.check_stmts(self, arena, src, stmts, SemType::Void, None, false, sys_name);
                        validator.current_ret_type = None;
                    }
                }
                DeclKind::Pipeline { name, body, .. } => {
                    if let crate::ast::FunctionBody::Parsed(stmts) = body {
                        let pipe_name = &src[name.0 as usize..name.0 as usize + name.1 as usize];
                        if let Some(&fid) = self.fn_map.get(pipe_name) {
                            validator.validate_function(self, arena, src, fid, stmts);
                        }
                    }
                }
                _ => {}
            }
        }
        self.has_debug_calls |= validator.has_debug_calls;
        self.errors.extend(validator.errors);
    }

    pub fn validate_function(
        &mut self,
        arena: &AstArena,
        src: &str,
        fn_id: u32,
        body: List<StmtId>,
    ) {
        let mut validator = FunctionValidator::new();
        validator.file_name = self.file_name.clone();
        validator.source_map = self.source_map.clone();
        validator.validate_function(self, arena, src, fn_id, body);
        self.has_debug_calls |= validator.has_debug_calls;
        self.errors.extend(validator.errors);
    }

    pub fn get_or_compute_sys_mask(
        &self,
        sys_id: u32,
        arena: &AstArena,
        src: &str,
        tokens: Option<&[crate::token::Token]>,
    ) -> TableAccessMask {
        if let Some(sys) = self.sys_funcs.get(sys_id as usize) {
            if let Some(m) = *sys.memoized_mask.read().unwrap() {
                return m;
            }
            let mask = match sys.body {
                crate::ast::FunctionBody::Parsed(stmts) => {
                    self.compute_sys_mask(arena, src, sys.table_id, &sys.table_param, stmts)
                }
                crate::ast::FunctionBody::LazyTokens { start_token, token_count } => {
                    if let Some(toks) = tokens {
                        let slice = &toks[start_token as usize..(start_token + token_count) as usize];
                        let mut scratch_arena = AstArena::new();
                        let mut parser = crate::parser::Parser::new(slice, src);
                        let stmts = parser.parse_block_from_tokens(&mut scratch_arena, slice);
                        self.compute_sys_mask(&scratch_arena, src, sys.table_id, &sys.table_param, stmts)
                    } else {
                        TableAccessMask::default()
                    }
                }
            };
            *sys.memoized_mask.write().unwrap() = Some(mask);
            mask
        } else {
            TableAccessMask::default()
        }
    }

    pub fn check_bind(&self, bind_idx: usize) -> Result<(), String> {
        self.check_bind_with_context(bind_idx, None, None, None)
    }

    pub fn check_bind_with_context(
        &self,
        bind_idx: usize,
        arena: Option<&AstArena>,
        src: Option<&str>,
        tokens: Option<&[crate::token::Token]>,
    ) -> Result<(), String> {
        let bind = &self.binds[bind_idx];
        if bind.proto_name.eq_ignore_ascii_case("scope") || bind.proto_name.eq_ignore_ascii_case("drop") {
            for (_, fn_name) in &bind.mappings {
                if !self.fn_map.contains_key(fn_name) {
                    return Err(format!("Function {} not found for {} binding {}", fn_name, bind.proto_name, bind.name));
                }
            }
            return Ok(());
        }

        let proto_id = *self.proto_map.get(&bind.proto_name).ok_or_else(|| {
            format!("Protocol {} not found for bind {}", bind.proto_name, bind.name)
        })?;
        let proto = &self.protos[proto_id as usize];

        for slot in &proto.slots {
            let sys_name = bind.mappings.iter().find(|(s, _)| s == &slot.name).map(|(_, m)| m).ok_or_else(|| {
                format!("Bind {} missing implementation for slot {}", bind.name, slot.name)
            })?;
            let sys_id = *self.sys_map.get(sys_name).ok_or_else(|| {
                format!("Sys function {} not found for slot {}", sys_name, slot.name)
            })?;
            let sys = &self.sys_funcs[sys_id as usize];

            let mut proto_read_mask = 0u64;
            let mut proto_write_mask = 0u64;
            if (sys.table_id as usize) < self.tables.len() {
                let table = &self.tables[sys.table_id as usize];
                for col in &slot.read_cols {
                    if let Some(&bit) = table.column_map.get(col) {
                        proto_read_mask |= 1 << bit;
                    }
                }
                for col in &slot.write_cols {
                    if let Some(&bit) = table.column_map.get(col) {
                        proto_write_mask |= 1 << bit;
                    }
                }
            }

            let mask = if let (Some(a), Some(s)) = (arena, src) {
                self.get_or_compute_sys_mask(sys_id, a, s, tokens)
            } else if let Some(m) = *sys.memoized_mask.read().unwrap() {
                m
            } else {
                sys.access_mask
            };

            let s_read = mask.read_mask;
            let s_write = mask.write_mask;
            let violation = (s_read & !proto_read_mask) | (s_write & !proto_write_mask);
            if violation != 0 {
                return Err(format!(
                    "Mask check failed for {} in bind {}: sys access exceeds proto slot declaration",
                    sys_name, bind.name
                ));
            }
        }
        Ok(())
    }

    pub fn compute_sys_mask(
        &self,
        arena: &AstArena,
        src: &str,
        table_id: u32,
        table_param: &str,
        body: List<StmtId>,
    ) -> TableAccessMask {
        let mut mask = TableAccessMask::default();
        if (table_id as usize) >= self.tables.len() {
            return mask;
        }
        let table = &self.tables[table_id as usize];
        let stmts = arena.stmt_slice(body);

        for &stmt_id in stmts {
            self.walk_stmt_for_mask(arena, src, table, table_param, stmt_id, &mut mask);
        }
        mask
    }

    fn walk_stmt_for_mask(
        &self,
        arena: &AstArena,
        src: &str,
        table: &TableDef,
        table_param: &str,
        stmt_id: StmtId,
        mask: &mut TableAccessMask,
    ) {
        match arena.stmts[stmt_id.0 as usize] {
            StmtKind::Assign { target, op, value } => {
                if let Some(col_bit) = self.extract_table_column(arena, src, table_param, target) {
                    mask.write_mask |= 1 << col_bit;
                    if op.is_some() {
                        mask.read_mask |= 1 << col_bit;
                    }
                }
                self.walk_expr_for_mask(arena, src, table, table_param, value, mask);
            }
            StmtKind::Expr(expr_id) => {
                self.walk_expr_for_mask(arena, src, table, table_param, expr_id, mask);
            }
            StmtKind::Scope { body } | StmtKind::Profile { body, .. } => {
                for &s in arena.stmt_slice(body) {
                    self.walk_stmt_for_mask(arena, src, table, table_param, s, mask);
                }
            }
            StmtKind::Loop { var: _, range, where_cond, body } | StmtKind::ParallelLoop { var: _, range, where_cond, body, .. } => {
                self.walk_expr_for_mask(arena, src, table, table_param, range, mask);
                if let Some(wc) = where_cond {
                    self.walk_expr_for_mask(arena, src, table, table_param, wc, mask);
                }
                for &s in arena.stmt_slice(body) {
                    self.walk_stmt_for_mask(arena, src, table, table_param, s, mask);
                }
            }
            _ => {}
        }
    }

    fn walk_expr_for_mask(
        &self,
        arena: &AstArena,
        src: &str,
        table: &TableDef,
        table_param: &str,
        expr_id: ExprId,
        mask: &mut TableAccessMask,
    ) {
        if let Some(col_bit) = self.extract_table_column(arena, src, table_param, expr_id) {
            mask.read_mask |= 1 << col_bit;
            return;
        }

        match arena.exprs[expr_id.0 as usize] {
            ExprKind::Binary(_, lhs, rhs) => {
                self.walk_expr_for_mask(arena, src, table, table_param, lhs, mask);
                self.walk_expr_for_mask(arena, src, table, table_param, rhs, mask);
            }
            ExprKind::Unary(_, sub) | ExprKind::Cast(sub, _) => {
                self.walk_expr_for_mask(arena, src, table, table_param, sub, mask);
            }
            ExprKind::IndexAccess(base, idx) => {
                self.walk_expr_for_mask(arena, src, table, table_param, base, mask);
                self.walk_expr_for_mask(arena, src, table, table_param, idx, mask);
            }
            ExprKind::FieldAccess(base, _) => {
                self.walk_expr_for_mask(arena, src, table, table_param, base, mask);
            }
            ExprKind::OrReturn { expr, error_override } => {
                self.walk_expr_for_mask(arena, src, table, table_param, expr, mask);
                if let Some(oe) = error_override {
                    self.walk_expr_for_mask(arena, src, table, table_param, oe, mask);
                }
            }
            ExprKind::OrElse { expr, fallback } => {
                self.walk_expr_for_mask(arena, src, table, table_param, expr, mask);
                self.walk_expr_for_mask(arena, src, table, table_param, fallback, mask);
            }
            _ => {}
        }
    }

    #[inline(always)]
    pub fn find_field_by_id(&self, sid: u32, field_name: &str) -> (usize, usize) {
        if let Some(sdef) = self.structs.get(sid as usize) {
            if let Some(f) = sdef.get_field(field_name) {
                return (f.offset, f.size);
            }
        }
        (0, 8)
    }

    pub fn find_field(&self, struct_name: Option<&str>, field_name: &str) -> (usize, usize) {
        if let Some(sname) = struct_name {
            if let Some(&sid) = self.struct_map.get(sname) {
                return self.find_field_by_id(sid, field_name);
            }
        }
        if let Some(&(off, sz)) = self.field_map.get(field_name) {
            return (off, sz);
        }
        (0, 8)
    }

    pub fn extract_table_column(
        &self,
        arena: &AstArena,
        src: &str,
        table_param: &str,
        expr_id: ExprId,
    ) -> Option<u8> {
        let mut path = Vec::new();
        let mut curr = expr_id;

        loop {
            match arena.exprs[curr.0 as usize] {
                ExprKind::IndexAccess(base, _) => {
                    curr = base;
                }
                ExprKind::Path(spans) => {
                    let slice = arena.span_slice(spans);
                    if !slice.is_empty() {
                        let first = &src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                        if first == table_param {
                            if slice.len() == 2 {
                                let col = &src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                                if let Some(&bit) = self.table_column_map.get(col) {
                                    return Some(bit);
                                }
                            } else {
                                let mut col_parts = Vec::new();
                                for sp in &slice[1..] {
                                    col_parts.push(&src[sp.0 as usize..sp.0 as usize + sp.1 as usize]);
                                }
                                let col_name = col_parts.join(".");
                                if let Some(&bit) = self.table_column_map.get(&col_name) {
                                    return Some(bit);
                                }
                            }
                        }
                    }
                    break;
                }
                ExprKind::FieldAccess(base, span) => {
                    let field = &src[span.0 as usize..span.0 as usize + span.1 as usize];
                    path.push(field);
                    curr = base;
                }
                ExprKind::Ident(s, l) => {
                    let ident = &src[s as usize..s as usize + l as usize];
                    if ident == table_param {
                        if path.len() == 1 {
                            if let Some(&bit) = self.table_column_map.get(path[0]) {
                                return Some(bit);
                            }
                        } else {
                            path.reverse();
                            let col_name = path.join(".");
                            if let Some(&bit) = self.table_column_map.get(&col_name) {
                                return Some(bit);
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

    pub fn compute_pipeline_batches(
        &self,
        arena: &AstArena,
        src: &str,
        body: List<StmtId>,
    ) -> Vec<PipelineBatch> {
        let mut batches = Vec::new();
        let stmts = arena.stmt_slice(body);

        let mut current_calls = Vec::new();
        let mut current_mask = TableAccessMask::default();

        for &stmt_id in stmts {
            let call_expr = match arena.stmts[stmt_id.0 as usize] {
                StmtKind::Expr(e) => Some(e),
                _ => None,
            };

            let mut sys_info = None;
            if let Some(e) = call_expr {
                let inner_call = match arena.exprs[e.0 as usize] {
                    ExprKind::Call(callee, _) => Some(callee),
                    ExprKind::Spawn(sub) => match arena.exprs[sub.0 as usize] {
                        ExprKind::Call(callee, _) => Some(callee),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some(callee) = inner_call {
                    if let ExprKind::Ident(cs, cl) = arena.exprs[callee.0 as usize] {
                        let cname = &src[cs as usize..cs as usize + cl as usize];
                        if let Some(&sys_id) = self.sys_map.get(cname) {
                            let mask = self.get_or_compute_sys_mask(sys_id, arena, src, None);
                            sys_info = Some(mask);
                        }
                    }
                }
            }

            if let Some(mask) = sys_info {
                if !current_calls.is_empty() && current_mask.conflicts_with(mask) {
                    batches.push(PipelineBatch {
                        call_stmts: std::mem::take(&mut current_calls),
                        read_mask: current_mask.read_mask,
                        write_mask: current_mask.write_mask,
                    });
                    current_mask = TableAccessMask::default();
                }
                current_calls.push(stmt_id);
                current_mask.read_mask |= mask.read_mask;
                current_mask.write_mask |= mask.write_mask;
            } else {
                if !current_calls.is_empty() {
                    batches.push(PipelineBatch {
                        call_stmts: std::mem::take(&mut current_calls),
                        read_mask: current_mask.read_mask,
                        write_mask: current_mask.write_mask,
                    });
                    current_mask = TableAccessMask::default();
                }
                batches.push(PipelineBatch {
                    call_stmts: vec![stmt_id],
                    read_mask: 0,
                    write_mask: 0,
                });
            }
        }

        if !current_calls.is_empty() {
            batches.push(PipelineBatch {
                call_stmts: current_calls,
                read_mask: current_mask.read_mask,
                write_mask: current_mask.write_mask,
            });
        }

        batches
    }

}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
pub enum FlowStatus {
    Fallthrough = 0,
    Returns = 1,
    Diverges = 2,
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum MathIntrinsic {
    Sqrt,
    Min,
    Max,
    Abs,
    Clamp,
    Sin,
    Cos,
    Tan,
    Asin,
    Acos,
    Atan,
    Atan2,
    SinCos,
}

#[inline(always)]
pub fn match_math_intrinsic(name: &str) -> Option<MathIntrinsic> {
    match name {
        "sqrt" => Some(MathIntrinsic::Sqrt),
        "min" => Some(MathIntrinsic::Min),
        "max" => Some(MathIntrinsic::Max),
        "abs" => Some(MathIntrinsic::Abs),
        "clamp" => Some(MathIntrinsic::Clamp),
        "sin" => Some(MathIntrinsic::Sin),
        "cos" => Some(MathIntrinsic::Cos),
        "tan" => Some(MathIntrinsic::Tan),
        "asin" => Some(MathIntrinsic::Asin),
        "acos" => Some(MathIntrinsic::Acos),
        "atan" => Some(MathIntrinsic::Atan),
        "atan2" => Some(MathIntrinsic::Atan2),
        "sincos" => Some(MathIntrinsic::SinCos),
        _ => None,
    }
}

#[inline(always)]
pub fn is_len_intrinsic(name: &str) -> bool {
    name == "len"
}

#[derive(Copy, Clone, PartialEq, Eq, Debug)]
pub enum ReflectIntrinsic {
    TypeName,
    TypeId,
    SizeOf,
    AlignOf,
    FieldCount,
    FieldName,
    FieldOffset,
    FieldType,
    FieldsOf,
    VariantCount,
    VariantName,
    VariantValue,
    ColumnCount,
    ColumnName,
    ColumnSize,
}

#[inline(always)]
pub fn match_reflect_intrinsic(name: &str) -> Option<ReflectIntrinsic> {
    match name {
        "type_name" => Some(ReflectIntrinsic::TypeName),
        "type_id" => Some(ReflectIntrinsic::TypeId),
        "size_of" => Some(ReflectIntrinsic::SizeOf),
        "align_of" => Some(ReflectIntrinsic::AlignOf),
        "field_count" => Some(ReflectIntrinsic::FieldCount),
        "field_name" => Some(ReflectIntrinsic::FieldName),
        "field_offset" => Some(ReflectIntrinsic::FieldOffset),
        "field_type" => Some(ReflectIntrinsic::FieldType),
        "fields_of" => Some(ReflectIntrinsic::FieldsOf),
        "variant_count" => Some(ReflectIntrinsic::VariantCount),
        "variant_name" => Some(ReflectIntrinsic::VariantName),
        "variant_value" => Some(ReflectIntrinsic::VariantValue),
        "column_count" => Some(ReflectIntrinsic::ColumnCount),
        "column_name" => Some(ReflectIntrinsic::ColumnName),
        "column_size" => Some(ReflectIntrinsic::ColumnSize),
        _ => None,
    }
}

#[inline(always)]
pub fn reflect_intrinsic_return_type(intrinsic: ReflectIntrinsic) -> SemType {
    match intrinsic {
        ReflectIntrinsic::TypeName
        | ReflectIntrinsic::FieldName
        | ReflectIntrinsic::VariantName
        | ReflectIntrinsic::ColumnName => SemType::Str,
        ReflectIntrinsic::VariantValue => SemType::I64,
        ReflectIntrinsic::FieldsOf => SemType::FieldRef(0),
        _ => SemType::I32,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FormatSpec {
    Default,                             // %
    Debug,                               // %?
    HexLower,                            // %x
    HexUpper,                            // %X
    Binary,                              // %b
    Float { precision: u8 },             // %.2 or %.2f
    ZeroPad { width: u8, is_hex: bool }, // %04 or %08x
    Align { width: u8, left: bool },     // %<10 or %>10
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum FormatPart {
    Literal(String),
    Placeholder(FormatSpec),
}

pub fn parse_format_parts(s: &str) -> Vec<FormatPart> {
    let bytes = s.as_bytes();
    let mut parts = Vec::new();
    let mut current_lit = String::new();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() && bytes[i + 1] == b'%' {
            current_lit.push('%');
            i += 2;
        } else if bytes[i] == b'%' && i + 1 < bytes.len() && bytes[i + 1] == b'%' {
            current_lit.push('%');
            i += 2;
        } else if bytes[i] == b'%' {
            if !current_lit.is_empty() {
                parts.push(FormatPart::Literal(std::mem::take(&mut current_lit)));
            }
            i += 1;
            let spec = if i < bytes.len() && bytes[i] == b'?' {
                i += 1;
                FormatSpec::Debug
            } else if i < bytes.len() && (bytes[i] == b'x' || bytes[i] == b'X') {
                let is_upper = bytes[i] == b'X';
                i += 1;
                if is_upper { FormatSpec::HexUpper } else { FormatSpec::HexLower }
            } else if i < bytes.len() && bytes[i] == b'b' {
                i += 1;
                FormatSpec::Binary
            } else if i < bytes.len() && bytes[i] == b'.' {
                i += 1;
                let mut prec = 0u8;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    prec = prec.saturating_mul(10).saturating_add(bytes[i] - b'0');
                    i += 1;
                }
                if i < bytes.len() && (bytes[i] == b'f' || bytes[i] == b'F') {
                    i += 1;
                }
                FormatSpec::Float { precision: prec }
            } else if i < bytes.len() && bytes[i] == b'0' {
                i += 1;
                let mut width = 0u8;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    width = width.saturating_mul(10).saturating_add(bytes[i] - b'0');
                    i += 1;
                }
                let mut is_hex = false;
                if i < bytes.len() && (bytes[i] == b'x' || bytes[i] == b'X') {
                    is_hex = true;
                    i += 1;
                }
                FormatSpec::ZeroPad { width, is_hex }
            } else if i < bytes.len() && (bytes[i] == b'<' || bytes[i] == b'>') {
                let left = bytes[i] == b'<';
                i += 1;
                let mut width = 0u8;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    width = width.saturating_mul(10).saturating_add(bytes[i] - b'0');
                    i += 1;
                }
                FormatSpec::Align { width, left }
            } else {
                FormatSpec::Default
            };
            parts.push(FormatPart::Placeholder(spec));
        } else {
            current_lit.push(bytes[i] as char);
            i += 1;
        }
    }
    if !current_lit.is_empty() {
        parts.push(FormatPart::Literal(current_lit));
    }
    parts
}

pub fn format_placeholders(parts: &[FormatPart]) -> Vec<FormatSpec> {
    parts
        .iter()
        .filter_map(|p| match p {
            FormatPart::Placeholder(spec) => Some(*spec),
            FormatPart::Literal(_) => None,
        })
        .collect()
}

pub fn is_runtime_builtin(name: &str) -> bool {
    name.starts_with("neolang_")
        || matches!(
            name,
            "print"
                | "write"
                | "debug"
                | "print_i64"
                | "print_f64"
                | "print_f32"
                | "print_str"
                | "neolang_str_len"
                | "str_len"
                | "neolang_str_byte"
                | "str_byte"
                | "println"
                | "assert_eq"
                | "alloc_bytes"
                | "alloc_slice"
                | "reflect_get"
                | "reflect_set"
                | "reflect_print"
                | "reflect_field_ptr"
                | "clock_cycles"
                | "clock_nanos"
                | "clock_frequency"
                | "timer_overhead"
                | "profile_start"
                | "profile_stop"
                | "profile_dump_summary"
                | "profile_dump_chrome_trace"
                | "profile_dump_flamegraph"
                | "profile_is_active"
                | "profile_enter"
                | "profile_exit"
        )
}

pub fn runtime_builtin_return_type(name: &str) -> SemType {
    if matches!(
        name,
        "neolang_clock_cycles"
            | "clock_cycles"
            | "neolang_clock_nanos"
            | "clock_nanos"
            | "neolang_clock_frequency"
            | "clock_frequency"
            | "neolang_timer_overhead"
            | "timer_overhead"
    ) {
        SemType::I64
    } else if matches!(name, "neolang_profile_is_active" | "profile_is_active") {
        SemType::I32
    } else if name.starts_with("neolang_window_") {
        match name {
            "neolang_window_scale_factor"
            | "neolang_window_width"
            | "neolang_window_height"
            | "neolang_window_scaled_width"
            | "neolang_window_scaled_height"
            | "neolang_window_mouse_x"
            | "neolang_window_mouse_y"
            | "neolang_window_scroll_dx"
            | "neolang_window_scroll_dy"
            | "neolang_window_is_open"
            | "neolang_window_key_down" => SemType::I32,
            "neolang_window_framebuffer" => SemType::Slice(TYPE_U32),
            "neolang_window_destroy"
            | "neolang_window_close"
            | "neolang_window_poll_events"
            | "neolang_window_present"
            | "neolang_window_present_rect"
            | "neolang_window_wait_for_vsync"
            | "neolang_window_clear"
            | "neolang_window_set_pixel"
            | "neolang_window_fill_rect" => SemType::Void,
            _ => SemType::I64,
        }
    } else if name == "neolang_str_len" || name == "str_len" || name == "neolang_str_byte" || name == "str_byte" || name == "reflect_get" || name == "reflect_field_ptr" {
        SemType::I64
    } else if name == "neolang_region_restore" || name == "neolang_table_free" || name == "neolang_fb_fill_rect" {
        SemType::Void
    } else if name == "neolang_table_destroy" {
        SemType::Bool
    } else if name == "neolang_spawn_task" || name == "neolang_region_checkpoint" || name == "neolang_table_create" || name == "neolang_table_spawn" {
        SemType::I64
    } else if name == "neolang_alloc" || name == "neolang_alloc_bytes" || name == "alloc_bytes" {
        SemType::Slice(TYPE_U8)
    } else if name == "neolang_alloc_slice" || name == "alloc_slice" {
        SemType::Slice(TYPE_I32)
    } else {
        SemType::Void
    }
}

#[derive(Default, Clone)]
pub struct FunctionValidator {
    pub vars: Vec<VarInfo>,
    pub errors: Vec<String>,
    pub file_name: Option<String>,
    pub source_map: Option<crate::token::SourceMap>,
    pub current_ret_type: Option<SemType>,
    pub has_debug_calls: bool,
    pub record_symbols: bool,
    pub collected_symbols: Vec<LocalSymbol>,
    pub scope_stack: Vec<u32>,
}

impl FunctionValidator {
    pub fn new() -> Self {
        Self {
            vars: Vec::with_capacity(64),
            errors: Vec::new(),
            file_name: None,
            source_map: None,
            current_ret_type: None,
            has_debug_calls: false,
            record_symbols: false,
            collected_symbols: Vec::new(),
            scope_stack: Vec::new(),
        }
    }

    #[inline]
    pub fn push_symbol(
        &mut self,
        name: impl Into<String>,
        def_span: (u32, u32),
        scope_range: (u32, u32),
        ty: SemType,
        mode: PassMode,
        kind: LocalSymbolKind,
    ) {
        if self.record_symbols {
            self.collected_symbols.push(LocalSymbol {
                name: name.into(),
                def_span,
                scope_range,
                ty,
                mode,
                kind,
            });
        }
    }

    #[inline]
    pub fn current_scope_end(&self, fallback: u32) -> u32 {
        self.scope_stack.last().copied().unwrap_or(fallback)
    }

    pub fn block_end_offset(&self, arena: &AstArena, stmts: List<StmtId>, fallback: u32) -> u32 {
        let slice = arena.stmt_slice(stmts);
        if let Some(&last_s) = slice.last() {
            let sp = self.stmt_span(arena, last_s);
            if sp.1 > 0 {
                sp.0 + sp.1
            } else {
                fallback
            }
        } else {
            fallback
        }
    }

    pub fn block_terminates(&self, arena: &AstArena, stmts: List<StmtId>) -> bool {
        let slice = arena.stmt_slice(stmts);
        for &s in slice {
            if (s.0 as usize) < arena.stmts.len() {
                match arena.stmts[s.0 as usize] {
                    StmtKind::Return(_) | StmtKind::Break | StmtKind::Continue => return true,
                    StmtKind::Expr(e) => {
                        if self.expr_terminates(arena, e) {
                            return true;
                        }
                    }
                    _ => {}
                }
            }
        }
        false
    }

    pub fn expr_terminates(&self, arena: &AstArena, expr_id: ExprId) -> bool {
        if (expr_id.0 as usize) >= arena.exprs.len() {
            return false;
        }
        match arena.exprs[expr_id.0 as usize] {
            ExprKind::If(_, then_b, else_b) => {
                let else_slice = arena.stmt_slice(else_b);
                if else_slice.is_empty() {
                    false
                } else {
                    self.block_terminates(arena, then_b) && self.block_terminates(arena, else_b)
                }
            }
            ExprKind::Match(_, arms) => {
                let arm_slice = arena.match_arm_slice(arms);
                if arm_slice.is_empty() {
                    false
                } else {
                    arm_slice.iter().all(|arm| self.block_terminates(arena, arm.body))
                }
            }
            _ => false,
        }
    }

    pub fn with_file_name(mut self, file_name: impl Into<String>) -> Self {
        self.file_name = Some(file_name.into());
        self
    }

    pub fn with_source_map(mut self, source_map: crate::token::SourceMap) -> Self {
        self.source_map = Some(source_map);
        self
    }

    pub fn push_error_at(&mut self, src: &str, span: (u32, u32), msg: impl Into<String>) {
        let msg = msg.into();
        if span.1 == 0 {
            if !self.errors.contains(&msg) {
                self.errors.push(msg);
            }
            return;
        }
        let diag = crate::diagnostic::Diagnostic::error(&msg, span);
        let default_sm = crate::token::SourceMap::new();
        let sm = self.source_map.as_ref().unwrap_or(&default_sm);
        let formatted = diag.format(src, sm, self.file_name.as_deref());
        if !self.errors.contains(&formatted) {
            self.errors.push(formatted);
        }
    }

    pub fn expr_span(&self, arena: &AstArena, expr_id: ExprId) -> (u32, u32) {
        if (expr_id.0 as usize) >= arena.exprs.len() {
            return (0, 0);
        }
        match arena.exprs[expr_id.0 as usize] {
            ExprKind::Ident(s, l) => (s, l),
            ExprKind::StringLit(s, l) => (s, l),
            ExprKind::FieldAccess(base, field_span) => {
                let base_span = self.expr_span(arena, base);
                if base_span.1 > 0 {
                    let start = base_span.0;
                    let end = field_span.0 + field_span.1;
                    (start, end.saturating_sub(start).max(1))
                } else {
                    field_span
                }
            }
            ExprKind::MethodCall(base, method_span, _) => {
                let base_span = self.expr_span(arena, base);
                if base_span.1 > 0 {
                    let start = base_span.0;
                    let end = method_span.0 + method_span.1;
                    (start, end.saturating_sub(start).max(1))
                } else {
                    method_span
                }
            }
            ExprKind::Binary(_, lhs, rhs) => {
                let l_span = self.expr_span(arena, lhs);
                let r_span = self.expr_span(arena, rhs);
                if l_span.1 > 0 && r_span.1 > 0 {
                    let start = l_span.0.min(r_span.0);
                    let end = (l_span.0 + l_span.1).max(r_span.0 + r_span.1);
                    (start, end.saturating_sub(start).max(1))
                } else if l_span.1 > 0 {
                    l_span
                } else if r_span.1 > 0 {
                    r_span
                } else {
                    (0, 0)
                }
            }
            ExprKind::Unary(_, sub) => self.expr_span(arena, sub),
            ExprKind::Call(callee, args) => {
                let c_span = self.expr_span(arena, callee);
                let arg_slice = arena.expr_slice(args);
                if let Some(&last) = arg_slice.last() {
                    let last_span = self.expr_span(arena, last);
                    if c_span.1 > 0 && last_span.1 > 0 {
                        let start = c_span.0;
                        let end = last_span.0 + last_span.1;
                        (start, end.saturating_sub(start).max(1))
                    } else if c_span.1 > 0 {
                        c_span
                    } else {
                        last_span
                    }
                } else {
                    c_span
                }
            }
            ExprKind::NamedCall(callee, args) => {
                let c_span = self.expr_span(arena, callee);
                let arg_slice = arena.named_arg_slice(args);
                if let Some(last) = arg_slice.last() {
                    let last_span = if last.name.1 > 0 && self.expr_span(arena, last.value).1 == 0 {
                        last.name
                    } else {
                        self.expr_span(arena, last.value)
                    };
                    if c_span.1 > 0 && last_span.1 > 0 {
                        let start = c_span.0;
                        let end = last_span.0 + last_span.1;
                        (start, end.saturating_sub(start).max(1))
                    } else if c_span.1 > 0 {
                        c_span
                    } else {
                        last_span
                    }
                } else {
                    c_span
                }
            }
            ExprKind::IndexAccess(base, idx) => {
                let b_span = self.expr_span(arena, base);
                let i_span = self.expr_span(arena, idx);
                if b_span.1 > 0 && i_span.1 > 0 {
                    let start = b_span.0;
                    let end = i_span.0 + i_span.1;
                    (start, end.saturating_sub(start).max(1))
                } else if b_span.1 > 0 {
                    b_span
                } else {
                    i_span
                }
            }
            ExprKind::Path(spans) => {
                let slice = arena.span_slice(spans);
                if let (Some(first), Some(last)) = (slice.first(), slice.last()) {
                    let start = first.0;
                    let end = last.0 + last.1;
                    (start, end.saturating_sub(start).max(1))
                } else {
                    (0, 0)
                }
            }
            ExprKind::Cast(sub, _) => self.expr_span(arena, sub),
            ExprKind::OrReturn { expr, error_override } => {
                let start = self.expr_span(arena, expr);
                if let Some(err_e) = error_override {
                    let end = self.expr_span(arena, err_e);
                    (start.0, (end.0 + end.1).saturating_sub(start.0))
                } else {
                    start
                }
            }
            ExprKind::OrElse { expr, fallback } => {
                let start = self.expr_span(arena, expr);
                let end = self.expr_span(arena, fallback);
                (start.0, (end.0 + end.1).saturating_sub(start.0))
            }
            ExprKind::GenericInst(base, _) => self.expr_span(arena, base),
            ExprKind::Spawn(sub) => self.expr_span(arena, sub),
            ExprKind::If(cond, then_body, else_body) => {
                let c_span = self.expr_span(arena, cond);
                let target_body = if !else_body.is_empty() { else_body } else { then_body };
                let b_slice = arena.stmt_slice(target_body);
                let b_end = if let Some(&last_b) = b_slice.last() {
                    let sp = self.stmt_span(arena, last_b);
                    sp.0 + sp.1
                } else {
                    c_span.0 + c_span.1
                };
                (c_span.0, b_end.saturating_sub(c_span.0).max(c_span.1))
            }
            ExprKind::IfLet(pat, _expr, then_body, else_body) => {
                let p_span = self.pattern_span(arena, pat);
                let target_body = if !else_body.is_empty() { else_body } else { then_body };
                let b_slice = arena.stmt_slice(target_body);
                let b_end = if let Some(&last_b) = b_slice.last() {
                    let sp = self.stmt_span(arena, last_b);
                    sp.0 + sp.1
                } else {
                    p_span.0 + p_span.1
                };
                (p_span.0, b_end.saturating_sub(p_span.0).max(p_span.1))
            }
            ExprKind::Match(expr, arms) => {
                let e_span = self.expr_span(arena, expr);
                let a_slice = arena.match_arm_slice(arms);
                let a_end = if let Some(last_arm) = a_slice.last() {
                    let b_slice = arena.stmt_slice(last_arm.body);
                    if let Some(&last_b) = b_slice.last() {
                        let sp = self.stmt_span(arena, last_b);
                        sp.0 + sp.1
                    } else {
                        e_span.0 + e_span.1
                    }
                } else {
                    e_span.0 + e_span.1
                };
                (e_span.0, a_end.saturating_sub(e_span.0).max(e_span.1))
            }
            ExprKind::IntLit(_) | ExprKind::FloatLit(_) | ExprKind::BoolLit(_) => (0, 0),
        }
    }

    pub fn pattern_span(&self, arena: &AstArena, pat_id: PatternId) -> (u32, u32) {
        if (pat_id.0 as usize) >= arena.patterns.len() {
            return (0, 0);
        }
        match arena.patterns[pat_id.0 as usize] {
            PatternKind::Wildcard => (0, 0),
            PatternKind::LitInt(_) | PatternKind::LitBool(_) | PatternKind::Range(_, _) => (0, 0),
            PatternKind::LitString(s, l) => (s, l),
            PatternKind::Ident(span) => span,
            PatternKind::Path(s1, s2) => {
                let start = s1.0;
                let end = s2.0 + s2.1;
                (start, end.saturating_sub(start).max(1))
            }
            PatternKind::TupleOrCall(span, _) => span,
            PatternKind::Typed(span, _) => span,
            PatternKind::Or(sub_pats) => {
                let slice = arena.pattern_slice(sub_pats);
                if let (Some(&first), Some(&last)) = (slice.first(), slice.last()) {
                    let s1 = self.pattern_span(arena, first);
                    let s2 = self.pattern_span(arena, last);
                    if s1.1 > 0 && s2.1 > 0 {
                        let start = s1.0.min(s2.0);
                        let end = (s1.0 + s1.1).max(s2.0 + s2.1);
                        (start, end.saturating_sub(start).max(1))
                    } else if s1.1 > 0 {
                        s1
                    } else {
                        s2
                    }
                } else {
                    (0, 0)
                }
            }
        }
    }

    pub fn stmt_span(&self, arena: &AstArena, stmt_id: StmtId) -> (u32, u32) {
        if (stmt_id.0 as usize) >= arena.stmts.len() {
            return (0, 0);
        }
        match arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { name, init, .. } => {
                if let Some(ie) = init {
                    let ispan = self.expr_span(arena, ie);
                    if ispan.1 > 0 {
                        let end = ispan.0 + ispan.1;
                        (name.0, end.saturating_sub(name.0).max(name.1))
                    } else {
                        name
                    }
                } else {
                    name
                }
            }
            StmtKind::Assign { target, value, .. } => {
                let tspan = self.expr_span(arena, target);
                let vspan = self.expr_span(arena, value);
                if tspan.1 > 0 && vspan.1 > 0 {
                    let start = tspan.0;
                    let end = vspan.0 + vspan.1;
                    (start, end.saturating_sub(start).max(1))
                } else if tspan.1 > 0 {
                    tspan
                } else {
                    vspan
                }
            }
            StmtKind::Expr(e) => self.expr_span(arena, e),
            StmtKind::Return(expr_list) => {
                let slice = arena.expr_slice(expr_list);
                if let (Some(&first), Some(&last)) = (slice.first(), slice.last()) {
                    let sp1 = self.expr_span(arena, first);
                    let sp2 = self.expr_span(arena, last);
                    (sp1.0, (sp2.0 + sp2.1).saturating_sub(sp1.0).max(1))
                } else {
                    (0, 0)
                }
            }
            StmtKind::MultiAssign { values, .. } => {
                let slice = arena.expr_slice(values);
                if let (Some(&first), Some(&last)) = (slice.first(), slice.last()) {
                    let sp1 = self.expr_span(arena, first);
                    let sp2 = self.expr_span(arena, last);
                    (sp1.0, (sp2.0 + sp2.1).saturating_sub(sp1.0).max(1))
                } else {
                    (0, 0)
                }
            }
            StmtKind::Loop { var, range, body, .. } | StmtKind::ParallelLoop { var, range, body, .. } => {
                let rspan = self.expr_span(arena, range);
                let body_slice = arena.stmt_slice(body);
                let body_end = if let Some(&last_b) = body_slice.last() {
                    let sp = self.stmt_span(arena, last_b);
                    sp.0 + sp.1
                } else if rspan.1 > 0 {
                    rspan.0 + rspan.1
                } else {
                    var.0 + var.1
                };
                (var.0, body_end.saturating_sub(var.0).max(var.1))
            }
            StmtKind::Scope { body } => {
                let slice = arena.stmt_slice(body);
                if let (Some(&first), Some(&last)) = (slice.first(), slice.last()) {
                    let f_sp = self.stmt_span(arena, first);
                    let l_sp = self.stmt_span(arena, last);
                    (f_sp.0, (l_sp.0 + l_sp.1).saturating_sub(f_sp.0).max(1))
                } else {
                    (0, 0)
                }
            }
            StmtKind::Parallel { body } => {
                let slice = arena.stmt_slice(body);
                if let (Some(&first), Some(&last)) = (slice.first(), slice.last()) {
                    let f_sp = self.stmt_span(arena, first);
                    let l_sp = self.stmt_span(arena, last);
                    (f_sp.0, (l_sp.0 + l_sp.1).saturating_sub(f_sp.0).max(1))
                } else {
                    (0, 0)
                }
            }
            StmtKind::With { target, body, .. } => {
                let t_sp = self.expr_span(arena, target);
                let slice = arena.stmt_slice(body);
                let b_end = if let Some(&last) = slice.last() {
                    let sp = self.stmt_span(arena, last);
                    sp.0 + sp.1
                } else {
                    t_sp.0 + t_sp.1
                };
                (t_sp.0, b_end.saturating_sub(t_sp.0).max(t_sp.1))
            }
            StmtKind::Defer(e) => self.expr_span(arena, e),
            StmtKind::Profile { name, body } => {
                let slice = arena.stmt_slice(body);
                let b_end = if let Some(&last) = slice.last() {
                    let sp = self.stmt_span(arena, last);
                    sp.0 + sp.1
                } else {
                    name.0 + name.1
                };
                if name.1 > 0 {
                    (name.0, b_end.saturating_sub(name.0).max(name.1))
                } else {
                    (0, 0)
                }
            }
            _ => (0, 0),
        }
    }

    pub fn validate_printable_type(
        &mut self,
        sema: &Sema,
        src: &str,
        span: (u32, u32),
        ty: SemType,
        fn_name: &str,
    ) -> bool {
        match ty {
            SemType::Str
            | SemType::Bool
            | SemType::I8
            | SemType::I16
            | SemType::I32
            | SemType::I64
            | SemType::U8
            | SemType::U16
            | SemType::U32
            | SemType::U64
            | SemType::F32
            | SemType::F64
            | SemType::Flags(_) => true,
            SemType::Struct(sid) => {
                let sname = sema
                    .structs
                    .get(sid as usize)
                    .map(|s| s.name.as_str())
                    .unwrap_or("struct");
                self.push_error_at(
                    src,
                    span,
                    format!(
                        "Cannot print struct '{}' with '{}'. Use 'debug()' to inspect complex types, or format with '%?'.",
                        sname, fn_name
                    ),
                );
                false
            }
            SemType::Slice(elem_id) => {
                let elem_name = sema
                    .types
                    .get(elem_id as usize)
                    .map(|&t| sema.type_display_name(t))
                    .unwrap_or_else(|| "element".into());
                self.push_error_at(
                    src,
                    span,
                    format!(
                        "Cannot print slice '[{}]' with '{}'. Use 'debug()' to inspect slices, or loop over its elements.",
                        elem_name, fn_name
                    ),
                );
                false
            }
            SemType::Enum(eid) => {
                let ename = sema
                    .enums
                    .get(eid as usize)
                    .map(|e| e.name.as_str())
                    .unwrap_or("enum");
                self.push_error_at(
                    src,
                    span,
                    format!(
                        "Cannot print enum '{}' with '{}'. Use 'debug()' to inspect enum variants, or match on variants.",
                        ename, fn_name
                    ),
                );
                false
            }
            SemType::Table(tid) => {
                let tname = sema
                    .tables
                    .get(tid as usize)
                    .map(|t| t.name.as_str())
                    .unwrap_or("table");
                self.push_error_at(
                    src,
                    span,
                    format!(
                        "Cannot print table '{}' with '{}'. Use 'debug()' to inspect tables.",
                        tname, fn_name
                    ),
                );
                false
            }
            SemType::Handle(_) => {
                self.push_error_at(
                    src,
                    span,
                    format!(
                        "Cannot print entity handle with '{}'. Use 'debug()' to inspect handles.",
                        fn_name
                    ),
                );
                false
            }
            SemType::View(vid) => {
                let vname = sema
                    .views
                    .get(vid as usize)
                    .map(|v| v.name.as_str())
                    .unwrap_or("view");
                self.push_error_at(
                    src,
                    span,
                    format!(
                        "Cannot print view '{}' with '{}'. Use 'debug()' to inspect views.",
                        vname, fn_name
                    ),
                );
                false
            }
            SemType::Void => {
                self.push_error_at(src, span, "Cannot print void expression.".to_string());
                false
            }
            SemType::Error => false,
            SemType::FieldRef(_) => {
                self.push_error_at(
                    src,
                    span,
                    "Internal field reference cannot be printed.".to_string(),
                );
                false
            }
            SemType::Multi(_) => {
                self.push_error_at(
                    src,
                    span,
                    "Cannot print multiple return values directly. Unpack them into variables first.".to_string(),
                );
                false
            }
        }
    }

    pub fn validate_format_arg(
        &mut self,
        sema: &Sema,
        src: &str,
        span: (u32, u32),
        ty: SemType,
        spec: FormatSpec,
    ) -> bool {
        match spec {
            FormatSpec::Debug => {
                self.has_debug_calls = true;
                if ty == SemType::Void {
                    self.push_error_at(src, span, "Cannot debug void expression.".to_string());
                    false
                } else {
                    true
                }
            }
            FormatSpec::HexLower | FormatSpec::HexUpper | FormatSpec::Binary => {
                if ty.is_integer() || matches!(ty, SemType::Flags(_)) {
                    true
                } else {
                    let spec_name = match spec {
                        FormatSpec::HexLower => "x",
                        FormatSpec::HexUpper => "X",
                        FormatSpec::Binary => "b",
                        _ => "",
                    };
                    self.push_error_at(
                        src,
                        span,
                        format!(
                            "Format specifier '%{}' requires an integer or flags type, found '{}'",
                            spec_name,
                            sema.type_display_name(ty)
                        ),
                    );
                    false
                }
            }
            FormatSpec::Float { .. } => {
                if ty.is_float() {
                    true
                } else {
                    self.push_error_at(
                        src,
                        span,
                        format!(
                            "Float precision modifier requires a float type, found '{}'",
                            sema.type_display_name(ty)
                        ),
                    );
                    false
                }
            }
            FormatSpec::ZeroPad { .. } => {
                if ty.is_integer() || matches!(ty, SemType::Flags(_)) {
                    true
                } else {
                    self.push_error_at(
                        src,
                        span,
                        format!(
                            "Zero-padding specifier requires an integer type, found '{}'",
                            sema.type_display_name(ty)
                        ),
                    );
                    false
                }
            }
            FormatSpec::Align { .. } => self.validate_printable_type(sema, src, span, ty, "print"),
            FormatSpec::Default => match ty {
                SemType::Struct(sid) => {
                    let sname = sema
                        .structs
                        .get(sid as usize)
                        .map(|s| s.name.as_str())
                        .unwrap_or("struct");
                    self.push_error_at(
                        src,
                        span,
                        format!(
                            "Cannot format struct '{}' with '%'. Use '%?' to format complex data structures.",
                            sname
                        ),
                    );
                    false
                }
                SemType::Slice(_) => {
                    self.push_error_at(
                        src,
                        span,
                        "Cannot format slice with '%'. Use '%?' to format complex data structures."
                            .to_string(),
                    );
                    false
                }
                SemType::Enum(eid) => {
                    let ename = sema
                        .enums
                        .get(eid as usize)
                        .map(|e| e.name.as_str())
                        .unwrap_or("enum");
                    self.push_error_at(
                        src,
                        span,
                        format!(
                            "Cannot format enum '{}' with '%'. Use '%?' to format complex data structures.",
                            ename
                        ),
                    );
                    false
                }
                SemType::Table(tid) => {
                    let tname = sema
                        .tables
                        .get(tid as usize)
                        .map(|t| t.name.as_str())
                        .unwrap_or("table");
                    self.push_error_at(
                        src,
                        span,
                        format!(
                            "Cannot format table '{}' with '%'. Use '%?' to format complex data structures.",
                            tname
                        ),
                    );
                    false
                }
                _ => self.validate_printable_type(sema, src, span, ty, "print"),
            },
        }
    }

    pub fn check_borrow_move(&mut self, src: &str, var_idx: usize) -> Result<(), String> {
        if var_idx >= self.vars.len() {
            return Ok(());
        }
        let var = &mut self.vars[var_idx];
        if var.state == VarState::Moved {
            let vname = &src[var.span.0 as usize..var.span.0 as usize + var.span.1 as usize];
            return Err(format!("Use of moved value: {}", vname));
        }
        if var.state == VarState::ConditionallyMoved {
            let vname = &src[var.span.0 as usize..var.span.0 as usize + var.span.1 as usize];
            return Err(format!("Use of conditionally moved value: {}", vname));
        }
        if var.borrow_count > 0 {
            let vname = &src[var.span.0 as usize..var.span.0 as usize + var.span.1 as usize];
            return Err(format!("Cannot move borrowed value: {}", vname));
        }
        var.state = VarState::Moved;
        Ok(())
    }

    pub fn check_borrow_mut(&mut self, src: &str, var_idx: usize) -> Result<(), String> {
        if var_idx >= self.vars.len() {
            return Ok(());
        }
        let var = &mut self.vars[var_idx];
        if var.state == VarState::Moved {
            let vname = &src[var.span.0 as usize..var.span.0 as usize + var.span.1 as usize];
            return Err(format!("Use of moved value: {}", vname));
        }
        if var.state == VarState::ConditionallyMoved {
            let vname = &src[var.span.0 as usize..var.span.0 as usize + var.span.1 as usize];
            return Err(format!("Use of conditionally moved value: {}", vname));
        }
        if var.borrow_count > 0 {
            let vname = &src[var.span.0 as usize..var.span.0 as usize + var.span.1 as usize];
            return Err(format!("Cannot borrow {} as mutable while already borrowed", vname));
        }
        var.borrow_count += 1;
        Ok(())
    }

    pub fn check_suspension_safety(&self, src: &str) -> Result<(), String> {
        for v in &self.vars {
            if v.borrow_count > 0 {
                let vname = &src[v.span.0 as usize..v.span.0 as usize + v.span.1 as usize];
                return Err(format!("Active borrow of {} cannot cross suspension point", vname));
            }
        }
        Ok(())
    }

    #[inline(always)]
    pub fn find_var(&self, src: &str, name: &str) -> Option<usize> {
        let nbytes = name.as_bytes();
        let nhash = hash_name(nbytes);
        let nlen = name.len() as u32;
        let sbytes = src.as_bytes();
        self.vars.iter().rposition(|v| {
            v.name_hash == nhash && v.span.1 == nlen && &sbytes[v.span.0 as usize..(v.span.0 + nlen) as usize] == nbytes
        })
    }

    fn resolve_path_from_var(
        &mut self,
        sema: &Sema,
        src: &str,
        var_idx: usize,
        slice: &[(u32, u32)],
        var_name: &str,
    ) -> SemType {
        let mut curr_ty = self.vars[var_idx].ty;
        let mut i = 1;
        while i < slice.len() {
            if let SemType::Struct(sid) = curr_ty {
                let fname = &src[slice[i].0 as usize..slice[i].0 as usize + slice[i].1 as usize];
                let sdef = &sema.structs[sid as usize];
                if let Some(f) = sdef.get_field(fname) {
                    curr_ty = f.ty;
                    i += 1;
                } else {
                    self.push_error_at(src, slice[i], format!("Struct '{}' has no field '{}'", sdef.name, fname));
                    return SemType::Error;
                }
            } else {
                break;
            }
        }
        if i < slice.len() {
            if let SemType::Table(tid) = curr_ty {
                let tdef = &sema.tables[tid as usize];
                let remaining = &slice[i..];
                if remaining.len() == 1 {
                    let col_name = &src[remaining[0].0 as usize..remaining[0].0 as usize + remaining[0].1 as usize];
                    if col_name == "rows" || col_name == "count" || col_name == "capacity" || col_name == "len" {
                        return SemType::I32;
                    }
                }
                if let Some(col) = tdef.find_column_by_spans(src, remaining) {
                    let elem_id = sema.type_id_of(col.ty);
                    return SemType::Slice(elem_id);
                } else if let Some(sid) = tdef.find_struct_column_by_spans(src, remaining) {
                    let elem_id = sema.type_id_of(SemType::Struct(sid));
                    return SemType::Slice(elem_id);
                } else if remaining.len() > 1 {
                    let last_sp = remaining.last().unwrap();
                    let last = &src[last_sp.0 as usize..last_sp.0 as usize + last_sp.1 as usize];
                    if (last == "len" || last == "ptr")
                        && tdef.find_column_by_spans(src, &remaining[..remaining.len() - 1]).is_some()
                    {
                        return if last == "len" { SemType::I32 } else { SemType::I64 };
                    }
                }
                let bad_name = &src[remaining[0].0 as usize..remaining[0].0 as usize + remaining[0].1 as usize];
                self.push_error_at(src, slice[i], format!("Table '{}' has no column '{}'", tdef.name, bad_name));
                return SemType::Error;
            } else if let SemType::View(vid) = curr_ty {
                let vdef = &sema.views[vid as usize];
                let remaining = &slice[i..];
                if remaining.len() == 1 {
                    let col_name = &src[remaining[0].0 as usize..remaining[0].0 as usize + remaining[0].1 as usize];
                    if col_name == "rows" || col_name == "count" || col_name == "capacity" || col_name == "len" {
                        return SemType::I32;
                    }
                }
                if let Some(fty) = sema.resolve_view_field_path(vdef, src, remaining) {
                    let elem_id = sema.type_id_of(fty);
                    return SemType::Slice(elem_id);
                } else if remaining.len() > 1 {
                    let last_sp = remaining.last().unwrap();
                    let last = &src[last_sp.0 as usize..last_sp.0 as usize + last_sp.1 as usize];
                    if (last == "len" || last == "ptr")
                        && sema.resolve_view_field_path(vdef, src, &remaining[..remaining.len() - 1]).is_some()
                    {
                        return if last == "len" { SemType::I32 } else { SemType::I64 };
                    }
                }
                let bad_name = &src[remaining[0].0 as usize..remaining[0].0 as usize + remaining[0].1 as usize];
                self.push_error_at(src, slice[i], format!("View '{}' has no field '{}'", vdef.name, bad_name));
                return SemType::Error;
            } else if let SemType::Slice(_) = curr_ty {
                let fname = &src[slice[i].0 as usize..slice[i].0 as usize + slice[i].1 as usize];
                if fname == "ptr" {
                    return SemType::I64;
                } else if fname == "len" {
                    return SemType::I32;
                } else {
                    self.push_error_at(src, slice[i], format!("Cannot access field '{}' on slice", fname));
                    return SemType::Error;
                }
            } else {
                let fname = &src[slice[i].0 as usize..slice[i].0 as usize + slice[i].1 as usize];
                self.push_error_at(src, slice[i], format!("Cannot access field '{}' on variable '{}' of type {:?}", fname, var_name, curr_ty));
                return SemType::Error;
            }
        } else {
            curr_ty
        }
    }

    fn is_place_expr(&self, arena: &AstArena, expr_id: ExprId) -> bool {
        let mut curr = expr_id;
        loop {
            if (curr.0 as usize) >= arena.exprs.len() {
                return false;
            }
            match arena.exprs[curr.0 as usize] {
                ExprKind::Ident(..) | ExprKind::Path(..) => return true,
                ExprKind::FieldAccess(base, _) | ExprKind::IndexAccess(base, _) => curr = base,
                _ => return false,
            }
        }
    }

    fn get_expr_root_ident<'a>(&self, arena: &AstArena, src: &'a str, expr_id: ExprId) -> Option<&'a str> {
        let mut curr = expr_id;
        loop {
            if (curr.0 as usize) >= arena.exprs.len() {
                return None;
            }
            match arena.exprs[curr.0 as usize] {
                ExprKind::Ident(s, l) => return Some(&src[s as usize..s as usize + l as usize]),
                ExprKind::FieldAccess(base, _) => curr = base,
                ExprKind::IndexAccess(base, _) => curr = base,
                _ => return None,
            }
        }
    }

    fn get_scope_root_ident<'a>(&self, arena: &AstArena, src: &'a str, expr_id: ExprId) -> Option<&'a str> {
        let mut curr = expr_id;
        loop {
            if (curr.0 as usize) >= arena.exprs.len() {
                return None;
            }
            match arena.exprs[curr.0 as usize] {
                ExprKind::Ident(s, l) => return Some(&src[s as usize..s as usize + l as usize]),
                ExprKind::FieldAccess(base, _) => curr = base,
                ExprKind::IndexAccess(base, _) => curr = base,
                ExprKind::MethodCall(base, _, _) => curr = base,
                _ => return None,
            }
        }
    }

    fn extract_scope_info<'a>(&self, arena: &AstArena, src: &'a str, expr_id: ExprId) -> (Option<ExprId>, Option<&'a str>) {
        if (expr_id.0 as usize) >= arena.exprs.len() {
            return (None, None);
        }
        match arena.exprs[expr_id.0 as usize] {
            ExprKind::MethodCall(base, mspan, _) => {
                let mname = &src[mspan.0 as usize..mspan.0 as usize + mspan.1 as usize];
                let mut curr_base = base;
                let mut enter_method = mname;
                while (curr_base.0 as usize) < arena.exprs.len() {
                    match arena.exprs[curr_base.0 as usize] {
                        ExprKind::MethodCall(inner_base, inner_span, _) => {
                            enter_method = &src[inner_span.0 as usize..inner_span.0 as usize + inner_span.1 as usize];
                            curr_base = inner_base;
                        }
                        _ => break,
                    }
                }
                (Some(curr_base), Some(enter_method))
            }
            ExprKind::Call(callee, _) => {
                if (callee.0 as usize) < arena.exprs.len() {
                    if let ExprKind::Ident(s, l) = arena.exprs[callee.0 as usize] {
                        let fname = &src[s as usize..s as usize + l as usize];
                        return (None, Some(fname));
                    }
                }
                (None, None)
            }
            ExprKind::Ident(..) => (Some(expr_id), None),
            _ => (None, None),
        }
    }

    fn expr_references_ident(&self, arena: &AstArena, src: &str, expr_id: ExprId, target: &str) -> bool {
        let mut stack = [ExprId(0); 32];
        let mut top = 1;
        stack[0] = expr_id;
        while top > 0 {
            top -= 1;
            let curr = stack[top];
            if (curr.0 as usize) >= arena.exprs.len() {
                continue;
            }
            match arena.exprs[curr.0 as usize] {
                ExprKind::Ident(s, l) => {
                    if &src[s as usize..s as usize + l as usize] == target {
                        return true;
                    }
                }
                ExprKind::Path(path) => {
                    for &(s, l) in arena.span_slice(path) {
                        if &src[s as usize..s as usize + l as usize] == target {
                            return true;
                        }
                    }
                }
                ExprKind::FieldAccess(base, _) | ExprKind::Unary(_, base) | ExprKind::Cast(base, _) => {
                    if top < stack.len() {
                        stack[top] = base;
                        top += 1;
                    }
                }
                ExprKind::OrReturn { expr, error_override } => {
                    if top < stack.len() {
                        stack[top] = expr;
                        top += 1;
                    }
                    if let Some(oe) = error_override {
                        if top < stack.len() {
                            stack[top] = oe;
                            top += 1;
                        }
                    }
                }
                ExprKind::OrElse { expr, fallback } => {
                    if top + 1 < stack.len() {
                        stack[top] = expr;
                        stack[top + 1] = fallback;
                        top += 2;
                    }
                }
                ExprKind::IndexAccess(base, idx) => {
                    if top + 1 < stack.len() {
                        stack[top] = base;
                        stack[top + 1] = idx;
                        top += 2;
                    }
                }
                ExprKind::Binary(_, lhs, rhs) => {
                    if top + 1 < stack.len() {
                        stack[top] = lhs;
                        stack[top + 1] = rhs;
                        top += 2;
                    }
                }
                ExprKind::Call(callee, args) => {
                    if top < stack.len() {
                        stack[top] = callee;
                        top += 1;
                    }
                    for &a in arena.expr_slice(args) {
                        if top < stack.len() {
                            stack[top] = a;
                            top += 1;
                        }
                    }
                }
                ExprKind::NamedCall(callee, args) => {
                    if top < stack.len() {
                        stack[top] = callee;
                        top += 1;
                    }
                    for na in arena.named_arg_slice(args) {
                        if top < stack.len() {
                            stack[top] = na.value;
                            top += 1;
                        }
                    }
                }
                ExprKind::MethodCall(base, _, args) => {
                    if top < stack.len() {
                        stack[top] = base;
                        top += 1;
                    }
                    for &a in arena.expr_slice(args) {
                        if top < stack.len() {
                            stack[top] = a;
                            top += 1;
                        }
                    }
                }
                ExprKind::GenericInst(base, _) => {
                    if top < stack.len() {
                        stack[top] = base;
                        top += 1;
                    }
                }
                _ => {}
            }
        }
        false
    }

    fn get_enum_id(&self, sema: &Sema, arena: &AstArena, src: &str, expr_id: ExprId) -> Option<u32> {
        if (expr_id.0 as usize) >= arena.exprs.len() {
            return None;
        }
        match arena.exprs[expr_id.0 as usize] {
            ExprKind::Ident(s, l) => {
                let name = &src[s as usize..s as usize + l as usize];
                if name == "Result" {
                    if let Some(ret_ty) = self.current_ret_type {
                        if let SemType::Enum(ret_eid) = ret_ty {
                            if (ret_eid as usize) < sema.enums.len() && sema.enums[ret_eid as usize].name.starts_with("Result[") {
                                return Some(ret_eid);
                            }
                        }
                    }
                }
                if name == "Option" {
                    if let Some(ret_ty) = self.current_ret_type {
                        if let SemType::Enum(ret_eid) = ret_ty {
                            if (ret_eid as usize) < sema.enums.len() && sema.enums[ret_eid as usize].name.starts_with("Option[") {
                                return Some(ret_eid);
                            }
                        }
                    }
                }
                sema.enum_map.get(name).copied()
            }
            ExprKind::Path(spans) => {
                let slice = arena.span_slice(spans);
                if let Some(first) = slice.first() {
                    let name = &src[first.0 as usize..first.0 as usize + first.1 as usize];
                    if name == "Result" {
                        if let Some(ret_ty) = self.current_ret_type {
                            if let SemType::Enum(ret_eid) = ret_ty {
                                if (ret_eid as usize) < sema.enums.len() && sema.enums[ret_eid as usize].name.starts_with("Result[") {
                                    return Some(ret_eid);
                                }
                            }
                        }
                    }
                    if name == "Option" {
                        if let Some(ret_ty) = self.current_ret_type {
                            if let SemType::Enum(ret_eid) = ret_ty {
                                if (ret_eid as usize) < sema.enums.len() && sema.enums[ret_eid as usize].name.starts_with("Option[") {
                                    return Some(ret_eid);
                                }
                            }
                        }
                    }
                    sema.enum_map.get(name).copied()
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn get_flags_id(&self, sema: &Sema, arena: &AstArena, src: &str, expr_id: ExprId) -> Option<u32> {
        if (expr_id.0 as usize) >= arena.exprs.len() {
            return None;
        }
        match arena.exprs[expr_id.0 as usize] {
            ExprKind::Ident(s, l) => {
                let name = &src[s as usize..s as usize + l as usize];
                sema.flag_map.get(name).copied()
            }
            ExprKind::Path(spans) => {
                let slice = arena.span_slice(spans);
                if let Some(first) = slice.first() {
                    let name = &src[first.0 as usize..first.0 as usize + first.1 as usize];
                    sema.flag_map.get(name).copied()
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn types_compatible(&self, sema: &Sema, actual: SemType, expected: SemType) -> bool {
        if actual == expected || actual == SemType::Error || expected == SemType::Error {
            return true;
        }
        if actual.can_implicitly_widen_to(expected, sema) {
            return true;
        }
        if matches!(expected, SemType::Slice(_)) {
            if let SemType::Struct(sid) = actual {
                if (sid as usize) < sema.structs.len() {
                    let sdef = &sema.structs[sid as usize];
                    if sdef.fields.len() == 2 && (sdef.fields[0].name.as_ref() == "ptr" || sdef.name.contains("Slice")) {
                        return true;
                    }
                }
            }
        }
        if matches!(actual, SemType::Struct(_)) && expected == SemType::I64 {
            return true;
        }
        if matches!(expected, SemType::Table(_)) {
            if let SemType::Struct(sid) = actual {
                if (sid as usize) < sema.structs.len() {
                    let sdef = &sema.structs[sid as usize];
                    if sdef.name.contains("Table") || sdef.name.contains("Mock") {
                        return true;
                    }
                }
            }
        }
        if let SemType::View(vid) = expected {
            if let SemType::Table(tid) = actual {
                if (vid as usize) < sema.views.len() && (tid as usize) < sema.tables.len() {
                    let vdef = &sema.views[vid as usize];
                    let tdef = &sema.tables[tid as usize];
                    if sema.table_matches_view(tdef, vdef) {
                        return true;
                    }
                }
            }
        }
        if let (SemType::Enum(e1), SemType::Enum(e2)) = (actual, expected) {
            if (e1 as usize) < sema.enums.len() && (e2 as usize) < sema.enums.len() {
                let edef1 = &sema.enums[e1 as usize];
                let edef2 = &sema.enums[e2 as usize];
                if (edef1.name == "Result" || edef1.name.starts_with("Result["))
                    && (edef2.name == "Result" || edef2.name.starts_with("Result["))
                {
                    if edef1.name == "Result" || edef2.name == "Result" {
                        return true;
                    }
                    let ok1 = edef1.variant_map.get("Ok").and_then(|&i| edef1.variants.get(i as usize)).and_then(|v| v.payload_types.first().copied());
                    let ok2 = edef2.variant_map.get("Ok").and_then(|&i| edef2.variants.get(i as usize)).and_then(|v| v.payload_types.first().copied());
                    let err1 = edef1.variant_map.get("Err").and_then(|&i| edef1.variants.get(i as usize)).and_then(|v| v.payload_types.first().copied());
                    let err2 = edef2.variant_map.get("Err").and_then(|&i| edef2.variants.get(i as usize)).and_then(|v| v.payload_types.first().copied());

                    let ok_compat = match (ok1, ok2) {
                        (Some(t1), Some(t2)) => self.types_compatible(sema, t1, t2),
                        _ => true,
                    };
                    let err_compat = match (err1, err2) {
                        (Some(t1), Some(t2)) => self.types_compatible(sema, t1, t2),
                        _ => true,
                    };
                    if ok_compat && err_compat {
                        return true;
                    }
                }
            }
        }
        false
    }

    fn common_branch_type(&self, sema: &Sema, a: SemType, b: SemType) -> Option<SemType> {
        if a == b {
            return Some(a);
        }
        if a == SemType::Error || b == SemType::Error {
            return Some(SemType::Error);
        }
        if a.can_implicitly_widen_to(b, sema) {
            return Some(b);
        }
        if b.can_implicitly_widen_to(a, sema) {
            return Some(a);
        }
        if self.types_compatible(sema, a, b) {
            return Some(b);
        }
        if self.types_compatible(sema, b, a) {
            return Some(a);
        }
        None
    }

    fn block_tail_literal_expr(arena: &AstArena, stmts: List<StmtId>) -> Option<ExprId> {
        let stmt_slice = arena.stmt_slice(stmts);
        let &last = stmt_slice.last()?;
        if (last.0 as usize) < arena.stmts.len() {
            if let StmtKind::Expr(e) = arena.stmts[last.0 as usize] {
                if (e.0 as usize) < arena.exprs.len()
                    && matches!(arena.exprs[e.0 as usize], ExprKind::IntLit(_) | ExprKind::FloatLit(_))
                {
                    return Some(e);
                }
            }
        }
        None
    }

    fn infer_scoped_block(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        stmts: List<StmtId>,
        cur_end: u32,
        expected_ty: Option<SemType>,
    ) -> SemType {
        let end = self.block_end_offset(arena, stmts, cur_end);
        let mark = self.vars.len();
        self.scope_stack.push(end);
        let ty = self.infer_block_type_with_expected(sema, arena, src, stmts, expected_ty);
        self.scope_stack.pop();
        self.vars.truncate(mark);
        ty
    }

    fn join_two_branches(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        expr_id: ExprId,
        label: &str,
        then_body: List<StmtId>,
        else_body: List<StmtId>,
        mut then_ty: SemType,
        mut else_ty: SemType,
        expected_ty: Option<SemType>,
    ) -> SemType {
        let then_term = self.block_terminates(arena, then_body);
        let else_term = self.block_terminates(arena, else_body);
        if expected_ty.is_none() {
            let then_lit = Self::block_tail_literal_expr(arena, then_body);
            let else_lit = Self::block_tail_literal_expr(arena, else_body);
            if let (Some(lit_e), None) = (then_lit, else_lit) {
                if !else_term && else_ty != SemType::Void && else_ty != SemType::Error {
                    then_ty = self.infer_expr_type_with_expected(sema, arena, src, lit_e, Some(else_ty));
                }
            } else if let (None, Some(lit_e)) = (then_lit, else_lit) {
                if !then_term && then_ty != SemType::Void && then_ty != SemType::Error {
                    else_ty = self.infer_expr_type_with_expected(sema, arena, src, lit_e, Some(then_ty));
                }
            }
        }
        if then_term && !else_term {
            else_ty
        } else if else_term && !then_term {
            then_ty
        } else if let Some(joined) = self.common_branch_type(sema, then_ty, else_ty) {
            joined
        } else {
            self.push_error_at(
                src,
                self.expr_span(arena, expr_id),
                format!("{label} branch type mismatch: then branch has {then_ty:?}, else branch has {else_ty:?}"),
            );
            SemType::Error
        }
    }

    fn infer_block_type_with_expected(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        stmts: List<StmtId>,
        expected_ty: Option<SemType>,
    ) -> SemType {
        let stmt_slice = arena.stmt_slice(stmts);
        if stmt_slice.is_empty() {
            return SemType::Void;
        }
        let mut last_ty = SemType::Void;
        for (i, &s) in stmt_slice.iter().enumerate() {
            let is_last = i + 1 == stmt_slice.len();
            if (s.0 as usize) < arena.stmts.len() {
                match arena.stmts[s.0 as usize] {
                    StmtKind::Return(expr_list) => {
                        let slice = arena.expr_slice(expr_list);
                        if slice.is_empty() {
                            return SemType::Void;
                        } else if slice.len() == 1 {
                            return self.infer_expr_type(sema, arena, src, slice[0]);
                        } else {
                            return self.current_ret_type.unwrap_or(SemType::Void);
                        }
                    }
                    StmtKind::Expr(e) if is_last => {
                        last_ty = self.infer_expr_type_with_expected(sema, arena, src, e, expected_ty);
                    }
                    _ => {
                        let ret_ty = self.current_ret_type.unwrap_or(SemType::Void);
                        self.check_stmt(sema, arena, src, s, ret_ty, None, false, "");
                    }
                }
            }
        }
        last_ty
    }

    /// Validates argument counts and types for runtime built-in functions.
    pub fn validate_runtime_builtin_args(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        span: (u32, u32),
        name: &str,
        args: &[ExprId],
    ) {
        let mut arg_tys = Vec::with_capacity(args.len());
        for &arg in args {
            arg_tys.push(self.infer_expr_type(sema, arena, src, arg));
        }
        let check_arity = |this: &mut Self, expected: usize, sig: &str| -> bool {
            if args.len() != expected {
                this.push_error_at(
                    src,
                    span,
                    format!("{} expects {} argument{} ({}), found {}", name, expected, if expected == 1 { "" } else { "s" }, sig, args.len()),
                );
                false
            } else {
                true
            }
        };
        match name {
            "alloc_bytes" | "neolang_alloc_bytes" => {
                if check_arity(self, 1, "size: int") && !arg_tys[0].is_integer() && arg_tys[0] != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("{} expects an integer byte count, found {:?}", name, arg_tys[0]));
                }
            }
            "assert_eq" => {
                if check_arity(self, 2, "actual, expected") && arg_tys[0] != SemType::Error && arg_tys[1] != SemType::Error && !self.types_compatible(sema, arg_tys[0], arg_tys[1]) {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Type mismatch in assert_eq: expected {:?}, found {:?}", arg_tys[0], arg_tys[1]));
                }
            }
            "str_len" | "neolang_str_len" => {
                if check_arity(self, 1, "s: str") && arg_tys[0] != SemType::Str && arg_tys[0] != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("{} expects a string argument, found {:?} (hint: use 'len(x)' for slices/tables)", name, arg_tys[0]));
                }
            }
            "str_byte" | "neolang_str_byte" => {
                if check_arity(self, 2, "s: str, index: int") {
                    if arg_tys[0] != SemType::Str && arg_tys[0] != SemType::Error {
                        self.push_error_at(src, self.expr_span(arena, args[0]), format!("{} expects a string as first argument, found {:?}", name, arg_tys[0]));
                    }
                    if !arg_tys[1].is_integer() && arg_tys[1] != SemType::Error {
                        self.push_error_at(src, self.expr_span(arena, args[1]), format!("{} index must be an integer, found {:?}", name, arg_tys[1]));
                    }
                }
            }
            "print_i64" => {
                if check_arity(self, 1, "val: int") && !arg_tys[0].is_integer() && arg_tys[0] != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("print_i64 expects an integer, found {:?}", arg_tys[0]));
                }
            }
            "print_f64" | "print_f32" => {
                if check_arity(self, 1, "val: float") && !arg_tys[0].is_float() && arg_tys[0] != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("{} expects a float, found {:?}", name, arg_tys[0]));
                }
            }
            "print_str" => {
                if check_arity(self, 2, "s: str, len: int") {
                    if arg_tys[0] != SemType::Str && arg_tys[0] != SemType::Error {
                        self.push_error_at(src, self.expr_span(arena, args[0]), format!("print_str expects a string as first argument, found {:?}", arg_tys[0]));
                    }
                    if !arg_tys[1].is_integer() && arg_tys[1] != SemType::Error {
                        self.push_error_at(src, self.expr_span(arena, args[1]), format!("print_str length must be an integer, found {:?}", arg_tys[1]));
                    }
                }
            }
            "clock_cycles" | "neolang_clock_cycles" | "clock_nanos" | "neolang_clock_nanos" | "clock_frequency" | "neolang_clock_frequency" | "timer_overhead" | "neolang_timer_overhead" | "profile_start" | "profile_stop" | "profile_dump_summary" | "profile_is_active" | "neolang_profile_is_active" | "profile_exit" => {
                if !args.is_empty() {
                    self.push_error_at(src, span, format!("{} expects 0 arguments, found {}", name, args.len()));
                }
            }
            "profile_dump_chrome_trace" | "profile_dump_flamegraph" | "profile_enter" => {
                if check_arity(self, 1, "label_or_path: str") && arg_tys[0] != SemType::Str && arg_tys[0] != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("{} expects a string argument, found {:?}", name, arg_tys[0]));
                }
            }
            "reflect_print" => {
                if check_arity(self, 2, "target, type_id") && !arg_tys[1].is_integer() && arg_tys[1] != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("reflect_print type_id must be an integer, found {:?}", arg_tys[1]));
                }
            }
            "reflect_get" | "reflect_field_ptr" => {
                if check_arity(self, 3, "target, type_id, field_index") {
                    if !arg_tys[1].is_integer() && arg_tys[1] != SemType::Error {
                        self.push_error_at(src, self.expr_span(arena, args[1]), format!("{} type_id must be an integer, found {:?}", name, arg_tys[1]));
                    }
                    if !arg_tys[2].is_integer() && arg_tys[2] != SemType::Error {
                        self.push_error_at(src, self.expr_span(arena, args[2]), format!("{} field index must be an integer, found {:?}", name, arg_tys[2]));
                    }
                }
            }
            "reflect_set" => {
                if check_arity(self, 4, "target, type_id, field_index, value") {
                    if !arg_tys[1].is_integer() && arg_tys[1] != SemType::Error {
                        self.push_error_at(src, self.expr_span(arena, args[1]), format!("reflect_set type_id must be an integer, found {:?}", arg_tys[1]));
                    }
                    if !arg_tys[2].is_integer() && arg_tys[2] != SemType::Error {
                        self.push_error_at(src, self.expr_span(arena, args[2]), format!("reflect_set field index must be an integer, found {:?}", arg_tys[2]));
                    }
                }
            }
            _ => {}
        }
    }

    pub fn infer_math_intrinsic(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        intrinsic: MathIntrinsic,
        span: (u32, u32),
        args: &[ExprId],
    ) -> SemType {
        match intrinsic {
            MathIntrinsic::Sqrt => {
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("sqrt expects 1 argument, found {}", args.len()));
                    return SemType::Error;
                }
                let ty = self.infer_expr_type(sema, arena, src, args[0]);
                if ty == SemType::Error {
                    return SemType::Error;
                }
                if ty.is_float() {
                    ty
                } else if ty.is_integer() {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("sqrt expects f32 or f64, found {:?} (cast to float, e.g. 'x as f64')", ty));
                    SemType::Error
                } else {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("sqrt expects f32 or f64, found {:?}", ty));
                    SemType::Error
                }
            }
            MathIntrinsic::Abs => {
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("abs expects 1 argument, found {}", args.len()));
                    return SemType::Error;
                }
                let ty = self.infer_expr_type(sema, arena, src, args[0]);
                if ty == SemType::Error {
                    return SemType::Error;
                }
                if ty.is_signed_int() || ty.is_float() {
                    ty
                } else if ty.is_integer() {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("abs expects signed numeric type, found unsigned type {:?} (abs is unnecessary for unsigned values)", ty));
                    SemType::Error
                } else {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("abs expects signed numeric type (i8..i64, f32, f64), found {:?}", ty));
                    SemType::Error
                }
            }
            MathIntrinsic::Min | MathIntrinsic::Max => {
                let name = if intrinsic == MathIntrinsic::Min { "min" } else { "max" };
                if args.len() != 2 {
                    let hint = match args.len() {
                        0 => format!(" (note: 'col.{}()' is only for table column reductions)", name),
                        n if n > 2 => format!(" (hint: chain calls like 'a.{}(b).{}(c)')", name, name),
                        _ => String::new(),
                    };
                    self.push_error_at(src, span, format!("{} expects 2 arguments, found {}{}", name, args.len(), hint));
                    return SemType::Error;
                }
                let ty0 = self.infer_expr_type(sema, arena, src, args[0]);
                let ty1 = self.infer_expr_type(sema, arena, src, args[1]);
                if ty0 == SemType::Error || ty1 == SemType::Error {
                    return SemType::Error;
                }
                if !ty0.is_numeric() {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("{} operand must be numeric, found {:?}", name, ty0));
                    return SemType::Error;
                }
                if ty0 != ty1 {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Type mismatch in {}: expected {:?}, found {:?} (cast with 'as {:?}')", name, ty0, ty1, ty0));
                    return SemType::Error;
                }
                ty0
            }
            MathIntrinsic::Clamp => {
                if args.len() != 3 {
                    self.push_error_at(src, span, format!("clamp expects 3 arguments (val, low, high), found {} (or 'val.clamp(low, high)')", args.len()));
                    return SemType::Error;
                }
                let ty0 = self.infer_expr_type(sema, arena, src, args[0]);
                let ty1 = self.infer_expr_type(sema, arena, src, args[1]);
                let ty2 = self.infer_expr_type(sema, arena, src, args[2]);
                if ty0 == SemType::Error || ty1 == SemType::Error || ty2 == SemType::Error {
                    return SemType::Error;
                }
                if !ty0.is_numeric() {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("clamp operand must be numeric, found {:?}", ty0));
                    return SemType::Error;
                }
                if ty0 != ty1 {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Type mismatch in clamp 'low' bound: expected {:?}, found {:?} (cast with 'as {:?}')", ty0, ty1, ty0));
                    return SemType::Error;
                }
                if ty0 != ty2 {
                    self.push_error_at(src, self.expr_span(arena, args[2]), format!("Type mismatch in clamp 'high' bound: expected {:?}, found {:?} (cast with 'as {:?}')", ty0, ty2, ty0));
                    return SemType::Error;
                }
                ty0
            }
            MathIntrinsic::Sin
            | MathIntrinsic::Cos
            | MathIntrinsic::Tan
            | MathIntrinsic::Asin
            | MathIntrinsic::Acos
            | MathIntrinsic::Atan => {
                let name = match intrinsic {
                    MathIntrinsic::Sin => "sin",
                    MathIntrinsic::Cos => "cos",
                    MathIntrinsic::Tan => "tan",
                    MathIntrinsic::Asin => "asin",
                    MathIntrinsic::Acos => "acos",
                    MathIntrinsic::Atan => "atan",
                    _ => unreachable!(),
                };
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("{} expects 1 argument (angle in radians), found {}", name, args.len()));
                    return SemType::Error;
                }
                let ty = self.infer_expr_type(sema, arena, src, args[0]);
                if ty == SemType::Error {
                    return SemType::Error;
                }
                if ty.is_float() {
                    ty
                } else if ty.is_integer() {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("{} expects f32 or f64 (in radians), found {:?} (cast to float, e.g. 'x as f64')", name, ty));
                    SemType::Error
                } else {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("{} expects f32 or f64, found {:?}", name, ty));
                    SemType::Error
                }
            }
            MathIntrinsic::Atan2 => {
                if args.len() != 2 {
                    self.push_error_at(src, span, format!("atan2 expects 2 arguments (y, x), found {}", args.len()));
                    return SemType::Error;
                }
                let ty0 = self.infer_expr_type(sema, arena, src, args[0]);
                let ty1 = self.infer_expr_type(sema, arena, src, args[1]);
                if ty0 == SemType::Error || ty1 == SemType::Error {
                    return SemType::Error;
                }
                if !ty0.is_float() {
                    let hint = if ty0.is_integer() { " (cast to float, e.g. 'y as f64')" } else { "" };
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("atan2 operand must be f32 or f64, found {:?}{}", ty0, hint));
                    return SemType::Error;
                }
                if ty0 != ty1 {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Type mismatch in atan2: expected {:?}, found {:?} (cast with 'as {:?}')", ty0, ty1, ty0));
                    return SemType::Error;
                }
                ty0
            }
            MathIntrinsic::SinCos => {
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("sincos expects 1 argument (angle in radians), found {}", args.len()));
                    return SemType::Error;
                }
                let ty = self.infer_expr_type(sema, arena, src, args[0]);
                if ty == SemType::Error {
                    return SemType::Error;
                }
                if ty.is_float() {
                    ty
                } else if ty.is_integer() {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("sincos expects f32 or f64 (in radians), found {:?} (cast to float, e.g. 'x as f64')", ty));
                    SemType::Error
                } else {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("sincos expects f32 or f64, found {:?}", ty));
                    SemType::Error
                }
            }
        }
    }

    pub fn infer_len_intrinsic(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        span: (u32, u32),
        args: &[ExprId],
    ) -> SemType {
        let iname = &src[span.0 as usize..span.0 as usize + span.1 as usize];
        if args.len() != 1 {
            self.push_error_at(src, span, format!("Built-in function '{}' expects 1 argument, found {}", iname, args.len()));
            return SemType::Error;
        }
        let ty = self.infer_expr_type(sema, arena, src, args[0]);
        if ty == SemType::Error {
            return SemType::Error;
        }
        match ty {
            SemType::Str | SemType::Slice(_) | SemType::Table(_) | SemType::View(_) => SemType::I32,
            SemType::Struct(sid) => {
                if (sid as usize) < sema.structs.len() {
                    let sdef = &sema.structs[sid as usize];
                    if let Some(f) = sdef.fields.iter().find(|f| f.name.as_ref() == "len") {
                        return f.ty;
                    }
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("Built-in function '{}' cannot be applied to struct '{}' without a 'len' field", iname, sdef.name));
                    return SemType::Error;
                }
                SemType::I32
            }
            other => {
                self.push_error_at(src, self.expr_span(arena, args[0]), format!("Built-in function '{}' expects an argument of type str, slice, table, or struct with len field, found {:?}", iname, other));
                SemType::Error
            }
        }
    }

    pub fn resolve_reflect_target(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        expr_id: ExprId,
    ) -> SemType {
        if let ExprKind::Ident(s, l) = arena.exprs[expr_id.0 as usize] {
            let name = &src[s as usize..s as usize + l as usize];
            if let Some(ty) = sema.resolve_type_name(name) {
                return ty;
            }
            if let Some(&sid) = sema.struct_map.get(name) {
                return SemType::Struct(sid);
            }
            if let Some(&eid) = sema.enum_map.get(name) {
                return SemType::Enum(eid);
            }
            if let Some(&fid) = sema.flag_map.get(name) {
                return SemType::Flags(fid);
            }
            if let Some(&tid) = sema.table_map.get(name) {
                return SemType::Table(tid);
            }
        }
        self.infer_expr_type(sema, arena, src, expr_id)
    }

    pub fn infer_reflect_intrinsic(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        intrinsic: ReflectIntrinsic,
        span: (u32, u32),
        args: &[ExprId],
    ) -> SemType {
        let iname = &src[span.0 as usize..span.0 as usize + span.1 as usize];
        if args.is_empty() {
            self.push_error_at(src, span, format!("Reflection intrinsic '{}' expects at least 1 argument", iname));
            return SemType::Error;
        }
        let target_ty = self.resolve_reflect_target(sema, arena, src, args[0]);
        if target_ty == SemType::Error {
            return SemType::Error;
        }

        match intrinsic {
            ReflectIntrinsic::TypeName => {
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("type_name expects 1 argument, found {}", args.len()));
                    return SemType::Error;
                }
                SemType::Str
            }
            ReflectIntrinsic::TypeId | ReflectIntrinsic::SizeOf | ReflectIntrinsic::AlignOf => {
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("{} expects 1 argument, found {}", iname, args.len()));
                    return SemType::Error;
                }
                SemType::I32
            }
            ReflectIntrinsic::FieldCount => {
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("field_count expects 1 argument, found {}", args.len()));
                    return SemType::Error;
                }
                if !matches!(target_ty, SemType::Struct(_) | SemType::Table(_)) {
                    self.push_error_at(src, span, format!("field_count expects struct or table, found {:?}", target_ty));
                    return SemType::Error;
                }
                SemType::I32
            }
            ReflectIntrinsic::FieldName => {
                if args.len() != 2 {
                    self.push_error_at(src, span, format!("field_name expects 2 arguments (target, index), found {}", args.len()));
                    return SemType::Error;
                }
                if !matches!(target_ty, SemType::Struct(_) | SemType::Table(_)) {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("field_name expects struct or table target, found {:?}", target_ty));
                    return SemType::Error;
                }
                let idx_ty = self.infer_expr_type(sema, arena, src, args[1]);
                if !idx_ty.is_integer() && idx_ty != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Field index must be an integer, found {:?}", idx_ty));
                    return SemType::Error;
                }
                SemType::Str
            }
            ReflectIntrinsic::FieldOffset | ReflectIntrinsic::FieldType => {
                if args.len() != 2 {
                    self.push_error_at(src, span, format!("{} expects 2 arguments (target, index), found {}", iname, args.len()));
                    return SemType::Error;
                }
                if !matches!(target_ty, SemType::Struct(_) | SemType::Table(_)) {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("{} expects struct or table target, found {:?}", iname, target_ty));
                    return SemType::Error;
                }
                let idx_ty = self.infer_expr_type(sema, arena, src, args[1]);
                if !idx_ty.is_integer() && idx_ty != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Field index must be an integer, found {:?}", idx_ty));
                    return SemType::Error;
                }
                SemType::I32
            }
            ReflectIntrinsic::FieldsOf => {
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("fields_of expects 1 argument, found {}", args.len()));
                    return SemType::Error;
                }
                match target_ty {
                    SemType::Struct(sid) => SemType::FieldRef(sid),
                    _ => {
                        self.push_error_at(src, span, format!("fields_of expects a struct type or instance, found {:?}", target_ty));
                        SemType::Error
                    }
                }
            }
            ReflectIntrinsic::VariantCount => {
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("variant_count expects 1 argument, found {}", args.len()));
                    return SemType::Error;
                }
                if !matches!(target_ty, SemType::Enum(_) | SemType::Flags(_)) {
                    self.push_error_at(src, span, format!("variant_count expects enum or flags, found {:?}", target_ty));
                    return SemType::Error;
                }
                SemType::I32
            }
            ReflectIntrinsic::VariantName => {
                if args.len() != 2 {
                    self.push_error_at(src, span, format!("variant_name expects 2 arguments (target, index), found {}", args.len()));
                    return SemType::Error;
                }
                if !matches!(target_ty, SemType::Enum(_) | SemType::Flags(_)) {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("variant_name expects enum or flags target, found {:?}", target_ty));
                    return SemType::Error;
                }
                let idx_ty = self.infer_expr_type(sema, arena, src, args[1]);
                if !idx_ty.is_integer() && idx_ty != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Variant index must be an integer, found {:?}", idx_ty));
                    return SemType::Error;
                }
                SemType::Str
            }
            ReflectIntrinsic::VariantValue => {
                if args.len() != 2 {
                    self.push_error_at(src, span, format!("variant_value expects 2 arguments (target, index), found {}", args.len()));
                    return SemType::Error;
                }
                if !matches!(target_ty, SemType::Enum(_) | SemType::Flags(_)) {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("variant_value expects enum or flags target, found {:?}", target_ty));
                    return SemType::Error;
                }
                let idx_ty = self.infer_expr_type(sema, arena, src, args[1]);
                if !idx_ty.is_integer() && idx_ty != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Variant index must be an integer, found {:?}", idx_ty));
                    return SemType::Error;
                }
                SemType::I64
            }
            ReflectIntrinsic::ColumnCount => {
                if args.len() != 1 {
                    self.push_error_at(src, span, format!("column_count expects 1 argument, found {}", args.len()));
                    return SemType::Error;
                }
                if !matches!(target_ty, SemType::Table(_)) {
                    self.push_error_at(src, span, format!("column_count expects table, found {:?}", target_ty));
                    return SemType::Error;
                }
                SemType::I32
            }
            ReflectIntrinsic::ColumnName => {
                if args.len() != 2 {
                    self.push_error_at(src, span, format!("column_name expects 2 arguments (target, index), found {}", args.len()));
                    return SemType::Error;
                }
                if !matches!(target_ty, SemType::Table(_)) {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("column_name expects table target, found {:?}", target_ty));
                    return SemType::Error;
                }
                let idx_ty = self.infer_expr_type(sema, arena, src, args[1]);
                if !idx_ty.is_integer() && idx_ty != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Column index must be an integer, found {:?}", idx_ty));
                    return SemType::Error;
                }
                SemType::Str
            }
            ReflectIntrinsic::ColumnSize => {
                if args.len() != 2 {
                    self.push_error_at(src, span, format!("column_size expects 2 arguments (target, index), found {}", args.len()));
                    return SemType::Error;
                }
                if !matches!(target_ty, SemType::Table(_)) {
                    self.push_error_at(src, self.expr_span(arena, args[0]), format!("column_size expects table target, found {:?}", target_ty));
                    return SemType::Error;
                }
                let idx_ty = self.infer_expr_type(sema, arena, src, args[1]);
                if !idx_ty.is_integer() && idx_ty != SemType::Error {
                    self.push_error_at(src, self.expr_span(arena, args[1]), format!("Column index must be an integer, found {:?}", idx_ty));
                    return SemType::Error;
                }
                SemType::I32
            }
        }
    }

    #[inline(always)]
    pub fn infer_expr_type(&mut self, sema: &Sema, arena: &AstArena, src: &str, expr_id: ExprId) -> SemType {
        self.infer_expr_type_with_expected(sema, arena, src, expr_id, None)
    }

    pub fn infer_expr_type_with_expected(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        expr_id: ExprId,
        expected_ty: Option<SemType>,
    ) -> SemType {
        if (expr_id.0 as usize) >= arena.exprs.len() {
            return SemType::Error;
        }
        match arena.exprs[expr_id.0 as usize] {
            ExprKind::IntLit(val) => {
                if let Some(exp) = expected_ty {
                    match exp {
                        SemType::U8 if (0..=u8::MAX as i128).contains(&val) => return SemType::U8,
                        SemType::U16 if (0..=u16::MAX as i128).contains(&val) => return SemType::U16,
                        SemType::U32 if (0..=u32::MAX as i128).contains(&val) => return SemType::U32,
                        SemType::U64 if val >= 0 => return SemType::U64,
                        SemType::I8 if (i8::MIN as i128..=i8::MAX as i128).contains(&val) => return SemType::I8,
                        SemType::I16 if (i16::MIN as i128..=i16::MAX as i128).contains(&val) => return SemType::I16,
                        SemType::I32 if (i32::MIN as i128..=i32::MAX as i128).contains(&val) => return SemType::I32,
                        SemType::I64 if (i64::MIN as i128..=i64::MAX as i128).contains(&val) => return SemType::I64,
                        SemType::F32 => return SemType::F32,
                        SemType::F64 => return SemType::F64,
                        SemType::Flags(fid) => {
                            if (fid as usize) < sema.flags.len() {
                                let uty = sema.flags[fid as usize].underlying_ty;
                                let fits = match uty {
                                    SemType::U8 => (0..=u8::MAX as i128).contains(&val),
                                    SemType::U16 => (0..=u16::MAX as i128).contains(&val),
                                    SemType::U32 => (0..=u32::MAX as i128).contains(&val),
                                    SemType::I8 => (i8::MIN as i128..=i8::MAX as i128).contains(&val),
                                    SemType::I16 => (i16::MIN as i128..=i16::MAX as i128).contains(&val),
                                    SemType::I32 => (i32::MIN as i128..=i32::MAX as i128).contains(&val),
                                    _ => true,
                                };
                                if fits {
                                    return SemType::Flags(fid);
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if val >= i32::MIN as i128 && val <= i32::MAX as i128 {
                    SemType::I32
                } else if val >= 0 && val <= u32::MAX as i128 {
                    SemType::U32
                } else if val >= i64::MIN as i128 && val <= i64::MAX as i128 {
                    SemType::I64
                } else {
                    SemType::U64
                }
            }
            ExprKind::FloatLit(_) => {
                if expected_ty == Some(SemType::F64) {
                    SemType::F64
                } else {
                    SemType::F32
                }
            }
            ExprKind::StringLit(_, _) => SemType::Str,
            ExprKind::BoolLit(_) => SemType::Bool,
            ExprKind::Ident(s, l) => {
                let name = &src[s as usize..s as usize + l as usize];
                if let Some(idx) = self.find_var(src, name) {
                    if self.vars[idx].state == VarState::Moved {
                        self.push_error_at(src, (s, l), format!("Use of moved value: {}", name));
                    } else if self.vars[idx].state == VarState::ConditionallyMoved {
                        self.push_error_at(src, (s, l), format!("Use of conditionally moved value: {}", name));
                    }
                    self.vars[idx].ty
                } else if let Some(&cid) = sema.const_map.get(name) {
                    sema.constants[cid as usize].ty
                } else if let Some(&_fid) = sema.fn_map.get(name) {
                    self.push_error_at(src, (s, l), format!("Function '{}' cannot be used as a value without calling it", name));
                    SemType::Error
                } else if let Some(&_sid) = sema.struct_map.get(name) {
                    self.push_error_at(src, (s, l), format!("Struct '{}' cannot be used as a value; instantiate it via '{}(...)'", name, name));
                    SemType::Error
                } else if let Some(&_eid) = sema.enum_map.get(name) {
                    self.push_error_at(src, (s, l), format!("Enum '{}' cannot be used as a value; construct a variant via '{}.<variant>(...)'", name, name));
                    SemType::Error
                } else if let Some(&_tid) = sema.table_map.get(name) {
                    self.push_error_at(src, (s, l), format!("Table '{}' cannot be used as a value; instantiate it via '{}(...)'", name, name));
                    SemType::Error
                } else if is_runtime_builtin(name) {
                    self.push_error_at(src, (s, l), format!("Builtin '{}' cannot be used as a value without calling it", name));
                    SemType::Error
                } else {
                    self.push_error_at(src, (s, l), format!("Cannot find value '{}' in this scope", name));
                    SemType::Error
                }
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let is_lhs_lit = matches!(arena.exprs[lhs.0 as usize], ExprKind::IntLit(_) | ExprKind::FloatLit(_));
                let is_rhs_lit = matches!(arena.exprs[rhs.0 as usize], ExprKind::IntLit(_) | ExprKind::FloatLit(_));
                let (l_ty, r_ty) = if !is_lhs_lit && is_rhs_lit {
                    let l = self.infer_expr_type(sema, arena, src, lhs);
                    let exp = if l != SemType::Void && l != SemType::Error { Some(l) } else { expected_ty };
                    let r = self.infer_expr_type_with_expected(sema, arena, src, rhs, exp);
                    (l, r)
                } else if is_lhs_lit && !is_rhs_lit {
                    let r = self.infer_expr_type(sema, arena, src, rhs);
                    let exp = if r != SemType::Void && r != SemType::Error { Some(r) } else { expected_ty };
                    let l = self.infer_expr_type_with_expected(sema, arena, src, lhs, exp);
                    (l, r)
                } else {
                    let l = self.infer_expr_type_with_expected(sema, arena, src, lhs, expected_ty);
                    let r = self.infer_expr_type_with_expected(sema, arena, src, rhs, expected_ty);
                    (l, r)
                };
                if l_ty == SemType::Error || r_ty == SemType::Error {
                    return SemType::Error;
                }
                let span = self.expr_span(arena, expr_id);
                if (matches!(l_ty, SemType::Slice(_)) || matches!(r_ty, SemType::Slice(_))) && !matches!(op, BinaryOp::Range) {
                    self.push_error_at(src, span, format!("Binary operation {:?} is not allowed on slice type", op));
                    return SemType::Error;
                }
                if matches!(op, BinaryOp::LogicalAnd | BinaryOp::LogicalOr) {
                    if l_ty != SemType::Bool || r_ty != SemType::Bool {
                        self.push_error_at(src, span, format!("Logical operator '{:?}' requires Bool operands, found {:?} and {:?}", op, l_ty, r_ty));
                        return SemType::Error;
                    }
                    return SemType::Bool;
                }
                if matches!(op, BinaryOp::BitAnd | BinaryOp::BitOr | BinaryOp::BitXor | BinaryOp::Shl | BinaryOp::Shr) {
                    let is_l_int = matches!(l_ty, SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64 | SemType::I8 | SemType::I16 | SemType::Flags(_));
                    let is_r_int = matches!(r_ty, SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64 | SemType::I8 | SemType::I16 | SemType::Flags(_));
                    if !is_l_int || !is_r_int {
                        self.push_error_at(src, span, format!("Bitwise operator '{:?}' requires integer or flag operands, found {:?} and {:?}", op, l_ty, r_ty));
                        return SemType::Error;
                    }
                    if let SemType::Flags(fid) = l_ty {
                        return SemType::Flags(fid);
                    } else if let SemType::Flags(fid) = r_ty {
                        return SemType::Flags(fid);
                    } else if l_ty == SemType::I64 || r_ty == SemType::I64 || l_ty == SemType::U64 || r_ty == SemType::U64 {
                        return SemType::I64;
                    } else if l_ty == SemType::U32 || r_ty == SemType::U32 {
                        return SemType::U32;
                    } else {
                        return SemType::I32;
                    }
                }
                // Check SIMD scalar broadcast operations (e.g. rect * 2.0 or 2.0 * rect, rect / 2.0)
                if matches!(op, BinaryOp::Mul | BinaryOp::Div) {
                    if let SemType::Struct(sid) = l_ty {
                        let sdef = &sema.structs[sid as usize];
                        if sdef.is_simd && sdef.simd_lane_type == Some(r_ty) {
                            return l_ty;
                        }
                    }
                    if let SemType::Struct(sid) = r_ty {
                        let sdef = &sema.structs[sid as usize];
                        if sdef.is_simd && sdef.simd_lane_type == Some(l_ty) && op == BinaryOp::Mul {
                            return r_ty;
                        }
                    }
                }

                if !self.types_compatible(sema, l_ty, r_ty) && !self.types_compatible(sema, r_ty, l_ty) {
                    self.push_error_at(src, span, format!("Mismatched operand types for '{:?}': expected {:?}, found {:?}", op, l_ty, r_ty));
                    return SemType::Error;
                }

                // Check struct operations
                if let SemType::Struct(sid) = l_ty {
                    let sdef = &sema.structs[sid as usize];
                    if sdef.is_simd {
                        match op {
                            BinaryOp::Add | BinaryOp::Sub | BinaryOp::Mul | BinaryOp::Div => {
                                return l_ty;
                            }
                            BinaryOp::Eq | BinaryOp::NotEq => {
                                return SemType::Bool;
                            }
                            _ => {
                                self.push_error_at(
                                    src,
                                    span,
                                    format!("Binary operator '{:?}' is not supported for @simd struct '{}'", op, sdef.name),
                                );
                                return SemType::Error;
                            }
                        }
                    } else if !matches!(op, BinaryOp::Eq | BinaryOp::NotEq) {
                        self.push_error_at(
                            src,
                            span,
                            format!("Binary operator '{:?}' is not supported for struct '{}'", op, sdef.name),
                        );
                        return SemType::Error;
                    }
                }
                match op {
                    BinaryOp::Eq | BinaryOp::NotEq | BinaryOp::Lt | BinaryOp::Gt | BinaryOp::LtEq | BinaryOp::GtEq => {
                        SemType::Bool
                    }
                    _ => {
                        let is_l_int = matches!(l_ty, SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64 | SemType::I8 | SemType::I16 | SemType::Flags(_));
                        let is_r_int = matches!(r_ty, SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64 | SemType::I8 | SemType::I16 | SemType::Flags(_));
                        if is_l_int && is_r_int {
                            if l_ty == SemType::I64 || r_ty == SemType::I64 || l_ty == SemType::U64 || r_ty == SemType::U64 {
                                SemType::I64
                            } else if l_ty == SemType::U32 || r_ty == SemType::U32 {
                                SemType::U32
                            } else {
                                SemType::I32
                            }
                        } else if l_ty == SemType::F64 || r_ty == SemType::F64 {
                            SemType::F64
                        } else if l_ty == SemType::F32 || r_ty == SemType::F32 {
                            SemType::F32
                        } else {
                            l_ty
                        }
                    }
                }
            }
            ExprKind::Unary(op, sub) => {
                let sub_ty = self.infer_expr_type_with_expected(sema, arena, src, sub, expected_ty);
                if sub_ty == SemType::Error {
                    return SemType::Error;
                }
                let span = self.expr_span(arena, expr_id);
                match op {
                    UnaryOp::Not => {
                        if sub_ty != SemType::Bool && !matches!(sub_ty, SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64) {
                            self.push_error_at(src, span, format!("Cannot apply 'not' to type {:?}", sub_ty));
                            SemType::Error
                        } else {
                            sub_ty
                        }
                    }
                    UnaryOp::Neg => {
                        if !matches!(sub_ty, SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64 | SemType::F32 | SemType::F64) {
                            self.push_error_at(src, span, format!("Cannot negate non-numeric type {:?}", sub_ty));
                            SemType::Error
                        } else {
                            sub_ty
                        }
                    }
                    UnaryOp::BitNot => {
                        let is_sub_int = matches!(sub_ty, SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64 | SemType::I8 | SemType::I16 | SemType::Flags(_));
                        if !is_sub_int {
                            self.push_error_at(src, span, format!("Cannot apply '~' to non-integer type {:?}", sub_ty));
                            SemType::Error
                        } else {
                            sub_ty
                        }
                    }
                    UnaryOp::Ref | UnaryOp::Mut => sub_ty,
                }
            }
            ExprKind::Path(spans) => {
                let slice = arena.span_slice(spans);
                if slice.len() == 1 {
                    let first = &slice[0];
                    let name = &src[first.0 as usize..first.0 as usize + first.1 as usize];
                    if let Some(idx) = self.find_var(src, name) {
                        self.vars[idx].ty
                    } else if let Some(&eid) = sema.enum_map.get(name) {
                        SemType::Enum(eid)
                    } else if let Some(&fid) = sema.flag_map.get(name) {
                        SemType::Flags(fid)
                    } else if let Some(&sid) = sema.struct_map.get(name) {
                        SemType::Struct(sid)
                    } else if let Some(&tid) = sema.table_map.get(name) {
                        SemType::Table(tid)
                    } else {
                        self.push_error_at(src, *first, format!("Cannot find symbol '{}' in this scope", name));
                        SemType::Error
                    }
                } else if slice.len() == 2 {
                    let name0 = &src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    let name1 = &src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                    let combined = format!("{}.{}", name0, name1);
                    if let Some(&sid) = sema.struct_map.get(&combined) {
                        SemType::Struct(sid)
                    } else if let Some(&eid) = sema.enum_map.get(name0) {
                        let edef = &sema.enums[eid as usize];
                        if edef.variant_map.contains_key(name1) {
                            SemType::Enum(eid)
                        } else {
                            self.push_error_at(src, slice[1], format!("Enum '{}' has no variant '{}'", name0, name1));
                            SemType::Error
                        }
                    } else if let Some(&fid) = sema.flag_map.get(name0) {
                        let fdef = &sema.flags[fid as usize];
                        if fdef.variant_map.contains_key(name1) {
                            SemType::Flags(fid)
                        } else {
                            self.push_error_at(src, slice[1], format!("Flags '{}' has no variant '{}'", name0, name1));
                            SemType::Error
                        }
                    } else if let Some(idx) = self.find_var(src, name0) {
                        let var_ty = self.vars[idx].ty;
                        if let SemType::FieldRef(sid) = var_ty {
                            match name1 {
                                "name" => SemType::Str,
                                "offset" | "size" => SemType::I32,
                                "type_id" => SemType::U32,
                                "value" => {
                                    if (sid as usize) < sema.structs.len() && !sema.structs[sid as usize].fields.is_empty() {
                                        let sdef = &sema.structs[sid as usize];
                                        let first_ty = sdef.fields[0].ty;
                                        if sdef.fields.iter().all(|f| f.ty == first_ty) {
                                            first_ty
                                        } else {
                                            SemType::I64
                                        }
                                    } else {
                                        SemType::I64
                                    }
                                }
                                _ => {
                                    self.push_error_at(src, slice[1], format!("Cannot access field '{}' on variable '{}' of type {:?}", name1, name0, var_ty));
                                    SemType::Error
                                }
                            }
                        } else {
                            self.resolve_path_from_var(sema, src, idx, slice, name0)
                        }
                    } else {
                        self.push_error_at(src, slice[0], format!("Unknown identifier '{}' in path '{}.{}'", name0, name0, name1));
                        SemType::Error
                    }
                } else {
                    let name0 = &src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                    if let Some(idx) = self.find_var(src, name0) {
                        self.resolve_path_from_var(sema, src, idx, slice, name0)
                    } else {
                        self.push_error_at(src, self.expr_span(arena, expr_id), format!("Unrecognized path expression with {} components", slice.len()));
                        SemType::Error
                    }
                }
            }
            ExprKind::Call(callee, _) | ExprKind::NamedCall(callee, _) => {
                if let ExprKind::Ident(s, l) = arena.exprs[callee.0 as usize] {
                    let name = &src[s as usize..s as usize + l as usize];
                    if sema.const_map.contains_key(name) {
                        self.push_error_at(src, (s, l), format!("Cannot call constant '{}' as a function", name));
                        return SemType::Error;
                    }
                }
                if let Some(eid) = self.get_enum_id(sema, arena, src, callee) {
                    self.push_error_at(src, self.expr_span(arena, callee), format!("Enum '{}' is not callable; construct a variant via '{}.<variant>(...)'", sema.enums[eid as usize].name, sema.enums[eid as usize].name));
                    return SemType::Error;
                }
                if let ExprKind::FieldAccess(base, field_span) = arena.exprs[callee.0 as usize] {
                    if let Some(eid) = self.get_enum_id(sema, arena, src, base) {
                        let edef = &sema.enums[eid as usize];
                        let fname = &src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                        if let Some(&vidx) = edef.variant_map.get(fname) {
                            let vdef = &edef.variants[vidx as usize];
                            if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                                let actual_args = arena.expr_slice(args);
                                if actual_args.len() != vdef.payload_types.len() {
                                    self.push_error_at(src, self.expr_span(arena, expr_id), format!("Enum variant '{}.{}' expects {} arguments, found {}", edef.name, fname, vdef.payload_types.len(), actual_args.len()));
                                }
                                for (i, &arg) in actual_args.iter().enumerate() {
                                    let exp_ty = vdef.payload_types.get(i).copied();
                                    let arg_ty = self.infer_expr_type_with_expected(sema, arena, src, arg, exp_ty);
                                    if let Some(exp_ty) = exp_ty {
                                        if !self.types_compatible(sema, arg_ty, exp_ty) {
                                            self.push_error_at(src, self.expr_span(arena, arg), format!("Argument {} to variant '{}.{}' has type {:?}, expected {:?}", i + 1, edef.name, fname, arg_ty, exp_ty));
                                        }
                                    }
                                }
                            }
                            return SemType::Enum(eid);
                        } else {
                            self.push_error_at(src, field_span, format!("Enum '{}' has no variant '{}'", edef.name, fname));
                            return SemType::Error;
                        }
                    }
                    let fname = &src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                    let bname_opt = match arena.exprs[base.0 as usize] {
                        ExprKind::Ident(bs, bl) => Some(&src[bs as usize..bs as usize + bl as usize]),
                        ExprKind::Path(spans) => {
                            let sl = arena.span_slice(spans);
                            if sl.len() == 1 {
                                Some(&src[sl[0].0 as usize..sl[0].0 as usize + sl[0].1 as usize])
                            } else {
                                None
                            }
                        }
                        _ => None,
                    };
                    if let Some(bname) = bname_opt {
                        let combined = format!("{}.{}", bname, fname);
                        if let Some(&sid) = sema.struct_map.get(&combined) {
                            let sdef = &sema.structs[sid as usize];
                            if let ExprKind::NamedCall(_, named_args) = arena.exprs[expr_id.0 as usize] {
                                let named_slice = arena.named_arg_slice(named_args);
                                let has_default = named_slice.iter().any(|a| a.name.1 > 0 && src[a.name.0 as usize..a.name.0 as usize + a.name.1 as usize].starts_with(".."));
                                let mut provided_mask = 0u64;
                                let mut pos_idx = 0usize;
                                for a in named_slice {
                                    if a.name.1 == 0 {
                                        if let Some(f) = sdef.fields.get(pos_idx) {
                                            let val_ty = self.infer_expr_type_with_expected(sema, arena, src, a.value, Some(f.ty));
                                            if !self.types_compatible(sema, val_ty, f.ty) {
                                                self.push_error_at(src, self.expr_span(arena, a.value), format!("Field '{}' of struct '{}' expects {:?}, found {:?}", f.name, sdef.name, f.ty, val_ty));
                                            }
                                            if pos_idx < 64 {
                                                provided_mask |= 1u64 << pos_idx;
                                            }
                                        } else {
                                            self.push_error_at(src, self.expr_span(arena, a.value), format!("Too many positional arguments for struct '{}'", sdef.name));
                                        }
                                        pos_idx += 1;
                                        continue;
                                    }
                                    let aname = &src[a.name.0 as usize..a.name.0 as usize + a.name.1 as usize];
                                    if aname.starts_with("..") {
                                        let trimmed = aname.trim();
                                        if trimmed != ".." && trimmed != "..default" {
                                            self.push_error_at(src, a.name, format!("Unknown spread modifier '{}' in struct constructor (expected '..default' or '..')", trimmed));
                                        }
                                        continue;
                                    }
                                    if let Some(f) = sdef.get_field(aname) {
                                        let val_ty = self.infer_expr_type_with_expected(sema, arena, src, a.value, Some(f.ty));
                                        if !self.types_compatible(sema, val_ty, f.ty) {
                                            self.push_error_at(src, a.name, format!("Field '{}' of struct '{}' expects {:?}, found {:?}", aname, sdef.name, f.ty, val_ty));
                                        }
                                        if let Some(idx) = sdef.fields.iter().position(|sf| sf.name.as_ref() == aname) {
                                            if idx < 64 {
                                                provided_mask |= 1u64 << idx;
                                            }
                                        }
                                    } else {
                                        self.push_error_at(src, a.name, format!("Struct '{}' has no field '{}'", sdef.name, aname));
                                    }
                                }
                                if !has_default {
                                    let all_mask = if sdef.fields.len() >= 64 { !0u64 } else { (1u64 << sdef.fields.len()) - 1 };
                                    if provided_mask != all_mask {
                                        for sf in &sdef.fields {
                                            if let Some(idx) = sdef.fields.iter().position(|f| f.name == sf.name) {
                                                if (provided_mask & (1u64 << idx)) == 0 {
                                                    self.push_error_at(src, self.expr_span(arena, expr_id), format!("Field '{}' of struct '{}' not specified in constructor (specify all fields or use '..default')", sf.name, sdef.name));
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            return SemType::Struct(sid);
                        }
                    }
                }
                if let ExprKind::Ident(cs, cl) = arena.exprs[callee.0 as usize] {
                    let cname = &src[cs as usize..cs as usize + cl as usize];
                    if let Some(&fid) = sema.fn_map.get(cname) {
                        let fdef = &sema.functions[fid as usize];
                        if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                            let arg_slice = arena.expr_slice(args);
                            if arg_slice.len() != fdef.params.len() {
                                self.push_error_at(src, self.expr_span(arena, expr_id), format!("Function '{}' expects {} arguments, found {}", cname, fdef.params.len(), arg_slice.len()));
                            }
                            let mut temporary_borrows = [0usize; 8];
                            let mut temp_borrow_count = 0;
                            for (i, &arg) in arg_slice.iter().enumerate() {
                                let exp_ty = fdef.params.get(i).map(|p| p.1);
                                let arg_ty = self.infer_expr_type_with_expected(sema, arena, src, arg, exp_ty);
                                if let Some(param) = fdef.params.get(i) {
                                    if !self.types_compatible(sema, arg_ty, param.1) {
                                        self.push_error_at(src, self.expr_span(arena, arg), format!("Argument {} to function '{}' has type {:?}, expected {:?}", i + 1, cname, arg_ty, param.1));
                                    }
                                    let mode = param.2;
                                    if let Some(root) = self.get_expr_root_ident(arena, src, arg) {
                                        if let Some(vidx) = self.find_var(src, root) {
                                            match mode {
                                                PassMode::Own => {
                                                    if let Err(e) = self.check_borrow_move(src, vidx) {
                                                        self.push_error_at(src, self.expr_span(arena, arg), e);
                                                    }
                                                }
                                                PassMode::BorrowMut => {
                                                    if let Err(e) = self.check_borrow_mut(src, vidx) {
                                                        self.push_error_at(src, self.expr_span(arena, arg), e);
                                                    } else if temp_borrow_count < 8 {
                                                        temporary_borrows[temp_borrow_count] = vidx;
                                                        temp_borrow_count += 1;
                                                    }
                                                }
                                                PassMode::Borrow => {
                                                    if vidx < self.vars.len() {
                                                        if self.vars[vidx].state == VarState::Moved {
                                                            let vname = &src[self.vars[vidx].span.0 as usize..self.vars[vidx].span.0 as usize + self.vars[vidx].span.1 as usize];
                                                            self.push_error_at(src, self.expr_span(arena, arg), format!("Use of moved value: {}", vname));
                                                        } else if self.vars[vidx].state == VarState::ConditionallyMoved {
                                                            let vname = &src[self.vars[vidx].span.0 as usize..self.vars[vidx].span.0 as usize + self.vars[vidx].span.1 as usize];
                                                            self.push_error_at(src, self.expr_span(arena, arg), format!("Use of conditionally moved value: {}", vname));
                                                        } else {
                                                            self.vars[vidx].borrow_count += 1;
                                                            if temp_borrow_count < 8 {
                                                                temporary_borrows[temp_borrow_count] = vidx;
                                                                temp_borrow_count += 1;
                                                            }
                                                        }
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            for &vidx in &temporary_borrows[..temp_borrow_count] {
                                if vidx < self.vars.len() && self.vars[vidx].borrow_count > 0 {
                                    self.vars[vidx].borrow_count -= 1;
                                }
                            }
                        } else if let ExprKind::NamedCall(_, named_args) = arena.exprs[expr_id.0 as usize] {
                            let named_slice = arena.named_arg_slice(named_args);
                            for a in named_slice {
                                let aname = &src[a.name.0 as usize..a.name.0 as usize + a.name.1 as usize];
                                let param_opt = fdef.params.iter().find(|(pspan, _, _)| &src[pspan.0 as usize..pspan.0 as usize + pspan.1 as usize] == aname);
                                let exp_ty = param_opt.map(|p| p.1);
                                let val_ty = self.infer_expr_type_with_expected(sema, arena, src, a.value, exp_ty);
                                if let Some(param) = param_opt {
                                    if !self.types_compatible(sema, val_ty, param.1) {
                                        self.push_error_at(src, a.name, format!("Argument '{}' to function '{}' has type {:?}, expected {:?}", aname, cname, val_ty, param.1));
                                    }
                                } else if !fdef.set_params.iter().any(|sp| sp.name == aname) {
                                    self.push_error_at(src, a.name, format!("Function '{}' has no parameter '{}'", cname, aname));
                                }
                            }
                        }
                        return fdef.ret_type;
                    } else if let Some(&sid) = sema.struct_map.get(cname) {
                        let sdef = &sema.structs[sid as usize];
                        if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                            let arg_slice = arena.expr_slice(args);
                            if arg_slice.len() != sdef.fields.len() {
                                self.push_error_at(src, self.expr_span(arena, expr_id), format!("Struct '{}' expects {} fields, found {}", cname, sdef.fields.len(), arg_slice.len()));
                            }
                            for (i, &arg) in arg_slice.iter().enumerate() {
                                let exp_ty = sdef.fields.get(i).map(|f| f.ty);
                                let arg_ty = self.infer_expr_type_with_expected(sema, arena, src, arg, exp_ty);
                                if let Some(f) = sdef.fields.get(i) {
                                    if !self.types_compatible(sema, arg_ty, f.ty) {
                                        self.push_error_at(src, self.expr_span(arena, arg), format!("Field '{}' of struct '{}' expects {:?}, found {:?}", f.name, sdef.name, f.ty, arg_ty));
                                    }
                                }
                            }
                        } else if let ExprKind::NamedCall(_, named_args) = arena.exprs[expr_id.0 as usize] {
                            let named_slice = arena.named_arg_slice(named_args);
                            let has_default = named_slice.iter().any(|a| a.name.1 > 0 && src[a.name.0 as usize..a.name.0 as usize + a.name.1 as usize].starts_with(".."));
                            let mut provided_mask = 0u64;
                            let mut pos_idx = 0usize;
                            for a in named_slice {
                                if a.name.1 == 0 {
                                    if let Some(f) = sdef.fields.get(pos_idx) {
                                        let val_ty = self.infer_expr_type_with_expected(sema, arena, src, a.value, Some(f.ty));
                                        if !self.types_compatible(sema, val_ty, f.ty) {
                                            self.push_error_at(src, self.expr_span(arena, a.value), format!("Field '{}' of struct '{}' expects {:?}, found {:?}", f.name, sdef.name, f.ty, val_ty));
                                        }
                                        if pos_idx < 64 {
                                            provided_mask |= 1u64 << pos_idx;
                                        }
                                    } else {
                                        self.push_error_at(src, self.expr_span(arena, a.value), format!("Too many positional arguments for struct '{}'", sdef.name));
                                    }
                                    pos_idx += 1;
                                    continue;
                                }
                                let aname = &src[a.name.0 as usize..a.name.0 as usize + a.name.1 as usize];
                                if aname.starts_with("..") {
                                    let trimmed = aname.trim();
                                    if trimmed != ".." && trimmed != "..default" {
                                        self.push_error_at(src, a.name, format!("Unknown spread modifier '{}' in struct constructor (expected '..default' or '..')", trimmed));
                                    }
                                    continue;
                                }
                                if let Some(f) = sdef.get_field(aname) {
                                    let val_ty = self.infer_expr_type_with_expected(sema, arena, src, a.value, Some(f.ty));
                                    if !self.types_compatible(sema, val_ty, f.ty) {
                                        self.push_error_at(src, a.name, format!("Field '{}' of struct '{}' expects {:?}, found {:?}", aname, sdef.name, f.ty, val_ty));
                                    }
                                    if let Some(idx) = sdef.fields.iter().position(|sf| sf.name.as_ref() == aname) {
                                        if idx < 64 {
                                            provided_mask |= 1u64 << idx;
                                        }
                                    }
                                } else {
                                    self.push_error_at(src, a.name, format!("Struct '{}' has no field '{}'", sdef.name, aname));
                                }
                            }
                            if !has_default {
                                let all_mask = if sdef.fields.len() >= 64 { !0u64 } else { (1u64 << sdef.fields.len()) - 1 };
                                if provided_mask != all_mask {
                                    for sf in &sdef.fields {
                                        if let Some(idx) = sdef.fields.iter().position(|f| f.name == sf.name) {
                                            if (provided_mask & (1u64 << idx)) == 0 {
                                                self.push_error_at(src, self.expr_span(arena, expr_id), format!("Field '{}' of struct '{}' not specified in constructor (specify all fields or use '..default')", sf.name, sdef.name));
                                            }
                                        }
                                    }
                                }
                            }
                        }
                        return SemType::Struct(sid);
                    } else if let Some(&_eid) = sema.enum_map.get(cname) {
                        self.push_error_at(src, (cs, cl), format!("Enum '{}' is not callable; construct a variant via '{}.<variant>(...)'", cname, cname));
                        return SemType::Error;
                    } else if let Some(&tid) = sema.table_map.get(cname) {
                        if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                            let arg_slice = arena.expr_slice(args);
                            if arg_slice.len() == 1 {
                                let arg_ty = self.infer_expr_type(sema, arena, src, arg_slice[0]);
                                if !matches!(arg_ty, SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64) {
                                    self.push_error_at(src, self.expr_span(arena, arg_slice[0]), format!("Table '{}' capacity argument must be an integer, found {:?}", cname, arg_ty));
                                }
                            } else if arg_slice.len() > 1 {
                                self.push_error_at(src, self.expr_span(arena, expr_id), format!("Table '{}' constructor expects 0 args or 1 arg (capacity), found {}", cname, arg_slice.len()));
                            }
                        } else if let ExprKind::NamedCall(_, named_args) = arena.exprs[expr_id.0 as usize] {
                            let named_slice = arena.named_arg_slice(named_args);
                            if named_slice.len() == 1 {
                                let aname = &src[named_slice[0].name.0 as usize..named_slice[0].name.0 as usize + named_slice[0].name.1 as usize];
                                if aname == "cap" || aname == "capacity" {
                                    let val_ty = self.infer_expr_type(sema, arena, src, named_slice[0].value);
                                    if !matches!(val_ty, SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64) {
                                        self.push_error_at(src, named_slice[0].name, format!("Table '{}' capacity argument must be an integer, found {:?}", cname, val_ty));
                                    }
                                }
                            }
                        }
                        return SemType::Table(tid);
                    } else if let Some(&sys_id) = sema.sys_map.get(cname) {
                        let sys_def = &sema.sys_funcs[sys_id as usize];
                        if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                            let arg_slice = arena.expr_slice(args);
                            if !arg_slice.is_empty() && arg_slice.len() == sys_def.params.len() {
                                for (i, &arg) in arg_slice.iter().enumerate() {
                                    let expected_ty = sys_def.params[i].1;
                                    let arg_ty = self.infer_expr_type_with_expected(sema, arena, src, arg, Some(expected_ty));
                                    if !self.types_compatible(sema, arg_ty, expected_ty) {
                                        self.push_error_at(src, self.expr_span(arena, arg), format!("Argument {} to sys '{}' has type {:?}, expected {:?}", i + 1, cname, arg_ty, expected_ty));
                                    }
                                }
                            } else if !arg_slice.is_empty() {
                                self.push_error_at(src, self.expr_span(arena, expr_id), format!("Sys '{}' expects {} arguments, found {}", cname, sys_def.params.len(), arg_slice.len()));
                            }
                        }
                        return SemType::Void;
                    } else if is_len_intrinsic(cname) {
                        let arg_slice = if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                            arena.expr_slice(args)
                        } else {
                            &[]
                        };
                        return self.infer_len_intrinsic(sema, arena, src, (cs, cl), arg_slice);
                    } else if let Some(intrinsic) = match_math_intrinsic(cname) {
                        let arg_slice = if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                            arena.expr_slice(args)
                        } else {
                            &[]
                        };
                        return self.infer_math_intrinsic(sema, arena, src, intrinsic, (cs, cl), arg_slice);
                    } else if let Some(intrinsic) = match_reflect_intrinsic(cname) {
                        let arg_slice = if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                            arena.expr_slice(args)
                        } else {
                            &[]
                        };
                        return self.infer_reflect_intrinsic(sema, arena, src, intrinsic, (cs, cl), arg_slice);
                    } else if is_runtime_builtin(cname) {
                        if cname == "println" {
                            let span = self.expr_span(arena, expr_id);
                            self.push_error_at(
                                src,
                                span,
                                "'println' has been removed; use 'print' (which appends a newline) or 'write' (no newline)",
                            );
                            if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                                for &arg in arena.expr_slice(args) {
                                    self.infer_expr_type(sema, arena, src, arg);
                                }
                            }
                            return SemType::Void;
                        }
                        if cname == "debug" {
                            self.has_debug_calls = true;
                            if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                                let arg_slice = arena.expr_slice(args);
                                if arg_slice.len() != 1 {
                                    let span = self.expr_span(arena, expr_id);
                                    self.push_error_at(
                                        src,
                                        span,
                                        format!("debug() expects exactly 1 argument, found {}", arg_slice.len()),
                                    );
                                    return SemType::Error;
                                }
                                return self.infer_expr_type(sema, arena, src, arg_slice[0]);
                            }
                            return SemType::Void;
                        }
                        if cname == "print" || cname == "write" {
                            if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                                let arg_slice = arena.expr_slice(args);
                                if !arg_slice.is_empty() {
                                    if let ExprKind::StringLit(s_start, s_len) = arena.exprs[arg_slice[0].0 as usize] {
                                        let raw_str = &src[s_start as usize..s_start as usize + s_len as usize];
                                        let inner_str = if raw_str.starts_with('"') && raw_str.ends_with('"') && raw_str.len() >= 2 {
                                            &raw_str[1..raw_str.len() - 1]
                                        } else {
                                            raw_str
                                        };
                                        let parts = crate::sema::parse_format_parts(inner_str);
                                        let placeholders = crate::sema::format_placeholders(&parts);
                                        if !placeholders.is_empty() {
                                            let trailing_args = &arg_slice[1..];
                                            if trailing_args.len() != placeholders.len() {
                                                let span = self.expr_span(arena, expr_id);
                                                self.push_error_at(
                                                    src,
                                                    span,
                                                    format!(
                                                        "Format string expects {} argument{}, but {} {} provided",
                                                        placeholders.len(),
                                                        if placeholders.len() == 1 { "" } else { "s" },
                                                        trailing_args.len(),
                                                        if trailing_args.len() == 1 { "was" } else { "were" }
                                                    ),
                                                );
                                            }
                                            for (i, &t_arg) in trailing_args.iter().enumerate() {
                                                let arg_ty = self.infer_expr_type(sema, arena, src, t_arg);
                                                if let Some(&spec) = placeholders.get(i) {
                                                    let arg_span = self.expr_span(arena, t_arg);
                                                    self.validate_format_arg(sema, src, arg_span, arg_ty, spec);
                                                }
                                            }
                                            return SemType::Void;
                                        }
                                    }
                                }
                                for &arg in arg_slice {
                                    let arg_ty = self.infer_expr_type(sema, arena, src, arg);
                                    let arg_span = self.expr_span(arena, arg);
                                    self.validate_printable_type(sema, src, arg_span, arg_ty, cname);
                                }
                            }
                            return SemType::Void;
                        }
                        if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                            let arg_slice = arena.expr_slice(args);
                            let call_span = self.expr_span(arena, expr_id);
                            if cname == "alloc_slice" || cname == "neolang_alloc_slice" {
                                if arg_slice.len() != 2 {
                                    self.push_error_at(
                                        src,
                                        call_span,
                                        format!("{} expects 2 arguments (Type, count), found {}", cname, arg_slice.len()),
                                    );
                                    for &arg in arg_slice {
                                        self.infer_expr_type(sema, arena, src, arg);
                                    }
                                    return SemType::Slice(TYPE_I32);
                                }
                                let type_expr = arg_slice[0];
                                let count_expr = arg_slice[1];
                                let count_ty = self.infer_expr_type(sema, arena, src, count_expr);
                                if !count_ty.is_integer() && count_ty != SemType::Error {
                                    self.push_error_at(
                                        src,
                                        self.expr_span(arena, count_expr),
                                        format!("{} count must be an integer, found {:?}", cname, count_ty),
                                    );
                                }
                                if let ExprKind::Ident(s, l) = arena.exprs[type_expr.0 as usize] {
                                    let tname = &src[s as usize..s as usize + l as usize];
                                    if let Some(elem_ty) = sema.resolve_type_name(tname) {
                                        let tid = sema.type_id_of(elem_ty);
                                        return SemType::Slice(tid);
                                    }
                                    self.push_error_at(
                                        src,
                                        self.expr_span(arena, type_expr),
                                        format!("Unknown element type '{}' in {}", tname, cname),
                                    );
                                } else {
                                    self.push_error_at(
                                        src,
                                        self.expr_span(arena, type_expr),
                                        format!("{} first argument must be a type name (e.g. alloc_slice(i32, 16))", cname),
                                    );
                                }
                                return SemType::Slice(TYPE_I32);
                            }
                            self.validate_runtime_builtin_args(sema, arena, src, call_span, cname, arg_slice);
                        }
                        return runtime_builtin_return_type(cname);
                    } else {
                        self.push_error_at(src, (cs, cl), format!("Unknown function or type '{}'", cname));
                        return SemType::Error;
                    }
                } else if let ExprKind::GenericInst(g_base, g_types) = arena.exprs[callee.0 as usize] {
                    if let ExprKind::Ident(s, l) = arena.exprs[g_base.0 as usize] {
                        let cname = &src[s as usize..s as usize + l as usize];
                        if let Some(intrinsic) = match_reflect_intrinsic(cname) {
                            return reflect_intrinsic_return_type(intrinsic);
                        }
                        if cname == "alloc_slice" || cname == "neolang_alloc_slice" {
                            let g_slice = arena.type_slice(g_types);
                            if !g_slice.is_empty() {
                                let elem_ty = sema.resolve_ast_type(arena, src, g_slice[0]);
                                let tid = sema.type_id_of(elem_ty);
                                return SemType::Slice(tid);
                            }
                        }
                    }
                    return self.infer_expr_type(sema, arena, src, g_base);
                } else if let ExprKind::Path(spans) = arena.exprs[callee.0 as usize] {
                    let slice = arena.span_slice(spans);
                    if slice.len() == 2 {
                        let ename = &src[slice[0].0 as usize..slice[0].0 as usize + slice[0].1 as usize];
                        let vname = &src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                        if let Some(&eid) = sema.enum_map.get(ename) {
                            let edef = &sema.enums[eid as usize];
                            if let Some(&vidx) = edef.variant_map.get(vname) {
                                let vdef = &edef.variants[vidx as usize];
                                if let ExprKind::Call(_, args) = arena.exprs[expr_id.0 as usize] {
                                    let actual_args = arena.expr_slice(args);
                                    if actual_args.len() != vdef.payload_types.len() {
                                        self.push_error_at(src, self.expr_span(arena, expr_id), format!("Enum variant '{}.{}' expects {} arguments, found {}", ename, vname, vdef.payload_types.len(), actual_args.len()));
                                    }
                                    for (i, &arg) in actual_args.iter().enumerate() {
                                        let arg_ty = self.infer_expr_type(sema, arena, src, arg);
                                        if let Some(&exp_ty) = vdef.payload_types.get(i) {
                                            if !self.types_compatible(sema, arg_ty, exp_ty) {
                                                self.push_error_at(src, self.expr_span(arena, arg), format!("Argument {} to variant '{}.{}' has type {:?}, expected {:?}", i + 1, ename, vname, arg_ty, exp_ty));
                                            }
                                        }
                                    }
                                }
                                return SemType::Enum(eid);
                            } else {
                                self.push_error_at(src, slice[1], format!("Enum '{}' has no variant '{}'", ename, vname));
                                return SemType::Error;
                            }
                        }
                    }
                    if let Some(last) = slice.last() {
                        let cname = &src[last.0 as usize..last.0 as usize + last.1 as usize];
                        if let Some(&fid) = sema.fn_map.get(cname) {
                            return sema.functions[fid as usize].ret_type;
                        } else if let Some(&sid) = sema.struct_map.get(cname) {
                            return SemType::Struct(sid);
                        } else if let Some(&_eid) = sema.enum_map.get(cname) {
                            self.push_error_at(src, *last, format!("Enum '{}' is not callable; construct a variant via '{}.<variant>(...)'", cname, cname));
                            return SemType::Error;
                        } else if let Some(&tid) = sema.table_map.get(cname) {
                            return SemType::Table(tid);
                        }
                    }
                    self.push_error_at(src, self.expr_span(arena, callee), "Unknown function in path call".to_string());
                    return SemType::Error;
                } else {
                    self.push_error_at(src, self.expr_span(arena, callee), "Expression is not callable".to_string());
                    return SemType::Error;
                }
            }
            ExprKind::IndexAccess(base, idx) => {
                let base_ty = self.infer_expr_type(sema, arena, src, base);
                match base_ty {
                    SemType::Slice(elem_id) => {
                        if (idx.0 as usize) < arena.exprs.len() {
                            if let ExprKind::Binary(BinaryOp::Range, start, end) = arena.exprs[idx.0 as usize] {
                                let s_ty = self.infer_expr_type(sema, arena, src, start);
                                let e_ty = self.infer_expr_type(sema, arena, src, end);
                                if !s_ty.is_integer() && s_ty != SemType::Error {
                                    self.push_error_at(src, self.expr_span(arena, start), format!("Range start must be an integer, found {:?}", s_ty));
                                }
                                if !e_ty.is_integer() && e_ty != SemType::Error {
                                    self.push_error_at(src, self.expr_span(arena, end), format!("Range end must be an integer, found {:?}", e_ty));
                                }
                                return SemType::Slice(elem_id);
                            }
                        }
                        let idx_ty = self.infer_expr_type(sema, arena, src, idx);
                        if !idx_ty.is_integer() && idx_ty != SemType::Error {
                            self.push_error_at(src, self.expr_span(arena, idx), format!("Index must be an integer, found {:?}", idx_ty));
                        }
                        if (elem_id as usize) < sema.types.len() {
                            return sema.types[elem_id as usize];
                        }
                        SemType::I32
                    }
                    SemType::Table(tid) => {
                        let tdef = &sema.tables[tid as usize];
                        self.push_error_at(src, self.expr_span(arena, expr_id), format!("Direct row indexing on table '{}' is not supported; access columns directly as '{}.column[i]' for optimal SoA performance", tdef.name, tdef.name));
                        SemType::Error
                    }
                    SemType::Struct(sid) => {
                        if (sid as usize) < sema.structs.len() {
                            let sdef = &sema.structs[sid as usize];
                            if sdef.name.contains("Slice") || (sdef.fields.len() == 2 && sdef.fields[0].name.as_ref() == "ptr") {
                                if (idx.0 as usize) < arena.exprs.len() {
                                    if let ExprKind::Binary(BinaryOp::Range, start, end) = arena.exprs[idx.0 as usize] {
                                        let s_ty = self.infer_expr_type(sema, arena, src, start);
                                        let e_ty = self.infer_expr_type(sema, arena, src, end);
                                        if !s_ty.is_integer() && s_ty != SemType::Error {
                                            self.push_error_at(src, self.expr_span(arena, start), format!("Range start must be an integer, found {:?}", s_ty));
                                        }
                                        if !e_ty.is_integer() && e_ty != SemType::Error {
                                            self.push_error_at(src, self.expr_span(arena, end), format!("Range end must be an integer, found {:?}", e_ty));
                                        }
                                        return SemType::Slice(0);
                                    }
                                }
                                let idx_ty = self.infer_expr_type(sema, arena, src, idx);
                                if !idx_ty.is_integer() && idx_ty != SemType::Error {
                                    self.push_error_at(src, self.expr_span(arena, idx), format!("Index must be an integer, found {:?}", idx_ty));
                                }
                                return SemType::I32;
                            }
                            if sdef.name.contains("Table") || sdef.name.contains("Mock") {
                                return SemType::Struct(sid);
                            }
                        }
                        self.push_error_at(src, self.expr_span(arena, expr_id), format!("Cannot index into struct '{}'", sema.structs[sid as usize].name));
                        SemType::Error
                    }
                    SemType::Error => SemType::Error,
                    other => {
                        self.push_error_at(src, self.expr_span(arena, expr_id), format!("Cannot index expression of type {:?}", other));
                        SemType::Error
                    }
                }
            }
            ExprKind::FieldAccess(base, field_span) => {
                if let Some(eid) = self.get_enum_id(sema, arena, src, base) {
                    let edef = &sema.enums[eid as usize];
                    let fname = &src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                    if edef.variant_map.contains_key(fname) {
                        return SemType::Enum(eid);
                    } else {
                        self.push_error_at(src, field_span, format!("Enum '{}' has no variant '{}'", edef.name, fname));
                        return SemType::Error;
                    }
                }
                if let Some(fid) = self.get_flags_id(sema, arena, src, base) {
                    let fdef = &sema.flags[fid as usize];
                    let fname = &src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                    if fdef.variant_map.contains_key(fname) {
                        return SemType::Flags(fid);
                    } else {
                        self.push_error_at(src, field_span, format!("Flags '{}' has no variant '{}'", fdef.name, fname));
                        return SemType::Error;
                    }
                }
                let fname = &src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                let base_ty = self.infer_expr_type(sema, arena, src, base);
                match base_ty {
                    SemType::Struct(sid) => {
                        let sdef = &sema.structs[sid as usize];
                        if let Some(f) = sdef.get_field(fname) {
                            f.ty
                        } else {
                            self.push_error_at(src, field_span, format!("Struct '{}' has no field '{}'", sdef.name, fname));
                            SemType::Error
                        }
                    }
                    SemType::Table(tid) => {
                        if fname == "rows" || fname == "count" || fname == "capacity" || fname == "len" {
                            return SemType::I32;
                        }
                        let tdef = &sema.tables[tid as usize];
                        if let Some(col) = tdef.columns.iter().find(|c| c.name == fname) {
                            let elem_id = sema.type_id_of(col.ty);
                            return SemType::Slice(elem_id);
                        } else if let Some(&sid) = tdef.struct_columns.get(fname) {
                            let elem_id = sema.type_id_of(SemType::Struct(sid));
                            return SemType::Slice(elem_id);
                        } else {
                            self.push_error_at(src, field_span, format!("Table '{}' has no column '{}'", tdef.name, fname));
                            SemType::Error
                        }
                    }
                    SemType::Slice(_) => {
                        if fname == "len" {
                            SemType::I32
                        } else if fname == "ptr" {
                            SemType::I64
                        } else {
                            self.push_error_at(src, field_span, format!("Slice has no field '{}'", fname));
                            SemType::Error
                        }
                    }
                    SemType::Enum(eid) => {
                        let edef = &sema.enums[eid as usize];
                        if edef.variant_map.contains_key(fname) {
                            SemType::Enum(eid)
                        } else {
                            self.push_error_at(src, field_span, format!("Enum '{}' has no variant '{}'", edef.name, fname));
                            SemType::Error
                        }
                    }
                    SemType::Flags(fid) => {
                        let fdef = &sema.flags[fid as usize];
                        if fdef.variant_map.contains_key(fname) {
                            SemType::Flags(fid)
                        } else {
                            self.push_error_at(src, field_span, format!("Flags '{}' has no variant '{}'", fdef.name, fname));
                            SemType::Error
                        }
                    }
                    SemType::FieldRef(sid) => {
                        match fname {
                            "name" => SemType::Str,
                            "offset" | "size" => SemType::I32,
                            "type_id" => SemType::U32,
                            "value" => {
                                if (sid as usize) < sema.structs.len() && !sema.structs[sid as usize].fields.is_empty() {
                                    let sdef = &sema.structs[sid as usize];
                                    let first_ty = sdef.fields[0].ty;
                                    if sdef.fields.iter().all(|f| f.ty == first_ty) {
                                        first_ty
                                    } else {
                                        SemType::I64
                                    }
                                } else {
                                    SemType::I64
                                }
                            }
                            _ => {
                                self.push_error_at(src, field_span, format!("FieldRef has no property '{}'", fname));
                                SemType::Error
                            }
                        }
                    }
                    SemType::Error => SemType::Error,
                    other => {
                        self.push_error_at(src, field_span, format!("Cannot access field '{}' on type {:?}", fname, other));
                        SemType::Error
                    }
                }
            }
            ExprKind::MethodCall(base, field_span, args) => {
                let mname = &src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                let static_bname = match arena.exprs[base.0 as usize] {
                    ExprKind::Ident(bs, bl) => {
                        let bn = &src[bs as usize..bs as usize + bl as usize];
                        let is_var = self.vars.iter().any(|v| &src[v.span.0 as usize..v.span.0 as usize + v.span.1 as usize] == bn);
                        if !is_var && !sema.const_map.contains_key(bn) {
                            Some(bn)
                        } else {
                            None
                        }
                    }
                    ExprKind::Path(spans) => {
                        let sl = arena.span_slice(spans);
                        if sl.len() == 1 {
                            let bn = &src[sl[0].0 as usize..sl[0].0 as usize + sl[0].1 as usize];
                            let is_var = self.vars.iter().any(|v| &src[v.span.0 as usize..v.span.0 as usize + v.span.1 as usize] == bn);
                            if !is_var && !sema.const_map.contains_key(bn) {
                                Some(bn)
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    }
                    _ => None,
                };
                if let Some(eid) = self.get_enum_id(sema, arena, src, base) {
                    let edef = &sema.enums[eid as usize];
                    if let Some(&vidx) = edef.variant_map.get(mname) {
                        let vdef = &edef.variants[vidx as usize];
                        let actual_args = arena.expr_slice(args);
                        if actual_args.len() != vdef.payload_types.len() {
                            self.push_error_at(src, field_span, format!("Enum variant '{}.{}' expects {} argument(s), found {}", edef.name, mname, vdef.payload_types.len(), actual_args.len()));
                        }
                        for (i, &a) in actual_args.iter().enumerate() {
                            let aty = self.infer_expr_type(sema, arena, src, a);
                            if let Some(&exp_ty) = vdef.payload_types.get(i) {
                                if !self.types_compatible(sema, aty, exp_ty) && aty != SemType::Error && exp_ty != SemType::Error {
                                    self.push_error_at(src, self.expr_span(arena, a), format!("Argument {} to variant '{}.{}' has type {:?}, expected {:?}", i + 1, edef.name, mname, aty, exp_ty));
                                }
                            }
                        }
                        return SemType::Enum(eid);
                    } else if let Some(&fid) = sema.fn_map.get(&format!("{}.{}", edef.name, mname)) {
                        let f = &sema.functions[fid as usize];
                        let actual_args = arena.expr_slice(args);
                        if actual_args.len() != f.params.len() {
                            self.push_error_at(src, field_span, format!("Function '{}.{}' expects {} argument(s), found {}", edef.name, mname, f.params.len(), actual_args.len()));
                        }
                        for (i, &a) in actual_args.iter().enumerate() {
                            let exp_ty = f.params.get(i).map(|p| p.1);
                            let aty = self.infer_expr_type_with_expected(sema, arena, src, a, exp_ty);
                            if let Some(exp_ty) = exp_ty {
                                if !self.types_compatible(sema, aty, exp_ty) && aty != SemType::Error && exp_ty != SemType::Error {
                                    self.push_error_at(src, self.expr_span(arena, a), format!("Argument {} of '{}.{}' has type {:?}, expected {:?}", i + 1, edef.name, mname, aty, exp_ty));
                                }
                            }
                        }
                        return f.ret_type;
                    } else {
                        self.push_error_at(src, field_span, format!("Enum '{}' has no variant '{}'", edef.name, mname));
                        return SemType::Error;
                    }
                }
                if let Some(bname) = static_bname {
                    if sema.resolve_type_name(bname).is_some() {
                        let qualified = format!("{}.{}", bname, mname);
                        if let Some(&fid) = sema.fn_map.get(&qualified) {
                            let f = &sema.functions[fid as usize];
                            let actual_args = arena.expr_slice(args);
                            if actual_args.len() != f.params.len() {
                                self.push_error_at(src, field_span, format!("Function '{}' expects {} argument(s), found {}", qualified, f.params.len(), actual_args.len()));
                            }
                            for (i, &a) in actual_args.iter().enumerate() {
                                let exp_ty = f.params.get(i).map(|p| p.1);
                                let aty = self.infer_expr_type_with_expected(sema, arena, src, a, exp_ty);
                                if let Some(exp_ty) = exp_ty {
                                    if !self.types_compatible(sema, aty, exp_ty) && aty != SemType::Error && exp_ty != SemType::Error {
                                        self.push_error_at(src, self.expr_span(arena, a), format!("Argument {} of '{}' has type {:?}, expected {:?}", i + 1, qualified, aty, exp_ty));
                                    }
                                }
                            }
                            return f.ret_type;
                        } else {
                            self.push_error_at(src, field_span, format!("Type '{}' has no function '{}'", bname, mname));
                            return SemType::Error;
                        }
                    }
                }
                let base_ty = self.infer_expr_type(sema, arena, src, base);
                if let SemType::Table(tid) = base_ty {
                    if mname == "spawn" {
                        return SemType::I64;
                    } else if mname == "push" {
                        let arg_slice = arena.expr_slice(args);
                        if arg_slice.len() != 1 {
                            self.push_error_at(src, field_span, format!("Method 'push' on table expects 1 argument (row), found {}", arg_slice.len()));
                        } else {
                            let tdef = &sema.tables[tid as usize];
                            let arg_ty = self.infer_expr_type_with_expected(sema, arena, src, arg_slice[0], Some(SemType::Struct(tdef.row_struct_id)));
                            if arg_ty != SemType::Struct(tdef.row_struct_id) && arg_ty != SemType::Error {
                                self.push_error_at(src, self.expr_span(arena, arg_slice[0]), format!("Method 'push' on table '{}' expects row of type '{}.Row', found {:?}", tdef.name, tdef.name, arg_ty));
                            }
                        }
                        return SemType::I32;
                    } else if mname == "destroy" {
                        for &a in arena.expr_slice(args) {
                            self.infer_expr_type(sema, arena, src, a);
                        }
                        return SemType::Bool;
                    } else if mname == "append_all" || mname == "splice" {
                        let arg_slice = arena.expr_slice(args);
                        if arg_slice.len() != 1 {
                            self.push_error_at(src, field_span, format!("Method '{}' expects 1 argument (other table), found {}", mname, arg_slice.len()));
                        } else {
                            let arg_ty = self.infer_expr_type(sema, arena, src, arg_slice[0]);
                            if arg_ty != SemType::Table(tid) && arg_ty != SemType::Error {
                                self.push_error_at(src, self.expr_span(arena, arg_slice[0]), format!("Method '{}' expects table of same type, found {:?}", mname, arg_ty));
                            }
                        }
                        return SemType::Void;
                    } else if mname == "count" || mname == "rows" || mname == "capacity" {
                        return SemType::I32;
                    }
                }
                let actual_args = arena.expr_slice(args);
                if is_len_intrinsic(mname) {
                    let mut all_args = [base; 4];
                    let total_len = 1 + actual_args.len();
                    if total_len <= 4 {
                        for (i, &arg) in actual_args.iter().enumerate() {
                            all_args[1 + i] = arg;
                        }
                        let res = self.infer_len_intrinsic(sema, arena, src, field_span, &all_args[..total_len]);
                        if !actual_args.is_empty() {
                            self.push_error_at(
                                src,
                                field_span,
                                format!("Method '.len()' takes 0 arguments, found {} (use 'x.len()')", actual_args.len()),
                            );
                        }
                        return res;
                    } else {
                        self.push_error_at(src, field_span, format!("Too many arguments to method '{}'", mname));
                        return SemType::Error;
                    }
                }
                if mname == "sum" || mname == "any" || mname == "all" || ((mname == "min" || mname == "max") && actual_args.is_empty()) {
                    let base_ty = self.infer_expr_type(sema, arena, src, base);
                    if base_ty != SemType::Error && !matches!(base_ty, SemType::Slice(_)) {
                        self.push_error_at(
                            src,
                            field_span,
                            format!(
                                "'.{}()' is a table column reduction and cannot be called on {:?}{}",
                                mname,
                                base_ty,
                                if mname == "min" || mname == "max" {
                                    format!(" (for two values, use '{}(a, b)' or 'a.{}(b)')", mname, mname)
                                } else {
                                    String::new()
                                }
                            ),
                        );
                        return SemType::Error;
                    }
                    if !actual_args.is_empty() {
                        self.push_error_at(
                            src,
                            field_span,
                            format!("Table column reduction '.{}()' expects 0 arguments, found {}", mname, actual_args.len()),
                        );
                        for &a in actual_args {
                            self.infer_expr_type(sema, arena, src, a);
                        }
                        return SemType::Error;
                    }
                    return SemType::I32;
                }
                if let Some(intrinsic) = match_math_intrinsic(mname) {
                    let mut all_args = [base; 4];
                    let total_len = 1 + actual_args.len();
                    if total_len <= 4 {
                        for (i, &arg) in actual_args.iter().enumerate() {
                            all_args[1 + i] = arg;
                        }
                        return self.infer_math_intrinsic(sema, arena, src, intrinsic, field_span, &all_args[..total_len]);
                    } else {
                        self.push_error_at(src, field_span, format!("Too many arguments to method '{}'", mname));
                        return SemType::Error;
                    }
                }
                if let Some(intrinsic) = match_reflect_intrinsic(mname) {
                    let mut all_args = [base; 4];
                    let total_len = 1 + actual_args.len();
                    if total_len <= 4 {
                        for (i, &arg) in actual_args.iter().enumerate() {
                            all_args[1 + i] = arg;
                        }
                        return self.infer_reflect_intrinsic(sema, arena, src, intrinsic, field_span, &all_args[..total_len]);
                    } else {
                        self.push_error_at(src, field_span, format!("Too many arguments to method '{}'", mname));
                        return SemType::Error;
                    }
                }
                if mname == "alloc_bytes" {
                    let _ = self.infer_expr_type(sema, arena, src, base);
                    let actual_args = arena.expr_slice(args);
                    if !actual_args.is_empty() {
                        self.infer_expr_type(sema, arena, src, actual_args[0]);
                    }
                    return SemType::Slice(TYPE_U8);
                }
                if mname == "alloc_slice" {
                    let _ = self.infer_expr_type(sema, arena, src, base);
                    let actual_args = arena.expr_slice(args);
                    if actual_args.len() >= 2 {
                        let type_expr = actual_args[0];
                        let count_expr = actual_args[1];
                        self.infer_expr_type(sema, arena, src, count_expr);
                        if let ExprKind::Ident(s, l) = arena.exprs[type_expr.0 as usize] {
                            let tname = &src[s as usize..s as usize + l as usize];
                            if let Some(elem_ty) = sema.resolve_type_name(tname) {
                                let tid = sema.type_id_of(elem_ty);
                                return SemType::Slice(tid);
                            }
                        }
                    } else if !actual_args.is_empty() {
                        self.infer_expr_type(sema, arena, src, actual_args[0]);
                    }
                    return SemType::Slice(TYPE_I32);
                }
                if is_runtime_builtin(mname) {
                    let base_ty = self.infer_expr_type(sema, arena, src, base);
                    if mname == "debug" {
                        self.has_debug_calls = true;
                        if !actual_args.is_empty() {
                            self.push_error_at(
                                src,
                                field_span,
                                format!("Method '.debug()' takes 0 arguments, found {}", actual_args.len()),
                            );
                            for &a in actual_args {
                                self.infer_expr_type(sema, arena, src, a);
                            }
                            return SemType::Error;
                        }
                        return base_ty;
                    }
                    if mname == "print" || mname == "write" {
                        let base_span = self.expr_span(arena, base);
                        self.validate_printable_type(sema, src, base_span, base_ty, mname);
                        for &a in arena.expr_slice(args) {
                            let arg_ty = self.infer_expr_type(sema, arena, src, a);
                            let arg_span = self.expr_span(arena, a);
                            self.validate_printable_type(sema, src, arg_span, arg_ty, mname);
                        }
                        return SemType::Void;
                    }
                    for &a in arena.expr_slice(args) {
                        self.infer_expr_type(sema, arena, src, a);
                    }
                    return runtime_builtin_return_type(mname);
                }
                let mut curr = base;
                let mut target_fid = None;
                loop {
                    match arena.exprs[curr.0 as usize] {
                        ExprKind::MethodCall(inner_base, inner_mspan, _) => {
                            let inner_mname = &src[inner_mspan.0 as usize..inner_mspan.0 as usize + inner_mspan.1 as usize];
                            let mut resolved_fid = None;
                            if let ExprKind::Ident(bs, bl) = arena.exprs[inner_base.0 as usize] {
                                let bn = &src[bs as usize..bs as usize + bl as usize];
                                let is_var = self.vars.iter().any(|v| &src[v.span.0 as usize..v.span.0 as usize + v.span.1 as usize] == bn);
                                if !is_var && !sema.const_map.contains_key(bn) && sema.resolve_type_name(bn).is_some() {
                                    resolved_fid = sema.fn_map.get(&format!("{}.{}", bn, inner_mname)).copied();
                                }
                            }
                            if resolved_fid.is_none() {
                                resolved_fid = sema.fn_map.get(inner_mname).copied();
                            }
                            if let Some(fid) = resolved_fid {
                                let f = &sema.functions[fid as usize];
                                if f.set_params.iter().any(|sp| sp.name == mname) {
                                    target_fid = Some(fid);
                                    break;
                                }
                            }
                            curr = inner_base;
                        }
                        ExprKind::Call(callee, _) => {
                            if let ExprKind::Ident(cs, cl) = arena.exprs[callee.0 as usize] {
                                let cname = &src[cs as usize..cs as usize + cl as usize];
                                if let Some(&fid) = sema.fn_map.get(cname) {
                                    let f = &sema.functions[fid as usize];
                                    if f.set_params.iter().any(|sp| sp.name == mname) {
                                        target_fid = Some(fid);
                                        break;
                                    }
                                }
                            }
                            break;
                        }
                        _ => break,
                    }
                }
                if let Some(fid) = target_fid {
                    let f = &sema.functions[fid as usize];
                    if let Some(sp) = f.set_params.iter().find(|sp| sp.name == mname) {
                        let actual_args = arena.expr_slice(args);
                        if actual_args.len() != 1 {
                            self.push_error_at(src, field_span, format!("Setter method '{}' expects 1 argument, found {}", mname, actual_args.len()));
                        } else {
                            let aty = self.infer_expr_type_with_expected(sema, arena, src, actual_args[0], Some(sp.ty));
                            if !self.types_compatible(sema, aty, sp.ty) && aty != SemType::Error && sp.ty != SemType::Error {
                                self.push_error_at(src, self.expr_span(arena, actual_args[0]), format!("Setter method '{}' expects argument of type {:?}, found {:?}", mname, sp.ty, aty));
                            }
                        }
                    }
                    return sema.functions[fid as usize].ret_type;
                }
                let ufcs_fid = sema
                    .type_name_of(base_ty)
                    .and_then(|tname| sema.fn_map.get(&format!("{}.{}", tname, mname)).copied())
                    .or_else(|| sema.fn_map.get(mname).copied());
                if let Some(fid) = ufcs_fid {
                    let f = &sema.functions[fid as usize];
                    let actual_args = arena.expr_slice(args);
                    if 1 + actual_args.len() != f.params.len() {
                        self.push_error_at(src, field_span, format!("Method '{}' expects {} argument(s), found {}", mname, f.params.len().saturating_sub(1), actual_args.len()));
                    }
                    if !f.params.is_empty() {
                        let exp_base_ty = f.params[0].1;
                        if !self.types_compatible(sema, base_ty, exp_base_ty) && base_ty != SemType::Error && exp_base_ty != SemType::Error {
                            self.push_error_at(src, self.expr_span(arena, base), format!("Receiver for method '{}' has type {:?}, expected {:?}", mname, base_ty, exp_base_ty));
                        }
                    }
                    for (i, &a) in actual_args.iter().enumerate() {
                        let exp_ty = if 1 + i < f.params.len() { Some(f.params[1 + i].1) } else { None };
                        let aty = self.infer_expr_type_with_expected(sema, arena, src, a, exp_ty);
                        if let Some(exp_ty) = exp_ty {
                            if !self.types_compatible(sema, aty, exp_ty) && aty != SemType::Error && exp_ty != SemType::Error {
                                self.push_error_at(src, self.expr_span(arena, a), format!("Argument {} of method '{}' has type {:?}, expected {:?}", i + 1, mname, aty, exp_ty));
                            }
                        }
                    }
                    return f.ret_type;
                }
                for f in &sema.functions {
                    if let Some(sp) = f.set_params.iter().find(|sp| sp.name == mname) {
                        let actual_args = arena.expr_slice(args);
                        if actual_args.len() != 1 {
                            self.push_error_at(src, field_span, format!("Setter method '{}' expects 1 argument, found {}", mname, actual_args.len()));
                        } else {
                            let aty = self.infer_expr_type_with_expected(sema, arena, src, actual_args[0], Some(sp.ty));
                            if !self.types_compatible(sema, aty, sp.ty) && aty != SemType::Error && sp.ty != SemType::Error {
                                self.push_error_at(src, self.expr_span(arena, actual_args[0]), format!("Setter method '{}' expects argument of type {:?}, found {:?}", mname, sp.ty, aty));
                            }
                        }
                        return f.ret_type;
                    }
                }
                self.push_error_at(src, field_span, format!("Unknown method '{}' on type {:?}", mname, base_ty));
                SemType::Error
            }
            ExprKind::OrReturn { expr, error_override } => {
                let expr_ty = self.infer_expr_type(sema, arena, src, expr);
                if expr_ty == SemType::Error {
                    return SemType::Error;
                }
                let (ok_ty, err_ty) = match expr_ty {
                    SemType::Enum(eid) if (eid as usize) < sema.enums.len() => {
                        let edef = &sema.enums[eid as usize];
                        if edef.name == "Result" || edef.name.starts_with("Result[") {
                            let ok_t = edef.variant_map.get("Ok")
                                .and_then(|&idx| edef.variants.get(idx as usize))
                                .and_then(|v| v.payload_types.first().copied())
                                .unwrap_or(SemType::I64);
                            let err_e = edef.variant_map.get("Err")
                                .and_then(|&idx| edef.variants.get(idx as usize))
                                .and_then(|v| v.payload_types.first().copied())
                                .unwrap_or(SemType::I64);
                            (ok_t, err_e)
                        } else {
                            self.push_error_at(src, self.expr_span(arena, expr), format!("'or_return' expects a Result type, found enum '{}'", edef.name));
                            return SemType::Error;
                        }
                    }
                    other => {
                        self.push_error_at(src, self.expr_span(arena, expr), format!("'or_return' expects a Result type, found {:?}", other));
                        return SemType::Error;
                    }
                };

                if let Some(caller_ret) = self.current_ret_type {
                    if caller_ret != SemType::Error {
                        let caller_err_ty = match caller_ret {
                            SemType::Enum(ret_eid) if (ret_eid as usize) < sema.enums.len() => {
                                let ret_edef = &sema.enums[ret_eid as usize];
                                if ret_edef.name == "Result" || ret_edef.name.starts_with("Result[") {
                                    ret_edef.variant_map.get("Err")
                                        .and_then(|&idx| ret_edef.variants.get(idx as usize))
                                        .and_then(|v| v.payload_types.first().copied())
                                        .unwrap_or(SemType::I64)
                                } else {
                                    self.push_error_at(src, self.expr_span(arena, expr_id), format!("Cannot use 'or_return' in function returning non-Result type {:?}", caller_ret));
                                    return SemType::Error;
                                }
                            }
                            other => {
                                self.push_error_at(src, self.expr_span(arena, expr_id), format!("Cannot use 'or_return' in function returning non-Result type {:?}", other));
                                return SemType::Error;
                            }
                        };

                        if let Some(override_e) = error_override {
                            let override_ty = self.infer_expr_type(sema, arena, src, override_e);
                            if override_ty != SemType::Error && !self.types_compatible(sema, override_ty, caller_err_ty) {
                                self.push_error_at(src, self.expr_span(arena, override_e), format!("Error override type {:?} is incompatible with function error return type {:?}", override_ty, caller_err_ty));
                            }
                        } else if !self.types_compatible(sema, err_ty, caller_err_ty) {
                            self.push_error_at(src, self.expr_span(arena, expr), format!("Result error type {:?} is incompatible with function error return type {:?}", err_ty, caller_err_ty));
                        }
                    }
                } else {
                    self.push_error_at(src, self.expr_span(arena, expr_id), "Cannot use 'or_return' outside of a function returning Result".to_string());
                    return SemType::Error;
                }

                ok_ty
            }
            ExprKind::OrElse { expr, fallback } => {
                let expr_ty = self.infer_expr_type(sema, arena, src, expr);
                if expr_ty == SemType::Error {
                    return SemType::Error;
                }
                let ok_ty = match expr_ty {
                    SemType::Enum(eid) if (eid as usize) < sema.enums.len() => {
                        let edef = &sema.enums[eid as usize];
                        if edef.name == "Result" || edef.name.starts_with("Result[") {
                            edef.variant_map.get("Ok")
                                .and_then(|&idx| edef.variants.get(idx as usize))
                                .and_then(|v| v.payload_types.first().copied())
                                .unwrap_or(SemType::I64)
                        } else {
                            self.push_error_at(src, self.expr_span(arena, expr), format!("'or_else' expects a Result type, found enum '{}'", edef.name));
                            return SemType::Error;
                        }
                    }
                    other => {
                        self.push_error_at(src, self.expr_span(arena, expr), format!("'or_else' expects a Result type, found {:?}", other));
                        return SemType::Error;
                    }
                };

                let fallback_ty = self.infer_expr_type(sema, arena, src, fallback);
                if fallback_ty != SemType::Error && !self.types_compatible(sema, fallback_ty, ok_ty) {
                    self.push_error_at(src, self.expr_span(arena, fallback), format!("Fallback expression of type {:?} is incompatible with Result Ok type {:?}", fallback_ty, ok_ty));
                }

                ok_ty
            }
            ExprKind::If(cond, then_body, else_body) => {
                let cond_ty = self.infer_expr_type(sema, arena, src, cond);
                if cond_ty != SemType::Bool && cond_ty != SemType::Error && cond_ty != SemType::Void {
                    self.push_error_at(src, self.expr_span(arena, cond), "If condition must be a bool".to_string());
                }
                let cur_end = self.current_scope_end(0);
                if else_body.is_empty() {
                    let _ = self.infer_scoped_block(sema, arena, src, then_body, cur_end, None);
                    return SemType::Void;
                }
                let then_ty = self.infer_scoped_block(sema, arena, src, then_body, cur_end, expected_ty);
                let else_ty = self.infer_scoped_block(sema, arena, src, else_body, cur_end, expected_ty);
                self.join_two_branches(sema, arena, src, expr_id, "If-else", then_body, else_body, then_ty, else_ty, expected_ty)
            }
            ExprKind::IfLet(pat, expr, then_body, else_body) => {
                let expr_ty = if (expr.0 as usize) < arena.exprs.len() && matches!(arena.exprs[expr.0 as usize], ExprKind::IndexAccess(..)) {
                    if let ExprKind::IndexAccess(tbl_expr, h_expr) = arena.exprs[expr.0 as usize] {
                        let _tbl_ty = self.infer_expr_type(sema, arena, src, tbl_expr);
                        let h_ty = self.infer_expr_type(sema, arena, src, h_expr);
                        if !matches!(h_ty, SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64 | SemType::Error | SemType::Void) {
                            self.push_error_at(src, self.expr_span(arena, h_expr), format!("Table handle index must be an integer, found {:?}", h_ty));
                        }
                        SemType::I32
                    } else {
                        SemType::I32
                    }
                } else {
                    self.infer_expr_type(sema, arena, src, expr)
                };
                let cur_end = self.current_scope_end(0);
                let then_end = self.block_end_offset(arena, then_body, cur_end);
                let var_mark = self.vars.len();
                self.scope_stack.push(then_end);
                self.register_pattern_vars(sema, arena, src, pat, expr_ty);
                self.check_pattern_type(sema, arena, src, pat, expr_ty);
                let then_ty = self.infer_block_type_with_expected(sema, arena, src, then_body, expected_ty);
                self.scope_stack.pop();
                self.vars.truncate(var_mark);
                if else_body.is_empty() {
                    return SemType::Void;
                }
                let else_ty = self.infer_scoped_block(sema, arena, src, else_body, cur_end, expected_ty);
                self.join_two_branches(sema, arena, src, expr_id, "If-let", then_body, else_body, then_ty, else_ty, expected_ty)
            }
            ExprKind::Match(expr, arms) => {
                let expr_ty = self.infer_expr_type(sema, arena, src, expr);
                let arm_slice = arena.match_arm_slice(arms);
                if arm_slice.is_empty() {
                    self.push_error_at(src, self.expr_span(arena, expr_id), "Match expression must have at least one arm".to_string());
                    return SemType::Error;
                }
                let cur_end = self.current_scope_end(0);
                let mut arm_results: Vec<(SemType, bool, Option<ExprId>)> = Vec::with_capacity(arm_slice.len());
                let mut concrete_non_lit_ty: Option<SemType> = None;

                for arm in arm_slice {
                    let arm_end = self.block_end_offset(arena, arm.body, cur_end);
                    let var_mark = self.vars.len();
                    self.scope_stack.push(arm_end);
                    self.register_pattern_vars(sema, arena, src, arm.pat, expr_ty);
                    self.check_pattern_type(sema, arena, src, arm.pat, expr_ty);
                    if let Some(guard) = arm.guard {
                        let guard_ty = self.infer_expr_type(sema, arena, src, guard);
                        if guard_ty != SemType::Bool && guard_ty != SemType::Error {
                            self.push_error_at(src, self.expr_span(arena, guard), format!("Match guard expression must have type Bool, found {:?}", guard_ty));
                        }
                    }
                    let arm_lit = Self::block_tail_literal_expr(arena, arm.body);
                    let arm_ty = self.infer_block_type_with_expected(sema, arena, src, arm.body, expected_ty);
                    let arm_term = self.block_terminates(arena, arm.body);
                    self.scope_stack.pop();
                    self.vars.truncate(var_mark);

                    if !arm_term && arm_lit.is_none() && arm_ty != SemType::Void && arm_ty != SemType::Error {
                        concrete_non_lit_ty = match concrete_non_lit_ty {
                            Some(prev) => self.common_branch_type(sema, prev, arm_ty).or(Some(prev)),
                            None => Some(arm_ty),
                        };
                    }
                    arm_results.push((arm_ty, arm_term, arm_lit));
                }

                let mut joined_ty: Option<SemType> = None;
                for (mut arm_ty, arm_term, arm_lit) in arm_results {
                    if arm_term {
                        continue;
                    }
                    if expected_ty.is_none() {
                        if let (Some(lit_e), Some(target)) = (arm_lit, concrete_non_lit_ty) {
                            arm_ty = self.infer_expr_type_with_expected(sema, arena, src, lit_e, Some(target));
                        }
                    }
                    if let Some(exp) = joined_ty {
                        if let Some(next) = self.common_branch_type(sema, exp, arm_ty) {
                            joined_ty = Some(next);
                        } else {
                            self.push_error_at(src, self.expr_span(arena, expr_id), format!("Match arm type mismatch: expected {:?}, found {:?}", exp, arm_ty));
                        }
                    } else {
                        joined_ty = Some(arm_ty);
                    }
                }
                self.check_match_exhaustiveness(sema, arena, src, expr_ty, arms, self.expr_span(arena, expr_id));
                joined_ty.unwrap_or(SemType::Void)
            }
            ExprKind::GenericInst(base, _) => self.infer_expr_type(sema, arena, src, base),
            ExprKind::Spawn(sub) => {
                if let Err(e) = self.check_suspension_safety(src) {
                    self.push_error_at(src, self.expr_span(arena, sub), e);
                }
                let _ = self.infer_expr_type(sema, arena, src, sub);
                SemType::I64
            }
            ExprKind::Cast(sub, target_type_id) => {
                let from_ty = self.infer_expr_type(sema, arena, src, sub);
                let to_ty = sema.resolve_ast_type(arena, src, target_type_id);
                if from_ty == SemType::Error || to_ty == SemType::Error {
                    return SemType::Error;
                }
                if !from_ty.can_cast_to(to_ty) {
                    self.push_error_at(src, self.expr_span(arena, expr_id), format!("Cannot cast type {:?} to {:?}", from_ty, to_ty));
                    return SemType::Error;
                }
                to_ty
            }
        }
    }

    fn check_pattern_type(&mut self, sema: &Sema, arena: &AstArena, src: &str, pat_id: PatternId, expr_ty: SemType) {
        if (pat_id.0 as usize) >= arena.patterns.len() || expr_ty == SemType::Error {
            return;
        }
        let pspan = self.pattern_span(arena, pat_id);
        match arena.patterns[pat_id.0 as usize] {
            PatternKind::Wildcard => {}
            PatternKind::LitInt(_) | PatternKind::Range(_, _) => {
                let is_int = matches!(expr_ty, SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64);
                if !is_int {
                    self.push_error_at(src, pspan, format!("Integer pattern cannot match expression of type {:?}", expr_ty));
                }
            }
            PatternKind::LitString(_, _) => {
                if expr_ty != SemType::Str {
                    self.push_error_at(src, pspan, format!("String pattern cannot match expression of type {:?}", expr_ty));
                }
            }
            PatternKind::LitBool(_) => {
                if expr_ty != SemType::Bool {
                    self.push_error_at(src, pspan, format!("Boolean pattern cannot match expression of type {:?}", expr_ty));
                }
            }
            PatternKind::Ident(span) => {
                let pname = &src[span.0 as usize..span.0 as usize + span.1 as usize];
                if pname == "_" {
                    return;
                }
                if let SemType::Enum(eid) = expr_ty {
                    let edef = &sema.enums[eid as usize];
                    if !edef.variant_map.contains_key(pname) {
                        // Catch-all variable
                    }
                }
            }
            PatternKind::Path(s1, s2) => {
                if let SemType::Enum(eid) = expr_ty {
                    let edef = &sema.enums[eid as usize];
                    let vname = &src[s2.0 as usize..s2.0 as usize + s2.1 as usize];
                    if !edef.variant_map.contains_key(vname) {
                        self.push_error_at(src, s2, format!("Enum '{}' has no variant '{}'", edef.name, vname));
                    }
                } else if expr_ty.is_integer() {
                    let ename = &src[s1.0 as usize..s1.0 as usize + s1.1 as usize];
                    let vname = &src[s2.0 as usize..s2.0 as usize + s2.1 as usize];
                    if let Some(&eid) = sema.enum_map.get(ename) {
                        let edef = &sema.enums[eid as usize];
                        if !edef.is_unit() {
                            self.push_error_at(src, pspan, format!("Enum pattern '{}' with payload cannot match integer type {:?}", ename, expr_ty));
                        } else if !edef.variant_map.contains_key(vname) {
                            self.push_error_at(src, s2, format!("Enum '{}' has no variant '{}'", edef.name, vname));
                        }
                    } else {
                        self.push_error_at(src, pspan, format!("Enum pattern cannot match expression of type {:?}", expr_ty));
                    }
                } else {
                    self.push_error_at(src, pspan, format!("Enum pattern cannot match expression of type {:?}", expr_ty));
                }
            }
            PatternKind::TupleOrCall(vspan, sub_pats) => {
                if let SemType::Enum(eid) = expr_ty {
                    let edef = &sema.enums[eid as usize];
                    let raw = &src[vspan.0 as usize..vspan.0 as usize + vspan.1 as usize];
                    let vname = if let Some(dot_idx) = raw.rfind('.') {
                        &raw[dot_idx + 1..]
                    } else {
                        raw
                    };
                    if let Some(&vidx) = edef.variant_map.get(vname) {
                        let vdef = &edef.variants[vidx as usize];
                        let subs = arena.pattern_slice(sub_pats);
                        if subs.len() != vdef.payload_types.len() {
                            self.push_error_at(src, vspan, format!("Enum variant '{}.{}' expects {} pattern argument(s), found {}", edef.name, vname, vdef.payload_types.len(), subs.len()));
                        } else {
                            for (i, &sub) in subs.iter().enumerate() {
                                self.check_pattern_type(sema, arena, src, sub, vdef.payload_types[i]);
                            }
                        }
                    } else {
                        self.push_error_at(src, vspan, format!("Enum '{}' has no variant '{}'", edef.name, vname));
                    }
                } else {
                    self.push_error_at(src, pspan, format!("Enum pattern cannot match expression of type {:?}", expr_ty));
                }
            }
            PatternKind::Typed(_, _) => {}
            PatternKind::Or(sub_pats) => {
                for &sub in arena.pattern_slice(sub_pats) {
                    self.check_pattern_type(sema, arena, src, sub, expr_ty);
                }
            }
        }
    }

    fn check_match_exhaustiveness(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        expr_ty: SemType,
        arms: List<MatchArm>,
        match_span: (u32, u32),
    ) {
        if let SemType::Enum(eid) = expr_ty {
            if (eid as usize) >= sema.enums.len() {
                return;
            }
            let edef = &sema.enums[eid as usize];
            let mut has_catchall = false;
            let mut matched_variants = FxHashSet::default();
            for arm in arena.match_arm_slice(arms) {
                if arm.guard.is_some() {
                    continue;
                }
                if (arm.pat.0 as usize) < arena.patterns.len() {
                    match arena.patterns[arm.pat.0 as usize] {
                        PatternKind::Wildcard => {
                            has_catchall = true;
                        }
                        PatternKind::Ident(span) => {
                            let pname = &src[span.0 as usize..span.0 as usize + span.1 as usize];
                            if pname == "_" {
                                has_catchall = true;
                            } else if edef.variant_map.contains_key(pname) {
                                matched_variants.insert(pname);
                            } else {
                                has_catchall = true;
                            }
                        }
                        PatternKind::Path(_, vspan) => {
                            let raw = &src[vspan.0 as usize..vspan.0 as usize + vspan.1 as usize];
                            let vname = if let Some(dot_idx) = raw.rfind('.') {
                                &raw[dot_idx + 1..]
                            } else {
                                raw
                            };
                            matched_variants.insert(vname);
                        }
                        PatternKind::TupleOrCall(vspan, _) => {
                            let raw = &src[vspan.0 as usize..vspan.0 as usize + vspan.1 as usize];
                            let vname = if let Some(dot_idx) = raw.rfind('.') {
                                &raw[dot_idx + 1..]
                            } else {
                                raw
                            };
                            matched_variants.insert(vname);
                        }
                        PatternKind::Typed(_, _) => {
                            has_catchall = true;
                        }
                        PatternKind::Or(sub_pats) => {
                            for &sub in arena.pattern_slice(sub_pats) {
                                if (sub.0 as usize) < arena.patterns.len() {
                                    match arena.patterns[sub.0 as usize] {
                                        PatternKind::Wildcard => has_catchall = true,
                                        PatternKind::Ident(span) => {
                                            let pname = &src[span.0 as usize..span.0 as usize + span.1 as usize];
                                            if pname == "_" {
                                                has_catchall = true;
                                            } else if edef.variant_map.contains_key(pname) {
                                                matched_variants.insert(pname);
                                            } else {
                                                has_catchall = true;
                                            }
                                        }
                                        PatternKind::Path(_, vspan) | PatternKind::TupleOrCall(vspan, _) => {
                                            let raw = &src[vspan.0 as usize..vspan.0 as usize + vspan.1 as usize];
                                            let vname = if let Some(dot_idx) = raw.rfind('.') {
                                                &raw[dot_idx + 1..]
                                            } else {
                                                raw
                                            };
                                            matched_variants.insert(vname);
                                        }
                                        _ => {}
                                    }
                                }
                            }
                        }
                        PatternKind::LitInt(_) | PatternKind::LitString(_, _) | PatternKind::LitBool(_) | PatternKind::Range(_, _) => {}
                    }
                }
            }
            if !has_catchall {
                let mut matched_discs = FxHashSet::default();
                for &vname in &matched_variants {
                    if let Some(d) = edef.variant_discriminant(vname) {
                        matched_discs.insert(d);
                    }
                }
                for v in &edef.variants {
                    if !matched_variants.contains(v.name.as_str()) && !matched_discs.contains(&v.discriminant) {
                        self.push_error_at(src, match_span, format!("Non-exhaustive match: variant '{}.{}' not covered", edef.name, v.name));
                    }
                }
            }
        }
    }

    fn register_pattern_vars(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        pat_id: PatternId,
        expected_ty: SemType,
    ) {
        if (pat_id.0 as usize) >= arena.patterns.len() {
            return;
        }
        match arena.patterns[pat_id.0 as usize] {
            PatternKind::Wildcard
            | PatternKind::LitInt(_)
            | PatternKind::LitString(_, _)
            | PatternKind::LitBool(_)
            | PatternKind::Range(_, _) => {}
            PatternKind::Ident(span) => {
                let name = &src[span.0 as usize..span.0 as usize + span.1 as usize];
                if name == "_" {
                    return;
                }
                if let SemType::Enum(eid) = expected_ty {
                    if (eid as usize) < sema.enums.len() {
                        let edef = &sema.enums[eid as usize];
                        if edef.variant_map.contains_key(name) {
                            return;
                        }
                    }
                }
                let var_ty = if expected_ty != SemType::Error && expected_ty != SemType::Void {
                    expected_ty
                } else {
                    SemType::I32
                };
                self.vars.push(VarInfo::new(src, span, var_ty, PassMode::Own));
                let scope_end = self.current_scope_end(span.0 + span.1);
                self.push_symbol(name.to_string(), span, (span.0, scope_end), var_ty, PassMode::Own, LocalSymbolKind::PatternBinding);
            }
            PatternKind::Path(_, _) => {}
            PatternKind::TupleOrCall(vspan, sub_pats) => {
                let subs = arena.pattern_slice(sub_pats);
                let raw = &src[vspan.0 as usize..vspan.0 as usize + vspan.1 as usize];
                let vname = if let Some(dot_idx) = raw.rfind('.') {
                    &raw[dot_idx + 1..]
                } else {
                    raw
                };
                let mut payload_types: Option<&Vec<SemType>> = None;
                if let SemType::Enum(eid) = expected_ty {
                    if (eid as usize) < sema.enums.len() {
                        let edef = &sema.enums[eid as usize];
                        if let Some(&vidx) = edef.variant_map.get(vname) {
                            payload_types = Some(&edef.variants[vidx as usize].payload_types);
                        }
                    }
                }
                if payload_types.is_none() {
                    for e in &sema.enums {
                        if let Some(&vidx) = e.variant_map.get(vname) {
                            payload_types = Some(&e.variants[vidx as usize].payload_types);
                            break;
                        }
                    }
                }
                for (i, &sub) in subs.iter().enumerate() {
                    let sub_ty = payload_types
                        .and_then(|pt| pt.get(i).copied())
                        .unwrap_or(SemType::I32);
                    self.register_pattern_vars(sema, arena, src, sub, sub_ty);
                }
            }
            PatternKind::Typed(span, ty_id) => {
                let ty = sema.resolve_ast_type(arena, src, ty_id);
                self.vars.push(VarInfo::new(src, span, ty, PassMode::Own));
            }
            PatternKind::Or(sub_pats) => {
                let subs = arena.pattern_slice(sub_pats);
                if !subs.is_empty() {
                    self.register_pattern_vars(sema, arena, src, subs[0], expected_ty);
                }
            }
        }
    }

    pub fn check_stmts(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        stmts: List<StmtId>,
        ret_type: SemType,
        from_source: Option<&str>,
        is_outer_last: bool,
        fname: &str,
    ) -> FlowStatus {
        let mut status = FlowStatus::Fallthrough;
        let stmt_slice = arena.stmt_slice(stmts);
        for (i, &s) in stmt_slice.iter().enumerate() {
            let is_last = is_outer_last && (i + 1 == stmt_slice.len());
            let s_status = self.check_stmt(sema, arena, src, s, ret_type, from_source, is_last, fname);
            if status == FlowStatus::Fallthrough {
                status = s_status;
            }
        }
        status
    }

    pub fn validate_function(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        fn_id: u32,
        body: List<StmtId>,
    ) {
        let from_source_span = sema.functions[fn_id as usize].from_source;
        let from_source = from_source_span.map(|sp| &src[sp.0 as usize..sp.0 as usize + sp.1 as usize]);
        self.vars.clear();

        let fdef = &sema.functions[fn_id as usize];
        let func_end = self.scope_stack.last().copied().unwrap_or_else(|| {
            self.block_end_offset(arena, body, fdef.name_span.0 + fdef.name_span.1)
        });

        for (pspan, pty, mode) in &fdef.params {
            self.vars.push(VarInfo::new(src, *pspan, *pty, *mode));
            let pname = src[pspan.0 as usize..pspan.0 as usize + pspan.1 as usize].to_string();
            self.push_symbol(pname, *pspan, (fdef.name_span.0, func_end), *pty, *mode, LocalSymbolKind::Parameter);
        }

        for sp in &fdef.set_params {
            if sp.hidden_in_body {
                continue;
            }
            self.vars.push(VarInfo::new(src, sp.span, sp.ty, PassMode::Borrow));
            let spname = sp.name.clone();
            self.push_symbol(spname, sp.span, (fdef.name_span.0, func_end), sp.ty, PassMode::Borrow, LocalSymbolKind::SetParameter);
        }

        for binding in &fdef.set_struct_bindings {
            let bty = SemType::Struct(binding.struct_id);
            self.vars.push(VarInfo::new(src, binding.span, bty, PassMode::Borrow));
            self.push_symbol(
                binding.alias.clone(),
                binding.span,
                (fdef.name_span.0, func_end),
                bty,
                PassMode::Borrow,
                LocalSymbolKind::SetParameter,
            );
        }

        let ret_type = fdef.ret_type;
        let fname = fdef.name.as_ref();
        let name_span = fdef.name_span;
        self.current_ret_type = Some(ret_type);

        self.scope_stack.push(func_end);
        let flow_status = self.check_stmts(sema, arena, src, body, ret_type, from_source, true, fname);
        self.scope_stack.pop();
        self.current_ret_type = None;
        if ret_type != SemType::Void && flow_status != FlowStatus::Returns && flow_status != FlowStatus::Diverges {
            self.push_error_at(
                src,
                name_span,
                format!(
                    "Function '{}' declared to return '{:?}' does not return a value on all code paths",
                    fname, ret_type
                ),
            );
        }
        self.errors.dedup();
    }

    fn check_stmt(
        &mut self,
        sema: &Sema,
        arena: &AstArena,
        src: &str,
        stmt_id: StmtId,
        ret_type: SemType,
        from_source: Option<&str>,
        is_last: bool,
        fname: &str,
    ) -> FlowStatus {
        match arena.stmts[stmt_id.0 as usize] {
            StmtKind::VarDecl { name, init, ty, is_ref, is_mut } => {
                let declared_ty = ty.map(|t| sema.resolve_ast_type(arena, src, t)).unwrap_or(SemType::Void);
                if declared_ty == SemType::Error {
                    let vname = &src[name.0 as usize..name.0 as usize + name.1 as usize];
                    self.push_error_at(src, name, format!("Variable '{}' has unknown declared type", vname));
                }
                let mut actual_ty = declared_ty;
                if let Some(ie) = init {
                    let exp = if declared_ty != SemType::Void && declared_ty != SemType::Error { Some(declared_ty) } else { None };
                    let init_ty = self.infer_expr_type_with_expected(sema, arena, src, ie, exp);
                    if declared_ty != SemType::Void && !self.types_compatible(sema, init_ty, declared_ty) && init_ty != SemType::Error && declared_ty != SemType::Error {
                        self.push_error_at(src, self.stmt_span(arena, stmt_id), format!("Type mismatch in variable declaration: declared {:?}, initializer has {:?}", declared_ty, init_ty));
                    }
                    if declared_ty == SemType::Void {
                        actual_ty = init_ty;
                    }
                }
                let mode = if is_mut {
                    PassMode::BorrowMut
                } else if is_ref {
                    PassMode::Borrow
                } else {
                    PassMode::Own
                };
                self.vars.push(VarInfo::new(src, name, actual_ty, mode));
                let vname = src[name.0 as usize..name.0 as usize + name.1 as usize].to_string();
                let scope_end = self.current_scope_end(name.0 + name.1);
                self.push_symbol(vname, name, (name.0, scope_end), actual_ty, mode, LocalSymbolKind::Variable);
                FlowStatus::Fallthrough
            }
            StmtKind::Assign { target, op, value } => {
                let target_ty = match arena.exprs[target.0 as usize] {
                    ExprKind::Ident(s, l) => {
                        let name = &src[s as usize..s as usize + l as usize];
                        self.find_var(src, name).map(|idx| self.vars[idx].ty)
                    }
                    _ => {
                        let t = self.infer_expr_type(sema, arena, src, target);
                        if t != SemType::Void && t != SemType::Error {
                            Some(t)
                        } else {
                            None
                        }
                    }
                };
                let val_ty = self.infer_expr_type_with_expected(sema, arena, src, value, target_ty);
                if let ExprKind::Ident(s, l) = arena.exprs[target.0 as usize] {
                    let name = &src[s as usize..s as usize + l as usize];
                    if let Some(idx) = self.find_var(src, name) {
                        let target_ty = self.vars[idx].ty;
                        if target_ty != SemType::Void && val_ty != target_ty && val_ty != SemType::Error && target_ty != SemType::Error {
                            if !(op.is_some() && target_ty == SemType::I32 && val_ty == SemType::Bool) && !self.types_compatible(sema, val_ty, target_ty) {
                                self.push_error_at(src, (s, l), format!("Cannot assign {:?} to variable '{}' of type {:?}", val_ty, name, target_ty));
                            }
                        }
                        self.vars[idx].state = VarState::Init;
                    } else if sema.const_map.contains_key(name) {
                        self.push_error_at(src, (s, l), format!("Cannot assign to constant '{}'", name));
                    } else {
                        self.vars.push(VarInfo::new(src, (s, l), val_ty, PassMode::Own));
                        let scope_end = self.current_scope_end(s + l);
                        self.push_symbol(name.to_string(), (s, l), (s, scope_end), val_ty, PassMode::Own, LocalSymbolKind::Variable);
                    }
                } else if let ExprKind::FieldAccess(_base, field_span) = arena.exprs[target.0 as usize] {
                    let target_ty = self.infer_expr_type(sema, arena, src, target);
                    if target_ty != SemType::Void && target_ty != SemType::Error && val_ty != SemType::Error {
                        if !self.types_compatible(sema, val_ty, target_ty) {
                            let fname = &src[field_span.0 as usize..field_span.0 as usize + field_span.1 as usize];
                            self.push_error_at(src, field_span, format!("Cannot assign {:?} to field '{}' of type {:?}", val_ty, fname, target_ty));
                        }
                    }
                } else if let ExprKind::Path(spans) = arena.exprs[target.0 as usize] {
                    let target_ty = self.infer_expr_type(sema, arena, src, target);
                    if target_ty != SemType::Void && target_ty != SemType::Error && val_ty != SemType::Error {
                        if !self.types_compatible(sema, val_ty, target_ty) {
                            let slice = arena.span_slice(spans);
                            if slice.len() == 2 {
                                let fname = &src[slice[1].0 as usize..slice[1].0 as usize + slice[1].1 as usize];
                                self.push_error_at(src, slice[1], format!("Cannot assign {:?} to field '{}' of type {:?}", val_ty, fname, target_ty));
                            } else {
                                self.push_error_at(src, self.expr_span(arena, target), format!("Cannot assign {:?} to path of type {:?}", val_ty, target_ty));
                            }
                        }
                    }
                } else if let ExprKind::IndexAccess(_, _) = arena.exprs[target.0 as usize] {
                    let elem_ty = self.infer_expr_type(sema, arena, src, target);
                    if elem_ty != SemType::Void && elem_ty != SemType::Error && val_ty != SemType::Error {
                        if !self.types_compatible(sema, val_ty, elem_ty) {
                            self.push_error_at(src, self.expr_span(arena, target), format!("Cannot assign {:?} to indexed element of type {:?}", val_ty, elem_ty));
                        }
                    }
                } else {
                    self.push_error_at(src, self.expr_span(arena, target), "Invalid assignment target (left-hand side must be a variable, field, or index expression)".to_string());
                }
                FlowStatus::Fallthrough
            }
            StmtKind::With { is_mut, target, alias, body } => {
                let is_bare_ident = matches!(arena.exprs[target.0 as usize], ExprKind::Ident(..));
                let is_place = self.is_place_expr(arena, target);
                let root_opt = self.get_scope_root_ident(arena, src, target);
                let var_idx = root_opt.and_then(|r| self.find_var(src, r));
                let var_ty = var_idx.map(|idx| self.vars[idx].ty);
                let var_type_name = var_ty.and_then(|ty| sema.type_name_of(ty));
                let var_scope_bind = var_type_name.and_then(|tn| sema.find_scope_binding(tn));

                let mut inferred_place_ty = None;
                let is_borrow_block = if is_bare_ident {
                    var_scope_bind.is_none()
                } else if is_place {
                    let tty = self.infer_expr_type(sema, arena, src, target);
                    inferred_place_ty = Some(tty);
                    let t_scope_bind = sema.type_name_of(tty).and_then(|tn| sema.find_scope_binding(tn));
                    t_scope_bind.is_none()
                } else {
                    false
                };

                if is_borrow_block {
                    let target_ty = inferred_place_ty.unwrap_or_else(|| self.infer_expr_type(sema, arena, src, target));
                    let mut target_idx = None;
                    if let Some(idx) = var_idx {
                        if is_mut {
                            if let Err(e) = self.check_borrow_mut(src, idx) {
                                self.push_error_at(src, self.expr_span(arena, target), e);
                            } else {
                                target_idx = Some(idx);
                            }
                        } else {
                            if self.vars[idx].state == VarState::Moved {
                                let vname = &src[self.vars[idx].span.0 as usize..self.vars[idx].span.0 as usize + self.vars[idx].span.1 as usize];
                                self.push_error_at(src, self.expr_span(arena, target), format!("Use of moved value: {}", vname));
                            } else if self.vars[idx].state == VarState::ConditionallyMoved {
                                let vname = &src[self.vars[idx].span.0 as usize..self.vars[idx].span.0 as usize + self.vars[idx].span.1 as usize];
                                self.push_error_at(src, self.expr_span(arena, target), format!("Use of conditionally moved value: {}", vname));
                            } else {
                                self.vars[idx].borrow_count += 1;
                                target_idx = Some(idx);
                            }
                        }
                    }
                    let var_mark = self.vars.len();
                    let mut pushed_scope = false;
                    if let Some(alias_span) = alias {
                        if is_mut && !matches!(target_ty, SemType::Struct(_)) && target_ty != SemType::Error && target_ty != SemType::Void {
                            self.push_error_at(src, alias_span, "with mut ... as alias requires a struct place expression".to_string());
                        }
                        let mode = if is_mut { PassMode::BorrowMut } else { PassMode::Borrow };
                        self.vars.push(VarInfo::new(src, alias_span, target_ty, mode));
                        let aname = src[alias_span.0 as usize..alias_span.0 as usize + alias_span.1 as usize].to_string();
                        let cur_end = self.current_scope_end(alias_span.0 + alias_span.1);
                        let b_end = self.block_end_offset(arena, body, cur_end);
                        self.push_symbol(aname, alias_span, (alias_span.0, b_end), target_ty, mode, LocalSymbolKind::Variable);
                        self.scope_stack.push(b_end);
                        pushed_scope = true;
                    }
                    let body_status = self.check_stmts(sema, arena, src, body, ret_type, from_source, false, fname);
                    if pushed_scope {
                        self.scope_stack.pop();
                        self.vars.truncate(var_mark);
                    }
                    if let Some(idx) = target_idx {
                        if self.vars[idx].borrow_count > 0 {
                            self.vars[idx].borrow_count -= 1;
                        }
                    }
                    body_status
                } else {
                    if let Some(alias_span) = alias {
                        self.push_error_at(src, alias_span, "with ... as alias is only supported on place expressions".to_string());
                    }
                    let (receiver_expr, enter_fname) = self.extract_scope_info(arena, src, target);
                    let recv_ty = receiver_expr.map(|r| self.infer_expr_type(sema, arena, src, r));
                    let recv_type_name = recv_ty.and_then(|ty| sema.type_name_of(ty));
                    let target_ty = self.infer_expr_type(sema, arena, src, target);
                    let target_type_name = sema.type_name_of(target_ty);

                    let (type_name_to_check, scope_bind) = if let Some(tname) = recv_type_name {
                        if let Some(bind) = sema.find_scope_binding(tname) {
                            (Some(tname), Some(bind))
                        } else {
                            (Some(tname), target_type_name.and_then(|tn| sema.find_scope_binding(tn)))
                        }
                    } else if let Some(tname) = target_type_name {
                        (Some(tname), sema.find_scope_binding(tname))
                    } else {
                        (None, None)
                    };

                    if let Some(bind) = scope_bind {
                        let exit_fn_opt = bind.resolve_exit_for_method(enter_fname);
                        if let Some(exit_fn) = exit_fn_opt {
                            if let Some(&exit_fid) = sema.fn_map.get(exit_fn) {
                                let fdef = &sema.functions[exit_fid as usize];
                                if fdef.params.is_empty() && receiver_expr.is_some() {
                                    self.push_error_at(src, self.expr_span(arena, target), format!("Scope exit function '{}' expects at least 1 parameter for receiver", exit_fn));
                                }
                            } else {
                                self.push_error_at(src, self.expr_span(arena, target), format!(
                                    "Scope exit function '{}' specified in binding '{} as Scope' not found",
                                    exit_fn, bind.name
                                ));
                            }
                        } else {
                            self.push_error_at(src, self.expr_span(arena, target), format!(
                                "Binding '{} as Scope' does not map an exit function for method '{}'",
                                bind.name, enter_fname.unwrap_or("exit")
                            ));
                        }
                    } else {
                        let type_display = type_name_to_check
                            .or(target_type_name)
                            .or(recv_type_name)
                            .unwrap_or("unknown");
                        self.push_error_at(src, self.expr_span(arena, target), format!(
                            "Type '{}' does not implement protocol 'Scope'. Bind it using 'bind {} as Scope: exit = ...'",
                            type_display, type_display
                        ));
                    }

                    let mut target_idx = None;
                    if let Some(root) = root_opt {
                        if let Some(idx) = self.find_var(src, root) {
                            if let Err(e) = self.check_borrow_mut(src, idx) {
                                self.push_error_at(src, self.expr_span(arena, target), e);
                            } else {
                                target_idx = Some(idx);
                            }
                        }
                    }
                    let body_status = self.check_stmts(sema, arena, src, body, ret_type, from_source, false, fname);
                    if let Some(idx) = target_idx {
                        if self.vars[idx].borrow_count > 0 {
                            self.vars[idx].borrow_count -= 1;
                        }
                    }
                    body_status
                }
            }
            StmtKind::Scope { body } | StmtKind::Parallel { body } | StmtKind::Profile { body, .. } => {
                if matches!(arena.stmts[stmt_id.0 as usize], StmtKind::Parallel { .. }) {
                    if let Err(e) = self.check_suspension_safety(src) {
                        self.push_error_at(src, (0, 0), e);
                    }
                }
                let cur_end = self.current_scope_end(0);
                let b_end = self.block_end_offset(arena, body, cur_end);
                self.scope_stack.push(b_end);
                let st = self.check_stmts(sema, arena, src, body, ret_type, from_source, false, fname);
                self.scope_stack.pop();
                st
            }
            StmtKind::Loop { var, where_cond, body, range, .. } | StmtKind::ParallelLoop { var, where_cond, body, range, .. } => {
                let cur_end = self.current_scope_end(0);
                let loop_body_end = self.block_end_offset(arena, body, cur_end);
                if var.1 == 0 && range.0 != u32::MAX {
                    let cond_ty = self.infer_expr_type(sema, arena, src, range);
                    if cond_ty != SemType::Bool && cond_ty != SemType::Error && cond_ty != SemType::Void {
                        self.push_error_at(src, self.expr_span(arena, range), format!("Loop condition must be a bool, found {:?}", cond_ty));
                    }
                    self.scope_stack.push(loop_body_end);
                    self.check_stmts(sema, arena, src, body, ret_type, from_source, false, fname);
                    self.scope_stack.pop();
                } else if var.1 == 0 && range.0 == u32::MAX {
                    self.scope_stack.push(loop_body_end);
                    self.check_stmts(sema, arena, src, body, ret_type, from_source, false, fname);
                    self.scope_stack.pop();
                } else {
                    let range_ty = self.infer_expr_type(sema, arena, src, range);
                    let is_int_range = matches!(range_ty, SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64);
                    let is_range_expr = (range.0 as usize) < arena.exprs.len() && matches!(arena.exprs[range.0 as usize], ExprKind::Binary(crate::ast::BinaryOp::Range, _, _));
                    let is_slice = matches!(range_ty, SemType::Slice(_));
                    let is_field_ref = matches!(range_ty, SemType::FieldRef(_));
                    let is_slice_struct = if let SemType::Struct(sid) = range_ty {
                        if (sid as usize) < sema.structs.len() {
                            let sdef = &sema.structs[sid as usize];
                            sdef.name.contains("Slice") || (sdef.fields.len() == 2 && sdef.fields[0].name.as_ref() == "ptr")
                        } else {
                            false
                        }
                    } else {
                        false
                    };
                    if !is_int_range && !is_range_expr && !is_slice && !is_field_ref && !is_slice_struct && range_ty != SemType::Error && range_ty != SemType::Void {
                        self.push_error_at(src, self.expr_span(arena, range), format!("Cannot iterate over expression of type {:?}", range_ty));
                    }
                    let loop_var_ty = match range_ty {
                        SemType::FieldRef(sid) => SemType::FieldRef(sid),
                        SemType::Slice(elem_id) => {
                            if (elem_id as usize) < sema.types.len() {
                                sema.types[elem_id as usize]
                            } else {
                                SemType::I32
                            }
                        }
                        _ => SemType::I32,
                    };
                    let var_mark = self.vars.len();
                    self.vars.push(VarInfo::new(src, var, loop_var_ty, PassMode::Own));
                    let vname = src[var.0 as usize..var.0 as usize + var.1 as usize].to_string();
                    self.push_symbol(vname, var, (var.0, loop_body_end), loop_var_ty, PassMode::Own, LocalSymbolKind::LoopVariable);
                    self.scope_stack.push(loop_body_end);
                    if let Some(wc) = where_cond {
                        let cond_ty = self.infer_expr_type(sema, arena, src, wc);
                        if cond_ty != SemType::Bool && cond_ty != SemType::Error && cond_ty != SemType::Void {
                            self.push_error_at(src, self.expr_span(arena, wc), "Loop where condition must be a bool".to_string());
                        }
                    }
                    self.check_stmts(sema, arena, src, body, ret_type, from_source, false, fname);
                    self.scope_stack.pop();
                    self.vars.truncate(var_mark);
                }
                FlowStatus::Fallthrough
            }
            StmtKind::Defer(e) => {
                let _ = self.infer_expr_type(sema, arena, src, e);
                FlowStatus::Fallthrough
            }
            StmtKind::Return(expr_list) => {
                let slice = arena.expr_slice(expr_list);
                if let SemType::Multi(fid) = ret_type {
                    let expected_types = &sema.functions[fid as usize].ret_types;
                    if slice.is_empty() {
                        self.push_error_at(src, self.stmt_span(arena, stmt_id), format!("Function '{}' declared to return {} values requires return expressions", fname, expected_types.len()));
                    } else if slice.len() != expected_types.len() {
                        self.push_error_at(src, self.stmt_span(arena, stmt_id), format!("Function '{}' returns {} values, expected {}", fname, slice.len(), expected_types.len()));
                    } else {
                        for (i, &ret_e) in slice.iter().enumerate() {
                            let ret_ty_actual = self.infer_expr_type_with_expected(sema, arena, src, ret_e, Some(expected_types[i]));
                            let rspan = self.expr_span(arena, ret_e);
                            if !self.types_compatible(sema, ret_ty_actual, expected_types[i]) {
                                self.push_error_at(src, rspan, format!("Function '{}' return value {} type mismatch: expected {:?}, found {:?}", fname, i + 1, expected_types[i], ret_ty_actual));
                            }
                        }
                    }
                } else if let Some(&ret_e) = slice.first() {
                    let exp_ret = if ret_type != SemType::Void && ret_type != SemType::Error { Some(ret_type) } else { None };
                    let ret_ty_actual = self.infer_expr_type_with_expected(sema, arena, src, ret_e, exp_ret);
                    let rspan = self.expr_span(arena, ret_e);
                    if let Some(source_name) = from_source {
                        if !self.expr_references_ident(arena, src, ret_e, source_name) {
                            self.push_error_at(src, rspan, format!(
                                "Return expression does not derive from source parameter: {}",
                                source_name
                            ));
                        }
                    }
                    if ret_type == SemType::Void {
                        self.push_error_at(src, rspan, format!("Function '{}' has void return type but returns a value", fname));
                    } else if !self.types_compatible(sema, ret_ty_actual, ret_type) {
                        self.push_error_at(src, rspan, format!("Function '{}' returns mismatched type: expected {:?}, found {:?}", fname, ret_type, ret_ty_actual));
                    }
                } else if ret_type != SemType::Void && from_source.is_none() {
                    self.push_error_at(src, self.stmt_span(arena, stmt_id), format!("Function '{}' declared to return {:?} requires a return expression", fname, ret_type));
                }
                FlowStatus::Returns
            }
            StmtKind::MultiAssign { targets, values } => {
                let val_slice = arena.expr_slice(values);
                let target_slice = arena.multi_target_slice(targets);
                let elem_types: Option<Vec<SemType>> = if val_slice.len() > 1 {
                    let rhs_tys: Vec<SemType> = val_slice
                        .iter()
                        .map(|&v| self.infer_expr_type(sema, arena, src, v))
                        .collect();
                    if target_slice.len() != rhs_tys.len() {
                        self.push_error_at(
                            src,
                            self.stmt_span(arena, stmt_id),
                            format!(
                                "Assignment mismatch: {} variables but {} values provided",
                                target_slice.len(),
                                rhs_tys.len()
                            ),
                        );
                        None
                    } else {
                        Some(rhs_tys)
                    }
                } else if let Some(&value) = val_slice.first() {
                    let val_ty = self.infer_expr_type(sema, arena, src, value);
                    let multi_info = match val_ty {
                        SemType::Multi(fid) => {
                            let fdef = &sema.functions[fid as usize];
                            Some((fdef.name.clone(), fdef.ret_types.clone()))
                        }
                        _ => {
                            let is_sincos = if (value.0 as usize) < arena.exprs.len() {
                                match arena.exprs[value.0 as usize] {
                                    ExprKind::Call(callee, _) => {
                                        if let ExprKind::Ident(s, l) = arena.exprs[callee.0 as usize] {
                                            &src[s as usize..s as usize + l as usize] == "sincos"
                                        } else {
                                            false
                                        }
                                    }
                                    ExprKind::MethodCall(_, mspan, _) => {
                                        &src[mspan.0 as usize..mspan.0 as usize + mspan.1 as usize] == "sincos"
                                    }
                                    _ => false,
                                }
                            } else {
                                false
                            };
                            if is_sincos && val_ty.is_float() {
                                Some(("sincos".to_string(), vec![val_ty, val_ty]))
                            } else {
                                None
                            }
                        }
                    };
                    match multi_info {
                        Some((name, ret_types)) => {
                            if target_slice.len() != ret_types.len() {
                                self.push_error_at(
                                    src,
                                    self.expr_span(arena, value),
                                    format!(
                                        "Assignment mismatch: {} variables but function '{}' returns {} values",
                                        target_slice.len(),
                                        name,
                                        ret_types.len()
                                    ),
                                );
                                None
                            } else {
                                Some(ret_types)
                            }
                        }
                        None if val_ty != SemType::Error => {
                            self.push_error_at(
                                src,
                                self.expr_span(arena, value),
                                format!("Cannot unpack non-multiple return value of type {:?} into multiple variables", val_ty),
                            );
                            None
                        }
                        None => None,
                    }
                } else {
                    None
                };

                if let Some(elem_types) = elem_types {
                    for (i, target) in target_slice.iter().enumerate() {
                        let elem_ty = elem_types[i];
                        if target.is_wildcard {
                            continue;
                        }
                        let vname = &src[target.name.0 as usize..target.name.0 as usize + target.name.1 as usize];
                        let declared_ty = target.ty.map(|t| sema.resolve_ast_type(arena, src, t)).unwrap_or(SemType::Void);
                        if declared_ty != SemType::Void && !self.types_compatible(sema, elem_ty, declared_ty) && declared_ty != SemType::Error {
                            self.push_error_at(src, target.name, format!("Cannot assign {:?} to variable '{}' declared as {:?}", elem_ty, vname, declared_ty));
                        }
                        let actual_ty = if declared_ty != SemType::Void { declared_ty } else { elem_ty };
                        if let Some(idx) = self.find_var(src, vname) {
                            let target_ty = self.vars[idx].ty;
                            if target_ty != SemType::Void && !self.types_compatible(sema, actual_ty, target_ty) {
                                self.push_error_at(src, target.name, format!("Cannot assign {:?} to variable '{}' of type {:?}", actual_ty, vname, target_ty));
                            }
                            self.vars[idx].state = VarState::Init;
                        } else {
                            let mode = if target.is_mut {
                                PassMode::BorrowMut
                            } else if target.is_ref {
                                PassMode::Borrow
                            } else {
                                PassMode::Own
                            };
                            self.vars.push(VarInfo::new(src, target.name, actual_ty, mode));
                            let scope_end = self.current_scope_end(target.name.0 + target.name.1);
                            self.push_symbol(vname.to_string(), target.name, (target.name.0, scope_end), actual_ty, mode, LocalSymbolKind::Variable);
                        }
                    }
                }
                FlowStatus::Fallthrough
            }
            StmtKind::Break | StmtKind::Continue => FlowStatus::Diverges,
            StmtKind::Expr(e) => {
                let mut status = FlowStatus::Fallthrough;
                if (e.0 as usize) < arena.exprs.len() {
                    match arena.exprs[e.0 as usize] {
                        ExprKind::If(cond, then_body, else_body) => {
                            let cond_ty = self.infer_expr_type(sema, arena, src, cond);
                            if cond_ty != SemType::Bool && cond_ty != SemType::Error && cond_ty != SemType::Void {
                                self.push_error_at(src, self.expr_span(arena, cond), "If condition must be a bool".to_string());
                            }
                            let cur_end = self.current_scope_end(0);
                            let then_end = self.block_end_offset(arena, then_body, cur_end);
                            let var_mark = self.vars.len();
                            let mut saved_states = [VarState::Init; 64];
                            let use_stack = var_mark <= 64;
                            let saved_vec = if !use_stack { self.vars.clone() } else { Vec::new() };
                            if use_stack {
                                for i in 0..var_mark {
                                    saved_states[i] = self.vars[i].state;
                                }
                            }
                            self.scope_stack.push(then_end);
                            let then_status = self.check_stmts(sema, arena, src, then_body, ret_type, from_source, is_last, fname);
                            self.scope_stack.pop();
                            self.vars.truncate(var_mark);
                            let mut then_states = [VarState::Init; 64];
                            let then_vec = if !use_stack { self.vars.clone() } else { Vec::new() };
                            if use_stack {
                                for i in 0..var_mark {
                                    then_states[i] = self.vars[i].state;
                                    self.vars[i].state = saved_states[i];
                                }
                            } else {
                                self.vars = saved_vec.clone();
                            }
                            let else_status = if !else_body.is_empty() {
                                let else_end = self.block_end_offset(arena, else_body, cur_end);
                                self.scope_stack.push(else_end);
                                let st = self.check_stmts(sema, arena, src, else_body, ret_type, from_source, is_last, fname);
                                self.scope_stack.pop();
                                self.vars.truncate(var_mark);
                                st
                            } else {
                                FlowStatus::Fallthrough
                            };
                            if use_stack {
                                for i in 0..var_mark {
                                    if else_body.is_empty() {
                                        if then_states[i] == VarState::Moved || then_states[i] == VarState::ConditionallyMoved {
                                            self.vars[i].state = VarState::ConditionallyMoved;
                                        }
                                    } else {
                                        let moved_then = then_states[i] == VarState::Moved || then_states[i] == VarState::ConditionallyMoved;
                                        let moved_else = self.vars[i].state == VarState::Moved || self.vars[i].state == VarState::ConditionallyMoved;
                                        if moved_then && moved_else {
                                            self.vars[i].state = VarState::Moved;
                                        } else if moved_then || moved_else {
                                            self.vars[i].state = VarState::ConditionallyMoved;
                                        }
                                    }
                                }
                            } else {
                                for i in 0..self.vars.len() {
                                    if i < then_vec.len() {
                                        if else_body.is_empty() {
                                            if then_vec[i].state == VarState::Moved || then_vec[i].state == VarState::ConditionallyMoved {
                                                self.vars[i].state = VarState::ConditionallyMoved;
                                            }
                                        } else {
                                            let moved_then = then_vec[i].state == VarState::Moved || then_vec[i].state == VarState::ConditionallyMoved;
                                            let moved_else = self.vars[i].state == VarState::Moved || self.vars[i].state == VarState::ConditionallyMoved;
                                            if moved_then && moved_else {
                                                self.vars[i].state = VarState::Moved;
                                            } else if moved_then || moved_else {
                                                self.vars[i].state = VarState::ConditionallyMoved;
                                            }
                                        }
                                    }
                                }
                            }
                            if (then_status == FlowStatus::Returns || then_status == FlowStatus::Diverges)
                                && (else_status == FlowStatus::Returns || else_status == FlowStatus::Diverges)
                            {
                                status = FlowStatus::Returns;
                            }
                        }
                        ExprKind::IfLet(pat, expr, then_body, else_body) => {
                            let expr_ty = if (expr.0 as usize) < arena.exprs.len() && matches!(arena.exprs[expr.0 as usize], ExprKind::IndexAccess(..)) {
                                if let ExprKind::IndexAccess(tbl_expr, h_expr) = arena.exprs[expr.0 as usize] {
                                    let _tbl_ty = self.infer_expr_type(sema, arena, src, tbl_expr);
                                    let h_ty = self.infer_expr_type(sema, arena, src, h_expr);
                                    if !matches!(h_ty, SemType::I8 | SemType::I16 | SemType::I32 | SemType::I64 | SemType::U8 | SemType::U16 | SemType::U32 | SemType::U64 | SemType::Error | SemType::Void) {
                                        self.push_error_at(src, self.expr_span(arena, h_expr), format!("Table handle index must be an integer, found {:?}", h_ty));
                                    }
                                    SemType::I32
                                } else {
                                    SemType::I32
                                }
                            } else {
                                self.infer_expr_type(sema, arena, src, expr)
                            };
                            let cur_end = self.current_scope_end(0);
                            let then_end = self.block_end_offset(arena, then_body, cur_end);
                            let var_mark = self.vars.len();
                            self.scope_stack.push(then_end);
                            self.register_pattern_vars(sema, arena, src, pat, expr_ty);
                            self.check_pattern_type(sema, arena, src, pat, expr_ty);
                            let then_status = self.check_stmts(sema, arena, src, then_body, ret_type, from_source, is_last, fname);
                            self.scope_stack.pop();
                            self.vars.truncate(var_mark);
                            let else_status = if !else_body.is_empty() {
                                let else_end = self.block_end_offset(arena, else_body, cur_end);
                                let else_mark = self.vars.len();
                                self.scope_stack.push(else_end);
                                let st = self.check_stmts(sema, arena, src, else_body, ret_type, from_source, is_last, fname);
                                self.scope_stack.pop();
                                self.vars.truncate(else_mark);
                                st
                            } else {
                                FlowStatus::Fallthrough
                            };
                            if (then_status == FlowStatus::Returns || then_status == FlowStatus::Diverges)
                                && (else_status == FlowStatus::Returns || else_status == FlowStatus::Diverges)
                            {
                                status = FlowStatus::Returns;
                            }
                        }
                        ExprKind::Match(expr, arms) => {
                            let expr_ty = self.infer_expr_type(sema, arena, src, expr);
                            let arm_slice = arena.match_arm_slice(arms);
                            let mut all_return = !arm_slice.is_empty();
                            let cur_end = self.current_scope_end(0);
                            for arm in arm_slice {
                                let arm_end = self.block_end_offset(arena, arm.body, cur_end);
                                let var_mark = self.vars.len();
                                self.scope_stack.push(arm_end);
                                self.register_pattern_vars(sema, arena, src, arm.pat, expr_ty);
                                self.check_pattern_type(sema, arena, src, arm.pat, expr_ty);
                                if let Some(guard) = arm.guard {
                                    let guard_ty = self.infer_expr_type(sema, arena, src, guard);
                                    if guard_ty != SemType::Bool && guard_ty != SemType::Error {
                                        self.push_error_at(src, self.expr_span(arena, guard), format!("Match guard expression must have type Bool, found {:?}", guard_ty));
                                    }
                                }
                                let arm_status = self.check_stmts(sema, arena, src, arm.body, ret_type, from_source, is_last, fname);
                                self.scope_stack.pop();
                                self.vars.truncate(var_mark);
                                if arm_status != FlowStatus::Returns && arm_status != FlowStatus::Diverges {
                                    all_return = false;
                                }
                            }
                            self.check_match_exhaustiveness(sema, arena, src, expr_ty, arms, self.expr_span(arena, expr));
                            if all_return {
                                status = FlowStatus::Returns;
                            }
                        }
                        _ => {
                            let exp = if is_last && ret_type != SemType::Void && ret_type != SemType::Error {
                                Some(ret_type)
                            } else {
                                None
                            };
                            let expr_ty = self.infer_expr_type_with_expected(sema, arena, src, e, exp);
                            if is_last && ret_type != SemType::Void && from_source.is_none() {
                                if !self.types_compatible(sema, expr_ty, ret_type) {
                                    self.push_error_at(src, self.expr_span(arena, e), format!("Function '{}' returns mismatched type: expected {:?}, found {:?}", fname, ret_type, expr_ty));
                                }
                                status = FlowStatus::Returns;
                            }
                        }
                    }
                }
                if is_last {
                    if let Some(source_name) = from_source {
                        if !self.expr_references_ident(arena, src, e, source_name) {
                            self.push_error_at(src, self.expr_span(arena, e), format!(
                                "Return expression does not derive from source parameter: {}",
                                source_name
                            ));
                        }
                    }
                }
                status
            }
        }
    }

}
