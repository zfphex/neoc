use rustc_hash::FxHashMap;
use crate::sema::SemType;

pub const TYPE_KIND_PRIMITIVE: u8 = 0;
pub const TYPE_KIND_STRUCT: u8 = 1;
pub const TYPE_KIND_ENUM: u8 = 2;
pub const TYPE_KIND_FLAGS: u8 = 3;
pub const TYPE_KIND_TABLE: u8 = 4;
pub const TYPE_KIND_SLICE: u8 = 5;

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NeoReflHeader {
    pub magic: [u8; 8],        // b"NEOREFL2"
    pub version: u32,          // 2
    pub total_types: u32,
    pub string_table_offset: u32,
    pub string_table_len: u32,
    pub type_table_offset: u32,
    pub field_table_offset: u32,
    pub variant_table_offset: u32,
    pub column_table_offset: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TypeDescriptor {
    pub kind: u8,
    pub flags: u8,
    pub align: u16,
    pub name_str_off: u32,
    pub name_str_len: u16,
    pub _pad: u16,
    pub size_bytes: u32,
    pub child_offset: u32,
    pub child_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FieldDescriptor {
    pub name_str_off: u32,
    pub name_str_len: u16,
    pub _pad: u16,
    pub type_id: u32,
    pub offset: u32,
    pub size: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EnumVariantDescriptor {
    pub name_str_off: u32,
    pub name_str_len: u16,
    pub _pad: u16,
    pub discriminant: u32,
    pub payload_type_id: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TableColumnDescriptor {
    pub name_str_off: u32,
    pub name_str_len: u16,
    pub bit_idx: u8,
    pub _pad: u8,
    pub elem_type_id: u32,
    pub elem_size: u32,
}

pub struct NeoReflBuilder<'a> {
    pub string_table: Vec<u8>,
    pub string_map: FxHashMap<&'a str, u32>,
    pub types: Vec<TypeDescriptor>,
    pub fields: Vec<FieldDescriptor>,
    pub variants: Vec<EnumVariantDescriptor>,
    pub columns: Vec<TableColumnDescriptor>,
}

impl<'a> NeoReflBuilder<'a> {
    pub fn new() -> Self {
        Self {
            string_table: Vec::with_capacity(1024),
            string_map: FxHashMap::default(),
            types: Vec::with_capacity(64),
            fields: Vec::with_capacity(256),
            variants: Vec::with_capacity(64),
            columns: Vec::with_capacity(64),
        }
    }

    pub fn intern_string(&mut self, s: &'a str) -> (u32, u16) {
        if let Some(&off) = self.string_map.get(s) {
            return (off, s.len() as u16);
        }
        let off = self.string_table.len() as u32;
        self.string_table.extend_from_slice(s.as_bytes());
        self.string_table.push(0); // Null-terminator for convenient C-string usage
        self.string_map.insert(s, off);
        (off, s.len() as u16)
    }

    pub fn add_type(&mut self, desc: TypeDescriptor) -> u32 {
        let idx = self.types.len() as u32;
        self.types.push(desc);
        idx
    }

    pub fn add_field(&mut self, desc: FieldDescriptor) -> u32 {
        let idx = self.fields.len() as u32;
        self.fields.push(desc);
        idx
    }

    pub fn add_variant(&mut self, desc: EnumVariantDescriptor) -> u32 {
        let idx = self.variants.len() as u32;
        self.variants.push(desc);
        idx
    }

    pub fn add_column(&mut self, desc: TableColumnDescriptor) -> u32 {
        let idx = self.columns.len() as u32;
        self.columns.push(desc);
        idx
    }

    pub fn build_from_sema(sema: &'a crate::sema::Sema, _filter: Option<&rustc_hash::FxHashSet<u32>>) -> Vec<u8> {
        let mut builder = Self::new();

        for &ty in &sema.types {
            match ty {
                SemType::Void => {
                    let (str_off, str_len) = builder.intern_string("void");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 1,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 0,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::Bool => {
                    let (str_off, str_len) = builder.intern_string("bool");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 1,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 1,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::I8 => {
                    let (str_off, str_len) = builder.intern_string("i8");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 1,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 1,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::I16 => {
                    let (str_off, str_len) = builder.intern_string("i16");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 2,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 2,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::I32 => {
                    let (str_off, str_len) = builder.intern_string("i32");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 4,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 4,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::I64 => {
                    let (str_off, str_len) = builder.intern_string("i64");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 8,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 8,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::U8 => {
                    let (str_off, str_len) = builder.intern_string("u8");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 1,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 1,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::U16 => {
                    let (str_off, str_len) = builder.intern_string("u16");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 2,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 2,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::U32 => {
                    let (str_off, str_len) = builder.intern_string("u32");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 4,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 4,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::U64 => {
                    let (str_off, str_len) = builder.intern_string("u64");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 8,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 8,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::F32 => {
                    let (str_off, str_len) = builder.intern_string("f32");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 4,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 4,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::F64 => {
                    let (str_off, str_len) = builder.intern_string("f64");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 8,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 8,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::Str => {
                    let (str_off, str_len) = builder.intern_string("str");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 8,
                        name_str_off: str_off,
                        name_str_len: str_len,
                        _pad: 0,
                        size_bytes: 8,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
                SemType::Struct(sid) => {
                    let sdef = &sema.structs[sid as usize];
                    let (sname_off, sname_len) = builder.intern_string(&sdef.name);
                    let child_off = builder.fields.len() as u32;
                    let child_cnt = sdef.fields.len() as u32;

                    for f in &sdef.fields {
                        let (fname_off, fname_len) = builder.intern_string(&f.name);
                        let f_elem_id = sema.type_id_of(f.ty);
                        let f_size = f.ty.size_bytes(sema) as u32;
                        builder.add_field(FieldDescriptor {
                            name_str_off: fname_off,
                            name_str_len: fname_len,
                            _pad: 0,
                            type_id: f_elem_id,
                            offset: f.offset as u32,
                            size: f_size,
                            flags: 0,
                        });
                    }

                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_STRUCT,
                        flags: 0,
                        align: 8,
                        name_str_off: sname_off,
                        name_str_len: sname_len,
                        _pad: 0,
                        size_bytes: sdef.total_size as u32,
                        child_offset: child_off,
                        child_count: child_cnt,
                    });
                }
                SemType::Enum(eid) => {
                    let edef = &sema.enums[eid as usize];
                    let (ename_off, ename_len) = builder.intern_string(&edef.name);
                    let child_off = builder.variants.len() as u32;
                    let child_cnt = edef.variants.len() as u32;

                    for v in &edef.variants {
                        let (vname_off, vname_len) = builder.intern_string(&v.name);
                        let payload_id = if let Some(&p_ty) = v.payload_types.first() {
                            sema.type_id_of(p_ty)
                        } else {
                            0
                        };
                        builder.add_variant(EnumVariantDescriptor {
                            name_str_off: vname_off,
                            name_str_len: vname_len,
                            _pad: 0,
                            discriminant: v.discriminant,
                            payload_type_id: payload_id,
                        });
                    }

                    let is_unit = edef.is_unit();
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_ENUM,
                        flags: 0,
                        align: if is_unit { 4 } else { 8 },
                        name_str_off: ename_off,
                        name_str_len: ename_len,
                        _pad: 0,
                        size_bytes: if is_unit { 4 } else { 16 },
                        child_offset: child_off,
                        child_count: child_cnt,
                    });
                }
                SemType::Flags(fid) => {
                    let fdef = &sema.flags[fid as usize];
                    let (fname_off, fname_len) = builder.intern_string(&fdef.name);
                    let child_off = builder.variants.len() as u32;
                    let child_cnt = fdef.variants.len() as u32;

                    for v in &fdef.variants {
                        let (vname_off, vname_len) = builder.intern_string(&v.name);
                        builder.add_variant(EnumVariantDescriptor {
                            name_str_off: vname_off,
                            name_str_len: vname_len,
                            _pad: 0,
                            discriminant: v.value as u32,
                            payload_type_id: 0,
                        });
                    }

                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_FLAGS,
                        flags: 0,
                        align: 8,
                        name_str_off: fname_off,
                        name_str_len: fname_len,
                        _pad: 0,
                        size_bytes: fdef.underlying_ty.size_bytes(sema) as u32,
                        child_offset: child_off,
                        child_count: child_cnt,
                    });
                }
                SemType::Table(tid) => {
                    let tdef = &sema.tables[tid as usize];
                    let (tname_off, tname_len) = builder.intern_string(&tdef.name);
                    let child_off = builder.columns.len() as u32;
                    let child_cnt = tdef.columns.len() as u32;

                    for col in &tdef.columns {
                        let (cname_off, cname_len) = builder.intern_string(&col.name);
                        let elem_id = sema.type_id_of(col.ty);
                        let elem_size = col.ty.size_bytes(sema) as u32;
                        builder.add_column(TableColumnDescriptor {
                            name_str_off: cname_off,
                            name_str_len: cname_len,
                            bit_idx: col.bit_idx,
                            _pad: 0,
                            elem_type_id: elem_id,
                            elem_size,
                        });
                    }

                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_TABLE,
                        flags: 0,
                        align: 8,
                        name_str_off: tname_off,
                        name_str_len: tname_len,
                        _pad: 0,
                        size_bytes: 8,
                        child_offset: child_off,
                        child_count: child_cnt,
                    });
                }
                SemType::Slice(elem_tid) => {
                    let (sname_off, sname_len) = builder.intern_string("slice");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_SLICE,
                        flags: 0,
                        align: 8,
                        name_str_off: sname_off,
                        name_str_len: sname_len,
                        _pad: 0,
                        size_bytes: 16,
                        child_offset: elem_tid,
                        child_count: 0,
                    });
                }
                _ => {
                    let (name_off, name_len) = builder.intern_string("unknown");
                    builder.add_type(TypeDescriptor {
                        kind: TYPE_KIND_PRIMITIVE,
                        flags: 0,
                        align: 8,
                        name_str_off: name_off,
                        name_str_len: name_len,
                        _pad: 0,
                        size_bytes: 8,
                        child_offset: 0,
                        child_count: 0,
                    });
                }
            }
        }

        builder.finish()
    }

    pub fn finish(self) -> Vec<u8> {
        let header_size = std::mem::size_of::<NeoReflHeader>();
        let string_table_len = self.string_table.len() as u32;
        let string_table_padded_len = (string_table_len + 7) & !7; // Align to 8 bytes

        let type_table_offset = (header_size as u32) + string_table_padded_len;
        let type_table_size = (self.types.len() * std::mem::size_of::<TypeDescriptor>()) as u32;

        let field_table_offset = type_table_offset + type_table_size;
        let field_table_size = (self.fields.len() * std::mem::size_of::<FieldDescriptor>()) as u32;

        let variant_table_offset = field_table_offset + field_table_size;
        let variant_table_size = (self.variants.len() * std::mem::size_of::<EnumVariantDescriptor>()) as u32;

        let column_table_offset = variant_table_offset + variant_table_size;
        let column_table_size = (self.columns.len() * std::mem::size_of::<TableColumnDescriptor>()) as u32;

        let total_size = (column_table_offset + column_table_size) as usize;
        let mut buf = Vec::with_capacity(total_size);

        let header = NeoReflHeader {
            magic: *b"NEOREFL2",
            version: 2,
            total_types: self.types.len() as u32,
            string_table_offset: header_size as u32,
            string_table_len,
            type_table_offset,
            field_table_offset,
            variant_table_offset,
            column_table_offset,
        };

        // Write Header
        unsafe {
            let header_bytes = std::slice::from_raw_parts(
                &header as *const NeoReflHeader as *const u8,
                header_size,
            );
            buf.extend_from_slice(header_bytes);
        }

        // Write String Table + alignment padding
        buf.extend_from_slice(&self.string_table);
        while buf.len() < type_table_offset as usize {
            buf.push(0);
        }

        // Write Types
        unsafe {
            let slice = std::slice::from_raw_parts(
                self.types.as_ptr() as *const u8,
                self.types.len() * std::mem::size_of::<TypeDescriptor>(),
            );
            buf.extend_from_slice(slice);
        }

        // Write Fields
        unsafe {
            let slice = std::slice::from_raw_parts(
                self.fields.as_ptr() as *const u8,
                self.fields.len() * std::mem::size_of::<FieldDescriptor>(),
            );
            buf.extend_from_slice(slice);
        }

        // Write Variants
        unsafe {
            let slice = std::slice::from_raw_parts(
                self.variants.as_ptr() as *const u8,
                self.variants.len() * std::mem::size_of::<EnumVariantDescriptor>(),
            );
            buf.extend_from_slice(slice);
        }

        // Write Columns
        unsafe {
            let slice = std::slice::from_raw_parts(
                self.columns.as_ptr() as *const u8,
                self.columns.len() * std::mem::size_of::<TableColumnDescriptor>(),
            );
            buf.extend_from_slice(slice);
        }

        buf
    }
}

pub struct NeoReflView<'a> {
    pub data: &'a [u8],
    pub header: &'a NeoReflHeader,
    pub string_table: &'a [u8],
    pub types: &'a [TypeDescriptor],
    pub fields: &'a [FieldDescriptor],
    pub variants: &'a [EnumVariantDescriptor],
    pub columns: &'a [TableColumnDescriptor],
}

impl<'a> NeoReflView<'a> {
    pub fn from_bytes(data: &'a [u8]) -> Result<Self, &'static str> {
        let header_size = std::mem::size_of::<NeoReflHeader>();
        if data.len() < header_size {
            return Err("Buffer too small for NeoReflHeader");
        }

        let header = unsafe { &*(data.as_ptr() as *const NeoReflHeader) };
        if header.magic != *b"NEOREFL2" {
            return Err("Invalid NEOREFL2 magic");
        }
        if header.version != 2 {
            return Err("Unsupported NEOREFL version");
        }

        let str_start = header.string_table_offset as usize;
        let str_end = str_start + header.string_table_len as usize;
        if str_end > data.len() {
            return Err("String table out of bounds");
        }
        let string_table = &data[str_start..str_end];

        let type_start = header.type_table_offset as usize;
        let type_size = std::mem::size_of::<TypeDescriptor>();
        let type_end = type_start + (header.total_types as usize) * type_size;
        if type_end > data.len() {
            return Err("Type table out of bounds");
        }
        let types = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr().add(type_start) as *const TypeDescriptor,
                header.total_types as usize,
            )
        };

        let field_start = header.field_table_offset as usize;
        let field_size = std::mem::size_of::<FieldDescriptor>();
        let field_count = (header.variant_table_offset - header.field_table_offset) as usize / field_size;
        let fields = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr().add(field_start) as *const FieldDescriptor,
                field_count,
            )
        };

        let variant_start = header.variant_table_offset as usize;
        let variant_size = std::mem::size_of::<EnumVariantDescriptor>();
        let variant_count = (header.column_table_offset - header.variant_table_offset) as usize / variant_size;
        let variants = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr().add(variant_start) as *const EnumVariantDescriptor,
                variant_count,
            )
        };

        let column_start = header.column_table_offset as usize;
        let column_size = std::mem::size_of::<TableColumnDescriptor>();
        let column_count = (data.len() - column_start) / column_size;
        let columns = unsafe {
            std::slice::from_raw_parts(
                data.as_ptr().add(column_start) as *const TableColumnDescriptor,
                column_count,
            )
        };

        Ok(Self {
            data,
            header,
            string_table,
            types,
            fields,
            variants,
            columns,
        })
    }

    pub fn get_string(&self, off: u32, len: u16) -> Option<&'a str> {
        let s = off as usize;
        let e = s + len as usize;
        if e <= self.string_table.len() {
            std::str::from_utf8(&self.string_table[s..e]).ok()
        } else {
            None
        }
    }

    pub fn get_type(&self, type_id: u32) -> Option<&'a TypeDescriptor> {
        self.types.get(type_id as usize)
    }

    pub fn get_type_by_name(&self, name: &str) -> Option<(u32, &'a TypeDescriptor)> {
        for (i, t) in self.types.iter().enumerate() {
            if let Some(tname) = self.get_string(t.name_str_off, t.name_str_len) {
                if tname == name {
                    return Some((i as u32, t));
                }
            }
        }
        None
    }

    pub fn get_field(&self, type_desc: &TypeDescriptor, idx: u32) -> Option<&'a FieldDescriptor> {
        if idx >= type_desc.child_count {
            return None;
        }
        self.fields.get((type_desc.child_offset + idx) as usize)
    }

    pub fn get_field_by_name(&self, type_desc: &TypeDescriptor, name: &str) -> Option<&'a FieldDescriptor> {
        for i in 0..type_desc.child_count {
            if let Some(f) = self.get_field(type_desc, i) {
                if let Some(fname) = self.get_string(f.name_str_off, f.name_str_len) {
                    if fname == name {
                        return Some(f);
                    }
                }
            }
        }
        None
    }

    pub fn get_variant(&self, type_desc: &TypeDescriptor, idx: u32) -> Option<&'a EnumVariantDescriptor> {
        if idx >= type_desc.child_count {
            return None;
        }
        self.variants.get((type_desc.child_offset + idx) as usize)
    }

    pub fn get_column(&self, type_desc: &TypeDescriptor, idx: u32) -> Option<&'a TableColumnDescriptor> {
        if idx >= type_desc.child_count {
            return None;
        }
        self.columns.get((type_desc.child_offset + idx) as usize)
    }
}

// ----------------------------------------------------------------------------
// Backwards Compatibility Adapter
// ----------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflectField {
    pub name: String,
    pub offset: usize,
    pub size: usize,
    pub type_name: String,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflectStruct {
    pub name: String,
    pub total_size: usize,
    pub fields: Vec<ReflectField>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflectColumn {
    pub name: String,
    pub bit_idx: u8,
    pub elem_size: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ReflectTable {
    pub name: String,
    pub cap: Option<u64>,
    pub columns: Vec<ReflectColumn>,
}

pub struct ReflectionRegistry {
    pub structs: Vec<ReflectStruct>,
    pub struct_map: FxHashMap<String, usize>,
    pub tables: Vec<ReflectTable>,
    pub table_map: FxHashMap<String, usize>,
}

impl ReflectionRegistry {
    pub fn new() -> Self {
        Self {
            structs: Vec::with_capacity(32),
            struct_map: FxHashMap::default(),
            tables: Vec::with_capacity(32),
            table_map: FxHashMap::default(),
        }
    }

    pub fn register_struct(&mut self, s: ReflectStruct) {
        let idx = self.structs.len();
        self.struct_map.insert(s.name.clone(), idx);
        self.structs.push(s);
    }

    pub fn register_table(&mut self, t: ReflectTable) {
        let idx = self.tables.len();
        self.table_map.insert(t.name.clone(), idx);
        self.tables.push(t);
    }

    pub fn get_struct(&self, name: &str) -> Option<&ReflectStruct> {
        self.struct_map.get(name).map(|&idx| &self.structs[idx])
    }

    pub fn get_table(&self, name: &str) -> Option<&ReflectTable> {
        self.table_map.get(name).map(|&idx| &self.tables[idx])
    }

    pub fn serialize_to_bytes(&self) -> Vec<u8> {
        let mut buf = Vec::with_capacity(1024);
        buf.extend_from_slice(b"NEOREFL1");
        buf.extend_from_slice(&(self.structs.len() as u32).to_le_bytes());

        for s in &self.structs {
            let name_bytes = s.name.as_bytes();
            buf.extend_from_slice(&(name_bytes.len() as u16).to_le_bytes());
            buf.extend_from_slice(name_bytes);
            buf.extend_from_slice(&(s.total_size as u32).to_le_bytes());
            buf.extend_from_slice(&(s.fields.len() as u16).to_le_bytes());

            for f in &s.fields {
                let fname = f.name.as_bytes();
                buf.extend_from_slice(&(fname.len() as u16).to_le_bytes());
                buf.extend_from_slice(fname);
                buf.extend_from_slice(&(f.offset as u32).to_le_bytes());
                buf.extend_from_slice(&(f.size as u32).to_le_bytes());
                let ty_name = f.type_name.as_bytes();
                buf.extend_from_slice(&(ty_name.len() as u16).to_le_bytes());
                buf.extend_from_slice(ty_name);
            }
        }

        buf.extend_from_slice(&(self.tables.len() as u32).to_le_bytes());
        for t in &self.tables {
            let tname = t.name.as_bytes();
            buf.extend_from_slice(&(tname.len() as u16).to_le_bytes());
            buf.extend_from_slice(tname);
            let cap_val = t.cap.unwrap_or(0);
            buf.extend_from_slice(&cap_val.to_le_bytes());
            buf.extend_from_slice(&(t.columns.len() as u16).to_le_bytes());

            for c in &t.columns {
                let cname = c.name.as_bytes();
                buf.extend_from_slice(&(cname.len() as u16).to_le_bytes());
                buf.extend_from_slice(cname);
                buf.push(c.bit_idx);
                buf.extend_from_slice(&(c.elem_size as u16).to_le_bytes());
            }
        }

        buf
    }

    pub fn serialize_to_neorefl2(&self) -> Vec<u8> {
        let mut builder = NeoReflBuilder::new();

        for s in &self.structs {
            let (sname_off, sname_len) = builder.intern_string(&s.name);
            let child_off = builder.fields.len() as u32;
            let child_cnt = s.fields.len() as u32;

            for f in &s.fields {
                let (fname_off, fname_len) = builder.intern_string(&f.name);
                builder.add_field(FieldDescriptor {
                    name_str_off: fname_off,
                    name_str_len: fname_len,
                    _pad: 0,
                    type_id: 0,
                    offset: f.offset as u32,
                    size: f.size as u32,
                    flags: 0,
                });
            }

            builder.add_type(TypeDescriptor {
                kind: TYPE_KIND_STRUCT,
                flags: 0,
                align: 8,
                name_str_off: sname_off,
                name_str_len: sname_len,
                _pad: 0,
                size_bytes: s.total_size as u32,
                child_offset: child_off,
                child_count: child_cnt,
            });
        }

        for t in &self.tables {
            let (tname_off, tname_len) = builder.intern_string(&t.name);
            let child_off = builder.columns.len() as u32;
            let child_cnt = t.columns.len() as u32;

            for c in &t.columns {
                let (cname_off, cname_len) = builder.intern_string(&c.name);
                builder.add_column(TableColumnDescriptor {
                    name_str_off: cname_off,
                    name_str_len: cname_len,
                    bit_idx: c.bit_idx,
                    _pad: 0,
                    elem_type_id: 0,
                    elem_size: c.elem_size as u32,
                });
            }

            builder.add_type(TypeDescriptor {
                kind: TYPE_KIND_TABLE,
                flags: 0,
                align: 8,
                name_str_off: tname_off,
                name_str_len: tname_len,
                _pad: 0,
                size_bytes: 8,
                child_offset: child_off,
                child_count: child_cnt,
            });
        }

        builder.finish()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_neorefl2_builder_and_view() {
        let mut builder = NeoReflBuilder::new();
        let (name_off, name_len) = builder.intern_string("Point");
        let (f1_off, f1_len) = builder.intern_string("x");
        let (f2_off, f2_len) = builder.intern_string("y");

        let c_off = builder.fields.len() as u32;
        builder.add_field(FieldDescriptor {
            name_str_off: f1_off,
            name_str_len: f1_len,
            _pad: 0,
            type_id: 4,
            offset: 0,
            size: 4,
            flags: 0,
        });
        builder.add_field(FieldDescriptor {
            name_str_off: f2_off,
            name_str_len: f2_len,
            _pad: 0,
            type_id: 4,
            offset: 4,
            size: 4,
            flags: 0,
        });

        builder.add_type(TypeDescriptor {
            kind: TYPE_KIND_STRUCT,
            flags: 0,
            align: 4,
            name_str_off: name_off,
            name_str_len: name_len,
            _pad: 0,
            size_bytes: 8,
            child_offset: c_off,
            child_count: 2,
        });

        let bytes = builder.finish();
        assert!(bytes.starts_with(b"NEOREFL2"));

        let view = NeoReflView::from_bytes(&bytes).expect("Valid view");
        assert_eq!(view.types.len(), 1);
        let (tid, tdesc) = view.get_type_by_name("Point").expect("Point found");
        assert_eq!(tid, 0);
        assert_eq!(tdesc.size_bytes, 8);
        assert_eq!(tdesc.child_count, 2);

        let fx = view.get_field(tdesc, 0).expect("field x");
        assert_eq!(view.get_string(fx.name_str_off, fx.name_str_len), Some("x"));
        assert_eq!(fx.offset, 0);
        assert_eq!(fx.size, 4);

        let fy = view.get_field_by_name(tdesc, "y").expect("field y");
        assert_eq!(fy.offset, 4);
    }
}
