use rustc_hash::FxHashMap;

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
}
