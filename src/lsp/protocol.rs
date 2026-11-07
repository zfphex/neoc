// LSP protocol constants and helpers

pub mod completion_item_kind {
    pub const TEXT: u32 = 1;
    pub const METHOD: u32 = 2;
    pub const FUNCTION: u32 = 3;
    pub const CONSTRUCTOR: u32 = 4;
    pub const FIELD: u32 = 5;
    pub const VARIABLE: u32 = 6;
    pub const CLASS: u32 = 7;
    pub const INTERFACE: u32 = 8;
    pub const MODULE: u32 = 9;
    pub const PROPERTY: u32 = 10;
    pub const UNIT: u32 = 11;
    pub const VALUE: u32 = 12;
    pub const ENUM: u32 = 13;
    pub const KEYWORD: u32 = 14;
    pub const SNIPPET: u32 = 15;
    pub const COLOR: u32 = 16;
    pub const FILE: u32 = 17;
    pub const REFERENCE: u32 = 18;
    pub const FOLDER: u32 = 19;
    pub const ENUM_MEMBER: u32 = 20;
    pub const CONSTANT: u32 = 21;
    pub const STRUCT: u32 = 22;
    pub const EVENT: u32 = 23;
    pub const OPERATOR: u32 = 24;
    pub const TYPE_PARAMETER: u32 = 25;
}

pub mod symbol_kind {
    pub const FILE: u32 = 1;
    pub const MODULE: u32 = 2;
    pub const NAMESPACE: u32 = 3;
    pub const PACKAGE: u32 = 4;
    pub const CLASS: u32 = 5;
    pub const METHOD: u32 = 6;
    pub const PROPERTY: u32 = 7;
    pub const FIELD: u32 = 8;
    pub const CONSTRUCTOR: u32 = 9;
    pub const ENUM: u32 = 10;
    pub const INTERFACE: u32 = 11;
    pub const FUNCTION: u32 = 12;
    pub const VARIABLE: u32 = 13;
    pub const CONSTANT: u32 = 14;
    pub const STRING: u32 = 15;
    pub const NUMBER: u32 = 16;
    pub const BOOLEAN: u32 = 17;
    pub const ARRAY: u32 = 18;
    pub const OBJECT: u32 = 19;
    pub const KEY: u32 = 20;
    pub const NULL: u32 = 21;
    pub const ENUM_MEMBER: u32 = 22;
    pub const STRUCT: u32 = 23;
    pub const EVENT: u32 = 24;
    pub const OPERATOR: u32 = 25;
    pub const TYPE_PARAMETER: u32 = 26;
}

pub mod diagnostic_severity {
    pub const ERROR: u32 = 1;
    pub const WARNING: u32 = 2;
    pub const INFORMATION: u32 = 3;
    pub const HINT: u32 = 4;
}

pub fn uri_to_path(uri: &str) -> Option<std::path::PathBuf> {
    let stripped = if let Some(s) = uri.strip_prefix("file://") {
        s
    } else {
        uri
    };

    let mut decoded = String::with_capacity(stripped.len());
    let mut chars = stripped.chars();
    while let Some(c) = chars.next() {
        if c == '%' {
            let h1 = chars.next()?;
            let h2 = chars.next()?;
            let hex_str: String = [h1, h2].iter().collect();
            if let Ok(byte) = u8::from_str_radix(&hex_str, 16) {
                decoded.push(byte as char);
            }
        } else {
            decoded.push(c);
        }
    }

    #[cfg(windows)]
    {
        if decoded.starts_with('/') && decoded.chars().nth(2) == Some(':') {
            decoded.remove(0);
        } else if let Some(stripped) = decoded.strip_prefix("/?/") {
            decoded = stripped.to_string();
        } else if let Some(stripped) = decoded.strip_prefix("?/") {
            decoded = stripped.to_string();
        }
    }

    Some(std::path::PathBuf::from(decoded))
}

pub fn path_to_uri(path: &std::path::Path) -> String {
    let s = path.to_string_lossy();
    let s = s.strip_prefix(r"\\?\").unwrap_or(&s);
    let p = s.replace('\\', "/");
    #[cfg(windows)]
    {
        format!("file:///{}", p.trim_start_matches('/'))
    }
    #[cfg(not(windows))]
    {
        format!("file://{}", p)
    }
}
