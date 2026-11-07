use std::fs;
use std::path::Path;
use super::json::escape_json;
use super::protocol::completion_item_kind;
use super::protocol::uri_to_path;
use super::state::{format_sem_type, ServerState};
use crate::sema::{PassMode, SemType};

const KEYWORDS: &[(&str, &str)] = &[
    ("fn", "Function declaration"),
    ("struct", "Struct declaration"),
    ("enum", "Enum declaration"),
    ("flags", "Flags bitfield declaration"),
    ("table", "Table SoA container"),
    ("view", "View window/slice"),
    ("proto", "Protocol interface"),
    ("bind", "Protocol binding"),
    ("use", "Module import"),
    ("pipeline", "Pipeline declaration"),
    ("if", "Conditional branch"),
    ("else", "Alternative branch"),
    ("match", "Pattern matching"),
    ("loop", "Infinite loop"),
    ("for", "For-in loop"),
    ("in", "Iteration domain"),
    ("par for", "Parallel for loop"),
    ("parallel", "Parallel block"),
    ("scope", "Memory scope container"),
    ("spawn", "Spawn background task"),
    ("gpu", "GPU parallel dispatch"),
    ("borrow", "Borrow block"),
    ("own", "Affine unique ownership"),
    ("ref", "Reference pass mode"),
    ("mut", "Mutable modifier"),
    ("with", "Scoped with block"),
    ("as", "Type cast or alias"),
    ("where", "Condition filter"),
    ("reads", "Protocol read permissions"),
    ("writes", "Protocol write permissions"),
    ("from", "Module/source origin"),
    ("set", "Set builder parameter"),
    ("return", "Return statement"),
    ("break", "Break loop"),
    ("continue", "Continue loop"),
];

const TYPES: &[(&str, &str)] = &[
    ("i8", "8-bit signed integer"),
    ("i16", "16-bit signed integer"),
    ("i32", "32-bit signed integer"),
    ("i64", "64-bit signed integer"),
    ("u8", "8-bit unsigned integer"),
    ("u16", "16-bit unsigned integer"),
    ("u32", "32-bit unsigned integer"),
    ("u64", "64-bit unsigned integer"),
    ("f32", "32-bit IEEE float"),
    ("f64", "64-bit IEEE float"),
    ("bool", "Boolean (true/false)"),
    ("str", "String slice"),
    ("void", "Void unit type"),
];

const BUILTINS: &[(&str, &str)] = &[
    ("alloc_slice", "fn alloc_slice(T: type, count: usize) -> [T]"),
    ("alloc_bytes", "fn alloc_bytes(size: usize) -> [u8]"),
    ("print", "fn print(val: any) -> void"),
    ("println", "fn println(val: any) -> void"),
    ("assert", "fn assert(condition: bool) -> void"),
    ("assert_eq", "fn assert_eq(a: any, b: any) -> void"),
    ("len", "fn len(val: any) -> i32"),
    ("sqrt", "fn sqrt(x: f32 | f64) -> f32 | f64"),
    ("min", "fn min(a: T, b: T) -> T"),
    ("max", "fn max(a: T, b: T) -> T"),
    ("abs", "fn abs(x: T) -> T"),
    ("clamp", "fn clamp(val: T, min: T, max: T) -> T"),
    ("str_len", "fn str_len(s: str) -> i64"),
    ("str_byte", "fn str_byte(s: str, idx: i64) -> u8"),
];

pub fn get_completions(state: &mut ServerState, uri: &str, line: u32, col: u32) -> String {
    let mut items = Vec::new();
    let doc_text = state.get_document_text(uri).unwrap_or("").to_string();
    let analysis_opt = state.analyze(uri);

    // Check context line
    let lines: Vec<&str> = doc_text.lines().collect();
    let cur_line = lines.get(line as usize).copied().unwrap_or("");
    let prefix = if (col as usize) <= cur_line.len() {
        &cur_line[..col as usize]
    } else {
        cur_line
    };
    let trimmed = prefix.trim();

    // 1. Context: 'use '
    if trimmed.starts_with("use ") || trimmed == "use" {
        if let Some(file_path) = uri_to_path(uri) {
            let parent_dir = file_path.parent().unwrap_or(Path::new("."));
            if let Ok(entries) = fs::read_dir(parent_dir) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if path.extension().and_then(|e| e.to_str()) == Some("neo") {
                        if let Some(stem) = path.file_stem().and_then(|s| s.to_str()) {
                            if stem != file_path.file_stem().and_then(|s| s.to_str()).unwrap_or("") {
                                items.push(format!(
                                    r#"{{"label":"{}","kind":{},"detail":"module (.neo)"}}"#,
                                    escape_json(stem),
                                    completion_item_kind::MODULE
                                ));
                            }
                        }
                    }
                }
            }
        }
        return format!("[{}]", items.join(","));
    }

    // 2. Context: Dot access 'foo.'
    if trimmed.ends_with('.') {
        if let Some(analysis) = analysis_opt {
            // Suggest struct fields
            for s in &analysis.sema.structs {
                for field in &s.fields {
                    items.push(format!(
                        r#"{{"label":"{}","kind":{},"detail":"{}.{}: {}"}}"#,
                        escape_json(&field.name),
                        completion_item_kind::FIELD,
                        escape_json(&s.name),
                        escape_json(&field.name),
                        escape_json(&format_sem_type(&analysis.sema, field.ty))
                    ));
                }
            }
            // Suggest enum variants
            for e in &analysis.sema.enums {
                for v in &e.variants {
                    items.push(format!(
                        r#"{{"label":"{}","kind":{},"detail":"{}.{}"}}"#,
                        escape_json(&v.name),
                        completion_item_kind::ENUM_MEMBER,
                        escape_json(&e.name),
                        escape_json(&v.name)
                    ));
                }
            }
            // Suggest set builder methods
            for f in &analysis.sema.functions {
                for sp in &f.set_params {
                    items.push(format!(
                        r#"{{"label":"{}","kind":{},"detail":"(set parameter) {}.{}: {}"}}"#,
                        escape_json(&sp.name),
                        completion_item_kind::METHOD,
                        escape_json(&f.name),
                        escape_json(&sp.name),
                        escape_json(&format_sem_type(&analysis.sema, sp.ty))
                    ));
                }
            }
        }
        return format!("[{}]", items.join(","));
    }

    // 3. General completions
    // Keywords
    for (kw, detail) in KEYWORDS {
        items.push(format!(
            r#"{{"label":"{}","kind":{},"detail":"{}"}}"#,
            kw, completion_item_kind::KEYWORD, detail
        ));
    }

    // Primitive Types
    for (ty, detail) in TYPES {
        items.push(format!(
            r#"{{"label":"{}","kind":{},"detail":"{}"}}"#,
            ty, completion_item_kind::CLASS, detail
        ));
    }

    // Builtin Functions
    for (name, sig) in BUILTINS {
        items.push(format!(
            r#"{{"label":"{}","kind":{},"detail":"{}"}}"#,
            name, completion_item_kind::FUNCTION, sig
        ));
    }

    // Symbols from analysis
    if let Some(analysis) = analysis_opt {
        for f in &analysis.sema.functions {
            let params_str: Vec<String> = f.params.iter().map(|p| {
                let name = &analysis.combined_src[p.0.0 as usize..p.0.0 as usize + p.0.1 as usize];
                let ty_str = format_sem_type(&analysis.sema, p.1);
                match p.2 {
                    PassMode::BorrowMut => format!("mut {}: {}", name, ty_str),
                    PassMode::Own => format!("own {}: {}", name, ty_str),
                    PassMode::Borrow => format!("{}: {}", name, ty_str),
                }
            }).collect();
            let ret_str = if f.ret_type != SemType::Void {
                format!(" -> {}", format_sem_type(&analysis.sema, f.ret_type))
            } else {
                String::new()
            };
            let sig = format!("fn {}({}){}", f.name, params_str.join(", "), ret_str);
            items.push(format!(
                r#"{{"label":"{}","kind":{},"detail":"{}"}}"#,
                escape_json(&f.name),
                completion_item_kind::FUNCTION,
                escape_json(&sig)
            ));
        }

        for s in &analysis.sema.structs {
            items.push(format!(
                r#"{{"label":"{}","kind":{},"detail":"struct {}"}}"#,
                escape_json(&s.name),
                completion_item_kind::STRUCT,
                escape_json(&s.name)
            ));
        }

        for e in &analysis.sema.enums {
            items.push(format!(
                r#"{{"label":"{}","kind":{},"detail":"enum {}"}}"#,
                escape_json(&e.name),
                completion_item_kind::ENUM,
                escape_json(&e.name)
            ));
        }

        for t in &analysis.sema.tables {
            items.push(format!(
                r#"{{"label":"{}","kind":{},"detail":"table {}"}}"#,
                escape_json(&t.name),
                completion_item_kind::STRUCT,
                escape_json(&t.name)
            ));
        }
    }

    format!("[{}]", items.join(","))
}
