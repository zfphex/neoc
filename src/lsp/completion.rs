use std::fs;
use std::path::Path;
use super::json::escape_json;
use super::protocol::completion_item_kind;
use super::protocol::uri_to_path;
use super::state::{format_sem_type, ServerState};
use crate::sema::{PassMode, SemType};

const KEYWORDS: &[(&str, &str)] = &[
    ("fn", "Function declaration"),
    ("const", "Compile-time constant declaration"),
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
    ("loop", "Loop construct"),
    ("in", "Iteration domain"),
    ("par loop", "Parallel loop"),
    ("parallel", "Parallel block"),
    ("scope", "Memory scope container"),
    ("spawn", "Spawn background task"),
    ("gpu", "GPU parallel dispatch"),
    ("borrow", "Borrow block"),
    ("own", "Affine unique ownership"),
    ("ref", "Reference pass mode"),
    ("mut", "Mutable modifier"),
    ("with", "Scoped with block"),
    ("defer", "Deferred cleanup on scope exit"),
    ("as", "Type cast or alias"),
    ("where", "Condition filter"),
    ("reads", "Protocol read permissions"),
    ("writes", "Protocol write permissions"),
    ("from", "Module/source origin"),
    ("set", "Set builder parameter"),
    ("return", "Return statement"),
    ("break", "Break loop"),
    ("continue", "Continue loop"),
    ("profile", "Scoped profiling block"),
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
    ("print", "fn print(args: ...) -> void"),
    ("write", "fn write(args: ...) -> void"),
    ("debug", "fn debug<T>(val: T) -> T"),
    ("assert", "fn assert(condition: bool) -> void"),
    ("assert_eq", "fn assert_eq(a: any, b: any) -> void"),
    ("len", "fn len(val: any) -> i32"),
    ("sqrt", "fn sqrt(x: f32 | f64) -> f32 | f64"),
    ("sin", "fn sin(x: f32 | f64) -> f32 | f64"),
    ("cos", "fn cos(x: f32 | f64) -> f32 | f64"),
    ("tan", "fn tan(x: f32 | f64) -> f32 | f64"),
    ("asin", "fn asin(x: f32 | f64) -> f32 | f64"),
    ("acos", "fn acos(x: f32 | f64) -> f32 | f64"),
    ("atan", "fn atan(x: f32 | f64) -> f32 | f64"),
    ("atan2", "fn atan2(y: T, x: T) -> T"),
    ("sincos", "fn sincos(x: T) -> (T, T)"),
    ("min", "fn min(a: T, b: T) -> T"),
    ("max", "fn max(a: T, b: T) -> T"),
    ("abs", "fn abs(x: T) -> T"),
    ("clamp", "fn clamp(val: T, min: T, max: T) -> T"),
    ("str_len", "fn str_len(s: str) -> i64"),
    ("str_byte", "fn str_byte(s: str, idx: i64) -> u8"),
    // Hardware Timers & Profiling
    ("clock_cycles", "fn clock_cycles() -> i64"),
    ("clock_nanos", "fn clock_nanos() -> i64"),
    ("clock_frequency", "fn clock_frequency() -> i64"),
    ("timer_overhead", "fn timer_overhead() -> i64"),
    ("profile_start", "fn profile_start() -> void"),
    ("profile_stop", "fn profile_stop() -> void"),
    ("profile_dump_summary", "fn profile_dump_summary() -> void"),
    ("profile_dump_chrome_trace", "fn profile_dump_chrome_trace(path: str) -> void"),
    ("profile_dump_flamegraph", "fn profile_dump_flamegraph(path: str) -> void"),
    ("profile_is_active", "fn profile_is_active() -> i32"),
    ("profile_enter", "fn profile_enter(name: str) -> void"),
    ("profile_exit", "fn profile_exit() -> void"),
    // Compile-Time Reflection
    ("type_name", "fn type_name(target: any) -> str"),
    ("type_id", "fn type_id(target: any) -> i32"),
    ("size_of", "fn size_of(target: any) -> i32"),
    ("align_of", "fn align_of(target: any) -> i32"),
    ("field_count", "fn field_count(target: any) -> i32"),
    ("field_name", "fn field_name(target: any, index: i32) -> str"),
    ("field_offset", "fn field_offset(target: any, index: i32) -> i32"),
    ("field_type", "fn field_type(target: any, index: i32) -> i32"),
    ("fields_of", "fn fields_of(target: any) -> Iterable<Field>"),
    ("variant_count", "fn variant_count(target: any) -> i32"),
    ("variant_name", "fn variant_name(target: any, index: i32) -> str"),
    ("variant_value", "fn variant_value(target: any, index: i32) -> i64"),
    ("column_count", "fn column_count(target: any) -> i32"),
    ("column_name", "fn column_name(target: any, index: i32) -> str"),
    ("column_size", "fn column_size(target: any, index: i32) -> i32"),
    // Dynamic Runtime Reflection (NEOREFL2)
    ("reflect_get", "fn reflect_get(target: any, type_id: i32, field_idx: i32) -> i64"),
    ("reflect_set", "fn reflect_set(target: any, type_id: i32, field_idx: i32, val: i64) -> void"),
    ("reflect_print", "fn reflect_print(target: any, type_id: i32) -> void"),
    ("reflect_field_ptr", "fn reflect_field_ptr(target: any, type_id: i32, field_idx: i32) -> i64"),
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

            // Suggest reflection methods on objects/instances
            const REFL_METHODS: &[(&str, &str)] = &[
                ("type_name", "fn type_name() -> str"),
                ("type_id", "fn type_id() -> i32"),
                ("size_of", "fn size_of() -> i32"),
                ("align_of", "fn align_of() -> i32"),
                ("field_count", "fn field_count() -> i32"),
                ("fields_of", "fn fields_of() -> Iterable<Field>"),
            ];
            for (mname, sig) in REFL_METHODS {
                items.push(format!(
                    r#"{{"label":"{}","kind":{},"detail":"(reflection method) {}"}}"#,
                    mname,
                    completion_item_kind::METHOD,
                    sig
                ));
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

        for c in &analysis.sema.constants {
            items.push(format!(
                r#"{{"label":"{}","kind":{},"detail":"const {}: {}"}}"#,
                escape_json(&c.name),
                completion_item_kind::CONSTANT,
                escape_json(&c.name),
                escape_json(&format_sem_type(&analysis.sema, c.ty))
            ));
        }
    }

    format!("[{}]", items.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_completion_profiling_and_reflection() {
        let mut state = ServerState::new();
        let uri = "file:///completion_test.neo";
        let src = r#"struct Sprite:
    x: f32
    y: f32

fn main():
    s = Sprite(x: 10.0, y: 20.0)
    s.
"#;
        state.set_document(uri, src.to_string());

        // 1. General completions (e.g. at line 4: `fn main():`)
        let gen_completions = get_completions(&mut state, uri, 4, 0);
        assert!(gen_completions.contains(r#""label":"profile""#), "Must contain profile keyword completion");
        assert!(gen_completions.contains(r#""label":"clock_cycles""#), "Must contain clock_cycles completion");
        assert!(gen_completions.contains(r#""label":"type_name""#), "Must contain type_name completion");
        assert!(gen_completions.contains(r#""label":"reflect_set""#), "Must contain reflect_set completion");

        // 2. Dot completions (at line 6: `    s.`, col 6)
        let dot_completions = get_completions(&mut state, uri, 6, 6);
        assert!(dot_completions.contains(r#""label":"x""#), "Must contain struct field x");
        assert!(dot_completions.contains(r#""label":"size_of""#), "Must contain reflection method size_of");
        assert!(dot_completions.contains(r#""label":"type_name""#), "Must contain reflection method type_name");
        assert!(dot_completions.contains(r#""label":"fields_of""#), "Must contain reflection method fields_of");
    }
}
