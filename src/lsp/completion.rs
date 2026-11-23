use std::fs;
use std::path::Path;
use rustc_hash::FxHashSet;
use super::json::escape_json;
use super::protocol::completion_item_kind;
use super::protocol::uri_to_path;
use super::state::{
    file_and_offset_for_position, find_enclosing_function_scope, format_sem_type, AnalysisResult,
    ServerState,
};
use crate::sema::{PassMode, SemType, Sema};
use crate::token::TokenKind;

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

    // 2. Context: Dot access 'foo.' or 'foo.bar'
    if let Some(analysis) = analysis_opt {
        match find_dot_completion_context(analysis, uri, line, col) {
            DotContext::Dot(dot_tok_idx) => {
                let dot_items = get_dot_completions(analysis, dot_tok_idx);
                return format!("[{}]", dot_items.join(","));
            }
            DotContext::Suppressed => {
                return "[]".to_string();
            }
            DotContext::NotDot => {}
        }
    } else if trimmed.ends_with('.') {
        return "[]".to_string();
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
            let sig = format_fn_signature(analysis, f);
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

enum DotContext {
    NotDot,
    Suppressed,
    Dot(usize),
}

const TABLE_PROPS: &[(&str, SemType)] = &[
    ("rows", SemType::I32),
    ("count", SemType::I32),
    ("capacity", SemType::I32),
    ("len", SemType::I32),
];

const TABLE_METHODS: &[(&str, &str, SemType)] = &[
    ("spawn", "fn spawn() -> i64", SemType::I64),
    ("push", "fn push(row: Row) -> i32", SemType::I32),
    ("destroy", "fn destroy(handle: Handle) -> bool", SemType::Bool),
    ("append_all", "fn append_all(other: Table) -> void", SemType::Void),
    ("splice", "fn splice(other: Table) -> void", SemType::Void),
];

const SLICE_PROPS: &[(&str, SemType)] = &[("len", SemType::I32), ("ptr", SemType::I64)];

const SLICE_METHODS: &[(&str, &str)] = &[
    ("sum", "fn sum() -> i32"),
    ("min", "fn min() -> i32"),
    ("max", "fn max() -> i32"),
    ("any", "fn any() -> bool"),
    ("all", "fn all() -> bool"),
];

const FIELD_REF_PROPS: &[(&str, &str, SemType)] = &[
    ("name", "str", SemType::Str),
    ("offset", "i32", SemType::I32),
    ("size", "i32", SemType::I32),
    ("type_id", "u32", SemType::U32),
    ("value", "any", SemType::I64),
];

const COMMON_REFL_METHODS: &[(&str, &str)] = &[
    ("type_name", "fn type_name() -> str"),
    ("type_id", "fn type_id() -> i32"),
    ("size_of", "fn size_of() -> i32"),
    ("align_of", "fn align_of() -> i32"),
];

const STRUCT_REFL_METHODS: &[(&str, &str)] = &[
    ("field_count", "fn field_count() -> i32"),
    ("fields_of", "fn fields_of() -> Iterable<Field>"),
];

fn find_dot_completion_context(
    analysis: &AnalysisResult,
    uri: &str,
    line: u32,
    col: u32,
) -> DotContext {
    let Some(cursor_offset) = file_and_offset_for_position(analysis, uri, line, col).map(|o| o as usize) else {
        return DotContext::NotDot;
    };
    let Some(file) = analysis.tokens.source_map.files.iter().find(|f| {
        cursor_offset >= f.base_offset as usize && cursor_offset <= f.end_offset as usize
    }) else {
        return DotContext::NotDot;
    };

    let base = file.base_offset as usize;
    let bytes = analysis.combined_src.as_bytes();
    let mut scan = cursor_offset.min(bytes.len());

    // Walk backward over any partial identifier typed after '.' (e.g. `props.ga`)
    while scan > base && (bytes[scan - 1].is_ascii_alphanumeric() || bytes[scan - 1] == b'_') {
        scan -= 1;
    }
    if scan == base || bytes[scan - 1] != b'.' {
        return DotContext::NotDot;
    }

    let dot_offset = scan - 1;
    if dot_offset > base && bytes[dot_offset - 1] == b'.' {
        return DotContext::Suppressed;
    }

    let tokens = analysis.tokens.as_slice();
    let idx = tokens.partition_point(|t| (t.start() + t.len()) as usize <= dot_offset);
    let Some(tok) = tokens.get(idx) else {
        return DotContext::NotDot;
    };
    let start = tok.start() as usize;
    if dot_offset < start || dot_offset >= start + tok.len() as usize {
        return DotContext::NotDot;
    }

    match tok.kind() {
        TokenKind::Dot => {
            if idx > 0 && matches!(tokens[idx - 1].kind(), TokenKind::IntLit | TokenKind::FloatLit) {
                DotContext::Suppressed
            } else {
                DotContext::Dot(idx)
            }
        }
        TokenKind::FloatLit | TokenKind::DotDot => DotContext::Suppressed,
        _ => DotContext::NotDot,
    }
}

#[derive(Debug, Clone, Copy)]
enum PostfixStep<'a> {
    Field(&'a str),
    Call,
    Index,
}

#[derive(Debug, Clone)]
enum EvalState {
    TypeName(String),
    Value {
        ty: SemType,
        slice_elem: Option<SemType>,
        set_builder_fn: Option<u32>,
    },
}

impl EvalState {
    fn val(ty: SemType) -> Self {
        Self::Value { ty, slice_elem: None, set_builder_fn: None }
    }

    fn from_fn(sema: &Sema, fid: u32) -> Self {
        let f = &sema.functions[fid as usize];
        Self::Value {
            ty: f.ret_type,
            slice_elem: None,
            set_builder_fn: (!f.set_params.is_empty()).then_some(fid),
        }
    }
}

fn find_matching_open(
    tokens: &[crate::token::Token],
    close_idx: usize,
    open_kind: TokenKind,
    close_kind: TokenKind,
) -> Option<usize> {
    let (mut depth, mut i) = (1usize, close_idx);
    while i > 0 && depth > 0 {
        i -= 1;
        let k = tokens[i].kind();
        if k == close_kind {
            depth += 1;
        } else if k == open_kind {
            depth -= 1;
        }
    }
    (depth == 0).then_some(i)
}

fn resolve_dot_receiver(analysis: &AnalysisResult, dot_tok_idx: usize) -> Option<EvalState> {
    let tokens = analysis.tokens.as_slice();
    let src = &analysis.combined_src;
    let sema = &analysis.sema;
    if dot_tok_idx == 0 {
        return None;
    }

    // Collect postfix chain walking backward from `dot_tok_idx`
    let mut steps = Vec::new();
    let mut end_idx = dot_tok_idx;
    let mut base_idx = None;

    while end_idx > 0 {
        let prev = end_idx - 1;
        match tokens[prev].kind() {
            TokenKind::RParen => {
                end_idx = find_matching_open(tokens, prev, TokenKind::LParen, TokenKind::RParen)?;
                steps.push(PostfixStep::Call);
            }
            TokenKind::RBracket => {
                end_idx = find_matching_open(tokens, prev, TokenKind::LBracket, TokenKind::RBracket)?;
                steps.push(PostfixStep::Index);
            }
            TokenKind::Ident => {
                let tok = tokens[prev];
                let name = &src[tok.start() as usize..(tok.start() + tok.len()) as usize];
                if prev >= 1 && tokens[prev - 1].kind() == TokenKind::Dot {
                    steps.push(PostfixStep::Field(name));
                    end_idx = prev - 1;
                } else {
                    base_idx = Some(prev);
                    break;
                }
            }
            _ => break,
        }
    }

    let base_tok = tokens[base_idx?];
    steps.reverse();
    let base_name = &src[base_tok.start() as usize..(base_tok.start() + base_tok.len()) as usize];

    let mut step_idx = 0;
    let mut state = if matches!(steps.first(), Some(PostfixStep::Call)) {
        step_idx = 1;
        if let Some(&fid) = sema.fn_map.get(base_name) {
            EvalState::from_fn(sema, fid)
        } else if let Some(&sid) = sema.struct_map.get(base_name) {
            EvalState::val(SemType::Struct(sid))
        } else {
            return None;
        }
    } else if let Some(item) = find_enclosing_function_scope(analysis, base_tok.start())
        .and_then(|items| items.into_iter().find(|it| it.name == base_name))
    {
        EvalState::val(item.ty)
    } else if let Some(&cid) = sema.const_map.get(base_name) {
        EvalState::val(sema.constants[cid as usize].ty)
    } else if sema.enum_map.contains_key(base_name)
        || sema.flag_map.contains_key(base_name)
        || sema.resolve_type_name(base_name).is_some()
    {
        EvalState::TypeName(base_name.to_string())
    } else {
        return None;
    };

    while step_idx < steps.len() {
        match steps[step_idx] {
            PostfixStep::Field(fname) if matches!(steps.get(step_idx + 1), Some(PostfixStep::Call)) => {
                step_idx += 2;
                state = match state {
                    EvalState::TypeName(tname) => {
                        if let Some(&eid) = sema
                            .enum_map
                            .get(&tname)
                            .filter(|&&eid| sema.enums[eid as usize].variant_map.contains_key(fname))
                        {
                            EvalState::val(SemType::Enum(eid))
                        } else if let Some(&fid) = sema.fn_map.get(&format!("{tname}.{fname}")) {
                            EvalState::from_fn(sema, fid)
                        } else {
                            return None;
                        }
                    }
                    EvalState::Value { ty, slice_elem, set_builder_fn } => {
                        if set_builder_fn.is_some_and(|bfid| {
                            sema.functions[bfid as usize].set_params.iter().any(|sp| sp.name == fname)
                        }) {
                            EvalState::Value { ty, slice_elem, set_builder_fn }
                        } else {
                            resolve_method_call_on_value(sema, ty, fname)?
                        }
                    }
                };
            }
            PostfixStep::Field(fname) => {
                step_idx += 1;
                state = match state {
                    EvalState::TypeName(tname) => {
                        if let Some(&eid) = sema
                            .enum_map
                            .get(&tname)
                            .filter(|&&eid| sema.enums[eid as usize].variant_map.contains_key(fname))
                        {
                            EvalState::val(SemType::Enum(eid))
                        } else if let Some(&fid) = sema
                            .flag_map
                            .get(&tname)
                            .filter(|&&fid| sema.flags[fid as usize].variant_map.contains_key(fname))
                        {
                            EvalState::val(SemType::Flags(fid))
                        } else {
                            return None;
                        }
                    }
                    EvalState::Value { ty, .. } => {
                        let (next_ty, slice_elem) = resolve_field_on_value(sema, ty, fname)?;
                        EvalState::Value { ty: next_ty, slice_elem, set_builder_fn: None }
                    }
                };
            }
            PostfixStep::Index => {
                step_idx += 1;
                state = match state {
                    EvalState::Value { ty: SemType::Slice(elem_id), slice_elem, .. } => {
                        let elem_ty = sema.types.get(elem_id as usize).copied().or(slice_elem)?;
                        EvalState::val(elem_ty)
                    }
                    EvalState::Value { ty: SemType::Table(tid), .. } => {
                        EvalState::val(SemType::Struct(sema.tables.get(tid as usize)?.row_struct_id))
                    }
                    _ => return None,
                };
            }
            PostfixStep::Call => return None,
        }
    }

    match state {
        EvalState::Value { ty: SemType::Error, set_builder_fn: None, .. } => None,
        other => Some(other),
    }
}

fn resolve_field_on_value(sema: &Sema, ty: SemType, fname: &str) -> Option<(SemType, Option<SemType>)> {
    match ty {
        SemType::Struct(sid) => Some((sema.structs.get(sid as usize)?.get_field(fname)?.ty, None)),
        SemType::Table(tid) => {
            if let Some(&(_, pty)) = TABLE_PROPS.iter().find(|&&(n, _)| n == fname) {
                return Some((pty, None));
            }
            let tdef = sema.tables.get(tid as usize)?;
            let elem_ty = tdef
                .columns
                .iter()
                .find(|c| c.name == fname)
                .map(|c| c.ty)
                .or_else(|| tdef.struct_columns.get(fname).map(|&sid| SemType::Struct(sid)))?;
            Some((SemType::Slice(sema.type_id_of(elem_ty)), Some(elem_ty)))
        }
        SemType::View(vid) => {
            let (_, fty) = sema.views.get(vid as usize)?.fields.iter().find(|(n, _)| n == fname)?;
            Some((*fty, None))
        }
        SemType::Slice(_) => SLICE_PROPS.iter().find(|&&(n, _)| n == fname).map(|&(_, t)| (t, None)),
        SemType::FieldRef(_) => FIELD_REF_PROPS.iter().find(|&&(n, _, _)| n == fname).map(|&(_, _, t)| (t, None)),
        _ => None,
    }
}

fn resolve_method_call_on_value(sema: &Sema, ty: SemType, mname: &str) -> Option<EvalState> {
    if let SemType::Table(_) = ty {
        if let Some(&(_, _, rty)) = TABLE_METHODS.iter().find(|&&(n, _, _)| n == mname) {
            return Some(EvalState::val(rty));
        }
        if let Some(&(_, pty)) = TABLE_PROPS.iter().find(|&&(n, _)| n == mname) {
            return Some(EvalState::val(pty));
        }
    }
    if mname == "len" {
        return Some(EvalState::val(SemType::I32));
    }
    if mname == "debug" {
        return Some(EvalState::val(ty));
    }

    let ufcs_fid = sema
        .type_name_of(ty)
        .and_then(|tname| sema.fn_map.get(&format!("{tname}.{mname}")).copied())
        .or_else(|| {
            sema.fn_map
                .get(mname)
                .copied()
                .filter(|&fid| sema.functions[fid as usize].params.first().map(|p| p.1) == Some(ty))
        })?;
    Some(EvalState::from_fn(sema, ufcs_fid))
}

fn format_fn_signature(analysis: &AnalysisResult, f: &crate::sema::FnDef) -> String {
    let params: Vec<String> = f
        .params
        .iter()
        .map(|p| {
            let name = &analysis.combined_src[p.0.0 as usize..p.0.0 as usize + p.0.1 as usize];
            let ty_str = format_sem_type(&analysis.sema, p.1);
            match p.2 {
                PassMode::BorrowMut => format!("mut {name}: {ty_str}"),
                PassMode::Own => format!("own {name}: {ty_str}"),
                PassMode::Borrow => format!("{name}: {ty_str}"),
            }
        })
        .collect();
    let ret = if f.ret_type != SemType::Void {
        format!(" -> {}", format_sem_type(&analysis.sema, f.ret_type))
    } else {
        String::new()
    };
    format!("fn {}({}){}", f.name, params.join(", "), ret)
}

fn push_dot_item(
    items: &mut Vec<String>,
    seen: &mut FxHashSet<String>,
    label: &str,
    kind: u32,
    detail: &str,
    sort_prefix: &str,
) {
    if seen.insert(label.to_string()) {
        items.push(format!(
            r#"{{"label":"{}","kind":{},"detail":"{}","sortText":"{}_{}"}}"#,
            escape_json(label),
            kind,
            escape_json(detail),
            sort_prefix,
            escape_json(label),
        ));
    }
}

fn append_type_qualified_static_fns(
    analysis: &AnalysisResult,
    type_name: &str,
    items: &mut Vec<String>,
    seen: &mut FxHashSet<String>,
    sort_prefix: &str,
) {
    let prefix = format!("{type_name}.");
    for f in &analysis.sema.functions {
        if let Some(short_name) = f.name.strip_prefix(&prefix) {
            push_dot_item(items, seen, short_name, completion_item_kind::FUNCTION, &format_fn_signature(analysis, f), sort_prefix);
        }
    }
}

fn append_ufcs_methods(
    analysis: &AnalysisResult,
    receiver_ty: SemType,
    items: &mut Vec<String>,
    seen: &mut FxHashSet<String>,
) {
    if let Some(tname) = analysis.sema.type_name_of(receiver_ty) {
        let prefix = format!("{tname}.");
        for f in &analysis.sema.functions {
            if let Some(short) = f.name.strip_prefix(&prefix) {
                if f.params.first().map(|p| p.1) == Some(receiver_ty) {
                    push_dot_item(items, seen, short, completion_item_kind::METHOD, &format_fn_signature(analysis, f), "1");
                }
            }
        }
    }
    for f in &analysis.sema.functions {
        if !f.name.contains('.') && f.params.first().map(|p| p.1) == Some(receiver_ty) {
            push_dot_item(items, seen, &f.name, completion_item_kind::METHOD, &format_fn_signature(analysis, f), "2");
        }
    }
}

fn append_refl_methods(items: &mut Vec<String>, seen: &mut FxHashSet<String>, methods: &[(&str, &str)]) {
    for &(mname, sig) in methods {
        push_dot_item(items, seen, mname, completion_item_kind::METHOD, &format!("(reflection method) {sig}"), "3");
    }
}

fn append_value_completions(
    analysis: &AnalysisResult,
    ty: SemType,
    items: &mut Vec<String>,
    seen: &mut FxHashSet<String>,
) {
    let sema = &analysis.sema;
    let mut include_common_refl = true;

    match ty {
        SemType::Struct(sid) => {
            if let Some(s) = sema.structs.get(sid as usize) {
                for field in &s.fields {
                    let detail = format!("{}.{}: {}", s.name, field.name, format_sem_type(sema, field.ty));
                    push_dot_item(items, seen, &field.name, completion_item_kind::FIELD, &detail, "0");
                }
            }
            append_ufcs_methods(analysis, ty, items, seen);
            append_refl_methods(items, seen, STRUCT_REFL_METHODS);
        }
        SemType::Table(tid) => {
            if let Some(t) = sema.tables.get(tid as usize) {
                for col in &t.columns {
                    let detail = format!("{}.{}: [{}]", t.name, col.name, format_sem_type(sema, col.ty));
                    push_dot_item(items, seen, &col.name, completion_item_kind::FIELD, &detail, "0");
                }
                for (cname, &sid) in &t.struct_columns {
                    let detail = format!("{}.{}: [{}]", t.name, cname, format_sem_type(sema, SemType::Struct(sid)));
                    push_dot_item(items, seen, cname, completion_item_kind::FIELD, &detail, "0");
                }
            }
            for &(pname, pty) in TABLE_PROPS {
                push_dot_item(items, seen, pname, completion_item_kind::FIELD, &format_sem_type(sema, pty), "1");
            }
            for &(mname, sig, _) in TABLE_METHODS {
                push_dot_item(items, seen, mname, completion_item_kind::METHOD, sig, "1");
            }
            append_ufcs_methods(analysis, ty, items, seen);
            append_refl_methods(items, seen, &[("column_count", "fn column_count() -> i32")]);
        }
        SemType::View(vid) => {
            if let Some(v) = sema.views.get(vid as usize) {
                for (fname, fty) in &v.fields {
                    let detail = format!("{}.{}: {}", v.name, fname, format_sem_type(sema, *fty));
                    push_dot_item(items, seen, fname, completion_item_kind::FIELD, &detail, "0");
                }
            }
            append_ufcs_methods(analysis, ty, items, seen);
            include_common_refl = false;
        }
        SemType::Slice(_) => {
            for &(pname, pty) in SLICE_PROPS {
                push_dot_item(items, seen, pname, completion_item_kind::FIELD, &format_sem_type(sema, pty), "0");
            }
            for &(mname, sig) in SLICE_METHODS {
                push_dot_item(items, seen, mname, completion_item_kind::METHOD, sig, "1");
            }
            append_ufcs_methods(analysis, ty, items, seen);
            include_common_refl = false;
        }
        SemType::FieldRef(_) => {
            for &(pname, pty, _) in FIELD_REF_PROPS {
                push_dot_item(items, seen, pname, completion_item_kind::FIELD, pty, "0");
            }
            include_common_refl = false;
        }
        SemType::Enum(_) | SemType::Flags(_) => {
            append_ufcs_methods(analysis, ty, items, seen);
            append_refl_methods(items, seen, &[("variant_count", "fn variant_count() -> i32")]);
        }
        SemType::Str => {
            push_dot_item(items, seen, "len", completion_item_kind::METHOD, "fn len() -> i32", "0");
            append_ufcs_methods(analysis, ty, items, seen);
        }
        SemType::Void | SemType::Error => include_common_refl = false,
        _ => append_ufcs_methods(analysis, ty, items, seen),
    }

    if include_common_refl {
        append_refl_methods(items, seen, COMMON_REFL_METHODS);
    }
}

fn get_dot_completions(analysis: &AnalysisResult, dot_tok_idx: usize) -> Vec<String> {
    let mut items = Vec::new();
    let mut seen: FxHashSet<String> = FxHashSet::default();
    let sema = &analysis.sema;

    match resolve_dot_receiver(analysis, dot_tok_idx) {
        Some(EvalState::Value { ty, set_builder_fn: Some(fn_id), .. }) => {
            if let Some(f) = sema.functions.get(fn_id as usize) {
                for sp in &f.set_params {
                    let detail = format!("(set parameter) {}.{}: {}", f.name, sp.name, format_sem_type(sema, sp.ty));
                    push_dot_item(&mut items, &mut seen, &sp.name, completion_item_kind::METHOD, &detail, "0");
                }
            }
            if ty != SemType::Void && ty != SemType::Error {
                append_value_completions(analysis, ty, &mut items, &mut seen);
            }
        }
        Some(EvalState::Value { ty, set_builder_fn: None, .. }) => {
            append_value_completions(analysis, ty, &mut items, &mut seen);
        }
        Some(EvalState::TypeName(tname)) => {
            let static_sort = if let Some(&eid) = sema.enum_map.get(&tname) {
                let e = &sema.enums[eid as usize];
                for v in &e.variants {
                    let detail = if v.payload_types.is_empty() {
                        format!("{}.{}", e.name, v.name)
                    } else {
                        let payloads: Vec<String> = v.payload_types.iter().map(|&pt| format_sem_type(sema, pt)).collect();
                        format!("{}.{}({})", e.name, v.name, payloads.join(", "))
                    };
                    push_dot_item(&mut items, &mut seen, &v.name, completion_item_kind::ENUM_MEMBER, &detail, "0");
                }
                "1"
            } else if let Some(&fid) = sema.flag_map.get(&tname) {
                let fl = &sema.flags[fid as usize];
                for v in &fl.variants {
                    let detail = format!("{}.{} = {}", fl.name, v.name, v.value);
                    push_dot_item(&mut items, &mut seen, &v.name, completion_item_kind::ENUM_MEMBER, &detail, "0");
                }
                "1"
            } else {
                "0"
            };
            append_type_qualified_static_fns(analysis, &tname, &mut items, &mut seen, static_sort);
        }
        None => {}
    }

    items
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

    #[test]
    fn test_dot_completion_set_struct_alias_scoped() {
        let mut state = ServerState::new();
        let uri = "file:///neoui_props_test.neo";
        let src = r#"enum KeyCode:
    A
    Alt

enum FlowDirection:
    Right
    Down

struct OtherStruct:
    alpha: f32
    angle: f32

struct LayoutProps:
    x: f32 = 0.0
    y: f32 = 0.0
    width: f32 = 0.0
    height: f32 = 0.0
    pad: f32 = 4.0
    gap: f32 = 6.0

struct Ui:
    depth: i32

fn push_container(mut ui: Ui, flow: FlowDirection, props: LayoutProps) -> i32:
    set:
        color: u32 = 0
        rad: f32 = 0.0
    return 0

fn row(mut ui: Ui) -> i32:
    set LayoutProps(gap = 8.0) as props
    props.
    return push_container(ui, FlowDirection.Right, props)
"#;
        state.set_document(uri, src.to_string());

        // Line 31: `    props.` (col 10)
        let dot = get_completions(&mut state, uri, 31, 10);
        assert!(dot.contains(r#""label":"gap""#), "Must suggest LayoutProps.gap: {}", dot);
        assert!(dot.contains(r#""label":"width""#), "Must suggest LayoutProps.width: {}", dot);
        assert!(dot.contains(r#""label":"pad""#), "Must suggest LayoutProps.pad: {}", dot);
        assert!(!dot.contains(r#""label":"A""#), "Must NOT suggest KeyCode.A: {}", dot);
        assert!(!dot.contains(r#""label":"Alt""#), "Must NOT suggest KeyCode.Alt: {}", dot);
        assert!(!dot.contains(r#""label":"alpha""#), "Must NOT suggest OtherStruct.alpha: {}", dot);
        assert!(!dot.contains(r#""label":"angle""#), "Must NOT suggest OtherStruct.angle: {}", dot);
        assert!(!dot.contains(r#""label":"color""#), "Must NOT suggest push_container set param color: {}", dot);
        assert!(!dot.contains(r#""label":"depth""#), "Must NOT suggest Ui.depth: {}", dot);
    }

    #[test]
    fn test_dot_completion_partial_ident_enum_chained_and_set_builder() {
        let mut state = ServerState::new();
        let uri = "file:///dot_cases_test.neo";
        let src = r#"enum FlowDirection:
    Right
    Down

enum KeyCode:
    A

struct LayoutProps:
    gap: f32 = 6.0
    pad: f32 = 4.0

struct Quads:
    border_thickness: f32

struct Ui:
    quads: Quads

fn push_container(mut ui: Ui, flow: FlowDirection, props: LayoutProps) -> i32:
    set:
        color: u32 = 0
        rad: f32 = 0.0
    return 0

fn other_builder() -> i32:
    set:
        unrelated_opt: i32 = 1
    return 0

fn row(mut ui: Ui) -> i32:
    set LayoutProps(gap = 8.0) as props
    props.ga
    f = FlowDirection.
    q = ui.quads.
    r = push_container(ui, FlowDirection.Down, props).color(0).
    x = 8.
    return r
"#;
        state.set_document(uri, src.to_string());

        // 1. Partial identifier `    props.ga` (line 30, col 12)
        let partial = get_completions(&mut state, uri, 30, 12);
        assert!(partial.contains(r#""label":"gap""#), "Partial dot must suggest LayoutProps.gap: {}", partial);
        assert!(!partial.contains(r#""label":"fn""#), "Partial dot must NOT fall through to keywords: {}", partial);
        assert!(!partial.contains(r#""label":"A""#), "Partial dot must NOT suggest unrelated enums: {}", partial);

        // 2. Enum receiver `    f = FlowDirection.` (line 31, col 22)
        let enum_dot = get_completions(&mut state, uri, 31, 22);
        assert!(enum_dot.contains(r#""label":"Right""#), "Must suggest FlowDirection.Right: {}", enum_dot);
        assert!(enum_dot.contains(r#""label":"Down""#), "Must suggest FlowDirection.Down: {}", enum_dot);
        assert!(!enum_dot.contains(r#""label":"A""#), "Must NOT suggest KeyCode.A: {}", enum_dot);
        assert!(!enum_dot.contains(r#""label":"gap""#), "Must NOT suggest struct fields: {}", enum_dot);

        // 3. Chained member access `    q = ui.quads.` (line 32, col 17)
        let chained = get_completions(&mut state, uri, 32, 17);
        assert!(chained.contains(r#""label":"border_thickness""#), "Must suggest Quads.border_thickness: {}", chained);
        assert!(!chained.contains(r#""label":"gap""#), "Must NOT suggest LayoutProps.gap: {}", chained);

        // 4. Set-builder call chain `    r = push_container(ui, FlowDirection.Down, props).color(0).` (line 33, col 63)
        let builder = get_completions(&mut state, uri, 33, 63);
        assert!(builder.contains(r#""label":"color""#), "Must suggest push_container.color: {}", builder);
        assert!(builder.contains(r#""label":"rad""#), "Must suggest push_container.rad: {}", builder);
        assert!(!builder.contains(r#""label":"unrelated_opt""#), "Must NOT suggest other_builder.unrelated_opt: {}", builder);

        // 5. Numeric literal `    x = 8.` (line 34, col 10)
        let num_dot = get_completions(&mut state, uri, 34, 10);
        assert_eq!(num_dot, "[]", "Float literal dot must not trigger completions");
    }

    #[test]
    fn test_dot_completion_real_neoui_row_props() {
        let mut state = ServerState::new();
        let canon = std::fs::canonicalize("examples/neoui.neo").unwrap();
        let uri = crate::lsp::protocol::path_to_uri(&canon);
        let orig = std::fs::read_to_string(&canon).unwrap();
        let needle = "    set LayoutProps(gap = 8.0) as props\n";
        let injected = orig.replacen(needle, &format!("{}    props.\n", needle), 1);
        assert_ne!(orig, injected, "Must find fn row set LayoutProps line in examples/neoui.neo");
        state.set_document(&uri, injected.clone());

        let (line_idx, _) = injected
            .lines()
            .enumerate()
            .find(|(_, l)| *l == "    props.")
            .expect("Must find injected props. line");

        let dot = get_completions(&mut state, &uri, line_idx as u32, 10);
        assert!(dot.contains(r#""label":"gap""#), "Must contain LayoutProps.gap: {}", dot);
        assert!(dot.contains(r#""label":"align""#), "Must contain LayoutProps.align: {}", dot);
        assert_eq!(
            dot.matches(r#""label":"align""#).count(),
            1,
            "LayoutProps.align must appear exactly once: {}",
            dot
        );
        assert!(!dot.contains(r#""label":"A""#), "Must NOT contain KeyCode.A: {}", dot);
        assert!(!dot.contains(r#""label":"Alt""#), "Must NOT contain KeyCode.Alt: {}", dot);
        assert!(!dot.contains(r#""label":"alpha""#), "Must NOT contain unrelated alpha: {}", dot);
    }
}
