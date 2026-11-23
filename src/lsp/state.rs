use std::collections::VecDeque;
use std::fs;
use std::path::{Path, PathBuf};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::ast::*;
use crate::lexer::Lexer;
use crate::parser::{Parser, ParserScratch};
use crate::sema::{FunctionValidator, LocalSymbolKind, PassMode, SemType, Sema, VarInfo};
use crate::token::{TokenKind, Tokens};
use super::protocol::{diagnostic_severity, path_to_uri, uri_to_path};

pub fn format_sem_type(sema: &Sema, ty: SemType) -> String {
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
        SemType::Struct(sid) => {
            if let Some(s) = sema.structs.get(sid as usize) {
                s.name.clone()
            } else {
                format!("struct_{}", sid)
            }
        }
        SemType::Enum(eid) => {
            if let Some(e) = sema.enums.get(eid as usize) {
                e.name.clone()
            } else {
                format!("enum_{}", eid)
            }
        }
        SemType::Flags(fid) => {
            if let Some(f) = sema.flags.get(fid as usize) {
                f.name.clone()
            } else {
                format!("flags_{}", fid)
            }
        }
        SemType::Table(tid) => {
            if let Some(t) = sema.tables.get(tid as usize) {
                t.name.clone()
            } else {
                format!("table_{}", tid)
            }
        }
        SemType::View(vid) => {
            if let Some(v) = sema.views.get(vid as usize) {
                v.name.clone()
            } else {
                format!("view_{}", vid)
            }
        }
        SemType::Slice(elem_id) => {
            if let Some(&elem_ty) = sema.types.get(elem_id as usize) {
                format!("[{}]", format_sem_type(sema, elem_ty))
            } else {
                "[]".to_string()
            }
        }
        SemType::Handle(inner_id) => {
            if let Some(&inner_ty) = sema.types.get(inner_id as usize) {
                format!("Handle[{}]", format_sem_type(sema, inner_ty))
            } else {
                "Handle".to_string()
            }
        }
        SemType::FieldRef(sid) => {
            if let Some(sdef) = sema.structs.get(sid as usize) {
                format!("FieldRef[{}]", sdef.name)
            } else {
                "FieldRef".to_string()
            }
        }
        SemType::Multi(fid) => {
            if let Some(fdef) = sema.functions.get(fid as usize) {
                let parts: Vec<_> = fdef.ret_types.iter().map(|&t| format_sem_type(sema, t)).collect();
                format!("({})", parts.join(", "))
            } else {
                "(...)".to_string()
            }
        }
        SemType::Error => "unknown".to_string(),
    }
}

#[derive(Debug, Clone)]
pub struct LocalScopeItem {
    pub name: String,
    pub kind_label: &'static str,
    pub ty: SemType,
    pub ty_str: String,
    pub span: (u32, u32),
    pub is_param: bool,
    pub is_mut: bool,
    pub scope_range: (u32, u32),
}

pub fn find_enclosing_function_scope(
    analysis: &AnalysisResult,
    offset: u32,
) -> Option<Vec<LocalScopeItem>> {
    let file = analysis.tokens.source_map.files.iter().find(|f| {
        offset >= f.base_offset && offset <= f.end_offset
    }).or_else(|| analysis.tokens.source_map.files.first())?;

    let mut file_decls = Vec::new();
    for &did in &analysis.decls {
        let decl = &analysis.arena.decls[did.0 as usize];
        let (name_span, is_func) = match decl {
            DeclKind::Function { name, .. } => (*name, true),
            DeclKind::Const { name, .. } => (*name, false),
            DeclKind::Sys { name, .. } => (*name, true),
            DeclKind::Pipeline { name, .. } => (*name, true),
            DeclKind::Struct { name, .. } => (*name, false),
            DeclKind::Enum { name, .. } => (*name, false),
            DeclKind::Flags { name, .. } => (*name, false),
            DeclKind::Table { name, .. } => (*name, false),
            DeclKind::View { name, .. } => (*name, false),
            DeclKind::Proto { name, .. } => (*name, false),
            DeclKind::Bind { name, .. } => (*name, false),
            DeclKind::Use(_) => continue,
        };

        if name_span.0 >= file.base_offset && name_span.0 <= file.end_offset {
            file_decls.push((did, name_span.0, is_func));
        }
    }

    file_decls.sort_by_key(|d| d.1);

    let mut enclosing_did = None;
    let mut func_range = None;

    for (i, &(did, start, is_func)) in file_decls.iter().enumerate() {
        let decl_start = start.saturating_sub(3);
        let decl_end = if i + 1 < file_decls.len() {
            file_decls[i + 1].1.saturating_sub(3)
        } else {
            file.end_offset
        };

        if offset >= decl_start && offset <= decl_end {
            if is_func {
                enclosing_did = Some(did);
                func_range = Some((decl_start, decl_end));
            }
            break;
        }
    }

    let did = enclosing_did?;
    let (func_start, func_end) = func_range?;

    let mut validator = FunctionValidator::new();
    validator.record_symbols = true;
    validator.scope_stack.push(func_end);
    validator.file_name = analysis.sema.file_name.clone();
    validator.source_map = analysis.sema.source_map.clone();

    let decl = &analysis.arena.decls[did.0 as usize];
    match decl {
        DeclKind::Function { owner_type, name, body, .. } => {
            if let Some(stmts) = body.as_parsed() {
                let fname = crate::sema::Sema::qualified_fn_name(&analysis.combined_src, *owner_type, *name);
                if let Some(&fid) = analysis.sema.fn_map.get(fname.as_ref()) {
                    validator.validate_function(&analysis.sema, &analysis.arena, &analysis.combined_src, fid, stmts);
                }
            }
        }
        DeclKind::Sys { name, params, body } => {
            if let Some(stmts) = body.as_parsed() {
                let sys_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                for p in analysis.arena.param_slice(*params) {
                    let pname = analysis.combined_src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize].to_string();
                    let sem_ty = analysis.sema.resolve_ast_type(&analysis.arena, &analysis.combined_src, p.ty);
                    let mode = if p.is_own { PassMode::Own } else if p.is_mut { PassMode::BorrowMut } else { PassMode::Borrow };
                    validator.vars.push(VarInfo::new(&analysis.combined_src, p.name, sem_ty, mode));
                    validator.push_symbol(pname, p.name, (func_start, func_end), sem_ty, mode, LocalSymbolKind::Parameter);
                }
                validator.current_ret_type = Some(SemType::Void);
                let _ = validator.check_stmts(&analysis.sema, &analysis.arena, &analysis.combined_src, stmts, SemType::Void, None, false, sys_name);
            }
        }
        DeclKind::Pipeline { name, body, .. } => {
            if let Some(stmts) = body.as_parsed() {
                let pipe_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if let Some(&fid) = analysis.sema.fn_map.get(pipe_name) {
                    validator.validate_function(&analysis.sema, &analysis.arena, &analysis.combined_src, fid, stmts);
                }
            }
        }
        _ => return None,
    }

    let mut matched_symbols = Vec::new();
    for sym in validator.collected_symbols {
        if offset >= sym.scope_range.0 && offset <= sym.scope_range.1 {
            matched_symbols.push(sym);
        }
    }

    // Sort so innermost scope comes first (smallest scope range length), with later definitions preferred on equal scope
    matched_symbols.sort_by(|a, b| {
        let len_a = a.scope_range.1.saturating_sub(a.scope_range.0);
        let len_b = b.scope_range.1.saturating_sub(b.scope_range.0);
        len_a.cmp(&len_b).then_with(|| b.def_span.0.cmp(&a.def_span.0))
    });

    let items: Vec<LocalScopeItem> = matched_symbols.into_iter().map(|sym| {
        let is_mut = sym.mode == PassMode::BorrowMut;
        let is_param = sym.kind == LocalSymbolKind::Parameter || sym.kind == LocalSymbolKind::SetParameter;
        let ty_str = format_sem_type(&analysis.sema, sym.ty);
        LocalScopeItem {
            name: sym.name,
            kind_label: sym.kind.label(),
            ty: sym.ty,
            ty_str,
            span: sym.def_span,
            is_param,
            is_mut,
            scope_range: sym.scope_range,
        }
    }).collect();

    Some(items)
}

#[derive(Debug, Clone)]
pub struct SetParamTarget {
    pub fn_name: String,
    pub param_name: String,
    pub ty_str: String,
    pub span: (u32, u32),
}

pub fn find_set_builder_target(
    analysis: &AnalysisResult,
    tok_idx: usize,
) -> Option<SetParamTarget> {
    if tok_idx == 0 {
        return None;
    }

    let tokens = analysis.tokens.as_slice();
    let tok = tokens[tok_idx];
    if tok.kind() != TokenKind::Ident {
        return None;
    }

    let ident = &analysis.combined_src[tok.start() as usize..(tok.start() + tok.len()) as usize];

    // Must be preceded by `.` to be a chained builder method
    if tokens[tok_idx - 1].kind() != TokenKind::Dot {
        return None;
    }

    // Walk backwards through method chain to find the originating function
    let mut cur = tok_idx - 1; // points to Dot
    let mut target_fn: Option<&crate::sema::FnDef> = None;

    while cur > 0 && tokens[cur].kind() == TokenKind::Dot {
        let prev = cur - 1;
        if tokens[prev].kind() == TokenKind::RParen {
            // Find matching LParen by walking backwards
            let mut depth = 1;
            let mut p = prev;
            while p > 0 && depth > 0 {
                p -= 1;
                if tokens[p].kind() == TokenKind::RParen {
                    depth += 1;
                } else if tokens[p].kind() == TokenKind::LParen {
                    depth -= 1;
                }
            }
            if depth != 0 || p == 0 {
                break;
            }
            // Token before LParen is the callee ident
            let callee_tok = tokens[p - 1];
            if callee_tok.kind() == TokenKind::Ident {
                let callee_name = &analysis.combined_src[callee_tok.start() as usize..(callee_tok.start() + callee_tok.len()) as usize];
                if let Some(&fid) = analysis.sema.fn_map.get(callee_name) {
                    let f = &analysis.sema.functions[fid as usize];
                    if f.set_params.iter().any(|sp| sp.name == ident) {
                        target_fn = Some(f);
                        break;
                    }
                }
                // If callee_tok is preceded by Dot, it might be another builder method in chain; continue loop
                if p >= 2 && tokens[p - 2].kind() == TokenKind::Dot {
                    cur = p - 2;
                    continue;
                }
            }
            break;
        } else {
            break;
        }
    }

    // Fallback: If backward walk didn't find the function, check all functions having this set_param
    if target_fn.is_none() {
        for f in &analysis.sema.functions {
            if f.set_params.iter().any(|sp| sp.name == ident) {
                target_fn = Some(f);
                break;
            }
        }
    }

    let f = target_fn?;
    let sp = f.set_params.iter().find(|p| p.name == ident)?;

    Some(SetParamTarget {
        fn_name: f.name.clone(),
        param_name: sp.name.clone(),
        ty_str: format_sem_type(&analysis.sema, sp.ty),
        span: sp.span,
    })
}

#[derive(Debug, Clone)]
pub struct DiagnosticItem {
    pub uri: String,
    pub start_line: u32,
    pub start_col: u32,
    pub end_line: u32,
    pub end_col: u32,
    pub message: String,
    pub severity: u32,
}

pub struct AnalysisResult {
    pub arena: AstArena,
    pub sema: Sema,
    pub combined_src: String,
    pub tokens: Tokens,
    pub decls: Vec<DeclId>,
    pub diagnostics: Vec<DiagnosticItem>,
}

pub struct ServerState {
    pub open_docs: FxHashMap<String, String>,
    pub workspace_root: Option<PathBuf>,
    pub cached_analysis: FxHashMap<String, AnalysisResult>,
}

impl ServerState {
    pub fn new() -> Self {
        Self {
            open_docs: FxHashMap::default(),
            workspace_root: None,
            cached_analysis: FxHashMap::default(),
        }
    }

    pub fn set_document(&mut self, uri: &str, content: String) {
        self.open_docs.insert(uri.to_string(), content);
    }

    pub fn remove_document(&mut self, uri: &str) {
        self.open_docs.remove(uri);
        self.cached_analysis.remove(uri);
    }

    pub fn get_document_text(&self, uri: &str) -> Option<&str> {
        self.open_docs.get(uri).map(|s| s.as_str())
    }

    pub fn analyze(&mut self, uri: &str) -> Option<&AnalysisResult> {
        let root_path = uri_to_path(uri)?;
        let result = self.run_analysis(&root_path, uri);
        self.cached_analysis.insert(uri.to_string(), result);
        self.cached_analysis.get(uri)
    }

    fn run_analysis(&self, root_path: &Path, root_uri: &str) -> AnalysisResult {
        let mut arena = AstArena::new();
        let mut sema = Sema::new();
        let mut combined_src = String::new();
        let mut visited: FxHashSet<PathBuf> = FxHashSet::default();
        let mut queue: VecDeque<PathBuf> = VecDeque::new();
        let mut all_decls = Vec::new();
        let mut combined_tokens = Tokens::with_capacity(4096);
        let mut parser_scratch = ParserScratch::new();
        let mut diagnostic_items = Vec::new();

        let canon_root = root_path.canonicalize().unwrap_or_else(|_| root_path.to_path_buf());
        queue.push_back(canon_root);

        while let Some(path) = queue.pop_front() {
            if !visited.insert(path.clone()) {
                continue;
            }

            let path_uri = path_to_uri(&path);
            let content_opt = if let Some(mem) = self.open_docs.get(&path_uri) {
                Some(mem.clone())
            } else if path == *root_path && self.open_docs.contains_key(root_uri) {
                Some(self.open_docs[root_uri].clone())
            } else {
                fs::read_to_string(&path).ok()
            };

            let content = match content_opt {
                Some(c) => c,
                None => continue,
            };

            let base_offset = combined_src.len() as u32;
            combined_src.push_str(&content);
            let end_offset = combined_src.len() as u32;
            combined_src.push('\n');

            let path_str = path.display().to_string();
            combined_tokens.source_map.add_file(path_str.clone(), base_offset, end_offset);

            let mut lexer = Lexer::new_with_offset(&content, base_offset);
            let start_tok_idx = combined_tokens.len();
            lexer.lex_append(&mut combined_tokens);

            let mut parser = Parser::new_with_scratch(&combined_tokens, &combined_src, parser_scratch)
                .with_pos(start_tok_idx)
                .with_lazy_bodies(false);
            let file_decls = parser.parse_program(&mut arena);
            let decl_slice = arena.decl_slice(file_decls);
            parser_scratch = parser.take_scratch();

            for diag in parser_scratch.scratch_diagnostics.drain(..) {
                let loc = combined_tokens.source_map.lookup(&combined_src, diag.span.0);
                let start_l = loc.line.saturating_sub(1) as u32;
                let start_c = loc.col.saturating_sub(1) as u32;
                let end_c = start_c + diag.span.1.max(1);

                diagnostic_items.push(DiagnosticItem {
                    uri: path_uri.clone(),
                    start_line: start_l,
                    start_col: start_c,
                    end_line: start_l,
                    end_col: end_c,
                    message: diag.message,
                    severity: diagnostic_severity::ERROR,
                });
            }

            let use_spans: Vec<(u32, u32)> = decl_slice
                .iter()
                .filter_map(|&did| {
                    all_decls.push(did);
                    if let DeclKind::Use(span) = arena.decls[did.0 as usize] {
                        Some(span)
                    } else {
                        None
                    }
                })
                .collect();

            let parent_dir = path.parent().unwrap_or(Path::new("."));

            for span in use_spans {
                let use_raw = combined_src[span.0 as usize..span.0 as usize + span.1 as usize].trim();
                let clean = use_raw.trim_matches('"').trim_end_matches(".*").trim();
                let target = if clean.ends_with(".neo") {
                    let cand = parent_dir.join(clean);
                    if cand.exists() {
                        Some(cand)
                    } else {
                        None
                    }
                } else {
                    let rel = clean.replace('.', "/");
                    let cand1 = parent_dir.join(format!("{}.neo", rel));
                    let cand2 = parent_dir.join(&rel);
                    if cand1.exists() {
                        Some(cand1)
                    } else if cand2.exists() {
                        Some(cand2)
                    } else {
                        self.workspace_root
                            .as_ref()
                            .map(|r| r.join("std").join(format!("{}.neo", rel)))
                            .filter(|p| p.exists())
                            .or_else(|| {
                                let p = Path::new("std").join(format!("{}.neo", rel));
                                if p.exists() { Some(p) } else { None }
                            })
                    }
                };

                if let Some(t) = target {
                    if let Ok(canon) = t.canonicalize() {
                        queue.push_back(canon);
                    }
                }
            }
        }

        let decl_list = arena.alloc_decl_list(all_decls.clone());
        sema.file_name = Some(root_path.display().to_string());
        sema.source_map = Some(combined_tokens.source_map.clone());
        sema.register_signatures(&arena, &combined_src, decl_list);

        for err in &sema.errors {
            diagnostic_items.push(DiagnosticItem {
                uri: root_uri.to_string(),
                start_line: 0,
                start_col: 0,
                end_line: 0,
                end_col: 1,
                message: err.clone(),
                severity: diagnostic_severity::ERROR,
            });
        }

        AnalysisResult {
            arena,
            sema,
            combined_src,
            tokens: combined_tokens,
            decls: all_decls,
            diagnostics: diagnostic_items,
        }
    }
}

pub fn file_and_offset_for_position(
    analysis: &AnalysisResult,
    uri: &str,
    line: u32,
    col: u32,
) -> Option<u32> {
    let target_file = analysis.tokens.source_map.files.iter().find(|f| {
        f.name == uri || uri.ends_with(&f.name) || f.name.ends_with(uri.strip_prefix("file://").unwrap_or(uri))
    }).or_else(|| analysis.tokens.source_map.files.first())?;

    let base = target_file.base_offset as usize;
    let end = target_file.end_offset as usize;
    if base > analysis.combined_src.len() || end > analysis.combined_src.len() || base >= end {
        return None;
    }

    let file_src = &analysis.combined_src[base..end];
    let mut cur_line = 0;
    let mut line_start_in_file = 0;

    for (idx, b) in file_src.bytes().enumerate() {
        if cur_line == line {
            break;
        }
        if b == b'\n' {
            cur_line += 1;
            line_start_in_file = idx + 1;
        }
    }

    if cur_line != line {
        return None;
    }

    let line_str = &file_src[line_start_in_file..];
    let mut utf16_count = 0;
    let mut byte_advance = 0;

    for ch in line_str.chars() {
        if ch == '\n' || ch == '\r' || utf16_count >= col as usize {
            break;
        }
        utf16_count += ch.len_utf16();
        byte_advance += ch.len_utf8();
    }

    Some((base + line_start_in_file + byte_advance) as u32)
}

pub fn position_for_offset(
    analysis: &AnalysisResult,
    offset: u32,
) -> Option<(String, u32, u32)> {
    let offset = offset as usize;
    if offset > analysis.combined_src.len() {
        return None;
    }

    let file = analysis.tokens.source_map.files.iter().find(|f| {
        offset >= f.base_offset as usize && offset <= f.end_offset as usize
    }).or_else(|| analysis.tokens.source_map.files.last())?;

    let base = file.base_offset as usize;
    let file_sub = &analysis.combined_src[base..offset.min(analysis.combined_src.len())];
    let line = file_sub.chars().filter(|&c| c == '\n').count() as u32;
    let last_nl = file_sub.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let line_slice = &file_sub[last_nl..];
    let col = line_slice.encode_utf16().count() as u32;

    let target_uri = if file.name.starts_with("file://") {
        file.name.clone()
    } else {
        path_to_uri(Path::new(&file.name))
    };

    Some((target_uri, line, col))
}

pub fn token_at_position<'a>(
    analysis: &'a AnalysisResult,
    uri: &str,
    line: u32,
    col: u32,
) -> Option<(usize, TokenKind, (u32, u32), &'a str)> {
    let offset = file_and_offset_for_position(analysis, uri, line, col)?;
    // First pass: strictly contains offset
    for (i, tok) in analysis.tokens.as_slice().iter().enumerate() {
        let start = tok.start();
        let end = start + tok.len();
        if offset >= start && offset < end {
            let kind = tok.kind();
            let span = (start, tok.len());
            let text = &analysis.combined_src[start as usize..end as usize];
            return Some((i, kind, span, text));
        }
    }
    // Second pass: cursor at exact end of token (e.g. right after last character)
    for (i, tok) in analysis.tokens.as_slice().iter().enumerate() {
        let start = tok.start();
        let end = start + tok.len();
        if offset == end {
            let kind = tok.kind();
            let span = (start, tok.len());
            let text = &analysis.combined_src[start as usize..end as usize];
            return Some((i, kind, span, text));
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_set_builder_debug() {
        let mut state = ServerState::new();
        let canon = std::fs::canonicalize("examples/ui_demo.neo").unwrap();
        let uri_str = crate::lsp::protocol::path_to_uri(&canon);
        let uri = &uri_str;
        let text = std::fs::read_to_string(&canon).unwrap();
        state.set_document(uri, text.clone());
        let analysis = state.analyze(uri).expect("analysis failed");

        let (line_idx, line_str) = text
            .lines()
            .enumerate()
            .find(|(_i, l)| l.contains(".panel().width(") && l.contains(".x("))
            .expect("must find line containing panel()...x(");
        let line = line_idx as u32;
        let x_col = line_str.find(".x(").unwrap() + 1;

        let tok_res = token_at_position(&analysis, uri, line, x_col as u32);
        if let Some((tok_idx, _kind, _span, _text)) = tok_res {
            let target = find_set_builder_target(&analysis, tok_idx).expect("must find set builder target");
            assert_eq!(target.fn_name, "panel");
            assert_eq!(target.param_name, "x");
            assert_eq!(target.ty_str, "f32");
            let (target_uri, _target_line, target_col) = position_for_offset(&analysis, target.span.0).expect("must find target position");
            let norm_target = target_uri.replace('\\', "/");
            assert!(norm_target.ends_with("examples/neoui.neo"));
            assert_eq!(target_col, 4);
        } else {
            panic!("token at position not found");
        }
    }
}
