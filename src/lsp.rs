//! Language Server Protocol (LSP) server for Neolang Core v1 (`neoc lsp`).
//!
//! Uses `jzon` for lightweight, zero-transitive-dependency JSON-RPC handling
//! over stdio (`Content-Length` framing).
//!
//! Capabilities:
//! - Live diagnostics (`textDocument/publishDiagnostics`) across Pass 1 + Pass 1.5
//!   including sibling package & `use`-imported declarations
//! - Rich typed hover (`textDocument/hover`)
//! - Single-file & cross-file go-to-definition (`textDocument/definition`)
//! - Context-aware completion (`textDocument/completion`: dot/member, type, and scope)
//! - Hierarchical document symbols (`textDocument/documentSymbol`)
//! - Semantic highlighting (`textDocument/semanticTokens/full`)

use crate::ast::*;
use crate::config::CompileProfile;
use crate::lexer::{TokKind, Tokens, lex_slice};
use crate::parser::{ParserScratch, parse_body_with_scratch, scan_top_level};
use crate::runtime::RuntimeFn;
use crate::sema::{
    BitOp, ChanOp, ConstVal, FnId, FnSig, GpuBufferOp, GpuPtrOp, GpuSliceOp, LocalInfo, MapOp, PolyMathOp,
    ProgramIndex, RegionOp, ResolvedCall, ResolvedField, SemaScratch, SliceOp, TableOp, TypeId,
    TypeKind, TypedBody, VecOp, check_body_with_scratch,
};
use crate::span::{DiagBag, FileId, Interner, LocalInterner, Severity, Span, SymId};
use jzon::{JsonValue, array, object};
use rustc_hash::{FxHashMap, FxHashSet};
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// LSP Protocol Constants & URI Helpers
// ---------------------------------------------------------------------------

pub mod completion_item_kind {
    pub const METHOD: u32 = 2;
    pub const FUNCTION: u32 = 3;
    pub const FIELD: u32 = 5;
    pub const VARIABLE: u32 = 6;
    pub const INTERFACE: u32 = 8;
    pub const MODULE: u32 = 9;
    pub const ENUM: u32 = 13;
    pub const KEYWORD: u32 = 14;
    pub const ENUM_MEMBER: u32 = 20;
    pub const CONSTANT: u32 = 21;
    pub const STRUCT: u32 = 22;
    pub const TYPE_PARAMETER: u32 = 25;
}

pub mod symbol_kind {
    pub const METHOD: u32 = 6;
    pub const FIELD: u32 = 8;
    pub const ENUM: u32 = 10;
    pub const INTERFACE: u32 = 11;
    pub const FUNCTION: u32 = 12;
    pub const CONSTANT: u32 = 14;
    pub const ENUM_MEMBER: u32 = 22;
    pub const STRUCT: u32 = 23;
}

pub mod diagnostic_severity {
    pub const ERROR: u32 = 1;
    pub const WARNING: u32 = 2;
}

/// Must match `editors/vscode/extension.js` `SemanticTokensLegend`.
pub const LEGEND_TYPES: &[&str] = &[
    "keyword",   // 0
    "type",      // 1
    "function",  // 2
    "struct",    // 3
    "parameter", // 4
    "variable",  // 5
    "property",  // 6
    "string",    // 7
    "number",    // 8
    "operator",  // 9
];

pub const LEGEND_MODIFIERS: &[&str] = &[
    "readonly", // bit 0 (1)
    "static",   // bit 1 (2)
];

const ST_KEYWORD: u32 = 0;
const ST_TYPE: u32 = 1;
const ST_FUNCTION: u32 = 2;
const ST_STRUCT: u32 = 3;
const ST_PARAMETER: u32 = 4;
const ST_VARIABLE: u32 = 5;
const ST_PROPERTY: u32 = 6;
const ST_STRING: u32 = 7;
const ST_NUMBER: u32 = 8;
const ST_OPERATOR: u32 = 9;

const MOD_READONLY: u32 = 1 << 0;
const MOD_STATIC: u32 = 1 << 1;

pub fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let stripped = uri.strip_prefix("file://").unwrap_or(uri);
    let mut decoded = String::with_capacity(stripped.len());
    let mut chars = stripped.chars();
    while let Some(c) = chars.next() {
        if c == '%' {
            let h1 = chars.next()?;
            let h2 = chars.next()?;
            let hex = [h1, h2].iter().collect::<String>();
            if let Ok(byte) = u8::from_str_radix(&hex, 16) {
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
        } else if let Some(s) = decoded.strip_prefix("/?/") {
            decoded = s.to_string();
        } else if let Some(s) = decoded.strip_prefix("?/") {
            decoded = s.to_string();
        }
    }

    Some(PathBuf::from(decoded))
}

pub fn path_to_uri(path: &Path) -> String {
    let s = path.to_string_lossy();
    let s = s.strip_prefix(r"\\?\").unwrap_or(&s);
    let p = s.replace('\\', "/");
    #[cfg(windows)]
    {
        format!("file:///{}", p.trim_start_matches('/'))
    }
    #[cfg(not(windows))]
    {
        format!("file://{p}")
    }
}

// ---------------------------------------------------------------------------
// Stdio JSON-RPC Content-Length Transport
// ---------------------------------------------------------------------------

pub struct Transport<R = io::BufReader<io::Stdin>, W = io::Stdout> {
    reader: R,
    writer: W,
}

impl Transport<io::BufReader<io::Stdin>, io::Stdout> {
    pub fn new() -> Self {
        Self {
            reader: io::BufReader::new(io::stdin()),
            writer: io::stdout(),
        }
    }
}

impl Default for Transport<io::BufReader<io::Stdin>, io::Stdout> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: BufRead, W: Write> Transport<R, W> {
    pub fn with_io(reader: R, writer: W) -> Self {
        Self { reader, writer }
    }

    pub fn read_message(&mut self) -> io::Result<Option<String>> {
        let mut content_length = None;
        let mut line = String::new();

        loop {
            line.clear();
            let bytes_read = self.reader.read_line(&mut line)?;
            if bytes_read == 0 {
                return Ok(None);
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some((name, val)) = trimmed.split_once(':') {
                if name.eq_ignore_ascii_case("Content-Length") {
                    content_length = val.trim().parse::<usize>().ok();
                }
            }
        }

        if let Some(len) = content_length {
            let mut body = vec![0u8; len];
            self.reader.read_exact(&mut body)?;
            let text = String::from_utf8(body)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            Ok(Some(text))
        } else {
            Ok(None)
        }
    }

    pub fn send(&mut self, value: &JsonValue) -> io::Result<()> {
        let payload = value.dump();
        write!(
            self.writer,
            "Content-Length: {}\r\n\r\n{}",
            payload.len(),
            payload
        )?;
        self.writer.flush()
    }
}

// ---------------------------------------------------------------------------
// Indexed File & UTF-16 LSP Position Math
// ---------------------------------------------------------------------------

struct IndexedFile {
    uri: String,
    base_offset: u32,
    end_offset: u32,
    line_starts: Vec<u32>,
}

impl IndexedFile {
    fn new(uri: String, base_offset: u32, text: &str) -> Self {
        let mut line_starts = Vec::with_capacity(text.len() / 32 + 1);
        line_starts.push(0);
        for (i, b) in text.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push((i + 1) as u32);
            }
        }
        Self {
            uri,
            base_offset,
            end_offset: base_offset + text.len() as u32,
            line_starts,
        }
    }

    /// Converts a byte offset relative to `combined_src` into 0-based LSP `(line, utf16_col)`.
    fn offset_to_lsp(&self, combined_src: &str, global_offset: u32) -> (u32, u32) {
        let local_len = self.end_offset - self.base_offset;
        let local = global_offset.saturating_sub(self.base_offset).min(local_len);
        let line_idx = match self.line_starts.binary_search(&local) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts[line_idx];
        let slice_start = (self.base_offset + line_start) as usize;
        let mut slice_end = (self.base_offset + local) as usize;
        while slice_end > slice_start && !combined_src.is_char_boundary(slice_end) {
            slice_end -= 1;
        }
        let col_utf16 = combined_src[slice_start..slice_end]
            .encode_utf16()
            .count() as u32;
        (line_idx as u32, col_utf16)
    }

    /// Converts 0-based LSP `(line, utf16_col)` into a byte offset inside `combined_src`.
    fn lsp_to_offset(&self, combined_src: &str, line: u32, character: u32) -> u32 {
        if self.line_starts.is_empty() {
            return self.base_offset;
        }
        let line_idx = (line as usize).min(self.line_starts.len() - 1);
        let line_start = self.line_starts[line_idx];
        let line_end = if line_idx + 1 < self.line_starts.len() {
            self.line_starts[line_idx + 1]
        } else {
            self.end_offset - self.base_offset
        };
        let g_start = (self.base_offset + line_start) as usize;
        let g_end = (self.base_offset + line_end) as usize;
        let line_text = &combined_src[g_start..g_end];
        let mut utf16 = 0u32;
        for (byte_i, ch) in line_text.char_indices() {
            if ch == '\n' || ch == '\r' || utf16 >= character {
                return (g_start + byte_i) as u32;
            }
            utf16 += ch.len_utf16() as u32;
        }
        // Clamp before trailing newline
        let trimmed = line_text.trim_end_matches(&['\r', '\n'][..]);
        (g_start + trimmed.len()) as u32
    }

    fn span_to_lsp_range(&self, combined_src: &str, span: Span) -> JsonValue {
        let (sl, sc) = self.offset_to_lsp(combined_src, span.start);
        let (el, ec) = self.offset_to_lsp(combined_src, span.end.max(span.start));
        object! {
            start: { line: sl, character: sc },
            end: { line: el, character: ec },
        }
    }
}

// ---------------------------------------------------------------------------
// Cached Document Analysis (Pass 1 + Pass 1.5)
// ---------------------------------------------------------------------------

struct FnAnalysis {
    fid: FnId,
    ast: AstArena,
    typed: TypedBody,
    /// Local-only `SymId`s (those `>= index.interner.len()`) captured from `LocalInterner`.
    local_syms: FxHashMap<SymId, String>,
}

impl FnAnalysis {
    fn resolve_sym<'a>(&'a self, index: &'a ProgramIndex, sym: SymId) -> &'a str {
        if (sym.0 as usize) < index.interner.len() {
            index.interner.resolve(sym)
        } else {
            self.local_syms.get(&sym).map(|s| s.as_str()).unwrap_or("")
        }
    }
}

struct DocAnalysis {
    combined_src: String,
    files: Vec<IndexedFile>,
    items: Vec<TopItem>,
    index: ProgramIndex,
    diags: DiagBag,
    /// Per-function body analyses for functions defined in `FileId(0)`.
    fn_analyses: Vec<FnAnalysis>,
    /// Declaration spans for go-to-definition across all loaded files.
    type_spans: FxHashMap<TypeId, Span>,
    struct_field_spans: FxHashMap<(TypeId, SymId), Span>,
    enum_variant_spans: FxHashMap<(TypeId, SymId), Span>,
    flag_variant_spans: FxHashMap<(TypeId, SymId), Span>,
    view_col_spans: FxHashMap<(TypeId, SymId), Span>,
    const_spans: FxHashMap<SymId, Span>,
    /// Maps `use ...` header spans in `FileId(0)` to resolved target file URIs.
    use_targets: Vec<(Span, String)>,
}

impl DocAnalysis {
    fn active_file(&self) -> &IndexedFile {
        &self.files[0]
    }

    fn active_src(&self) -> &str {
        &self.combined_src[0..self.files[0].end_offset as usize]
    }

    fn file_for(&self, id: FileId) -> Option<&IndexedFile> {
        self.files.get(id.0 as usize)
    }

    fn span_to_location(&self, span: Span) -> Option<JsonValue> {
        let f = self.file_for(span.file)?;
        Some(object! {
            uri: f.uri.as_str(),
            range: f.span_to_lsp_range(&self.combined_src, span),
        })
    }

    fn enclosing_fn(&self, offset: u32) -> Option<&FnAnalysis> {
        self.fn_analyses.iter().find(|fa| {
            let sig = &self.index.fns[fa.fid.0 as usize];
            let start = sig.header_span.start.min(sig.body_span.start);
            let end = sig.body_span.end.max(sig.header_span.end);
            offset >= start && offset <= end
        })
    }
}

fn collect_local_syms(
    ast: &AstArena,
    typed: &TypedBody,
    base_len: u32,
    local_interner: &LocalInterner<'_>,
) -> FxHashMap<SymId, String> {
    let mut map = FxHashMap::default();
    let mut record = |sym: SymId| {
        if sym != SymId::INVALID && sym.0 >= base_len {
            map.entry(sym)
                .or_insert_with(|| local_interner.resolve(sym).to_string());
        }
    };
    for l in &typed.locals {
        record(l.name);
    }
    for e in &ast.exprs {
        match &e.kind {
            ExprKind::Ident(s) | ExprKind::Field(_, s) => record(*s),
            _ => {}
        }
    }
    for s in &ast.stmts {
        match &s.kind {
            StmtKind::VarDecl { name, .. } => record(*name),
            StmtKind::LoopFor { var, .. } => record(*var),
            StmtKind::ParLoop { index_var, var, .. } => {
                if let Some(iv) = index_var {
                    record(*iv);
                }
                record(*var);
            }
            StmtKind::With { alias: Some(a), .. } => record(*a),
            _ => {}
        }
    }
    for p in &ast.pats {
        match &p.kind {
            PatKind::Ident(s) => record(*s),
            PatKind::Qualified(a, b) => {
                record(*a);
                record(*b);
            }
            PatKind::Call(a, b, _) => {
                record(*a);
                if let Some(b) = b {
                    record(*b);
                }
            }
            _ => {}
        }
    }
    for a in &ast.call_args {
        if let Some(n) = a.name {
            record(n);
        }
    }
    for mt in &ast.multi_targets {
        record(mt.name);
    }
    for r in &ast.reductions {
        record(r.var);
    }
    for sp in &ast.set_params {
        match sp {
            SetParam::Field { name, .. } => record(*name),
            SetParam::Spread {
                struct_name, alias, ..
            } => {
                record(*struct_name);
                if let Some(a) = alias {
                    record(*a);
                }
            }
        }
    }
    fn walk_tr(tr: &TypeRef, record: &mut impl FnMut(SymId)) {
        match &tr.kind {
            TypeRefKind::Named(s) => record(*s),
            TypeRefKind::Qualified(_, s) => record(*s),
            TypeRefKind::Generic(s, args) => {
                record(*s);
                for a in args {
                    walk_tr(a, record);
                }
            }
            TypeRefKind::Slice(i) | TypeRefKind::MutSlice(i) => walk_tr(i, record),
            TypeRefKind::Array(i, len) => {
                walk_tr(i, record);
                if let ArrayLen::Const(s) = len {
                    record(*s);
                }
            }
            TypeRefKind::Tuple(ts) => {
                for t in ts {
                    walk_tr(t, record);
                }
            }
        }
    }
    for tr in &ast.type_refs {
        walk_tr(tr, &mut record);
    }
    map
}

fn find_use_files(
    segs: &[String],
    doc_dir: Option<&Path>,
    workspace_root: Option<&Path>,
) -> Vec<PathBuf> {
    if segs.is_empty() {
        return Vec::new();
    }
    let mut bases: Vec<PathBuf> = Vec::new();
    if let Some(d) = doc_dir {
        bases.push(d.to_path_buf());
        let mut anc = Some(d);
        for _ in 0..4 {
            if let Some(a) = anc {
                bases.push(a.join("std"));
                if let Some(p) = a.parent() {
                    bases.push(p.to_path_buf());
                    anc = Some(p);
                } else {
                    break;
                }
            }
        }
    }
    if let Some(ws) = workspace_root {
        bases.push(ws.to_path_buf());
        bases.push(ws.join("std"));
    }

    for base in bases {
        let mut candidate = base;
        for s in segs {
            candidate.push(s);
        }
        // 1. Directory-as-package
        if candidate.is_dir() {
            if let Ok(entries) = std::fs::read_dir(&candidate) {
                let mut files: Vec<PathBuf> = entries
                    .filter_map(|e| e.ok().map(|e| e.path()))
                    .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("neo"))
                    .collect();
                files.sort();
                if !files.is_empty() {
                    return files;
                }
            }
        }
        // 2. Single `.neo` file (e.g. `std/math.neo`)
        let mut file_cand = candidate.clone();
        file_cand.set_extension("neo");
        if file_cand.is_file() {
            return vec![file_cand];
        }
    }
    Vec::new()
}

fn source_has_main(src: &str) -> bool {
    src.lines().any(|line| {
        let t = line.trim_start();
        t.starts_with("fn main(") || t.starts_with("fn main ")
    })
}

fn analyze_document(
    uri: &str,
    text: &str,
    open_docs: &FxHashMap<String, String>,
    workspace_root: Option<&Path>,
) -> DocAnalysis {
    let mut combined_src = String::with_capacity(text.len() + 256);
    combined_src.push_str(text);
    let mut files = vec![IndexedFile::new(uri.to_string(), 0, text)];

    let mut visited_paths: FxHashSet<PathBuf> = FxHashSet::default();
    let doc_path = uri_to_path(uri);
    let doc_dir = doc_path.as_deref().and_then(|p| p.parent());
    if let Some(ref p) = doc_path {
        let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
        visited_paths.insert(canon);
    }

    let read_path = |path: &Path| -> Option<(String, String)> {
        let file_uri = path_to_uri(path);
        if let Some(buf) = open_docs.get(&file_uri) {
            return Some((file_uri, buf.clone()));
        }
        std::fs::read_to_string(path).ok().map(|s| (file_uri, s))
    };

    // Only auto-include sibling `.neo` files when `doc_dir` looks like a single
    // multi-file package (at most one file defines `fn main`), rather than a folder
    // of standalone scripts/examples like `examples/`.
    let mut extra_paths: Vec<PathBuf> = Vec::new();
    if let Some(dir) = doc_dir {
        if let Ok(entries) = std::fs::read_dir(dir) {
            let mut siblings: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("neo"))
                .collect();
            siblings.sort();

            let mut main_count = usize::from(source_has_main(text));
            let mut candidate_siblings: Vec<PathBuf> = Vec::new();
            for p in siblings.into_iter().take(32) {
                let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
                if visited_paths.contains(&canon) {
                    continue;
                }
                if let Some((_, content)) = read_path(&p) {
                    if source_has_main(&content) {
                        main_count += 1;
                        if main_count > 1 {
                            break;
                        }
                    }
                    candidate_siblings.push(p);
                }
            }
            if main_count <= 1 {
                for p in candidate_siblings {
                    let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
                    if visited_paths.insert(canon) {
                        extra_paths.push(p);
                    }
                }
            }
        }
    }

    // Pass 1 scan of the active document first so we can discover `use` imports.
    let mut interner = Interner::new();
    let mut diags = DiagBag::new();
    let active_items = scan_top_level(
        &combined_src,
        0,
        text.len(),
        FileId(0),
        &mut interner,
        &mut diags,
    );

    // Resolve `use` directives from the active file.
    let mut use_targets: Vec<(Span, String)> = Vec::new();
    for item in &active_items {
        if let TopItem::Use(u) = item {
            let segs: Vec<String> = u
                .path
                .iter()
                .map(|&s| interner.resolve(s).to_string())
                .collect();
            let resolved = find_use_files(&segs, doc_dir, workspace_root);
            if let Some(first) = resolved.first() {
                use_targets.push((u.span, path_to_uri(first)));
            }
            for p in resolved {
                let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
                if visited_paths.insert(canon) {
                    extra_paths.push(p);
                }
            }
        }
    }

    // Append sibling & imported files to `combined_src` and scan their top-level items.
    // Place imported items BEFORE `active_items` when registering so declarations in
    // the active file (`FileId(0)`) always take precedence if names ever collide.
    let mut items: Vec<TopItem> = Vec::new();
    for path in extra_paths {
        let Some((file_uri, content)) = read_path(&path) else {
            continue;
        };
        if !combined_src.ends_with('\n') {
            combined_src.push('\n');
        }
        let base = combined_src.len() as u32;
        combined_src.push_str(&content);
        let fid = FileId(files.len() as u32);
        let end = combined_src.len() as u32;
        files.push(IndexedFile::new(file_uri, base, &content));
        let mut import_diags = DiagBag::new();
        let extra_items = scan_top_level(
            &combined_src,
            base as usize,
            end as usize,
            fid,
            &mut interner,
            &mut import_diags,
        );
        items.extend(extra_items);
    }
    items.extend(active_items);

    let profile = CompileProfile::default();

    let mut index = ProgramIndex::new(interner, profile);
    index.register_items(&combined_src, &items, &mut diags);

    // Record declaration spans for go-to-definition.
    let mut type_spans = FxHashMap::default();
    let mut struct_field_spans = FxHashMap::default();
    let mut enum_variant_spans = FxHashMap::default();
    let mut flag_variant_spans = FxHashMap::default();
    let mut view_col_spans = FxHashMap::default();
    let mut const_spans = FxHashMap::default();

    for item in &items {
        match item {
            TopItem::Struct(s) => {
                if let Some(&tid) = index.type_by_name.get(&s.name) {
                    type_spans.insert(tid, s.span);
                    for f in &s.fields {
                        struct_field_spans.insert((tid, f.name), f.span);
                    }
                }
            }
            TopItem::Enum(e) => {
                if let Some(&tid) = index.type_by_name.get(&e.name) {
                    type_spans.insert(tid, e.span);
                    for v in &e.variants {
                        enum_variant_spans.insert((tid, v.name), v.span);
                    }
                }
            }
            TopItem::Flags(f) => {
                if let Some(&tid) = index.type_by_name.get(&f.name) {
                    type_spans.insert(tid, f.span);
                    for v in &f.variants {
                        flag_variant_spans.insert((tid, v.name), v.span);
                    }
                }
            }
            TopItem::View(v) => {
                if let Some(&tid) = index.type_by_name.get(&v.name) {
                    type_spans.insert(tid, v.span);
                    for col in &v.fields {
                        if let Some(&last) = col.path.last() {
                            view_col_spans.insert((tid, last), col.span);
                        }
                    }
                }
            }
            TopItem::Const(c) => {
                const_spans.insert(c.name, c.span);
            }
            _ => {}
        }
    }

    // Pass 1.5: Parse & type-check every function defined in the active document (`FileId(0)`).
    let mut fn_analyses = Vec::new();
    let mut toks = Tokens::new();
    let mut p_scratch = ParserScratch::default();
    let mut s_scratch = SemaScratch::default();
    let base_len = index.interner.len() as u32;

    for (fi, sig) in index.fns.iter().enumerate() {
        if sig.is_extern || sig.header_span.file != FileId(0) {
            continue;
        }
        let fid = FnId(fi as u32);
        let mut ast = AstArena::new();
        let mut typed = TypedBody::new();
        let mut local_interner = LocalInterner::new(&index.interner);
        let mut fn_diags = DiagBag::new();

        let parsed = parse_body_with_scratch(
            &combined_src,
            sig.body_span,
            &mut toks,
            &mut ast,
            &mut p_scratch,
            &mut local_interner,
            &mut fn_diags,
        );
        // Always run sema even if parsing had errors so partial ASTs still provide
        // locals/types for hover, definition, and dot-completion!
        let mut sema_diags = DiagBag::new();
        check_body_with_scratch(
            &combined_src,
            &index,
            &local_interner,
            fid,
            &ast,
            parsed,
            &mut s_scratch,
            &mut typed,
            &mut sema_diags,
        );
        if fn_diags.has_errors() {
            diags.extend(fn_diags);
        } else {
            diags.extend(fn_diags);
            diags.extend(sema_diags);
        }

        let local_syms = collect_local_syms(&ast, &typed, base_len, &local_interner);
        fn_analyses.push(FnAnalysis {
            fid,
            ast,
            typed,
            local_syms,
        });
    }

    DocAnalysis {
        combined_src,
        files,
        items,
        index,
        diags,
        fn_analyses,
        type_spans,
        struct_field_spans,
        enum_variant_spans,
        flag_variant_spans,
        view_col_spans,
        const_spans,
        use_targets,
    }
}

// ---------------------------------------------------------------------------
// Type & Signature Formatting Helpers
// ---------------------------------------------------------------------------

fn format_type(index: &ProgramIndex, typed: Option<&TypedBody>, tid: TypeId) -> String {
    let meta = match typed {
        Some(tb) => tb.type_meta(index, tid),
        None => {
            if (tid.0 as usize) < index.types.len() {
                index.type_meta(tid)
            } else {
                return "<unknown>".to_string();
            }
        }
    };
    match &meta.kind {
        TypeKind::Primitive
        | TypeKind::Region
        | TypeKind::String
        | TypeKind::Struct(_)
        | TypeKind::Enum(_)
        | TypeKind::Flags(_)
        | TypeKind::Distinct { .. }
        | TypeKind::View(_) => index.interner.resolve(meta.name).to_string(),
        TypeKind::Array { elem, len } => {
            format!("[{}, {}]", format_type(index, typed, *elem), len)
        }
        TypeKind::Slice { elem, is_mut } => {
            if *is_mut {
                format!("mut [{}]", format_type(index, typed, *elem))
            } else {
                format!("[{}]", format_type(index, typed, *elem))
            }
        }
        TypeKind::Vec(e) => format!("Vec[{}]", format_type(index, typed, *e)),
        TypeKind::Table(tm) => format!("Table[{}]", format_type(index, typed, tm.row_ty)),
        TypeKind::Map(k, v) => format!(
            "Map[{}, {}]",
            format_type(index, typed, *k),
            format_type(index, typed, *v)
        ),
        TypeKind::Option(e) => format!("Option[{}]", format_type(index, typed, *e)),
        TypeKind::Result(ok, err) => format!(
            "Result[{}, {}]",
            format_type(index, typed, *ok),
            format_type(index, typed, *err)
        ),
        TypeKind::Handle(e) => format!("Handle[{}]", format_type(index, typed, *e)),
        TypeKind::Task(e) => format!("Task[{}]", format_type(index, typed, *e)),
        TypeKind::Channel(e) => format!("Channel[{}]", format_type(index, typed, *e)),
        TypeKind::Ptr(e) => format!("Ptr[{}]", format_type(index, typed, *e)),
        TypeKind::GpuPtr { elem, is_rw } => {
            if *is_rw {
                format!("GpuRw[{}]", format_type(index, typed, *elem))
            } else {
                format!("Gpu[{}]", format_type(index, typed, *elem))
            }
        }
        TypeKind::GpuSlice { elem, is_rw } => {
            if *is_rw {
                format!("GpuSliceRw[{}]", format_type(index, typed, *elem))
            } else {
                format!("GpuSlice[{}]", format_type(index, typed, *elem))
            }
        }
        TypeKind::GpuBuffer(e) => format!("GpuBuffer[{}]", format_type(index, typed, *e)),
        TypeKind::Tuple(elems) => {
            let parts: Vec<String> = elems
                .iter()
                .map(|&e| format_type(index, typed, e))
                .collect();
            format!("({})", parts.join(", "))
        }
        TypeKind::Error => "<error>".to_string(),
        TypeKind::Never => "!".to_string(),
    }
}

fn format_const_val(v: ConstVal) -> String {
    match v {
        ConstVal::Int(i) => i.to_string(),
        ConstVal::Float(f) => format!("{f}"),
        ConstVal::Bool(b) => b.to_string(),
        ConstVal::Str(_) => "\"...\"".to_string(),
        ConstVal::Aggregate(_) => "{...}".to_string(),
    }
}

fn format_param_mode(mode: ParamMode) -> &'static str {
    match mode {
        ParamMode::Borrow => "",
        ParamMode::Mut => "mut ",
        ParamMode::Own => "own ",
    }
}

fn format_fn_sig(index: &ProgramIndex, sig: &FnSig) -> String {
    let kw = if sig.is_extern {
        "extern fn"
    } else {
        match sig.kind {
            CallableKind::Fn => "fn",
            CallableKind::Pipeline => "pipeline",
        }
    };
    let name = if let Some(owner) = sig.owner_type {
        format!(
            "{}.{}",
            format_type(index, None, owner),
            index.interner.resolve(sig.name)
        )
    } else {
        index.interner.resolve(sig.name).to_string()
    };
    let params: Vec<String> = sig
        .params
        .iter()
        .map(|p| {
            format!(
                "{}{}: {}",
                format_param_mode(p.mode),
                index.interner.resolve(p.name),
                format_type(index, None, p.ty)
            )
        })
        .collect();
    let mut out = format!("{kw} {name}({})", params.join(", "));
    if sig.ret_ty != TypeId::VOID {
        out.push_str(&format!(" -> {}", format_type(index, None, sig.ret_ty)));
    }
    if !sig.origin_params.is_empty() {
        let names: Vec<&str> = sig
            .origin_params
            .iter()
            .filter_map(|&orig| sig.params.get(orig as usize))
            .map(|p| index.interner.resolve(p.name))
            .collect();
        if names.len() == 1 {
            out.push_str(&format!(" from {}", names[0]));
        } else if names.len() > 1 {
            out.push_str(&format!(" from ({})", names.join(", ")));
        }
    }
    out
}

fn format_fn_hover(index: &ProgramIndex, sig: &FnSig) -> String {
    let mut code = format_fn_sig(index, sig);
    if !sig.set_fields.is_empty() {
        code.push_str("\n    # set parameters:");
        for sf in &sig.set_fields {
            code.push_str(&format!(
                "\n    set {}: {} = {}",
                index.interner.resolve(sf.name),
                format_type(index, None, sf.ty),
                format_const_val(sf.default_val)
            ));
        }
    }
    format!("```neolang\n{code}\n```")
}

fn format_type_hover(index: &ProgramIndex, tid: TypeId) -> String {
    let meta = index.type_meta(tid);
    let name = index.interner.resolve(meta.name);
    match &meta.kind {
        TypeKind::Struct(sm) => {
            let mut attrs = String::new();
            if sm.repr_c {
                attrs.push_str("@repr(c)\n");
            }
            if sm.is_simd {
                attrs.push_str("@simd\n");
            }
            let mut lines = vec![format!("{attrs}struct {name}:")];
            for f in &sm.fields {
                let mut line = format!(
                    "    {}: {}",
                    index.interner.resolve(f.name),
                    format_type(index, None, f.ty)
                );
                if let Some(dv) = f.default_val {
                    line.push_str(&format!(" = {}", format_const_val(dv)));
                }
                line.push_str(&format!("  # offset {}", f.offset));
                lines.push(line);
            }
            let copy_tag = if meta.is_copy { "Copy" } else { "Affine (non-Copy)" };
            format!(
                "```neolang\n{}\n```\n*Size: {} bytes, Align: {} bytes ({})*",
                lines.join("\n"),
                meta.size,
                meta.align,
                copy_tag
            )
        }
        TypeKind::Enum(em) => {
            let repr = format_type(index, None, em.repr_ty);
            let mut lines = vec![format!("enum {name}: {repr}:")];
            for v in &em.variants {
                let vname = index.interner.resolve(v.name);
                if v.payload.is_empty() {
                    lines.push(format!("    {vname} = {}", v.tag));
                } else {
                    let ps: Vec<String> = v
                        .payload
                        .iter()
                        .map(|&t| format_type(index, None, t))
                        .collect();
                    lines.push(format!("    {vname}({})", ps.join(", ")));
                }
            }
            format!(
                "```neolang\n{}\n```\n*Size: {} bytes, Align: {} bytes*",
                lines.join("\n"),
                meta.size,
                meta.align
            )
        }
        TypeKind::Flags(fm) => {
            let repr = format_type(index, None, fm.repr_ty);
            let mut lines = vec![format!("flags {name}: {repr}:")];
            for (vname, val) in &fm.variants {
                lines.push(format!("    {} = 0x{:X}", index.interner.resolve(*vname), val));
            }
            format!(
                "```neolang\n{}\n```\n*Size: {} bytes, Align: {} bytes*",
                lines.join("\n"),
                meta.size,
                meta.align
            )
        }
        TypeKind::View(vm) => {
            let mut lines = vec![format!("view {name}:")];
            for c in &vm.columns {
                let m = if c.is_mut { "mut " } else { "" };
                let path: Vec<&str> = c
                    .path
                    .iter()
                    .map(|&s| index.interner.resolve(s))
                    .collect();
                lines.push(format!(
                    "    {m}{}: {}",
                    path.join("."),
                    format_type(index, None, c.ty)
                ));
            }
            format!("```neolang\n{}\n```", lines.join("\n"))
        }
        _ => format!(
            "```neolang\n{}\n```\n*Size: {} bytes, Align: {} bytes*",
            format_type(index, None, tid),
            meta.size,
            meta.align
        ),
    }
}

fn builtin_hover(name: &str) -> Option<&'static str> {
    let doc = match name {
        "print" => "```neolang\nfn print(args...)\n```\nFormats and prints arguments to stdout followed by a newline.",
        "write" => "```neolang\nfn write(args...)\n```\nFormats and writes arguments to stdout without a trailing newline.",
        "debug" => "```neolang\nfn debug(val)\n```\nPrints debug representation of a value (also available via UFCS `x.debug()`).",
        "Vec" => "```neolang\nVec[T]\n```\nOwned, dynamically resizable contiguous array (`push`, `pop`, `len`, `clear`, `reserve`, `as_slice`).",
        "Map" => "```neolang\nMap[K, V]\n```\nOwned hash map (`insert`, `get`, `contains`, `remove`, `len`).",
        "Table" => "```neolang\nTable[T]\n```\nOwned 64B-aligned SIMD-padded SoA table (`push`, `spawn`, `destroy`, `get`, `set`, `clear`, `reserve`, `append`, `count`, `rows`).",
        "Region" => "```neolang\nRegion(cap_bytes: i64)\n```\nLinear bump allocator arena with `checkpoint()` and `with` scope rollback.",
        "Option" => "```neolang\nOption[T]\n```\nOptional value: `Option.Some(val)` or `Option.None`.",
        "Result" => "```neolang\nResult[T, E]\n```\nFallible result: `Result.Ok(val)` or `Result.Err(err)`. Supports `?`, `or_return`, and `or_else`.",
        "Handle" => "```neolang\nHandle[T]\n```\nGenerational slot-map handle referencing a row inside a `Table[T]`.",
        "Task" => "```neolang\nTask[T]\n```\nAsynchronous task returned by `spawn`; await result with `.join()` or `.await()`.",
        "Channel" => "```neolang\nChannel[T]\n```\nThread-safe FIFO channel (`send`, `recv`, `try_recv`).",
        "Ptr" => "```neolang\nPtr[T]\n```\nRaw pointer type for C-ABI FFI (`--profile=native` + `unsafe:` blocks).",
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "sqrt" | "floor" | "ceil" | "round"
        | "exp" | "ln" | "log2" | "log10" | "abs" => {
            return Some("```neolang\nfn math_intrinsic(x: f64) -> f64\n```\nBuilt-in scalar math intrinsic.");
        }
        "atan2" | "pow" | "min" | "max" => {
            return Some("```neolang\nfn math_intrinsic(a: f64, b: f64) -> f64\n```\nBuilt-in binary math intrinsic.");
        }
        "clamp" => "```neolang\nfn clamp(x, lo, hi)\n```\nClamps `x` to the inclusive range `[lo, hi]`.",
        "fma" => "```neolang\nfn fma(a, b, c)\n```\nFused multiply-add `a * b + c`.",
        "sincos" => "```neolang\nfn sincos(x: f64) -> (f64, f64)\n```\nComputes `(sin(x), cos(x))` simultaneously.",
        "size_of" => "```neolang\ncomptime fn size_of(T) -> i64\n```\nCompile-time size of type `T` in bytes.",
        "align_of" => "```neolang\ncomptime fn align_of(T) -> i64\n```\nCompile-time alignment of type `T` in bytes.",
        "field_count" => "```neolang\ncomptime fn field_count(T) -> i64\n```\nCompile-time number of fields in struct `T`.",
        "variant_count" => "```neolang\ncomptime fn variant_count(T) -> i64\n```\nCompile-time number of variants in enum/flags `T`.",
        "type_name" => "```neolang\ncomptime fn type_name(T) -> str\n```\nCompile-time name of type `T`.",
        _ => return None,
    };
    Some(doc)
}

fn format_runtime_fn(rf: RuntimeFn) -> String {
    format!("```neolang\n(intrinsic) {:?}\n```", rf)
}

// ---------------------------------------------------------------------------
// Identifier Extraction Helpers
// ---------------------------------------------------------------------------

fn is_ident_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_'
}

/// Returns `(word, start_offset, end_offset)` around byte `offset` in `src`.
fn word_at_offset(src: &str, offset: u32) -> Option<(&str, u32, u32)> {
    let bytes = src.as_bytes();
    if bytes.is_empty() {
        return None;
    }
    let mut idx = (offset as usize).min(bytes.len());
    if idx == bytes.len() || !is_ident_byte(bytes[idx]) {
        if idx > 0 && is_ident_byte(bytes[idx - 1]) {
            idx -= 1;
        } else {
            return None;
        }
    }
    let mut start = idx;
    while start > 0 && is_ident_byte(bytes[start - 1]) {
        start -= 1;
    }
    let mut end = idx + 1;
    while end < bytes.len() && is_ident_byte(bytes[end]) {
        end += 1;
    }
    Some((&src[start..end], start as u32, end as u32))
}

fn span_contains(span: Span, offset: u32) -> bool {
    offset >= span.start && offset <= span.end
}

fn find_innermost_expr(ast: &AstArena, offset: u32) -> Option<ExprId> {
    let mut best: Option<(ExprId, u32)> = None;
    for (i, expr) in ast.exprs.iter().enumerate() {
        if span_contains(expr.span, offset) {
            let len = expr.span.end.saturating_sub(expr.span.start);
            if best.is_none_or(|(_, blen)| len <= blen) {
                best = Some((ExprId(i as u32), len));
            }
        }
    }
    best.map(|(id, _)| id)
}

fn find_enclosing_call(ast: &AstArena, offset: u32) -> Option<ExprId> {
    let mut best: Option<(ExprId, u32)> = None;
    for (i, expr) in ast.exprs.iter().enumerate() {
        if let ExprKind::Call { callee, .. } = expr.kind {
            if span_contains(ast.exprs[callee.0 as usize].span, offset) {
                let len = expr.span.end.saturating_sub(expr.span.start);
                if best.is_none_or(|(_, blen)| len < blen) {
                    best = Some((ExprId(i as u32), len));
                }
            }
        }
    }
    best.map(|(id, _)| id)
}

fn find_type_ref_at(tr: &TypeRef, offset: u32) -> Option<&TypeRef> {
    if !span_contains(tr.span, offset) {
        return None;
    }
    match &tr.kind {
        TypeRefKind::Generic(_, args) => {
            for a in args {
                if let Some(found) = find_type_ref_at(a, offset) {
                    return Some(found);
                }
            }
            Some(tr)
        }
        TypeRefKind::Slice(inner) | TypeRefKind::MutSlice(inner) | TypeRefKind::Array(inner, _) => {
            find_type_ref_at(inner, offset).or(Some(tr))
        }
        TypeRefKind::Tuple(elems) => {
            for e in elems {
                if let Some(found) = find_type_ref_at(e, offset) {
                    return Some(found);
                }
            }
            Some(tr)
        }
        TypeRefKind::Named(_) | TypeRefKind::Qualified(_, _) => Some(tr),
    }
}

// ---------------------------------------------------------------------------
// Hover
// ---------------------------------------------------------------------------

fn hover_from_resolved_call(
    doc: &DocAnalysis,
    fa: &FnAnalysis,
    call: ResolvedCall,
) -> Option<String> {
    let index = &doc.index;
    let typed = &fa.typed;
    match call {
        ResolvedCall::None => None,
        ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. } => {
            Some(format_fn_hover(index, &index.fns[fid.0 as usize]))
        }
        ResolvedCall::SetOverride {
            root_fn, field_idx, ..
        } => {
            let sig = &index.fns[root_fn.0 as usize];
            let sf = sig.set_fields.get(field_idx as usize)?;
            Some(format!(
                "```neolang\n(set param) {}: {} = {}\n```\nBuilder parameter on `{}`",
                index.interner.resolve(sf.name),
                format_type(index, Some(typed), sf.ty),
                format_const_val(sf.default_val),
                index.interner.resolve(sig.name)
            ))
        }
        ResolvedCall::StructInit(tid) | ResolvedCall::DistinctInit(tid) => {
            Some(format_type_hover(index, tid))
        }
        ResolvedCall::ArrayAsSlice { elem_ty, is_mut, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            let st = if is_mut {
                format!("mut [{et}]")
            } else {
                format!("[{et}]")
            };
            Some(format!("```neolang\nfn as_slice() -> {st}\n```"))
        }
        ResolvedCall::ArrayLen(n) => {
            Some(format!("```neolang\nfn len() -> u64  // = {n}\n```"))
        }
        ResolvedCall::ArraySplat(arr_ty) => Some(format!(
            "```neolang\nfn splat(val) -> {}\n```",
            format_type(index, Some(typed), arr_ty)
        )),
        ResolvedCall::SimdMoveMask(vty) => Some(format!(
            "```neolang\nfn simd_movemask(v: {}) -> u32\n```\nExtracts the sign bit (MSB) of each lane of a `@simd` struct into a `u32` bitmask.",
            format_type(index, Some(typed), vty)
        )),
        ResolvedCall::SimdStreamFence => Some(
            "```neolang\nfn simd_stream_fence()\n```\nEmits a store fence for prior `@stream(unfenced)` non-temporal streaming stores (`sfence` on x86-64, no-op on AArch64)."
                .into(),
        ),
        ResolvedCall::BitIntrinsic { op, arg_ty } => {
            let (name, desc) = match op {
                BitOp::Ctz => ("ctz", "Counts trailing zero bits (returns bit-width for `0`)."),
                BitOp::Clz => ("clz", "Counts leading zero bits (returns bit-width for `0`)."),
                BitOp::Popcnt => ("popcnt", "Counts the number of set (`1`) bits."),
            };
            Some(format!(
                "```neolang\nfn {name}(x: {}) -> u32\n```\n{desc}",
                format_type(index, Some(typed), arg_ty)
            ))
        }
        ResolvedCall::SliceFromRawParts { is_mut } => Some(if is_mut {
            "```neolang\nunsafe fn slice_from_raw_parts_mut(ptr: Ptr[T], len: u64) -> mut [T]\n```".into()
        } else {
            "```neolang\nunsafe fn slice_from_raw_parts(ptr: Ptr[T], len: u64) -> [T]\n```".into()
        }),
        ResolvedCall::EnumInit {
            enum_ty,
            variant_idx,
        } => {
            let meta = index.type_meta(enum_ty);
            if let TypeKind::Enum(em) = &meta.kind {
                let v = em.variants.get(variant_idx as usize)?;
                let ps: Vec<String> = v
                    .payload
                    .iter()
                    .map(|&t| format_type(index, Some(typed), t))
                    .collect();
                Some(format!(
                    "```neolang\n{}.{}({})\n```\nEnum variant (tag = {})",
                    index.interner.resolve(meta.name),
                    index.interner.resolve(v.name),
                    ps.join(", "),
                    v.tag
                ))
            } else {
                None
            }
        }
        ResolvedCall::EnumFromInt(tid) => {
            let ename = format_type(index, Some(typed), tid);
            Some(format!(
                "```neolang\nfn {ename}.from_int(val: i64) -> Option[{ename}]\n```"
            ))
        }
        ResolvedCall::ContainerInit(tid) => Some(format!(
            "```neolang\n{}\n```",
            format_type(index, Some(typed), tid)
        )),
        ResolvedCall::VecMethod { elem_ty, op, .. } => {
            let t = format_type(index, Some(typed), elem_ty);
            let sig = match op {
                VecOp::Push => format!("fn Vec[{t}].push(mut self, val: {t})"),
                VecOp::Pop => format!("fn Vec[{t}].pop(mut self) -> Option[{t}]"),
                VecOp::Len => format!("fn Vec[{t}].len(self) -> i64"),
                VecOp::Clear => format!("fn Vec[{t}].clear(mut self)"),
                VecOp::Reserve => format!("fn Vec[{t}].reserve(mut self, cap: i64)"),
                VecOp::AsSlice => format!("fn Vec[{t}].as_slice(self) -> [{t}]"),
            };
            Some(format!("```neolang\n{sig}\n```"))
        }
        ResolvedCall::MapMethod {
            key_ty, val_ty, op, ..
        } => {
            let k = format_type(index, Some(typed), key_ty);
            let v = format_type(index, Some(typed), val_ty);
            let sig = match op {
                MapOp::Insert => format!("fn Map[{k}, {v}].insert(mut self, key: {k}, val: {v})"),
                MapOp::Get => format!("fn Map[{k}, {v}].get(self, key: {k}) -> Option[{v}]"),
                MapOp::Contains => format!("fn Map[{k}, {v}].contains(self, key: {k}) -> bool"),
                MapOp::Remove => format!("fn Map[{k}, {v}].remove(mut self, key: {k}) -> bool"),
                MapOp::Len => format!("fn Map[{k}, {v}].len(self) -> i64"),
            };
            Some(format!("```neolang\n{sig}\n```"))
        }
        ResolvedCall::SliceMethod { elem_ty, op, .. } => {
            let t = format_type(index, Some(typed), elem_ty);
            let sig = match op {
                SliceOp::Len => format!("fn [{t}].len(self) -> i64"),
                SliceOp::AsPtr => format!("fn [{t}].as_ptr(self) -> Ptr[{t}]"),
                SliceOp::SplitAt => format!("fn [{t}].split_at(self, mid: i64) -> ([{t}], [{t}])"),
                SliceOp::Fill => format!("fn mut [{t}].fill(mut self, val: {t})"),
                SliceOp::CopyFrom => format!("fn mut [{t}].copy_from(mut self, src: [{t}])"),
                SliceOp::AsBytes => format!("fn [{t}].as_bytes(self) -> [u8]"),
            };
            Some(format!("```neolang\n{sig}\n```"))
        }
        ResolvedCall::TableMethod { tbl_ty, op, .. } => {
            let row = match &typed.type_meta(index, tbl_ty).kind {
                TypeKind::Table(tm) => format_type(index, Some(typed), tm.row_ty),
                _ => "T".to_string(),
            };
            let sig = match op {
                TableOp::Push => format!("fn Table[{row}].push(mut self, row: {row})"),
                TableOp::Spawn => {
                    format!("fn Table[{row}].spawn(mut self, row: {row}) -> Handle[{row}]")
                }
                TableOp::Destroy => {
                    format!("fn Table[{row}].destroy(mut self, handle: Handle[{row}])")
                }
                TableOp::Clear => format!("fn Table[{row}].clear(mut self)"),
                TableOp::Reserve => format!("fn Table[{row}].reserve(mut self, cap: i64)"),
                TableOp::Append => format!("fn Table[{row}].append(mut self, other: Table[{row}])"),
                TableOp::Get => {
                    format!("fn Table[{row}].get(self, handle: Handle[{row}]) -> Option[{row}]")
                }
                TableOp::Set => {
                    format!("fn Table[{row}].set(mut self, handle: Handle[{row}], row: {row})")
                }
                TableOp::Count => format!("fn Table[{row}].count(self) -> i64"),
            };
            Some(format!("```neolang\n{sig}\n```"))
        }
        ResolvedCall::ChannelMethod { elem_ty, op, .. } => {
            let t = format_type(index, Some(typed), elem_ty);
            let sig = match op {
                ChanOp::Send => format!("fn Channel[{t}].send(self, val: {t})"),
                ChanOp::Recv => format!("fn Channel[{t}].recv(self) -> {t}"),
                ChanOp::TryRecv => format!("fn Channel[{t}].try_recv(self) -> Option[{t}]"),
            };
            Some(format!("```neolang\n{sig}\n```"))
        }
        ResolvedCall::RegionMethod { op, .. } => {
            let sig = match op {
                RegionOp::Checkpoint => "fn Region.checkpoint(self) -> i64",
                RegionOp::Format => "fn Region.format(self, template: str, args...) -> str",
            };
            Some(format!("```neolang\n{sig}\n```"))
        }
        ResolvedCall::OptionSome(ty) => Some(format!(
            "```neolang\nOption.Some(val) -> {}\n```",
            format_type(index, Some(typed), ty)
        )),
        ResolvedCall::ResultOk(ty) => Some(format!(
            "```neolang\nResult.Ok(val) -> {}\n```",
            format_type(index, Some(typed), ty)
        )),
        ResolvedCall::ResultErr(ty) => Some(format!(
            "```neolang\nResult.Err(err) -> {}\n```",
            format_type(index, Some(typed), ty)
        )),
        ResolvedCall::FlagsBits(_) => Some("```neolang\nfn flags.bits(self) -> u64\n```".into()),
        ResolvedCall::FlagsHas(_) => {
            Some("```neolang\nfn flags.has(self, mask) -> bool\n```".into())
        }
        ResolvedCall::TaskJoin(_) => Some("```neolang\nfn Task[T].join(own self) -> T\n```".into()),
        ResolvedCall::Runtime(rf) | ResolvedCall::UfcsRuntime { func: rf, .. } => {
            Some(format_runtime_fn(rf))
        }
        ResolvedCall::MathSinCos | ResolvedCall::UfcsMathSinCos(_) => {
            builtin_hover("sincos").map(String::from)
        }
        ResolvedCall::PolyMath { op, ty, .. } => {
            let t = format_type(index, Some(typed), ty);
            let sig = match op {
                PolyMathOp::Min => format!("fn min(a: {t}, b: {t}) -> {t}"),
                PolyMathOp::Max => format!("fn max(a: {t}, b: {t}) -> {t}"),
                PolyMathOp::Abs => format!("fn abs(x: {t}) -> {t}"),
                PolyMathOp::Clamp => format!("fn clamp(x: {t}, lo: {t}, hi: {t}) -> {t}"),
                PolyMathOp::Fma => format!("fn fma(a: {t}, b: {t}, c: {t}) -> {t}"),
            };
            Some(format!(
                "```neolang\n{sig}\n```\nBuilt-in polymorphic math intrinsic (callable free or via UFCS)."
            ))
        }
        ResolvedCall::BuiltinPrint { newline } => {
            builtin_hover(if newline { "print" } else { "write" }).map(String::from)
        }
        ResolvedCall::BuiltinDebug | ResolvedCall::UfcsDebug(_) => {
            builtin_hover("debug").map(String::from)
        }
        ResolvedCall::ComptimeInt(v) => Some(format!("```neolang\ncomptime -> {v}\n```")),
        ResolvedCall::TaskTryTake(_) => Some(
            "```neolang\nfn Task.try_take(mut self) -> Option[T]\n```\nNon-blocking poll of a background `Task[T]` (`conc.task.ops`)."
                .to_string(),
        ),
        ResolvedCall::TaskCancel(_) => Some(
            "```neolang\nfn Task.cancel(mut self)\n```\nRequests cancellation of an in-flight background `Task[T]` (`conc.task.ops`)."
                .to_string(),
        ),
        ResolvedCall::TaskJoinAll { .. } => Some(
            "```neolang\nfn Task.join_all(own tasks: Vec[Task[T]]) -> Vec[T]\n```\nBlocks until every task completes and returns their results in original order (`conc.task.ops`)."
                .to_string(),
        ),
        ResolvedCall::BuiltinAssert => Some(
            "```neolang\nfn assert(expr: bool, msg...)\n```\nBuilt-in smart assertion with comparison diffing (`test.assert`)."
                .to_string(),
        ),
        ResolvedCall::Noop => Some(
            "```neolang\ncomptime fn static_assert(cond: bool, msg?)\n```\nCompile-time assertion (`test.assert`)."
                .to_string(),
        ),
        ResolvedCall::AsBytes { .. } => Some(
            "```neolang\nfn as_bytes(val: T) -> [u8]\n```\nZero-copy read-only byte view of a POD value (`builtins.as_bytes`)."
                .to_string(),
        ),
        ResolvedCall::GpuPtrMethod { elem_ty, op, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            let sig = match op {
                GpuPtrOp::Addr => "fn addr(self) -> u64".to_string(),
                GpuPtrOp::Add => format!("fn add(self, count: u64) -> Gpu[{et}]"),
                GpuPtrOp::AsRw => format!("fn as_rw(self) -> GpuRw[{et}]"),
                GpuPtrOp::AsRo => format!("fn as_ro(self) -> Gpu[{et}]"),
            };
            Some(format!("```neolang\n{sig}\n```\nGPU 64-bit device pointer operation (`gpu.types.ptrs`)."))
        }
        ResolvedCall::GpuSliceMethod { elem_ty, op, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            let sig = match op {
                GpuSliceOp::AsRo => format!("fn as_ro(self) -> GpuSlice[{et}]"),
            };
            Some(format!("```neolang\n{sig}\n```\nGPU device slice operation (`gpu.types.ptrs`)."))
        }
        ResolvedCall::GpuBufferMethod { elem_ty, op, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            let sig = match op {
                GpuBufferOp::Ptr => format!("fn ptr(self) -> Gpu[{et}]"),
                GpuBufferOp::PtrRw => format!("fn ptr_rw(self) -> GpuRw[{et}]"),
                GpuBufferOp::Slice => format!("fn slice(self) -> GpuSlice[{et}]"),
                GpuBufferOp::SliceRw => format!("fn slice_rw(self) -> GpuSliceRw[{et}]"),
                GpuBufferOp::Write => format!("fn write(self, offset: u64, data: [{et}])"),
                GpuBufferOp::Read => format!("fn read(self) -> Vec[{et}]"),
                GpuBufferOp::Free => "fn free(self, gpu: Gpu)".to_string(),
            };
            Some(format!("```neolang\n{sig}\n```\nPersistent GPU buffer operation (`gpu.types.ptrs`)."))
        }
        ResolvedCall::GpuIntrinsic(op) => Some(format!(
            "```neolang\ngpu.{op:?}()\n```\nBuilt-in GPU shader intrinsic (`gpu.intrinsics`)."
        )),
        ResolvedCall::GpuTexMethod { op, .. } => Some(format!(
            "```neolang\nTex2d.{op:?}(...)\n```\nBindless GPU texture operation (`gpu.intrinsics`)."
        )),
        ResolvedCall::GpuShaderCompile { fn_id, .. } => {
            let name = index.interner.resolve(index.fns[fn_id.0 as usize].name);
            Some(format!(
                "```neolang\nfn shader(gpu: Gpu, entry: {name}) -> GpuShader\n```\nLoads the compiler-generated MSL shader for `@gpu` entry point `{name}` (`gpu.compile.direct`)."
            ))
        }
        ResolvedCall::BuiltinFormat => Some(
            "```neolang\nfn format(template: str, args...) -> String\n```\nFormats into a newly allocated owned `String` (`builtins.io`).".to_string(),
        ),
        ResolvedCall::StringStatic(op) => Some(format!(
            "```neolang\nString.{op:?}(...)\n```\nBuilt-in owned UTF-8 `String` constructor (`types.string`)."
        )),
        ResolvedCall::StringMethod { op, .. } => Some(format!(
            "```neolang\nString.{op:?}(...)\n```\nBuilt-in owned UTF-8 `String` method (`types.string`)."
        )),
        ResolvedCall::ComptimeStr(idx) => {
            let s = typed
                .comptime_strs
                .get(idx as usize)
                .map(|s| s.as_str())
                .unwrap_or("");
            Some(format!(
                "```neolang\n\"{s}\": str\n```\nCompile-time reflection string constant (`refl.comptime`)."
            ))
        }
        ResolvedCall::TableColAsSlice { col_ty, .. } => {
            let ct = format_type(index, Some(typed), col_ty);
            Some(format!(
                "```neolang\nfn as_slice(col) -> [{ct}]\n```\nBorrows a single `Table`/`view` column as a contiguous slice (`data.table.borrowing`)."
            ))
        }
        ResolvedCall::ColReduce { col_ty, op, .. } => {
            let ct = format_type(index, Some(typed), col_ty);
            let mname = match op {
                crate::sema::ColReduceOp::Sum => "sum",
                crate::sema::ColReduceOp::Min => "min",
                crate::sema::ColReduceOp::Max => "max",
                crate::sema::ColReduceOp::Any => "any",
                crate::sema::ColReduceOp::All => "all",
            };
            Some(format!(
                "```neolang\nfn {mname}(col) -> {ct}\n```\nDeterministic column reduction (`data.simd-loop.reductions`)."
            ))
        }
    }
}

fn hover_from_resolved_field(
    doc: &DocAnalysis,
    fa: &FnAnalysis,
    field_name: &str,
    rf: ResolvedField,
) -> Option<String> {
    let index = &doc.index;
    let typed = &fa.typed;
    match rf {
        ResolvedField::None => None,
        ResolvedField::GpuSlicePtr => Some("```neolang\n(property) ptr: Gpu[T]\n```".into()),
        ResolvedField::GpuBufferBlock => Some("```neolang\n(property) block: u32\n```".into()),
        ResolvedField::StructField { offset, field_ty } => Some(format!(
            "```neolang\n(field) {field_name}: {}\n```\n*Offset: {offset} bytes*",
            format_type(index, Some(typed), field_ty)
        )),
        ResolvedField::Swizzle { struct_ty, .. } => Some(format!(
            "```neolang\n(swizzle) .{field_name}: {}\n```",
            format_type(index, Some(typed), struct_ty)
        )),
        ResolvedField::EnumUnitVariant { enum_ty, tag } => Some(format!(
            "```neolang\n{}.{field_name} = {tag}\n```",
            format_type(index, Some(typed), enum_ty)
        )),
        ResolvedField::FlagVariant { flag_ty, value } => Some(format!(
            "```neolang\n{}.{field_name} = 0x{value:X}\n```",
            format_type(index, Some(typed), flag_ty)
        )),
        ResolvedField::OptionNone(ty) => Some(format!(
            "```neolang\nOption.None: {}\n```",
            format_type(index, Some(typed), ty)
        )),
        ResolvedField::SliceLen => Some("```neolang\n(property) len: u64\n```".into()),
        ResolvedField::ArrayLen(n) => Some(format!("```neolang\n(property) len: u64  // = {n}\n```")),
        ResolvedField::TableCount => Some("```neolang\n(property) count: i64\n```".into()),
        ResolvedField::TableRows | ResolvedField::TableRowSlice | ResolvedField::ZipIter => {
            Some("```neolang\n(property) rows: Range[i64]\n```".into())
        }
        ResolvedField::TableCol { col_ty, col_idx, .. } => Some(format!(
            "```neolang\n(table column #{col_idx}) {field_name}: [{}]\n```",
            format_type(index, Some(typed), col_ty)
        )),
        ResolvedField::TableColGroup {
            struct_ty,
            col_start,
            col_count,
            ..
        } => Some(format!(
            "```neolang\n(table column group #{col_start}..{}) {field_name}: [{}]\n```",
            col_start + col_count,
            format_type(index, Some(typed), struct_ty)
        )),
        ResolvedField::ViewCol {
            col_ty, is_mut, ..
        } => {
            let m = if is_mut { "mut " } else { "" };
            Some(format!(
                "```neolang\n(view column) {m}{field_name}: [{}]\n```",
                format_type(index, Some(typed), col_ty)
            ))
        }
        ResolvedField::FieldsOfLoop(_) => {
            Some("```neolang\ncomptime fields_of(...) // static field unrolling\n```".into())
        }
        ResolvedField::FieldsOfName(idx) => {
            let s = typed.comptime_strs.get(idx as usize).map(|s| s.as_str()).unwrap_or("");
            Some(format!("```neolang\n(field metadata) name: str  // = \"{s}\"\n```"))
        }
        ResolvedField::FieldsOfOffset(off) => {
            Some(format!("```neolang\n(field metadata) offset: u64  // = {off}\n```"))
        }
        ResolvedField::FieldsOfValue { field_ty, .. } => Some(format!(
            "```neolang\n(field metadata) value: {}\n```",
            format_type(index, Some(typed), field_ty)
        )),
    }
}

fn format_local_hover(doc: &DocAnalysis, fa: &FnAnalysis, local: &LocalInfo) -> String {
    let name = fa.resolve_sym(&doc.index, local.name);
    let kind = if local.is_param { "parameter" } else { "local" };
    let m = if local.is_mut { "mut " } else { "" };
    let ty = format_type(&doc.index, Some(&fa.typed), local.ty);
    format!("```neolang\n({kind}) {m}{name}: {ty}\n```")
}

fn make_hover_json(doc: &DocAnalysis, markdown: String, span: Option<Span>) -> JsonValue {
    if let Some(sp) = span {
        if let Some(f) = doc.file_for(sp.file) {
            return object! {
                contents: {
                    kind: "markdown",
                    value: markdown,
                },
                range: f.span_to_lsp_range(&doc.combined_src, sp),
            };
        }
    }
    object! {
        contents: {
            kind: "markdown",
            value: markdown,
        },
    }
}

fn get_hover(doc: &DocAnalysis, line: u32, character: u32) -> JsonValue {
    let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, character);

    // 1. Inside a function body?
    if let Some(fa) = doc.enclosing_fn(offset) {
        let sig = &doc.index.fns[fa.fid.0 as usize];

        // Check function header parameters / return type / function name first.
        if span_contains(sig.header_span, offset) {
            for p in &sig.params {
                if span_contains(p.span, offset) {
                    if let Some((word, ws, we)) = word_at_offset(doc.active_src(), offset) {
                        let pname = doc.index.interner.resolve(p.name);
                        if word == pname {
                            let md = format!(
                                "```neolang\n(parameter) {}{pname}: {}\n```",
                                format_param_mode(p.mode),
                                format_type(&doc.index, None, p.ty)
                            );
                            return make_hover_json(doc, md, Some(Span::new(FileId(0), ws, we)));
                        }
                    }
                }
            }
            if let Some((word, ws, we)) = word_at_offset(doc.active_src(), offset) {
                if word == doc.index.interner.resolve(sig.name) {
                    return make_hover_json(
                        doc,
                        format_fn_hover(&doc.index, sig),
                        Some(Span::new(FileId(0), ws, we)),
                    );
                }
                if let Some(sym) = doc.index.interner.lookup(word) {
                    if let Some(&tid) = doc.index.type_by_name.get(&sym) {
                        return make_hover_json(
                            doc,
                            format_type_hover(&doc.index, tid),
                            Some(Span::new(FileId(0), ws, we)),
                        );
                    }
                }
                if let Some(doc_str) = builtin_hover(word) {
                    return make_hover_json(
                        doc,
                        doc_str.to_string(),
                        Some(Span::new(FileId(0), ws, we)),
                    );
                }
            }
        }

        // Check if hovering over a local variable declaration name.
        for l in &fa.typed.locals {
            if span_contains(l.span, offset) {
                let lname = fa.resolve_sym(&doc.index, l.name);
                if let Some((word, ws, we)) = word_at_offset(doc.active_src(), offset) {
                    if word == lname {
                        return make_hover_json(
                            doc,
                            format_local_hover(doc, fa, l),
                            Some(Span::new(FileId(0), ws, we)),
                        );
                    }
                }
            }
        }

        // Check if hovering over a type annotation inside the body.
        for tr in &fa.ast.type_refs {
            if let Some(inner) = find_type_ref_at(tr, offset) {
                if let TypeRefKind::Named(sym) | TypeRefKind::Generic(sym, _) = inner.kind {
                    let tname = fa.resolve_sym(&doc.index, sym);
                    if let Some(base_sym) = doc.index.interner.lookup(tname) {
                        if let Some(&tid) = doc.index.type_by_name.get(&base_sym) {
                            return make_hover_json(
                                doc,
                                format_type_hover(&doc.index, tid),
                                Some(inner.span),
                            );
                        }
                    }
                    if let Some(doc_str) = builtin_hover(tname) {
                        return make_hover_json(doc, doc_str.to_string(), Some(inner.span));
                    }
                }
            }
        }

        // Check innermost AST expression at cursor.
        if let Some(eid) = find_innermost_expr(&fa.ast, offset) {
            let expr = &fa.ast.exprs[eid.0 as usize];

            // If this expr is the callee of a Call, prefer the ResolvedCall hover.
            if let Some(call_eid) = find_enclosing_call(&fa.ast, offset) {
                if let Some(&rc) = fa.typed.call_targets.get(call_eid.0 as usize) {
                    // For `recv.method(...)`, only show call hover when cursor is on `.method`,
                    // not on `recv`.
                    let on_callee = match fa.ast.exprs[call_eid.0 as usize].kind {
                        ExprKind::Call { callee, .. } => match fa.ast.exprs[callee.0 as usize].kind
                        {
                            ExprKind::Field(recv, _) => {
                                offset >= fa.ast.exprs[recv.0 as usize].span.end
                            }
                            _ => true,
                        },
                        _ => false,
                    };
                    if on_callee {
                        if let Some(md) = hover_from_resolved_call(doc, fa, rc) {
                            return make_hover_json(doc, md, Some(expr.span));
                        }
                    }
                }
            }

            match &expr.kind {
                ExprKind::Field(recv, field_sym) => {
                    if offset >= fa.ast.exprs[recv.0 as usize].span.end {
                        if let Some(&rf) = fa.typed.field_targets.get(eid.0 as usize) {
                            let fname = fa.resolve_sym(&doc.index, *field_sym);
                            if let Some(md) = hover_from_resolved_field(doc, fa, fname, rf) {
                                return make_hover_json(doc, md, Some(expr.span));
                            }
                        }
                    }
                }
                ExprKind::Ident(sym) => {
                    if let Some(Some(lid)) = fa.typed.expr_locals.get(eid.0 as usize) {
                        if let Some(local) = fa.typed.locals.get(lid.0 as usize) {
                            let mut md = format_local_hover(doc, fa, local);
                            if let Some(Some(cv)) = fa.typed.expr_consts.get(eid.0 as usize) {
                                md.push_str(&format!("\n*Const value: `{}`*", format_const_val(*cv)));
                            }
                            return make_hover_json(doc, md, Some(expr.span));
                        }
                    }
                    let name = fa.resolve_sym(&doc.index, *sym);
                    if let Some(md) = hover_top_level_symbol(doc, name) {
                        return make_hover_json(doc, md, Some(expr.span));
                    }
                }
                ExprKind::Call { .. } => {
                    if let Some(&rc) = fa.typed.call_targets.get(eid.0 as usize) {
                        if let Some(md) = hover_from_resolved_call(doc, fa, rc) {
                            return make_hover_json(doc, md, Some(expr.span));
                        }
                    }
                }
                ExprKind::GenericInit { .. } => {
                    if let Some(&ty) = fa.typed.expr_types.get(eid.0 as usize) {
                        if ty != TypeId::ERROR {
                            let md = format!(
                                "```neolang\n{}\n```",
                                format_type(&doc.index, Some(&fa.typed), ty)
                            );
                            return make_hover_json(doc, md, Some(expr.span));
                        }
                    }
                }
                _ => {
                    if let Some(&ty) = fa.typed.expr_types.get(eid.0 as usize) {
                        if ty != TypeId::ERROR && ty != TypeId::VOID {
                            let md = format!(
                                "```neolang\n{}\n```",
                                format_type(&doc.index, Some(&fa.typed), ty)
                            );
                            return make_hover_json(doc, md, Some(expr.span));
                        }
                    }
                }
            }
        }
    }

    // 2. Top-level items & fallback identifier lookup.
    if let Some((word, ws, we)) = word_at_offset(doc.active_src(), offset) {
        let span = Some(Span::new(FileId(0), ws, we));
        // Check enclosing function locals as fallback (handles incomplete/broken lines).
        if let Some(fa) = doc.enclosing_fn(offset) {
            if let Some(local) = fa
                .typed
                .locals
                .iter()
                .rev()
                .find(|l| fa.resolve_sym(&doc.index, l.name) == word)
            {
                return make_hover_json(doc, format_local_hover(doc, fa, local), span);
            }
        }
        if let Some(md) = hover_top_level_symbol(doc, word) {
            return make_hover_json(doc, md, span);
        }
    }

    JsonValue::Null
}

fn hover_top_level_symbol(doc: &DocAnalysis, name: &str) -> Option<String> {
    if let Some(sym) = doc.index.interner.lookup(name) {
        if let Some(&(ty, val)) = doc.index.consts.get(&sym) {
            return Some(format!(
                "```neolang\nconst {name}: {} = {}\n```",
                format_type(&doc.index, None, ty),
                format_const_val(val)
            ));
        }
        if let Some(&fid) = doc.index.fn_by_name.get(&sym) {
            return Some(format_fn_hover(&doc.index, &doc.index.fns[fid.0 as usize]));
        }
        if let Some(&tid) = doc.index.type_by_name.get(&sym) {
            return Some(format_type_hover(&doc.index, tid));
        }
    }
    builtin_hover(name).map(String::from)
}

// ---------------------------------------------------------------------------
// Go-to-Definition (Single-File & Cross-File)
// ---------------------------------------------------------------------------

fn get_definition(doc: &DocAnalysis, line: u32, character: u32) -> JsonValue {
    let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, character);

    // 1. `use ...` import jump to target `.neo` file.
    for (sp, target_uri) in &doc.use_targets {
        if span_contains(*sp, offset) {
            return object! {
                uri: target_uri.as_str(),
                range: {
                    start: { line: 0, character: 0 },
                    end: { line: 0, character: 0 },
                },
            };
        }
    }

    // 2. Inside a function body?
    if let Some(fa) = doc.enclosing_fn(offset) {
        // Type annotations inside body (`x: MyStruct`, `x as MyType`, `Vec[MyStruct]()`).
        for tr in &fa.ast.type_refs {
            if let Some(inner) = find_type_ref_at(tr, offset) {
                if let TypeRefKind::Named(sym) | TypeRefKind::Generic(sym, _) = inner.kind {
                    let tname = fa.resolve_sym(&doc.index, sym);
                    if let Some(loc) = def_for_type_name(doc, tname) {
                        return loc;
                    }
                }
            }
        }

        // Pattern enum/variant references (`State.Active(v)`).
        for pat in &fa.ast.pats {
            if span_contains(pat.span, offset) {
                match &pat.kind {
                    PatKind::Qualified(ty_sym, var_sym) | PatKind::Call(ty_sym, Some(var_sym), _) => {
                        let tname = fa.resolve_sym(&doc.index, *ty_sym);
                        let vname = fa.resolve_sym(&doc.index, *var_sym);
                        if let Some((word, _, _)) = word_at_offset(doc.active_src(), offset) {
                            if word == tname {
                                if let Some(loc) = def_for_type_name(doc, tname) {
                                    return loc;
                                }
                            } else if word == vname {
                                if let Some(tsym) = doc.index.interner.lookup(tname) {
                                    if let Some(&tid) = doc.index.type_by_name.get(&tsym) {
                                        if let Some(vsym) = doc.index.interner.lookup(vname) {
                                            if let Some(&sp) = doc.enum_variant_spans.get(&(tid, vsym)) {
                                                if let Some(loc) = doc.span_to_location(sp) {
                                                    return loc;
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
        }

        // Innermost expression at cursor.
        if let Some(eid) = find_innermost_expr(&fa.ast, offset) {
            let expr = &fa.ast.exprs[eid.0 as usize];

            // Call target resolution (DirectFn, UfcsFn, SetOverride, StructInit, EnumInit).
            if let Some(call_eid) = find_enclosing_call(&fa.ast, offset) {
                if let Some(&rc) = fa.typed.call_targets.get(call_eid.0 as usize) {
                    let on_callee = match fa.ast.exprs[call_eid.0 as usize].kind {
                        ExprKind::Call { callee, .. } => match fa.ast.exprs[callee.0 as usize].kind
                        {
                            ExprKind::Field(recv, _) => {
                                offset >= fa.ast.exprs[recv.0 as usize].span.end
                            }
                            _ => true,
                        },
                        _ => false,
                    };
                    if on_callee {
                        match rc {
                            ResolvedCall::DirectFn(fid)
                            | ResolvedCall::UfcsFn { fid, .. }
                            | ResolvedCall::SetOverride { root_fn: fid, .. } => {
                                let sp = doc.index.fns[fid.0 as usize].header_span;
                                if let Some(loc) = doc.span_to_location(sp) {
                                    return loc;
                                }
                            }
                            ResolvedCall::StructInit(tid) => {
                                if let Some(&sp) = doc.type_spans.get(&tid) {
                                    if let Some(loc) = doc.span_to_location(sp) {
                                        return loc;
                                    }
                                }
                            }
                            ResolvedCall::EnumInit {
                                enum_ty,
                                variant_idx,
                            } => {
                                if let TypeKind::Enum(em) = &doc.index.type_meta(enum_ty).kind {
                                    if let Some(v) = em.variants.get(variant_idx as usize) {
                                        if let Some(&sp) =
                                            doc.enum_variant_spans.get(&(enum_ty, v.name))
                                        {
                                            if let Some(loc) = doc.span_to_location(sp) {
                                                return loc;
                                            }
                                        }
                                    }
                                }
                            }
                            _ => {}
                        }
                    }
                }
            }

            match &expr.kind {
                ExprKind::Field(recv, field_sym) => {
                    if offset >= fa.ast.exprs[recv.0 as usize].span.end {
                        let fname = fa.resolve_sym(&doc.index, *field_sym);
                        let fsym = doc.index.interner.lookup(fname);
                        if let Some(&rf) = fa.typed.field_targets.get(eid.0 as usize) {
                            match rf {
                                ResolvedField::StructField { .. } => {
                                    if let (Some(&recv_ty), Some(fsym)) =
                                        (fa.typed.expr_types.get(recv.0 as usize), fsym)
                                    {
                                        if let Some(&sp) =
                                            doc.struct_field_spans.get(&(recv_ty, fsym))
                                        {
                                            if let Some(loc) = doc.span_to_location(sp) {
                                                return loc;
                                            }
                                        }
                                    }
                                }
                                ResolvedField::EnumUnitVariant { enum_ty, .. } => {
                                    if let Some(fsym) = fsym {
                                        if let Some(&sp) =
                                            doc.enum_variant_spans.get(&(enum_ty, fsym))
                                        {
                                            if let Some(loc) = doc.span_to_location(sp) {
                                                return loc;
                                            }
                                        }
                                    }
                                }
                                ResolvedField::FlagVariant { flag_ty, .. } => {
                                    if let Some(fsym) = fsym {
                                        if let Some(&sp) =
                                            doc.flag_variant_spans.get(&(flag_ty, fsym))
                                        {
                                            if let Some(loc) = doc.span_to_location(sp) {
                                                return loc;
                                            }
                                        }
                                    }
                                }
                                ResolvedField::ViewCol { view_ty, .. } => {
                                    if let Some(fsym) = fsym {
                                        if let Some(&sp) = doc.view_col_spans.get(&(view_ty, fsym))
                                        {
                                            if let Some(loc) = doc.span_to_location(sp) {
                                                return loc;
                                            }
                                        }
                                    }
                                }
                                ResolvedField::TableCol { tbl_ty, .. } => {
                                    if let TypeKind::Table(tm) =
                                        &fa.typed.type_meta(&doc.index, tbl_ty).kind
                                    {
                                        if let Some(fsym) = fsym {
                                            if let Some(&sp) =
                                                doc.struct_field_spans.get(&(tm.row_ty, fsym))
                                            {
                                                if let Some(loc) = doc.span_to_location(sp) {
                                                    return loc;
                                                }
                                            }
                                        }
                                    }
                                }
                                _ => {}
                            }
                        }
                    }
                }
                ExprKind::Ident(sym) => {
                    if let Some(Some(lid)) = fa.typed.expr_locals.get(eid.0 as usize) {
                        if let Some(local) = fa.typed.locals.get(lid.0 as usize) {
                            if let Some(loc) = doc.span_to_location(local.span) {
                                return loc;
                            }
                        }
                    }
                    let name = fa.resolve_sym(&doc.index, *sym);
                    if let Some(loc) = def_for_top_level_name(doc, name) {
                        return loc;
                    }
                }
                _ => {}
            }
        }
    }

    // 3. Fallback word lookup (handles type names in headers, struct fields, partial lines).
    if let Some((word, _, _)) = word_at_offset(doc.active_src(), offset) {
        if let Some(fa) = doc.enclosing_fn(offset) {
            if let Some(local) = fa
                .typed
                .locals
                .iter()
                .rev()
                .find(|l| fa.resolve_sym(&doc.index, l.name) == word)
            {
                if let Some(loc) = doc.span_to_location(local.span) {
                    return loc;
                }
            }
        }
        if let Some(loc) = def_for_top_level_name(doc, word) {
            return loc;
        }
    }

    JsonValue::Null
}

fn def_for_type_name(doc: &DocAnalysis, name: &str) -> Option<JsonValue> {
    let sym = doc.index.interner.lookup(name)?;
    let &tid = doc.index.type_by_name.get(&sym)?;
    let &sp = doc.type_spans.get(&tid)?;
    doc.span_to_location(sp)
}

fn def_for_top_level_name(doc: &DocAnalysis, name: &str) -> Option<JsonValue> {
    let sym = doc.index.interner.lookup(name)?;
    if let Some(&sp) = doc.const_spans.get(&sym) {
        return doc.span_to_location(sp);
    }
    if let Some(&fid) = doc.index.fn_by_name.get(&sym) {
        return doc.span_to_location(doc.index.fns[fid.0 as usize].header_span);
    }
    if let Some(&tid) = doc.index.type_by_name.get(&sym) {
        if let Some(&sp) = doc.type_spans.get(&tid) {
            return doc.span_to_location(sp);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Completion (Dot/Member, Type Context, & Scope/Keyword)
// ---------------------------------------------------------------------------

struct CompletionCollector {
    prefix: String,
    seen: FxHashSet<String>,
    items: JsonValue,
}

impl CompletionCollector {
    fn new(prefix: &str) -> Self {
        Self {
            prefix: prefix.to_ascii_lowercase(),
            seen: FxHashSet::default(),
            items: array![],
        }
    }

    fn push(&mut self, label: impl Into<String>, kind: u32, detail: impl Into<String>) {
        let label = label.into();
        if !self.prefix.is_empty() && !label.to_ascii_lowercase().starts_with(&self.prefix) {
            return;
        }
        if !self.seen.insert(label.clone()) {
            return;
        }
        let detail = detail.into();
        let _ = self.items.push(object! {
            label: label,
            kind: kind,
            detail: detail,
        });
    }
}

/// Resolves a dot-chain expression text like `a.b` or `foo()` right before `.`
/// into either a static type, a value `TypeId`, or a `set`-builder `FnId`.
enum DotReceiver {
    StaticType(TypeId),
    StaticBuiltin(&'static str),
    ValueType(TypeId),
    SetBuilderFn(FnId),
}

fn resolve_dot_receiver(
    doc: &DocAnalysis,
    fa: Option<&FnAnalysis>,
    before_dot: &str,
    dot_offset: u32,
) -> Option<DotReceiver> {
    let trimmed = before_dot.trim_end();
    if trimmed.is_empty() {
        return None;
    }

    // 1. Check `fn_name(...)` for `set` builder chaining or function return type.
    if trimmed.ends_with(')') {
        // Walk backwards to matching '('
        let bytes = trimmed.as_bytes();
        let mut depth = 0i32;
        let mut open_pos = None;
        for i in (0..bytes.len()).rev() {
            match bytes[i] {
                b')' => depth += 1,
                b'(' => {
                    depth -= 1;
                    if depth == 0 {
                        open_pos = Some(i);
                        break;
                    }
                }
                _ => {}
            }
        }
        if let Some(op) = open_pos {
            let callee_part = trimmed[..op].trim_end();
            let ident_start = callee_part
                .rfind(|c: char| !c.is_ascii_alphanumeric() && c != '_')
                .map(|i| i + 1)
                .unwrap_or(0);
            let fn_name = &callee_part[ident_start..];
            if let Some(sym) = doc.index.interner.lookup(fn_name) {
                if let Some(&fid) = doc.index.fn_by_name.get(&sym) {
                    let sig = &doc.index.fns[fid.0 as usize];
                    if !sig.set_fields.is_empty() {
                        return Some(DotReceiver::SetBuilderFn(fid));
                    }
                    if sig.ret_ty != TypeId::VOID && sig.ret_ty != TypeId::ERROR {
                        return Some(DotReceiver::ValueType(sig.ret_ty));
                    }
                }
            }
        }
    }

    // 2. Extract trailing identifier chain (`a.b.c`).
    let chain_start = trimmed
        .rfind(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '.')
        .map(|i| i + 1)
        .unwrap_or(0);
    let chain = &trimmed[chain_start..];
    if chain.is_empty() {
        return None;
    }

    // Single segment could be a static type name (`Option`, `Result`, `MyEnum`, `MyFlags`, `MyStruct`).
    if !chain.contains('.') {
        if chain == "Option" {
            return Some(DotReceiver::StaticBuiltin("Option"));
        }
        if chain == "Result" {
            return Some(DotReceiver::StaticBuiltin("Result"));
        }
        if let Some(sym) = doc.index.interner.lookup(chain) {
            if let Some(&tid) = doc.index.type_by_name.get(&sym) {
                // Only treat as static type if not shadowed by a local variable.
                let is_local = fa.is_some_and(|f| {
                    f.typed
                        .locals
                        .iter()
                        .any(|l| f.resolve_sym(&doc.index, l.name) == chain)
                });
                if !is_local {
                    return Some(DotReceiver::StaticType(tid));
                }
            }
        }
    }

    // 3. Check if `TypedBody` already typed an expression ending right at `dot_offset`.
    if let Some(fa) = fa {
        let mut best: Option<(TypeId, u32)> = None;
        for (i, expr) in fa.ast.exprs.iter().enumerate() {
            if expr.span.end <= dot_offset && dot_offset.saturating_sub(expr.span.end) <= 2 {
                let ty = fa.typed.expr_types[i];
                if ty != TypeId::ERROR && ty != TypeId::VOID {
                    let span_len = expr.span.end.saturating_sub(expr.span.start);
                    if best.is_none_or(|(_, blen)| span_len > blen) {
                        best = Some((ty, span_len));
                    }
                }
            }
        }
        if let Some((ty, _)) = best {
            return Some(DotReceiver::ValueType(ty));
        }
    }

    // 4. Fallback chain walker: resolve root in locals/consts, then step `.field` segments.
    let segs: Vec<&str> = chain.split('.').filter(|s| !s.is_empty()).collect();
    if segs.is_empty() {
        return None;
    }
    let mut cur_ty: Option<TypeId> = None;
    if let Some(fa) = fa {
        if let Some(local) = fa
            .typed
            .locals
            .iter()
            .rev()
            .find(|l| fa.resolve_sym(&doc.index, l.name) == segs[0])
        {
            cur_ty = Some(local.ty);
        }
    }
    if cur_ty.is_none() {
        if let Some(sym) = doc.index.interner.lookup(segs[0]) {
            if let Some(&(ty, _)) = doc.index.consts.get(&sym) {
                cur_ty = Some(ty);
            }
        }
    }

    let mut ty = cur_ty?;
    for &field in &segs[1..] {
        let meta = match fa {
            Some(f) => f.typed.type_meta(&doc.index, ty),
            None => doc.index.type_meta(ty),
        };
        let fsym = doc.index.interner.lookup(field)?;
        match &meta.kind {
            TypeKind::Struct(sm) => {
                ty = sm.fields.iter().find(|f| f.name == fsym)?.ty;
            }
            TypeKind::View(vm) => {
                ty = vm
                    .columns
                    .iter()
                    .find(|c| c.path.last() == Some(&fsym))?
                    .ty;
            }
            TypeKind::Table(tm) => {
                ty = tm
                    .cols
                    .iter()
                    .find(|c| c.path.last() == Some(&fsym))?
                    .ty;
            }
            _ => return None,
        }
    }
    Some(DotReceiver::ValueType(ty))
}

fn push_dot_completions(
    doc: &DocAnalysis,
    fa: Option<&FnAnalysis>,
    recv: DotReceiver,
    out: &mut CompletionCollector,
) {
    let index = &doc.index;
    let typed = fa.map(|f| &f.typed);

    match recv {
        DotReceiver::StaticBuiltin("Option") => {
            out.push("Some", completion_item_kind::ENUM_MEMBER, "Option.Some(val)");
            out.push("None", completion_item_kind::ENUM_MEMBER, "Option.None");
        }
        DotReceiver::StaticBuiltin("Result") => {
            out.push("Ok", completion_item_kind::ENUM_MEMBER, "Result.Ok(val)");
            out.push("Err", completion_item_kind::ENUM_MEMBER, "Result.Err(err)");
        }
        DotReceiver::StaticBuiltin(_) => {}
        DotReceiver::SetBuilderFn(fid) => {
            let sig = &index.fns[fid.0 as usize];
            for sf in &sig.set_fields {
                out.push(
                    index.interner.resolve(sf.name),
                    completion_item_kind::METHOD,
                    format!(
                        "set {}: {} = {}",
                        index.interner.resolve(sf.name),
                        format_type(index, typed, sf.ty),
                        format_const_val(sf.default_val)
                    ),
                );
            }
        }
        DotReceiver::StaticType(tid) => {
            let meta = index.type_meta(tid);
            match &meta.kind {
                TypeKind::Enum(em) => {
                    for v in &em.variants {
                        let detail = if v.payload.is_empty() {
                            format!("= {}", v.tag)
                        } else {
                            let ps: Vec<String> = v
                                .payload
                                .iter()
                                .map(|&t| format_type(index, typed, t))
                                .collect();
                            format!("({})", ps.join(", "))
                        };
                        out.push(
                            index.interner.resolve(v.name),
                            completion_item_kind::ENUM_MEMBER,
                            detail,
                        );
                    }
                    out.push(
                        "from_int",
                        completion_item_kind::FUNCTION,
                        format!(
                            "fn(val: i64) -> Option[{}]",
                            index.interner.resolve(meta.name)
                        ),
                    );
                }
                TypeKind::Flags(fm) => {
                    for (vname, val) in &fm.variants {
                        out.push(
                            index.interner.resolve(*vname),
                            completion_item_kind::ENUM_MEMBER,
                            format!("0x{val:X}"),
                        );
                    }
                }
                _ => {
                    // Associated methods (`fn Type.name(...)`)
                    for (&(owner, mname), &fid) in &index.method_by_key {
                        if owner == tid {
                            out.push(
                                index.interner.resolve(mname),
                                completion_item_kind::METHOD,
                                format_fn_sig(index, &index.fns[fid.0 as usize]),
                            );
                        }
                    }
                }
            }
        }
        DotReceiver::ValueType(tid) => {
            let meta = match typed {
                Some(tb) => tb.type_meta(index, tid),
                None => index.type_meta(tid),
            };
            match &meta.kind {
                TypeKind::Struct(sm) => {
                    for f in &sm.fields {
                        out.push(
                            index.interner.resolve(f.name),
                            completion_item_kind::FIELD,
                            format_type(index, typed, f.ty),
                        );
                    }
                }
                TypeKind::View(vm) => {
                    out.push("rows", completion_item_kind::FIELD, "Range[i64]");
                    for c in &vm.columns {
                        if let Some(&last) = c.path.last() {
                            let m = if c.is_mut { "mut " } else { "" };
                            out.push(
                                index.interner.resolve(last),
                                completion_item_kind::FIELD,
                                format!("{m}[{}]", format_type(index, typed, c.ty)),
                            );
                        }
                    }
                }
                TypeKind::Table(tm) => {
                    let r = format_type(index, typed, tm.row_ty);
                    out.push("count", completion_item_kind::FIELD, "i64");
                    out.push("rows", completion_item_kind::FIELD, "Range[i64]");
                    out.push("push", completion_item_kind::METHOD, format!("fn(row: {r})"));
                    out.push(
                        "spawn",
                        completion_item_kind::METHOD,
                        format!("fn(row: {r}) -> Handle[{r}]"),
                    );
                    out.push(
                        "destroy",
                        completion_item_kind::METHOD,
                        format!("fn(handle: Handle[{r}])"),
                    );
                    out.push(
                        "get",
                        completion_item_kind::METHOD,
                        format!("fn(handle: Handle[{r}]) -> Option[{r}]"),
                    );
                    out.push(
                        "set",
                        completion_item_kind::METHOD,
                        format!("fn(handle: Handle[{r}], row: {r})"),
                    );
                    out.push("clear", completion_item_kind::METHOD, "fn()");
                    out.push("reserve", completion_item_kind::METHOD, "fn(cap: i64)");
                    out.push(
                        "append",
                        completion_item_kind::METHOD,
                        format!("fn(other: Table[{r}])"),
                    );
                    for col in &tm.cols {
                        if let Some(&last) = col.path.last() {
                            out.push(
                                index.interner.resolve(last),
                                completion_item_kind::FIELD,
                                format!("[{}]", format_type(index, typed, col.ty)),
                            );
                        }
                    }
                }
                TypeKind::Vec(elem) => {
                    let t = format_type(index, typed, *elem);
                    out.push("push", completion_item_kind::METHOD, format!("fn(val: {t})"));
                    out.push(
                        "pop",
                        completion_item_kind::METHOD,
                        format!("fn() -> Option[{t}]"),
                    );
                    out.push("len", completion_item_kind::METHOD, "fn() -> i64");
                    out.push("clear", completion_item_kind::METHOD, "fn()");
                    out.push("reserve", completion_item_kind::METHOD, "fn(cap: i64)");
                    out.push(
                        "as_slice",
                        completion_item_kind::METHOD,
                        format!("fn() -> [{t}]"),
                    );
                }
                TypeKind::Map(k, v) => {
                    let ks = format_type(index, typed, *k);
                    let vs = format_type(index, typed, *v);
                    out.push(
                        "insert",
                        completion_item_kind::METHOD,
                        format!("fn(key: {ks}, val: {vs})"),
                    );
                    out.push(
                        "get",
                        completion_item_kind::METHOD,
                        format!("fn(key: {ks}) -> Option[{vs}]"),
                    );
                    out.push(
                        "contains",
                        completion_item_kind::METHOD,
                        format!("fn(key: {ks}) -> bool"),
                    );
                    out.push(
                        "remove",
                        completion_item_kind::METHOD,
                        format!("fn(key: {ks}) -> bool"),
                    );
                    out.push("len", completion_item_kind::METHOD, "fn() -> i64");
                }
                TypeKind::Slice { elem, is_mut } => {
                    let t = format_type(index, typed, *elem);
                    out.push("len", completion_item_kind::FIELD, "i64");
                    out.push(
                        "as_ptr",
                        completion_item_kind::METHOD,
                        format!("fn() -> Ptr[{t}] (unsafe, native)"),
                    );
                    out.push(
                        "split_at",
                        completion_item_kind::METHOD,
                        format!("fn(mid: i64) -> ([{t}], [{t}])"),
                    );
                    if *is_mut {
                        out.push("fill", completion_item_kind::METHOD, format!("fn(val: {t})"));
                        out.push(
                            "copy_from",
                            completion_item_kind::METHOD,
                            format!("fn(src: [{t}])"),
                        );
                    }
                }
                TypeKind::Primitive if tid == TypeId::STR => {
                    out.push("len", completion_item_kind::FIELD, "u64");
                    out.push(
                        "as_ptr",
                        completion_item_kind::METHOD,
                        "fn() -> Ptr[u8] (unsafe, native)",
                    );
                }
                TypeKind::Flags(_) => {
                    out.push("bits", completion_item_kind::METHOD, "fn() -> u64");
                    out.push("has", completion_item_kind::METHOD, "fn(mask) -> bool");
                }
                TypeKind::Region => {
                    out.push("checkpoint", completion_item_kind::METHOD, "fn() -> i64");
                }
                TypeKind::Task(inner) => {
                    let t = format_type(index, typed, *inner);
                    out.push("join", completion_item_kind::METHOD, format!("fn() -> {t}"));
                    out.push("await", completion_item_kind::METHOD, format!("fn() -> {t}"));
                    out.push(
                        "try_take",
                        completion_item_kind::METHOD,
                        format!("fn() -> Option[{t}]"),
                    );
                    out.push("cancel", completion_item_kind::METHOD, "fn()");
                }
                TypeKind::Channel(inner) => {
                    let t = format_type(index, typed, *inner);
                    out.push("send", completion_item_kind::METHOD, format!("fn(val: {t})"));
                    out.push("recv", completion_item_kind::METHOD, format!("fn() -> {t}"));
                    out.push(
                        "try_recv",
                        completion_item_kind::METHOD,
                        format!("fn() -> Option[{t}]"),
                    );
                }
                _ => {}
            }

            // Built-in polymorphic & math UFCS intrinsics on numeric types
            if tid.is_numeric() {
                let t = format_type(index, typed, tid);
                out.push(
                    "min",
                    completion_item_kind::METHOD,
                    format!("fn(other: {t}) -> {t}"),
                );
                out.push(
                    "max",
                    completion_item_kind::METHOD,
                    format!("fn(other: {t}) -> {t}"),
                );
                out.push(
                    "clamp",
                    completion_item_kind::METHOD,
                    format!("fn(lo: {t}, hi: {t}) -> {t}"),
                );
                out.push("abs", completion_item_kind::METHOD, format!("fn() -> {t}"));
                if tid.is_float() {
                    for &m in &["sin", "cos", "tan", "asin", "acos", "atan", "sqrt"] {
                        out.push(m, completion_item_kind::METHOD, "fn() -> f64");
                    }
                    out.push("atan2", completion_item_kind::METHOD, "fn(x: f64) -> f64");
                    out.push("pow", completion_item_kind::METHOD, "fn(exp: f64) -> f64");
                    out.push("sincos", completion_item_kind::METHOD, "fn() -> (f64, f64)");
                }
            }

            // Associated methods `fn Type.name(...)`
            for (&(owner, mname), &fid) in &index.method_by_key {
                if owner == tid {
                    out.push(
                        index.interner.resolve(mname),
                        completion_item_kind::METHOD,
                        format_fn_sig(index, &index.fns[fid.0 as usize]),
                    );
                }
            }
            // UFCS functions whose 1st parameter matches `tid`
            for sig in &index.fns {
                if sig.owner_type.is_none() {
                    if let Some(first) = sig.params.first() {
                        if first.ty == tid {
                            out.push(
                                index.interner.resolve(sig.name),
                                completion_item_kind::METHOD,
                                format_fn_sig(index, sig),
                            );
                        }
                    }
                }
            }
            out.push("debug", completion_item_kind::METHOD, "fn(self)");
        }
    }
}

fn push_type_completions(doc: &DocAnalysis, out: &mut CompletionCollector) {
    const PRIMITIVES: &[&str] = &[
        "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64", "bool", "str", "void",
        "Region",
    ];
    for &p in PRIMITIVES {
        out.push(p, completion_item_kind::TYPE_PARAMETER, "primitive type");
    }
    const GENERICS: &[(&str, &str)] = &[
        ("Vec", "Vec[T]"),
        ("Map", "Map[K, V]"),
        ("Table", "Table[T]"),
        ("Option", "Option[T]"),
        ("Result", "Result[T, E]"),
        ("Handle", "Handle[T]"),
        ("Task", "Task[T]"),
        ("Channel", "Channel[T]"),
        ("Ptr", "Ptr[T]"),
    ];
    for &(g, detail) in GENERICS {
        out.push(g, completion_item_kind::STRUCT, detail);
    }
    for (&sym, &tid) in &doc.index.type_by_name {
        if tid.0 < 16 {
            continue;
        }
        let name = doc.index.interner.resolve(sym);
        let (kind, detail) = match &doc.index.type_meta(tid).kind {
            TypeKind::Struct(_) => (completion_item_kind::STRUCT, "struct"),
            TypeKind::Enum(_) => (completion_item_kind::ENUM, "enum"),
            TypeKind::Flags(_) => (completion_item_kind::ENUM, "flags"),
            TypeKind::View(_) => (completion_item_kind::INTERFACE, "view"),
            _ => (completion_item_kind::TYPE_PARAMETER, "type"),
        };
        out.push(name, kind, detail);
    }
}

fn get_completions(doc: &DocAnalysis, line: u32, character: u32) -> JsonValue {
    let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, character);
    let src = doc.active_src();
    let line_start = doc.active_file().line_starts
        [(line as usize).min(doc.active_file().line_starts.len().saturating_sub(1))]
        as usize;
    let cursor = (offset as usize).min(src.len());
    let line_prefix = &src[line_start..cursor];

    // Split trailing identifier prefix currently being typed.
    let ident_len = line_prefix
        .bytes()
        .rev()
        .take_while(|&b| is_ident_byte(b))
        .count();
    let prefix = &line_prefix[line_prefix.len() - ident_len..];
    let before_prefix = &line_prefix[..line_prefix.len() - ident_len];
    let fa = doc.enclosing_fn(offset);

    let mut out = CompletionCollector::new(prefix);

    // 1. Dot / member completion (`foo.` or `foo.ba`).
    if let Some(before_dot) = before_prefix.strip_suffix('.') {
        let dot_offset = (line_start + before_dot.len()) as u32;
        if let Some(recv) = resolve_dot_receiver(doc, fa, before_dot, dot_offset) {
            push_dot_completions(doc, fa, recv, &mut out);
            return out.items;
        }
    }

    // 2. Type annotation completion (`x: `, `fn f() -> `, `Vec[`).
    let trimmed_before = before_prefix.trim_end();
    if trimmed_before.ends_with("->")
        || (trimmed_before.ends_with(':')
            && !trimmed_before.starts_with("if ")
            && !trimmed_before.starts_with("else")
            && !trimmed_before.starts_with("loop")
            && !trimmed_before.starts_with("match")
            && !trimmed_before.starts_with("parallel")
            && !trimmed_before.starts_with("unsafe"))
        || trimmed_before.ends_with('[')
    {
        push_type_completions(doc, &mut out);
        return out.items;
    }

    // 3. General identifier completion: locals, functions, consts, types, builtins, keywords.
    if let Some(fa) = fa {
        for l in &fa.typed.locals {
            let lname = fa.resolve_sym(&doc.index, l.name);
            let m = if l.is_mut { "mut " } else { "" };
            let detail = format!("{m}{}", format_type(&doc.index, Some(&fa.typed), l.ty));
            out.push(lname, completion_item_kind::VARIABLE, detail);
        }
    }

    for sig in &doc.index.fns {
        if sig.owner_type.is_none() {
            out.push(
                doc.index.interner.resolve(sig.name),
                completion_item_kind::FUNCTION,
                format_fn_sig(&doc.index, sig),
            );
        }
    }

    for (&sym, &(ty, val)) in &doc.index.consts {
        out.push(
            doc.index.interner.resolve(sym),
            completion_item_kind::CONSTANT,
            format!(
                "{} = {}",
                format_type(&doc.index, None, ty),
                format_const_val(val)
            ),
        );
    }

    push_type_completions(doc, &mut out);

    const BUILTINS: &[(&str, &str)] = &[
        ("print", "fn(args...)"),
        ("write", "fn(args...)"),
        ("debug", "fn(val)"),
        ("sin", "fn(x: f64) -> f64"),
        ("cos", "fn(x: f64) -> f64"),
        ("tan", "fn(x: f64) -> f64"),
        ("sqrt", "fn(x: f64) -> f64"),
        ("abs", "fn(x) -> T"),
        ("min", "fn(a, b) -> T"),
        ("max", "fn(a, b) -> T"),
        ("clamp", "fn(x, lo, hi) -> T"),
        ("sincos", "fn(x: f64) -> (f64, f64)"),
        ("size_of", "comptime fn(T) -> i64"),
        ("align_of", "comptime fn(T) -> i64"),
        ("field_count", "comptime fn(T) -> i64"),
        ("variant_count", "comptime fn(T) -> i64"),
        ("type_name", "comptime fn(T) -> str"),
    ];
    for &(b, detail) in BUILTINS {
        out.push(b, completion_item_kind::FUNCTION, detail);
    }

    const KEYWORDS: &[&str] = &[
        "fn", "struct", "enum", "flags", "view", "const", "use", "pipeline", "extern", "mut",
        "own", "if", "else", "match", "loop", "in", "where", "return", "break", "continue",
        "defer", "with", "set", "simd", "par", "parallel", "spawn", "profile", "unsafe",
        "or_return", "or_else", "as", "from", "true", "false",
    ];
    for &kw in KEYWORDS {
        out.push(kw, completion_item_kind::KEYWORD, "keyword");
    }

    out.items
}

// ---------------------------------------------------------------------------
// Document Symbols (Hierarchical)
// ---------------------------------------------------------------------------

fn get_document_symbols(doc: &DocAnalysis) -> JsonValue {
    let f = doc.active_file();
    let src = &doc.combined_src;
    let index = &doc.index;

    let mut symbols = array![];
    for item in &doc.items {
        match item {
            TopItem::Struct(s) if s.span.file == FileId(0) => {
                let range = f.span_to_lsp_range(src, s.span);
                let mut children = array![];
                for field in &s.fields {
                    let fr = f.span_to_lsp_range(src, field.span);
                    let _ = children.push(object! {
                        name: index.interner.resolve(field.name),
                        kind: symbol_kind::FIELD,
                        range: fr.clone(),
                        selectionRange: fr,
                    });
                }
                let _ = symbols.push(object! {
                    name: index.interner.resolve(s.name),
                    kind: symbol_kind::STRUCT,
                    range: range.clone(),
                    selectionRange: range,
                    children: children,
                });
            }
            TopItem::Enum(e) if e.span.file == FileId(0) => {
                let range = f.span_to_lsp_range(src, e.span);
                let mut children = array![];
                for v in &e.variants {
                    let vr = f.span_to_lsp_range(src, v.span);
                    let _ = children.push(object! {
                        name: index.interner.resolve(v.name),
                        kind: symbol_kind::ENUM_MEMBER,
                        range: vr.clone(),
                        selectionRange: vr,
                    });
                }
                let _ = symbols.push(object! {
                    name: index.interner.resolve(e.name),
                    kind: symbol_kind::ENUM,
                    range: range.clone(),
                    selectionRange: range,
                    children: children,
                });
            }
            TopItem::Flags(fl) if fl.span.file == FileId(0) => {
                let range = f.span_to_lsp_range(src, fl.span);
                let mut children = array![];
                for v in &fl.variants {
                    let vr = f.span_to_lsp_range(src, v.span);
                    let _ = children.push(object! {
                        name: index.interner.resolve(v.name),
                        kind: symbol_kind::ENUM_MEMBER,
                        range: vr.clone(),
                        selectionRange: vr,
                    });
                }
                let _ = symbols.push(object! {
                    name: index.interner.resolve(fl.name),
                    kind: symbol_kind::ENUM,
                    range: range.clone(),
                    selectionRange: range,
                    children: children,
                });
            }
            TopItem::View(v) if v.span.file == FileId(0) => {
                let range = f.span_to_lsp_range(src, v.span);
                let mut children = array![];
                for c in &v.fields {
                    let cr = f.span_to_lsp_range(src, c.span);
                    let cname: Vec<&str> =
                        c.path.iter().map(|&s| index.interner.resolve(s)).collect();
                    let _ = children.push(object! {
                        name: cname.join("."),
                        kind: symbol_kind::FIELD,
                        range: cr.clone(),
                        selectionRange: cr,
                    });
                }
                let _ = symbols.push(object! {
                    name: index.interner.resolve(v.name),
                    kind: symbol_kind::INTERFACE,
                    range: range.clone(),
                    selectionRange: range,
                    children: children,
                });
            }
            TopItem::Const(c) if c.span.file == FileId(0) => {
                let range = f.span_to_lsp_range(src, c.span);
                let detail = index
                    .consts
                    .get(&c.name)
                    .map(|&(ty, val)| {
                        format!(
                            "{} = {}",
                            format_type(index, None, ty),
                            format_const_val(val)
                        )
                    })
                    .unwrap_or_default();
                let _ = symbols.push(object! {
                    name: index.interner.resolve(c.name),
                    detail: detail,
                    kind: symbol_kind::CONSTANT,
                    range: range.clone(),
                    selectionRange: range,
                });
            }
            TopItem::Callable(func) if func.header_span.file == FileId(0) => {
                let full_span = if func.body_span.end > func.header_span.end {
                    func.header_span.merge(func.body_span)
                } else {
                    func.header_span
                };
                let (name, kind) = if let Some(owner) = func.owner_type {
                    (
                        format!(
                            "{}.{}",
                            index.interner.resolve(owner),
                            index.interner.resolve(func.name)
                        ),
                        symbol_kind::METHOD,
                    )
                } else {
                    (
                        index.interner.resolve(func.name).to_string(),
                        symbol_kind::FUNCTION,
                    )
                };
                let _ = symbols.push(object! {
                    name: name,
                    kind: kind,
                    range: f.span_to_lsp_range(src, full_span),
                    selectionRange: f.span_to_lsp_range(src, func.header_span),
                });
            }
            TopItem::ExternBlock(fns, sp) if sp.file == FileId(0) => {
                for ef in fns {
                    let range = f.span_to_lsp_range(src, ef.span);
                    let _ = symbols.push(object! {
                        name: index.interner.resolve(ef.name),
                        detail: "extern",
                        kind: symbol_kind::FUNCTION,
                        range: range.clone(),
                        selectionRange: range,
                    });
                }
            }
            _ => {}
        }
    }
    symbols
}

// ---------------------------------------------------------------------------
// Semantic Tokens (`textDocument/semanticTokens/full`)
// ---------------------------------------------------------------------------

fn is_keyword_tok(kind: TokKind) -> bool {
    matches!(
        kind,
        TokKind::KwUse
            | TokKind::KwFn
            | TokKind::KwConst
            | TokKind::KwStruct
            | TokKind::KwEnum
            | TokKind::KwFlags
            | TokKind::KwView
            | TokKind::KwPipeline
            | TokKind::KwExtern
            | TokKind::KwIf
            | TokKind::KwElse
            | TokKind::KwMatch
            | TokKind::KwLoop
            | TokKind::KwIn
            | TokKind::KwBreak
            | TokKind::KwContinue
            | TokKind::KwReturn
            | TokKind::KwDefer
            | TokKind::KwWith
            | TokKind::KwUnsafe
            | TokKind::KwOrReturn
            | TokKind::KwOrElse
            | TokKind::KwMut
            | TokKind::KwOwn
            | TokKind::KwFrom
            | TokKind::KwAs
            | TokKind::KwSet
            | TokKind::KwWhere
            | TokKind::KwSimd
            | TokKind::KwSpawn
            | TokKind::KwParallel
            | TokKind::KwPar
            | TokKind::KwProfile
            | TokKind::KwTrue
            | TokKind::KwFalse
    )
}

fn is_operator_tok(kind: TokKind) -> bool {
    matches!(
        kind,
        TokKind::Plus
            | TokKind::Minus
            | TokKind::Star
            | TokKind::Slash
            | TokKind::Percent
            | TokKind::Amp
            | TokKind::Pipe
            | TokKind::Caret
            | TokKind::Tilde
            | TokKind::Shl
            | TokKind::Shr
            | TokKind::AndAnd
            | TokKind::OrOr
            | TokKind::Bang
            | TokKind::EqEq
            | TokKind::BangEq
            | TokKind::Lt
            | TokKind::LtEq
            | TokKind::Gt
            | TokKind::GtEq
            | TokKind::Eq
            | TokKind::PlusEq
            | TokKind::MinusEq
            | TokKind::StarEq
            | TokKind::SlashEq
            | TokKind::Arrow
            | TokKind::DotDot
            | TokKind::Question
    )
}

fn get_semantic_tokens(doc: &DocAnalysis) -> JsonValue {
    let f = doc.active_file();
    let src = doc.active_src();
    let mut toks = Tokens::new();
    let mut diags = DiagBag::new();
    lex_slice(src, 0, src.len() as u32, FileId(0), 0, &mut toks, &mut diags);

    let mut data = array![];
    let mut prev_line = 0u32;
    let mut prev_col = 0u32;

    let mut prev_sig_kind = TokKind::Newline;
    let items = &toks.items;

    for (i, tok) in items.iter().enumerate() {
        if tok.end <= tok.start {
            continue;
        }
        let next_kind = items.get(i + 1).map(|t| t.kind).unwrap_or(TokKind::Eof);

        let classified: Option<(u32, u32)> = if prev_sig_kind == TokKind::Dot
            && (tok.kind == TokKind::Ident || is_keyword_tok(tok.kind))
        {
            // Member / method access after `.` (including keyword-named methods like `table.spawn(...)`).
            if next_kind == TokKind::LParen {
                Some((ST_FUNCTION, 0))
            } else {
                Some((ST_PROPERTY, 0))
            }
        } else if is_keyword_tok(tok.kind) {
            Some((ST_KEYWORD, 0))
        } else if matches!(tok.kind, TokKind::IntLit | TokKind::FloatLit) {
            Some((ST_NUMBER, 0))
        } else if tok.kind == TokKind::StrLit {
            Some((ST_STRING, 0))
        } else if is_operator_tok(tok.kind) {
            Some((ST_OPERATOR, 0))
        } else if tok.kind == TokKind::Ident {
            let word = &src[tok.start as usize..tok.end as usize];
            classify_ident_token(doc, word, tok.start, prev_sig_kind, next_kind)
        } else {
            None
        };

        if !matches!(
            tok.kind,
            TokKind::Newline | TokKind::Indent | TokKind::Dedent | TokKind::Eof
        ) {
            prev_sig_kind = tok.kind;
        }

        let Some((token_type, token_mods)) = classified else {
            continue;
        };

        let (start_line, start_col) = f.offset_to_lsp(&doc.combined_src, tok.start);
        let (end_line, end_col) = f.offset_to_lsp(&doc.combined_src, tok.end);
        // LSP semantic tokens must be single-line.
        if end_line != start_line || end_col <= start_col {
            continue;
        }
        let len = end_col - start_col;
        let delta_line = start_line.saturating_sub(prev_line);
        let delta_col = if delta_line == 0 {
            start_col.saturating_sub(prev_col)
        } else {
            start_col
        };

        let _ = data.push(delta_line);
        let _ = data.push(delta_col);
        let _ = data.push(len);
        let _ = data.push(token_type);
        let _ = data.push(token_mods);

        prev_line = start_line;
        prev_col = start_col;
    }

    object! { data: data }
}

fn classify_ident_token(
    doc: &DocAnalysis,
    word: &str,
    offset: u32,
    prev_kind: TokKind,
    next_kind: TokKind,
) -> Option<(u32, u32)> {
    // Attributes `@repr`, `@simd`, `@drop`...
    if prev_kind == TokKind::At {
        return Some((ST_KEYWORD, 0));
    }
    // Declaration headers
    match prev_kind {
        TokKind::KwStruct | TokKind::KwView => return Some((ST_STRUCT, 0)),
        TokKind::KwEnum | TokKind::KwFlags => return Some((ST_TYPE, 0)),
        TokKind::KwFn | TokKind::KwPipeline => {
            if next_kind == TokKind::Dot {
                return Some((ST_STRUCT, 0));
            }
            return Some((ST_FUNCTION, 0));
        }
        TokKind::KwConst => return Some((ST_VARIABLE, MOD_READONLY | MOD_STATIC)),
        TokKind::Dot => {
            if next_kind == TokKind::LParen {
                return Some((ST_FUNCTION, 0));
            }
            return Some((ST_PROPERTY, 0));
        }
        _ => {}
    }

    // Check enclosing function locals & parameters.
    // Do NOT attach `MOD_READONLY` to regular immutable locals/params: VS Code themes
    // (like Dark+) style `variable.readonly` as constants (dark blue) instead of normal
    // variables (light blue). Reserve `MOD_READONLY | MOD_STATIC` strictly for `const`.
    if let Some(fa) = doc.enclosing_fn(offset) {
        if let Some(local) = fa
            .typed
            .locals
            .iter()
            .rev()
            .find(|l| fa.resolve_sym(&doc.index, l.name) == word)
        {
            let kind = if local.is_param {
                ST_PARAMETER
            } else {
                ST_VARIABLE
            };
            return Some((kind, 0));
        }
    }

    // Known top-level types, constants, and functions
    if let Some(sym) = doc.index.interner.lookup(word) {
        if doc.index.consts.contains_key(&sym) {
            return Some((ST_VARIABLE, MOD_READONLY | MOD_STATIC));
        }
        if let Some(&tid) = doc.index.type_by_name.get(&sym) {
            return match &doc.index.type_meta(tid).kind {
                TypeKind::Struct(_) | TypeKind::View(_) => Some((ST_STRUCT, 0)),
                _ => Some((ST_TYPE, 0)),
            };
        }
        if doc.index.fn_by_name.contains_key(&sym) {
            return Some((ST_FUNCTION, 0));
        }
    }

    // Built-in generic containers
    if matches!(
        word,
        "Vec" | "Map" | "Table" | "Option" | "Result" | "Handle" | "Task" | "Channel" | "Ptr"
    ) {
        return Some((ST_TYPE, 0));
    }

    // Function calls or field declarations (`field: Type`)
    if next_kind == TokKind::LParen {
        return Some((ST_FUNCTION, 0));
    }
    if next_kind == TokKind::Colon {
        return Some((ST_PROPERTY, 0));
    }

    Some((ST_VARIABLE, 0))
}

// ---------------------------------------------------------------------------
// Diagnostics Formatting
// ---------------------------------------------------------------------------

fn get_diagnostics(doc: &DocAnalysis) -> JsonValue {
    let f = doc.active_file();
    let mut out = array![];
    for d in doc.diags.items() {
        // Only publish diagnostics belonging to the active document (`FileId(0)`).
        if d.span.file != FileId(0) && d.span != Span::DUMMY {
            continue;
        }
        let sev = match d.severity {
            Severity::Error => diagnostic_severity::ERROR,
            Severity::Warning => diagnostic_severity::WARNING,
        };
        let message = match d.rule {
            Some(rule) => format!("[{rule}] {}", d.message),
            None => d.message.clone(),
        };
        let range = if d.span == Span::DUMMY {
            object! {
                start: { line: 0, character: 0 },
                end: { line: 0, character: 0 },
            }
        } else {
            f.span_to_lsp_range(&doc.combined_src, d.span)
        };
        let _ = out.push(object! {
            range: range,
            severity: sev,
            source: "neoc",
            message: message,
        });
    }
    out
}

// ---------------------------------------------------------------------------
// LSP Server
// ---------------------------------------------------------------------------

pub struct LspServer<R = io::BufReader<io::Stdin>, W = io::Stdout> {
    transport: Transport<R, W>,
    documents: FxHashMap<String, String>,
    cache: FxHashMap<String, DocAnalysis>,
    workspace_root: Option<PathBuf>,
}

impl LspServer<io::BufReader<io::Stdin>, io::Stdout> {
    pub fn new() -> Self {
        Self {
            transport: Transport::new(),
            documents: FxHashMap::default(),
            cache: FxHashMap::default(),
            workspace_root: None,
        }
    }
}

impl Default for LspServer<io::BufReader<io::Stdin>, io::Stdout> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: BufRead, W: Write> LspServer<R, W> {
    pub fn with_io(reader: R, writer: W) -> Self {
        Self {
            transport: Transport::with_io(reader, writer),
            documents: FxHashMap::default(),
            cache: FxHashMap::default(),
            workspace_root: None,
        }
    }

    pub fn workspace_root(&self) -> Option<&Path> {
        self.workspace_root.as_deref()
    }

    fn set_document(&mut self, uri: &str, text: String) {
        self.documents.insert(uri.to_string(), text);
        // Invalidate cache for all open docs so cross-file edits stay fresh.
        self.cache.clear();
    }

    fn ensure_analysis(&mut self, uri: &str) -> Option<&DocAnalysis> {
        if !self.cache.contains_key(uri) {
            let text = self.documents.get(uri)?.clone();
            let analysis = analyze_document(
                uri,
                &text,
                &self.documents,
                self.workspace_root.as_deref(),
            );
            self.cache.insert(uri.to_string(), analysis);
        }
        self.cache.get(uri)
    }

    pub fn run(&mut self) -> io::Result<()> {
        while let Some(raw_msg) = self.transport.read_message()? {
            let msg = match jzon::parse(&raw_msg) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("[neoc-lsp] JSON parse error: {err}");
                    continue;
                }
            };

            let method = msg["method"].as_str().unwrap_or("");
            let id = &msg["id"];

            match method {
                "initialize" => {
                    if let Some(uri) = msg["params"]["rootUri"].as_str() {
                        self.workspace_root = uri_to_path(uri);
                    }
                    let mut token_types = array![];
                    for &t in LEGEND_TYPES {
                        let _ = token_types.push(t);
                    }
                    let mut token_modifiers = array![];
                    for &m in LEGEND_MODIFIERS {
                        let _ = token_modifiers.push(m);
                    }
                    let res = object! {
                        jsonrpc: "2.0",
                        id: id.clone(),
                        result: {
                            capabilities: {
                                textDocumentSync: 1,
                                definitionProvider: true,
                                hoverProvider: true,
                                completionProvider: {
                                    triggerCharacters: [".", ":", " "],
                                },
                                documentSymbolProvider: true,
                                semanticTokensProvider: {
                                    legend: {
                                        tokenTypes: token_types,
                                        tokenModifiers: token_modifiers,
                                    },
                                    full: true,
                                },
                            },
                            serverInfo: {
                                name: "neoc",
                                version: env!("CARGO_PKG_VERSION"),
                            },
                        },
                    };
                    self.transport.send(&res)?;
                }
                "initialized" => {}
                "textDocument/didOpen" => {
                    if let (Some(uri), Some(text)) = (
                        msg["params"]["textDocument"]["uri"].as_str(),
                        msg["params"]["textDocument"]["text"].as_str(),
                    ) {
                        self.set_document(uri, text.to_string());
                        self.publish_diagnostics(uri)?;
                    }
                }
                "textDocument/didChange" => {
                    if let Some(uri) = msg["params"]["textDocument"]["uri"].as_str() {
                        if let Some(new_text) = msg["params"]["contentChanges"][0]["text"].as_str()
                        {
                            self.set_document(uri, new_text.to_string());
                            self.publish_diagnostics(uri)?;
                        }
                    }
                }
                "textDocument/didClose" => {
                    if let Some(uri) = msg["params"]["textDocument"]["uri"].as_str() {
                        self.documents.remove(uri);
                        self.cache.remove(uri);
                        let clear = object! {
                            jsonrpc: "2.0",
                            method: "textDocument/publishDiagnostics",
                            params: {
                                uri: uri,
                                diagnostics: [],
                            },
                        };
                        self.transport.send(&clear)?;
                    }
                }
                "textDocument/hover" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let line = msg["params"]["position"]["line"].as_u32().unwrap_or(0);
                            let ch = msg["params"]["position"]["character"]
                                .as_u32()
                                .unwrap_or(0);
                            self.ensure_analysis(uri)
                                .map(|doc| get_hover(doc, line, ch))
                                .unwrap_or(JsonValue::Null)
                        }
                        None => JsonValue::Null,
                    };
                    self.send_response(id, result)?;
                }
                "textDocument/definition" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let line = msg["params"]["position"]["line"].as_u32().unwrap_or(0);
                            let ch = msg["params"]["position"]["character"]
                                .as_u32()
                                .unwrap_or(0);
                            self.ensure_analysis(uri)
                                .map(|doc| get_definition(doc, line, ch))
                                .unwrap_or(JsonValue::Null)
                        }
                        None => JsonValue::Null,
                    };
                    self.send_response(id, result)?;
                }
                "textDocument/completion" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let line = msg["params"]["position"]["line"].as_u32().unwrap_or(0);
                            let ch = msg["params"]["position"]["character"]
                                .as_u32()
                                .unwrap_or(0);
                            self.ensure_analysis(uri)
                                .map(|doc| get_completions(doc, line, ch))
                                .unwrap_or_else(|| array![])
                        }
                        None => array![],
                    };
                    self.send_response(id, result)?;
                }
                "textDocument/documentSymbol" => {
                    let result = msg["params"]["textDocument"]["uri"]
                        .as_str()
                        .and_then(|uri| self.ensure_analysis(uri).map(get_document_symbols))
                        .unwrap_or_else(|| array![]);
                    self.send_response(id, result)?;
                }
                "textDocument/semanticTokens/full" => {
                    let result = msg["params"]["textDocument"]["uri"]
                        .as_str()
                        .and_then(|uri| self.ensure_analysis(uri).map(get_semantic_tokens))
                        .unwrap_or_else(|| object! { data: [] });
                    self.send_response(id, result)?;
                }
                "shutdown" => {
                    self.send_response(id, JsonValue::Null)?;
                }
                "exit" => break,
                _ => {
                    if !id.is_null() {
                        self.send_response(id, JsonValue::Null)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn send_response(&mut self, id: &JsonValue, result: JsonValue) -> io::Result<()> {
        let res = object! {
            jsonrpc: "2.0",
            id: id.clone(),
            result: result,
        };
        self.transport.send(&res)
    }

    fn publish_diagnostics(&mut self, uri: &str) -> io::Result<()> {
        let diags = self
            .ensure_analysis(uri)
            .map(get_diagnostics)
            .unwrap_or_else(|| array![]);
        let notif = object! {
            jsonrpc: "2.0",
            method: "textDocument/publishDiagnostics",
            params: {
                uri: uri,
                diagnostics: diags,
            },
        };
        self.transport.send(&notif)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn frame(v: &JsonValue) -> String {
        let s = v.dump();
        format!("Content-Length: {}\r\n\r\n{s}", s.len())
    }

    fn run_session(reqs: &[JsonValue]) -> Vec<JsonValue> {
        let mut input = String::new();
        for r in reqs {
            input.push_str(&frame(r));
        }
        let mut out = Vec::new();
        let mut server = LspServer::with_io(Cursor::new(input.into_bytes()), &mut out);
        server.run().unwrap();

        let mut reader = Transport::with_io(Cursor::new(out), Vec::new());
        let mut responses = Vec::new();
        while let Some(raw) = reader.read_message().unwrap() {
            responses.push(jzon::parse(&raw).unwrap());
        }
        responses
    }

    #[test]
    fn lsp_initialize_diagnostics_and_symbols() {
        let valid_src = "struct Point:\n    x: i32\n    y: i32\n\nfn main() -> i32:\n    return 0\n";
        let broken_src = "fn main() -> i32:\n    return unknown_var\n";

        let responses = run_session(&[
            object! {
                jsonrpc: "2.0",
                id: 1,
                method: "initialize",
                params: { rootUri: "file:///tmp/demo" },
            },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: "file:///tmp/demo/main.neo", text: valid_src } },
            },
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/documentSymbol",
                params: { textDocument: { uri: "file:///tmp/demo/main.neo" } },
            },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didChange",
                params: {
                    textDocument: { uri: "file:///tmp/demo/main.neo" },
                    contentChanges: [{ text: broken_src }],
                },
            },
            object! {
                jsonrpc: "2.0",
                id: 3,
                method: "shutdown",
            },
            object! {
                jsonrpc: "2.0",
                method: "exit",
            },
        ]);

        assert_eq!(responses[0]["id"], 1);
        assert_eq!(responses[0]["result"]["serverInfo"]["name"], "neoc");
        assert_eq!(responses[0]["result"]["capabilities"]["hoverProvider"], true);
        assert_eq!(
            responses[0]["result"]["capabilities"]["definitionProvider"],
            true
        );

        assert_eq!(responses[1]["method"], "textDocument/publishDiagnostics");
        assert_eq!(responses[1]["params"]["diagnostics"].len(), 0);

        assert_eq!(responses[2]["id"], 2);
        assert_eq!(responses[2]["result"].len(), 2);
        assert_eq!(responses[2]["result"][0]["name"], "Point");
        assert_eq!(responses[2]["result"][0]["children"].len(), 2);
        assert_eq!(responses[2]["result"][1]["name"], "main");

        assert_eq!(responses[3]["method"], "textDocument/publishDiagnostics");
        assert!(responses[3]["params"]["diagnostics"].len() >= 1);

        assert_eq!(responses[4]["id"], 3);
        assert!(responses[4]["result"].is_null());
    }

    #[test]
    fn lsp_hover_definition_completion_and_semantic_tokens() {
        let src = "\
const SCALE: i32 = 10

struct Vec2:
    x: i32 = 0
    y: i32 = 0

enum Mode:
    Fast
    Slow(i32)

fn Vec2.sum(self: Vec2) -> i32:
    return self.x + self.y

fn helper(v: Vec2) -> i32:
    return v.sum() + SCALE

fn main() -> i32:
    mut p = Vec2(x: 3, y: 4)
    m = Mode.Fast
    return helper(p)
";
        let uri = "file:///tmp/neoc_lsp_test/app.neo";
        let responses = run_session(&[
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, text: src } },
            },
            // Hover on `p` in `return helper(p)` (line 19, col 18)
            object! {
                jsonrpc: "2.0",
                id: 10,
                method: "textDocument/hover",
                params: { textDocument: { uri: uri }, position: { line: 19, character: 18 } },
            },
            // Hover on `helper` call (line 19, col 12)
            object! {
                jsonrpc: "2.0",
                id: 11,
                method: "textDocument/hover",
                params: { textDocument: { uri: uri }, position: { line: 19, character: 12 } },
            },
            // Hover on `SCALE` (line 14, col 22)
            object! {
                jsonrpc: "2.0",
                id: 12,
                method: "textDocument/hover",
                params: { textDocument: { uri: uri }, position: { line: 14, character: 22 } },
            },
            // Go-to-definition on `helper` (line 19, col 12) -> line 13
            object! {
                jsonrpc: "2.0",
                id: 13,
                method: "textDocument/definition",
                params: { textDocument: { uri: uri }, position: { line: 19, character: 12 } },
            },
            // Go-to-definition on `p` (line 19, col 18) -> line 17
            object! {
                jsonrpc: "2.0",
                id: 14,
                method: "textDocument/definition",
                params: { textDocument: { uri: uri }, position: { line: 19, character: 18 } },
            },
            // Go-to-definition on `self.x` field (line 11, col 16) -> line 3
            object! {
                jsonrpc: "2.0",
                id: 15,
                method: "textDocument/definition",
                params: { textDocument: { uri: uri }, position: { line: 11, character: 16 } },
            },
            // Go-to-definition on `Mode.Fast` variant (line 18, col 14) -> line 7
            object! {
                jsonrpc: "2.0",
                id: 16,
                method: "textDocument/definition",
                params: { textDocument: { uri: uri }, position: { line: 18, character: 14 } },
            },
            // Semantic tokens full
            object! {
                jsonrpc: "2.0",
                id: 17,
                method: "textDocument/semanticTokens/full",
                params: { textDocument: { uri: uri } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        // Diagnostics should be clean
        assert_eq!(responses[0]["params"]["diagnostics"].len(), 0);

        // Hover on `p`: `(local) mut p: Vec2`
        let h_p = responses[1]["result"]["contents"]["value"].as_str().unwrap();
        assert!(h_p.contains("mut p: Vec2"), "got hover: {h_p}");

        // Hover on `helper`: `fn helper(v: Vec2) -> i32`
        let h_helper = responses[2]["result"]["contents"]["value"].as_str().unwrap();
        assert!(
            h_helper.contains("fn helper(v: Vec2) -> i32"),
            "got hover: {h_helper}"
        );

        // Hover on `SCALE`: `const SCALE: i32 = 10`
        let h_scale = responses[3]["result"]["contents"]["value"].as_str().unwrap();
        assert!(
            h_scale.contains("const SCALE: i32 = 10"),
            "got hover: {h_scale}"
        );

        // Definition of `helper` -> line 13
        assert_eq!(responses[4]["result"]["uri"], uri);
        assert_eq!(responses[4]["result"]["range"]["start"]["line"], 13);

        // Definition of `p` -> line 17
        assert_eq!(responses[5]["result"]["range"]["start"]["line"], 17);

        // Definition of `.x` -> line 3
        assert_eq!(responses[6]["result"]["range"]["start"]["line"], 3);

        // Definition of `Mode.Fast` -> line 7
        assert_eq!(responses[7]["result"]["range"]["start"]["line"], 7);

        // Semantic tokens: non-empty multiple of 5
        let st = &responses[8]["result"]["data"];
        assert!(st.len() >= 25 && st.len() % 5 == 0);
    }

    #[test]
    fn lsp_dot_and_type_completions_on_incomplete_lines() {
        let src = "\
struct Player:
    hp: i32 = 100
    speed: f32 = 5.0

fn Player.heal(mut self: Player, amt: i32):
    self.hp += amt

enum Status:
    Alive
    Dead

fn demo(mut pl: Player):
    pl.
    s = Status.
    mut x: 
";
        let uri = "file:///tmp/neoc_lsp_test/comp.neo";
        let responses = run_session(&[
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, text: src } },
            },
            // Dot completion on `pl.` (line 12, col 7)
            object! {
                jsonrpc: "2.0",
                id: 20,
                method: "textDocument/completion",
                params: { textDocument: { uri: uri }, position: { line: 12, character: 7 } },
            },
            // Static dot completion on `Status.` (line 13, col 15)
            object! {
                jsonrpc: "2.0",
                id: 21,
                method: "textDocument/completion",
                params: { textDocument: { uri: uri }, position: { line: 13, character: 15 } },
            },
            // Type completion after `mut x: ` (line 14, col 11)
            object! {
                jsonrpc: "2.0",
                id: 22,
                method: "textDocument/completion",
                params: { textDocument: { uri: uri }, position: { line: 14, character: 11 } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        let labels = |resp: &JsonValue| -> Vec<String> {
            resp["result"]
                .members()
                .filter_map(|m| m["label"].as_str().map(String::from))
                .collect()
        };

        let pl_items = labels(&responses[1]);
        assert!(pl_items.contains(&"hp".to_string()), "got: {pl_items:?}");
        assert!(pl_items.contains(&"speed".to_string()), "got: {pl_items:?}");
        assert!(pl_items.contains(&"heal".to_string()), "got: {pl_items:?}");

        let status_items = labels(&responses[2]);
        assert!(
            status_items.contains(&"Alive".to_string()),
            "got: {status_items:?}"
        );
        assert!(
            status_items.contains(&"Dead".to_string()),
            "got: {status_items:?}"
        );
        assert!(
            status_items.contains(&"from_int".to_string()),
            "got: {status_items:?}"
        );

        let type_items = labels(&responses[3]);
        assert!(
            type_items.contains(&"Player".to_string()),
            "got: {type_items:?}"
        );
        assert!(
            type_items.contains(&"Status".to_string()),
            "got: {type_items:?}"
        );
        assert!(
            type_items.contains(&"i32".to_string()),
            "got: {type_items:?}"
        );
        assert!(
            type_items.contains(&"Vec".to_string()),
            "got: {type_items:?}"
        );
    }

    #[test]
    fn lsp_cross_file_definition_and_hover() {
        let dir = std::env::temp_dir().join(format!("neoc_lsp_xfile_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let lib_path = dir.join("math_helpers.neo");
        let main_path = dir.join("main.neo");
        std::fs::write(
            &lib_path,
            "fn double_it(x: i32) -> i32:\n    return x * 2\n",
        )
        .unwrap();
        let main_src = "fn main() -> i32:\n    return double_it(21)\n";
        std::fs::write(&main_path, main_src).unwrap();

        let lib_uri = path_to_uri(&lib_path);
        let main_uri = path_to_uri(&main_path);

        let responses = run_session(&[
            object! {
                jsonrpc: "2.0",
                id: 1,
                method: "initialize",
                params: { rootUri: path_to_uri(&dir) },
            },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: main_uri.as_str(), text: main_src } },
            },
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/definition",
                params: { textDocument: { uri: main_uri.as_str() }, position: { line: 1, character: 14 } },
            },
            object! {
                jsonrpc: "2.0",
                id: 3,
                method: "textDocument/hover",
                params: { textDocument: { uri: main_uri.as_str() }, position: { line: 1, character: 14 } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        // Zero diagnostics (sibling `double_it` resolved cleanly!)
        assert_eq!(responses[1]["params"]["diagnostics"].len(), 0);
        // Cross-file definition points to `math_helpers.neo` line 0
        assert_eq!(responses[2]["result"]["uri"], lib_uri.as_str());
        assert_eq!(responses[2]["result"]["range"]["start"]["line"], 0);
        // Hover shows signature from `math_helpers.neo`
        let hv = responses[3]["result"]["contents"]["value"].as_str().unwrap();
        assert!(hv.contains("fn double_it(x: i32) -> i32"), "got: {hv}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn lsp_flags_view_and_set_builder_completions_and_hover() {
        let src = "\
flags Perm: u32:
    Read
    Write

view PosView:
    mut x: i32
    y: i32

fn make_box(w: i32) -> i32:
    set pad: i32 = 4
    set border: i32 = 1
    return w + pad + border

fn step(v: PosView):
    p = Perm.Read
    v.
    x = make_box(10).
";
        let uri = "file:///tmp/neoc_lsp_test/core_v1.neo";
        let responses = run_session(&[
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, text: src } },
            },
            // Hover on `Perm.Read` (line 14, col 14)
            object! {
                jsonrpc: "2.0",
                id: 30,
                method: "textDocument/hover",
                params: { textDocument: { uri: uri }, position: { line: 14, character: 14 } },
            },
            // Dot completion on `v.` (line 15, col 6)
            object! {
                jsonrpc: "2.0",
                id: 31,
                method: "textDocument/completion",
                params: { textDocument: { uri: uri }, position: { line: 15, character: 6 } },
            },
            // Set-builder dot completion on `make_box(10).` (line 16, col 21)
            object! {
                jsonrpc: "2.0",
                id: 32,
                method: "textDocument/completion",
                params: { textDocument: { uri: uri }, position: { line: 16, character: 21 } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        let h_flag = responses[1]["result"]["contents"]["value"].as_str().unwrap();
        assert!(h_flag.contains("Perm.Read"), "got: {h_flag}");

        let labels = |resp: &JsonValue| -> Vec<String> {
            resp["result"]
                .members()
                .filter_map(|m| m["label"].as_str().map(String::from))
                .collect()
        };

        let view_items = labels(&responses[2]);
        assert!(view_items.contains(&"rows".to_string()), "got: {view_items:?}");
        assert!(view_items.contains(&"x".to_string()), "got: {view_items:?}");
        assert!(view_items.contains(&"y".to_string()), "got: {view_items:?}");

        let set_items = labels(&responses[3]);
        assert!(set_items.contains(&"pad".to_string()), "got: {set_items:?}");
        assert!(set_items.contains(&"border".to_string()), "got: {set_items:?}");
    }

    #[test]
    fn lsp_examples_directory_has_zero_false_diagnostics() {
        let examples_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("examples");
        if !examples_dir.is_dir() {
            return;
        }
        let mut files: Vec<PathBuf> = std::fs::read_dir(&examples_dir)
            .unwrap()
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                let Some(name) = p.file_name().and_then(|s| s.to_str()) else {
                    return false;
                };
                (name.len() >= 3
                    && name.as_bytes()[0].is_ascii_digit()
                    && name.as_bytes()[1].is_ascii_digit()
                    && name.ends_with(".neo"))
                    || name == "data_oriented.neo"
                    || name == "table_struct_views.neo"
                    || name == "enum_field.neo"
                    || name == "error.neo"
                    || name == "window_demo.neo"
                    || name == "window_interactive.neo"
            })
            .collect();
        files.sort();
        assert!(!files.is_empty());

        for path in files {
            let text = std::fs::read_to_string(&path).unwrap();
            let uri = path_to_uri(&path);
            let responses = run_session(&[
                object! {
                    jsonrpc: "2.0",
                    method: "textDocument/didOpen",
                    params: { textDocument: { uri: uri.as_str(), text: text } },
                },
                object! { jsonrpc: "2.0", method: "exit" },
            ]);
            let diags = &responses[0]["params"]["diagnostics"];
            assert_eq!(
                diags.len(),
                0,
                "unexpected LSP diagnostics in {}: {}",
                path.display(),
                diags.dump()
            );
        }
    }

    #[test]
    fn lsp_semantic_tokens_regular_vars_not_readonly_and_ufcs_poly_math() {
        let src = "\
const LIMIT: i32 = 10

struct Enemy:
    hp: i32 = 100

fn main() -> i32:
    mut enemies = Table[Enemy]()
    h1 = enemies.spawn(Enemy(hp: 50))
    x: i32 = 4
    y = x.min(LIMIT).max(0).clamp(0, 10).abs()
    z = x.
    return y
";
        let uri = "file:///tmp/neoc_lsp_test/sem_ufcs.neo";
        let responses = run_session(&[
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, text: src } },
            },
            object! {
                jsonrpc: "2.0",
                id: 40,
                method: "textDocument/semanticTokens/full",
                params: { textDocument: { uri: uri } },
            },
            // Hover on `.min` (line 9, col 11)
            object! {
                jsonrpc: "2.0",
                id: 41,
                method: "textDocument/hover",
                params: { textDocument: { uri: uri }, position: { line: 9, character: 11 } },
            },
            // Dot completion on `x.` (line 10, col 10)
            object! {
                jsonrpc: "2.0",
                id: 42,
                method: "textDocument/completion",
                params: { textDocument: { uri: uri }, position: { line: 10, character: 10 } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        // Decode semantic tokens into `(line, col, len, kind, mods)`
        let data: Vec<u32> = responses[1]["result"]["data"]
            .members()
            .map(|v| v.as_u32().unwrap())
            .collect();
        let mut decoded = Vec::new();
        let (mut l, mut c) = (0u32, 0u32);
        for chunk in data.chunks_exact(5) {
            l += chunk[0];
            c = if chunk[0] == 0 { c + chunk[1] } else { chunk[1] };
            decoded.push((l, c, chunk[2], chunk[3], chunk[4]));
        }

        // `LIMIT` on line 0 col 6 -> ST_VARIABLE + MOD_READONLY | MOD_STATIC
        let limit_tok = decoded.iter().find(|t| t.0 == 0 && t.1 == 6).unwrap();
        assert_eq!((limit_tok.3, limit_tok.4), (ST_VARIABLE, MOD_READONLY | MOD_STATIC));

        // `h1` on line 7 col 4 -> ST_VARIABLE with modifiers == 0 (NOT readonly constant!)
        let h1_tok = decoded.iter().find(|t| t.0 == 7 && t.1 == 4).unwrap();
        assert_eq!((h1_tok.3, h1_tok.4), (ST_VARIABLE, 0));

        // `spawn` on line 7 col 17 (`enemies.spawn(`) -> ST_FUNCTION (NOT keyword!)
        let spawn_tok = decoded.iter().find(|t| t.0 == 7 && t.1 == 17).unwrap();
        assert_eq!((spawn_tok.3, spawn_tok.4), (ST_FUNCTION, 0));

        // Hover on `x.min(...)` shows `fn min(a: i32, b: i32) -> i32`
        let h_min = responses[2]["result"]["contents"]["value"].as_str().unwrap();
        assert!(h_min.contains("fn min(a: i32, b: i32) -> i32"), "got: {h_min}");

        // Dot completion on numeric `x.` offers `min`, `max`, `clamp`, `abs`
        let labels: Vec<String> = responses[3]["result"]
            .members()
            .filter_map(|m| m["label"].as_str().map(String::from))
            .collect();
        for expected in ["min", "max", "clamp", "abs"] {
            assert!(
                labels.contains(&expected.to_string()),
                "missing `{expected}` in {labels:?}"
            );
        }
    }
}
