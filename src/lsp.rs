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
//! - Single-file & cross-file find-all-references (`textDocument/references`)
//! - Single-file & cross-file rename (`textDocument/prepareRename`, `textDocument/rename`)
//! - Context-aware completion (`textDocument/completion`: dot/member, type, and scope)
//! - Hierarchical document symbols (`textDocument/documentSymbol`)
//! - Semantic highlighting (`textDocument/semanticTokens/full`)

use crate::ast::*;
use crate::config::{CompileOptions, CompileProfile, TargetArch};
use crate::inspect::{
    FnLoweringReport, InspectScratch, check_typed_fn_contracts, format_hover_call_site,
    format_hover_expr_insns, format_hover_fn_budget, format_hover_local_reg,
    format_hover_simd_loop, inspect_typed_fn, origin_badge, profile_label, struct_padding_bytes,
    target_label, view_rw_masks,
};
use crate::ir::IrFunc;
use crate::link::{IsaClass, OriginTag};
use crate::lexer::{TokKind, Tokens, lex_slice};
use crate::parser::{ParserScratch, parse_body_with_scratch, scan_top_level};
use crate::runtime::RuntimeFn;
use crate::sema::{
    AsciiOp, AtomicOp, BitOp, ColMaskOp, ColReduceOp, ConstVal, FnId,
    FnSig, GpuBufferOp, GpuIntrinsicOp, GpuPtrOp, GpuSliceOp, GpuTexOp, LocalId, LocalInfo, MapOp,
    MaskOp, PolyMathOp, ProgramIndex, RegionOp, ResolvedCall, ResolvedField, RingOp, SemaScratch,
    SimdMethodOp, SliceOp, StrOp, StringOp, TableOp, TripleOp, TypeId, TypeKind, TypedBody, VecOp,
    check_body_with_scratch, collect_used_fns, emit_unused_fn_warnings, has_unused_fn_entry,
    is_unused_fn_candidate,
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
    "readonly",    // bit 0 (1)
    "static",      // bit 1 (2)
    "controlFlow", // bit 2 (4)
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
const MOD_CONTROL_FLOW: u32 = 1 << 2;

pub fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let stripped = uri.strip_prefix("file://")?;
    let stripped = stripped.split(['?', '#']).next().unwrap_or(stripped);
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

    fn offset_to_line(&self, global_offset: u32) -> u32 {
        let local_len = self.end_offset - self.base_offset;
        let local = global_offset.saturating_sub(self.base_offset).min(local_len);
        match self.line_starts.binary_search(&local) {
            Ok(i) => i as u32,
            Err(i) => i.saturating_sub(1) as u32,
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
    parsed: ParsedBody,
    has_errors: bool,
    ast: AstArena,
    typed: TypedBody,
    local_syms: FxHashMap<SymId, String>,
}

struct FnSymView<'a> {
    index: &'a ProgramIndex,
    local_syms: &'a FxHashMap<SymId, String>,
}

impl crate::span::SymInterner for FnSymView<'_> {
    fn intern_sym(&mut self, _s: &str) -> SymId {
        SymId(0)
    }
    fn resolve_sym(&self, id: SymId) -> &str {
        if (id.0 as usize) < self.index.interner.len() {
            self.index.interner.resolve(id)
        } else {
            self.local_syms.get(&id).map(String::as_str).unwrap_or("")
        }
    }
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
    fn_analyses: Vec<FnAnalysis>,
    inline_irs: Vec<Option<IrFunc>>,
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
            StmtKind::LoopFor {
                var, extra_vars, ..
            } => {
                record(*var);
                for &v in &ast.loop_vars
                    [extra_vars.start as usize..(extra_vars.start + extra_vars.len) as usize]
                {
                    record(v);
                }
            }
            StmtKind::ParLoop { index_var, var, .. } => {
                if let Some(iv) = index_var {
                    record(*iv);
                }
                record(*var);
            }
            StmtKind::With { alias: Some(a), .. } => record(*a),
            StmtKind::StructDestruct {
                pkg_alias,
                struct_name,
                ..
            } => {
                if let Some(pkg) = pkg_alias {
                    record(*pkg);
                }
                record(*struct_name);
            }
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
    for st in &ast.struct_targets {
        record(st.field);
        if !st.is_wildcard {
            record(st.binding);
        }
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
            TypeRefKind::ConstInt(_) => {}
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
            TypeRefKind::FnPtr { params, ret, .. } => {
                for (_, p) in params {
                    walk_tr(p, record);
                }
                if let Some(r) = ret {
                    walk_tr(r, record);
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
    static STD_BASES: std::sync::OnceLock<Vec<PathBuf>> = std::sync::OnceLock::new();
    let std_bases = STD_BASES.get_or_init(|| {
        let mut v = Vec::new();
        if let Some(std_dir) = std::env::var_os("NEOC_STD_DIR") {
            let p = PathBuf::from(std_dir);
            if p.is_dir() {
                v.push(p);
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            let mut dir_opt = exe.parent();
            for _ in 0..8 {
                if let Some(d) = dir_opt {
                    let p = d.join("std");
                    if p.is_dir() {
                        v.push(p);
                    }
                    dir_opt = d.parent();
                } else {
                    break;
                }
            }
        }
        if let Some(manifest_dir) = option_env!("CARGO_MANIFEST_DIR") {
            let p = Path::new(manifest_dir).join("std");
            if p.is_dir() {
                v.push(p);
            }
        }
        v
    });
    bases.extend(std_bases.iter().cloned());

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
    workspace_idents: Option<&mut WorkspaceIdentCache>,
    opts: CompileOptions,
    body_filter: Option<&str>,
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

    // Append sibling & imported files to `combined_src` and scan their top-level items,
    // following transitive `use` imports.
    // Place imported items BEFORE `active_items` when registering so declarations in
    // the active file (`FileId(0)`) always take precedence if names ever collide.
    let mut items: Vec<TopItem> = Vec::new();
    let mut idx = 0;
    while idx < extra_paths.len() {
        let path = extra_paths[idx].clone();
        idx += 1;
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
        let path_dir = path.parent();
        for item in &extra_items {
            if let TopItem::Use(u) = item {
                let segs: Vec<String> = u
                    .path
                    .iter()
                    .map(|&s| interner.resolve(s).to_string())
                    .collect();
                for p in find_use_files(&segs, path_dir, workspace_root) {
                    let canon = p.canonicalize().unwrap_or_else(|_| p.clone());
                    if visited_paths.insert(canon) {
                        extra_paths.push(p);
                    }
                }
            }
        }
        items.extend(extra_items);
    }
    items.extend(active_items);

    let mut index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    index.std_files = files.iter().map(|f| f.uri.contains("/std/")).collect();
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

    let mut inline_irs: Vec<Option<IrFunc>> = Vec::new();
    let mut inspect_scratch: Option<InspectScratch> = None;
    let mut used_fns = if body_filter.is_none() {
        vec![false; index.fns.len()]
    } else {
        Vec::new()
    };
    for (fi, sig) in index.fns.iter().enumerate() {
        if sig.is_extern || sig.header_span.file != FileId(0) {
            continue;
        }
        if let Some(filter_name) = body_filter {
            let bstart = (sig.body_span.start as usize).min(combined_src.len());
            let bend = (sig.body_span.end as usize).min(combined_src.len());
            if bstart >= bend || !src_contains_ident(&combined_src[bstart..bend], filter_name) {
                continue;
            }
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
        if body_filter.is_none() {
            collect_used_fns(&typed, &mut used_fns);
        }
        let had_fn_err = fn_diags.has_errors() || sema_diags.has_errors();
        if fn_diags.has_errors() {
            diags.extend(fn_diags);
        } else {
            diags.extend(fn_diags);
            diags.extend(sema_diags);
        }
        if body_filter.is_none()
            && !had_fn_err
            && (sig.contracts.needs_inspect() || !ast.loop_requirements.is_empty())
        {
            let mut c_opts = opts;
            c_opts.aot = true;
            let sc = inspect_scratch.get_or_insert_with(InspectScratch::default);
            check_typed_fn_contracts(
                &combined_src,
                &index,
                &local_interner,
                fid,
                &ast,
                parsed,
                &mut typed,
                c_opts,
                &mut inline_irs,
                sc,
                &mut diags,
            );
        }

        let local_syms = collect_local_syms(&ast, &typed, base_len, &local_interner);
        fn_analyses.push(FnAnalysis {
            fid,
            parsed,
            has_errors: had_fn_err,
            ast,
            typed,
            local_syms,
        });
    }
    if body_filter.is_none()
        && !diags.has_errors()
        && !index.is_std_file(FileId(0))
        && has_unused_fn_entry(&index, Some(FileId(0)))
    {
        let mut remaining: FxHashMap<&str, Vec<usize>> = FxHashMap::default();
        for (fi, sig) in index.fns.iter().enumerate() {
            if !used_fns[fi] && is_unused_fn_candidate(&index, sig, Some(FileId(0))) {
                remaining
                    .entry(index.interner.resolve(sig.name))
                    .or_default()
                    .push(fi);
            }
        }

        if !remaining.is_empty() {
            // 1. Single-pass identifier scan over already-loaded non-std files (`FileId(1..)`).
            for i in 1..files.len() {
                if index.is_std_file(FileId(i as u32)) {
                    continue;
                }
                let start = (files[i].base_offset as usize).min(combined_src.len());
                let end = (files[i].end_offset as usize).min(combined_src.len());
                if start < end {
                    mark_idents_in_src(&combined_src[start..end], &mut remaining, &mut used_fns);
                    if remaining.is_empty() {
                        break;
                    }
                }
            }

            // 2. Remaining open documents (not already in `files`).
            if !remaining.is_empty() {
                let mut scanned_uris: FxHashSet<&str> =
                    files.iter().map(|f| f.uri.as_str()).collect();
                for (doc_uri, content) in open_docs {
                    if !doc_uri.contains("/std/") && scanned_uris.insert(doc_uri.as_str()) {
                        mark_idents_in_src(content, &mut remaining, &mut used_fns);
                        if remaining.is_empty() {
                            break;
                        }
                    }
                }

                // 3. Cached workspace identifier lookup for remaining unopened `.neo` files.
                if !remaining.is_empty() {
                    if let (Some(ws), Some(cache)) = (workspace_root, workspace_idents) {
                        cache.mark_used(
                            ws,
                            &visited_paths,
                            &scanned_uris,
                            &mut remaining,
                            &mut used_fns,
                        );
                    }
                }
            }
        }
        emit_unused_fn_warnings(&index, |i| used_fns[i], Some(FileId(0)), &mut diags);
    }

    DocAnalysis {
        combined_src,
        files,
        items,
        index,
        diags,
        fn_analyses,
        inline_irs,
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
    index.format_type(typed, tid)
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
    let kw = if sig.is_extern { "extern fn" } else { "fn" };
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
            let total_pad = struct_padding_bytes(index, sm, meta.size);
            let cache_lines = (meta.size as f64) / 64.0;
            let mut md = format!(
                "```neolang\n{}\n```\n*Size: {} bytes ({:.2} cache lines), Align: {} bytes, Padding: {} bytes ({})*",
                lines.join("\n"),
                meta.size,
                cache_lines,
                meta.align,
                total_pad,
                copy_tag
            );
            if sm.is_simd {
                let sse = (meta.size + 15) / 16;
                let avx2 = (meta.size + 31) / 32;
                let avx512 = (meta.size + 63) / 64;
                md.push_str(&format!(
                    "\n*`@simd` ({} lanes): SSE/NEON {sse} reg, AVX2 {avx2} reg, AVX-512 {avx512} reg*",
                    sm.simd_lanes
                ));
            }
            md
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
            let (read_mask, write_mask) = view_rw_masks(vm);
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
            let abi_bytes = 8 + vm.columns.len() * 8;
            format!(
                "```neolang\n{}\n```\n*ABI: {} bytes (`{{ count: u32, ptrs: [*void; {}] }}`) · `read=0x{:016x}` `write=0x{:016x}`*",
                lines.join("\n"),
                abi_bytes,
                vm.columns.len(),
                read_mask,
                write_mask
            )
        }
        TypeKind::Table(tm) => {
            let mut bytes_per_row = 0u32;
            let mut lines = vec![format!("Table[{}]:", format_type(index, None, tm.row_ty))];
            for (ci, c) in tm.cols.iter().enumerate() {
                bytes_per_row += c.elem_size;
                let path: Vec<&str> = c
                    .path
                    .iter()
                    .map(|&s| index.interner.resolve(s))
                    .collect();
                lines.push(format!(
                    "    bit {ci:<2} {}: {}  # {} B",
                    path.join("."),
                    format_type(index, None, c.ty),
                    c.elem_size
                ));
            }
            format!(
                "```neolang\n{}\n```\n*Columns: {}/64 bits · {} B/row · 64 B SIMD-padded*",
                lines.join("\n"),
                tm.cols.len(),
                bytes_per_row
            )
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
        "print" => "```neolang\nfn print(args...)\n```\n*(builtin)* Formats and prints arguments to stdout followed by a newline.",
        "write" => "```neolang\nfn write(args...)\n```\n*(builtin)* Formats and writes arguments to stdout without a trailing newline.",
        "format" => "```neolang\nfn format(template: str, args...) -> String\n```\n*(builtin)* Formats `template` with `args` into a newly allocated owned `String`.",
        "debug" => "```neolang\nfn debug(val: T) -> T\n```\n*(builtin)* Prints the debug representation of `val` and returns it (also callable via UFCS `x.debug()`).",
        "assert" => "```neolang\nfn assert(cond: bool, msg...)\n```\n*(builtin)* Traps if `cond` is false, printing comparison values on failure.",
        "static_assert" => "```neolang\ncomptime fn static_assert(cond: bool, msg?)\n```\n*(builtin)* Fails compilation if `cond` evaluates to false at compile time.",
        "as_bytes" => "```neolang\nfn as_bytes(val: T) -> [u8]\n```\n*(builtin)* Returns a zero-copy read-only byte slice viewing a POD value.",
        "select" => "```neolang\nfn select(cond: bool, a: T, b: T) -> T\n```\n*(builtin)* Returns `a` if `cond` is true, otherwise `b`, evaluated inline.",
        "splat" => "```neolang\nfn splat(val: T) -> [T, N]\n```\n*(builtin)* Creates a fixed-size array with every element set to `val`.",
        "uninit" => "```neolang\nunsafe fn uninit() -> T\n```\n*(builtin)* Allocates uninitialized storage for a `Copy` type without zeroing.",
        "reinterpret" => "```neolang\nfn reinterpret[T](val) -> T\n```\n*(builtin)* Reinterprets the raw bits of an equal-sized numeric scalar or SIMD value as type `T`.",
        "simd_movemask" => "```neolang\nfn simd_movemask(v: Simd) -> u32\n```\n*(builtin)* Extracts the sign bit (MSB) of each lane of a `@simd` value into a `u32` bitmask.",
        "simd_stream_fence" => "```neolang\nfn simd_stream_fence()\n```\n*(builtin)* Emits a store fence for prior `@stream(unfenced)` streaming stores (`sfence` on x86-64, no-op on AArch64).",
        "ctz" => "```neolang\nfn ctz(x: Int) -> u32\n```\n*(builtin)* Counts trailing zero bits in `x` (returns bit-width for `0`).",
        "clz" => "```neolang\nfn clz(x: Int) -> u32\n```\n*(builtin)* Counts leading zero bits in `x` (returns bit-width for `0`).",
        "popcnt" => "```neolang\nfn popcnt(x: Int) -> u32\n```\n*(builtin)* Counts the number of set (`1`) bits in `x`.",
        "slice_from_raw_parts" => "```neolang\nunsafe fn slice_from_raw_parts(ptr: Ptr[T], len: u64) -> [T]\n```\n*(builtin)* Creates a read-only slice of `len` elements starting at raw pointer `ptr`.",
        "slice_from_raw_parts_mut" => "```neolang\nunsafe fn slice_from_raw_parts_mut(ptr: Ptr[T], len: u64) -> mut [T]\n```\n*(builtin)* Creates a mutable slice of `len` elements starting at raw pointer `ptr`.",
        "String" => "```neolang\nString\n```\n*(builtin)* Owned, growable heap-allocated UTF-8 string (`with_capacity`, `from`, `from_utf8`, `push_str`, `push_fmt`, `as_str`).",
        "Vec" => "```neolang\nVec[T]\n```\n*(builtin)* Owned, dynamically resizable contiguous array (`push`, `pop`, `insert`, `remove`, `len`, `clear`, `reserve`, `resize`, `as_mut_slice`).",
        "Map" => "```neolang\nMap[K, V]\n```\n*(builtin)* Owned hash map (`insert`, `get`, `contains`, `remove`, `len`).",
        "Table" => "```neolang\nTable[T]\n```\n*(builtin)* Owned 64B-aligned SIMD-padded SoA table (`push`, `spawn`, `destroy`, `get`, `set`, `row`, `row_assert`, `clear`, `reserve`, `append`, `count`, `rows`).",
        "RowId" => "```neolang\nRowId[T]\n```\n*(builtin)* Zero-cost, lexically scoped verified row index into a `Table[T]` for bounds-check-free column access.",
        "Soa" => "```neolang\nSoa[T, N]\n```\n*(builtin)* Register-resident Structure-of-Arrays block of `N` structs (`Soa[T, N].load(slice)`, `block.store(mut_slice)`).",
        "Mask" => "```neolang\nMask[N]\n```\n*(builtin)* `N`-lane SIMD predicate mask (`select`, `bits`, `any`, `all`, `count`, `indices`).",
        "Region" => "```neolang\nRegion(cap_bytes: u64)\n```\n*(builtin)* Linear bump allocator arena with `checkpoint()`, `format()`, and `with` scope rollback.",
        "Option" => "```neolang\nOption[T]\n```\n*(builtin)* Optional value: `Some(val)` or `None` (also `Option.Some` / `Option.None`). Supports `?`, `or`, and `is`.",
        "Result" => "```neolang\nResult[T, E]\n```\n*(builtin)* Fallible result: `Ok(val)` or `Err(err)` (also `Result.Ok` / `Result.Err`). Supports `?`, `or`, and `is`.",
        "Handle" => "```neolang\nHandle[T]\n```\n*(builtin)* Generational slot-map handle referencing a row inside a `Table[T]`.",
        "Task" => "```neolang\nTask[T]\n```\n*(builtin)* Asynchronous task returned by `spawn`; await with `.join()`, poll with `.try_take()`, or cancel with `.cancel()`.",
        "Atomic" => "```neolang\nAtomic[T](init)\n```\n*(builtin)* Lock-free scalar atomic (`i32`, `i64`, `u32`, `u64`, `f32`, `f64`, `bool`) with explicit `Ordering`, `.share()`, and `wait`/`notify_*` on `Atomic[u32]`.",
        "Ordering" => "```neolang\nOrdering.{Relaxed | Acquire | Release | AcqRel | SeqCst}\n```\n*(builtin)* Explicit atomic memory ordering.",
        "RingBuffer" => "```neolang\n(tx, rx) = RingBuffer[T](cap: u64)\n```\n*(builtin)* Cache-line-padded bounded lock-free SPSC ring buffer returning `(RingTx[T], RingRx[T])`.",
        "RingTx" => "```neolang\nRingTx[T]\n```\n*(builtin)* Affine producer endpoint of a `RingBuffer[T]` (`write_slice`, `commit`, `available_write`, `capacity`).",
        "RingRx" => "```neolang\nRingRx[T]\n```\n*(builtin)* Affine consumer endpoint of a `RingBuffer[T]` (`read_slice`, `consume`, `available_read`, `capacity`).",
        "TripleBuffer" => "```neolang\n(writer, reader) = TripleBuffer[Vec[T] | Table[T]]()\n```\n*(builtin)* Wait-free triple-buffered container swap returning `(TripleWriter[C], TripleReader[C])`.",
        "TripleWriter" => "```neolang\nTripleWriter[C]\n```\n*(builtin)* Affine producer endpoint of a `TripleBuffer[C]` (`back`, `publish`).",
        "TripleReader" => "```neolang\nTripleReader[C]\n```\n*(builtin)* Affine consumer endpoint of a `TripleBuffer[C]` (`front`, `swap`).",
        "Ptr" => "```neolang\nPtr[T]\n```\n*(builtin)* Raw pointer type for C-ABI FFI (`--profile=native` + `unsafe:` blocks).",
        "sin" => "```neolang\nfn sin(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the sine of `x` in radians.",
        "cos" => "```neolang\nfn cos(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the cosine of `x` in radians.",
        "tan" => "```neolang\nfn tan(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the tangent of `x` in radians.",
        "asin" => "```neolang\nfn asin(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the arcsine of `x` in radians.",
        "acos" => "```neolang\nfn acos(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the arccosine of `x` in radians.",
        "atan" => "```neolang\nfn atan(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the arctangent of `x` in radians.",
        "atan2" => "```neolang\nfn atan2(y: f64 | f32, x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the four-quadrant arctangent of `y / x` in radians.",
        "sqrt" => "```neolang\nfn sqrt(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the square root of `x`.",
        "pow" => "```neolang\nfn pow(base: f64 | f32, exp: f64 | f32) -> f64 | f32\n```\n*(builtin)* Raises `base` to the power `exp`.",
        "floor" => "```neolang\nfn floor(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Rounds `x` down to the nearest integer value.",
        "ceil" => "```neolang\nfn ceil(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Rounds `x` up to the nearest integer value.",
        "round" => "```neolang\nfn round(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Rounds `x` to the nearest integer value.",
        "trunc" => "```neolang\nfn trunc(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Truncates the fractional part of `x` toward zero.",
        "exp" => "```neolang\nfn exp(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes `e^x`.",
        "log" => "```neolang\nfn log(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the natural logarithm `ln(x)`.",
        "log10" => "```neolang\nfn log10(x: f64 | f32) -> f64 | f32\n```\n*(builtin)* Computes the base-10 logarithm `log10(x)`.",
        "abs" => "```neolang\nfn abs(x: T) -> T\n```\n*(builtin)* Returns the absolute value of `x`.",
        "min" => "```neolang\nfn min(a: T, b: T) -> T\n```\n*(builtin)* Returns the smaller of `a` and `b`.",
        "max" => "```neolang\nfn max(a: T, b: T) -> T\n```\n*(builtin)* Returns the larger of `a` and `b`.",
        "clamp" => "```neolang\nfn clamp(x: T, lo: T, hi: T) -> T\n```\n*(builtin)* Clamps `x` to the inclusive range `[lo, hi]`.",
        "fma" => "```neolang\nfn fma(a: T, b: T, c: T) -> T\n```\n*(builtin)* Computes fused multiply-add `a * b + c`.",
        "lerp" => "```neolang\nfn lerp(a: T, b: T, t: T) -> T\n```\n*(builtin)* Linearly interpolates between `a` and `b` by factor `t`.",
        "sign" => "```neolang\nfn sign(x: T) -> T\n```\n*(builtin)* Returns `-1`, `0`, or `1` matching the sign of `x`.",
        "sincos" => "```neolang\nfn sincos(x: f64 | f32) -> (f64 | f32, f64 | f32)\n```\n*(builtin)* Computes `(sin(x), cos(x))` simultaneously.",
        "clock_cycles" => "```neolang\nfn clock_cycles() -> u64\n```\n*(builtin)* Reads the hardware CPU cycle counter.",
        "clock_nanos" => "```neolang\nfn clock_nanos() -> u64\n```\n*(builtin)* Reads the monotonic clock in nanoseconds.",
        "clock_seconds" => "```neolang\nfn clock_seconds() -> f64\n```\n*(builtin)* Reads the monotonic clock in seconds.",
        "clock_frequency" => "```neolang\nfn clock_frequency() -> u64\n```\n*(builtin)* Returns the hardware cycle counter frequency in Hz.",
        "timer_overhead" => "```neolang\nfn timer_overhead() -> u64\n```\n*(builtin)* Returns the measured cycle overhead of reading `clock_cycles()`.",
        "size_of" => "```neolang\ncomptime fn size_of(T) -> u64\n```\n*(builtin)* Compile-time size of type `T` in bytes.",
        "align_of" => "```neolang\ncomptime fn align_of(T) -> u64\n```\n*(builtin)* Compile-time alignment of type `T` in bytes.",
        "type_id" => "```neolang\ncomptime fn type_id(T) -> u32\n```\n*(builtin)* Compile-time numeric ID of type `T`.",
        "simd_lanes" => "```neolang\ncomptime fn simd_lanes(T) -> u32\n```\n*(builtin)* Compile-time lane count of `@simd` type `T`.",
        "simd_registers" => "```neolang\ncomptime fn simd_registers(T) -> u32\n```\n*(builtin)* Compile-time SIMD register count needed for `@simd` type `T`.",
        "field_count" => "```neolang\ncomptime fn field_count(T) -> u64\n```\n*(builtin)* Compile-time number of fields in struct `T`.",
        "field_offset" => "```neolang\ncomptime fn field_offset(T, idx: u64) -> u64\n```\n*(builtin)* Compile-time byte offset of field `idx` in struct `T`.",
        "field_name" => "```neolang\ncomptime fn field_name(T, idx: u64) -> str\n```\n*(builtin)* Compile-time name of field `idx` in struct `T`.",
        "column_count" => "```neolang\ncomptime fn column_count(T) -> u64\n```\n*(builtin)* Compile-time number of flattened SoA columns in struct or `Table` type `T`.",
        "column_name" => "```neolang\ncomptime fn column_name(T, idx: u64) -> str\n```\n*(builtin)* Compile-time name of flattened SoA column `idx` in struct or `Table` type `T`.",
        "variant_count" => "```neolang\ncomptime fn variant_count(T) -> u64\n```\n*(builtin)* Compile-time number of variants in enum or flags type `T`.",
        "variant_value" => "```neolang\ncomptime fn variant_value(T, idx: u64) -> u64\n```\n*(builtin)* Compile-time discriminant or bit value of variant `idx` in enum or flags type `T`.",
        "variant_name" => "```neolang\ncomptime fn variant_name(T, idx: u64) -> str\n```\n*(builtin)* Compile-time name of variant `idx` in enum or flags type `T`.",
        "type_name" => "```neolang\ncomptime fn type_name(T) -> str\n```\n*(builtin)* Compile-time name of type `T`.",
        _ => return None,
    };
    Some(doc)
}

fn format_runtime_fn(rf: RuntimeFn) -> String {
    let name = match rf {
        RuntimeFn::MathSin => "sin",
        RuntimeFn::MathCos => "cos",
        RuntimeFn::MathTan => "tan",
        RuntimeFn::MathAsin => "asin",
        RuntimeFn::MathAcos => "acos",
        RuntimeFn::MathAtan => "atan",
        RuntimeFn::MathAtan2 => "atan2",
        RuntimeFn::MathSqrt => "sqrt",
        RuntimeFn::MathPow => "pow",
        RuntimeFn::MathFloor => "floor",
        RuntimeFn::MathCeil => "ceil",
        RuntimeFn::MathRound => "round",
        RuntimeFn::MathTrunc => "trunc",
        RuntimeFn::MathExp => "exp",
        RuntimeFn::MathLog => "log",
        RuntimeFn::MathLog10 => "log10",
        RuntimeFn::ClockCycles => "clock_cycles",
        RuntimeFn::ClockNanos => "clock_nanos",
        RuntimeFn::ClockSeconds => "clock_seconds",
        RuntimeFn::ClockFrequency => "clock_frequency",
        RuntimeFn::TimerOverhead => "timer_overhead",
        _ => return format!("```neolang\n(builtin) {:?}\n```\n*(builtin)* Runtime intrinsic.", rf),
    };
    builtin_hover(name)
        .map(String::from)
        .unwrap_or_else(|| format!("```neolang\n(builtin) {:?}\n```\n*(builtin)* Runtime intrinsic.", rf))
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
        TypeRefKind::FnPtr { params, ret, .. } => {
            for (_, p) in params {
                if let Some(found) = find_type_ref_at(p, offset) {
                    return Some(found);
                }
            }
            if let Some(r) = ret {
                if let Some(found) = find_type_ref_at(r, offset) {
                    return Some(found);
                }
            }
            Some(tr)
        }
        TypeRefKind::Named(_) | TypeRefKind::Qualified(_, _) | TypeRefKind::ConstInt(_) => Some(tr),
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
        ResolvedCall::SetSpreadOverride {
            root_fn,
            spread_alias,
            spread_struct,
            ..
        } => {
            let sig = &index.fns[root_fn.0 as usize];
            Some(format!(
                "```neolang\n(set spread) {}: {}\n```\nSpread builder parameter on `{}`",
                index.interner.resolve(spread_alias),
                format_type(index, Some(typed), spread_struct),
                index.interner.resolve(sig.name)
            ))
        }
        ResolvedCall::StructInit(tid)
        | ResolvedCall::DistinctInit(tid)
        | ResolvedCall::SimdSplat(tid) => {
            Some(format_type_hover(index, tid))
        }
        ResolvedCall::SimdLoad(tid) => {
            let st = format_type(index, Some(typed), tid);
            Some(format!(
                "```neolang\nfn {st}.load(src: [Scalar]) -> {st}\n```\n*(builtin)* Loads lanes from a slice or array into a `@simd` value."
            ))
        }
        ResolvedCall::ArrayAsSlice { elem_ty, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(format!(
                "```neolang\nfn as_mut_slice(mut self) -> mut [{et}]\n```\n*(builtin)* Borrows the fixed-size array as a contiguous mutable slice."
            ))
        }
        ResolvedCall::ArrayLen(n) => Some(format!(
            "```neolang\nfn len(self) -> u64  // = {n}\n```\n*(builtin)* Returns the fixed compile-time element count (`{n}`)."
        )),
        ResolvedCall::ArraySplat(arr_ty) => Some(format!(
            "```neolang\nfn splat(val) -> {}\n```\n*(builtin)* Creates a fixed-size array with every element set to `val`.",
            format_type(index, Some(typed), arr_ty)
        )),
        ResolvedCall::Uninit(ty) => Some(format!(
            "```neolang\nunsafe fn uninit() -> {}\n```\n*(builtin)* Allocates uninitialized storage for a `Copy` type without zeroing.",
            format_type(index, Some(typed), ty)
        )),
        ResolvedCall::SimdMoveMask(vty) => Some(format!(
            "```neolang\nfn simd_movemask(v: {}) -> u32\n```\n*(builtin)* Extracts the sign bit (MSB) of each lane of a `@simd` value into a `u32` bitmask.",
            format_type(index, Some(typed), vty)
        )),
        ResolvedCall::SimdStreamFence => Some(
            "```neolang\nfn simd_stream_fence()\n```\n*(builtin)* Emits a store fence for prior `@stream(unfenced)` non-temporal streaming stores (`sfence` on x86-64, no-op on AArch64)."
                .into(),
        ),
        ResolvedCall::BitIntrinsic { op, arg_ty, .. } => {
            let (name, desc) = match op {
                BitOp::Ctz => ("ctz", "Counts trailing zero bits (returns bit-width for `0`)."),
                BitOp::Clz => ("clz", "Counts leading zero bits (returns bit-width for `0`)."),
                BitOp::Popcnt => ("popcnt", "Counts the number of set (`1`) bits."),
            };
            Some(format!(
                "```neolang\nfn {name}(x: {}) -> u32\n```\n*(builtin)* {desc}",
                format_type(index, Some(typed), arg_ty)
            ))
        }
        ResolvedCall::Reinterpret => Some(
            "```neolang\nfn reinterpret[T](value) -> T\n```\n*(builtin)* Preserves the raw bits of an equal-sized numeric scalar or SIMD value without numeric conversion.".into(),
        ),
        ResolvedCall::SliceFromRawParts { is_mut } => Some(if is_mut {
            "```neolang\nunsafe fn slice_from_raw_parts_mut(ptr: Ptr[T], len: u64) -> mut [T]\n```\n*(builtin)* Creates a mutable slice of `len` elements starting at raw pointer `ptr`.".into()
        } else {
            "```neolang\nunsafe fn slice_from_raw_parts(ptr: Ptr[T], len: u64) -> [T]\n```\n*(builtin)* Creates a read-only slice of `len` elements starting at raw pointer `ptr`.".into()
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
                "```neolang\nfn {ename}.from_int(val: i64) -> Option[{ename}]\n```\n*(builtin)* Converts an integer discriminant to `Option.Some(variant)`, or `Option.None` if invalid."
            ))
        }
        ResolvedCall::ContainerInit(tid) => {
            let desc = match typed.type_meta(index, tid).kind {
                TypeKind::Vec(_) => "Creates an empty heap-allocated `Vec`.",
                TypeKind::Map(_, _) => "Creates an empty heap-allocated `Map`.",
                TypeKind::Table(_) => "Creates an empty 64B-aligned SoA `Table`.",
                TypeKind::Region => "Allocates a linear bump-allocator `Region` of `cap` bytes.",
                TypeKind::Atomic(_) => "Creates a lock-free `Atomic` initialized with the given value.",
                _ => "Constructs a built-in container.",
            };
            Some(format!(
                "```neolang\n{}\n```\n*(builtin)* {desc}",
                format_type(index, Some(typed), tid)
            ))
        }
        ResolvedCall::VecMethod { .. }
        | ResolvedCall::MapMethod { .. }
        | ResolvedCall::StringMethod { .. }
        | ResolvedCall::StringStatic(_)
        | ResolvedCall::StrMethod { .. }
        | ResolvedCall::AsciiMethod { .. }
        | ResolvedCall::RegionMethod { .. }
        | ResolvedCall::SliceMethod { .. }
        | ResolvedCall::GpuPtrMethod { .. }
        | ResolvedCall::GpuSliceMethod { .. }
        | ResolvedCall::GpuBufferMethod { .. }
        | ResolvedCall::TableMethod { .. }
        | ResolvedCall::AtomicMethod { .. }
        | ResolvedCall::RingBufferInit { .. }
        | ResolvedCall::RingMethod { .. }
        | ResolvedCall::TripleBufferInit { .. }
        | ResolvedCall::TripleMethod { .. }
        | ResolvedCall::TaskJoin(_)
        | ResolvedCall::TaskTryTake(_)
        | ResolvedCall::TaskCancel(_)
        | ResolvedCall::FlagsBits(_)
        | ResolvedCall::FlagsHas(_) => {
            let sig = index.format_resolved_call_sig(typed, call)?;
            let desc = match call {
                ResolvedCall::VecMethod { op, .. } => match op {
                    VecOp::Push => "Appends `val` to the end of the vector, growing capacity if needed.",
                    VecOp::Pop => "Removes and returns the last element, or `Option.None` if empty.",
                    VecOp::Insert => "Inserts `val` at `idx`, shifting later elements right. Traps if `idx > len`.",
                    VecOp::Remove => "Removes and returns the element at `idx`, shifting later elements left. Traps if out of bounds.",
                    VecOp::SwapRemove => "Removes and returns the element at `idx` in O(1) by moving the last element into its slot. Traps if out of bounds.",
                    VecOp::Retain => "Retains only the elements for which `pred` returns `true`, dropping rejected elements in place.",
                    VecOp::RemoveFirst => "Removes and drops the first element for which `pred` returns `true`, shifting later elements left. Returns `true` if an element was removed.",
                    VecOp::IndexOf => "Returns the index of the first element equal to `val`, or `Option.None`.",
                    VecOp::Contains => "Returns `true` if any element equals `val`.",
                    VecOp::Position => "Returns the index of the first element satisfying `pred`, or `Option.None`.",
                    VecOp::Any => "Returns `true` if any element satisfies `pred`.",
                    VecOp::All => "Returns `true` if every element satisfies `pred`.",
                    VecOp::Count => "Returns the number of elements satisfying `pred`.",
                    VecOp::Find => "Returns a copy of the first element satisfying `pred`, or `Option.None`.",
                    VecOp::Len => "Returns the number of elements in the vector.",
                    VecOp::Clear => "Removes all elements without freeing allocated capacity.",
                    VecOp::Reserve => "Ensures capacity for at least `cap` total elements.",
                    VecOp::Resize => "Resizes the vector to `len`, filling new slots with `val` or truncating excess elements.",
                    VecOp::SortBy => "Sorts elements in place using `cmp(a, b)` returning `true` when `a < b`.",
                    VecOp::Sort => "Sorts numeric elements in ascending order in place.",
                    VecOp::SortByKey(_) => "Sorts elements in place in ascending order of the numeric key returned by `key_fn`.",
                    VecOp::AsSlice => "Borrows all elements as a contiguous mutable slice.",
                    VecOp::AsPtr => "Returns a raw read-only pointer to the backing buffer (requires `unsafe:`).",
                    VecOp::AsMutPtr => "Returns a raw mutable pointer to the backing buffer (requires `unsafe:`).",
                    VecOp::GetUnchecked => "Reads the element at `idx` without a bounds check (requires `unsafe:`).",
                    VecOp::SetUnchecked => "Writes `val` at `idx` without a bounds check (requires `unsafe:`).",
                },
                ResolvedCall::MapMethod { op, .. } => match op {
                    MapOp::Insert => "Inserts or overwrites the value stored for `key`.",
                    MapOp::Get => "Returns a copy of the value for `key`, or `Option.None` if absent.",
                    MapOp::Contains => "Returns `true` if `key` is present in the map.",
                    MapOp::Remove => "Removes `key` from the map and returns `true` if it was present.",
                    MapOp::Len => "Returns the number of entries in the map.",
                },
                ResolvedCall::StringMethod { op, .. } | ResolvedCall::StringStatic(op) => match op {
                    StringOp::New => "Creates an empty heap-allocated UTF-8 `String`.",
                    StringOp::WithCapacity => "Creates an empty `String` with capacity for at least `cap` bytes.",
                    StringOp::FromStr => "Copies a `str` slice into a newly allocated owned `String`.",
                    StringOp::FromUtf8 => "Validates UTF-8 bytes and converts `Vec[u8]` into an owned `String` without copying, or returns `Utf8Error`.",
                    StringOp::Len => "Returns the byte length of the string.",
                    StringOp::Cap => "Returns the allocated byte capacity of the string.",
                    StringOp::IsEmpty => "Returns `true` if the string has zero bytes.",
                    StringOp::PushStr => "Appends a `str` slice to the end of the string.",
                    StringOp::Push => "Appends a single byte (`u8`) to the end of the string.",
                    StringOp::Pop => "Removes and returns the last byte (`u8`), or `None` if empty.",
                    StringOp::Truncate => "Shortens the string to at most `new_len` bytes.",
                    StringOp::PushFmt => "Formats `template` with `args` and appends the result to the string.",
                    StringOp::Reserve => "Ensures capacity for at least `cap` total bytes.",
                    StringOp::Clear => "Clears the string to empty without freeing its buffer.",
                    StringOp::AsStr => "Borrows the string contents as a read-only `str` slice.",
                    StringOp::AsBytes => "Borrows the UTF-8 bytes of the string as a `[u8]` slice.",
                    StringOp::IntoBytes => "Consumes the `String` and returns its backing `Vec[u8]` without copying.",
                },
                ResolvedCall::StrMethod { op, .. } => match op {
                    StrOp::Hash => "Computes a 64-bit hash of the string bytes.",
                    StrOp::CmpIgnoreAsciiCase => "Compares two strings ignoring ASCII case (`< 0`, `0`, or `> 0`).",
                    StrOp::EqIgnoreAsciiCase => "Returns `true` if two strings are equal ignoring ASCII case.",
                },
                ResolvedCall::AsciiMethod { op, .. } => match op {
                    AsciiOp::ToAsciiLower => "Converts an ASCII uppercase byte (`'A'..'Z'`) to lowercase; leaves other bytes unchanged.",
                    AsciiOp::ToAsciiUpper => "Converts an ASCII lowercase byte (`'a'..'z'`) to uppercase; leaves other bytes unchanged.",
                },
                ResolvedCall::RegionMethod { op, .. } => match op {
                    RegionOp::Checkpoint => "Saves the current bump offset so the region can be rolled back later.",
                    RegionOp::Format => "Formats `template` with `args` into the region arena and returns a `str` slice.",
                    RegionOp::Alloc(_) => "Allocates a zero-initialized `mut [T]` slice of `len` elements backed by the region arena.",
                },
                ResolvedCall::SliceMethod { op, .. } => match op {
                    SliceOp::Len => "Returns the number of elements in the slice.",
                    SliceOp::AsPtr => "Returns a raw read-only pointer to the first element (requires `unsafe:`).",
                    SliceOp::AsMutPtr => "Returns a raw mutable pointer to the first element (requires `unsafe:`).",
                    SliceOp::SplitAt => "Splits the slice into two slices at index `mid`. Traps if `mid > len`.",
                    SliceOp::Fill => "Sets every element in the slice to `val`.",
                    SliceOp::CopyFrom => "Copies all elements from `src` into `self`. Traps if lengths differ.",
                    SliceOp::AsBytes => "Reinterprets a slice of POD values as a read-only `[u8]` byte slice without copying.",
                    SliceOp::GetUnchecked => "Reads the element at `idx` without a bounds check (requires `unsafe:`).",
                    SliceOp::SetUnchecked => "Writes `val` at `idx` without a bounds check (requires `unsafe:`).",
                    SliceOp::IndexOf => "Returns the index of the first element equal to `val`, or `Option.None`.",
                    SliceOp::Contains => "Returns `true` if any element equals `val`.",
                    SliceOp::Position => "Returns the index of the first element satisfying `pred`, or `Option.None`.",
                    SliceOp::Any => "Returns `true` if any element satisfies `pred`.",
                    SliceOp::All => "Returns `true` if every element satisfies `pred`.",
                    SliceOp::Count => "Returns the number of elements satisfying `pred`.",
                    SliceOp::Find => "Returns a copy of the first element satisfying `pred`, or `Option.None`.",
                },
                ResolvedCall::GpuPtrMethod { op, .. } => match op {
                    GpuPtrOp::Addr => "Returns the 64-bit GPU device address of this pointer.",
                    GpuPtrOp::Add => "Offsets the GPU pointer forward by `offset` elements.",
                    GpuPtrOp::AsRw => "Converts a read-only GPU pointer into a read-write `GpuRw` pointer.",
                    GpuPtrOp::AsRo => "Converts a read-write GPU pointer into a read-only `Gpu` pointer.",
                    GpuPtrOp::AtomicAdd => "Atomically adds `val` to `self[offset]` on the GPU device and returns the previous value.",
                    GpuPtrOp::AtomicSub => "Atomically subtracts `val` from `self[offset]` on the GPU device and returns the previous value.",
                    GpuPtrOp::AtomicMin => "Atomically computes `min(self[offset], val)` on the GPU device and returns the previous value.",
                    GpuPtrOp::AtomicMax => "Atomically computes `max(self[offset], val)` on the GPU device and returns the previous value.",
                    GpuPtrOp::AtomicAnd => "Atomically computes `self[offset] & val` on the GPU device and returns the previous value.",
                    GpuPtrOp::AtomicOr => "Atomically computes `self[offset] | val` on the GPU device and returns the previous value.",
                    GpuPtrOp::AtomicXor => "Atomically computes `self[offset] ^ val` on the GPU device and returns the previous value.",
                    GpuPtrOp::AtomicExchange => "Atomically replaces `self[offset]` with `val` on the GPU device and returns the previous value.",
                    GpuPtrOp::AtomicCas => "Atomically compares `self[offset]` with `expected` and swaps in `desired` if equal, returning the previous value.",
                },
                ResolvedCall::GpuSliceMethod { op, .. } => match op {
                    GpuSliceOp::AsRo => "Converts a read-write GPU slice into a read-only `GpuSlice`.",
                    GpuSliceOp::Len => "Returns the number of elements in the GPU slice.",
                    GpuSliceOp::Ptr => "Returns the base GPU pointer of the slice.",
                },
                ResolvedCall::GpuBufferMethod { op, .. } => match op {
                    GpuBufferOp::Ptr => "Returns a read-only `Gpu[T]` device pointer to the start of the buffer.",
                    GpuBufferOp::PtrRw => "Returns a read-write `GpuRw[T]` device pointer to the start of the buffer.",
                    GpuBufferOp::Slice => "Returns a read-only `GpuSlice[T]` covering the whole buffer.",
                    GpuBufferOp::SliceRw => "Returns a read-write `GpuSliceRw[T]` covering the whole buffer.",
                    GpuBufferOp::Len => "Returns the number of elements in the GPU buffer.",
                    GpuBufferOp::Block => "Returns the backing GPU block handle of the buffer.",
                    GpuBufferOp::Write => "Uploads `data` from CPU memory into the GPU buffer starting at element `offset`.",
                    GpuBufferOp::Read => "Copies the GPU buffer contents back to CPU memory as a `Vec[T]`.",
                    GpuBufferOp::Free => "Releases the GPU buffer allocation on `ctx`.",
                },
                ResolvedCall::TableMethod { op, .. } => match op {
                    TableOp::Push => "Appends `row` to the table's SoA columns and returns its dense row index.",
                    TableOp::Spawn => "Appends `row`, allocates a generational slot, and returns a `Handle` to it.",
                    TableOp::Destroy => "Invalidates `handle` and swap-removes its row. Returns `true` if the handle was live.",
                    TableOp::SwapRemove => "Swap-removes the row at `row` (`RowId[T]` or dense index) in O(1). Returns `true` if in bounds.",
                    TableOp::Clear => "Removes all rows from the table without freeing column capacity.",
                    TableOp::Reserve => "Ensures column capacity for at least `cap` total rows.",
                    TableOp::Append => "Bulk-copies all rows from `other` into the end of `self`.",
                    TableOp::Get => "Gathers all columns at dense row index `idx` into a `T` value. Traps if out of bounds.",
                    TableOp::Set => "Scatters `row` across all columns at dense row index `idx`. Traps if out of bounds.",
                    TableOp::Count => "Returns the number of live rows in the table.",
                    TableOp::Row => "Bounds-checks `idx` against `self.count` and returns `Option.Some(RowId)` for bounds-check-free column indexing, or `Option.None` if out of bounds.",
                    TableOp::RowAssert => "Bounds-checks `idx` against `self.count` and returns a verified `RowId` for bounds-check-free column indexing. Traps if out of bounds.",
                },
                ResolvedCall::AtomicMethod { op, .. } => match op {
                    AtomicOp::Load => "Atomically reads the current value with memory ordering `ord`.",
                    AtomicOp::Store => "Atomically writes `val` with memory ordering `ord`.",
                    AtomicOp::Swap => "Atomically replaces the value with `val` and returns the previous value.",
                    AtomicOp::FetchAdd => "Atomically adds `delta` and returns the previous value.",
                    AtomicOp::FetchSub => "Atomically subtracts `delta` and returns the previous value.",
                    AtomicOp::CompareExchange => "Atomically replaces `expected` with `new` if equal; returns `true` on success.",
                    AtomicOp::Share => "Returns a shared handle to the same atomic cell for cross-thread access.",
                    AtomicOp::Wait => "Blocks the calling thread while the atomic value equals `expected` (futex wait).",
                    AtomicOp::NotifyOne => "Wakes one thread blocked in `wait()` on this atomic.",
                    AtomicOp::NotifyAll => "Wakes all threads blocked in `wait()` on this atomic.",
                    AtomicOp::RawPtr => "Returns the raw handle pointer of this atomic cell for native FFI wake callbacks.",
                    AtomicOp::WakeFn => "Returns the C-ABI `extern \"C\" fn(*mut u8)` wake callback pointer for `Atomic[u32]`.",
                },
                ResolvedCall::RingBufferInit { .. } => {
                    "Allocates a bounded lock-free SPSC ring buffer of `cap` elements and returns its `(RingTx, RingRx)` pair."
                }
                ResolvedCall::RingMethod { op, .. } => match op {
                    RingOp::WriteSlice => "Borrows up to `max` contiguous writable slots from the ring buffer.",
                    RingOp::Commit => "Publishes `count` written elements to the consumer.",
                    RingOp::AvailableWrite => "Returns the number of free slots available to write.",
                    RingOp::ReadSlice => "Borrows up to `max` contiguous readable elements from the ring buffer.",
                    RingOp::Consume => "Releases `count` read elements back to the producer.",
                    RingOp::AvailableRead => "Returns the number of committed elements available to read.",
                    RingOp::Capacity => "Returns the total slot capacity of the ring buffer.",
                },
                ResolvedCall::TripleBufferInit { .. } => {
                    "Allocates a wait-free triple-buffered container and returns its `(TripleWriter, TripleReader)` pair."
                }
                ResolvedCall::TripleMethod { op, .. } => match op {
                    TripleOp::Back => "Returns a mutable reference to the writer's private back buffer.",
                    TripleOp::Publish => "Atomically publishes the back buffer for the reader to pick up on its next `swap()`.",
                    TripleOp::Front => "Returns a read-only reference to the reader's current front buffer.",
                    TripleOp::Swap => "Swaps in the latest published buffer if newer data is available; returns `true` if swapped.",
                },
                ResolvedCall::TaskJoin(_) => "Blocks until the task finishes and returns its result.",
                ResolvedCall::TaskTryTake(_) => "Non-blocking poll; returns `Option.Some(result)` if finished, else `Option.None`.",
                ResolvedCall::TaskCancel(_) => "Signals the task to cancel (cooperative; checked via `Task.is_cancelled()`).",
                ResolvedCall::FlagsBits(_) => "Returns the underlying integer bitmask of the flags value.",
                ResolvedCall::FlagsHas(_) => "Returns `true` if all bits in `flag` are set in `self`.",
                _ => "",
            };
            Some(format!("```neolang\n{sig}\n```\n*(builtin)* {desc}"))
        }
        ResolvedCall::OptionSome(ty) => Some(format!(
            "```neolang\nOption.Some(val) -> {}\n```\n*(builtin)* Wraps a value in `Option.Some`.",
            format_type(index, Some(typed), ty)
        )),
        ResolvedCall::ResultOk(ty) => Some(format!(
            "```neolang\nResult.Ok(val) -> {}\n```\n*(builtin)* Wraps a success value in `Result.Ok`.",
            format_type(index, Some(typed), ty)
        )),
        ResolvedCall::ResultErr(ty) => Some(format!(
            "```neolang\nResult.Err(err) -> {}\n```\n*(builtin)* Wraps an error value in `Result.Err`.",
            format_type(index, Some(typed), ty)
        )),
        ResolvedCall::Runtime(rf) | ResolvedCall::UfcsRuntime { func: rf, .. } => {
            Some(format_runtime_fn(rf))
        }
        ResolvedCall::MathSinCos | ResolvedCall::UfcsMathSinCos(_) => {
            builtin_hover("sincos").map(String::from)
        }
        ResolvedCall::PolyMath { op, ty, .. } => {
            let t = format_type(index, Some(typed), ty);
            let (sig, desc) = match op {
                PolyMathOp::Min => (
                    format!("fn min(a: {t}, b: {t}) -> {t}"),
                    "Returns the smaller of `a` and `b`.",
                ),
                PolyMathOp::Max => (
                    format!("fn max(a: {t}, b: {t}) -> {t}"),
                    "Returns the larger of `a` and `b`.",
                ),
                PolyMathOp::Abs => (
                    format!("fn abs(x: {t}) -> {t}"),
                    "Returns the absolute value of `x`.",
                ),
                PolyMathOp::Clamp => (
                    format!("fn clamp(x: {t}, lo: {t}, hi: {t}) -> {t}"),
                    "Clamps `x` to the inclusive range `[lo, hi]`.",
                ),
                PolyMathOp::Fma => (
                    format!("fn fma(a: {t}, b: {t}, c: {t}) -> {t}"),
                    "Computes fused multiply-add `a * b + c`.",
                ),
                PolyMathOp::Lerp => (
                    format!("fn lerp(a: {t}, b: {t}, t: {t}) -> {t}"),
                    "Linearly interpolates between `a` and `b` by factor `t`.",
                ),
                PolyMathOp::Sign => (
                    format!("fn sign(x: {t}) -> {t}"),
                    "Returns `-1`, `0`, or `1` matching the sign of `x`.",
                ),
            };
            Some(format!("```neolang\n{sig}\n```\n*(builtin)* {desc}"))
        }
        ResolvedCall::Select(ty) => {
            let t = format_type(index, Some(typed), ty);
            Some(format!(
                "```neolang\nfn select(cond: bool, a: {t}, b: {t}) -> {t}\n```\n*(builtin)* Returns `a` if `cond` is true, otherwise `b`, evaluated inline."
            ))
        }
        ResolvedCall::BuiltinPrint { newline } => {
            builtin_hover(if newline { "print" } else { "write" }).map(String::from)
        }
        ResolvedCall::BuiltinDebug | ResolvedCall::UfcsDebug(_) => {
            builtin_hover("debug").map(String::from)
        }
        ResolvedCall::ComptimeInt(v) => Some(format!(
            "```neolang\ncomptime -> {v}\n```\n*(builtin)* Compile-time reflection constant."
        )),
        ResolvedCall::TaskJoinAll { elem_ty } => {
            let sig = if elem_ty == TypeId::VOID {
                "fn Task.join_all(own tasks: Vec[Task[void]])"
            } else {
                "fn Task.join_all(own tasks: Vec[Task[T]]) -> Vec[T]"
            };
            Some(format!(
                "```neolang\n{sig}\n```\n*(builtin)* Blocks until every task completes and returns their results in original order."
            ))
        }
        ResolvedCall::TaskIsCancelled => Some(
            "```neolang\nfn Task.is_cancelled() -> bool\n```\n*(builtin)* Returns `true` if the currently executing background `Task` has been cancelled."
                .to_string(),
        ),
        ResolvedCall::BuiltinAssert => Some(
            "```neolang\nfn assert(cond: bool, msg...)\n```\n*(builtin)* Traps if `cond` is false, printing comparison values on failure."
                .to_string(),
        ),
        ResolvedCall::Noop => Some(
            "```neolang\ncomptime fn static_assert(cond: bool, msg?)\n```\n*(builtin)* Fails compilation if `cond` evaluates to false at compile time."
                .to_string(),
        ),
        ResolvedCall::AsBytes { .. } => Some(
            "```neolang\nfn as_bytes(val: T) -> [u8]\n```\n*(builtin)* Returns a zero-copy read-only byte slice viewing a POD value."
                .to_string(),
        ),
        ResolvedCall::Clone { .. } => Some(
            "```neolang\nfn clone(val: T) -> T\n```\n*(builtin)* Deep-copies a cloneable value without consuming it."
                .to_string(),
        ),
        ResolvedCall::GpuIntrinsic(op) => {
            let (sig, desc) = match op {
                GpuIntrinsicOp::VertexId => (
                    "fn gpu.vertex_id() -> u32",
                    "Current vertex index in a `@gpu(vertex)` shader.",
                ),
                GpuIntrinsicOp::InstanceId => (
                    "fn gpu.instance_id() -> u32",
                    "Current instance index in a `@gpu(vertex)` shader.",
                ),
                GpuIntrinsicOp::BaseInstance => (
                    "fn gpu.base_instance() -> u32",
                    "Base instance offset of the current draw call.",
                ),
                GpuIntrinsicOp::FragCoord => (
                    "fn gpu.frag_coord() -> f32x4",
                    "Window-space fragment coordinates `(x, y, z, 1/w)` in a `@gpu(fragment)` shader.",
                ),
                GpuIntrinsicOp::ThreadId => (
                    "fn gpu.thread_id() -> u32x3",
                    "Global compute thread ID `(x, y, z)` across the dispatch grid.",
                ),
                GpuIntrinsicOp::GroupId => (
                    "fn gpu.group_id() -> u32x3",
                    "Workgroup ID `(x, y, z)` within the dispatch grid.",
                ),
                GpuIntrinsicOp::LocalId => (
                    "fn gpu.local_id() -> u32x3",
                    "Thread ID `(x, y, z)` local to its workgroup.",
                ),
                GpuIntrinsicOp::GroupBarrier => (
                    "fn gpu.group_barrier()",
                    "Synchronizes all threads and shared memory accesses within the current workgroup.",
                ),
            };
            Some(format!("```neolang\n{sig}\n```\n*(builtin)* {desc}"))
        }
        ResolvedCall::GpuTexMethod { op, .. } => {
            let (sig, desc) = match op {
                GpuTexOp::Sample => (
                    "fn Tex2d.sample(self, sampler: SamplerId, uv: f32x2) -> f32x4",
                    "Samples a 2D texture at normalized UV coordinates using `sampler`.",
                ),
                GpuTexOp::Sample3d => (
                    "fn Tex3d.sample(self, sampler: SamplerId, uvw: f32x3) -> f32x4",
                    "Samples a 3D texture at normalized UVW coordinates using `sampler`.",
                ),
                GpuTexOp::Sample2dArray => (
                    "fn Tex2dArray.sample(self, sampler: SamplerId, uv: f32x2, layer: u32) -> f32x4",
                    "Samples `layer` of a 2D texture array at normalized UV coordinates using `sampler`.",
                ),
                GpuTexOp::SampleCube => (
                    "fn TexCube.sample(self, sampler: SamplerId, dir: f32x3) -> f32x4",
                    "Samples a cube map along direction `dir` using `sampler`.",
                ),
                GpuTexOp::Read => (
                    "fn Tex2dRw.read(self, coord: u32x2) -> f32x4",
                    "Reads a texel from a read-write 2D texture at integer pixel coordinates.",
                ),
                GpuTexOp::Write => (
                    "fn Tex2dRw.write(self, coord: u32x2, color: f32x4)",
                    "Writes a texel to a read-write 2D texture at integer pixel coordinates.",
                ),
            };
            Some(format!("```neolang\n{sig}\n```\n*(builtin)* {desc}"))
        }
        ResolvedCall::GpuShaderCompile { fn_id, .. } => {
            let name = index.interner.resolve(index.fns[fn_id.0 as usize].name);
            Some(format!(
                "```neolang\nfn shader(gpu: Gpu, entry: {name}) -> GpuShader\n```\n*(builtin)* Loads the compiler-generated shader for `@gpu` entry point `{name}`."
            ))
        }
        ResolvedCall::BuiltinFormat => Some(
            "```neolang\nfn format(template: str, args...) -> String\n```\n*(builtin)* Formats `template` with `args` into a newly allocated owned `String`.".to_string(),
        ),
        ResolvedCall::BuiltinFmt => Some(
            "```neolang\nfn fmt(args...) -> String\n```\n*(builtin)* Concatenates displayable `args` (with optional `.f(n)`, `.pad(n)`, `.hex()`, `.HEX()`, `.bin()`, `.dbg()`) into a newly allocated owned `String`.".to_string(),
        ),
        ResolvedCall::FmtMod { .. } => Some(
            "*(builtin)* Inline formatting modifier for `fmt` / `print` / `write` (`.f(n)`, `.pad(n)`, `.hex()`, `.HEX()`, `.bin()`, `.dbg()`).".to_string(),
        ),
        ResolvedCall::ComptimeStr(idx) => {
            let s = typed
                .comptime_strs
                .get(idx as usize)
                .map(|s| s.as_str())
                .unwrap_or("");
            Some(format!(
                "```neolang\n\"{s}\": str\n```\n*(builtin)* Compile-time reflection string constant."
            ))
        }
        ResolvedCall::TableColAsSlice { col_ty, .. } => {
            let ct = format_type(index, Some(typed), col_ty);
            Some(format!(
                "```neolang\nfn as_mut_slice(col) -> mut [{ct}]\n```\n*(builtin)* Borrows a single `Table`/`view` column as a contiguous mutable slice."
            ))
        }
        ResolvedCall::IndirectFn { fn_ty, .. } => {
            let ft = format_type(index, Some(typed), fn_ty);
            Some(format!("```neolang\n{ft}\n```\nIndirect function pointer call."))
        }
        ResolvedCall::ColReduce { col_ty, op, .. } => {
            let ct = if op == ColReduceOp::Count {
                "u64".to_string()
            } else {
                format_type(index, Some(typed), col_ty)
            };
            let (mname, desc) = match op {
                ColReduceOp::Sum => ("sum", "Computes the deterministic sum of all elements in the column."),
                ColReduceOp::Min => ("min", "Returns the minimum element in the column."),
                ColReduceOp::Max => ("max", "Returns the maximum element in the column."),
                ColReduceOp::Any => ("any", "Returns `true` if any element in the boolean column is true."),
                ColReduceOp::All => ("all", "Returns `true` if every element in the boolean column is true."),
                ColReduceOp::Count => ("count", "Returns the number of `true` elements in the boolean column."),
            };
            Some(format!(
                "```neolang\nfn {mname}(col) -> {ct}\n```\n*(builtin)* {desc}"
            ))
        }
        ResolvedCall::ColMaskMethod { owner_ty, is_view, op, .. } => {
            let id_s = if !is_view {
                if let TypeKind::Table(tm) = &index.type_meta(owner_ty).kind {
                    format!("RowId[{}]", format_type(index, Some(typed), tm.row_ty))
                } else {
                    "u64".to_string()
                }
            } else {
                "u64".to_string()
            };
            let (sig, desc) = match op {
                ColMaskOp::Count => (
                    "fn ColMask.count(self) -> u64".to_string(),
                    "Counts rows matching the column predicate (SIMD-vectorized).",
                ),
                ColMaskOp::Any => (
                    "fn ColMask.any(self) -> bool".to_string(),
                    "Returns `true` if any row matches the column predicate (short-circuiting SIMD).",
                ),
                ColMaskOp::All => (
                    "fn ColMask.all(self) -> bool".to_string(),
                    "Returns `true` if every row matches the column predicate (short-circuiting SIMD).",
                ),
                ColMaskOp::First => (
                    format!("fn ColMask.first(self) -> Option[{id_s}]"),
                    "Returns the first matching row ID, or `Option.None`.",
                ),
                ColMaskOp::CollectIds => (
                    format!("fn ColMask.collect_ids(self) -> Vec[{id_s}]"),
                    "Collects all matching row IDs into a dense `Vec`.",
                ),
            };
            Some(format!("```neolang\n{sig}\n```\n*(builtin)* {desc}"))
        }
        ResolvedCall::SimdStore { ty, .. } => {
            let st = format_type(index, Some(typed), ty);
            Some(format!(
                "```neolang\nfn {st}.store(self, dst: mut [Scalar])\n```\n*(builtin)* Stores `@simd` lanes into a mutable slice or array."
            ))
        }
        ResolvedCall::MaskMethod { lanes, op, .. } => {
            let (sig, desc) = match op {
                MaskOp::Bits => {
                    let ret = if lanes > 32 { "u64" } else { "u32" };
                    (
                        format!("fn Mask[{lanes}].bits(self) -> {ret}"),
                        "Packs the mask lanes into an integer bitmask (one bit per lane).",
                    )
                }
                MaskOp::Any => (
                    format!("fn Mask[{lanes}].any(self) -> bool"),
                    "Returns `true` if at least one lane in the mask is active.",
                ),
                MaskOp::All => (
                    format!("fn Mask[{lanes}].all(self) -> bool"),
                    "Returns `true` if every lane in the mask is active.",
                ),
                MaskOp::Count => (
                    format!("fn Mask[{lanes}].count(self) -> u32"),
                    "Returns the number of active lanes in the mask.",
                ),
                MaskOp::First => (
                    format!("fn Mask[{lanes}].first(self) -> Option[u32]"),
                    "Returns the index of the first active lane, or `Option.None` if empty.",
                ),
                MaskOp::Select => (
                    format!("fn Mask[{lanes}].select(self, a: T, b: T) -> T"),
                    "Selects lane-by-lane from `a` where the mask is true, otherwise from `b`.",
                ),
            };
            Some(format!("```neolang\n{sig}\n```\n*(builtin)* {desc}"))
        }
        ResolvedCall::SimdCompact { ty, lanes, .. } => {
            let st = format_type(index, Some(typed), ty);
            Some(format!(
                "```neolang\nfn {st}.compact(self, mask: Mask[{lanes}]) -> ({st}, u32)\n```\n*(builtin)* Packs active lanes selected by `mask` into the front of the result and returns `(compacted, active_count)`."
            ))
        }
        ResolvedCall::SimdMethod { ty, op, .. } => {
            let st = format_type(index, Some(typed), ty);
            let (m, desc) = match op {
                SimdMethodOp::Dot => (
                    "dot(self, other)",
                    "Computes the dot product of two `@simd` vectors.",
                ),
                SimdMethodOp::Avg => (
                    "avg(self, other)",
                    "Computes the lane-wise rounding average `(a + b + 1) >> 1` of two integer `@simd` vectors.",
                ),
                SimdMethodOp::RcpApprox => (
                    "rcp_approx(self)",
                    "Computes a fast hardware lane-wise reciprocal approximation `1 / x`.",
                ),
                SimdMethodOp::RsqrtApprox => (
                    "rsqrt_approx(self)",
                    "Computes a fast hardware lane-wise reciprocal square root approximation `1 / sqrt(x)`.",
                ),
                SimdMethodOp::Lookup => (
                    "lookup(self, idx)",
                    "Performs a lane-wise byte table lookup using `idx` as indices into `self`.",
                ),
                SimdMethodOp::Slide => (
                    "slide(self, next, k)",
                    "Concatenates `self` and `next` and extracts lanes starting at constant offset `k`.",
                ),
                SimdMethodOp::Shuffle => (
                    "shuffle(self, i0, ...)",
                    "Permutes lanes of `self` according to compile-time constant lane indices.",
                ),
            };
            Some(format!("```neolang\nfn {st}.{m}\n```\n*(builtin)* {desc}"))
        }
        ResolvedCall::SoaLoad { elem_ty, len, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(format!(
                "```neolang\nfn Soa[{et}, {len}].load(src: [{et}]) -> Soa[{et}, {len}]\n```\n*(builtin)* Loads and deinterleaves `{len}` structs from `src` into a register-resident SoA block."
            ))
        }
        ResolvedCall::SoaStore { elem_ty, len, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(format!(
                "```neolang\nfn Soa[{et}, {len}].store(self, dst: mut [{et}])\n```\n*(builtin)* Interleaves and stores `{len}` structs from the SoA block into `dst`."
            ))
        }
        ResolvedCall::RowsMut { elem_ty, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(format!(
                "```neolang\n(builtin) fn rows_mut(mut self, width: u64) -> mut [{et}]\n```\n\nYields disjoint mutable row slices of length `width` for 2D `par loop (y, mut row)` iteration."
            ))
        }
        ResolvedCall::CursorInit { elem_ty, is_mut, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            let m = if is_mut { "mut " } else { "" };
            Some(format!(
                "```neolang\nfn [{et}].cursor(self) -> {m}Cursor[{et}]\n```\n*(asm)* Creates a statically verified memory cursor."
            ))
        }
        ResolvedCall::CursorAdvance { elem_ty, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(format!(
                "```neolang\nfn Cursor[{et}].advance(mut self, n: u64)\n```\n*(asm)* Advances cursor pointer by `n` elements and decrements `.remaining`."
            ))
        }
        ResolvedCall::AsmIntrinsic(op) => Some(format!(
            "```neolang\n(asm intrinsic) {op:?}\n```\n1-to-1 hardware instruction."
        )),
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
        ResolvedField::StrLines(_) | ResolvedField::StrChars(_) => None,
        ResolvedField::None => None,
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
        ResolvedField::MaskIndices { lanes, .. } => Some(format!(
            "```neolang\nfn Mask[{lanes}].indices(self) -> iter u32\n```\n*(builtin)* Yields the lane index of each active bit in the mask."
        )),
        ResolvedField::OrderingConst(v) => {
            let name = match v {
                0 => "Relaxed",
                1 => "Acquire",
                2 => "Release",
                3 => "AcqRel",
                _ => "SeqCst",
            };
            Some(format!("```neolang\nOrdering.{name}\n```\nAtomic memory ordering."))
        }
        ResolvedField::CursorRemaining => Some(
            "```neolang\n(asm cursor) remaining: u64\n```\nRemaining element count tracked by the compile-time cursor verifier.".to_string(),
        ),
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

fn find_simd_loop_at_header(
    src: &str,
    ast: &AstArena,
    offset: u32,
) -> Option<(Span, bool, bool, u8, u8)> {
    let mut best: Option<(Span, bool, bool, u8, u8)> = None;
    for st in &ast.stmts {
        if !span_contains(st.span, offset) {
            continue;
        }
        let line_end = src[st.span.start as usize..]
            .find('\n')
            .map(|n| st.span.start + n as u32)
            .unwrap_or(st.span.end);
        if offset > line_end {
            continue;
        }
        match st.kind {
            StmtKind::LoopFor {
                is_simd: true,
                is_stream,
                simd_width,
                ..
            } => {
                best = Some((st.span, false, is_stream, simd_width, 1));
            }
            StmtKind::ParLoop {
                is_simd: true,
                is_stream,
                simd_width,
                ..
            } => {
                best = Some((st.span, true, is_stream, simd_width, 1));
            }
            _ => {}
        }
    }
    best
}

fn get_hover(
    doc: &DocAnalysis,
    report: Option<&FnLoweringReport>,
    opts: CompileOptions,
    line: u32,
    character: u32,
) -> JsonValue {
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
                            let mut md = format!(
                                "```neolang\n(parameter) {}{pname}: {}\n```",
                                format_param_mode(p.mode),
                                format_type(&doc.index, None, p.ty)
                            );
                            if let Some(r) = report {
                                if let Some(sp) = format_hover_local_reg(r, pname) {
                                    md.push_str(&sp);
                                }
                            }
                            return make_hover_json(doc, md, Some(Span::new(FileId(0), ws, we)));
                        }
                    }
                }
            }
            if let Some((word, ws, we)) = word_at_offset(doc.active_src(), offset) {
                if word == doc.index.interner.resolve(sig.name) {
                    let mut md = format_fn_hover(&doc.index, sig);
                    if let Some(r) = report {
                        md.push_str(&format_hover_fn_budget(r, opts));
                    }
                    return make_hover_json(
                        doc,
                        md,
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

        // Check if hovering over `simd` / `loop` / `par` header of a SIMD loop.
        if let Some(r) = report {
            if let Some((word, ws, we)) = word_at_offset(doc.active_src(), offset) {
                if matches!(word, "simd" | "loop" | "par") {
                    if let Some((lspan, is_par, is_stream, simd_w, simd_u)) =
                        find_simd_loop_at_header(doc.active_src(), &fa.ast, offset)
                    {
                        let md = format_hover_simd_loop(
                            r, lspan, is_par, is_stream, simd_w, simd_u, opts,
                        );
                        return make_hover_json(doc, md, Some(Span::new(FileId(0), ws, we)));
                    }
                }
            }
        }

        // Check if hovering over a local variable declaration name.
        for l in &fa.typed.locals {
            if span_contains(l.span, offset) {
                let lname = fa.resolve_sym(&doc.index, l.name);
                if let Some((word, ws, we)) = word_at_offset(doc.active_src(), offset) {
                    if word == lname {
                        let mut md = format_local_hover(doc, fa, l);
                        if let Some(r) = report {
                            if let Some(sp) = format_hover_local_reg(r, lname) {
                                md.push_str(&sp);
                            }
                        }
                        return make_hover_json(
                            doc,
                            md,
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
                        if let Some(mut md) = hover_from_resolved_call(doc, fa, rc) {
                            if let Some(r) = report {
                                if let ResolvedCall::DirectFn(cfid)
                                | ResolvedCall::UfcsFn { fid: cfid, .. } = rc
                                {
                                    let call_span = fa.ast.exprs[call_eid.0 as usize].span;
                                    if let Some(extra) = format_hover_call_site(
                                        r,
                                        call_span,
                                        &doc.index.fns[cfid.0 as usize],
                                    ) {
                                        md.push_str(&extra);
                                    }
                                }
                            }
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
                            if let Some(r) = report {
                                let lname = fa.resolve_sym(&doc.index, local.name);
                                if let Some(sp) = format_hover_local_reg(r, lname) {
                                    md.push_str(&sp);
                                }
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
                        if let Some(mut md) = hover_from_resolved_call(doc, fa, rc) {
                            if let Some(r) = report {
                                if let ResolvedCall::DirectFn(cfid)
                                | ResolvedCall::UfcsFn { fid: cfid, .. } = rc
                                {
                                    if let Some(extra) = format_hover_call_site(
                                        r,
                                        expr.span,
                                        &doc.index.fns[cfid.0 as usize],
                                    ) {
                                        md.push_str(&extra);
                                    }
                                }
                            }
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
                            let mut md = format!(
                                "```neolang\n{}\n```",
                                format_type(&doc.index, Some(&fa.typed), ty)
                            );
                            if let Some(r) = report {
                                if let Some(asm_md) = format_hover_expr_insns(r, expr.span) {
                                    md.push_str(&asm_md);
                                }
                            }
                            if fa.typed.is_expr_in_bounds(eid) {
                                md.push_str("\n\n*Bounds check elided* (`< len` local narrowing)");
                            } else if crate::inspect::is_rowid_table_index(&doc.index, &fa.typed, expr) {
                                md.push_str("\n\n*Bounds check elided* (`RowId[T]` proof)");
                            } else if let ExprKind::Binary(BinOp::Div | BinOp::Rem, _, rhs) = expr.kind
                                && fa.typed.is_expr_nonzero(rhs)
                            {
                                md.push_str("\n\n*Div-by-zero check elided* (`NonZero` narrowing)");
                            }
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
                            | ResolvedCall::SetOverride { root_fn: fid, .. }
                            | ResolvedCall::SetSpreadOverride { root_fn: fid, .. } => {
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

    // 1. Check `fn_name(...)` or `recv.method(...)` for `set` builder chaining or method/fn return type.
    if trimmed.ends_with(')') {
        // Walk backwards to matching '(' (skipping quoted strings).
        let bytes = trimmed.as_bytes();
        let mut depth = 0i32;
        let mut in_str = false;
        let mut open_pos = None;
        for i in (0..bytes.len()).rev() {
            let b = bytes[i];
            if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
                in_str = !in_str;
                continue;
            }
            if in_str {
                continue;
            }
            match b {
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
            let prefix = callee_part[..ident_start].trim_end();

            // 1a. Chained call: `<recv>.<method_or_set_field>(...)`
            if let Some(recv_str) = prefix.strip_suffix('.') {
                if let Some(prev_recv) = resolve_dot_receiver(doc, fa, recv_str, dot_offset) {
                    let recv_ty = match prev_recv {
                        DotReceiver::SetBuilderFn(fid) => {
                            let sig = &doc.index.fns[fid.0 as usize];
                            let is_set_param = sig.set_fields.iter().any(|sf| {
                                doc.index.interner.resolve(sf.name) == fn_name
                                    || sf.spread_alias.is_some_and(|a| {
                                        doc.index.interner.resolve(a) == fn_name
                                    })
                            });
                            if is_set_param {
                                return Some(DotReceiver::SetBuilderFn(fid));
                            }
                            (sig.ret_ty != TypeId::VOID && sig.ret_ty != TypeId::ERROR)
                                .then_some(sig.ret_ty)
                        }
                        DotReceiver::ValueType(ty) | DotReceiver::StaticType(ty) => Some(ty),
                        DotReceiver::StaticBuiltin(_) => None,
                    };
                    if let Some(recv_ty) = recv_ty
                        && let Some(sym) = doc.index.interner.lookup(fn_name)
                        && let Some(mfid) = doc
                            .index
                            .get_method_fast(recv_ty, sym)
                            .or_else(|| doc.index.fn_by_name.get(&sym).copied())
                    {
                        let msig = &doc.index.fns[mfid.0 as usize];
                        if !msig.set_fields.is_empty() {
                            return Some(DotReceiver::SetBuilderFn(mfid));
                        }
                        if msig.ret_ty != TypeId::VOID && msig.ret_ty != TypeId::ERROR {
                            return Some(DotReceiver::ValueType(msig.ret_ty));
                        }
                    }
                }
            }

            // 1b. Direct/UFCS function lookup fallback.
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
                    out.push("count", completion_item_kind::FIELD, "u32");
                    out.push("rows", completion_item_kind::FIELD, "Range[u32]");
                    out.push("push", completion_item_kind::METHOD, format!("fn(row: {r}) -> u32"));
                    out.push(
                        "spawn",
                        completion_item_kind::METHOD,
                        format!("fn(row: {r}) -> Handle[{r}]"),
                    );
                    out.push(
                        "destroy",
                        completion_item_kind::METHOD,
                        format!("fn(handle: Handle[{r}]) -> bool"),
                    );
                    out.push(
                        "get",
                        completion_item_kind::METHOD,
                        format!("fn(idx: u32) -> {r}"),
                    );
                    out.push(
                        "set",
                        completion_item_kind::METHOD,
                        format!("fn(idx: u32, row: {r})"),
                    );
                    out.push(
                        "row",
                        completion_item_kind::METHOD,
                        format!("fn(idx: u64) -> Option[RowId[{r}]]"),
                    );
                    out.push(
                        "row_assert",
                        completion_item_kind::METHOD,
                        format!("fn(idx: u64) -> RowId[{r}]"),
                    );
                    out.push("clear", completion_item_kind::METHOD, "fn()");
                    out.push("reserve", completion_item_kind::METHOD, "fn(cap: u32)");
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
                    out.push("len", completion_item_kind::METHOD, "fn() -> u64");
                    out.push("clear", completion_item_kind::METHOD, "fn()");
                    out.push("reserve", completion_item_kind::METHOD, "fn(cap: u64)");
                    out.push("remove", completion_item_kind::METHOD, format!("fn(idx: u64) -> {t}"));
                    out.push("swap_remove", completion_item_kind::METHOD, format!("fn(idx: u64) -> {t}"));
                    out.push("retain", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool)"));
                    out.push("remove_first", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> bool"));
                    out.push("index_of", completion_item_kind::METHOD, format!("fn(val: {t}) -> Option[u64]"));
                    out.push("contains", completion_item_kind::METHOD, format!("fn(val: {t}) -> bool"));
                    out.push("position", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> Option[u64]"));
                    out.push("any", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> bool"));
                    out.push("all", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> bool"));
                    out.push("count", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> u64"));
                    out.push("find", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> Option[{t}]"));
                    out.push("sort", completion_item_kind::METHOD, "fn()");
                    out.push("sort_by", completion_item_kind::METHOD, format!("fn(cmp: fn({t}, {t}) -> bool)"));
                    out.push("sort_by_key", completion_item_kind::METHOD, format!("fn(key_fn: fn({t}) -> K)"));
                    out.push(
                        "as_mut_slice",
                        completion_item_kind::METHOD,
                        format!("fn() -> mut [{t}]"),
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
                        format!("fn(mid: u64) -> ([{t}], [{t}])"),
                    );
                    out.push("index_of", completion_item_kind::METHOD, format!("fn(val: {t}) -> Option[u64]"));
                    out.push("contains", completion_item_kind::METHOD, format!("fn(val: {t}) -> bool"));
                    out.push("position", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> Option[u64]"));
                    out.push("any", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> bool"));
                    out.push("all", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> bool"));
                    out.push("count", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> u64"));
                    out.push("find", completion_item_kind::METHOD, format!("fn(pred: fn({t}) -> bool) -> Option[{t}]"));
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
                TypeKind::ColMask { .. } => {
                    out.push("count", completion_item_kind::METHOD, "fn() -> u64");
                    out.push("any", completion_item_kind::METHOD, "fn() -> bool");
                    out.push("all", completion_item_kind::METHOD, "fn() -> bool");
                    out.push("first", completion_item_kind::METHOD, "fn() -> Option[RowId]");
                    out.push("collect_ids", completion_item_kind::METHOD, "fn() -> Vec[RowId]");
                }
                TypeKind::Mask(lanes) => {
                    let ret = if *lanes > 32 { "u64" } else { "u32" };
                    out.push("bits", completion_item_kind::METHOD, format!("fn() -> {ret}"));
                    out.push("any", completion_item_kind::METHOD, "fn() -> bool");
                    out.push("all", completion_item_kind::METHOD, "fn() -> bool");
                    out.push("count", completion_item_kind::METHOD, "fn() -> u32");
                    out.push("first", completion_item_kind::METHOD, "fn() -> Option[u32]");
                    out.push("select", completion_item_kind::METHOD, "fn(a: T, b: T) -> T");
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
                TypeKind::Atomic(inner) => {
                    let t = format_type(index, typed, *inner);
                    out.push("load", completion_item_kind::METHOD, format!("fn(ord: Ordering) -> {t}"));
                    out.push("store", completion_item_kind::METHOD, format!("fn(val: {t}, ord: Ordering)"));
                    out.push("swap", completion_item_kind::METHOD, format!("fn(val: {t}, ord: Ordering) -> {t}"));
                    if *inner != TypeId::BOOL {
                        out.push("fetch_add", completion_item_kind::METHOD, format!("fn(delta: {t}, ord: Ordering) -> {t}"));
                        out.push("fetch_sub", completion_item_kind::METHOD, format!("fn(delta: {t}, ord: Ordering) -> {t}"));
                    }
                    out.push("compare_exchange", completion_item_kind::METHOD, format!("fn(expected: {t}, new: {t}, success: Ordering, failure: Ordering) -> bool"));
                    out.push("share", completion_item_kind::METHOD, format!("fn() -> Atomic[{t}]"));
                    if *inner == TypeId::U32 {
                        out.push("wait", completion_item_kind::METHOD, "fn(expected: u32)");
                        out.push("notify_one", completion_item_kind::METHOD, "fn()");
                        out.push("notify_all", completion_item_kind::METHOD, "fn()");
                    }
                }
                TypeKind::RingTx(inner) => {
                    let t = format_type(index, typed, *inner);
                    out.push("write_slice", completion_item_kind::METHOD, format!("fn(max: u64) -> mut [{t}]"));
                    out.push("commit", completion_item_kind::METHOD, "fn(count: u64)");
                    out.push("available_write", completion_item_kind::METHOD, "fn() -> u64");
                    out.push("capacity", completion_item_kind::METHOD, "fn() -> u64");
                }
                TypeKind::RingRx(inner) => {
                    let t = format_type(index, typed, *inner);
                    out.push("read_slice", completion_item_kind::METHOD, format!("fn(max: u64) -> [{t}]"));
                    out.push("consume", completion_item_kind::METHOD, "fn(count: u64)");
                    out.push("available_read", completion_item_kind::METHOD, "fn() -> u64");
                    out.push("capacity", completion_item_kind::METHOD, "fn() -> u64");
                }
                TypeKind::TripleWriter(inner) => {
                    let c = format_type(index, typed, *inner);
                    out.push("back", completion_item_kind::METHOD, format!("fn() -> mut {c}"));
                    out.push("publish", completion_item_kind::METHOD, "fn()");
                }
                TypeKind::TripleReader(inner) => {
                    let c = format_type(index, typed, *inner);
                    out.push("front", completion_item_kind::METHOD, format!("fn() -> {c}"));
                    out.push("swap", completion_item_kind::METHOD, "fn() -> bool");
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
        ("Soa", "Soa[T, N]"),
        ("Mask", "Mask[N]"),
        ("Option", "Option[T]"),
        ("Result", "Result[T, E]"),
        ("Handle", "Handle[T]"),
        ("Task", "Task[T]"),
        ("Atomic", "Atomic[T]"),
        ("Ordering", "Ordering"),
        ("RingBuffer", "RingBuffer[T]"),
        ("RingTx", "RingTx[T]"),
        ("RingRx", "RingRx[T]"),
        ("TripleBuffer", "TripleBuffer[C]"),
        ("TripleWriter", "TripleWriter[C]"),
        ("TripleReader", "TripleReader[C]"),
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
        "fn", "struct", "enum", "flags", "view", "const", "use", "extern", "mut",
        "own", "if", "else", "is", "match", "loop", "in", "where", "return", "break", "continue",
        "defer", "with", "set", "simd", "par", "parallel", "spawn", "profile", "unsafe",
        "as", "from", "true", "false",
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
            | TokKind::KwKernel
            | TokKind::KwAsm
            | TokKind::KwConst
            | TokKind::KwStruct
            | TokKind::KwEnum
            | TokKind::KwFlags
            | TokKind::KwView
            | TokKind::KwType
            | TokKind::KwExtern
            | TokKind::KwIf
            | TokKind::KwElse
            | TokKind::KwOr
            | TokKind::KwIs
            | TokKind::KwMatch
            | TokKind::KwLoop
            | TokKind::KwIn
            | TokKind::KwBreak
            | TokKind::KwContinue
            | TokKind::KwReturn
            | TokKind::KwDefer
            | TokKind::KwWith
            | TokKind::KwUnsafe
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
    let mut in_attr_line = false;
    let mut attr_paren_depth = 0u32;
    let items = &toks.items;

    for (i, tok) in items.iter().enumerate() {
        if matches!(tok.kind, TokKind::Newline | TokKind::Eof) {
            in_attr_line = false;
            attr_paren_depth = 0;
        }
        if tok.end <= tok.start {
            continue;
        }
        let next_kind = items.get(i + 1).map(|t| t.kind).unwrap_or(TokKind::Eof);

        if tok.kind == TokKind::At {
            in_attr_line = true;
            attr_paren_depth = 0;
        } else if in_attr_line {
            if tok.kind == TokKind::LParen {
                attr_paren_depth += 1;
            } else if tok.kind == TokKind::RParen {
                attr_paren_depth = attr_paren_depth.saturating_sub(1);
            } else if attr_paren_depth == 0
                && tok.kind != TokKind::Comma
                && !((tok.kind == TokKind::Ident || is_keyword_tok(tok.kind))
                    && matches!(prev_sig_kind, TokKind::At | TokKind::Comma))
            {
                in_attr_line = false;
            }
        }

        let classified: Option<(u32, u32)> = if prev_sig_kind == TokKind::Dot
            && (tok.kind == TokKind::Ident || is_keyword_tok(tok.kind))
        {
            // Member / method access after `.` (including keyword-named methods like `table.spawn(...)`).
            if next_kind == TokKind::LParen {
                Some((ST_FUNCTION, 0))
            } else {
                Some((ST_PROPERTY, 0))
            }
        } else if in_attr_line
            && attr_paren_depth == 0
            && (tok.kind == TokKind::Ident || is_keyword_tok(tok.kind))
            && matches!(prev_sig_kind, TokKind::At | TokKind::Comma)
        {
            Some((ST_KEYWORD, MOD_CONTROL_FLOW))
        } else if is_keyword_tok(tok.kind) {
            let mods = if matches!(
                tok.kind,
                TokKind::KwIf
                    | TokKind::KwElse
                    | TokKind::KwMatch
                    | TokKind::KwLoop
                    | TokKind::KwIn
                    | TokKind::KwBreak
                    | TokKind::KwContinue
                    | TokKind::KwReturn
                    | TokKind::KwDefer
                    | TokKind::KwWith
                    | TokKind::KwSpawn
                    | TokKind::KwParallel
                    | TokKind::KwPar
            ) {
                MOD_CONTROL_FLOW
            } else {
                0
            };
            Some((ST_KEYWORD, mods))
        } else if matches!(tok.kind, TokKind::IntLit | TokKind::FloatLit) {
            Some((ST_NUMBER, 0))
        } else if matches!(tok.kind, TokKind::StrLit | TokKind::ByteLit) {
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

        let mut emit_span = |s: u32, e: u32, tt: u32, tm: u32| {
            if e <= s {
                return;
            }
            let (start_line, start_col) = f.offset_to_lsp(&doc.combined_src, s);
            let (end_line, end_col) = f.offset_to_lsp(&doc.combined_src, e);
            if end_line != start_line || end_col <= start_col {
                return;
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
            let _ = data.push(tt);
            let _ = data.push(tm);
            prev_line = start_line;
            prev_col = start_col;
        };

        if matches!(tok.kind, TokKind::StrLit | TokKind::ByteLit) {
            let slice = &src[tok.start as usize..tok.end as usize];
            if tok.kind == TokKind::StrLit && slice.starts_with('r') {
                // Raw string: no escapes; split by newline so multiline raw strings highlight per line.
                let mut line_start = tok.start;
                for (off, b) in slice.bytes().enumerate() {
                    if b == b'\n' {
                        let line_end = tok.start + off as u32;
                        emit_span(line_start, line_end, ST_STRING, 0);
                        line_start = line_end + 1;
                    }
                }
                emit_span(line_start, tok.end, ST_STRING, 0);
            } else if slice.as_bytes().contains(&b'\\') {
                // Regular string / byte literal: split around valid escape sequences so
                // VS Code's TextMate `constant.character.escape.neo` scope styles them.
                let bytes = slice.as_bytes();
                let mut seg_start = 0usize;
                let mut j = 1usize; // skip opening quote
                let limit = bytes.len().saturating_sub(1);
                while j < limit {
                    if bytes[j] == b'\\' && j + 1 < limit {
                        let esc_len = match crate::lexer::parse_string_escape(&bytes[..limit], j) {
                            crate::lexer::StringEscape::Char { len, .. } => Some(len),
                            crate::lexer::StringEscape::Percent => Some(2),
                            crate::lexer::StringEscape::Error { .. }
                            | crate::lexer::StringEscape::Unknown { .. } => None,
                        };
                        if let Some(el) = esc_len {
                            emit_span(
                                tok.start + seg_start as u32,
                                tok.start + j as u32,
                                ST_STRING,
                                0,
                            );
                            j += el;
                            seg_start = j;
                            continue;
                        }
                    }
                    j += 1;
                }
                emit_span(tok.start + seg_start as u32, tok.end, ST_STRING, 0);
            } else {
                emit_span(tok.start, tok.end, ST_STRING, 0);
            }
            continue;
        }

        emit_span(tok.start, tok.end, token_type, token_mods);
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
    // Declaration headers
    match prev_kind {
        TokKind::KwStruct | TokKind::KwView => return Some((ST_STRUCT, 0)),
        TokKind::KwEnum | TokKind::KwFlags => return Some((ST_TYPE, 0)),
        TokKind::KwFn => {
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
        // Named struct/call argument (`Foo(field: val)`), not a local/param.
        if next_kind == TokKind::Colon && matches!(prev_kind, TokKind::LParen | TokKind::Comma) {
            return Some((ST_PROPERTY, 0));
        }
    } else if next_kind == TokKind::Colon && prev_kind != TokKind::Arrow {
        // Struct/view field declarations (`field: Type`).
        return Some((ST_PROPERTY, 0));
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
        "Vec"
            | "Map"
            | "Table"
            | "Soa"
            | "Mask"
            | "Option"
            | "Result"
            | "Handle"
            | "Task"
            | "Atomic"
            | "Ordering"
            | "RingBuffer"
            | "RingTx"
            | "RingRx"
            | "TripleBuffer"
            | "TripleWriter"
            | "TripleReader"
            | "Ptr"
            | "Gpu"
            | "GpuRw"
            | "GpuSlice"
            | "GpuSliceRw"
            | "GpuBuffer"
            | "GpuTable"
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
        let mut message = d.message.clone();
        for h in &d.helps {
            message.push_str(&format!("\nhelp: {h}"));
        }
        let range = if d.span == Span::DUMMY {
            object! {
                start: { line: 0, character: 0 },
                end: { line: 0, character: 0 },
            }
        } else {
            f.span_to_lsp_range(&doc.combined_src, d.span)
        };
        let mut diag_obj = object! {
            range: range,
            severity: sev,
            source: "neoc",
            message: message,
        };
        if let Some(rule) = d.rule {
            diag_obj["code"] = rule.into();
        }
        if !d.labels.is_empty() {
            let mut related = array![];
            for lbl in &d.labels {
                if lbl.span == Span::DUMMY {
                    continue;
                }
                if let Some(lf) = doc.files.get(lbl.span.file.0 as usize) {
                    let lrange = lf.span_to_lsp_range(&doc.combined_src, lbl.span);
                    let lmsg = lbl.message.as_deref().unwrap_or("related location");
                    let _ = related.push(object! {
                        location: {
                            uri: lf.uri.clone(),
                            range: lrange,
                        },
                        message: lmsg,
                    });
                }
            }
            if !related.is_empty() {
                diag_obj["relatedInformation"] = related;
            }
        }
        let _ = out.push(diag_obj);
    }
    out
}

// ---------------------------------------------------------------------------
// LSP Server
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// Rename (`textDocument/prepareRename` & `textDocument/rename`)
// ---------------------------------------------------------------------------

#[derive(Clone, Debug, PartialEq, Eq)]
enum RenameTarget {
    Local {
        fid: FnId,
        lid: LocalId,
        name: String,
    },
    Function {
        def_uri: String,
        owner_type: Option<String>,
        name: String,
    },
    Type {
        def_uri: String,
        name: String,
    },
    StructField {
        struct_uri: String,
        struct_name: String,
        field_name: String,
    },
    EnumVariant {
        enum_uri: String,
        enum_name: String,
        variant_name: String,
    },
    FlagVariant {
        flag_uri: String,
        flag_name: String,
        variant_name: String,
    },
    Const {
        def_uri: String,
        name: String,
    },
    SetField {
        def_uri: String,
        owner_type: Option<String>,
        fn_name: String,
        field_name: String,
    },
}

/// Target resolved once against a specific `DocAnalysis` so inner AST loops only
/// compare `Copy` IDs instead of repeating interner/HashMap/URI lookups.
#[derive(Clone, Copy)]
enum DocTarget<'a> {
    Local {
        fid: FnId,
        lid: LocalId,
        name: &'a str,
    },
    Function {
        fid: FnId,
        has_owner: bool,
        name: &'a str,
    },
    Type {
        tid: TypeId,
        name: &'a str,
    },
    StructField {
        tid: TypeId,
        field_name: &'a str,
    },
    EnumVariant {
        tid: TypeId,
        variant_name: &'a str,
    },
    FlagVariant {
        tid: TypeId,
        variant_name: &'a str,
    },
    Const {
        sym: SymId,
        name: &'a str,
    },
    SetField {
        fid: FnId,
        field_name: &'a str,
    },
}

impl RenameTarget {
    fn name(&self) -> &str {
        match self {
            RenameTarget::Local { name, .. }
            | RenameTarget::Function { name, .. }
            | RenameTarget::Type { name, .. }
            | RenameTarget::Const { name, .. } => name,
            RenameTarget::StructField { field_name, .. }
            | RenameTarget::SetField { field_name, .. } => field_name,
            RenameTarget::EnumVariant { variant_name, .. }
            | RenameTarget::FlagVariant { variant_name, .. } => variant_name,
        }
    }

    fn is_local(&self) -> bool {
        matches!(self, RenameTarget::Local { .. })
    }

    fn from_fn(doc: &DocAnalysis, fid: FnId) -> Option<Self> {
        let sig = doc.index.fns.get(fid.0 as usize)?;
        let def_uri = doc.file_for(sig.header_span.file)?.uri.clone();
        let owner_type = sig
            .owner_type
            .map(|ot| doc.index.interner.resolve(doc.index.type_meta(ot).name).to_string());
        let name = doc.index.interner.resolve(sig.name).to_string();
        Some(RenameTarget::Function {
            def_uri,
            owner_type,
            name,
        })
    }

    fn type_uri_and_name(doc: &DocAnalysis, tid: TypeId) -> Option<(String, String)> {
        let sp = *doc.type_spans.get(&tid)?;
        let uri = doc.file_for(sp.file)?.uri.clone();
        let name = doc.index.interner.resolve(doc.index.type_meta(tid).name).to_string();
        Some((uri, name))
    }

    fn from_type(doc: &DocAnalysis, tid: TypeId) -> Option<Self> {
        let (def_uri, name) = Self::type_uri_and_name(doc, tid)?;
        Some(RenameTarget::Type { def_uri, name })
    }

    fn from_type_name(doc: &DocAnalysis, name: &str) -> Option<Self> {
        let sym = doc.index.interner.lookup(name)?;
        let &tid = doc.index.type_by_name.get(&sym)?;
        Self::from_type(doc, tid)
    }

    fn struct_field(doc: &DocAnalysis, tid: TypeId, field_name: &str) -> Option<Self> {
        let (struct_uri, struct_name) = Self::type_uri_and_name(doc, tid)?;
        Some(RenameTarget::StructField {
            struct_uri,
            struct_name,
            field_name: field_name.to_string(),
        })
    }

    fn enum_variant(doc: &DocAnalysis, tid: TypeId, variant_name: &str) -> Option<Self> {
        let (enum_uri, enum_name) = Self::type_uri_and_name(doc, tid)?;
        Some(RenameTarget::EnumVariant {
            enum_uri,
            enum_name,
            variant_name: variant_name.to_string(),
        })
    }

    fn flag_variant(doc: &DocAnalysis, tid: TypeId, variant_name: &str) -> Option<Self> {
        let (flag_uri, flag_name) = Self::type_uri_and_name(doc, tid)?;
        Some(RenameTarget::FlagVariant {
            flag_uri,
            flag_name,
            variant_name: variant_name.to_string(),
        })
    }

    fn set_field(doc: &DocAnalysis, fid: FnId, field_name: &str) -> Option<Self> {
        let sig = doc.index.fns.get(fid.0 as usize)?;
        let def_uri = doc.file_for(sig.header_span.file)?.uri.clone();
        let owner_type = sig
            .owner_type
            .map(|ot| doc.index.interner.resolve(doc.index.type_meta(ot).name).to_string());
        let fn_name = doc.index.interner.resolve(sig.name).to_string();
        Some(RenameTarget::SetField {
            def_uri,
            owner_type,
            fn_name,
            field_name: field_name.to_string(),
        })
    }

    fn resolve_in_doc<'a>(&'a self, doc: &DocAnalysis) -> Option<DocTarget<'a>> {
        let find_fn = |def_uri: &str, owner_type: Option<&str>, name: &str| -> Option<FnId> {
            doc.index.fns.iter().enumerate().find_map(|(i, sig)| {
                if doc.index.interner.resolve(sig.name) != name {
                    return None;
                }
                let sig_owner = sig
                    .owner_type
                    .map(|ot| doc.index.interner.resolve(doc.index.type_meta(ot).name));
                if sig_owner != owner_type {
                    return None;
                }
                doc.file_for(sig.header_span.file)
                    .is_some_and(|f| f.uri == def_uri)
                    .then_some(FnId(i as u32))
            })
        };
        let find_type = |def_uri: &str, name: &str| -> Option<TypeId> {
            let sym = doc.index.interner.lookup(name)?;
            let &tid = doc.index.type_by_name.get(&sym)?;
            let sp = doc.type_spans.get(&tid)?;
            doc.file_for(sp.file)
                .is_some_and(|f| f.uri == def_uri)
                .then_some(tid)
        };

        match self {
            RenameTarget::Local { fid, lid, name } => Some(DocTarget::Local {
                fid: *fid,
                lid: *lid,
                name,
            }),
            RenameTarget::Function {
                def_uri,
                owner_type,
                name,
            } => Some(DocTarget::Function {
                fid: find_fn(def_uri, owner_type.as_deref(), name)?,
                has_owner: owner_type.is_some(),
                name,
            }),
            RenameTarget::Type { def_uri, name } => Some(DocTarget::Type {
                tid: find_type(def_uri, name)?,
                name,
            }),
            RenameTarget::StructField {
                struct_uri,
                struct_name,
                field_name,
            } => Some(DocTarget::StructField {
                tid: find_type(struct_uri, struct_name)?,
                field_name,
            }),
            RenameTarget::EnumVariant {
                enum_uri,
                enum_name,
                variant_name,
            } => Some(DocTarget::EnumVariant {
                tid: find_type(enum_uri, enum_name)?,
                variant_name,
            }),
            RenameTarget::FlagVariant {
                flag_uri,
                flag_name,
                variant_name,
            } => Some(DocTarget::FlagVariant {
                tid: find_type(flag_uri, flag_name)?,
                variant_name,
            }),
            RenameTarget::Const { def_uri, name } => {
                let sym = doc.index.interner.lookup(name)?;
                let sp = doc.const_spans.get(&sym)?;
                doc.file_for(sp.file)
                    .is_some_and(|f| f.uri == *def_uri)
                    .then_some(DocTarget::Const { sym, name })
            }
            RenameTarget::SetField {
                def_uri,
                owner_type,
                fn_name,
                field_name,
            } => Some(DocTarget::SetField {
                fid: find_fn(def_uri, owner_type.as_deref(), fn_name)?,
                field_name,
            }),
        }
    }
}

fn is_valid_rename_ident(s: &str) -> bool {
    if s.is_empty() {
        return false;
    }
    let mut toks = Tokens::new();
    let mut diags = DiagBag::new();
    lex_slice(s, 0, s.len() as u32, FileId(0), 0, &mut toks, &mut diags);
    !diags.has_errors()
        && toks
            .items
            .first()
            .is_some_and(|t| t.kind == TokKind::Ident && t.start == 0 && t.end as usize == s.len())
}

/// Parses a `Type.method` qualified rename target (e.g., renaming free `split_rect_h`
/// into `Rect.split_h`).
fn parse_qualified_fn_rename(s: &str) -> Option<(&str, &str)> {
    let (owner, method) = s.split_once('.')?;
    (is_valid_rename_ident(owner) && is_valid_rename_ident(method)).then_some((owner, method))
}

/// Fast word-boundary pre-filter to avoid analyzing files/bodies that cannot
/// possibly reference `name`.
fn src_contains_ident(src: &str, name: &str) -> bool {
    if name.is_empty() || src.len() < name.len() {
        return false;
    }
    let bytes = src.as_bytes();
    let nlen = name.len();
    let mut pos = 0usize;
    while let Some(rel) = src[pos..].find(name) {
        let idx = pos + rel;
        let before_ok = idx == 0 || !is_ident_byte(bytes[idx - 1]);
        let after_ok = idx + nlen >= bytes.len() || !is_ident_byte(bytes[idx + nlen]);
        if before_ok && after_ok {
            return true;
        }
        pos = idx + 1;
    }
    false
}

/// Lexes `span` and returns the first (or last) `TokKind::Ident` matching `name`,
/// ignoring comments and string literals.
fn find_ident_span(src: &str, span: Span, name: &str, last: bool) -> Option<Span> {
    let start = (span.start as usize).min(src.len());
    let end = (span.end as usize).min(src.len());
    if start >= end || name.is_empty() {
        return None;
    }
    let mut toks = Tokens::new();
    let mut diags = DiagBag::new();
    lex_slice(src, start as u32, end as u32, span.file, 0, &mut toks, &mut diags);
    let mut found = None;
    for tok in &toks.items {
        if tok.kind == TokKind::Ident
            && tok.end > tok.start
            && &src[tok.start as usize..tok.end as usize] == name
        {
            let sp = Span::new(span.file, tok.start, tok.end);
            if !last {
                return Some(sp);
            }
            found = Some(sp);
        }
    }
    found
}

/// Restricts search to the first header line of a top-level declaration (`struct Foo:`,
/// `enum Foo:`, `const FOO = ...`) so comments or body tokens cannot match.
fn decl_header_ident_span(src: &str, item_span: Span, name: &str) -> Option<Span> {
    let start = (item_span.start as usize).min(src.len());
    let end = (item_span.end as usize).min(src.len());
    if start >= end {
        return None;
    }
    let line_end = src[start..end]
        .find('\n')
        .map(|nl| start + nl)
        .unwrap_or(end);
    find_ident_span(src, Span::new(item_span.file, start as u32, line_end as u32), name, false)
}

fn fn_header_ident_span(
    src: &str,
    hdr_span: Span,
    name: &str,
    want_owner: bool,
    has_owner: bool,
) -> Option<Span> {
    let start = (hdr_span.start as usize).min(src.len());
    let end = (hdr_span.end as usize).min(src.len());
    if start >= end {
        return None;
    }
    let mut toks = Tokens::new();
    let mut diags = DiagBag::new();
    lex_slice(src, start as u32, end as u32, hdr_span.file, 0, &mut toks, &mut diags);

    let prefix_end = toks
        .items
        .iter()
        .position(|t| matches!(t.kind, TokKind::LParen | TokKind::Colon))
        .unwrap_or(toks.items.len());
    let prefix = &toks.items[..prefix_end];

    let search = if want_owner || has_owner {
        let dot = prefix.iter().position(|t| t.kind == TokKind::Dot)?;
        if want_owner {
            &prefix[..dot]
        } else {
            &prefix[dot + 1..]
        }
    } else {
        prefix
    };

    let mut found = None;
    for tok in search {
        if tok.kind == TokKind::Ident
            && tok.end > tok.start
            && &src[tok.start as usize..tok.end as usize] == name
        {
            let sp = Span::new(hdr_span.file, tok.start, tok.end);
            if !want_owner && has_owner {
                return Some(sp);
            }
            found = Some(sp);
        }
    }
    found
}

fn field_member_span(src: &str, expr_span: Span, recv_span: Span, member_name: &str) -> Option<Span> {
    let search = Span::new(expr_span.file, recv_span.end.min(expr_span.end), expr_span.end);
    find_ident_span(src, search, member_name, true)
}

fn walk_type_ref(tr: &TypeRef, f: &mut impl FnMut(&TypeRef)) {
    f(tr);
    match &tr.kind {
        TypeRefKind::Generic(_, args) => {
            for a in args {
                walk_type_ref(a, f);
            }
        }
        TypeRefKind::Slice(inner) | TypeRefKind::MutSlice(inner) | TypeRefKind::Array(inner, _) => {
            walk_type_ref(inner, f);
        }
        TypeRefKind::Tuple(elems) => {
            for e in elems {
                walk_type_ref(e, f);
            }
        }
        TypeRefKind::FnPtr { params, ret, .. } => {
            for (_, p) in params {
                walk_type_ref(p, f);
            }
            if let Some(r) = ret {
                walk_type_ref(r, f);
            }
        }
        TypeRefKind::Named(_) | TypeRefKind::Qualified(_, _) | TypeRefKind::ConstInt(_) => {}
    }
}

fn resolve_type_ref_target_at(
    doc: &DocAnalysis,
    fa: Option<&FnAnalysis>,
    tr: &TypeRef,
    offset: u32,
    word: &str,
) -> Option<RenameTarget> {
    let inner = find_type_ref_at(tr, offset)?;
    let (TypeRefKind::Named(sym)
    | TypeRefKind::Generic(sym, _)
    | TypeRefKind::Qualified(_, sym)) = inner.kind
    else {
        return None;
    };
    let tname = match fa {
        Some(f) => f.resolve_sym(&doc.index, sym),
        None => doc.index.interner.resolve(sym),
    };
    (tname == word)
        .then(|| RenameTarget::from_type_name(doc, tname))
        .flatten()
}

fn collect_local_uses(
    src: &str,
    fa: &FnAnalysis,
    lid: LocalId,
    name: &str,
    include_decl: bool,
    out: &mut Vec<Span>,
) {
    if include_decl {
        if let Some(local) = fa.typed.locals.get(lid.0 as usize) {
            if let Some(sp) = find_ident_span(src, local.span, name, false) {
                out.push(sp);
            }
        }
    }
    for (ei, expr) in fa.ast.exprs.iter().enumerate() {
        if matches!(expr.kind, ExprKind::Ident(_)) && fa.typed.expr_locals.get(ei) == Some(&Some(lid)) {
            if let Some(sp) = find_ident_span(src, expr.span, name, false) {
                out.push(sp);
            }
        }
    }
}

fn resolve_rename_target(doc: &DocAnalysis, offset: u32) -> Option<(RenameTarget, Span)> {
    let (word, wstart, wend) = word_at_offset(doc.active_src(), offset)?;
    if !is_valid_rename_ident(word) {
        return None;
    }
    let word_span = Span::new(FileId(0), wstart, wend);
    let src = &doc.combined_src;

    // 1. Top-level declarations in FileId(0).
    for item in &doc.items {
        match item {
            TopItem::Callable(hdr) if hdr.header_span.file == FileId(0) && span_contains(hdr.header_span, offset) => {
                let fn_name = doc.index.interner.resolve(hdr.name);
                let owner_name = hdr.owner_type.map(|o| doc.index.interner.resolve(o));
                let fid = doc
                    .index
                    .fns
                    .iter()
                    .position(|s| s.header_span == hdr.header_span)
                    .map(|i| FnId(i as u32));

                if let Some(oname) = owner_name {
                    if let Some(osp) = fn_header_ident_span(src, hdr.header_span, oname, true, true) {
                        if span_contains(osp, offset) {
                            return RenameTarget::from_type_name(doc, oname).map(|t| (t, osp));
                        }
                    }
                }
                if let Some(nsp) = fn_header_ident_span(src, hdr.header_span, fn_name, false, owner_name.is_some()) {
                    if span_contains(nsp, offset) {
                        return fid.and_then(|f| RenameTarget::from_fn(doc, f)).map(|t| (t, nsp));
                    }
                }
                for (pi, p) in hdr.params.iter().enumerate() {
                    if !span_contains(p.span, offset) {
                        continue;
                    }
                    if let Some(t) = resolve_type_ref_target_at(doc, None, &p.ty, offset, word) {
                        return Some((t, word_span));
                    }
                    let pname = doc.index.interner.resolve(p.name);
                    if word == pname {
                        if let Some(fid) = fid {
                            if doc
                                .fn_analyses
                                .iter()
                                .find(|f| f.fid == fid)
                                .is_some_and(|fa| pi < fa.typed.locals.len())
                            {
                                return Some((
                                    RenameTarget::Local {
                                        fid,
                                        lid: LocalId(pi as u32),
                                        name: pname.to_string(),
                                    },
                                    word_span,
                                ));
                            }
                        }
                    }
                }
                if let Some(rt) = &hdr.ret_ty {
                    if let Some(t) = resolve_type_ref_target_at(doc, None, rt, offset, word) {
                        return Some((t, word_span));
                    }
                }
            }
            TopItem::ExternBlock(fns, sp) if sp.file == FileId(0) && span_contains(*sp, offset) => {
                for ef in fns {
                    if !span_contains(ef.span, offset) {
                        continue;
                    }
                    let ename = doc.index.interner.resolve(ef.name);
                    if let Some(nsp) = fn_header_ident_span(src, ef.span, ename, false, false) {
                        if span_contains(nsp, offset) {
                            return doc
                                .index
                                .fns
                                .iter()
                                .position(|s| s.header_span == ef.span)
                                .and_then(|fi| RenameTarget::from_fn(doc, FnId(fi as u32)))
                                .map(|t| (t, nsp));
                        }
                    }
                    for p in &ef.params {
                        if let Some(t) = resolve_type_ref_target_at(doc, None, &p.ty, offset, word) {
                            return Some((t, word_span));
                        }
                    }
                    if let Some(rt) = &ef.ret_ty {
                        if let Some(t) = resolve_type_ref_target_at(doc, None, rt, offset, word) {
                            return Some((t, word_span));
                        }
                    }
                }
            }
            TopItem::Struct(s) if s.span.file == FileId(0) && span_contains(s.span, offset) => {
                for attr in &s.attrs {
                    if span_contains(attr.span, offset) {
                        for arg in &attr.args {
                            if let AttrArg::Ident(arg_sym) = *arg {
                                if word == doc.index.interner.resolve(arg_sym) {
                                    if let Some(&fid) = doc.index.fn_by_name.get(&arg_sym) {
                                        return RenameTarget::from_fn(doc, fid).map(|t| (t, word_span));
                                    }
                                }
                            }
                        }
                    }
                }
                for f in &s.fields {
                    if !span_contains(f.span, offset) {
                        continue;
                    }
                    if let Some(t) = resolve_type_ref_target_at(doc, None, &f.ty, offset, word) {
                        return Some((t, word_span));
                    }
                    let fname = doc.index.interner.resolve(f.name);
                    if let Some(fsp) = decl_header_ident_span(src, f.span, fname) {
                        if span_contains(fsp, offset) {
                            if let Some(&tid) = doc.index.type_by_name.get(&s.name) {
                                return RenameTarget::struct_field(doc, tid, fname).map(|t| (t, fsp));
                            }
                        }
                    }
                }
                let sname = doc.index.interner.resolve(s.name);
                if let Some(hsp) = decl_header_ident_span(src, s.span, sname) {
                    if span_contains(hsp, offset) {
                        if let Some(&tid) = doc.index.type_by_name.get(&s.name) {
                            return RenameTarget::from_type(doc, tid).map(|t| (t, hsp));
                        }
                    }
                }
            }
            TopItem::Enum(e) if e.span.file == FileId(0) && span_contains(e.span, offset) => {
                for v in &e.variants {
                    if !span_contains(v.span, offset) {
                        continue;
                    }
                    for pt in &v.payload {
                        if let Some(t) = resolve_type_ref_target_at(doc, None, pt, offset, word) {
                            return Some((t, word_span));
                        }
                    }
                    let vname = doc.index.interner.resolve(v.name);
                    if let Some(vsp) = decl_header_ident_span(src, v.span, vname) {
                        if span_contains(vsp, offset) {
                            if let Some(&tid) = doc.index.type_by_name.get(&e.name) {
                                return RenameTarget::enum_variant(doc, tid, vname).map(|t| (t, vsp));
                            }
                        }
                    }
                }
                let ename = doc.index.interner.resolve(e.name);
                if let Some(hsp) = decl_header_ident_span(src, e.span, ename) {
                    if span_contains(hsp, offset) {
                        if let Some(&tid) = doc.index.type_by_name.get(&e.name) {
                            return RenameTarget::from_type(doc, tid).map(|t| (t, hsp));
                        }
                    }
                }
            }
            TopItem::Flags(f) if f.span.file == FileId(0) && span_contains(f.span, offset) => {
                for v in &f.variants {
                    if !span_contains(v.span, offset) {
                        continue;
                    }
                    let vname = doc.index.interner.resolve(v.name);
                    if let Some(vsp) = decl_header_ident_span(src, v.span, vname) {
                        if span_contains(vsp, offset) {
                            if let Some(&tid) = doc.index.type_by_name.get(&f.name) {
                                return RenameTarget::flag_variant(doc, tid, vname).map(|t| (t, vsp));
                            }
                        }
                    }
                }
                let fname = doc.index.interner.resolve(f.name);
                if let Some(hsp) = decl_header_ident_span(src, f.span, fname) {
                    if span_contains(hsp, offset) {
                        if let Some(&tid) = doc.index.type_by_name.get(&f.name) {
                            return RenameTarget::from_type(doc, tid).map(|t| (t, hsp));
                        }
                    }
                }
            }
            TopItem::View(v) if v.span.file == FileId(0) && span_contains(v.span, offset) => {
                let vname = doc.index.interner.resolve(v.name);
                if let Some(hsp) = decl_header_ident_span(src, v.span, vname) {
                    if span_contains(hsp, offset) {
                        if let Some(&tid) = doc.index.type_by_name.get(&v.name) {
                            return RenameTarget::from_type(doc, tid).map(|t| (t, hsp));
                        }
                    }
                }
            }
            TopItem::DistinctType(d) if d.span.file == FileId(0) && span_contains(d.span, offset) => {
                if let Some(t) = resolve_type_ref_target_at(doc, None, &d.underlying, offset, word) {
                    return Some((t, word_span));
                }
                let dname = doc.index.interner.resolve(d.name);
                if let Some(hsp) = decl_header_ident_span(src, d.span, dname) {
                    if span_contains(hsp, offset) {
                        if let Some(&tid) = doc.index.type_by_name.get(&d.name) {
                            return RenameTarget::from_type(doc, tid).map(|t| (t, hsp));
                        }
                    }
                }
            }
            TopItem::Const(c) if c.span.file == FileId(0) && span_contains(c.span, offset) => {
                if let Some(ty) = &c.ty {
                    if let Some(t) = resolve_type_ref_target_at(doc, None, ty, offset, word) {
                        return Some((t, word_span));
                    }
                }
                let cname = doc.index.interner.resolve(c.name);
                if let Some(hsp) = decl_header_ident_span(src, c.span, cname) {
                    if span_contains(hsp, offset) {
                        return Some((
                            RenameTarget::Const {
                                def_uri: doc.active_file().uri.clone(),
                                name: cname.to_string(),
                            },
                            hsp,
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    // 2. Inside a function body.
    let fa = doc.enclosing_fn(offset)?;
    let sig = &doc.index.fns[fa.fid.0 as usize];

    for tr in &fa.ast.type_refs {
        if let Some(t) = resolve_type_ref_target_at(doc, Some(fa), tr, offset, word) {
            return Some((t, word_span));
        }
    }

    for pat in &fa.ast.pats {
        if !span_contains(pat.span, offset) {
            continue;
        }
        match &pat.kind {
            PatKind::Qualified(ty_sym, var_sym) | PatKind::Call(ty_sym, Some(var_sym), _) => {
                let tname = fa.resolve_sym(&doc.index, *ty_sym);
                let vname = fa.resolve_sym(&doc.index, *var_sym);
                if word == tname {
                    return RenameTarget::from_type_name(doc, tname).map(|t| (t, word_span));
                } else if word == vname {
                    let tsym = doc.index.interner.lookup(tname)?;
                    let &tid = doc.index.type_by_name.get(&tsym)?;
                    return RenameTarget::enum_variant(doc, tid, vname).map(|t| (t, word_span));
                }
            }
            PatKind::Ident(sym) => {
                let bname = fa.resolve_sym(&doc.index, *sym);
                if word == bname {
                    if let Some((li, _)) = fa.typed.locals.iter().enumerate().find(|(_, l)| {
                        fa.resolve_sym(&doc.index, l.name) == bname
                            && span_contains(pat.span, l.span.start)
                    }) {
                        return Some((
                            RenameTarget::Local {
                                fid: fa.fid,
                                lid: LocalId(li as u32),
                                name: bname.to_string(),
                            },
                            word_span,
                        ));
                    }
                }
            }
            _ => {}
        }
    }

    // Enclosing call: named StructInit args or callee (`fn`, `Type.fn`, `x.ufcs`, `.set_field`, `Type(...)`, `Enum.Var(...)`).
    if let Some(call_eid) = find_enclosing_call(&fa.ast, offset) {
        if let Some(&rc) = fa.typed.call_targets.get(call_eid.0 as usize) {
            if let ExprKind::Call { callee, args, .. } = fa.ast.exprs[call_eid.0 as usize].kind {
                if let ResolvedCall::StructInit(tid) = rc {
                    for arg in &fa.ast.call_args[args.as_usize()] {
                        if let Some(nsym) = arg.name {
                            let aname = fa.resolve_sym(&doc.index, nsym);
                            if span_contains(arg.span, offset)
                                && offset < fa.ast.exprs[arg.expr.0 as usize].span.start
                                && word == aname
                            {
                                return RenameTarget::struct_field(doc, tid, aname).map(|t| (t, word_span));
                            }
                        }
                    }
                }
                let callee_expr = &fa.ast.exprs[callee.0 as usize];
                if span_contains(callee_expr.span, offset) {
                    let on_member = match callee_expr.kind {
                        ExprKind::Field(recv, _) => offset >= fa.ast.exprs[recv.0 as usize].span.end,
                        _ => true,
                    };
                    if on_member {
                        let target = match rc {
                            ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. } => {
                                RenameTarget::from_fn(doc, fid)
                            }
                            ResolvedCall::SetOverride { root_fn, field_idx, .. } => doc.index.fns
                                [root_fn.0 as usize]
                                .set_fields
                                .get(field_idx as usize)
                                .and_then(|sf| {
                                    RenameTarget::set_field(
                                        doc,
                                        root_fn,
                                        doc.index.interner.resolve(sf.name),
                                    )
                                }),
                            ResolvedCall::StructInit(tid)
        | ResolvedCall::DistinctInit(tid)
        | ResolvedCall::SimdSplat(tid)
        | ResolvedCall::SimdLoad(tid) => {
                                RenameTarget::from_type(doc, tid)
                            }
                            ResolvedCall::EnumInit { enum_ty, variant_idx } => {
                                match &doc.index.type_meta(enum_ty).kind {
                                    TypeKind::Enum(em) => em.variants.get(variant_idx as usize).and_then(|v| {
                                        RenameTarget::enum_variant(
                                            doc,
                                            enum_ty,
                                            doc.index.interner.resolve(v.name),
                                        )
                                    }),
                                    _ => None,
                                }
                            }
                            _ => None,
                        };
                        if let Some(t) = target {
                            return Some((t, word_span));
                        }
                    } else if let ExprKind::Field(recv, _) = callee_expr.kind {
                        if let ExprKind::Ident(sym) = fa.ast.exprs[recv.0 as usize].kind {
                            let rname = fa.resolve_sym(&doc.index, sym);
                            if word == rname {
                                if let Some(t) = RenameTarget::from_type_name(doc, rname) {
                                    return Some((t, word_span));
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // Innermost expression (field access, enum/flag variant, local, const, type, fn).
    if let Some(eid) = find_innermost_expr(&fa.ast, offset) {
        let expr = &fa.ast.exprs[eid.0 as usize];
        match &expr.kind {
            ExprKind::Field(recv, field_sym) if offset >= fa.ast.exprs[recv.0 as usize].span.end => {
                let fname = fa.resolve_sym(&doc.index, *field_sym);
                if let Some(&rf) = fa.typed.field_targets.get(eid.0 as usize) {
                    let target = match rf {
                        ResolvedField::StructField { .. } => fa
                            .typed
                            .expr_types
                            .get(recv.0 as usize)
                            .and_then(|&recv_ty| RenameTarget::struct_field(doc, recv_ty, fname)),
                        ResolvedField::TableCol { tbl_ty, .. } => {
                            match &fa.typed.type_meta(&doc.index, tbl_ty).kind {
                                TypeKind::Table(tm) => RenameTarget::struct_field(doc, tm.row_ty, fname),
                                _ => None,
                            }
                        }
                        ResolvedField::EnumUnitVariant { enum_ty, .. } => {
                            RenameTarget::enum_variant(doc, enum_ty, fname)
                        }
                        ResolvedField::FlagVariant { flag_ty, .. } => {
                            RenameTarget::flag_variant(doc, flag_ty, fname)
                        }
                        _ => None,
                    };
                    if let Some(t) = target {
                        return Some((t, word_span));
                    }
                }
            }
            ExprKind::Ident(sym) => {
                if let Some(Some(lid)) = fa.typed.expr_locals.get(eid.0 as usize) {
                    if let Some(local) = fa.typed.locals.get(lid.0 as usize) {
                        let lname = fa.resolve_sym(&doc.index, local.name);
                        if sig.set_fields.iter().any(|sf| doc.index.interner.resolve(sf.name) == lname) {
                            if let Some(t) = RenameTarget::set_field(doc, fa.fid, lname) {
                                return Some((t, word_span));
                            }
                        }
                        return Some((
                            RenameTarget::Local {
                                fid: fa.fid,
                                lid: *lid,
                                name: lname.to_string(),
                            },
                            word_span,
                        ));
                    }
                }
                let name = fa.resolve_sym(&doc.index, *sym);
                if let Some(csym) = doc.index.interner.lookup(name) {
                    if let Some(&csp) = doc.const_spans.get(&csym) {
                        if let Some(f) = doc.file_for(csp.file) {
                            return Some((
                                RenameTarget::Const {
                                    def_uri: f.uri.clone(),
                                    name: name.to_string(),
                                },
                                word_span,
                            ));
                        }
                    }
                    if let Some(t) = RenameTarget::from_type_name(doc, name) {
                        return Some((t, word_span));
                    }
                    if let Some(&fid) = doc.index.fn_by_name.get(&csym) {
                        if let Some(t) = RenameTarget::from_fn(doc, fid) {
                            return Some((t, word_span));
                        }
                    }
                }
            }
            _ => {}
        }
    }

    // Local declaration site (`x = ...`, `loop i in ...`, `with ... as a:`, `set x: T = ...`).
    for (li, local) in fa.typed.locals.iter().enumerate() {
        if span_contains(local.span, offset) {
            let lname = fa.resolve_sym(&doc.index, local.name);
            if word == lname {
                if sig.set_fields.iter().any(|sf| doc.index.interner.resolve(sf.name) == lname) {
                    if let Some(t) = RenameTarget::set_field(doc, fa.fid, lname) {
                        return Some((t, word_span));
                    }
                }
                return Some((
                    RenameTarget::Local {
                        fid: fa.fid,
                        lid: LocalId(li as u32),
                        name: lname.to_string(),
                    },
                    word_span,
                ));
            }
        }
    }

    None
}

fn analyze_file_bodies(doc: &DocAnalysis, file_id: FileId, filter_name: &str) -> Vec<FnAnalysis> {
    let mut out = Vec::new();
    let mut toks = Tokens::new();
    let mut p_scratch = ParserScratch::default();
    let mut s_scratch = SemaScratch::default();
    let base_len = doc.index.interner.len() as u32;

    for (fi, sig) in doc.index.fns.iter().enumerate() {
        if sig.is_extern || sig.header_span.file != file_id {
            continue;
        }
        let bstart = (sig.body_span.start as usize).min(doc.combined_src.len());
        let bend = (sig.body_span.end as usize).min(doc.combined_src.len());
        if bstart >= bend || !src_contains_ident(&doc.combined_src[bstart..bend], filter_name) {
            continue;
        }
        let fid = FnId(fi as u32);
        let mut ast = AstArena::new();
        let mut typed = TypedBody::new();
        let mut local_interner = LocalInterner::new(&doc.index.interner);
        let mut fn_diags = DiagBag::new();
        let parsed = parse_body_with_scratch(
            &doc.combined_src,
            sig.body_span,
            &mut toks,
            &mut ast,
            &mut p_scratch,
            &mut local_interner,
            &mut fn_diags,
        );
        let mut sema_diags = DiagBag::new();
        check_body_with_scratch(
            &doc.combined_src,
            &doc.index,
            &local_interner,
            fid,
            &ast,
            parsed,
            &mut s_scratch,
            &mut typed,
            &mut sema_diags,
        );
        let local_syms = collect_local_syms(&ast, &typed, base_len, &local_interner);
        out.push(FnAnalysis {
            fid,
            parsed,
            has_errors: fn_diags.has_errors() || sema_diags.has_errors(),
            ast,
            typed,
            local_syms,
        });
    }
    out
}

fn collect_spans_in_type_ref(
    doc: &DocAnalysis,
    fa: Option<&FnAnalysis>,
    tr: &TypeRef,
    dt: DocTarget<'_>,
    out: &mut Vec<Span>,
) {
    let resolve = |sym: SymId| -> &str {
        match fa {
            Some(f) => f.resolve_sym(&doc.index, sym),
            None => doc.index.interner.resolve(sym),
        }
    };
    walk_type_ref(tr, &mut |node| match dt {
        DocTarget::Type { name, .. } => match &node.kind {
            TypeRefKind::Named(sym) | TypeRefKind::Generic(sym, _) if resolve(*sym) == name => {
                if let Some(sp) = find_ident_span(&doc.combined_src, node.span, name, false) {
                    out.push(sp);
                }
            }
            TypeRefKind::Qualified(_, sym) if resolve(*sym) == name => {
                if let Some(sp) = find_ident_span(&doc.combined_src, node.span, name, true) {
                    out.push(sp);
                }
            }
            _ => {}
        },
        DocTarget::Const { name, .. } => {
            if let TypeRefKind::Array(_, ArrayLen::Const(sym)) = &node.kind {
                if resolve(*sym) == name {
                    if let Some(sp) = find_ident_span(&doc.combined_src, node.span, name, true) {
                        out.push(sp);
                    }
                }
            }
        }
        _ => {}
    });
}

struct RenameSpans {
    /// Spans replaced with the full `new_name` (e.g. `Rect.split_h`).
    full: Vec<Span>,
    /// UFCS call-site member spans (`r.foo(...)`), replaced with just the method
    /// name (`split_h`) when renaming a free function to `Type.method`.
    ufcs: Vec<Span>,
}

fn collect_rename_spans_in_file(
    doc: &DocAnalysis,
    target: &RenameTarget,
    file_id: FileId,
    fn_analyses: &[FnAnalysis],
    include_decl: bool,
) -> RenameSpans {
    let mut out = Vec::new();
    let mut ufcs_out = Vec::new();
    let Some(dt) = target.resolve_in_doc(doc) else {
        return RenameSpans { full: out, ufcs: ufcs_out };
    };
    let src = &doc.combined_src;

    if let DocTarget::Local { fid, lid, name } = dt {
        if file_id == FileId(0) {
            if let Some(fa) = fn_analyses.iter().find(|f| f.fid == fid) {
                collect_local_uses(src, fa, lid, name, include_decl, &mut out);
            }
        }
        return RenameSpans { full: out, ufcs: ufcs_out };
    }

    let type_decl_matches = |sym: SymId, target_tid: TypeId| -> bool {
        doc.index.type_by_name.get(&sym) == Some(&target_tid)
    };

    // 1. Top-level items in `file_id`.
    for item in &doc.items {
        match item {
            TopItem::Callable(hdr) if hdr.header_span.file == file_id => match dt {
                DocTarget::Function { fid, has_owner, name } => {
                    if include_decl && doc.index.fns[fid.0 as usize].header_span == hdr.header_span {
                        if let Some(sp) = fn_header_ident_span(src, hdr.header_span, name, false, has_owner) {
                            out.push(sp);
                        }
                    }
                }
                DocTarget::Type { tid, name } => {
                    if let Some(osym) = hdr.owner_type {
                        if type_decl_matches(osym, tid) {
                            if let Some(sp) = fn_header_ident_span(src, hdr.header_span, name, true, true) {
                                out.push(sp);
                            }
                        }
                    }
                    for p in &hdr.params {
                        collect_spans_in_type_ref(doc, None, &p.ty, dt, &mut out);
                    }
                    if let Some(rt) = &hdr.ret_ty {
                        collect_spans_in_type_ref(doc, None, rt, dt, &mut out);
                    }
                }
                DocTarget::Const { .. } => {
                    for p in &hdr.params {
                        collect_spans_in_type_ref(doc, None, &p.ty, dt, &mut out);
                    }
                    if let Some(rt) = &hdr.ret_ty {
                        collect_spans_in_type_ref(doc, None, rt, dt, &mut out);
                    }
                }
                _ => {}
            },
            TopItem::ExternBlock(fns, sp) if sp.file == file_id => {
                for ef in fns {
                    match dt {
                        DocTarget::Function { fid, has_owner: false, name }
                            if include_decl && doc.index.fns[fid.0 as usize].header_span == ef.span =>
                        {
                            if let Some(nsp) = fn_header_ident_span(src, ef.span, name, false, false) {
                                out.push(nsp);
                            }
                        }
                        DocTarget::Type { .. } | DocTarget::Const { .. } => {
                            for p in &ef.params {
                                collect_spans_in_type_ref(doc, None, &p.ty, dt, &mut out);
                            }
                            if let Some(rt) = &ef.ret_ty {
                                collect_spans_in_type_ref(doc, None, rt, dt, &mut out);
                            }
                        }
                        _ => {}
                    }
                }
            }
            TopItem::Struct(s) if s.span.file == file_id => match dt {
                DocTarget::Type { tid, name } => {
                    if include_decl && type_decl_matches(s.name, tid) {
                        if let Some(sp) = decl_header_ident_span(src, s.span, name) {
                            out.push(sp);
                        }
                    }
                    for f in &s.fields {
                        collect_spans_in_type_ref(doc, None, &f.ty, dt, &mut out);
                    }
                }
                DocTarget::StructField { tid, field_name }
                    if include_decl && type_decl_matches(s.name, tid) =>
                {
                    for f in &s.fields {
                        if doc.index.interner.resolve(f.name) == field_name {
                            if let Some(sp) = decl_header_ident_span(src, f.span, field_name) {
                                out.push(sp);
                            }
                        }
                    }
                }
                DocTarget::Function { fid, has_owner: false, name } => {
                    for attr in &s.attrs {
                        for arg in &attr.args {
                            if let AttrArg::Ident(arg_sym) = *arg {
                                if doc.index.fn_by_name.get(&arg_sym) == Some(&fid) {
                                    if let Some(sp) = find_ident_span(src, attr.span, name, true) {
                                        out.push(sp);
                                    }
                                }
                            }
                        }
                    }
                }
                DocTarget::Const { .. } => {
                    for f in &s.fields {
                        collect_spans_in_type_ref(doc, None, &f.ty, dt, &mut out);
                    }
                }
                _ => {}
            },
            TopItem::Enum(e) if e.span.file == file_id => match dt {
                DocTarget::Type { tid, name } => {
                    if include_decl && type_decl_matches(e.name, tid) {
                        if let Some(sp) = decl_header_ident_span(src, e.span, name) {
                            out.push(sp);
                        }
                    }
                    for v in &e.variants {
                        for pt in &v.payload {
                            collect_spans_in_type_ref(doc, None, pt, dt, &mut out);
                        }
                    }
                }
                DocTarget::EnumVariant { tid, variant_name }
                    if include_decl && type_decl_matches(e.name, tid) =>
                {
                    for v in &e.variants {
                        if doc.index.interner.resolve(v.name) == variant_name {
                            if let Some(sp) = decl_header_ident_span(src, v.span, variant_name) {
                                out.push(sp);
                            }
                        }
                    }
                }
                DocTarget::Const { .. } => {
                    for v in &e.variants {
                        for pt in &v.payload {
                            collect_spans_in_type_ref(doc, None, pt, dt, &mut out);
                        }
                    }
                }
                _ => {}
            },
            TopItem::Flags(f) if f.span.file == file_id => match dt {
                DocTarget::Type { tid, name } if include_decl && type_decl_matches(f.name, tid) => {
                    if let Some(sp) = decl_header_ident_span(src, f.span, name) {
                        out.push(sp);
                    }
                }
                DocTarget::FlagVariant { tid, variant_name }
                    if include_decl && type_decl_matches(f.name, tid) =>
                {
                    for v in &f.variants {
                        if doc.index.interner.resolve(v.name) == variant_name {
                            if let Some(sp) = decl_header_ident_span(src, v.span, variant_name) {
                                out.push(sp);
                            }
                        }
                    }
                }
                _ => {}
            },
            TopItem::View(v) if v.span.file == file_id => {
                if let DocTarget::Type { tid, name } = dt {
                    if include_decl && type_decl_matches(v.name, tid) {
                        if let Some(sp) = decl_header_ident_span(src, v.span, name) {
                            out.push(sp);
                        }
                    }
                }
            }
            TopItem::DistinctType(d) if d.span.file == file_id => match dt {
                DocTarget::Type { tid, name } => {
                    if include_decl && type_decl_matches(d.name, tid) {
                        if let Some(sp) = decl_header_ident_span(src, d.span, name) {
                            out.push(sp);
                        }
                    }
                    collect_spans_in_type_ref(doc, None, &d.underlying, dt, &mut out);
                }
                DocTarget::Const { .. } => {
                    collect_spans_in_type_ref(doc, None, &d.underlying, dt, &mut out);
                }
                _ => {}
            },
            TopItem::Const(c) if c.span.file == file_id => match dt {
                DocTarget::Const { sym, name } if include_decl && c.name == sym => {
                    if let Some(sp) = decl_header_ident_span(src, c.span, name) {
                        out.push(sp);
                    }
                }
                DocTarget::Type { .. } => {
                    if let Some(ty) = &c.ty {
                        collect_spans_in_type_ref(doc, None, ty, dt, &mut out);
                    }
                }
                _ => {}
            },
            _ => {}
        }
    }

    // 2. Function bodies in `file_id`.
    for fa in fn_analyses {
        if doc.index.fns[fa.fid.0 as usize].header_span.file != file_id {
            continue;
        }

        match dt {
            DocTarget::Type { .. } | DocTarget::Const { .. } => {
                for tr in &fa.ast.type_refs {
                    collect_spans_in_type_ref(doc, Some(fa), tr, dt, &mut out);
                }
            }
            DocTarget::SetField { fid, field_name } if fa.fid == fid => {
                if let Some((li, _)) = fa
                    .typed
                    .locals
                    .iter()
                    .enumerate()
                    .find(|(_, l)| fa.resolve_sym(&doc.index, l.name) == field_name)
                {
                    collect_local_uses(src, fa, LocalId(li as u32), field_name, include_decl, &mut out);
                }
            }
            _ => {}
        }

        // Patterns
        if matches!(dt, DocTarget::Type { .. } | DocTarget::EnumVariant { .. }) {
            for pat in &fa.ast.pats {
                let (PatKind::Qualified(ty_sym, var_sym) | PatKind::Call(ty_sym, Some(var_sym), _)) =
                    &pat.kind
                else {
                    continue;
                };
                let tname = fa.resolve_sym(&doc.index, *ty_sym);
                let pat_tid = doc
                    .index
                    .interner
                    .lookup(tname)
                    .and_then(|s| doc.index.type_by_name.get(&s).copied());
                match dt {
                    DocTarget::Type { tid, name } if pat_tid == Some(tid) => {
                        if let Some(sp) = find_ident_span(src, pat.span, name, false) {
                            out.push(sp);
                        }
                    }
                    DocTarget::EnumVariant { tid, variant_name }
                        if pat_tid == Some(tid)
                            && fa.resolve_sym(&doc.index, *var_sym) == variant_name =>
                    {
                        let after_ty = (pat.span.start + tname.len() as u32).min(pat.span.end);
                        let search = Span::new(pat.span.file, after_ty, pat.span.end);
                        if let Some(sp) = find_ident_span(src, search, variant_name, false) {
                            out.push(sp);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Expressions
        for (ei, expr) in fa.ast.exprs.iter().enumerate() {
            match &expr.kind {
                ExprKind::Call { callee, args, .. } => {
                    let Some(&rc) = fa.typed.call_targets.get(ei) else {
                        continue;
                    };
                    let callee_expr = &fa.ast.exprs[callee.0 as usize];
                    match (dt, rc) {
                        (
                            DocTarget::Function { fid, name, .. },
                            ResolvedCall::DirectFn(f),
                        ) if f == fid => {
                            let sp = match callee_expr.kind {
                                ExprKind::Field(recv, _) => field_member_span(
                                    src,
                                    callee_expr.span,
                                    fa.ast.exprs[recv.0 as usize].span,
                                    name,
                                ),
                                _ => find_ident_span(src, callee_expr.span, name, false),
                            };
                            if let Some(sp) = sp {
                                out.push(sp);
                            }
                        }
                        (
                            DocTarget::Function { fid, name, .. },
                            ResolvedCall::UfcsFn { fid: f, .. },
                        ) if f == fid => {
                            let sp = match callee_expr.kind {
                                ExprKind::Field(recv, _) => field_member_span(
                                    src,
                                    callee_expr.span,
                                    fa.ast.exprs[recv.0 as usize].span,
                                    name,
                                ),
                                _ => find_ident_span(src, callee_expr.span, name, false),
                            };
                            if let Some(sp) = sp {
                                ufcs_out.push(sp);
                            }
                        }
                        (
                            DocTarget::SetField { fid, field_name },
                            ResolvedCall::SetOverride { root_fn, field_idx, .. },
                        ) if root_fn == fid => {
                            let matches_sf = doc.index.fns[root_fn.0 as usize]
                                .set_fields
                                .get(field_idx as usize)
                                .is_some_and(|sf| doc.index.interner.resolve(sf.name) == field_name);
                            if matches_sf {
                                if let ExprKind::Field(recv, _) = callee_expr.kind {
                                    if let Some(sp) = field_member_span(
                                        src,
                                        callee_expr.span,
                                        fa.ast.exprs[recv.0 as usize].span,
                                        field_name,
                                    ) {
                                        out.push(sp);
                                    }
                                }
                            }
                        }
                        (
                            DocTarget::Type { tid, name },
                            ResolvedCall::StructInit(t) | ResolvedCall::DistinctInit(t),
                        ) if t == tid => {
                            let sp = match callee_expr.kind {
                                ExprKind::Field(recv, _) => field_member_span(
                                    src,
                                    callee_expr.span,
                                    fa.ast.exprs[recv.0 as usize].span,
                                    name,
                                ),
                                _ => find_ident_span(src, callee_expr.span, name, false),
                            };
                            if let Some(sp) = sp {
                                out.push(sp);
                            }
                        }
                        (DocTarget::Type { tid, name }, ResolvedCall::EnumInit { enum_ty, .. })
                            if enum_ty == tid =>
                        {
                            if let ExprKind::Field(recv, _) = callee_expr.kind {
                                if let Some(sp) =
                                    find_ident_span(src, fa.ast.exprs[recv.0 as usize].span, name, true)
                                {
                                    out.push(sp);
                                }
                            }
                        }
                        (DocTarget::Type { tid, name }, ResolvedCall::DirectFn(f))
                            if doc.index.fns[f.0 as usize].owner_type == Some(tid) =>
                        {
                            if let ExprKind::Field(recv, _) = callee_expr.kind {
                                if let Some(sp) =
                                    find_ident_span(src, fa.ast.exprs[recv.0 as usize].span, name, true)
                                {
                                    out.push(sp);
                                }
                            }
                        }
                        (DocTarget::StructField { tid, field_name }, ResolvedCall::StructInit(t))
                            if t == tid =>
                        {
                            for arg in &fa.ast.call_args[args.as_usize()] {
                                if arg.name.is_some_and(|ns| fa.resolve_sym(&doc.index, ns) == field_name) {
                                    let aend = fa.ast.exprs[arg.expr.0 as usize].span.start;
                                    let search = Span::new(arg.span.file, arg.span.start, aend.max(arg.span.start));
                                    if let Some(sp) = find_ident_span(src, search, field_name, false) {
                                        out.push(sp);
                                    }
                                }
                            }
                        }
                        (
                            DocTarget::EnumVariant { tid, variant_name },
                            ResolvedCall::EnumInit { enum_ty, variant_idx },
                        ) if enum_ty == tid => {
                            let matches_v = match &doc.index.type_meta(enum_ty).kind {
                                TypeKind::Enum(em) => em
                                    .variants
                                    .get(variant_idx as usize)
                                    .is_some_and(|v| doc.index.interner.resolve(v.name) == variant_name),
                                _ => false,
                            };
                            if matches_v {
                                if let ExprKind::Field(recv, _) = callee_expr.kind {
                                    if let Some(sp) = field_member_span(
                                        src,
                                        callee_expr.span,
                                        fa.ast.exprs[recv.0 as usize].span,
                                        variant_name,
                                    ) {
                                        out.push(sp);
                                    }
                                }
                            }
                        }
                        _ => {}
                    }
                }
                ExprKind::Field(recv, field_sym) => {
                    let Some(&rf) = fa.typed.field_targets.get(ei) else {
                        continue;
                    };
                    let fname = fa.resolve_sym(&doc.index, *field_sym);
                    let recv_span = fa.ast.exprs[recv.0 as usize].span;
                    match (dt, rf) {
                        (DocTarget::StructField { tid, field_name }, ResolvedField::StructField { .. })
                            if fname == field_name
                                && fa.typed.expr_types.get(recv.0 as usize) == Some(&tid) =>
                        {
                            if let Some(sp) = field_member_span(src, expr.span, recv_span, field_name) {
                                out.push(sp);
                            }
                        }
                        (DocTarget::StructField { tid, field_name }, ResolvedField::TableCol { tbl_ty, .. })
                            if fname == field_name =>
                        {
                            if let TypeKind::Table(tm) = &fa.typed.type_meta(&doc.index, tbl_ty).kind {
                                if tm.row_ty == tid {
                                    if let Some(sp) = field_member_span(src, expr.span, recv_span, field_name) {
                                        out.push(sp);
                                    }
                                }
                            }
                        }
                        (
                            DocTarget::EnumVariant { tid, variant_name },
                            ResolvedField::EnumUnitVariant { enum_ty, .. },
                        ) if enum_ty == tid && fname == variant_name => {
                            if let Some(sp) = field_member_span(src, expr.span, recv_span, variant_name) {
                                out.push(sp);
                            }
                        }
                        (
                            DocTarget::FlagVariant { tid, variant_name },
                            ResolvedField::FlagVariant { flag_ty, .. },
                        ) if flag_ty == tid && fname == variant_name => {
                            if let Some(sp) = field_member_span(src, expr.span, recv_span, variant_name) {
                                out.push(sp);
                            }
                        }
                        (
                            DocTarget::Type { tid, name },
                            ResolvedField::EnumUnitVariant { enum_ty: t, .. }
                            | ResolvedField::FlagVariant { flag_ty: t, .. },
                        ) if t == tid => {
                            if let Some(sp) = find_ident_span(src, recv_span, name, true) {
                                out.push(sp);
                            }
                        }
                        _ => {}
                    }
                }
                ExprKind::Ident(sym) => {
                    if let DocTarget::Const { name, .. } = dt {
                        if fa.resolve_sym(&doc.index, *sym) == name
                            && fa.typed.expr_locals.get(ei).copied().flatten().is_none()
                            && fa.typed.expr_consts.get(ei).copied().flatten().is_some()
                        {
                            if let Some(sp) = find_ident_span(src, expr.span, name, false) {
                                out.push(sp);
                            }
                        }
                    }
                }
                _ => {}
            }
        }
    }

    RenameSpans { full: out, ufcs: ufcs_out }
}

fn get_prepare_rename(doc: &DocAnalysis, line: u32, character: u32) -> JsonValue {
    let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, character);
    let Some((target, span)) = resolve_rename_target(doc, offset) else {
        return JsonValue::Null;
    };
    let range = doc.active_file().span_to_lsp_range(&doc.combined_src, span);
    object! {
        range: range,
        placeholder: target.name(),
    }
}

const MAX_WORKSPACE_RENAME_FILES: usize = 512;

fn collect_workspace_neo_files(dir: &Path, out: &mut Vec<PathBuf>) {
    if out.len() >= MAX_WORKSPACE_RENAME_FILES {
        return;
    }
    let Ok(entries) = std::fs::read_dir(dir) else {
        return;
    };
    for entry in entries.flatten() {
        if out.len() >= MAX_WORKSPACE_RENAME_FILES {
            return;
        }
        let Ok(ft) = entry.file_type() else {
            continue;
        };
        if ft.is_symlink() {
            continue;
        }
        let path = entry.path();
        if ft.is_dir() {
            if let Some(name) = path.file_name().and_then(|s| s.to_str()) {
                if matches!(name, ".git" | "target" | "node_modules") {
                    continue;
                }
            }
            collect_workspace_neo_files(&path, out);
        } else if path.extension().and_then(|s| s.to_str()) == Some("neo") {
            out.push(path);
        }
    }
}

const WORKSPACE_SCAN_TTL: std::time::Duration = std::time::Duration::from_secs(5);

#[derive(Default)]
struct WorkspaceIdentCache {
    root: Option<PathBuf>,
    last_scan: Option<std::time::Instant>,
    files: Vec<(PathBuf, PathBuf, String)>,
    idents: FxHashMap<PathBuf, (Option<std::time::SystemTime>, FxHashSet<String>)>,
}

fn mark_idents_in_src(
    src: &str,
    remaining: &mut FxHashMap<&str, Vec<usize>>,
    used: &mut [bool],
) {
    if remaining.is_empty() {
        return;
    }
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            if let Some(fis) = remaining.remove(&src[start..i]) {
                for fi in fis {
                    used[fi] = true;
                }
                if remaining.is_empty() {
                    return;
                }
            }
        } else {
            i += 1;
        }
    }
}

fn extract_idents(src: &str) -> FxHashSet<String> {
    let bytes = src.as_bytes();
    let mut idents = FxHashSet::default();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && is_ident_byte(bytes[i]) {
                i += 1;
            }
            idents.insert(src[start..i].to_string());
        } else {
            i += 1;
        }
    }
    idents
}

impl WorkspaceIdentCache {
    fn refresh_file_list(&mut self, ws: &Path) {
        let needs_scan = self.root.as_deref() != Some(ws)
            || self
                .last_scan
                .is_none_or(|t| t.elapsed() >= WORKSPACE_SCAN_TTL);
        if !needs_scan {
            return;
        }
        let mut ws_files = Vec::new();
        collect_workspace_neo_files(ws, &mut ws_files);
        self.files.clear();
        for path in ws_files {
            let file_uri = path_to_uri(&path);
            if file_uri.contains("/std/") {
                continue;
            }
            let canon = path.canonicalize().unwrap_or_else(|_| path.clone());
            self.files.push((canon, path, file_uri));
        }
        self.root = Some(ws.to_path_buf());
        self.last_scan = Some(std::time::Instant::now());
    }

    fn mark_used(
        &mut self,
        ws: &Path,
        visited_paths: &FxHashSet<PathBuf>,
        scanned_uris: &FxHashSet<&str>,
        remaining: &mut FxHashMap<&str, Vec<usize>>,
        used: &mut [bool],
    ) {
        self.refresh_file_list(ws);
        for (canon, path, file_uri) in &self.files {
            if remaining.is_empty() {
                return;
            }
            if visited_paths.contains(canon) || scanned_uris.contains(file_uri.as_str()) {
                continue;
            }
            let Ok(meta) = std::fs::metadata(path) else {
                self.idents.remove(canon);
                continue;
            };
            let mtime = meta.modified().ok();
            let needs_read = match self.idents.get(canon) {
                Some((cached_mtime, _)) => *cached_mtime != mtime || mtime.is_none(),
                None => true,
            };
            if needs_read {
                let Ok(content) = std::fs::read_to_string(path) else {
                    self.idents.remove(canon);
                    continue;
                };
                self.idents
                    .insert(canon.clone(), (mtime, extract_idents(&content)));
            }
            if let Some((_, set)) = self.idents.get(canon) {
                remaining.retain(|&name, fis| {
                    if set.contains(name) {
                        for &fi in fis.iter() {
                            used[fi] = true;
                        }
                        false
                    } else {
                        true
                    }
                });
            }
        }
    }
}

pub struct LspServer<R = io::BufReader<io::Stdin>, W = io::Stdout> {
    transport: Transport<R, W>,
    documents: FxHashMap<String, String>,
    cache: FxHashMap<String, DocAnalysis>,
    workspace_idents: WorkspaceIdentCache,
    fn_reports: FxHashMap<(String, u32), Option<FnLoweringReport>>,
    inspect_opts: CompileOptions,
    inspect_scratch: InspectScratch,
    workspace_root: Option<PathBuf>,
}

fn default_lsp_inspect_opts() -> CompileOptions {
    let mut opts = CompileOptions::default();
    opts.aot = true;
    opts.inspect = true;
    opts
}

impl LspServer<io::BufReader<io::Stdin>, io::Stdout> {
    pub fn new() -> Self {
        Self {
            transport: Transport::new(),
            documents: FxHashMap::default(),
            cache: FxHashMap::default(),
            workspace_idents: WorkspaceIdentCache::default(),
            fn_reports: FxHashMap::default(),
            inspect_opts: default_lsp_inspect_opts(),
            inspect_scratch: InspectScratch::default(),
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
            workspace_idents: WorkspaceIdentCache::default(),
            fn_reports: FxHashMap::default(),
            inspect_opts: default_lsp_inspect_opts(),
            inspect_scratch: InspectScratch::default(),
            workspace_root: None,
        }
    }

    pub fn workspace_root(&self) -> Option<&Path> {
        self.workspace_root.as_deref()
    }

    fn set_document(&mut self, uri: &str, text: String) -> bool {
        if self.documents.get(uri).map(String::as_str) == Some(text.as_str()) {
            return false;
        }
        self.documents.insert(uri.to_string(), text);
        self.cache.clear();
        self.fn_reports.clear();
        true
    }

    fn ensure_analysis(&mut self, uri: &str) -> Option<&DocAnalysis> {
        if !self.cache.contains_key(uri) {
            let text = self.documents.get(uri)?.clone();
            let analysis = analyze_document(
                uri,
                &text,
                &self.documents,
                self.workspace_root.as_deref(),
                Some(&mut self.workspace_idents),
                self.inspect_opts,
                None,
            );
            self.cache.insert(uri.to_string(), analysis);
        }
        self.cache.get(uri)
    }

    fn ensure_fn_report(&mut self, uri: &str, fid: FnId) {
        let key = (uri.to_string(), fid.0);
        if self.fn_reports.contains_key(&key) {
            return;
        }
        let opts = self.inspect_opts;
        let rep = if let Some(doc) = self.cache.get_mut(uri) {
            let fa_idx = doc.fn_analyses.iter().position(|fa| fa.fid == fid);
            if let Some(idx) = fa_idx {
                let fa = &mut doc.fn_analyses[idx];
                if fa.has_errors {
                    None
                } else {
                    let sym_view = FnSymView {
                        index: &doc.index,
                        local_syms: &fa.local_syms,
                    };
                    inspect_typed_fn(
                        &doc.combined_src,
                        &doc.index,
                        &sym_view,
                        fid,
                        &fa.ast,
                        fa.parsed,
                        &mut fa.typed,
                        opts,
                        &mut doc.inline_irs,
                        &mut self.inspect_scratch,
                    )
                }
            } else {
                None
            }
        } else {
            None
        };
        self.fn_reports.insert(key, rep);
    }

    fn handle_hover(&mut self, uri: &str, line: u32, ch: u32) -> JsonValue {
        let opts = self.inspect_opts;
        let fid_opt = {
            let Some(doc) = self.ensure_analysis(uri) else {
                return JsonValue::Null;
            };
            let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, ch);
            doc.enclosing_fn(offset).map(|fa| fa.fid)
        };
        if let Some(fid) = fid_opt {
            self.ensure_fn_report(uri, fid);
            let Some(doc) = self.cache.get(uri) else {
                return JsonValue::Null;
            };
            let key = (uri.to_string(), fid.0);
            let rep = self.fn_reports.get(&key).and_then(|o| o.as_ref());
            get_hover(doc, rep, opts, line, ch)
        } else {
            let Some(doc) = self.cache.get(uri) else {
                return JsonValue::Null;
            };
            get_hover(doc, None, opts, line, ch)
        }
    }

    fn handle_inspect_function(
        &mut self,
        uri: &str,
        line: Option<u32>,
        ch: Option<u32>,
        fn_name: Option<&str>,
    ) -> JsonValue {
        let opts = self.inspect_opts;
        let fid_opt = {
            let Some(doc) = self.ensure_analysis(uri) else {
                return JsonValue::Null;
            };
            if let Some(name) = fn_name {
                doc.fn_analyses
                    .iter()
                    .find(|fa| doc.index.interner.resolve(doc.index.fns[fa.fid.0 as usize].name) == name)
                    .map(|fa| fa.fid)
            } else {
                let offset = doc
                    .active_file()
                    .lsp_to_offset(&doc.combined_src, line.unwrap_or(0), ch.unwrap_or(0));
                doc.enclosing_fn(offset).map(|fa| fa.fid)
            }
        };
        let Some(fid) = fid_opt else {
            return JsonValue::Null;
        };
        self.ensure_fn_report(uri, fid);
        let Some(doc) = self.cache.get(uri) else {
            return JsonValue::Null;
        };
        let key = (uri.to_string(), fid.0);
        let Some(r) = self.fn_reports.get(&key).and_then(|o| o.as_ref()) else {
            return JsonValue::Null;
        };

        let vec_width = match opts.target {
            TargetArch::AArch64 => 32u32,
            TargetArch::X86_64 => 16u32,
        };
        let active = doc.active_file();
        let mut insns_json = JsonValue::new_array();
        for insn in &r.insns {
            let isa_str = match insn.isa_class {
                IsaClass::ScalarAlu => "alu",
                IsaClass::Branch => "branch",
                IsaClass::Mem => "mem",
                IsaClass::Sse => "sse",
                IsaClass::Avx2 => "avx2",
                IsaClass::Avx512 => "avx512",
                IsaClass::NeonVec => "neon",
                IsaClass::Call => "call",
                IsaClass::Fence => "fence",
                IsaClass::Label => "label",
            };
            let origin_str = match insn.origin {
                OriginTag::UserWork => "user",
                OriginTag::SpillStore => "spill_store",
                OriginTag::SpillReload => "spill_reload",
                OriginTag::BoundsCheck => "bounds",
                OriginTag::OverflowTrap => "overflow",
                OriginTag::SetMarshal => "set",
                OriginTag::PrologueEpilogue => "frame",
                OriginTag::DropCleanup => "drop",
                OriginTag::DropFlag => "drop_flag",
                OriginTag::SimdTail => "simd_tail",
            };
            let badge = origin_badge(insn.origin, insn.spill_slot, &r.spilled_vars);
            let src_line: i64 = if insn.span != Span::DUMMY && insn.span.file == FileId(0) {
                active.offset_to_line(insn.span.start) as i64
            } else {
                -1
            };
            let _ = insns_json.push(object! {
                off: insn.byte_off,
                len: insn.byte_len,
                isa: isa_str,
                origin: origin_str,
                badge: badge.as_ref(),
                line: src_line,
                liveFp: insn.live_fp,
                liveGp: insn.live_gp,
                text: insn.text.as_str(),
            });
        }

        let mut spilled_json = JsonValue::new_array();
        for (_, vname) in &r.spilled_vars {
            let _ = spilled_json.push(vname.as_str());
        }
        let header_line = if r.span.file == FileId(0) {
            active.offset_to_line(r.span.start)
        } else {
            0
        };

        object! {
            name: r.name.as_str(),
            headerLine: header_line,
            target: target_label(opts.target, opts.target_simd_bytes),
            profile: profile_label(opts),
            vecWidth: vec_width,
            codeBytes: r.code_bytes,
            stackBytes: r.stack_bytes,
            numSpills: r.num_spills,
            spillOps: r.spill_insns(),
            totalInsns: r.total_insns(),
            simdInsns: r.simd_insns(),
            boundsOps: r.origin_counts[OriginTag::BoundsCheck.idx()],
            overflowOps: r.origin_counts[OriginTag::OverflowTrap.idx()],
            setOps: r.set_insns(),
            dropOps: r.origin_counts[OriginTag::DropCleanup.idx()]
                + r.origin_counts[OriginTag::DropFlag.idx()],
            tailOps: r.origin_counts[OriginTag::SimdTail.idx()],
            peakGp: r.peak_gp,
            availGp: r.avail_gp,
            peakFp: r.peak_fp,
            availFp: r.avail_fp,
            spilledVars: spilled_json,
            insns: insns_json,
        }
    }

    fn handle_perf_markers(&mut self, uri: &str) -> JsonValue {
        let fids: Vec<FnId> = {
            let Some(doc) = self.ensure_analysis(uri) else {
                return object! { markers: [], lenses: [] };
            };
            doc.fn_analyses.iter().map(|fa| fa.fid).collect()
        };
        for &fid in &fids {
            self.ensure_fn_report(uri, fid);
        }
        let Some(doc) = self.cache.get(uri) else {
            return object! { markers: [], lenses: [] };
        };
        let active = doc.active_file();

        let mut lenses_json = JsonValue::new_array();
        let mut line_kind: FxHashMap<u32, (u8, std::borrow::Cow<'static, str>)> = FxHashMap::default();

        for fid in &fids {
            let key = (uri.to_string(), fid.0);
            let Some(r) = self.fn_reports.get(&key).and_then(|o| o.as_ref()) else {
                continue;
            };
            let header_line = if r.span.file == FileId(0) {
                active.offset_to_line(r.span.start)
            } else {
                0
            };
            let lens_text = if r.num_spills > 0 {
                format!(
                    "{} insns · {} SIMD · {} spills ({} ops) · {} B",
                    r.total_insns(),
                    r.simd_insns(),
                    r.num_spills,
                    r.spill_insns(),
                    r.code_bytes
                )
            } else {
                format!(
                    "{} insns · {} SIMD · 0 spills · {} B",
                    r.total_insns(),
                    r.simd_insns(),
                    r.code_bytes
                )
            };
            let _ = lenses_json.push(object! {
                line: header_line,
                fnName: r.name.as_str(),
                text: lens_text.as_str(),
                kind: "inspect",
            });

            for insn in &r.insns {
                if insn.isa_class == IsaClass::Label
                    || insn.span == Span::DUMMY
                    || insn.span.file != FileId(0)
                {
                    continue;
                }
                let (prio, detail) = match insn.origin {
                    OriginTag::SpillStore | OriginTag::SpillReload => (
                        3u8,
                        origin_badge(insn.origin, insn.spill_slot, &r.spilled_vars),
                    ),
                    OriginTag::BoundsCheck => (2u8, std::borrow::Cow::Borrowed("Bounds check")),
                    OriginTag::OverflowTrap => (2u8, std::borrow::Cow::Borrowed("Overflow trap")),
                    _ if matches!(
                        insn.isa_class,
                        IsaClass::Sse | IsaClass::Avx2 | IsaClass::Avx512 | IsaClass::NeonVec
                    ) =>
                    {
                        (1u8, std::borrow::Cow::Borrowed("SIMD vectorized"))
                    }
                    _ => continue,
                };
                let ln = active.offset_to_line(insn.span.start);
                match line_kind.get(&ln) {
                    Some((prev, _)) if *prev >= prio => {}
                    _ => {
                        line_kind.insert(ln, (prio, detail));
                    }
                }
            }
        }

        let mut sorted_lines: Vec<(u32, u8, std::borrow::Cow<'static, str>)> = line_kind
            .into_iter()
            .map(|(ln, (p, d))| (ln, p, d))
            .collect();
        sorted_lines.sort_unstable_by_key(|(ln, _, _)| *ln);

        let mut markers_json = JsonValue::new_array();
        for (ln, prio, detail) in sorted_lines {
            let kind = match prio {
                3 => "spill",
                2 => "check",
                _ => "simd",
            };
            let _ = markers_json.push(object! {
                line: ln,
                kind: kind,
                detail: detail.as_ref(),
            });
        }

        object! {
            markers: markers_json,
            lenses: lenses_json,
        }
    }

    fn handle_runnables(&mut self, uri: &str) -> JsonValue {
        let Some(doc) = self.ensure_analysis(uri) else {
            return object! { runnables: [] };
        };
        let active = doc.active_file();
        let mut out = JsonValue::new_array();
        for sig in &doc.index.fns {
            if sig.header_span.file != FileId(0) {
                continue;
            }
            let fn_name = doc.index.interner.resolve(sig.name);
            let line = active.offset_to_line(sig.header_span.start);
            if let Some(ref bname) = sig.bench_name {
                let _ = out.push(object! {
                    line: line,
                    fnName: fn_name,
                    label: bname.as_str(),
                    kind: "bench",
                });
            }
            if let Some(ref tname) = sig.test_name {
                let _ = out.push(object! {
                    line: line,
                    fnName: fn_name,
                    label: tname.as_str(),
                    kind: "test",
                });
            }
        }
        object! { runnables: out }
    }

    fn handle_run_test(&mut self, uri: &str, fn_name: Option<&str>) -> JsonValue {
        let combined = {
            let Some(doc) = self.ensure_analysis(uri) else {
                return JsonValue::Null;
            };
            doc.combined_src.clone()
        };
        let mut opts = CompileOptions::default();
        opts.profile = self.inspect_opts.profile;
        opts.check_overflow = self.inspect_opts.check_overflow;
        opts.test_mode = true;
        match crate::driver::run_jit_tests_filtered(&combined, opts, fn_name) {
            Ok(suite) => {
                if let Some(r) = suite.results.first() {
                    object! {
                        name: r.name.as_str(),
                        passed: r.passed,
                        elapsedMs: r.elapsed.as_secs_f64() * 1000.0,
                        error: r.error.as_deref(),
                    }
                } else {
                    object! { error: "no matching @test function found" }
                }
            }
            Err(e) => object! { error: e.as_str() },
        }
    }

    fn handle_run_bench(&mut self, uri: &str, fn_name: Option<&str>) -> JsonValue {
        let combined = {
            let Some(doc) = self.ensure_analysis(uri) else {
                return JsonValue::Null;
            };
            doc.combined_src.clone()
        };
        let mut opts = CompileOptions::default();
        opts.profile = self.inspect_opts.profile;
        opts.check_overflow = self.inspect_opts.check_overflow;
        opts.bench_mode = true;
        match crate::driver::run_jit_benches(&combined, opts, fn_name) {
            Ok(suite) => {
                if let Some(r) = suite.results.first() {
                    object! {
                        name: r.name.as_str(),
                        fnName: r.fn_name.as_str(),
                        iters: r.iters,
                        nsPerIter: r.ns_per_iter,
                        cycPerIter: r.cyc_per_iter,
                        codeBytes: r.code_bytes,
                        numSpills: r.num_spills,
                        error: r.error.as_deref(),
                    }
                } else {
                    object! { error: "no matching @bench function found" }
                }
            }
            Err(e) => object! { error: e.as_str() },
        }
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
                                referencesProvider: true,
                                hoverProvider: true,
                                renameProvider: {
                                    prepareProvider: true,
                                },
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
                        if self.set_document(uri, text.to_string()) || !self.cache.contains_key(uri) {
                            self.publish_diagnostics(uri)?;
                        }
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
                "neolang/setInspectTarget" => {
                    if let Some(tgt) = msg["params"]["target"].as_str() {
                        if let Some((arch, simd_bytes)) = TargetArch::parse_spec(tgt) {
                            self.inspect_opts.target = arch;
                            self.inspect_opts.target_simd_bytes = simd_bytes;
                        }
                    }
                    if let Some(prof) = msg["params"]["profile"].as_str() {
                        match prof {
                            "sandbox" => {
                                self.inspect_opts.profile = CompileProfile::Sandbox;
                                self.inspect_opts.check_overflow = true;
                            }
                            "native-release" => {
                                self.inspect_opts.profile = CompileProfile::Native;
                                self.inspect_opts.check_overflow = false;
                            }
                            "native-debug" | "native" => {
                                self.inspect_opts.profile = CompileProfile::Native;
                                self.inspect_opts.check_overflow = true;
                            }
                            _ => {}
                        }
                    }
                    self.fn_reports.clear();
                    self.cache.clear();
                }
                "neolang/inspectFunction" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let line = msg["params"]["position"]["line"].as_u32();
                            let ch = msg["params"]["position"]["character"].as_u32();
                            let fn_name = msg["params"]["fnName"].as_str();
                            self.handle_inspect_function(uri, line, ch, fn_name)
                        }
                        None => JsonValue::Null,
                    };
                    self.send_response(id, result)?;
                }
                "neolang/perfMarkers" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => self.handle_perf_markers(uri),
                        None => object! { markers: [], lenses: [] },
                    };
                    self.send_response(id, result)?;
                }
                "neolang/runnables" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => self.handle_runnables(uri),
                        None => object! { runnables: [] },
                    };
                    self.send_response(id, result)?;
                }
                "neolang/runBench" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let fn_name = msg["params"]["fnName"].as_str();
                            self.handle_run_bench(uri, fn_name)
                        }
                        None => JsonValue::Null,
                    };
                    self.send_response(id, result)?;
                }
                "neolang/runTest" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let fn_name = msg["params"]["fnName"].as_str();
                            self.handle_run_test(uri, fn_name)
                        }
                        None => JsonValue::Null,
                    };
                    self.send_response(id, result)?;
                }
                "textDocument/hover" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let line = msg["params"]["position"]["line"].as_u32().unwrap_or(0);
                            let ch = msg["params"]["position"]["character"]
                                .as_u32()
                                .unwrap_or(0);
                            self.handle_hover(uri, line, ch)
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
                "textDocument/references" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let line = msg["params"]["position"]["line"].as_u32().unwrap_or(0);
                            let ch = msg["params"]["position"]["character"]
                                .as_u32()
                                .unwrap_or(0);
                            let include_decl = msg["params"]["context"]["includeDeclaration"]
                                .as_bool()
                                .unwrap_or(true);
                            self.handle_references(uri, line, ch, include_decl)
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
                "textDocument/prepareRename" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let line = msg["params"]["position"]["line"].as_u32().unwrap_or(0);
                            let ch = msg["params"]["position"]["character"]
                                .as_u32()
                                .unwrap_or(0);
                            self.ensure_analysis(uri)
                                .map(|doc| get_prepare_rename(doc, line, ch))
                                .unwrap_or(JsonValue::Null)
                        }
                        None => JsonValue::Null,
                    };
                    self.send_response(id, result)?;
                }
                "textDocument/rename" => {
                    let result = match (
                        msg["params"]["textDocument"]["uri"].as_str(),
                        msg["params"]["newName"].as_str(),
                    ) {
                        (Some(uri), Some(new_name)) => {
                            let line = msg["params"]["position"]["line"].as_u32().unwrap_or(0);
                            let ch = msg["params"]["position"]["character"]
                                .as_u32()
                                .unwrap_or(0);
                            self.handle_rename(uri, line, ch, new_name)
                        }
                        _ => JsonValue::Null,
                    };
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

    fn collect_target_occurrences(
        &mut self,
        uri: &str,
        target: &RenameTarget,
        include_decl: bool,
    ) -> Vec<(String, Vec<(u32, u32, JsonValue, bool)>)> {
        let Some(doc) = self.ensure_analysis(uri) else {
            return Vec::new();
        };
        let target_name = target.name().to_string();

        // Collect (start_byte_in_file, end_byte_in_file, range_json, is_ufcs) per URI.
        let mut by_uri: FxHashMap<String, Vec<(u32, u32, JsonValue, bool)>> = FxHashMap::default();
        let mut visited_uris: FxHashSet<String> = FxHashSet::default();

        let push_spans = |doc: &DocAnalysis,
                          file_id: FileId,
                          spans: RenameSpans,
                          by_uri: &mut FxHashMap<String, Vec<(u32, u32, JsonValue, bool)>>| {
            let Some(f) = doc.file_for(file_id) else {
                return;
            };
            let entry = by_uri.entry(f.uri.clone()).or_default();
            for (sp, is_ufcs) in spans
                .full
                .into_iter()
                .map(|s| (s, false))
                .chain(spans.ufcs.into_iter().map(|s| (s, true)))
            {
                if sp.file != file_id {
                    continue;
                }
                let range = f.span_to_lsp_range(&doc.combined_src, sp);
                entry.push((sp.start, sp.end, range, is_ufcs));
            }
        };

        // 1. Active file (`FileId(0)`).
        let active_spans =
            collect_rename_spans_in_file(doc, target, FileId(0), &doc.fn_analyses, include_decl);
        push_spans(doc, FileId(0), active_spans, &mut by_uri);
        visited_uris.insert(doc.active_file().uri.clone());

        // 2. Cross-file occurrences across imported files in `doc.files[1..]`, open docs
        //    (reusing cache), and unopened workspace `.neo` files.
        if !target.is_local() {
            for fi in 1..doc.files.len() {
                let fid = FileId(fi as u32);
                let f = &doc.files[fi];
                let fsrc = &doc.combined_src[f.base_offset as usize..f.end_offset as usize];
                visited_uris.insert(f.uri.clone());
                if !src_contains_ident(fsrc, &target_name) {
                    continue;
                }
                let extra_fns = analyze_file_bodies(doc, fid, &target_name);
                let spans =
                    collect_rename_spans_in_file(doc, target, fid, &extra_fns, include_decl);
                push_spans(doc, fid, spans, &mut by_uri);
            }

            // Open documents: reuse/populate `self.cache` instead of re-analyzing from scratch.
            let open_candidates: Vec<String> = self
                .documents
                .iter()
                .filter(|(open_uri, open_text)| {
                    !visited_uris.contains(*open_uri) && src_contains_ident(open_text, &target_name)
                })
                .map(|(open_uri, _)| open_uri.clone())
                .collect();
            for open_uri in open_candidates {
                visited_uris.insert(open_uri.clone());
                if let Some(open_doc) = self.ensure_analysis(&open_uri) {
                    let spans = collect_rename_spans_in_file(
                        open_doc,
                        target,
                        FileId(0),
                        &open_doc.fn_analyses,
                        include_decl,
                    );
                    push_spans(open_doc, FileId(0), spans, &mut by_uri);
                }
            }

            // Unopened workspace/sibling `.neo` files on disk (body-filtered fast path).
            let search_root = self.workspace_root.clone().or_else(|| {
                uri_to_path(uri).and_then(|p| p.parent().map(|d| d.to_path_buf()))
            });
            if let Some(root) = search_root {
                let mut disk_files = Vec::new();
                collect_workspace_neo_files(&root, &mut disk_files);
                for path in disk_files {
                    let file_uri = path_to_uri(&path);
                    if visited_uris.contains(&file_uri) {
                        continue;
                    }
                    let Ok(content) = std::fs::read_to_string(&path) else {
                        continue;
                    };
                    if !src_contains_ident(&content, &target_name) {
                        continue;
                    }
                    visited_uris.insert(file_uri.clone());
                    let cand_doc = analyze_document(
                        &file_uri,
                        &content,
                        &self.documents,
                        self.workspace_root.as_deref(),
                        None,
                        self.inspect_opts,
                        Some(&target_name),
                    );
                    let spans = collect_rename_spans_in_file(
                        &cand_doc,
                        target,
                        FileId(0),
                        &cand_doc.fn_analyses,
                        include_decl,
                    );
                    push_spans(&cand_doc, FileId(0), spans, &mut by_uri);
                }
            }
        }

        let mut results: Vec<(String, Vec<(u32, u32, JsonValue, bool)>)> = by_uri
            .into_iter()
            .filter_map(|(file_uri, mut list)| {
                if list.is_empty() {
                    return None;
                }
                list.sort_by_key(|(s, e, _, _)| (*s, *e));
                list.dedup_by(|a, b| a.0 == b.0 && a.1 == b.1);
                Some((file_uri, list))
            })
            .collect();
        results.sort_by(|a, b| a.0.cmp(&b.0));
        results
    }

    fn handle_references(
        &mut self,
        uri: &str,
        line: u32,
        ch: u32,
        include_decl: bool,
    ) -> JsonValue {
        let Some(doc) = self.ensure_analysis(uri) else {
            return JsonValue::Null;
        };
        let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, ch);
        let Some((target, _)) = resolve_rename_target(doc, offset) else {
            return JsonValue::Null;
        };

        let occurrences = self.collect_target_occurrences(uri, &target, include_decl);
        let mut locations = array![];
        for (ref_uri, list) in occurrences {
            for (_, _, range, _) in list {
                let _ = locations.push(object! {
                    uri: ref_uri.as_str(),
                    range: range,
                });
            }
        }
        locations
    }

    fn handle_rename(&mut self, uri: &str, line: u32, ch: u32, new_name: &str) -> JsonValue {
        let Some(doc) = self.ensure_analysis(uri) else {
            return JsonValue::Null;
        };
        let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, ch);
        let Some((target, _)) = resolve_rename_target(doc, offset) else {
            return JsonValue::Null;
        };
        let ufcs_name = if is_valid_rename_ident(new_name) {
            new_name
        } else if matches!(target, RenameTarget::Function { owner_type: None, .. }) {
            let Some((_, method)) = parse_qualified_fn_rename(new_name) else {
                return JsonValue::Null;
            };
            method
        } else {
            return JsonValue::Null;
        };

        let mut changes = jzon::object::Object::new();
        for (edit_uri, list) in self.collect_target_occurrences(uri, &target, true) {
            let mut arr = array![];
            for (_, _, range, is_ufcs) in list {
                let _ = arr.push(object! {
                    range: range,
                    newText: if is_ufcs { ufcs_name } else { new_name },
                });
            }
            changes.insert(&edit_uri, arr);
        }

        object! {
            changes: JsonValue::Object(changes),
        }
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
        if !uri.starts_with("file://") {
            return Ok(());
        }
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
    fn lsp_chained_set_builder_completions() {
        let src = r#"struct Ui:
    dummy: i32

struct BoxProps:
    fg: u32 = 0
    font_size: i32 = 14

fn text(mut ui: Ui, s: str) -> i32:
    set ..BoxProps as p
    return p.font_size

fn main() -> i32:
    mut ui = Ui(dummy: 0)
    dim: u32 = 150
    ui.text("hello").fg(dim).font_size(13)
    return 0
"#;
        let uri = "file:///chained_builder.neo";
        let responses = run_session(&[
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, text: src } },
            },
            // Completion right after `ui.text("hello").fg(dim).` (line 14, col 29)
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/completion",
                params: { textDocument: { uri: uri }, position: { line: 14, character: 29 } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);
        let items: Vec<String> = responses[1]["result"]
            .members()
            .filter_map(|m| m["label"].as_str().map(String::from))
            .collect();
        assert!(
            items.contains(&"font_size".to_string()),
            "expected chained set-builder completion `font_size`, got: {items:?}"
        );
        assert!(
            items.contains(&"fg".to_string()),
            "expected chained set-builder completion `fg`, got: {items:?}"
        );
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
                p.extension().and_then(|s| s.to_str()) == Some("neo")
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

    #[test]
    fn lsp_semantic_tokens_struct_fields_shadowing_fn_names() {
        let src = "\
fn mouse_x() -> f32:
    return 0.0

fn scroll_dy() -> i32:
    return 0

struct State:
    mouse_x: f32 = 0.0
    scroll_dy: i32 = 0

fn make() -> State:
    v = mouse_x()
    return State(mouse_x: v, scroll_dy: 1)
";
        let uri = "file:///tmp/neoc_lsp_test/sem_field_shadow.neo";
        let responses = run_session(&[
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, text: src } },
            },
            object! {
                jsonrpc: "2.0",
                id: 43,
                method: "textDocument/semanticTokens/full",
                params: { textDocument: { uri: uri } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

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

        // Struct fields `mouse_x` (line 7 col 4) and `scroll_dy` (line 8 col 4) -> ST_PROPERTY
        let field_mx = decoded.iter().find(|t| t.0 == 7 && t.1 == 4).unwrap();
        assert_eq!(field_mx.3, ST_PROPERTY);
        let field_sd = decoded.iter().find(|t| t.0 == 8 && t.1 == 4).unwrap();
        assert_eq!(field_sd.3, ST_PROPERTY);

        // Return type `State` in `fn make() -> State:` (line 10 col 13) -> ST_STRUCT
        let ret_ty = decoded.iter().find(|t| t.0 == 10 && t.1 == 13).unwrap();
        assert_eq!(ret_ty.3, ST_STRUCT);

        // Direct call `mouse_x()` (line 11 col 8) -> ST_FUNCTION
        let call_mx = decoded.iter().find(|t| t.0 == 11 && t.1 == 8).unwrap();
        assert_eq!(call_mx.3, ST_FUNCTION);

        // Named ctor args `mouse_x:` (line 12 col 17) and `scroll_dy:` (line 12 col 29) -> ST_PROPERTY
        let arg_mx = decoded.iter().find(|t| t.0 == 12 && t.1 == 17).unwrap();
        assert_eq!(arg_mx.3, ST_PROPERTY);
        let arg_sd = decoded.iter().find(|t| t.0 == 12 && t.1 == 29).unwrap();
        assert_eq!(arg_sd.3, ST_PROPERTY);
    }

    #[test]
    fn lsp_semantic_tokens_comma_separated_attributes() {
        let src = "\
@simd, swizzle
struct u32x3:
    x: u32
    y: u32
    z: u32

@op(*, u32x3.mul), op(+, u32x3.add)
struct Pair:
    a: u32
";
        let uri = "file:///tmp/neoc_lsp_test/sem_attrs.neo";
        let responses = run_session(&[
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, text: src } },
            },
            object! {
                jsonrpc: "2.0",
                id: 44,
                method: "textDocument/semanticTokens/full",
                params: { textDocument: { uri: uri } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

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

        // Line 0: `@simd, swizzle` -> `simd` (col 1) and `swizzle` (col 7) are ST_KEYWORD
        let attr_simd = decoded.iter().find(|t| t.0 == 0 && t.1 == 1).unwrap();
        assert_eq!(attr_simd.3, ST_KEYWORD);
        let attr_swizzle = decoded.iter().find(|t| t.0 == 0 && t.1 == 7).unwrap();
        assert_eq!(attr_swizzle.3, ST_KEYWORD);

        // Line 6: `@op(*, u32x3.mul), op(+, u32x3.add)`
        // Both `op` tokens (col 1, col 19) -> ST_KEYWORD; `u32x3` inside parens (col 7, col 25) -> ST_STRUCT
        let attr_op1 = decoded.iter().find(|t| t.0 == 6 && t.1 == 1).unwrap();
        assert_eq!(attr_op1.3, ST_KEYWORD);
        let arg_ty1 = decoded.iter().find(|t| t.0 == 6 && t.1 == 7).unwrap();
        assert_eq!(arg_ty1.3, ST_STRUCT);
        let attr_op2 = decoded.iter().find(|t| t.0 == 6 && t.1 == 19).unwrap();
        assert_eq!(attr_op2.3, ST_KEYWORD);
        let arg_ty2 = decoded.iter().find(|t| t.0 == 6 && t.1 == 25).unwrap();
        assert_eq!(arg_ty2.3, ST_STRUCT);
    }

    fn apply_text_edits(src: &str, edits: &JsonValue) -> String {
        let idx = IndexedFile::new("file:///tmp/apply.neo".into(), 0, src);
        let mut ranges: Vec<(usize, usize, &str)> = edits
            .members()
            .map(|e| {
                let s = idx.lsp_to_offset(
                    src,
                    e["range"]["start"]["line"].as_u32().unwrap(),
                    e["range"]["start"]["character"].as_u32().unwrap(),
                ) as usize;
                let en = idx.lsp_to_offset(
                    src,
                    e["range"]["end"]["line"].as_u32().unwrap(),
                    e["range"]["end"]["character"].as_u32().unwrap(),
                ) as usize;
                (s, en, e["newText"].as_str().unwrap())
            })
            .collect();
        ranges.sort_by(|a, b| b.0.cmp(&a.0));
        let mut out = src.to_string();
        for (s, en, rep) in ranges {
            out.replace_range(s..en, rep);
        }
        out
    }

    #[test]
    fn lsp_rename_namespaced_functions_types_fields_locals_and_cross_file() {
        let src = "\
struct Vec2:
    x: i32
    y: i32

struct Vec3:
    x: i32
    y: i32
    z: i32

fn Vec2.dot(a: Vec2, b: Vec2) -> i32:
    return a.x * b.x + a.y * b.y

fn Vec3.dot(a: Vec3, b: Vec3) -> i32:
    return a.x * b.x + a.y * b.y + a.z * b.z

fn main() -> i32:
    v1 = Vec2(x: 1, y: 2)
    v2 = Vec2(x: 3, y: 4)
    v3 = Vec3(x: 1, y: 2, z: 3)
    r1 = Vec2.dot(v1, v2)
    r2 = v1.dot(v2)
    r3 = Vec3.dot(v3, v3)
    return r1 + r2 + r3
";
        let uri = "file:///tmp/rename_ns_test.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src } },
            },
            // 1. prepareRename on `Vec2.dot` (line 9, col 9 = `dot`)
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/prepareRename",
                params: { textDocument: { uri: uri }, position: { line: 9, character: 9 } },
            },
            // 2. rename `Vec2.dot` -> `inner` from UFCS call site `v1.dot(v2)` (line 20, col 13)
            object! {
                jsonrpc: "2.0",
                id: 3,
                method: "textDocument/rename",
                params: { textDocument: { uri: uri }, position: { line: 20, character: 13 }, newName: "inner" },
            },
            // 3. rename `Vec2` -> `Point2` from `fn Vec2.dot` owner prefix (line 9, col 4)
            object! {
                jsonrpc: "2.0",
                id: 4,
                method: "textDocument/rename",
                params: { textDocument: { uri: uri }, position: { line: 9, character: 4 }, newName: "Point2" },
            },
            // 4. rename `Vec2.x` -> `px` from `a.x` inside `Vec2.dot` (line 10, col 13)
            object! {
                jsonrpc: "2.0",
                id: 5,
                method: "textDocument/rename",
                params: { textDocument: { uri: uri }, position: { line: 10, character: 13 }, newName: "px" },
            },
            // 5. rename local `v1` -> `first` (line 16, col 5)
            object! {
                jsonrpc: "2.0",
                id: 6,
                method: "textDocument/rename",
                params: { textDocument: { uri: uri }, position: { line: 16, character: 5 }, newName: "first" },
            },
            // 6. prepareRename on keyword `fn` (line 9, col 0) -> null
            object! {
                jsonrpc: "2.0",
                id: 7,
                method: "textDocument/prepareRename",
                params: { textDocument: { uri: uri }, position: { line: 9, character: 0 } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        assert_eq!(responses[0]["result"]["capabilities"]["renameProvider"]["prepareProvider"], true);
        // responses[1] is publishDiagnostics
        assert_eq!(responses[2]["result"]["placeholder"], "dot");

        // Rename `Vec2.dot` -> `inner` renames declaration + `Vec2.dot` + `v1.dot`, leaving `Vec3.dot` untouched!
        let renamed_dot = apply_text_edits(src, &responses[3]["result"]["changes"][uri]);
        assert!(renamed_dot.contains("fn Vec2.inner(a: Vec2, b: Vec2)"));
        assert!(renamed_dot.contains("r1 = Vec2.inner(v1, v2)"));
        assert!(renamed_dot.contains("r2 = v1.inner(v2)"));
        assert!(renamed_dot.contains("fn Vec3.dot(a: Vec3, b: Vec3)"));
        assert!(renamed_dot.contains("r3 = Vec3.dot(v3, v3)"));

        // Rename `Vec2` -> `Point2` renames struct, owner prefix, params, ctors, qualified call!
        let renamed_ty = apply_text_edits(src, &responses[4]["result"]["changes"][uri]);
        assert!(renamed_ty.contains("struct Point2:"));
        assert!(renamed_ty.contains("fn Point2.dot(a: Point2, b: Point2) -> i32:"));
        assert!(renamed_ty.contains("v1 = Point2(x: 1, y: 2)"));
        assert!(renamed_ty.contains("r1 = Point2.dot(v1, v2)"));
        assert!(renamed_ty.contains("struct Vec3:"));

        // Rename `Vec2.x` -> `px` renames field decl, field accesses, and named ctor args, NOT `Vec3.x`!
        let renamed_field = apply_text_edits(src, &responses[5]["result"]["changes"][uri]);
        assert!(renamed_field.contains("px: i32"));
        assert!(renamed_field.contains("return a.px * b.px + a.y * b.y"));
        assert!(renamed_field.contains("v1 = Vec2(px: 1, y: 2)"));
        assert!(renamed_field.contains("v3 = Vec3(x: 1, y: 2, z: 3)"));

        // Rename local `v1` -> `first`
        let renamed_local = apply_text_edits(src, &responses[6]["result"]["changes"][uri]);
        assert!(renamed_local.contains("first = Vec2(x: 1, y: 2)"));
        assert!(renamed_local.contains("r1 = Vec2.dot(first, v2)"));
        assert!(renamed_local.contains("r2 = first.dot(v2)"));

        // Keyword `fn` cannot be renamed
        assert!(responses[7]["result"].is_null());

        // 7. Cross-file rename (both directions: rename in caller updates callee, rename in callee updates caller!)
        let tmp_dir = std::env::temp_dir().join("neoc_lsp_rename_cross_file");
        let _ = std::fs::remove_dir_all(&tmp_dir);
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let lib_path = tmp_dir.join("geom.neo");
        let app_path = tmp_dir.join("app.neo");
        let lib_src = "\
struct Box2:
    w: i32

fn Box2.area(b: Box2) -> i32:
    return b.w * b.w
";
        let app_src = "\
use geom

fn main() -> i32:
    b = Box2(w: 4)
    return Box2.area(b) + b.area()
";
        std::fs::write(&lib_path, lib_src).unwrap();
        std::fs::write(&app_path, app_src).unwrap();
        let lib_uri = path_to_uri(&lib_path);
        let app_uri = path_to_uri(&app_path);
        let root_uri = path_to_uri(&tmp_dir);

        let cf_res = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: { rootUri: root_uri.as_str() } },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: lib_uri.as_str(), languageId: "neolang", version: 1, text: lib_src } },
            },
            // Rename `Box2.area` -> `size` from `geom.neo` (line 3, col 9) -> should update BOTH geom.neo AND app.neo!
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/rename",
                params: { textDocument: { uri: lib_uri.as_str() }, position: { line: 3, character: 9 }, newName: "size" },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);
        let changes = &cf_res[2]["result"]["changes"];
        let new_lib = apply_text_edits(lib_src, &changes[lib_uri.as_str()]);
        let new_app = apply_text_edits(app_src, &changes[app_uri.as_str()]);
        assert!(new_lib.contains("fn Box2.size(b: Box2) -> i32:"), "lib:\n{new_lib}");
        assert!(new_app.contains("return Box2.size(b) + b.size()"), "app:\n{new_app}");
        let _ = std::fs::remove_dir_all(&tmp_dir);
    }

    #[test]
    fn lsp_rename_lexer_ident_and_comment_safety() {
        assert!(is_valid_rename_ident("foo"));
        assert!(is_valid_rename_ident("_bar_1"));
        assert!(is_valid_rename_ident("default"));
        assert!(is_valid_rename_ident("splat"));
        assert!(!is_valid_rename_ident(""));
        assert!(!is_valid_rename_ident("fn"));
        assert!(!is_valid_rename_ident("type"));
        assert!(!is_valid_rename_ident("123abc"));
        assert!(!is_valid_rename_ident("a b"));

        // Comments mentioning the struct name must not be treated as rename targets or edited.
        let src = "\
struct Item:
    # Item comment should stay untouched
    val: i32

fn main() -> i32:
    x = Item(val: 1)
    return x.val
";
        let uri = "file:///tmp/rename_comment_test.neo";
        let res = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src } },
            },
            // Cursor on `Item` inside comment (line 1, col 7) -> must be null
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/prepareRename",
                params: { textDocument: { uri: uri }, position: { line: 1, character: 7 } },
            },
            // Rename `Item` -> `Entry` from struct header (line 0, col 8)
            object! {
                jsonrpc: "2.0",
                id: 3,
                method: "textDocument/rename",
                params: { textDocument: { uri: uri }, position: { line: 0, character: 8 }, newName: "Entry" },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);
        assert!(res[2]["result"].is_null(), "comment should not be renameable");
        let renamed = apply_text_edits(src, &res[3]["result"]["changes"][uri]);
        assert!(renamed.contains("struct Entry:"), "renamed:\n{renamed}");
        assert!(renamed.contains("# Item comment should stay untouched"), "renamed:\n{renamed}");
        assert!(renamed.contains("x = Entry(val: 1)"), "renamed:\n{renamed}");

        // Renaming a free function `split_rect_h` -> `Rect.split_h` updates decl + direct calls to `Rect.split_h`
        // and UFCS calls `r.split_rect_h()` to `r.split_h()`.
        let fn_src = "\
struct Rect:
    w: i32
    h: i32

fn split_rect_h(r: Rect) -> i32:
    return r.h / 2

fn main() -> i32:
    r = Rect(w: 10, h: 20)
    a = split_rect_h(r)
    b = r.split_rect_h()
    return a + b
";
        let fn_uri = "file:///tmp/rename_free_to_ns.neo";
        let fn_res = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: fn_uri, languageId: "neolang", version: 1, text: fn_src } },
            },
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/rename",
                params: { textDocument: { uri: fn_uri }, position: { line: 4, character: 5 }, newName: "Rect.split_h" },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);
        let renamed_fn = apply_text_edits(fn_src, &fn_res[2]["result"]["changes"][fn_uri]);
        assert!(renamed_fn.contains("fn Rect.split_h(r: Rect) -> i32:"), "renamed_fn:\n{renamed_fn}");
        assert!(renamed_fn.contains("a = Rect.split_h(r)"), "renamed_fn:\n{renamed_fn}");
        assert!(renamed_fn.contains("b = r.split_h()"), "renamed_fn:\n{renamed_fn}");
    }

    #[test]
    fn lsp_ignores_git_scheme_uris() {
        let git_uri = "git:/d%3A/Desktop/neolang2/examples/mu.neo?%7B%22ref%22%3A%22~%22%7D";
        assert_eq!(uri_to_path(git_uri), None);
        assert!(uri_to_path("file:///tmp/demo.neo?foo=bar").is_some());

        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: git_uri, text: "fn main() -> i32:\n    return missing_fn()\n" } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);
        // Only the initialize response should be sent, no publishDiagnostics for `git:` URIs.
        assert_eq!(responses.len(), 1, "unexpected responses: {responses:?}");
    }

    #[test]
    fn lsp_glass_box_hover_and_target_switcher() {
        let src = "\
struct Item:
    x: f32
    y: f32

view ItemView:
    mut x: f32
    y: f32

fn scale_items(mut dst: mut [f32], src: [f32], k: f32):
    n = dst.len()
    simd loop i in 0..n:
        dst[i] = src[i] * k
";
        let uri = "file:///tmp/glass_box_hover.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src } },
            },
            // Hover `scale_items` on default host target (line 8, col 4)
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/hover",
                params: { textDocument: { uri: uri }, position: { line: 8, character: 4 } },
            },
            // Switch target to x86_64-avx2 + native-release
            object! {
                jsonrpc: "2.0",
                method: "neolang/setInspectTarget",
                params: { target: "x86_64-avx2", profile: "native-release" },
            },
            // Hover `scale_items` again -> should report x86-64 avx2, native release
            object! {
                jsonrpc: "2.0",
                id: 3,
                method: "textDocument/hover",
                params: { textDocument: { uri: uri }, position: { line: 8, character: 4 } },
            },
            // Hover `simd` keyword of `simd loop` (line 10, col 5)
            object! {
                jsonrpc: "2.0",
                id: 4,
                method: "textDocument/hover",
                params: { textDocument: { uri: uri }, position: { line: 10, character: 5 } },
            },
            // Hover `ItemView` (line 4, col 6)
            object! {
                jsonrpc: "2.0",
                id: 5,
                method: "textDocument/hover",
                params: { textDocument: { uri: uri }, position: { line: 4, character: 6 } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        let hover_by_id = |id: i32| -> String {
            responses
                .iter()
                .find(|r| r["id"].as_i32() == Some(id))
                .and_then(|r| r["result"]["contents"]["value"].as_str())
                .unwrap_or("")
                .to_string()
        };

        let h2 = hover_by_id(2);
        assert!(h2.contains("**Codegen**"), "expected Codegen header, got:\n{h2}");
        assert!(h2.contains("Regs:"), "expected Regs line, got:\n{h2}");

        let h3 = hover_by_id(3);
        assert!(
            h3.contains("x86-64 avx2") && h3.contains("native release"),
            "expected x86-64 avx2 / native release after switch, got:\n{h3}"
        );

        let h4 = hover_by_id(4);
        assert!(
            h4.contains("simd loop") && h4.contains("Shape:") && h4.contains("Checks:"),
            "expected simd loop hover, got:\n{h4}"
        );

        let h5 = hover_by_id(5);
        assert!(
            h5.contains("ABI:") && h5.contains("read=0x") && h5.contains("write=0x"),
            "expected view ABI & bitmasks, got:\n{h5}"
        );
    }

    #[test]
    fn lsp_inspect_function_and_perf_markers() {
        let src = "\
fn scale_items(mut dst: mut [f32], src: [f32], k: f32):
    n = dst.len()
    simd loop i in 0..n:
        dst[i] = src[i] * k
";
        let uri = "file:///tmp/inspect_pane_test.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src } },
            },
            object! {
                jsonrpc: "2.0",
                method: "neolang/setInspectTarget",
                params: { target: "x86_64-avx2", profile: "native-release" },
            },
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "neolang/inspectFunction",
                params: { textDocument: { uri: uri }, position: { line: 2, character: 4 } },
            },
            object! {
                jsonrpc: "2.0",
                id: 3,
                method: "neolang/perfMarkers",
                params: { textDocument: { uri: uri } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        let by_id = |id: i32| -> &JsonValue {
            responses
                .iter()
                .find(|r| r["id"].as_i32() == Some(id))
                .expect("response")
        };

        let r2 = &by_id(2)["result"];
        assert_eq!(r2["name"].as_str(), Some("scale_items"));
        assert_eq!(r2["target"].as_str(), Some("x86-64 avx2"));
        assert_eq!(r2["vecWidth"].as_u32(), Some(16));
        assert!(r2["totalInsns"].as_u32().unwrap_or(0) > 0);
        assert!(r2["simdInsns"].as_u32().unwrap_or(0) > 0);
        assert!(r2["insns"].len() > 0);

        let r3 = &by_id(3)["result"];
        assert_eq!(r3["lenses"].len(), 1);
        assert_eq!(r3["lenses"][0]["fnName"].as_str(), Some("scale_items"));
        assert!(r3["markers"].len() > 0);
    }

    #[test]
    fn lsp_codegen_contracts_and_jit_bench() {
        let src = "\
@requires(no_spills, no_checks)
fn ok_add(a: i32, b: i32) -> i32:
    return a +% b

@requires(max_bytes(4))
fn too_big(a: i32, b: i32) -> i32:
    return a +% b +% 1 +% 2

@bench(\"add_loop\")
fn bench_add() -> i64:
    mut s: i64 = 0
    loop i in 0..64:
        s = s +% (i as i64)
    return s
";
        let uri = "file:///tmp/contracts_and_bench.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src } },
            },
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "neolang/runBench",
                params: { textDocument: { uri: uri }, fnName: "bench_add" },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        // Verify `@requires(max_bytes(4))` triggered a live `codegen.contract` diagnostic.
        let diags = responses
            .iter()
            .find(|r| r["method"].as_str() == Some("textDocument/publishDiagnostics"))
            .expect("publishDiagnostics");
        let has_contract_err = diags["params"]["diagnostics"].members().any(|d| {
            d["code"].as_str() == Some("codegen.contract")
                && d["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains("@requires(max_bytes(4))")
        });
        assert!(has_contract_err, "expected codegen.contract diag, got: {diags}");

        // Verify `neolang/runBench` executed `@bench` via JIT.
        let bench_src = "\
@bench(\"add_loop\")
fn bench_add() -> i64:
    mut s: i64 = 0
    loop i in 0..64:
        s = s +% (i as i64)
    return s
";
        let bench_uri = "file:///tmp/bench_only.neo";
        let b_res = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: bench_uri, languageId: "neolang", version: 1, text: bench_src } },
            },
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "neolang/runBench",
                params: { textDocument: { uri: bench_uri }, fnName: "bench_add" },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);
        let r2 = &b_res
            .iter()
            .find(|r| r["id"].as_i32() == Some(2))
            .expect("bench response")["result"];
        assert!(r2["error"].is_null(), "bench error: {r2}");
        assert_eq!(r2["name"].as_str(), Some("add_loop"));
        assert!(r2["iters"].as_u64().unwrap_or(0) >= 10);
        assert!(r2["codeBytes"].as_u32().unwrap_or(0) > 0);
    }

    #[test]
    fn lsp_find_all_references_single_and_cross_file() {
        let src = "\
const LIMIT: i64 = 10

enum Anchor:
    TopLeft
    Center

struct Box:
    w: i64

@inline
fn anchor_x(a: Anchor) -> i64:
    return match a:
        Anchor.Center: LIMIT
        _: 0

fn unused_fn() -> i64:
    return 1

fn main() -> i64:
    let b = Box(w: 4)
    let x = anchor_x(Anchor.Center)
    let y = Anchor.TopLeft.anchor_x()
    return b.w + x + y
";
        let uri = "file:///tmp/test_refs_single.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src } },
            },
            // 2: `anchor_x` with includeDeclaration = true (decl + direct call + UFCS call = 3)
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: uri },
                    position: { line: 10, character: 5 },
                    context: { includeDeclaration: true },
                },
            },
            // 3: `anchor_x` with includeDeclaration = false (direct call + UFCS call = 2)
            object! {
                jsonrpc: "2.0",
                id: 3,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: uri },
                    position: { line: 10, character: 5 },
                    context: { includeDeclaration: false },
                },
            },
            // 4: local `a` in `anchor_x` with includeDeclaration = false (only `match a:` = 1)
            object! {
                jsonrpc: "2.0",
                id: 4,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: uri },
                    position: { line: 10, character: 12 },
                    context: { includeDeclaration: false },
                },
            },
            // 5: struct field `w` with includeDeclaration = false (`Box(w: 4)` + `b.w` = 2)
            object! {
                jsonrpc: "2.0",
                id: 5,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: uri },
                    position: { line: 7, character: 4 },
                    context: { includeDeclaration: false },
                },
            },
            // 6: enum variant `Center` with includeDeclaration = true (decl + match + call = 3)
            object! {
                jsonrpc: "2.0",
                id: 6,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: uri },
                    position: { line: 4, character: 5 },
                    context: { includeDeclaration: true },
                },
            },
            // 7: const `LIMIT` with includeDeclaration = false (1)
            object! {
                jsonrpc: "2.0",
                id: 7,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: uri },
                    position: { line: 0, character: 7 },
                    context: { includeDeclaration: false },
                },
            },
            // 8: unreferenced function with includeDeclaration = false -> []
            object! {
                jsonrpc: "2.0",
                id: 8,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: uri },
                    position: { line: 15, character: 5 },
                    context: { includeDeclaration: false },
                },
            },
            // 9: keyword `fn` -> null
            object! {
                jsonrpc: "2.0",
                id: 9,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: uri },
                    position: { line: 10, character: 0 },
                    context: { includeDeclaration: true },
                },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        let resp_by_id = |id: i32| -> &JsonValue {
            &responses
                .iter()
                .find(|r| r["id"].as_i32() == Some(id))
                .unwrap()["result"]
        };

        assert_eq!(resp_by_id(1)["capabilities"]["referencesProvider"], JsonValue::Boolean(true));

        let anchor_with_decl = resp_by_id(2);
        let anchor_lines: Vec<u32> = anchor_with_decl
            .members()
            .map(|loc| loc["range"]["start"]["line"].as_u32().unwrap())
            .collect();
        assert_eq!(anchor_lines, vec![10, 20, 21], "anchor_x with decl: {anchor_with_decl}");

        let anchor_no_decl = resp_by_id(3);
        let anchor_no_decl_lines: Vec<u32> = anchor_no_decl
            .members()
            .map(|loc| loc["range"]["start"]["line"].as_u32().unwrap())
            .collect();
        assert_eq!(anchor_no_decl_lines, vec![20, 21], "anchor_x without decl: {anchor_no_decl}");

        assert_eq!(resp_by_id(4).len(), 1, "local `a` without decl: {}", resp_by_id(4));
        assert_eq!(resp_by_id(5).len(), 2, "field `w` without decl: {}", resp_by_id(5));
        assert_eq!(resp_by_id(6).len(), 3, "variant `Center` with decl: {}", resp_by_id(6));
        assert_eq!(resp_by_id(7).len(), 1, "const `LIMIT` without decl: {}", resp_by_id(7));
        assert_eq!(resp_by_id(8).len(), 0, "unused_fn without decl: {}", resp_by_id(8));
        assert!(resp_by_id(9).is_null(), "keyword should return null: {}", resp_by_id(9));

        // Cross-file references: defs.neo (open), app.neo (open), extra.neo (unopened on disk).
        let dir = std::env::temp_dir().join(format!("neolang_lsp_refs_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let defs_path = dir.join("defs.neo");
        let app_path = dir.join("app.neo");
        let extra_path = dir.join("extra.neo");

        let defs_src = "\
fn helper(v: i64) -> i64:
    return v + 1
";
        let app_src = "\
use defs

fn run_app() -> i64:
    return helper(2)
";
        let extra_src = "\
use defs

fn unrelated() -> i64:
    return 99

fn run_extra() -> i64:
    return helper(3)
";
        std::fs::write(&defs_path, defs_src).unwrap();
        std::fs::write(&app_path, app_src).unwrap();
        std::fs::write(&extra_path, extra_src).unwrap();

        let root_uri = path_to_uri(&dir);
        let defs_uri = path_to_uri(&defs_path);
        let app_uri = path_to_uri(&app_path);
        let extra_uri = path_to_uri(&extra_path);

        let cross = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: { rootUri: root_uri } },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: defs_uri.clone(), languageId: "neolang", version: 1, text: defs_src } },
            },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: app_uri.clone(), languageId: "neolang", version: 1, text: app_src } },
            },
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: defs_uri.clone() },
                    position: { line: 0, character: 4 },
                    context: { includeDeclaration: true },
                },
            },
            object! {
                jsonrpc: "2.0",
                id: 3,
                method: "textDocument/references",
                params: {
                    textDocument: { uri: defs_uri.clone() },
                    position: { line: 0, character: 4 },
                    context: { includeDeclaration: false },
                },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        let _ = std::fs::remove_dir_all(&dir);

        let cross_with_decl = &cross
            .iter()
            .find(|r| r["id"].as_i32() == Some(2))
            .unwrap()["result"];
        let uris_with_decl: Vec<&str> = cross_with_decl
            .members()
            .map(|l| l["uri"].as_str().unwrap())
            .collect();
        assert_eq!(uris_with_decl.len(), 3, "cross-file with decl: {cross_with_decl}");
        assert!(uris_with_decl.contains(&app_uri.as_str()));
        assert!(uris_with_decl.contains(&defs_uri.as_str()));
        assert!(uris_with_decl.contains(&extra_uri.as_str()));

        let cross_no_decl = &cross
            .iter()
            .find(|r| r["id"].as_i32() == Some(3))
            .unwrap()["result"];
        let uris_no_decl: Vec<&str> = cross_no_decl
            .members()
            .map(|l| l["uri"].as_str().unwrap())
            .collect();
        assert_eq!(uris_no_decl.len(), 2, "cross-file without decl: {cross_no_decl}");
        assert!(uris_no_decl.contains(&app_uri.as_str()));
        assert!(uris_no_decl.contains(&extra_uri.as_str()));
        assert!(!uris_no_decl.contains(&defs_uri.as_str()));
    }

    #[test]
    fn lsp_builtin_hovers_include_builtin_tag_and_descriptions() {
        let src = "\
struct Item:
    x: f32

fn main():
    mut t = Table[Item]()
    _ = t.push(Item(1.0))
    r = t.row_assert(0)
    _ = t.x[r]
    mut v = Vec[i64]()
    v.push(42)
    s = String.from(\"hi\")
    _ = s.len()
    a = sin(1.0)
    b = clock_nanos()
    c = ctz(8 as u64)
    _ = a
    _ = b
    _ = c
";
        let uri = "file:///tmp/builtin_hovers.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src } },
            },
            // line 6: `    r = t.row_assert(0)` -> col 12 (`row_assert`)
            object! { jsonrpc: "2.0", id: 2, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 6, character: 12 } } },
            // line 5: `    _ = t.push(Item(1.0))` -> col 11 (`push`)
            object! { jsonrpc: "2.0", id: 3, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 5, character: 11 } } },
            // line 9: `    v.push(42)` -> col 7 (`push`)
            object! { jsonrpc: "2.0", id: 4, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 9, character: 7 } } },
            // line 10: `    s = String.from("hi")` -> col 16 (`from`)
            object! { jsonrpc: "2.0", id: 5, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 10, character: 16 } } },
            // line 12: `    a = sin(1.0)` -> col 9 (`sin`)
            object! { jsonrpc: "2.0", id: 6, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 12, character: 9 } } },
            // line 13: `    b = clock_nanos()` -> col 10 (`clock_nanos`)
            object! { jsonrpc: "2.0", id: 7, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 13, character: 10 } } },
            // line 14: `    c = ctz(8 as u64)` -> col 9 (`ctz`)
            object! { jsonrpc: "2.0", id: 8, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 14, character: 9 } } },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        let hover_val = |id: i32| -> &str {
            let resp = responses
                .iter()
                .find(|r| r["id"].as_i32() == Some(id))
                .unwrap();
            resp["result"]["contents"]["value"]
                .as_str()
                .unwrap_or_else(|| panic!("id {id} hover missing: {resp}"))
        };

        let h_row_assert = hover_val(2);
        assert!(h_row_assert.contains("row_assert") && h_row_assert.contains("*(builtin)*") && h_row_assert.contains("Traps if out of bounds"), "row_assert hover: {h_row_assert}");

        let h_tbl_push = hover_val(3);
        assert!(h_tbl_push.contains("Table[Item].push") && h_tbl_push.contains("*(builtin)*"), "table push hover: {h_tbl_push}");

        let h_vec_push = hover_val(4);
        assert!(h_vec_push.contains("Vec[i64].push") && h_vec_push.contains("*(builtin)*"), "vec push hover: {h_vec_push}");

        let h_from_str = hover_val(5);
        assert!(h_from_str.contains("String.from(") && h_from_str.contains("*(builtin)*"), "from hover: {h_from_str}");

        let h_sin = hover_val(6);
        assert!(h_sin.contains("fn sin(") && h_sin.contains("*(builtin)*") && h_sin.contains("sine"), "sin hover: {h_sin}");

        let h_clock = hover_val(7);
        assert!(h_clock.contains("fn clock_nanos()") && h_clock.contains("*(builtin)*") && h_clock.contains("nanoseconds"), "clock_nanos hover: {h_clock}");

        let h_ctz = hover_val(8);
        assert!(h_ctz.contains("fn ctz(") && h_ctz.contains("*(builtin)*") && h_ctz.contains("trailing zero"), "ctz hover: {h_ctz}");
    }

    #[test]
    fn lsp_external_project_resolves_std_and_transitive_uses() {
        let ext_dir = std::env::temp_dir().join("neoc_lsp_ext_std_test");
        let _ = std::fs::remove_dir_all(&ext_dir);
        std::fs::create_dir_all(&ext_dir).unwrap();
        let file_path = ext_dir.join("app.neo");
        let src = "\
use ui

fn draw(mut ui: Ui):
    with ui.flow_down().w(92).align(Anchor.Center):
        ui.text(\"ok\").fg(0xFFFFFFFF).font_size(11.0)
";
        std::fs::write(&file_path, src).unwrap();

        let root_uri = path_to_uri(&ext_dir);
        let file_uri = path_to_uri(&file_path);
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: { rootUri: root_uri } },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: file_uri, languageId: "neolang", version: 1, text: src } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);
        let _ = std::fs::remove_dir_all(&ext_dir);

        let diag_msg = responses
            .iter()
            .find(|r| r["method"].as_str() == Some("textDocument/publishDiagnostics"))
            .expect("publishDiagnostics missing");
        let diags = &diag_msg["params"]["diagnostics"];
        assert!(diags.is_empty(), "expected 0 diagnostics for external std use, got: {diags}");
    }

    #[test]
    fn lsp_unused_fn_respects_cross_file_calls() {
        let dir = std::env::temp_dir().join(format!("neoc_lsp_unused_cross_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let sub = dir.join("app");
        std::fs::create_dir_all(&sub).unwrap();

        let helpers_path = dir.join("helpers.neo");
        let main_path = dir.join("main.neo");
        let caller_path = sub.join("caller.neo");

        let helpers_src = "\
fn used_by_sibling(x: i64) -> i64:
    return x + 1

fn used_by_other_dir(x: i64) -> i64:
    return x + 2

fn truly_unused(x: i64) -> i64:
    return x + 3
";
        let main_src = "\
fn main():
    _ = used_by_sibling(1)
";
        let caller_src = "\
use helpers

fn run() -> i64:
    return used_by_other_dir(5)
";
        std::fs::write(&helpers_path, helpers_src).unwrap();
        std::fs::write(&main_path, main_src).unwrap();
        std::fs::write(&caller_path, caller_src).unwrap();

        let root_uri = path_to_uri(&dir);
        let helpers_uri = path_to_uri(&helpers_path);
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: { rootUri: root_uri } },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: helpers_uri, languageId: "neolang", version: 1, text: helpers_src } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);
        let _ = std::fs::remove_dir_all(&dir);

        let diag_msg = responses
            .iter()
            .find(|r| r["method"].as_str() == Some("textDocument/publishDiagnostics"))
            .expect("publishDiagnostics missing");
        let msgs: Vec<&str> = diag_msg["params"]["diagnostics"]
            .members()
            .filter_map(|d| d["message"].as_str())
            .collect();
        assert_eq!(
            msgs.len(),
            1,
            "expected only `truly_unused` warning, got: {msgs:?}"
        );
        assert!(
            msgs[0].contains("truly_unused"),
            "expected `truly_unused` warning, got: {msgs:?}"
        );
    }
}
