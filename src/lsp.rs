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

use crate::asm_verify::{AsmIntrinsic, AsmTy, asm_namespace_doc, asm_target_namespaces};
use crate::ast::*;
use crate::config::{CompileOptions, CompileProfile, TargetArch};
use crate::inspect::{
    FnLoweringReport, InspectScratch, check_typed_fn_contracts, format_hover_call_site,
    format_hover_expr_insns, format_hover_fn_budget, format_hover_local_reg,
    format_hover_simd_loop, inspect_opts_for_kind, inspect_typed_fn, origin_badge, profile_label,
    qualified_fn_name, struct_padding_bytes, target_label, view_rw_masks,
};
use crate::ir::IrFunc;
use crate::link::{IsaClass, OriginTag};
use crate::lexer::{TokKind, Tokens, lex_slice};
use crate::parser::{ParserScratch, parse_body_with_scratch, scan_top_level};
use crate::runtime::RuntimeFn;
use crate::sema::{
    AsciiOp, AtomicOp, BitOp, ColMaskOp, ColReduceOp, ConstVal, FnId,
    FnSig, GpuBufferOp, GpuIntrinsicOp, GpuPtrOp, GpuSliceOp, GpuTexOp, LocalId, LocalInfo, MapOp, PtrOp,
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
    pub const CLASS: u32 = 5;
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
    let bytes = stripped.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' {
            if i + 2 >= bytes.len() {
                return None;
            }
            if let (Some(h1), Some(h2)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            ) {
                out.push(((h1 << 4) | h2) as u8);
            }
            i += 3;
        } else {
            out.push(bytes[i]);
            i += 1;
        }
    }
    #[cfg_attr(not(windows), allow(unused_mut))]
    let mut decoded = String::from_utf8_lossy(&out).into_owned();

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
        const MAX_CONTENT_LENGTH: usize = 32 * 1024 * 1024;
        const MAX_HEADERS: usize = 64;
        const MAX_HEADER_LINE: u64 = 8192;

        let mut content_length = None;
        let mut line = String::new();
        let mut header_count = 0usize;

        loop {
            line.clear();
            let bytes_read = std::io::Read::take(self.reader.by_ref(), MAX_HEADER_LINE + 1)
                .read_line(&mut line)?;
            if bytes_read == 0 {
                return Ok(None);
            }
            if bytes_read as u64 > MAX_HEADER_LINE {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "LSP header line exceeds limit",
                ));
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            header_count += 1;
            if header_count > MAX_HEADERS {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "LSP header count exceeds limit",
                ));
            }
            if let Some((name, val)) = trimmed.split_once(':') {
                if name.eq_ignore_ascii_case("Content-Length") {
                    content_length = val.trim().parse::<usize>().ok();
                }
            }
        }

        if let Some(len) = content_length {
            if len > MAX_CONTENT_LENGTH {
                return Err(io::Error::new(
                    io::ErrorKind::InvalidData,
                    "LSP Content-Length exceeds limit",
                ));
            }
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

struct LocalSymTable {
    base_len: u32,
    buf: String,
    entries: Vec<(u32, u32)>,
}

impl LocalSymTable {
    fn from_local_interner(li: &LocalInterner<'_>) -> Self {
        let (src_buf, src_entries, base_len) = li.local_slice();
        if src_entries.is_empty() {
            return Self {
                base_len,
                buf: String::new(),
                entries: Vec::new(),
            };
        }
        let mut total = 0usize;
        for &(_, len) in src_entries {
            total += len as usize;
        }
        let mut buf = String::with_capacity(total);
        let mut entries = Vec::with_capacity(src_entries.len());
        for &(start, len) in src_entries {
            let new_start = buf.len() as u32;
            buf.push_str(&src_buf[start as usize..(start + len) as usize]);
            entries.push((new_start, len));
        }
        Self {
            base_len,
            buf,
            entries,
        }
    }

    #[inline]
    fn resolve<'a>(&'a self, base: &'a Interner, id: SymId) -> &'a str {
        if id.0 < self.base_len {
            base.resolve(id)
        } else {
            let lidx = (id.0 - self.base_len) as usize;
            if let Some(&(start, len)) = self.entries.get(lidx) {
                &self.buf[start as usize..(start + len) as usize]
            } else {
                ""
            }
        }
    }
}

struct FnAnalysis {
    fid: FnId,
    parsed: ParsedBody,
    has_errors: bool,
    ast: AstArena,
    typed: TypedBody,
    local_syms: LocalSymTable,
}

struct FnSymView<'a> {
    index: &'a ProgramIndex,
    local_syms: &'a LocalSymTable,
}

impl crate::span::SymInterner for FnSymView<'_> {
    fn intern_sym(&mut self, _s: &str) -> SymId {
        SymId(0)
    }
    fn resolve_sym(&self, id: SymId) -> &str {
        self.local_syms.resolve(&self.index.interner, id)
    }
}

impl FnAnalysis {
    #[inline]
    fn resolve_sym<'a>(&'a self, index: &'a ProgramIndex, sym: SymId) -> &'a str {
        self.local_syms.resolve(&index.interner, sym)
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

    fn enclosing_fn_idx(&self, offset: u32) -> Option<usize> {
        for (i, fa) in self.fn_analyses.iter().enumerate() {
            let sig = &self.index.fns[fa.fid.0 as usize];
            let start = sig.header_span.start.min(sig.body_span.start);
            let end = sig.body_span.end.max(sig.header_span.end);
            if offset >= start && offset <= end {
                return Some(i);
            }
            if start > offset {
                break;
            }
        }
        None
    }

    fn enclosing_fn(&self, offset: u32) -> Option<&FnAnalysis> {
        self.enclosing_fn_idx(offset).map(|i| &self.fn_analyses[i])
    }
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

fn read_source_path(
    path: &Path,
    open_docs: &FxHashMap<String, String>,
    std_cache: &mut Option<&mut FxHashMap<PathBuf, String>>,
) -> Option<(String, String)> {
    let file_uri = path_to_uri(path);
    if let Some(buf) = open_docs.get(&file_uri) {
        return Some((file_uri, buf.clone()));
    }
    if file_uri.contains("/std/") {
        if let Some(cache) = std_cache.as_deref_mut() {
            if let Some(cached) = cache.get(path) {
                return Some((file_uri, cached.clone()));
            }
            let content = std::fs::read_to_string(path).ok()?;
            cache.insert(path.to_path_buf(), content.clone());
            return Some((file_uri, content));
        }
    }
    std::fs::read_to_string(path).ok().map(|s| (file_uri, s))
}

fn analyze_document(
    uri: &str,
    text: &str,
    open_docs: &FxHashMap<String, String>,
    workspace_root: Option<&Path>,
    workspace_idents: Option<&mut WorkspaceIdentCache>,
    mut std_cache: Option<&mut FxHashMap<PathBuf, String>>,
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
                if let Some((_, content)) = read_source_path(&p, open_docs, &mut std_cache) {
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
        let Some((file_uri, content)) = read_source_path(&path, open_docs, &mut std_cache) else {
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
            TopItem::Vtable(vt) => {
                if let Some(&tid) = index.type_by_name.get(&vt.name) {
                    type_spans.insert(tid, vt.span);
                }
            }
            TopItem::Objc(ob) => {
                if let Some(&tid) = index.type_by_name.get(&ob.name) {
                    type_spans.insert(tid, ob.span);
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
    let mut local_interner = LocalInterner::new(&index.interner);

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
        local_interner.clear();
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
            let sc = match &mut inspect_scratch {
                Some(sc) => sc,
                None => inspect_scratch.insert(InspectScratch::default()),
            };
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

        let local_syms = LocalSymTable::from_local_interner(&local_interner);
        fn_analyses.push(FnAnalysis {
            fid,
            parsed,
            has_errors: had_fn_err,
            ast,
            typed,
            local_syms,
        });
    }
    drop(local_interner);
    fn_analyses.sort_unstable_by_key(|fa| {
        let sig = &index.fns[fa.fid.0 as usize];
        sig.header_span.start.min(sig.body_span.start)
    });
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
    let kw = if sig.is_extern {
        "extern fn"
    } else {
        match sig.kind {
            FnKind::Kernel => "kernel",
            FnKind::Asm(_) => "asm",
            FnKind::Normal => "fn",
        }
    };
    let name = if let FnKind::Asm(target) = sig.kind {
        format!("{}.{}", target.as_str(), index.interner.resolve(sig.name))
    } else if let Some(owner) = sig.owner_type {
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

/// Shared built-in generic/container type metadata: `(name, sig, desc)`.
/// Used by `builtin_hover`, `push_type_completions`, and semantic token classification.
const BUILTIN_TYPES: &[(&str, &str, &str)] = &[
    ("String", "String", "Owned, growable heap-allocated UTF-8 string (`with_capacity`, `from`, `from_utf8`, `push_str`, `push_fmt`, `as_str`)."),
    ("Vec", "Vec[T]", "Owned, dynamically resizable contiguous array (`push`, `pop`, `insert`, `remove`, `len`, `clear`, `reserve`, `resize`, `as_mut_slice`)."),
    ("Map", "Map[K, V]", "Owned hash map (`insert`, `get`, `contains`, `remove`, `len`)."),
    ("Table", "Table[T]", "Owned 64B-aligned SIMD-padded SoA table (`push`, `spawn`, `destroy`, `swap_remove`, `get`, `set`, `row`, `row_assert`, `clear`, `reserve`, `append`, `count`, `rows`)."),
    ("RowId", "RowId[T]", "Zero-cost, lexically scoped verified row index into a `Table[T]` for bounds-check-free column access."),
    ("Soa", "Soa[T, N]", "Register-resident Structure-of-Arrays block of `N` structs (`Soa[T, N].load(slice)`, `block.store(mut_slice)`)."),
    ("Mask", "Mask[N]", "`N`-lane SIMD predicate mask (`select`, `bits`, `any`, `all`, `count`, `indices`)."),
    ("Region", "Region(cap_bytes: u64)", "Linear bump allocator arena with `checkpoint()`, `format()`, `alloc()`, and `with` scope rollback."),
    ("Option", "Option[T]", "Optional value: `Some(val)` or `None` (also `Option.Some` / `Option.None`). Supports `?`, `or`, and `is`."),
    ("Result", "Result[T, E]", "Fallible result: `Ok(val)` or `Err(err)` (also `Result.Ok` / `Result.Err`). Supports `?`, `or`, and `is`."),
    ("Handle", "Handle[T]", "Generational slot-map handle referencing a row inside a `Table[T]`."),
    ("Task", "Task[T]", "Asynchronous task returned by `spawn`; await with `.join()`, poll with `.try_take()`, or cancel with `.cancel()`."),
    ("Atomic", "Atomic[T](init)", "Lock-free scalar atomic (`i32`, `i64`, `u32`, `u64`, `f32`, `f64`, `bool`) with explicit `Ordering`, `.share()`, and `wait`/`notify_*` on `Atomic[u32]`."),
    ("Ordering", "Ordering.{Relaxed | Acquire | Release | AcqRel | SeqCst}", "Explicit atomic memory ordering."),
    ("RingBuffer", "(tx, rx) = RingBuffer[T](cap: u64)", "Cache-line-padded bounded lock-free SPSC ring buffer returning `(RingTx[T], RingRx[T])`."),
    ("RingTx", "RingTx[T]", "Affine producer endpoint of a `RingBuffer[T]` (`write_slice`, `commit`, `available_write`, `capacity`)."),
    ("RingRx", "RingRx[T]", "Affine consumer endpoint of a `RingBuffer[T]` (`read_slice`, `consume`, `available_read`, `capacity`)."),
    ("TripleBuffer", "(writer, reader) = TripleBuffer[Vec[T] | Table[T]]()", "Wait-free triple-buffered container swap returning `(TripleWriter[C], TripleReader[C])`."),
    ("TripleWriter", "TripleWriter[C]", "Affine producer endpoint of a `TripleBuffer[C]` (`back`, `publish`)."),
    ("TripleReader", "TripleReader[C]", "Affine consumer endpoint of a `TripleBuffer[C]` (`front`, `swap`)."),
    ("Ptr", "Ptr[T]", "Non-null raw pointer type for C-ABI FFI (`--profile=native` + `unsafe:` blocks). Wrap in `Option[Ptr[T]]` for nullable pointers."),
    ("Box", "Box[T]", "Owned single-value heap allocation (`Box(val)` / `Box[T](val)`). Automatically drops inner `T` and frees memory on scope exit."),
    ("Gpu", "Gpu[T]", "Read-only GPU device pointer (`addr`, `add`, `as_rw`)."),
    ("GpuRw", "GpuRw[T]", "Read-write GPU device pointer (`addr`, `add`, `as_ro`, `atomic_*`)."),
    ("GpuSlice", "GpuSlice[T]", "Read-only GPU device slice (`len`, `ptr`)."),
    ("GpuSliceRw", "GpuSliceRw[T]", "Read-write GPU device slice (`len`, `ptr`, `as_ro`)."),
    ("GpuBuffer", "GpuBuffer[T]", "Owned GPU device buffer (`ptr`, `ptr_rw`, `slice`, `slice_rw`, `len`, `block`, `write`, `read`, `free`)."),
    ("GpuTable", "GpuTable[T]", "GPU-resident Structure-of-Arrays table."),
    ("Cursor", "Cursor[T]", "Statically verified assembly memory cursor (`remaining: u64`, `advance(n: u64)`) created via `slice.cursor()` inside `asm <target>.<name>`."),
];

/// Shared built-in function/intrinsic metadata: `(name, sig, desc)`.
const BUILTIN_FNS: &[(&str, &str, &str)] = &[
    ("print", "fn print(args...)", "Formats and prints arguments to stdout followed by a newline."),
    ("write", "fn write(args...)", "Formats and writes arguments to stdout without a trailing newline."),
    ("format", "fn format(template: str, args...) -> String", "Formats `template` with `args` into a newly allocated owned `String`."),
    ("fmt", "fn fmt(args...) -> String", "Concatenates displayable `args` (with optional `.f(n)`, `.pad(n)`, `.hex()`, `.HEX()`, `.bin()`, `.dbg()`) into a newly allocated owned `String`."),
    ("debug", "fn debug(val: T) -> T", "Prints the debug representation of `val` and returns it (also callable via UFCS `x.debug()`)."),
    ("assert", "fn assert(cond: bool, msg...)", "Traps if `cond` is false, printing comparison values on failure."),
    ("static_assert", "comptime fn static_assert(cond: bool, msg?)", "Fails compilation if `cond` evaluates to false at compile time."),
    ("as_bytes", "fn as_bytes(val: T) -> [u8]", "Returns a zero-copy read-only byte slice viewing a POD value."),
    ("clone", "fn clone(val: T) -> T", "Deep-copies a cloneable value without consuming it."),
    ("select", "fn select(cond: bool, a: T, b: T) -> T", "Returns `a` if `cond` is true, otherwise `b`, evaluated inline."),
    ("splat", "fn splat(val: T) -> [T, N]", "Creates a fixed-size array with every element set to `val`."),
    ("uninit", "unsafe fn uninit() -> T", "Allocates uninitialized storage for a `Copy` type without zeroing."),
    ("reinterpret", "fn reinterpret[T](val) -> T", "Reinterprets the raw bits of an equal-sized numeric scalar or SIMD value as type `T`."),
    ("simd_stream_fence", "fn simd_stream_fence()", "Emits a store fence for prior `@stream(unfenced)` streaming stores (`sfence` on x86-64, no-op on AArch64)."),
    ("ctz", "fn ctz(x: Int) -> u32", "Counts trailing zero bits in `x` (returns bit-width for `0`)."),
    ("clz", "fn clz(x: Int) -> u32", "Counts leading zero bits in `x` (returns bit-width for `0`)."),
    ("popcnt", "fn popcnt(x: Int) -> u32", "Counts the number of set (`1`) bits in `x`."),
    ("Ptr.as_slice", "unsafe fn Ptr[T].as_slice(self, len: u64) -> [T]", "Creates a read-only slice of `len` elements starting at raw pointer `self`."),
    ("Ptr.as_mut_slice", "unsafe fn mut Ptr[T].as_mut_slice(self, len: u64) -> mut [T]", "Creates a mutable slice of `len` elements starting at raw pointer `self`."),
    ("Ptr.as_str", "unsafe fn Ptr[u8].as_str(self, len: u64) -> str", "Forms a borrowed `str` from a raw UTF-8 pointer and byte length (`unsafe`)."),
    ("Box.from_raw", "unsafe fn Box.from_raw(p: mut Ptr[T]) -> Box[T]", "Reconstructs an owning `Box[T]` from a raw heap pointer previously returned by `Box.into_raw`."),
    ("Com.from_raw", "unsafe fn Com.from_raw(r: ComRef[V]) -> Com[V]", "Adopts an owned COM interface reference previously released from RAII via `Com[V].into_raw`."),
    ("Objc.from_raw", "unsafe fn Objc.from_raw(id: Id[T]) -> Objc[T]", "Adopts an owned Objective-C object reference previously released from RAII via `Objc[T].into_raw`."),
    ("sin", "fn sin(x: f64 | f32) -> f64 | f32", "Computes the sine of `x` in radians."),
    ("cos", "fn cos(x: f64 | f32) -> f64 | f32", "Computes the cosine of `x` in radians."),
    ("tan", "fn tan(x: f64 | f32) -> f64 | f32", "Computes the tangent of `x` in radians."),
    ("asin", "fn asin(x: f64 | f32) -> f64 | f32", "Computes the arcsine of `x` in radians."),
    ("acos", "fn acos(x: f64 | f32) -> f64 | f32", "Computes the arccosine of `x` in radians."),
    ("atan", "fn atan(x: f64 | f32) -> f64 | f32", "Computes the arctangent of `x` in radians."),
    ("atan2", "fn atan2(y: f64 | f32, x: f64 | f32) -> f64 | f32", "Computes the four-quadrant arctangent of `y / x` in radians."),
    ("sqrt", "fn sqrt(x: f64 | f32) -> f64 | f32", "Computes the square root of `x`."),
    ("pow", "fn pow(base: f64 | f32, exp: f64 | f32) -> f64 | f32", "Raises `base` to the power `exp`."),
    ("floor", "fn floor(x: f64 | f32) -> f64 | f32", "Rounds `x` down to the nearest integer value."),
    ("ceil", "fn ceil(x: f64 | f32) -> f64 | f32", "Rounds `x` up to the nearest integer value."),
    ("round", "fn round(x: f64 | f32) -> f64 | f32", "Rounds `x` to the nearest integer value."),
    ("trunc", "fn trunc(x: f64 | f32) -> f64 | f32", "Truncates the fractional part of `x` toward zero."),
    ("exp", "fn exp(x: f64 | f32) -> f64 | f32", "Computes `e^x`."),
    ("log", "fn log(x: f64 | f32) -> f64 | f32", "Computes the natural logarithm `ln(x)`."),
    ("log10", "fn log10(x: f64 | f32) -> f64 | f32", "Computes the base-10 logarithm `log10(x)`."),
    ("abs", "fn abs(x: T) -> T", "Returns the absolute value of `x`."),
    ("min", "fn min(a: T, b: T) -> T", "Returns the smaller of `a` and `b`."),
    ("max", "fn max(a: T, b: T) -> T", "Returns the larger of `a` and `b`."),
    ("clamp", "fn clamp(x: T, lo: T, hi: T) -> T", "Clamps `x` to the inclusive range `[lo, hi]`."),
    ("fma", "fn fma(a: T, b: T, c: T) -> T", "Computes fused multiply-add `a * b + c`."),
    ("lerp", "fn lerp(a: T, b: T, t: T) -> T", "Linearly interpolates between `a` and `b` by factor `t`."),
    ("sign", "fn sign(x: T) -> T", "Returns `-1`, `0`, or `1` matching the sign of `x`."),
    ("sincos", "fn sincos(x: f64 | f32) -> (f64 | f32, f64 | f32)", "Computes `(sin(x), cos(x))` simultaneously."),
    ("clock_cycles", "fn clock_cycles() -> u64", "Reads the hardware CPU cycle counter."),
    ("clock_nanos", "fn clock_nanos() -> u64", "Reads the monotonic clock in nanoseconds."),
    ("clock_seconds", "fn clock_seconds() -> f64", "Reads the monotonic clock in seconds."),
    ("clock_unix_seconds", "fn clock_unix_seconds() -> i64", "Returns the current wall-clock time in seconds since 1970-01-01 UTC."),
    ("clock_utc_offset", "fn clock_utc_offset() -> i64", "Returns the local timezone's UTC offset in seconds."),
    ("clock_frequency", "fn clock_frequency() -> u64", "Returns the hardware cycle counter frequency in Hz."),
    ("timer_overhead", "fn timer_overhead() -> u64", "Returns the measured cycle overhead of reading `clock_cycles()`."),
    ("size_of", "comptime fn size_of(T) -> u64", "Compile-time size of type `T` in bytes."),
    ("align_of", "comptime fn align_of(T) -> u64", "Compile-time alignment of type `T` in bytes."),
    ("type_id", "comptime fn type_id(T) -> u32", "Compile-time numeric ID of type `T`."),
    ("simd_lanes", "comptime fn simd_lanes(T) -> u32", "Compile-time lane count of `@simd` type `T`."),
    ("simd_registers", "comptime fn simd_registers(T) -> u32", "Compile-time SIMD register count needed for `@simd` type `T`."),
    ("field_count", "comptime fn field_count(T) -> u64", "Compile-time number of fields in struct `T`."),
    ("field_offset", "comptime fn field_offset(T, field: u64 | ident) -> u64", "Compile-time byte offset of field `field` (index or name) in struct `T`."),
    ("field_name", "comptime fn field_name(T, idx: u64) -> str", "Compile-time name of field `idx` in struct `T`."),
    ("column_count", "comptime fn column_count(T) -> u64", "Compile-time number of flattened SoA columns in struct or `Table` type `T`."),
    ("column_name", "comptime fn column_name(T, idx: u64) -> str", "Compile-time name of flattened SoA column `idx` in struct or `Table` type `T`."),
    ("variant_count", "comptime fn variant_count(T) -> u64", "Compile-time number of variants in enum or flags type `T`."),
    ("variant_value", "comptime fn variant_value(T, idx: u64) -> u64", "Compile-time discriminant or bit value of variant `idx` in enum or flags type `T`."),
    ("variant_name", "comptime fn variant_name(T, idx: u64) -> str", "Compile-time name of variant `idx` in enum or flags type `T`."),
    ("type_name", "comptime fn type_name(T) -> str", "Compile-time name of type `T`."),
];

fn fmt_builtin_md(sig: &str, desc: &str) -> String {
    format!("```neolang\n{sig}\n```\n*(builtin)* {desc}")
}

fn builtin_hover(name: &str) -> Option<String> {
    if let Some((sig, desc)) = asm_namespace_doc(name) {
        return Some(format!("```neolang\n{sig}\n```\n*(asm)* {desc}"));
    }
    for &(n, sig, desc) in BUILTIN_TYPES {
        if n == name {
            return Some(fmt_builtin_md(sig, desc));
        }
    }
    for &(n, sig, desc) in BUILTIN_FNS {
        if n == name {
            return Some(fmt_builtin_md(sig, desc));
        }
    }
    None
}

fn is_builtin_hover_name(name: &str) -> bool {
    asm_namespace_doc(name).is_some()
        || is_builtin_type_name(name)
        || BUILTIN_FNS.iter().any(|&(n, _, _)| n == name)
}

#[inline]
fn is_builtin_type_name(name: &str) -> bool {
    matches!(
        name,
        "i8" | "i16"
            | "i32"
            | "i64"
            | "u8"
            | "u16"
            | "u32"
            | "u64"
            | "f32"
            | "f64"
            | "bool"
            | "str"
            | "String"
            | "Vec"
            | "Map"
            | "Table"
            | "Option"
            | "Result"
            | "Handle"
            | "RowId"
            | "Mask"
            | "Soa"
            | "Region"
            | "Task"
            | "Atomic"
            | "Ptr"
            | "GpuBuffer"
            | "Cursor"
    )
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
        RuntimeFn::ClockUnixSeconds => "clock_unix_seconds",
        RuntimeFn::ClockUtcOffset => "clock_utc_offset",
        RuntimeFn::ClockFrequency => "clock_frequency",
        RuntimeFn::TimerOverhead => "timer_overhead",
        _ => return format!("```neolang\n(builtin) {rf:?}\n```\n*(builtin)* Runtime intrinsic."),
    };
    builtin_hover(name)
        .unwrap_or_else(|| format!("```neolang\n(builtin) {rf:?}\n```\n*(builtin)* Runtime intrinsic."))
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
            for a in args.iter() {
                if let Some(found) = find_type_ref_at(a, offset) {
                    return Some(found);
                }
            }
            Some(tr)
        }
        TypeRefKind::Slice(inner)
        | TypeRefKind::MutSlice(inner)
        | TypeRefKind::MutPtr(inner)
        | TypeRefKind::Array(inner, _) => {
            find_type_ref_at(inner, offset).or(Some(tr))
        }
        TypeRefKind::Tuple(elems) => {
            for e in elems.iter() {
                if let Some(found) = find_type_ref_at(e, offset) {
                    return Some(found);
                }
            }
            Some(tr)
        }
        TypeRefKind::FnPtr(fp) => {
            for (_, p) in &fp.params {
                if let Some(found) = find_type_ref_at(p, offset) {
                    return Some(found);
                }
            }
            if let Some(r) = &fp.ret {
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

fn resolved_call_desc(call: ResolvedCall) -> &'static str {
    match call {
        ResolvedCall::VecMethod { op, .. } => match op {
            VecOp::Push => "Appends `val` to the end of the vector, growing capacity if needed.",
            VecOp::Pop => "Removes and returns the last element, or `Option.None` if empty.",
            VecOp::Insert => "Inserts `val` at `idx`, shifting later elements right. Traps if `idx > len`.",
            VecOp::Remove => "Removes and returns the element at `idx`, shifting later elements left. Traps if out of bounds.",
            VecOp::SwapRemove => "Removes and returns the element at `idx` in O(1) by moving the last element into its slot. Traps if out of bounds.",
            VecOp::Retain => "Retains only the elements for which `pred` returns `true`, dropping rejected elements in place.",
            VecOp::RemoveFirst => "Removes and drops the first element for which `pred` returns `true`, shifting later elements left.",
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
            VecOp::Extend => "Appends all elements from a slice, array, Vec, or `str` (for `Vec[u8]`) to the end of the vector.",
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
            StringOp::Push => "Appends a Unicode scalar (`char`) to the end of the string.",
            StringOp::Pop => "Removes and returns the last Unicode scalar (`char`), or `None` if empty.",
            StringOp::Truncate => "Shortens the string to at most `new_len` bytes, trapping with `runtime.utf8` if `new_len` is not a UTF-8 char boundary.",
            StringOp::PushFmt => "Formats `template` with `args` and appends the result to the string.",
            StringOp::Reserve => "Ensures capacity for at least `cap` total bytes.",
            StringOp::Clear => "Clears the string to empty without freeing its buffer.",
            StringOp::AsStr => "Borrows the string contents as a read-only `str` slice.",
            StringOp::AsBytes => "Borrows the UTF-8 bytes of the string as a `[u8]` slice.",
            StringOp::AsPtr => "Returns a raw read-only `Ptr[u8]` to the UTF-8 byte buffer (requires `unsafe:`).",
            StringOp::IntoBytes => "Consumes the `String` and returns its backing `Vec[u8]` without copying.",
        },
        ResolvedCall::StrMethod { op, .. } => match op {
            StrOp::Hash => "Computes a 64-bit hash of the string bytes.",
            StrOp::IsEmpty => "Returns `true` if the string has zero bytes.",
            StrOp::IsCharBoundary => "Returns `true` if byte index `idx` is on a UTF-8 character boundary (`0 <= idx <= len`).",
            StrOp::CmpIgnoreAsciiCase => "Compares two strings ignoring ASCII case (`< 0`, `0`, or `> 0`).",
            StrOp::EqIgnoreAsciiCase => "Returns `true` if two strings are equal ignoring ASCII case.",
        },
        ResolvedCall::StrFromUtf8 => "Validates UTF-8 bytes in a `[u8]` slice and returns a zero-copy borrowed `Result[str, Utf8Error]`.",
        ResolvedCall::CharFromU32 => "Validates a 32-bit code point and returns `Some(char)` if it is a valid Unicode scalar value, or `None`.",
        ResolvedCall::CharLenUtf8 { .. } => "Returns the number of UTF-8 bytes (1 to 4) required to encode this `char`.",
        ResolvedCall::AsciiMethod { op, .. } => match op {
            AsciiOp::ToAsciiLower => "Converts an ASCII uppercase byte (`'A'..'Z'`) to lowercase.",
            AsciiOp::ToAsciiUpper => "Converts an ASCII lowercase byte (`'a'..'z'`) to uppercase.",
        },
        ResolvedCall::RegionMethod { op, .. } => match op {
            RegionOp::Checkpoint => "Saves the current bump offset so the region can be rolled back later.",
            RegionOp::Format => "Formats `template` with `args` into the region arena and returns a `str` slice.",
            RegionOp::Alloc(_) => "Allocates a zero-initialized `mut [T]` slice backed by the region arena.",
            RegionOp::Cstr => "Copies a string with a null terminator into the region arena and returns `CStr`.",
            RegionOp::Wstr => "Encodes a string as null-terminated UTF-16LE into the region arena and returns `WStr`.",
            RegionOp::StackInit(_) => "Creates a stack-backed `Region` arena with inline stack buffer.",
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
        ResolvedCall::PtrMethod { op, .. } => match op {
            PtrOp::Add => "Advances the raw pointer by `count` elements (`count * sizeof(T)` bytes). Requires `unsafe:` in the `native` profile.",
            PtrOp::ByteAdd => "Advances the raw pointer by `bytes` bytes regardless of element type. Requires `unsafe:` in the `native` profile.",
            PtrOp::Read => "Loads a value of type `T` from the raw pointer. Requires `unsafe:`.",
            PtrOp::Write => "Stores a value of type `T` through a `mut Ptr[T]`. Requires `unsafe:`.",
        },
        ResolvedCall::GpuPtrMethod { op, .. } => match op {
            GpuPtrOp::Addr => "Returns the 64-bit GPU device address of this pointer.",
            GpuPtrOp::Add => "Offsets the GPU pointer forward by `offset` elements.",
            GpuPtrOp::AsRw => "Converts a read-only GPU pointer into a read-write `GpuRw` pointer.",
            GpuPtrOp::AsRo => "Converts a read-write GPU pointer into a read-only `Gpu` pointer.",
            GpuPtrOp::AtomicAdd => "Atomically adds `val` to `self[offset]` on the GPU and returns the previous value.",
            GpuPtrOp::AtomicSub => "Atomically subtracts `val` from `self[offset]` on the GPU and returns the previous value.",
            GpuPtrOp::AtomicMin => "Atomically computes `min(self[offset], val)` on the GPU and returns the previous value.",
            GpuPtrOp::AtomicMax => "Atomically computes `max(self[offset], val)` on the GPU and returns the previous value.",
            GpuPtrOp::AtomicAnd => "Atomically computes `self[offset] & val` on the GPU and returns the previous value.",
            GpuPtrOp::AtomicOr => "Atomically computes `self[offset] | val` on the GPU and returns the previous value.",
            GpuPtrOp::AtomicXor => "Atomically computes `self[offset] ^ val` on the GPU and returns the previous value.",
            GpuPtrOp::AtomicExchange => "Atomically replaces `self[offset]` with `val` on the GPU and returns the previous value.",
            GpuPtrOp::AtomicCas => "Atomically compares `self[offset]` with `expected` and swaps in `desired` if equal.",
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
            AtomicOp::Take => "Atomically drains the value to zero/`false` and returns the previous value, skipping the RMW write when already zero.",
            AtomicOp::FetchAdd => "Atomically adds `delta` and returns the previous value.",
            AtomicOp::FetchSub => "Atomically subtracts `delta` and returns the previous value.",
            AtomicOp::FetchOr => "Atomically bitwise-ORs `mask` and returns the previous value.",
            AtomicOp::FetchAnd => "Atomically bitwise-ANDs `mask` and returns the previous value.",
            AtomicOp::FetchXor => "Atomically bitwise-XORs `mask` and returns the previous value.",
            AtomicOp::CompareExchange => "Atomically replaces `expected` with `new` if equal; returns `true` on success.",
            AtomicOp::Wait => "Blocks the calling thread while the atomic value equals `expected` (futex wait).",
            AtomicOp::WaitTimeout => "Blocks the calling thread while the atomic value equals `expected` up to `timeout_ms` milliseconds; returns `true` if value changed.",
            AtomicOp::NotifyOne => "Wakes one thread blocked in `wait()` on this atomic.",
            AtomicOp::NotifyAll => "Wakes all threads blocked in `wait()` on this atomic.",
            AtomicOp::RawPtr => "Returns the raw handle pointer of this atomic cell for native FFI wake callbacks.",
            AtomicOp::WakeFn => "Returns the C-ABI `extern \"C\" fn(*mut u8)` wake callback pointer for `Atomic[u32]`.",
        },
        ResolvedCall::RingBufferInit { .. } => "Allocates a bounded lock-free SPSC ring buffer of `cap` elements and returns its `(RingTx, RingRx)` pair.",
        ResolvedCall::RingMethod { op, .. } => match op {
            RingOp::WriteSlice => "Borrows up to `max` contiguous writable slots from the ring buffer.",
            RingOp::Commit => "Publishes `count` written elements to the consumer.",
            RingOp::AvailableWrite => "Returns the number of free slots available to write.",
            RingOp::ReadSlice => "Borrows up to `max` contiguous readable elements from the ring buffer.",
            RingOp::Consume => "Releases `count` read elements back to the producer.",
            RingOp::AvailableRead => "Returns the number of committed elements available to read.",
            RingOp::Capacity => "Returns the total slot capacity of the ring buffer.",
        },
        ResolvedCall::TripleBufferInit { .. } => "Allocates a wait-free triple-buffered container and returns its `(TripleWriter, TripleReader)` pair.",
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
    }
}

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
        ResolvedCall::SetOverride { root_fn, field_idx, .. } => {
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
        ResolvedCall::SetSpreadOverride { root_fn, spread_alias, spread_struct, .. } => {
            let sig = &index.fns[root_fn.0 as usize];
            Some(format!(
                "```neolang\n(set spread) {}: {}\n```\nSpread builder parameter on `{}`",
                index.interner.resolve(spread_alias),
                format_type(index, Some(typed), spread_struct),
                index.interner.resolve(sig.name)
            ))
        }
        ResolvedCall::StructInit(tid) | ResolvedCall::DistinctInit(tid) | ResolvedCall::SimdSplat(tid) => {
            Some(format_type_hover(index, tid))
        }
        ResolvedCall::SimdLoad(tid) => {
            let st = format_type(index, Some(typed), tid);
            Some(fmt_builtin_md(&format!("fn {st}.load(src: [Scalar]) -> {st}"), "Loads lanes from a slice or array into a `@simd` value."))
        }
        ResolvedCall::ArrayAsSlice { elem_ty, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(fmt_builtin_md(&format!("fn as_mut_slice(mut self) -> mut [{et}]"), "Borrows the fixed-size array as a contiguous mutable slice."))
        }
        ResolvedCall::ArrayLen(n) => Some(fmt_builtin_md(
            &format!("fn len(self) -> u64  // = {n}"),
            &format!("Returns the fixed compile-time element count (`{n}`)."),
        )),
        ResolvedCall::ArraySplat(arr_ty) => Some(fmt_builtin_md(
            &format!("fn splat(val) -> {}", format_type(index, Some(typed), arr_ty)),
            "Creates a fixed-size array with every element set to `val`.",
        )),
        ResolvedCall::Uninit(ty) => Some(fmt_builtin_md(
            &format!("unsafe fn uninit() -> {}", format_type(index, Some(typed), ty)),
            "Allocates uninitialized storage for a `Copy` type without zeroing.",
        )),
        ResolvedCall::SimdMoveMask { ty: vty, .. } => Some(fmt_builtin_md(
            &format!("fn {}.movemask(self) -> u32", format_type(index, Some(typed), vty)),
            "Extracts the sign bit (MSB) of each lane of a `@simd` value into a `u32` bitmask.",
        )),
        ResolvedCall::SimdStreamFence => builtin_hover("simd_stream_fence"),
        ResolvedCall::BitIntrinsic { op, arg_ty, .. } => {
            let (name, desc) = match op {
                BitOp::Ctz => ("ctz", "Counts trailing zero bits (returns bit-width for `0`)."),
                BitOp::Clz => ("clz", "Counts leading zero bits (returns bit-width for `0`)."),
                BitOp::Popcnt => ("popcnt", "Counts the number of set (`1`) bits."),
            };
            Some(fmt_builtin_md(&format!("fn {name}(x: {}) -> u32", format_type(index, Some(typed), arg_ty)), desc))
        }
        ResolvedCall::SliceChunk { elem_ty, k, checked_opt, .. } => {
            let t = format_type(index, Some(typed), elem_ty);
            if checked_opt {
                Some(fmt_builtin_md(&format!("fn [{t}].chunk[{k}](self, idx: u64) -> Option[[{t}, {k}]]"), "Reads a fixed-size `K`-element window with a single bounds check."))
            } else {
                Some(fmt_builtin_md(&format!("fn [{t}].chunk_assert[{k}](self, idx: u64) -> [{t}, {k}]"), "Reads a fixed-size `K`-element window, trapping if out of bounds."))
            }
        }
        ResolvedCall::Reinterpret => builtin_hover("reinterpret"),
        ResolvedCall::SliceFromRawParts { is_mut, .. } => {
            builtin_hover(if is_mut { "Ptr.as_mut_slice" } else { "Ptr.as_slice" })
        }
        ResolvedCall::StrFromRawParts { .. } => builtin_hover("Ptr.as_str"),
        ResolvedCall::CpuRelax => {
            Some(fmt_builtin_md("fn cpu_relax()", "Emits a spin-loop CPU relax hint (`yield` on AArch64, `pause` on x86-64)."))
        }
        ResolvedCall::EnumInit { enum_ty, variant_idx } => {
            let meta = index.type_meta(enum_ty);
            if let TypeKind::Enum(em) = &meta.kind {
                let v = em.variants.get(variant_idx as usize)?;
                let ps: Vec<String> = v.payload.iter().map(|&t| format_type(index, Some(typed), t)).collect();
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
            Some(fmt_builtin_md(
                &format!("fn {ename}.from_int(val: i64) -> Option[{ename}]"),
                "Converts an integer discriminant to `Option.Some(variant)`, or `Option.None` if invalid.",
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
            Some(fmt_builtin_md(&format_type(index, Some(typed), tid), desc))
        }
        ResolvedCall::VecMethod { .. }
        | ResolvedCall::MapMethod { .. }
        | ResolvedCall::StringMethod { .. }
        | ResolvedCall::StringStatic(_)
        | ResolvedCall::StrMethod { .. }
        | ResolvedCall::AsciiMethod { .. }
        | ResolvedCall::RegionMethod { .. }
        | ResolvedCall::SliceMethod { .. }
        | ResolvedCall::PtrMethod { .. }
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
            Some(fmt_builtin_md(&sig, resolved_call_desc(call)))
        }
        ResolvedCall::OptionSome(ty) => Some(fmt_builtin_md(&format!("Option.Some(val) -> {}", format_type(index, Some(typed), ty)), "Wraps a value in `Option.Some`.")),
        ResolvedCall::ResultOk(ty) => Some(fmt_builtin_md(&format!("Result.Ok(val) -> {}", format_type(index, Some(typed), ty)), "Wraps a success value in `Result.Ok`.")),
        ResolvedCall::ResultErr(ty) => Some(fmt_builtin_md(&format!("Result.Err(err) -> {}", format_type(index, Some(typed), ty)), "Wraps an error value in `Result.Err`.")),
        ResolvedCall::Runtime(rf) | ResolvedCall::UfcsRuntime { func: rf, .. } => Some(format_runtime_fn(rf)),
        ResolvedCall::MathSinCos | ResolvedCall::UfcsMathSinCos(_) => builtin_hover("sincos"),
        ResolvedCall::PolyMath { op, ty, .. } => {
            let t = format_type(index, Some(typed), ty);
            let (sig, desc) = match op {
                PolyMathOp::Min => (format!("fn min(a: {t}, b: {t}) -> {t}"), "Returns the smaller of `a` and `b`."),
                PolyMathOp::Max => (format!("fn max(a: {t}, b: {t}) -> {t}"), "Returns the larger of `a` and `b`."),
                PolyMathOp::Abs => (format!("fn abs(x: {t}) -> {t}"), "Returns the absolute value of `x`."),
                PolyMathOp::Clamp => (format!("fn clamp(x: {t}, lo: {t}, hi: {t}) -> {t}"), "Clamps `x` to the inclusive range `[lo, hi]`."),
                PolyMathOp::Fma => (format!("fn fma(a: {t}, b: {t}, c: {t}) -> {t}"), "Computes fused multiply-add `a * b + c`."),
                PolyMathOp::Lerp => (format!("fn lerp(a: {t}, b: {t}, t: {t}) -> {t}"), "Linearly interpolates between `a` and `b` by factor `t`."),
                PolyMathOp::Sign => (format!("fn sign(x: {t}) -> {t}"), "Returns `-1`, `0`, or `1` matching the sign of `x`."),
            };
            Some(fmt_builtin_md(&sig, desc))
        }
        ResolvedCall::Select(ty) => {
            let t = format_type(index, Some(typed), ty);
            Some(fmt_builtin_md(&format!("fn select(cond: bool, a: {t}, b: {t}) -> {t}"), "Returns `a` if `cond` is true, otherwise `b`, evaluated inline."))
        }
        ResolvedCall::BuiltinPrint { newline } => builtin_hover(if newline { "print" } else { "write" }),
        ResolvedCall::BuiltinDebug | ResolvedCall::UfcsDebug(_) => builtin_hover("debug"),
        ResolvedCall::ComptimeInt(v) => Some(fmt_builtin_md(&format!("comptime -> {v}"), "Compile-time reflection constant.")),
        ResolvedCall::TaskJoinAll { elem_ty } => {
            let sig = if elem_ty == TypeId::VOID {
                "fn Task.join_all(own tasks: Vec[Task[void]])"
            } else {
                "fn Task.join_all(own tasks: Vec[Task[T]]) -> Vec[T]"
            };
            Some(fmt_builtin_md(sig, "Blocks until every task completes and returns their results in original order."))
        }
        ResolvedCall::TaskIsCancelled => Some(fmt_builtin_md("fn Task.is_cancelled() -> bool", "Returns `true` if the currently executing background `Task` has been cancelled.")),
        ResolvedCall::BuiltinAssert => builtin_hover("assert"),
        ResolvedCall::Noop => builtin_hover("static_assert"),
        ResolvedCall::AsBytes { .. } => builtin_hover("as_bytes"),
        ResolvedCall::Clone { .. } => builtin_hover("clone"),
        ResolvedCall::BuiltinFormat => builtin_hover("format"),
        ResolvedCall::BuiltinFmt => builtin_hover("fmt"),
        ResolvedCall::FmtMod { .. } => Some("*(builtin)* Inline formatting modifier for `fmt` / `print` / `write` (`.f(n)`, `.pad(n)`, `.hex()`, `.HEX()`, `.bin()`, `.dbg()`).".to_string()),
        ResolvedCall::GpuIntrinsic(op) => {
            let (sig, desc) = match op {
                GpuIntrinsicOp::VertexId => ("fn gpu.vertex_id() -> u32", "Current vertex index in a `@gpu(vertex)` shader."),
                GpuIntrinsicOp::InstanceId => ("fn gpu.instance_id() -> u32", "Current instance index in a `@gpu(vertex)` shader."),
                GpuIntrinsicOp::BaseInstance => ("fn gpu.base_instance() -> u32", "Base instance offset of the current draw call."),
                GpuIntrinsicOp::FragCoord => ("fn gpu.frag_coord() -> f32x4", "Window-space fragment coordinates `(x, y, z, 1/w)` in a `@gpu(fragment)` shader."),
                GpuIntrinsicOp::ThreadId => ("fn gpu.thread_id() -> u32x3", "Global compute thread ID `(x, y, z)` across the dispatch grid."),
                GpuIntrinsicOp::GroupId => ("fn gpu.group_id() -> u32x3", "Workgroup ID `(x, y, z)` within the dispatch grid."),
                GpuIntrinsicOp::LocalId => ("fn gpu.local_id() -> u32x3", "Thread ID `(x, y, z)` local to its workgroup."),
                GpuIntrinsicOp::GroupBarrier => ("fn gpu.group_barrier()", "Synchronizes all threads and shared memory accesses within the current workgroup."),
            };
            Some(fmt_builtin_md(sig, desc))
        }
        ResolvedCall::GpuTexMethod { op, .. } => {
            let (sig, desc) = match op {
                GpuTexOp::Sample => ("fn Tex2d.sample(self, sampler: SamplerId, uv: f32x2) -> f32x4", "Samples a 2D texture at normalized UV coordinates using `sampler`."),
                GpuTexOp::Sample3d => ("fn Tex3d.sample(self, sampler: SamplerId, uvw: f32x3) -> f32x4", "Samples a 3D texture at normalized UVW coordinates using `sampler`."),
                GpuTexOp::Sample2dArray => ("fn Tex2dArray.sample(self, sampler: SamplerId, uv: f32x2, layer: u32) -> f32x4", "Samples `layer` of a 2D texture array at normalized UV coordinates using `sampler`."),
                GpuTexOp::SampleCube => ("fn TexCube.sample(self, sampler: SamplerId, dir: f32x3) -> f32x4", "Samples a cube map along direction `dir` using `sampler`."),
                GpuTexOp::Read => ("fn Tex2dRw.read(self, coord: u32x2) -> f32x4", "Reads a texel from a read-write 2D texture at integer pixel coordinates."),
                GpuTexOp::Write => ("fn Tex2dRw.write(self, coord: u32x2, color: f32x4)", "Writes a texel to a read-write 2D texture at integer pixel coordinates."),
            };
            Some(fmt_builtin_md(sig, desc))
        }
        ResolvedCall::GpuShaderCompile { fn_id, .. } => {
            let name = index.interner.resolve(index.fns[fn_id.0 as usize].name);
            Some(fmt_builtin_md(&format!("fn shader(gpu: Gpu, entry: {name}) -> GpuShader"), &format!("Loads the compiler-generated shader for `@gpu` entry point `{name}`.")))
        }
        ResolvedCall::ComptimeStr(idx) => {
            let s = typed.comptime_strs.get(idx as usize).map(String::as_str).unwrap_or("");
            Some(fmt_builtin_md(&format!("\"{s}\": str"), "Compile-time reflection string constant."))
        }
        ResolvedCall::TableColAsSlice { col_ty, .. } => {
            let ct = format_type(index, Some(typed), col_ty);
            Some(fmt_builtin_md(&format!("fn as_mut_slice(col) -> mut [{ct}]"), "Borrows a single `Table`/`view` column as a contiguous mutable slice."))
        }
        ResolvedCall::IndirectFn { fn_ty, .. } => {
            Some(format!("```neolang\n{}\n```\nIndirect function pointer call.", format_type(index, Some(typed), fn_ty)))
        }
        ResolvedCall::ColReduce { col_ty, op, .. } => {
            let ct = if op == ColReduceOp::Count { "u64".to_string() } else { format_type(index, Some(typed), col_ty) };
            let (mname, desc) = match op {
                ColReduceOp::Sum => ("sum", "Computes the deterministic sum of all elements in the column."),
                ColReduceOp::Min => ("min", "Returns the minimum element in the column."),
                ColReduceOp::Max => ("max", "Returns the maximum element in the column."),
                ColReduceOp::Any => ("any", "Returns `true` if any element in the boolean column is true."),
                ColReduceOp::All => ("all", "Returns `true` if every element in the boolean column is true."),
                ColReduceOp::Count => ("count", "Returns the number of `true` elements in the boolean column."),
            };
            Some(fmt_builtin_md(&format!("fn {mname}(col) -> {ct}"), desc))
        }
        ResolvedCall::ColMaskMethod { owner_ty, is_view, op, .. } => {
            let id_s = if !is_view {
                if let TypeKind::Table(tm) = &index.type_meta(owner_ty).kind {
                    format!("RowId[{}]", format_type(index, Some(typed), tm.row_ty))
                } else { "u64".to_string() }
            } else { "u64".to_string() };
            let (sig, desc) = match op {
                ColMaskOp::Count => ("fn ColMask.count(self) -> u64".to_string(), "Counts rows matching the column predicate (SIMD-vectorized)."),
                ColMaskOp::Any => ("fn ColMask.any(self) -> bool".to_string(), "Returns `true` if any row matches the column predicate (short-circuiting SIMD)."),
                ColMaskOp::All => ("fn ColMask.all(self) -> bool".to_string(), "Returns `true` if every row matches the column predicate (short-circuiting SIMD)."),
                ColMaskOp::First => (format!("fn ColMask.first(self) -> Option[{id_s}]"), "Returns the first matching row ID, or `Option.None`."),
                ColMaskOp::CollectIds => (format!("fn ColMask.collect_ids(self) -> Vec[{id_s}]"), "Collects all matching row IDs into a dense `Vec`."),
            };
            Some(fmt_builtin_md(&sig, desc))
        }
        ResolvedCall::SimdStore { ty, .. } => {
            let st = format_type(index, Some(typed), ty);
            Some(fmt_builtin_md(&format!("fn {st}.store(self, dst: mut [Scalar])"), "Stores `@simd` lanes into a mutable slice or array."))
        }
        ResolvedCall::MaskMethod { lanes, op, .. } => {
            let (sig, desc) = match op {
                MaskOp::Bits => (format!("fn Mask[{lanes}].bits(self) -> {}", if lanes > 32 { "u64" } else { "u32" }), "Packs the mask lanes into an integer bitmask (one bit per lane)."),
                MaskOp::Any => (format!("fn Mask[{lanes}].any(self) -> bool"), "Returns `true` if at least one lane in the mask is active."),
                MaskOp::All => (format!("fn Mask[{lanes}].all(self) -> bool"), "Returns `true` if every lane in the mask is active."),
                MaskOp::Count => (format!("fn Mask[{lanes}].count(self) -> u32"), "Returns the number of active lanes in the mask."),
                MaskOp::First => (format!("fn Mask[{lanes}].first(self) -> Option[u32]"), "Returns the index of the first active lane, or `Option.None` if empty."),
                MaskOp::Select => (format!("fn Mask[{lanes}].select(self, a: T, b: T) -> T"), "Selects lane-by-lane from `a` where the mask is true, otherwise from `b`."),
            };
            Some(fmt_builtin_md(&sig, desc))
        }
        ResolvedCall::SimdCompact { ty, lanes, .. } => {
            let st = format_type(index, Some(typed), ty);
            Some(fmt_builtin_md(&format!("fn {st}.compact(self, mask: Mask[{lanes}]) -> ({st}, u32)"), "Packs active lanes selected by `mask` into the front of the result and returns `(compacted, active_count)`."))
        }
        ResolvedCall::SimdMethod { ty, op, .. } => {
            let st = format_type(index, Some(typed), ty);
            let (m, desc) = match op {
                SimdMethodOp::Dot => ("dot(self, other)", "Computes the dot product of two `@simd` vectors."),
                SimdMethodOp::Avg => ("avg(self, other)", "Computes the lane-wise rounding average `(a + b + 1) >> 1` of two integer `@simd` vectors."),
                SimdMethodOp::RcpApprox => ("rcp_approx(self)", "Computes a fast hardware lane-wise reciprocal approximation `1 / x`."),
                SimdMethodOp::RsqrtApprox => ("rsqrt_approx(self)", "Computes a fast hardware lane-wise reciprocal square root approximation `1 / sqrt(x)`."),
                SimdMethodOp::Lookup => ("lookup(self, idx)", "Performs a lane-wise byte table lookup using `idx` as indices into `self`."),
                SimdMethodOp::Slide => ("slide(self, next, k)", "Concatenates `self` and `next` and extracts lanes starting at constant offset `k`."),
                SimdMethodOp::Shuffle => ("shuffle(self, i0, ...)", "Permutes lanes of `self` according to compile-time constant lane indices."),
            };
            Some(fmt_builtin_md(&format!("fn {st}.{m}"), desc))
        }
        ResolvedCall::SoaLoad { elem_ty, len, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(fmt_builtin_md(&format!("fn Soa[{et}, {len}].load(src: [{et}]) -> Soa[{et}, {len}]"), &format!("Loads and deinterleaves `{len}` structs from `src` into a register-resident SoA block.")))
        }
        ResolvedCall::SoaStore { elem_ty, len, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(fmt_builtin_md(&format!("fn Soa[{et}, {len}].store(self, dst: mut [{et}])"), &format!("Interleaves and stores `{len}` structs from the SoA block into `dst`.")))
        }
        ResolvedCall::RowsMut { elem_ty, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(fmt_builtin_md(&format!("fn rows_mut(mut self, width: u64) -> mut [{et}]"), "Yields disjoint mutable row slices of length `width` for 2D `par loop (y, mut row)` iteration."))
        }
        ResolvedCall::CursorInit { elem_ty, is_mut, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            let m = if is_mut { "mut " } else { "" };
            Some(format!("```neolang\nfn [{et}].cursor(self) -> {m}Cursor[{et}]\n```\n*(asm)* Creates a statically verified memory cursor."))
        }
        ResolvedCall::CursorAdvance { elem_ty, .. } => {
            let et = format_type(index, Some(typed), elem_ty);
            Some(format!("```neolang\nfn Cursor[{et}].advance(mut self, n: u64)\n```\n*(asm)* Advances cursor pointer by `n` elements and decrements `.remaining`."))
        }
        ResolvedCall::AsmIntrinsic { op, recv } => Some(op.meta().format_markdown(recv.is_some())),
        ResolvedCall::SharedShare { inner_ty, .. } => {
            let t = index.format_type(Some(typed), inner_ty);
            Some(format!("```neolang\nfn Shared[{t}].share(self) -> Shared[{t}]\n```\nIncrements the atomic reference count and returns a new owned `Shared[{t}]` handle."))
        }
        ResolvedCall::AsPtr { elem_ty, is_mut, .. } => {
            let t = index.format_type(Some(typed), elem_ty);
            let m = if is_mut { "mut " } else { "" };
            Some(format!("```neolang\nunsafe fn {t}.as_{}ptr(self) -> {m}Ptr[{t}]\n```", if is_mut { "mut_" } else { "" }))
        }
        ResolvedCall::ComAsRef { vtable_ty, .. } => {
            let v = index.format_type(Some(typed), vtable_ty);
            Some(format!("```neolang\nfn Com[{v}].as_ref(self) -> ComRef[{v}]\n```"))
        }
        ResolvedCall::ComIntoRaw { vtable_ty, .. } => {
            let v = index.format_type(Some(typed), vtable_ty);
            Some(format!("```neolang\nunsafe fn Com[{v}].into_raw(own self) -> ComRef[{v}]\n```"))
        }
        ResolvedCall::ComFromRaw { vtable_ty, .. } => {
            let v = index.format_type(Some(typed), vtable_ty);
            Some(format!("```neolang\nunsafe fn Com.from_raw(r: ComRef[{v}]) -> Com[{v}]\n```"))
        }
        ResolvedCall::ObjcAsId { cls_ty, .. } => {
            let c = index.format_type(Some(typed), cls_ty);
            Some(format!("```neolang\nfn Objc[{c}].as_id(self) -> Id[{c}]\n```"))
        }
        ResolvedCall::ObjcIntoRaw { cls_ty, .. } => {
            let c = index.format_type(Some(typed), cls_ty);
            Some(format!("```neolang\nunsafe fn Objc[{c}].into_raw(own self) -> Id[{c}]\n```"))
        }
        ResolvedCall::ObjcFromRaw { cls_ty, .. } => {
            let c = index.format_type(Some(typed), cls_ty);
            Some(format!("```neolang\nunsafe fn Objc.from_raw(id: Id[{c}]) -> Objc[{c}]\n```"))
        }
        ResolvedCall::ComQuery { target_vtable, .. } => {
            let v = index.format_type(Some(typed), target_vtable);
            Some(format!("```neolang\nunsafe fn Com.query[{v}](src) -> Result[Com[{v}], i32]\n```"))
        }
        ResolvedCall::ComIid { target_vtable } => {
            let v = index.format_type(Some(typed), target_vtable);
            Some(format!("```neolang\nfn Com.iid[{v}]() -> [u8, 16]\n```\nReturns the platform-ordered 16-byte COM IID for `{v}`."))
        }
        ResolvedCall::ExtQuery { target_vtable, .. } => {
            let v = index.format_type(Some(typed), target_vtable);
            Some(format!("```neolang\nunsafe fn Com.ext_query[{v}](src) -> Option[Ptr[{v}]]\n```"))
        }
        ResolvedCall::ComInit { .. } => Some("```neolang\nfn Com.init(mut s)\n```\nInitializes all `Vtbl[V]` fields on a COM struct.".into()),
        ResolvedCall::ComPtr { vtable_ty, .. } => {
            let v = index.format_type(Some(typed), vtable_ty);
            Some(format!("```neolang\nfn Com.ptr(field) -> ComRef[{v}]\n```"))
        }
        ResolvedCall::VtableCall { fn_id, .. }
        | ResolvedCall::ObjcCall { fn_id, .. }
        | ResolvedCall::ObjcImp { fn_id, .. }
        | ResolvedCall::ObjcSuper { fn_id, .. } => {
            let name = index.interner.resolve(index.fns[fn_id.0 as usize].name);
            Some(format!("```neolang\nfn {name}(...)\n```"))
        }
        ResolvedCall::TrampolineAcquire { .. } => Some("```neolang\nfn Trampoline.acquire(handler_fn, ctx_ptr) -> Option[TrampolineSlot]\n```".into()),
        ResolvedCall::TrampolineFnPtr { .. } => Some("```neolang\nfn TrampolineSlot.fn_ptr(self) -> extern fn(...)\n```".into()),
        ResolvedCall::ObjcIvar { ivar_ty, .. } => {
            let t = index.format_type(Some(typed), ivar_ty);
            Some(format!("```neolang\nwith Class.ivar(obj) as st: {t}\n```"))
        }
        ResolvedCall::VolatileOp { elem_ty, is_store, .. } => {
            let t = index.format_type(Some(typed), elem_ty);
            if is_store {
                Some(format!("```neolang\nfn Volatile[{t}].store(self, val: {t})\n```"))
            } else {
                Some(format!("```neolang\nfn Volatile[{t}].load(self) -> {t}\n```"))
            }
        }
        ResolvedCall::VolatileCopy { .. } => {
            Some("```neolang\nfn volatile_copy(dst, src, count: u64)\n```".into())
        }
        ResolvedCall::PtrChecked { target_ty, .. } => {
            let t = index.format_type(Some(typed), target_ty);
            Some(format!(
                "```neolang\nunsafe fn Ptr.checked[{t}](self, avail_bytes: u64) -> Option[Ptr[{t}]]\n```"
            ))
        }
        ResolvedCall::TryFault { .. } => {
            Some("```neolang\nfn try_fault(f, mut ctx) -> Result[void, ForeignFault]\n```".into())
        }
        ResolvedCall::SharedAsPtr { inner_ty, .. } => {
            let t = index.format_type(Some(typed), inner_ty);
            Some(format!("```neolang\nunsafe fn Shared[{t}].as_ptr(self) -> Ptr[{t}]\n```"))
        }
        ResolvedCall::SharedIntoRaw { inner_ty, .. } => {
            let t = index.format_type(Some(typed), inner_ty);
            Some(format!("```neolang\nunsafe fn Shared[{t}].into_raw(own self) -> Ptr[{t}]\n```"))
        }
        ResolvedCall::SharedFromRaw { inner_ty, .. } => {
            let t = index.format_type(Some(typed), inner_ty);
            Some(format!("```neolang\nunsafe fn Shared.from_raw(p: Ptr[{t}]) -> Shared[{t}]\n```"))
        }
        ResolvedCall::SharedCloneRaw { inner_ty, .. } => {
            let t = index.format_type(Some(typed), inner_ty);
            Some(format!("```neolang\nunsafe fn Shared.clone_raw(p: Ptr[{t}]) -> Shared[{t}]\n```"))
        }
        ResolvedCall::BoxAsPtr { inner_ty, .. } => {
            let t = index.format_type(Some(typed), inner_ty);
            Some(format!("```neolang\nunsafe fn Box[{t}].as_ptr(self) -> Ptr[{t}]\n```"))
        }
        ResolvedCall::BoxAsMutPtr { inner_ty, .. } => {
            let t = index.format_type(Some(typed), inner_ty);
            Some(format!("```neolang\nunsafe fn Box[{t}].as_mut_ptr(mut self) -> mut Ptr[{t}]\n```"))
        }
        ResolvedCall::BoxIntoRaw { inner_ty, .. } => {
            let t = index.format_type(Some(typed), inner_ty);
            Some(format!("```neolang\nunsafe fn Box[{t}].into_raw(own self) -> mut Ptr[{t}]\n```"))
        }
        ResolvedCall::BoxFromRaw { inner_ty, .. } => {
            let t = index.format_type(Some(typed), inner_ty);
            Some(format!("```neolang\nunsafe fn Box.from_raw(p: mut Ptr[{t}]) -> Box[{t}]\n```"))
        }
        ResolvedCall::AtomicFence { .. } => {
            Some("```neolang\nfn Atomic.fence(ord: Ordering)\n```".into())
        }
        ResolvedCall::MemSwap { elem_ty, .. } => {
            let t = index.format_type(Some(typed), elem_ty);
            Some(format!("```neolang\nfn swap(mut a: {t}, mut b: {t})\n```"))
        }
        ResolvedCall::CStrMethod { op, .. } => Some(match op {
            crate::sema::CStrOp::Len => "```neolang\nunsafe fn CStr.len(self) -> u64\n```".into(),
            crate::sema::CStrOp::AsStr => "```neolang\nunsafe fn CStr.as_str(self) -> str\n```".into(),
            crate::sema::CStrOp::AsBytes => "```neolang\nunsafe fn CStr.as_bytes(self) -> [u8]\n```".into(),
        }),
        ResolvedCall::WStrMethod { op, .. } => Some(match op {
            crate::sema::WStrOp::Len => "```neolang\nunsafe fn WStr.len(self) -> u64\n```".into(),
            crate::sema::WStrOp::AsSlice => "```neolang\nunsafe fn WStr.as_slice(self) -> [u16]\n```".into(),
        }),
        ResolvedCall::HeapAlloc { elem_ty, .. } => {
            let t = index.format_type(Some(typed), elem_ty);
            Some(format!("```neolang\nunsafe fn heap_alloc(own val: {t}) -> mut Ptr[{t}]\n```"))
        }
        ResolvedCall::StrFromUtf8 => {
            Some("```neolang\nfn str.from_utf8(bytes: [u8]) -> Result[str, Utf8Error]\n```".into())
        }
        ResolvedCall::CharFromU32 => {
            Some("```neolang\nfn char.from_u32(v: u32) -> Option[char]\n```".into())
        }
        ResolvedCall::CharLenUtf8 { .. } => {
            Some("```neolang\nfn char.len_utf8(self) -> u64\n```".into())
        }
        ResolvedCall::HeapFree { elem_ty, .. } => {
            let t = index.format_type(Some(typed), elem_ty);
            Some(format!("```neolang\nunsafe fn heap_free(p: mut Ptr[{t}])\n```"))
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
        ResolvedField::StrLines(_) | ResolvedField::StrChars(_) => None,
        ResolvedField::None => None,
        ResolvedField::StructField { offset, field_ty, .. }
        | ResolvedField::VtableField { offset, field_ty } => Some(format!(
            "```neolang\n(field) {field_name}: {}\n```\n*Offset: {offset} bytes*",
            format_type(index, Some(typed), field_ty)
        )),
        ResolvedField::FlexSlice { data_offset, elem_ty, is_mut, .. } => Some(format!(
            "```neolang\n(@flex field) {field_name}: {}[{}]\n```\n*Data offset: {data_offset} bytes*",
            if is_mut { "mut " } else { "" },
            format_type(index, Some(typed), elem_ty)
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
        ResolvedField::ExternStatic { id, ty } => {
            let name = index
                .extern_statics
                .get(id as usize)
                .map(|es| index.interner.resolve(es.name))
                .unwrap_or(field_name);
            Some(format!(
                "```neolang\nextern static {name}: {}\n```",
                format_type(index, Some(typed), ty)
            ))
        }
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
            StmtKind::LoopFor(fl_idx) => {
                let fl = ast.for_loops[fl_idx as usize];
                if fl.is_simd {
                    best = Some((st.span, false, fl.is_stream, fl.simd_width, 1));
                }
            }
            StmtKind::ParLoop(pl_idx) => {
                let pl = ast.par_loops[pl_idx as usize];
                if pl.is_simd {
                    best = Some((st.span, true, pl.is_stream, pl.simd_width, 1));
                }
            }
            _ => {}
        }
    }
    best
}

enum CursorTarget<'a> {
    UseImport(&'a str),
    SimdLoopHeader {
        fa_idx: usize,
        loop_span: Span,
        is_par: bool,
        is_stream: bool,
        simd_w: u8,
        simd_u: u8,
    },
    Function {
        fid: FnId,
        call_span: Option<Span>,
        is_header_def: bool,
    },
    HeaderParam {
        fid: FnId,
        param_idx: usize,
        fa_idx: Option<usize>,
    },
    SetField {
        root_fn: FnId,
        field_idx: u16,
        field_name: &'a str,
    },
    SetSpread {
        root_fn: FnId,
        spread_alias: SymId,
        spread_struct: TypeId,
    },
    Local {
        fa_idx: usize,
        lid: LocalId,
        expr_id: Option<ExprId>,
    },
    Type(TypeId),
    StructField {
        struct_tid: TypeId,
        field_name: &'a str,
        resolved: Option<(usize, ResolvedField)>,
    },
    EnumVariant {
        enum_ty: TypeId,
        variant_idx: Option<u32>,
        variant_name: &'a str,
        resolved_field: Option<(usize, ResolvedField)>,
    },
    FlagVariant {
        flag_ty: TypeId,
        variant_name: &'a str,
        resolved_field: Option<(usize, ResolvedField)>,
    },
    ViewCol {
        view_ty: TypeId,
        col_name: &'a str,
        resolved: (usize, ResolvedField),
    },
    Const {
        sym: SymId,
        name: &'a str,
    },
    ResolvedCallExpr {
        fa_idx: usize,
        call: ResolvedCall,
    },
    ResolvedFieldExpr {
        fa_idx: usize,
        field_name: &'a str,
        field: ResolvedField,
    },
    BuiltinWord(&'a str),
    TypedExpr {
        fa_idx: usize,
        expr_id: ExprId,
        is_generic_init: bool,
    },
}

fn resolve_type_ref_cursor<'a>(
    doc: &'a DocAnalysis,
    fa: Option<&'a FnAnalysis>,
    tr: &TypeRef,
    offset: u32,
    word: &'a str,
    word_span: Span,
) -> Option<(CursorTarget<'a>, Span)> {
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
    if tname != word {
        return None;
    }
    if let Some(base_sym) = doc.index.interner.lookup(tname) {
        if let Some(&tid) = doc.index.type_by_name.get(&base_sym) {
            return Some((CursorTarget::Type(tid), word_span));
        }
    }
    if is_builtin_hover_name(tname) {
        return Some((CursorTarget::BuiltinWord(tname), word_span));
    }
    None
}

fn lookup_tid(doc: &DocAnalysis, name: &str) -> Option<TypeId> {
    let sym = doc.index.interner.lookup(name)?;
    doc.index.type_by_name.get(&sym).copied()
}

fn resolve_cursor_target<'a>(
    doc: &'a DocAnalysis,
    offset: u32,
) -> Option<(CursorTarget<'a>, Span)> {
    for (sp, target_uri) in &doc.use_targets {
        if span_contains(*sp, offset) {
            return Some((CursorTarget::UseImport(target_uri.as_str()), *sp));
        }
    }

    let word_opt = word_at_offset(doc.active_src(), offset);
    let src = &doc.combined_src;

    // 1. Top-level declaration headers in `FileId(0)`.
    if let Some((word, ws, we)) = word_opt {
        let wsp = Span::new(FileId(0), ws, we);
        for item in &doc.items {
            match item {
                TopItem::Callable(hdr)
                    if hdr.header_span.file == FileId(0)
                        && span_contains(hdr.header_span, offset) =>
                {
                    let fn_name = doc.index.interner.resolve(hdr.name);
                    let owner_name = hdr.owner_type.map(|o| doc.index.interner.resolve(o));
                    let fid = doc
                        .index
                        .fns
                        .iter()
                        .position(|s| s.header_span == hdr.header_span)
                        .map(|i| FnId(i as u32));
                    let fa_idx =
                        fid.and_then(|f| doc.fn_analyses.iter().position(|fa| fa.fid == f));

                    if let Some(oname) = owner_name
                        && let Some(osp) = fn_header_ident_span(src, hdr.header_span, oname, true, true)
                        && span_contains(osp, offset)
                        && let Some(tid) = lookup_tid(doc, oname)
                    {
                        return Some((CursorTarget::Type(tid), osp));
                    }
                    if let Some(nsp) = fn_header_ident_span(src, hdr.header_span, fn_name, false, owner_name.is_some())
                        && span_contains(nsp, offset)
                        && let Some(fid) = fid
                    {
                        return Some((CursorTarget::Function { fid, call_span: None, is_header_def: true }, nsp));
                    }
                    for (pi, p) in hdr.params.iter().enumerate() {
                        if !span_contains(p.span, offset) {
                            continue;
                        }
                        if let Some(t) = resolve_type_ref_cursor(doc, None, &p.ty, offset, word, wsp) {
                            return Some(t);
                        }
                        if word == doc.index.interner.resolve(p.name)
                            && let Some(fid) = fid
                        {
                            return Some((CursorTarget::HeaderParam { fid, param_idx: pi, fa_idx }, wsp));
                        }
                    }
                    if let Some(rt) = &hdr.ret_ty
                        && let Some(t) = resolve_type_ref_cursor(doc, None, rt, offset, word, wsp)
                    {
                        return Some(t);
                    }
                }
                TopItem::ExternBlock(eb) if eb.span.file == FileId(0) && span_contains(eb.span, offset) => {
                    for ef in &eb.fns {
                        if !span_contains(ef.span, offset) {
                            continue;
                        }
                        let ename = doc.index.interner.resolve(ef.name);
                        if let Some(nsp) = fn_header_ident_span(src, ef.span, ename, false, false)
                            && span_contains(nsp, offset)
                            && let Some(fi) = doc.index.fns.iter().position(|s| s.header_span == ef.span)
                        {
                            return Some((CursorTarget::Function { fid: FnId(fi as u32), call_span: None, is_header_def: false }, nsp));
                        }
                        if let Some(t) = resolve_extern_fn_cursor(doc, ef, offset, word, wsp) {
                            return Some(t);
                        }
                    }
                }
                TopItem::Vtable(vt) if vt.span.file == FileId(0) && span_contains(vt.span, offset) => {
                    for m in &vt.members {
                        match m {
                            crate::ast::VtableMember::Field { ty, span: fsp, .. } if span_contains(*fsp, offset) => {
                                if let Some(t) = resolve_type_ref_cursor(doc, None, ty, offset, word, wsp) {
                                    return Some(t);
                                }
                            }
                            crate::ast::VtableMember::Method(ef) if span_contains(ef.span, offset) => {
                                if let Some(t) = resolve_extern_fn_cursor(doc, ef, offset, word, wsp) {
                                    return Some(t);
                                }
                            }
                            _ => {}
                        }
                    }
                    let vname = doc.index.interner.resolve(vt.name);
                    if let Some(hsp) = decl_header_ident_span(src, vt.span, vname)
                        && span_contains(hsp, offset)
                        && let Some(&tid) = doc.index.type_by_name.get(&vt.name)
                    {
                        return Some((CursorTarget::Type(tid), hsp));
                    }
                }
                TopItem::Objc(ob) if ob.span.file == FileId(0) && span_contains(ob.span, offset) => {
                    for m in &ob.members {
                        match m {
                            crate::ast::ObjcMember::ExternMethod(ef) if span_contains(ef.span, offset) => {
                                if let Some(t) = resolve_extern_fn_cursor(doc, ef, offset, word, wsp) {
                                    return Some(t);
                                }
                            }
                            crate::ast::ObjcMember::Method(fh) if span_contains(fh.header_span, offset) => {
                                for p in &fh.params {
                                    if let Some(t) = resolve_type_ref_cursor(doc, None, &p.ty, offset, word, wsp) {
                                        return Some(t);
                                    }
                                }
                                if let Some(rt) = &fh.ret_ty
                                    && let Some(t) = resolve_type_ref_cursor(doc, None, rt, offset, word, wsp)
                                {
                                    return Some(t);
                                }
                            }
                            _ => {}
                        }
                    }
                    let oname = doc.index.interner.resolve(ob.name);
                    if let Some(hsp) = decl_header_ident_span(src, ob.span, oname)
                        && span_contains(hsp, offset)
                        && let Some(&tid) = doc.index.type_by_name.get(&ob.name)
                    {
                        return Some((CursorTarget::Type(tid), hsp));
                    }
                }
                TopItem::Struct(s) if s.span.file == FileId(0) && span_contains(s.span, offset) => {
                    for attr in &s.attrs {
                        if span_contains(attr.span, offset) {
                            for arg in &attr.args {
                                if let AttrArg::Ident(arg_sym) = *arg
                                    && word == doc.index.interner.resolve(arg_sym)
                                    && let Some(&fid) = doc.index.fn_by_name.get(&arg_sym)
                                {
                                    return Some((CursorTarget::Function { fid, call_span: None, is_header_def: false }, wsp));
                                }
                            }
                        }
                    }
                    for f in &s.fields {
                        if !span_contains(f.span, offset) {
                            continue;
                        }
                        if let Some(t) = resolve_type_ref_cursor(doc, None, &f.ty, offset, word, wsp) {
                            return Some(t);
                        }
                        let fname = doc.index.interner.resolve(f.name);
                        if let Some(fsp) = decl_header_ident_span(src, f.span, fname)
                            && span_contains(fsp, offset)
                            && let Some(&tid) = doc.index.type_by_name.get(&s.name)
                        {
                            return Some((CursorTarget::StructField { struct_tid: tid, field_name: fname, resolved: None }, fsp));
                        }
                    }
                    let sname = doc.index.interner.resolve(s.name);
                    if let Some(hsp) = decl_header_ident_span(src, s.span, sname)
                        && span_contains(hsp, offset)
                        && let Some(&tid) = doc.index.type_by_name.get(&s.name)
                    {
                        return Some((CursorTarget::Type(tid), hsp));
                    }
                }
                TopItem::Enum(e) if e.span.file == FileId(0) && span_contains(e.span, offset) => {
                    for (vi, v) in e.variants.iter().enumerate() {
                        if !span_contains(v.span, offset) {
                            continue;
                        }
                        for pt in &v.payload {
                            if let Some(t) = resolve_type_ref_cursor(doc, None, pt, offset, word, wsp) {
                                return Some(t);
                            }
                        }
                        let vname = doc.index.interner.resolve(v.name);
                        if let Some(vsp) = decl_header_ident_span(src, v.span, vname)
                            && span_contains(vsp, offset)
                            && let Some(&tid) = doc.index.type_by_name.get(&e.name)
                        {
                            return Some((CursorTarget::EnumVariant { enum_ty: tid, variant_idx: Some(vi as u32), variant_name: vname, resolved_field: None }, vsp));
                        }
                    }
                    let ename = doc.index.interner.resolve(e.name);
                    if let Some(hsp) = decl_header_ident_span(src, e.span, ename)
                        && span_contains(hsp, offset)
                        && let Some(&tid) = doc.index.type_by_name.get(&e.name)
                    {
                        return Some((CursorTarget::Type(tid), hsp));
                    }
                }
                TopItem::Flags(f) if f.span.file == FileId(0) && span_contains(f.span, offset) => {
                    for v in &f.variants {
                        if !span_contains(v.span, offset) {
                            continue;
                        }
                        let vname = doc.index.interner.resolve(v.name);
                        if let Some(vsp) = decl_header_ident_span(src, v.span, vname)
                            && span_contains(vsp, offset)
                            && let Some(&tid) = doc.index.type_by_name.get(&f.name)
                        {
                            return Some((CursorTarget::FlagVariant { flag_ty: tid, variant_name: vname, resolved_field: None }, vsp));
                        }
                    }
                    let fname = doc.index.interner.resolve(f.name);
                    if let Some(hsp) = decl_header_ident_span(src, f.span, fname)
                        && span_contains(hsp, offset)
                        && let Some(&tid) = doc.index.type_by_name.get(&f.name)
                    {
                        return Some((CursorTarget::Type(tid), hsp));
                    }
                }
                TopItem::View(v) if v.span.file == FileId(0) && span_contains(v.span, offset) => {
                    let vname = doc.index.interner.resolve(v.name);
                    if let Some(hsp) = decl_header_ident_span(src, v.span, vname)
                        && span_contains(hsp, offset)
                        && let Some(&tid) = doc.index.type_by_name.get(&v.name)
                    {
                        return Some((CursorTarget::Type(tid), hsp));
                    }
                }
                TopItem::DistinctType(d) if d.span.file == FileId(0) && span_contains(d.span, offset) => {
                    if let Some(t) = resolve_type_ref_cursor(doc, None, &d.underlying, offset, word, wsp) {
                        return Some(t);
                    }
                    let dname = doc.index.interner.resolve(d.name);
                    if let Some(hsp) = decl_header_ident_span(src, d.span, dname)
                        && span_contains(hsp, offset)
                        && let Some(&tid) = doc.index.type_by_name.get(&d.name)
                    {
                        return Some((CursorTarget::Type(tid), hsp));
                    }
                }
                TopItem::Const(c) if c.span.file == FileId(0) && span_contains(c.span, offset) => {
                    if let Some(ty) = &c.ty
                        && let Some(t) = resolve_type_ref_cursor(doc, None, ty, offset, word, wsp)
                    {
                        return Some(t);
                    }
                    let cname = doc.index.interner.resolve(c.name);
                    if let Some(hsp) = decl_header_ident_span(src, c.span, cname)
                        && span_contains(hsp, offset)
                    {
                        return Some((CursorTarget::Const { sym: c.name, name: cname }, hsp));
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Inside a function body.
    let fa_idx = doc.enclosing_fn_idx(offset)?;
    let fa = &doc.fn_analyses[fa_idx];

    if let Some((word, ws, we)) = word_opt {
        let wsp = Span::new(FileId(0), ws, we);

        // 2a. SIMD loop header keyword (`simd` / `loop` / `par`).
        if matches!(word, "simd" | "loop" | "par")
            && let Some((loop_span, is_par, is_stream, simd_w, simd_u)) =
                find_simd_loop_at_header(doc.active_src(), &fa.ast, offset)
        {
            return Some((CursorTarget::SimdLoopHeader { fa_idx, loop_span, is_par, is_stream, simd_w, simd_u }, wsp));
        }

        // 2b. Type annotations inside the body.
        for tr in &fa.ast.type_refs {
            if let Some(t) = resolve_type_ref_cursor(doc, Some(fa), tr, offset, word, wsp) {
                return Some(t);
            }
        }

        // 2c. Match patterns (`Enum.Variant(binding)` / `binding`).
        for pat in &fa.ast.pats {
            if !span_contains(pat.span, offset) {
                continue;
            }
            match &pat.kind {
                PatKind::Qualified(ty_sym, var_sym) => {
                    let tname = fa.resolve_sym(&doc.index, *ty_sym);
                    let vname = fa.resolve_sym(&doc.index, *var_sym);
                    if word == tname && let Some(tid) = lookup_tid(doc, tname) {
                        return Some((CursorTarget::Type(tid), wsp));
                    } else if word == vname && let Some(tid) = lookup_tid(doc, tname) {
                        return Some((CursorTarget::EnumVariant { enum_ty: tid, variant_idx: None, variant_name: vname, resolved_field: None }, wsp));
                    }
                }
                PatKind::Call(cidx) => {
                    let (ty_sym, var_opt, _) = fa.ast.pat_calls[*cidx as usize];
                    if let Some(var_sym) = var_opt {
                        let tname = fa.resolve_sym(&doc.index, ty_sym);
                        let vname = fa.resolve_sym(&doc.index, var_sym);
                        if word == tname && let Some(tid) = lookup_tid(doc, tname) {
                            return Some((CursorTarget::Type(tid), wsp));
                        } else if word == vname && let Some(tid) = lookup_tid(doc, tname) {
                            return Some((CursorTarget::EnumVariant { enum_ty: tid, variant_idx: None, variant_name: vname, resolved_field: None }, wsp));
                        }
                    }
                }
                PatKind::Ident(sym) => {
                    let bname = fa.resolve_sym(&doc.index, *sym);
                    if word == bname {
                        for (li, l) in fa.typed.locals.iter().enumerate() {
                            if fa.resolve_sym(&doc.index, l.name) == bname
                                && span_contains(pat.span, l.span.start)
                            {
                                return Some((CursorTarget::Local { fa_idx, lid: LocalId(li as u32), expr_id: None }, wsp));
                            }
                        }
                    }
                }
                _ => {}
            }
        }

        // 2d. Named `StructInit` arguments (`MyStruct(field: val)`).
        let mut best_init: Option<(ExprId, u32)> = None;
        for (ei, expr) in fa.ast.exprs.iter().enumerate() {
            if matches!(expr.kind, ExprKind::Call { .. })
                && span_contains(expr.span, offset)
                && matches!(fa.typed.call_targets.get(ei), Some(ResolvedCall::StructInit(_)))
            {
                let len = expr.span.end.saturating_sub(expr.span.start);
                if best_init.is_none_or(|(_, blen)| len < blen) {
                    best_init = Some((ExprId(ei as u32), len));
                }
            }
        }
        if let Some((call_eid, _)) = best_init
            && let (ExprKind::Call { args, .. }, Some(&ResolvedCall::StructInit(tid))) = (
                &fa.ast.exprs[call_eid.0 as usize].kind,
                fa.typed.call_targets.get(call_eid.0 as usize),
            )
        {
            for arg in &fa.ast.call_args[args.as_usize()] {
                if let Some(nsym) = arg.name {
                    let aname = fa.resolve_sym(&doc.index, nsym);
                    if span_contains(arg.span, offset)
                        && offset < fa.ast.exprs[arg.expr.0 as usize].span.start
                        && word == aname
                    {
                        return Some((CursorTarget::StructField { struct_tid: tid, field_name: aname, resolved: None }, wsp));
                    }
                }
            }
        }
    }

    // 2e. Enclosing call callee.
    if let Some(call_eid) = find_enclosing_call(&fa.ast, offset)
        && let Some(&rc) = fa.typed.call_targets.get(call_eid.0 as usize)
        && let ExprKind::Call { callee, .. } = &fa.ast.exprs[call_eid.0 as usize].kind
    {
        let call_expr = &fa.ast.exprs[call_eid.0 as usize];
        let callee_expr = &fa.ast.exprs[callee.0 as usize];
        let on_callee = match &callee_expr.kind {
            ExprKind::Field(recv, _) => offset >= fa.ast.exprs[recv.0 as usize].span.end,
            _ => true,
        };
        let span = word_opt.map(|(_, ws, we)| Span::new(FileId(0), ws, we)).unwrap_or(callee_expr.span);
        if on_callee {
            match rc {
                ResolvedCall::None => {}
                ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. } => {
                    return Some((CursorTarget::Function { fid, call_span: Some(call_expr.span), is_header_def: false }, span));
                }
                ResolvedCall::SetOverride { root_fn, field_idx, .. } => {
                    if let Some(sf) = doc.index.fns[root_fn.0 as usize].set_fields.get(field_idx as usize) {
                        return Some((CursorTarget::SetField { root_fn, field_idx, field_name: doc.index.interner.resolve(sf.name) }, span));
                    }
                }
                ResolvedCall::SetSpreadOverride { root_fn, spread_alias, spread_struct, .. } => {
                    return Some((CursorTarget::SetSpread { root_fn, spread_alias, spread_struct }, span));
                }
                ResolvedCall::StructInit(tid) | ResolvedCall::DistinctInit(tid) | ResolvedCall::SimdSplat(tid) => {
                    return Some((CursorTarget::Type(tid), span));
                }
                ResolvedCall::EnumInit { enum_ty, variant_idx } => {
                    if let TypeKind::Enum(em) = &doc.index.type_meta(enum_ty).kind
                        && let Some(v) = em.variants.get(variant_idx as usize)
                    {
                        return Some((CursorTarget::EnumVariant { enum_ty, variant_idx: Some(variant_idx), variant_name: doc.index.interner.resolve(v.name), resolved_field: None }, span));
                    }
                }
                other => return Some((CursorTarget::ResolvedCallExpr { fa_idx, call: other }, callee_expr.span)),
            }
        } else if let ExprKind::Field(recv, _) = &callee_expr.kind
            && let (ExprKind::Ident(sym), Some((word, ws, we))) = (&fa.ast.exprs[recv.0 as usize].kind, word_opt)
            && fa.typed.expr_locals.get(recv.0 as usize).copied().flatten().is_none()
        {
            let rname = fa.resolve_sym(&doc.index, *sym);
            if word == rname {
                if let Some(tid) = lookup_tid(doc, rname) {
                    return Some((CursorTarget::Type(tid), Span::new(FileId(0), ws, we)));
                }
                if is_builtin_hover_name(rname) {
                    return Some((CursorTarget::BuiltinWord(rname), Span::new(FileId(0), ws, we)));
                }
            }
        }
    }

    // 2f. Innermost expression (specific symbol/field/call expressions first).
    let innermost_expr = find_innermost_expr(&fa.ast, offset);
    if let Some(eid) = innermost_expr {
        let expr = &fa.ast.exprs[eid.0 as usize];
        let span = word_opt.map(|(_, ws, we)| Span::new(FileId(0), ws, we)).unwrap_or(expr.span);
        match &expr.kind {
            ExprKind::Field(recv, field_sym) if offset >= fa.ast.exprs[recv.0 as usize].span.end => {
                let fname = fa.resolve_sym(&doc.index, *field_sym);
                if let Some(&rf) = fa.typed.field_targets.get(eid.0 as usize) {
                    match rf {
                        ResolvedField::None => {
                            if let ExprKind::Ident(rsym) = &fa.ast.exprs[recv.0 as usize].kind
                                && fa.typed.expr_locals.get(recv.0 as usize).copied().flatten().is_none()
                            {
                                let rname = fa.resolve_sym(&doc.index, *rsym);
                                if let Some(op) = AsmIntrinsic::from_ns_name(rname, fname) {
                                    return Some((
                                        CursorTarget::ResolvedCallExpr {
                                            fa_idx,
                                            call: ResolvedCall::AsmIntrinsic { op, recv: None },
                                        },
                                        expr.span,
                                    ));
                                }
                            }
                        }
                        ResolvedField::StructField { .. } => {
                            if let Some(&recv_ty) = fa.typed.expr_types.get(recv.0 as usize) {
                                return Some((CursorTarget::StructField { struct_tid: recv_ty, field_name: fname, resolved: Some((fa_idx, rf)) }, span));
                            }
                        }
                        ResolvedField::TableCol { tbl_ty, .. } => {
                            if let TypeKind::Table(tm) = &fa.typed.type_meta(&doc.index, tbl_ty).kind {
                                return Some((CursorTarget::StructField { struct_tid: tm.row_ty, field_name: fname, resolved: Some((fa_idx, rf)) }, span));
                            }
                        }
                        ResolvedField::EnumUnitVariant { enum_ty, .. } => {
                            return Some((CursorTarget::EnumVariant { enum_ty, variant_idx: None, variant_name: fname, resolved_field: Some((fa_idx, rf)) }, span));
                        }
                        ResolvedField::FlagVariant { flag_ty, .. } => {
                            return Some((CursorTarget::FlagVariant { flag_ty, variant_name: fname, resolved_field: Some((fa_idx, rf)) }, span));
                        }
                        ResolvedField::ViewCol { view_ty, .. } => {
                            return Some((CursorTarget::ViewCol { view_ty, col_name: fname, resolved: (fa_idx, rf) }, span));
                        }
                        other => return Some((CursorTarget::ResolvedFieldExpr { fa_idx, field_name: fname, field: other }, expr.span)),
                    }
                }
            }
            ExprKind::Ident(sym) => {
                if let Some(Some(lid)) = fa.typed.expr_locals.get(eid.0 as usize)
                    && (lid.0 as usize) < fa.typed.locals.len()
                {
                    return Some((CursorTarget::Local { fa_idx, lid: *lid, expr_id: Some(eid) }, span));
                }
                let name = fa.resolve_sym(&doc.index, *sym);
                if let Some(csym) = doc.index.interner.lookup(name) {
                    if doc.index.consts.contains_key(&csym) {
                        return Some((CursorTarget::Const { sym: csym, name }, span));
                    }
                    if let Some(&fid) = doc.index.fn_by_name.get(&csym) {
                        return Some((CursorTarget::Function { fid, call_span: None, is_header_def: false }, span));
                    }
                    if let Some(&tid) = doc.index.type_by_name.get(&csym) {
                        return Some((CursorTarget::Type(tid), span));
                    }
                }
                if is_builtin_hover_name(name) {
                    return Some((CursorTarget::BuiltinWord(name), span));
                }
            }
            ExprKind::Call { .. } => {
                if let Some(&rc) = fa.typed.call_targets.get(eid.0 as usize) {
                    match rc {
                        ResolvedCall::None => {}
                        ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. } => {
                            return Some((CursorTarget::Function { fid, call_span: Some(expr.span), is_header_def: false }, expr.span));
                        }
                        other => return Some((CursorTarget::ResolvedCallExpr { fa_idx, call: other }, expr.span)),
                    }
                }
            }
            ExprKind::GenericInit { .. } => {
                return Some((CursorTarget::TypedExpr { fa_idx, expr_id: eid, is_generic_init: true }, expr.span));
            }
            _ => {}
        }
    }

    // 2g. Local declaration site (`x = ...`, `loop i in ...`, `with ... as a:`, `set x: T = ...`).
    if let Some((word, ws, we)) = word_opt {
        let wsp = Span::new(FileId(0), ws, we);
        for (li, local) in fa.typed.locals.iter().enumerate() {
            if span_contains(local.span, offset) && fa.resolve_sym(&doc.index, local.name) == word {
                return Some((CursorTarget::Local { fa_idx, lid: LocalId(li as u32), expr_id: None }, wsp));
            }
        }
    }

    // 2h. General typed non-block expression (literals, binary/unary ops, indexing, etc.).
    if let Some(eid) = innermost_expr {
        let expr = &fa.ast.exprs[eid.0 as usize];
        let is_block_expr = matches!(
            expr.kind,
            ExprKind::If { .. }
                | ExprKind::Match { .. }
                | ExprKind::With { .. }
                | ExprKind::Unsafe { .. }
                | ExprKind::CoalesceBlock(_, _)
                | ExprKind::Ident(_)
                | ExprKind::Field(_, _)
                | ExprKind::Call { .. }
                | ExprKind::GenericInit { .. }
        );
        let on_ws = doc.active_src().as_bytes().get(offset as usize).is_some_and(|b| b.is_ascii_whitespace());
        if !is_block_expr && !on_ws
            && let Some(&ty) = fa.typed.expr_types.get(eid.0 as usize)
            && ty != TypeId::ERROR && ty != TypeId::VOID
        {
            return Some((CursorTarget::TypedExpr { fa_idx, expr_id: eid, is_generic_init: false }, expr.span));
        }
    }

    None
}

fn hover_target_needs_report(doc: &DocAnalysis, offset: u32) -> Option<FnId> {
    let (target, _) = resolve_cursor_target(doc, offset)?;
    match target {
        CursorTarget::Function {
            fid,
            is_header_def: true,
            ..
        } => Some(fid),
        CursorTarget::Function {
            call_span: Some(_), ..
        } => doc.enclosing_fn(offset).map(|fa| fa.fid),
        CursorTarget::SimdLoopHeader { fa_idx, .. }
        | CursorTarget::Local { fa_idx, .. }
        | CursorTarget::TypedExpr {
            fa_idx,
            is_generic_init: false,
            ..
        } => Some(doc.fn_analyses[fa_idx].fid),
        CursorTarget::HeaderParam {
            fa_idx: Some(fa_idx),
            ..
        } => Some(doc.fn_analyses[fa_idx].fid),
        _ => None,
    }
}

fn get_hover(
    doc: &DocAnalysis,
    report: Option<&FnLoweringReport>,
    opts: CompileOptions,
    line: u32,
    character: u32,
) -> JsonValue {
    let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, character);

    if let Some(attr_hover) = hover_attr_at_offset(doc, offset) {
        return attr_hover;
    }

    if let Some((target, span)) = resolve_cursor_target(doc, offset) {
        let md: Option<String> = match target {
            CursorTarget::UseImport(_) => None,
            CursorTarget::SimdLoopHeader {
                loop_span,
                is_par,
                is_stream,
                simd_w,
                simd_u,
                ..
            } => report.map(|r| {
                format_hover_simd_loop(r, loop_span, is_par, is_stream, simd_w, simd_u, opts)
            }),
            CursorTarget::Function {
                fid,
                call_span,
                is_header_def,
            } => {
                let sig = &doc.index.fns[fid.0 as usize];
                let mut s = format_fn_hover(&doc.index, sig);
                if let Some(r) = report {
                    if is_header_def {
                        s.push_str(&format_hover_fn_budget(r, opts));
                    } else if let Some(cs) = call_span {
                        if let Some(extra) = format_hover_call_site(r, cs, sig) {
                            s.push_str(&extra);
                        }
                    }
                }
                Some(s)
            }
            CursorTarget::HeaderParam { fid, param_idx, .. } => {
                doc.index.fns[fid.0 as usize].params.get(param_idx).map(|p| {
                    let pname = doc.index.interner.resolve(p.name);
                    let mut s = format!(
                        "```neolang\n(parameter) {}{pname}: {}\n```",
                        format_param_mode(p.mode),
                        format_type(&doc.index, None, p.ty)
                    );
                    if let Some(r) = report {
                        if let Some(sp) = format_hover_local_reg(r, pname) {
                            s.push_str(&sp);
                        }
                    }
                    s
                })
            }
            CursorTarget::SetField {
                root_fn, field_idx, ..
            } => {
                let sig = &doc.index.fns[root_fn.0 as usize];
                sig.set_fields.get(field_idx as usize).map(|sf| {
                    format!(
                        "```neolang\n(set param) {}: {} = {}\n```\nBuilder parameter on `{}`",
                        doc.index.interner.resolve(sf.name),
                        format_type(&doc.index, None, sf.ty),
                        format_const_val(sf.default_val),
                        doc.index.interner.resolve(sig.name)
                    )
                })
            }
            CursorTarget::SetSpread {
                root_fn,
                spread_alias,
                spread_struct,
            } => {
                let sig = &doc.index.fns[root_fn.0 as usize];
                Some(format!(
                    "```neolang\n(set spread) {}: {}\n```\nSpread builder parameter on `{}`",
                    doc.index.interner.resolve(spread_alias),
                    format_type(&doc.index, None, spread_struct),
                    doc.index.interner.resolve(sig.name)
                ))
            }
            CursorTarget::Local {
                fa_idx,
                lid,
                expr_id,
            } => {
                let fa = &doc.fn_analyses[fa_idx];
                fa.typed.locals.get(lid.0 as usize).map(|local| {
                    let mut s = format_local_hover(doc, fa, local);
                    if let Some(eid) = expr_id {
                        if let Some(cv) = fa.typed.expr_consts.get(&eid.0) {
                            s.push_str(&format!("\n*Const value: `{}`*", format_const_val(*cv)));
                        }
                    }
                    if let Some(r) = report {
                        let lname = fa.resolve_sym(&doc.index, local.name);
                        if let Some(sp) = format_hover_local_reg(r, lname) {
                            s.push_str(&sp);
                        }
                    }
                    s
                })
            }
            CursorTarget::Type(tid) => Some(format_type_hover(&doc.index, tid)),
            CursorTarget::StructField {
                struct_tid,
                field_name,
                resolved,
            } => {
                if let Some((fa_idx, rf)) = resolved {
                    hover_from_resolved_field(doc, &doc.fn_analyses[fa_idx], field_name, rf)
                } else if let TypeKind::Struct(sm) = &doc.index.type_meta(struct_tid).kind {
                    sm.fields
                        .iter()
                        .find(|f| doc.index.interner.resolve(f.name) == field_name)
                        .map(|f| {
                            format!(
                                "```neolang\n(field) {field_name}: {}\n```\n*Offset: {} bytes*",
                                format_type(&doc.index, None, f.ty),
                                f.offset
                            )
                        })
                } else {
                    None
                }
            }
            CursorTarget::EnumVariant {
                enum_ty,
                variant_idx,
                variant_name,
                resolved_field,
            } => {
                if let Some((fa_idx, rf)) = resolved_field {
                    hover_from_resolved_field(doc, &doc.fn_analyses[fa_idx], variant_name, rf)
                } else if let TypeKind::Enum(em) = &doc.index.type_meta(enum_ty).kind {
                    let v = match variant_idx {
                        Some(vi) => em.variants.get(vi as usize),
                        None => em
                            .variants
                            .iter()
                            .find(|v| doc.index.interner.resolve(v.name) == variant_name),
                    };
                    v.map(|v| {
                        let ename = doc.index.interner.resolve(doc.index.type_meta(enum_ty).name);
                        if v.payload.is_empty() {
                            format!("```neolang\n{ename}.{variant_name} = {}\n```", v.tag)
                        } else {
                            let ps: Vec<String> = v
                                .payload
                                .iter()
                                .map(|&t| format_type(&doc.index, None, t))
                                .collect();
                            format!(
                                "```neolang\n{ename}.{variant_name}({})\n```\nEnum variant (tag = {})",
                                ps.join(", "),
                                v.tag
                            )
                        }
                    })
                } else {
                    None
                }
            }
            CursorTarget::FlagVariant {
                flag_ty,
                variant_name,
                resolved_field,
            } => {
                if let Some((fa_idx, rf)) = resolved_field {
                    hover_from_resolved_field(doc, &doc.fn_analyses[fa_idx], variant_name, rf)
                } else if let TypeKind::Flags(fm) = &doc.index.type_meta(flag_ty).kind {
                    fm.variants
                        .iter()
                        .find(|(vn, _)| doc.index.interner.resolve(*vn) == variant_name)
                        .map(|(_, val)| {
                            format!(
                                "```neolang\n{}.{variant_name} = 0x{val:X}\n```",
                                format_type(&doc.index, None, flag_ty)
                            )
                        })
                } else {
                    None
                }
            }
            CursorTarget::ViewCol {
                col_name,
                resolved: (fa_idx, rf),
                ..
            } => hover_from_resolved_field(doc, &doc.fn_analyses[fa_idx], col_name, rf),
            CursorTarget::Const { sym, name } => doc.index.consts.get(&sym).map(|&(ty, val)| {
                format!(
                    "```neolang\nconst {name}: {} = {}\n```",
                    format_type(&doc.index, None, ty),
                    format_const_val(val)
                )
            }),
            CursorTarget::ResolvedCallExpr { fa_idx, call } => {
                hover_from_resolved_call(doc, &doc.fn_analyses[fa_idx], call)
            }
            CursorTarget::ResolvedFieldExpr {
                fa_idx,
                field_name,
                field,
            } => hover_from_resolved_field(doc, &doc.fn_analyses[fa_idx], field_name, field),
            CursorTarget::BuiltinWord(word) => builtin_hover(word),
            CursorTarget::TypedExpr {
                fa_idx,
                expr_id,
                is_generic_init,
            } => {
                let fa = &doc.fn_analyses[fa_idx];
                let expr = &fa.ast.exprs[expr_id.0 as usize];
                fa.typed.expr_types.get(expr_id.0 as usize).and_then(|&ty| {
                    if ty == TypeId::ERROR || (!is_generic_init && ty == TypeId::VOID) {
                        return None;
                    }
                    let mut s = format!(
                        "```neolang\n{}\n```",
                        format_type(&doc.index, Some(&fa.typed), ty)
                    );
                    if !is_generic_init {
                        if let Some(r) = report {
                            if let Some(asm_md) = format_hover_expr_insns(r, expr.span) {
                                s.push_str(&asm_md);
                            }
                        }
                        if crate::inspect::is_rowid_table_index(&doc.index, &fa.typed, expr) {
                            s.push_str("\n\n*Bounds check elided* (`RowId[T]` proof)");
                        } else if let ExprKind::Binary(BinOp::Div | BinOp::Rem, _, rhs) = expr.kind
                            && fa.typed.is_expr_nonzero(rhs)
                        {
                            s.push_str("\n\n*Div-by-zero check elided* (`NonZero` narrowing)");
                        }
                    }
                    Some(s)
                })
            }
        };
        if let Some(md) = md {
            return make_hover_json(doc, md, Some(span));
        }
    }

    // Fallback identifier lookup for incomplete/broken lines.
    if let Some((word, ws, we)) = word_at_offset(doc.active_src(), offset) {
        let span = Some(Span::new(FileId(0), ws, we));
        if let Some(fa) = doc.enclosing_fn(offset) {
            for local in fa.typed.locals.iter().rev() {
                if fa.resolve_sym(&doc.index, local.name) == word {
                    return make_hover_json(doc, format_local_hover(doc, fa, local), span);
                }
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
    builtin_hover(name)
}

// ---------------------------------------------------------------------------
// Go-to-Definition (Single-File & Cross-File)
// ---------------------------------------------------------------------------

fn get_definition(doc: &DocAnalysis, line: u32, character: u32) -> JsonValue {
    let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, character);

    if let Some((target, _)) = resolve_cursor_target(doc, offset) {
        let loc: Option<JsonValue> = match target {
            CursorTarget::UseImport(target_uri) => Some(object! {
                uri: target_uri,
                range: {
                    start: { line: 0, character: 0 },
                    end: { line: 0, character: 0 },
                },
            }),
            CursorTarget::Function { fid, .. }
            | CursorTarget::SetField { root_fn: fid, .. }
            | CursorTarget::SetSpread { root_fn: fid, .. } => {
                doc.span_to_location(doc.index.fns[fid.0 as usize].header_span)
            }
            CursorTarget::HeaderParam { fid, param_idx, .. } => doc.index.fns[fid.0 as usize]
                .params
                .get(param_idx)
                .and_then(|p| doc.span_to_location(p.span)),
            CursorTarget::Local { fa_idx, lid, .. } => doc.fn_analyses[fa_idx]
                .typed
                .locals
                .get(lid.0 as usize)
                .and_then(|l| doc.span_to_location(l.span)),
            CursorTarget::Type(tid) => doc
                .type_spans
                .get(&tid)
                .and_then(|&sp| doc.span_to_location(sp)),
            CursorTarget::StructField {
                struct_tid,
                field_name,
                ..
            } => doc
                .index
                .interner
                .lookup(field_name)
                .and_then(|fsym| doc.struct_field_spans.get(&(struct_tid, fsym)))
                .and_then(|&sp| doc.span_to_location(sp)),
            CursorTarget::EnumVariant {
                enum_ty,
                variant_name,
                ..
            } => doc
                .index
                .interner
                .lookup(variant_name)
                .and_then(|vsym| doc.enum_variant_spans.get(&(enum_ty, vsym)))
                .and_then(|&sp| doc.span_to_location(sp)),
            CursorTarget::FlagVariant {
                flag_ty,
                variant_name,
                ..
            } => doc
                .index
                .interner
                .lookup(variant_name)
                .and_then(|vsym| doc.flag_variant_spans.get(&(flag_ty, vsym)))
                .and_then(|&sp| doc.span_to_location(sp)),
            CursorTarget::ViewCol {
                view_ty, col_name, ..
            } => doc
                .index
                .interner
                .lookup(col_name)
                .and_then(|csym| doc.view_col_spans.get(&(view_ty, csym)))
                .and_then(|&sp| doc.span_to_location(sp)),
            CursorTarget::Const { sym, .. } => doc
                .const_spans
                .get(&sym)
                .and_then(|&sp| doc.span_to_location(sp)),
            _ => None,
        };
        if let Some(loc) = loc {
            return loc;
        }
    }

    // Fallback word lookup (handles incomplete/broken lines).
    if let Some((word, _, _)) = word_at_offset(doc.active_src(), offset) {
        if let Some(fa) = doc.enclosing_fn(offset) {
            for local in fa.typed.locals.iter().rev() {
                if fa.resolve_sym(&doc.index, local.name) == word {
                    if let Some(loc) = doc.span_to_location(local.span) {
                        return loc;
                    }
                }
            }
        }
        if let Some(loc) = def_for_top_level_name(doc, word) {
            return loc;
        }
    }

    JsonValue::Null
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
        self.push_inner(label.into(), kind, detail.into(), None);
    }

    fn push_doc(
        &mut self,
        label: impl Into<String>,
        kind: u32,
        detail: impl Into<String>,
        doc: impl Into<String>,
    ) {
        self.push_inner(label.into(), kind, detail.into(), Some(doc.into()));
    }

    fn push_inner(&mut self, label: String, kind: u32, detail: String, doc: Option<String>) {
        if !self.prefix.is_empty() && !label.to_ascii_lowercase().starts_with(&self.prefix) {
            return;
        }
        if !self.seen.insert(label.clone()) {
            return;
        }
        let mut obj = object! {
            label: label,
            kind: kind,
            detail: detail,
        };
        if let Some(md) = doc {
            obj["documentation"] = object! {
                kind: "markdown",
                value: md,
            };
        }
        let _ = self.items.push(obj);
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
                        DotReceiver::StaticBuiltin(ns) => {
                            if let Some(op) = AsmIntrinsic::from_ns_name(ns, fn_name) {
                                let ret = op.meta().ret;
                                let rty = ret.to_type_id();
                                if rty != TypeId::VOID && rty != TypeId::ERROR {
                                    return Some(DotReceiver::ValueType(rty));
                                }
                            }
                            if let Some(target) = AsmTarget::from_str(ns)
                                && let Some(sym) = doc.index.interner.lookup(fn_name)
                                && let Some(&afid) = doc.index.asm_by_target_name.get(&(target, sym))
                            {
                                let asig = &doc.index.fns[afid.0 as usize];
                                if asig.ret_ty != TypeId::VOID && asig.ret_ty != TypeId::ERROR {
                                    return Some(DotReceiver::ValueType(asig.ret_ty));
                                }
                            }
                            None
                        }
                    };
                    if let Some(recv_ty) = recv_ty {
                        // UFCS AsmVec chaining: `acc.xor_u32(v).lane_u32(0)`
                        if let Some(f) = fa
                            && let FnKind::Asm(target) = doc.index.fns[f.fid.0 as usize].kind
                            && let TypeKind::AsmVec(ir_ty) = f.typed.type_meta(&doc.index, recv_ty).kind
                            && let Some(asm_ty) = AsmTy::from_ir_vec(ir_ty)
                            && let Some(op) = AsmIntrinsic::find_ufcs_for_vec(target, asm_ty, fn_name)
                        {
                            let rty = op.meta().ret.to_type_id();
                            if rty != TypeId::VOID && rty != TypeId::ERROR {
                                return Some(DotReceiver::ValueType(rty));
                            }
                        }
                        if let Some(sym) = doc.index.interner.lookup(fn_name)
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

    // Single segment could be a static type name (`Option`, `Result`, `String`, `Ordering`, `Task`, `MyEnum`, `MyFlags`, `MyStruct`).
    if !chain.contains('.') {
        let is_local = fa.is_some_and(|f| {
            f.typed
                .locals
                .iter()
                .any(|l| f.resolve_sym(&doc.index, l.name) == chain)
        });
        if !is_local {
            match chain {
                "Option" => return Some(DotReceiver::StaticBuiltin("Option")),
                "Result" => return Some(DotReceiver::StaticBuiltin("Result")),
                "String" => return Some(DotReceiver::StaticBuiltin("String")),
                "Ordering" => return Some(DotReceiver::StaticBuiltin("Ordering")),
                "Task" => return Some(DotReceiver::StaticBuiltin("Task")),
                "arm64" => return Some(DotReceiver::StaticBuiltin("arm64")),
                "neon" => return Some(DotReceiver::StaticBuiltin("neon")),
                "x64" => return Some(DotReceiver::StaticBuiltin("x64")),
                "sse" => return Some(DotReceiver::StaticBuiltin("sse")),
                "avx2" => return Some(DotReceiver::StaticBuiltin("avx2")),
                _ => {}
            }
            if let Some(sym) = doc.index.interner.lookup(chain) {
                if let Some(&tid) = doc.index.type_by_name.get(&sym) {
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
            TypeKind::Cursor { .. } if field == "remaining" => {
                ty = TypeId::U64;
            }
            _ => return None,
        }
    }
    Some(DotReceiver::ValueType(ty))
}

fn push_method_table(
    out: &mut CompletionCollector,
    table: &[(&str, u32, &str)],
    t1: &str,
    t2: &str,
) {
    for &(name, kind, sig) in table {
        if sig.contains('$') {
            let s = sig.replace("$1", t1);
            let s = if !t2.is_empty() && s.contains("$2") {
                s.replace("$2", t2)
            } else {
                s
            };
            out.push(name, kind, s);
        } else {
            out.push(name, kind, sig);
        }
    }
}

const TABLE_METHODS: &[(&str, u32, &str)] = &[
    ("count", completion_item_kind::FIELD, "u32"),
    ("rows", completion_item_kind::FIELD, "Range[u32]"),
    ("push", completion_item_kind::METHOD, "fn(row: $1) -> u32"),
    ("spawn", completion_item_kind::METHOD, "fn(row: $1) -> Handle[$1]"),
    ("destroy", completion_item_kind::METHOD, "fn(handle: Handle[$1]) -> bool"),
    ("swap_remove", completion_item_kind::METHOD, "fn(row: RowId[$1]) -> bool"),
    ("get", completion_item_kind::METHOD, "fn(idx: u32) -> $1"),
    ("set", completion_item_kind::METHOD, "fn(idx: u32, row: $1)"),
    ("row", completion_item_kind::METHOD, "fn(idx: u64) -> Option[RowId[$1]]"),
    ("row_assert", completion_item_kind::METHOD, "fn(idx: u64) -> RowId[$1]"),
    ("clear", completion_item_kind::METHOD, "fn()"),
    ("reserve", completion_item_kind::METHOD, "fn(cap: u32)"),
    ("append", completion_item_kind::METHOD, "fn(other: Table[$1])"),
];

const VEC_METHODS: &[(&str, u32, &str)] = &[
    ("push", completion_item_kind::METHOD, "fn(val: $1)"),
    ("pop", completion_item_kind::METHOD, "fn() -> Option[$1]"),
    ("insert", completion_item_kind::METHOD, "fn(idx: u64, val: $1)"),
    ("remove", completion_item_kind::METHOD, "fn(idx: u64) -> $1"),
    ("swap_remove", completion_item_kind::METHOD, "fn(idx: u64) -> $1"),
    ("retain", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool)"),
    ("remove_first", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> bool"),
    ("index_of", completion_item_kind::METHOD, "fn(val: $1) -> Option[u64]"),
    ("contains", completion_item_kind::METHOD, "fn(val: $1) -> bool"),
    ("position", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> Option[u64]"),
    ("any", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> bool"),
    ("all", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> bool"),
    ("count", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> u64"),
    ("find", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> Option[$1]"),
    ("len", completion_item_kind::METHOD, "fn() -> u64"),
    ("clear", completion_item_kind::METHOD, "fn()"),
    ("reserve", completion_item_kind::METHOD, "fn(cap: u64)"),
    ("resize", completion_item_kind::METHOD, "fn(len: u64, val: $1)"),
    ("extend", completion_item_kind::METHOD, "fn(src: [$1])"),
    ("sort", completion_item_kind::METHOD, "fn()"),
    ("sort_by", completion_item_kind::METHOD, "fn(cmp: fn($1, $1) -> bool)"),
    ("sort_by_key", completion_item_kind::METHOD, "fn(key_fn: fn($1) -> K)"),
    ("as_mut_slice", completion_item_kind::METHOD, "fn() -> mut [$1]"),
    ("as_ptr", completion_item_kind::METHOD, "fn() -> Ptr[$1] (unsafe)"),
    ("as_mut_ptr", completion_item_kind::METHOD, "fn() -> Ptr[$1] (unsafe)"),
    ("get_unchecked", completion_item_kind::METHOD, "fn(idx: u64) -> $1 (unsafe)"),
    ("set_unchecked", completion_item_kind::METHOD, "fn(idx: u64, val: $1) (unsafe)"),
];

const MAP_METHODS: &[(&str, u32, &str)] = &[
    ("insert", completion_item_kind::METHOD, "fn(key: $1, val: $2)"),
    ("get", completion_item_kind::METHOD, "fn(key: $1) -> Option[$2]"),
    ("contains", completion_item_kind::METHOD, "fn(key: $1) -> bool"),
    ("remove", completion_item_kind::METHOD, "fn(key: $1) -> bool"),
    ("len", completion_item_kind::METHOD, "fn() -> u64"),
];

const STRING_STATIC_METHODS: &[(&str, u32, &str)] = &[
    ("new", completion_item_kind::FUNCTION, "fn() -> String"),
    ("with_capacity", completion_item_kind::FUNCTION, "fn(cap: u64) -> String"),
    ("from", completion_item_kind::FUNCTION, "fn(s: str) -> String"),
    ("from_utf8", completion_item_kind::FUNCTION, "fn(own bytes: Vec[u8]) -> Result[String, Utf8Error]"),
];

const STRING_METHODS: &[(&str, u32, &str)] = &[
    ("len", completion_item_kind::METHOD, "fn() -> u64"),
    ("cap", completion_item_kind::METHOD, "fn() -> u64"),
    ("is_empty", completion_item_kind::METHOD, "fn() -> bool"),
    ("push_str", completion_item_kind::METHOD, "fn(s: str)"),
    ("push", completion_item_kind::METHOD, "fn(c: char)"),
    ("pop", completion_item_kind::METHOD, "fn() -> Option[char]"),
    ("truncate", completion_item_kind::METHOD, "fn(new_len: u64)"),
    ("push_fmt", completion_item_kind::METHOD, "fn(template: str, args...)"),
    ("reserve", completion_item_kind::METHOD, "fn(cap: u64)"),
    ("clear", completion_item_kind::METHOD, "fn()"),
    ("as_str", completion_item_kind::METHOD, "fn() -> str"),
    ("as_bytes", completion_item_kind::METHOD, "fn() -> [u8]"),
    ("as_ptr", completion_item_kind::METHOD, "fn() -> Ptr[u8] (unsafe, native)"),
    ("is_char_boundary", completion_item_kind::METHOD, "fn(idx: u64) -> bool"),
    ("into_bytes", completion_item_kind::METHOD, "fn() -> Vec[u8]"),
];

const STR_METHODS: &[(&str, u32, &str)] = &[
    ("len", completion_item_kind::METHOD, "fn() -> u64"),
    ("is_empty", completion_item_kind::METHOD, "fn() -> bool"),
    ("is_char_boundary", completion_item_kind::METHOD, "fn(idx: u64) -> bool"),
    ("as_ptr", completion_item_kind::METHOD, "fn() -> Ptr[u8] (unsafe, native)"),
    ("hash", completion_item_kind::METHOD, "fn() -> u64"),
    ("cmp_ignore_ascii_case", completion_item_kind::METHOD, "fn(other: str) -> i32"),
    ("eq_ignore_ascii_case", completion_item_kind::METHOD, "fn(other: str) -> bool"),
];

const SLICE_METHODS: &[(&str, u32, &str)] = &[
    ("len", completion_item_kind::FIELD, "u64"),
    ("as_ptr", completion_item_kind::METHOD, "fn() -> Ptr[$1] (unsafe, native)"),
    ("split_at", completion_item_kind::METHOD, "fn(mid: u64) -> ([$1], [$1])"),
    ("as_bytes", completion_item_kind::METHOD, "fn() -> [u8]"),
    ("get_unchecked", completion_item_kind::METHOD, "fn(idx: u64) -> $1 (unsafe)"),
    ("index_of", completion_item_kind::METHOD, "fn(val: $1) -> Option[u64]"),
    ("contains", completion_item_kind::METHOD, "fn(val: $1) -> bool"),
    ("position", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> Option[u64]"),
    ("any", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> bool"),
    ("all", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> bool"),
    ("count", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> u64"),
    ("find", completion_item_kind::METHOD, "fn(pred: fn($1) -> bool) -> Option[$1]"),
];

const SLICE_MUT_METHODS: &[(&str, u32, &str)] = &[
    ("as_mut_ptr", completion_item_kind::METHOD, "fn() -> Ptr[$1] (unsafe, native)"),
    ("fill", completion_item_kind::METHOD, "fn(val: $1)"),
    ("copy_from", completion_item_kind::METHOD, "fn(src: [$1])"),
    ("set_unchecked", completion_item_kind::METHOD, "fn(idx: u64, val: $1) (unsafe)"),
];

const REGION_METHODS: &[(&str, u32, &str)] = &[
    ("checkpoint", completion_item_kind::METHOD, "fn() -> u64"),
    ("format", completion_item_kind::METHOD, "fn(template: str, args...) -> str"),
    ("alloc", completion_item_kind::METHOD, "fn[T](len: u64) -> mut [T]"),
];

const ATOMIC_METHODS: &[(&str, u32, &str)] = &[
    ("load", completion_item_kind::METHOD, "fn(ord: Ordering) -> $1"),
    ("store", completion_item_kind::METHOD, "fn(val: $1, ord: Ordering)"),
    ("swap", completion_item_kind::METHOD, "fn(val: $1, ord: Ordering) -> $1"),
    ("take", completion_item_kind::METHOD, "fn(ord: Ordering) -> $1"),
    ("compare_exchange", completion_item_kind::METHOD, "fn(expected: $1, new: $1, success: Ordering, failure: Ordering) -> bool"),
    ("share", completion_item_kind::METHOD, "fn() -> Atomic[$1]"),
    ("raw_ptr", completion_item_kind::METHOD, "fn() -> Ptr[u8]"),
];

const ATOMIC_U32_METHODS: &[(&str, u32, &str)] = &[
    ("wait", completion_item_kind::METHOD, "fn(expected: u32)"),
    ("notify_one", completion_item_kind::METHOD, "fn()"),
    ("notify_all", completion_item_kind::METHOD, "fn()"),
    ("wake_fn", completion_item_kind::METHOD, "fn() -> Ptr[u8]"),
];

const GPU_PTR_RW_METHODS: &[(&str, u32, &str)] = &[
    ("as_ro", completion_item_kind::METHOD, "fn() -> Gpu[$1]"),
    ("atomic_add", completion_item_kind::METHOD, "fn(offset: u64, val: $1) -> $1"),
    ("atomic_sub", completion_item_kind::METHOD, "fn(offset: u64, val: $1) -> $1"),
    ("atomic_min", completion_item_kind::METHOD, "fn(offset: u64, val: $1) -> $1"),
    ("atomic_max", completion_item_kind::METHOD, "fn(offset: u64, val: $1) -> $1"),
    ("atomic_and", completion_item_kind::METHOD, "fn(offset: u64, val: $1) -> $1"),
    ("atomic_or", completion_item_kind::METHOD, "fn(offset: u64, val: $1) -> $1"),
    ("atomic_xor", completion_item_kind::METHOD, "fn(offset: u64, val: $1) -> $1"),
    ("atomic_exchange", completion_item_kind::METHOD, "fn(offset: u64, val: $1) -> $1"),
    ("atomic_cas", completion_item_kind::METHOD, "fn(offset: u64, expected: $1, desired: $1) -> $1"),
];

const GPU_BUFFER_METHODS: &[(&str, u32, &str)] = &[
    ("ptr", completion_item_kind::METHOD, "fn() -> Gpu[$1]"),
    ("ptr_rw", completion_item_kind::METHOD, "fn() -> GpuRw[$1]"),
    ("slice", completion_item_kind::METHOD, "fn() -> GpuSlice[$1]"),
    ("slice_rw", completion_item_kind::METHOD, "fn() -> GpuSliceRw[$1]"),
    ("len", completion_item_kind::METHOD, "fn() -> u64"),
    ("block", completion_item_kind::METHOD, "fn() -> u32"),
    ("write", completion_item_kind::METHOD, "fn(offset: u64, data: [$1])"),
    ("read", completion_item_kind::METHOD, "fn() -> Vec[$1]"),
    ("free", completion_item_kind::METHOD, "fn(ctx: GpuContext)"),
];

const TASK_METHODS: &[(&str, u32, &str)] = &[
    ("join", completion_item_kind::METHOD, "fn() -> $1"),
    ("await", completion_item_kind::METHOD, "fn() -> $1"),
    ("try_take", completion_item_kind::METHOD, "fn() -> Option[$1]"),
    ("cancel", completion_item_kind::METHOD, "fn()"),
];

const RING_TX_METHODS: &[(&str, u32, &str)] = &[
    ("write_slice", completion_item_kind::METHOD, "fn(max: u64) -> mut [$1]"),
    ("commit", completion_item_kind::METHOD, "fn(count: u64)"),
    ("available_write", completion_item_kind::METHOD, "fn() -> u64"),
    ("capacity", completion_item_kind::METHOD, "fn() -> u64"),
];

const RING_RX_METHODS: &[(&str, u32, &str)] = &[
    ("read_slice", completion_item_kind::METHOD, "fn(max: u64) -> [$1]"),
    ("consume", completion_item_kind::METHOD, "fn(count: u64)"),
    ("available_read", completion_item_kind::METHOD, "fn() -> u64"),
    ("capacity", completion_item_kind::METHOD, "fn() -> u64"),
];

const COL_MASK_METHODS: &[(&str, u32, &str)] = &[
    ("count", completion_item_kind::METHOD, "fn() -> u64"),
    ("any", completion_item_kind::METHOD, "fn() -> bool"),
    ("all", completion_item_kind::METHOD, "fn() -> bool"),
    ("first", completion_item_kind::METHOD, "fn() -> Option[RowId]"),
    ("collect_ids", completion_item_kind::METHOD, "fn() -> Vec[RowId]"),
];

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
        DotReceiver::StaticBuiltin("String") => {
            push_method_table(out, STRING_STATIC_METHODS, "", "");
        }
        DotReceiver::StaticBuiltin("Ordering") => {
            for &ord in &["Relaxed", "Acquire", "Release", "AcqRel", "SeqCst"] {
                out.push(ord, completion_item_kind::ENUM_MEMBER, format!("Ordering.{ord}"));
            }
        }
        DotReceiver::StaticBuiltin("Task") => {
            out.push("join_all", completion_item_kind::FUNCTION, "fn(own tasks: Vec[Task[T]]) -> Vec[T]");
            out.push("is_cancelled", completion_item_kind::FUNCTION, "fn() -> bool");
        }
        DotReceiver::StaticBuiltin(ns @ ("arm64" | "neon" | "x64" | "sse" | "avx2")) => {
            let asm_target = fa.and_then(|f| match index.fns[f.fid.0 as usize].kind {
                FnKind::Asm(t) => Some(t),
                _ => None,
            });
            if let Some(target) = asm_target {
                for meta in AsmIntrinsic::for_namespace(ns) {
                    if meta.op.is_allowed_on(target) {
                        out.push_doc(
                            meta.name,
                            completion_item_kind::FUNCTION,
                            meta.format_detail(false),
                            meta.format_markdown(false),
                        );
                    }
                }
            }
            if let Some(ns_target) = AsmTarget::from_str(ns) {
                for (&(t, sym), &afid) in &index.asm_by_target_name {
                    if t == ns_target {
                        out.push(
                            index.interner.resolve(sym),
                            completion_item_kind::FUNCTION,
                            format_fn_sig(index, &index.fns[afid.0 as usize]),
                        );
                    }
                }
            }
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
                        out.push(index.interner.resolve(v.name), completion_item_kind::ENUM_MEMBER, detail);
                    }
                    out.push(
                        "from_int",
                        completion_item_kind::FUNCTION,
                        format!("fn(val: i64) -> Option[{}]", index.interner.resolve(meta.name)),
                    );
                }
                TypeKind::Flags(fm) => {
                    for (vname, val) in &fm.variants {
                        out.push(index.interner.resolve(*vname), completion_item_kind::ENUM_MEMBER, format!("0x{val:X}"));
                    }
                }
                TypeKind::String => push_method_table(out, STRING_STATIC_METHODS, "", ""),
                TypeKind::Ordering => {
                    for &ord in &["Relaxed", "Acquire", "Release", "AcqRel", "SeqCst"] {
                        out.push(ord, completion_item_kind::ENUM_MEMBER, format!("Ordering.{ord}"));
                    }
                }
                _ => {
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
                        out.push(index.interner.resolve(f.name), completion_item_kind::FIELD, format_type(index, typed, f.ty));
                    }
                }
                TypeKind::View(vm) => {
                    out.push("rows", completion_item_kind::FIELD, "Range[i64]");
                    for c in &vm.columns {
                        if let Some(&last) = c.path.last() {
                            let m = if c.is_mut { "mut " } else { "" };
                            out.push(index.interner.resolve(last), completion_item_kind::FIELD, format!("{m}[{}]", format_type(index, typed, c.ty)));
                        }
                    }
                }
                TypeKind::Table(tm) => {
                    let r = format_type(index, typed, tm.row_ty);
                    push_method_table(out, TABLE_METHODS, &r, "");
                    for col in &tm.cols {
                        if let Some(&last) = col.path.last() {
                            out.push(index.interner.resolve(last), completion_item_kind::FIELD, format!("[{}]", format_type(index, typed, col.ty)));
                        }
                    }
                }
                TypeKind::Vec(elem) => {
                    let t = format_type(index, typed, *elem);
                    push_method_table(out, VEC_METHODS, &t, "");
                }
                TypeKind::Map(k, v) => {
                    let ks = format_type(index, typed, *k);
                    let vs = format_type(index, typed, *v);
                    push_method_table(out, MAP_METHODS, &ks, &vs);
                }
                TypeKind::String => push_method_table(out, STRING_METHODS, "", ""),
                TypeKind::Slice { elem, is_mut } => {
                    let t = format_type(index, typed, *elem);
                    if fa.is_some_and(|f| matches!(index.fns[f.fid.0 as usize].kind, FnKind::Asm(_))) {
                        let m = if *is_mut { "mut " } else { "" };
                        out.push_doc(
                            "cursor",
                            completion_item_kind::METHOD,
                            format!("fn() -> {m}Cursor[{t}]"),
                            format!(
                                "```neolang\nfn [{t}].cursor(self) -> {m}Cursor[{t}]\n```\n*(asm)* Creates a statically verified memory cursor promoted to `(ptr, remaining)` registers."
                            ),
                        );
                    }
                    push_method_table(out, SLICE_METHODS, &t, "");
                    if *is_mut {
                        push_method_table(out, SLICE_MUT_METHODS, &t, "");
                    }
                }
                TypeKind::Cursor { elem, .. } => {
                    let t = format_type(index, typed, *elem);
                    out.push_doc(
                        "remaining",
                        completion_item_kind::FIELD,
                        "u64",
                        format!(
                            "```neolang\n(asm cursor) remaining: u64\n```\nRemaining `{t}` element count tracked by the compile-time cursor verifier. Guard loops with `loop cur.remaining >= N:`."
                        ),
                    );
                    out.push_doc(
                        "advance",
                        completion_item_kind::METHOD,
                        "fn(n: u64)",
                        format!(
                            "```neolang\nfn Cursor[{t}].advance(mut self, n: u64)\n```\n*(asm)* Advances cursor pointer by `n * size_of({t})` bytes and decrements `.remaining` by compile-time constant `n`."
                        ),
                    );
                }
                TypeKind::AsmVec(ir_ty) => {
                    if let Some(f) = fa
                        && let FnKind::Asm(target) = index.fns[f.fid.0 as usize].kind
                        && let Some(recv_asm_ty) = AsmTy::from_ir_vec(*ir_ty)
                    {
                        for meta in AsmIntrinsic::ufcs_for_vec(target, recv_asm_ty) {
                            out.push_doc(
                                meta.name,
                                completion_item_kind::METHOD,
                                meta.format_detail(true),
                                meta.format_markdown(true),
                            );
                        }
                    }
                }
                TypeKind::Primitive if tid == TypeId::STR => push_method_table(out, STR_METHODS, "", ""),
                TypeKind::Primitive if tid == TypeId::U8 => {
                    out.push("to_ascii_lower", completion_item_kind::METHOD, "fn() -> u8");
                    out.push("to_ascii_upper", completion_item_kind::METHOD, "fn() -> u8");
                }
                TypeKind::Flags(_) => {
                    out.push("bits", completion_item_kind::METHOD, "fn() -> u64");
                    out.push("has", completion_item_kind::METHOD, "fn(mask) -> bool");
                }
                TypeKind::ColMask { .. } => push_method_table(out, COL_MASK_METHODS, "", ""),
                TypeKind::Mask(lanes) => {
                    let ret = if *lanes > 32 { "u64" } else { "u32" };
                    out.push("bits", completion_item_kind::METHOD, format!("fn() -> {ret}"));
                    out.push("any", completion_item_kind::METHOD, "fn() -> bool");
                    out.push("all", completion_item_kind::METHOD, "fn() -> bool");
                    out.push("count", completion_item_kind::METHOD, "fn() -> u32");
                    out.push("first", completion_item_kind::METHOD, "fn() -> Option[u32]");
                    out.push("select", completion_item_kind::METHOD, "fn(a: T, b: T) -> T");
                }
                TypeKind::Region => push_method_table(out, REGION_METHODS, "", ""),
                TypeKind::Task(inner) => {
                    let t = format_type(index, typed, *inner);
                    push_method_table(out, TASK_METHODS, &t, "");
                }
                TypeKind::Atomic(inner) => {
                    let t = format_type(index, typed, *inner);
                    push_method_table(out, ATOMIC_METHODS, &t, "");
                    if *inner != TypeId::BOOL {
                        out.push("fetch_add", completion_item_kind::METHOD, format!("fn(delta: {t}, ord: Ordering) -> {t}"));
                        out.push("fetch_sub", completion_item_kind::METHOD, format!("fn(delta: {t}, ord: Ordering) -> {t}"));
                    }
                    if *inner == TypeId::U32 {
                        push_method_table(out, ATOMIC_U32_METHODS, "", "");
                    }
                }
                TypeKind::RingTx(inner) => {
                    let t = format_type(index, typed, *inner);
                    push_method_table(out, RING_TX_METHODS, &t, "");
                }
                TypeKind::RingRx(inner) => {
                    let t = format_type(index, typed, *inner);
                    push_method_table(out, RING_RX_METHODS, &t, "");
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
                TypeKind::Box(elem) => {
                    let t = format_type(index, typed, *elem);
                    out.push("as_ptr", completion_item_kind::METHOD, format!("fn() -> Ptr[{t}] (unsafe)"));
                    out.push("as_mut_ptr", completion_item_kind::METHOD, format!("fn() -> mut Ptr[{t}] (unsafe)"));
                }
                TypeKind::Ptr { elem, .. } => {
                    let t = format_type(index, typed, *elem);
                    if *elem != TypeId::VOID {
                        out.push(
                            "add",
                            completion_item_kind::METHOD,
                            format!("fn(count: u64) -> Ptr[{t}] (unsafe)"),
                        );
                    }
                    out.push(
                        "byte_add",
                        completion_item_kind::METHOD,
                        format!("fn(bytes: u64) -> Ptr[{t}] (unsafe)"),
                    );
                }
                TypeKind::GpuPtr { elem, is_rw } => {
                    let t = format_type(index, typed, *elem);
                    let ptr_ty = if *is_rw { "GpuRw" } else { "Gpu" };
                    out.push("addr", completion_item_kind::METHOD, "fn() -> u64");
                    out.push(
                        "add",
                        completion_item_kind::METHOD,
                        format!("fn(offset: u64) -> {ptr_ty}[{t}]"),
                    );
                    if *is_rw {
                        push_method_table(out, GPU_PTR_RW_METHODS, &t, "");
                    } else {
                        out.push("as_rw", completion_item_kind::METHOD, format!("fn() -> GpuRw[{t}]"));
                    }
                }
                TypeKind::GpuSlice { elem, is_rw } => {
                    let t = format_type(index, typed, *elem);
                    let ptr_ty = if *is_rw { "GpuRw" } else { "Gpu" };
                    out.push("len", completion_item_kind::METHOD, "fn() -> u64");
                    out.push("ptr", completion_item_kind::METHOD, format!("fn() -> {ptr_ty}[{t}]"));
                    if *is_rw {
                        out.push("as_ro", completion_item_kind::METHOD, format!("fn() -> GpuSlice[{t}]"));
                    }
                }
                TypeKind::GpuBuffer(elem) => {
                    let t = format_type(index, typed, *elem);
                    push_method_table(out, GPU_BUFFER_METHODS, &t, "");
                }
                _ => {}
            }

            // Built-in polymorphic & math UFCS intrinsics on numeric types
            if tid.is_numeric() {
                let t = format_type(index, typed, tid);
                out.push("min", completion_item_kind::METHOD, format!("fn(other: {t}) -> {t}"));
                out.push("max", completion_item_kind::METHOD, format!("fn(other: {t}) -> {t}"));
                out.push("clamp", completion_item_kind::METHOD, format!("fn(lo: {t}, hi: {t}) -> {t}"));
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
            let suppress_debug = fa
                .is_some_and(|f| matches!(index.fns[f.fid.0 as usize].kind, FnKind::Asm(_)))
                && matches!(meta.kind, TypeKind::Cursor { .. } | TypeKind::AsmVec(_));
            if !suppress_debug {
                out.push("debug", completion_item_kind::METHOD, "fn(self)");
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Attribute Catalog, Context Detection, Hover, Completion & Signature Help
// ---------------------------------------------------------------------------

const ATTR_FN: u16 = 1 << 0;
const ATTR_KERNEL: u16 = 1 << 1;
const ATTR_ASM: u16 = 1 << 2;
const ATTR_STRUCT: u16 = 1 << 3;
const ATTR_FIELD: u16 = 1 << 4;
const ATTR_ENUM: u16 = 1 << 5;
const ATTR_FLAGS: u16 = 1 << 6;
const ATTR_VIEW: u16 = 1 << 7;
const ATTR_TYPE: u16 = 1 << 8;
const ATTR_CONST: u16 = 1 << 9;
const ATTR_EXTERN: u16 = 1 << 10;
const ATTR_STMT: u16 = 1 << 11;
const ATTR_FILE: u16 = 1 << 12;

const ATTR_CALLABLE: u16 = ATTR_FN | ATTR_KERNEL | ATTR_ASM;
const ATTR_TOP_ALL: u16 = ATTR_CALLABLE
    | ATTR_STRUCT
    | ATTR_ENUM
    | ATTR_FLAGS
    | ATTR_VIEW
    | ATTR_TYPE
    | ATTR_CONST
    | ATTR_EXTERN;

struct AttrDoc {
    name: &'static str,
    sig: &'static str,
    detail: &'static str,
    doc: &'static str,
    targets: u16,
    params: &'static [&'static str],
}

const ATTR_DOCS: &[AttrDoc] = &[
    AttrDoc {
        name: "requires",
        sig: "@requires(contract, ...)",
        detail: "Compile-time codegen, capability, or value precondition contract",
        doc: "Enforces compile-time codegen contracts (`no_calls`, `no_checks`, `no_traps`, `no_spills`, `no_tail`, `max_bytes(N)`, `max_stack_bytes(N)`, `max_live_gp(N)`, `max_live_vec(N)`), execution-domain capabilities (`no_alloc`, `no_lock`, `no_io`, `no_blocking`, `no_float`, `no_simd`, `main_thread`, `com_sta`, `com_mta`, `offthread`, `interrupts_disabled`), or comma-separated value preconditions over parameters (e.g. `n > 0`, `n % 8 == 0`, `aligned(dst, 32)`, `i < data.len()`).\n\nAlso supported on `loop`/`simd loop` (`no_calls`, `no_checks`, `no_spills`) and as a file-level `@!requires(...)` attribute.",
        targets: ATTR_CALLABLE | ATTR_STMT | ATTR_FILE | ATTR_TYPE | ATTR_EXTERN,
        params: &["contract: codegen | capability | predicate", "..."],
    },
    AttrDoc {
        name: "ensures",
        sig: "@ensures(predicate, ...)",
        detail: "Restricted value postcondition over parameters",
        doc: "Declares comma-separated value postconditions on a `fn` / `kernel` / `asm` (e.g. `@ensures(v.len() >= needed)`). Checked before callee returns (elided when statically proven) and assumed true in the caller immediately after the call.",
        targets: ATTR_CALLABLE,
        params: &["predicate: value_contract", "..."],
    },
    AttrDoc {
        name: "inline",
        sig: "@inline",
        detail: "Mandatory inlining at call sites",
        doc: "Marks a function for mandatory inlining at all direct CPU call sites. With inlining enabled, any surviving direct call to an `@inline` function is a compile-time error.",
        targets: ATTR_CALLABLE,
        params: &[],
    },
    AttrDoc {
        name: "cold",
        sig: "@cold",
        detail: "Hint that function or branch is unlikely to execute",
        doc: "Hints that a function or statement branch is unlikely to execute, guiding code layout and register allocation.",
        targets: ATTR_CALLABLE | ATTR_STMT,
        params: &[],
    },
    AttrDoc {
        name: "wrapping",
        sig: "@wrapping",
        detail: "Wrap integer arithmetic on overflow instead of trapping",
        doc: "Switches integer arithmetic inside the function or statement from trapping overflow to two's-complement wrapping. Forbidden in the `sandbox` profile.",
        targets: ATTR_CALLABLE | ATTR_STMT,
        params: &[],
    },
    AttrDoc {
        name: "align",
        sig: "@align(N)",
        detail: "Power-of-two byte alignment",
        doc: "Requests power-of-two byte alignment `N` on a `struct` (`N <= 1048576`), function (`N <= 4096`), or local stack binding (`N <= 4096`).",
        targets: ATTR_CALLABLE | ATTR_STRUCT | ATTR_STMT,
        params: &["N: power_of_two_bytes"],
    },
    AttrDoc {
        name: "cache_align",
        sig: "@cache_align",
        detail: "Align to destructive-interference cache line (64B x64 / 128B arm64)",
        doc: "Aligns to the target cache line (`64` bytes on x86-64, `128` bytes on AArch64): pads structs and struct fields to prevent false sharing, or aligns function entry / local stack bindings.",
        targets: ATTR_CALLABLE | ATTR_STRUCT | ATTR_FIELD | ATTR_STMT,
        params: &[],
    },
    AttrDoc {
        name: "test",
        sig: "@test(\"name\")",
        detail: "Unit test executed by `neoc test`",
        doc: "Marks a zero-parameter function (`fn()` or `fn() -> Result[void, E]`) as a unit test executed by `neoc test` via the JIT; skipped completely in normal builds.",
        targets: ATTR_FN,
        params: &["name?: str"],
    },
    AttrDoc {
        name: "bench",
        sig: "@bench(\"name\")",
        detail: "Microbenchmark executed by `neoc bench`",
        doc: "Marks a zero-parameter function as a microbenchmark executed by `neoc bench`. Accepts an optional name (`@bench(\"label\")`), iteration count (`@bench(1000)`), or `@bench(iters(N))`.",
        targets: ATTR_FN,
        params: &["name_or_iters?: str | int | iters(N)"],
    },
    AttrDoc {
        name: "profile",
        sig: "@profile(\"tag\")",
        detail: "Instrument function with profiler timestamps",
        doc: "Instruments a function with entry and exit profiler timestamps (defaulting to the function name; compiles to zero instructions when profiling is disabled).",
        targets: ATTR_CALLABLE,
        params: &["tag?: str"],
    },
    AttrDoc {
        name: "allow",
        sig: "@allow(lint, ...)",
        detail: "Suppress compiler lint warnings (`unused`, `set_collision`)",
        doc: "Suppresses specified compiler warnings on a function or file (`@!allow(...)`), including `unused` and `set_collision`.",
        targets: ATTR_CALLABLE | ATTR_FILE,
        params: &["lint: unused | set_collision", "..."],
    },
    AttrDoc {
        name: "with",
        sig: "@with(exit_fn)",
        detail: "Require `with` block at call sites; optional scope-exit hook",
        doc: "Marks a function as requiring a `with` block at call sites. An optional `exit_fn` registers a per-function scope-exit hook invoked automatically when leaving the `with` block.",
        targets: ATTR_FN,
        params: &["exit_fn?: fn_name"],
    },
    AttrDoc {
        name: "offthread",
        sig: "@offthread",
        detail: "Run `fn main` off the OS main thread",
        doc: "Marks a top-level zero-parameter `fn main` to run off the OS main thread (useful for UI/window event-loop integration).",
        targets: ATTR_FN,
        params: &[],
    },
    AttrDoc {
        name: "gpu",
        sig: "@gpu(stage)",
        detail: "GPU shader entry point (`vertex`, `fragment`, `compute`) or helper",
        doc: "Marks a function as a GPU shader helper (`@gpu`) or shader entry point (`@gpu(vertex)`, `@gpu(fragment)`, `@gpu(compute)`, `@gpu(compute, x, y, z)`).",
        targets: ATTR_FN,
        params: &["stage?: vertex | fragment | compute", "x?: u32", "y?: u32", "z?: u32"],
    },
    AttrDoc {
        name: "arch",
        sig: "@arch(target)",
        detail: "Scope declaration or file to CPU architecture (`x64`, `arm64`)",
        doc: "Scopes a function or file (`@!arch(...)`) to a specific CPU architecture (`x64` or `arm64`), permitting disjoint arch-specific overloads and direct hardware intrinsic calls inside `unsafe:` blocks.",
        targets: ATTR_CALLABLE | ATTR_FILE,
        params: &["target: x64 | arm64"],
    },
    AttrDoc {
        name: "os",
        sig: "@os(target)",
        detail: "Scope declaration or file to target OS (`macos`, `windows`, `linux`, `uefi`)",
        doc: "Scopes a declaration or file (`@!os(...)`) to one or more target operating systems (`macos`, `windows`, `linux`, `uefi`).",
        targets: ATTR_TOP_ALL | ATTR_FILE,
        params: &["target: macos | windows | linux | uefi"],
    },
    AttrDoc {
        name: "extern",
        sig: "@extern(\"abi\")",
        detail: "Use platform C ABI for FFI callbacks",
        doc: "Marks a top-level function in the `native` profile to use the C ABI (`\"c\"`, `\"win64\"`, or `\"sysv\"`) so it may be passed as an `extern fn(...)` callback across FFI boundaries.",
        targets: ATTR_FN,
        params: &["abi?: \"c\" | \"win64\" | \"sysv\""],
    },
    AttrDoc {
        name: "entry",
        sig: "@entry",
        detail: "Custom freestanding / UEFI program entry point",
        doc: "Marks a top-level function as the program's custom entry point (implying C ABI validation without requiring `@extern`), used for freestanding and UEFI targets.",
        targets: ATTR_FN,
        params: &[],
    },
    AttrDoc {
        name: "interrupt",
        sig: "@interrupt(error_code)",
        detail: "Hardware interrupt / exception handler (`iretq` / `eret`)",
        doc: "Marks a `void`-returning top-level function as a hardware interrupt handler (`CallConv::Interrupt`). Saves/restores all GP registers, synthesizes `Ptr[InterruptFrame]` (plus `error_code: u64` with `@interrupt(error_code)`), requires `no_alloc, no_blocking, no_float, no_simd`, and grants `interrupts_disabled`.",
        targets: ATTR_FN,
        params: &["mode?: error_code"],
    },
    AttrDoc {
        name: "naked",
        sig: "@naked",
        detail: "Omit function prologue and epilogue",
        doc: "Omits the compiler-generated function prologue and epilogue for low-level OS/firmware routines.",
        targets: ATTR_FN | ATTR_ASM,
        params: &[],
    },
    AttrDoc {
        name: "grants",
        sig: "@grants(capability, ...)",
        detail: "Mint execution-domain capability (`main_thread`, `com_sta`, ...)",
        doc: "Grants one or more execution-domain capabilities (`main_thread`, `com_sta`, `com_mta`, `offthread`, `interrupts_disabled`) inside the annotated function or block.",
        targets: ATTR_CALLABLE | ATTR_EXTERN,
        params: &["capability: main_thread | com_sta | com_mta | offthread | interrupts_disabled", "..."],
    },
    AttrDoc {
        name: "link",
        sig: "@link(\"lib\", weak)",
        detail: "Link external native library or framework",
        doc: "Links an external native library or macOS framework. Optional `weak` argument marks the link as weak. Forbidden in the `sandbox` profile.",
        targets: ATTR_CALLABLE | ATTR_EXTERN,
        params: &["lib: str", "weak?: weak"],
    },
    AttrDoc {
        name: "cname",
        sig: "@cname(\"symbol\")",
        detail: "Override C linkage symbol name",
        doc: "Overrides the external C symbol name for a function or `extern:` declaration.",
        targets: ATTR_CALLABLE | ATTR_EXTERN,
        params: &["symbol: str"],
    },
    AttrDoc {
        name: "abi_verify",
        sig: "@abi_verify(\"header.h\", \"c_name\")",
        detail: "Verify ABI layout/signature against a C header",
        doc: "Verifies struct layout or function ABI against a C header declaration.",
        targets: ATTR_CALLABLE | ATTR_STRUCT | ATTR_EXTERN,
        params: &["header: str", "c_name?: str"],
    },
    AttrDoc {
        name: "com_fn",
        sig: "@com_fn",
        detail: "COM interface method / callback",
        doc: "Marks a function or vtable member as a COM interface method.",
        targets: ATTR_FN | ATTR_EXTERN,
        params: &[],
    },
    AttrDoc {
        name: "sel",
        sig: "@sel(\"selector:\")",
        detail: "Objective-C selector binding",
        doc: "Binds an Objective-C method declaration to an explicit selector string.",
        targets: ATTR_FN | ATTR_EXTERN,
        params: &["selector: str"],
    },
    AttrDoc {
        name: "simd",
        sig: "@simd",
        detail: "Hardware SIMD vector struct or distinct array type",
        doc: "Lays out a homogeneous numeric `struct` (2, 3, or power-of-two lanes up to 64 bytes) or distinct numeric array (`@simd type Name = [T, N]`) in hardware vector registers with lane-wise arithmetic.",
        targets: ATTR_STRUCT | ATTR_TYPE,
        params: &[],
    },
    AttrDoc {
        name: "swizzle",
        sig: "@swizzle",
        detail: "Enable zero-cost lane swizzles (e.g. `v.yx`, `c.bgra`)",
        doc: "Enables zero-cost same-arity lane swizzles on a `@simd` struct whose fields are single ASCII letters.",
        targets: ATTR_STRUCT,
        params: &[],
    },
    AttrDoc {
        name: "repr",
        sig: "@repr(c | packed)",
        detail: "Struct memory layout (`c` or `packed`)",
        doc: "Lays out a `struct` in declaration order with C-ABI natural alignment (`@repr(c)`) or 1-byte packed alignment with zero padding (`@repr(packed)`).",
        targets: ATTR_STRUCT,
        params: &["layout: c | packed"],
    },
    AttrDoc {
        name: "op",
        sig: "@op(symbol, fn_name)",
        detail: "Bind operator (`+`, `*`, `+|`, ...) on a struct",
        doc: "Binds an operator (`+`, `-`, `*`, `/`, `+%`, `+|`, `==`, `<`, etc.) on a `struct` to a concrete function `fn_name(Self, Rhs) -> Ret` (or unary `fn_name(Self) -> Ret`).",
        targets: ATTR_STRUCT,
        params: &["symbol: operator", "fn_name: ident"],
    },
    AttrDoc {
        name: "drop",
        sig: "@drop(fn_name)",
        detail: "Register affine destructor `fn(mut x: T)`",
        doc: "Registers a destructor `fn(mut x: T)` invoked automatically when an owned value of this type leaves scope without being moved.",
        targets: ATTR_STRUCT,
        params: &["fn_name: ident"],
    },
    AttrDoc {
        name: "shared",
        sig: "@shared",
        detail: "Mark struct as shared across threads/domains",
        doc: "Marks a `struct` as safe to share across concurrent tasks/domains.",
        targets: ATTR_STRUCT,
        params: &[],
    },
    AttrDoc {
        name: "packed",
        sig: "@packed",
        detail: "Keep nested struct interleaved as a single column in `Table[T]`",
        doc: "Marks a nested POD or `@simd` struct field inside a `Table[T]` element struct to remain interleaved as a single column rather than flattening into scalar sub-columns.",
        targets: ATTR_FIELD,
        params: &[],
    },
    AttrDoc {
        name: "com_refs",
        sig: "@com_refs",
        detail: "Mark struct field as COM reference-counted pointer",
        doc: "Marks a struct field as holding a COM reference-counted interface pointer.",
        targets: ATTR_FIELD,
        params: &[],
    },
    AttrDoc {
        name: "open",
        sig: "@open",
        detail: "Mark enum as extensible (requires `_` wildcard in `match`)",
        doc: "Marks an `enum` as open/extensible, requiring a wildcard `_` arm in `match` expressions.",
        targets: ATTR_ENUM,
        params: &[],
    },
    AttrDoc {
        name: "nullable",
        sig: "@nullable",
        detail: "Mark extern/ObjC pointer return as nullable",
        doc: "Marks an `extern:` or `objc` function return pointer as nullable.",
        targets: ATTR_EXTERN,
        params: &[],
    },
    AttrDoc {
        name: "lanes",
        sig: "@lanes(W)",
        detail: "Override SIMD loop vector lane width (`2..=64`, power of two)",
        doc: "Overrides the SIMD vector lane width `W` (power of two in `2..=64`) on a `simd loop`.",
        targets: ATTR_STMT,
        params: &["W: power_of_two_in_2..=64"],
    },
    AttrDoc {
        name: "stream",
        sig: "@stream(unfenced)",
        detail: "Emit non-temporal streaming stores in `simd loop`",
        doc: "Emits non-temporal streaming stores bypassing cache (`movntdq` on x86-64, `stnp` on AArch64) in a `simd loop`. Use `@stream(unfenced)` to omit the trailing fence when manually calling `simd_stream_fence()`.",
        targets: ATTR_STMT,
        params: &["mode?: unfenced"],
    },
    AttrDoc {
        name: "uniform_skip",
        sig: "@uniform_skip",
        detail: "Skip all-inactive SIMD lanes uniformly",
        doc: "Marks an `if`, `simd loop`, or `par simd loop` for uniform all-inactive lane skipping.",
        targets: ATTR_STMT,
        params: &[],
    },
];

struct AttrArgDoc {
    attr: &'static str,
    name: &'static str,
    detail: &'static str,
    doc: &'static str,
    stmt_ok: bool,
    file_ok: bool,
}

const ATTR_ARG_DOCS: &[AttrArgDoc] = &[
    // @requires codegen contracts
    AttrArgDoc { attr: "requires", name: "no_calls", detail: "codegen contract", doc: "Forbids any surviving direct, indirect, runtime, or tail calls after optimization.", stmt_ok: true, file_ok: true },
    AttrArgDoc { attr: "requires", name: "no_checks", detail: "codegen contract", doc: "Forbids any surviving bounds checks or integer overflow traps after optimization.", stmt_ok: true, file_ok: true },
    AttrArgDoc { attr: "requires", name: "no_traps", detail: "codegen contract", doc: "Forbids any surviving trap instruction (`TrapBounds`, overflow, division/remainder, `Trap`, or `assert` failure).", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "no_spills", detail: "codegen contract", doc: "Forbids any register spills during register allocation.", stmt_ok: true, file_ok: true },
    AttrArgDoc { attr: "requires", name: "no_tail", detail: "codegen contract", doc: "Forbids emitting a scalar tail loop for a `simd loop`.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "max_bytes", detail: "max_bytes(N) — codegen contract", doc: "Bounds emitted machine code size to at most `N` bytes.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "max_stack_bytes", detail: "max_stack_bytes(N) — codegen contract", doc: "Bounds whole-call-graph worst-case stack usage to at most `N` bytes (rejecting unbounded recursion).", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "max_live_gp", detail: "max_live_gp(N) — codegen contract", doc: "Bounds peak simultaneously live general-purpose registers to at most `N`.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "max_live_vec", detail: "max_live_vec(N) — codegen contract", doc: "Bounds peak simultaneously live vector/FP registers to at most `N`.", stmt_ok: false, file_ok: true },
    // @requires capability contracts
    AttrArgDoc { attr: "requires", name: "no_alloc", detail: "capability contract", doc: "Forbids heap allocation (`Vec`, `String`, `Region`, `heap_alloc`, etc.) anywhere in the call graph.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "no_lock", detail: "capability contract", doc: "Forbids acquiring locks (required for `try_fault` targets and real-time paths).", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "no_io", detail: "capability contract", doc: "Forbids I/O operations (`print`, `write`, `debug`, file I/O) anywhere in the call graph.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "no_blocking", detail: "capability contract", doc: "Forbids blocking operations (`Atomic.wait`, `Task.join`, etc.) anywhere in the call graph.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "no_float", detail: "capability contract", doc: "Forbids scalar floating-point codegen (for OS kernels and interrupt handlers).", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "no_simd", detail: "capability contract", doc: "Forbids SIMD/vector register codegen (for OS kernels and interrupt handlers).", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "main_thread", detail: "capability contract", doc: "Requires execution on the OS main thread.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "com_sta", detail: "capability contract", doc: "Requires a COM Single-Threaded Apartment (STA) context.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "com_mta", detail: "capability contract", doc: "Requires a COM Multi-Threaded Apartment (MTA) context.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "offthread", detail: "capability contract", doc: "Requires `@offthread` on `fn main`.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "requires", name: "interrupts_disabled", detail: "capability contract", doc: "Requires hardware interrupts to be disabled.", stmt_ok: false, file_ok: true },
    // Value contract helper
    AttrArgDoc { attr: "requires", name: "aligned", detail: "aligned(param, K) — value precondition", doc: "Asserts that slice/array/`Vec`/`str`/`Ptr` parameter `param` is aligned to power-of-two byte boundary `K >= 2`.", stmt_ok: false, file_ok: false },
    AttrArgDoc { attr: "ensures", name: "aligned", detail: "aligned(param, K) — value postcondition", doc: "Ensures that `mut` slice/array/`Vec`/`str`/`Ptr` parameter `param` is aligned to power-of-two byte boundary `K >= 2` on return.", stmt_ok: false, file_ok: false },
    // @grants
    AttrArgDoc { attr: "grants", name: "main_thread", detail: "capability", doc: "Grants the `main_thread` execution-domain capability.", stmt_ok: false, file_ok: false },
    AttrArgDoc { attr: "grants", name: "com_sta", detail: "capability", doc: "Grants the `com_sta` (COM Single-Threaded Apartment) capability.", stmt_ok: false, file_ok: false },
    AttrArgDoc { attr: "grants", name: "com_mta", detail: "capability", doc: "Grants the `com_mta` (COM Multi-Threaded Apartment) capability.", stmt_ok: false, file_ok: false },
    AttrArgDoc { attr: "grants", name: "offthread", detail: "capability", doc: "Grants the `offthread` capability.", stmt_ok: false, file_ok: false },
    AttrArgDoc { attr: "grants", name: "interrupts_disabled", detail: "capability", doc: "Grants the `interrupts_disabled` capability.", stmt_ok: false, file_ok: false },
    // @allow
    AttrArgDoc { attr: "allow", name: "unused", detail: "lint", doc: "Silences the `items.lint.unused` warning for unreferenced functions.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "allow", name: "set_collision", detail: "lint", doc: "Silences `set` builder field name collision warnings.", stmt_ok: false, file_ok: true },
    // @gpu
    AttrArgDoc { attr: "gpu", name: "vertex", detail: "GPU shader stage", doc: "Marks this function as a GPU vertex shader entry point.", stmt_ok: false, file_ok: false },
    AttrArgDoc { attr: "gpu", name: "fragment", detail: "GPU shader stage", doc: "Marks this function as a GPU fragment shader entry point.", stmt_ok: false, file_ok: false },
    AttrArgDoc { attr: "gpu", name: "compute", detail: "GPU shader stage", doc: "Marks this function as a GPU compute shader entry point (`@gpu(compute)` or `@gpu(compute, x, y, z)`).", stmt_ok: false, file_ok: false },
    // @repr
    AttrArgDoc { attr: "repr", name: "c", detail: "C-ABI struct layout", doc: "Lays out struct fields in declaration order with C-ABI natural alignment.", stmt_ok: false, file_ok: false },
    AttrArgDoc { attr: "repr", name: "packed", detail: "1-byte packed struct layout", doc: "Lays out struct fields in declaration order with 1-byte alignment and zero padding.", stmt_ok: false, file_ok: false },
    // @arch
    AttrArgDoc { attr: "arch", name: "x64", detail: "x86-64 architecture", doc: "Targets x86-64 CPUs (enables `x64.*`, `sse.*`, `avx2.*` intrinsics inside `unsafe:` blocks).", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "arch", name: "arm64", detail: "AArch64 architecture", doc: "Targets AArch64 / ARM64 CPUs (enables `arm64.*`, `neon.*` intrinsics inside `unsafe:` blocks).", stmt_ok: false, file_ok: true },
    // @os
    AttrArgDoc { attr: "os", name: "macos", detail: "macOS target", doc: "Includes this declaration only when targeting macOS.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "os", name: "windows", detail: "Windows target", doc: "Includes this declaration only when targeting Windows.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "os", name: "linux", detail: "Linux target", doc: "Includes this declaration only when targeting Linux.", stmt_ok: false, file_ok: true },
    AttrArgDoc { attr: "os", name: "uefi", detail: "UEFI target", doc: "Includes this declaration only when targeting UEFI freestanding builds.", stmt_ok: false, file_ok: true },
    // @interrupt
    AttrArgDoc { attr: "interrupt", name: "error_code", detail: "interrupt mode", doc: "Synthesizes an additional `error_code: u64` parameter for CPU exceptions that push an error code.", stmt_ok: false, file_ok: false },
    // @stream
    AttrArgDoc { attr: "stream", name: "unfenced", detail: "streaming store mode", doc: "Omits the automatic trailing store fence after a `@stream` SIMD loop (call `simd_stream_fence()` manually).", stmt_ok: true, file_ok: false },
    // @bench
    AttrArgDoc { attr: "bench", name: "iters", detail: "iters(N) — iteration count", doc: "Sets the fixed number of benchmark iterations `N`.", stmt_ok: false, file_ok: false },
    // @link
    AttrArgDoc { attr: "link", name: "weak", detail: "weak link flag", doc: "Marks the linked native library or framework as weakly linked.", stmt_ok: false, file_ok: false },
];

fn find_attr_doc(name: &str) -> Option<&'static AttrDoc> {
    ATTR_DOCS.iter().find(|a| a.name == name)
}

fn find_attr_arg_doc(attr: &str, arg: &str) -> Option<&'static AttrArgDoc> {
    ATTR_ARG_DOCS
        .iter()
        .find(|a| a.attr == attr && a.name == arg)
}

fn format_attr_hover(doc: &AttrDoc, is_file: bool) -> String {
    let sig = if is_file {
        format!("@!{}", doc.sig.trim_start_matches('@'))
    } else {
        doc.sig.to_string()
    };
    format!("```neolang\n{sig}\n```\n*(attribute)* {}", doc.doc)
}

fn format_attr_arg_hover(arg: &AttrArgDoc) -> String {
    format!(
        "```neolang\n@{}(..., {}, ...)\n```\n*({})* {}",
        arg.attr, arg.name, arg.detail, arg.doc
    )
}

#[derive(Debug)]
enum AttrContext<'a> {
    Name {
        is_file: bool,
        prefix: &'a str,
    },
    Arg {
        is_file: bool,
        attr_name: &'a str,
        nested_call: Option<&'a str>,
        prefix: &'a str,
        arg_idx: u32,
        after_dot: bool,
    },
}

fn detect_attr_context<'a>(src: &'a str, line_start: usize, cursor: usize) -> Option<AttrContext<'a>> {
    let line_prefix = &src[line_start..cursor];
    let lead_ws = line_prefix
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();
    let trimmed = &line_prefix[lead_ws..];
    if !trimmed.starts_with('@') {
        return None;
    }
    let is_file = trimmed.starts_with("@!");
    let after_at = if is_file { &trimmed[2..] } else { &trimmed[1..] };
    let bytes = after_at.as_bytes();

    // Track paren stack: (ident_before_lparen, comma_count)
    let mut stack: Vec<(&'a str, u32)> = Vec::new();
    let mut in_str = false;
    let mut last_ident: Option<(usize, usize)> = None;
    let mut cur_ident_start: Option<usize> = None;
    let mut expecting_name = true;
    let mut seen_name_end_ws = false;

    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
                in_str = false;
            }
            continue;
        }
        if b == b'"' {
            if let Some(s) = cur_ident_start.take() {
                last_ident = Some((s, i));
            }
            in_str = true;
            if stack.is_empty() {
                return None;
            }
            continue;
        }
        if is_ident_byte(b) {
            if stack.is_empty() && seen_name_end_ws {
                // Past the attribute on the same line (e.g. `@cold if x`).
                return None;
            }
            if cur_ident_start.is_none() {
                cur_ident_start = Some(i);
            }
            continue;
        }
        if let Some(s) = cur_ident_start.take() {
            last_ident = Some((s, i));
            if stack.is_empty() {
                expecting_name = false;
            }
        }
        match b {
            b'(' => {
                let name = last_ident
                    .map(|(s, e)| &after_at[s..e])
                    .unwrap_or("");
                stack.push((name, 0));
                last_ident = None;
            }
            b')' => {
                if stack.pop().is_none() {
                    return None;
                }
                if stack.is_empty() {
                    expecting_name = false;
                    seen_name_end_ws = false;
                }
                last_ident = None;
            }
            b',' => {
                if let Some(top) = stack.last_mut() {
                    top.1 += 1;
                } else {
                    expecting_name = true;
                    seen_name_end_ws = false;
                }
                last_ident = None;
            }
            b' ' | b'\t' => {
                if stack.is_empty() && !expecting_name {
                    seen_name_end_ws = true;
                }
            }
            _ => {
                if stack.is_empty() {
                    return None;
                }
                last_ident = None;
            }
        }
    }

    if in_str {
        return None;
    }

    let prefix = if let Some(s) = cur_ident_start {
        &after_at[s..]
    } else {
        ""
    };

    if stack.is_empty() {
        if seen_name_end_ws {
            return None;
        }
        if expecting_name || cur_ident_start.is_some() {
            return Some(AttrContext::Name { is_file, prefix });
        }
        return None;
    }

    let attr_name = stack[0].0;
    let nested_call = if stack.len() >= 2 {
        Some(stack[stack.len() - 1].0)
    } else {
        None
    };
    let arg_idx = stack[stack.len() - 1].1;
    let before_prefix = &after_at[..after_at.len() - prefix.len()];
    let after_dot = before_prefix.ends_with('.');

    Some(AttrContext::Arg {
        is_file,
        attr_name,
        nested_call,
        prefix,
        arg_idx,
        after_dot,
    })
}

fn detect_attr_target(doc: &DocAnalysis, line_idx: usize, offset: u32, is_file: bool) -> u16 {
    if is_file {
        return ATTR_FILE;
    }
    let src = doc.active_src();
    let line_starts = &doc.active_file().line_starts;
    let cur_start = line_starts[line_idx.min(line_starts.len().saturating_sub(1))] as usize;
    let cur_end = line_starts
        .get(line_idx + 1)
        .map(|&s| s as usize)
        .unwrap_or(src.len());
    let cur_line = &src[cur_start..cur_end];
    let cur_indent = cur_line
        .bytes()
        .take_while(|&b| b == b' ' || b == b'\t')
        .count();

    for next_idx in (line_idx + 1)..line_starts.len() {
        let ls = line_starts[next_idx] as usize;
        let le = line_starts
            .get(next_idx + 1)
            .map(|&s| s as usize)
            .unwrap_or(src.len());
        let line = &src[ls..le];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let indent = line
            .bytes()
            .take_while(|&b| b == b' ' || b == b'\t')
            .count();
        if indent < cur_indent {
            break;
        }
        if trimmed.starts_with('@') {
            continue;
        }
        let first_word = trimmed
            .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
            .next()
            .unwrap_or("");
        return match first_word {
            "fn" => ATTR_FN,
            "kernel" => ATTR_KERNEL,
            "asm" => ATTR_ASM,
            "struct" => ATTR_STRUCT,
            "enum" => ATTR_ENUM,
            "flags" => ATTR_FLAGS,
            "view" => ATTR_VIEW,
            "type" => ATTR_TYPE,
            "const" => ATTR_CONST,
            "extern" | "vtable" | "objc" => ATTR_EXTERN,
            "loop" | "simd" | "par" | "if" | "mut" => ATTR_STMT,
            _ => {
                if cur_indent > 0 {
                    if doc.enclosing_fn(offset).is_some() {
                        ATTR_STMT
                    } else if trimmed.contains(':') {
                        ATTR_FIELD
                    } else {
                        ATTR_EXTERN | ATTR_FIELD
                    }
                } else {
                    ATTR_TOP_ALL
                }
            }
        };
    }

    if cur_indent > 0 {
        if doc.enclosing_fn(offset).is_some() {
            ATTR_STMT
        } else {
            ATTR_FIELD | ATTR_EXTERN
        }
    } else {
        ATTR_TOP_ALL
    }
}

/// Extracts `(param_name, type_text)` pairs from the `fn`/`kernel`/`asm` header
/// immediately following an attribute line. Works even when the attribute line
/// itself has an unclosed `(` that prevented Pass 1 from parsing the header.
fn find_following_callable_params(doc: &DocAnalysis, line_idx: usize) -> Vec<(String, String)> {
    let src = doc.active_src();
    let line_starts = &doc.active_file().line_starts;
    let mut header_line_start = None;
    let mut header_line_end = None;

    for next_idx in (line_idx + 1)..line_starts.len() {
        let ls = line_starts[next_idx] as usize;
        let le = line_starts
            .get(next_idx + 1)
            .map(|&s| s as usize)
            .unwrap_or(src.len());
        let trimmed = src[ls..le].trim();
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.starts_with('@') {
            continue;
        }
        if trimmed.starts_with("fn ")
            || trimmed.starts_with("kernel ")
            || trimmed.starts_with("asm ")
        {
            header_line_start = Some(ls);
            header_line_end = Some(le);
        }
        break;
    }

    let (Some(hls), Some(hle)) = (header_line_start, header_line_end) else {
        return Vec::new();
    };

    // Fast path: use typed FnSig if Pass 1 succeeded for this header.
    for sig in &doc.index.fns {
        if sig.header_span.file == FileId(0)
            && (sig.header_span.start as usize) >= hls
            && (sig.header_span.start as usize) < hle
        {
            return sig
                .params
                .iter()
                .map(|p| {
                    let pname = doc.index.interner.resolve(p.name).to_string();
                    let pty = format!(
                        "{}{}",
                        format_param_mode(p.mode),
                        format_type(&doc.index, None, p.ty)
                    );
                    (pname, pty)
                })
                .collect();
        }
    }

    // Fallback: lightweight scan of `fn name(p1: T1, mut p2: T2)` on the header line.
    let line = &src[hls..hle];
    let Some(lp) = line.find('(') else {
        return Vec::new();
    };
    let rest = &line[lp + 1..];
    let mut depth = 1i32;
    let mut rp = rest.len();
    for (i, b) in rest.bytes().enumerate() {
        match b {
            b'(' | b'[' => depth += 1,
            b')' | b']' => {
                depth -= 1;
                if depth == 0 {
                    rp = i;
                    break;
                }
            }
            _ => {}
        }
    }
    let params_str = &rest[..rp];
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut bdepth = 0i32;
    for (i, b) in params_str.bytes().enumerate() {
        match b {
            b'(' | b'[' => bdepth += 1,
            b')' | b']' => bdepth -= 1,
            b',' if bdepth == 0 => {
                if let Some(pair) = parse_param_snippet(&params_str[start..i]) {
                    out.push(pair);
                }
                start = i + 1;
            }
            _ => {}
        }
    }
    if start < params_str.len() {
        if let Some(pair) = parse_param_snippet(&params_str[start..]) {
            out.push(pair);
        }
    }
    out
}

fn parse_param_snippet(s: &str) -> Option<(String, String)> {
    let (lhs, rhs) = s.split_once(':')?;
    let lhs = lhs.trim();
    let (mode, name) = if let Some(n) = lhs.strip_prefix("mut ") {
        ("mut ", n.trim())
    } else if let Some(n) = lhs.strip_prefix("own ") {
        ("own ", n.trim())
    } else {
        ("", lhs)
    };
    if name.is_empty() || !name.bytes().all(is_ident_byte) {
        return None;
    }
    Some((name.to_string(), format!("{mode}{}", rhs.trim())))
}

fn hover_attr_at_offset(doc: &DocAnalysis, offset: u32) -> Option<JsonValue> {
    let src = doc.active_src();
    let (word, ws, we) = word_at_offset(src, offset)?;
    let line_idx = doc.active_file().offset_to_line(offset) as usize;
    let line_start = doc.active_file().line_starts
        [line_idx.min(doc.active_file().line_starts.len().saturating_sub(1))]
        as usize;
    let ctx = detect_attr_context(src, line_start, ws as usize)?;
    let span = Some(Span::new(FileId(0), ws, we));

    match ctx {
        AttrContext::Name { is_file, .. } => {
            let ad = find_attr_doc(word)?;
            Some(make_hover_json(doc, format_attr_hover(ad, is_file), span))
        }
        AttrContext::Arg {
            attr_name,
            after_dot,
            ..
        } => {
            if after_dot && word == "len" && matches!(attr_name, "requires" | "ensures") {
                return Some(make_hover_json(
                    doc,
                    "```neolang\nseq.len() -> u64\n```\n*(contract)* Sequence length predicate in value contracts.".to_string(),
                    span,
                ));
            }
            if let Some(arg_doc) = find_attr_arg_doc(attr_name, word) {
                return Some(make_hover_json(doc, format_attr_arg_hover(arg_doc), span));
            }
            if matches!(attr_name, "requires" | "ensures") {
                for (pname, pty) in find_following_callable_params(doc, line_idx) {
                    if pname == word {
                        return Some(make_hover_json(
                            doc,
                            format!("```neolang\n(parameter) {pname}: {pty}\n```"),
                            span,
                        ));
                    }
                }
            }
            None
        }
    }
}

fn push_attr_completions(
    doc: &DocAnalysis,
    line_idx: usize,
    offset: u32,
    ctx: AttrContext<'_>,
    out: &mut CompletionCollector,
) {
    match ctx {
        AttrContext::Name { is_file, .. } => {
            let target = detect_attr_target(doc, line_idx, offset, is_file);
            for ad in ATTR_DOCS {
                if (ad.targets & target) != 0 {
                    out.push_doc(
                        ad.name,
                        completion_item_kind::KEYWORD,
                        ad.detail,
                        format_attr_hover(ad, is_file),
                    );
                }
            }
        }
        AttrContext::Arg {
            is_file,
            attr_name,
            nested_call,
            arg_idx,
            after_dot,
            ..
        } => {
            if after_dot {
                if matches!(attr_name, "requires" | "ensures") {
                    out.push_doc(
                        "len",
                        completion_item_kind::METHOD,
                        "len() -> u64",
                        "Sequence length in value contract predicate.",
                    );
                }
                return;
            }
            let target = detect_attr_target(doc, line_idx, offset, is_file);
            let is_stmt = (target & ATTR_STMT) != 0 && !is_file;

            // Inside `aligned(param, K)` -> suggest parameters of following callable.
            if nested_call == Some("aligned") && arg_idx == 0 {
                for (pname, pty) in find_following_callable_params(doc, line_idx) {
                    out.push(pname, completion_item_kind::VARIABLE, pty);
                }
                return;
            }
            if nested_call.is_some() {
                return;
            }

            // Static attribute argument completions (contracts, capabilities, stages, layouts, lints, targets).
            for arg in ATTR_ARG_DOCS {
                if arg.attr != attr_name {
                    continue;
                }
                if is_file && !arg.file_ok {
                    continue;
                }
                if is_stmt && !arg.stmt_ok {
                    continue;
                }
                out.push_doc(
                    arg.name,
                    completion_item_kind::ENUM_MEMBER,
                    arg.detail,
                    format_attr_arg_hover(arg),
                );
            }

            // Parameter names for `@requires(...)` / `@ensures(...)` on callables.
            if !is_file && !is_stmt && matches!(attr_name, "requires" | "ensures") {
                for (pname, pty) in find_following_callable_params(doc, line_idx) {
                    out.push(pname, completion_item_kind::VARIABLE, pty);
                }
            }

            // Function names for `@drop(fn_name)`, `@with(fn_name)`, `@op(sym, fn_name)`.
            if matches!(attr_name, "drop" | "with") || (attr_name == "op" && arg_idx >= 1) {
                for sig in &doc.index.fns {
                    if sig.owner_type.is_none() {
                        out.push(
                            doc.index.interner.resolve(sig.name),
                            completion_item_kind::FUNCTION,
                            format_fn_sig(&doc.index, sig),
                        );
                    }
                }
            }
        }
    }
}

fn push_type_completions(doc: &DocAnalysis, out: &mut CompletionCollector) {
    const PRIMITIVES: &[&str] = &[
        "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64", "bool", "str", "void",
    ];
    for &p in PRIMITIVES {
        out.push(p, completion_item_kind::TYPE_PARAMETER, "primitive type");
    }
    for &(name, detail, _) in BUILTIN_TYPES {
        out.push(name, completion_item_kind::STRUCT, detail);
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

    // 0. `@attribute` / `@!attribute` name and argument completion.
    if let Some(attr_ctx) = detect_attr_context(src, line_start, cursor) {
        let attr_prefix = match &attr_ctx {
            AttrContext::Name { prefix, .. } => *prefix,
            AttrContext::Arg { prefix, .. } => *prefix,
        };
        let mut attr_out = CompletionCollector::new(attr_prefix);
        push_attr_completions(doc, line as usize, offset, attr_ctx, &mut attr_out);
        return attr_out.items;
    }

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
        if let FnKind::Asm(target) = doc.index.fns[fa.fid.0 as usize].kind {
            for &ns in asm_target_namespaces(target) {
                if let Some((sig, desc)) = asm_namespace_doc(ns) {
                    out.push_doc(
                        ns,
                        completion_item_kind::MODULE,
                        sig,
                        format!("```neolang\n{sig}\n```\n*(asm)* {desc}"),
                    );
                }
            }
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
        "fn", "kernel", "asm", "struct", "enum", "flags", "view", "const", "use", "extern", "mut",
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
// Signature Help (`textDocument/signatureHelp`)
// ---------------------------------------------------------------------------

fn make_signature_help(
    label: String,
    doc: Option<String>,
    params: &[String],
    active_param: u32,
) -> JsonValue {
    let mut param_arr = array![];
    for p in params {
        let _ = param_arr.push(object! { label: p.as_str() });
    }
    let mut sig_obj = object! {
        label: label,
        parameters: param_arr,
    };
    if let Some(md) = doc {
        sig_obj["documentation"] = object! {
            kind: "markdown",
            value: md,
        };
    }
    let clamped = if params.is_empty() {
        0
    } else {
        active_param.min((params.len() - 1) as u32)
    };
    object! {
        signatures: [sig_obj],
        activeSignature: 0,
        activeParameter: clamped,
    }
}

fn get_signature_help(doc: &DocAnalysis, line: u32, character: u32) -> JsonValue {
    let offset = doc.active_file().lsp_to_offset(&doc.combined_src, line, character) as usize;
    let src = doc.active_src();
    let cursor = offset.min(src.len());

    // 0. Attribute signature help (`@requires(`, `@ensures(`, `@op(`, `@align(`, etc.).
    let line_start = doc.active_file().line_starts
        [(line as usize).min(doc.active_file().line_starts.len().saturating_sub(1))]
        as usize;
    if let Some(AttrContext::Arg {
        is_file,
        attr_name,
        nested_call,
        arg_idx,
        ..
    }) = detect_attr_context(src, line_start, cursor)
    {
        if let Some(nc) = nested_call {
            if nc == "aligned" {
                let params = vec!["param: slice | array | Vec | str | Ptr".to_string(), "K: power_of_two_bytes".to_string()];
                return make_signature_help(
                    "aligned(param, K)".to_string(),
                    Some("Asserts that `param` is aligned to a power-of-two byte boundary `K >= 2`.".to_string()),
                    &params,
                    arg_idx,
                );
            }
            if matches!(nc, "max_bytes" | "max_stack_bytes" | "max_live_gp" | "max_live_vec" | "iters") {
                let (sig, desc, param) = match nc {
                    "max_bytes" => ("max_bytes(N)", "Bounds emitted machine code size to at most `N` bytes.", "N: u32"),
                    "max_stack_bytes" => ("max_stack_bytes(N)", "Bounds whole-call-graph worst-case stack usage to at most `N` bytes.", "N: u32"),
                    "max_live_gp" => ("max_live_gp(N)", "Bounds peak live general-purpose registers to at most `N` (`0..=64`).", "N: u32"),
                    "max_live_vec" => ("max_live_vec(N)", "Bounds peak live vector/FP registers to at most `N` (`0..=64`).", "N: u32"),
                    _ => ("iters(N)", "Sets fixed benchmark iteration count `N`.", "N: u64"),
                };
                return make_signature_help(
                    sig.to_string(),
                    Some(desc.to_string()),
                    &[param.to_string()],
                    arg_idx,
                );
            }
        } else if let Some(ad) = find_attr_doc(attr_name)
            && !ad.params.is_empty()
        {
            let sig = if is_file {
                format!("@!{}", ad.sig.trim_start_matches('@'))
            } else {
                ad.sig.to_string()
            };
            let params: Vec<String> = ad.params.iter().map(|s| s.to_string()).collect();
            return make_signature_help(sig, Some(ad.doc.to_string()), &params, arg_idx);
        }
    }

    let fa = doc.enclosing_fn(cursor as u32);
    let scan_start = fa
        .map(|f| doc.index.fns[f.fid.0 as usize].body_span.start as usize)
        .unwrap_or_else(|| cursor.saturating_sub(512))
        .min(cursor);

    // Scan backwards from cursor to find the innermost unclosed `(` and count top-level commas.
    let bytes = src.as_bytes();
    let mut depth = 0i32;
    let mut commas = 0u32;
    let mut in_str = false;
    let mut open_pos = None;
    let mut i = cursor;
    while i > scan_start {
        i -= 1;
        let b = bytes[i];
        if b == b'"' && (i == 0 || bytes[i - 1] != b'\\') {
            in_str = !in_str;
            continue;
        }
        if in_str {
            continue;
        }
        match b {
            b')' | b']' => depth += 1,
            b'[' => depth -= 1,
            b'(' => {
                if depth == 0 {
                    open_pos = Some(i);
                    break;
                }
                depth -= 1;
            }
            b',' if depth == 0 => commas += 1,
            _ => {}
        }
    }
    let Some(open) = open_pos else {
        return JsonValue::Null;
    };

    let callee_text = src[scan_start..open].trim_end();
    let ident_start = callee_text
        .rfind(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .map(|p| p + 1)
        .unwrap_or(0);
    let callee_name = &callee_text[ident_start..];
    if callee_name.is_empty() {
        return JsonValue::Null;
    }
    let before_name = callee_text[..ident_start].trim_end();

    // 1. Member / namespace call: `<recv>.<callee_name>(`
    if let Some(recv_str) = before_name.strip_suffix('.') {
        let dot_offset = (scan_start + before_name.len().saturating_sub(1)) as u32;
        if let Some(recv) = resolve_dot_receiver(doc, fa, recv_str, dot_offset) {
            match recv {
                DotReceiver::StaticBuiltin(ns @ ("arm64" | "neon" | "x64" | "sse" | "avx2")) => {
                    if let Some(op) = AsmIntrinsic::from_ns_name(ns, callee_name) {
                        let meta = op.meta();
                        let params: Vec<String> = meta
                            .params
                            .iter()
                            .map(|&(pn, pt)| format!("{pn}: {}", pt.display_name()))
                            .collect();
                        return make_signature_help(
                            meta.format_sig(false),
                            Some(meta.format_markdown(false)),
                            &params,
                            commas,
                        );
                    }
                    if let Some(target) = AsmTarget::from_str(ns)
                        && let Some(sym) = doc.index.interner.lookup(callee_name)
                        && let Some(&afid) = doc.index.asm_by_target_name.get(&(target, sym))
                    {
                        let sig = &doc.index.fns[afid.0 as usize];
                        let params: Vec<String> = sig
                            .params
                            .iter()
                            .map(|p| {
                                format!(
                                    "{}{}: {}",
                                    format_param_mode(p.mode),
                                    doc.index.interner.resolve(p.name),
                                    format_type(&doc.index, None, p.ty)
                                )
                            })
                            .collect();
                        return make_signature_help(format_fn_sig(&doc.index, sig), None, &params, commas);
                    }
                }
                DotReceiver::ValueType(tid) => {
                    let typed = fa.map(|f| &f.typed);
                    let meta = match typed {
                        Some(tb) => tb.type_meta(&doc.index, tid),
                        None => doc.index.type_meta(tid),
                    };
                    match &meta.kind {
                        TypeKind::Cursor { elem, .. } if callee_name == "advance" => {
                            let et = format_type(&doc.index, typed, *elem);
                            return make_signature_help(
                                format!("fn Cursor[{et}].advance(n: u64)"),
                                Some("*(asm)* Advances cursor pointer by `n` elements and decrements `.remaining`.".to_string()),
                                &["n: u64".to_string()],
                                commas,
                            );
                        }
                        TypeKind::Slice { elem, is_mut } if callee_name == "cursor" => {
                            let et = format_type(&doc.index, typed, *elem);
                            let m = if *is_mut { "mut " } else { "" };
                            return make_signature_help(
                                format!("fn [{et}].cursor() -> {m}Cursor[{et}]"),
                                Some("*(asm)* Creates a statically verified memory cursor.".to_string()),
                                &[],
                                commas,
                            );
                        }
                        TypeKind::AsmVec(ir_ty) => {
                            if let Some(f) = fa
                                && let FnKind::Asm(target) = doc.index.fns[f.fid.0 as usize].kind
                                && let Some(recv_asm_ty) = AsmTy::from_ir_vec(*ir_ty)
                                && let Some(op) = AsmIntrinsic::find_ufcs_for_vec(target, recv_asm_ty, callee_name)
                            {
                                let imeta = op.meta();
                                let params: Vec<String> = imeta
                                    .params
                                    .iter()
                                    .skip(1)
                                    .map(|&(pn, pt)| format!("{pn}: {}", pt.display_name()))
                                    .collect();
                                return make_signature_help(
                                    imeta.format_sig(true),
                                    Some(imeta.format_markdown(true)),
                                    &params,
                                    commas,
                                );
                            }
                        }
                        _ => {}
                    }
                    if let Some(sym) = doc.index.interner.lookup(callee_name)
                        && let Some(mfid) = doc
                            .index
                            .get_method_fast(tid, sym)
                            .or_else(|| doc.index.fn_by_name.get(&sym).copied())
                    {
                        let sig = &doc.index.fns[mfid.0 as usize];
                        let params: Vec<String> = sig
                            .params
                            .iter()
                            .skip(1)
                            .map(|p| {
                                format!(
                                    "{}{}: {}",
                                    format_param_mode(p.mode),
                                    doc.index.interner.resolve(p.name),
                                    format_type(&doc.index, None, p.ty)
                                )
                            })
                            .collect();
                        return make_signature_help(format_fn_sig(&doc.index, sig), None, &params, commas);
                    }
                }
                _ => {}
            }
        }
    }

    // 2. Direct function call: `fn_name(`
    if let Some(sym) = doc.index.interner.lookup(callee_name)
        && let Some(&fid) = doc.index.fn_by_name.get(&sym)
    {
        let sig = &doc.index.fns[fid.0 as usize];
        let params: Vec<String> = sig
            .params
            .iter()
            .map(|p| {
                format!(
                    "{}{}: {}",
                    format_param_mode(p.mode),
                    doc.index.interner.resolve(p.name),
                    format_type(&doc.index, None, p.ty)
                )
            })
            .collect();
        return make_signature_help(format_fn_sig(&doc.index, sig), None, &params, commas);
    }

    JsonValue::Null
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
            TopItem::Vtable(vt) if vt.span.file == FileId(0) => {
                let range = f.span_to_lsp_range(src, vt.span);
                let mut children = array![];
                for m in &vt.members {
                    let (mname, mkind, msp) = match m {
                        crate::ast::VtableMember::Field { name, span, .. } => (*name, symbol_kind::FIELD, *span),
                        crate::ast::VtableMember::Method(ef) => (ef.name, symbol_kind::METHOD, ef.span),
                    };
                    let mr = f.span_to_lsp_range(src, msp);
                    let _ = children.push(object! {
                        name: index.interner.resolve(mname),
                        kind: mkind,
                        range: mr.clone(),
                        selectionRange: mr,
                    });
                }
                let _ = symbols.push(object! {
                    name: index.interner.resolve(vt.name),
                    kind: symbol_kind::INTERFACE,
                    range: range.clone(),
                    selectionRange: range,
                    children: children,
                });
            }
            TopItem::Objc(ob) if ob.span.file == FileId(0) => {
                let range = f.span_to_lsp_range(src, ob.span);
                let mut children = array![];
                for m in &ob.members {
                    let (mname, msp) = match m {
                        crate::ast::ObjcMember::ExternMethod(ef) => (ef.name, ef.span),
                        crate::ast::ObjcMember::Method(fh) => (fh.name, fh.header_span),
                    };
                    let mr = f.span_to_lsp_range(src, msp);
                    let _ = children.push(object! {
                        name: index.interner.resolve(mname),
                        kind: symbol_kind::METHOD,
                        range: mr.clone(),
                        selectionRange: mr,
                    });
                }
                let _ = symbols.push(object! {
                    name: index.interner.resolve(ob.name),
                    kind: symbol_kind::CLASS,
                    range: range.clone(),
                    selectionRange: range,
                    children: children,
                });
            }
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
            TopItem::ExternBlock(eb) if eb.span.file == FileId(0) => {
                for ef in &eb.fns {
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
    kind.is_keyword()
}

fn resolve_extern_fn_cursor<'a>(
    doc: &'a DocAnalysis,
    ef: &crate::ast::ExternFnDecl,
    offset: u32,
    word: &'a str,
    wsp: Span,
) -> Option<(CursorTarget<'a>, Span)> {
    for p in &ef.params {
        if let Some(t) = resolve_type_ref_cursor(doc, None, &p.ty, offset, word, wsp) {
            return Some(t);
        }
    }
    ef.ret_ty
        .as_ref()
        .and_then(|rt| resolve_type_ref_cursor(doc, None, rt, offset, word, wsp))
}

fn collect_extern_fn_type_spans(
    doc: &DocAnalysis,
    ef: &crate::ast::ExternFnDecl,
    dt: DocTarget<'_>,
    toks: &mut Tokens,
    diags: &mut DiagBag,
    out: &mut Vec<Span>,
) {
    for p in &ef.params {
        collect_spans_in_type_ref(doc, None, &p.ty, dt, toks, diags, out);
    }
    if let Some(rt) = &ef.ret_ty {
        collect_spans_in_type_ref(doc, None, rt, dt, toks, diags, out);
    }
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
            | TokKind::PercentEq
            | TokKind::PlusEqPercent
            | TokKind::MinusEqPercent
            | TokKind::StarEqPercent
            | TokKind::PlusEqPipe
            | TokKind::MinusEqPipe
            | TokKind::StarEqPipe
            | TokKind::AmpEq
            | TokKind::PipeEq
            | TokKind::CaretEq
            | TokKind::ShlEq
            | TokKind::ShrEq
            | TokKind::Arrow
            | TokKind::DotDot
            | TokKind::Question
    )
}

struct SemTokenEmitter<'a> {
    src: &'a str,
    line_starts: &'a [u32],
    line: usize,
    cur_byte: usize,
    cur_utf16: u32,
    prev_line: u32,
    prev_col: u32,
    data: JsonValue,
}

impl<'a> SemTokenEmitter<'a> {
    fn new(src: &'a str, line_starts: &'a [u32]) -> Self {
        Self {
            src,
            line_starts,
            line: 0,
            cur_byte: 0,
            cur_utf16: 0,
            prev_line: 0,
            prev_col: 0,
            data: array![],
        }
    }

    #[inline]
    fn advance_to(&mut self, byte_off: u32) -> (u32, u32) {
        let mut target = (byte_off as usize).min(self.src.len());
        while target > 0 && !self.src.is_char_boundary(target) {
            target -= 1;
        }
        if target < self.cur_byte {
            self.line = 0;
            self.cur_byte = 0;
            self.cur_utf16 = 0;
        }
        while self.line + 1 < self.line_starts.len()
            && (self.line_starts[self.line + 1] as usize) <= target
        {
            self.line += 1;
            self.cur_byte = self.line_starts[self.line] as usize;
            self.cur_utf16 = 0;
        }
        if target > self.cur_byte {
            let chunk = &self.src[self.cur_byte..target];
            if chunk.is_ascii() {
                self.cur_utf16 += chunk.len() as u32;
            } else {
                for ch in chunk.chars() {
                    self.cur_utf16 += ch.len_utf16() as u32;
                }
            }
            self.cur_byte = target;
        }
        (self.line as u32, self.cur_utf16)
    }

    #[inline]
    fn emit(&mut self, s: u32, e: u32, tt: u32, tm: u32) {
        if e <= s {
            return;
        }
        let (start_line, start_col) = self.advance_to(s);
        let (end_line, end_col) = self.advance_to(e);
        if end_line != start_line || end_col <= start_col {
            return;
        }
        let len = end_col - start_col;
        let delta_line = start_line.saturating_sub(self.prev_line);
        let delta_col = if delta_line == 0 {
            start_col.saturating_sub(self.prev_col)
        } else {
            start_col
        };
        let _ = self.data.push(delta_line);
        let _ = self.data.push(delta_col);
        let _ = self.data.push(len);
        let _ = self.data.push(tt);
        let _ = self.data.push(tm);
        self.prev_line = start_line;
        self.prev_col = start_col;
    }
}

fn get_semantic_tokens(doc: &DocAnalysis) -> JsonValue {
    let f = doc.active_file();
    let src = doc.active_src();
    let mut toks = Tokens::new();
    let mut diags = DiagBag::new();
    lex_slice(src, 0, src.len() as u32, FileId(0), 0, &mut toks, &mut diags);

    let mut emitter = SemTokenEmitter::new(src, &f.line_starts);
    let mut prev_sig_kind = TokKind::Newline;
    let mut in_attr_line = false;
    let mut attr_paren_depth = 0u32;
    let mut fn_cursor = 0usize;
    let n_toks = toks.len();

    for i in 0..n_toks {
        let kind = toks.kind(i);
        let start = toks.start(i);
        let end = toks.end(i);
        if matches!(kind, TokKind::Newline | TokKind::Eof) {
            in_attr_line = false;
            attr_paren_depth = 0;
        }
        if end <= start {
            continue;
        }
        let next_kind = if i + 1 < n_toks {
            toks.kind(i + 1)
        } else {
            TokKind::Eof
        };

        if kind == TokKind::At {
            in_attr_line = true;
            attr_paren_depth = 0;
        } else if in_attr_line {
            if kind == TokKind::Bang && prev_sig_kind == TokKind::At {
                // File-level `@!` attribute prefix: stay in `in_attr_line`.
            } else if kind == TokKind::LParen {
                attr_paren_depth += 1;
            } else if kind == TokKind::RParen {
                attr_paren_depth = attr_paren_depth.saturating_sub(1);
            } else if attr_paren_depth == 0
                && kind != TokKind::Comma
                && !((kind == TokKind::Ident || is_keyword_tok(kind))
                    && matches!(prev_sig_kind, TokKind::At | TokKind::Bang | TokKind::Comma))
            {
                in_attr_line = false;
            }
        }

        let classified: Option<(u32, u32)> = if prev_sig_kind == TokKind::Dot
            && (kind == TokKind::Ident || is_keyword_tok(kind))
        {
            if next_kind == TokKind::LParen {
                Some((ST_FUNCTION, 0))
            } else {
                Some((ST_PROPERTY, 0))
            }
        } else if in_attr_line
            && attr_paren_depth == 0
            && (kind == TokKind::Ident || is_keyword_tok(kind))
            && matches!(prev_sig_kind, TokKind::At | TokKind::Bang | TokKind::Comma)
        {
            Some((ST_KEYWORD, MOD_CONTROL_FLOW))
        } else if is_keyword_tok(kind) {
            let mods = if matches!(
                kind,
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
        } else if matches!(kind, TokKind::IntLit | TokKind::FloatLit) {
            Some((ST_NUMBER, 0))
        } else if matches!(kind, TokKind::StrLit | TokKind::CharLit | TokKind::ByteLit) {
            Some((ST_STRING, 0))
        } else if is_operator_tok(kind) {
            Some((ST_OPERATOR, 0))
        } else if kind == TokKind::Ident {
            while fn_cursor < doc.fn_analyses.len() {
                let sig = &doc.index.fns[doc.fn_analyses[fn_cursor].fid.0 as usize];
                let fn_end = sig.body_span.end.max(sig.header_span.end);
                if start > fn_end {
                    fn_cursor += 1;
                } else {
                    break;
                }
            }
            let cur_fa = if let Some(fa) = doc.fn_analyses.get(fn_cursor) {
                let sig = &doc.index.fns[fa.fid.0 as usize];
                let fn_start = sig.header_span.start.min(sig.body_span.start);
                let fn_end = sig.body_span.end.max(sig.header_span.end);
                if start >= fn_start && start <= fn_end {
                    Some(fa)
                } else {
                    None
                }
            } else {
                None
            };
            let word = &src[start as usize..end as usize];
            classify_ident_token(doc, cur_fa, word, prev_sig_kind, next_kind)
        } else {
            None
        };

        if !matches!(
            kind,
            TokKind::Newline | TokKind::Indent | TokKind::Dedent | TokKind::Eof
        ) {
            prev_sig_kind = kind;
        }

        let Some((token_type, token_mods)) = classified else {
            continue;
        };

        if matches!(kind, TokKind::StrLit | TokKind::CharLit | TokKind::ByteLit) {
            let slice = &src[start as usize..end as usize];
            if kind == TokKind::StrLit && slice.starts_with('r') {
                let mut line_start = start;
                for (off, b) in slice.bytes().enumerate() {
                    if b == b'\n' {
                        let line_end = start + off as u32;
                        emitter.emit(line_start, line_end, ST_STRING, 0);
                        line_start = line_end + 1;
                    }
                }
                emitter.emit(line_start, end, ST_STRING, 0);
            } else if slice.as_bytes().contains(&b'\\') {
                let bytes = slice.as_bytes();
                let mut seg_start = 0usize;
                let mut j = 1usize;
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
                            emitter.emit(
                                start + seg_start as u32,
                                start + j as u32,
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
                emitter.emit(start + seg_start as u32, end, ST_STRING, 0);
            } else {
                emitter.emit(start, end, ST_STRING, 0);
            }
            continue;
        }

        emitter.emit(start, end, token_type, token_mods);
    }

    object! { data: emitter.data }
}

fn classify_ident_token(
    doc: &DocAnalysis,
    cur_fa: Option<&FnAnalysis>,
    word: &str,
    prev_kind: TokKind,
    next_kind: TokKind,
) -> Option<(u32, u32)> {
    // Contextual declaration keywords (`flags`, `view`, `vtable`, `objc`) at line start.
    if cur_fa.is_none()
        && matches!(word, "flags" | "view" | "vtable" | "objc")
        && matches!(prev_kind, TokKind::Newline | TokKind::Dedent | TokKind::Eof)
        && next_kind == TokKind::Ident
    {
        return Some((ST_KEYWORD, 0));
    }
    // Declaration headers
    match prev_kind {
        TokKind::KwStruct => return Some((ST_STRUCT, 0)),
        TokKind::KwEnum => return Some((ST_TYPE, 0)),
        TokKind::KwFn | TokKind::KwKernel => {
            if next_kind == TokKind::Dot {
                return Some((ST_STRUCT, 0));
            }
            return Some((ST_FUNCTION, 0));
        }
        TokKind::KwAsm => return Some((ST_TYPE, 0)),
        TokKind::KwConst => return Some((ST_VARIABLE, MOD_READONLY | MOD_STATIC)),
        TokKind::Dot => {
            if next_kind == TokKind::LParen {
                return Some((ST_FUNCTION, 0));
            }
            return Some((ST_PROPERTY, 0));
        }
        _ => {}
    }
    if next_kind == TokKind::Dot && asm_namespace_doc(word).is_some() {
        return Some((ST_TYPE, 0));
    }

    // Check enclosing function locals & parameters.
    if let Some(fa) = cur_fa {
        for local in fa.typed.locals.iter().rev() {
            if fa.resolve_sym(&doc.index, local.name) == word {
                let kind = if local.is_param {
                    ST_PARAMETER
                } else {
                    ST_VARIABLE
                };
                return Some((kind, 0));
            }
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

    if is_builtin_type_name(word) {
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
        && !toks.is_empty()
        && toks.kind(0) == TokKind::Ident
        && toks.start(0) == 0
        && toks.end(0) as usize == s.len()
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

/// Returns the first (or last) `TokKind::Ident` matching `name` within `span`,
/// skipping lexing completely when `span` already matches `name` verbatim.
fn find_ident_span_scratch(
    src: &str,
    span: Span,
    name: &str,
    last: bool,
    toks: &mut Tokens,
    diags: &mut DiagBag,
) -> Option<Span> {
    let start = (span.start as usize).min(src.len());
    let end = (span.end as usize).min(src.len());
    if start >= end || name.is_empty() {
        return None;
    }
    if end - start == name.len() && &src[start..end] == name {
        return Some(Span::new(span.file, start as u32, end as u32));
    }
    toks.clear();
    diags.clear();
    lex_slice(src, start as u32, end as u32, span.file, 0, toks, diags);
    let mut found = None;
    for i in 0..toks.len() {
        let s = toks.start(i);
        let e = toks.end(i);
        if toks.kind(i) == TokKind::Ident && e > s && &src[s as usize..e as usize] == name {
            let sp = Span::new(span.file, s, e);
            if !last {
                return Some(sp);
            }
            found = Some(sp);
        }
    }
    found
}

fn find_ident_span(src: &str, span: Span, name: &str, last: bool) -> Option<Span> {
    let start = (span.start as usize).min(src.len());
    let end = (span.end as usize).min(src.len());
    if start >= end || name.is_empty() {
        return None;
    }
    if end - start == name.len() && &src[start..end] == name {
        return Some(Span::new(span.file, start as u32, end as u32));
    }
    let mut toks = Tokens::new();
    let mut diags = DiagBag::new();
    find_ident_span_scratch(src, span, name, last, &mut toks, &mut diags)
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

    let mut prefix_end = toks.len();
    for i in 0..toks.len() {
        if matches!(toks.kind(i), TokKind::LParen | TokKind::Colon) {
            prefix_end = i;
            break;
        }
    }

    let (range_start, range_end) = if want_owner || has_owner {
        let mut dot = None;
        for i in 0..prefix_end {
            if toks.kind(i) == TokKind::Dot {
                dot = Some(i);
                break;
            }
        }
        let dot = dot?;
        if want_owner {
            (0, dot)
        } else {
            (dot + 1, prefix_end)
        }
    } else {
        (0, prefix_end)
    };

    let mut found = None;
    for i in range_start..range_end {
        let s = toks.start(i);
        let e = toks.end(i);
        if toks.kind(i) == TokKind::Ident && e > s && &src[s as usize..e as usize] == name {
            let sp = Span::new(hdr_span.file, s, e);
            if !want_owner && has_owner {
                return Some(sp);
            }
            found = Some(sp);
        }
    }
    found
}

fn field_member_span_scratch(
    src: &str,
    expr_span: Span,
    recv_span: Span,
    member_name: &str,
    toks: &mut Tokens,
    diags: &mut DiagBag,
) -> Option<Span> {
    let search = Span::new(expr_span.file, recv_span.end.min(expr_span.end), expr_span.end);
    find_ident_span_scratch(src, search, member_name, true, toks, diags)
}

fn collect_local_uses(
    src: &str,
    fa: &FnAnalysis,
    lid: LocalId,
    name: &str,
    include_decl: bool,
    toks: &mut Tokens,
    diags: &mut DiagBag,
    out: &mut Vec<Span>,
) {
    if include_decl {
        if let Some(local) = fa.typed.locals.get(lid.0 as usize) {
            if let Some(sp) = find_ident_span_scratch(src, local.span, name, false, toks, diags) {
                out.push(sp);
            }
        }
    }
    for (ei, expr) in fa.ast.exprs.iter().enumerate() {
        if matches!(expr.kind, ExprKind::Ident(_))
            && fa.typed.expr_locals.get(ei) == Some(&Some(lid))
        {
            let s = (expr.span.start as usize).min(src.len());
            let e = (expr.span.end as usize).min(src.len());
            if e > s && &src[s..e] == name {
                out.push(expr.span);
            } else if let Some(sp) =
                find_ident_span_scratch(src, expr.span, name, false, toks, diags)
            {
                out.push(sp);
            }
        }
    }
}

fn resolve_rename_target(doc: &DocAnalysis, offset: u32) -> Option<(RenameTarget, Span)> {
    let (word, _, _) = word_at_offset(doc.active_src(), offset)?;
    if !is_valid_rename_ident(word) {
        return None;
    }
    let (target, span) = resolve_cursor_target(doc, offset)?;
    let rt = match target {
        CursorTarget::Function { fid, .. } => RenameTarget::from_fn(doc, fid)?,
        CursorTarget::HeaderParam {
            fid,
            param_idx,
            fa_idx,
        } => {
            let fa = &doc.fn_analyses[fa_idx?];
            if param_idx >= fa.typed.locals.len() {
                return None;
            }
            let pname = doc.index.interner.resolve(doc.index.fns[fid.0 as usize].params[param_idx].name);
            RenameTarget::Local {
                fid,
                lid: LocalId(param_idx as u32),
                name: pname.to_string(),
            }
        }
        CursorTarget::SetField {
            root_fn,
            field_name,
            ..
        } => RenameTarget::set_field(doc, root_fn, field_name)?,
        CursorTarget::Local { fa_idx, lid, .. } => {
            let fa = &doc.fn_analyses[fa_idx];
            let local = fa.typed.locals.get(lid.0 as usize)?;
            let lname = fa.resolve_sym(&doc.index, local.name);
            let sig = &doc.index.fns[fa.fid.0 as usize];
            if sig
                .set_fields
                .iter()
                .any(|sf| doc.index.interner.resolve(sf.name) == lname)
            {
                RenameTarget::set_field(doc, fa.fid, lname)?
            } else {
                RenameTarget::Local {
                    fid: fa.fid,
                    lid,
                    name: lname.to_string(),
                }
            }
        }
        CursorTarget::Type(tid) => RenameTarget::from_type(doc, tid)?,
        CursorTarget::StructField {
            struct_tid,
            field_name,
            ..
        } => RenameTarget::struct_field(doc, struct_tid, field_name)?,
        CursorTarget::EnumVariant {
            enum_ty,
            variant_name,
            ..
        } => RenameTarget::enum_variant(doc, enum_ty, variant_name)?,
        CursorTarget::FlagVariant {
            flag_ty,
            variant_name,
            ..
        } => RenameTarget::flag_variant(doc, flag_ty, variant_name)?,
        CursorTarget::Const { sym, name } => {
            let csp = *doc.const_spans.get(&sym)?;
            let f = doc.file_for(csp.file)?;
            RenameTarget::Const {
                def_uri: f.uri.clone(),
                name: name.to_string(),
            }
        }
        _ => return None,
    };
    Some((rt, span))
}

fn analyze_file_bodies(doc: &DocAnalysis, file_id: FileId, filter_name: &str) -> Vec<FnAnalysis> {
    let mut out = Vec::new();
    let mut toks = Tokens::new();
    let mut p_scratch = ParserScratch::default();
    let mut s_scratch = SemaScratch::default();
    let mut local_interner = LocalInterner::new(&doc.index.interner);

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
        local_interner.clear();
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
        let local_syms = LocalSymTable::from_local_interner(&local_interner);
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
    toks: &mut Tokens,
    diags: &mut DiagBag,
    out: &mut Vec<Span>,
) {
    let resolve = |sym: SymId| -> &str {
        match fa {
            Some(f) => f.resolve_sym(&doc.index, sym),
            None => doc.index.interner.resolve(sym),
        }
    };
    match dt {
        DocTarget::Type { name, .. } => match &tr.kind {
            TypeRefKind::Named(sym) | TypeRefKind::Generic(sym, _) if resolve(*sym) == name => {
                if let Some(sp) =
                    find_ident_span_scratch(&doc.combined_src, tr.span, name, false, toks, diags)
                {
                    out.push(sp);
                }
            }
            TypeRefKind::Qualified(_, sym) if resolve(*sym) == name => {
                if let Some(sp) =
                    find_ident_span_scratch(&doc.combined_src, tr.span, name, true, toks, diags)
                {
                    out.push(sp);
                }
            }
            _ => {}
        },
        DocTarget::Const { name, .. } => {
            if let TypeRefKind::Array(_, ArrayLen::Const(sym)) = &tr.kind {
                if resolve(*sym) == name {
                    if let Some(sp) =
                        find_ident_span_scratch(&doc.combined_src, tr.span, name, true, toks, diags)
                    {
                        out.push(sp);
                    }
                }
            }
        }
        _ => {}
    }
    match &tr.kind {
        TypeRefKind::Generic(_, args) => {
            for a in args.iter() {
                collect_spans_in_type_ref(doc, fa, a, dt, toks, diags, out);
            }
        }
        TypeRefKind::Slice(inner)
        | TypeRefKind::MutSlice(inner)
        | TypeRefKind::MutPtr(inner)
        | TypeRefKind::Array(inner, _) => {
            collect_spans_in_type_ref(doc, fa, inner, dt, toks, diags, out);
        }
        TypeRefKind::Tuple(elems) => {
            for e in elems.iter() {
                collect_spans_in_type_ref(doc, fa, e, dt, toks, diags, out);
            }
        }
        TypeRefKind::FnPtr(fp) => {
            for (_, p) in &fp.params {
                collect_spans_in_type_ref(doc, fa, p, dt, toks, diags, out);
            }
            if let Some(r) = &fp.ret {
                collect_spans_in_type_ref(doc, fa, r, dt, toks, diags, out);
            }
        }
        TypeRefKind::Named(_) | TypeRefKind::Qualified(_, _) | TypeRefKind::ConstInt(_) => {}
    }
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
    let mut toks = Tokens::new();
    let mut diags = DiagBag::new();

    if let DocTarget::Local { fid, lid, name } = dt {
        if file_id == FileId(0) {
            if let Some(fa) = fn_analyses.iter().find(|f| f.fid == fid) {
                collect_local_uses(src, fa, lid, name, include_decl, &mut toks, &mut diags, &mut out);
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
                        collect_spans_in_type_ref(doc, None, &p.ty, dt, &mut toks, &mut diags, &mut out);
                    }
                    if let Some(rt) = &hdr.ret_ty {
                        collect_spans_in_type_ref(doc, None, rt, dt, &mut toks, &mut diags, &mut out);
                    }
                }
                DocTarget::Const { .. } => {
                    for p in &hdr.params {
                        collect_spans_in_type_ref(doc, None, &p.ty, dt, &mut toks, &mut diags, &mut out);
                    }
                    if let Some(rt) = &hdr.ret_ty {
                        collect_spans_in_type_ref(doc, None, rt, dt, &mut toks, &mut diags, &mut out);
                    }
                }
                _ => {}
            },
            TopItem::ExternBlock(eb) if eb.span.file == file_id => {
                for ef in &eb.fns {
                    match dt {
                        DocTarget::Function { fid, has_owner: false, name }
                            if include_decl && doc.index.fns[fid.0 as usize].header_span == ef.span =>
                        {
                            if let Some(nsp) = fn_header_ident_span(src, ef.span, name, false, false) {
                                out.push(nsp);
                            }
                        }
                        DocTarget::Type { .. } | DocTarget::Const { .. } => {
                            collect_extern_fn_type_spans(doc, ef, dt, &mut toks, &mut diags, &mut out);
                        }
                        _ => {}
                    }
                }
            }
            TopItem::Vtable(vt) if vt.span.file == file_id => {
                if let DocTarget::Type { tid, name } = dt {
                    if include_decl && type_decl_matches(vt.name, tid) {
                        if let Some(sp) = decl_header_ident_span(src, vt.span, name) {
                            out.push(sp);
                        }
                    }
                    for m in &vt.members {
                        match m {
                            crate::ast::VtableMember::Field { ty, .. } => {
                                collect_spans_in_type_ref(doc, None, ty, dt, &mut toks, &mut diags, &mut out);
                            }
                            crate::ast::VtableMember::Method(ef) => {
                                collect_extern_fn_type_spans(doc, ef, dt, &mut toks, &mut diags, &mut out);
                            }
                        }
                    }
                }
            }
            TopItem::Objc(ob) if ob.span.file == file_id => {
                if let DocTarget::Type { tid, name } = dt {
                    if include_decl && type_decl_matches(ob.name, tid) {
                        if let Some(sp) = decl_header_ident_span(src, ob.span, name) {
                            out.push(sp);
                        }
                    }
                    for m in &ob.members {
                        match m {
                            crate::ast::ObjcMember::ExternMethod(ef) => {
                                collect_extern_fn_type_spans(doc, ef, dt, &mut toks, &mut diags, &mut out);
                            }
                            crate::ast::ObjcMember::Method(fh) => {
                                for p in &fh.params {
                                    collect_spans_in_type_ref(doc, None, &p.ty, dt, &mut toks, &mut diags, &mut out);
                                }
                                if let Some(rt) = &fh.ret_ty {
                                    collect_spans_in_type_ref(doc, None, rt, dt, &mut toks, &mut diags, &mut out);
                                }
                            }
                        }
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
                        collect_spans_in_type_ref(doc, None, &f.ty, dt, &mut toks, &mut diags, &mut out);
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
                                    if let Some(sp) = find_ident_span_scratch(src, attr.span, name, true, &mut toks, &mut diags) {
                                        out.push(sp);
                                    }
                                }
                            }
                        }
                    }
                }
                DocTarget::Const { .. } => {
                    for f in &s.fields {
                        collect_spans_in_type_ref(doc, None, &f.ty, dt, &mut toks, &mut diags, &mut out);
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
                            collect_spans_in_type_ref(doc, None, pt, dt, &mut toks, &mut diags, &mut out);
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
                            collect_spans_in_type_ref(doc, None, pt, dt, &mut toks, &mut diags, &mut out);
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
                    collect_spans_in_type_ref(doc, None, &d.underlying, dt, &mut toks, &mut diags, &mut out);
                }
                DocTarget::Const { .. } => {
                    collect_spans_in_type_ref(doc, None, &d.underlying, dt, &mut toks, &mut diags, &mut out);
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
                        collect_spans_in_type_ref(doc, None, ty, dt, &mut toks, &mut diags, &mut out);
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
                    collect_spans_in_type_ref(doc, Some(fa), tr, dt, &mut toks, &mut diags, &mut out);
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
                    collect_local_uses(src, fa, LocalId(li as u32), field_name, include_decl, &mut toks, &mut diags, &mut out);
                }
            }
            _ => {}
        }

        // Patterns
        if matches!(dt, DocTarget::Type { .. } | DocTarget::EnumVariant { .. }) {
            for pat in &fa.ast.pats {
                let (ty_sym, var_sym) = match &pat.kind {
                    PatKind::Qualified(ty_sym, var_sym) => (*ty_sym, *var_sym),
                    PatKind::Call(cidx) => match fa.ast.pat_calls[*cidx as usize] {
                        (ty_sym, Some(var_sym), _) => (ty_sym, var_sym),
                        _ => continue,
                    },
                    _ => continue,
                };
                let tname = fa.resolve_sym(&doc.index, ty_sym);
                let pat_tid = doc
                    .index
                    .interner
                    .lookup(tname)
                    .and_then(|s| doc.index.type_by_name.get(&s).copied());
                match dt {
                    DocTarget::Type { tid, name } if pat_tid == Some(tid) => {
                        if let Some(sp) = find_ident_span_scratch(src, pat.span, name, false, &mut toks, &mut diags) {
                            out.push(sp);
                        }
                    }
                    DocTarget::EnumVariant { tid, variant_name }
                        if pat_tid == Some(tid)
                            && fa.resolve_sym(&doc.index, var_sym) == variant_name =>
                    {
                        let after_ty = (pat.span.start + tname.len() as u32).min(pat.span.end);
                        let search = Span::new(pat.span.file, after_ty, pat.span.end);
                        if let Some(sp) = find_ident_span_scratch(src, search, variant_name, false, &mut toks, &mut diags) {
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
                                ExprKind::Field(recv, _) => field_member_span_scratch(
                                    src,
                                    callee_expr.span,
                                    fa.ast.exprs[recv.0 as usize].span,
                                    name,
                                    &mut toks,
                                    &mut diags,
                                ),
                                _ => find_ident_span_scratch(src, callee_expr.span, name, false, &mut toks, &mut diags),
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
                                ExprKind::Field(recv, _) => field_member_span_scratch(
                                    src,
                                    callee_expr.span,
                                    fa.ast.exprs[recv.0 as usize].span,
                                    name,
                                    &mut toks,
                                    &mut diags,
                                ),
                                _ => find_ident_span_scratch(src, callee_expr.span, name, false, &mut toks, &mut diags),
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
                                    if let Some(sp) = field_member_span_scratch(
                                        src,
                                        callee_expr.span,
                                        fa.ast.exprs[recv.0 as usize].span,
                                        field_name,
                                        &mut toks,
                                        &mut diags,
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
                                ExprKind::Field(recv, _) => field_member_span_scratch(
                                    src,
                                    callee_expr.span,
                                    fa.ast.exprs[recv.0 as usize].span,
                                    name,
                                    &mut toks,
                                    &mut diags,
                                ),
                                _ => find_ident_span_scratch(src, callee_expr.span, name, false, &mut toks, &mut diags),
                            };
                            if let Some(sp) = sp {
                                out.push(sp);
                            }
                        }
                        (DocTarget::Type { tid, name }, ResolvedCall::EnumInit { enum_ty, .. })
                            if enum_ty == tid =>
                        {
                            if let ExprKind::Field(recv, _) = callee_expr.kind {
                                if let Some(sp) = find_ident_span_scratch(
                                    src,
                                    fa.ast.exprs[recv.0 as usize].span,
                                    name,
                                    true,
                                    &mut toks,
                                    &mut diags,
                                ) {
                                    out.push(sp);
                                }
                            }
                        }
                        (DocTarget::Type { tid, name }, ResolvedCall::DirectFn(f))
                            if doc.index.fns[f.0 as usize].owner_type == Some(tid) =>
                        {
                            if let ExprKind::Field(recv, _) = callee_expr.kind {
                                if let Some(sp) = find_ident_span_scratch(
                                    src,
                                    fa.ast.exprs[recv.0 as usize].span,
                                    name,
                                    true,
                                    &mut toks,
                                    &mut diags,
                                ) {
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
                                    if let Some(sp) = find_ident_span_scratch(src, search, field_name, false, &mut toks, &mut diags) {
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
                                    if let Some(sp) = field_member_span_scratch(
                                        src,
                                        callee_expr.span,
                                        fa.ast.exprs[recv.0 as usize].span,
                                        variant_name,
                                        &mut toks,
                                        &mut diags,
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
                            if let Some(sp) = field_member_span_scratch(src, expr.span, recv_span, field_name, &mut toks, &mut diags) {
                                out.push(sp);
                            }
                        }
                        (DocTarget::StructField { tid, field_name }, ResolvedField::TableCol { tbl_ty, .. })
                            if fname == field_name =>
                        {
                            if let TypeKind::Table(tm) = &fa.typed.type_meta(&doc.index, tbl_ty).kind {
                                if tm.row_ty == tid {
                                    if let Some(sp) = field_member_span_scratch(src, expr.span, recv_span, field_name, &mut toks, &mut diags) {
                                        out.push(sp);
                                    }
                                }
                            }
                        }
                        (
                            DocTarget::EnumVariant { tid, variant_name },
                            ResolvedField::EnumUnitVariant { enum_ty, .. },
                        ) if enum_ty == tid && fname == variant_name => {
                            if let Some(sp) = field_member_span_scratch(src, expr.span, recv_span, variant_name, &mut toks, &mut diags) {
                                out.push(sp);
                            }
                        }
                        (
                            DocTarget::FlagVariant { tid, variant_name },
                            ResolvedField::FlagVariant { flag_ty, .. },
                        ) if flag_ty == tid && fname == variant_name => {
                            if let Some(sp) = field_member_span_scratch(src, expr.span, recv_span, variant_name, &mut toks, &mut diags) {
                                out.push(sp);
                            }
                        }
                        (
                            DocTarget::Type { tid, name },
                            ResolvedField::EnumUnitVariant { enum_ty: t, .. }
                            | ResolvedField::FlagVariant { flag_ty: t, .. },
                        ) if t == tid => {
                            if let Some(sp) = find_ident_span_scratch(src, recv_span, name, true, &mut toks, &mut diags) {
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
                            && fa.typed.expr_consts.contains_key(&(ei as u32))
                        {
                            let s = (expr.span.start as usize).min(src.len());
                            let e = (expr.span.end as usize).min(src.len());
                            if e > s && &src[s..e] == name {
                                out.push(expr.span);
                            } else if let Some(sp) = find_ident_span_scratch(src, expr.span, name, false, &mut toks, &mut diags) {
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

#[cfg(windows)]
fn paths_match(a: &Path, b: &Path) -> bool {
    let sa = a.to_string_lossy();
    let sb = b.to_string_lossy();
    if sa.len() != sb.len() {
        return false;
    }
    sa.bytes().zip(sb.bytes()).all(|(x, y)| {
        let nx = if x == b'/' { b'\\' } else { x.to_ascii_lowercase() };
        let ny = if y == b'/' { b'\\' } else { y.to_ascii_lowercase() };
        nx == ny
    })
}

#[cfg(not(windows))]
fn paths_match(a: &Path, b: &Path) -> bool {
    a == b
}

pub struct LspServer<R = io::BufReader<io::Stdin>, W = io::Stdout> {
    transport: Transport<R, W>,
    documents: FxHashMap<String, String>,
    cache: FxHashMap<String, DocAnalysis>,
    std_file_cache: FxHashMap<PathBuf, String>,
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
            std_file_cache: FxHashMap::default(),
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
            std_file_cache: FxHashMap::default(),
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
        let prev_had_main = self
            .documents
            .get(uri)
            .is_some_and(|old| old.contains("fn main"));
        let now_has_main = text.contains("fn main");
        let is_new = !self.documents.contains_key(uri);
        self.documents.insert(uri.to_string(), text);
        self.invalidate_caches_for_uri(uri, is_new || prev_had_main != now_has_main);
        true
    }

    fn invalidate_caches_for_uri(&mut self, uri: &str, invalidate_same_dir: bool) {
        let target_path = uri_to_path(uri);
        let changed_dir = if invalidate_same_dir {
            target_path.as_ref().and_then(|p| p.parent().map(|d| d.to_path_buf()))
        } else {
            None
        };
        self.cache.retain(|cached_uri, doc| {
            if cached_uri == uri {
                return false;
            }
            if doc.files.iter().any(|f| {
                f.uri == uri
                    || target_path.as_deref().is_some_and(|tp| {
                        uri_to_path(&f.uri)
                            .as_deref()
                            .is_some_and(|fp| paths_match(fp, tp))
                    })
            }) {
                return false;
            }
            if let Some(ref dir) = changed_dir {
                if uri_to_path(cached_uri)
                    .and_then(|p| p.parent().map(|d| d.to_path_buf()))
                    .as_deref()
                    .is_some_and(|cd| paths_match(cd, dir))
                {
                    return false;
                }
            }
            true
        });
        self.fn_reports.retain(|(u, _), _| self.cache.contains_key(u));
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
                Some(&mut self.std_file_cache),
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
            hover_target_needs_report(doc, offset)
        };
        if let Some(fid) = fid_opt {
            self.ensure_fn_report(uri, fid);
        }
        let Some(doc) = self.cache.get(uri) else {
            return JsonValue::Null;
        };
        let rep = fid_opt.and_then(|fid| {
            let key = (uri.to_string(), fid.0);
            self.fn_reports.get(&key).and_then(|o| o.as_ref())
        });
        get_hover(doc, rep, opts, line, ch)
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
                    .find(|fa| qualified_fn_name(&doc.index, &doc.index.fns[fa.fid.0 as usize]) == name)
                    .or_else(|| {
                        doc.fn_analyses.iter().find(|fa| {
                            doc.index
                                .interner
                                .resolve(doc.index.fns[fa.fid.0 as usize].name)
                                == name
                        })
                    })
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
        let opts = inspect_opts_for_kind(opts, doc.index.fns[fid.0 as usize].kind);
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
                                documentHighlightProvider: true,
                                hoverProvider: true,
                                renameProvider: {
                                    prepareProvider: true,
                                },
                                completionProvider: {
                                    triggerCharacters: [".", ":", " ", "@"],
                                },
                                signatureHelpProvider: {
                                    triggerCharacters: ["(", ","],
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
                        self.invalidate_caches_for_uri(uri, true);
                        if let Some(p) = uri_to_path(uri) {
                            self.std_file_cache.retain(|k, _| !paths_match(k, &p));
                        }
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
                "textDocument/documentHighlight" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let line = msg["params"]["position"]["line"].as_u32().unwrap_or(0);
                            let ch = msg["params"]["position"]["character"]
                                .as_u32()
                                .unwrap_or(0);
                            self.handle_document_highlight(uri, line, ch)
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
                "textDocument/signatureHelp" => {
                    let result = match msg["params"]["textDocument"]["uri"].as_str() {
                        Some(uri) => {
                            let line = msg["params"]["position"]["line"].as_u32().unwrap_or(0);
                            let ch = msg["params"]["position"]["character"]
                                .as_u32()
                                .unwrap_or(0);
                            self.ensure_analysis(uri)
                                .map(|doc| get_signature_help(doc, line, ch))
                                .unwrap_or(JsonValue::Null)
                        }
                        None => JsonValue::Null,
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
                        Some(&mut self.std_file_cache),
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

    fn handle_document_highlight(&mut self, uri: &str, line: u32, ch: u32) -> JsonValue {
        let Some(doc) = self.ensure_analysis(uri) else {
            return JsonValue::Null;
        };
        let active = doc.active_file();
        let offset = active.lsp_to_offset(&doc.combined_src, line, ch);
        let Some((target, _)) = resolve_rename_target(doc, offset) else {
            return JsonValue::Null;
        };
        let spans =
            collect_rename_spans_in_file(doc, &target, FileId(0), &doc.fn_analyses, true);
        let mut all: Vec<(u32, u32)> = spans
            .full
            .into_iter()
            .chain(spans.ufcs)
            .filter(|s| s.file == FileId(0))
            .map(|s| (s.start, s.end))
            .collect();
        all.sort_unstable();
        all.dedup();
        let mut highlights = array![];
        for (start, end) in all {
            let (sl, sc) = active.offset_to_lsp(&doc.combined_src, start);
            let (el, ec) = active.offset_to_lsp(&doc.combined_src, end);
            let _ = highlights.push(object! {
                range: {
                    start: { line: sl, character: sc },
                    end: { line: el, character: ec },
                },
                kind: 2,
            });
        }
        highlights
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
    fn lsp_inspect_asm_kernel_disambiguation() {
        let src_v1 = "\
kernel single_number(nums: [u32]) -> u32:
    mut total: u32 = 0
    loop n in nums:
        total ^= n
    return total

@requires(no_calls, no_checks, no_spills)
asm arm64.single_number(nums: [u32]) -> u32:
    mut acc = neon.dup_u32(0)
    mut cur = nums.cursor()
    loop cur.remaining >= 4:
        a = neon.ld1_u32(cur, 0)
        acc = neon.xor_u32(acc, a)
        cur.advance(4)
    mut res: u32 = neon.lane_u32(acc, 0) ^ neon.lane_u32(acc, 1) ^ neon.lane_u32(acc, 2) ^ neon.lane_u32(acc, 3)
    loop cur.remaining >= 1:
        res ^= arm64.ldr_u32(cur, 0)
        cur.advance(1)
    return res
";
        let src_v2 = src_v1.replace("loop cur.remaining >= 4:", "if cur.remaining >= 4:");
        let uri = "file:///tmp/inspect_asm_kernel_test.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src_v1 } },
            },
            object! {
                jsonrpc: "2.0",
                method: "neolang/setInspectTarget",
                params: { target: "x86_64-avx2", profile: "native-debug" },
            },
            // Inspect by position inside `asm arm64.single_number`
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "neolang/inspectFunction",
                params: { textDocument: { uri: uri }, position: { line: 10, character: 8 } },
            },
            // Inspect by qualified fnName (simulating edit refresh on the asm specialization)
            object! {
                jsonrpc: "2.0",
                id: 3,
                method: "neolang/inspectFunction",
                params: { textDocument: { uri: uri }, fnName: "arm64.single_number" },
            },
            // Inspect scalar kernel by bare fnName
            object! {
                jsonrpc: "2.0",
                id: 4,
                method: "neolang/inspectFunction",
                params: { textDocument: { uri: uri }, fnName: "single_number" },
            },
            // Perf lenses should emit distinct fnNames for kernel vs asm specialization
            object! {
                jsonrpc: "2.0",
                id: 5,
                method: "neolang/perfMarkers",
                params: { textDocument: { uri: uri } },
            },
            // Edit `asm arm64.single_number` (`loop` -> `if`) and re-inspect by fnName
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didChange",
                params: {
                    textDocument: { uri: uri, version: 2 },
                    contentChanges: [{ text: src_v2.as_str() }],
                },
            },
            object! {
                jsonrpc: "2.0",
                id: 6,
                method: "neolang/inspectFunction",
                params: { textDocument: { uri: uri }, fnName: "arm64.single_number" },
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
        assert_eq!(r2["name"].as_str(), Some("arm64.single_number"));
        assert_eq!(r2["target"].as_str(), Some("aarch64 neon"));
        assert_eq!(r2["vecWidth"].as_u32(), Some(32));
        assert!(r2["simdInsns"].as_u32().unwrap_or(0) > 0);

        let r3 = &by_id(3)["result"];
        assert_eq!(r3["name"].as_str(), Some("arm64.single_number"));
        assert_eq!(r3["insns"].dump(), r2["insns"].dump());

        let r4 = &by_id(4)["result"];
        assert_eq!(r4["name"].as_str(), Some("single_number"));
        assert_eq!(r4["target"].as_str(), Some("x86-64 avx2"));
        assert_ne!(r4["insns"].dump(), r3["insns"].dump());

        let r5 = &by_id(5)["result"];
        let lens_names: Vec<&str> = r5["lenses"]
            .members()
            .filter_map(|l| l["fnName"].as_str())
            .collect();
        assert!(lens_names.contains(&"single_number"), "lenses: {lens_names:?}");
        assert!(lens_names.contains(&"arm64.single_number"), "lenses: {lens_names:?}");

        let r6 = &by_id(6)["result"];
        assert_eq!(r6["name"].as_str(), Some("arm64.single_number"));
        assert_ne!(
            r6["insns"].dump(),
            r3["insns"].dump(),
            "editing `asm arm64.single_number` should update its inspected assembly"
        );
    }

    #[test]
    fn lsp_shadowing_diagnostic_and_document_highlight() {
        let src = "\
kernel dot_product(a: [f32], b: [f32]) -> f32:
    return 0.0

asm arm64.dot_product(a: [f32], b: [f32]) -> f32:
    mut ca = a.cursor()
    loop ca.remaining >= 4:
        a = neon.dup_f32(0.0)
        ca.advance(4)
    return 0.0
";
        let uri = "file:///tmp/shadow_and_highlight.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src } },
            },
            // Highlight `a` on line 6 (`a = neon.dup_f32(0.0)`)
            object! {
                jsonrpc: "2.0",
                id: 2,
                method: "textDocument/documentHighlight",
                params: { textDocument: { uri: uri }, position: { line: 6, character: 8 } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        // 1. Check capability
        let init = responses.iter().find(|r| r["id"].as_i32() == Some(1)).unwrap();
        assert_eq!(
            init["result"]["capabilities"]["documentHighlightProvider"],
            JsonValue::Boolean(true)
        );

        // 2. Check diagnostic: single crisp `stmt.var.immutable` on just `a` (no spurious borrow/type cascades)
        let diag_notif = responses
            .iter()
            .find(|r| r["method"].as_str() == Some("textDocument/publishDiagnostics"))
            .expect("publishDiagnostics");
        let diags = &diag_notif["params"]["diagnostics"];
        assert_eq!(diags.len(), 1, "expected 1 clean diagnostic, got: {}", diags.dump());
        let d0 = &diags[0];
        assert_eq!(d0["code"].as_str(), Some("stmt.var.immutable"));
        assert_eq!(d0["range"]["start"]["line"].as_u32(), Some(6));
        assert_eq!(d0["range"]["start"]["character"].as_u32(), Some(8));
        assert_eq!(d0["range"]["end"]["character"].as_u32(), Some(9));
        assert!(
            d0["message"].as_str().unwrap_or("").contains("immutable binding `a`"),
            "unexpected message: {}",
            d0["message"]
        );
        assert_eq!(d0["relatedInformation"].len(), 1);
        assert_eq!(
            d0["relatedInformation"][0]["location"]["range"]["start"]["line"].as_u32(),
            Some(3)
        );

        // 3. Check documentHighlight: highlights param `a` (line 3), `a.cursor()` (line 4), and `a = ...` (line 6)
        let hl = &responses
            .iter()
            .find(|r| r["id"].as_i32() == Some(2))
            .expect("highlight response")["result"];
        let lines: Vec<u32> = hl
            .members()
            .filter_map(|h| h["range"]["start"]["line"].as_u32())
            .collect();
        assert_eq!(lines, vec![3, 4, 6], "highlights: {}", hl.dump());
    }

    #[test]
    fn lsp_related_info_for_asm_and_parallel_diagnostics() {
        let src = "\
kernel foo(a: [u32], b: u32) -> u32:
    return b

asm arm64.foo(a: [u32]) -> u32:
    return 0

kernel oob(a: [u32]) -> u32:
    return 0

asm arm64.oob(a: [u32]) -> u32:
    mut cur = a.cursor()
    loop cur.remaining >= 2:
        _ = neon.ld1_u32(cur, 0)
        cur.advance(2)
    return 0

fn bad_par():
    mut x: i32 = 0
    parallel:
        x = 1
        x = 2
";
        let uri = "file:///tmp/related_info_test.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, languageId: "neolang", version: 1, text: src } },
            },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        let diag_notif = responses
            .iter()
            .find(|r| r["method"].as_str() == Some("textDocument/publishDiagnostics"))
            .expect("publishDiagnostics");
        let diags = &diag_notif["params"]["diagnostics"];

        let sig_d = diags
            .members()
            .find(|d| d["code"].as_str() == Some("asm.sig.mismatch"))
            .expect("asm.sig.mismatch");
        assert_eq!(
            sig_d["relatedInformation"][0]["location"]["range"]["start"]["line"].as_u32(),
            Some(0),
            "asm.sig.mismatch should point to kernel foo on line 0"
        );

        let oob_d = diags
            .members()
            .find(|d| d["code"].as_str() == Some("asm.safety"))
            .expect("asm.safety");
        assert_eq!(
            oob_d["relatedInformation"][0]["location"]["range"]["start"]["line"].as_u32(),
            Some(11),
            "asm.safety OOB should point to enclosing guard on line 11"
        );

        let par_d = diags
            .members()
            .find(|d| d["code"].as_str() == Some("conc.parallel.safety"))
            .expect("conc.parallel.safety");
        assert_eq!(
            par_d["relatedInformation"][0]["location"]["range"]["start"]["line"].as_u32(),
            Some(19),
            "conc.parallel.safety should point to earlier conflicting branch on line 19"
        );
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

    #[test]
    fn lsp_asm_cursor_vec_and_intrinsic_completions_hover_and_signature_help() {
        let src = "\
kernel single_number(nums: [u32]) -> u32:
    mut total: u32 = 0
    _ = nums.
    return total

asm arm64.single_number(nums: [u32]) -> u32:
    mut acc = neon.dup_u32(0)
    mut cur = nums.cursor()
    _ = nums.
    _ = cur.
    _ = cur.adv
    _ = acc.
    _ = neon.
    _ = neon.xor
    _ = avx2.
    loop cur.remaining >= 4:
        v = neon.ld1_u32(cur, 0)
        acc = neon.xor_u32(acc, v)
        acc = acc.xor_u32(v)
        cur.advance(4)
    _ = neon.ld1_u32(
    _ = neon.xor_u32(acc, 
    _ = acc.xor_u32(
    _ = cur.advance(
    return acc.lane_u32(0)

asm avx2.single_number(nums: [u32]) -> u32:
    _ = avx2.vp
    _ = sse.px
    return 0
";
        let uri = "file:///tmp/neoc_lsp_test/asm_complete.neo";
        let responses = run_session(&[
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! {
                jsonrpc: "2.0",
                method: "textDocument/didOpen",
                params: { textDocument: { uri: uri, text: src } },
            },
            // id 2: `nums.` in kernel (regular/non-asm) -> line 2, col 13
            object! { jsonrpc: "2.0", id: 2, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 2, character: 13 } } },
            // id 3: `nums.` in asm arm64 -> line 8, col 13
            object! { jsonrpc: "2.0", id: 3, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 8, character: 13 } } },
            // id 4: `cur.` -> line 9, col 12
            object! { jsonrpc: "2.0", id: 4, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 9, character: 12 } } },
            // id 5: `cur.adv` -> line 10, col 15
            object! { jsonrpc: "2.0", id: 5, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 10, character: 15 } } },
            // id 6: `acc.` -> line 11, col 12
            object! { jsonrpc: "2.0", id: 6, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 11, character: 12 } } },
            // id 7: `neon.` -> line 12, col 13
            object! { jsonrpc: "2.0", id: 7, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 12, character: 13 } } },
            // id 8: `neon.xor` -> line 13, col 16
            object! { jsonrpc: "2.0", id: 8, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 13, character: 16 } } },
            // id 9: `avx2.` inside asm arm64 -> line 14, col 13 (no avx2 intrinsics on arm64)
            object! { jsonrpc: "2.0", id: 9, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 14, character: 13 } } },
            // id 10: hover on `neon.xor_u32` (line 17, col 21)
            object! { jsonrpc: "2.0", id: 10, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 17, character: 21 } } },
            // id 11: hover on `neon` namespace (line 17, col 16)
            object! { jsonrpc: "2.0", id: 11, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 17, character: 16 } } },
            // id 12: hover on `acc` local (line 17, col 27)
            object! { jsonrpc: "2.0", id: 12, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 17, character: 27 } } },
            // id 13: hover on `neon.ld1_u32` (line 16, col 19)
            object! { jsonrpc: "2.0", id: 13, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 16, character: 19 } } },
            // id 14: hover on UFCS `acc.xor_u32` (line 18, col 20)
            object! { jsonrpc: "2.0", id: 14, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 18, character: 20 } } },
            // id 15: signatureHelp on `neon.ld1_u32(` (line 20, col 21)
            object! { jsonrpc: "2.0", id: 15, method: "textDocument/signatureHelp", params: { textDocument: { uri: uri }, position: { line: 20, character: 21 } } },
            // id 16: signatureHelp on `neon.xor_u32(acc, ` (line 21, col 26)
            object! { jsonrpc: "2.0", id: 16, method: "textDocument/signatureHelp", params: { textDocument: { uri: uri }, position: { line: 21, character: 26 } } },
            // id 17: signatureHelp on `acc.xor_u32(` (line 22, col 20)
            object! { jsonrpc: "2.0", id: 17, method: "textDocument/signatureHelp", params: { textDocument: { uri: uri }, position: { line: 22, character: 20 } } },
            // id 18: signatureHelp on `cur.advance(` (line 23, col 20)
            object! { jsonrpc: "2.0", id: 18, method: "textDocument/signatureHelp", params: { textDocument: { uri: uri }, position: { line: 23, character: 20 } } },
            // id 19: `avx2.vp` inside asm avx2 (line 27, col 15)
            object! { jsonrpc: "2.0", id: 19, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 27, character: 15 } } },
            // id 20: `sse.px` inside asm avx2 (line 28, col 14)
            object! { jsonrpc: "2.0", id: 20, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 28, character: 14 } } },
            object! { jsonrpc: "2.0", method: "exit" },
        ]);

        let by_id = |id: u32| -> &JsonValue {
            responses
                .iter()
                .find(|r| r["id"].as_u32() == Some(id))
                .expect("missing response")
        };
        let labels = |id: u32| -> Vec<String> {
            by_id(id)["result"]
                .members()
                .filter_map(|m| m["label"].as_str().map(String::from))
                .collect()
        };

        assert_eq!(
            by_id(1)["result"]["capabilities"]["signatureHelpProvider"]["triggerCharacters"][0],
            "("
        );

        // `nums.` offers `cursor` only in `asm` functions.
        assert!(!labels(2).contains(&"cursor".to_string()), "non-asm got: {:?}", labels(2));
        assert!(labels(3).contains(&"cursor".to_string()), "asm got: {:?}", labels(3));

        // `cur.` offers `remaining` and `advance`, and does NOT offer `debug`.
        let cur_items = labels(4);
        assert!(cur_items.contains(&"remaining".to_string()), "cur got: {cur_items:?}");
        assert!(cur_items.contains(&"advance".to_string()), "cur got: {cur_items:?}");
        assert!(!cur_items.contains(&"debug".to_string()), "cur should not suggest debug: {cur_items:?}");
        assert_eq!(labels(5), vec!["advance".to_string()]);

        // `acc.` (u32x4) offers target-valid UFCS NEON methods (including polymorphic SameV128/AnyV128) and NOT `debug`.
        let acc_items = labels(6);
        assert!(acc_items.contains(&"xor_u32".to_string()), "acc got: {acc_items:?}");
        assert!(acc_items.contains(&"xor".to_string()), "acc got: {acc_items:?}");
        assert!(acc_items.contains(&"bsl".to_string()), "acc got: {acc_items:?}");
        assert!(acc_items.contains(&"as_u8x16".to_string()), "acc got: {acc_items:?}");
        assert!(acc_items.contains(&"add_u32".to_string()), "acc got: {acc_items:?}");
        assert!(acc_items.contains(&"lane_u32".to_string()), "acc got: {acc_items:?}");
        assert!(acc_items.contains(&"set_lane_u32".to_string()), "acc got: {acc_items:?}");
        assert!(acc_items.contains(&"addv_u32".to_string()), "acc got: {acc_items:?}");
        assert!(!acc_items.contains(&"debug".to_string()), "acc should not suggest debug: {acc_items:?}");

        // `neon.` offers full NEON catalog with rich markdown docs.
        let neon_items = labels(7);
        assert!(neon_items.contains(&"dup_u32".to_string()), "neon got: {neon_items:?}");
        assert!(neon_items.contains(&"ld1_u32".to_string()), "neon got: {neon_items:?}");
        assert!(neon_items.contains(&"xor_u32".to_string()), "neon got: {neon_items:?}");
        assert_eq!(labels(8), vec!["xor".to_string(), "xor_u32".to_string()]);
        let xor_item = by_id(8)["result"]
            .as_array()
            .unwrap()
            .iter()
            .find(|it| it["label"].as_str() == Some("xor_u32"))
            .unwrap();
        assert!(
            xor_item["detail"].as_str().unwrap_or("").contains("u32x4"),
            "xor detail: {xor_item}"
        );
        assert!(
            xor_item["documentation"]["value"]
                .as_str()
                .unwrap_or("")
                .contains("EOR Vd.16B"),
            "xor doc: {xor_item}"
        );

        // `avx2.` inside `asm arm64` does not leak AVX2 intrinsics (only user asm specialization if any).
        assert!(
            !labels(9).contains(&"vpxor".to_string()),
            "avx2 inside arm64 should not suggest vpxor: {:?}",
            labels(9)
        );

        // Hover checks
        let h_xor = by_id(10)["result"]["contents"]["value"].as_str().unwrap_or("");
        assert!(h_xor.contains("fn neon.xor_u32(a: u32x4, b: u32x4) -> u32x4"), "hover xor: {h_xor}");
        assert!(h_xor.contains("EOR Vd.16B"), "hover xor insn: {h_xor}");

        let h_ns = by_id(11)["result"]["contents"]["value"].as_str().unwrap_or("");
        assert!(h_ns.contains("namespace neon") && h_ns.contains("NEON"), "hover ns: {h_ns}");

        let h_acc = by_id(12)["result"]["contents"]["value"].as_str().unwrap_or("");
        assert!(h_acc.contains("u32x4") && !h_acc.contains("V128("), "hover acc: {h_acc}");

        let h_ld1 = by_id(13)["result"]["contents"]["value"].as_str().unwrap_or("");
        assert!(h_ld1.contains("fn neon.ld1_u32(cur: Cursor[T], byte_off: i64) -> u32x4"), "hover ld1: {h_ld1}");
        assert!(h_ld1.contains("16B read"), "hover ld1 mem: {h_ld1}");

        let h_ufcs = by_id(14)["result"]["contents"]["value"].as_str().unwrap_or("");
        assert!(h_ufcs.contains("fn u32x4.xor_u32(self, b: u32x4) -> u32x4"), "hover ufcs: {h_ufcs}");

        // Signature help checks
        let sh_ld1 = &by_id(15)["result"];
        assert_eq!(sh_ld1["activeParameter"].as_u32(), Some(0));
        assert!(sh_ld1["signatures"][0]["label"].as_str().unwrap_or("").contains("neon.ld1_u32"));

        let sh_xor = &by_id(16)["result"];
        assert_eq!(sh_xor["activeParameter"].as_u32(), Some(1));
        assert!(sh_xor["signatures"][0]["label"].as_str().unwrap_or("").contains("neon.xor_u32"));

        let sh_ufcs = &by_id(17)["result"];
        assert_eq!(sh_ufcs["activeParameter"].as_u32(), Some(0));
        assert!(sh_ufcs["signatures"][0]["label"].as_str().unwrap_or("").contains("u32x4.xor_u32"));

        let sh_adv = &by_id(18)["result"];
        assert_eq!(sh_adv["activeParameter"].as_u32(), Some(0));
        assert!(sh_adv["signatures"][0]["label"].as_str().unwrap_or("").contains("Cursor[u32].advance"));

        // AVX2 & SSE completions inside `asm avx2.*`
        assert!(labels(19).contains(&"vpxor".to_string()), "avx2.vp got: {:?}", labels(19));
        assert_eq!(labels(20), vec!["pxor".to_string()]);
    }

    #[test]
    fn lsp_attribute_completions_hover_signature_help_and_file_attrs() {
        let uri = "file:///tmp/test_attrs.neo";
        let src = concat!(
            "@!\n",                                               // 0: file-level `@!`
            "@\n",                                                // 1: bare `@` above fn
            "fn helper(x: i32) -> i32:\n",                        // 2
            "    return x\n",                                     // 3
            "@\n",                                                // 4: bare `@` above kernel
            "kernel fill_u32(mut dst: mut [u32], val: u32):\n",   // 5
            "    @\n",                                            // 6: bare `@` above simd loop
            "    simd loop i in 0..dst.len():\n",                 // 7
            "        dst[i] = val\n",                             // 8
            "@requires(no_calls, )\n",                            // 9: arg completion inside @requires
            "@ensures()\n",                                       // 10: arg completion inside @ensures
            "kernel copy_u32(mut out: mut [u32], src: [u32]):\n", // 11
            "    loop i in 0..out.len():\n",                      // 12
            "        out[i] = src[i]\n",                          // 13
            "@\n",                                                // 14: bare `@` above struct
            "struct Vec2:\n",                                     // 15
            "    x: f32\n",                                       // 16
            "    y: f32\n",                                       // 17
            "@requires(no_spills, out.len() >= 8)\n",             // 18: hover on @requires, no_spills, out
            "fn check_buf(out: [u32]):\n",                        // 19
            "    _ = out.len()\n",                                // 20
            "@gpu()\n",                                           // 21: @gpu( completion
            "fn vs():\n",                                         // 22
            "    return\n",                                       // 23
            "@requires(aligned(out, ))\n",                        // 24: signature help for aligned(out, |)
            "fn aligned_fn(out: [u32]):\n",                       // 25
            "    _ = out.len()\n",                                // 26
        );

        let msgs = vec![
            object! { jsonrpc: "2.0", id: 1, method: "initialize", params: {} },
            object! { jsonrpc: "2.0", method: "textDocument/didOpen", params: { textDocument: { uri: uri, text: src, version: 1 } } },
            // id 2: `@!` file-level completion (line 0, col 2)
            object! { jsonrpc: "2.0", id: 2, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 0, character: 2 } } },
            // id 3: `@` above `fn` (line 1, col 1)
            object! { jsonrpc: "2.0", id: 3, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 1, character: 1 } } },
            // id 4: `@` above `kernel` (line 4, col 1)
            object! { jsonrpc: "2.0", id: 4, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 4, character: 1 } } },
            // id 5: `@` inside fn above `simd loop` (line 6, col 5)
            object! { jsonrpc: "2.0", id: 5, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 6, character: 5 } } },
            // id 6: `@requires(no_calls, |)` above `kernel copy_u32` (line 9, col 20)
            object! { jsonrpc: "2.0", id: 6, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 9, character: 20 } } },
            // id 7: `@ensures(|)` above `kernel copy_u32` (line 10, col 9)
            object! { jsonrpc: "2.0", id: 7, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 10, character: 9 } } },
            // id 8: `@` above `struct` (line 14, col 1)
            object! { jsonrpc: "2.0", id: 8, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 14, character: 1 } } },
            // id 9: `@gpu(|)` (line 21, col 5)
            object! { jsonrpc: "2.0", id: 9, method: "textDocument/completion", params: { textDocument: { uri: uri }, position: { line: 21, character: 5 } } },
            // id 10: hover on `requires` (line 18, col 3)
            object! { jsonrpc: "2.0", id: 10, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 18, character: 3 } } },
            // id 11: hover on `no_spills` (line 18, col 13)
            object! { jsonrpc: "2.0", id: 11, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 18, character: 13 } } },
            // id 12: hover on `out` parameter in `@requires` (line 18, col 23)
            object! { jsonrpc: "2.0", id: 12, method: "textDocument/hover", params: { textDocument: { uri: uri }, position: { line: 18, character: 23 } } },
            // id 13: signature help inside `@requires(no_calls, |)` (line 9, col 20)
            object! { jsonrpc: "2.0", id: 13, method: "textDocument/signatureHelp", params: { textDocument: { uri: uri }, position: { line: 9, character: 20 } } },
            // id 14: signature help inside `@requires(aligned(out, |))` (line 24, col 23)
            object! { jsonrpc: "2.0", id: 14, method: "textDocument/signatureHelp", params: { textDocument: { uri: uri }, position: { line: 24, character: 23 } } },
            object! { jsonrpc: "2.0", id: 99, method: "shutdown", params: {} },
        ];

        let responses = run_session(&msgs);
        let by_id = |id: i64| {
            responses
                .iter()
                .find(|r| r["id"].as_i64() == Some(id))
                .expect("missing response")
        };
        let labels = |id: i64| -> Vec<String> {
            by_id(id)["result"]
                .members()
                .filter_map(|it| it["label"].as_str().map(String::from))
                .collect()
        };

        // Trigger characters include `@`
        let triggers: Vec<&str> = by_id(1)["result"]["capabilities"]["completionProvider"]
            ["triggerCharacters"]
            .members()
            .filter_map(|v| v.as_str())
            .collect();
        assert!(triggers.contains(&"@"), "triggers missing `@`: {triggers:?}");

        // File-level `@!`
        let file_l = labels(2);
        assert!(file_l.contains(&"requires".to_string()) && file_l.contains(&"arch".to_string()) && file_l.contains(&"os".to_string()) && file_l.contains(&"allow".to_string()), "file attrs: {file_l:?}");
        assert!(!file_l.contains(&"simd".to_string()), "file attrs should not contain simd: {file_l:?}");

        // `@` above `fn`
        let fn_l = labels(3);
        assert!(fn_l.contains(&"requires".to_string()) && fn_l.contains(&"ensures".to_string()) && fn_l.contains(&"inline".to_string()) && fn_l.contains(&"bench".to_string()), "fn attrs: {fn_l:?}");
        assert!(!fn_l.contains(&"repr".to_string()) && !fn_l.contains(&"simd".to_string()), "fn attrs should not contain struct-only attrs: {fn_l:?}");

        // `@` above `kernel`
        let kern_l = labels(4);
        assert!(kern_l.contains(&"requires".to_string()) && kern_l.contains(&"ensures".to_string()) && kern_l.contains(&"inline".to_string()), "kernel attrs: {kern_l:?}");

        // `@` inside fn above `simd loop`
        let stmt_l = labels(5);
        assert!(stmt_l.contains(&"requires".to_string()) && stmt_l.contains(&"lanes".to_string()) && stmt_l.contains(&"stream".to_string()) && stmt_l.contains(&"uniform_skip".to_string()), "stmt attrs: {stmt_l:?}");

        // `@requires(no_calls, |)` above `kernel copy_u32`
        let req_l = labels(6);
        assert!(req_l.contains(&"no_spills".to_string()) && req_l.contains(&"no_checks".to_string()) && req_l.contains(&"aligned".to_string()), "req contracts: {req_l:?}");
        assert!(req_l.contains(&"out".to_string()) && req_l.contains(&"src".to_string()), "req params: {req_l:?}");

        // `@ensures(|)` above `kernel copy_u32`
        let ens_l = labels(7);
        assert!(ens_l.contains(&"out".to_string()) && ens_l.contains(&"src".to_string()) && ens_l.contains(&"aligned".to_string()), "ensures: {ens_l:?}");
        assert!(!ens_l.contains(&"no_calls".to_string()), "ensures should not suggest no_calls: {ens_l:?}");

        // `@` above `struct`
        let struct_l = labels(8);
        assert!(struct_l.contains(&"simd".to_string()) && struct_l.contains(&"repr".to_string()) && struct_l.contains(&"op".to_string()) && struct_l.contains(&"drop".to_string()), "struct attrs: {struct_l:?}");
        assert!(!struct_l.contains(&"bench".to_string()), "struct attrs should not contain bench: {struct_l:?}");

        // `@gpu(|)`
        let gpu_l = labels(9);
        assert_eq!(gpu_l, vec!["vertex", "fragment", "compute"]);

        // Hovers
        let h_req = by_id(10)["result"]["contents"]["value"].as_str().unwrap_or("");
        assert!(h_req.contains("@requires(contract, ...)") && h_req.contains("*(attribute)*"), "hover @requires: {h_req}");

        let h_spills = by_id(11)["result"]["contents"]["value"].as_str().unwrap_or("");
        assert!(h_spills.contains("no_spills") && h_spills.contains("register spills"), "hover no_spills: {h_spills}");

        let h_param = by_id(12)["result"]["contents"]["value"].as_str().unwrap_or("");
        assert!(h_param.contains("(parameter) out: [u32]"), "hover param in @requires: {h_param}");

        // Signature help
        let sh_req = &by_id(13)["result"];
        assert!(sh_req["signatures"][0]["label"].as_str().unwrap_or("").contains("@requires("), "sh @requires: {sh_req}");
        assert_eq!(sh_req["activeParameter"].as_u32(), Some(1));

        let sh_aligned = &by_id(14)["result"];
        assert_eq!(sh_aligned["signatures"][0]["label"].as_str(), Some("aligned(param, K)"));
        assert_eq!(sh_aligned["activeParameter"].as_u32(), Some(1));
    }
}
