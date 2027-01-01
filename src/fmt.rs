//! High-performance Pareto-frontier code formatter for Neolang (`neofmt`).
//!
//! Architecture:
//! 1. **Trivia scanner**: Extracts `#` comments and blank-line runs with byte spans
//!    directly from source without modifying `lexer.rs`.
//! 2. **Arena-allocated Pretty-Expressive Doc IR**: Flat `Vec<Doc>` inspired by
//!    *A Pretty Expressive Printer* (Porncharoenwase et al., OOPSLA 2023) and `apfmt`.
//! 3. **Pareto-frontier DP solver**: Evaluates candidate layouts globally against a
//!    multi-objective `Cost { badness, height, penalty }` lattice rather than greedy
//!    left-to-right decisions.
//! 4. **Neolang style rules**:
//!    - 100-column target width (configurable via `FmtConfig`).
//!    - Bin-packed / balanced wrapped fluent builder chains.
//!    - Parenthesized dot-aligned multi-line `with (...)` / `if (...)` block headers.
//!    - Strict comment preservation and transparent error reporting (never mangles
//!      unparseable input).

use crate::ast::{
    ArrayLen, AssignOp, AstArena, Attr, AttrArg, AttrOp, BinOp, CallArg, CastKind, ConstHeader,
    DerivedLenProp, DistinctTypeHeader, EnumHeader, ExprId, ExprKind, ExternBlockHeader,
    ExternFnDecl, FlagsHeader, FnHeader, ForLoopData, IdRange, MatchArm, ObjcHeader, ObjcMember,
    ParLoopData, ParamDecl, ParamMode, PatId, PatKind, ReduceOp, SetParam, StaticAssertHeader,
    StmtId, StmtKind, StructHeader, StructSpread, TopItem, TypeRef, TypeRefKind, UnOp, UseForm,
    UseHeader, ViewHeader, VtableHeader, VtableMember,
};
use crate::lexer::Tokens;
use crate::parser::{
    ParserScratch, parse_body_with_scratch, parse_expr_span_with_scratch, scan_top_level,
};
use crate::span::{DiagBag, FileId, Interner, Span};
use rustc_hash::FxHashMap;
use std::fmt::Write as _;

// ---------------------------------------------------------------------------
// Configuration & Public API
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
pub struct FmtConfig {
    /// Target maximum line width in columns (default: 100).
    pub max_width: u32,
    /// Spaces per indentation level (default: 4).
    pub indent_width: u32,
}

impl Default for FmtConfig {
    fn default() -> Self {
        Self {
            max_width: 100,
            indent_width: 4,
        }
    }
}

#[derive(Debug)]
pub struct FmtError {
    pub message: String,
}

impl std::fmt::Display for FmtError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for FmtError {}

/// Formats a complete Neolang source file.
///
/// Returns `Err` without mangling the source if the file has syntax errors.
pub fn format_source(src: &str, cfg: FmtConfig) -> Result<String, FmtError> {
    let file = FileId(0);
    let mut interner = Interner::new();
    let mut diags = DiagBag::new();

    let items = scan_top_level(src, 0, src.len(), file, &mut interner, &mut diags);
    if diags.has_errors() {
        return Err(FmtError {
            message: format!(
                "refusing to format: {} parse error(s) in top-level scan",
                diags.error_count()
            ),
        });
    }

    let trivia = TriviaIndex::scan(src);
    let mut fmt = FileFormatter::new(src, cfg, &mut interner, &trivia);
    fmt.format_file(&items)?;

    let mut out = fmt.finish();
    if !out.is_empty() && !out.ends_with('\n') {
        out.push('\n');
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Trivia Scanner (Comments + Blank Lines)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug)]
struct Comment {
    start: u32,
    end: u32,
    /// True if the comment is the only non-whitespace content on its line.
    is_own_line: bool,
    /// Line index (0-based) in the source file.
    line: u32,
    /// Column (0-based) of `#` on its line.
    col: u32,
}

struct TriviaIndex {
    comments: Vec<Comment>,
    /// Start byte offset of each line.
    line_starts: Vec<u32>,
}

impl TriviaIndex {
    fn scan(src: &str) -> Self {
        let bytes = src.as_bytes();
        let mut comments = Vec::new();
        let mut line_starts = vec![0u32];
        let mut i = 0usize;
        let mut line: u32 = 0;
        let mut line_has_code = false;

        while i < bytes.len() {
            let b = bytes[i];
            if b == b'\n' {
                i += 1;
                line += 1;
                line_starts.push(i as u32);
                line_has_code = false;
                continue;
            }
            if b == b' ' || b == b'\t' || b == b'\r' {
                i += 1;
                continue;
            }
            // Raw string literal: r#"..."#
            if b == b'r' && i + 1 < bytes.len() && (bytes[i + 1] == b'"' || bytes[i + 1] == b'#') {
                line_has_code = true;
                let mut hashes = 0usize;
                let mut j = i + 1;
                while j < bytes.len() && bytes[j] == b'#' {
                    hashes += 1;
                    j += 1;
                }
                if j < bytes.len() && bytes[j] == b'"' {
                    j += 1;
                    while j < bytes.len() {
                        if bytes[j] == b'\n' {
                            line += 1;
                            line_starts.push((j + 1) as u32);
                        }
                        if bytes[j] == b'"' {
                            let mut h = 0;
                            while h < hashes && j + 1 + h < bytes.len() && bytes[j + 1 + h] == b'#'
                            {
                                h += 1;
                            }
                            if h == hashes {
                                j += 1 + hashes;
                                break;
                            }
                        }
                        j += 1;
                    }
                    i = j;
                    continue;
                }
            }
            // Normal string literal
            if b == b'"' {
                line_has_code = true;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    if bytes[i] == b'\n' {
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            // Byte literal
            if b == b'\'' {
                line_has_code = true;
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' && i + 1 < bytes.len() {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'\'' {
                        i += 1;
                        break;
                    }
                    if bytes[i] == b'\n' {
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            // Comment
            if b == b'#' {
                let start = i as u32;
                while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                    i += 1;
                }
                let end = i as u32;
                let col = start.saturating_sub(*line_starts.last().unwrap_or(&0));
                comments.push(Comment {
                    start,
                    end,
                    is_own_line: !line_has_code,
                    line,
                    col,
                });
                continue;
            }
            line_has_code = true;
            i += 1;
        }

        Self {
            comments,
            line_starts,
        }
    }

    fn line_of(&self, byte_offset: u32) -> u32 {
        match self.line_starts.binary_search(&byte_offset) {
            Ok(i) => i as u32,
            Err(i) => i.saturating_sub(1) as u32,
        }
    }

    /// True if there is at least one completely blank line strictly between `prev_end` and `next_start`.
    fn has_blank_line_between(&self, src: &str, mut prev_end: u32, next_start: u32) -> bool {
        // Block-ending spans (`if`, `loop`, `with`, `fn`, `struct`) often include trailing
        // newlines / `DEDENT` whitespace (or overshoot to the next token); clamp to `next_start`
        // and walk back to the last real byte before `next_start`.
        let bytes = src.as_bytes();
        let mut p = (prev_end.min(next_start) as usize).min(bytes.len());
        while p > 0 && matches!(bytes[p - 1], b' ' | b'\t' | b'\r' | b'\n') {
            p -= 1;
        }
        prev_end = p as u32;
        if prev_end >= next_start {
            return false;
        }
        let s = &src[prev_end as usize..next_start as usize];
        let mut newlines = 0u32;
        for b in s.bytes() {
            if b == b'\n' {
                newlines += 1;
                if newlines >= 2 {
                    return true;
                }
            } else if b != b' ' && b != b'\t' && b != b'\r' {
                newlines = 0;
            }
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Arena-Allocated Pretty-Expressive Doc IR + Pareto-Frontier Solver
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct DocId(u32);

#[derive(Clone, Copy, Debug)]
enum Doc {
    Empty,
    /// Slice into `DocArena::text_buf`: `(start, len, char_width)`.
    Text(u32, u32, u32),
    /// Newline followed by `indent` spaces.
    Hardline,
    /// Increase indentation by `delta` for `inner`.
    Nest(i32, DocId),
    /// Set indentation to current column for `inner` (dot-alignment primitive).
    Align(DocId),
    /// Sequential concatenation.
    Concat(DocId, DocId),
    /// Non-greedy choice between two candidate layouts; Pareto solver picks the optimal one.
    Choice(DocId, DocId),
    /// Add a soft style penalty to `inner` (used to break ties and penalize raggedness).
    Penalize(u32, DocId),
}

struct DocArena {
    docs: Vec<Doc>,
    text_buf: String,
}

impl DocArena {
    fn new() -> Self {
        let mut arena = Self {
            docs: Vec::with_capacity(256),
            text_buf: String::with_capacity(1024),
        };
        arena.docs.push(Doc::Empty);
        arena
    }

    fn clear(&mut self) {
        self.docs.clear();
        self.text_buf.clear();
        self.docs.push(Doc::Empty);
    }

    #[inline]
    fn empty(&self) -> DocId {
        DocId(0)
    }

    fn text(&mut self, s: &str) -> DocId {
        if s.is_empty() {
            return self.empty();
        }
        let start = self.text_buf.len() as u32;
        self.text_buf.push_str(s);
        let len = s.len() as u32;
        let width = s.chars().count() as u32;
        let id = DocId(self.docs.len() as u32);
        self.docs.push(Doc::Text(start, len, width));
        id
    }

    fn hardline(&mut self) -> DocId {
        let id = DocId(self.docs.len() as u32);
        self.docs.push(Doc::Hardline);
        id
    }

    fn nest(&mut self, delta: i32, inner: DocId) -> DocId {
        if inner == self.empty() || delta == 0 {
            return inner;
        }
        let id = DocId(self.docs.len() as u32);
        self.docs.push(Doc::Nest(delta, inner));
        id
    }

    fn align(&mut self, inner: DocId) -> DocId {
        if inner == self.empty() {
            return inner;
        }
        let id = DocId(self.docs.len() as u32);
        self.docs.push(Doc::Align(inner));
        id
    }

    fn concat(&mut self, a: DocId, b: DocId) -> DocId {
        if a == self.empty() {
            return b;
        }
        if b == self.empty() {
            return a;
        }
        let id = DocId(self.docs.len() as u32);
        self.docs.push(Doc::Concat(a, b));
        id
    }

    fn concat_all(&mut self, items: &[DocId]) -> DocId {
        let mut acc = self.empty();
        for &item in items {
            acc = self.concat(acc, item);
        }
        acc
    }

    fn choice(&mut self, a: DocId, b: DocId) -> DocId {
        let id = DocId(self.docs.len() as u32);
        self.docs.push(Doc::Choice(a, b));
        id
    }

    fn penalize(&mut self, penalty: u32, inner: DocId) -> DocId {
        if penalty == 0 {
            return inner;
        }
        let id = DocId(self.docs.len() as u32);
        self.docs.push(Doc::Penalize(penalty, inner));
        id
    }
}

/// Multi-objective cost vector minimized lexicographically by the Pareto solver.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Default)]
struct Cost {
    /// Sum of quadratic line-width overflow badness: `sum(max(0, len - max_width)^2)`.
    badness: u64,
    /// Number of line breaks (vertical height).
    height: u32,
    /// Style / raggedness penalty (tie-breaker among equal-badness, equal-height layouts).
    penalty: u32,
}

impl Cost {
    #[inline]
    fn add(self, other: Self) -> Self {
        Self {
            badness: self.badness.saturating_add(other.badness),
            height: self.height.saturating_add(other.height),
            penalty: self.penalty.saturating_add(other.penalty),
        }
    }
}

/// Compact decision tree node stored in a flat arena for O(1) sharing during DP.
#[derive(Clone, Copy, Debug)]
enum Plan {
    Empty,
    Text(u32, u32),
    Hardline(u32),
    Concat(u32, u32),
}

#[derive(Clone, Copy, Debug)]
struct Measure {
    last_col: u32,
    cost: Cost,
    plan: u32,
}

struct ParetoSolver {
    max_width: u32,
    plans: Vec<Plan>,
    measures: Vec<Measure>,
    memo: FxHashMap<(DocId, u32, u32), (u32, u32)>,
    emit_stack: Vec<u32>,
}

impl ParetoSolver {
    fn new(max_width: u32) -> Self {
        let mut plans = Vec::with_capacity(256);
        plans.push(Plan::Empty);
        Self {
            max_width,
            plans,
            measures: Vec::with_capacity(256),
            memo: FxHashMap::default(),
            emit_stack: Vec::with_capacity(64),
        }
    }

    fn clear(&mut self) {
        self.plans.clear();
        self.plans.push(Plan::Empty);
        self.measures.clear();
        self.memo.clear();
    }

    #[inline]
    fn alloc_plan(&mut self, p: Plan) -> u32 {
        let id = self.plans.len() as u32;
        self.plans.push(p);
        id
    }

    /// Overflow badness for a segment extending a line from `start_col` to `end_col`.
    #[inline]
    fn segment_badness(&self, start_col: u32, end_col: u32) -> u64 {
        if end_col <= self.max_width {
            return 0;
        }
        let prev_over = start_col.saturating_sub(self.max_width) as u64;
        let new_over = (end_col - self.max_width) as u64;
        // Incremental quadratic badness: new_over^2 - prev_over^2
        new_over * new_over - prev_over * prev_over
    }

    /// Prunes dominated measures in `measures[start..]` in-place, returning the kept count.
    ///
    /// Measure A dominates B iff `A.last_col <= B.last_col && A.cost <= B.cost`.
    fn prune_tail(measures: &mut Vec<Measure>, start: usize) -> u32 {
        let slice = &mut measures[start..];
        if slice.len() <= 1 {
            return slice.len() as u32;
        }
        slice.sort_unstable_by(|a, b| a.last_col.cmp(&b.last_col).then(a.cost.cmp(&b.cost)));
        let mut write = 0usize;
        for read in 0..slice.len() {
            let m = slice[read];
            if write == 0 || m.cost < slice[write - 1].cost {
                slice[write] = m;
                write += 1;
            }
        }
        // Cap frontier size to keep worst-case complexity bounded even on pathological inputs.
        let kept = write.min(16);
        measures.truncate(start + kept);
        kept as u32
    }

    fn resolve(&mut self, arena: &DocArena, doc: DocId, indent: u32, col: u32) -> (u32, u32) {
        // Fast path for trivial leaf and transparent nodes: skip memo hashing entirely.
        match arena.docs[doc.0 as usize] {
            Doc::Empty => {
                let start = self.measures.len() as u32;
                self.measures.push(Measure {
                    last_col: col,
                    cost: Cost::default(),
                    plan: 0,
                });
                return (start, 1);
            }
            Doc::Text(start, len, width) => {
                let end_col = col.saturating_add(width);
                let badness = self.segment_badness(col, end_col);
                let plan = self.alloc_plan(Plan::Text(start, len));
                let m_start = self.measures.len() as u32;
                self.measures.push(Measure {
                    last_col: end_col,
                    cost: Cost {
                        badness,
                        height: 0,
                        penalty: 0,
                    },
                    plan,
                });
                return (m_start, 1);
            }
            Doc::Hardline => {
                let plan = self.alloc_plan(Plan::Hardline(indent));
                // Mild raggedness hint: breaking a very short line (< 25% of width) when a
                // fuller line is available gets a small tie-break penalty so wrapped chains
                // balance evenly instead of leaving tiny orphan lines.
                let short_penalty = if col > indent && col < self.max_width / 4 {
                    1
                } else {
                    0
                };
                let m_start = self.measures.len() as u32;
                self.measures.push(Measure {
                    last_col: indent,
                    cost: Cost {
                        badness: 0,
                        height: 1,
                        penalty: short_penalty,
                    },
                    plan,
                });
                return (m_start, 1);
            }
            Doc::Nest(delta, inner) => {
                let new_indent = (indent as i64 + delta as i64).max(0) as u32;
                return self.resolve(arena, inner, new_indent, col);
            }
            Doc::Align(inner) => {
                return self.resolve(arena, inner, col, col);
            }
            _ => {}
        }

        let key = (doc, indent, col);
        if let Some(&cached) = self.memo.get(&key) {
            return cached;
        }

        let res = match arena.docs[doc.0 as usize] {
            Doc::Penalize(p, inner) => {
                let (is, il) = self.resolve(arena, inner, indent, col);
                let out_start = self.measures.len();
                self.measures
                    .extend_from_within(is as usize..(is + il) as usize);
                for m in &mut self.measures[out_start..] {
                    m.cost.penalty = m.cost.penalty.saturating_add(p);
                }
                (out_start as u32, il)
            }
            Doc::Concat(a, b) => {
                let (ls, ll) = self.resolve(arena, a, indent, col);
                let count = (ll as usize).min(16);
                let mut right_ranges = [(0u32, 0u32); 16];
                for i in 0..count {
                    let lm = self.measures[ls as usize + i];
                    right_ranges[i] = self.resolve(arena, b, indent, lm.last_col);
                }
                let out_start = self.measures.len();
                for i in 0..count {
                    let lm = self.measures[ls as usize + i];
                    let (rs, rl) = right_ranges[i];
                    for j in 0..rl as usize {
                        let rm = self.measures[rs as usize + j];
                        let plan = self.alloc_plan(Plan::Concat(lm.plan, rm.plan));
                        self.measures.push(Measure {
                            last_col: rm.last_col,
                            cost: lm.cost.add(rm.cost),
                            plan,
                        });
                    }
                }
                let kept = Self::prune_tail(&mut self.measures, out_start);
                (out_start as u32, kept)
            }
            Doc::Choice(a, b) => {
                let (as_, al) = self.resolve(arena, a, indent, col);
                let (bs, bl) = self.resolve(arena, b, indent, col);
                let out_start = self.measures.len();
                self.measures
                    .extend_from_within(as_ as usize..(as_ + al) as usize);
                self.measures
                    .extend_from_within(bs as usize..(bs + bl) as usize);
                let kept = Self::prune_tail(&mut self.measures, out_start);
                (out_start as u32, kept)
            }
            _ => unreachable!(),
        };

        self.memo.insert(key, res);
        res
    }

    fn emit_plan(&mut self, arena: &DocArena, plan_id: u32, out: &mut String) {
        // Iterative stack to avoid deep recursion on long chains.
        self.emit_stack.clear();
        self.emit_stack.push(plan_id);
        while let Some(id) = self.emit_stack.pop() {
            match self.plans[id as usize] {
                Plan::Empty => {}
                Plan::Text(start, len) => {
                    let s = &arena.text_buf[start as usize..(start + len) as usize];
                    out.push_str(s);
                }
                Plan::Hardline(indent) => {
                    out.push('\n');
                    for _ in 0..indent {
                        out.push(' ');
                    }
                }
                Plan::Concat(a, b) => {
                    self.emit_stack.push(b);
                    self.emit_stack.push(a);
                }
            }
        }
    }

    fn render(&mut self, arena: &DocArena, doc: DocId, initial_indent: u32, out: &mut String) {
        self.clear();
        let (start, len) = self.resolve(arena, doc, initial_indent, initial_indent);
        if let Some(best) = self.measures[start as usize..(start + len) as usize]
            .iter()
            .min_by_key(|m| (m.cost, m.last_col))
            .copied()
        {
            self.emit_plan(arena, best.plan, out);
        }
    }

    fn try_render_single_line(
        &mut self,
        arena: &DocArena,
        doc: DocId,
        initial_indent: u32,
        out: &mut String,
    ) -> bool {
        self.clear();
        let (start, len) = self.resolve(arena, doc, initial_indent, initial_indent);
        if let Some(best) = self.measures[start as usize..(start + len) as usize]
            .iter()
            .min_by_key(|m| (m.cost, m.last_col))
            .copied()
            && best.cost.height == 0
            && best.last_col <= self.max_width
        {
            let mark = out.len();
            self.emit_plan(arena, best.plan, out);
            if !out[mark..].contains('\n') {
                return true;
            }
            out.truncate(mark);
        }
        false
    }
}

// ---------------------------------------------------------------------------
// Neolang AST -> Doc Lowering & File Formatter
// ---------------------------------------------------------------------------

struct FileFormatter<'a> {
    src: &'a str,
    cfg: FmtConfig,
    interner: &'a mut Interner,
    trivia: &'a TriviaIndex,
    /// Next unemitted comment index in `trivia.comments`.
    next_comment: usize,
    out: String,
    doc: DocArena,
    solver: ParetoSolver,
    toks: Tokens,
    arena: AstArena,
    diags: DiagBag,
    parser_scratch: ParserScratch,
}

impl<'a> FileFormatter<'a> {
    fn new(
        src: &'a str,
        cfg: FmtConfig,
        interner: &'a mut Interner,
        trivia: &'a TriviaIndex,
    ) -> Self {
        Self {
            src,
            cfg,
            interner,
            trivia,
            next_comment: 0,
            out: String::with_capacity(src.len() + src.len() / 8),
            doc: DocArena::new(),
            solver: ParetoSolver::new(cfg.max_width),
            toks: Tokens::with_capacity(256),
            arena: AstArena::new(),
            diags: DiagBag::new(),
            parser_scratch: ParserScratch::new(),
        }
    }

    fn finish(self) -> String {
        self.out
    }

    fn push_indent(&mut self, spaces: u32) {
        for _ in 0..spaces {
            self.out.push(' ');
        }
    }

    fn render_doc(&mut self, doc_id: DocId, indent: u32) {
        self.solver.render(&self.doc, doc_id, indent, &mut self.out);
        self.doc.clear();
    }

    /// Emits all unemitted comments whose `start < before_byte` at `indent`.
    fn emit_comments_before(&mut self, before_byte: u32, indent: u32, prev_end: u32) -> u32 {
        self.emit_comments_before_filtered(before_byte, indent, prev_end, 0)
    }

    fn emit_comments_before_filtered(
        &mut self,
        before_byte: u32,
        indent: u32,
        mut prev_end: u32,
        min_col: u32,
    ) -> u32 {
        while self.next_comment < self.trivia.comments.len() {
            let c = self.trivia.comments[self.next_comment];
            if c.start >= before_byte || c.col < min_col {
                break;
            }
            if prev_end > 0
                && !self.out.is_empty()
                && !self.out.ends_with("\n\n")
                && self.trivia.has_blank_line_between(self.src, prev_end, c.start)
            {
                self.out.push('\n');
            }
            let text = self.src[c.start as usize..c.end as usize].trim_end();
            self.push_indent(indent);
            self.out.push_str(text);
            self.out.push('\n');
            prev_end = c.end;
            self.next_comment += 1;
        }
        prev_end
    }

    /// If the next unemitted comment is a trailing inline comment on `line`, emits `"  # ..."` and returns true.
    fn emit_trailing_comment_on_line(&mut self, line: u32) -> bool {
        if self.next_comment < self.trivia.comments.len() {
            let c = self.trivia.comments[self.next_comment];
            if !c.is_own_line && c.line == line {
                let text = self.src[c.start as usize..c.end as usize].trim_end();
                self.out.push_str("  ");
                self.out.push_str(text);
                self.next_comment += 1;
                return true;
            }
        }
        false
    }

    fn format_file(&mut self, items: &[TopItem]) -> Result<(), FmtError> {
        let mut prev_end: u32 = 0;
        let mut fmt_off = false;

        for (idx, item) in items.iter().enumerate() {
            let span = top_item_span(item);
            let before_comments = self.next_comment;
            let after_comments_end = self.emit_comments_before(span.start, 0, prev_end);
            let emitted_comments = self.next_comment > before_comments;

            // Check any comments emitted immediately before this item for `# fmt: skip`,
            // `# fmt: off`, or `# fmt: on`.
            let mut skip_this_item = false;
            for ci in before_comments..self.next_comment {
                let c = self.trivia.comments[ci];
                let directive = self.src[c.start as usize..c.end as usize]
                    .trim_start_matches('#')
                    .trim();
                if directive.eq_ignore_ascii_case("fmt: off") {
                    fmt_off = true;
                } else if directive.eq_ignore_ascii_case("fmt: on") {
                    fmt_off = false;
                } else if directive.eq_ignore_ascii_case("fmt: skip") {
                    skip_this_item = true;
                }
            }

            if idx > 0 && !emitted_comments && !self.out.is_empty() && !self.out.ends_with("\n\n") {
                if self.trivia.has_blank_line_between(self.src, prev_end, span.start) {
                    self.out.push('\n');
                }
            } else if emitted_comments
                && !self.out.ends_with("\n\n")
                && self
                    .trivia
                    .has_blank_line_between(self.src, after_comments_end, span.start)
            {
                self.out.push('\n');
            }

            if fmt_off || skip_this_item {
                self.emit_item_verbatim(span);
            } else {
                self.format_top_item(item)?;
            }
            prev_end = span.end;
        }

        // Emit any trailing comments at end of file.
        self.emit_comments_before(self.src.len() as u32, 0, prev_end);
        Ok(())
    }

    /// Emits a top-level item verbatim (for `# fmt: skip` / `# fmt: off`) and advances
    /// `next_comment` past all comments contained within the item.
    fn emit_item_verbatim(&mut self, span: Span) {
        let s = span.start as usize;
        let mut e = (span.end as usize).min(self.src.len());
        let bytes = self.src.as_bytes();
        while e > s && matches!(bytes[e - 1], b' ' | b'\t' | b'\r' | b'\n') {
            e -= 1;
        }
        self.out.push_str(&self.src[s..e]);
        self.out.push('\n');
        while self.next_comment < self.trivia.comments.len()
            && self.trivia.comments[self.next_comment].start < e as u32
        {
            self.next_comment += 1;
        }
    }

    fn format_top_item(&mut self, item: &TopItem) -> Result<(), FmtError> {
        match item {
            TopItem::FileAttr(a) => {
                self.out.push_str("@!");
                self.out.push_str(self.interner.resolve(a.name));
                if !a.args.is_empty() {
                    self.out.push('(');
                    for (i, arg) in a.args.iter().enumerate() {
                        if i > 0 {
                            self.out.push_str(", ");
                        }
                        self.write_attr_arg(arg);
                    }
                    self.out.push(')');
                }
                let line = self.trivia.line_of(a.span.end.saturating_sub(1));
                self.emit_trailing_comment_on_line(line);
                self.out.push('\n');
                Ok(())
            }
            TopItem::Use(u) => self.format_use(u),
            TopItem::Const(c) => self.format_const(c),
            TopItem::DistinctType(dt) => self.format_distinct_type(dt),
            TopItem::Struct(s) => self.format_struct(s),
            TopItem::Enum(e) => self.format_enum(e),
            TopItem::Flags(f) => self.format_flags(f),
            TopItem::View(v) => self.format_view(v),
            TopItem::Vtable(vt) => self.format_vtable(vt),
            TopItem::Objc(ob) => self.format_objc(ob),
            TopItem::Callable(f) => self.format_fn(f),
            TopItem::ExternBlock(eb) => self.format_extern_block(eb),
            TopItem::StaticAssert(sa) => self.format_static_assert(sa),
        }
    }

    fn emit_attrs(&mut self, attrs: &[Attr], indent: u32) {
        let mut prev_line: Option<u32> = None;
        for attr in attrs {
            let line = self.trivia.line_of(attr.span.start);
            if prev_line == Some(line) {
                self.out.push_str(", ");
            } else {
                if prev_line.is_some() {
                    self.out.push('\n');
                }
                self.push_indent(indent);
                self.out.push('@');
            }
            self.out.push_str(self.interner.resolve(attr.name));
            if !attr.args.is_empty() {
                self.out.push('(');
                for (i, arg) in attr.args.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    self.write_attr_arg(arg);
                }
                self.out.push(')');
            }
            prev_line = Some(line);
        }
        if prev_line.is_some() {
            self.out.push('\n');
        }
    }

    fn format_use(&mut self, u: &UseHeader) -> Result<(), FmtError> {
        self.out.push_str("use ");
        for (i, seg) in u.path.iter().enumerate() {
            if i > 0 {
                self.out.push('.');
            }
            self.out.push_str(self.interner.resolve(*seg));
        }
        match u.form {
            UseForm::Default => {}
            UseForm::Alias(a) => {
                self.out.push_str(" as ");
                self.out.push_str(self.interner.resolve(a));
            }
            UseForm::Glob => self.out.push_str(".*"),
        }
        self.emit_trailing_comment_on_line(self.trivia.line_of(u.span.end.saturating_sub(1)));
        self.out.push('\n');
        Ok(())
    }

    fn format_const(&mut self, c: &ConstHeader) -> Result<(), FmtError> {
        self.emit_attrs(&c.attrs, 0);
        let mut prefix = format!("const {}", self.interner.resolve(c.name));
        if let Some(ty) = &c.ty {
            prefix.push_str(": ");
            self.write_type_ref(ty, &mut prefix);
        }
        prefix.push_str(" = ");
        let p_doc = self.doc.text(&prefix);
        let rhs_doc = self.format_expr_span_doc(c.expr_span);
        let full = self.doc.concat(p_doc, rhs_doc);
        self.render_doc(full, 0);
        self.emit_trailing_comment_on_line(self.trivia.line_of(c.span.end.saturating_sub(1)));
        self.out.push('\n');
        Ok(())
    }

    fn format_distinct_type(&mut self, dt: &DistinctTypeHeader) -> Result<(), FmtError> {
        self.emit_attrs(&dt.attrs, 0);
        self.out.push_str("type ");
        self.out.push_str(self.interner.resolve(dt.name));
        self.out.push_str(" = ");
        let mut buf = String::new();
        self.write_type_ref(&dt.underlying, &mut buf);
        self.out.push_str(&buf);
        self.emit_trailing_comment_on_line(self.trivia.line_of(dt.span.end.saturating_sub(1)));
        self.out.push('\n');
        Ok(())
    }

    fn format_struct(&mut self, s: &StructHeader) -> Result<(), FmtError> {
        self.emit_attrs(&s.attrs, 0);
        let _ = write!(self.out, "struct {}:", self.interner.resolve(s.name));
        self.emit_trailing_comment_on_line(self.trivia.line_of(s.span.start));
        self.out.push('\n');

        let indent = self.cfg.indent_width;
        let mut prev_end = s.span.start;
        for (idx, f) in s.fields.iter().enumerate() {
            let before_c = self.next_comment;
            let after_c = self.emit_comments_before(f.span.start, indent, prev_end);
            let emitted_c = self.next_comment > before_c;
            if idx > 0 && !emitted_c && !self.out.ends_with("\n\n") {
                if self.trivia.has_blank_line_between(self.src, prev_end, f.span.start) {
                    self.out.push('\n');
                }
            } else if emitted_c
                && !self.out.ends_with("\n\n")
                && self.trivia.has_blank_line_between(self.src, after_c, f.span.start)
            {
                self.out.push('\n');
            }
            self.emit_attrs(&f.attrs, indent);
            self.push_indent(indent);
            let mut prefix = format!("{}: ", self.interner.resolve(f.name));
            self.write_type_ref(&f.ty, &mut prefix);
            if let Some(def_sp) = f.default_span {
                prefix.push_str(" = ");
                let p_doc = self.doc.text(&prefix);
                let rhs_doc = self.format_expr_span_doc(def_sp);
                let full = self.doc.concat(p_doc, rhs_doc);
                self.render_doc(full, indent);
            } else {
                self.out.push_str(&prefix);
            }
            self.emit_trailing_comment_on_line(self.trivia.line_of(f.span.end.saturating_sub(1)));
            self.out.push('\n');
            prev_end = f.span.end;
        }
        Ok(())
    }

    fn format_enum(&mut self, e: &EnumHeader) -> Result<(), FmtError> {
        self.emit_attrs(&e.attrs, 0);
        let _ = write!(self.out, "enum {}", self.interner.resolve(e.name));
        if let Some(repr) = &e.repr_ty {
            self.out.push_str(": ");
            let mut buf = String::new();
            self.write_type_ref(repr, &mut buf);
            self.out.push_str(&buf);
        }
        self.out.push(':');
        self.emit_trailing_comment_on_line(self.trivia.line_of(e.span.start));
        self.out.push('\n');

        let indent = self.cfg.indent_width;
        let mut prev_end = e.span.start;
        for v in &e.variants {
            self.emit_comments_before(v.span.start, indent, prev_end);
            self.push_indent(indent);
            self.out.push_str(self.interner.resolve(v.name));
            if !v.payload.is_empty() {
                self.out.push('(');
                for (i, pt) in v.payload.iter().enumerate() {
                    if i > 0 {
                        self.out.push_str(", ");
                    }
                    let mut buf = String::new();
                    self.write_type_ref(pt, &mut buf);
                    self.out.push_str(&buf);
                }
                self.out.push(')');
            }
            if let Some(val_sp) = v.explicit_value_span {
                self.out.push_str(" = ");
                self.out
                    .push_str(self.src[val_sp.start as usize..val_sp.end as usize].trim());
            }
            self.emit_trailing_comment_on_line(self.trivia.line_of(v.span.end.saturating_sub(1)));
            self.out.push('\n');
            prev_end = v.span.end;
        }
        Ok(())
    }

    fn format_flags(&mut self, f: &FlagsHeader) -> Result<(), FmtError> {
        self.emit_attrs(&f.attrs, 0);
        let _ = write!(self.out, "flags {}", self.interner.resolve(f.name));
        if let Some(repr) = &f.repr_ty {
            self.out.push_str(": ");
            let mut buf = String::new();
            self.write_type_ref(repr, &mut buf);
            self.out.push_str(&buf);
        }
        self.out.push(':');
        self.emit_trailing_comment_on_line(self.trivia.line_of(f.span.start));
        self.out.push('\n');

        let indent = self.cfg.indent_width;
        let mut prev_end = f.span.start;
        for v in &f.variants {
            self.emit_comments_before(v.span.start, indent, prev_end);
            self.push_indent(indent);
            self.out.push_str(self.interner.resolve(v.name));
            if let Some(val_sp) = v.value_span {
                self.out.push_str(" = ");
                self.out
                    .push_str(self.src[val_sp.start as usize..val_sp.end as usize].trim());
            }
            self.emit_trailing_comment_on_line(self.trivia.line_of(v.span.end.saturating_sub(1)));
            self.out.push('\n');
            prev_end = v.span.end;
        }
        Ok(())
    }

    fn format_view(&mut self, v: &ViewHeader) -> Result<(), FmtError> {
        self.emit_attrs(&v.attrs, 0);
        let _ = write!(self.out, "view {}:", self.interner.resolve(v.name));
        self.emit_trailing_comment_on_line(self.trivia.line_of(v.span.start));
        self.out.push('\n');
        let indent = self.cfg.indent_width;
        for (emb, _) in &v.embeds {
            self.push_indent(indent);
            let _ = writeln!(self.out, "..{}", self.interner.resolve(*emb));
        }
        for f in &v.fields {
            self.push_indent(indent);
            if f.is_mut {
                self.out.push_str("mut ");
            }
            for (i, seg) in f.path.iter().enumerate() {
                if i > 0 {
                    self.out.push('.');
                }
                self.out.push_str(self.interner.resolve(*seg));
            }
            self.out.push_str(": ");
            let mut buf = String::new();
            self.write_type_ref(&f.ty, &mut buf);
            self.out.push_str(&buf);
            self.out.push('\n');
        }
        Ok(())
    }

    fn lower_fn_sig_doc(&mut self, head: &str, params: &[ParamDecl], tail: &str) -> DocId {
        let mut flat = String::with_capacity(head.len() + tail.len() + params.len() * 16 + 2);
        flat.push_str(head);
        flat.push('(');
        if params.is_empty() {
            flat.push(')');
            flat.push_str(tail);
            return self.doc.text(&flat);
        }
        let open = self.doc.text(&flat);
        let mut inner = self.doc.empty();
        for (i, p) in params.iter().enumerate() {
            if i > 0 {
                flat.push_str(", ");
            }
            let p_start = flat.len();
            self.write_param(p, &mut flat);
            let hl = self.doc.hardline();
            let pt = self.doc.text(&flat[p_start..]);
            let comma = self.doc.text(",");
            inner = self.doc.concat_all(&[inner, hl, pt, comma]);
        }
        flat.push(')');
        flat.push_str(tail);
        let flat_doc = self.doc.text(&flat);
        let nested = self.doc.nest(self.cfg.indent_width as i32, inner);
        let close_hl = self.doc.hardline();
        let close = self.doc.text(&format!("){tail}"));
        let multi = self.doc.concat_all(&[open, nested, close_hl, close]);
        self.doc.choice(flat_doc, multi)
    }

    fn write_attr_arg(&mut self, arg: &AttrArg) {
        write_attr_arg_into(self.interner, arg, &mut self.out);
    }

    fn write_extern_fn_line(&mut self, ef: &ExternFnDecl, indent: u32) {
        self.emit_attrs(&ef.attrs, indent);
        let mut head = String::from("fn ");
        head.push_str(self.interner.resolve(ef.name));
        let mut param_strs: Vec<String> = Vec::with_capacity(ef.params.len());
        for p in &ef.params {
            let mut ps = String::new();
            match p.mode {
                ParamMode::Borrow => {}
                ParamMode::Mut => ps.push_str("mut "),
                ParamMode::Own => ps.push_str("own "),
            }
            ps.push_str(self.interner.resolve(p.name));
            ps.push_str(": ");
            write_type_ref_with(self.interner, &p.ty, &mut ps);
            if let Some((sym, prop)) = p.derived_len {
                ps.push_str(" = ");
                ps.push_str(self.interner.resolve(sym));
                ps.push('.');
                ps.push_str(match prop {
                    DerivedLenProp::Len => "len",
                    DerivedLenProp::ByteLen => "byte_len",
                });
            }
            param_strs.push(ps);
        }
        let mut tail = String::new();
        if let Some(rt) = &ef.ret_ty {
            tail.push_str(" -> ");
            write_type_ref_with(self.interner, rt, &mut tail);
            write_from_clause(self.interner, &ef.from_params, &mut tail);
        }
        let flat_len = indent as usize
            + head.len()
            + 2
            + param_strs.iter().map(|s| s.len()).sum::<usize>()
            + param_strs.len().saturating_sub(1) * 2
            + tail.len();
        self.push_indent(indent);
        self.out.push_str(&head);
        if param_strs.is_empty() || flat_len <= self.cfg.max_width as usize {
            self.out.push('(');
            for (i, ps) in param_strs.iter().enumerate() {
                if i > 0 {
                    self.out.push_str(", ");
                }
                self.out.push_str(ps);
            }
            self.out.push(')');
        } else {
            self.out.push_str("(\n");
            let p_indent = indent + self.cfg.indent_width;
            for ps in &param_strs {
                self.push_indent(p_indent);
                self.out.push_str(ps);
                self.out.push_str(",\n");
            }
            self.push_indent(indent);
            self.out.push(')');
        }
        self.out.push_str(&tail);
        self.emit_trailing_comment_on_line(self.trivia.line_of(ef.span.end.saturating_sub(1)));
        self.out.push('\n');
    }

    fn format_extern_block(&mut self, eb: &ExternBlockHeader) -> Result<(), FmtError> {
        self.emit_attrs(&eb.attrs, 0);
        self.out.push_str("extern:");
        self.emit_trailing_comment_on_line(self.trivia.line_of(eb.span.start));
        self.out.push('\n');
        let indent = self.cfg.indent_width;
        let mut prev_end = eb.span.start;
        for ef in &eb.fns {
            let first_sp = ef.attrs.first().map(|a| a.span.start).unwrap_or(ef.span.start);
            self.emit_comments_before(first_sp, indent, prev_end);
            self.write_extern_fn_line(ef, indent);
            prev_end = ef.span.end;
        }
        for es in &eb.statics {
            let first_sp = es.attrs.first().map(|a| a.span.start).unwrap_or(es.span.start);
            self.emit_comments_before(first_sp, indent, prev_end);
            self.emit_attrs(&es.attrs, indent);
            self.push_indent(indent);
            self.out.push_str("static ");
            self.out.push_str(self.interner.resolve(es.name));
            self.out.push_str(": ");
            let mut ty_buf = String::new();
            self.write_type_ref(&es.ty, &mut ty_buf);
            self.out.push_str(&ty_buf);
            self.emit_trailing_comment_on_line(self.trivia.line_of(es.span.end));
            self.out.push('\n');
            prev_end = es.span.end;
        }
        Ok(())
    }

    fn format_vtable(&mut self, vt: &VtableHeader) -> Result<(), FmtError> {
        self.emit_attrs(&vt.attrs, 0);
        self.out.push_str("vtable ");
        self.out.push_str(self.interner.resolve(vt.name));
        if let Some(b) = vt.base {
            self.out.push_str(" : ");
            self.out.push_str(self.interner.resolve(b));
        }
        self.out.push(':');
        self.emit_trailing_comment_on_line(self.trivia.line_of(vt.span.start));
        self.out.push('\n');
        let indent = self.cfg.indent_width;
        let mut prev_end = vt.span.start;
        for m in &vt.members {
            match m {
                VtableMember::Field { attrs, name, ty, span } => {
                    let first_sp = attrs.first().map(|a| a.span.start).unwrap_or(span.start);
                    self.emit_comments_before(first_sp, indent, prev_end);
                    self.emit_attrs(attrs, indent);
                    self.push_indent(indent);
                    self.out.push_str(self.interner.resolve(*name));
                    self.out.push_str(": ");
                    write_type_ref_with(self.interner, ty, &mut self.out);
                    self.emit_trailing_comment_on_line(self.trivia.line_of(span.end.saturating_sub(1)));
                    self.out.push('\n');
                    prev_end = span.end;
                }
                VtableMember::Method(ef) => {
                    let first_sp = ef.attrs.first().map(|a| a.span.start).unwrap_or(ef.span.start);
                    self.emit_comments_before(first_sp, indent, prev_end);
                    self.write_extern_fn_line(ef, indent);
                    prev_end = ef.span.end;
                }
            }
        }
        Ok(())
    }

    fn format_objc(&mut self, ob: &ObjcHeader) -> Result<(), FmtError> {
        self.emit_attrs(&ob.attrs, 0);
        self.out.push_str("objc ");
        self.out.push_str(self.interner.resolve(ob.name));
        if let Some(sup) = ob.super_cls {
            self.out.push_str(" : ");
            self.out.push_str(self.interner.resolve(sup));
        }
        self.out.push(':');
        self.emit_trailing_comment_on_line(self.trivia.line_of(ob.span.start));
        self.out.push('\n');
        let indent = self.cfg.indent_width;
        let mut prev_end = ob.span.start;
        for m in &ob.members {
            match m {
                ObjcMember::ExternMethod(ef) => {
                    let first_sp = ef.attrs.first().map(|a| a.span.start).unwrap_or(ef.span.start);
                    self.emit_comments_before(first_sp, indent, prev_end);
                    self.write_extern_fn_line(ef, indent);
                    prev_end = ef.span.end;
                }
                ObjcMember::Method(f) => {
                    let first_sp = f.attrs.first().map(|a| a.span.start).unwrap_or(f.header_span.start);
                    self.emit_comments_before(first_sp, indent, prev_end);
                    self.format_fn_with_indent(f, indent)?;
                    prev_end = f.body_span.end;
                }
            }
        }
        Ok(())
    }

    fn format_static_assert(&mut self, sa: &StaticAssertHeader) -> Result<(), FmtError> {
        let e = self.format_expr_span_doc(sa.expr_span);
        self.render_doc(e, 0);
        self.emit_trailing_comment_on_line(self.trivia.line_of(sa.span.end.saturating_sub(1)));
        self.out.push('\n');
        Ok(())
    }

    fn format_fn(&mut self, f: &FnHeader) -> Result<(), FmtError> {
        self.format_fn_with_indent(f, 0)
    }

    fn format_fn_with_indent(
        &mut self,
        f: &FnHeader,
        base_indent: u32,
    ) -> Result<(), FmtError> {
        self.emit_attrs(&f.attrs, base_indent);

        let kw_prefix = match f.kind {
            crate::ast::FnKind::Normal => "fn ",
            crate::ast::FnKind::Kernel => "kernel ",
            crate::ast::FnKind::Asm(_) => "asm ",
        };
        let mut head = String::from(kw_prefix);
        if base_indent == 0 {
            if let Some(owner) = f.owner_type {
                head.push_str(self.interner.resolve(owner));
                head.push('.');
            }
        }
        head.push_str(self.interner.resolve(f.name));

        let mut tail = String::new();
        if let Some(rt) = &f.ret_ty {
            tail.push_str(" -> ");
            write_type_ref_with(self.interner, rt, &mut tail);
        }
        write_from_clause(self.interner, &f.origin_params, &mut tail);
        tail.push(':');

        if base_indent > 0 {
            self.push_indent(base_indent);
        }
        let header_doc = self.lower_fn_sig_doc(&head, &f.params, &tail);
        self.render_doc(header_doc, base_indent);
        self.emit_trailing_comment_on_line(self.trivia.line_of(f.header_span.end.saturating_sub(1)));
        self.out.push('\n');

        // Parse & format function body reusing scratch buffers
        let mut arena = std::mem::take(&mut self.arena);
        self.diags.clear();
        let body = parse_body_with_scratch(
            self.src,
            f.body_span,
            &mut self.toks,
            &mut arena,
            &mut self.parser_scratch,
            self.interner,
            &mut self.diags,
        );
        if self.diags.has_errors() {
            let errs = self.diags.error_count();
            self.arena = arena;
            return Err(FmtError {
                message: format!(
                    "refusing to format fn `{}`: {errs} parse error(s) in body",
                    self.interner.resolve(f.name),
                ),
            });
        }

        let indent = base_indent + self.cfg.indent_width;
        let mut prev_end = f.header_span.end;
        if body.set_params.len > 0 {
            prev_end = self.format_set_params(&arena, body.set_params, indent, prev_end);
        }
        self.format_stmt_block(&arena, body.stmts, indent, prev_end, f.body_span.end);
        self.arena = arena;
        Ok(())
    }

    fn format_set_params(
        &mut self,
        arena: &AstArena,
        range: IdRange,
        indent: u32,
        mut prev_end: u32,
    ) -> u32 {
        let params = &arena.set_params[range.as_usize()];
        if params.len() == 1 {
            let p = &params[0];
            let sp = set_param_span(p);
            self.emit_comments_before(sp.start, indent, prev_end);
            self.push_indent(indent);
            let kw = self.doc.text("set ");
            let body = self.lower_set_param(arena, p);
            let full = self.doc.concat(kw, body);
            self.render_doc(full, indent);
            self.emit_trailing_comment_on_line(self.trivia.line_of(sp.end.saturating_sub(1)));
            self.out.push('\n');
            sp.end
        } else {
            self.push_indent(indent);
            self.out.push_str("set:\n");
            let inner_indent = indent + self.cfg.indent_width;
            for p in params {
                let sp = set_param_span(p);
                self.emit_comments_before(sp.start, inner_indent, prev_end);
                self.push_indent(inner_indent);
                let body = self.lower_set_param(arena, p);
                self.render_doc(body, inner_indent);
                self.emit_trailing_comment_on_line(self.trivia.line_of(sp.end.saturating_sub(1)));
                self.out.push('\n');
                prev_end = sp.end;
            }
            prev_end
        }
    }

    fn lower_set_param(&mut self, arena: &AstArena, p: &SetParam) -> DocId {
        match p {
            SetParam::Field {
                name,
                ty,
                default_expr,
                ..
            } => {
                let mut prefix = format!("{}: ", self.interner.resolve(*name));
                self.write_type_ref(arena.type_ref(*ty), &mut prefix);
                prefix.push_str(" = ");
                let p_doc = self.doc.text(&prefix);
                let e_doc = self.lower_expr(arena, *default_expr, 0, false);
                self.doc.concat(p_doc, e_doc)
            }
            SetParam::Spread {
                struct_name,
                has_parens,
                has_default,
                overrides,
                alias,
                ..
            } => {
                let mut parts = vec![self
                    .doc
                    .text(&format!("..{}", self.interner.resolve(*struct_name)))];
                if *has_parens {
                    parts.push(self.doc.text("("));
                    let args = &arena.call_args[overrides.as_usize()];
                    for (i, arg) in args.iter().enumerate() {
                        if i > 0 {
                            parts.push(self.doc.text(", "));
                        }
                        parts.push(self.lower_call_arg(arena, arg, false));
                    }
                    if *has_default {
                        if !args.is_empty() {
                            parts.push(self.doc.text(", "));
                        }
                        parts.push(self.doc.text("..default"));
                    }
                    parts.push(self.doc.text(")"));
                }
                if let Some(a) = alias {
                    parts.push(self.doc.text(&format!(" as {}", self.interner.resolve(*a))));
                }
                self.doc.concat_all(&parts)
            }
        }
    }

    fn format_stmt_block(
        &mut self,
        arena: &AstArena,
        stmts: IdRange,
        indent: u32,
        mut prev_end: u32,
        block_end: u32,
    ) {
        let ids = &arena.stmt_ids[stmts.as_usize()];
        for (idx, &stmt_id) in ids.iter().enumerate() {
            let stmt = arena.stmt(stmt_id);
            let before_c = self.next_comment;
            let after_c = self.emit_comments_before(stmt.span.start, indent, prev_end);
            let emitted_c = self.next_comment > before_c;

            if idx > 0 && !emitted_c && !self.out.ends_with("\n\n") {
                if self
                    .trivia
                    .has_blank_line_between(self.src, prev_end, stmt.span.start)
                {
                    self.out.push('\n');
                }
            } else if emitted_c
                && !self.out.ends_with("\n\n")
                && self
                    .trivia
                    .has_blank_line_between(self.src, after_c, stmt.span.start)
            {
                self.out.push('\n');
            }

            self.format_stmt(arena, stmt_id, indent);
            prev_end = stmt.span.end;
        }
        // Emit any trailing comments that belong inside this block (indented at least to this block's level).
        self.emit_comments_before_filtered(block_end, indent, prev_end, indent);
    }

    fn format_stmt(&mut self, arena: &AstArena, stmt_id: StmtId, indent: u32) {
        let stmt = arena.stmt(stmt_id);
        if stmt.is_cold {
            self.push_indent(indent);
            self.out.push_str("@cold\n");
        }
        match &stmt.kind {
            StmtKind::VarDecl {
                is_mut,
                name,
                ty,
                init,
                align,
            } => {
                if let Some(a) = align {
                    self.push_indent(indent);
                    if *a == 0 {
                        self.out.push_str("@cache_align\n");
                    } else {
                        let _ = writeln!(self.out, "@align({a})");
                    }
                }
                self.push_indent(indent);
                let mut prefix = String::new();
                if *is_mut {
                    prefix.push_str("mut ");
                }
                prefix.push_str(self.interner.resolve(*name));
                if let Some(ty_id) = ty {
                    prefix.push_str(": ");
                    self.write_type_ref(arena.type_ref(*ty_id), &mut prefix);
                }
                prefix.push_str(" = ");
                let p_doc = self.doc.text(&prefix);
                let e_doc = self.lower_expr(arena, *init, 0, false);
                let full = self.doc.concat(p_doc, e_doc);
                self.render_doc(full, indent);
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(stmt.span.end.saturating_sub(1)),
                );
                self.out.push('\n');
            }
            StmtKind::Assign {
                op,
                target,
                value,
                is_stream,
            } => {
                if *is_stream {
                    self.push_indent(indent);
                    self.out.push_str("@stream\n");
                }
                self.push_indent(indent);
                let lhs = self.lower_expr(arena, *target, 0, false);
                let op_doc = self.doc.text(&format!(" {} ", assign_op_str(*op)));
                let rhs = self.lower_expr(arena, *value, 0, false);
                let full = self.doc.concat_all(&[lhs, op_doc, rhs]);
                self.render_doc(full, indent);
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(stmt.span.end.saturating_sub(1)),
                );
                self.out.push('\n');
            }
            StmtKind::StructDestruct {
                pkg_alias,
                struct_name,
                targets,
                has_rest,
                value,
            } => {
                self.push_indent(indent);
                let t_slice = &arena.struct_targets[targets.as_usize()];
                let n_items = t_slice.len() + usize::from(*has_rest);
                let mut buf = String::new();
                if let Some(pkg) = pkg_alias {
                    buf.push_str(self.interner.resolve(*pkg));
                    buf.push('.');
                }
                buf.push_str(self.interner.resolve(*struct_name));
                buf.push('(');
                let lhs_doc = if n_items == 0 {
                    buf.push_str(") = ");
                    self.doc.text(&buf)
                } else {
                    let open = self.doc.text(&buf);
                    let mut inner = self.doc.empty();
                    let is_single = n_items == 1;
                    for (idx, t) in t_slice.iter().enumerate() {
                        if idx > 0 {
                            buf.push_str(", ");
                        }
                        let item_start = buf.len();
                        if t.is_wildcard {
                            buf.push_str(self.interner.resolve(t.field));
                            buf.push_str(": _");
                        } else if t.binding == t.field {
                            if t.is_mut {
                                buf.push_str("mut ");
                            }
                            buf.push_str(self.interner.resolve(t.field));
                        } else {
                            buf.push_str(self.interner.resolve(t.field));
                            buf.push_str(": ");
                            if t.is_mut {
                                buf.push_str("mut ");
                            }
                            buf.push_str(self.interner.resolve(t.binding));
                        }
                        let hl = self.doc.hardline();
                        let id = self.doc.text(&buf[item_start..]);
                        if is_single {
                            inner = self.doc.concat_all(&[inner, hl, id]);
                        } else {
                            let comma = self.doc.text(",");
                            inner = self.doc.concat_all(&[inner, hl, id, comma]);
                        }
                    }
                    if *has_rest {
                        if !t_slice.is_empty() {
                            buf.push_str(", ");
                        }
                        buf.push_str("..");
                        let hl = self.doc.hardline();
                        let id = self.doc.text("..");
                        if is_single {
                            inner = self.doc.concat_all(&[inner, hl, id]);
                        } else {
                            let comma = self.doc.text(",");
                            inner = self.doc.concat_all(&[inner, hl, id, comma]);
                        }
                    }
                    buf.push_str(") = ");
                    let flat = self.doc.text(&buf);
                    let nested = self.doc.nest(self.cfg.indent_width as i32, inner);
                    let close_hl = self.doc.hardline();
                    let close = self.doc.text(") = ");
                    let multi = self.doc.concat_all(&[open, nested, close_hl, close]);
                    let multi = if is_single {
                        self.doc.penalize(3, multi)
                    } else {
                        multi
                    };
                    self.doc.choice(flat, multi)
                };
                let rhs = self.lower_expr(arena, *value, 0, false);
                let full = self.doc.concat_all(&[lhs_doc, rhs]);
                self.render_doc(full, indent);
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(stmt.span.end.saturating_sub(1)),
                );
                self.out.push('\n');
            }
            StmtKind::MultiAssign { targets, values } => {
                self.push_indent(indent);
                let t_slice = &arena.multi_targets[targets.as_usize()];
                let had_parens = self
                    .src
                    .as_bytes()
                    .get(stmt.span.start as usize)
                    .copied()
                    == Some(b'(');
                let mut lhs = String::new();
                if had_parens {
                    lhs.push('(');
                }
                for (i, t) in t_slice.iter().enumerate() {
                    if i > 0 {
                        lhs.push_str(", ");
                    }
                    if t.is_wildcard {
                        lhs.push('_');
                    } else {
                        if t.is_mut {
                            lhs.push_str("mut ");
                        }
                        lhs.push_str(self.interner.resolve(t.name));
                        if let Some(ty_id) = t.ty {
                            lhs.push_str(": ");
                            self.write_type_ref(arena.type_ref(ty_id), &mut lhs);
                        }
                    }
                }
                if had_parens {
                    lhs.push(')');
                }
                lhs.push_str(" = ");
                let mut parts = vec![self.doc.text(&lhs)];
                let v_ids = &arena.expr_ids[values.as_usize()];
                for (i, &v) in v_ids.iter().enumerate() {
                    if i > 0 {
                        parts.push(self.doc.text(", "));
                    }
                    parts.push(self.lower_expr(arena, v, 0, false));
                }
                let full = self.doc.concat_all(&parts);
                self.render_doc(full, indent);
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(stmt.span.end.saturating_sub(1)),
                );
                self.out.push('\n');
            }
            StmtKind::Return(vals) => {
                self.push_indent(indent);
                let v_ids = &arena.expr_ids[vals.as_usize()];
                if v_ids.is_empty() {
                    self.out.push_str("return");
                } else {
                    let mut parts = vec![self.doc.text("return ")];
                    for (i, &v) in v_ids.iter().enumerate() {
                        if i > 0 {
                            parts.push(self.doc.text(", "));
                        }
                        parts.push(self.lower_expr(arena, v, 0, false));
                    }
                    let full = self.doc.concat_all(&parts);
                    self.render_doc(full, indent);
                }
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(stmt.span.end.saturating_sub(1)),
                );
                self.out.push('\n');
            }
            StmtKind::Break => {
                self.push_indent(indent);
                self.out.push_str("break");
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(stmt.span.end.saturating_sub(1)),
                );
                self.out.push('\n');
            }
            StmtKind::Continue => {
                self.push_indent(indent);
                self.out.push_str("continue");
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(stmt.span.end.saturating_sub(1)),
                );
                self.out.push('\n');
            }
            StmtKind::Defer(e) => {
                self.push_indent(indent);
                let kw = self.doc.text("defer ");
                let ed = self.lower_expr(arena, *e, 0, false);
                let full = self.doc.concat(kw, ed);
                self.render_doc(full, indent);
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(stmt.span.end.saturating_sub(1)),
                );
                self.out.push('\n');
            }
            StmtKind::With {
                is_mut,
                expr,
                alias,
                body,
            } => {
                self.push_indent(indent);
                let kw = if *is_mut { "with mut " } else { "with " };
                let suffix = match alias {
                    Some(a) => format!(" as {}:", self.interner.resolve(*a)),
                    None => String::from(":"),
                };
                let hdr_doc = self.lower_block_header_expr(arena, kw, *expr, &suffix);
                self.render_doc(hdr_doc, indent);
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(arena.expr(*expr).span.end.saturating_sub(1)),
                );
                self.out.push('\n');
                self.format_stmt_block(
                    arena,
                    *body,
                    indent + self.cfg.indent_width,
                    arena.expr(*expr).span.end,
                    stmt.span.end,
                );
            }
            StmtKind::LoopInfinite { body } => {
                self.push_indent(indent);
                self.out.push_str("loop:");
                self.emit_trailing_comment_on_line(self.trivia.line_of(stmt.span.start));
                self.out.push('\n');
                self.format_stmt_block(
                    arena,
                    *body,
                    indent + self.cfg.indent_width,
                    stmt.span.start,
                    stmt.span.end,
                );
            }
            StmtKind::LoopCond { cond, body } => {
                self.push_indent(indent);
                let hdr = self.lower_block_header_expr(arena, "loop ", *cond, ":");
                self.render_doc(hdr, indent);
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(arena.expr(*cond).span.end.saturating_sub(1)),
                );
                self.out.push('\n');
                self.format_stmt_block(
                    arena,
                    *body,
                    indent + self.cfg.indent_width,
                    arena.expr(*cond).span.end,
                    stmt.span.end,
                );
            }
            StmtKind::LoopFor(fl_idx) => {
                let ForLoopData {
                    is_simd,
                    is_stream,
                    uniform_skip,
                    simd_width,
                    var,
                    extra_vars,
                    iter,
                    filter,
                    body,
                } = &arena.for_loops[*fl_idx as usize];
                if *is_stream {
                    self.push_indent(indent);
                    self.out.push_str("@stream\n");
                }
                if *uniform_skip {
                    self.push_indent(indent);
                    self.out.push_str("@uniform_skip\n");
                }
                if *is_simd && *simd_width > 0 {
                    self.push_indent(indent);
                    let _ = writeln!(self.out, "@lanes({simd_width})");
                }
                self.push_indent(indent);
                let mut prefix = String::new();
                if *is_simd {
                    prefix.push_str("simd ");
                }
                prefix.push_str("loop ");
                let had_var_parens = {
                    let s = stmt.span.start as usize;
                    let e = (arena.expr(*iter).span.start as usize).min(self.src.len());
                    if s < e {
                        let hdr = &self.src[s..e];
                        hdr.find("loop")
                            .map(|idx| hdr[idx + 4..].trim_start().starts_with('('))
                            .unwrap_or(false)
                    } else {
                        false
                    }
                };
                if had_var_parens {
                    prefix.push('(');
                }
                prefix.push_str(self.interner.resolve(*var));
                for &ev in &arena.loop_vars[extra_vars.as_usize()] {
                    prefix.push_str(", ");
                    prefix.push_str(self.interner.resolve(ev));
                }
                if had_var_parens {
                    prefix.push(')');
                }
                prefix.push_str(" in ");
                let mut parts = vec![self.doc.text(&prefix), self.lower_expr(arena, *iter, 0, false)];
                if let Some(flt) = filter {
                    parts.push(self.doc.text(" where "));
                    parts.push(self.lower_expr(arena, *flt, 0, false));
                }
                parts.push(self.doc.text(":"));
                let full = self.doc.concat_all(&parts);
                self.render_doc(full, indent);
                let hdr_end = filter
                    .map(|f| arena.expr(f).span.end)
                    .unwrap_or_else(|| arena.expr(*iter).span.end);
                self.emit_trailing_comment_on_line(self.trivia.line_of(hdr_end.saturating_sub(1)));
                self.out.push('\n');
                self.format_stmt_block(
                    arena,
                    *body,
                    indent + self.cfg.indent_width,
                    hdr_end,
                    stmt.span.end,
                );
            }
            StmtKind::ParLoop(pl_idx) => {
                let ParLoopData {
                    is_simd,
                    is_stream,
                    uniform_skip,
                    simd_width,
                    index_var,
                    var_mut,
                    var,
                    iter,
                    filter,
                    reductions,
                    body,
                } = &arena.par_loops[*pl_idx as usize];
                if *is_stream {
                    self.push_indent(indent);
                    self.out.push_str("@stream\n");
                }
                if *uniform_skip {
                    self.push_indent(indent);
                    self.out.push_str("@uniform_skip\n");
                }
                if *is_simd && *simd_width > 0 {
                    self.push_indent(indent);
                    let _ = writeln!(self.out, "@lanes({simd_width})");
                }
                self.push_indent(indent);
                let mut prefix = String::from("par ");
                if *is_simd {
                    prefix.push_str("simd ");
                }
                prefix.push_str("loop ");
                if let Some(iv) = index_var {
                    prefix.push_str(self.interner.resolve(*iv));
                    prefix.push_str(", ");
                }
                if *var_mut {
                    prefix.push_str("mut ");
                }
                prefix.push_str(self.interner.resolve(*var));
                prefix.push_str(" in ");
                let mut parts = vec![self.doc.text(&prefix), self.lower_expr(arena, *iter, 0, false)];
                if let Some(flt) = filter {
                    parts.push(self.doc.text(" where "));
                    parts.push(self.lower_expr(arena, *flt, 0, false));
                }
                let reds = &arena.reductions[reductions.as_usize()];
                if !reds.is_empty() {
                    let mut rs = String::from(" with ");
                    for (i, r) in reds.iter().enumerate() {
                        if i > 0 {
                            rs.push_str(", ");
                        }
                        let _ = write!(
                            rs,
                            "{}({})",
                            reduce_op_str(r.op),
                            self.interner.resolve(r.var)
                        );
                    }
                    parts.push(self.doc.text(&rs));
                }
                parts.push(self.doc.text(":"));
                let full = self.doc.concat_all(&parts);
                self.render_doc(full, indent);
                let hdr_end = filter
                    .map(|f| arena.expr(f).span.end)
                    .unwrap_or_else(|| arena.expr(*iter).span.end);
                self.emit_trailing_comment_on_line(self.trivia.line_of(hdr_end.saturating_sub(1)));
                self.out.push('\n');
                self.format_stmt_block(
                    arena,
                    *body,
                    indent + self.cfg.indent_width,
                    hdr_end,
                    stmt.span.end,
                );
            }
            StmtKind::Parallel { body } => {
                self.push_indent(indent);
                self.out.push_str("parallel:\n");
                self.format_stmt_block(
                    arena,
                    *body,
                    indent + self.cfg.indent_width,
                    stmt.span.start,
                    stmt.span.end,
                );
            }
            StmtKind::Unsafe { body } => {
                self.push_indent(indent);
                self.out.push_str("unsafe:\n");
                self.format_stmt_block(
                    arena,
                    *body,
                    indent + self.cfg.indent_width,
                    stmt.span.start,
                    stmt.span.end,
                );
            }
            StmtKind::Profile { tag, body } => {
                self.push_indent(indent);
                let tag_str = &self.src[tag.start as usize..tag.end as usize];
                let _ = writeln!(self.out, "profile {tag_str}:");
                self.format_stmt_block(
                    arena,
                    *body,
                    indent + self.cfg.indent_width,
                    tag.end,
                    stmt.span.end,
                );
            }
            StmtKind::Expr(eid) => {
                self.format_expr_stmt(arena, *eid, indent, stmt.span.end);
            }
        }
    }

    fn format_expr_stmt(&mut self, arena: &AstArena, eid: ExprId, indent: u32, stmt_end: u32) {
        match &arena.expr(eid).kind {
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                uniform_skip,
            } => {
                self.format_if_stmt(
                    arena,
                    *cond,
                    *then_stmts,
                    *else_stmts,
                    *uniform_skip,
                    indent,
                    false,
                    stmt_end,
                );
            }
            ExprKind::Match { scrutinee, arms } => {
                self.push_indent(indent);
                let kw = self.doc.text("match ");
                let sc = self.lower_expr(arena, *scrutinee, 0, false);
                let col = self.doc.text(":");
                let full = self.doc.concat_all(&[kw, sc, col]);
                self.render_doc(full, indent);
                self.emit_trailing_comment_on_line(
                    self.trivia
                        .line_of(arena.expr(*scrutinee).span.end.saturating_sub(1)),
                );
                self.out.push('\n');
                let arm_indent = indent + self.cfg.indent_width;
                let arms_slice = &arena.match_arms[arms.as_usize()];
                let mut prev_end = arena.expr(*scrutinee).span.end;
                for arm in arms_slice {
                    self.emit_comments_before(arm.span.start, arm_indent, prev_end);
                    self.format_match_arm(arena, arm, arm_indent);
                    prev_end = arm.span.end;
                }
            }
            _ => {
                self.push_indent(indent);
                let doc = self.lower_expr(arena, eid, 0, false);
                self.render_doc(doc, indent);
                self.emit_trailing_comment_on_line(
                    self.trivia.line_of(stmt_end.saturating_sub(1)),
                );
                self.out.push('\n');
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn format_if_stmt(
        &mut self,
        arena: &AstArena,
        cond: ExprId,
        then_stmts: IdRange,
        else_stmts: IdRange,
        uniform_skip: bool,
        indent: u32,
        is_else_if: bool,
        stmt_end: u32,
    ) {
        if uniform_skip && !is_else_if {
            self.push_indent(indent);
            self.out.push_str("@uniform_skip\n");
        }
        self.push_indent(indent);
        let kw = if is_else_if { "else if " } else { "if " };
        let hdr = self.lower_block_header_expr(arena, kw, cond, ":");
        self.render_doc(hdr, indent);
        self.emit_trailing_comment_on_line(
            self.trivia.line_of(arena.expr(cond).span.end.saturating_sub(1)),
        );
        self.out.push('\n');

        let then_end = if else_stmts.len > 0 {
            arena
                .stmt(arena.stmt_ids[else_stmts.start as usize])
                .span
                .start
        } else {
            stmt_end
        };
        self.format_stmt_block(
            arena,
            then_stmts,
            indent + self.cfg.indent_width,
            arena.expr(cond).span.end,
            then_end,
        );

        if else_stmts.len > 0 {
            let else_ids = &arena.stmt_ids[else_stmts.as_usize()];
            if else_ids.len() == 1 {
                if let StmtKind::Expr(eid) = arena.stmt(else_ids[0]).kind {
                    if let ExprKind::If {
                        cond: c2,
                        then_stmts: t2,
                        else_stmts: e2,
                        uniform_skip: u2,
                    } = arena.expr(eid).kind
                    {
                        self.format_if_stmt(arena, c2, t2, e2, u2, indent, true, stmt_end);
                        return;
                    }
                }
            }
            self.push_indent(indent);
            self.out.push_str("else:\n");
            let first_else = arena.stmt(else_ids[0]).span.start;
            self.format_stmt_block(
                arena,
                else_stmts,
                indent + self.cfg.indent_width,
                first_else,
                stmt_end,
            );
        }
    }

    fn format_match_arm(&mut self, arena: &AstArena, arm: &MatchArm, indent: u32) {
        self.push_indent(indent);
        let mut pat_str = String::new();
        self.write_pat(arena, arm.pat, &mut pat_str);
        let pat_doc = self.doc.text(&pat_str);
        let mut head_parts = vec![pat_doc];
        if let Some(g) = arm.guard {
            head_parts.push(self.doc.text(" if "));
            head_parts.push(self.lower_expr(arena, g, 0, false));
        }
        head_parts.push(self.doc.text(":"));

        let body_ids = &arena.stmt_ids[arm.body.as_usize()];
        // Single simple expression/return/break/continue arm can stay inline if it fits.
        let can_inline = body_ids.len() == 1
            && !matches!(
                arena.stmt(body_ids[0]).kind,
                StmtKind::With { .. }
                    | StmtKind::LoopInfinite { .. }
                    | StmtKind::LoopCond { .. }
                    | StmtKind::LoopFor(_)
                    | StmtKind::ParLoop(_)
                    | StmtKind::Parallel { .. }
                    | StmtKind::Unsafe { .. }
                    | StmtKind::Profile { .. }
            )
            && !matches!(
                arena.stmt(body_ids[0]).kind,
                StmtKind::Expr(e) if matches!(arena.expr(e).kind, ExprKind::If { .. } | ExprKind::Match { .. })
            );

        if can_inline {
            if let Some(inline_doc) = self.try_lower_inline_stmt(arena, body_ids[0]) {
                let head_doc = self.doc.concat_all(&head_parts);
                let sp_doc = self.doc.text(" ");
                let inline = self.doc.concat_all(&[head_doc, sp_doc, inline_doc]);
                if self
                    .solver
                    .try_render_single_line(&self.doc, inline, indent, &mut self.out)
                {
                    self.doc.clear();
                    self.emit_trailing_comment_on_line(
                        self.trivia.line_of(arm.span.end.saturating_sub(1)),
                    );
                    self.out.push('\n');
                    return;
                }
            }
        }

        let head = self.doc.concat_all(&head_parts);
        self.render_doc(head, indent);
        self.out.push('\n');
        self.format_stmt_block(
            arena,
            arm.body,
            indent + self.cfg.indent_width,
            arm.span.start,
            arm.span.end,
        );
    }

    fn try_lower_inline_stmt(&mut self, arena: &AstArena, stmt_id: StmtId) -> Option<DocId> {
        let stmt = arena.stmt(stmt_id);
        match &stmt.kind {
            StmtKind::Break => Some(self.doc.text("break")),
            StmtKind::Continue => Some(self.doc.text("continue")),
            StmtKind::Expr(e) => Some(self.lower_expr(arena, *e, 0, false)),
            StmtKind::Return(vals) => {
                let v_ids = &arena.expr_ids[vals.as_usize()];
                if v_ids.is_empty() {
                    Some(self.doc.text("return"))
                } else {
                    let mut parts = vec![self.doc.text("return ")];
                    for (i, &v) in v_ids.iter().enumerate() {
                        if i > 0 {
                            parts.push(self.doc.text(", "));
                        }
                        parts.push(self.lower_expr(arena, v, 0, false));
                    }
                    Some(self.doc.concat_all(&parts))
                }
            }
            StmtKind::Assign {
                op,
                target,
                value,
                is_stream: false,
            } => {
                let lhs = self.lower_expr(arena, *target, 0, false);
                let op_doc = self.doc.text(&format!(" {} ", assign_op_str(*op)));
                let rhs = self.lower_expr(arena, *value, 0, false);
                Some(self.doc.concat_all(&[lhs, op_doc, rhs]))
            }
            _ => None,
        }
    }

    fn lower_inline_block(&mut self, arena: &AstArena, stmts: IdRange) -> DocId {
        let mut inner = self.doc.empty();
        for &sid in &arena.stmt_ids[stmts.as_usize()] {
            let hl = self.doc.hardline();
            let sd = self.try_lower_inline_stmt(arena, sid).unwrap_or_else(|| {
                let sp = arena.stmt(sid).span;
                self.doc
                    .text(self.src[sp.start as usize..sp.end as usize].trim())
            });
            inner = self.doc.concat_all(&[inner, hl, sd]);
        }
        self.doc.nest(self.cfg.indent_width as i32, inner)
    }

    // -----------------------------------------------------------------------
    // Block Header Expressions (`with` / `if` / `loop`):
    // Flat when fitting max_width; parenthesized + dot-aligned when multi-line!
    // -----------------------------------------------------------------------

    fn lower_block_header_expr(
        &mut self,
        arena: &AstArena,
        kw: &str,
        expr: ExprId,
        suffix: &str,
    ) -> DocId {
        // Strip redundant outer parens if the user already wrote `with (...)`
        let inner = match arena.expr(expr).kind {
            ExprKind::Paren(e) => e,
            _ => expr,
        };

        // Option 1: Single-line flat (no parens)
        let flat_kw = self.doc.text(kw);
        let flat_expr = self.lower_expr(arena, inner, 0, true);
        let flat_suf = self.doc.text(suffix);
        let flat = self.doc.concat_all(&[flat_kw, flat_expr, flat_suf]);

        // Option 2: Parenthesized with dot-alignment inside `(...)`
        let paren_open = self.doc.text(&format!("{kw}("));
        let wrapped_expr = self.lower_expr_for_paren_header(arena, inner);
        let paren_close = self.doc.text(&format!("){suffix}"));
        let paren = self.doc.concat_all(&[paren_open, wrapped_expr, paren_close]);
        // Slight penalty on parenthesized form so single-line flat always wins when it fits!
        let paren = self.doc.penalize(2, paren);

        self.doc.choice(flat, paren)
    }

    /// Lowers an expression inside a parenthesized block header `with (...)` / `if (...)`.
    /// Fluent chains align their leading `.` directly under the receiver's first `.`!
    fn lower_expr_for_paren_header(&mut self, arena: &AstArena, expr: ExprId) -> DocId {
        if let Some((root, steps)) = extract_chain(arena, expr) {
            if steps.len() >= 2 {
                return self.lower_chain_doc(arena, root, &steps, true);
            }
        }
        self.lower_expr(arena, expr, 0, false)
    }

    // -----------------------------------------------------------------------
    // Expressions & Fluent Builder Chains (Policy 3: Bin-packed + Dot-aligned)
    // -----------------------------------------------------------------------

    fn format_expr_span_doc(&mut self, sp: Span) -> DocId {
        let mut arena = std::mem::take(&mut self.arena);
        arena.clear();
        self.diags.clear();
        let res = if let Some(eid) = parse_expr_span_with_scratch(
            self.src,
            sp,
            &mut self.toks,
            &mut arena,
            &mut self.parser_scratch,
            self.interner,
            &mut self.diags,
        ) {
            if !self.diags.has_errors() {
                Some(self.lower_expr(&arena, eid, 0, false))
            } else {
                None
            }
        } else {
            None
        };
        self.arena = arena;
        res.unwrap_or_else(|| {
            self.doc
                .text(self.src[sp.start as usize..sp.end as usize].trim())
        })
    }

    fn lower_bin_chain_doc(
        &mut self,
        arena: &AstArena,
        op: BinOp,
        operands: &[ExprId],
    ) -> DocId {
        let prec = bin_op_prec(op);
        let op_str = bin_op_str(op);

        // Flat form: `a || b || c`
        let mut flat_parts = Vec::with_capacity(operands.len() * 2);
        for (i, &oid) in operands.iter().enumerate() {
            if i > 0 {
                flat_parts.push(self.doc.text(&format!(" {op_str} ")));
            }
            flat_parts.push(self.lower_expr(arena, oid, prec, true));
        }
        let flat = self.doc.concat_all(&flat_parts);

        // Parenthesized wrapped form:
        // (a || b
        //     || c || d)
        let open = self.doc.text("(");
        let first = self.lower_expr(arena, operands[0], prec, false);
        let mut rest = first;
        for &oid in &operands[1..] {
            let od = self.lower_expr(arena, oid, prec, false);
            let stay_sep = self.doc.text(&format!(" {op_str} "));
            let stay = self.doc.concat(stay_sep, od);
            let hl = self.doc.hardline();
            let brk_sep = self.doc.text(&format!("{op_str} "));
            let brk = self.doc.concat_all(&[hl, brk_sep, od]);
            let ch = self.doc.choice(stay, brk);
            rest = self.doc.concat(rest, ch);
        }
        let nested = self.doc.nest(self.cfg.indent_width as i32, rest);
        let close = self.doc.text(")");
        let wrapped = self.doc.concat_all(&[open, nested, close]);
        let wrapped = self.doc.penalize(2, wrapped);

        self.doc.choice(flat, wrapped)
    }

    /// Lowers a fluent method/field chain `root.step0.step1...` with:
    /// - **Dot alignment**: aligns continuation `.` directly under the first `.` after `root`
    ///   (or `+4` if `root` is a complex call like `icon(ui, ic)` where we align cleanly).
    /// - **Policy 3 (Bin-packed / balanced wrapping)**: at each `.step` boundary, the Pareto
    ///   solver chooses between staying on the current line vs breaking to the aligned `.` column.
    fn lower_chain_doc(
        &mut self,
        arena: &AstArena,
        root: ExprId,
        steps: &[ChainStep],
        in_paren_header: bool,
    ) -> DocId {
        let root_doc = self.lower_expr(arena, root, 100, false);
        let step_docs: Vec<DocId> = steps
            .iter()
            .map(|s| self.lower_chain_step(arena, s, false))
            .collect();

        // Check if `root` is a simple identifier like `ui` so `ui.flow_down()` aligns subsequent
        // `.bounds(...)` directly under the `.` of `.flow_down()`!
        let root_is_simple_ident = matches!(arena.expr(root).kind, ExprKind::Ident(_));

        if root_is_simple_ident && steps.len() >= 2 {
            // `ui` + Align(`.flow_down()` + bin-packed `.bounds()...`)
            let first = step_docs[0];
            let mut rest = first;
            for &sd in &step_docs[1..] {
                let stay = sd;
                let hl = self.doc.hardline();
                let brk = self.doc.concat(hl, sd);
                let choice = self.doc.choice(stay, brk);
                rest = self.doc.concat(rest, choice);
            }
            let aligned_rest = self.doc.align(rest);
            self.doc.concat(root_doc, aligned_rest)
        } else {
            // e.g. `text_style().padlr(12).padtb(6)` or `icon(ui, ic).style(btn).clicked`
            let mut rest = self.doc.empty();
            for (i, &sd) in step_docs.iter().enumerate() {
                if i == 0 && !in_paren_header {
                    // Allow breaking even before the first `.` on long receivers
                    let stay = sd;
                    let hl = self.doc.hardline();
                    let brk = self.doc.concat(hl, sd);
                    rest = self.doc.choice(stay, brk);
                } else {
                    let stay = sd;
                    let hl = self.doc.hardline();
                    let brk = self.doc.concat(hl, sd);
                    let choice = self.doc.choice(stay, brk);
                    rest = self.doc.concat(rest, choice);
                }
            }
            let nested_rest = self.doc.nest(self.cfg.indent_width as i32, rest);
            self.doc.concat(root_doc, nested_rest)
        }
    }

    fn lower_chain_step(&mut self, arena: &AstArena, step: &ChainStep, flat: bool) -> DocId {
        match step {
            ChainStep::Field(sym) => self.doc.text(&format!(".{}", self.interner.resolve(*sym))),
            ChainStep::Method { name, args, spread } => {
                let prefix = self.doc.text(&format!(".{}", self.interner.resolve(*name)));
                let args_doc = self.lower_arg_list(arena, *args, *spread, flat);
                self.doc.concat(prefix, args_doc)
            }
        }
    }

    fn lower_arg_list(
        &mut self,
        arena: &AstArena,
        args: IdRange,
        spread: Option<StructSpread>,
        flat_only: bool,
    ) -> DocId {
        let arg_slice = &arena.call_args[args.as_usize()];
        if arg_slice.is_empty() && spread.is_none() {
            return self.doc.text("()");
        }

        // Flat form: `(..base, a, b)` or `(a, b, ..default)`
        let spread_first = matches!(spread, Some(StructSpread::Base(_)));
        let mut flat_parts = vec![self.doc.text("(")];
        let mut has_prev = false;
        if spread_first {
            if let Some(sp) = spread {
                flat_parts.push(self.lower_spread(arena, sp, true));
                has_prev = true;
            }
        }
        for a in arg_slice {
            if has_prev {
                flat_parts.push(self.doc.text(", "));
            }
            flat_parts.push(self.lower_call_arg(arena, a, true));
            has_prev = true;
        }
        if !spread_first {
            if let Some(sp) = spread {
                if has_prev {
                    flat_parts.push(self.doc.text(", "));
                }
                flat_parts.push(self.lower_spread(arena, sp, true));
            }
        }
        flat_parts.push(self.doc.text(")"));
        let flat = self.doc.concat_all(&flat_parts);

        if flat_only {
            return flat;
        }

        // Multi-line form
        let is_single_arg = arg_slice.len() == 1 && spread.is_none();
        let open = self.doc.text("(");
        let mut inner = self.doc.empty();
        if spread_first {
            if let Some(sp) = spread {
                let hl = self.doc.hardline();
                let sd = self.lower_spread(arena, sp, false);
                let comma = self.doc.text(",");
                inner = self.doc.concat_all(&[inner, hl, sd, comma]);
            }
        }
        for a in arg_slice {
            let hl = self.doc.hardline();
            let ad = self.lower_call_arg(arena, a, false);
            if is_single_arg {
                inner = self.doc.concat_all(&[inner, hl, ad]);
            } else {
                let comma = self.doc.text(",");
                inner = self.doc.concat_all(&[inner, hl, ad, comma]);
            }
        }
        if !spread_first {
            if let Some(sp) = spread {
                let hl = self.doc.hardline();
                let sd = self.lower_spread(arena, sp, false);
                inner = self.doc.concat_all(&[inner, hl, sd]);
            }
        }
        let nested = self.doc.nest(self.cfg.indent_width as i32, inner);
        let close_hl = self.doc.hardline();
        let close = self.doc.text(")");
        let multi = self.doc.concat_all(&[open, nested, close_hl, close]);
        let multi = if is_single_arg {
            self.doc.penalize(3, multi)
        } else {
            multi
        };

        self.doc.choice(flat, multi)
    }

    fn lower_call_arg(&mut self, arena: &AstArena, arg: &CallArg, flat: bool) -> DocId {
        let mut prefix = String::new();
        if let Some(name) = arg.name {
            prefix.push_str(self.interner.resolve(name));
            prefix.push_str(": ");
        }
        match arg.mode {
            ParamMode::Borrow => {}
            ParamMode::Mut => prefix.push_str("mut "),
            ParamMode::Own => prefix.push_str("own "),
        }
        let p_doc = self.doc.text(&prefix);
        let e_doc = self.lower_expr(arena, arg.expr, 0, flat);
        self.doc.concat(p_doc, e_doc)
    }

    fn lower_spread(&mut self, arena: &AstArena, sp: StructSpread, flat: bool) -> DocId {
        match sp {
            StructSpread::Default => self.doc.text("..default"),
            StructSpread::Base(e) => {
                let d = self.doc.text("..");
                let ed = self.lower_expr(arena, e, 0, flat);
                self.doc.concat(d, ed)
            }
        }
    }

    fn lower_expr(
        &mut self,
        arena: &AstArena,
        eid: ExprId,
        parent_prec: u8,
        flat: bool,
    ) -> DocId {
        let expr = arena.expr(eid);
        if matches!(expr.kind, ExprKind::Call { .. } | ExprKind::Field(_, _)) {
            if let Some((root, steps)) = extract_chain(arena, eid) {
                if flat {
                    let mut parts = Vec::with_capacity(steps.len() + 1);
                    parts.push(self.lower_expr(arena, root, 100, true));
                    for step in &steps {
                        parts.push(self.lower_chain_step(arena, step, true));
                    }
                    return self.doc.concat_all(&parts);
                }
                // Only break fluent chains that have >= 2 steps starting from the first method call.
                // Never split a plain field-prefix call like `app.out.played_frames()`.
                if let Some(first_method) = steps
                    .iter()
                    .position(|s| matches!(s, ChainStep::Method { .. }))
                {
                    if steps.len() - first_method >= 2 {
                        return self.lower_chain_doc(arena, root, &steps, false);
                    }
                }
            }
        }
        // Long flat binary chains (`||`, `&&`, `|`) can wrap cleanly inside parentheses when
        // they overflow `max_width`, avoiding awkward mid-field breaks.
        if !flat && parent_prec == 0 {
            let inner_id = match expr.kind {
                ExprKind::Paren(inner) => inner,
                _ => eid,
            };
            if let ExprKind::Binary(op, _, _) = arena.expr(inner_id).kind {
                if matches!(op, BinOp::Or | BinOp::And | BinOp::BitOr) {
                    let mut operands = Vec::new();
                    collect_bin_chain(arena, inner_id, op, &mut operands);
                    if operands.len() >= 3 {
                        return self.lower_bin_chain_doc(arena, op, &operands);
                    }
                }
            }
        }
        match &expr.kind {
            ExprKind::Int(n, suf) => {
                let raw = self.raw_span_or(expr.span, || format!("{n}{}", suf.as_str()));
                self.doc.text(&raw)
            }
            ExprKind::IntWide(idx, suf) => {
                let n = arena.wide_ints[*idx as usize];
                let raw = self.raw_span_or(expr.span, || format!("{n}{}", suf.as_str()));
                self.doc.text(&raw)
            }
            ExprKind::Float(f, suf) => {
                let raw = self.raw_span_or(expr.span, || format!("{f}{}", suf.as_str()));
                self.doc.text(&raw)
            }
            ExprKind::Bool(b) => self.doc.text(if *b { "true" } else { "false" }),
            ExprKind::Char(c) => {
                let raw = self.raw_span_or(expr.span, || {
                    format!("'{}'", char::from_u32(*c).unwrap_or('\u{FFFD}'))
                });
                self.doc.text(&raw)
            }
            ExprKind::Byte(b) => {
                let raw = self.raw_span_or(expr.span, || format!("b'{}'", *b as char));
                self.doc.text(&raw)
            }
            ExprKind::Str(sp) => {
                self.doc.text(&self.src[sp.start as usize..sp.end as usize])
            }
            ExprKind::Ident(sym) => self.doc.text(self.interner.resolve(*sym)),
            ExprKind::Paren(inner) => {
                let o = self.doc.text("(");
                let i_flat = self.lower_expr(arena, *inner, 0, true);
                let c = self.doc.text(")");
                let flat_doc = self.doc.concat_all(&[o, i_flat, c]);
                if flat {
                    return flat_doc;
                }
                let o2 = self.doc.text("(");
                let hl1 = self.doc.hardline();
                let i_multi = self.lower_expr(arena, *inner, 0, false);
                let inner_nl = self.doc.concat(hl1, i_multi);
                let nested = self.doc.nest(self.cfg.indent_width as i32, inner_nl);
                let hl2 = self.doc.hardline();
                let c2 = self.doc.text(")");
                let multi_doc = self.doc.concat_all(&[o2, nested, hl2, c2]);
                let multi_doc = self.doc.penalize(1, multi_doc);
                self.doc.choice(flat_doc, multi_doc)
            }
            ExprKind::Unary(op, inner) => {
                let op_s = match op {
                    UnOp::Neg => "-",
                    UnOp::Not => "!",
                    UnOp::BitNot => "~",
                };
                let o = self.doc.text(op_s);
                let i = self.lower_expr(arena, *inner, 90, flat);
                self.doc.concat(o, i)
            }
            ExprKind::Binary(op, lhs, rhs) => {
                let prec = bin_op_prec(*op);
                let l = self.lower_expr(arena, *lhs, prec, flat);
                let r = self.lower_expr(arena, *rhs, prec + 1, flat);
                let sep = if matches!(op, BinOp::Range) {
                    self.doc.text("..")
                } else {
                    self.doc.text(&format!(" {} ", bin_op_str(*op)))
                };
                let body = self.doc.concat_all(&[l, sep, r]);
                if prec < parent_prec {
                    let o = self.doc.text("(");
                    let c = self.doc.text(")");
                    self.doc.concat_all(&[o, body, c])
                } else {
                    body
                }
            }
            ExprKind::Call {
                callee,
                args,
                spread,
            } => {
                let c = self.lower_expr(arena, *callee, 100, flat);
                let a = self.lower_arg_list(arena, *args, *spread, flat);
                self.doc.concat(c, a)
            }
            ExprKind::GenericInit { type_ref, args, .. } => {
                let tr = arena.type_ref(*type_ref);
                let mut ts = String::new();
                self.write_type_ref(tr, &mut ts);
                // Preserve `.load` / `.splat` suffix on `Soa[T, N].load(...)` / `Block[T, N].splat(...)`
                let tail_start = tr.span.end as usize;
                let tail_end = expr.span.end as usize;
                if tail_start < tail_end && tail_end <= self.src.len() {
                    let between = &self.src[tail_start..tail_end];
                    if let Some(lp) = between.find('(') {
                        let method = between[..lp].trim();
                        if method.starts_with('.') {
                            ts.push_str(method);
                        }
                    }
                }
                let t = self.doc.text(&ts);
                let a = self.lower_arg_list(arena, *args, None, flat);
                self.doc.concat(t, a)
            }
            ExprKind::Field(base, field) => {
                let b = self.lower_expr(arena, *base, 100, flat);
                let f = self.doc.text(&format!(".{}", self.interner.resolve(*field)));
                self.doc.concat(b, f)
            }
            ExprKind::Index(base, idx) => {
                let b = self.lower_expr(arena, *base, 100, flat);
                let o = self.doc.text("[");
                let i = self.lower_expr(arena, *idx, 0, flat);
                let c = self.doc.text("]");
                self.doc.concat_all(&[b, o, i, c])
            }
            ExprKind::SliceRange { lo, hi } => {
                let dd = self.doc.text("..");
                match (lo, hi) {
                    (None, None) => dd,
                    (Some(l), None) => {
                        let ld = self.lower_expr(arena, *l, 42, flat);
                        self.doc.concat(ld, dd)
                    }
                    (None, Some(h)) => {
                        let hd = self.lower_expr(arena, *h, 0, flat);
                        self.doc.concat(dd, hd)
                    }
                    (Some(l), Some(h)) => {
                        let ld = self.lower_expr(arena, *l, 42, flat);
                        let hd = self.lower_expr(arena, *h, 43, flat);
                        self.doc.concat_all(&[ld, dd, hd])
                    }
                }
            }
            ExprKind::Cast(inner, tr_id, kind) => {
                let e = self.lower_expr(arena, *inner, 80, flat);
                let kw = match kind {
                    CastKind::Normal => " as ",
                    CastKind::Wrap => " as% ",
                    CastKind::Sat => " as| ",
                };
                let mut ts = String::from(kw);
                self.write_type_ref(arena.type_ref(*tr_id), &mut ts);
                let t = self.doc.text(&ts);
                self.doc.concat(e, t)
            }
            ExprKind::Try(inner) => {
                let e = self.lower_expr(arena, *inner, 100, flat);
                let q = self.doc.text("?");
                self.doc.concat(e, q)
            }
            ExprKind::Coalesce(lhs, rhs) => {
                let l = self.lower_expr(arena, *lhs, 10, flat);
                let op = self.doc.text(" or ");
                let r = self.lower_expr(arena, *rhs, 11, flat);
                let body = self.doc.concat_all(&[l, op, r]);
                if 10 < parent_prec {
                    let o = self.doc.text("(");
                    let c = self.doc.text(")");
                    self.doc.concat_all(&[o, body, c])
                } else {
                    body
                }
            }
            ExprKind::CoalesceBlock(lhs, stmts) => {
                let l = self.lower_expr(arena, *lhs, 10, false);
                let body_ids = &arena.stmt_ids[stmts.as_usize()];
                let body = if body_ids.len() == 1
                    && let Some(inline) = self.try_lower_inline_stmt(arena, body_ids[0])
                {
                    let op = self.doc.text(" or ");
                    self.doc.concat_all(&[l, op, inline])
                } else {
                    let op = self.doc.text(" or:");
                    let nested = self.lower_inline_block(arena, *stmts);
                    self.doc.concat_all(&[l, op, nested])
                };
                if 10 < parent_prec {
                    let o = self.doc.text("(");
                    let c = self.doc.text(")");
                    self.doc.concat_all(&[o, body, c])
                } else {
                    body
                }
            }
            ExprKind::Is { scrutinee, pat } => {
                let s = self.lower_expr(arena, *scrutinee, 40, flat);
                let mut ps = String::from(" is ");
                self.write_pat(arena, *pat, &mut ps);
                let p = self.doc.text(&ps);
                let body = self.doc.concat(s, p);
                if 40 < parent_prec {
                    let o = self.doc.text("(");
                    let c = self.doc.text(")");
                    self.doc.concat_all(&[o, body, c])
                } else {
                    body
                }
            }
            ExprKind::Spawn(inner) => {
                let kw = self.doc.text("spawn ");
                let e = self.lower_expr(arena, *inner, 0, flat);
                self.doc.concat(kw, e)
            }
            ExprKind::Tuple(range) => {
                let ids = &arena.expr_ids[range.as_usize()];
                let mut parts = vec![self.doc.text("(")];
                for (i, &id) in ids.iter().enumerate() {
                    if i > 0 {
                        parts.push(self.doc.text(", "));
                    }
                    parts.push(self.lower_expr(arena, id, 0, flat));
                }
                if ids.len() == 1 {
                    parts.push(self.doc.text(","));
                }
                parts.push(self.doc.text(")"));
                self.doc.concat_all(&parts)
            }
            ExprKind::ArrayLit(range) => {
                let ids = &arena.expr_ids[range.as_usize()];
                if ids.is_empty() {
                    return self.doc.text("[]");
                }
                let mut flat_parts = vec![self.doc.text("[")];
                for (i, &id) in ids.iter().enumerate() {
                    if i > 0 {
                        flat_parts.push(self.doc.text(", "));
                    }
                    flat_parts.push(self.lower_expr(arena, id, 0, true));
                }
                flat_parts.push(self.doc.text("]"));
                let flat_doc = self.doc.concat_all(&flat_parts);
                if flat {
                    return flat_doc;
                }

                let open = self.doc.text("[");
                let mut inner = self.doc.empty();
                for &id in ids {
                    let hl = self.doc.hardline();
                    let ed = self.lower_expr(arena, id, 0, false);
                    let comma = self.doc.text(",");
                    inner = self.doc.concat_all(&[inner, hl, ed, comma]);
                }
                let nested = self.doc.nest(self.cfg.indent_width as i32, inner);
                let close_hl = self.doc.hardline();
                let close = self.doc.text("]");
                let multi = self.doc.concat_all(&[open, nested, close_hl, close]);
                self.doc.choice(flat_doc, multi)
            }
            ExprKind::Match { scrutinee, arms } => {
                let kw = self.doc.text("match ");
                let sc = self.lower_expr(arena, *scrutinee, 0, false);
                let col = self.doc.text(":");
                let mut inner = self.doc.empty();
                for arm in &arena.match_arms[arms.as_usize()] {
                    let hl = self.doc.hardline();
                    let mut ps = String::new();
                    self.write_pat(arena, arm.pat, &mut ps);
                    let mut arm_parts = vec![hl, self.doc.text(&ps)];
                    if let Some(g) = arm.guard {
                        arm_parts.push(self.doc.text(" if "));
                        arm_parts.push(self.lower_expr(arena, g, 0, false));
                    }
                    let body_ids = &arena.stmt_ids[arm.body.as_usize()];
                    if body_ids.len() == 1
                        && let Some(inline) = self.try_lower_inline_stmt(arena, body_ids[0])
                    {
                        arm_parts.push(self.doc.text(": "));
                        arm_parts.push(inline);
                    } else {
                        arm_parts.push(self.doc.text(":"));
                        arm_parts.push(self.lower_inline_block(arena, arm.body));
                    }
                    let arm_doc = self.doc.concat_all(&arm_parts);
                    inner = self.doc.concat(inner, arm_doc);
                }
                let nested = self.doc.nest(self.cfg.indent_width as i32, inner);
                self.doc.concat_all(&[kw, sc, col, nested])
            }
            ExprKind::Unsafe { body } => {
                let kw = self.doc.text("unsafe:");
                let nested = self.lower_inline_block(arena, *body);
                self.doc.concat(kw, nested)
            }
            ExprKind::With {
                is_mut,
                expr,
                alias,
                body,
            } => {
                let kw = self.doc.text(if *is_mut { "with mut " } else { "with " });
                let ex = self.lower_expr(arena, *expr, 0, false);
                let suffix = match alias {
                    Some(a) => self.doc.text(&format!(" as {}:", self.interner.resolve(*a))),
                    None => self.doc.text(":"),
                };
                let nested = self.lower_inline_block(arena, *body);
                self.doc.concat_all(&[kw, ex, suffix, nested])
            }
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                ..
            } => {
                let kw = self.doc.text("if ");
                let c = self.lower_expr(arena, *cond, 0, false);
                let col = self.doc.text(":");
                let tnest = self.lower_inline_block(arena, *then_stmts);
                let mut parts = vec![kw, c, col, tnest];
                if else_stmts.len > 0 {
                    parts.push(self.doc.hardline());
                    parts.push(self.doc.text("else:"));
                    parts.push(self.lower_inline_block(arena, *else_stmts));
                }
                self.doc.concat_all(&parts)
            }
        }
    }

    fn raw_span_or(&self, span: Span, fallback: impl FnOnce() -> String) -> String {
        let s = span.start as usize;
        let e = span.end as usize;
        if s < e && e <= self.src.len() {
            self.src[s..e].trim().to_string()
        } else {
            fallback()
        }
    }

    // -----------------------------------------------------------------------
    // Types, Params, Patterns
    // -----------------------------------------------------------------------

    fn write_param(&self, p: &ParamDecl, out: &mut String) {
        match p.mode {
            ParamMode::Borrow => {}
            ParamMode::Mut => out.push_str("mut "),
            ParamMode::Own => out.push_str("own "),
        }
        out.push_str(self.interner.resolve(p.name));
        out.push_str(": ");
        self.write_type_ref(&p.ty, out);
    }

    fn write_type_ref(&self, tr: &TypeRef, out: &mut String) {
        write_type_ref_with(self.interner, tr, out);
    }

    fn write_pat(&self, arena: &AstArena, pid: PatId, out: &mut String) {
        let pat = arena.pat(pid);
        match &pat.kind {
            PatKind::Wildcard => out.push('_'),
            PatKind::Int(lo) => {
                let _ = write!(out, "{lo}");
            }
            PatKind::IntRange(idx) => {
                let (lo, hi) = arena.pat_int_ranges[*idx as usize];
                let _ = write!(out, "{lo}");
                if let Some(h) = hi {
                    let _ = write!(out, "..{h}");
                }
            }
            PatKind::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            PatKind::Str(sp) => out.push_str(&self.src[sp.start as usize..sp.end as usize]),
            PatKind::Ident(s) => out.push_str(self.interner.resolve(*s)),
            PatKind::Qualified(a, b) => {
                out.push_str(self.interner.resolve(*a));
                out.push('.');
                out.push_str(self.interner.resolve(*b));
            }
            PatKind::Call(cidx) => {
                let (head, variant, sub) = arena.pat_calls[*cidx as usize];
                out.push_str(self.interner.resolve(head));
                if let Some(v) = variant {
                    out.push('.');
                    out.push_str(self.interner.resolve(v));
                }
                out.push('(');
                let subs = &arena.pat_ids[sub.as_usize()];
                for (i, &sp) in subs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.write_pat(arena, sp, out);
                }
                out.push(')');
            }
            PatKind::Tuple(range) => {
                out.push('(');
                let subs = &arena.pat_ids[range.as_usize()];
                for (i, &sp) in subs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    self.write_pat(arena, sp, out);
                }
                out.push(')');
            }
            PatKind::Or(range) => {
                let subs = &arena.pat_ids[range.as_usize()];
                for (i, &sp) in subs.iter().enumerate() {
                    if i > 0 {
                        out.push_str(" | ");
                    }
                    self.write_pat(arena, sp, out);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Helpers: Fluent Chain Extraction & Operator Tables
// ---------------------------------------------------------------------------

enum ChainStep {
    Field(crate::span::SymId),
    Method {
        name: crate::span::SymId,
        args: IdRange,
        spread: Option<StructSpread>,
    },
}

fn collect_bin_chain(arena: &AstArena, eid: ExprId, op: BinOp, out: &mut Vec<ExprId>) {
    if let ExprKind::Binary(o, lhs, rhs) = arena.expr(eid).kind {
        if o == op {
            collect_bin_chain(arena, lhs, op, out);
            collect_bin_chain(arena, rhs, op, out);
            return;
        }
    }
    out.push(eid);
}

/// Unwinds nested `Field` and `Call(Field(recv, name), args)` expressions into `(root, steps)`.
fn extract_chain(arena: &AstArena, mut cur: ExprId) -> Option<(ExprId, Vec<ChainStep>)> {
    let mut steps = Vec::new();
    loop {
        match arena.expr(cur).kind {
            ExprKind::Call {
                callee,
                args,
                spread,
            } => {
                if let ExprKind::Field(recv, name) = arena.expr(callee).kind {
                    steps.push(ChainStep::Method { name, args, spread });
                    cur = recv;
                } else {
                    break;
                }
            }
            ExprKind::Field(recv, name) => {
                steps.push(ChainStep::Field(name));
                cur = recv;
            }
            _ => break,
        }
    }
    if steps.is_empty() {
        return None;
    }
    steps.reverse();
    Some((cur, steps))
}

fn top_item_span(item: &TopItem) -> Span {
    match item {
        TopItem::FileAttr(a) => a.span,
        TopItem::Use(u) => u.span,
        TopItem::Const(c) => c.span,
        TopItem::DistinctType(dt) => dt.span,
        TopItem::Struct(s) => s.span,
        TopItem::Enum(e) => e.span,
        TopItem::Flags(f) => f.span,
        TopItem::View(v) => v.span,
        TopItem::Vtable(vt) => vt.span,
        TopItem::Objc(ob) => ob.span,
        TopItem::Callable(f) => Span::new(f.header_span.file, f.header_span.start, f.body_span.end),
        TopItem::ExternBlock(eb) => eb.span,
        TopItem::StaticAssert(sa) => sa.span,
    }
}

fn set_param_span(p: &SetParam) -> Span {
    match p {
        SetParam::Field { span, .. } | SetParam::Spread { span, .. } => *span,
    }
}

fn bin_op_str(op: BinOp) -> &'static str {
    match op {
        BinOp::Add => "+",
        BinOp::Sub => "-",
        BinOp::Mul => "*",
        BinOp::Div => "/",
        BinOp::Rem => "%",
        BinOp::WrappingAdd => "+%",
        BinOp::WrappingSub => "-%",
        BinOp::WrappingMul => "*%",
        BinOp::SaturatingAdd => "+|",
        BinOp::SaturatingSub => "-|",
        BinOp::SaturatingMul => "*|",
        BinOp::BitAnd => "&",
        BinOp::BitOr => "|",
        BinOp::BitXor => "^",
        BinOp::Shl => "<<",
        BinOp::Shr => ">>",
        BinOp::Eq => "==",
        BinOp::Ne => "!=",
        BinOp::Lt => "<",
        BinOp::Le => "<=",
        BinOp::Gt => ">",
        BinOp::Ge => ">=",
        BinOp::And => "&&",
        BinOp::Or => "||",
        BinOp::Range => "..",
    }
}

fn bin_op_prec(op: BinOp) -> u8 {
    match op {
        BinOp::Or => 20,
        BinOp::And => 30,
        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => 40,
        BinOp::Range => 42,
        BinOp::BitOr => 45,
        BinOp::BitXor => 50,
        BinOp::BitAnd => 55,
        BinOp::Shl | BinOp::Shr => 60,
        BinOp::Add
        | BinOp::Sub
        | BinOp::WrappingAdd
        | BinOp::WrappingSub
        | BinOp::SaturatingAdd
        | BinOp::SaturatingSub => 65,
        BinOp::Mul
        | BinOp::Div
        | BinOp::Rem
        | BinOp::WrappingMul
        | BinOp::SaturatingMul => 70,
    }
}

fn assign_op_str(op: AssignOp) -> &'static str {
    match op {
        AssignOp::Assign => "=",
        AssignOp::AddAssign => "+=",
        AssignOp::SubAssign => "-=",
        AssignOp::MulAssign => "*=",
        AssignOp::DivAssign => "/=",
        AssignOp::RemAssign => "%=",
        AssignOp::WrappingAddAssign => "+=%",
        AssignOp::WrappingSubAssign => "-=%",
        AssignOp::WrappingMulAssign => "*=%",
        AssignOp::SaturatingAddAssign => "+=|",
        AssignOp::SaturatingSubAssign => "-=|",
        AssignOp::SaturatingMulAssign => "*=|",
        AssignOp::BitAndAssign => "&=",
        AssignOp::BitOrAssign => "|=",
        AssignOp::BitXorAssign => "^=",
        AssignOp::ShlAssign => "<<=",
        AssignOp::ShrAssign => ">>=",
    }
}

fn attr_op_str(op: AttrOp) -> &'static str {
    match op {
        AttrOp::Add => "+",
        AttrOp::Sub => "-",
        AttrOp::Mul => "*",
        AttrOp::Div => "/",
        AttrOp::Rem => "%",
        AttrOp::WrappingAdd => "+%",
        AttrOp::WrappingSub => "-%",
        AttrOp::WrappingMul => "*%",
        AttrOp::SaturatingAdd => "+|",
        AttrOp::SaturatingSub => "-|",
        AttrOp::SaturatingMul => "*|",
        AttrOp::BitAnd => "&",
        AttrOp::BitOr => "|",
        AttrOp::BitXor => "^",
        AttrOp::BitNot => "~",
        AttrOp::Shl => "<<",
        AttrOp::Shr => ">>",
        AttrOp::Eq => "==",
        AttrOp::Ne => "!=",
        AttrOp::Lt => "<",
        AttrOp::Le => "<=",
        AttrOp::Gt => ">",
        AttrOp::Ge => ">=",
    }
}

fn reduce_op_str(op: ReduceOp) -> &'static str {
    match op {
        ReduceOp::Sum => "sum",
        ReduceOp::Prod => "prod",
        ReduceOp::Min => "min",
        ReduceOp::Max => "max",
        ReduceOp::BitOr => "bit_or",
        ReduceOp::BitAnd => "bit_and",
        ReduceOp::Collect => "collect",
    }
}

fn escape_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

fn write_from_clause(interner: &Interner, params: &[crate::span::SymId], out: &mut String) {
    if params.is_empty() {
        return;
    }
    out.push_str(" from ");
    if params.len() == 1 {
        out.push_str(interner.resolve(params[0]));
    } else {
        out.push('(');
        for (i, p) in params.iter().enumerate() {
            if i > 0 {
                out.push_str(", ");
            }
            out.push_str(interner.resolve(*p));
        }
        out.push(')');
    }
}

fn write_attr_arg_into(interner: &Interner, arg: &AttrArg, out: &mut String) {
    match arg {
        AttrArg::Ident(id) => out.push_str(interner.resolve(*id)),
        AttrArg::Path(segs) => {
            for (j, s) in segs.iter().enumerate() {
                if j > 0 {
                    out.push('.');
                }
                out.push_str(interner.resolve(*s));
            }
        }
        AttrArg::Str(s) => {
            let _ = write!(out, "\"{}\"", escape_str(s));
        }
        AttrArg::Op(op) => out.push_str(attr_op_str(*op)),
        AttrArg::Int(n) => {
            let _ = write!(out, "{n}");
        }
        AttrArg::KeyInt(k, n) => {
            let _ = write!(out, "{}({n})", interner.resolve(*k));
        }
        AttrArg::Call(k, inner) => {
            out.push_str(interner.resolve(*k));
            out.push('(');
            write_attr_arg_into(interner, inner, out);
            out.push(')');
        }
        AttrArg::Contract(c) => {
            use crate::ast::RawContract;
            match *c {
                RawContract::CmpConst { param, is_len, op, val } => {
                    if param == crate::span::SymId::INVALID {
                        let _ = write!(out, "{} {val}", op.as_str());
                    } else if is_len {
                        let _ = write!(out, "{}.len() {} {val}", interner.resolve(param), op.as_str());
                    } else {
                        let _ = write!(out, "{} {} {val}", interner.resolve(param), op.as_str());
                    }
                }
                RawContract::CmpBool { op, val } => {
                    let _ = write!(out, "{} {val}", op.as_str());
                }
                RawContract::ModPow2 { param, pow2 } => {
                    let _ = write!(out, "{} % {pow2} == 0", interner.resolve(param));
                }
                RawContract::Aligned { param, align } => {
                    let _ = write!(out, "aligned({}, {align})", interner.resolve(param));
                }
                RawContract::CmpLen { param, off, op, seq } => {
                    if off == 0 {
                        let _ = write!(out, "{} {} {}.len()", interner.resolve(param), op.as_str(), interner.resolve(seq));
                    } else {
                        let _ = write!(out, "{} + {off} {} {}.len()", interner.resolve(param), op.as_str(), interner.resolve(seq));
                    }
                }
                RawContract::SumLeLen { a, b, off, seq } => {
                    if off == 0 {
                        let _ = write!(out, "{} + {} <= {}.len()", interner.resolve(a), interner.resolve(b), interner.resolve(seq));
                    } else {
                        let _ = write!(out, "{} + {} + {off} <= {}.len()", interner.resolve(a), interner.resolve(b), interner.resolve(seq));
                    }
                }
                RawContract::LenRel { lhs, op, rhs } => {
                    let _ = write!(out, "{}.len() {} {}.len()", interner.resolve(lhs), op.as_str(), interner.resolve(rhs));
                }
            }
        }
    }
}

fn write_type_ref_with(interner: &Interner, tr: &TypeRef, out: &mut String) {
    match &tr.kind {
        TypeRefKind::Named(s) => out.push_str(interner.resolve(*s)),
        TypeRefKind::Qualified(a, b) => {
            out.push_str(interner.resolve(*a));
            out.push('.');
            out.push_str(interner.resolve(*b));
        }
        TypeRefKind::ConstInt(n) => {
            let _ = write!(out, "{n}");
        }
        TypeRefKind::Generic(name, args) => {
            out.push_str(interner.resolve(*name));
            out.push('[');
            for (i, a) in args.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_type_ref_with(interner, a, out);
            }
            out.push(']');
        }
        TypeRefKind::Slice(inner) => {
            out.push('[');
            write_type_ref_with(interner, inner, out);
            out.push(']');
        }
        TypeRefKind::MutSlice(inner) => {
            out.push_str("mut [");
            write_type_ref_with(interner, inner, out);
            out.push(']');
        }
        TypeRefKind::MutPtr(inner) => {
            out.push_str("mut Ptr[");
            write_type_ref_with(interner, inner, out);
            out.push(']');
        }
        TypeRefKind::Array(inner, len) => {
            out.push('[');
            write_type_ref_with(interner, inner, out);
            out.push_str(", ");
            match len {
                ArrayLen::Lit(n) => {
                    let _ = write!(out, "{n}");
                }
                ArrayLen::Const(c) => out.push_str(interner.resolve(*c)),
            }
            out.push(']');
        }
        TypeRefKind::Tuple(elems) => {
            out.push('(');
            for (i, e) in elems.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                write_type_ref_with(interner, e, out);
            }
            out.push(')');
        }
        TypeRefKind::FnPtr(fp) => {
            if fp.is_extern {
                out.push_str("extern ");
            }
            out.push_str("fn(");
            for (i, (mode, pt)) in fp.params.iter().enumerate() {
                if i > 0 {
                    out.push_str(", ");
                }
                match mode {
                    ParamMode::Borrow => {}
                    ParamMode::Mut => out.push_str("mut "),
                    ParamMode::Own => out.push_str("own "),
                }
                write_type_ref_with(interner, pt, out);
            }
            out.push(')');
            if let Some(r) = &fp.ret {
                out.push_str(" -> ");
                write_type_ref_with(interner, r, out);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn builder_with_header_wraps_with_parens_and_dot_align() {
        let src = r#"fn demo(mut ui: Ui, bounds: Rect):
    with ui.flow_down()
        .bounds(bounds)
        .bg(SIDEBAR)
        .border(BORDER_DIM)
        .border_sides(BorderSide.Right)
        .padtb(14)
        .padlr(11)
        .gap(4):
        ui.text("hello").fg(TEXT)
"#;
        let out = format_source(src, FmtConfig { max_width: 80, indent_width: 4 }).unwrap();
        assert!(out.contains("with (ui.flow_down()"), "got:\n{out}");
        assert!(out.contains("        .border_sides"), "dot should align under ui.: got:\n{out}");
        // Idempotent!
        let out2 = format_source(&out, FmtConfig { max_width: 80, indent_width: 4 }).unwrap();
        assert_eq!(out, out2);
    }

    #[test]
    fn preserves_comments_and_hex_literals() {
        let src = r#"# Top banner
const BODY: u32 = 0xFF0B0B0C  # obsidian

fn main() -> i32:
    # inside comment
    return 0
"#;
        let out = format_source(src, FmtConfig::default()).unwrap();
        assert!(out.contains("# Top banner"), "got:\n{out}");
        assert!(out.contains("0xFF0B0B0C"), "got:\n{out}");
        assert!(out.contains("# obsidian"), "got:\n{out}");
        assert!(out.contains("# inside comment"), "got:\n{out}");
        assert_eq!(out, format_source(&out, FmtConfig::default()).unwrap());
    }

    #[test]
    fn fmt_skip_preserves_function_verbatim() {
        let src = r#"# fmt: skip
fn custom(a: i32, b: i32) -> i32:
    return a+b

fn normal(a: i32, b: i32) -> i32:
    return a+b
"#;
        let out = format_source(src, FmtConfig::default()).unwrap();
        assert!(out.contains("return a+b\n\nfn normal"), "skipped fn was modified:\n{out}");
        assert!(out.contains("return a + b\n"), "normal fn should be formatted:\n{out}");
        assert_eq!(out, format_source(&out, FmtConfig::default()).unwrap());
    }

    #[test]
    fn range_precedence_matches_parser() {
        let src = "fn check(a: i32, b: i32, c: i32, d: i32) -> bool:\n    return a..b == c..d\n";
        let out = format_source(src, FmtConfig::default()).unwrap();
        assert!(out.contains("return a..b == c..d\n"), "got:\n{out}");
        assert_eq!(out, format_source(&out, FmtConfig::default()).unwrap());
    }

    #[test]
    fn never_splits_single_method_on_field_prefix() {
        let src = r#"fn tick(mut app: AppState):
    if !app.is_seeking && app.out_sr > 0:
        app.elapsed = (app.seek_base + (app.out.played_frames() as f64) / (app.out_sr as f64)) as f32
"#;
        let out = format_source(src, FmtConfig::default()).unwrap();
        assert!(out.contains("app.out.played_frames()"), "should not split app.out.played_frames():\n{out}");
        assert_eq!(out, format_source(&out, FmtConfig::default()).unwrap());
    }

    #[test]
    fn corpus_idempotence_and_comment_preservation() {
        let mut paths = Vec::new();
        for dir in ["examples", "std"] {
            if let Ok(rd) = std::fs::read_dir(dir) {
                for entry in rd.flatten() {
                    let p = entry.path();
                    if p.extension().and_then(|e| e.to_str()) == Some("neo") {
                        paths.push(p);
                    }
                }
            }
        }
        paths.sort();
        assert!(!paths.is_empty());

        let cfg = FmtConfig::default();
        let mut failures = Vec::new();
        for path in &paths {
            let src = std::fs::read_to_string(path).unwrap();
            let out1 = match format_source(&src, cfg) {
                Ok(o) => o,
                Err(e) => {
                    failures.push(format!("{}: pass 1 error: {e}", path.display()));
                    continue;
                }
            };
            let out2 = match format_source(&out1, cfg) {
                Ok(o) => o,
                Err(e) => {
                    failures.push(format!("{}: pass 2 (reparse) error: {e}", path.display()));
                    continue;
                }
            };
            if out1 != out2 {
                // Find first differing line
                let diff_line = out1
                    .lines()
                    .zip(out2.lines())
                    .enumerate()
                    .find(|(_, (a, b))| a != b)
                    .map(|(i, (a, b))| format!("line {}:\n  1: {a}\n  2: {b}", i + 1))
                    .unwrap_or_else(|| format!("len {} vs {}", out1.len(), out2.len()));
                failures.push(format!("{}: NOT idempotent ({diff_line})", path.display()));
            }
            // Check comment preservation
            let c1 = TriviaIndex::scan(&src).comments.len();
            let c2 = TriviaIndex::scan(&out1).comments.len();
            if c1 != c2 {
                failures.push(format!(
                    "{}: comment count mismatch ({c1} -> {c2})",
                    path.display()
                ));
            }
        }
        assert!(
            failures.is_empty(),
            "Corpus formatter failures ({}/{}):\n{}",
            failures.len(),
            paths.len(),
            failures.join("\n")
        );
    }
}
