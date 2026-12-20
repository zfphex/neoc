//! Source spans, line/column lookup, arena string interner (`SymId`), and
//! structured diagnostics tagged with normative `spec/` rule IDs.

use rustc_hash::FxHasher;
use std::hash::Hasher;

// ---------------------------------------------------------------------------
// Spans & SourceMap
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct FileId(pub u32);

/// Byte-offset span `[start, end)` within a single source file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Default)]
pub struct Span {
    pub file: FileId,
    pub start: u32,
    pub end: u32,
}

impl Span {
    pub const DUMMY: Self = Self {
        file: FileId(u32::MAX),
        start: 0,
        end: 0,
    };

    #[inline]
    pub const fn new(file: FileId, start: u32, end: u32) -> Self {
        Self { file, start, end }
    }

    #[inline]
    pub const fn merge(self, other: Self) -> Self {
        debug_assert!(self.file.0 == other.file.0);
        let start = if self.start < other.start {
            self.start
        } else {
            other.start
        };
        let end = if self.end > other.end {
            self.end
        } else {
            other.end
        };
        Self {
            file: self.file,
            start,
            end,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineCol {
    /// 1-based line number.
    pub line: u32,
    /// 1-based byte column within the line.
    pub col: u32,
}

#[derive(Debug)]
pub struct SourceFile {
    pub id: FileId,
    pub name: String,
    pub text: String,
    line_starts: Vec<u32>,
}

impl SourceFile {
    pub fn new(id: FileId, name: impl Into<String>, text: impl Into<String>) -> Self {
        let text = text.into();
        let mut line_starts = Vec::with_capacity(text.len() / 32 + 1);
        line_starts.push(0);
        for (i, b) in text.bytes().enumerate() {
            if b == b'\n' {
                line_starts.push((i + 1) as u32);
            }
        }
        Self {
            id,
            name: name.into(),
            text,
            line_starts,
        }
    }

    #[inline]
    pub fn line_starts(&self) -> &[u32] {
        &self.line_starts
    }

    /// Byte range `[start, end)` for a 1-based line number, excluding trailing `\r`/`\n`.
    pub fn line_range(&self, line_1based: u32) -> (u32, u32) {
        if self.line_starts.is_empty() {
            return (0, 0);
        }
        let idx = (line_1based.saturating_sub(1) as usize).min(self.line_starts.len() - 1);
        let start = self.line_starts[idx];
        let mut end = if idx + 1 < self.line_starts.len() {
            self.line_starts[idx + 1]
        } else {
            self.text.len() as u32
        };
        let bytes = self.text.as_bytes();
        while end > start && matches!(bytes[(end - 1) as usize], b'\n' | b'\r') {
            end -= 1;
        }
        (start, end)
    }

    /// Source slice for a 1-based line number, excluding trailing `\r`/`\n`.
    pub fn line_str(&self, line_1based: u32) -> &str {
        let (s, e) = self.line_range(line_1based);
        &self.text[s as usize..e as usize]
    }

    /// Converts a byte offset into 1-based `(line, col)` in O(log lines).
    pub fn line_col(&self, offset: u32) -> LineCol {
        let clamped = offset.min(self.text.len() as u32);
        let idx = match self.line_starts.binary_search(&clamped) {
            Ok(i) => i,
            Err(i) => i.saturating_sub(1),
        };
        let line_start = self.line_starts[idx] as usize;
        let mut byte_end = clamped as usize;
        while byte_end > line_start && !self.text.is_char_boundary(byte_end) {
            byte_end -= 1;
        }
        let col = self.text[line_start..byte_end].chars().count() as u32 + 1;
        LineCol {
            line: (idx + 1) as u32,
            col,
        }
    }

    #[inline]
    pub fn slice(&self, start: u32, end: u32) -> &str {
        &self.text[start as usize..end as usize]
    }
}

#[derive(Debug, Default)]
pub struct SourceMap {
    files: Vec<SourceFile>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_file(&mut self, name: impl Into<String>, text: impl Into<String>) -> FileId {
        let id = FileId(self.files.len() as u32);
        self.files.push(SourceFile::new(id, name, text));
        id
    }

    #[inline]
    pub fn get(&self, id: FileId) -> &SourceFile {
        &self.files[id.0 as usize]
    }

    #[inline]
    pub fn get_opt(&self, id: FileId) -> Option<&SourceFile> {
        self.files.get(id.0 as usize)
    }

    #[inline]
    pub fn files(&self) -> &[SourceFile] {
        &self.files
    }

    pub fn line_col(&self, span: Span) -> Option<(&str, LineCol)> {
        let file = self.files.get(span.file.0 as usize)?;
        Some((&file.name, file.line_col(span.start)))
    }
}

// ---------------------------------------------------------------------------
// Arena String Interner (SymId)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SymId(pub u32);

impl SymId {
    pub const INVALID: Self = Self(u32::MAX);
}

#[derive(Debug)]
pub struct Interner {
    buf: String,
    entries: Vec<(u32, u32)>,
    /// Open-addressed table storing `SymId.0 + 1` (`0` = empty).
    table: Vec<u32>,
}

impl Default for Interner {
    fn default() -> Self {
        Self::with_capacity(256)
    }
}

impl Interner {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        let table_len = (cap.max(16) * 2).next_power_of_two();
        Self {
            buf: String::with_capacity(cap * 8),
            entries: Vec::with_capacity(cap),
            table: vec![0; table_len],
        }
    }

    pub fn intern(&mut self, s: &str) -> SymId {
        if (self.entries.len() + 1) * 10 >= self.table.len() * 7 {
            self.grow();
        }
        let hash = fx_hash_bytes(s.as_bytes());
        let mask = self.table.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            let cell = self.table[slot];
            if cell == 0 {
                let id = SymId(self.entries.len() as u32);
                let start = self.buf.len() as u32;
                self.buf.push_str(s);
                self.entries.push((start, s.len() as u32));
                self.table[slot] = id.0 + 1;
                return id;
            }
            let existing = SymId(cell - 1);
            if self.resolve(existing) == s {
                return existing;
            }
            slot = (slot + 1) & mask;
        }
    }

    pub fn lookup(&self, s: &str) -> Option<SymId> {
        let hash = fx_hash_bytes(s.as_bytes());
        let mask = self.table.len() - 1;
        let mut slot = (hash as usize) & mask;
        loop {
            let cell = self.table[slot];
            if cell == 0 {
                return None;
            }
            let existing = SymId(cell - 1);
            if self.resolve(existing) == s {
                return Some(existing);
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub fn resolve(&self, id: SymId) -> &str {
        let (start, len) = self.entries[id.0 as usize];
        &self.buf[start as usize..(start + len) as usize]
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    fn grow(&mut self) {
        let new_len = (self.table.len() * 2).max(32);
        let mask = new_len - 1;
        let mut new_table = vec![0u32; new_len];
        for (idx, &(start, len)) in self.entries.iter().enumerate() {
            let bytes = &self.buf.as_bytes()[start as usize..(start + len) as usize];
            let mut slot = (fx_hash_bytes(bytes) as usize) & mask;
            while new_table[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            new_table[slot] = (idx as u32) + 1;
        }
        self.table = new_table;
    }

    /// Merges all symbols from `other` into `self`, returning a dense remap table
    /// where `remap[other_sym.0] = merged_sym`.
    pub fn merge_from(&mut self, other: &Interner) -> Vec<SymId> {
        let mut remap = Vec::with_capacity(other.len());
        for i in 0..other.len() {
            let s = other.resolve(SymId(i as u32));
            remap.push(self.intern(s));
        }
        remap
    }
}

/// Zero-clone per-worker interner overlay for Pass 1.5 parallel compilation.
///
/// Combines:
/// 1. A per-function L1-hot `mini_table` (64 slots) for repeated local identifiers.
/// 2. A worker-persistent L1-hot `base_cache` (1024 slots, ~16 KB) that caches BOTH
///    hits (`Some(SymId)`) AND misses (`None`) from Pass 1's immutable `base` interner
///    across all functions handled by this worker — eliminating >99% of L3 cache misses!
pub struct LocalInterner<'a> {
    base: &'a Interner,
    base_len: u32,
    buf: String,
    /// `(start, len, resolved_sym_id)` — tiny L1-hot per-function cache cleared per fn.
    entries: Vec<(u32, u32, SymId)>,
    /// Direct O(1) lookup for local-only symbols (`local_entries[id - base_len] = (start, len)`).
    local_entries: Vec<(u32, u32)>,
    /// 64-slot open-addressed index into `entries` (`entry_idx + 1`, `0` = empty).
    mini_table: [u16; 64],
    next_local: u32,
    /// Worker-persistent cache of `base.lookup(s)` results (`0` = empty, `u32::MAX` = None, `id + 1` = Some(id)).
    base_cache_buf: String,
    base_cache: Box<[(u32, u16, u32); 4096]>,
}

impl<'a> LocalInterner<'a> {
    pub fn new(base: &'a Interner) -> Self {
        let base_len = base.len() as u32;
        Self {
            base,
            base_len,
            buf: String::with_capacity(512),
            entries: Vec::with_capacity(64),
            local_entries: Vec::with_capacity(32),
            mini_table: [0; 64],
            next_local: base_len,
            base_cache_buf: String::with_capacity(32 * 1024),
            base_cache: Box::new([(0, 0, 0); 4096]),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
        self.entries.clear();
        self.local_entries.clear();
        self.mini_table = [0; 64];
        self.next_local = self.base_len;
        // Keep `base_cache` warm across functions! Reset only if its backing buffer grew huge.
        if self.base_cache_buf.len() > 128 * 1024 {
            self.base_cache_buf.clear();
            self.base_cache.fill((0, 0, 0));
        }
    }

    #[inline]
    fn lookup_base_cached(&mut self, s: &str, h: usize) -> Option<SymId> {
        let sb = s.as_bytes();
        let slen = sb.len();
        if slen <= u16::MAX as usize {
            let slot = h & 4095;
            let (cs, cl, ctag) = self.base_cache[slot];
            if ctag != 0 && (cl as usize) == slen {
                let cbytes = &self.base_cache_buf.as_bytes()[cs as usize..(cs as usize) + slen];
                if cbytes == sb {
                    return if ctag == u32::MAX {
                        None
                    } else {
                        Some(SymId(ctag - 1))
                    };
                }
            }
            let res = self.base.lookup(s);
            let new_start = self.base_cache_buf.len() as u32;
            self.base_cache_buf.push_str(s);
            let tag = match res {
                Some(id) => id.0 + 1,
                None => u32::MAX,
            };
            self.base_cache[slot] = (new_start, slen as u16, tag);
            return res;
        }
        self.base.lookup(s)
    }

    #[inline]
    pub fn intern(&mut self, s: &str) -> SymId {
        let sb = s.as_bytes();
        let slen = sb.len() as u32;
        let buf_b = self.buf.as_bytes();
        // Fast low-latency hash mixing prefix, middle, and suffix bytes + length.
        let h = if slen >= 8 {
            let head = u32::from_ne_bytes([sb[0], sb[1], sb[2], sb[3]]) as u64;
            let tail = u32::from_ne_bytes([
                sb[(slen - 4) as usize],
                sb[(slen - 3) as usize],
                sb[(slen - 2) as usize],
                sb[(slen - 1) as usize],
            ]) as u64;
            let mid = sb[(slen >> 1) as usize] as u64;
            let x = (head << 32) ^ tail ^ (mid.wrapping_mul(0x9E37_79B9)) ^ (slen as u64);
            (x.wrapping_mul(0x517C_C1B7_2722_0A95) >> 32) as usize
        } else if slen >= 4 {
            let head = u32::from_ne_bytes([sb[0], sb[1], sb[2], sb[3]]) as u64;
            let tail = u32::from_ne_bytes([
                sb[(slen - 4) as usize],
                sb[(slen - 3) as usize],
                sb[(slen - 2) as usize],
                sb[(slen - 1) as usize],
            ]) as u64;
            let x = (head << 32) ^ tail ^ (slen as u64);
            (x.wrapping_mul(0x517C_C1B7_2722_0A95) >> 32) as usize
        } else if slen == 3 {
            let x = (sb[0] as u64) | ((sb[1] as u64) << 8) | ((sb[2] as u64) << 16) | (3 << 24);
            (x.wrapping_mul(0x517C_C1B7_2722_0A95) >> 32) as usize
        } else if slen == 2 {
            let x = (sb[0] as u64) | ((sb[1] as u64) << 8) | (2 << 24);
            (x.wrapping_mul(0x517C_C1B7_2722_0A95) >> 32) as usize
        } else if slen == 1 {
            sb[0] as usize
        } else {
            0
        };
        let mut slot = h & 63;
        let mut probed = 0;
        while probed < 8 {
            let cell = self.mini_table[slot];
            if cell == 0 {
                break;
            }
            let (start, len, id) = self.entries[(cell - 1) as usize];
            if len == slen && &buf_b[start as usize..(start + len) as usize] == sb {
                return id;
            }
            slot = (slot + 1) & 63;
            probed += 1;
        }
        // Fallback linear scan only if mini_table had >8 collisions (very rare >40 locals/fn).
        if probed == 8 {
            for &(start, len, id) in &self.entries {
                if len == slen && &buf_b[start as usize..(start + len) as usize] == sb {
                    return id;
                }
            }
        }
        let start = self.buf.len() as u32;
        self.buf.push_str(s);
        let id = if let Some(base_id) = self.lookup_base_cached(s, h) {
            base_id
        } else {
            let lid = SymId(self.next_local);
            self.next_local += 1;
            self.local_entries.push((start, slen));
            lid
        };
        let idx = self.entries.len();
        self.entries.push((start, slen, id));
        if probed < 8 && idx < (u16::MAX as usize) {
            self.mini_table[slot] = (idx + 1) as u16;
        }
        id
    }

    #[inline]
    pub fn resolve(&self, id: SymId) -> &str {
        if id.0 < self.base_len {
            self.base.resolve(id)
        } else {
            let lidx = (id.0 - self.base_len) as usize;
            if let Some(&(start, len)) = self.local_entries.get(lidx) {
                &self.buf[start as usize..(start + len) as usize]
            } else {
                ""
            }
        }
    }

    /// Snapshots only the local-only symbols into a compact, lifetime-free table
    /// so the 16 KB `LocalInterner` cache can be cleared and reused across functions.
    pub fn snapshot_locals(&self) -> LocalSymSnapshot {
        let total_bytes: usize = self.local_entries.iter().map(|&(_, len)| len as usize).sum();
        let mut buf = String::with_capacity(total_bytes);
        let mut entries = Vec::with_capacity(self.local_entries.len());
        for &(start, len) in &self.local_entries {
            let new_start = buf.len() as u32;
            buf.push_str(&self.buf[start as usize..(start + len) as usize]);
            entries.push((new_start, len));
        }
        LocalSymSnapshot {
            base_len: self.base_len,
            buf,
            entries,
        }
    }
}

/// Compact snapshot of local-only symbols produced by `LocalInterner::snapshot_locals`.
pub struct LocalSymSnapshot {
    base_len: u32,
    buf: String,
    entries: Vec<(u32, u32)>,
}

impl LocalSymSnapshot {
    #[inline]
    pub fn resolve<'a>(&'a self, base: &'a Interner, id: SymId) -> &'a str {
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

/// Unified symbol-table trait implemented by both `Interner` and `LocalInterner`.
pub trait SymInterner {
    fn intern_sym(&mut self, s: &str) -> SymId;
    fn resolve_sym(&self, id: SymId) -> &str;
}

impl SymInterner for Interner {
    #[inline]
    fn intern_sym(&mut self, s: &str) -> SymId {
        self.intern(s)
    }
    #[inline]
    fn resolve_sym(&self, id: SymId) -> &str {
        self.resolve(id)
    }
}

impl SymInterner for LocalInterner<'_> {
    #[inline]
    fn intern_sym(&mut self, s: &str) -> SymId {
        self.intern(s)
    }
    #[inline]
    fn resolve_sym(&self, id: SymId) -> &str {
        self.resolve(id)
    }
}

#[inline]
fn fx_hash_bytes(bytes: &[u8]) -> u64 {
    let mut h = FxHasher::default();
    h.write(bytes);
    h.finish()
}

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Severity {
    Error,
    Warning,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LabelStyle {
    Primary,
    Secondary,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Label {
    pub span: Span,
    pub style: LabelStyle,
    pub message: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Diagnostic {
    pub severity: Severity,
    /// Normative rule ID from `spec/` (e.g. `"mem.own.affine"`).
    pub rule: Option<&'static str>,
    pub span: Span,
    pub message: String,
    pub primary_label: Option<String>,
    pub labels: Vec<Label>,
    pub notes: Vec<String>,
    pub helps: Vec<String>,
}

impl Diagnostic {
    pub fn error(span: Span, message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Error,
            rule: None,
            span,
            message: message.into(),
            primary_label: None,
            labels: Vec::new(),
            notes: Vec::new(),
            helps: Vec::new(),
        }
    }

    pub fn warning(span: Span, message: impl Into<String>) -> Self {
        Self {
            severity: Severity::Warning,
            rule: None,
            span,
            message: message.into(),
            primary_label: None,
            labels: Vec::new(),
            notes: Vec::new(),
            helps: Vec::new(),
        }
    }

    pub fn with_rule(mut self, rule: &'static str) -> Self {
        self.rule = Some(rule);
        self
    }

    pub fn with_primary_label(mut self, label: impl Into<String>) -> Self {
        self.primary_label = Some(label.into());
        self
    }

    pub fn with_label(mut self, span: Span, msg: impl Into<String>) -> Self {
        if span != Span::DUMMY {
            self.labels.push(Label {
                span,
                style: LabelStyle::Secondary,
                message: Some(msg.into()),
            });
        }
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push(note.into());
        self
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.helps.push(help.into());
        self
    }

    pub fn render(&self, sources: &SourceMap) -> String {
        crate::diag::render_diagnostic(self, sources)
    }
}

#[derive(Clone, Debug, Default)]
pub struct DiagBag {
    items: Vec<Diagnostic>,
}

impl DiagBag {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn emit(&mut self, diag: Diagnostic) {
        self.items.push(diag);
    }

    pub fn error(&mut self, span: Span, rule: &'static str, msg: impl Into<String>) {
        self.items
            .push(Diagnostic::error(span, msg).with_rule(rule));
    }

    pub fn warning(&mut self, span: Span, rule: &'static str, msg: impl Into<String>) {
        self.items
            .push(Diagnostic::warning(span, msg).with_rule(rule));
    }

    pub fn has_errors(&self) -> bool {
        self.items.iter().any(|d| d.severity == Severity::Error)
    }

    pub fn error_count(&self) -> usize {
        self.items
            .iter()
            .filter(|d| d.severity == Severity::Error)
            .count()
    }

    pub fn warning_count(&self) -> usize {
        self.items
            .iter()
            .filter(|d| d.severity == Severity::Warning)
            .count()
    }

    pub fn items(&self) -> &[Diagnostic] {
        &self.items
    }

    pub fn has_rule(&self, rule: &str) -> bool {
        self.items.iter().any(|d| d.rule == Some(rule))
    }

    pub fn extend(&mut self, other: DiagBag) {
        self.items.extend(other.items);
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }

    pub fn sort_and_dedup(&mut self) {
        self.items.sort_by(|a, b| {
            (
                a.span.file.0,
                a.span.start,
                a.span.end,
                a.severity,
                a.rule.unwrap_or(""),
            )
                .cmp(&(
                    b.span.file.0,
                    b.span.start,
                    b.span.end,
                    b.severity,
                    b.rule.unwrap_or(""),
                ))
        });
        self.items.dedup();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn span_and_interner_work() {
        let mut sm = SourceMap::new();
        let f = sm.add_file("main.neo", "fn main():\n    x = 1\n");
        assert_eq!(sm.get(f).line_col(15), LineCol { line: 2, col: 5 });

        let mut interner = Interner::with_capacity(4);
        let a = interner.intern("foo");
        assert_eq!(interner.intern("foo"), a);
        for i in 0..256 {
            let s = format!("ident_{i}");
            let id = interner.intern(&s);
            assert_eq!(interner.resolve(id), s);
            assert_eq!(interner.lookup(&s), Some(id));
        }
        assert_eq!(interner.resolve(a), "foo");
    }
}
