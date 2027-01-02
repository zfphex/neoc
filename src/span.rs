//! Source spans, line/column lookup, arena string interner (`SymId`), and
//! structured diagnostics tagged with normative `spec/` rule IDs.

use std::sync::Arc;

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

/// Computes byte offsets of every line start (`[0, nl1+1, nl2+1, ...]`) in one tight SWAR pass.
pub fn compute_line_starts(bytes: &[u8]) -> Vec<u32> {
    let len = bytes.len();
    let mut line_starts = Vec::with_capacity(len / 32 + 1);
    line_starts.push(0);
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const NL: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    let mut base = 0usize;
    for chunk in bytes.chunks_exact(8) {
        let word = u64::from_ne_bytes([
            chunk[0], chunk[1], chunk[2], chunk[3], chunk[4], chunk[5], chunk[6], chunk[7],
        ]);
        let x = word ^ NL;
        let mut mask = x.wrapping_sub(LO) & !x & HI;
        while mask != 0 {
            let tz = if cfg!(target_endian = "little") {
                mask.trailing_zeros() >> 3
            } else {
                mask.leading_zeros() >> 3
            };
            line_starts.push((base + tz as usize + 1) as u32);
            if cfg!(target_endian = "little") {
                mask &= mask - 1;
            } else {
                mask &= !(0x80u64 << (56 - (tz << 3)));
            }
        }
        base += 8;
    }
    while base < len {
        if bytes[base] == b'\n' {
            line_starts.push((base + 1) as u32);
        }
        base += 1;
    }
    line_starts
}

#[derive(Debug)]
pub struct SourceFile {
    pub id: FileId,
    pub name: String,
    pub text: String,
    line_starts: Arc<Vec<u32>>,
}

impl SourceFile {
    pub fn new(id: FileId, name: impl Into<String>, text: impl Into<String>) -> Self {
        let text = text.into();
        let line_starts = Arc::new(compute_line_starts(text.as_bytes()));
        Self {
            id,
            name: name.into(),
            text,
            line_starts,
        }
    }

    #[inline]
    pub fn line_starts_arc(&self) -> Arc<Vec<u32>> {
        Arc::clone(&self.line_starts)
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

    pub fn from_files(mut files: Vec<SourceFile>) -> Self {
        for (i, f) in files.iter_mut().enumerate() {
            f.id = FileId(i as u32);
        }
        Self { files }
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
    /// `(start, len, hash)`
    entries: Vec<(u32, u32, u32)>,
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
            self.grow_to((self.table.len() * 2).max(32));
        }
        let hash = fast_ident_hash(s.as_bytes());
        self.intern_with_hash(s, hash)
    }

    #[inline]
    fn intern_with_hash(&mut self, s: &str, hash: u32) -> SymId {
        let mask = self.table.len() - 1;
        let mut slot = (hash as usize) & mask;
        let sb = s.as_bytes();
        let slen = sb.len() as u32;
        let buf_b = self.buf.as_bytes();
        loop {
            let cell = self.table[slot];
            if cell == 0 {
                let id = SymId(self.entries.len() as u32);
                let start = self.buf.len() as u32;
                self.buf.push_str(s);
                self.entries.push((start, slen, hash));
                self.table[slot] = id.0 + 1;
                return id;
            }
            let (start, len, eh) = self.entries[(cell - 1) as usize];
            if eh == hash
                && len == slen
                && eq_bytes_inline(&buf_b[start as usize..(start + len) as usize], sb)
            {
                return SymId(cell - 1);
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub fn lookup(&self, s: &str) -> Option<SymId> {
        self.lookup_with_hash(s, fast_ident_hash(s.as_bytes()))
    }

    #[inline]
    pub fn lookup_with_hash(&self, s: &str, hash: u32) -> Option<SymId> {
        let mask = self.table.len() - 1;
        let mut slot = (hash as usize) & mask;
        let sb = s.as_bytes();
        let slen = sb.len() as u32;
        let buf_b = self.buf.as_bytes();
        loop {
            let cell = self.table[slot];
            if cell == 0 {
                return None;
            }
            let (start, len, eh) = self.entries[(cell - 1) as usize];
            if eh == hash
                && len == slen
                && eq_bytes_inline(&buf_b[start as usize..(start + len) as usize], sb)
            {
                return Some(SymId(cell - 1));
            }
            slot = (slot + 1) & mask;
        }
    }

    #[inline]
    pub fn resolve(&self, id: SymId) -> &str {
        let (start, len, _) = self.entries[id.0 as usize];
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

    fn grow_to(&mut self, new_len: usize) {
        let mask = new_len - 1;
        let mut new_table = vec![0u32; new_len];
        for (idx, &(_, _, hash)) in self.entries.iter().enumerate() {
            let mut slot = (hash as usize) & mask;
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
        if other.entries.is_empty() {
            return Vec::new();
        }
        self.buf.reserve(other.buf.len());
        self.entries.reserve(other.entries.len());
        let max_entries = self.entries.len() + other.entries.len();
        let min_table = ((max_entries + 1).saturating_mul(10) / 7 + 1)
            .next_power_of_two()
            .max(32);
        if self.table.len() < min_table {
            self.grow_to(min_table);
        }
        let mut remap = Vec::with_capacity(other.entries.len());
        for &(start, len, hash) in &other.entries {
            let s = &other.buf[start as usize..(start + len) as usize];
            remap.push(self.intern_with_hash(s, hash));
        }
        remap
    }
}

#[inline(always)]
fn eq_bytes_inline(a: &[u8], b: &[u8]) -> bool {
    let n = a.len();
    if n != b.len() {
        return false;
    }
    if n >= 8 {
        if a[..8] != b[..8] || a[n - 8..] != b[n - 8..] {
            return false;
        }
        let mut i = 8;
        while i + 8 < n {
            if a[i..i + 8] != b[i..i + 8] {
                return false;
            }
            i += 8;
        }
        return true;
    }
    if n >= 4 {
        return a[..4] == b[..4] && a[n - 4..] == b[n - 4..];
    }
    match n {
        0 => true,
        1 => a[0] == b[0],
        2 => a[0] == b[0] && a[1] == b[1],
        _ => a[0] == b[0] && a[1] == b[1] && a[2] == b[2],
    }
}

/// Zero-clone per-worker interner overlay for Pass 1.5 parallel compilation.
///
/// Combines:
/// 1. A per-function L1-hot `mini_table` (64 slots) for repeated local identifiers.
/// 2. A worker-persistent L1-hot `base_cache` (1024 slots, 12 KB; allocated only when
///    `base.len() > 512`) that caches BOTH hits (`Some(SymId)`) AND misses (`None`)
///    from Pass 1's immutable `base` interner across all functions handled by this worker.
pub struct LocalInterner<'a> {
    base: &'a Interner,
    base_len: u32,
    buf: String,
    /// `(start, len, resolved_sym_id, hash)` — tiny L1-hot per-function cache cleared per fn.
    entries: Vec<(u32, u32, SymId, u32)>,
    /// Direct O(1) lookup for local-only symbols (`local_entries[id - base_len] = (start, len)`).
    local_entries: Vec<(u32, u32)>,
    /// 64-slot open-addressed index into `entries` (`entry_idx + 1`, `0` = empty).
    mini_table: [u16; 64],
    mini_overflow: bool,
    /// Growable O(1) hash table allocated lazily only for large functions (>48 distinct idents).
    overflow_table: Vec<u32>,
    next_local: u32,
    /// Worker-persistent cache of `base.lookup(s)` results (`0` = empty, `u32::MAX` = None, `id + 1` = Some(id)).
    base_cache_buf: String,
    base_cache: Option<Box<[(u32, u16, u32); 1024]>>,
}

impl<'a> LocalInterner<'a> {
    pub fn new(base: &'a Interner) -> Self {
        let base_len = base.len() as u32;
        let (base_cache_buf, base_cache) = if base.len() > 512 {
            (
                String::with_capacity(16 * 1024),
                Some(Box::new([(0, 0, 0); 1024])),
            )
        } else {
            (String::new(), None)
        };
        Self {
            base,
            base_len,
            buf: String::with_capacity(512),
            entries: Vec::with_capacity(64),
            local_entries: Vec::with_capacity(32),
            mini_table: [0; 64],
            mini_overflow: false,
            overflow_table: Vec::new(),
            next_local: base_len,
            base_cache_buf,
            base_cache,
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.buf.clear();
        self.entries.clear();
        self.local_entries.clear();
        self.mini_table = [0; 64];
        if self.mini_overflow {
            if self.overflow_table.len() > 4096 {
                self.overflow_table.clear();
                self.overflow_table.shrink_to(256);
            }
            self.mini_overflow = false;
        }
        self.next_local = self.base_len;
        // Keep `base_cache` warm across functions! Reset only if its backing buffer grew huge.
        if self.base_cache_buf.len() > 64 * 1024 {
            self.base_cache_buf.clear();
            if let Some(cache) = &mut self.base_cache {
                cache.fill((0, 0, 0));
            }
        }
    }

    #[inline]
    fn lookup_base_cached(&mut self, s: &str, h32: u32) -> Option<SymId> {
        let Some(cache) = &mut self.base_cache else {
            return self.base.lookup_with_hash(s, h32);
        };
        let sb = s.as_bytes();
        let slen = sb.len();
        if slen <= u16::MAX as usize {
            let slot = (h32 as usize) & 1023;
            let (cs, cl, ctag) = cache[slot];
            if ctag != 0 && (cl as usize) == slen {
                let cbytes = &self.base_cache_buf.as_bytes()[cs as usize..(cs as usize) + slen];
                if eq_bytes_inline(cbytes, sb) {
                    return if ctag == u32::MAX {
                        None
                    } else {
                        Some(SymId(ctag - 1))
                    };
                }
            }
            let res = self.base.lookup_with_hash(s, h32);
            let new_start = self.base_cache_buf.len() as u32;
            self.base_cache_buf.push_str(s);
            let tag = match res {
                Some(id) => id.0 + 1,
                None => u32::MAX,
            };
            cache[slot] = (new_start, slen as u16, tag);
            return res;
        }
        self.base.lookup_with_hash(s, h32)
    }

    #[inline]
    pub fn intern(&mut self, s: &str) -> SymId {
        let sb = s.as_bytes();
        let slen = sb.len() as u32;
        let h32 = fast_ident_hash(sb);
        let h = h32 as usize;
        let mut mini_slot = usize::MAX;
        let mut overflow_slot = 0usize;
        if !self.mini_overflow {
            let buf_b = self.buf.as_bytes();
            let mut slot = h & 63;
            let mut probed = 0;
            while probed < 8 {
                let cell = self.mini_table[slot];
                if cell == 0 {
                    break;
                }
                let (start, len, id, eh) = self.entries[(cell - 1) as usize];
                if eh == h32
                    && len == slen
                    && eq_bytes_inline(&buf_b[start as usize..(start + len) as usize], sb)
                {
                    return id;
                }
                slot = (slot + 1) & 63;
                probed += 1;
            }
            if probed < 8 && self.entries.len() < 48 {
                mini_slot = slot;
            } else {
                // Promote to O(1) overflow hash table for large functions (>48 distinct idents).
                self.promote_overflow();
            }
        }
        if mini_slot == usize::MAX {
            if (self.entries.len() + 1) * 10 >= self.overflow_table.len() * 6 {
                self.grow_overflow((self.overflow_table.len() * 2).max(256));
            }
            let buf_b = self.buf.as_bytes();
            let mask = self.overflow_table.len() - 1;
            let mut slot = h & mask;
            loop {
                let cell = self.overflow_table[slot];
                if cell == 0 {
                    break;
                }
                let (start, len, id, eh) = self.entries[(cell - 1) as usize];
                if eh == h32
                    && len == slen
                    && eq_bytes_inline(&buf_b[start as usize..(start + len) as usize], sb)
                {
                    return id;
                }
                slot = (slot + 1) & mask;
            }
            overflow_slot = slot;
        }
        let start = self.buf.len() as u32;
        self.buf.push_str(s);
        let id = if let Some(base_id) = self.lookup_base_cached(s, h32) {
            base_id
        } else {
            let lid = SymId(self.next_local);
            self.next_local += 1;
            self.local_entries.push((start, slen));
            lid
        };
        let idx = self.entries.len();
        self.entries.push((start, slen, id, h32));
        if mini_slot != usize::MAX {
            self.mini_table[mini_slot] = (idx + 1) as u16;
        } else {
            self.overflow_table[overflow_slot] = (idx + 1) as u32;
        }
        id
    }

    #[cold]
    fn promote_overflow(&mut self) {
        self.mini_overflow = true;
        let target = self.overflow_table.len().max(256);
        self.grow_overflow(target);
    }

    #[cold]
    fn grow_overflow(&mut self, new_len: usize) {
        if self.overflow_table.len() < new_len {
            self.overflow_table.resize(new_len, 0);
        }
        self.overflow_table.fill(0);
        let mask = self.overflow_table.len() - 1;
        for (idx, &(_, _, _, eh)) in self.entries.iter().enumerate() {
            let mut slot = (eh as usize) & mask;
            while self.overflow_table[slot] != 0 {
                slot = (slot + 1) & mask;
            }
            self.overflow_table[slot] = (idx + 1) as u32;
        }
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

    #[inline]
    pub fn local_slice(&self) -> (&str, &[(u32, u32)], u32) {
        (&self.buf, &self.local_entries, self.base_len)
    }

    /// Snapshots only the local-only symbols into a compact, lifetime-free table
    /// so the `LocalInterner` cache can be cleared and reused across functions.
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
fn fast_ident_hash(sb: &[u8]) -> u32 {
    let slen = sb.len();
    if slen >= 8 {
        let head = u32::from_ne_bytes([sb[0], sb[1], sb[2], sb[3]]) as u64;
        let tail = u32::from_ne_bytes([
            sb[slen - 4],
            sb[slen - 3],
            sb[slen - 2],
            sb[slen - 1],
        ]) as u64;
        let mid = sb[slen >> 1] as u64;
        let x = (head << 32) ^ tail ^ (mid.wrapping_mul(0x9E37_79B9)) ^ (slen as u64);
        (x.wrapping_mul(0x517C_C1B7_2722_0A95) >> 32) as u32
    } else if slen >= 4 {
        let head = u32::from_ne_bytes([sb[0], sb[1], sb[2], sb[3]]) as u64;
        let tail = u32::from_ne_bytes([
            sb[slen - 4],
            sb[slen - 3],
            sb[slen - 2],
            sb[slen - 1],
        ]) as u64;
        let x = (head << 32) ^ tail ^ (slen as u64);
        (x.wrapping_mul(0x517C_C1B7_2722_0A95) >> 32) as u32
    } else if slen == 3 {
        let x = (sb[0] as u64) | ((sb[1] as u64) << 8) | ((sb[2] as u64) << 16) | (3 << 24);
        (x.wrapping_mul(0x517C_C1B7_2722_0A95) >> 32) as u32
    } else if slen == 2 {
        let x = (sb[0] as u64) | ((sb[1] as u64) << 8) | (2 << 24);
        (x.wrapping_mul(0x517C_C1B7_2722_0A95) >> 32) as u32
    } else if slen == 1 {
        ((sb[0] as u64 | (1 << 24)).wrapping_mul(0x517C_C1B7_2722_0A95) >> 32) as u32
    } else {
        0
    }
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
