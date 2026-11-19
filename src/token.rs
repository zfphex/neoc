#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TokenKind {
    Use,
    Fn,
    Const,
    Struct,
    Enum,
    Match,
    If,
    Else,
    Return,
    Loop,
    In,
    Continue,
    Break,
    True,
    False,
    Mut,
    Ref,
    Borrow,
    Own,
    Table,
    Sys,
    View,
    Proto,
    Bind,
    As,
    Where,
    Parallel,
    Scope,
    Profile,
    Spawn,
    Gpu,
    With,
    Defer,
    Reads,
    Writes,
    From,
    Set,
    Flags,
    Pipeline,
    Par,
    OrReturn,
    OrElse,
    Bang,
    Ident,
    IntLit,
    FloatLit,
    StringLit,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Colon,
    Comma,
    Dot,
    Arrow,
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    EqEq,
    NotEq,
    Lt,
    Gt,
    LtEq,
    GtEq,
    Question,
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    DotDot,
    AmpAmp,
    PipePipe,
    Pipe,
    Amp,
    Caret,
    Tilde,
    LtLt,
    GtGt,
    Underscore,
    At,
    Newline,
    Indent,
    Dedent,
    Eof,
    Error,
}

impl TokenKind {
    #[inline(always)]
    pub fn from_u8(val: u8) -> Self {
        if val <= TokenKind::Error as u8 {
            unsafe { std::mem::transmute(val) }
        } else {
            TokenKind::Error
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticLocation<'a> {
    pub line: usize,
    pub col: usize,
    pub line_text: &'a str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SourceFile {
    pub name: String,
    pub base_offset: u32,
    pub end_offset: u32,
}

#[derive(Debug, Clone, Default)]
pub struct SourceMap {
    pub line_starts: Vec<u32>,
    pub files: Vec<SourceFile>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self {
            line_starts: vec![0],
            files: Vec::new(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        let mut line_starts = Vec::with_capacity(cap.max(1));
        line_starts.push(0);
        Self {
            line_starts,
            files: Vec::new(),
        }
    }

    pub fn add_file(&mut self, name: impl Into<String>, base_offset: u32, end_offset: u32) {
        self.files.push(SourceFile {
            name: name.into(),
            base_offset,
            end_offset,
        });
    }

    pub fn lookup_file(&self, byte_offset: u32) -> Option<&str> {
        for file in &self.files {
            if byte_offset >= file.base_offset && byte_offset <= file.end_offset {
                return Some(&file.name);
            }
        }
        self.files.last().map(|f| f.name.as_str())
    }

    #[inline(always)]
    pub fn record_newline(&mut self, byte_offset: u32) {
        let l = self.line_starts.len();
        if l < self.line_starts.capacity() {
            unsafe {
                let ptr = self.line_starts.as_mut_ptr().add(l);
                std::ptr::write(ptr, byte_offset);
                self.line_starts.set_len(l + 1);
            }
        } else {
            self.line_starts.push(byte_offset);
        }
    }

    pub fn lookup<'a>(&self, src: &'a str, byte_offset: u32) -> DiagnosticLocation<'a> {
        let byte_offset_bounded = (byte_offset as usize).min(src.len());

        let line_idx = if !self.line_starts.is_empty() {
            self.line_starts.partition_point(|&start| start <= byte_offset).saturating_sub(1)
        } else {
            0
        };
        let line_start = self.line_starts.get(line_idx).copied().unwrap_or(0) as usize;
        let line_end = self.line_starts.get(line_idx + 1).copied().map(|e| e as usize).unwrap_or(src.len());

        let end_bounded = line_end.min(src.len());
        let start_bounded = line_start.min(end_bounded);
        let raw_line = &src[start_bounded..end_bounded];

        // Safety fallback: if line_starts was unpopulated, empty, or produced a multi-line slice,
        // compute the exact line bounds and line count directly from `src`.
        if raw_line.contains('\n') || (self.line_starts.len() <= 1 && byte_offset_bounded > 0) {
            let true_start = src[..byte_offset_bounded]
                .rfind('\n')
                .map(|i| i + 1)
                .unwrap_or(0);
            let true_end = src[byte_offset_bounded..]
                .find('\n')
                .map(|i| byte_offset_bounded + i)
                .unwrap_or(src.len());
            let line = if let Some(file) = self.files.iter().find(|f| byte_offset >= f.base_offset && byte_offset <= f.end_offset) {
                let base = (file.base_offset as usize).min(true_start);
                src[base..true_start].chars().filter(|&c| c == '\n').count() + 1
            } else {
                src[..true_start].chars().filter(|&c| c == '\n').count() + 1
            };
            let col = byte_offset_bounded.saturating_sub(true_start) + 1;
            let line_text = src[true_start..true_end].trim_end_matches(&['\r', '\n'][..]);
            return DiagnosticLocation {
                line,
                col,
                line_text,
            };
        }

        let col = byte_offset_bounded.saturating_sub(start_bounded) + 1;
        let line_text = raw_line.trim_end_matches(&['\r', '\n'][..]);

        let line = if let Some(file) = self.files.iter().find(|f| byte_offset >= f.base_offset && byte_offset <= f.end_offset) {
            let file_start_line = if !self.line_starts.is_empty() {
                self.line_starts.partition_point(|&start| start <= file.base_offset).saturating_sub(1)
            } else {
                0
            };
            line_idx.saturating_sub(file_start_line) + 1
        } else {
            line_idx + 1
        };

        DiagnosticLocation {
            line,
            col,
            line_text,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(transparent)]
pub struct Token(pub u64);

impl Token {
    #[inline(always)]
    pub fn new(kind: TokenKind, start: u32, len: u32) -> Self {
        Self((kind as u64) | (((len & 0xFF_FFFF) as u64) << 8) | ((start as u64) << 32))
    }

    #[inline(always)]
    pub fn kind(&self) -> TokenKind {
        TokenKind::from_u8((self.0 & 0xFF) as u8)
    }

    #[inline(always)]
    pub fn len(&self) -> u32 {
        ((self.0 >> 8) & 0xFF_FFFF) as u32
    }

    #[inline(always)]
    pub fn start(&self) -> u32 {
        (self.0 >> 32) as u32
    }

    #[inline(always)]
    pub fn span(&self) -> (u32, u32) {
        (self.start(), self.len())
    }

    #[inline(always)]
    pub fn as_str<'a>(&self, src: &'a str) -> &'a str {
        let start = self.start() as usize;
        &src[start..start + self.len() as usize]
    }
}

#[derive(Debug, Clone, Default)]
pub struct Tokens {
    items: Vec<Token>,
    pub source_map: SourceMap,
}

impl Tokens {
    pub fn new() -> Self {
        Self {
            items: Vec::with_capacity(1024),
            source_map: SourceMap::new(),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            source_map: SourceMap::with_capacity(cap / 6),
        }
    }

    #[inline(always)]
    pub fn push(&mut self, kind: TokenKind, start: u32, len: u32) {
        let l = self.items.len();
        if l < self.items.capacity() {
            unsafe {
                let ptr = self.items.as_mut_ptr().add(l);
                std::ptr::write(ptr, Token::new(kind, start, len));
                self.items.set_len(l + 1);
            }
        } else {
            self.items.push(Token::new(kind, start, len));
        }
    }

    #[inline(always)]
    pub fn record_newline(&mut self, byte_offset: u32) {
        self.source_map.record_newline(byte_offset);
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.items.clear();
        self.source_map.line_starts.clear();
        self.source_map.line_starts.push(0);
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline(always)]
    pub fn get(&self, idx: usize) -> Token {
        self.items[idx]
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[Token] {
        &self.items
    }

    #[inline(always)]
    pub fn lookup_diagnostic<'a>(&self, src: &'a str, byte_offset: u32) -> DiagnosticLocation<'a> {
        self.source_map.lookup(src, byte_offset)
    }

    pub fn merge(chunks: Vec<Tokens>) -> Self {
        Self::merge_with_offsets(chunks).0
    }

    pub fn merge_with_offsets(mut chunks: Vec<Tokens>) -> (Self, Vec<usize>) {
        if chunks.is_empty() {
            return (Self::new(), vec![0]);
        }
        if chunks.len() == 1 {
            let len = chunks[0].len();
            return (chunks.remove(0), vec![0, len]);
        }

        let total_tokens: usize = chunks.iter().map(|c| c.len()).sum();
        let mut total_lines = 0;
        let mut line_offsets = Vec::with_capacity(chunks.len() + 1);
        line_offsets.push(0);
        for (i, c) in chunks.iter().enumerate() {
            let cnt = if i == 0 {
                c.source_map.line_starts.len()
            } else {
                c.source_map.line_starts.len().saturating_sub(1)
            };
            total_lines += cnt;
            line_offsets.push(total_lines);
        }

        let mut token_offsets = Vec::with_capacity(chunks.len() + 1);
        let mut curr = 0;
        token_offsets.push(0);
        for c in &chunks {
            curr += c.len();
            token_offsets.push(curr);
        }

        let mut items: Vec<Token> = Vec::with_capacity(total_tokens);
        let mut line_starts: Vec<u32> = Vec::with_capacity(total_lines);

        if chunks.len() >= 4 && total_tokens > 100_000 {
            unsafe {
                items.set_len(total_tokens);
                line_starts.set_len(total_lines);
            }

            let items_ptr = items.as_mut_ptr() as usize;
            let lines_ptr = line_starts.as_mut_ptr() as usize;

            std::thread::scope(|s| {
                for (i, c) in chunks.iter().enumerate() {
                    let slice = c.as_slice();
                    let dst_off = token_offsets[i];
                    let line_off = line_offsets[i];
                    s.spawn(move || {
                        unsafe {
                            let dst = (items_ptr as *mut Token).add(dst_off);
                            std::ptr::copy_nonoverlapping(slice.as_ptr(), dst, slice.len());

                            let (src_lines, src_line_count) = if i == 0 {
                                (c.source_map.line_starts.as_ptr(), c.source_map.line_starts.len())
                            } else if c.source_map.line_starts.len() > 1 {
                                (c.source_map.line_starts.as_ptr().add(1), c.source_map.line_starts.len() - 1)
                            } else {
                                (std::ptr::null(), 0)
                            };
                            if src_line_count > 0 {
                                let dst_l = (lines_ptr as *mut u32).add(line_off);
                                std::ptr::copy_nonoverlapping(src_lines, dst_l, src_line_count);
                            }
                        }
                    });
                }
            });
        } else {
            for chunk in &chunks {
                items.extend_from_slice(chunk.as_slice());
            }
            for (i, chunk) in chunks.iter().enumerate() {
                if i == 0 {
                    line_starts.extend_from_slice(&chunk.source_map.line_starts);
                } else if chunk.source_map.line_starts.len() > 1 {
                    line_starts.extend_from_slice(&chunk.source_map.line_starts[1..]);
                }
            }
        }

        (
            Tokens {
                items,
                source_map: SourceMap {
                    line_starts,
                    files: Vec::new(),
                },
            },
            token_offsets,
        )
    }
}

impl std::ops::Deref for Tokens {
    type Target = [Token];

    #[inline(always)]
    fn deref(&self) -> &Self::Target {
        &self.items
    }
}

impl std::ops::Index<usize> for Tokens {
    type Output = Token;

    #[inline(always)]
    fn index(&self, index: usize) -> &Self::Output {
        &self.items[index]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_token_size_and_packing() {
        assert_eq!(std::mem::size_of::<Token>(), 8);
        assert_eq!(std::mem::align_of::<Token>(), 8);

        let tok = Token::new(TokenKind::Struct, 123456, 42);
        assert_eq!(tok.kind(), TokenKind::Struct);
        assert_eq!(tok.start(), 123456);
        assert_eq!(tok.len(), 42);
        assert_eq!(tok.span(), (123456, 42));

        let tok_max = Token::new(TokenKind::Error, 0x00FF_FFFF, 0x00FF_FFFF);
        assert_eq!(tok_max.kind(), TokenKind::Error);
        assert_eq!(tok_max.start(), 0x00FF_FFFF);
        assert_eq!(tok_max.len(), 0x00FF_FFFF);
    }

    #[test]
    fn test_sourcemap_rich_diagnostics() {
        let src = "fn main():\n    x = 10\n    y = 20\n";
        let mut map = SourceMap::new();
        // line 1 starts at 0
        // line 2 starts at 11 ("    x = 10\n")
        map.record_newline(11);
        // line 3 starts at 22 ("    y = 20\n")
        map.record_newline(22);

        // Position on line 1: "main" at offset 3
        let loc1 = map.lookup(src, 3);
        assert_eq!(loc1.line, 1);
        assert_eq!(loc1.col, 4);
        assert_eq!(loc1.line_text, "fn main():");

        // Position on line 2: "x" at offset 15
        let loc2 = map.lookup(src, 15);
        assert_eq!(loc2.line, 2);
        assert_eq!(loc2.col, 5); // 15 - 11 + 1 = 5
        assert_eq!(loc2.line_text, "    x = 10");

        // Position on line 3: "y" at offset 26
        let loc3 = map.lookup(src, 26);
        assert_eq!(loc3.line, 3);
        assert_eq!(loc3.col, 5);
        assert_eq!(loc3.line_text, "    y = 20");
    }
}
