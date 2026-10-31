#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TokenKind {
    Use,
    Fn,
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
    Spawn,
    Gpu,
    With,
    Reads,
    Writes,
    From,
    Set,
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

#[derive(Debug, Clone, Default)]
pub struct SourceMap {
    pub line_starts: Vec<u32>,
}

impl SourceMap {
    pub fn new() -> Self {
        Self {
            line_starts: vec![0],
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        let mut line_starts = Vec::with_capacity(cap.max(1));
        line_starts.push(0);
        Self { line_starts }
    }

    #[inline(always)]
    pub fn record_newline(&mut self, byte_offset: u32) {
        self.line_starts.push(byte_offset);
    }

    pub fn lookup<'a>(&self, src: &'a str, byte_offset: u32) -> DiagnosticLocation<'a> {
        let line_idx = self.line_starts.partition_point(|&start| start <= byte_offset).saturating_sub(1);
        let line_start = self.line_starts.get(line_idx).copied().unwrap_or(0) as usize;
        let line_end = self.line_starts.get(line_idx + 1).copied().map(|e| e as usize).unwrap_or(src.len());

        let col = (byte_offset as usize).saturating_sub(line_start) + 1;
        let end_bounded = line_end.min(src.len());
        let start_bounded = line_start.min(end_bounded);
        let line_text = src[start_bounded..end_bounded].trim_end_matches(&['\r', '\n'][..]);

        DiagnosticLocation {
            line: line_idx + 1,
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
            source_map: SourceMap::with_capacity(cap / 16),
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

    pub fn merge(mut chunks: Vec<Tokens>) -> Self {
        if chunks.is_empty() {
            return Self::new();
        }
        if chunks.len() == 1 {
            return chunks.remove(0);
        }

        let total_tokens: usize = chunks.iter().map(|c| c.len()).sum();
        let total_lines: usize = chunks.iter().map(|c| c.source_map.line_starts.len()).sum();

        let mut items: Vec<Token> = Vec::with_capacity(total_tokens);
        if chunks.len() >= 4 && total_tokens > 100_000 {
            unsafe {
                items.set_len(total_tokens);
            }
            let mut token_offsets = Vec::with_capacity(chunks.len() + 1);
            let mut curr = 0;
            token_offsets.push(0);
            for c in &chunks {
                curr += c.len();
                token_offsets.push(curr);
            }

            let items_ptr = items.as_mut_ptr() as usize;
            std::thread::scope(|s| {
                for (i, c) in chunks.iter().enumerate() {
                    let slice = c.as_slice();
                    let dst_off = token_offsets[i];
                    s.spawn(move || {
                        unsafe {
                            let dst = (items_ptr as *mut Token).add(dst_off);
                            std::ptr::copy_nonoverlapping(slice.as_ptr(), dst, slice.len());
                        }
                    });
                }
            });
        } else {
            for chunk in &chunks {
                items.extend_from_slice(chunk.as_slice());
            }
        }

        let mut line_starts = Vec::with_capacity(total_lines);
        for (i, chunk) in chunks.iter().enumerate() {
            if i == 0 {
                line_starts.extend_from_slice(&chunk.source_map.line_starts);
            } else if chunk.source_map.line_starts.len() > 1 {
                line_starts.extend_from_slice(&chunk.source_map.line_starts[1..]);
            }
        }

        Tokens {
            items,
            source_map: SourceMap { line_starts },
        }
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
