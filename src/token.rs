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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub start: u32,
    pub len: u32,
    pub line: u32,
}

impl Token {
    #[inline(always)]
    pub fn as_str<'a>(&self, src: &'a str) -> &'a str {
        let start = self.start as usize;
        &src[start..start + self.len as usize]
    }
}

#[derive(Debug, Clone, Default)]
pub struct Tokens {
    items: Vec<Token>,
}

impl Tokens {
    pub fn new() -> Self {
        Self {
            items: Vec::with_capacity(1024),
        }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
        }
    }

    #[inline(always)]
    pub fn push(&mut self, kind: TokenKind, start: u32, len: u32, line: u32) {
        self.items.push(Token {
            kind,
            start,
            len,
            line,
        });
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.items.clear();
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
