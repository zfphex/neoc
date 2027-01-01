//! Lexer implementing `spec/02_lexical_structure.typ` (Core v1):
//! - UTF-8 source, ASCII identifiers/keywords (`lex.encoding`)
//! - LF and CRLF line endings (`lex.newline`)
//! - Dynamic off-side indentation stack with delimiter depth suppression (`lex.indent.*`)
//! - SoA `Tokens` storage reusable inside `WorkerScratch`
//! - Fast column-0 byte scanner for Pass 1 (skips indented bodies without tokenizing)

use crate::span::{DiagBag, FileId, Span};

/// Optional explicit numeric type suffix on an integer or float literal (`0u32`, `0.0f32`).
/// Discriminants match `sema::TypeId::I8..=F64` directly.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum LitSuffix {
    None = 0,
    I8 = 2,
    I16 = 3,
    I32 = 4,
    I64 = 5,
    U8 = 6,
    U16 = 7,
    U32 = 8,
    U64 = 9,
    F32 = 10,
    F64 = 11,
}

impl LitSuffix {
    #[inline]
    pub const fn from_bytes(b: &[u8]) -> Option<Self> {
        match b {
            b"i8" => Some(Self::I8), b"i16" => Some(Self::I16), b"i32" => Some(Self::I32), b"i64" => Some(Self::I64),
            b"u8" => Some(Self::U8), b"u16" => Some(Self::U16), b"u32" => Some(Self::U32), b"u64" => Some(Self::U64),
            b"f32" => Some(Self::F32), b"f64" => Some(Self::F64),
            _ => None,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        ["", "", "i8", "i16", "i32", "i64", "u8", "u16", "u32", "u64", "f32", "f64"][self as usize]
    }
}

/// Splits an optional trailing numeric type suffix (`i8..u64`, `f32`, `f64`) off a literal token slice.
#[inline]
pub fn split_lit_suffix(text: &str) -> (&str, LitSuffix) {
    let b = text.as_bytes();
    let is_hex = b.len() >= 2 && b[0] == b'0' && matches!(b[1], b'x' | b'X');
    for slen in [3usize, 2] {
        if b.len() > slen
            && let Some(suf) = LitSuffix::from_bytes(&b[b.len() - slen..])
            && !(is_hex && matches!(suf, LitSuffix::F32 | LitSuffix::F64))
        {
            return (&text[..b.len() - slen], suf);
        }
    }
    (text, LitSuffix::None)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum TokKind {
    // Layout & EOF
    Newline,
    Indent,
    Dedent,
    Eof,

    // Identifiers & Literals
    Ident,
    Underscore,
    IntLit,
    FloatLit,
    StrLit,
    CharLit,
    ByteLit,

    // Keywords: Declarations
    KwUse,
    KwFn,
    KwKernel,
    KwAsm,
    KwConst,
    KwType,
    KwStruct,
    KwEnum,
    KwExtern,

    // Keywords: Control Flow
    KwIf,
    KwElse,
    KwOr,
    KwIs,
    KwMatch,
    KwLoop,
    KwIn,
    KwBreak,
    KwContinue,
    KwReturn,
    KwDefer,
    KwWith,
    KwUnsafe,

    // Keywords: Ownership & Views
    KwMut,
    KwOwn,
    KwFrom,
    KwAs,
    KwSet,

    // Keywords: Data & Concurrency
    KwWhere,
    KwSimd,
    KwSpawn,
    KwParallel,
    KwPar,

    // Keywords: Diagnostics & Literals
    KwProfile,
    KwTrue,
    KwFalse,

    // Arithmetic & Bitwise
    Plus,
    Minus,
    Star,
    Slash,
    Percent,
    PlusPercent,
    MinusPercent,
    StarPercent,
    PlusPipe,
    MinusPipe,
    StarPipe,
    Amp,
    Pipe,
    Caret,
    Tilde,
    Shl,
    Shr,

    // Logical & Comparison
    AndAnd,
    OrOr,
    Bang,
    EqEq,
    BangEq,
    Lt,
    LtEq,
    Gt,
    GtEq,

    // Assignment
    Eq,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    PercentEq,
    PlusEqPercent,
    MinusEqPercent,
    StarEqPercent,
    PlusEqPipe,
    MinusEqPipe,
    StarEqPipe,
    AmpEq,
    PipeEq,
    CaretEq,
    ShlEq,
    ShrEq,

    // Delimiters & Structural
    LParen,
    RParen,
    LBracket,
    RBracket,
    LBrace,
    RBrace,
    Colon,
    Comma,
    Dot,
    DotDot,
    Arrow,
    Question,
    At,
}

impl TokKind {
    /// Human-readable description of a token kind for compiler diagnostics.
    pub const fn describe(self) -> &'static str {
        match self {
            TokKind::Newline => "end of line",
            TokKind::Indent => "indentation",
            TokKind::Dedent => "dedent",
            TokKind::Eof => "end of file",
            TokKind::Ident => "identifier",
            TokKind::Underscore => "`_`",
            TokKind::IntLit => "integer literal",
            TokKind::FloatLit => "float literal",
            TokKind::StrLit => "string literal",
            TokKind::CharLit => "character literal",
            TokKind::ByteLit => "byte literal",
            TokKind::KwUse => "keyword `use`",
            TokKind::KwFn => "keyword `fn`",
            TokKind::KwKernel => "keyword `kernel`",
            TokKind::KwAsm => "keyword `asm`",
            TokKind::KwConst => "keyword `const`",
            TokKind::KwType => "keyword `type`",
            TokKind::KwStruct => "keyword `struct`",
            TokKind::KwEnum => "keyword `enum`",
            TokKind::KwExtern => "keyword `extern`",
            TokKind::KwIf => "keyword `if`",
            TokKind::KwElse => "keyword `else`",
            TokKind::KwOr => "keyword `or`",
            TokKind::KwIs => "keyword `is`",
            TokKind::KwMatch => "keyword `match`",
            TokKind::KwLoop => "keyword `loop`",
            TokKind::KwIn => "keyword `in`",
            TokKind::KwBreak => "keyword `break`",
            TokKind::KwContinue => "keyword `continue`",
            TokKind::KwReturn => "keyword `return`",
            TokKind::KwDefer => "keyword `defer`",
            TokKind::KwWith => "keyword `with`",
            TokKind::KwUnsafe => "keyword `unsafe`",
            TokKind::KwMut => "keyword `mut`",
            TokKind::KwOwn => "keyword `own`",
            TokKind::KwFrom => "keyword `from`",
            TokKind::KwAs => "keyword `as`",
            TokKind::KwSet => "keyword `set`",
            TokKind::KwWhere => "keyword `where`",
            TokKind::KwSimd => "keyword `simd`",
            TokKind::KwSpawn => "keyword `spawn`",
            TokKind::KwParallel => "keyword `parallel`",
            TokKind::KwPar => "keyword `par`",
            TokKind::KwProfile => "keyword `profile`",
            TokKind::KwTrue => "`true`",
            TokKind::KwFalse => "`false`",
            TokKind::Plus => "`+`",
            TokKind::Minus => "`-`",
            TokKind::Star => "`*`",
            TokKind::Slash => "`/`",
            TokKind::Percent => "`%`",
            TokKind::PlusPercent => "`+%`",
            TokKind::MinusPercent => "`-%`",
            TokKind::StarPercent => "`*%`",
            TokKind::PlusPipe => "`+|`",
            TokKind::MinusPipe => "`-|`",
            TokKind::StarPipe => "`*|`",
            TokKind::Amp => "`&`",
            TokKind::Pipe => "`|`",
            TokKind::Caret => "`^`",
            TokKind::Tilde => "`~`",
            TokKind::Shl => "`<<`",
            TokKind::Shr => "`>>`",
            TokKind::AndAnd => "`&&`",
            TokKind::OrOr => "`||`",
            TokKind::Bang => "`!`",
            TokKind::EqEq => "`==`",
            TokKind::BangEq => "`!=`",
            TokKind::Lt => "`<`",
            TokKind::LtEq => "`<=`",
            TokKind::Gt => "`>`",
            TokKind::GtEq => "`>=`",
            TokKind::Eq => "`=`",
            TokKind::PlusEq => "`+=`",
            TokKind::MinusEq => "`-=`",
            TokKind::StarEq => "`*=`",
            TokKind::SlashEq => "`/=`",
            TokKind::PercentEq => "`%=`",
            TokKind::PlusEqPercent => "`+=%`",
            TokKind::MinusEqPercent => "`-=%`",
            TokKind::StarEqPercent => "`*=%`",
            TokKind::PlusEqPipe => "`+=|`",
            TokKind::MinusEqPipe => "`-=|`",
            TokKind::StarEqPipe => "`*=|`",
            TokKind::AmpEq => "`&=`",
            TokKind::PipeEq => "`|=`",
            TokKind::CaretEq => "`^=`",
            TokKind::ShlEq => "`<<=`",
            TokKind::ShrEq => "`>>=`",
            TokKind::LParen => "`(`",
            TokKind::RParen => "`)`",
            TokKind::LBracket => "`[`",
            TokKind::RBracket => "`]`",
            TokKind::LBrace => "`{`",
            TokKind::RBrace => "`}`",
            TokKind::Colon => "`:`",
            TokKind::Comma => "`,`",
            TokKind::Dot => "`.`",
            TokKind::DotDot => "`..`",
            TokKind::Arrow => "`->`",
            TokKind::Question => "`?`",
            TokKind::At => "`@`",
        }
    }

    #[inline]
    pub const fn is_keyword(self) -> bool {
        matches!(
            self,
            TokKind::KwUse
                | TokKind::KwFn
                | TokKind::KwKernel
                | TokKind::KwAsm
                | TokKind::KwConst
                | TokKind::KwStruct
                | TokKind::KwEnum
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
}

/// Compact 8-byte token record in a single contiguous vector (8 tokens per 64B cache line).
#[derive(Clone, Copy, Debug)]
pub struct Tok {
    pub start: u32,
    len_lo: u16,
    len_hi: u8,
    pub kind: TokKind,
}

const _: () = assert!(std::mem::size_of::<Tok>() == 8);
const TOK_LONG_LEN: u32 = 0x00FF_FFFF;

/// Contiguous token stream reusable inside `WorkerScratch`.
#[derive(Debug, Default)]
pub struct Tokens {
    pub items: Vec<Tok>,
    long_ends: Vec<(u32, u32)>,
    indent_stack: Vec<u16>,
}

impl Tokens {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            items: Vec::with_capacity(cap),
            long_ends: Vec::new(),
            indent_stack: Vec::with_capacity(32),
        }
    }

    #[inline]
    pub fn clear(&mut self) {
        self.items.clear();
        self.long_ends.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.items.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    #[inline]
    pub fn push(&mut self, kind: TokKind, start: u32, end: u32) {
        let len = end.saturating_sub(start);
        if len < TOK_LONG_LEN {
            self.items.push(Tok {
                start,
                len_lo: len as u16,
                len_hi: (len >> 16) as u8,
                kind,
            });
        } else {
            self.push_long(kind, start, end);
        }
    }

    #[cold]
    #[inline(never)]
    fn push_long(&mut self, kind: TokKind, start: u32, end: u32) {
        let idx = self.items.len() as u32;
        self.long_ends.push((idx, end));
        self.items.push(Tok {
            start,
            len_lo: 0xFFFF,
            len_hi: 0xFF,
            kind,
        });
    }

    #[inline]
    pub fn kind(&self, idx: usize) -> TokKind {
        self.items[idx].kind
    }

    #[inline]
    pub fn get_kind(&self, idx: usize) -> TokKind {
        self.items.get(idx).map(|t| t.kind).unwrap_or(TokKind::Eof)
    }

    #[inline]
    pub fn start(&self, idx: usize) -> u32 {
        self.items[idx].start
    }

    #[inline]
    pub fn end(&self, idx: usize) -> u32 {
        let t = self.items[idx];
        let len = (t.len_lo as u32) | ((t.len_hi as u32) << 16);
        if len < TOK_LONG_LEN {
            t.start + len
        } else {
            self.long_end_slow(idx as u32)
        }
    }

    #[cold]
    #[inline(never)]
    fn long_end_slow(&self, idx: u32) -> u32 {
        for &(i, end) in &self.long_ends {
            if i == idx {
                return end;
            }
        }
        0
    }

    #[inline]
    pub fn span(&self, idx: usize, file: FileId) -> Span {
        let t = self.items[idx];
        Span::new(file, t.start, self.end(idx))
    }

    #[inline]
    pub fn last_kind(&self) -> Option<TokKind> {
        self.items.last().map(|t| t.kind)
    }
}

/// 256-byte ASCII identifier continuation LUT (`a-z`, `A-Z`, `0-9`, `_`).
const IDENT_CONT: [bool; 256] = {
    let mut t = [false; 256];
    let mut b = b'a';
    while b <= b'z' {
        t[b as usize] = true;
        b += 1;
    }
    let mut b = b'A';
    while b <= b'Z' {
        t[b as usize] = true;
        b += 1;
    }
    let mut b = b'0';
    while b <= b'9' {
        t[b as usize] = true;
        b += 1;
    }
    t[b'_' as usize] = true;
    t
};

/// Lexes `src[range]` into `out` starting at byte offset `base_offset`.
///
/// `base_indent` specifies the indentation column of the enclosing block
/// (use `0` for top-level files; for a lazy function body slice starting on its
/// first indented line, pass the parent's column—typically `0`—so the lexer
/// emits `INDENT` on entry and matching `DEDENT` at EOF).
pub fn lex_slice(
    full_src: &str,
    byte_start: u32,
    byte_end: u32,
    file: FileId,
    base_indent: u16,
    out: &mut Tokens,
    diags: &mut DiagBag,
) {
    out.clear();
    let full_bytes = full_src.as_bytes();
    let end = (byte_end as usize).min(full_bytes.len());
    let bytes = &full_bytes[..end];
    let mut i = byte_start as usize;
    let est_toks = (end.saturating_sub(i)) / 4 + 8;
    if out.items.capacity() < est_toks {
        out.items.reserve(est_toks - out.items.len());
    }

    let mut indent_stack = std::mem::take(&mut out.indent_stack);
    indent_stack.clear();
    indent_stack.push(base_indent);
    let mut paren_depth: u32 = 0;
    let mut at_line_start = true;

    while i < end {
        if at_line_start {
            // Measure leading horizontal whitespace on a new logical line (fast 4-space stride).
            let line_start = i;
            let mut col: u16 = 0;
            while i + 4 <= end
                && bytes[i] == b' '
                && bytes[i + 1] == b' '
                && bytes[i + 2] == b' '
                && bytes[i + 3] == b' '
            {
                col = col.saturating_add(4);
                i += 4;
            }
            while i < end {
                match bytes[i] {
                    b' ' => {
                        col = col.saturating_add(1);
                        i += 1;
                    }
                    b'\t' => {
                        col = col.saturating_add(4);
                        i += 1;
                    }
                    _ => break,
                }
            }
            if i >= end {
                break;
            }
            // Blank lines and comment-only lines do not affect indentation (`lex.comment`).
            if bytes[i] == b'\n' {
                i += 1;
                continue;
            }
            if bytes[i] == b'\r' {
                i += 1;
                if i < end && bytes[i] == b'\n' {
                    i += 1;
                }
                continue;
            }
            if bytes[i] == b'#' {
                let nl = find_newline(&bytes[..end], i + 1);
                i = if nl < end { nl + 1 } else { end };
                continue;
            }

            at_line_start = false;

            if paren_depth == 0 {
                let top_col = *indent_stack.last().unwrap();
                // Leading `.` (not `..`) continues a chained member/method expression from the
                // previous logical line without emitting `NEWLINE`, `INDENT`, or `DEDENT`
                // (`lex.indent.continuation`).
                let is_dot_continuation = bytes[i] == b'.'
                    && !(i + 1 < end && bytes[i + 1] == b'.')
                    && col >= top_col
                    && out.last_kind() == Some(TokKind::Newline)
                    && out.items.len() >= 2
                    && !matches!(
                        out.items[out.items.len() - 2].kind,
                        TokKind::Colon | TokKind::Indent | TokKind::Dedent | TokKind::Newline
                    );
                if is_dot_continuation {
                    out.items.pop();
                } else if col > top_col {
                    indent_stack.push(col);
                    out.push(TokKind::Indent, line_start as u32, i as u32);
                } else if col < top_col {
                    while indent_stack.len() > 1 && *indent_stack.last().unwrap() > col {
                        indent_stack.pop();
                        out.push(TokKind::Dedent, line_start as u32, i as u32);
                    }
                    let matched = *indent_stack.last().unwrap();
                    if matched != col {
                        diags.error(
                            Span::new(file, line_start as u32, i as u32),
                            "lex.indent.stack",
                            format!(
                                "inconsistent dedent to column {col}; expected column {matched}"
                            ),
                        );
                    }
                }
            }
        }

        // Fast inline horizontal whitespace skip (avoids outer loop + jump table on ~30% of bytes).
        while i < end && bytes[i] == b' ' {
            i += 1;
        }
        if i >= end {
            break;
        }

        let b = bytes[i];
        match b {
            b'\t' => {
                i += 1;
            }
            b'#' => {
                i = find_newline(&bytes[..end], i + 1);
            }
            b'\n' | b'\r' => {
                let start = i as u32;
                if b == b'\r' && i + 1 < end && bytes[i + 1] == b'\n' {
                    i += 2;
                } else {
                    i += 1;
                }
                if paren_depth == 0 {
                    // Avoid duplicate consecutive Newline tokens.
                    if !matches!(
                        out.last_kind(),
                        None | Some(TokKind::Newline | TokKind::Indent | TokKind::Dedent)
                    ) {
                        out.push(TokKind::Newline, start, i as u32);
                    }
                    at_line_start = true;
                }
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                // Rust-style raw string literal: `r"..."`, `r#"..."#`, `r##"..."##`, ...
                if b == b'r' && i + 1 < end && matches!(bytes[i + 1], b'"' | b'#') {
                    let mut p = i + 1;
                    while p < end && bytes[p] == b'#' {
                        p += 1;
                    }
                    if p < end && bytes[p] == b'"' {
                        let start = i;
                        let hashes = p - (i + 1);
                        i = p + 1;
                        let mut closed = false;
                        while i < end {
                            if bytes[i] == b'"' {
                                let mut h = 0;
                                while h < hashes && i + 1 + h < end && bytes[i + 1 + h] == b'#' {
                                    h += 1;
                                }
                                if h == hashes {
                                    i += 1 + hashes;
                                    closed = true;
                                    break;
                                }
                            }
                            i += 1;
                        }
                        if !closed {
                            diags.error(
                                Span::new(file, start as u32, i.min(end) as u32),
                                "lex.lit.str",
                                "unterminated raw string literal",
                            );
                        }
                        out.push(TokKind::StrLit, start as u32, i.min(end) as u32);
                        continue;
                    }
                }
                // Byte literal: `b'A'`, `b'\xFF'`, `b'\n'`, ... (`lex.lit.byte`)
                if b == b'b' && i + 1 < end && bytes[i + 1] == b'\'' {
                    let start = i;
                    i += 2;
                    let mut closed = false;
                    while i < end {
                        match bytes[i] {
                            b'\\' => i += 2,
                            b'\'' => {
                                i += 1;
                                closed = true;
                                break;
                            }
                            b'\n' => break,
                            _ => i += 1,
                        }
                    }
                    if !closed {
                        diags.error(
                            Span::new(file, start as u32, i.min(end) as u32),
                            "lex.lit.byte",
                            "unterminated byte literal",
                        );
                    }
                    out.push(TokKind::ByteLit, start as u32, i.min(end) as u32);
                    continue;
                }
                let start = i;
                i += 1;
                while i < end && IDENT_CONT[bytes[i] as usize] {
                    i += 1;
                }
                let word = &bytes[start..i];
                let kind = classify_ident(word);
                out.push(kind, start as u32, i as u32);
            }
            b'0'..=b'9' => {
                let start = i;
                let mut kind = TokKind::IntLit;
                let mut is_radix = false;
                if b == b'0'
                    && i + 1 < end
                    && matches!(bytes[i + 1], b'x' | b'X' | b'b' | b'B' | b'o' | b'O')
                {
                    is_radix = true;
                    let prefix = bytes[i + 1];
                    i += 2;
                    let mut has_digit = false;
                    match prefix {
                        b'x' | b'X' => {
                            while i < end && (bytes[i].is_ascii_hexdigit() || bytes[i] == b'_') {
                                if bytes[i] != b'_' {
                                    has_digit = true;
                                }
                                i += 1;
                            }
                        }
                        b'b' | b'B' => {
                            while i < end && matches!(bytes[i], b'0' | b'1' | b'_') {
                                if bytes[i] != b'_' {
                                    has_digit = true;
                                }
                                i += 1;
                            }
                        }
                        _ => {
                            while i < end && matches!(bytes[i], b'0'..=b'7' | b'_') {
                                if bytes[i] != b'_' {
                                    has_digit = true;
                                }
                                i += 1;
                            }
                        }
                    }
                    if !has_digit {
                        diags.error(
                            Span::new(file, start as u32, i as u32),
                            "lex.lit.int",
                            "expected digits after integer base prefix",
                        );
                    }
                } else {
                    i += 1;
                    while i < end && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                        i += 1;
                    }
                    // `lex.lit.float`: requires digits on both sides of `.` so `0..10` lexes cleanly.
                    if i + 1 < end && bytes[i] == b'.' && bytes[i + 1].is_ascii_digit() {
                        kind = TokKind::FloatLit;
                        i += 2;
                        while i < end && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                            i += 1;
                        }
                    }
                    if i < end && matches!(bytes[i], b'e' | b'E') {
                        kind = TokKind::FloatLit;
                        let exp_start = i;
                        i += 1;
                        if i < end && matches!(bytes[i], b'+' | b'-') {
                            i += 1;
                        }
                        let d_start = i;
                        while i < end && (bytes[i].is_ascii_digit() || bytes[i] == b'_') {
                            i += 1;
                        }
                        if i == d_start {
                            diags.error(
                                Span::new(file, exp_start as u32, i as u32),
                                "lex.lit.float",
                                "expected exponent digits in float literal",
                            );
                        }
                    }
                }
                if i < end && bytes[i].is_ascii_alphabetic() {
                    let s = i;
                    while i < end && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                        i += 1;
                    }
                    match LitSuffix::from_bytes(&bytes[s..i]) {
                        Some(LitSuffix::F32 | LitSuffix::F64) if !is_radix => kind = TokKind::FloatLit,
                        Some(suf) if kind == TokKind::IntLit && !matches!(suf, LitSuffix::F32 | LitSuffix::F64) => {}
                        _ => diags.error(
                            Span::new(file, s as u32, i as u32),
                            if kind == TokKind::FloatLit { "lex.lit.float" } else { "lex.lit.int" },
                            "invalid numeric literal suffix",
                        ),
                    }
                }
                out.push(kind, start as u32, i as u32);
            }
            b'"' => {
                i = lex_quoted_string(
                    bytes,
                    i,
                    i + 1,
                    end,
                    file,
                    TokKind::StrLit,
                    "unterminated string literal",
                    out,
                    diags,
                );
            }
            b'\'' => {
                let start = i;
                i += 1;
                let mut closed = false;
                while i < end {
                    match bytes[i] {
                        b'\\' => i += 2,
                        b'\'' => {
                            i += 1;
                            closed = true;
                            break;
                        }
                        b'\n' => break,
                        _ => i += 1,
                    }
                }
                if !closed {
                    diags.error(
                        Span::new(file, start as u32, i.min(end) as u32),
                        "lex.lit.char",
                        "unterminated character literal",
                    );
                }
                out.push(TokKind::CharLit, start as u32, i.min(end) as u32);
            }
            b'(' => {
                paren_depth += 1;
                out.push(TokKind::LParen, i as u32, (i + 1) as u32);
                i += 1;
            }
            b')' => {
                paren_depth = paren_depth.saturating_sub(1);
                out.push(TokKind::RParen, i as u32, (i + 1) as u32);
                i += 1;
            }
            b'[' => {
                paren_depth += 1;
                out.push(TokKind::LBracket, i as u32, (i + 1) as u32);
                i += 1;
            }
            b']' => {
                paren_depth = paren_depth.saturating_sub(1);
                out.push(TokKind::RBracket, i as u32, (i + 1) as u32);
                i += 1;
            }
            b'{' => {
                paren_depth += 1;
                out.push(TokKind::LBrace, i as u32, (i + 1) as u32);
                i += 1;
            }
            b'}' => {
                paren_depth = paren_depth.saturating_sub(1);
                out.push(TokKind::RBrace, i as u32, (i + 1) as u32);
                i += 1;
            }
            b':' => {
                out.push(TokKind::Colon, i as u32, (i + 1) as u32);
                i += 1;
            }
            b',' => {
                out.push(TokKind::Comma, i as u32, (i + 1) as u32);
                i += 1;
            }
            b'?' => {
                out.push(TokKind::Question, i as u32, (i + 1) as u32);
                i += 1;
            }
            b'@' => {
                out.push(TokKind::At, i as u32, (i + 1) as u32);
                i += 1;
            }
            b'~' => {
                out.push(TokKind::Tilde, i as u32, (i + 1) as u32);
                i += 1;
            }
            b'^' => {
                if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::CaretEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Caret, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'%' => {
                if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::PercentEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Percent, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'.' => {
                if i + 1 < end && bytes[i + 1] == b'.' {
                    out.push(TokKind::DotDot, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Dot, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'+' => {
                if i + 2 < end && bytes[i + 1] == b'=' && bytes[i + 2] == b'%' {
                    out.push(TokKind::PlusEqPercent, i as u32, (i + 3) as u32);
                    i += 3;
                } else if i + 2 < end && bytes[i + 1] == b'=' && bytes[i + 2] == b'|' {
                    out.push(TokKind::PlusEqPipe, i as u32, (i + 3) as u32);
                    i += 3;
                } else if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::PlusEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'%' {
                    out.push(TokKind::PlusPercent, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'|' {
                    out.push(TokKind::PlusPipe, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Plus, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'-' => {
                if i + 2 < end && bytes[i + 1] == b'=' && bytes[i + 2] == b'%' {
                    out.push(TokKind::MinusEqPercent, i as u32, (i + 3) as u32);
                    i += 3;
                } else if i + 2 < end && bytes[i + 1] == b'=' && bytes[i + 2] == b'|' {
                    out.push(TokKind::MinusEqPipe, i as u32, (i + 3) as u32);
                    i += 3;
                } else if i + 1 < end && bytes[i + 1] == b'>' {
                    out.push(TokKind::Arrow, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::MinusEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'%' {
                    out.push(TokKind::MinusPercent, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'|' {
                    out.push(TokKind::MinusPipe, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Minus, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'*' => {
                if i + 2 < end && bytes[i + 1] == b'=' && bytes[i + 2] == b'%' {
                    out.push(TokKind::StarEqPercent, i as u32, (i + 3) as u32);
                    i += 3;
                } else if i + 2 < end && bytes[i + 1] == b'=' && bytes[i + 2] == b'|' {
                    out.push(TokKind::StarEqPipe, i as u32, (i + 3) as u32);
                    i += 3;
                } else if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::StarEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'%' {
                    out.push(TokKind::StarPercent, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'|' {
                    out.push(TokKind::StarPipe, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Star, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'/' => {
                if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::SlashEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Slash, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'=' => {
                if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::EqEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Eq, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'!' => {
                if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::BangEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Bang, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'<' => {
                if i + 2 < end && bytes[i + 1] == b'<' && bytes[i + 2] == b'=' {
                    out.push(TokKind::ShlEq, i as u32, (i + 3) as u32);
                    i += 3;
                } else if i + 1 < end && bytes[i + 1] == b'<' {
                    out.push(TokKind::Shl, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::LtEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Lt, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'>' => {
                if i + 2 < end && bytes[i + 1] == b'>' && bytes[i + 2] == b'=' {
                    out.push(TokKind::ShrEq, i as u32, (i + 3) as u32);
                    i += 3;
                } else if i + 1 < end && bytes[i + 1] == b'>' {
                    out.push(TokKind::Shr, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::GtEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Gt, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'&' => {
                if i + 1 < end && bytes[i + 1] == b'&' {
                    out.push(TokKind::AndAnd, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::AmpEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Amp, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            b'|' => {
                if i + 1 < end && bytes[i + 1] == b'|' {
                    out.push(TokKind::OrOr, i as u32, (i + 2) as u32);
                    i += 2;
                } else if i + 1 < end && bytes[i + 1] == b'=' {
                    out.push(TokKind::PipeEq, i as u32, (i + 2) as u32);
                    i += 2;
                } else {
                    out.push(TokKind::Pipe, i as u32, (i + 1) as u32);
                    i += 1;
                }
            }
            _ => {
                if let Some(ch) = full_src[i..end].chars().next() {
                    let ch_len = ch.len_utf8();
                    diags.error(
                        Span::new(file, i as u32, (i + ch_len) as u32),
                        "lex.encoding",
                        format!("unexpected character `{ch}`"),
                    );
                    i += ch_len;
                } else {
                    diags.error(
                        Span::new(file, i as u32, (i + 1) as u32),
                        "lex.encoding",
                        format!("unexpected byte `0x{b:02X}`"),
                    );
                    i += 1;
                }
            }
        }
    }

    // Ensure logical line termination before closing dedents.
    if !matches!(
        out.last_kind(),
        None | Some(TokKind::Newline | TokKind::Indent | TokKind::Dedent)
    ) {
        out.push(TokKind::Newline, end as u32, end as u32);
    }

    // `lex.indent.eof`: emit one DEDENT for every remaining open level.
    while indent_stack.len() > 1 {
        indent_stack.pop();
        out.push(TokKind::Dedent, end as u32, end as u32);
    }
    out.indent_stack = indent_stack;
    out.push(TokKind::Eof, end as u32, end as u32);
}

#[inline]
fn classify_ident(w: &[u8]) -> TokKind {
    let b0 = w[0];
    if w.len() == 1 {
        return if b0 == b'_' {
            TokKind::Underscore
        } else {
            TokKind::Ident
        };
    }
    if !(b'a'..=b'w').contains(&b0) {
        return TokKind::Ident;
    }
    match w.len() {
        2 => match w {
            b"fn" => TokKind::KwFn,
            b"if" => TokKind::KwIf,
            b"in" => TokKind::KwIn,
            b"is" => TokKind::KwIs,
            b"or" => TokKind::KwOr,
            b"as" => TokKind::KwAs,
            _ => TokKind::Ident,
        },
        3 => match w {
            b"mut" => TokKind::KwMut,
            b"use" => TokKind::KwUse,
            b"own" => TokKind::KwOwn,
            b"set" => TokKind::KwSet,
            b"par" => TokKind::KwPar,
            b"asm" => TokKind::KwAsm,
            _ => TokKind::Ident,
        },
        4 => match w {
            b"else" => TokKind::KwElse,
            b"loop" => TokKind::KwLoop,
            b"simd" => TokKind::KwSimd,
            b"true" => TokKind::KwTrue,
            b"type" => TokKind::KwType,
            b"enum" => TokKind::KwEnum,
            b"with" => TokKind::KwWith,
            b"from" => TokKind::KwFrom,
            _ => TokKind::Ident,
        },
        5 => match w {
            b"match" => TokKind::KwMatch,
            b"false" => TokKind::KwFalse,
            b"break" => TokKind::KwBreak,
            b"const" => TokKind::KwConst,
            b"defer" => TokKind::KwDefer,
            b"where" => TokKind::KwWhere,
            b"spawn" => TokKind::KwSpawn,
            _ => TokKind::Ident,
        },
        6 => match w {
            b"return" => TokKind::KwReturn,
            b"struct" => TokKind::KwStruct,
            b"extern" => TokKind::KwExtern,
            b"unsafe" => TokKind::KwUnsafe,
            b"kernel" => TokKind::KwKernel,
            _ => TokKind::Ident,
        },
        7 => match w {
            b"profile" => TokKind::KwProfile,
            _ => TokKind::Ident,
        },
        8 => match w {
            b"continue" => TokKind::KwContinue,
            b"parallel" => TokKind::KwParallel,
            _ => TokKind::Ident,
        },
        _ => TokKind::Ident,
    }
}

/// Parses a Neolang integer literal token slice (`123`, `1_000`, `0xff`, `0b1010`, `0o77`)
/// into `i128` per `lex.lit.int`. Fast-paths short decimal literals in 64-bit registers.
#[inline]
pub fn parse_int_literal(text: &str) -> Result<i128, &'static str> {
    let bytes = text.as_bytes();
    // Ultra-fast 64-bit path for common decimal literals (99.9% of literals in real code).
    if !bytes.is_empty()
        && bytes.len() <= 18
        && !(bytes.len() >= 2 && bytes[0] == b'0' && !bytes[1].is_ascii_digit())
    {
        let mut acc: u64 = 0;
        let mut ok = true;
        for &b in bytes {
            if b.is_ascii_digit() {
                acc = acc * 10 + (b - b'0') as u64;
            } else if b == b'_' {
                continue;
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return Ok(acc as i128);
        }
    }
    parse_int_literal_slow(bytes)
}

#[cold]
fn parse_int_literal_slow(bytes: &[u8]) -> Result<i128, &'static str> {
    let text = std::str::from_utf8(bytes).map_err(|_| "invalid digit in integer literal")?;
    let (digits_str, _) = split_lit_suffix(text);
    let bytes = digits_str.as_bytes();
    let (radix, start) = if bytes.len() >= 2 && bytes[0] == b'0' {
        match bytes[1] {
            b'x' | b'X' => (16i128, 2),
            b'b' | b'B' => (2i128, 2),
            b'o' | b'O' => (8i128, 2),
            _ => (10i128, 0),
        }
    } else {
        (10i128, 0)
    };
    let mut acc: i128 = 0;
    for &b in &bytes[start..] {
        if b == b'_' {
            continue;
        }
        let digit = match b {
            b'0'..=b'9' => (b - b'0') as i128,
            b'a'..=b'f' => (b - b'a' + 10) as i128,
            b'A'..=b'F' => (b - b'A' + 10) as i128,
            _ => return Err("invalid digit in integer literal"),
        };
        if digit >= radix {
            return Err("digit out of range for base");
        }
        acc = acc
            .checked_mul(radix)
            .and_then(|v| v.checked_add(digit))
            .ok_or("integer literal overflows i128")?;
    }
    Ok(acc)
}

/// Parses a Neolang float literal token slice (stripping `_`) into `f64`.
/// Callers with raw token text should strip any type suffix first via `split_lit_suffix`.
pub fn parse_float_literal(text: &str) -> Result<f64, &'static str> {
    let bytes = text.as_bytes();
    if !bytes.contains(&b'_') {
        return text.parse::<f64>().map_err(|_| "invalid float literal");
    }
    if bytes.len() <= 64 {
        let mut buf = [0u8; 64];
        let mut n = 0usize;
        for &b in bytes {
            if b != b'_' {
                buf[n] = b;
                n += 1;
            }
        }
        if let Ok(s) = std::str::from_utf8(&buf[..n]) {
            return s.parse::<f64>().map_err(|_| "invalid float literal");
        }
        return Err("invalid float literal");
    }
    let mut clean = String::with_capacity(bytes.len());
    for c in text.chars() {
        if c != '_' {
            clean.push(c);
        }
    }
    clean.parse::<f64>().map_err(|_| "invalid float literal")
}

#[inline]
fn hex_val(b: u8) -> u8 {
    match b {
        b'0'..=b'9' => b - b'0',
        b'a'..=b'f' => b - b'a' + 10,
        b'A'..=b'F' => b - b'A' + 10,
        _ => 0,
    }
}

/// Result of parsing a single escape sequence starting at `bytes[i] == b'\\'`.
pub enum StringEscape {
    Char { len: usize, ch: char },
    Percent,
    Error { len: usize, msg: &'static str },
    Unknown { len: usize, byte: u8 },
}

/// Parses a single Neolang string escape starting at `bytes[i]` (caller ensures `bytes[i] == b'\\'` and `i + 1 < bytes.len()`).
pub fn parse_string_escape(bytes: &[u8], i: usize) -> StringEscape {
    match bytes[i + 1] {
        b'n' => StringEscape::Char { len: 2, ch: '\n' },
        b'r' => StringEscape::Char { len: 2, ch: '\r' },
        b't' => StringEscape::Char { len: 2, ch: '\t' },
        b'0' => StringEscape::Char { len: 2, ch: '\0' },
        b'\\' => StringEscape::Char { len: 2, ch: '\\' },
        b'"' => StringEscape::Char { len: 2, ch: '"' },
        b'\'' => StringEscape::Char { len: 2, ch: '\'' },
        b'%' => StringEscape::Percent,
        b'x' => {
            if i + 3 < bytes.len()
                && bytes[i + 2].is_ascii_hexdigit()
                && bytes[i + 3].is_ascii_hexdigit()
            {
                let val = (hex_val(bytes[i + 2]) << 4) | hex_val(bytes[i + 3]);
                if val <= 0x7F {
                    StringEscape::Char {
                        len: 4,
                        ch: val as char,
                    }
                } else {
                    StringEscape::Error {
                        len: 4,
                        msg: "hex escape in string literal must be ASCII (<= \\x7F); use \\u{...} for Unicode",
                    }
                }
            } else {
                StringEscape::Error {
                    len: 2,
                    msg: "expected two hex digits after `\\x`",
                }
            }
        }
        b'u' => {
            if i + 2 < bytes.len() && bytes[i + 2] == b'{' {
                let mut p = i + 3;
                let mut val: u32 = 0;
                let mut digits = 0usize;
                while p < bytes.len() && bytes[p].is_ascii_hexdigit() {
                    if digits < 6 {
                        val = (val << 4) | (hex_val(bytes[p]) as u32);
                    }
                    digits += 1;
                    p += 1;
                }
                if p < bytes.len() && bytes[p] == b'}' {
                    let len = p + 1 - i;
                    if (1..=6).contains(&digits) {
                        if let Some(ch) = char::from_u32(val) {
                            return StringEscape::Char { len, ch };
                        }
                    }
                    StringEscape::Error {
                        len,
                        msg: "invalid Unicode scalar value in `\\u{...}` escape",
                    }
                } else {
                    StringEscape::Error {
                        len: p - i,
                        msg: "unterminated `\\u{...}` Unicode escape",
                    }
                }
            } else {
                StringEscape::Error {
                    len: 2,
                    msg: "expected `{` after `\\u` in Unicode escape",
                }
            }
        }
        other => {
            let ch_len = if other < 0x80 {
                1
            } else if other < 0xE0 {
                2
            } else if other < 0xF0 {
                3
            } else {
                4
            }
            .min(bytes.len() - (i + 1));
            StringEscape::Unknown {
                len: 1 + ch_len,
                byte: other,
            }
        }
    }
}

/// Unescapes a Neolang string literal token slice (regular `"..."` or raw `r#"..."#`).
pub fn unescape_string_literal(raw: &str) -> String {
    if let Some(rest) = raw.strip_prefix('r') {
        let hashes = rest.bytes().take_while(|&b| b == b'#').count();
        let prefix_len = 1 + hashes + 1; // `r` + `#`* + `"`
        let suffix_len = 1 + hashes; // `"` + `#`*
        if raw.len() >= prefix_len + suffix_len
            && raw.as_bytes()[prefix_len - 1] == b'"'
            && raw.as_bytes()[raw.len() - suffix_len] == b'"'
        {
            return raw[prefix_len..raw.len() - suffix_len].to_string();
        }
        return raw.to_string();
    }
    let inner = raw
        .strip_prefix('"')
        .and_then(|s| s.strip_suffix('"'))
        .unwrap_or(raw);
    let bytes = inner.as_bytes();
    if !bytes.contains(&b'\\') {
        return inner.to_string();
    }
    let mut out = String::with_capacity(inner.len());
    let mut run_start = 0;
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'\\' && i + 1 < bytes.len() {
            if i > run_start {
                out.push_str(&inner[run_start..i]);
            }
            match parse_string_escape(bytes, i) {
                StringEscape::Char { len, ch } => {
                    out.push(ch);
                    i += len;
                }
                StringEscape::Percent => {
                    out.push_str("\\%");
                    i += 2;
                }
                StringEscape::Unknown { len, byte } => {
                    out.push(byte as char);
                    i += len;
                }
                StringEscape::Error { len, .. } => {
                    i += len;
                }
            }
            run_start = i;
        } else {
            i += 1;
        }
    }
    if run_start < inner.len() {
        out.push_str(&inner[run_start..]);
    }
    out
}

/// Segment of an unescaped `print`/`write`/`format` template string.
pub enum FormatPart<'a> {
    Lit(&'a [u8]),
    Spec(&'a str),
}

/// Iterates literal byte chunks and `%...` format specifiers in an unescaped format template.
pub fn for_each_format_part<'a>(tmpl: &'a str, mut f: impl FnMut(FormatPart<'a>)) {
    let bytes = tmpl.as_bytes();
    let mut bi = 0;
    let mut lit_start = 0;
    while bi < bytes.len() {
        if (bytes[bi] == b'\\' || bytes[bi] == b'%')
            && bi + 1 < bytes.len()
            && bytes[bi + 1] == b'%'
        {
            if bi > lit_start {
                f(FormatPart::Lit(&bytes[lit_start..bi]));
            }
            f(FormatPart::Lit(b"%"));
            bi += 2;
            lit_start = bi;
        } else if bytes[bi] == b'%' {
            if bi > lit_start {
                f(FormatPart::Lit(&bytes[lit_start..bi]));
            }
            bi += 1;
            let s0 = bi;
            if bi < bytes.len() && matches!(bytes[bi], b'<' | b'>') {
                bi += 1;
            }
            while bi < bytes.len() && bytes[bi].is_ascii_digit() {
                bi += 1;
            }
            if bi + 1 < bytes.len() && bytes[bi] == b'.' && bytes[bi + 1].is_ascii_digit() {
                bi += 1;
                while bi < bytes.len() && bytes[bi].is_ascii_digit() {
                    bi += 1;
                }
            }
            if bi < bytes.len() && matches!(bytes[bi], b'x' | b'X' | b'b' | b'?') {
                bi += 1;
            }
            f(FormatPart::Spec(&tmpl[s0..bi]));
            lit_start = bi;
        } else {
            bi += 1;
        }
    }
    if lit_start < bytes.len() {
        f(FormatPart::Lit(&bytes[lit_start..]));
    }
}

/// Fast SWAR/slice newline finder starting from `pos`. Returns index of `\n` or `bytes.len()`.
#[inline]
pub fn find_newline(bytes: &[u8], start: usize) -> usize {
    let mut i = start;
    let len = bytes.len();
    // 8-byte SWAR scan for 0x0A ('\n')
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const NL: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    while i + 8 <= len {
        let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
        let x = word ^ NL;
        let has_zero = x.wrapping_sub(LO) & !x & HI;
        if has_zero != 0 {
            let tz = if cfg!(target_endian = "little") {
                has_zero.trailing_zeros() >> 3
            } else {
                has_zero.leading_zeros() >> 3
            };
            return i + (tz as usize);
        }
        i += 8;
    }
    while i < len {
        if bytes[i] == b'\n' {
            return i;
        }
        i += 1;
    }
    len
}

/// 256-byte lookup table for Pass 1 body skipping and chunk boundary scanning:
/// 0 = normal byte, 1 = `\n`, 2 = open delim `([{`, 3 = close delim `)]}`,
/// 4 = `"`, 5 = `#`, 6 = `'`.
const BODY_SCAN_CLASS: [u8; 256] = {
    let mut t = [0u8; 256];
    t[b'\n' as usize] = 1;
    t[b'(' as usize] = 2;
    t[b'[' as usize] = 2;
    t[b'{' as usize] = 2;
    t[b')' as usize] = 3;
    t[b']' as usize] = 3;
    t[b'}' as usize] = 3;
    t[b'"' as usize] = 4;
    t[b'#' as usize] = 5;
    t[b'\'' as usize] = 6;
    t
};

/// Advances past one logical line starting at `i` (consuming any multiline raw strings
/// `r#*"..."#*` in full) while updating `depth` for balanced `()`, `[]`, `{}`.
/// Returns the byte offset immediately after the terminating `\n` (or `bytes.len()`).
#[inline]
fn advance_line_tracking_depth(bytes: &[u8], mut i: usize, depth: &mut u32) -> usize {
    let len = bytes.len();
    while i < len {
        while i + 4 <= len
            && (BODY_SCAN_CLASS[bytes[i] as usize]
                | BODY_SCAN_CLASS[bytes[i + 1] as usize]
                | BODY_SCAN_CLASS[bytes[i + 2] as usize]
                | BODY_SCAN_CLASS[bytes[i + 3] as usize])
                == 0
        {
            i += 4;
        }
        while i < len && BODY_SCAN_CLASS[bytes[i] as usize] == 0 {
            i += 1;
        }
        if i >= len {
            return len;
        }
        match BODY_SCAN_CLASS[bytes[i] as usize] {
            1 => return i + 1,
            2 => {
                *depth += 1;
                i += 1;
            }
            3 => {
                *depth = depth.saturating_sub(1);
                i += 1;
            }
            4 => {
                // `"` — either `r"..."` raw string or normal `"..."` string.
                if i >= 1
                    && bytes[i - 1] == b'r'
                    && (i == 1 || !IDENT_CONT[bytes[i - 2] as usize])
                {
                    i += 1;
                    while i < len && bytes[i] != b'"' {
                        i += 1;
                    }
                    if i < len {
                        i += 1;
                    }
                } else {
                    i += 1;
                    while i < len {
                        let c = bytes[i];
                        if c == b'\\' {
                            if i + 1 < len && bytes[i + 1] != b'\n' {
                                i += 2;
                                continue;
                            }
                            i += 1;
                            break;
                        }
                        if c == b'"' {
                            i += 1;
                            break;
                        }
                        if c == b'\n' {
                            break;
                        }
                        i += 1;
                    }
                }
            }
            5 => {
                // `#` — either `r#+"..."#+` raw string or `#` line comment.
                if i >= 1
                    && bytes[i - 1] == b'r'
                    && (i == 1 || !IDENT_CONT[bytes[i - 2] as usize])
                {
                    let mut p = i + 1;
                    while p < len && bytes[p] == b'#' {
                        p += 1;
                    }
                    if p < len && bytes[p] == b'"' {
                        let hashes = p - i;
                        i = p + 1;
                        while i < len {
                            while i < len && bytes[i] != b'"' {
                                i += 1;
                            }
                            if i >= len {
                                break;
                            }
                            let mut h = 0;
                            while h < hashes && i + 1 + h < len && bytes[i + 1 + h] == b'#' {
                                h += 1;
                            }
                            i += 1 + h;
                            if h == hashes {
                                break;
                            }
                        }
                        continue;
                    }
                }
                let nl = find_newline(bytes, i + 1);
                return if nl < len { nl + 1 } else { len };
            }
            _ => {
                // `'` — byte literal.
                i += 1;
                while i < len {
                    let c = bytes[i];
                    if c == b'\\' {
                        if i + 1 < len && bytes[i + 1] != b'\n' {
                            i += 2;
                            continue;
                        }
                        i += 1;
                        break;
                    }
                    if c == b'\'' {
                        i += 1;
                        break;
                    }
                    if c == b'\n' {
                        break;
                    }
                    i += 1;
                }
            }
        }
    }
    len
}

#[inline]
fn is_raw_string_quote(bytes: &[u8], q: usize) -> bool {
    let mut p = q;
    while p > 0 && bytes[p - 1] == b'#' {
        p -= 1;
    }
    p > 0 && bytes[p - 1] == b'r' && (p == 1 || !IDENT_CONT[bytes[p - 2] as usize])
}

/// Fast 32-byte unrolled SWAR check for whether `bytes` may contain any raw string (`r"..."` or `r#+"..."#+`).
#[inline]
pub fn has_raw_string(bytes: &[u8]) -> bool {
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const QUOT: u64 = 0x2222_2222_2222_2222;
    let len = bytes.len();
    let mut i = 0usize;
    while i + 32 <= len {
        let w0 = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap()) ^ QUOT;
        let w1 = u64::from_ne_bytes(bytes[i + 8..i + 16].try_into().unwrap()) ^ QUOT;
        let w2 = u64::from_ne_bytes(bytes[i + 16..i + 24].try_into().unwrap()) ^ QUOT;
        let w3 = u64::from_ne_bytes(bytes[i + 24..i + 32].try_into().unwrap()) ^ QUOT;
        let m0 = w0.wrapping_sub(LO) & !w0 & HI;
        let m1 = w1.wrapping_sub(LO) & !w1 & HI;
        let m2 = w2.wrapping_sub(LO) & !w2 & HI;
        let m3 = w3.wrapping_sub(LO) & !w3 & HI;
        if (m0 | m1 | m2 | m3) != 0 {
            for k in 0..32 {
                if bytes[i + k] == b'"' && is_raw_string_quote(bytes, i + k) {
                    return true;
                }
            }
        }
        i += 32;
    }
    while i < len {
        if bytes[i] == b'"' && is_raw_string_quote(bytes, i) {
            return true;
        }
        i += 1;
    }
    false
}

#[inline]
fn starts_kw(rest: &[u8], kw: &[u8]) -> bool {
    rest.starts_with(kw) && {
        let after = rest.get(kw.len()).copied().unwrap_or(b' ');
        !(after.is_ascii_alphanumeric() || after == b'_')
    }
}

#[inline]
fn starts_top_level_decl(bytes: &[u8], pos: usize) -> bool {
    let rest = &bytes[pos..];
    if rest.is_empty() {
        return false;
    }
    match rest[0] {
        b'@' => true,
        b'f' => starts_kw(rest, b"fn") || starts_kw(rest, b"flags"),
        b's' => starts_kw(rest, b"struct") || starts_kw(rest, b"static_assert"),
        b'e' => starts_kw(rest, b"enum") || starts_kw(rest, b"extern"),
        b'v' => starts_kw(rest, b"view") || starts_kw(rest, b"vtable"),
        b'a' => starts_kw(rest, b"asm"),
        b'k' => starts_kw(rest, b"kernel"),
        b't' => starts_kw(rest, b"type"),
        b'c' => starts_kw(rest, b"const"),
        b'u' => starts_kw(rest, b"use"),
        b'o' => starts_kw(rest, b"objc"),
        _ => false,
    }
}

/// Column-0 declaration starter that cannot validly appear inside a multiline expression or type.
#[inline]
fn starts_safe_split_decl(bytes: &[u8], pos: usize) -> bool {
    let rest = &bytes[pos..];
    if rest.is_empty() {
        return false;
    }
    if rest.starts_with(b"fn ") || rest.starts_with(b"fn\t") {
        let mut p = 3;
        while p < rest.len() && (rest[p] == b' ' || rest[p] == b'\t') {
            p += 1;
        }
        return p < rest.len() && (rest[p].is_ascii_alphabetic() || rest[p] == b'_');
    }
    let kw: &[u8] = match rest[0] {
        b's' => {
            if rest.starts_with(b"static_assert") {
                let after = rest.get(13).copied().unwrap_or(b' ');
                return after == b' ' || after == b'\t' || after == b'(';
            }
            b"struct"
        }
        b'e' => b"enum",
        b'f' => b"flags",
        b'v' => {
            if rest.starts_with(b"vtable") {
                b"vtable"
            } else {
                b"view"
            }
        }
        b't' => b"type",
        b'c' => b"const",
        b'u' => b"use",
        b'o' => b"objc",
        b'a' => b"asm",
        b'k' => b"kernel",
        _ => return false,
    };
    rest.starts_with(kw) && matches!(rest.get(kw.len()).copied().unwrap_or(b' '), b' ' | b'\t')
}

/// Walks backwards over any immediately preceding column-0 `@attr` lines (ignoring blank/comment
/// lines) so a chunk split lands before the item's first attribute.
fn rewind_leading_attrs(bytes: &[u8], mut pos: usize) -> usize {
    let mut best = pos;
    while pos > 0 {
        let mut line_end = pos - 1;
        if line_end > 0 && bytes[line_end - 1] == b'\r' {
            line_end -= 1;
        }
        let mut line_start = line_end;
        while line_start > 0 && bytes[line_start - 1] != b'\n' {
            line_start -= 1;
        }
        let line = &bytes[line_start..line_end];
        let mut first = 0usize;
        while first < line.len() && (line[first] == b' ' || line[first] == b'\t') {
            first += 1;
        }
        if first == line.len() || line[first] == b'#' {
            pos = line_start;
            continue;
        }
        if line[0] == b'@' {
            best = line_start;
            pos = line_start;
            continue;
        }
        break;
    }
    best
}

/// Skips an indented top-level block starting at `body_start` (immediately after
/// the header's `\n`) while respecting multiline raw strings (`r#*"..."#*`) and
/// balanced `()`, `[]`, `{}` delimiter depth.
/// Returns the byte offset of the first non-blank, non-comment column-0 line
/// at delimiter depth 0 (or `bytes.len()`).
#[inline]
pub fn skip_indented_body(bytes: &[u8], mut pos: usize) -> usize {
    let len = bytes.len();
    let mut depth: u32 = 0;
    while pos < len {
        let b = bytes[pos];
        if depth == 0 {
            if b != b' ' && b != b'\t' && b != b'\n' && b != b'\r' && b != b'#' {
                break;
            }
        } else if starts_top_level_decl(bytes, pos) {
            // Recover from unclosed `(` / `[` in incomplete files (e.g. LSP edits).
            break;
        }
        pos = advance_line_tracking_depth(bytes, pos, &mut depth);
    }
    pos
}

/// Fast path for `skip_indented_body` that uses a single 8-byte SWAR pass to scan for
/// newlines and raw-string quotes (`r#*"`) simultaneously. Falls back to `skip_indented_body`
/// only when a raw string or rare column-0 continuation line is actually encountered.
/// Sets `*saw_raw = true` if a raw-string quote is detected.
#[inline]
pub fn skip_indented_body_fast(
    bytes: &[u8],
    body_start: usize,
    chunk_has_raw: bool,
    saw_raw: &mut bool,
) -> usize {
    if chunk_has_raw {
        return skip_indented_body(bytes, body_start);
    }
    const LO: u64 = 0x0101_0101_0101_0101;
    const HI: u64 = 0x8080_8080_8080_8080;
    const NL: u64 = 0x0A0A_0A0A_0A0A_0A0A;
    const QUOT: u64 = 0x2222_2222_2222_2222;
    let len = bytes.len();
    let mut pos = body_start;
    while pos < len {
        let b = bytes[pos];
        if b != b' ' && b != b'\t' && b != b'\n' && b != b'\r' && b != b'#' {
            if starts_top_level_decl(bytes, pos) {
                return pos;
            }
            // Rare column-0 continuation line (e.g. multiline `(` / `[`): verify exact depth.
            return skip_indented_body(bytes, body_start);
        }
        // Fused SWAR scan for '\n' or '"' in the current line.
        let mut i = pos;
        let nl = 'line: loop {
            while i + 8 <= len {
                let word = u64::from_ne_bytes(bytes[i..i + 8].try_into().unwrap());
                let x_nl = word ^ NL;
                let x_q = word ^ QUOT;
                let m_nl = x_nl.wrapping_sub(LO) & !x_nl & HI;
                let m_q = x_q.wrapping_sub(LO) & !x_q & HI;
                if (m_nl | m_q) != 0 {
                    let tz_nl = if m_nl != 0 {
                        if cfg!(target_endian = "little") {
                            (m_nl.trailing_zeros() >> 3) as usize
                        } else {
                            (m_nl.leading_zeros() >> 3) as usize
                        }
                    } else {
                        8
                    };
                    let tz_q = if m_q != 0 {
                        if cfg!(target_endian = "little") {
                            (m_q.trailing_zeros() >> 3) as usize
                        } else {
                            (m_q.leading_zeros() >> 3) as usize
                        }
                    } else {
                        8
                    };
                    if tz_q < tz_nl {
                        let q_pos = i + tz_q;
                        if is_raw_string_quote(bytes, q_pos) {
                            *saw_raw = true;
                            return skip_indented_body(bytes, body_start);
                        }
                        i = q_pos + 1;
                        continue 'line;
                    }
                    break 'line i + tz_nl;
                }
                i += 8;
            }
            while i < len {
                let c = bytes[i];
                if c == b'\n' {
                    break 'line i;
                }
                if c == b'"' && is_raw_string_quote(bytes, i) {
                    *saw_raw = true;
                    return skip_indented_body(bytes, body_start);
                }
                i += 1;
            }
            break 'line len;
        };
        pos = if nl < len { nl + 1 } else { len };
    }
    len
}

/// Fast speculative top-level chunk splitter assuming no multiline raw strings span a split
/// boundary. Callers that use this must detect raw strings during scanning and fall back to
/// `split_top_level_chunks_exact` if any worker encounters a raw string.
pub fn split_top_level_chunks_speculative(bytes: &[u8], num_chunks: usize) -> Vec<(usize, usize)> {
    let len = bytes.len();
    if len == 0 || num_chunks <= 1 {
        return vec![(0, len)];
    }
    let chunk_size = len / num_chunks;
    if chunk_size < 4096 {
        return vec![(0, len)];
    }
    let mut bounds = Vec::with_capacity(num_chunks + 1);
    bounds.push(0usize);
    for k in 1..num_chunks {
        let approx = k * chunk_size;
        let prev = *bounds.last().unwrap();
        if approx <= prev {
            continue;
        }
        let mut p = find_newline(bytes, approx);
        if p < len {
            p += 1;
        }
        while p < len {
            if starts_safe_split_decl(bytes, p) {
                let split = rewind_leading_attrs(bytes, p);
                if split > prev {
                    bounds.push(split);
                    break;
                }
            }
            let nl = find_newline(bytes, p);
            p = if nl < len { nl + 1 } else { len };
        }
    }
    bounds.push(len);
    bounds.windows(2).map(|w| (w[0], w[1])).collect()
}

/// Exact depth- and raw-string-aware top-level chunk splitter.
pub fn split_top_level_chunks_exact(bytes: &[u8], num_chunks: usize) -> Vec<(usize, usize)> {
    let len = bytes.len();
    if len == 0 || num_chunks <= 1 {
        return vec![(0, len)];
    }
    let chunk_size = len / num_chunks;
    if chunk_size < 4096 {
        return vec![(0, len)];
    }
    let mut bounds = Vec::with_capacity(num_chunks + 1);
    bounds.push(0usize);
    let mut next_k = 1usize;
    let mut target = chunk_size;
    let mut depth: u32 = 0;
    let mut prev_is_attr = false;
    let mut pos = 0usize;

    while pos < len {
        if depth == 0 {
            let b = bytes[pos];
            if b == b'@' {
                if pos >= target && !prev_is_attr {
                    bounds.push(pos);
                    while next_k < num_chunks && next_k * chunk_size <= pos {
                        next_k += 1;
                    }
                    if next_k >= num_chunks {
                        break;
                    }
                    target = next_k * chunk_size;
                }
                prev_is_attr = true;
            } else if b == b'\n' || b == b'\r' || b == b'#' {
                // Blank or column-0 comment line: preserve `prev_is_attr`.
            } else if b == b' ' || b == b'\t' {
                if prev_is_attr {
                    let mut p = pos + 1;
                    while p < len && (bytes[p] == b' ' || bytes[p] == b'\t') {
                        p += 1;
                    }
                    if p < len && bytes[p] != b'\n' && bytes[p] != b'\r' && bytes[p] != b'#' {
                        prev_is_attr = false;
                    }
                }
            } else {
                if pos >= target && !prev_is_attr {
                    bounds.push(pos);
                    while next_k < num_chunks && next_k * chunk_size <= pos {
                        next_k += 1;
                    }
                    if next_k >= num_chunks {
                        break;
                    }
                    target = next_k * chunk_size;
                }
                prev_is_attr = false;
            }
        }
        pos = advance_line_tracking_depth(bytes, pos, &mut depth);
    }

    bounds.push(len);
    bounds.windows(2).map(|w| (w[0], w[1])).collect()
}

/// Splits a large source buffer into `num_chunks` byte ranges aligned on
/// column-0 top-level declaration boundaries (never splitting inside a body,
/// multiline raw string, unclosed delimiter, or between an `@attr` and its declaration).
pub fn split_top_level_chunks(bytes: &[u8], num_chunks: usize) -> Vec<(usize, usize)> {
    if has_raw_string(bytes) {
        split_top_level_chunks_exact(bytes, num_chunks)
    } else {
        split_top_level_chunks_speculative(bytes, num_chunks)
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn lex_quoted_string(
    bytes: &[u8],
    start: usize,
    mut i: usize,
    end: usize,
    file: FileId,
    kind: TokKind,
    unterminated_msg: &str,
    out: &mut Tokens,
    diags: &mut DiagBag,
) -> usize {
    let mut closed = false;
    while i < end {
        match bytes[i] {
            b'\\' => {
                let esc_start = i;
                if i + 1 >= end || bytes[i + 1] == b'\n' {
                    i += 1;
                    break;
                }
                match parse_string_escape(&bytes[..end], i) {
                    StringEscape::Char { len, .. } => i += len,
                    StringEscape::Percent => i += 2,
                    StringEscape::Error { len, msg } => {
                        diags.error(
                            Span::new(file, esc_start as u32, (esc_start + len) as u32),
                            "lex.lit.str",
                            msg,
                        );
                        i += len;
                    }
                    StringEscape::Unknown { len, byte } => {
                        diags.error(
                            Span::new(file, esc_start as u32, (esc_start + len) as u32),
                            "lex.lit.str",
                            format!("unknown escape sequence `\\{}`", byte as char),
                        );
                        i += len;
                    }
                }
            }
            b'"' => {
                i += 1;
                closed = true;
                break;
            }
            b'\n' => break,
            _ => i += 1,
        }
    }
    if !closed {
        diags.error(
            Span::new(file, start as u32, i.min(end) as u32),
            "lex.lit.str",
            unterminated_msg,
        );
    }
    out.push(kind, start as u32, i.min(end) as u32);
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lex_offside_indent_and_range_disambiguation() {
        let src = "fn main():\n    # comment\n    loop i in 0..10:\n        x = (1 +\n            2)\n    return 0\n";
        let mut toks = Tokens::new();
        let mut diags = DiagBag::new();
        lex_slice(
            src,
            0,
            src.len() as u32,
            FileId(0),
            0,
            &mut toks,
            &mut diags,
        );
        assert!(!diags.has_errors(), "{:?}", diags.items());

        // `0..10` must lex as IntLit DotDot IntLit (not FloatLit!)
        assert!(toks.items.windows(3).any(|w| {
            [w[0].kind, w[1].kind, w[2].kind] == [TokKind::IntLit, TokKind::DotDot, TokKind::IntLit]
        }));
        // Indents and dedents must be balanced.
        let indents = toks
            .items
            .iter()
            .filter(|t| t.kind == TokKind::Indent)
            .count();
        let dedents = toks
            .items
            .iter()
            .filter(|t| t.kind == TokKind::Dedent)
            .count();
        assert_eq!(indents, 2);
        assert_eq!(dedents, 2);
    }

    #[test]
    fn lex_inconsistent_dedent_reports_spec_rule() {
        let src = "fn f():\n    x = 1\n  y = 2\n";
        let mut toks = Tokens::new();
        let mut diags = DiagBag::new();
        lex_slice(
            src,
            0,
            src.len() as u32,
            FileId(0),
            0,
            &mut toks,
            &mut diags,
        );
        assert!(diags.has_rule("lex.indent.stack"));
    }

    #[test]
    fn lex_deep_indentation_exceeding_32_levels() {
        let mut src = String::from("fn f():\n");
        for depth in 1..=50 {
            for _ in 0..depth {
                src.push_str("  ");
            }
            src.push_str("if true:\n");
        }
        for _ in 0..51 {
            src.push_str("  ");
        }
        src.push_str("x = 1\n");
        let mut toks = Tokens::new();
        let mut diags = DiagBag::new();
        lex_slice(
            &src,
            0,
            src.len() as u32,
            FileId(0),
            0,
            &mut toks,
            &mut diags,
        );
        assert!(!diags.has_errors(), "unexpected diags: {diags:?}");
        let indents = toks.items.iter().filter(|t| t.kind == TokKind::Indent).count();
        let dedents = toks.items.iter().filter(|t| t.kind == TokKind::Dedent).count();
        assert_eq!(indents, 51);
        assert_eq!(dedents, 51);
    }

    #[test]
    fn lex_literals_all_bases() {
        assert_eq!(parse_int_literal("1_000_000").unwrap(), 1_000_000);
        assert_eq!(parse_int_literal("0xFF_00").unwrap(), 0xFF00);
        assert_eq!(parse_int_literal("0b1010_0101").unwrap(), 0xA5);
        assert_eq!(parse_int_literal("0o755").unwrap(), 0o755);
        assert_eq!(parse_float_literal("3.14_15e2").unwrap(), 314.15);
    }

    #[test]
    fn skip_body_and_chunk_splitting() {
        let src =
            "@profile\nfn a() -> i32:\n    x = 1\n    return x\n\nfn b() -> i32:\n    return 2\n";
        let b = src.as_bytes();
        let body_start = src.find("    x = 1").unwrap();
        let next = skip_indented_body(b, body_start);
        assert!(src[next..].starts_with("fn b()"));
    }

    #[test]
    fn lex_raw_strings_and_escapes() {
        let src = "a = r\"C:\\Users\\Bay\\\"\nb = r#\"say \"hi\"\"#\nc = r##\"line1\nline2\"##\nd = \"a\\nb\\x41\\u{1F600}\"\n";
        let mut toks = Tokens::new();
        let mut diags = DiagBag::new();
        lex_slice(src, 0, src.len() as u32, FileId(0), 0, &mut toks, &mut diags);
        assert!(!diags.has_errors(), "unexpected diags: {diags:?}");
        let strs: Vec<String> = (0..toks.len())
            .filter(|&i| toks.kind(i) == TokKind::StrLit)
            .map(|i| unescape_string_literal(&src[toks.start(i) as usize..toks.end(i) as usize]))
            .collect();
        assert_eq!(
            strs,
            vec![
                "C:\\Users\\Bay\\".to_string(),
                "say \"hi\"".to_string(),
                "line1\nline2".to_string(),
                "a\nbA\u{1F600}".to_string(),
            ]
        );
    }

    #[test]
    fn lex_invalid_string_escapes_error() {
        for bad in [
            "x = \"\\q\"\n",
            "x = \"\\xFF\"\n",
            "x = \"\\x1\"\n",
            "x = \"\\u{}\"\n",
            "x = \"\\u{D800}\"\n",
            "x = r#\"unterminated\n",
        ] {
            let mut toks = Tokens::new();
            let mut diags = DiagBag::new();
            lex_slice(bad, 0, bad.len() as u32, FileId(0), 0, &mut toks, &mut diags);
            assert!(
                diags.has_rule("lex.lit.str"),
                "expected lex.lit.str error for: {bad:?}"
            );
        }
    }
}
