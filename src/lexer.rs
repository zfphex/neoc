use crate::token::{TokenKind, Tokens};

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

const IS_SPACE: u8 = 1;
const IS_IDENT_START: u8 = 2;
const IS_IDENT_BODY: u8 = 4;
const IS_DIGIT: u8 = 8;

#[allow(dead_code)]
const CLASS_OTHER: u8 = 0;
const CLASS_IDENT: u8 = 1;
const CLASS_DIGIT: u8 = 2;
const CLASS_NEWLINE: u8 = 3;
const CLASS_COMMENT: u8 = 4;
const CLASS_STRING: u8 = 5;
const CLASS_COLON: u8 = 6;
const CLASS_LPAREN: u8 = 7;
const CLASS_RPAREN: u8 = 8;
const CLASS_COMMA: u8 = 9;
const CLASS_LBRACE: u8 = 10;
const CLASS_RBRACE: u8 = 11;
const CLASS_LBRACKET: u8 = 12;
const CLASS_RBRACKET: u8 = 13;

const BYTE_CLASS: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        if (b >= b'a' && b <= b'z') || (b >= b'A' && b <= b'Z') || b == b'_' {
            table[i] = CLASS_IDENT;
        } else if b >= b'0' && b <= b'9' {
            table[i] = CLASS_DIGIT;
        } else if b == b'\n' {
            table[i] = CLASS_NEWLINE;
        } else if b == b'#' {
            table[i] = CLASS_COMMENT;
        } else if b == b'"' {
            table[i] = CLASS_STRING;
        } else if b == b':' {
            table[i] = CLASS_COLON;
        } else if b == b'(' {
            table[i] = CLASS_LPAREN;
        } else if b == b')' {
            table[i] = CLASS_RPAREN;
        } else if b == b',' {
            table[i] = CLASS_COMMA;
        } else if b == b'{' {
            table[i] = CLASS_LBRACE;
        } else if b == b'}' {
            table[i] = CLASS_RBRACE;
        } else if b == b'[' {
            table[i] = CLASS_LBRACKET;
        } else if b == b']' {
            table[i] = CLASS_RBRACKET;
        }
        i += 1;
    }
    table
};

const CHAR_KIND: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 0;
    while i < 256 {
        let b = i as u8;
        if b == b' ' || b == b'\t' || b == b'\r' {
            table[i] |= IS_SPACE;
        }
        if (b >= b'a' && b <= b'z') || (b >= b'A' && b <= b'Z') || b == b'_' {
            table[i] |= IS_IDENT_START | IS_IDENT_BODY;
        }
        if b >= b'0' && b <= b'9' {
            table[i] |= IS_DIGIT | IS_IDENT_BODY;
        }
        i += 1;
    }
    table
};

pub struct Lexer<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    indent_stack: [usize; 32],
    indent_depth: usize,
    at_line_start: bool,
    base_offset: u32,
}

const FN_U16: u16 = u16::from_le_bytes(*b"fn");
const IF_U16: u16 = u16::from_le_bytes(*b"if");
const IN_U16: u16 = u16::from_le_bytes(*b"in");
const AS_U16: u16 = u16::from_le_bytes(*b"as");

const USE_U32: u32 = (b'u' as u32) | ((b's' as u32) << 8) | ((b'e' as u32) << 16);
const MUT_U32: u32 = (b'm' as u32) | ((b'u' as u32) << 8) | ((b't' as u32) << 16);
const REF_U32: u32 = (b'r' as u32) | ((b'e' as u32) << 8) | ((b'f' as u32) << 16);
const OWN_U32: u32 = (b'o' as u32) | ((b'w' as u32) << 8) | ((b'n' as u32) << 16);
const SYS_U32: u32 = (b's' as u32) | ((b'y' as u32) << 8) | ((b's' as u32) << 16);
const GPU_U32: u32 = (b'g' as u32) | ((b'p' as u32) << 8) | ((b'u' as u32) << 16);
const SET_U32: u32 = (b's' as u32) | ((b'e' as u32) << 8) | ((b't' as u32) << 16);

const ELSE_U32: u32 = u32::from_le_bytes(*b"else");
const LOOP_U32: u32 = u32::from_le_bytes(*b"loop");
const TRUE_U32: u32 = u32::from_le_bytes(*b"true");
const ENUM_U32: u32 = u32::from_le_bytes(*b"enum");
const VIEW_U32: u32 = u32::from_le_bytes(*b"view");
const BIND_U32: u32 = u32::from_le_bytes(*b"bind");
const WITH_U32: u32 = u32::from_le_bytes(*b"with");
const FROM_U32: u32 = u32::from_le_bytes(*b"from");

const BREAK_PAIR: (u32, u8) = (u32::from_le_bytes(*b"brea"), b'k');
const MATCH_PAIR: (u32, u8) = (u32::from_le_bytes(*b"matc"), b'h');
const FALSE_PAIR: (u32, u8) = (u32::from_le_bytes(*b"fals"), b'e');
const TABLE_PAIR: (u32, u8) = (u32::from_le_bytes(*b"tabl"), b'e');
const PROTO_PAIR: (u32, u8) = (u32::from_le_bytes(*b"prot"), b'o');
const WHERE_PAIR: (u32, u8) = (u32::from_le_bytes(*b"wher"), b'e');
const SCOPE_PAIR: (u32, u8) = (u32::from_le_bytes(*b"scop"), b'e');
const SPAWN_PAIR: (u32, u8) = (u32::from_le_bytes(*b"spaw"), b'n');
const READS_PAIR: (u32, u8) = (u32::from_le_bytes(*b"read"), b's');

const BORROW_PAIR: (u32, u16) = (u32::from_le_bytes(*b"borr"), u16::from_le_bytes(*b"ow"));
const STRUCT_PAIR: (u32, u16) = (u32::from_le_bytes(*b"stru"), u16::from_le_bytes(*b"ct"));
const RETURN_PAIR: (u32, u16) = (u32::from_le_bytes(*b"retu"), u16::from_le_bytes(*b"rn"));
const WRITES_PAIR: (u32, u16) = (u32::from_le_bytes(*b"writ"), u16::from_le_bytes(*b"es"));

const CONTINUE_U64: u64 = u64::from_le_bytes(*b"continue");
const PARALLEL_U64: u64 = u64::from_le_bytes(*b"parallel");

impl<'a> Lexer<'a> {
    pub fn new(src: &'a str) -> Self {
        Self::new_with_offset(src, 0)
    }

    pub fn new_with_offset(src: &'a str, base_offset: u32) -> Self {
        let indent_stack = [0usize; 32];
        Self {
            bytes: src.as_bytes(),
            pos: 0,
            line: 1,
            indent_stack,
            indent_depth: 1,
            at_line_start: true,
            base_offset,
        }
    }

    #[inline(always)]
    fn push_tok(&self, tokens: &mut Tokens, kind: TokenKind, start: usize, len: usize, _line: u32) {
        tokens.push(kind, start as u32 + self.base_offset, len as u32);
    }

    pub fn lex(&mut self, tokens: &mut Tokens) {
        tokens.clear();
        self.lex_append(tokens);
    }

    pub fn lex_append(&mut self, tokens: &mut Tokens) {
        while self.pos < self.bytes.len() {
            if self.at_line_start {
                self.handle_indentation(tokens);
                if self.pos >= self.bytes.len() {
                    break;
                }
            }

            self.skip_whitespace();
            if self.pos >= self.bytes.len() {
                break;
            }

            let start = self.pos;
            let b = self.bytes[self.pos];

            match BYTE_CLASS[b as usize] {
                CLASS_IDENT => self.lex_ident_or_keyword(tokens),
                CLASS_COLON => {
                    self.push_tok(tokens, TokenKind::Colon, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_LPAREN => {
                    self.push_tok(tokens, TokenKind::LParen, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_RPAREN => {
                    self.push_tok(tokens, TokenKind::RParen, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_COMMA => {
                    self.push_tok(tokens, TokenKind::Comma, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_NEWLINE => {
                    self.pos += 1;
                    self.line += 1;
                    self.at_line_start = true;
                    tokens.record_newline(self.pos as u32 + self.base_offset);
                    self.push_tok(tokens, TokenKind::Newline, start, 1, self.line - 1);
                }
                CLASS_DIGIT => self.lex_number(tokens),
                CLASS_COMMENT => self.skip_comment(),
                CLASS_STRING => self.lex_string(tokens),
                CLASS_LBRACE => {
                    self.push_tok(tokens, TokenKind::LBrace, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_RBRACE => {
                    self.push_tok(tokens, TokenKind::RBrace, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_LBRACKET => {
                    self.push_tok(tokens, TokenKind::LBracket, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_RBRACKET => {
                    self.push_tok(tokens, TokenKind::RBracket, start, 1, self.line);
                    self.pos += 1;
                }
                _ => self.lex_operator_or_punct(tokens),
            }
        }

        while self.indent_depth > 1 {
            self.indent_depth -= 1;
            self.push_tok(tokens, TokenKind::Dedent, self.pos, 0, self.line);
        }
        self.push_tok(tokens, TokenKind::Eof, self.pos, 0, self.line);
    }

    #[inline(always)]
    fn skip_whitespace(&mut self) {
        if self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b' ' {
                self.pos += 1;
                if self.pos < self.bytes.len() && self.bytes[self.pos] != b' ' {
                    return;
                }
            } else if (CHAR_KIND[b as usize] & IS_SPACE) == 0 {
                return;
            }
        }
        while self.pos < self.bytes.len() && (CHAR_KIND[self.bytes[self.pos] as usize] & IS_SPACE) != 0 {
            self.pos += 1;
        }
    }

    #[inline(always)]
    fn skip_comment(&mut self) {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let nl = vdupq_n_u8(b'\n');
            while self.pos + 16 <= self.bytes.len() {
                let chunk = vld1q_u8(self.bytes.as_ptr().add(self.pos));
                let eq_nl = vceqq_u8(chunk, nl);
                if vmaxvq_u8(eq_nl) == 0 {
                    self.pos += 16;
                } else {
                    break;
                }
            }
        }
        while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
            self.pos += 1;
        }
    }

    fn handle_indentation(&mut self, tokens: &mut Tokens) {
        self.at_line_start = false;
        let mut indent_spaces = 0;
        let mut p = self.pos;

        while p + 4 <= self.bytes.len() {
            let chunk = unsafe { std::ptr::read_unaligned(self.bytes.as_ptr().add(p) as *const u32) };
            if chunk == 0x20202020 {
                indent_spaces += 4;
                p += 4;
            } else {
                break;
            }
        }

        while p < self.bytes.len() && self.bytes[p] == b' ' {
            indent_spaces += 1;
            p += 1;
        }

        while p < self.bytes.len() {
            let b = self.bytes[p];
            if b == b' ' {
                indent_spaces += 1;
                p += 1;
            } else if b == b'\t' {
                indent_spaces += 4;
                p += 1;
            } else {
                break;
            }
        }

        if p < self.bytes.len() {
            let b = self.bytes[p];
            if b == b'\n' || b == b'#' || b == b'\r' {
                self.pos = p;
                return;
            }
        }

        self.pos = p;
        let current_indent = self.indent_stack[self.indent_depth - 1];
        if indent_spaces > current_indent {
            if self.indent_depth < self.indent_stack.len() {
                self.indent_stack[self.indent_depth] = indent_spaces;
                self.indent_depth += 1;
            }
            self.push_tok(tokens, TokenKind::Indent, self.pos, 0, self.line);
        } else if indent_spaces < current_indent {
            while self.indent_depth > 1 && self.indent_stack[self.indent_depth - 1] > indent_spaces {
                self.indent_depth -= 1;
                self.push_tok(tokens, TokenKind::Dedent, self.pos, 0, self.line);
            }
        }
    }

    fn lex_string(&mut self, tokens: &mut Tokens) {
        let start = self.pos;
        self.pos += 1;

        #[cfg(target_arch = "aarch64")]
        unsafe {
            let quote = vdupq_n_u8(b'"');
            let backslash = vdupq_n_u8(b'\\');
            let newline = vdupq_n_u8(b'\n');
            while self.pos + 16 <= self.bytes.len() {
                let chunk = vld1q_u8(self.bytes.as_ptr().add(self.pos));
                let has_quote = vceqq_u8(chunk, quote);
                let has_slash = vceqq_u8(chunk, backslash);
                let has_nl = vceqq_u8(chunk, newline);
                let combined = vorrq_u8(vorrq_u8(has_quote, has_slash), has_nl);
                if vmaxvq_u8(combined) == 0 {
                    self.pos += 16;
                } else {
                    break;
                }
            }
        }

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if b == b'"' {
                self.pos += 1;
                break;
            }
            if b == b'\\' {
                self.pos += 2;
            } else {
                if b == b'\n' {
                    self.line += 1;
                    tokens.record_newline((self.pos + 1) as u32 + self.base_offset);
                }
                self.pos += 1;
            }
        }
        let len = self.pos - start;
        self.push_tok(tokens, TokenKind::StringLit, start, len, self.line);
    }

    fn lex_number(&mut self, tokens: &mut Tokens) {
        let start = self.pos;
        if self.bytes[self.pos] == b'0' && self.pos + 1 < self.bytes.len() && (self.bytes[self.pos + 1] == b'x' || self.bytes[self.pos + 1] == b'X') {
            self.pos += 2;
            while self.pos < self.bytes.len() {
                let b = self.bytes[self.pos];
                if b.is_ascii_hexdigit() || b == b'_' {
                    self.pos += 1;
                } else {
                    break;
                }
            }
            let len = self.pos - start;
            self.push_tok(tokens, TokenKind::IntLit, start, len, self.line);
            return;
        }

        let mut is_float = false;

        while self.pos < self.bytes.len() {
            let b = self.bytes[self.pos];
            if (CHAR_KIND[b as usize] & IS_DIGIT) != 0 || b == b'_' {
                self.pos += 1;
            } else if b == b'.' && !is_float && self.pos + 1 < self.bytes.len() && (CHAR_KIND[self.bytes[self.pos + 1] as usize] & IS_DIGIT) != 0 {
                is_float = true;
                self.pos += 1;
            } else {
                break;
            }
        }

        let len = self.pos - start;
        let kind = if is_float {
            TokenKind::FloatLit
        } else {
            TokenKind::IntLit
        };
        self.push_tok(tokens, kind, start, len, self.line);
    }

    #[inline(always)]
    fn lex_ident_or_keyword(&mut self, tokens: &mut Tokens) {
        let start = self.pos;
        let mut p = self.pos;
        while p < self.bytes.len() && (CHAR_KIND[self.bytes[p] as usize] & IS_IDENT_BODY) != 0 {
            p += 1;
        }
        self.pos = p;

        let len = self.pos - start;
        let word = &self.bytes[start..self.pos];

        let kind = match len {
            2 => {
                let w = u16::from_le_bytes([word[0], word[1]]);
                match w {
                    FN_U16 => TokenKind::Fn,
                    IF_U16 => TokenKind::If,
                    IN_U16 => TokenKind::In,
                    AS_U16 => TokenKind::As,
                    _ => TokenKind::Ident,
                }
            }
            3 => {
                let w = (word[0] as u32) | ((word[1] as u32) << 8) | ((word[2] as u32) << 16);
                match w {
                    USE_U32 => TokenKind::Use,
                    MUT_U32 => TokenKind::Mut,
                    REF_U32 => TokenKind::Ref,
                    OWN_U32 => TokenKind::Own,
                    SYS_U32 => TokenKind::Sys,
                    GPU_U32 => TokenKind::Gpu,
                    SET_U32 => TokenKind::Set,
                    _ => TokenKind::Ident,
                }
            }
            4 => {
                let w = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                match w {
                    ELSE_U32 => TokenKind::Else,
                    LOOP_U32 => TokenKind::Loop,
                    TRUE_U32 => TokenKind::True,
                    ENUM_U32 => TokenKind::Enum,
                    VIEW_U32 => TokenKind::View,
                    BIND_U32 => TokenKind::Bind,
                    WITH_U32 => TokenKind::With,
                    FROM_U32 => TokenKind::From,
                    _ => TokenKind::Ident,
                }
            }
            5 => {
                let w4 = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                let b4 = word[4];
                match (w4, b4) {
                    BREAK_PAIR => TokenKind::Break,
                    MATCH_PAIR => TokenKind::Match,
                    FALSE_PAIR => TokenKind::False,
                    TABLE_PAIR => TokenKind::Table,
                    PROTO_PAIR => TokenKind::Proto,
                    WHERE_PAIR => TokenKind::Where,
                    SCOPE_PAIR => TokenKind::Scope,
                    SPAWN_PAIR => TokenKind::Spawn,
                    READS_PAIR => TokenKind::Reads,
                    _ => TokenKind::Ident,
                }
            }
            6 => {
                let w4 = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                let w2 = u16::from_le_bytes([word[4], word[5]]);
                match (w4, w2) {
                    BORROW_PAIR => TokenKind::Borrow,
                    STRUCT_PAIR => TokenKind::Struct,
                    RETURN_PAIR => TokenKind::Return,
                    WRITES_PAIR => TokenKind::Writes,
                    _ => TokenKind::Ident,
                }
            }
            8 => {
                let w = u64::from_le_bytes([word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7]]);
                match w {
                    CONTINUE_U64 => TokenKind::Continue,
                    PARALLEL_U64 => TokenKind::Parallel,
                    _ => TokenKind::Ident,
                }
            }
            _ => TokenKind::Ident,
        };

        self.push_tok(tokens, kind, start, len, self.line);
    }

    fn lex_operator_or_punct(&mut self, tokens: &mut Tokens) {
        let start = self.pos;
        let b = self.bytes[self.pos];
        let has_next = self.pos + 1 < self.bytes.len();

        let (kind, len) = match b {
            b'(' => (TokenKind::LParen, 1),
            b')' => (TokenKind::RParen, 1),
            b'{' => (TokenKind::LBrace, 1),
            b'}' => (TokenKind::RBrace, 1),
            b'[' => (TokenKind::LBracket, 1),
            b']' => (TokenKind::RBracket, 1),
            b':' => (TokenKind::Colon, 1),
            b',' => (TokenKind::Comma, 1),
            b'?' => (TokenKind::Question, 1),
            b'%' => (TokenKind::Percent, 1),
            b'-' => {
                if has_next {
                    let next = self.bytes[self.pos + 1];
                    if next == b'>' {
                        (TokenKind::Arrow, 2)
                    } else if next == b'=' {
                        (TokenKind::MinusEq, 2)
                    } else {
                        (TokenKind::Minus, 1)
                    }
                } else {
                    (TokenKind::Minus, 1)
                }
            }
            b'=' => {
                if has_next && self.bytes[self.pos + 1] == b'=' {
                    (TokenKind::EqEq, 2)
                } else {
                    (TokenKind::Eq, 1)
                }
            }
            b'!' => {
                if has_next && self.bytes[self.pos + 1] == b'=' {
                    (TokenKind::NotEq, 2)
                } else {
                    (TokenKind::Bang, 1)
                }
            }
            b'<' => {
                if has_next && self.bytes[self.pos + 1] == b'=' {
                    (TokenKind::LtEq, 2)
                } else {
                    (TokenKind::Lt, 1)
                }
            }
            b'>' => {
                if has_next && self.bytes[self.pos + 1] == b'=' {
                    (TokenKind::GtEq, 2)
                } else {
                    (TokenKind::Gt, 1)
                }
            }
            b'+' => {
                if has_next && self.bytes[self.pos + 1] == b'=' {
                    (TokenKind::PlusEq, 2)
                } else {
                    (TokenKind::Plus, 1)
                }
            }
            b'*' => {
                if has_next && self.bytes[self.pos + 1] == b'=' {
                    (TokenKind::StarEq, 2)
                } else {
                    (TokenKind::Star, 1)
                }
            }
            b'/' => {
                if has_next && self.bytes[self.pos + 1] == b'=' {
                    (TokenKind::SlashEq, 2)
                } else {
                    (TokenKind::Slash, 1)
                }
            }
            b'.' => {
                if has_next && self.bytes[self.pos + 1] == b'.' {
                    (TokenKind::DotDot, 2)
                } else {
                    (TokenKind::Dot, 1)
                }
            }
            _ => (TokenKind::Error, 1),
        };

        self.pos += len;
        self.push_tok(tokens, kind, start, len, self.line);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vector_string_scanning() {
        // Strings spanning less than 16 bytes, exactly 16 bytes, and multiple 16-byte NEON chunks
        let src = r#"
            "short"
            "exact_16_bytes_"
            "longer string spanning multiple vector chunks with \n escape and \" quotes"
        "#;
        let mut tokens = Tokens::new();
        let mut lexer = Lexer::new(src);
        lexer.lex(&mut tokens);

        let string_tokens: Vec<&str> = tokens.as_slice().iter()
            .filter(|t| t.kind() == TokenKind::StringLit)
            .map(|t| t.as_str(src))
            .collect();

        assert_eq!(string_tokens.len(), 3);
        assert_eq!(string_tokens[0], "\"short\"");
        assert_eq!(string_tokens[1], "\"exact_16_bytes_\"");
        assert_eq!(string_tokens[2], "\"longer string spanning multiple vector chunks with \\n escape and \\\" quotes\"");
    }

    #[test]
    fn test_swar_indentation_levels() {
        let src = "fn main():\n    let x = 1\n        let y = 2\n    let z = 3\n";
        let mut tokens = Tokens::new();
        let mut lexer = Lexer::new(src);
        lexer.lex(&mut tokens);

        let kinds: Vec<TokenKind> = tokens.as_slice().iter().map(|t| t.kind()).collect();
        assert!(kinds.contains(&TokenKind::Indent));
        assert!(kinds.contains(&TokenKind::Dedent));
    }

    #[test]
    fn test_jump_table_delimiters() {
        let src = ": ( ) [ ] { } ,";
        let mut tokens = Tokens::new();
        let mut lexer = Lexer::new(src);
        lexer.lex(&mut tokens);

        let kinds: Vec<TokenKind> = tokens.as_slice().iter().map(|t| t.kind()).collect();
        assert_eq!(kinds, vec![
            TokenKind::Colon,
            TokenKind::LParen,
            TokenKind::RParen,
            TokenKind::LBracket,
            TokenKind::RBracket,
            TokenKind::LBrace,
            TokenKind::RBrace,
            TokenKind::Comma,
            TokenKind::Eof,
        ]);
    }

    #[test]
    fn test_keyword_swar_recognition() {
        let src = "fn if in as use mut ref own sys gpu set else loop true enum view bind with from break match false table proto where scope spawn reads borrow struct return writes continue parallel";
        let mut tokens = Tokens::new();
        let mut lexer = Lexer::new(src);
        lexer.lex(&mut tokens);

        for tok in tokens.as_slice() {
            if tok.kind() != TokenKind::Eof {
                assert_ne!(tok.kind(), TokenKind::Ident, "Keyword '{}' was misclassified as an Ident", tok.as_str(src));
            }
        }
    }
}
