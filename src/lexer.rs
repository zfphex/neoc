use crate::token::{TokenKind, Tokens};

const IS_SPACE: u8 = 1;
const IS_IDENT_START: u8 = 2;
const IS_IDENT_BODY: u8 = 4;
const IS_DIGIT: u8 = 8;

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
            let flags = CHAR_KIND[b as usize];

            if b == b'#' {
                self.skip_comment();
                continue;
            }

            if b == b'\n' {
                self.pos += 1;
                self.line += 1;
                self.at_line_start = true;
                tokens.record_newline(self.pos as u32 + self.base_offset);
                self.push_tok(tokens, TokenKind::Newline, start, 1, self.line - 1);
                continue;
            }

            if b == b'"' {
                self.lex_string(tokens);
                continue;
            }

            if flags & IS_IDENT_START != 0 {
                self.lex_ident_or_keyword(tokens);
                continue;
            }

            if flags & IS_DIGIT != 0 {
                self.lex_number(tokens);
                continue;
            }

            self.lex_operator_or_punct(tokens);
        }

        while self.indent_depth > 1 {
            self.indent_depth -= 1;
            self.push_tok(tokens, TokenKind::Dedent, self.pos, 0, self.line);
        }
        self.push_tok(tokens, TokenKind::Eof, self.pos, 0, self.line);
    }

    #[inline(always)]
    fn skip_whitespace(&mut self) {
        while self.pos < self.bytes.len() && (CHAR_KIND[self.bytes[self.pos] as usize] & IS_SPACE) != 0 {
            self.pos += 1;
        }
    }

    #[inline(always)]
    fn skip_comment(&mut self) {
        while self.pos < self.bytes.len() && self.bytes[self.pos] != b'\n' {
            self.pos += 1;
        }
    }

    fn handle_indentation(&mut self, tokens: &mut Tokens) {
        self.at_line_start = false;
        let mut indent_spaces = 0;
        let mut p = self.pos;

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
            2 => match word {
                b"fn" => TokenKind::Fn,
                b"if" => TokenKind::If,
                b"in" => TokenKind::In,
                b"as" => TokenKind::As,
                _ => TokenKind::Ident,
            },
            3 => match word {
                b"use" => TokenKind::Use,
                b"mut" => TokenKind::Mut,
                b"ref" => TokenKind::Ref,
                b"own" => TokenKind::Own,
                b"sys" => TokenKind::Sys,
                b"gpu" => TokenKind::Gpu,
                b"set" => TokenKind::Set,
                _ => TokenKind::Ident,
            },
            4 => match word {
                b"else" => TokenKind::Else,
                b"loop" => TokenKind::Loop,
                b"true" => TokenKind::True,
                b"enum" => TokenKind::Enum,
                b"view" => TokenKind::View,
                b"bind" => TokenKind::Bind,
                b"with" => TokenKind::With,
                b"from" => TokenKind::From,
                _ => TokenKind::Ident,
            },
            5 => match word {
                b"break" => TokenKind::Break,
                b"match" => TokenKind::Match,
                b"false" => TokenKind::False,
                b"table" => TokenKind::Table,
                b"proto" => TokenKind::Proto,
                b"where" => TokenKind::Where,
                b"scope" => TokenKind::Scope,
                b"spawn" => TokenKind::Spawn,
                b"reads" => TokenKind::Reads,
                _ => TokenKind::Ident,
            },
            6 => match word {
                b"borrow" => TokenKind::Borrow,
                b"struct" => TokenKind::Struct,
                b"return" => TokenKind::Return,
                b"writes" => TokenKind::Writes,
                _ => TokenKind::Ident,
            },
            8 => match word {
                b"continue" => TokenKind::Continue,
                b"parallel" => TokenKind::Parallel,
                _ => TokenKind::Ident,
            },
            _ => TokenKind::Ident,
        };

        self.push_tok(tokens, kind, start, len, self.line);
    }

    fn lex_operator_or_punct(&mut self, tokens: &mut Tokens) {
        let start = self.pos;
        let b = self.bytes[self.pos];
        let next = if self.pos + 1 < self.bytes.len() {
            Some(self.bytes[self.pos + 1])
        } else {
            None
        };

        let (kind, len) = match (b, next) {
            (b'-', Some(b'>')) => (TokenKind::Arrow, 2),
            (b'=', Some(b'=')) => (TokenKind::EqEq, 2),
            (b'!', Some(b'=')) => (TokenKind::NotEq, 2),
            (b'!', _) => (TokenKind::Bang, 1),
            (b'<', Some(b'=')) => (TokenKind::LtEq, 2),
            (b'>', Some(b'=')) => (TokenKind::GtEq, 2),
            (b'+', Some(b'=')) => (TokenKind::PlusEq, 2),
            (b'-', Some(b'=')) => (TokenKind::MinusEq, 2),
            (b'*', Some(b'=')) => (TokenKind::StarEq, 2),
            (b'/', Some(b'=')) => (TokenKind::SlashEq, 2),
            (b'.', Some(b'.')) => (TokenKind::DotDot, 2),
            (b'(', _) => (TokenKind::LParen, 1),
            (b')', _) => (TokenKind::RParen, 1),
            (b'{', _) => (TokenKind::LBrace, 1),
            (b'}', _) => (TokenKind::RBrace, 1),
            (b'[', _) => (TokenKind::LBracket, 1),
            (b']', _) => (TokenKind::RBracket, 1),
            (b':', _) => (TokenKind::Colon, 1),
            (b',', _) => (TokenKind::Comma, 1),
            (b'.', _) => (TokenKind::Dot, 1),
            (b'=', _) => (TokenKind::Eq, 1),
            (b'<', _) => (TokenKind::Lt, 1),
            (b'>', _) => (TokenKind::Gt, 1),
            (b'?', _) => (TokenKind::Question, 1),
            (b'+', _) => (TokenKind::Plus, 1),
            (b'-', _) => (TokenKind::Minus, 1),
            (b'*', _) => (TokenKind::Star, 1),
            (b'/', _) => (TokenKind::Slash, 1),
            (b'%', _) => (TokenKind::Percent, 1),
            _ => (TokenKind::Error, 1),
        };

        self.pos += len;
        self.push_tok(tokens, kind, start, len, self.line);
    }
}
