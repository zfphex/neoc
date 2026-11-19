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

#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn scan_ident_neon(bytes: *const u8, mut offset: usize, len: usize) -> usize {
    unsafe {
        let lower_min = vdup_n_u8(b'a');
        let lower_max = vdup_n_u8(b'z');
        let upper_min = vdup_n_u8(b'A');
        let upper_max = vdup_n_u8(b'Z');
        let digit_min = vdup_n_u8(b'0');
        let digit_max = vdup_n_u8(b'9');
        let underscore = vdup_n_u8(b'_');

        while offset + 8 <= len {
            let v = vld1_u8(bytes.add(offset));
            let is_lower = vand_u8(vcge_u8(v, lower_min), vcle_u8(v, lower_max));
            let is_upper = vand_u8(vcge_u8(v, upper_min), vcle_u8(v, upper_max));
            let is_digit = vand_u8(vcge_u8(v, digit_min), vcle_u8(v, digit_max));
            let is_under = vceq_u8(v, underscore);
            let is_ident = vorr_u8(vorr_u8(is_lower, is_upper), vorr_u8(is_digit, is_under));
            let not_ident = vmvn_u8(is_ident);
            let mask = vget_lane_u64(vreinterpret_u64_u8(not_ident), 0);
            if mask == 0 {
                offset += 8;
            } else {
                let non_ident_idx = (mask.trailing_zeros() / 8) as usize;
                return offset + non_ident_idx;
            }
        }
        offset
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[inline(always)]
fn scan_ident_swar(bytes: &[u8], mut offset: usize) -> usize {
    while offset + 8 <= bytes.len() {
        let b = &bytes[offset..offset + 8];
        if (CHAR_KIND[b[0] as usize] & CHAR_KIND[b[1] as usize] & CHAR_KIND[b[2] as usize] & CHAR_KIND[b[3] as usize]
            & CHAR_KIND[b[4] as usize] & CHAR_KIND[b[5] as usize] & CHAR_KIND[b[6] as usize] & CHAR_KIND[b[7] as usize]
            & IS_IDENT_BODY) != 0 {
            offset += 8;
        } else {
            break;
        }
    }
    offset
}

pub struct Lexer<'a> {
    bytes: &'a [u8],
    pos: usize,
    line: u32,
    indent_stack: [usize; 32],
    indent_depth: usize,
    at_line_start: bool,
    base_offset: u32,
    paren_depth: usize,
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
const PAR_U32: u32 = (b'p' as u32) | ((b'a' as u32) << 8) | ((b'r' as u32) << 16);

const ELSE_U32: u32 = u32::from_le_bytes(*b"else");
const LOOP_U32: u32 = u32::from_le_bytes(*b"loop");
const TRUE_U32: u32 = u32::from_le_bytes(*b"true");
const ENUM_U32: u32 = u32::from_le_bytes(*b"enum");
const VIEW_U32: u32 = u32::from_le_bytes(*b"view");
const BIND_U32: u32 = u32::from_le_bytes(*b"bind");
const WITH_U32: u32 = u32::from_le_bytes(*b"with");
const FROM_U32: u32 = u32::from_le_bytes(*b"from");

const BREAK_U64: u64 = (u32::from_le_bytes(*b"brea") as u64) | ((b'k' as u64) << 32);
const CONST_U64: u64 = (u32::from_le_bytes(*b"cons") as u64) | ((b't' as u64) << 32);
const MATCH_U64: u64 = (u32::from_le_bytes(*b"matc") as u64) | ((b'h' as u64) << 32);
const FALSE_U64: u64 = (u32::from_le_bytes(*b"fals") as u64) | ((b'e' as u64) << 32);
const TABLE_U64: u64 = (u32::from_le_bytes(*b"tabl") as u64) | ((b'e' as u64) << 32);
const PROTO_U64: u64 = (u32::from_le_bytes(*b"prot") as u64) | ((b'o' as u64) << 32);
const WHERE_U64: u64 = (u32::from_le_bytes(*b"wher") as u64) | ((b'e' as u64) << 32);
const SCOPE_U64: u64 = (u32::from_le_bytes(*b"scop") as u64) | ((b'e' as u64) << 32);
const SPAWN_U64: u64 = (u32::from_le_bytes(*b"spaw") as u64) | ((b'n' as u64) << 32);
const READS_U64: u64 = (u32::from_le_bytes(*b"read") as u64) | ((b's' as u64) << 32);
const FLAGS_U64: u64 = (u32::from_le_bytes(*b"flag") as u64) | ((b's' as u64) << 32);
const DEFER_U64: u64 = (u32::from_le_bytes(*b"defe") as u64) | ((b'r' as u64) << 32);

const BORROW_U64: u64 = (u32::from_le_bytes(*b"borr") as u64) | ((u16::from_le_bytes(*b"ow") as u64) << 32);
const STRUCT_U64: u64 = (u32::from_le_bytes(*b"stru") as u64) | ((u16::from_le_bytes(*b"ct") as u64) << 32);
const RETURN_U64: u64 = (u32::from_le_bytes(*b"retu") as u64) | ((u16::from_le_bytes(*b"rn") as u64) << 32);
const WRITES_U64: u64 = (u32::from_le_bytes(*b"writ") as u64) | ((u16::from_le_bytes(*b"es") as u64) << 32);
const PROFILE_U64: u64 = (u32::from_le_bytes(*b"prof") as u64) | ((u16::from_le_bytes(*b"il") as u64) << 32) | ((b'e' as u64) << 48);
const OR_ELSE_U64: u64 = (u32::from_le_bytes(*b"or_e") as u64) | ((u16::from_le_bytes(*b"ls") as u64) << 32) | ((b'e' as u64) << 48);

const CONTINUE_U64: u64 = u64::from_le_bytes(*b"continue");
const PARALLEL_U64: u64 = u64::from_le_bytes(*b"parallel");
const PIPELINE_U64: u64 = u64::from_le_bytes(*b"pipeline");
const OR_RETURN_PREFIX_U64: u64 = u64::from_le_bytes(*b"or_retur");

const TOP_LEVEL_KEYWORDS: [&[u8]; 11] = [
    b"fn",
    b"struct",
    b"enum",
    b"flags",
    b"table",
    b"sys",
    b"view",
    b"proto",
    b"bind",
    b"use",
    b"pipeline",
];

#[inline(always)]
fn is_top_level_declaration_start(bytes: &[u8]) -> bool {
    for kw in TOP_LEVEL_KEYWORDS.iter() {
        if bytes.starts_with(kw) {
            let next_byte = bytes.get(kw.len()).copied();
            if next_byte == Some(b' ') || next_byte == Some(b'\t') {
                return true;
            }
        }
    }
    false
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
            paren_depth: 0,
        }
    }

    pub fn find_chunk_boundaries(bytes: &[u8], num_chunks: usize) -> Vec<(usize, usize)> {
        if bytes.len() < 64 * 1024 || num_chunks <= 1 {
            return vec![(0, bytes.len())];
        }

        let target_chunk_size = bytes.len() / num_chunks;
        let mut boundaries = Vec::with_capacity(num_chunks + 1);
        boundaries.push(0);

        for i in 1..num_chunks {
            let target = i * target_chunk_size;
            let prev = *boundaries.last().unwrap();
            if target <= prev {
                continue;
            }

            let mut pos = target;
            let mut found = None;

            while pos < bytes.len() {
                if pos > 0 && bytes[pos - 1] == b'\n' {
                    if is_top_level_declaration_start(&bytes[pos..]) {
                        found = Some(pos);
                        break;
                    }
                }
                pos += 1;
            }

            if let Some(boundary) = found {
                if boundary > prev && boundary < bytes.len() {
                    boundaries.push(boundary);
                }
            }
        }

        boundaries.push(bytes.len());
        boundaries.dedup();

        let mut ranges = Vec::with_capacity(boundaries.len() - 1);
        for i in 0..boundaries.len() - 1 {
            ranges.push((boundaries[i], boundaries[i + 1]));
        }
        ranges
    }

    pub fn lex_parallel(src: &str, mut num_threads: usize) -> Tokens {
        if num_threads == 0 {
            num_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8);
        }

        let bytes = src.as_bytes();
        let ranges = Self::find_chunk_boundaries(bytes, num_threads);

        if ranges.len() <= 1 {
            let mut tokens = Tokens::with_capacity(src.len() / 4);
            let mut lexer = Lexer::new(src);
            lexer.lex(&mut tokens);
            return tokens;
        }

        let num_ranges = ranges.len();
        let mut chunk_tokens: Vec<Option<Tokens>> = (0..num_ranges).map(|_| None).collect();

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_ranges);

            for (i, &(start, end)) in ranges.iter().enumerate() {
                let is_last = i == num_ranges - 1;
                let chunk_src = &src[start..end];
                let base_offset = start as u32;

                handles.push(s.spawn(move || {
                    #[cfg(unix)]
                    unsafe {
                        unsafe extern "C" {
                            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
                        }
                        const MADV_WILLNEED: i32 = 3;
                        madvise(chunk_src.as_ptr() as *mut std::ffi::c_void, chunk_src.len(), MADV_WILLNEED);
                    }

                    let mut tokens = Tokens::with_capacity(chunk_src.len() * 3 / 8 + 64);
                    let mut lexer = Lexer::new_with_offset(chunk_src, base_offset);
                    lexer.lex_chunk(&mut tokens, is_last);
                    tokens
                }));
            }

            for (i, handle) in handles.into_iter().enumerate() {
                chunk_tokens[i] = Some(handle.join().expect("Worker thread panicked in lex_parallel"));
            }
        });

        let chunks: Vec<Tokens> = chunk_tokens.into_iter().map(|c| c.unwrap()).collect();
        Tokens::merge(chunks)
    }

    pub fn lex_and_parse_parallel(
        src: &str,
        master_arena: &mut crate::ast::AstArena,
        mut num_threads: usize,
    ) -> (Tokens, crate::ast::List<crate::ast::DeclId>, Vec<crate::diagnostic::Diagnostic>) {
        if num_threads == 0 {
            num_threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(8);
        }

        let bytes = src.as_bytes();
        let ranges = Self::find_chunk_boundaries(bytes, num_threads);

        if ranges.len() <= 1 {
            let mut tokens = Tokens::with_capacity(src.len() / 4);
            let mut lexer = Lexer::new(src);
            lexer.lex(&mut tokens);
            let (decls, diags) = {
                let slice = unsafe { std::slice::from_raw_parts(tokens.as_slice().as_ptr(), tokens.len()) };
                let mut parser = crate::parser::Parser::new(slice, src).with_lazy_bodies(true);
                let decls = parser.parse_program(master_arena);
                (decls, parser.diagnostics)
            };
            return (tokens, decls, diags);
        }

        let num_ranges = ranges.len();
        struct WorkerResult {
            tokens: Tokens,
            arena: crate::ast::AstArena,
            diagnostics: Vec<crate::diagnostic::Diagnostic>,
        }
        let mut worker_results: Vec<Option<WorkerResult>> = (0..num_ranges).map(|_| None).collect();

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_ranges);

            for (i, &(start, end)) in ranges.iter().enumerate() {
                let is_last = i == num_ranges - 1;
                let chunk_src = &src[start..end];
                let base_offset = start as u32;

                handles.push(s.spawn(move || {
                    #[cfg(unix)]
                    unsafe {
                        unsafe extern "C" {
                            fn madvise(addr: *mut std::ffi::c_void, len: usize, advice: i32) -> i32;
                        }
                        const MADV_WILLNEED: i32 = 3;
                        madvise(chunk_src.as_ptr() as *mut std::ffi::c_void, chunk_src.len(), MADV_WILLNEED);
                    }

                    let mut tokens = Tokens::with_capacity(chunk_src.len() * 3 / 8 + 64);
                    let mut lexer = Lexer::new_with_offset(chunk_src, base_offset);
                    lexer.lex_chunk(&mut tokens, is_last);

                    let mut local_arena = crate::ast::AstArena::new();
                    let diags = {
                        let slice = unsafe { std::slice::from_raw_parts(tokens.as_slice().as_ptr(), tokens.len()) };
                        let mut parser = crate::parser::Parser::new(slice, src).with_lazy_bodies(true);
                        parser.parse_program(&mut local_arena);
                        parser.diagnostics
                    };

                    WorkerResult {
                        tokens,
                        arena: local_arena,
                        diagnostics: diags,
                    }
                }));
            }

            for (i, handle) in handles.into_iter().enumerate() {
                worker_results[i] = Some(handle.join().expect("Worker thread panicked in lex_and_parse_parallel"));
            }
        });

        let mut chunks = Vec::with_capacity(num_ranges);
        let mut local_arenas = Vec::with_capacity(num_ranges);
        let mut all_diagnostics = Vec::new();

        for res in worker_results.into_iter().map(|r| r.unwrap()) {
            chunks.push(res.tokens);
            local_arenas.push(res.arena);
            all_diagnostics.extend(res.diagnostics);
        }

        let (merged_tokens, token_offsets) = Tokens::merge_with_offsets(chunks);

        let initial_len = master_arena.decl_list.len() as u32;
        for (i, local_arena) in local_arenas.into_iter().enumerate() {
            let base_tok = token_offsets[i] as u32;
            master_arena.merge_with_token_offset(local_arena, base_tok);
        }
        let final_len = master_arena.decl_list.len() as u32;
        let decls = crate::ast::List::new(initial_len, final_len - initial_len);

        (merged_tokens, decls, all_diagnostics)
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
        self.lex_chunk(tokens, true);
    }

    pub fn lex_chunk(&mut self, tokens: &mut Tokens, is_last_chunk: bool) {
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
                    self.paren_depth += 1;
                    self.push_tok(tokens, TokenKind::LParen, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_RPAREN => {
                    if self.paren_depth > 0 {
                        self.paren_depth -= 1;
                    }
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
                    tokens.record_newline(self.pos as u32 + self.base_offset);
                    if self.paren_depth == 0 {
                        self.at_line_start = true;
                        self.push_tok(tokens, TokenKind::Newline, start, 1, self.line - 1);
                    }
                }
                CLASS_DIGIT => self.lex_number(tokens),
                CLASS_COMMENT => self.skip_comment(),
                CLASS_STRING => self.lex_string(tokens),
                CLASS_LBRACE => {
                    self.paren_depth += 1;
                    self.push_tok(tokens, TokenKind::LBrace, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_RBRACE => {
                    if self.paren_depth > 0 {
                        self.paren_depth -= 1;
                    }
                    self.push_tok(tokens, TokenKind::RBrace, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_LBRACKET => {
                    self.paren_depth += 1;
                    self.push_tok(tokens, TokenKind::LBracket, start, 1, self.line);
                    self.pos += 1;
                }
                CLASS_RBRACKET => {
                    if self.paren_depth > 0 {
                        self.paren_depth -= 1;
                    }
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
        if is_last_chunk {
            self.push_tok(tokens, TokenKind::Eof, self.pos, 0, self.line);
        }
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

        #[cfg(target_arch = "aarch64")]
        unsafe {
            if p + 8 <= self.bytes.len() {
                p = scan_ident_neon(self.bytes.as_ptr(), p, self.bytes.len());
            }
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            p = scan_ident_swar(self.bytes, p);
        }

        while p < self.bytes.len() && (CHAR_KIND[self.bytes[p] as usize] & IS_IDENT_BODY) != 0 {
            p += 1;
        }
        self.pos = p;

        let len = self.pos - start;
        let word = &self.bytes[start..self.pos];

        let kind = match len {
            1 => {
                if word[0] == b'_' {
                    TokenKind::Underscore
                } else {
                    TokenKind::Ident
                }
            }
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
                    PAR_U32 => TokenKind::Par,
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
                let w = (w4 as u64) | ((word[4] as u64) << 32);
                match w {
                    BREAK_U64 => TokenKind::Break,
                    CONST_U64 => TokenKind::Const,
                    MATCH_U64 => TokenKind::Match,
                    FALSE_U64 => TokenKind::False,
                    TABLE_U64 => TokenKind::Table,
                    PROTO_U64 => TokenKind::Proto,
                    WHERE_U64 => TokenKind::Where,
                    SCOPE_U64 => TokenKind::Scope,
                    SPAWN_U64 => TokenKind::Spawn,
                    READS_U64 => TokenKind::Reads,
                    FLAGS_U64 => TokenKind::Flags,
                    DEFER_U64 => TokenKind::Defer,
                    _ => TokenKind::Ident,
                }
            }
            6 => {
                let w4 = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                let w2 = u16::from_le_bytes([word[4], word[5]]);
                let w = (w4 as u64) | ((w2 as u64) << 32);
                match w {
                    BORROW_U64 => TokenKind::Borrow,
                    STRUCT_U64 => TokenKind::Struct,
                    RETURN_U64 => TokenKind::Return,
                    WRITES_U64 => TokenKind::Writes,
                    _ => TokenKind::Ident,
                }
            }
            7 => {
                let w4 = u32::from_le_bytes([word[0], word[1], word[2], word[3]]);
                let w2 = u16::from_le_bytes([word[4], word[5]]);
                let w1 = word[6] as u64;
                let w = (w4 as u64) | ((w2 as u64) << 32) | (w1 << 48);
                match w {
                    PROFILE_U64 => TokenKind::Profile,
                    OR_ELSE_U64 => TokenKind::OrElse,
                    _ => TokenKind::Ident,
                }
            }
            8 => {
                let w = u64::from_le_bytes([word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7]]);
                match w {
                    CONTINUE_U64 => TokenKind::Continue,
                    PARALLEL_U64 => TokenKind::Parallel,
                    PIPELINE_U64 => TokenKind::Pipeline,
                    _ => TokenKind::Ident,
                }
            }
            9 => {
                let w8 = u64::from_le_bytes([word[0], word[1], word[2], word[3], word[4], word[5], word[6], word[7]]);
                if w8 == OR_RETURN_PREFIX_U64 && word[8] == b'n' {
                    TokenKind::OrReturn
                } else {
                    TokenKind::Ident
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
            b'(' => {
                self.paren_depth += 1;
                (TokenKind::LParen, 1)
            }
            b')' => {
                if self.paren_depth > 0 {
                    self.paren_depth -= 1;
                }
                (TokenKind::RParen, 1)
            }
            b'{' => {
                self.paren_depth += 1;
                (TokenKind::LBrace, 1)
            }
            b'}' => {
                if self.paren_depth > 0 {
                    self.paren_depth -= 1;
                }
                (TokenKind::RBrace, 1)
            }
            b'[' => {
                self.paren_depth += 1;
                (TokenKind::LBracket, 1)
            }
            b']' => {
                if self.paren_depth > 0 {
                    self.paren_depth -= 1;
                }
                (TokenKind::RBracket, 1)
            }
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
                } else if has_next && self.bytes[self.pos + 1] == b'<' {
                    (TokenKind::LtLt, 2)
                } else {
                    (TokenKind::Lt, 1)
                }
            }
            b'>' => {
                if has_next && self.bytes[self.pos + 1] == b'=' {
                    (TokenKind::GtEq, 2)
                } else if has_next && self.bytes[self.pos + 1] == b'>' {
                    (TokenKind::GtGt, 2)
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
            b'&' => {
                if has_next && self.bytes[self.pos + 1] == b'&' {
                    (TokenKind::AmpAmp, 2)
                } else {
                    (TokenKind::Amp, 1)
                }
            }
            b'|' => {
                if has_next && self.bytes[self.pos + 1] == b'|' {
                    (TokenKind::PipePipe, 2)
                } else {
                    (TokenKind::Pipe, 1)
                }
            }
            b'^' => (TokenKind::Caret, 1),
            b'~' => (TokenKind::Tilde, 1),
            b'@' => (TokenKind::At, 1),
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
        let src = "fn const if in as use mut ref own sys gpu set else loop true enum flags view bind with from break match false table proto where scope spawn reads borrow struct return writes continue parallel pipeline par or_else or_return";
        let mut tokens = Tokens::new();
        let mut lexer = Lexer::new(src);
        lexer.lex(&mut tokens);

        for tok in tokens.as_slice() {
            if tok.kind() != TokenKind::Eof {
                assert_ne!(tok.kind(), TokenKind::Ident, "Keyword '{}' was misclassified as an Ident", tok.as_str(src));
            }
        }

        // 'for' keyword was removed from the language; it must now be classified as an Ident
        let mut for_tokens = Tokens::new();
        let mut for_lexer = Lexer::new("for");
        for_lexer.lex(&mut for_tokens);
        assert_eq!(for_tokens[0].kind(), TokenKind::Ident, "'for' should be recognized as an Ident");
    }

    #[test]
    fn test_logical_and_pattern_operators() {
        let src = "&& || | & ^ ~ << >> _";
        let mut tokens = Tokens::new();
        let mut lexer = Lexer::new(src);
        lexer.lex(&mut tokens);

        let kinds: Vec<TokenKind> = tokens.as_slice().iter().map(|t| t.kind()).collect();
        assert_eq!(kinds, vec![
            TokenKind::AmpAmp,
            TokenKind::PipePipe,
            TokenKind::Pipe,
            TokenKind::Amp,
            TokenKind::Caret,
            TokenKind::Tilde,
            TokenKind::LtLt,
            TokenKind::GtGt,
            TokenKind::Underscore,
            TokenKind::Eof,
        ]);
    }

    #[test]
    fn test_parallel_chunked_lexer_equivalence() {
        // Generate a synthetic program with 2000 functions (> 100 KB) to trigger chunking
        let mut src = String::new();
        for i in 0..2000 {
            src.push_str(&format!(
                "fn func_{}(a: i32, b: i32) -> i32:\n    let x = a + {}\n    let y = b * {}\n    return x + y\n\n",
                i, i, i
            ));
        }

        let mut single_tokens = Tokens::new();
        let mut lexer = Lexer::new(&src);
        lexer.lex(&mut single_tokens);

        let parallel_tokens = Lexer::lex_parallel(&src, 4);

        assert_eq!(single_tokens.len(), parallel_tokens.len(), "Token count must match exactly");
        for i in 0..single_tokens.len() {
            let t1 = single_tokens[i];
            let t2 = parallel_tokens[i];
            assert_eq!(t1.kind(), t2.kind(), "Token {} kind mismatch", i);
            assert_eq!(t1.start(), t2.start(), "Token {} start offset mismatch", i);
            assert_eq!(t1.len(), t2.len(), "Token {} length mismatch", i);
        }

        assert_eq!(
            single_tokens.source_map.line_starts,
            parallel_tokens.source_map.line_starts,
            "SourceMap line_starts must match exactly"
        );
    }

    #[test]
    fn test_implicit_line_continuation_in_delimiters() {
        let src = "call(\n    a,\n    b,\n)\nnext_stmt = 1\n";
        let mut tokens = Tokens::new();
        let mut lexer = Lexer::new(src);
        lexer.lex(&mut tokens);

        let kinds: Vec<TokenKind> = tokens.as_slice().iter().map(|t| t.kind()).collect();
        // Inside parens, newlines and indents are ignored (implicit line continuation).
        assert_eq!(kinds, vec![
            TokenKind::Ident,
            TokenKind::LParen,
            TokenKind::Ident,
            TokenKind::Comma,
            TokenKind::Ident,
            TokenKind::Comma,
            TokenKind::RParen,
            TokenKind::Newline,
            TokenKind::Ident,
            TokenKind::Eq,
            TokenKind::IntLit,
            TokenKind::Newline,
            TokenKind::Eof,
        ]);
    }

    #[test]
    fn test_at_simd_token() {
        let src = "@simd\nstruct Vec2:\n    x: f32\n    y: f32\n";
        let mut tokens = Tokens::new();
        let mut lexer = Lexer::new(src);
        lexer.lex(&mut tokens);
        assert_eq!(tokens[0].kind(), TokenKind::At);
        assert_eq!(tokens[1].kind(), TokenKind::Ident);
        assert_eq!(tokens[1].as_str(src), "simd");
    }
}
