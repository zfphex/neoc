//! 1.5-pass Parser adhering strictly to `spec/` Core v1:
//! - Pass 1 (`scan_top_level`): scans column-0 declarations and captures raw byte
//!   ranges for `fn` bodies without tokenizing body lines.
//! - Pass 1.5 (`parse_body`): parses a single function body inside `WorkerScratch`
//!   using a clean Pratt expression parser matching `spec/05` 13-level precedence.

use crate::ast::*;
use crate::lexer::{
    StringEscape, TokKind, Tokens, find_newline, has_raw_string, lex_slice, parse_float_literal,
    parse_int_literal, parse_string_escape, skip_indented_body_fast, split_lit_suffix,
    unescape_string_literal,
};
use crate::span::{DiagBag, Diagnostic, FileId, Interner, Span, SymId, SymInterner};

fn describe_found(kind: TokKind, text: &str) -> String {
    match kind {
        TokKind::Ident
        | TokKind::IntLit
        | TokKind::FloatLit
        | TokKind::StrLit
        | TokKind::CharLit
        | TokKind::ByteLit
            if !text.is_empty() && text.len() <= 24 =>
        {
            format!("{} `{text}`", kind.describe())
        }
        _ => kind.describe().to_string(),
    }
}

fn emit_expected_tok(
    diags: &mut DiagBag,
    sp: Span,
    rule: &'static str,
    expected: TokKind,
    found_kind: TokKind,
    found_text: &str,
) {
    let found = describe_found(found_kind, found_text);
    let mut diag = Diagnostic::error(sp, format!("expected {}, found {found}", expected.describe()))
        .with_rule(rule)
        .with_primary_label(format!("expected {} here", expected.describe()));
    if expected == TokKind::Colon
        && matches!(found_kind, TokKind::Newline | TokKind::Indent | TokKind::LBrace)
    {
        diag = diag.with_help("blocks in Neolang start with `:`");
    }
    diags.emit(diag);
}

fn emit_expected_desc(
    diags: &mut DiagBag,
    sp: Span,
    rule: &'static str,
    expected_desc: &'static str,
    found_kind: TokKind,
    found_text: &str,
) {
    let found = describe_found(found_kind, found_text);
    diags.emit(
        Diagnostic::error(sp, format!("expected {expected_desc}, found {found}"))
            .with_rule(rule)
            .with_primary_label(format!("expected {expected_desc} here")),
    );
}

// ---------------------------------------------------------------------------
// Pass 1: Byte-Range Top-Level Scanner (Skips Indented Bodies)
// ---------------------------------------------------------------------------

/// Scans all top-level items in `full_src[byte_start..byte_end]`.
///
/// Function bodies are NOT lexed or parsed here—only their raw
/// byte ranges are recorded for Pass 1.5 parallel compilation.
pub fn scan_top_level(
    full_src: &str,
    byte_start: usize,
    byte_end: usize,
    file: FileId,
    interner: &mut Interner,
    diags: &mut DiagBag,
) -> Vec<TopItem> {
    scan_top_level_detect_raw(full_src, byte_start, byte_end, file, false, interner, diags).0
}

pub fn scan_top_level_detect_raw(
    full_src: &str,
    byte_start: usize,
    byte_end: usize,
    file: FileId,
    chunk_has_raw: bool,
    interner: &mut Interner,
    diags: &mut DiagBag,
) -> (Vec<TopItem>, bool) {
    let bytes = full_src.as_bytes();
    let end = byte_end.min(bytes.len());
    let mut pos = byte_start;
    let mut items = Vec::new();
    let mut hdr_toks = Tokens::with_capacity(64);
    let mut pending_attrs: Vec<Attr> = Vec::new();
    let mut saw_raw = chunk_has_raw;

    while pos < end {
        let b = bytes[pos];
        if b == b'\n' || b == b'\r' {
            pos += 1;
            continue;
        }
        if b == b' ' || b == b'\t' || b == b'#' {
            let nl = find_newline(bytes, pos);
            pos = if nl < end { nl + 1 } else { end };
            continue;
        }

        // Attribute line at column 0 (`@name(...)` or file attribute `@!name(...)`)
        if b == b'@' {
            let is_file_attr = pos + 1 < end && bytes[pos + 1] == b'!';
            let nl = find_newline(bytes, pos);
            let line_end = nl.min(end);
            if !saw_raw && has_raw_string(&bytes[pos..line_end]) {
                saw_raw = true;
            }
            if is_file_attr && !pending_attrs.is_empty() {
                for a in pending_attrs.drain(..) {
                    diags.error(
                        a.span,
                        "items.attr",
                        "dangling attribute before file attribute `@!...`",
                    );
                }
            }
            lex_slice(
                full_src,
                pos as u32,
                line_end as u32,
                file,
                0,
                &mut hdr_toks,
                diags,
            );
            let mut p = TokCursor::new(&hdr_toks, full_src, file, interner, diags);
            if is_file_attr {
                p.parse_attr_line(&mut pending_attrs, true);
                for a in pending_attrs.drain(..) {
                    items.push(TopItem::FileAttr(a));
                }
            } else {
                p.parse_attr_line(&mut pending_attrs, false);
            }
            pos = if nl < end { nl + 1 } else { end };
            continue;
        }

        let item_start = pos;
        let kw_end = scan_ident_end(bytes, pos, end);
        let kw = &bytes[pos..kw_end];
        let attrs = std::mem::take(&mut pending_attrs);

        match kw {
            b"fn" | b"kernel" | b"asm" => {
                // Header may span multiple lines inside `(...)` before `:`.
                let hdr_end = find_header_colon_eol(bytes, pos, end, &mut saw_raw);
                let body_start = hdr_end;
                lex_slice(
                    full_src,
                    item_start as u32,
                    hdr_end as u32,
                    file,
                    0,
                    &mut hdr_toks,
                    diags,
                );
                let mut p = TokCursor::new(&hdr_toks, full_src, file, interner, diags);
                let hdr_opt = p.parse_callable_header(attrs);
                let leading_set = if hdr_opt.is_some() {
                    peek_leading_set_hint(full_src, body_start, end, file, interner)
                } else {
                    crate::ast::LeadingSetHint::None
                };
                let body_end =
                    skip_indented_body_fast(&bytes[..end], body_start, chunk_has_raw, &mut saw_raw);
                if let Some(mut hdr) = hdr_opt {
                    hdr.body_span = Span::new(file, body_start as u32, body_end as u32);
                    hdr.leading_set = leading_set;
                    items.push(TopItem::Callable(hdr));
                }
                pos = body_end;
            }
            b"struct" | b"enum" | b"flags" | b"view" | b"vtable" | b"objc" | b"extern" => {
                let hdr_end = find_header_colon_eol(bytes, pos, end, &mut saw_raw);
                let block_end =
                    skip_indented_body_fast(&bytes[..end], hdr_end, chunk_has_raw, &mut saw_raw);
                lex_slice(
                    full_src,
                    item_start as u32,
                    block_end as u32,
                    file,
                    0,
                    &mut hdr_toks,
                    diags,
                );
                let mut p = TokCursor::new(&hdr_toks, full_src, file, interner, diags);
                match kw {
                    b"struct" => {
                        if let Some(s) = p.parse_struct_decl(attrs) {
                            items.push(TopItem::Struct(s));
                        }
                    }
                    b"enum" => {
                        if let Some(e) = p.parse_enum_decl(attrs) {
                            items.push(TopItem::Enum(e));
                        }
                    }
                    b"flags" => {
                        if let Some(f) = p.parse_flags_decl(attrs) {
                            items.push(TopItem::Flags(f));
                        }
                    }
                    b"view" => {
                        if let Some(v) = p.parse_view_decl(attrs) {
                            items.push(TopItem::View(v));
                        }
                    }
                    b"vtable" => {
                        if let Some(vt) = p.parse_vtable_decl(attrs) {
                            items.push(TopItem::Vtable(vt));
                        }
                    }
                    b"objc" => {
                        if let Some(ob) = p.parse_objc_decl(attrs) {
                            items.push(TopItem::Objc(ob));
                        }
                    }
                    b"extern" => {
                        if let Some(eb) = p.parse_extern_decl(attrs) {
                            items.push(TopItem::ExternBlock(eb));
                        }
                    }
                    _ => unreachable!(),
                }
                pos = block_end;
            }
            b"const" => {
                let line_end = find_header_colon_eol(bytes, pos, end, &mut saw_raw);
                lex_slice(
                    full_src,
                    item_start as u32,
                    line_end as u32,
                    file,
                    0,
                    &mut hdr_toks,
                    diags,
                );
                let mut p = TokCursor::new(&hdr_toks, full_src, file, interner, diags);
                if let Some(c) = p.parse_const_decl(attrs) {
                    items.push(TopItem::Const(c));
                }
                pos = line_end;
            }
            b"type" => {
                let line_end = find_header_colon_eol(bytes, pos, end, &mut saw_raw);
                lex_slice(
                    full_src,
                    item_start as u32,
                    line_end as u32,
                    file,
                    0,
                    &mut hdr_toks,
                    diags,
                );
                let mut p = TokCursor::new(&hdr_toks, full_src, file, interner, diags);
                if let Some(dt) = p.parse_distinct_type_decl(attrs) {
                    items.push(TopItem::DistinctType(dt));
                }
                pos = line_end;
            }
            b"use" => {
                for a in &attrs {
                    diags.error(a.span, "items.attr", "attributes are not supported on `use` declarations");
                }
                let nl = find_newline(bytes, pos);
                let line_end = nl.min(end);
                lex_slice(
                    full_src,
                    item_start as u32,
                    line_end as u32,
                    file,
                    0,
                    &mut hdr_toks,
                    diags,
                );
                let mut p = TokCursor::new(&hdr_toks, full_src, file, interner, diags);
                if let Some(u) = p.parse_use_decl() {
                    items.push(TopItem::Use(u));
                }
                pos = if nl < end { nl + 1 } else { end };
            }
            b"static_assert" => {
                for a in &attrs {
                    diags.error(a.span, "items.attr", "attributes are not supported on `static_assert` declarations");
                }
                // Support single-line or multi-line `static_assert(...)` at top level.
                let mut scan = kw_end;
                let mut depth = 0i32;
                let mut in_str = false;
                while scan < end {
                    let c = bytes[scan];
                    if in_str {
                        if c == b'\\' && scan + 1 < end {
                            scan += 2;
                            continue;
                        }
                        if c == b'"' {
                            in_str = false;
                        }
                    } else {
                        match c {
                            b'"' => in_str = true,
                            b'(' => depth += 1,
                            b')' => {
                                depth -= 1;
                                if depth <= 0 {
                                    scan += 1;
                                    break;
                                }
                            }
                            b'\n' if depth <= 0 => break,
                            _ => {}
                        }
                    }
                    scan += 1;
                }
                let sp = Span::new(file, item_start as u32, scan as u32);
                if !saw_raw && has_raw_string(&bytes[item_start..scan.min(end)]) {
                    saw_raw = true;
                }
                items.push(TopItem::StaticAssert(crate::ast::StaticAssertHeader {
                    expr_span: sp,
                    span: sp,
                }));
                let nl = find_newline(bytes, scan);
                pos = if nl < end { nl + 1 } else { end };
            }
            _ => {
                let nl = find_newline(bytes, pos);
                let line_end = nl.min(end);
                if !saw_raw && has_raw_string(&bytes[pos..line_end]) {
                    saw_raw = true;
                }
                diags.error(
                    Span::new(file, item_start as u32, kw_end.max(item_start + 1) as u32),
                    "items.toplevel",
                    format!(
                        "unexpected top-level token `{}`",
                        &full_src[item_start..kw_end.min(end)]
                    ),
                );
                pos = if nl < end { nl + 1 } else { end };
            }
        }
    }

    if !pending_attrs.is_empty() {
        for a in &pending_attrs {
            diags.error(
                a.span,
                "items.attr",
                "dangling attribute with no following item",
            );
        }
    }

    (items, saw_raw)
}

#[inline]
fn scan_ident_end(bytes: &[u8], mut i: usize, end: usize) -> usize {
    while i < end && matches!(bytes[i], b'a'..=b'z' | b'A'..=b'Z' | b'0'..=b'9' | b'_') {
        i += 1;
    }
    i
}

/// Fast parallel Pass 1 peek for leading `set` parameters while the body's
/// first lines are still hot in L1 cache.
fn peek_leading_set_hint(
    full_src: &str,
    body_start: usize,
    body_end: usize,
    file: FileId,
    interner: &mut Interner,
) -> crate::ast::LeadingSetHint {
    use crate::ast::LeadingSetHint;
    let bytes = full_src.as_bytes();
    let end = body_end.min(bytes.len());
    let mut pos = body_start;
    while pos < end {
        let line_start = pos;
        while pos < end && (bytes[pos] == b' ' || bytes[pos] == b'\t') {
            pos += 1;
        }
        if pos >= end {
            return LeadingSetHint::None;
        }
        if bytes[pos] == b'\n' || bytes[pos] == b'\r' || bytes[pos] == b'#' {
            let nl = find_newline(bytes, pos);
            pos = if nl < end { nl + 1 } else { end };
            continue;
        }
        if pos == line_start || pos + 4 > end {
            return LeadingSetHint::None;
        }
        let prefix = &bytes[pos..pos + 4];
        if prefix == b"set:" {
            return LeadingSetHint::Complex;
        }
        if prefix != b"set " {
            return LeadingSetHint::None;
        }
        let nl = find_newline(bytes, pos);
        let line_end = nl.min(end);
        // Check if any subsequent non-blank/non-comment line starts with `set ` or `set:`.
        let mut next = if nl < end { nl + 1 } else { end };
        while next < end {
            let next_line_start = next;
            while next < end && (bytes[next] == b' ' || bytes[next] == b'\t') {
                next += 1;
            }
            if next >= end {
                break;
            }
            if bytes[next] == b'\n' || bytes[next] == b'\r' || bytes[next] == b'#' {
                let nnl = find_newline(bytes, next);
                next = if nnl < end { nnl + 1 } else { end };
                continue;
            }
            if next == next_line_start {
                break;
            }
            if next + 4 <= end
                && (&bytes[next..next + 4] == b"set " || &bytes[next..next + 4] == b"set:")
            {
                return LeadingSetHint::Complex;
            }
            break;
        }
        let rest_start = pos + 4;
        let rest = &full_src[rest_start..line_end];
        let rest_no_comment = if let Some(h) = rest.find('#') {
            if !rest[..h].contains('"') {
                &rest[..h]
            } else {
                rest
            }
        } else {
            rest
        };
        let rest_trimmed = rest_no_comment.trim();
        if rest_trimmed.starts_with("..") {
            return LeadingSetHint::Complex;
        }
        let Some(eq_idx) = rest_no_comment.find('=') else {
            return LeadingSetHint::Complex;
        };
        let lhs = &rest_no_comment[..eq_idx];
        let rhs_raw = &rest_no_comment[eq_idx + 1..];
        let Some((name_part, ty_part)) = lhs.split_once(':') else {
            return LeadingSetHint::Complex;
        };
        let fname_str = name_part.trim();
        let ty_str = ty_part.trim();
        let valid_ident = !fname_str.is_empty()
            && fname_str
                .bytes()
                .enumerate()
                .all(|(i, b)| b.is_ascii_alphabetic() || b == b'_' || (i > 0 && b.is_ascii_digit()));
        if !valid_ident || ty_str.is_empty() {
            return LeadingSetHint::Complex;
        }
        let rhs_trim = rhs_raw.trim();
        if rhs_trim.is_empty() {
            return LeadingSetHint::Complex;
        }
        let rhs_off = (rhs_trim.as_ptr() as usize) - (full_src.as_ptr() as usize);
        let name = interner.intern(fname_str);
        let ty = interner.intern(ty_str);
        return LeadingSetHint::SingleSimple {
            name,
            ty,
            rhs_span: Span::new(file, rhs_off as u32, (rhs_off + rhs_trim.len()) as u32),
        };
    }
    LeadingSetHint::None
}

/// Finds the byte position immediately after the newline terminating a top-level
/// header (respecting balanced `()`, `[]`, `{}` and raw strings across multi-line headers).
fn find_header_colon_eol(bytes: &[u8], mut i: usize, end: usize, saw_raw: &mut bool) -> usize {
    let mut depth: u32 = 0;
    let mut in_str = false;
    while i < end {
        let b = bytes[i];
        if in_str {
            if b == b'\\' {
                if i + 1 < end && bytes[i + 1] != b'\n' {
                    i += 2;
                    continue;
                }
                in_str = false;
                i += 1;
                continue;
            }
            if b == b'"' {
                in_str = false;
            } else if b == b'\n' {
                in_str = false;
                if depth == 0 {
                    return i + 1;
                }
            }
            i += 1;
            continue;
        }
        match b {
            b'"' => in_str = true,
            b'\'' => {
                i += 1;
                while i < end {
                    let c = bytes[i];
                    if c == b'\\' {
                        if i + 1 < end && bytes[i + 1] != b'\n' {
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
                continue;
            }
            b'r' if (i == 0
                || !(bytes[i - 1].is_ascii_alphanumeric() || bytes[i - 1] == b'_'))
                && i + 1 < end
                && matches!(bytes[i + 1], b'"' | b'#') =>
            {
                let mut p = i + 1;
                while p < end && bytes[p] == b'#' {
                    p += 1;
                }
                if p < end && bytes[p] == b'"' {
                    *saw_raw = true;
                    let hashes = p - (i + 1);
                    i = p + 1;
                    while i < end {
                        while i < end && bytes[i] != b'"' {
                            i += 1;
                        }
                        if i >= end {
                            break;
                        }
                        let mut h = 0;
                        while h < hashes && i + 1 + h < end && bytes[i + 1 + h] == b'#' {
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
            b'#' => {
                let nl = find_newline(bytes, i);
                if depth == 0 {
                    return if nl < end { nl + 1 } else { end };
                }
                i = nl;
            }
            b'(' | b'[' | b'{' => depth += 1,
            b')' | b']' | b'}' => depth = depth.saturating_sub(1),
            b'\n' if depth == 0 => return i + 1,
            _ => {}
        }
        i += 1;
    }
    end
}

// ---------------------------------------------------------------------------
// Shared Token Cursor (Pass 1 Headers & Embedded in Pass 1.5 BodyParser)
// ---------------------------------------------------------------------------

struct TokCursor<'a, I: SymInterner> {
    toks: &'a Tokens,
    src: &'a str,
    file: FileId,
    pos: usize,
    interner: &'a mut I,
    diags: &'a mut DiagBag,
}

impl<'a, I: SymInterner> TokCursor<'a, I> {
    fn new(
        toks: &'a Tokens,
        src: &'a str,
        file: FileId,
        interner: &'a mut I,
        diags: &'a mut DiagBag,
    ) -> Self {
        Self {
            toks,
            src,
            file,
            pos: 0,
            interner,
            diags,
        }
    }

    #[inline]
    fn peek(&self) -> TokKind {
        self.toks.get_kind(self.pos)
    }

    #[inline]
    fn peek_at(&self, off: usize) -> TokKind {
        self.toks.get_kind(self.pos + off)
    }

    #[inline]
    fn cur_span(&self) -> Span {
        if self.pos < self.toks.len() {
            self.toks.span(self.pos, self.file)
        } else {
            Span::new(self.file, self.src.len() as u32, self.src.len() as u32)
        }
    }

    #[inline]
    fn prev_span(&self) -> Span {
        if self.pos > 0 && self.pos - 1 < self.toks.len() {
            self.toks.span(self.pos - 1, self.file)
        } else {
            self.cur_span()
        }
    }

    #[inline]
    fn cur_text(&self) -> &'a str {
        let s = self.toks.start(self.pos) as usize;
        let e = self.toks.end(self.pos) as usize;
        &self.src[s..e]
    }

    #[inline]
    fn text_at(&self, off: usize) -> &'a str {
        let idx = self.pos + off;
        if idx < self.toks.len() {
            let s = self.toks.start(idx) as usize;
            let e = self.toks.end(idx) as usize;
            &self.src[s..e]
        } else {
            ""
        }
    }

    fn expect_contextual_kw(&mut self, kw: &'static str, rule: &'static str) -> Option<Span> {
        if self.peek() == TokKind::Ident && self.cur_text() == kw {
            Some(self.bump().1)
        } else {
            let (sp, found_kind, found_text) = (self.cur_span(), self.peek(), self.cur_text());
            emit_expected_desc(self.diags, sp, rule, kw, found_kind, found_text);
            None
        }
    }

    #[inline]
    fn bump(&mut self) -> (TokKind, Span) {
        let k = self.peek();
        let sp = self.cur_span();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        (k, sp)
    }

    #[inline]
    fn eat(&mut self, expected: TokKind) -> bool {
        if self.peek() == expected {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, expected: TokKind, rule: &'static str) -> Option<Span> {
        if self.peek() == expected {
            Some(self.bump().1)
        } else {
            let (sp, found_kind, found_text) = (self.cur_span(), self.peek(), self.cur_text());
            emit_expected_tok(self.diags, sp, rule, expected, found_kind, found_text);
            None
        }
    }

    fn expect_ident(&mut self, rule: &'static str) -> Option<(SymId, Span)> {
        self.expect_ident_as("identifier", rule)
    }

    fn expect_ident_as(
        &mut self,
        expected_desc: &'static str,
        rule: &'static str,
    ) -> Option<(SymId, Span)> {
        if self.peek() == TokKind::Ident {
            let text = self.cur_text();
            let sp = self.bump().1;
            Some((self.interner.intern_sym(text), sp))
        } else {
            let (sp, found_kind, found_text) = (self.cur_span(), self.peek(), self.cur_text());
            emit_expected_desc(self.diags, sp, rule, expected_desc, found_kind, found_text);
            None
        }
    }

    fn skip_newlines(&mut self) {
        while self.peek() == TokKind::Newline {
            self.pos += 1;
        }
    }

    fn parse_attr_line(&mut self, out: &mut Vec<Attr>, is_file: bool) {
        let Some(at_sp) = self.expect(TokKind::At, "items.attr") else {
            return;
        };
        if is_file && self.expect(TokKind::Bang, "items.attr").is_none() {
            return;
        }
        let mut first = true;
        loop {
            let item_start = if first { at_sp } else { self.cur_span() };
            first = false;
            let Some(attr) = self.parse_attr_item(item_start) else {
                break;
            };
            out.push(attr);
            if !self.eat(TokKind::Comma) {
                break;
            }
            if matches!(self.peek(), TokKind::Newline | TokKind::Eof) {
                break;
            }
        }
    }

    fn eat_contract_cmp(&mut self) -> Option<ContractCmp> {
        let op = match self.peek() {
            TokKind::Lt => ContractCmp::Lt,
            TokKind::LtEq => ContractCmp::Le,
            TokKind::Gt => ContractCmp::Gt,
            TokKind::GtEq => ContractCmp::Ge,
            TokKind::EqEq => ContractCmp::Eq,
            TokKind::BangEq => ContractCmp::Ne,
            _ => return None,
        };
        self.bump();
        Some(op)
    }

    fn parse_signed_attr_int(&mut self) -> Option<i64> {
        let neg = if self.peek() == TokKind::Minus && self.peek_at(1) == TokKind::IntLit {
            self.bump();
            true
        } else {
            false
        };
        if self.peek() != TokKind::IntLit {
            return None;
        }
        let itxt = self.cur_text();
        self.bump();
        let u = parse_int_literal(itxt).unwrap_or(0) as i64;
        Some(if neg { u.wrapping_neg() } else { u })
    }

    fn parse_contract_add_tail(&mut self) -> Option<(Option<SymId>, i32)> {
        if let Some(c) = self.parse_signed_attr_int() {
            if !(0..=i32::MAX as i64).contains(&c) {
                self.diags.error(
                    self.cur_span(),
                    "codegen.contract",
                    "value contract offset must be a non-negative 32-bit integer",
                );
                return None;
            }
            return Some((None, c as i32));
        }
        let (b, _) = self.expect_ident("items.attr")?;
        let mut off = 0i32;
        if self.eat(TokKind::Plus) {
            if let Some(c) = self.parse_signed_attr_int() {
                if !(0..=i32::MAX as i64).contains(&c) {
                    self.diags.error(
                        self.cur_span(),
                        "codegen.contract",
                        "value contract offset must be a non-negative 32-bit integer",
                    );
                    return None;
                }
                off = c as i32;
            } else {
                self.diags.error(
                    self.cur_span(),
                    "codegen.contract",
                    "expected integer offset after `+` in value contract",
                );
                return None;
            }
        }
        Some((Some(b), off))
    }

    /// Parses RHS of a contract comparison when LHS was `seq.len()` or `param (+ ...)`.
    fn parse_contract_len_rhs(
        &mut self,
        first_sym: SymId,
        second_sym: Option<SymId>,
        off: i32,
        op: ContractCmp,
    ) -> Option<AttrArg> {
        if let Some(val) = self.parse_signed_attr_int() {
            if second_sym.is_none() && off == 0 {
                return Some(AttrArg::Contract(RawContract::CmpConst {
                    param: first_sym,
                    is_len: false,
                    op,
                    val,
                }));
            }
            self.diags.error(
                self.cur_span(),
                "codegen.contract",
                "offset/sum contracts must compare against `<seq>.len()`, not a constant",
            );
            return None;
        }
        let (rhs_sym, _) = self.expect_ident("items.attr")?;
        if self.eat(TokKind::Dot) {
            let (m, _) = self.expect_ident("items.attr")?;
            if self.interner.resolve_sym(m) != "len" {
                self.diags.error(self.cur_span(), "codegen.contract", "only `.len()` is supported in value contracts");
                return None;
            }
            if self.eat(TokKind::LParen) {
                self.expect(TokKind::RParen, "items.attr");
            }
            if let Some(b) = second_sym {
                if !matches!(op, ContractCmp::Le | ContractCmp::Lt) {
                    self.diags.error(self.cur_span(), "codegen.contract", "sum contract must use `<=` or `<` against `.len()`");
                    return None;
                }
                let adj_off = if op == ContractCmp::Lt { off.saturating_add(1) } else { off };
                return Some(AttrArg::Contract(RawContract::SumLeLen {
                    a: first_sym,
                    b,
                    off: adj_off,
                    seq: rhs_sym,
                }));
            }
            return Some(AttrArg::Contract(RawContract::CmpLen {
                param: first_sym,
                off,
                op,
                seq: rhs_sym,
            }));
        }
        self.diags.error(
            self.cur_span(),
            "codegen.contract",
            "expected integer constant or `<seq>.len()` on right side of contract",
        );
        None
    }

    fn parse_attr_arg(&mut self) -> Option<AttrArg> {
        match self.peek() {
            TokKind::Ident => {
                let txt = self.cur_text();
                self.bump();
                let first_sym = self.interner.intern_sym(txt);
                if self.peek() == TokKind::Dot {
                    let mut segs = vec![first_sym];
                    while self.eat(TokKind::Dot) {
                        if let Some((seg, _)) = self.expect_ident("items.attr") {
                            segs.push(seg);
                        } else {
                            break;
                        }
                    }
                    let is_len = segs.len() == 2 && self.interner.resolve_sym(segs[1]) == "len";
                    if is_len {
                        let had_parens = self.eat(TokKind::LParen);
                        if had_parens {
                            self.expect(TokKind::RParen, "items.attr");
                        }
                        if let Some(op) = self.eat_contract_cmp() {
                            // `seq.len() <op> rhs`
                            if let Some(val) = self.parse_signed_attr_int() {
                                return Some(AttrArg::Contract(RawContract::CmpConst {
                                    param: first_sym,
                                    is_len: true,
                                    op,
                                    val,
                                }));
                            }
                            let (rhs_sym, _) = self.expect_ident("items.attr")?;
                            if self.eat(TokKind::Dot) {
                                let (m, _) = self.expect_ident("items.attr")?;
                                if self.interner.resolve_sym(m) != "len" {
                                    self.diags.error(self.cur_span(), "codegen.contract", "only `.len()` is supported in value contracts");
                                    return None;
                                }
                                if self.eat(TokKind::LParen) {
                                    self.expect(TokKind::RParen, "items.attr");
                                }
                                return Some(AttrArg::Contract(RawContract::LenRel {
                                    lhs: first_sym,
                                    op,
                                    rhs: rhs_sym,
                                }));
                            }
                            let (second_sym, off) = if self.eat(TokKind::Plus) {
                                self.parse_contract_add_tail()?
                            } else {
                                (None, 0)
                            };
                            let flipped = op.swap();
                            if let Some(b) = second_sym {
                                if !matches!(flipped, ContractCmp::Le | ContractCmp::Lt) {
                                    self.diags.error(self.cur_span(), "codegen.contract", "sum contract must bound against `.len()`");
                                    return None;
                                }
                                let adj_off = if flipped == ContractCmp::Lt { off.saturating_add(1) } else { off };
                                return Some(AttrArg::Contract(RawContract::SumLeLen {
                                    a: rhs_sym,
                                    b,
                                    off: adj_off,
                                    seq: first_sym,
                                }));
                            }
                            return Some(AttrArg::Contract(RawContract::CmpLen {
                                param: rhs_sym,
                                off,
                                op: flipped,
                                seq: first_sym,
                            }));
                        }
                    }
                    Some(AttrArg::Path(segs))
                } else if self.eat(TokKind::Percent) {
                    let pow2 = match self.parse_signed_attr_int() {
                        Some(v) if v >= 0 => v as u64,
                        _ => {
                            self.diags.error(
                                self.cur_span(),
                                "codegen.contract",
                                "modulo contract divisor must be a power of two >= 2",
                            );
                            return None;
                        }
                    };
                    if !self.eat(TokKind::EqEq) || self.parse_signed_attr_int() != Some(0) {
                        self.diags.error(
                            self.cur_span(),
                            "codegen.contract",
                            "modulo contract must have form `<param> % <pow2> == 0`",
                        );
                        return None;
                    }
                    Some(AttrArg::Contract(RawContract::ModPow2 { param: first_sym, pow2 }))
                } else if self.eat(TokKind::Plus) {
                    let (second_sym, off) = self.parse_contract_add_tail()?;
                    let Some(op) = self.eat_contract_cmp() else {
                        self.diags.error(self.cur_span(), "codegen.contract", "expected comparison operator in value contract");
                        return None;
                    };
                    self.parse_contract_len_rhs(first_sym, second_sym, off, op)
                } else if let Some(op) = self.eat_contract_cmp() {
                    self.parse_contract_len_rhs(first_sym, None, 0, op)
                } else if self.eat(TokKind::LParen) {
                    if self.interner.resolve_sym(first_sym) == "aligned" {
                        let (p, _) = self.expect_ident("items.attr")?;
                        self.expect(TokKind::Comma, "items.attr")?;
                        let align = match self.parse_signed_attr_int() {
                            Some(v) if v >= 0 => v as u64,
                            _ => {
                                self.diags.error(
                                    self.cur_span(),
                                    "codegen.contract",
                                    "`aligned(...)` alignment must be a power of two >= 2",
                                );
                                self.expect(TokKind::RParen, "items.attr");
                                return None;
                            }
                        };
                        self.expect(TokKind::RParen, "items.attr");
                        return Some(AttrArg::Contract(RawContract::Aligned { param: p, align }));
                    }
                    let arg = if self.peek() == TokKind::IntLit {
                        let itxt = self.cur_text();
                        self.bump();
                        let val = parse_int_literal(itxt).unwrap_or(0) as i64;
                        AttrArg::KeyInt(first_sym, val)
                    } else if let Some(inner) = self.parse_attr_arg() {
                        AttrArg::Call(first_sym, Box::new(inner))
                    } else {
                        self.expect(TokKind::RParen, "items.attr");
                        return None;
                    };
                    self.expect(TokKind::RParen, "items.attr");
                    Some(arg)
                } else {
                    Some(AttrArg::Ident(first_sym))
                }
            }
            TokKind::IntLit | TokKind::Minus if self.peek() == TokKind::IntLit || self.peek_at(1) == TokKind::IntLit => {
                let val = self.parse_signed_attr_int().unwrap_or(0);
                if let Some(op) = self.eat_contract_cmp() {
                    let (param, _) = self.expect_ident("items.attr")?;
                    let mut is_len = false;
                    if self.eat(TokKind::Dot) {
                        let (m, _) = self.expect_ident("items.attr")?;
                        if self.interner.resolve_sym(m) != "len" {
                            self.diags.error(self.cur_span(), "codegen.contract", "only `.len()` is supported in value contracts");
                            return None;
                        }
                        if self.eat(TokKind::LParen) {
                            self.expect(TokKind::RParen, "items.attr");
                        }
                        is_len = true;
                    }
                    return Some(AttrArg::Contract(RawContract::CmpConst {
                        param,
                        is_len,
                        op: op.swap(),
                        val,
                    }));
                }
                Some(AttrArg::Int(val))
            }
            TokKind::StrLit => {
                let txt = self.cur_text();
                self.bump();
                Some(AttrArg::Str(unescape_string_literal(txt)))
            }
            TokKind::Lt
            | TokKind::LtEq
            | TokKind::Gt
            | TokKind::GtEq
            | TokKind::EqEq
            | TokKind::BangEq => {
                let op = self.eat_contract_cmp().unwrap();
                if let Some(val) = self.parse_signed_attr_int() {
                    Some(AttrArg::Contract(RawContract::CmpConst {
                        param: SymId::INVALID,
                        is_len: false,
                        op,
                        val,
                    }))
                } else if self.eat(TokKind::KwTrue) {
                    Some(AttrArg::Contract(RawContract::CmpBool { op, val: true }))
                } else if self.eat(TokKind::KwFalse) {
                    Some(AttrArg::Contract(RawContract::CmpBool { op, val: false }))
                } else {
                    Some(AttrArg::Op(match op {
                        ContractCmp::Lt => AttrOp::Lt,
                        ContractCmp::Le => AttrOp::Le,
                        ContractCmp::Gt => AttrOp::Gt,
                        ContractCmp::Ge => AttrOp::Ge,
                        ContractCmp::Eq => AttrOp::Eq,
                        ContractCmp::Ne => AttrOp::Ne,
                    }))
                }
            }
            k if tok_to_attr_op(k).is_some() => {
                self.bump();
                Some(AttrArg::Op(tok_to_attr_op(k).unwrap()))
            }
            k if k.is_keyword() => {
                let txt = self.cur_text();
                self.bump();
                Some(AttrArg::Ident(self.interner.intern_sym(txt)))
            }
            _ => {
                let sp = self.cur_span();
                self.diags.error(
                    sp,
                    "items.attr",
                    "expected identifier, path, string, or operator attribute arg",
                );
                self.bump();
                None
            }
        }
    }

    fn parse_attr_item(&mut self, start: Span) -> Option<Attr> {
        let (name, mut end_sp) = match self.peek() {
            TokKind::Ident => self.expect_ident("items.attr")?,
            k if (k as u8) >= (TokKind::KwUse as u8) && (k as u8) <= (TokKind::KwFalse as u8) => {
                let txt = self.cur_text();
                let sp = self.bump().1;
                (self.interner.intern_sym(txt), sp)
            }
            _ => self.expect_ident("items.attr")?,
        };
        let mut args = Vec::new();
        if self.eat(TokKind::LParen) {
            while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                if let Some(arg) = self.parse_attr_arg() {
                    args.push(arg);
                }
                if !self.eat(TokKind::Comma) {
                    break;
                }
            }
            if let Some(rp) = self.expect(TokKind::RParen, "items.attr") {
                end_sp = rp;
            }
        }
        Some(Attr {
            name,
            args,
            span: start.merge(end_sp),
        })
    }

    fn parse_type_ref(&mut self) -> Option<TypeRef> {
        let start = self.cur_span();
        if self.peek() == TokKind::KwFn
            || (self.peek() == TokKind::KwExtern && self.peek_at(1) == TokKind::KwFn)
        {
            let is_extern = self.eat(TokKind::KwExtern);
            self.expect(TokKind::KwFn, "types.fnptr.repr")?;
            self.expect(TokKind::LParen, "types.fnptr.repr")?;
            let mut params = Vec::new();
            while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                let is_mut_type = self.peek() == TokKind::KwMut
                    && (self.peek_at(1) == TokKind::LBracket
                        || (self.peek_at(1) == TokKind::Ident && self.text_at(1) == "Ptr"));
                let mode = if self.peek() == TokKind::KwMut && !is_mut_type {
                    self.bump();
                    ParamMode::Mut
                } else if self.eat(TokKind::KwOwn) {
                    ParamMode::Own
                } else {
                    ParamMode::Borrow
                };
                let ty = self.parse_type_ref()?;
                params.push((mode, ty));
                if !self.eat(TokKind::Comma) {
                    break;
                }
            }
            let mut end = self.expect(TokKind::RParen, "types.fnptr.repr")?;
            let ret = if self.eat(TokKind::Arrow) {
                let r = self.parse_type_ref()?;
                end = r.span;
                Some(Box::new(r))
            } else {
                None
            };
            return Some(TypeRef {
                kind: TypeRefKind::FnPtr(Box::new(FnPtrTypeRef {
                    params,
                    ret,
                    is_extern,
                })),
                span: start.merge(end),
            });
        }
        if self.eat(TokKind::KwMut) {
            if self.peek() == TokKind::Ident && self.cur_text() == "Ptr" {
                self.bump();
                self.expect(TokKind::LBracket, "ffi.ptr.quarantine")?;
                let inner = self.parse_type_ref()?;
                let end = self.expect(TokKind::RBracket, "ffi.ptr.quarantine")?;
                return Some(TypeRef {
                    kind: TypeRefKind::MutPtr(Box::new(inner)),
                    span: start.merge(end),
                });
            }
            self.expect(TokKind::LBracket, "types.slice")?;
            let inner = self.parse_type_ref()?;
            let end = self.expect(TokKind::RBracket, "types.slice")?;
            return Some(TypeRef {
                kind: TypeRefKind::MutSlice(Box::new(inner)),
                span: start.merge(end),
            });
        }
        if self.eat(TokKind::LBracket) {
            let inner = self.parse_type_ref()?;
            if self.eat(TokKind::Comma) {
                let len = self.parse_array_len()?;
                let end = self.expect(TokKind::RBracket, "types.array.layout")?;
                return Some(TypeRef {
                    kind: TypeRefKind::Array(Box::new(inner), len),
                    span: start.merge(end),
                });
            }
            let end = self.expect(TokKind::RBracket, "types.slice")?;
            return Some(TypeRef {
                kind: TypeRefKind::Slice(Box::new(inner)),
                span: start.merge(end),
            });
        }
        if self.eat(TokKind::LParen) {
            let elems: Box<[TypeRef]> =
                if self.peek() == TokKind::RParen || self.peek() == TokKind::Eof {
                    Box::new([])
                } else {
                    let first = self.parse_type_ref()?;
                    if !self.eat(TokKind::Comma)
                        || self.peek() == TokKind::RParen
                        || self.peek() == TokKind::Eof
                    {
                        Box::new([first])
                    } else {
                        let mut v = Vec::with_capacity(2);
                        v.push(first);
                        while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                            v.push(self.parse_type_ref()?);
                            if !self.eat(TokKind::Comma) {
                                break;
                            }
                        }
                        v.into_boxed_slice()
                    }
                };
            let end = self.expect(TokKind::RParen, "types.syntax")?;
            return Some(TypeRef {
                kind: TypeRefKind::Tuple(elems),
                span: start.merge(end),
            });
        }

        if self.peek() == TokKind::IntLit {
            let n = parse_int_literal(self.cur_text())
                .ok()
                .and_then(|v| u32::try_from(v).ok())
                .unwrap_or(0);
            self.bump();
            return Some(TypeRef {
                kind: TypeRefKind::ConstInt(n),
                span: start,
            });
        }
        let (name, mut end_sp) = self.expect_ident_as("type", "types.syntax")?;
        if self.eat(TokKind::Dot) {
            let (ty_name, sp2) = self.expect_ident_as("type name", "types.syntax")?;
            return Some(TypeRef {
                kind: TypeRefKind::Qualified(name, ty_name),
                span: start.merge(sp2),
            });
        }
        if self.eat(TokKind::LBracket) {
            let args: Box<[TypeRef]> =
                if self.peek() == TokKind::RBracket || self.peek() == TokKind::Eof {
                    Box::new([])
                } else {
                    let first = self.parse_type_ref()?;
                    if !self.eat(TokKind::Comma)
                        || self.peek() == TokKind::RBracket
                        || self.peek() == TokKind::Eof
                    {
                        Box::new([first])
                    } else {
                        let mut v = Vec::with_capacity(2);
                        v.push(first);
                        while self.peek() != TokKind::RBracket && self.peek() != TokKind::Eof {
                            v.push(self.parse_type_ref()?);
                            if !self.eat(TokKind::Comma) {
                                break;
                            }
                        }
                        v.into_boxed_slice()
                    }
                };
            end_sp = self.expect(TokKind::RBracket, "types.syntax")?;
            Some(TypeRef {
                kind: TypeRefKind::Generic(name, args),
                span: start.merge(end_sp),
            })
        } else {
            Some(TypeRef {
                kind: TypeRefKind::Named(name),
                span: start.merge(end_sp),
            })
        }
    }

    fn parse_param_list(&mut self) -> Option<Vec<ParamDecl>> {
        self.expect(TokKind::LParen, "items.fn")?;
        let mut params = Vec::new();
        while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
            let start = self.cur_span();
            let mode = if self.eat(TokKind::KwMut) {
                ParamMode::Mut
            } else if self.eat(TokKind::KwOwn) {
                ParamMode::Own
            } else {
                ParamMode::Borrow
            };
            let (name, _) = self.expect_ident("items.fn")?;
            self.expect(TokKind::Colon, "items.fn")?;
            let ty = self.parse_type_ref()?;
            // Spec rule `items.fn.no-default-params`: reject `= default` in fn params.
            if self.peek() == TokKind::Eq {
                let sp = self.cur_span();
                self.diags.error(
                    sp,
                    "items.fn.no-default-params",
                    "default values are not permitted on function parameters; use `set` declarations instead",
                );
                while !matches!(self.peek(), TokKind::Comma | TokKind::RParen | TokKind::Eof) {
                    self.bump();
                }
            }
            let span = start.merge(ty.span);
            params.push(ParamDecl {
                mode,
                name,
                ty,
                span,
            });
            if !self.eat(TokKind::Comma) {
                break;
            }
        }
        self.expect(TokKind::RParen, "items.fn")?;
        Some(params)
    }

    fn parse_callable_header(&mut self, attrs: Vec<Attr>) -> Option<FnHeader> {
        let (kw, start) = self.bump();
        if !matches!(kw, TokKind::KwFn | TokKind::KwKernel | TokKind::KwAsm) {
            return None;
        }
        let (first, first_sp) = self.expect_ident("items.fn")?;
        let (kind, owner_type, name) = match kw {
            TokKind::KwFn => {
                if self.eat(TokKind::Dot) {
                    let (method, _) = self.expect_ident("items.fn.qualified")?;
                    (FnKind::Normal, Some(first), method)
                } else {
                    (FnKind::Normal, None, first)
                }
            }
            TokKind::KwKernel => {
                if self.eat(TokKind::Dot) {
                    let (method, _) = self.expect_ident("items.fn.qualified")?;
                    (FnKind::Kernel, Some(first), method)
                } else {
                    (FnKind::Kernel, None, first)
                }
            }
            TokKind::KwAsm => {
                let target_str = self.interner.resolve_sym(first);
                let Some(target) = AsmTarget::from_str(target_str) else {
                    self.diags.error(
                        first_sp,
                        "asm.target",
                        format!(
                            "unknown asm target `{target_str}` (expected `arm64`, `x64`, or `avx2`)"
                        ),
                    );
                    return None;
                };
                self.expect(TokKind::Dot, "asm.target")?;
                let (kname, _) = self.expect_ident("asm.target")?;
                (FnKind::Asm(target), Some(first), kname)
            }
            _ => unreachable!(),
        };
        let params = self.parse_param_list()?;
        let mut ret_ty = None;
        let mut origin_params = Vec::new();
        if self.eat(TokKind::Arrow) {
            ret_ty = Some(self.parse_type_ref()?);
            origin_params = self.parse_from_clause()?;
        }
        let colon = self.expect(TokKind::Colon, "items.fn")?;
        Some(FnHeader {
            kind,
            attrs,
            owner_type,
            name,
            params,
            ret_ty,
            origin_params,
            header_span: start.merge(colon),
            body_span: Span::DUMMY,
            leading_set: crate::ast::LeadingSetHint::Complex,
        })
    }

    fn parse_struct_decl(&mut self, attrs: Vec<Attr>) -> Option<StructHeader> {
        let start = self.expect(TokKind::KwStruct, "types.struct.layout")?;
        let (name, _) = self.expect_ident("types.struct.layout")?;
        self.expect(TokKind::Colon, "types.struct.layout")?;
        if !matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
            self.expect(TokKind::Indent, "types.struct.layout")?;
        }
        self.skip_newlines();
        let mut fields = Vec::new();
        if self.eat(TokKind::Indent) {
            while !matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                self.skip_newlines();
                if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                    break;
                }
                let mut fattrs = Vec::new();
                while self.peek() == TokKind::At {
                    self.parse_attr_line(&mut fattrs, false);
                    self.skip_newlines();
                }
                let (fname, fstart) = self.expect_ident("types.struct.layout")?;
                self.expect(TokKind::Colon, "types.struct.layout")?;
                let fty = self.parse_type_ref()?;
                let mut default_span = None;
                let mut fend = fty.span;
                if self.eat(TokKind::Eq) {
                    let d_start = self.cur_span().start;
                    let mut d_end = d_start;
                    while !matches!(
                        self.peek(),
                        TokKind::Newline | TokKind::Dedent | TokKind::Eof
                    ) {
                        d_end = self.bump().1.end;
                    }
                    default_span = Some(Span::new(self.file, d_start, d_end));
                    fend = Span::new(self.file, d_start, d_end);
                }
                fields.push(StructFieldDecl {
                    attrs: fattrs,
                    name: fname,
                    ty: fty,
                    default_span,
                    span: fstart.merge(fend),
                });
                self.skip_newlines();
            }
            self.eat(TokKind::Dedent);
        }
        let end = self.cur_span();
        Some(StructHeader {
            attrs,
            name,
            fields,
            span: start.merge(end),
        })
    }

    fn parse_enum_decl(&mut self, attrs: Vec<Attr>) -> Option<EnumHeader> {
        let start = self.expect(TokKind::KwEnum, "types.enum.repr")?;
        let (name, _) = self.expect_ident("types.enum.repr")?;
        // Optional underlying integer type: `enum KeyCode: u16:`
        let mut repr_ty = None;
        self.expect(TokKind::Colon, "types.enum.repr")?;
        if self.peek() == TokKind::Ident {
            repr_ty = Some(self.parse_type_ref()?);
            self.expect(TokKind::Colon, "types.enum.repr")?;
        }
        self.skip_newlines();
        self.expect(TokKind::Indent, "types.enum.repr")?;
        let mut variants = Vec::new();
        while !matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
            self.skip_newlines();
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            let (vname, vstart) = self.expect_ident("types.enum.repr")?;
            let mut payload = Vec::new();
            let mut explicit_value_span = None;
            let mut vend = vstart;
            if self.eat(TokKind::LParen) {
                while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                    payload.push(self.parse_type_ref()?);
                    if !self.eat(TokKind::Comma) {
                        break;
                    }
                }
                if let Some(rp) = self.expect(TokKind::RParen, "types.enum.repr") {
                    vend = rp;
                }
            } else if self.eat(TokKind::Eq) {
                let d_start = self.cur_span().start;
                let mut d_end = d_start;
                while !matches!(
                    self.peek(),
                    TokKind::Newline | TokKind::Dedent | TokKind::Eof
                ) {
                    d_end = self.bump().1.end;
                }
                let sp = Span::new(self.file, d_start, d_end);
                explicit_value_span = Some(sp);
                vend = sp;
            }
            variants.push(EnumVariantDecl {
                name: vname,
                payload,
                explicit_value_span,
                span: vstart.merge(vend),
            });
            self.skip_newlines();
        }
        let end = self.cur_span();
        self.eat(TokKind::Dedent);
        Some(EnumHeader {
            attrs,
            name,
            repr_ty,
            variants,
            span: start.merge(end),
        })
    }

    fn parse_flags_decl(&mut self, attrs: Vec<Attr>) -> Option<FlagsHeader> {
        let start = self.expect_contextual_kw("flags", "types.flags.values")?;
        let (name, _) = self.expect_ident("types.flags.values")?;
        let mut repr_ty = None;
        self.expect(TokKind::Colon, "types.flags.values")?;
        if self.peek() == TokKind::Ident {
            repr_ty = Some(self.parse_type_ref()?);
            self.expect(TokKind::Colon, "types.flags.values")?;
        }
        self.skip_newlines();
        self.expect(TokKind::Indent, "types.flags.values")?;
        let mut variants = Vec::new();
        while !matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
            self.skip_newlines();
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            let (vname, vstart) = self.expect_ident("types.flags.values")?;
            let mut value_span = None;
            let mut vend = vstart;
            if self.eat(TokKind::Eq) {
                let d_start = self.cur_span().start;
                let mut d_end = d_start;
                while !matches!(
                    self.peek(),
                    TokKind::Newline | TokKind::Dedent | TokKind::Eof
                ) {
                    d_end = self.bump().1.end;
                }
                let sp = Span::new(self.file, d_start, d_end);
                value_span = Some(sp);
                vend = sp;
            }
            variants.push(FlagVariantDecl {
                name: vname,
                value_span,
                span: vstart.merge(vend),
            });
            self.skip_newlines();
        }
        let end = self.cur_span();
        self.eat(TokKind::Dedent);
        Some(FlagsHeader {
            attrs,
            name,
            repr_ty,
            variants,
            span: start.merge(end),
        })
    }

    fn parse_view_decl(&mut self, attrs: Vec<Attr>) -> Option<ViewHeader> {
        let start = self.expect_contextual_kw("view", "data.view.structural")?;
        let (name, _) = self.expect_ident("data.view.structural")?;
        self.expect(TokKind::Colon, "data.view.structural")?;
        self.skip_newlines();
        self.expect(TokKind::Indent, "data.view.structural")?;
        let mut embeds = Vec::new();
        let mut fields = Vec::new();
        while !matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
            self.skip_newlines();
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            if self.peek() == TokKind::DotDot {
                let dd_sp = self.bump().1;
                let (base_name, b_sp) = self.expect_ident("data.view.compose")?;
                embeds.push((base_name, dd_sp.merge(b_sp)));
                self.skip_newlines();
                continue;
            }
            let mut is_packed = false;
            let mut attr_sp: Option<Span> = None;
            while self.peek() == TokKind::At {
                let mut f_attrs = Vec::new();
                self.parse_attr_line(&mut f_attrs, false);
                for a in f_attrs {
                    if attr_sp.is_none() {
                        attr_sp = Some(a.span);
                    }
                    if self.interner.resolve_sym(a.name) == "packed" {
                        is_packed = true;
                    } else {
                        self.diags.error(
                            a.span,
                            "data.view.structural",
                            "only `@packed` is supported on `view` fields",
                        );
                    }
                }
                self.skip_newlines();
            }
            let mut_sp = if self.peek() == TokKind::KwMut {
                Some(self.bump().1)
            } else {
                None
            };
            let (first, fstart) = self.expect_ident("data.view.structural")?;
            let mut path = vec![first];
            while self.eat(TokKind::Dot) {
                let (seg, _) = self.expect_ident("data.view.structural")?;
                path.push(seg);
            }
            self.expect(TokKind::Colon, "data.view.structural")?;
            let ty = self.parse_type_ref()?;
            let fend = ty.span;
            fields.push(ViewFieldDecl {
                is_mut: mut_sp.is_some(),
                is_packed,
                path,
                ty,
                span: attr_sp.or(mut_sp).unwrap_or(fstart).merge(fend),
            });
            self.skip_newlines();
        }
        let end = self.cur_span();
        self.eat(TokKind::Dedent);
        Some(ViewHeader {
            attrs,
            name,
            embeds,
            fields,
            span: start.merge(end),
        })
    }

    fn parse_array_len(&mut self) -> Option<ArrayLen> {
        let sp = self.cur_span();
        match self.peek() {
            TokKind::IntLit => {
                let txt = self.cur_text();
                self.bump();
                match parse_int_literal(txt) {
                    Ok(v) if v >= 0 && v <= u32::MAX as i128 => Some(ArrayLen::Lit(v as u32)),
                    _ => {
                        self.diags.error(
                            sp,
                            "types.array.layout",
                            "array length must be a non-negative 32-bit integer",
                        );
                        None
                    }
                }
            }
            TokKind::Ident => {
                let txt = self.cur_text();
                self.bump();
                Some(ArrayLen::Const(self.interner.intern_sym(txt)))
            }
            _ => {
                self.diags.error(
                    sp,
                    "types.array.layout",
                    "expected integer literal or const identifier for array length",
                );
                None
            }
        }
    }

    fn parse_distinct_type_decl(&mut self, attrs: Vec<Attr>) -> Option<DistinctTypeHeader> {
        let start = self.expect(TokKind::KwType, "types.distinct.decl")?;
        let (name, _) = self.expect_ident("types.distinct.decl")?;
        self.expect(TokKind::Eq, "types.distinct.decl")?;
        let underlying = self.parse_type_ref()?;
        let end = underlying.span;
        Some(DistinctTypeHeader {
            attrs,
            name,
            underlying,
            span: start.merge(end),
        })
    }

    fn parse_const_decl(&mut self, attrs: Vec<Attr>) -> Option<ConstHeader> {
        let start = self.expect(TokKind::KwConst, "items.const")?;
        let (name, _) = self.expect_ident("items.const")?;
        let ty = if self.eat(TokKind::Colon) {
            Some(self.parse_type_ref()?)
        } else {
            None
        };
        self.expect(TokKind::Eq, "items.const")?;
        let e_start = self.cur_span().start;
        let mut e_end = e_start;
        while !matches!(self.peek(), TokKind::Newline | TokKind::Eof) {
            e_end = self.bump().1.end;
        }
        let expr_span = Span::new(self.file, e_start, e_end);
        Some(ConstHeader {
            attrs,
            name,
            ty,
            expr_span,
            span: start.merge(expr_span),
        })
    }

    fn parse_use_decl(&mut self) -> Option<UseHeader> {
        let start = self.expect(TokKind::KwUse, "items.use.forms")?;
        let (first, mut end_sp) = self.expect_ident("items.use.forms")?;
        let mut path = vec![first];
        let mut form = UseForm::Default;
        while self.eat(TokKind::Dot) {
            if self.eat(TokKind::Star) {
                let star_sp = self.cur_span();
                self.diags.error(
                    start.merge(star_sp),
                    "items.use.forms",
                    "glob imports (`.*`) are not supported; qualify symbols as `pkg.name` or use `use pkg as alias`",
                );
                form = UseForm::Glob;
                end_sp = star_sp;
                break;
            }
            let (seg, sp) = self.expect_ident("items.use.forms")?;
            path.push(seg);
            end_sp = sp;
        }
        if matches!(form, UseForm::Default) && self.eat(TokKind::KwAs) {
            let (alias, sp) = self.expect_ident("items.use.forms")?;
            form = UseForm::Alias(alias);
            end_sp = sp;
        }
        Some(UseHeader {
            path,
            form,
            span: start.merge(end_sp),
        })
    }

    fn parse_from_clause(&mut self) -> Option<Vec<SymId>> {
        let mut from_params = Vec::new();
        if self.eat(TokKind::KwFrom) {
            if self.eat(TokKind::LParen) {
                while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                    let (orig, _) = self.expect_ident("items.fn.from")?;
                    from_params.push(orig);
                    if !self.eat(TokKind::Comma) {
                        break;
                    }
                }
                if from_params.is_empty() {
                    self.diags.error(
                        self.cur_span(),
                        "items.fn.from",
                        "expected at least one parameter name inside `from (...)`",
                    );
                }
                self.expect(TokKind::RParen, "items.fn.from")?;
            } else {
                let (orig, _) = self.expect_ident("items.fn.from")?;
                from_params.push(orig);
            }
        }
        Some(from_params)
    }

    fn parse_derived_len_ref(&mut self) -> Option<(SymId, DerivedLenProp)> {
        let (ident, _) = self.expect_ident("ffi.extern.contracts")?;
        self.expect(TokKind::Dot, "ffi.extern.contracts")?;
        let (prop_sym, prop_sp) = self.expect_ident("ffi.extern.contracts")?;
        let prop = match self.interner.resolve_sym(prop_sym) {
            "len" => DerivedLenProp::Len,
            "byte_len" => DerivedLenProp::ByteLen,
            other => {
                self.diags.error(
                    prop_sp,
                    "ffi.extern.contracts",
                    format!("expected `len` or `byte_len` in derived length, found `{other}`"),
                );
                return None;
            }
        };
        Some((ident, prop))
    }

    fn parse_extern_param_list(&mut self) -> Option<Vec<ExternParamDecl>> {
        self.expect(TokKind::LParen, "ffi.extern.abi")?;
        let mut params = Vec::new();
        while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
            let pstart = self.cur_span();
            let mode = if self.eat(TokKind::KwMut) {
                ParamMode::Mut
            } else if self.eat(TokKind::KwOwn) {
                ParamMode::Own
            } else {
                ParamMode::Borrow
            };
            let (name, _) = self.expect_ident("ffi.extern.abi")?;
            self.expect(TokKind::Colon, "ffi.extern.abi")?;
            let ty = self.parse_type_ref()?;
            let mut pend = ty.span;
            let derived_len = if self.eat(TokKind::Eq) {
                let dl = self.parse_derived_len_ref()?;
                pend = self.prev_span();
                Some(dl)
            } else {
                None
            };
            params.push(ExternParamDecl {
                mode,
                name,
                ty,
                derived_len,
                span: pstart.merge(pend),
            });
            if !self.eat(TokKind::Comma) {
                break;
            }
        }
        self.expect(TokKind::RParen, "ffi.extern.abi")?;
        Some(params)
    }

    fn parse_extern_fn_decl(&mut self, attrs: Vec<Attr>) -> Option<ExternFnDecl> {
        let fstart = self.expect(TokKind::KwFn, "ffi.extern.abi")?;
        let (name, _) = self.expect_ident("ffi.extern.abi")?;
        let params = self.parse_extern_param_list()?;
        let mut ret_ty = None;
        let mut from_params = Vec::new();
        let mut fend = self.prev_span();
        if self.eat(TokKind::Arrow) {
            let r = self.parse_type_ref()?;
            fend = r.span;
            ret_ty = Some(r);
            from_params = self.parse_from_clause()?;
            if !from_params.is_empty() {
                fend = self.prev_span();
            }
        }
        Some(ExternFnDecl {
            attrs,
            name,
            params,
            ret_ty,
            from_params,
            span: fstart.merge(fend),
        })
    }

    fn parse_extern_decl(&mut self, attrs: Vec<Attr>) -> Option<ExternBlockHeader> {
        let start = self.expect(TokKind::KwExtern, "ffi.extern.abi")?;
        self.expect(TokKind::Colon, "ffi.extern.abi")?;
        self.skip_newlines();
        self.expect(TokKind::Indent, "ffi.extern.abi")?;
        let mut fns = Vec::new();
        let mut statics = Vec::new();
        while !matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
            self.skip_newlines();
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            let mut fattrs = Vec::new();
            while self.peek() == TokKind::At {
                self.parse_attr_line(&mut fattrs, false);
                self.skip_newlines();
            }
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            if self.peek() == TokKind::Ident && self.cur_text() == "static" {
                let sstart = self.cur_span();
                self.bump();
                if let Some((name, _)) = self.expect_ident("ffi.extern.abi")
                    && self.expect(TokKind::Colon, "ffi.extern.abi").is_some()
                    && let Some(ty) = self.parse_type_ref()
                {
                    let sp = sstart.merge(ty.span);
                    statics.push(crate::ast::ExternStaticDecl {
                        attrs: fattrs,
                        name,
                        ty,
                        span: sp,
                    });
                } else {
                    while !matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
                        self.bump();
                    }
                }
            } else if let Some(ef) = self.parse_extern_fn_decl(fattrs) {
                fns.push(ef);
            } else {
                while !matches!(
                    self.peek(),
                    TokKind::Newline | TokKind::Dedent | TokKind::Eof
                ) {
                    self.bump();
                }
            }
            self.skip_newlines();
        }
        let end = self.cur_span();
        self.eat(TokKind::Dedent);
        Some(ExternBlockHeader {
            attrs,
            fns,
            statics,
            span: start.merge(end),
        })
    }

    fn parse_vtable_decl(&mut self, attrs: Vec<Attr>) -> Option<VtableHeader> {
        let start = self.expect_contextual_kw("vtable", "ffi.vtable.layout")?;
        let (name, _) = self.expect_ident("ffi.vtable.layout")?;
        self.expect(TokKind::Colon, "ffi.vtable.layout")?;
        let base = if self.peek() == TokKind::Ident {
            let (b, _) = self.expect_ident("ffi.vtable.layout")?;
            self.expect(TokKind::Colon, "ffi.vtable.layout")?;
            Some(b)
        } else {
            None
        };
        self.skip_newlines();
        self.expect(TokKind::Indent, "ffi.vtable.layout")?;
        let mut members = Vec::new();
        while !matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
            self.skip_newlines();
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            let mut mattrs = Vec::new();
            while self.peek() == TokKind::At {
                self.parse_attr_line(&mut mattrs, false);
                self.skip_newlines();
            }
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            if self.peek() == TokKind::KwFn {
                if let Some(ef) = self.parse_extern_fn_decl(mattrs) {
                    members.push(VtableMember::Method(ef));
                } else {
                    while !matches!(
                        self.peek(),
                        TokKind::Newline | TokKind::Dedent | TokKind::Eof
                    ) {
                        self.bump();
                    }
                }
            } else {
                let (fname, fstart) = self.expect_ident("ffi.vtable.layout")?;
                self.expect(TokKind::Colon, "ffi.vtable.layout")?;
                let ty = self.parse_type_ref()?;
                let fspan = fstart.merge(ty.span);
                members.push(VtableMember::Field {
                    attrs: mattrs,
                    name: fname,
                    ty,
                    span: fspan,
                });
            }
            self.skip_newlines();
        }
        let end = self.cur_span();
        self.eat(TokKind::Dedent);
        Some(VtableHeader {
            attrs,
            name,
            base,
            members,
            span: start.merge(end),
        })
    }

    fn parse_objc_decl(&mut self, attrs: Vec<Attr>) -> Option<ObjcHeader> {
        let start = self.expect_contextual_kw("objc", "ffi.objc.send")?;
        let (name, _) = self.expect_ident("ffi.objc.send")?;
        self.expect(TokKind::Colon, "ffi.objc.send")?;
        let super_cls = if self.peek() == TokKind::Ident {
            let (s, _) = self.expect_ident("ffi.objc.send")?;
            self.expect(TokKind::Colon, "ffi.objc.send")?;
            Some(s)
        } else {
            None
        };
        self.skip_newlines();
        self.expect(TokKind::Indent, "ffi.objc.send")?;
        let mut members = Vec::new();
        while !matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
            self.skip_newlines();
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            let mut mattrs = Vec::new();
            while self.peek() == TokKind::At {
                self.parse_attr_line(&mut mattrs, false);
                self.skip_newlines();
            }
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            let ef = self.parse_extern_fn_decl(mattrs)?;
            if self.peek() == TokKind::Colon {
                let colon = self.bump().1;
                let body_start = colon.end;
                self.skip_newlines();
                let mut body_end = body_start;
                if self.eat(TokKind::Indent) {
                    let mut depth = 1u32;
                    while depth > 0 && self.peek() != TokKind::Eof {
                        match self.peek() {
                            TokKind::Indent => {
                                depth += 1;
                                body_end = self.bump().1.end;
                            }
                            TokKind::Dedent => {
                                depth -= 1;
                                let sp = self.bump().1;
                                if depth > 0 {
                                    body_end = sp.end;
                                }
                            }
                            _ => {
                                body_end = self.bump().1.end;
                            }
                        }
                    }
                }
                let params: Vec<ParamDecl> = ef
                    .params
                    .into_iter()
                    .map(|ep| {
                        if ep.derived_len.is_some() {
                            self.diags.error(
                                ep.span,
                                "ffi.objc.subclass",
                                "derived lengths are not allowed on `objc` method implementations",
                            );
                        }
                        ParamDecl {
                            mode: ep.mode,
                            name: ep.name,
                            ty: ep.ty,
                            span: ep.span,
                        }
                    })
                    .collect();
                members.push(ObjcMember::Method(FnHeader {
                    kind: FnKind::Normal,
                    attrs: ef.attrs,
                    owner_type: Some(name),
                    name: ef.name,
                    params,
                    ret_ty: ef.ret_ty,
                    origin_params: ef.from_params,
                    header_span: ef.span.merge(colon),
                    body_span: Span::new(self.file, body_start, body_end),
                    leading_set: crate::ast::LeadingSetHint::None,
                }));
            } else {
                members.push(ObjcMember::ExternMethod(ef));
            }
            self.skip_newlines();
        }
        let end = self.cur_span();
        self.eat(TokKind::Dedent);
        Some(ObjcHeader {
            attrs,
            name,
            super_cls,
            members,
            span: start.merge(end),
        })
    }
}

// ---------------------------------------------------------------------------
// Pass 1.5: Reusable Per-Body Parser (Pratt Expressions + Statements)
// ---------------------------------------------------------------------------

/// Reusable scratch buffers for Pass 1.5 body parsing (eliminates all per-block/
/// per-statement/per-call heap allocations in `BodyParser`).
#[derive(Debug, Default)]
pub struct ParserScratch {
    stmt_buf: Vec<StmtId>,
    expr_buf: Vec<ExprId>,
    arg_buf: Vec<CallArg>,
    arm_buf: Vec<MatchArm>,
    target_buf: Vec<MultiTarget>,
    struct_target_buf: Vec<StructFieldTarget>,
    pat_buf: Vec<PatId>,
    set_buf: Vec<SetParam>,
    with_buf: Vec<(bool, ExprId, Option<SymId>, Span)>,
}

impl ParserScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.stmt_buf.clear();
        self.expr_buf.clear();
        self.arg_buf.clear();
        self.arm_buf.clear();
        self.target_buf.clear();
        self.struct_target_buf.clear();
        self.pat_buf.clear();
        self.set_buf.clear();
        self.with_buf.clear();
    }
}

/// Parses a function body slice into `arena` using reusable `toks`.
pub fn parse_body<I: SymInterner>(
    full_src: &str,
    body_span: Span,
    toks: &mut Tokens,
    arena: &mut AstArena,
    interner: &mut I,
    diags: &mut DiagBag,
) -> ParsedBody {
    let mut scratch = ParserScratch::new();
    parse_body_with_scratch(
        full_src,
        body_span,
        toks,
        arena,
        &mut scratch,
        interner,
        diags,
    )
}

/// Zero-allocation version of `parse_body` reusing `WorkerScratch::parser`.
/// Lex and parse only the leading `set` / `set:` clauses of a function body into `arena`.
pub fn parse_leading_set_params<I: SymInterner>(
    full_src: &str,
    body_span: Span,
    toks: &mut Tokens,
    arena: &mut AstArena,
    scratch: &mut ParserScratch,
    interner: &mut I,
    diags: &mut DiagBag,
) -> IdRange {
    scratch.clear();
    lex_slice(
        full_src,
        body_span.start,
        body_span.end,
        body_span.file,
        0,
        toks,
        diags,
    );
    let mut p = BodyParser {
        cur: TokCursor::new(toks, full_src, body_span.file, interner, diags),
        arena,
        scratch,
        forbid_as_cast: false,
        expr_depth: 0,
        block_base_expr_depth: 0,
    };
    p.skip_newlines();
    let _ = p.eat(TokKind::Indent);
    while p.peek() == TokKind::KwSet {
        p.parse_set_clause();
        p.skip_newlines();
    }
    p.arena.push_set_params(&p.scratch.set_buf)
}

pub fn parse_body_with_scratch<I: SymInterner>(
    full_src: &str,
    body_span: Span,
    toks: &mut Tokens,
    arena: &mut AstArena,
    scratch: &mut ParserScratch,
    interner: &mut I,
    diags: &mut DiagBag,
) -> ParsedBody {
    arena.clear();
    scratch.clear();
    lex_slice(
        full_src,
        body_span.start,
        body_span.end,
        body_span.file,
        0,
        toks,
        diags,
    );
    let mut p = BodyParser {
        cur: TokCursor::new(toks, full_src, body_span.file, interner, diags),
        arena,
        scratch,
        forbid_as_cast: false,
        expr_depth: 0,
        block_base_expr_depth: 0,
    };
    p.skip_newlines();
    let indented = p.eat(TokKind::Indent);
    let set_mark = p.scratch.set_buf.len();
    while p.peek() == TokKind::KwSet {
        p.parse_set_clause();
        p.skip_newlines();
    }
    let set_range = p.arena.push_set_params(&p.scratch.set_buf[set_mark..]);
    p.scratch.set_buf.truncate(set_mark);

    let stmt_mark = p.scratch.stmt_buf.len();
    while !matches!(p.peek(), TokKind::Dedent | TokKind::Eof) {
        p.skip_newlines();
        if matches!(p.peek(), TokKind::Dedent | TokKind::Eof) {
            break;
        }
        if let Some(st) = p.parse_stmt() {
            p.scratch.stmt_buf.push(st);
        } else {
            p.recover_to_line_end();
        }
        p.skip_newlines();
    }
    if indented {
        p.eat(TokKind::Dedent);
    }
    let stmts_range = p.arena.push_stmt_ids(&p.scratch.stmt_buf[stmt_mark..]);
    p.scratch.stmt_buf.truncate(stmt_mark);
    ParsedBody {
        set_params: set_range,
        stmts: stmts_range,
    }
}

/// Parses a standalone expression from a raw byte span (used for `const`, struct
/// defaults, enum discriminants, and flags values).
pub fn parse_expr_span<I: SymInterner>(
    full_src: &str,
    expr_span: Span,
    toks: &mut Tokens,
    arena: &mut AstArena,
    interner: &mut I,
    diags: &mut DiagBag,
) -> Option<ExprId> {
    let mut scratch = ParserScratch::new();
    parse_expr_span_with_scratch(
        full_src,
        expr_span,
        toks,
        arena,
        &mut scratch,
        interner,
        diags,
    )
}

/// Zero-allocation version of `parse_expr_span` reusing a caller-owned `ParserScratch`.
pub fn parse_expr_span_with_scratch<I: SymInterner>(
    full_src: &str,
    expr_span: Span,
    toks: &mut Tokens,
    arena: &mut AstArena,
    scratch: &mut ParserScratch,
    interner: &mut I,
    diags: &mut DiagBag,
) -> Option<ExprId> {
    scratch.clear();
    lex_slice(
        full_src,
        expr_span.start,
        expr_span.end,
        expr_span.file,
        0,
        toks,
        diags,
    );
    let mut p = BodyParser {
        cur: TokCursor::new(toks, full_src, expr_span.file, interner, diags),
        arena,
        scratch,
        forbid_as_cast: false,
        expr_depth: 0,
        block_base_expr_depth: 0,
    };
    p.skip_newlines();
    p.parse_expr(0)
}

struct BodyParser<'a, I: SymInterner> {
    cur: TokCursor<'a, I>,
    arena: &'a mut AstArena,
    scratch: &'a mut ParserScratch,
    forbid_as_cast: bool,
    expr_depth: u16,
    block_base_expr_depth: u16,
}

impl<'a, I: SymInterner> std::ops::Deref for BodyParser<'a, I> {
    type Target = TokCursor<'a, I>;
    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.cur
    }
}

impl<'a, I: SymInterner> std::ops::DerefMut for BodyParser<'a, I> {
    #[inline]
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.cur
    }
}

impl<'a, I: SymInterner> BodyParser<'a, I> {
    fn recover_to_line_end(&mut self) {
        while !matches!(
            self.peek(),
            TokKind::Newline | TokKind::Dedent | TokKind::Eof
        ) {
            self.pos += 1;
        }
    }

    fn parse_set_clause(&mut self) {
        let Some(start) = self.expect(TokKind::KwSet, "items.fn.set.lowering") else {
            return;
        };
        if self.eat(TokKind::Colon) {
            self.skip_newlines();
            if self.eat(TokKind::Indent) {
                while self.peek() != TokKind::Dedent && self.peek() != TokKind::Eof {
                    self.skip_newlines();
                    if self.peek() == TokKind::Dedent || self.peek() == TokKind::Eof {
                        break;
                    }
                    let entry_start = self.cur_span();
                    if let Some(sp) = self.parse_set_entry(entry_start) {
                        self.scratch.set_buf.push(sp);
                    } else {
                        while !matches!(
                            self.peek(),
                            TokKind::Newline | TokKind::Dedent | TokKind::Eof
                        ) {
                            self.bump();
                        }
                    }
                    self.skip_newlines();
                }
                self.eat(TokKind::Dedent);
            }
            return;
        }
        if let Some(sp) = self.parse_set_entry(start) {
            self.scratch.set_buf.push(sp);
        }
    }

    fn parse_set_entry(&mut self, start: Span) -> Option<SetParam> {
        if self.eat(TokKind::DotDot) {
            let (struct_name, mut end_sp) = self.expect_ident("items.fn.set.lowering")?;
            let mark = self.scratch.arg_buf.len();
            let mut has_parens = false;
            let mut has_default = false;
            if self.eat(TokKind::LParen) {
                has_parens = true;
                while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                    let arg_start = self.cur_span();
                    if self.eat(TokKind::DotDot) {
                        if self.peek() == TokKind::Ident && self.cur_text() == "default" {
                            self.bump();
                            if has_default {
                                self.diags.error(
                                    arg_start,
                                    "items.fn.set.errors",
                                    "cannot specify `..default` more than once in `set` spread",
                                );
                            } else {
                                has_default = true;
                            }
                            self.eat(TokKind::Comma);
                            if self.peek() != TokKind::RParen {
                                self.diags.error(
                                    arg_start,
                                    "items.fn.set.errors",
                                    "`..default` must appear last in `set` spread",
                                );
                                continue;
                            }
                            break;
                        } else {
                            self.diags.error(
                                arg_start,
                                "items.fn.set.errors",
                                "expected `..default` in `set` spread",
                            );
                            if self.peek() != TokKind::Comma
                                && self.peek() != TokKind::RParen
                                && self.peek() != TokKind::Eof
                            {
                                let _ = self.parse_expr(0);
                            }
                            if !self.eat(TokKind::Comma) {
                                break;
                            }
                            continue;
                        }
                    }
                    let name = if self.peek() == TokKind::Ident && self.peek_at(1) == TokKind::Colon
                    {
                        let Some((n, _)) = self.expect_ident("items.fn.set.lowering") else {
                            self.scratch.arg_buf.truncate(mark);
                            return None;
                        };
                        self.bump();
                        Some(n)
                    } else {
                        None
                    };
                    let Some(expr) = self.parse_expr(0) else {
                        self.scratch.arg_buf.truncate(mark);
                        return None;
                    };
                    let sp = arg_start.merge(self.arena.expr(expr).span);
                    self.scratch.arg_buf.push(CallArg {
                        name,
                        mode: ParamMode::Borrow,
                        expr,
                        span: sp,
                    });
                    if !self.eat(TokKind::Comma) {
                        break;
                    }
                }
                let Some(rp) = self.expect(TokKind::RParen, "items.fn.set.lowering") else {
                    self.scratch.arg_buf.truncate(mark);
                    return None;
                };
                end_sp = rp;
            }
            let alias = if self.eat(TokKind::KwAs) {
                let Some((a, sp)) = self.expect_ident("items.fn.set.lowering") else {
                    self.scratch.arg_buf.truncate(mark);
                    return None;
                };
                end_sp = sp;
                Some(a)
            } else {
                None
            };
            let ov = self.arena.push_call_args(&self.scratch.arg_buf[mark..]);
            self.scratch.arg_buf.truncate(mark);
            return Some(SetParam::Spread {
                struct_name,
                has_parens,
                has_default,
                overrides: ov,
                alias,
                span: start.merge(end_sp),
            });
        }
        let (name, _) = self.expect_ident("items.fn.set.lowering")?;
        self.expect(TokKind::Colon, "items.fn.set.lowering")?;
        let tr = self.parse_type_ref()?;
        let ty = self.arena.alloc_type_ref(tr);
        self.expect(TokKind::Eq, "items.fn.set.lowering")?;
        let default_expr = self.parse_expr(0)?;
        let end_sp = self.arena.expr(default_expr).span;
        Some(SetParam::Field {
            name,
            ty,
            default_expr,
            span: start.merge(end_sp),
        })
    }

    fn parse_block(&mut self) -> Option<IdRange> {
        if !matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
            self.expect(TokKind::Indent, "lex.indent.stack")?;
        }
        let saved = self.pos;
        self.skip_newlines();
        if !self.eat(TokKind::Indent) {
            self.pos = saved;
            return Some(IdRange::EMPTY);
        }
        let prev_base = self.block_base_expr_depth;
        self.block_base_expr_depth = self.expr_depth;
        let mark = self.scratch.stmt_buf.len();
        while !matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
            self.skip_newlines();
            if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                break;
            }
            if let Some(st) = self.parse_stmt() {
                self.scratch.stmt_buf.push(st);
            } else {
                self.recover_to_line_end();
            }
            self.skip_newlines();
        }
        self.block_base_expr_depth = prev_base;
        self.expect(TokKind::Dedent, "lex.indent.stack");
        let range = self.arena.push_stmt_ids(&self.scratch.stmt_buf[mark..]);
        self.scratch.stmt_buf.truncate(mark);
        Some(range)
    }

    fn parse_match_arm_body(&mut self) -> Option<IdRange> {
        if matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
            self.parse_block()
        } else {
            let prev_base = self.block_base_expr_depth;
            self.block_base_expr_depth = self.expr_depth;
            let st_opt = self.parse_stmt();
            self.block_base_expr_depth = prev_base;
            let st = st_opt?;
            Some(self.arena.push_stmt_ids(&[st]))
        }
    }

    fn parse_stmt(&mut self) -> Option<StmtId> {
        let start = self.cur_span();
        match self.peek() {
            TokKind::KwReturn => {
                self.bump();
                let mark = self.scratch.expr_buf.len();
                let mut end_sp = start;
                if !matches!(
                    self.peek(),
                    TokKind::Newline | TokKind::Dedent | TokKind::Eof | TokKind::KwElse
                ) {
                    loop {
                        let Some(e) = self.parse_expr(0) else {
                            self.scratch.expr_buf.truncate(mark);
                            return None;
                        };
                        end_sp = self.arena.expr(e).span;
                        self.scratch.expr_buf.push(e);
                        if !self.eat(TokKind::Comma) {
                            break;
                        }
                    }
                }
                let r = self.arena.push_expr_ids(&self.scratch.expr_buf[mark..]);
                self.scratch.expr_buf.truncate(mark);
                Some(
                    self.arena
                        .alloc_stmt(StmtKind::Return(r), start.merge(end_sp)),
                )
            }
            TokKind::KwBreak => {
                self.bump();
                Some(self.arena.alloc_stmt(StmtKind::Break, start))
            }
            TokKind::KwContinue => {
                self.bump();
                Some(self.arena.alloc_stmt(StmtKind::Continue, start))
            }
            TokKind::KwDefer => {
                self.bump();
                let e = self.parse_expr(0)?;
                let end = self.arena.expr(e).span;
                Some(self.arena.alloc_stmt(StmtKind::Defer(e), start.merge(end)))
            }
            TokKind::KwLoop => self.parse_loop_stmt(),
            TokKind::KwSimd => self.parse_simd_loop_stmt(),
            TokKind::KwPar => self.parse_par_stmt(),
            TokKind::KwParallel => {
                self.bump();
                self.expect(TokKind::Colon, "conc.parallel.block")?;
                let body = self.parse_block()?;
                let end = self.cur_span();
                Some(
                    self.arena
                        .alloc_stmt(StmtKind::Parallel { body }, start.merge(end)),
                )
            }
            TokKind::KwWith => self.parse_with_stmt(),
            TokKind::KwUnsafe => {
                self.bump();
                self.expect(TokKind::Colon, "ffi.ptr.quarantine")?;
                if !matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
                    let sp = self.cur_span();
                    self.diags.error(
                        sp,
                        "ffi.ptr.quarantine",
                        "inline `unsafe:` is not supported; use an indented `unsafe:` block",
                    );
                    return None;
                }
                let body = self.parse_block()?;
                let end = self.cur_span();
                Some(
                    self.arena
                        .alloc_stmt(StmtKind::Unsafe { body }, start.merge(end)),
                )
            }
            TokKind::KwProfile => {
                self.bump();
                let tag = self.expect(TokKind::StrLit, "prof.block")?;
                self.expect(TokKind::Colon, "prof.block")?;
                let body = self.parse_block()?;
                let end = self.cur_span();
                Some(
                    self.arena
                        .alloc_stmt(StmtKind::Profile { tag, body }, start.merge(end)),
                )
            }
            TokKind::At => {
                use crate::ast::{LOOP_REQ_NO_CALLS, LOOP_REQ_NO_CHECKS, LOOP_REQ_NO_SPILLS};
                let mut uniform_skip_sp: Option<Span> = None;
                let mut stream_sp: Option<Span> = None;
                let mut wrapping_sp: Option<Span> = None;
                let mut is_cold = false;
                let mut req_info: Option<(Span, u8)> = None;
                let mut lanes_info: Option<(Span, Option<u8>)> = None;
                let mut align_val: Option<(Span, Option<u32>)> = None;

                // Support comma-separated (`@lanes(4), stream`) and multi-line statement attributes.
                loop {
                    self.bump(); // consume `@`
                    loop {
                        let (aname, aspan) = self.expect_ident("items.attr")?;
                        let attr_str = self.interner.resolve_sym(aname);
                        match attr_str {
                            "uniform_skip" => {
                                if self.eat(TokKind::LParen) {
                                    self.diags.error(
                                        aspan,
                                        "ui.attr.uniform_skip",
                                        "`@uniform_skip` does not accept arguments",
                                    );
                                    while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                                        self.bump();
                                    }
                                    self.eat(TokKind::RParen);
                                }
                                uniform_skip_sp = Some(aspan);
                            }
                            "stream" => {
                                stream_sp = Some(aspan);
                            }
                            "wrapping" => {
                                if self.eat(TokKind::LParen) {
                                    self.diags.error(
                                        aspan,
                                        "expr.arith.overflow",
                                        "`@wrapping` does not accept arguments",
                                    );
                                    while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                                        self.bump();
                                    }
                                    self.eat(TokKind::RParen);
                                }
                                wrapping_sp = Some(aspan);
                            }
                            "cold" => {
                                is_cold = true;
                            }
                            "requires" => {
                                self.expect(TokKind::LParen, "codegen.contract")?;
                                let mut mask: u8 = req_info.map(|(_, m)| m).unwrap_or(0);
                                loop {
                                    let (name, span) = self.expect_ident("codegen.contract")?;
                                    match self.cur.interner.resolve_sym(name) {
                                        "no_calls" => mask |= LOOP_REQ_NO_CALLS,
                                        "no_checks" => mask |= LOOP_REQ_NO_CHECKS,
                                        "no_spills" => mask |= LOOP_REQ_NO_SPILLS,
                                        _ => self.cur.diags.error(
                                            span,
                                            "codegen.contract",
                                            "expected no_calls, no_checks or no_spills on a loop",
                                        ),
                                    }
                                    if !self.eat(TokKind::Comma) {
                                        break;
                                    }
                                }
                                self.expect(TokKind::RParen, "codegen.contract")?;
                                req_info = Some((aspan, mask));
                            }
                            "lanes" => {
                                let mut width_opt: Option<u8> = None;
                                self.expect(TokKind::LParen, "data.simd-loop")?;
                                if self.peek() == TokKind::IntLit {
                                    let (_, tok_span) = self.bump();
                                    let s = &self.src[tok_span.start as usize..tok_span.end as usize];
                                    let n = s.parse::<u8>().unwrap_or(0);
                                    if n >= 2 && n.is_power_of_two() && n <= 64 {
                                        width_opt = Some(n);
                                    } else {
                                        self.diags.error(
                                            tok_span,
                                            "data.simd-loop",
                                            "`@lanes(W)` requires a power-of-two lane count in `2..=64`",
                                        );
                                    }
                                } else {
                                    let sp = self.cur_span();
                                    self.diags.error(
                                        sp,
                                        "data.simd-loop",
                                        "`@lanes(W)` expects an integer lane count",
                                    );
                                }
                                self.expect(TokKind::RParen, "data.simd-loop")?;
                                lanes_info = Some((aspan, width_opt));
                            }
                            "align" => {
                                let mut av: Option<u32> = None;
                                self.expect(TokKind::LParen, "items.attr")?;
                                if self.peek() == TokKind::IntLit {
                                    let (_, tok_span) = self.bump();
                                    let s = &self.src[tok_span.start as usize..tok_span.end as usize];
                                    let n = s.parse::<u32>().unwrap_or(0);
                                    if n.is_power_of_two() && n <= 4096 {
                                        av = Some(n);
                                    } else {
                                        self.diags.error(
                                            tok_span,
                                            "items.attr",
                                            "`@align(N)` requires a power-of-two alignment up to 4096",
                                        );
                                    }
                                } else {
                                    let sp = self.cur_span();
                                    self.diags.error(
                                        sp,
                                        "items.attr",
                                        "`@align(N)` expects an integer alignment argument",
                                    );
                                }
                                self.expect(TokKind::RParen, "items.attr")?;
                                align_val = Some((aspan, av));
                            }
                            "cache_align" => {
                                if self.peek() == TokKind::LParen {
                                    let sp = self.cur_span();
                                    self.diags.error(
                                        sp,
                                        "items.attr",
                                        "`@cache_align` takes no arguments",
                                    );
                                    self.bump();
                                    while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                                        self.bump();
                                    }
                                    self.eat(TokKind::RParen);
                                }
                                align_val = Some((aspan, Some(0)));
                            }
                            _ => {
                                let msg = format!(
                                    "unsupported statement attribute `@{}` (expected `@align(N)`, `@cache_align`, `@lanes(W)`, `@requires(...)`, `@stream`, `@wrapping`, `@cold`, or `@uniform_skip`)",
                                    attr_str
                                );
                                self.diags.error(aspan, "items.attr", msg);
                                if self.eat(TokKind::LParen) {
                                    while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                                        self.bump();
                                    }
                                    self.eat(TokKind::RParen);
                                }
                            }
                        }
                        if !self.eat(TokKind::Comma)
                            || matches!(self.peek(), TokKind::Newline | TokKind::Eof)
                        {
                            break;
                        }
                    }
                    while self.eat(TokKind::Newline) {}
                    if self.peek() != TokKind::At {
                        break;
                    }
                }

                let sid = self.parse_stmt()?;
                if is_cold {
                    self.arena.stmts[sid.0 as usize].is_cold = true;
                }
                if let Some(aspan) = wrapping_sp {
                    if matches!(
                        self.arena.stmt(sid).kind,
                        StmtKind::LoopFor(_)
                            | StmtKind::LoopCond { .. }
                            | StmtKind::LoopInfinite { .. }
                            | StmtKind::ParLoop(_)
                    ) {
                        self.arena.stmts[sid.0 as usize].is_wrapping = true;
                    } else {
                        self.diags.error(
                            aspan,
                            "expr.arith.overflow",
                            "`@wrapping` is only valid on functions and loops",
                        );
                    }
                }
                if let Some(aspan) = uniform_skip_sp {
                    let mut applied = false;
                    match &self.arena.stmts[sid.0 as usize].kind {
                        StmtKind::LoopFor(idx) => {
                            let fl = &mut self.arena.for_loops[*idx as usize];
                            if fl.is_simd {
                                fl.uniform_skip = true;
                                applied = true;
                            }
                        }
                        StmtKind::ParLoop(idx) => {
                            let pl = &mut self.arena.par_loops[*idx as usize];
                            if pl.is_simd {
                                pl.uniform_skip = true;
                                applied = true;
                            }
                        }
                        StmtKind::Expr(eid) => {
                            let eidx = eid.0 as usize;
                            if let ExprKind::If { uniform_skip, .. } = &mut self.arena.exprs[eidx].kind {
                                *uniform_skip = true;
                                applied = true;
                            }
                        }
                        _ => {}
                    }
                    if !applied {
                        self.diags.error(
                            aspan,
                            "ui.attr.uniform_skip",
                            "`@uniform_skip` is only valid on `if`, `simd loop`, or `par simd loop` statements",
                        );
                    }
                }
                if let Some(aspan) = stream_sp {
                    let mut stream_ok = false;
                    match &mut self.arena.stmts[sid.0 as usize].kind {
                        StmtKind::LoopFor(idx) => {
                            let fl = &mut self.arena.for_loops[*idx as usize];
                            if fl.is_simd {
                                fl.is_stream = true;
                                stream_ok = true;
                            }
                        }
                        StmtKind::ParLoop(idx) => {
                            let pl = &mut self.arena.par_loops[*idx as usize];
                            if pl.is_simd {
                                pl.is_stream = true;
                                stream_ok = true;
                            }
                        }
                        StmtKind::Assign { is_stream, .. } => {
                            *is_stream = true;
                            stream_ok = true;
                        }
                        _ => {}
                    }
                    if !stream_ok {
                        self.diags.error(
                            aspan,
                            "data.simd-loop",
                            "`@stream` is only valid on `simd loop`, `par simd loop`, or assignment statements inside a `simd loop`",
                        );
                    }
                }
                if let Some((aspan, mask)) = req_info {
                    if !matches!(
                        self.arena.stmt(sid).kind,
                        StmtKind::LoopFor(_)
                            | StmtKind::LoopCond { .. }
                            | StmtKind::LoopInfinite { .. }
                    ) {
                        self.diags
                            .error(aspan, "codegen.contract", "expected a loop after `@requires`");
                    } else if mask != 0 {
                        self.arena.loop_requirements.push((sid, mask));
                    }
                }
                if let Some((aspan, width_opt)) = lanes_info {
                    let mut lanes_ok = false;
                    match &self.arena.stmts[sid.0 as usize].kind {
                        StmtKind::LoopFor(idx) => {
                            let fl = &mut self.arena.for_loops[*idx as usize];
                            if fl.is_simd {
                                if let Some(w) = width_opt {
                                    fl.simd_width = w;
                                }
                                lanes_ok = true;
                            }
                        }
                        StmtKind::ParLoop(idx) => {
                            let pl = &mut self.arena.par_loops[*idx as usize];
                            if pl.is_simd {
                                if let Some(w) = width_opt {
                                    pl.simd_width = w;
                                }
                                lanes_ok = true;
                            }
                        }
                        _ => {}
                    }
                    if !lanes_ok {
                        self.diags.error(
                            aspan,
                            "data.simd-loop",
                            "`@lanes` is only valid on `simd loop` or `par simd loop`",
                        );
                    }
                }
                if let Some((aspan, a_opt)) = align_val {
                    if let StmtKind::VarDecl { align, .. } = &mut self.arena.stmts[sid.0 as usize].kind {
                        if let Some(a) = a_opt {
                            *align = Some(a);
                        }
                    } else {
                        self.diags.error(
                            aspan,
                            "items.attr",
                            if a_opt == Some(0) {
                                "`@cache_align` is only valid on variable bindings"
                            } else {
                                "`@align(N)` is only valid on variable bindings"
                            },
                        );
                    }
                }
                Some(sid)
            }
            TokKind::KwMut | TokKind::Underscore => self.parse_var_or_multi_assign(),
            TokKind::LParen if self.looks_like_paren_multi_assign() => {
                self.parse_var_or_multi_assign()
            }
            TokKind::Ident => {
                let next = self.peek_at(1);
                match next {
                    TokKind::LParen | TokKind::Dot if self.looks_like_struct_destruct() => {
                        self.parse_struct_destruct()
                    }
                    TokKind::Colon | TokKind::Comma => self.parse_var_or_multi_assign(),
                    TokKind::Eq
                    | TokKind::PlusEq
                    | TokKind::MinusEq
                    | TokKind::StarEq
                    | TokKind::SlashEq
                    | TokKind::PercentEq
                    | TokKind::PlusEqPercent
                    | TokKind::MinusEqPercent
                    | TokKind::StarEqPercent
                    | TokKind::PlusEqPipe
                    | TokKind::MinusEqPipe
                    | TokKind::StarEqPipe
                    | TokKind::AmpEq
                    | TokKind::PipeEq
                    | TokKind::CaretEq
                    | TokKind::ShlEq
                    | TokKind::ShrEq => {
                        let txt = self.cur_text();
                        let id_sp = self.bump().1;
                        let sym = self.interner.intern_sym(txt);
                        let lhs = self.arena.alloc_expr(ExprKind::Ident(sym), id_sp);
                        let op = tok_to_assign_op(self.bump().0).unwrap();
                        let val = self.parse_expr(0)?;
                        let end = self.arena.expr(val).span;
                        Some(self.arena.alloc_stmt(
                            StmtKind::Assign {
                                op,
                                target: lhs,
                                value: val,
                                is_stream: false,
                            },
                            start.merge(end),
                        ))
                    }
                    _ => self.parse_expr_or_assign_stmt(start),
                }
            }
            _ => self.parse_expr_or_assign_stmt(start),
        }
    }

    #[inline]
    fn parse_expr_or_assign_stmt(&mut self, start: Span) -> Option<StmtId> {
        let lhs = self.parse_expr(0)?;
        let op = tok_to_assign_op(self.peek());
        if let Some(op) = op {
            self.bump();
            let val = self.parse_expr(0)?;
            let end = self.arena.expr(val).span;
            Some(self.arena.alloc_stmt(
                StmtKind::Assign {
                    op,
                    target: lhs,
                    value: val,
                    is_stream: false,
                },
                start.merge(end),
            ))
        } else {
            let sp = self.arena.expr(lhs).span;
            Some(self.arena.alloc_stmt(StmtKind::Expr(lhs), sp))
        }
    }

    fn looks_like_struct_destruct(&self) -> bool {
        let lparen_idx = if self.peek_at(1) == TokKind::LParen {
            self.pos + 1
        } else if self.peek_at(1) == TokKind::Dot
            && self.peek_at(2) == TokKind::Ident
            && self.peek_at(3) == TokKind::LParen
        {
            self.pos + 3
        } else {
            return false;
        };
        let mut i = lparen_idx + 1;
        while i < self.toks.len() {
            match self.toks.kind(i) {
                TokKind::RParen => return self.toks.get_kind(i + 1) == TokKind::Eq,
                TokKind::Ident
                | TokKind::KwMut
                | TokKind::Colon
                | TokKind::Underscore
                | TokKind::Comma
                | TokKind::DotDot
                | TokKind::Newline => i += 1,
                _ => return false,
            }
        }
        false
    }

    fn parse_struct_destruct(&mut self) -> Option<StmtId> {
        let start = self.cur_span();
        let (first_ident, _) = self.expect_ident("mem.own.affine")?;
        let (pkg_alias, struct_name) = if self.eat(TokKind::Dot) {
            let (sname, _) = self.expect_ident("mem.own.affine")?;
            (Some(first_ident), sname)
        } else {
            (None, first_ident)
        };
        self.expect(TokKind::LParen, "mem.own.affine")?;
        let tmark = self.scratch.struct_target_buf.len();
        let mut has_rest = false;
        loop {
            while self.eat(TokKind::Newline) {}
            if self.peek() == TokKind::RParen {
                break;
            }
            if self.eat(TokKind::DotDot) {
                has_rest = true;
                while self.eat(TokKind::Newline) {}
                self.eat(TokKind::Comma);
                while self.eat(TokKind::Newline) {}
                break;
            }
            let tstart = self.cur_span();
            let prefix_mut = self.eat(TokKind::KwMut);
            let mut is_mut = prefix_mut;
            let Some((field, mut tend)) = self.expect_ident("mem.own.affine") else {
                self.scratch.struct_target_buf.truncate(tmark);
                return None;
            };
            let (binding, is_wildcard) = if self.eat(TokKind::Colon) {
                if self.eat(TokKind::Underscore) {
                    tend = self.toks.span(self.pos - 1, self.file);
                    if prefix_mut {
                        self.diags.error(
                            tstart.merge(tend),
                            "mem.own.affine",
                            "cannot use `mut` with wildcard `_` in struct destructuring",
                        );
                    }
                    is_mut = false;
                    (SymId::INVALID, true)
                } else {
                    if prefix_mut {
                        self.diags.error(
                            tstart.merge(tend),
                            "mem.own.affine",
                            "place `mut` after `:` when renaming a destructured field (e.g. `field: mut alias`)",
                        );
                    }
                    if self.eat(TokKind::KwMut) {
                        is_mut = true;
                    }
                    let Some((alias, aend)) = self.expect_ident("mem.own.affine") else {
                        self.scratch.struct_target_buf.truncate(tmark);
                        return None;
                    };
                    tend = aend;
                    (alias, false)
                }
            } else {
                (field, false)
            };
            self.scratch.struct_target_buf.push(StructFieldTarget {
                field,
                binding,
                is_mut,
                is_wildcard,
                span: tstart.merge(tend),
            });
            while self.eat(TokKind::Newline) {}
            if !self.eat(TokKind::Comma) {
                break;
            }
        }
        if self.expect(TokKind::RParen, "mem.own.affine").is_none() {
            self.scratch.struct_target_buf.truncate(tmark);
            return None;
        }
        if self.expect(TokKind::Eq, "mem.own.affine").is_none() {
            self.scratch.struct_target_buf.truncate(tmark);
            return None;
        }
        let Some(value) = self.parse_expr(0) else {
            self.scratch.struct_target_buf.truncate(tmark);
            return None;
        };
        let end = self.arena.expr(value).span;
        let tr = self
            .arena
            .push_struct_targets(&self.scratch.struct_target_buf[tmark..]);
        self.scratch.struct_target_buf.truncate(tmark);
        Some(self.arena.alloc_stmt(
            StmtKind::StructDestruct {
                pkg_alias,
                struct_name,
                targets: tr,
                has_rest,
                value,
            },
            start.merge(end),
        ))
    }

    fn looks_like_paren_multi_assign(&self) -> bool {
        if self.peek() != TokKind::LParen {
            return false;
        }
        let mut depth = 0i32;
        let mut i = self.pos;
        let mut saw_comma = false;
        while i < self.toks.len() {
            match self.toks.kind(i) {
                TokKind::LParen => depth += 1,
                TokKind::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        return saw_comma && self.toks.get_kind(i + 1) == TokKind::Eq;
                    }
                }
                TokKind::Comma if depth == 1 => saw_comma = true,
                TokKind::Newline | TokKind::Eof => return false,
                _ => {}
            }
            i += 1;
        }
        false
    }

    fn parse_var_or_multi_assign(&mut self) -> Option<StmtId> {
        let start = self.cur_span();
        let paren = self.eat(TokKind::LParen);
        let tmark = self.scratch.target_buf.len();
        let mut need_target = true;

        // Zero-allocation fast path for the 99% single variable declaration (`[mut] name[: Type] = init`)!
        if !paren && self.peek() != TokKind::Underscore {
            let is_mut = self.eat(TokKind::KwMut);
            let (name, mut tend) = self.expect_ident("stmt.var.immutable")?;
            let ty = if self.eat(TokKind::Colon) {
                let tr = self.parse_type_ref()?;
                tend = tr.span;
                Some(self.arena.alloc_type_ref(tr))
            } else {
                None
            };
            if self.eat(TokKind::Eq) {
                let init = self.parse_expr(0)?;
                let end = self.arena.expr(init).span;
                return Some(self.arena.alloc_stmt(
                    StmtKind::VarDecl {
                        is_mut,
                        name,
                        ty,
                        init,
                        align: None,
                    },
                    start.merge(end),
                ));
            }
            self.scratch.target_buf.push(MultiTarget {
                is_wildcard: false,
                is_mut,
                name,
                ty,
                span: start.merge(tend),
            });
            need_target = self.eat(TokKind::Comma);
        }

        while need_target {
            let tstart = self.cur_span();
            if self.eat(TokKind::Underscore) {
                self.scratch.target_buf.push(MultiTarget {
                    is_wildcard: true,
                    is_mut: false,
                    name: SymId::INVALID,
                    ty: None,
                    span: tstart,
                });
            } else {
                let is_mut = self.eat(TokKind::KwMut);
                let Some((name, mut tend)) = self.expect_ident("stmt.var.immutable") else {
                    self.scratch.target_buf.truncate(tmark);
                    return None;
                };
                let ty = if self.eat(TokKind::Colon) {
                    let Some(tr) = self.parse_type_ref() else {
                        self.scratch.target_buf.truncate(tmark);
                        return None;
                    };
                    tend = tr.span;
                    Some(self.arena.alloc_type_ref(tr))
                } else {
                    None
                };
                self.scratch.target_buf.push(MultiTarget {
                    is_wildcard: false,
                    is_mut,
                    name,
                    ty,
                    span: tstart.merge(tend),
                });
            }
            need_target = self.eat(TokKind::Comma);
        }
        if paren
            && self
                .expect(TokKind::RParen, "items.fn.multi-return")
                .is_none()
        {
            self.scratch.target_buf.truncate(tmark);
            return None;
        }
        if self.expect(TokKind::Eq, "stmt.var.immutable").is_none() {
            self.scratch.target_buf.truncate(tmark);
            return None;
        }

        let emark = self.scratch.expr_buf.len();
        let mut end;
        loop {
            let Some(e) = self.parse_expr(0) else {
                self.scratch.target_buf.truncate(tmark);
                self.scratch.expr_buf.truncate(emark);
                return None;
            };
            end = self.arena.expr(e).span;
            self.scratch.expr_buf.push(e);
            if !self.eat(TokKind::Comma) {
                break;
            }
        }
        let tr = self
            .arena
            .push_multi_targets(&self.scratch.target_buf[tmark..]);
        let vr = self.arena.push_expr_ids(&self.scratch.expr_buf[emark..]);
        self.scratch.target_buf.truncate(tmark);
        self.scratch.expr_buf.truncate(emark);
        Some(self.arena.alloc_stmt(
            StmtKind::MultiAssign {
                targets: tr,
                values: vr,
            },
            start.merge(end),
        ))
    }

    fn parse_loop_stmt(&mut self) -> Option<StmtId> {
        let start = self.expect(TokKind::KwLoop, "stmt.loop.unified")?;
        if self.eat(TokKind::Colon) {
            let body = self.parse_block()?;
            let end = self.cur_span();
            return Some(
                self.arena
                    .alloc_stmt(StmtKind::LoopInfinite { body }, start.merge(end)),
            );
        }
        // Destructuring iterator loop: `loop a, b, ... in expr:` or `loop (a, b, ...) in expr:`
        let is_paren_destruct = self.peek() == TokKind::LParen;
        let is_destruct = {
            let mut k = usize::from(is_paren_destruct);
            let mut count = 0usize;
            loop {
                if !matches!(self.peek_at(k), TokKind::Ident | TokKind::Underscore) {
                    break false;
                }
                k += 1;
                count += 1;
                if self.peek_at(k) == TokKind::Comma {
                    k += 1;
                    if is_paren_destruct && self.peek_at(k) == TokKind::RParen {
                        break count >= 2 && self.peek_at(k + 1) == TokKind::KwIn;
                    }
                } else if is_paren_destruct {
                    break count >= 2
                        && self.peek_at(k) == TokKind::RParen
                        && self.peek_at(k + 1) == TokKind::KwIn;
                } else {
                    break count >= 2 && self.peek_at(k) == TokKind::KwIn;
                }
            }
        };
        if is_destruct {
            if is_paren_destruct {
                self.bump(); // `(`
            }
            let var = if self.eat(TokKind::Underscore) {
                self.interner.intern_sym("_")
            } else {
                self.expect_ident("stmt.loop.unified")?.0
            };
            let ev_start = self.arena.loop_vars.len() as u32;
            while self.eat(TokKind::Comma) {
                if is_paren_destruct && self.peek() == TokKind::RParen {
                    break;
                }
                let v = if self.eat(TokKind::Underscore) {
                    self.interner.intern_sym("_")
                } else {
                    self.expect_ident("stmt.loop.unified")?.0
                };
                self.arena.loop_vars.push(v);
            }
            let extra_vars = IdRange {
                start: ev_start,
                len: (self.arena.loop_vars.len() as u32) - ev_start,
            };
            if is_paren_destruct {
                self.expect(TokKind::RParen, "stmt.loop.unified")?;
            }
            self.expect(TokKind::KwIn, "stmt.loop.unified")?;
            let iter = self.parse_expr(0)?;
            let filter = if self.eat(TokKind::KwWhere) {
                Some(self.parse_expr(0)?)
            } else {
                None
            };
            self.expect(TokKind::Colon, "stmt.loop.unified")?;
            let body = self.parse_block()?;
            let end = self.cur_span();
            let fl_idx = self.arena.for_loops.len() as u32;
            self.arena.for_loops.push(ForLoopData {
                is_simd: false,
                is_stream: false,
                uniform_skip: false,
                simd_width: 0,
                var,
                extra_vars,
                iter,
                filter,
                body,
            });
            return Some(self.arena.alloc_stmt(
                StmtKind::LoopFor(fl_idx),
                start.merge(end),
            ));
        }
        // Iterator loop: `loop ident in expr (where expr)?:` (supports `_` wildcard)
        if matches!(self.peek(), TokKind::Ident | TokKind::Underscore)
            && self.peek_at(1) == TokKind::KwIn
        {
            let var = if self.eat(TokKind::Underscore) {
                self.interner.intern_sym("_")
            } else {
                self.expect_ident("stmt.loop.unified")?.0
            };
            self.bump(); // `in`
            let iter = self.parse_expr(0)?;
            let filter = if self.eat(TokKind::KwWhere) {
                Some(self.parse_expr(0)?)
            } else {
                None
            };
            self.expect(TokKind::Colon, "stmt.loop.unified")?;
            let body = self.parse_block()?;
            let end = self.cur_span();
            let fl_idx = self.arena.for_loops.len() as u32;
            self.arena.for_loops.push(ForLoopData {
                is_simd: false,
                is_stream: false,
                uniform_skip: false,
                simd_width: 0,
                var,
                extra_vars: IdRange::EMPTY,
                iter,
                filter,
                body,
            });
            return Some(self.arena.alloc_stmt(
                StmtKind::LoopFor(fl_idx),
                start.merge(end),
            ));
        }
        // Condition loop: `loop cond:`
        let cond = self.parse_expr(0)?;
        self.expect(TokKind::Colon, "stmt.loop.unified")?;
        let body = self.parse_block()?;
        let end = self.cur_span();
        Some(
            self.arena
                .alloc_stmt(StmtKind::LoopCond { cond, body }, start.merge(end)),
        )
    }

    fn parse_simd_loop_stmt(&mut self) -> Option<StmtId> {
        let start = self.expect(TokKind::KwSimd, "data.simd-loop")?;
        self.expect(TokKind::KwLoop, "data.simd-loop")?;
        let var = if self.eat(TokKind::Underscore) {
            self.interner.intern_sym("_")
        } else {
            self.expect_ident("data.simd-loop")?.0
        };
        self.expect(TokKind::KwIn, "data.simd-loop")?;
        let iter = self.parse_expr(0)?;
        let filter = if self.eat(TokKind::KwWhere) {
            Some(self.parse_expr(0)?)
        } else {
            None
        };
        self.expect(TokKind::Colon, "data.simd-loop")?;
        let body = self.parse_block()?;
        let end = self.cur_span();
        let fl_idx = self.arena.for_loops.len() as u32;
        self.arena.for_loops.push(ForLoopData {
            is_simd: true,
            is_stream: false,
            uniform_skip: false,
            simd_width: 0,
            var,
            extra_vars: IdRange::EMPTY,
            iter,
            filter,
            body,
        });
        Some(self.arena.alloc_stmt(
            StmtKind::LoopFor(fl_idx),
            start.merge(end),
        ))
    }

    fn parse_par_stmt(&mut self) -> Option<StmtId> {
        let start = self.expect(TokKind::KwPar, "conc.parloop.disjoint")?;
        let is_simd = self.eat(TokKind::KwSimd);
        self.expect(TokKind::KwLoop, "conc.parloop.disjoint")?;
        let (index_var, var_mut, var) = if self.eat(TokKind::LParen) {
            let (idx, _) = self.expect_ident("conc.parloop.disjoint")?;
            self.expect(TokKind::Comma, "conc.parloop.disjoint")?;
            let vm = self.eat(TokKind::KwMut);
            let (v, _) = self.expect_ident("conc.parloop.disjoint")?;
            self.expect(TokKind::RParen, "conc.parloop.disjoint")?;
            (Some(idx), vm, v)
        } else {
            let vm = self.eat(TokKind::KwMut);
            let (v, _) = self.expect_ident("conc.parloop.disjoint")?;
            (None, vm, v)
        };
        self.expect(TokKind::KwIn, "conc.parloop.disjoint")?;
        let iter = self.parse_expr(0)?;
        let filter = if self.eat(TokKind::KwWhere) {
            Some(self.parse_expr(0)?)
        } else {
            None
        };
        let red_start = self.arena.reductions.len() as u32;
        if self.eat(TokKind::KwWith) {
            loop {
                let (op_sym, op_sp) = self.expect_ident("conc.parloop.reduce")?;
                let op = match self.cur.interner.resolve_sym(op_sym) {
                    "sum" => ReduceOp::Sum,
                    "prod" => ReduceOp::Prod,
                    "min" => ReduceOp::Min,
                    "max" => ReduceOp::Max,
                    "bit_or" => ReduceOp::BitOr,
                    "bit_and" => ReduceOp::BitAnd,
                    "collect" => ReduceOp::Collect,
                    other => {
                        let msg = format!("unknown reduction operator `{other}`");
                        self.cur.diags.error(op_sp, "conc.parloop.reduce", msg);
                        ReduceOp::Sum
                    }
                };
                self.expect(TokKind::LParen, "conc.parloop.reduce")?;
                let (v, _) = self.expect_ident("conc.parloop.reduce")?;
                let rp = self.expect(TokKind::RParen, "conc.parloop.reduce")?;
                self.arena.reductions.push(ReductionSpec {
                    op,
                    var: v,
                    span: op_sp.merge(rp),
                });
                if !self.eat(TokKind::Comma) {
                    break;
                }
            }
        }
        let reductions = IdRange {
            start: red_start,
            len: (self.arena.reductions.len() as u32) - red_start,
        };
        self.expect(TokKind::Colon, "conc.parloop.disjoint")?;
        let body = self.parse_block()?;
        let end = self.cur_span();
        let pl_idx = self.arena.par_loops.len() as u32;
        self.arena.par_loops.push(ParLoopData {
            is_simd,
            is_stream: false,
            uniform_skip: false,
            simd_width: 0,
            index_var,
            var_mut,
            var,
            iter,
            filter,
            reductions,
            body,
        });
        Some(self.arena.alloc_stmt(
            StmtKind::ParLoop(pl_idx),
            start.merge(end),
        ))
    }

    fn parse_with_parts(&mut self, empty_msg: &str) -> Option<(Span, usize, usize, IdRange, Span)> {
        let start = self.expect(TokKind::KwWith, "stmt.with.modes")?;
        // Detect parenthesized multi-line header `with (item1, item2):` by checking whether
        // the matching `)` is immediately followed by `:`.
        let parenthesized = if self.peek() == TokKind::LParen {
            let mut k = 1usize;
            let mut depth = 1u32;
            while depth > 0 {
                match self.peek_at(k) {
                    TokKind::LParen => depth += 1,
                    TokKind::RParen => {
                        depth -= 1;
                        if depth == 0 {
                            break;
                        }
                    }
                    TokKind::Eof => break,
                    _ => {}
                }
                k += 1;
            }
            depth == 0 && self.peek_at(k + 1) == TokKind::Colon
        } else {
            false
        };
        if parenthesized {
            self.bump(); // consume `(`
        }

        let with_mark = self.scratch.with_buf.len();
        loop {
            if parenthesized && self.peek() == TokKind::RParen {
                break;
            }
            if !parenthesized && self.peek() == TokKind::Colon {
                break;
            }
            let item_start = self.cur_span();
            let mut is_mut = self.eat(TokKind::KwMut);
            let prev_forbid_as = self.forbid_as_cast;
            self.forbid_as_cast = true;
            let expr_opt = self.parse_expr(0);
            self.forbid_as_cast = prev_forbid_as;
            let Some(expr) = expr_opt else {
                self.scratch.with_buf.truncate(with_mark);
                return None;
            };
            let mut alias = None;
            if self.eat(TokKind::KwAs) {
                if self.eat(TokKind::KwMut) {
                    is_mut = true;
                }
                let Some((a, _)) = self.expect_ident("stmt.with.modes") else {
                    self.scratch.with_buf.truncate(with_mark);
                    return None;
                };
                alias = Some(a);
            }
            let item_end = self.cur_span();
            self.scratch
                .with_buf
                .push((is_mut, expr, alias, item_start.merge(item_end)));
            if !self.eat(TokKind::Comma) {
                break;
            }
        }
        if parenthesized && self.expect(TokKind::RParen, "stmt.with.modes").is_none() {
            self.scratch.with_buf.truncate(with_mark);
            return None;
        }
        let with_end = self.scratch.with_buf.len();
        if with_end == with_mark {
            self.diags.error(start, "stmt.with.modes", empty_msg);
            return None;
        }
        if self.expect(TokKind::Colon, "stmt.with.modes").is_none() {
            self.scratch.with_buf.truncate(with_mark);
            return None;
        }
        let Some(body) = self.parse_block() else {
            self.scratch.with_buf.truncate(with_mark);
            return None;
        };
        let end = self.cur_span();
        Some((start, with_mark, with_end, body, end))
    }

    fn parse_with_stmt(&mut self) -> Option<StmtId> {
        let (start, with_mark, with_end, mut cur_body, end) =
            self.parse_with_parts("`with` statement requires at least one resource item")?;
        // Desugar `with a, b:` right-to-left into nested `with a: with b:`.
        let mut outermost = None;
        for i in (with_mark..with_end).rev() {
            let (is_mut, expr, alias, item_sp) = self.scratch.with_buf[i];
            let sp = if i == with_mark {
                start.merge(end)
            } else {
                item_sp.merge(end)
            };
            let stmt = self.arena.alloc_stmt(
                StmtKind::With {
                    is_mut,
                    expr,
                    alias,
                    body: cur_body,
                },
                sp,
            );
            if i == with_mark {
                outermost = Some(stmt);
            } else {
                cur_body = self.arena.push_stmt_ids(&[stmt]);
            }
        }
        self.scratch.with_buf.truncate(with_mark);
        outermost
    }

    // -----------------------------------------------------------------------
    // Pratt Expression Parser (`spec/05` exact 13-level precedence)
    // -----------------------------------------------------------------------

    #[inline(always)]
    fn parse_expr(&mut self, min_bp: u8) -> Option<ExprId> {
        if self.expr_depth >= 256 {
            let sp = self.cur_span();
            self.diags.error(
                sp,
                "expr.depth",
                "expression nesting exceeds maximum depth (256)",
            );
            return None;
        }
        self.expr_depth += 1;
        let res = self.parse_expr_inner(min_bp);
        self.expr_depth -= 1;
        res
    }

    fn parse_expr_inner(&mut self, min_bp: u8) -> Option<ExprId> {
        let mut lhs = self.parse_prefix()?;
        if matches!(
            self.arena.expr(lhs).kind,
            ExprKind::If { .. }
                | ExprKind::Match { .. }
                | ExprKind::Unsafe { .. }
                | ExprKind::With { .. }
        ) {
            return Some(lhs);
        }

        loop {
            let tok = self.peek();
            // Postfix operators (Level 1 — highest precedence)
            match tok {
                TokKind::LParen => {
                    let prev = self.forbid_as_cast;
                    self.forbid_as_cast = false;
                    let res = self.parse_call_postfix(lhs);
                    self.forbid_as_cast = prev;
                    lhs = res?;
                    continue;
                }
                TokKind::Dot => {
                    self.bump();
                    match self.peek() {
                        TokKind::IntLit => {
                            let txt = self.cur_text();
                            let sp = self.bump().1;
                            let sym = self.interner.intern_sym(txt);
                            let lsp = self.arena.expr(lhs).span;
                            lhs = self
                                .arena
                                .alloc_expr(ExprKind::Field(lhs, sym), lsp.merge(sp));
                            continue;
                        }
                        TokKind::FloatLit => {
                            let txt = self.cur_text();
                            let sp = self.bump().1;
                            if let Some((a, b)) = txt.split_once('.')
                                && !a.is_empty()
                                && !b.is_empty()
                                && a.bytes().all(|c| c.is_ascii_digit())
                                && b.bytes().all(|c| c.is_ascii_digit())
                            {
                                let s0 = self.interner.intern_sym(a);
                                let s1 = self.interner.intern_sym(b);
                                let mid = Span::new(sp.file, sp.start, sp.start + a.len() as u32);
                                let lsp = self.arena.expr(lhs).span;
                                lhs = self
                                    .arena
                                    .alloc_expr(ExprKind::Field(lhs, s0), lsp.merge(mid));
                                lhs = self
                                    .arena
                                    .alloc_expr(ExprKind::Field(lhs, s1), lsp.merge(sp));
                                continue;
                            }
                            self.diags.error(
                                sp,
                                "expr.field",
                                "expected field name or tuple index after `.`",
                            );
                            return None;
                        }
                        _ => {}
                    }
                    let (field, fsp) = match self.peek() {
                        TokKind::Ident
                        | TokKind::KwSpawn
                        | TokKind::KwSet
                        | TokKind::KwFrom
                        | TokKind::KwIn
                        | TokKind::KwWhere
                        | TokKind::KwProfile
                        | TokKind::KwMatch => {
                            let txt = self.cur_text();
                            let sp = self.bump().1;
                            (self.interner.intern_sym(txt), sp)
                        }
                        _ => self.expect_ident("expr.field")?,
                    };
                    let sp = self.arena.expr(lhs).span.merge(fsp);
                    lhs = self.arena.alloc_expr(ExprKind::Field(lhs, field), sp);
                    continue;
                }
                TokKind::LBracket => {
                    self.bump();
                    let prev = self.forbid_as_cast;
                    self.forbid_as_cast = false;
                    let idx_opt = if self.peek() == TokKind::DotDot {
                        let dd_sp = self.bump().1;
                        if self.peek() == TokKind::RBracket {
                            Some(self.arena.alloc_expr(
                                ExprKind::SliceRange { lo: None, hi: None },
                                dd_sp,
                            ))
                        } else {
                            self.parse_expr(0).map(|hi| {
                                if matches!(
                                    self.arena.expr(hi).kind,
                                    ExprKind::Binary(BinOp::Range, _, _)
                                        | ExprKind::SliceRange { .. }
                                ) {
                                    self.diags.error(
                                        dd_sp,
                                        "expr.precedence",
                                        "range operator `..` is non-associative",
                                    );
                                }
                                let sp = dd_sp.merge(self.arena.expr(hi).span);
                                self.arena.alloc_expr(
                                    ExprKind::SliceRange {
                                        lo: None,
                                        hi: Some(hi),
                                    },
                                    sp,
                                )
                            })
                        }
                    } else {
                        self.parse_expr(0)
                    };
                    self.forbid_as_cast = prev;
                    let idx = idx_opt?;
                    let rb = self.expect(TokKind::RBracket, "expr.index")?;
                    let sp = self.arena.expr(lhs).span.merge(rb);
                    lhs = self.arena.alloc_expr(ExprKind::Index(lhs, idx), sp);
                    continue;
                }
                TokKind::Question => {
                    let q = self.bump().1;
                    let sp = self.arena.expr(lhs).span.merge(q);
                    lhs = self.arena.alloc_expr(ExprKind::Try(lhs), sp);
                    continue;
                }
                TokKind::KwAs if !self.forbid_as_cast => {
                    self.bump();
                    let kind = if self.eat(TokKind::Percent) {
                        CastKind::Wrap
                    } else if self.eat(TokKind::Pipe) {
                        CastKind::Sat
                    } else {
                        CastKind::Normal
                    };
                    let tr = self.parse_type_ref()?;
                    let sp = self.arena.expr(lhs).span.merge(tr.span);
                    let tid = self.arena.alloc_type_ref(tr);
                    lhs = self.arena.alloc_expr(ExprKind::Cast(lhs, tid, kind), sp);
                    continue;
                }
                // Level 10: `expr is Pat` (same precedence as comparisons: bp = 7)
                TokKind::KwIs if 7 >= min_bp => {
                    self.bump();
                    let pat = self.parse_pat()?;
                    let sp = self.arena.expr(lhs).span.merge(self.arena.pat(pat).span);
                    lhs = self
                        .arena
                        .alloc_expr(ExprKind::Is { scrutinee: lhs, pat }, sp);
                    continue;
                }
                // Level 13: `or` / `or:` (lowest infix precedence: bp = 1)
                TokKind::KwOr if 1 >= min_bp => {
                    self.bump();
                    if self.eat(TokKind::Colon) {
                        if !matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
                            let sp = self.cur_span();
                            self.diags.error(
                                sp,
                                "expr.error.propagate",
                                "inline `or:` is not supported; use `e or expr` or `e or return`, or start an indented block after `or:`",
                            );
                            return None;
                        }
                        if self.expr_depth > self.block_base_expr_depth + 1 {
                            self.arena.has_subexpr_control = true;
                        }
                        let stmts = self.parse_block()?;
                        let end = self.cur_span();
                        let sp = self.arena.expr(lhs).span.merge(end);
                        lhs = self
                            .arena
                            .alloc_expr(ExprKind::CoalesceBlock(lhs, stmts), sp);
                    } else if matches!(
                        self.peek(),
                        TokKind::KwBreak | TokKind::KwContinue | TokKind::KwReturn
                    ) {
                        if self.expr_depth > self.block_base_expr_depth + 1 {
                            self.arena.has_subexpr_control = true;
                        }
                        let prev_base = self.block_base_expr_depth;
                        self.block_base_expr_depth = self.expr_depth;
                        let st_opt = self.parse_stmt();
                        self.block_base_expr_depth = prev_base;
                        let st = st_opt?;
                        let stmts = self.arena.push_stmt_ids(&[st]);
                        let end = self.cur_span();
                        let sp = self.arena.expr(lhs).span.merge(end);
                        lhs = self
                            .arena
                            .alloc_expr(ExprKind::CoalesceBlock(lhs, stmts), sp);
                    } else {
                        let rhs = self.parse_expr(2)?;
                        let sp = self.arena.expr(lhs).span.merge(self.arena.expr(rhs).span);
                        lhs = self.arena.alloc_expr(ExprKind::Coalesce(lhs, rhs), sp);
                    }
                    continue;
                }
                _ => {}
            }

            // Standard binary operators (Levels 3..=12)
            let Some((op, l_bp, r_bp)) = infix_bp(tok) else {
                break;
            };
            if l_bp < min_bp {
                break;
            }
            let op_sp = self.bump().1;
            if op == BinOp::Range
                && matches!(
                    self.arena.expr(lhs).kind,
                    ExprKind::Binary(BinOp::Range, _, _) | ExprKind::SliceRange { .. }
                )
            {
                self.diags.error(
                    op_sp,
                    "expr.precedence",
                    "range operator `..` is non-associative",
                );
            }
            if op == BinOp::Range && self.peek() == TokKind::RBracket {
                let sp = self.arena.expr(lhs).span.merge(op_sp);
                lhs = self.arena.alloc_expr(
                    ExprKind::SliceRange {
                        lo: Some(lhs),
                        hi: None,
                    },
                    sp,
                );
                break;
            }
            let rhs = self.parse_expr(r_bp)?;
            let sp = self.arena.expr(lhs).span.merge(self.arena.expr(rhs).span);
            lhs = self.arena.alloc_expr(ExprKind::Binary(op, lhs, rhs), sp);
        }

        Some(lhs)
    }

    fn parse_prefix(&mut self) -> Option<ExprId> {
        let start = self.cur_span();
        match self.peek() {
            TokKind::IntLit => {
                let txt = self.cur_text();
                let sp = self.bump().1;
                let (digits, suffix) = split_lit_suffix(txt);
                let val = match parse_int_literal(digits) {
                    Ok(v) => v,
                    Err(msg) => {
                        self.diags.error(sp, "lex.lit.int", msg);
                        0
                    }
                };
                let kind = if val >= 0 && val <= u64::MAX as i128 {
                    ExprKind::Int(val as u64, suffix)
                } else {
                    let idx = self.arena.wide_ints.len() as u32;
                    self.arena.wide_ints.push(val);
                    ExprKind::IntWide(idx, suffix)
                };
                Some(self.arena.alloc_expr(kind, sp))
            }
            TokKind::FloatLit => {
                let txt = self.cur_text();
                let sp = self.bump().1;
                let (digits, suffix) = split_lit_suffix(txt);
                let val = match parse_float_literal(digits) {
                    Ok(v) => v,
                    Err(msg) => {
                        self.diags.error(sp, "lex.lit.float", msg);
                        0.0
                    }
                };
                Some(self.arena.alloc_expr(ExprKind::Float(val, suffix), sp))
            }
            TokKind::KwTrue => {
                let sp = self.bump().1;
                Some(self.arena.alloc_expr(ExprKind::Bool(true), sp))
            }
            TokKind::KwFalse => {
                let sp = self.bump().1;
                Some(self.arena.alloc_expr(ExprKind::Bool(false), sp))
            }
            TokKind::StrLit => {
                let sp = self.bump().1;
                Some(self.arena.alloc_expr(ExprKind::Str(sp), sp))
            }
            TokKind::CharLit => {
                let txt = self.cur_text();
                let sp = self.bump().1;
                let val = match parse_char_literal(txt) {
                    Ok(v) => v,
                    Err(msg) => {
                        self.diags.error(sp, "lex.lit.char", msg);
                        0
                    }
                };
                Some(self.arena.alloc_expr(ExprKind::Char(val), sp))
            }
            TokKind::ByteLit => {
                let txt = self.cur_text();
                let sp = self.bump().1;
                let val = match parse_byte_literal(txt) {
                    Ok(v) => v,
                    Err(msg) => {
                        self.diags.error(sp, "lex.lit.byte", msg);
                        0
                    }
                };
                Some(self.arena.alloc_expr(ExprKind::Byte(val), sp))
            }
            TokKind::Ident => {
                let txt = self.cur_text();
                if self.peek_at(1) == TokKind::LBracket
                    && matches!(
                        txt,
                        "Vec"
                            | "Map"
                            | "Table"
                            | "Atomic"
                            | "Shared"
                            | "Box"
                            | "Volatile"
                            | "RingBuffer"
                            | "TripleBuffer"
                            | "GpuBuffer"
                            | "Soa"
                            | "Block"
                    )
                {
                    let is_soa = matches!(txt, "Soa" | "Block");
                    let tr = self.parse_type_ref()?;
                    let tr_id = self.arena.alloc_type_ref(tr);
                    let method = if is_soa && self.eat(TokKind::Dot) {
                        self.expect_ident("types.simd.soa").map(|(s, _)| s)
                    } else {
                        None
                    };
                    self.expect(TokKind::LParen, "items.generics.builtins")?;
                    let mark = self.scratch.arg_buf.len();
                    while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                        let astart = self.cur_span();
                        let name = if self.peek() == TokKind::Ident
                            && self.peek_at(1) == TokKind::Colon
                        {
                            let (n, _) = self.expect_ident("items.generics.builtins")?;
                            self.bump();
                            Some(n)
                        } else {
                            None
                        };
                        let mode = if self.eat(TokKind::KwMut) {
                            ParamMode::Mut
                        } else if self.eat(TokKind::KwOwn) {
                            ParamMode::Own
                        } else {
                            ParamMode::Borrow
                        };
                        let Some(expr) = self.parse_expr(0) else {
                            self.scratch.arg_buf.truncate(mark);
                            return None;
                        };
                        let sp = astart.merge(self.arena.expr(expr).span);
                        self.scratch.arg_buf.push(CallArg {
                            name,
                            mode,
                            expr,
                            span: sp,
                        });
                        if !self.eat(TokKind::Comma) {
                            break;
                        }
                    }
                    let Some(rp) = self.expect(TokKind::RParen, "items.generics.builtins") else {
                        self.scratch.arg_buf.truncate(mark);
                        return None;
                    };
                    let range = self.arena.push_call_args(&self.scratch.arg_buf[mark..]);
                    self.scratch.arg_buf.truncate(mark);
                    return Some(self.arena.alloc_expr(
                        ExprKind::GenericInit {
                            type_ref: tr_id,
                            method,
                            args: range,
                        },
                        start.merge(rp),
                    ));
                }
                let sp = self.bump().1;
                let sym = self.interner.intern_sym(txt);
                Some(self.arena.alloc_expr(ExprKind::Ident(sym), sp))
            }
            TokKind::Minus => {
                self.bump();
                let e = self.parse_expr(PREFIX_BP)?;
                let sp = start.merge(self.arena.expr(e).span);
                Some(self.arena.alloc_expr(ExprKind::Unary(UnOp::Neg, e), sp))
            }
            TokKind::Bang => {
                self.bump();
                let e = self.parse_expr(PREFIX_BP)?;
                let sp = start.merge(self.arena.expr(e).span);
                Some(self.arena.alloc_expr(ExprKind::Unary(UnOp::Not, e), sp))
            }
            TokKind::Tilde => {
                self.bump();
                let e = self.parse_expr(PREFIX_BP)?;
                let sp = start.merge(self.arena.expr(e).span);
                Some(self.arena.alloc_expr(ExprKind::Unary(UnOp::BitNot, e), sp))
            }
            TokKind::KwSpawn => {
                self.bump();
                let e = self.parse_expr(0)?;
                let sp = start.merge(self.arena.expr(e).span);
                Some(self.arena.alloc_expr(ExprKind::Spawn(e), sp))
            }
            TokKind::KwIf => {
                if self.expr_depth > self.block_base_expr_depth + 1 {
                    self.arena.has_subexpr_control = true;
                }
                self.parse_if_expr()
            }
            TokKind::KwMatch => {
                if self.expr_depth > self.block_base_expr_depth + 1 {
                    self.arena.has_subexpr_control = true;
                }
                self.parse_match_expr()
            }
            TokKind::KwUnsafe => {
                if self.expr_depth > self.block_base_expr_depth + 1 {
                    self.arena.has_subexpr_control = true;
                }
                self.parse_unsafe_expr()
            }
            TokKind::KwWith => {
                if self.expr_depth > self.block_base_expr_depth + 1 {
                    self.arena.has_subexpr_control = true;
                }
                self.parse_with_expr()
            }
            TokKind::LBracket => {
                self.bump();
                if self.eat(TokKind::RBracket) {
                    let end = self.toks.span(self.pos - 1, self.file);
                    return Some(
                        self.arena
                            .alloc_expr(ExprKind::ArrayLit(IdRange::EMPTY), start.merge(end)),
                    );
                }
                let mark = self.scratch.expr_buf.len();
                while self.peek() != TokKind::RBracket && self.peek() != TokKind::Eof {
                    let Some(e) = self.parse_expr(0) else {
                        self.scratch.expr_buf.truncate(mark);
                        return None;
                    };
                    self.scratch.expr_buf.push(e);
                    if !self.eat(TokKind::Comma) {
                        break;
                    }
                }
                let Some(rb) = self.expect(TokKind::RBracket, "types.array.ops") else {
                    self.scratch.expr_buf.truncate(mark);
                    return None;
                };
                let r = self.arena.push_expr_ids(&self.scratch.expr_buf[mark..]);
                self.scratch.expr_buf.truncate(mark);
                Some(self.arena.alloc_expr(ExprKind::ArrayLit(r), start.merge(rb)))
            }
            TokKind::LParen => {
                self.bump();
                let prev = self.forbid_as_cast;
                self.forbid_as_cast = false;
                let res = 'paren: {
                    let Some(first) = self.parse_expr(0) else {
                        break 'paren None;
                    };
                    if self.eat(TokKind::Comma) {
                        let mark = self.scratch.expr_buf.len();
                        self.scratch.expr_buf.push(first);
                        while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                            let Some(e) = self.parse_expr(0) else {
                                self.scratch.expr_buf.truncate(mark);
                                break 'paren None;
                            };
                            self.scratch.expr_buf.push(e);
                            if !self.eat(TokKind::Comma) {
                                break;
                            }
                        }
                        let Some(rp) = self.expect(TokKind::RParen, "expr.tuple") else {
                            self.scratch.expr_buf.truncate(mark);
                            break 'paren None;
                        };
                        let r = self.arena.push_expr_ids(&self.scratch.expr_buf[mark..]);
                        self.scratch.expr_buf.truncate(mark);
                        Some(self.arena.alloc_expr(ExprKind::Tuple(r), start.merge(rp)))
                    } else {
                        let Some(rp) = self.expect(TokKind::RParen, "expr.paren") else {
                            break 'paren None;
                        };
                        Some(
                            self.arena
                                .alloc_expr(ExprKind::Paren(first), start.merge(rp)),
                        )
                    }
                };
                self.forbid_as_cast = prev;
                res
            }
            _ => {
                let found = describe_found(self.peek(), self.cur_text());
                self.diags.emit(
                    Diagnostic::error(start, format!("unexpected {found} in expression"))
                        .with_rule("expr.syntax")
                        .with_primary_label("expected expression"),
                );
                None
            }
        }
    }

    fn parse_call_postfix(&mut self, callee: ExprId) -> Option<ExprId> {
        self.expect(TokKind::LParen, "expr.call")?;
        let mark = self.scratch.arg_buf.len();
        let mut spread: Option<StructSpread> = None;
        while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
            let astart = self.cur_span();
            // `..base` (must be first) or `..default` (must be last) (`types.struct.construct`)
            if self.eat(TokKind::DotDot) {
                if self.peek() == TokKind::Ident && self.cur_text() == "default" {
                    self.bump();
                    if spread.is_some() {
                        self.diags.error(
                            astart,
                            "types.struct.construct",
                            "cannot specify more than one `..` spread in struct initializer",
                        );
                    } else {
                        spread = Some(StructSpread::Default);
                    }
                    self.eat(TokKind::Comma);
                    if self.peek() != TokKind::RParen {
                        self.diags.error(
                            astart,
                            "types.struct.construct",
                            "`..default` must appear last in struct initializer",
                        );
                        continue;
                    }
                    break;
                } else {
                    let Some(base_expr) = self.parse_expr(0) else {
                        self.scratch.arg_buf.truncate(mark);
                        return None;
                    };
                    if spread.is_some() {
                        self.diags.error(
                            astart,
                            "types.struct.construct",
                            "cannot specify more than one `..` spread in struct initializer",
                        );
                    } else if self.scratch.arg_buf.len() > mark {
                        self.diags.error(
                            astart,
                            "types.struct.construct",
                            "`..base` must appear first in struct initializer",
                        );
                    } else {
                        spread = Some(StructSpread::Base(base_expr));
                    }
                    if !self.eat(TokKind::Comma) {
                        break;
                    }
                    continue;
                }
            }
            let name = if self.peek() == TokKind::Ident && self.peek_at(1) == TokKind::Colon {
                let Some((n, _)) = self.expect_ident("expr.call") else {
                    self.scratch.arg_buf.truncate(mark);
                    return None;
                };
                self.bump();
                Some(n)
            } else {
                None
            };
            let mode = if self.eat(TokKind::KwMut) {
                ParamMode::Mut
            } else if self.peek() == TokKind::KwOwn {
                let osp = self.cur_span();
                self.bump();
                self.diags.error(
                    osp,
                    "mem.own.affine",
                    "`own` is only allowed on function parameter declarations, not at call sites or constructors",
                );
                ParamMode::Borrow
            } else {
                ParamMode::Borrow
            };
            let Some(expr) = self.parse_expr(0) else {
                self.scratch.arg_buf.truncate(mark);
                return None;
            };
            let sp = astart.merge(self.arena.expr(expr).span);
            self.scratch.arg_buf.push(CallArg {
                name,
                mode,
                expr,
                span: sp,
            });
            if !self.eat(TokKind::Comma) {
                break;
            }
        }
        let Some(rp) = self.expect(TokKind::RParen, "expr.call") else {
            self.scratch.arg_buf.truncate(mark);
            return None;
        };
        let sp = self.arena.expr(callee).span.merge(rp);
        let range = self.arena.push_call_args(&self.scratch.arg_buf[mark..]);
        self.scratch.arg_buf.truncate(mark);
        Some(self.arena.alloc_expr(
            ExprKind::Call {
                callee,
                args: range,
                spread,
            },
            sp,
        ))
    }

    fn parse_if_expr(&mut self) -> Option<ExprId> {
        let start = self.expect(TokKind::KwIf, "expr.control.value")?;
        let cond = self.parse_expr(0)?;
        self.expect(TokKind::Colon, "expr.control.value")?;
        if !matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
            let sp = self.cur_span();
            self.diags.error(
                sp,
                "expr.control.value",
                "inline `if` is not supported; `:` must be followed by an indented block (use `select(cond, a, b)` for inline value selection)",
            );
            return None;
        }
        let then_stmts = self.parse_block()?;
        let else_stmts = self.parse_optional_else()?;
        let end = self.cur_span();
        Some(self.arena.alloc_expr(
            ExprKind::If {
                cond,
                then_stmts,
                else_stmts,
                uniform_skip: false,
            },
            start.merge(end),
        ))
    }

    fn parse_optional_else(&mut self) -> Option<IdRange> {
        let saved = self.pos;
        self.skip_newlines();
        if self.eat(TokKind::KwElse) {
            if self.peek() == TokKind::KwIf {
                let nested = self.parse_if_expr()?;
                let sp = self.arena.expr(nested).span;
                let st = self.arena.alloc_stmt(StmtKind::Expr(nested), sp);
                return Some(self.arena.push_stmt_ids(&[st]));
            }
            self.expect(TokKind::Colon, "expr.control.value")?;
            if !matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
                let sp = self.cur_span();
                self.diags.error(
                    sp,
                    "expr.control.value",
                    "inline `else:` is not supported; `:` must be followed by an indented block",
                );
                return None;
            }
            return self.parse_block();
        }
        self.pos = saved;
        Some(IdRange::EMPTY)
    }

    fn parse_unsafe_expr(&mut self) -> Option<ExprId> {
        let start = self.expect(TokKind::KwUnsafe, "ffi.ptr.quarantine")?;
        self.expect(TokKind::Colon, "ffi.ptr.quarantine")?;
        if !matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
            let sp = self.cur_span();
            self.diags.error(
                sp,
                "ffi.ptr.quarantine",
                "inline `unsafe:` is not supported; use an indented `unsafe:` block",
            );
            return None;
        }
        let body = self.parse_block()?;
        let end = self.cur_span();
        Some(
            self.arena
                .alloc_expr(ExprKind::Unsafe { body }, start.merge(end)),
        )
    }

    fn parse_with_expr(&mut self) -> Option<ExprId> {
        let (start, with_mark, with_end, mut cur_body, end) =
            self.parse_with_parts("`with` expression requires at least one resource item")?;
        let mut outermost = None;
        for i in (with_mark..with_end).rev() {
            let (is_mut, expr, alias, item_sp) = self.scratch.with_buf[i];
            let sp = if i == with_mark {
                start.merge(end)
            } else {
                item_sp.merge(end)
            };
            let with_expr = self.arena.alloc_expr(
                ExprKind::With {
                    is_mut,
                    expr,
                    alias,
                    body: cur_body,
                },
                sp,
            );
            if i == with_mark {
                outermost = Some(with_expr);
            } else {
                let stmt = self.arena.alloc_stmt(StmtKind::Expr(with_expr), sp);
                cur_body = self.arena.push_stmt_ids(&[stmt]);
            }
        }
        self.scratch.with_buf.truncate(with_mark);
        outermost
    }

    fn parse_match_expr(&mut self) -> Option<ExprId> {
        let start = self.expect(TokKind::KwMatch, "pat.exhaustiveness")?;
        let scrutinee = self.parse_expr(0)?;
        self.expect(TokKind::Colon, "pat.exhaustiveness")?;
        if !matches!(self.peek(), TokKind::Newline | TokKind::Dedent | TokKind::Eof) {
            self.expect(TokKind::Indent, "pat.exhaustiveness")?;
        }
        let saved = self.pos;
        self.skip_newlines();
        let mark = self.scratch.arm_buf.len();
        if self.eat(TokKind::Indent) {
            while !matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                self.skip_newlines();
                if matches!(self.peek(), TokKind::Dedent | TokKind::Eof) {
                    break;
                }
                let astart = self.cur_span();
                let Some(pat) = self.parse_pat() else {
                    self.scratch.arm_buf.truncate(mark);
                    return None;
                };
                let guard = if self.eat(TokKind::KwIf) {
                    let Some(g) = self.parse_expr(0) else {
                        self.scratch.arm_buf.truncate(mark);
                        return None;
                    };
                    Some(g)
                } else {
                    None
                };
                if self.expect(TokKind::Colon, "pat.exhaustiveness").is_none() {
                    self.scratch.arm_buf.truncate(mark);
                    return None;
                }
                let Some(body) = self.parse_match_arm_body() else {
                    self.scratch.arm_buf.truncate(mark);
                    return None;
                };
                let end = self.cur_span();
                self.scratch.arm_buf.push(MatchArm {
                    pat,
                    guard,
                    body,
                    span: astart.merge(end),
                });
                self.skip_newlines();
            }
            self.expect(TokKind::Dedent, "pat.exhaustiveness");
        } else {
            self.pos = saved;
        }
        let end = self.cur_span();
        let range = self.arena.push_match_arms(&self.scratch.arm_buf[mark..]);
        self.scratch.arm_buf.truncate(mark);
        Some(self.arena.alloc_expr(
            ExprKind::Match {
                scrutinee,
                arms: range,
            },
            start.merge(end),
        ))
    }

    fn parse_pat(&mut self) -> Option<PatId> {
        let first = self.parse_single_pat()?;
        if self.peek() != TokKind::Pipe {
            return Some(first);
        }
        let start = self.arena.pat(first).span;
        let mark = self.scratch.pat_buf.len();
        self.scratch.pat_buf.push(first);
        while self.eat(TokKind::Pipe) {
            let Some(p) = self.parse_single_pat() else {
                self.scratch.pat_buf.truncate(mark);
                return None;
            };
            self.scratch.pat_buf.push(p);
        }
        let end = self.arena.pat(*self.scratch.pat_buf.last().unwrap()).span;
        let range = self.arena.push_pat_ids(&self.scratch.pat_buf[mark..]);
        self.scratch.pat_buf.truncate(mark);
        Some(self.arena.alloc_pat(PatKind::Or(range), start.merge(end)))
    }

    fn parse_single_pat(&mut self) -> Option<PatId> {
        let start = self.cur_span();
        match self.peek() {
            TokKind::Underscore => {
                self.bump();
                Some(self.arena.alloc_pat(PatKind::Wildcard, start))
            }
            TokKind::KwTrue => {
                self.bump();
                Some(self.arena.alloc_pat(PatKind::Bool(true), start))
            }
            TokKind::KwFalse => {
                self.bump();
                Some(self.arena.alloc_pat(PatKind::Bool(false), start))
            }
            TokKind::StrLit => {
                let sp = self.bump().1;
                Some(self.arena.alloc_pat(PatKind::Str(sp), sp))
            }
            TokKind::CharLit => {
                let txt = self.cur_text();
                let mut end = self.bump().1;
                let lo = match parse_char_literal(txt) {
                    Ok(v) => v as i128,
                    Err(msg) => {
                        self.diags.error(end, "lex.lit.char", msg);
                        0
                    }
                };
                let hi = if self.eat(TokKind::DotDot) {
                    let htxt = self.cur_text();
                    end = self.expect(TokKind::CharLit, "pat.exhaustiveness")?;
                    let v = match parse_char_literal(htxt) {
                        Ok(v) => v as i128,
                        Err(msg) => {
                            self.diags.error(end, "lex.lit.char", msg);
                            0
                        }
                    };
                    Some(v)
                } else {
                    None
                };
                let kind = if hi.is_none() {
                    PatKind::Int(lo as i64)
                } else {
                    let idx = self.arena.pat_int_ranges.len() as u32;
                    self.arena.pat_int_ranges.push((lo, hi));
                    PatKind::IntRange(idx)
                };
                Some(self.arena.alloc_pat(kind, start.merge(end)))
            }
            TokKind::ByteLit => {
                let txt = self.cur_text();
                let mut end = self.bump().1;
                let lo = match parse_byte_literal(txt) {
                    Ok(v) => v as i128,
                    Err(msg) => {
                        self.diags.error(end, "lex.lit.byte", msg);
                        0
                    }
                };
                let hi = if self.eat(TokKind::DotDot) {
                    let htxt = self.cur_text();
                    end = self.expect(TokKind::ByteLit, "pat.exhaustiveness")?;
                    let v = match parse_byte_literal(htxt) {
                        Ok(v) => v as i128,
                        Err(msg) => {
                            self.diags.error(end, "lex.lit.byte", msg);
                            0
                        }
                    };
                    Some(v)
                } else {
                    None
                };
                let kind = if hi.is_none() && (i64::MIN as i128..=i64::MAX as i128).contains(&lo) {
                    PatKind::Int(lo as i64)
                } else {
                    let idx = self.arena.pat_int_ranges.len() as u32;
                    self.arena.pat_int_ranges.push((lo, hi));
                    PatKind::IntRange(idx)
                };
                Some(self.arena.alloc_pat(kind, start.merge(end)))
            }
            TokKind::IntLit | TokKind::Minus => {
                let neg = self.eat(TokKind::Minus);
                let txt = self.cur_text();
                let mut end = self.expect(TokKind::IntLit, "pat.exhaustiveness")?;
                let mut lo = parse_int_literal(txt).unwrap_or(0);
                if neg {
                    lo = -lo;
                }
                let hi = if self.eat(TokKind::DotDot) {
                    let hneg = self.eat(TokKind::Minus);
                    let htxt = self.cur_text();
                    end = self.expect(TokKind::IntLit, "pat.exhaustiveness")?;
                    let mut v = parse_int_literal(htxt).unwrap_or(0);
                    if hneg {
                        v = -v;
                    }
                    Some(v)
                } else {
                    None
                };
                let kind = if hi.is_none() && (i64::MIN as i128..=i64::MAX as i128).contains(&lo) {
                    PatKind::Int(lo as i64)
                } else {
                    let idx = self.arena.pat_int_ranges.len() as u32;
                    self.arena.pat_int_ranges.push((lo, hi));
                    PatKind::IntRange(idx)
                };
                Some(self.arena.alloc_pat(kind, start.merge(end)))
            }
            TokKind::LParen => {
                self.bump();
                let mark = self.scratch.pat_buf.len();
                let mut had_comma = false;
                while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                    let Some(p) = self.parse_pat() else {
                        self.scratch.pat_buf.truncate(mark);
                        return None;
                    };
                    self.scratch.pat_buf.push(p);
                    if self.eat(TokKind::Comma) {
                        had_comma = true;
                    } else {
                        break;
                    }
                }
                let Some(rp) = self.expect(TokKind::RParen, "pat.exhaustiveness") else {
                    self.scratch.pat_buf.truncate(mark);
                    return None;
                };
                let count = self.scratch.pat_buf.len() - mark;
                if count == 1 && !had_comma {
                    let inner = self.scratch.pat_buf[mark];
                    self.scratch.pat_buf.truncate(mark);
                    return Some(inner);
                }
                let range = self.arena.push_pat_ids(&self.scratch.pat_buf[mark..]);
                self.scratch.pat_buf.truncate(mark);
                Some(self.arena.alloc_pat(PatKind::Tuple(range), start.merge(rp)))
            }
            TokKind::Ident => {
                let (first, mut end) = self.expect_ident("pat.exhaustiveness")?;
                let second = if self.eat(TokKind::Dot) {
                    let (s, sp) = self.expect_ident("pat.exhaustiveness")?;
                    end = sp;
                    Some(s)
                } else {
                    None
                };
                if self.eat(TokKind::LParen) {
                    let mark = self.scratch.pat_buf.len();
                    while self.peek() != TokKind::RParen && self.peek() != TokKind::Eof {
                        let Some(p) = self.parse_pat() else {
                            self.scratch.pat_buf.truncate(mark);
                            return None;
                        };
                        self.scratch.pat_buf.push(p);
                        if !self.eat(TokKind::Comma) {
                            break;
                        }
                    }
                    let Some(rp) = self.expect(TokKind::RParen, "pat.exhaustiveness") else {
                        self.scratch.pat_buf.truncate(mark);
                        return None;
                    };
                    end = rp;
                    let range = self.arena.push_pat_ids(&self.scratch.pat_buf[mark..]);
                    self.scratch.pat_buf.truncate(mark);
                    let cidx = self.arena.pat_calls.len() as u32;
                    self.arena.pat_calls.push((first, second, range));
                    Some(
                        self.arena
                            .alloc_pat(PatKind::Call(cidx), start.merge(end)),
                    )
                } else if let Some(v) = second {
                    Some(
                        self.arena
                            .alloc_pat(PatKind::Qualified(first, v), start.merge(end)),
                    )
                } else {
                    Some(self.arena.alloc_pat(PatKind::Ident(first), start))
                }
            }
            _ => {
                let found = describe_found(self.peek(), self.cur_text());
                self.diags.emit(
                    Diagnostic::error(start, format!("unexpected {found} in pattern"))
                        .with_rule("pat.exhaustiveness")
                        .with_primary_label("expected pattern"),
                );
                None
            }
        }
    }
}

/// Precedence table directly matching `spec/05_expressions_and_statements.typ`:
/// Level 13: `or`, `or:` (bp 1)
/// Level 12: `||` (bp 3, 4)
/// Level 11: `&&` (bp 5, 6)
/// Level 10: `== != < <= > >=`, `is Pat` (bp 7, 8)
/// Level 9:  `..` (bp 9, 10)
/// Level 8:  `|` (bp 11, 12)
/// Level 7:  `^` (bp 13, 14)
/// Level 6:  `&` (bp 15, 16)
/// Level 5:  `<< >>` (bp 17, 18)
/// Level 4:  `+ -` (bp 19, 20)
/// Level 3:  `* / %` (bp 21, 22)
/// Level 2:  Unary prefix `- ! ~` (PREFIX_BP = 23)
/// Level 1:  Postfix `() . [] ? as`
const PREFIX_BP: u8 = 23;

#[inline]
fn tok_to_assign_op(k: TokKind) -> Option<AssignOp> {
    Some(match k {
        TokKind::Eq => AssignOp::Assign,
        TokKind::PlusEq => AssignOp::AddAssign,
        TokKind::MinusEq => AssignOp::SubAssign,
        TokKind::StarEq => AssignOp::MulAssign,
        TokKind::SlashEq => AssignOp::DivAssign,
        TokKind::PercentEq => AssignOp::RemAssign,
        TokKind::PlusEqPercent => AssignOp::WrappingAddAssign,
        TokKind::MinusEqPercent => AssignOp::WrappingSubAssign,
        TokKind::StarEqPercent => AssignOp::WrappingMulAssign,
        TokKind::PlusEqPipe => AssignOp::SaturatingAddAssign,
        TokKind::MinusEqPipe => AssignOp::SaturatingSubAssign,
        TokKind::StarEqPipe => AssignOp::SaturatingMulAssign,
        TokKind::AmpEq => AssignOp::BitAndAssign,
        TokKind::PipeEq => AssignOp::BitOrAssign,
        TokKind::CaretEq => AssignOp::BitXorAssign,
        TokKind::ShlEq => AssignOp::ShlAssign,
        TokKind::ShrEq => AssignOp::ShrAssign,
        _ => return None,
    })
}

#[inline]
fn tok_to_attr_op(k: TokKind) -> Option<AttrOp> {
    Some(match k {
        TokKind::Plus => AttrOp::Add,
        TokKind::Minus => AttrOp::Sub,
        TokKind::Star => AttrOp::Mul,
        TokKind::Slash => AttrOp::Div,
        TokKind::Percent => AttrOp::Rem,
        TokKind::PlusPercent => AttrOp::WrappingAdd,
        TokKind::MinusPercent => AttrOp::WrappingSub,
        TokKind::StarPercent => AttrOp::WrappingMul,
        TokKind::PlusPipe => AttrOp::SaturatingAdd,
        TokKind::MinusPipe => AttrOp::SaturatingSub,
        TokKind::StarPipe => AttrOp::SaturatingMul,
        TokKind::Amp => AttrOp::BitAnd,
        TokKind::Pipe => AttrOp::BitOr,
        TokKind::Caret => AttrOp::BitXor,
        TokKind::Tilde => AttrOp::BitNot,
        TokKind::Shl => AttrOp::Shl,
        TokKind::Shr => AttrOp::Shr,
        TokKind::EqEq => AttrOp::Eq,
        TokKind::BangEq => AttrOp::Ne,
        TokKind::Lt => AttrOp::Lt,
        TokKind::LtEq => AttrOp::Le,
        TokKind::Gt => AttrOp::Gt,
        TokKind::GtEq => AttrOp::Ge,
        _ => return None,
    })
}

#[inline]
fn infix_bp(k: TokKind) -> Option<(BinOp, u8, u8)> {
    Some(match k {
        TokKind::OrOr => (BinOp::Or, 3, 4),
        TokKind::AndAnd => (BinOp::And, 5, 6),
        TokKind::EqEq => (BinOp::Eq, 7, 8),
        TokKind::BangEq => (BinOp::Ne, 7, 8),
        TokKind::Lt => (BinOp::Lt, 7, 8),
        TokKind::LtEq => (BinOp::Le, 7, 8),
        TokKind::Gt => (BinOp::Gt, 7, 8),
        TokKind::GtEq => (BinOp::Ge, 7, 8),
        TokKind::DotDot => (BinOp::Range, 9, 10),
        TokKind::Pipe => (BinOp::BitOr, 11, 12),
        TokKind::Caret => (BinOp::BitXor, 13, 14),
        TokKind::Amp => (BinOp::BitAnd, 15, 16),
        TokKind::Shl => (BinOp::Shl, 17, 18),
        TokKind::Shr => (BinOp::Shr, 17, 18),
        TokKind::Plus => (BinOp::Add, 19, 20),
        TokKind::Minus => (BinOp::Sub, 19, 20),
        TokKind::PlusPercent => (BinOp::WrappingAdd, 19, 20),
        TokKind::MinusPercent => (BinOp::WrappingSub, 19, 20),
        TokKind::PlusPipe => (BinOp::SaturatingAdd, 19, 20),
        TokKind::MinusPipe => (BinOp::SaturatingSub, 19, 20),
        TokKind::Star => (BinOp::Mul, 21, 22),
        TokKind::Slash => (BinOp::Div, 21, 22),
        TokKind::Percent => (BinOp::Rem, 21, 22),
        TokKind::StarPercent => (BinOp::WrappingMul, 21, 22),
        TokKind::StarPipe => (BinOp::SaturatingMul, 21, 22),
        _ => return None,
    })
}

fn parse_char_literal(txt: &str) -> Result<u32, &'static str> {
    let Some(inner) = txt.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')) else {
        // Lexer already reported "unterminated character literal".
        return Ok(0);
    };
    let b = inner.as_bytes();
    if b.is_empty() {
        return Err("empty character literal");
    }
    if b[0] == b'\\' {
        if b.len() < 2 {
            return Err("invalid escape sequence in character literal");
        }
        return match parse_string_escape(b, 0) {
            StringEscape::Char { len, ch } if len == b.len() => Ok(ch as u32),
            StringEscape::Char { .. } => {
                Err("character literal must contain a single Unicode scalar value")
            }
            StringEscape::Error { msg, .. } => Err(msg),
            StringEscape::Percent | StringEscape::Unknown { .. } => {
                Err("invalid escape sequence in character literal")
            }
        };
    }
    let mut chars = inner.chars();
    match (chars.next(), chars.next()) {
        (Some(c), None) => Ok(c as u32),
        _ => Err("character literal must contain a single Unicode scalar value"),
    }
}

fn parse_byte_literal(txt: &str) -> Result<u8, &'static str> {
    let Some(inner) = txt.strip_prefix("b'").and_then(|s| s.strip_suffix('\'')) else {
        // Lexer already reported "unterminated byte literal".
        return Ok(0);
    };
    let b = inner.as_bytes();
    if b.is_empty() {
        return Err("empty byte literal");
    }
    if b[0] == b'\\' {
        return match b {
            [b'\\', b'n'] => Ok(b'\n'),
            [b'\\', b'r'] => Ok(b'\r'),
            [b'\\', b't'] => Ok(b'\t'),
            [b'\\', b'0'] => Ok(0),
            [b'\\', b'\\'] => Ok(b'\\'),
            [b'\\', b'\''] => Ok(b'\''),
            [b'\\', b'"'] => Ok(b'"'),
            [b'\\', b'x', _, _] => u8::from_str_radix(&inner[2..4], 16)
                .map_err(|_| "invalid hex escape in byte literal"),
            _ => Err("invalid escape sequence in byte literal"),
        };
    }
    if b.len() == 1 && b[0] < 128 {
        Ok(b[0])
    } else {
        Err("byte literal must be a single ASCII character")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pass1_scans_decls_and_captures_lazy_body_bytes() {
        let src = r#"
@repr(c)
struct Vec2:
    x: f32 = 0.0
    y: f32 = 0.0

fn fib(n: i32) -> i32:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
"#;
        let mut interner = Interner::new();
        let mut diags = DiagBag::new();
        let items = scan_top_level(src, 0, src.len(), FileId(0), &mut interner, &mut diags);
        assert!(!diags.has_errors(), "{:?}", diags.items());
        assert_eq!(items.len(), 2);

        let TopItem::Callable(fib) = &items[1] else {
            panic!("expected fn");
        };
        assert_eq!(interner.resolve(fib.name), "fib");
        assert_eq!(fib.params.len(), 1);

        let mut toks = Tokens::new();
        let mut arena = AstArena::new();
        let body = parse_body(
            src,
            fib.body_span,
            &mut toks,
            &mut arena,
            &mut interner,
            &mut diags,
        );
        assert!(!diags.has_errors(), "{:?}", diags.items());
        assert_eq!(body.stmts.len, 2);
    }

    #[test]
    fn rejects_default_fn_params_per_spec() {
        let src = "fn bad(x: i32 = 5) -> i32:\n    return x\n";
        let mut interner = Interner::new();
        let mut diags = DiagBag::new();
        let _ = scan_top_level(src, 0, src.len(), FileId(0), &mut interner, &mut diags);
        assert!(diags.has_rule("items.fn.no-default-params"));
    }
}
