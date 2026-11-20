use crate::ast::*;
use crate::diagnostic::{Diagnostic, in_sync_set, SYNC_DECL, SYNC_STMT};
use crate::token::{Token, TokenKind};

#[inline(always)]
fn parse_int_bytes(bytes: &[u8]) -> i128 {
    let mut val: i128 = 0;
    let mut neg = false;
    let mut i = 0;
    if i < bytes.len() && bytes[i] == b'-' {
        neg = true;
        i += 1;
    }
    if i + 2 <= bytes.len() && bytes[i] == b'0' && (bytes[i + 1] == b'x' || bytes[i + 1] == b'X') {
        i += 2;
        while i < bytes.len() {
            let b = bytes[i];
            i += 1;
            let digit = match b {
                b'0'..=b'9' => (b - b'0') as i128,
                b'a'..=b'f' => (b - b'a' + 10) as i128,
                b'A'..=b'F' => (b - b'A' + 10) as i128,
                b'_' => continue,
                _ => break,
            };
            val = (val << 4) | digit;
        }
    } else {
        while i < bytes.len() {
            let b = bytes[i];
            i += 1;
            if b >= b'0' && b <= b'9' {
                val = val * 10 + (b - b'0') as i128;
            }
        }
    }
    if neg { -val } else { val }
}

#[derive(Default)]
pub struct ParserScratch {
    pub scratch_decls: Vec<DeclId>,
    pub scratch_stmts: Vec<StmtId>,
    pub scratch_exprs: Vec<ExprId>,
    pub scratch_params: Vec<Param>,
    pub scratch_set_params: Vec<SetParam>,
    pub scratch_named_args: Vec<NamedArg>,
    pub scratch_types: Vec<TypeId>,
    pub scratch_patterns: Vec<PatternId>,
    pub scratch_spans: Vec<(u32, u32)>,
    pub scratch_variants: Vec<EnumVariant>,
    pub scratch_flag_variants: Vec<FlagVariant>,
    pub scratch_match_arms: Vec<MatchArm>,
    pub scratch_proto_slots: Vec<ProtoSlot>,
    pub scratch_bind_mappings: Vec<BindMapping>,
    pub scratch_table_fields: Vec<TableField>,
    pub scratch_multi_targets: Vec<MultiTarget>,
    pub scratch_diagnostics: Vec<Diagnostic>,
}

impl ParserScratch {
    pub fn new() -> Self {
        Self {
            scratch_decls: Vec::with_capacity(64),
            scratch_stmts: Vec::new(),
            scratch_exprs: Vec::new(),
            scratch_params: Vec::new(),
            scratch_set_params: Vec::new(),
            scratch_named_args: Vec::new(),
            scratch_types: Vec::new(),
            scratch_patterns: Vec::new(),
            scratch_spans: Vec::new(),
            scratch_variants: Vec::new(),
            scratch_flag_variants: Vec::new(),
            scratch_match_arms: Vec::new(),
            scratch_proto_slots: Vec::new(),
            scratch_bind_mappings: Vec::new(),
            scratch_table_fields: Vec::new(),
            scratch_multi_targets: Vec::new(),
            scratch_diagnostics: Vec::new(),
        }
    }
}

pub struct Parser<'a> {
    tokens: &'a [Token],
    src: &'a str,
    pos: usize,
    pub lazy_bodies: bool,
    pub base_token_offset: u32,
    pub diagnostics: Vec<Diagnostic>,
    scratch_decls: Vec<DeclId>,
    scratch_stmts: Vec<StmtId>,
    scratch_exprs: Vec<ExprId>,
    scratch_params: Vec<Param>,
    scratch_set_params: Vec<SetParam>,
    scratch_named_args: Vec<NamedArg>,
    scratch_types: Vec<TypeId>,
    scratch_patterns: Vec<PatternId>,
    scratch_spans: Vec<(u32, u32)>,
    scratch_variants: Vec<EnumVariant>,
    scratch_flag_variants: Vec<FlagVariant>,
    scratch_match_arms: Vec<MatchArm>,
    scratch_proto_slots: Vec<ProtoSlot>,
    scratch_bind_mappings: Vec<BindMapping>,
    scratch_table_fields: Vec<TableField>,
    scratch_multi_targets: Vec<MultiTarget>,
}

impl<'a> Parser<'a> {
    pub fn new(tokens: &'a [Token], src: &'a str) -> Self {
        Self::new_with_scratch(tokens, src, ParserScratch::new())
    }

    pub fn new_with_scratch(tokens: &'a [Token], src: &'a str, scratch: ParserScratch) -> Self {
        Self {
            tokens,
            src,
            pos: 0,
            lazy_bodies: false,
            base_token_offset: 0,
            diagnostics: scratch.scratch_diagnostics,
            scratch_decls: scratch.scratch_decls,
            scratch_stmts: scratch.scratch_stmts,
            scratch_exprs: scratch.scratch_exprs,
            scratch_params: scratch.scratch_params,
            scratch_set_params: scratch.scratch_set_params,
            scratch_named_args: scratch.scratch_named_args,
            scratch_types: scratch.scratch_types,
            scratch_patterns: scratch.scratch_patterns,
            scratch_spans: scratch.scratch_spans,
            scratch_variants: scratch.scratch_variants,
            scratch_flag_variants: scratch.scratch_flag_variants,
            scratch_match_arms: scratch.scratch_match_arms,
            scratch_proto_slots: scratch.scratch_proto_slots,
            scratch_bind_mappings: scratch.scratch_bind_mappings,
            scratch_table_fields: scratch.scratch_table_fields,
            scratch_multi_targets: scratch.scratch_multi_targets,
        }
    }

    pub fn with_lazy_bodies(mut self, lazy: bool) -> Self {
        self.lazy_bodies = lazy;
        self
    }

    pub fn with_base_token_offset(mut self, offset: u32) -> Self {
        self.base_token_offset = offset;
        self
    }

    pub fn with_pos(mut self, pos: usize) -> Self {
        self.pos = pos;
        self
    }

    pub fn reset(&mut self, tokens: &'a [Token], src: &'a str) {
        self.tokens = tokens;
        self.src = src;
        self.pos = 0;
        self.diagnostics.clear();
        self.scratch_decls.clear();
        self.scratch_stmts.clear();
        self.scratch_exprs.clear();
        self.scratch_params.clear();
        self.scratch_set_params.clear();
        self.scratch_named_args.clear();
        self.scratch_types.clear();
        self.scratch_patterns.clear();
        self.scratch_spans.clear();
        self.scratch_variants.clear();
        self.scratch_flag_variants.clear();
        self.scratch_match_arms.clear();
        self.scratch_proto_slots.clear();
        self.scratch_bind_mappings.clear();
        self.scratch_table_fields.clear();
        self.scratch_multi_targets.clear();
    }

    pub fn take_scratch(mut self) -> ParserScratch {
        ParserScratch {
            scratch_decls: std::mem::take(&mut self.scratch_decls),
            scratch_stmts: std::mem::take(&mut self.scratch_stmts),
            scratch_exprs: std::mem::take(&mut self.scratch_exprs),
            scratch_params: std::mem::take(&mut self.scratch_params),
            scratch_set_params: std::mem::take(&mut self.scratch_set_params),
            scratch_named_args: std::mem::take(&mut self.scratch_named_args),
            scratch_types: std::mem::take(&mut self.scratch_types),
            scratch_patterns: std::mem::take(&mut self.scratch_patterns),
            scratch_spans: std::mem::take(&mut self.scratch_spans),
            scratch_variants: std::mem::take(&mut self.scratch_variants),
            scratch_flag_variants: std::mem::take(&mut self.scratch_flag_variants),
            scratch_match_arms: std::mem::take(&mut self.scratch_match_arms),
            scratch_proto_slots: std::mem::take(&mut self.scratch_proto_slots),
            scratch_bind_mappings: std::mem::take(&mut self.scratch_bind_mappings),
            scratch_table_fields: std::mem::take(&mut self.scratch_table_fields),
            scratch_multi_targets: std::mem::take(&mut self.scratch_multi_targets),
            scratch_diagnostics: std::mem::take(&mut self.diagnostics),
        }
    }

    #[inline(always)]
    pub fn token_str(&self, idx: usize) -> &str {
        self.tokens[idx].as_str(self.src)
    }

    pub fn parse_program(&mut self, arena: &mut AstArena) -> List<DeclId> {
        let start = self.scratch_decls.len();
        while !self.is_at_end() {
            let prev_pos = self.pos;
            self.skip_newlines();
            if self.is_at_end() {
                break;
            }
            if let Some(decl) = self.parse_decl(arena) {
                self.scratch_decls.push(decl);
            } else {
                let tok_str = self.token_str(self.pos);
                self.cold_error(format!("Unexpected token '{}' at file scope", tok_str));
                self.advance();
                while !self.is_at_end() && !in_sync_set(SYNC_DECL, self.peek()) {
                    self.advance();
                }
            }
            if self.pos == prev_pos {
                self.advance();
            }
        }
        let list = arena.alloc_decl_slice(&self.scratch_decls[start..]);
        self.scratch_decls.truncate(start);
        list
    }

    fn peek(&self) -> TokenKind {
        if self.pos < self.tokens.len() {
            self.tokens[self.pos].kind()
        } else {
            TokenKind::Eof
        }
    }

    fn span(&self) -> (u32, u32) {
        if self.pos < self.tokens.len() {
            self.tokens[self.pos].span()
        } else {
            (0, 0)
        }
    }

    fn advance(&mut self) {
        if self.pos < self.tokens.len() {
            self.pos += 1;
        }
    }

    fn match_kind(&mut self, kind: TokenKind) -> bool {
        if self.peek() == kind {
            self.advance();
            true
        } else {
            false
        }
    }

    #[cold]
    #[inline(never)]
    pub fn cold_error(&mut self, msg: impl Into<String>) {
        let span = self.span();
        self.diagnostics.push(Diagnostic::error(msg, span));
    }

    #[cold]
    #[inline(never)]
    fn cold_expect_error(&mut self, expected: TokenKind) {
        let actual = self.peek();
        let span = self.span();
        self.diagnostics.push(Diagnostic::error(
            format!("Expected {:?}, found {:?}", expected, actual),
            span,
        ));
    }

    #[inline(always)]
    fn expect(&mut self, kind: TokenKind) -> bool {
        if self.peek() == kind {
            self.advance();
            true
        } else {
            self.cold_expect_error(kind);
            false
        }
    }

    #[inline(always)]
    fn expect_member_name(&mut self) -> bool {
        let k = self.peek();
        if k == TokenKind::Ident || (k as u8) <= (TokenKind::Flags as u8) {
            self.advance();
            true
        } else {
            self.cold_expect_error(TokenKind::Ident);
            false
        }
    }

    #[cold]
    #[inline(never)]
    fn skip_until(&mut self, mask: u128) {
        while !self.is_at_end() && !in_sync_set(mask, self.peek()) {
            self.advance();
        }
    }

    fn skip_newlines(&mut self) {
        while self.peek() == TokenKind::Newline {
            self.advance();
        }
    }

    fn parse_decl(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        match self.peek() {
            TokenKind::At => self.parse_at_decl(arena),
            TokenKind::Use => self.parse_use(arena),
            TokenKind::Const => self.parse_const_decl(arena),
            TokenKind::Struct => self.parse_struct(arena, false),
            TokenKind::Enum => self.parse_enum(arena),
            TokenKind::Flags => self.parse_flags(arena),
            TokenKind::Fn => self.parse_fn(arena),
            TokenKind::Table => self.parse_table(arena),
            TokenKind::Sys => self.parse_sys(arena),
            TokenKind::View => self.parse_view(arena),
            TokenKind::Proto => self.parse_proto(arena),
            TokenKind::Bind => self.parse_bind(arena),
            TokenKind::Pipeline => self.parse_pipeline(arena),
            _ => None,
        }
    }

    fn parse_use(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let start = self.span().0;
        let mut len = self.span().1;
        while !self.is_at_end() && self.peek() != TokenKind::Newline {
            let t = self.tokens[self.pos];
            len = t.start() + t.len() - start;
            self.advance();
        }
        Some(arena.alloc_decl(DeclKind::Use((start, len))))
    }

    fn parse_const_decl(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        if !self.expect_member_name() {
            return None;
        }
        let mut ty = None;
        if self.match_kind(TokenKind::Colon) {
            ty = self.parse_type(arena);
        }
        if !self.expect(TokenKind::Eq) {
            return None;
        }
        let value = self.parse_expr(arena, 0)?;
        Some(arena.alloc_decl(DeclKind::Const {
            name: name_span,
            ty,
            value,
        }))
    }

    fn parse_at_decl(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        if !self.expect(TokenKind::Ident) {
            return None;
        }
        let tag = self.tokens[self.pos - 1].as_str(self.src);
        if tag == "simd" {
            self.skip_newlines();
            if self.peek() == TokenKind::Struct {
                self.parse_struct(arena, true)
            } else {
                self.cold_error("Expected 'struct' after '@simd'");
                None
            }
        } else {
            self.cold_error(format!("Unknown attribute '@{}'", tag));
            None
        }
    }

    fn parse_struct(&mut self, arena: &mut AstArena, is_simd: bool) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let start = self.scratch_params.len();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }

                let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
                let is_mut = self.match_kind(TokenKind::Mut);
                let is_own = self.match_kind(TokenKind::Own);
                let fname_span = self.span();
                if self.expect_member_name() {
                    self.expect(TokenKind::Colon);
                    let ty = self.parse_type(arena)?;
                    let mut default_val = None;
                    if self.match_kind(TokenKind::Eq) {
                        default_val = self.parse_expr(arena, 0);
                    }
                    self.scratch_params.push(Param {
                        is_ref,
                        is_mut,
                        is_own,
                        name: fname_span,
                        ty,
                        default_val,
                    });
                } else {
                    self.advance();
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        let fields = arena.alloc_param_slice(&self.scratch_params[start..]);
        self.scratch_params.truncate(start);
        Some(arena.alloc_decl(DeclKind::Struct {
            name: name_span,
            fields,
            is_simd,
        }))
    }

    fn parse_enum(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let start_variants = self.scratch_variants.len();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }

                let vname = self.span();
                if self.expect(TokenKind::Ident) {
                    let mut payload = None;
                    if self.match_kind(TokenKind::LParen) {
                        let start_types = self.scratch_types.len();
                        while !self.is_at_end() && self.peek() != TokenKind::RParen {
                            let iprev = self.pos;
                            if let Some(t) = self.parse_type(arena) {
                                self.scratch_types.push(t);
                            }
                            if !self.match_kind(TokenKind::Comma) {
                                break;
                            }
                            if self.pos == iprev {
                                self.advance();
                            }
                        }
                        self.expect(TokenKind::RParen);
                        let types = arena.alloc_type_slice(&self.scratch_types[start_types..]);
                        self.scratch_types.truncate(start_types);
                        payload = Some(types);
                    }
                    let mut value = None;
                    if self.match_kind(TokenKind::Eq) {
                        value = self.parse_expr(arena, 0);
                    }
                    self.scratch_variants.push(EnumVariant {
                        name: vname,
                        payload,
                        value,
                    });
                } else {
                    self.advance();
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        let variants = arena.alloc_variant_slice(&self.scratch_variants[start_variants..]);
        self.scratch_variants.truncate(start_variants);
        Some(arena.alloc_decl(DeclKind::Enum {
            name: name_span,
            variants,
        }))
    }

    fn parse_flags(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::Colon);
        let mut underlying_type = None;
        if self.peek() != TokenKind::Newline && self.peek() != TokenKind::Indent {
            if let Some(t) = self.parse_type(arena) {
                underlying_type = Some(t);
                self.expect(TokenKind::Colon);
            }
        }
        self.skip_newlines();

        let start_variants = self.scratch_flag_variants.len();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }

                let vname = self.span();
                if self.expect(TokenKind::Ident) {
                    let mut value = None;
                    if self.match_kind(TokenKind::Eq) {
                        value = self.parse_expr(arena, 0);
                    }
                    self.scratch_flag_variants.push(FlagVariant {
                        name: vname,
                        value,
                    });
                } else {
                    self.advance();
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        let variants = arena.alloc_flag_variant_slice(&self.scratch_flag_variants[start_variants..]);
        self.scratch_flag_variants.truncate(start_variants);
        Some(arena.alloc_decl(DeclKind::Flags {
            name: name_span,
            underlying_type,
            variants,
        }))
    }

    fn parse_paren_struct_overrides(&mut self, arena: &mut AstArena) -> List<NamedArg> {
        let start = self.scratch_named_args.len();
        while !self.is_at_end() && self.peek() != TokenKind::RParen {
            self.skip_newlines();
            if self.peek() == TokenKind::RParen {
                break;
            }
            let fname_span = self.span();
            if self.expect(TokenKind::Ident) {
                self.expect(TokenKind::Eq);
                if let Some(val) = self.parse_expr(arena, 0) {
                    self.scratch_named_args.push(NamedArg {
                        name: fname_span,
                        value: val,
                    });
                }
            } else {
                self.advance();
            }
            self.skip_newlines();
            if !self.match_kind(TokenKind::Comma) {
                break;
            }
        }
        self.expect(TokenKind::RParen);
        let overrides = arena.alloc_named_arg_slice(&self.scratch_named_args[start..]);
        self.scratch_named_args.truncate(start);
        overrides
    }

    fn parse_struct_overrides(&mut self, arena: &mut AstArena) -> List<NamedArg> {
        let start_overrides = self.scratch_named_args.len();
        self.skip_newlines();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                let fname_span = self.span();
                if self.expect(TokenKind::Ident) {
                    self.expect(TokenKind::Eq);
                    if let Some(val) = self.parse_expr(arena, 0) {
                        self.scratch_named_args.push(NamedArg {
                            name: fname_span,
                            value: val,
                        });
                    }
                } else {
                    self.advance();
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        let overrides = arena.alloc_named_arg_slice(&self.scratch_named_args[start_overrides..]);
        self.scratch_named_args.truncate(start_overrides);
        overrides
    }

    fn parse_single_set_item(&mut self, arena: &mut AstArena) {
        let name_span = self.span();
        if !self.expect(TokenKind::Ident) {
            return;
        }

        // Case A: Single line without colon, e.g.:
        // set LayoutProps
        // set LayoutProps as props
        if self.peek() == TokenKind::As || self.peek() == TokenKind::Newline || self.is_at_end() {
            let alias = if self.match_kind(TokenKind::As) {
                let alias_span = self.span();
                if self.expect(TokenKind::Ident) {
                    Some(alias_span)
                } else {
                    None
                }
            } else {
                None
            };
            self.scratch_set_params.push(SetParam::StructSpread {
                name: name_span,
                overrides: List::empty(),
                alias,
            });
            return;
        }

        // Case B: Inline paren overrides, e.g.:
        // set LayoutProps(width = 320.0, height = 400.0)
        // set LayoutProps(width = 320.0, height = 400.0) as props
        if self.match_kind(TokenKind::LParen) {
            let overrides = self.parse_paren_struct_overrides(arena);
            let alias = if self.match_kind(TokenKind::As) {
                let alias_span = self.span();
                if self.expect(TokenKind::Ident) {
                    Some(alias_span)
                } else {
                    None
                }
            } else {
                None
            };
            self.scratch_set_params.push(SetParam::StructSpread {
                name: name_span,
                overrides,
                alias,
            });
            return;
        }

        let block_alias = if self.match_kind(TokenKind::As) {
            let alias_span = self.span();
            if self.expect(TokenKind::Ident) {
                Some(alias_span)
            } else {
                None
            }
        } else {
            None
        };

        if !self.expect(TokenKind::Colon) {
            return;
        }

        // Case C: Struct with block overrides, e.g.:
        // set LayoutProps:
        //     width = 320.0
        if self.peek() == TokenKind::Newline || self.peek() == TokenKind::Indent {
            let overrides = self.parse_struct_overrides(arena);
            self.scratch_set_params.push(SetParam::StructSpread {
                name: name_span,
                overrides,
                alias: block_alias,
            });
            return;
        }

        // Case D: Standard field setter, e.g.:
        // set width: i32 = 80
        if let Some(ty) = self.parse_type(arena) {
            self.expect(TokenKind::Eq);
            if let Some(default_val) = self.parse_expr(arena, 0) {
                self.scratch_set_params.push(SetParam::Field {
                    name: name_span,
                    ty,
                    default_val,
                });
            }
        }
    }

    fn parse_single_or_struct_set(&mut self, arena: &mut AstArena) {
        if self.peek() == TokenKind::Colon {
            self.parse_set_block_items(arena);
        } else {
            self.parse_single_set_item(arena);
        }
    }

    fn parse_set_block_items(&mut self, arena: &mut AstArena) {
        self.expect(TokenKind::Colon);
        self.skip_newlines();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                self.parse_single_set_item(arena);
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
    }

    fn parse_fn(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let first_span = self.span();
        self.expect(TokenKind::Ident);
        let (owner_type, name_span) = if self.match_kind(TokenKind::Dot) {
            let member_span = self.span();
            self.expect_member_name();
            (Some(first_span), member_span)
        } else {
            (None, first_span)
        };
        self.expect(TokenKind::LParen);

        let start_params = self.scratch_params.len();
        while !self.is_at_end() && self.peek() != TokenKind::RParen {
            let prev_pos = self.pos;
            let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
            let is_mut = self.match_kind(TokenKind::Mut);
            let is_own = self.match_kind(TokenKind::Own);
            let pname = self.span();
            if self.expect_member_name() {
                self.expect(TokenKind::Colon);
                if let Some(ty) = self.parse_type(arena) {
                    self.scratch_params.push(Param {
                        is_ref,
                        is_mut,
                        is_own,
                        name: pname,
                        ty,
                        default_val: None,
                    });
                }
            }
            if !self.match_kind(TokenKind::Comma) {
                break;
            }
            if self.pos == prev_pos {
                self.advance();
            }
        }
        self.expect(TokenKind::RParen);

        let start_ret = self.scratch_types.len();
        if self.match_kind(TokenKind::Arrow) {
            if self.match_kind(TokenKind::LParen) {
                while !self.is_at_end() && self.peek() != TokenKind::RParen {
                    let prev_pos = self.pos;
                    if let Some(rty) = self.parse_type(arena) {
                        self.scratch_types.push(rty);
                    }
                    if !self.match_kind(TokenKind::Comma) {
                        break;
                    }
                    if self.pos == prev_pos {
                        self.advance();
                    }
                }
                self.expect(TokenKind::RParen);
            } else if let Some(rty) = self.parse_type(arena) {
                self.scratch_types.push(rty);
            } else {
                self.cold_error("Expected return type after '->'");
            }
        }
        let return_types = arena.alloc_type_slice(&self.scratch_types[start_ret..]);
        self.scratch_types.truncate(start_ret);

        let mut from_source = None;
        if self.match_kind(TokenKind::From) {
            from_source = Some(self.span());
            self.expect(TokenKind::Ident);
        }

        let start_set = self.scratch_set_params.len();
        if self.match_kind(TokenKind::Set) {
            self.parse_single_or_struct_set(arena);
        }

        self.skip_newlines();
        if !self.expect(TokenKind::Colon) {
            self.skip_until(SYNC_DECL | SYNC_STMT);
            return None;
        }
        self.skip_newlines();

        let body = if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                if self.match_kind(TokenKind::Set) {
                    self.parse_single_or_struct_set(arena);
                    self.skip_newlines();
                } else {
                    break;
                }
            }

            if self.lazy_bodies {
                self.skip_indented_rest()
            } else {
                let start_stmts = self.scratch_stmts.len();
                while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                    let prev_pos = self.pos;
                    self.skip_newlines();
                    if self.peek() == TokenKind::Dedent {
                        break;
                    }
                    if let Some(stmt) = self.parse_stmt(arena) {
                        self.scratch_stmts.push(stmt);
                    }
                    self.skip_newlines();
                    if self.pos == prev_pos {
                        self.advance();
                    }
                }
                self.match_kind(TokenKind::Dedent);
                let list = arena.alloc_stmt_slice(&self.scratch_stmts[start_stmts..]);
                self.scratch_stmts.truncate(start_stmts);
                FunctionBody::Parsed(list)
            }
        } else {
            FunctionBody::Parsed(List::empty())
        };

        let params = arena.alloc_param_slice(&self.scratch_params[start_params..]);
        self.scratch_params.truncate(start_params);
        let set_params = arena.alloc_set_param_slice(&self.scratch_set_params[start_set..]);
        self.scratch_set_params.truncate(start_set);
        Some(arena.alloc_decl(DeclKind::Function {
            owner_type,
            name: name_span,
            params,
            return_types,
            from_source,
            set_params,
            body,
        }))
    }

    fn parse_table(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        let mut cap = None;
        if self.match_kind(TokenKind::LParen) {
            if self.peek() == TokenKind::Ident {
                let cap_ident = self.token_str(self.pos);
                if cap_ident == "cap" {
                    self.advance();
                    self.expect(TokenKind::Eq);
                    if self.peek() == TokenKind::IntLit {
                        let t = self.tokens[self.pos];
                        let start = t.start() as usize;
                        let len = t.len() as usize;
                        self.advance();
                        let bytes = &self.src.as_bytes()[start..start + len];
                        cap = Some(parse_int_bytes(bytes) as u64);
                    }
                }
            }
            self.expect(TokenKind::RParen);
        }
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let start_fields = self.scratch_table_fields.len();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                let fname_span = self.span();
                if self.expect_member_name() {
                    self.expect(TokenKind::Colon);
                    let ty = self.parse_type(arena)?;
                    let mut default_val = None;
                    if self.match_kind(TokenKind::Eq) {
                        default_val = self.parse_expr(arena, 0);
                    }
                    self.scratch_table_fields.push(TableField {
                        name: fname_span,
                        ty,
                        default_val,
                    });
                } else {
                    self.advance();
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        let fields = arena.alloc_table_field_slice(&self.scratch_table_fields[start_fields..]);
        self.scratch_table_fields.truncate(start_fields);
        Some(arena.alloc_decl(DeclKind::Table {
            name: name_span,
            cap,
            fields,
        }))
    }

    fn parse_sys(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::LParen);

        let start_params = self.scratch_params.len();
        while !self.is_at_end() && self.peek() != TokenKind::RParen {
            let prev_pos = self.pos;
            let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
            let is_mut = self.match_kind(TokenKind::Mut);
            let is_own = self.match_kind(TokenKind::Own);
            let pname = self.span();
            if self.expect_member_name() {
                self.expect(TokenKind::Colon);
                if let Some(ty) = self.parse_type(arena) {
                    self.scratch_params.push(Param {
                        is_ref,
                        is_mut,
                        is_own,
                        name: pname,
                        ty,
                        default_val: None,
                    });
                }
            }
            if !self.match_kind(TokenKind::Comma) {
                break;
            }
            if self.pos == prev_pos {
                self.advance();
            }
        }
        self.expect(TokenKind::RParen);
        self.expect(TokenKind::Colon);
        let body = if self.lazy_bodies {
            self.skip_block()
        } else {
            FunctionBody::Parsed(self.parse_block(arena))
        };
        let params = arena.alloc_param_slice(&self.scratch_params[start_params..]);
        self.scratch_params.truncate(start_params);
        Some(arena.alloc_decl(DeclKind::Sys {
            name: name_span,
            params,
            body,
        }))
    }

    fn parse_pipeline(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::LParen);

        let start_params = self.scratch_params.len();
        while !self.is_at_end() && self.peek() != TokenKind::RParen {
            let prev_pos = self.pos;
            let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
            let is_mut = self.match_kind(TokenKind::Mut);
            let is_own = self.match_kind(TokenKind::Own);
            let pname = self.span();
            if self.expect_member_name() {
                self.expect(TokenKind::Colon);
                if let Some(ty) = self.parse_type(arena) {
                    self.scratch_params.push(Param {
                        is_ref,
                        is_mut,
                        is_own,
                        name: pname,
                        ty,
                        default_val: None,
                    });
                }
            }
            if !self.match_kind(TokenKind::Comma) {
                break;
            }
            if self.pos == prev_pos {
                self.advance();
            }
        }
        self.expect(TokenKind::RParen);
        self.expect(TokenKind::Colon);
        let body = if self.lazy_bodies {
            self.skip_block()
        } else {
            FunctionBody::Parsed(self.parse_block(arena))
        };
        let params = arena.alloc_param_slice(&self.scratch_params[start_params..]);
        self.scratch_params.truncate(start_params);
        Some(arena.alloc_decl(DeclKind::Pipeline {
            name: name_span,
            params,
            body,
        }))
    }

    fn parse_view(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let start_fields = self.scratch_params.len();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                let fname_span = self.span();
                if self.expect_member_name() {
                    let mut end_span = fname_span;
                    while self.match_kind(TokenKind::Dot) {
                        let part_span = self.span();
                        if self.expect_member_name() {
                            end_span = part_span;
                        } else {
                            break;
                        }
                    }
                    let full_span = (
                        fname_span.0,
                        (end_span.0 + end_span.1) - fname_span.0,
                    );
                    self.expect(TokenKind::Colon);
                    let ty = self.parse_type(arena)?;
                    self.scratch_params.push(Param {
                        is_ref: false,
                        is_mut: false,
                        is_own: false,
                        name: full_span,
                        ty,
                        default_val: None,
                    });
                } else {
                    self.advance();
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        let fields = arena.alloc_param_slice(&self.scratch_params[start_fields..]);
        self.scratch_params.truncate(start_fields);
        Some(arena.alloc_decl(DeclKind::View {
            name: name_span,
            fields,
        }))
    }

    fn parse_proto(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let start_slots = self.scratch_proto_slots.len();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                let slot_name = self.span();
                if self.expect(TokenKind::Ident) {
                    self.expect(TokenKind::Colon);
                    if self.match_kind(TokenKind::Sys) || self.match_kind(TokenKind::Fn) {
                        self.expect(TokenKind::LParen);
                        let start_params = self.scratch_params.len();
                        while !self.is_at_end() && self.peek() != TokenKind::RParen {
                            let prev_p = self.pos;
                            let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
                            let is_mut = self.match_kind(TokenKind::Mut);
                            let is_own = self.match_kind(TokenKind::Own);
                            let pname = self.span();
                            if self.expect(TokenKind::Ident) {
                                let ty = if self.match_kind(TokenKind::Colon) {
                                    self.parse_type(arena)
                                } else {
                                    Some(arena.alloc_type(TypeKind::Named(pname)))
                                };
                                if let Some(ty) = ty {
                                    self.scratch_params.push(Param {
                                        is_ref,
                                        is_mut,
                                        is_own,
                                        name: pname,
                                        ty,
                                        default_val: None,
                                    });
                                }
                            }
                            if !self.match_kind(TokenKind::Comma) {
                                break;
                            }
                            if self.pos == prev_p {
                                self.advance();
                            }
                        }
                        self.expect(TokenKind::RParen);
                        let mut return_type = None;
                        if self.match_kind(TokenKind::Arrow) {
                            return_type = self.parse_type(arena);
                        }
                        let start_reads = self.scratch_spans.len();
                        if self.match_kind(TokenKind::Reads) {
                            self.expect(TokenKind::LParen);
                            while !self.is_at_end() && self.peek() != TokenKind::RParen {
                                self.scratch_spans.push(self.span());
                                self.expect(TokenKind::Ident);
                                if !self.match_kind(TokenKind::Comma) {
                                    break;
                                }
                            }
                            self.expect(TokenKind::RParen);
                        }
                        let reads = arena.alloc_span_slice(&self.scratch_spans[start_reads..]);
                        self.scratch_spans.truncate(start_reads);

                        let start_writes = self.scratch_spans.len();
                        if self.match_kind(TokenKind::Writes) {
                            self.expect(TokenKind::LParen);
                            while !self.is_at_end() && self.peek() != TokenKind::RParen {
                                self.scratch_spans.push(self.span());
                                self.expect(TokenKind::Ident);
                                if !self.match_kind(TokenKind::Comma) {
                                    break;
                                }
                            }
                            self.expect(TokenKind::RParen);
                        }
                        let writes = arena.alloc_span_slice(&self.scratch_spans[start_writes..]);
                        self.scratch_spans.truncate(start_writes);

                        let params = arena.alloc_param_slice(&self.scratch_params[start_params..]);
                        self.scratch_params.truncate(start_params);
                        self.scratch_proto_slots.push(ProtoSlot {
                            name: slot_name,
                            params,
                            return_type,
                            reads,
                            writes,
                        });
                    }
                } else {
                    self.advance();
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        let slots = arena.alloc_proto_slot_slice(&self.scratch_proto_slots[start_slots..]);
        self.scratch_proto_slots.truncate(start_slots);
        Some(arena.alloc_decl(DeclKind::Proto {
            name: name_span,
            slots,
        }))
    }

    fn parse_bind(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::As);
        let proto_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let start_mappings = self.scratch_bind_mappings.len();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                let slot = self.span();
                if self.expect(TokenKind::Ident) {
                    self.expect(TokenKind::Eq);
                    let sys_fn = self.span();
                    self.expect(TokenKind::Ident);
                    self.scratch_bind_mappings.push(BindMapping { slot, sys_fn });
                } else {
                    self.advance();
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        let mappings = arena.alloc_bind_mapping_slice(&self.scratch_bind_mappings[start_mappings..]);
        self.scratch_bind_mappings.truncate(start_mappings);
        Some(arena.alloc_decl(DeclKind::Bind {
            name: name_span,
            proto: proto_span,
            mappings,
        }))
    }

    fn parse_type(&mut self, arena: &mut AstArena) -> Option<TypeId> {
        if self.match_kind(TokenKind::LBracket) {
            let inner = self.parse_type(arena)?;
            self.expect(TokenKind::RBracket);
            return Some(arena.alloc_type(TypeKind::Slice(inner)));
        }

        let mut name_span = self.span();
        if self.expect(TokenKind::Ident) {
            while self.match_kind(TokenKind::Dot) {
                let mspan = self.span();
                if self.expect_member_name() {
                    name_span.1 = (mspan.0 + mspan.1) - name_span.0;
                }
            }
            if self.match_kind(TokenKind::LBracket) {
                let start_types = self.scratch_types.len();
                while !self.is_at_end() && self.peek() != TokenKind::RBracket {
                    let prev_pos = self.pos;
                    if let Some(t) = self.parse_type(arena) {
                        self.scratch_types.push(t);
                    }
                    if !self.match_kind(TokenKind::Comma) {
                        break;
                    }
                    if self.pos == prev_pos {
                        self.advance();
                    }
                }
                self.expect(TokenKind::RBracket);
                let type_args = arena.alloc_type_slice(&self.scratch_types[start_types..]);
                self.scratch_types.truncate(start_types);
                Some(arena.alloc_type(TypeKind::Generic(name_span, type_args)))
            } else {
                Some(arena.alloc_type(TypeKind::Named(name_span)))
            }
        } else {
            None
        }
    }

    pub fn skip_block(&mut self) -> FunctionBody {
        self.skip_newlines();
        if !self.match_kind(TokenKind::Indent) {
            return FunctionBody::Parsed(List::empty());
        }
        self.skip_indented_rest()
    }

    pub fn skip_indented_rest(&mut self) -> FunctionBody {
        self.skip_newlines();
        if self.peek() == TokenKind::Dedent {
            self.match_kind(TokenKind::Dedent);
            return FunctionBody::Parsed(List::empty());
        }

        let start_token = self.pos as u32;
        let mut depth = 1usize;
        while !self.is_at_end() && depth > 0 {
            let tok = self.tokens[self.pos];
            match tok.kind() {
                TokenKind::Indent => {
                    depth += 1;
                    self.advance();
                }
                TokenKind::Dedent => {
                    depth -= 1;
                    if depth == 0 {
                        break;
                    }
                    self.advance();
                }
                _ => {
                    self.advance();
                }
            }
        }
        let end_token = self.pos as u32;
        self.match_kind(TokenKind::Dedent);

        FunctionBody::LazyTokens {
            start_token: start_token + self.base_token_offset,
            token_count: end_token.saturating_sub(start_token),
        }
    }

    pub fn parse_block_from_tokens(&mut self, arena: &mut AstArena, token_slice: &'a [Token]) -> List<StmtId> {
        let old_tokens = self.tokens;
        let old_pos = self.pos;
        self.tokens = token_slice;
        self.pos = 0;

        let start = self.scratch_stmts.len();
        while !self.is_at_end() {
            let prev_pos = self.pos;
            self.skip_newlines();
            if self.is_at_end() || self.peek() == TokenKind::Dedent {
                break;
            }
            if let Some(stmt) = self.parse_stmt(arena) {
                self.scratch_stmts.push(stmt);
            } else if !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let tok_str = self.token_str(self.pos);
                self.cold_error(format!("Unexpected token '{}' in function body", tok_str));
                self.advance();
                self.skip_until(SYNC_STMT);
            }
            self.skip_newlines();
            if self.pos == prev_pos {
                self.advance();
            }
        }

        let list = arena.alloc_stmt_slice(&self.scratch_stmts[start..]);
        self.scratch_stmts.truncate(start);

        self.tokens = old_tokens;
        self.pos = old_pos;
        list
    }

    pub fn parse_block(&mut self, arena: &mut AstArena) -> List<StmtId> {
        let start = self.scratch_stmts.len();
        self.skip_newlines();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                if let Some(stmt) = self.parse_stmt(arena) {
                    self.scratch_stmts.push(stmt);
                } else if !self.is_at_end() && self.peek() != TokenKind::Dedent {
                    let tok_str = self.token_str(self.pos);
                    self.cold_error(format!("Unexpected token '{}' in block", tok_str));
                    self.advance();
                    self.skip_until(SYNC_STMT);
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        let list = arena.alloc_stmt_slice(&self.scratch_stmts[start..]);
        self.scratch_stmts.truncate(start);
        list
    }

    fn parse_stmt(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        match self.peek() {
            TokenKind::Mut | TokenKind::Ref | TokenKind::Borrow | TokenKind::Own => self.parse_var_decl(arena),
            TokenKind::Const => {
                self.advance();
                let name_span = self.span();
                if !self.expect_member_name() {
                    return None;
                }
                let mut ty = None;
                if self.match_kind(TokenKind::Colon) {
                    ty = self.parse_type(arena);
                }
                self.expect(TokenKind::Eq);
                let init = self.parse_expr(arena, 0);
                Some(arena.alloc_stmt(StmtKind::VarDecl {
                    is_mut: false,
                    is_ref: false,
                    name: name_span,
                    ty,
                    init,
                }))
            }
            TokenKind::If => {
                let if_expr = self.parse_if_expr(arena)?;
                Some(arena.alloc_stmt(StmtKind::Expr(if_expr)))
            }
            TokenKind::Loop => self.parse_loop(arena),
            TokenKind::Match => {
                let match_expr = self.parse_match_expr(arena)?;
                Some(arena.alloc_stmt(StmtKind::Expr(match_expr)))
            }
            TokenKind::Return => self.parse_return(arena),
            TokenKind::Scope => self.parse_scope(arena),
            TokenKind::Profile => self.parse_profile(arena),
            TokenKind::Parallel | TokenKind::Par | TokenKind::Gpu => self.parse_parallel(arena),
            TokenKind::With => self.parse_with(arena),
            TokenKind::Break => {
                self.advance();
                Some(arena.alloc_stmt(StmtKind::Break))
            }
            TokenKind::Continue => {
                self.advance();
                Some(arena.alloc_stmt(StmtKind::Continue))
            }
            TokenKind::Defer => {
                self.advance();
                let expr = self.parse_expr(arena, 0)?;
                Some(arena.alloc_stmt(StmtKind::Defer(expr)))
            }
            TokenKind::LParen => {
                let saved = self.pos;
                self.advance();
                let start_targets = self.scratch_multi_targets.len();
                let mut valid_paren = true;
                while !self.is_at_end() && self.peek() != TokenKind::RParen && self.peek() != TokenKind::Newline {
                    let is_mut = self.match_kind(TokenKind::Mut);
                    let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
                    let (name_span, is_wc) = if self.match_kind(TokenKind::Underscore) {
                        (self.tokens[self.pos - 1].span(), true)
                    } else if self.peek() == TokenKind::Ident {
                        let sp = self.span();
                        self.advance();
                        (sp, false)
                    } else {
                        valid_paren = false;
                        break;
                    };
                    let mut ty = None;
                    if self.match_kind(TokenKind::Colon) {
                        ty = self.parse_type(arena);
                    }
                    self.scratch_multi_targets.push(MultiTarget {
                        name: name_span,
                        is_wildcard: is_wc,
                        is_mut,
                        is_ref,
                        ty,
                    });
                    if !self.match_kind(TokenKind::Comma) {
                        break;
                    }
                }
                if valid_paren
                    && (self.scratch_multi_targets.len() - start_targets >= 2)
                    && self.match_kind(TokenKind::RParen)
                    && self.match_kind(TokenKind::Eq)
                {
                    if let Some(values) = self.parse_multi_rhs(arena) {
                        let targets = arena.alloc_multi_target_slice(&self.scratch_multi_targets[start_targets..]);
                        self.scratch_multi_targets.truncate(start_targets);
                        return Some(arena.alloc_stmt(StmtKind::MultiAssign { targets, values }));
                    }
                }
                self.scratch_multi_targets.truncate(start_targets);
                self.pos = saved;
                self.parse_expr_or_assign(arena)
            }
            _ => self.parse_expr_or_assign(arena),
        }
    }

    fn parse_var_decl(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        let is_mut = self.match_kind(TokenKind::Mut);
        let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
        let _is_own = self.match_kind(TokenKind::Own);
        let name_span = self.span();
        if !self.expect_member_name() {
            return None;
        }

        let mut ty = None;
        if self.match_kind(TokenKind::Colon) {
            ty = self.parse_type(arena);
        }

        if self.peek() == TokenKind::Comma {
            let start_targets = self.scratch_multi_targets.len();
            self.scratch_multi_targets.push(MultiTarget {
                name: name_span,
                is_wildcard: false,
                is_mut,
                is_ref,
                ty,
            });
            return self.finish_multi_assign(arena, start_targets);
        }

        let mut init = None;
        if self.match_kind(TokenKind::Eq) {
            init = self.parse_expr(arena, 0);
        }

        Some(arena.alloc_stmt(StmtKind::VarDecl {
            is_mut,
            is_ref,
            name: name_span,
            ty,
            init,
        }))
    }

    fn match_fat_arrow(&mut self) -> bool {
        if self.peek() == TokenKind::Eq
            && self.pos + 1 < self.tokens.len()
            && self.tokens[self.pos + 1].kind() == TokenKind::Gt
        {
            self.advance();
            self.advance();
            true
        } else {
            false
        }
    }

    fn parse_branch_or_arm_body(&mut self, arena: &mut AstArena) -> List<StmtId> {
        if self.peek() == TokenKind::Newline {
            self.skip_newlines();
            if self.peek() == TokenKind::Indent {
                return self.parse_block(arena);
            }
        } else if self.peek() == TokenKind::Indent {
            return self.parse_block(arena);
        }
        match self.peek() {
            TokenKind::Return => {
                if let Some(s) = self.parse_return(arena) {
                    return arena.alloc_stmt_slice(&[s]);
                }
            }
            TokenKind::Break => {
                self.advance();
                let stmt = arena.alloc_stmt(StmtKind::Break);
                return arena.alloc_stmt_slice(&[stmt]);
            }
            TokenKind::Continue => {
                self.advance();
                let stmt = arena.alloc_stmt(StmtKind::Continue);
                return arena.alloc_stmt_slice(&[stmt]);
            }
            _ => {}
        }
        if let Some(expr) = self.parse_expr(arena, 0) {
            let (op, is_assign) = match self.peek() {
                TokenKind::Eq => (None, true),
                TokenKind::PlusEq => (Some(BinaryOp::Add), true),
                TokenKind::MinusEq => (Some(BinaryOp::Sub), true),
                TokenKind::StarEq => (Some(BinaryOp::Mul), true),
                TokenKind::SlashEq => (Some(BinaryOp::Div), true),
                _ => (None, false),
            };
            if is_assign {
                self.advance();
                if let Some(val) = self.parse_expr(arena, 0) {
                    let stmt = arena.alloc_stmt(StmtKind::Assign {
                        target: expr,
                        op,
                        value: val,
                    });
                    return arena.alloc_stmt_slice(&[stmt]);
                }
            } else {
                let stmt = arena.alloc_stmt(StmtKind::Expr(expr));
                return arena.alloc_stmt_slice(&[stmt]);
            }
        }
        List::EMPTY
    }

    pub fn parse_if_expr(&mut self, arena: &mut AstArena) -> Option<ExprId> {
        self.advance();
        if self.peek() == TokenKind::Ident {
            let span = self.span();
            if &self.src[span.0 as usize..span.0 as usize + span.1 as usize] == "let" {
                self.advance();
            }
        }
        let saved_pos = self.pos;
        if let Some(pat) = self.parse_pattern(arena) {
            if self.match_kind(TokenKind::Eq) || self.match_kind(TokenKind::In) {
                let expr = self.parse_expr(arena, 0)?;
                self.expect(TokenKind::Colon);
                let then_branch = self.parse_branch_or_arm_body(arena);
                let mut else_branch = List::EMPTY;
                self.skip_newlines();
                if self.match_kind(TokenKind::Else) {
                    if self.peek() == TokenKind::If {
                        if let Some(chained_if) = self.parse_if_expr(arena) {
                            let stmt = arena.alloc_stmt(StmtKind::Expr(chained_if));
                            else_branch = arena.alloc_stmt_slice(&[stmt]);
                        }
                    } else {
                        self.expect(TokenKind::Colon);
                        else_branch = self.parse_branch_or_arm_body(arena);
                    }
                }
                let if_expr = arena.alloc_expr(ExprKind::IfLet(pat, expr, then_branch, else_branch));
                return Some(if_expr);
            }
            self.pos = saved_pos;
        }

        let cond = self.parse_expr(arena, 0)?;
        self.expect(TokenKind::Colon);
        let then_branch = self.parse_branch_or_arm_body(arena);
        let mut else_branch = List::EMPTY;
        self.skip_newlines();
        if self.match_kind(TokenKind::Else) {
            if self.peek() == TokenKind::If {
                if let Some(chained_if) = self.parse_if_expr(arena) {
                    let stmt = arena.alloc_stmt(StmtKind::Expr(chained_if));
                    else_branch = arena.alloc_stmt_slice(&[stmt]);
                }
            } else {
                self.expect(TokenKind::Colon);
                else_branch = self.parse_branch_or_arm_body(arena);
            }
        }

        let if_expr = arena.alloc_expr(ExprKind::If(cond, then_branch, else_branch));
        Some(if_expr)
    }

    fn parse_loop(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        self.advance();
        if self.match_kind(TokenKind::Colon) {
            let body = self.parse_block(arena);
            return Some(arena.alloc_stmt(StmtKind::Loop {
                var: (0, 0),
                range: ExprId(u32::MAX),
                where_cond: None,
                body,
            }));
        }

        if self.peek() == TokenKind::Ident && self.pos + 1 < self.tokens.len() && self.tokens[self.pos + 1].kind() == TokenKind::In {
            let var_span = self.span();
            self.advance();
            self.expect(TokenKind::In);
            let range = self.parse_expr(arena, 0)?;
            let mut where_cond = None;
            if self.match_kind(TokenKind::Where) {
                where_cond = self.parse_expr(arena, 0);
            }
            self.expect(TokenKind::Colon);
            let body = self.parse_block(arena);
            return Some(arena.alloc_stmt(StmtKind::Loop {
                var: var_span,
                range,
                where_cond,
                body,
            }));
        }

        let cond = self.parse_expr(arena, 0)?;
        self.expect(TokenKind::Colon);
        let body = self.parse_block(arena);
        Some(arena.alloc_stmt(StmtKind::Loop {
            var: (0, 0),
            range: cond,
            where_cond: None,
            body,
        }))
    }

    fn parse_scope(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        self.advance();
        self.expect(TokenKind::Colon);
        let body = self.parse_block(arena);
        Some(arena.alloc_stmt(StmtKind::Scope { body }))
    }

    fn parse_profile(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        self.advance();
        let name = if self.peek() == TokenKind::StringLit || self.peek() == TokenKind::Ident {
            let sp = self.span();
            self.advance();
            sp
        } else {
            (0, 0)
        };
        self.expect(TokenKind::Colon);
        let body = self.parse_block(arena);
        Some(arena.alloc_stmt(StmtKind::Profile { name, body }))
    }

    fn parse_parallel(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        let is_gpu = self.match_kind(TokenKind::Gpu);
        if !self.match_kind(TokenKind::Parallel) {
            self.expect(TokenKind::Par);
        }
        if self.peek() == TokenKind::Loop {
            self.advance();
            let var_span = self.span();
            self.expect(TokenKind::Ident);
            self.expect(TokenKind::In);
            let range = self.parse_expr(arena, 0)?;
            let mut where_cond = None;
            if self.match_kind(TokenKind::Where) {
                where_cond = self.parse_expr(arena, 0);
            }
            self.expect(TokenKind::Colon);
            let body = self.parse_block(arena);
            Some(arena.alloc_stmt(StmtKind::ParallelLoop {
                is_gpu,
                var: var_span,
                range,
                where_cond,
                body,
            }))
        } else {
            self.expect(TokenKind::Colon);
            let body = self.parse_block(arena);
            Some(arena.alloc_stmt(StmtKind::Parallel { body }))
        }
    }

    fn parse_with(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        self.advance();
        let is_mut = self.match_kind(TokenKind::Mut);
        let target = self.parse_expr(arena, 12)?;
        let alias = if self.match_kind(TokenKind::As) {
            let sp = self.span();
            if self.expect(TokenKind::Ident) {
                Some(sp)
            } else {
                None
            }
        } else {
            None
        };
        self.expect(TokenKind::Colon);
        let body = self.parse_block(arena);
        Some(arena.alloc_stmt(StmtKind::With {
            is_mut,
            target,
            alias,
            body,
        }))
    }

    pub fn parse_match_expr(&mut self, arena: &mut AstArena) -> Option<ExprId> {
        self.advance();
        let expr = self.parse_expr(arena, 0)?;
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let start_arms = self.scratch_match_arms.len();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                if let Some(pat) = self.parse_pattern(arena) {
                    let guard = if self.match_kind(TokenKind::If) {
                        self.parse_expr(arena, 0)
                    } else {
                        None
                    };
                    if !self.match_kind(TokenKind::Colon) {
                        if !self.match_fat_arrow() {
                            self.expect(TokenKind::Colon);
                        }
                    }
                    let body = self.parse_branch_or_arm_body(arena);
                    self.scratch_match_arms.push(MatchArm { pat, guard, body });
                    self.match_kind(TokenKind::Comma);
                } else {
                    self.advance();
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }

        let arms = arena.alloc_match_arm_slice(&self.scratch_match_arms[start_arms..]);
        self.scratch_match_arms.truncate(start_arms);
        let match_expr = arena.alloc_expr(ExprKind::Match(expr, arms));
        Some(match_expr)
    }

    fn parse_return(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        self.advance();
        if self.peek() == TokenKind::Newline || self.peek() == TokenKind::Dedent || self.peek() == TokenKind::Eof {
            return Some(arena.alloc_stmt(StmtKind::Return(List::EMPTY)));
        }
        let start = self.scratch_exprs.len();
        if self.peek() == TokenKind::LParen {
            let saved = self.pos;
            self.advance();
            let mut is_paren_multi = false;
            while !self.is_at_end() && self.peek() != TokenKind::RParen && self.peek() != TokenKind::Newline {
                let prev_pos = self.pos;
                if let Some(e) = self.parse_expr(arena, 0) {
                    self.scratch_exprs.push(e);
                }
                if self.match_kind(TokenKind::Comma) {
                    is_paren_multi = true;
                } else {
                    break;
                }
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            if self.match_kind(TokenKind::RParen) && (is_paren_multi || self.scratch_exprs.len() - start > 1) {
                let list = arena.alloc_expr_slice(&self.scratch_exprs[start..]);
                self.scratch_exprs.truncate(start);
                return Some(arena.alloc_stmt(StmtKind::Return(list)));
            } else {
                self.scratch_exprs.truncate(start);
                self.pos = saved;
            }
        }

        while !self.at_newline_or_stmt_end() {
            let prev_pos = self.pos;
            if let Some(e) = self.parse_expr(arena, 0) {
                self.scratch_exprs.push(e);
            }
            if !self.match_kind(TokenKind::Comma) {
                break;
            }
            if self.pos == prev_pos {
                self.advance();
            }
        }
        let list = arena.alloc_expr_slice(&self.scratch_exprs[start..]);
        self.scratch_exprs.truncate(start);
        Some(arena.alloc_stmt(StmtKind::Return(list)))
    }

    /// Parses remaining comma-separated targets and `= rhs` for `MultiAssign`.
    fn finish_multi_assign(&mut self, arena: &mut AstArena, start_targets: usize) -> Option<StmtId> {
        while self.match_kind(TokenKind::Comma) {
            let m_is_mut = self.match_kind(TokenKind::Mut);
            let m_is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
            let (m_name, m_is_wc) = if self.match_kind(TokenKind::Underscore) {
                (self.tokens[self.pos - 1].span(), true)
            } else {
                let sp = self.span();
                if !self.expect_member_name() {
                    break;
                }
                let is_wc = &self.src[sp.0 as usize..sp.0 as usize + sp.1 as usize] == "_";
                (sp, is_wc)
            };
            let mut m_ty = None;
            if self.match_kind(TokenKind::Colon) {
                m_ty = self.parse_type(arena);
            }
            self.scratch_multi_targets.push(MultiTarget {
                name: m_name,
                is_wildcard: m_is_wc,
                is_mut: m_is_mut,
                is_ref: m_is_ref,
                ty: m_ty,
            });
        }
        self.expect(TokenKind::Eq);
        let values = self.parse_multi_rhs(arena)?;
        let targets = arena.alloc_multi_target_slice(&self.scratch_multi_targets[start_targets..]);
        self.scratch_multi_targets.truncate(start_targets);
        Some(arena.alloc_stmt(StmtKind::MultiAssign { targets, values }))
    }

    /// Parses one or more RHS expressions for `MultiAssign` (either `(e1, e2, ...)` or `e1, e2, ...`).
    fn parse_multi_rhs(&mut self, arena: &mut AstArena) -> Option<List<ExprId>> {
        let start = self.scratch_exprs.len();
        if self.peek() == TokenKind::LParen {
            let saved = self.pos;
            self.advance();
            let mut is_paren_multi = false;
            while !self.is_at_end() && self.peek() != TokenKind::RParen && self.peek() != TokenKind::Newline {
                let prev_pos = self.pos;
                if let Some(e) = self.parse_expr(arena, 0) {
                    self.scratch_exprs.push(e);
                }
                if self.match_kind(TokenKind::Comma) {
                    is_paren_multi = true;
                } else {
                    break;
                }
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            if is_paren_multi && self.match_kind(TokenKind::RParen) && self.at_newline_or_stmt_end() {
                let list = arena.alloc_expr_slice(&self.scratch_exprs[start..]);
                self.scratch_exprs.truncate(start);
                return Some(list);
            }
            self.scratch_exprs.truncate(start);
            self.pos = saved;
        }

        while !self.at_newline_or_stmt_end() {
            let prev_pos = self.pos;
            if let Some(e) = self.parse_expr(arena, 0) {
                self.scratch_exprs.push(e);
            }
            if !self.match_kind(TokenKind::Comma) {
                break;
            }
            if self.pos == prev_pos {
                self.advance();
            }
        }
        if self.scratch_exprs.len() == start {
            return None;
        }
        let list = arena.alloc_expr_slice(&self.scratch_exprs[start..]);
        self.scratch_exprs.truncate(start);
        Some(list)
    }

    fn parse_expr_or_assign(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        let is_ident = self.peek() == TokenKind::Ident || self.peek() == TokenKind::Underscore;
        let start_pos = self.pos;
        let expr = self.parse_expr(arena, 0)?;

        let (op, is_assign) = match self.peek() {
            TokenKind::Eq => (None, true),
            TokenKind::PlusEq => (Some(BinaryOp::Add), true),
            TokenKind::MinusEq => (Some(BinaryOp::Sub), true),
            TokenKind::StarEq => (Some(BinaryOp::Mul), true),
            TokenKind::SlashEq => (Some(BinaryOp::Div), true),
            _ => (None, false),
        };

        if is_assign {
            self.advance();
            let val = self.parse_expr(arena, 0)?;
            Some(arena.alloc_stmt(StmtKind::Assign {
                target: expr,
                op,
                value: val,
            }))
        } else if is_ident && self.peek() == TokenKind::Comma {
            let (name0, is_wc0) = if let ExprKind::Ident(s, l) = arena.exprs[expr.0 as usize] {
                let is_wc = &self.src[s as usize..s as usize + l as usize] == "_";
                ((s, l), is_wc)
            } else {
                ((0, 0), false)
            };
            let start_targets = self.scratch_multi_targets.len();
            self.scratch_multi_targets.push(MultiTarget {
                name: name0,
                is_wildcard: is_wc0,
                is_mut: false,
                is_ref: false,
                ty: None,
            });
            self.finish_multi_assign(arena, start_targets)
        } else if is_ident && self.peek() == TokenKind::Colon && self.pos == start_pos + 1 {
            let t = self.tokens[start_pos];
            let name_span = t.start();
            let name_len = t.len();
            self.advance();
            let ty = self.parse_type(arena);
            if self.peek() == TokenKind::Comma {
                let start_targets = self.scratch_multi_targets.len();
                self.scratch_multi_targets.push(MultiTarget {
                    name: (name_span, name_len),
                    is_wildcard: false,
                    is_mut: false,
                    is_ref: false,
                    ty,
                });
                self.finish_multi_assign(arena, start_targets)
            } else {
                let mut init = None;
                if self.match_kind(TokenKind::Eq) {
                    init = self.parse_expr(arena, 0);
                }
                Some(arena.alloc_stmt(StmtKind::VarDecl {
                    is_mut: false,
                    is_ref: false,
                    name: (name_span, name_len),
                    ty,
                    init,
                }))
            }
        } else {
            Some(arena.alloc_stmt(StmtKind::Expr(expr)))
        }
    }

    fn parse_pattern_int_val(&mut self) -> Option<i128> {
        let is_neg = self.match_kind(TokenKind::Minus);
        if self.peek() == TokenKind::IntLit {
            let t = self.tokens[self.pos];
            let start = t.start() as usize;
            let len = t.len() as usize;
            self.advance();
            let bytes = &self.src.as_bytes()[start..start + len];
            let val = parse_int_bytes(bytes);
            Some(if is_neg { -val } else { val })
        } else {
            None
        }
    }

    fn parse_atomic_pattern(&mut self, arena: &mut AstArena) -> Option<PatternId> {
        match self.peek() {
            TokenKind::Underscore => {
                self.advance();
                Some(arena.alloc_pattern(PatternKind::Wildcard))
            }
            TokenKind::True => {
                self.advance();
                Some(arena.alloc_pattern(PatternKind::LitBool(true)))
            }
            TokenKind::False => {
                self.advance();
                Some(arena.alloc_pattern(PatternKind::LitBool(false)))
            }
            TokenKind::StringLit => {
                let span = self.span();
                self.advance();
                Some(arena.alloc_pattern(PatternKind::LitString(span.0, span.1)))
            }
            TokenKind::IntLit => {
                let start_val = self.parse_pattern_int_val()?;
                if self.match_kind(TokenKind::DotDot) {
                    let end_val = self.parse_pattern_int_val()?;
                    Some(arena.alloc_pattern(PatternKind::Range(start_val, end_val)))
                } else {
                    Some(arena.alloc_pattern(PatternKind::LitInt(start_val)))
                }
            }
            TokenKind::Minus => {
                if self.pos + 1 < self.tokens.len() && self.tokens[self.pos + 1].kind() == TokenKind::IntLit {
                    let start_val = self.parse_pattern_int_val()?;
                    if self.match_kind(TokenKind::DotDot) {
                        let end_val = self.parse_pattern_int_val()?;
                        Some(arena.alloc_pattern(PatternKind::Range(start_val, end_val)))
                    } else {
                        Some(arena.alloc_pattern(PatternKind::LitInt(start_val)))
                    }
                } else {
                    None
                }
            }
            TokenKind::Ident => {
                let first_span = self.span();
                if &self.src[first_span.0 as usize..first_span.0 as usize + first_span.1 as usize] == "_" {
                    self.advance();
                    return Some(arena.alloc_pattern(PatternKind::Wildcard));
                }
                self.advance();
                if self.match_kind(TokenKind::Dot) {
                    let second_span = self.span();
                    if self.expect(TokenKind::Ident) {
                        if self.match_kind(TokenKind::LParen) {
                            let start_pats = self.scratch_patterns.len();
                            while !self.is_at_end() && self.peek() != TokenKind::RParen {
                                let prev_pos = self.pos;
                                if let Some(p) = self.parse_pattern(arena) {
                                    self.scratch_patterns.push(p);
                                }
                                if !self.match_kind(TokenKind::Comma) {
                                    break;
                                }
                                if self.pos == prev_pos {
                                    self.advance();
                                }
                            }
                            self.expect(TokenKind::RParen);
                            let sub_pats = arena.alloc_pattern_slice(&self.scratch_patterns[start_pats..]);
                            self.scratch_patterns.truncate(start_pats);
                            return Some(arena.alloc_pattern(PatternKind::TupleOrCall(
                                second_span,
                                sub_pats,
                            )));
                        }
                        return Some(arena.alloc_pattern(PatternKind::Path(first_span, second_span)));
                    }
                } else if self.match_kind(TokenKind::LParen) {
                    let start_pats = self.scratch_patterns.len();
                    while !self.is_at_end() && self.peek() != TokenKind::RParen {
                        let prev_pos = self.pos;
                        if let Some(p) = self.parse_pattern(arena) {
                            self.scratch_patterns.push(p);
                        }
                        if !self.match_kind(TokenKind::Comma) {
                            break;
                        }
                        if self.pos == prev_pos {
                            self.advance();
                        }
                    }
                    self.expect(TokenKind::RParen);
                    let sub_pats = arena.alloc_pattern_slice(&self.scratch_patterns[start_pats..]);
                    self.scratch_patterns.truncate(start_pats);
                    return Some(arena.alloc_pattern(PatternKind::TupleOrCall(
                        first_span,
                        sub_pats,
                    )));
                }
                Some(arena.alloc_pattern(PatternKind::Ident(first_span)))
            }
            _ => None,
        }
    }

    fn parse_pattern(&mut self, arena: &mut AstArena) -> Option<PatternId> {
        let mut first = self.parse_atomic_pattern(arena)?;
        if self.peek() == TokenKind::Pipe {
            let start_pats = self.scratch_patterns.len();
            self.scratch_patterns.push(first);
            while self.match_kind(TokenKind::Pipe) {
                if let Some(next_pat) = self.parse_atomic_pattern(arena) {
                    self.scratch_patterns.push(next_pat);
                } else {
                    break;
                }
            }
            let or_slice = arena.alloc_pattern_slice(&self.scratch_patterns[start_pats..]);
            self.scratch_patterns.truncate(start_pats);
            first = arena.alloc_pattern(PatternKind::Or(or_slice));
        }
        Some(first)
    }

    pub fn parse_expr(&mut self, arena: &mut AstArena, min_prec: u8) -> Option<ExprId> {
        let mut left = self.parse_prefix(arena)?;

        loop {
            let prec = self.peek_precedence();
            if prec < min_prec {
                break;
            }

            match self.peek() {
                TokenKind::Plus
                | TokenKind::Minus
                | TokenKind::Star
                | TokenKind::Slash
                | TokenKind::Percent
                | TokenKind::EqEq
                | TokenKind::NotEq
                | TokenKind::Lt
                | TokenKind::Gt
                | TokenKind::LtEq
                | TokenKind::GtEq
                | TokenKind::DotDot
                | TokenKind::AmpAmp
                | TokenKind::PipePipe
                | TokenKind::Amp
                | TokenKind::Caret
                | TokenKind::Pipe
                | TokenKind::LtLt
                | TokenKind::GtGt => {
                    let op_kind = self.peek();
                    self.advance();
                    let right = self.parse_expr(arena, prec + 1)?;
                    let op = match op_kind {
                        TokenKind::Plus => BinaryOp::Add,
                        TokenKind::Minus => BinaryOp::Sub,
                        TokenKind::Star => BinaryOp::Mul,
                        TokenKind::Slash => BinaryOp::Div,
                        TokenKind::Percent => BinaryOp::Mod,
                        TokenKind::EqEq => BinaryOp::Eq,
                        TokenKind::NotEq => BinaryOp::NotEq,
                        TokenKind::Lt => BinaryOp::Lt,
                        TokenKind::Gt => BinaryOp::Gt,
                        TokenKind::LtEq => BinaryOp::LtEq,
                        TokenKind::GtEq => BinaryOp::GtEq,
                        TokenKind::DotDot => BinaryOp::Range,
                        TokenKind::AmpAmp => BinaryOp::LogicalAnd,
                        TokenKind::PipePipe => BinaryOp::LogicalOr,
                        TokenKind::Amp => BinaryOp::BitAnd,
                        TokenKind::Caret => BinaryOp::BitXor,
                        TokenKind::Pipe => BinaryOp::BitOr,
                        TokenKind::LtLt => BinaryOp::Shl,
                        TokenKind::GtGt => BinaryOp::Shr,
                        _ => unreachable!(),
                    };
                    left = arena.alloc_expr(ExprKind::Binary(op, left, right));
                }
                TokenKind::LParen => {
                    self.advance();
                    let start_args = self.scratch_exprs.len();
                    let start_named = self.scratch_named_args.len();
                    let mut is_named = false;

                    while !self.is_at_end() && self.peek() != TokenKind::RParen {
                        let prev_pos = self.pos;
                        if self.peek() == TokenKind::DotDot {
                            is_named = true;
                            let start_span = self.span();
                            self.advance();
                            let mut end_span = start_span;
                            if self.peek() == TokenKind::Ident {
                                end_span = self.span();
                                self.advance();
                            }
                            let total_span = (start_span.0, (end_span.0 + end_span.1) - start_span.0);
                            let dummy_val = arena.alloc_expr(ExprKind::IntLit(0));
                            self.scratch_named_args.push(NamedArg {
                                name: total_span,
                                value: dummy_val,
                            });
                        } else if (self.peek() == TokenKind::Ident || (self.peek() as u8) <= (TokenKind::Flags as u8)) && self.pos + 1 < self.tokens.len() && (self.tokens[self.pos + 1].kind() == TokenKind::Colon || self.tokens[self.pos + 1].kind() == TokenKind::Eq) {
                            is_named = true;
                            let nspan = self.span();
                            self.advance();
                            self.advance();
                            if let Some(val) = self.parse_expr(arena, 0) {
                                self.scratch_named_args.push(NamedArg {
                                    name: nspan,
                                    value: val,
                                });
                            }
                        } else if let Some(arg) = self.parse_expr(arena, 0) {
                            self.scratch_exprs.push(arg);
                        }
                        if !self.match_kind(TokenKind::Comma) {
                            break;
                        }
                        if self.pos == prev_pos {
                            self.advance();
                        }
                    }
                    self.expect(TokenKind::RParen);

                    if is_named {
                        if self.scratch_exprs.len() > start_args {
                            let pos_args: Vec<_> = self.scratch_exprs[start_args..]
                                .iter()
                                .map(|&arg| NamedArg { name: (0, 0), value: arg })
                                .collect();
                            self.scratch_named_args.splice(start_named..start_named, pos_args);
                        }
                        let named_args = arena.alloc_named_arg_slice(&self.scratch_named_args[start_named..]);
                        self.scratch_named_args.truncate(start_named);
                        self.scratch_exprs.truncate(start_args);
                        left = arena.alloc_expr(ExprKind::NamedCall(left, named_args));
                    } else {
                        let args = arena.alloc_expr_slice(&self.scratch_exprs[start_args..]);
                        self.scratch_exprs.truncate(start_args);
                        self.scratch_named_args.truncate(start_named);
                        left = arena.alloc_expr(ExprKind::Call(left, args));
                    }
                }
                TokenKind::Dot => {
                    self.advance();
                    let name_span = self.span();
                    if self.expect_member_name() {
                        if self.peek() == TokenKind::LParen {
                            self.advance();
                            let start_args = self.scratch_exprs.len();
                            while !self.is_at_end() && self.peek() != TokenKind::RParen {
                                let prev_pos = self.pos;
                                if let Some(arg) = self.parse_expr(arena, 0) {
                                    self.scratch_exprs.push(arg);
                                }
                                if !self.match_kind(TokenKind::Comma) {
                                    break;
                                }
                                if self.pos == prev_pos {
                                    self.advance();
                                }
                            }
                            self.expect(TokenKind::RParen);
                            let args = arena.alloc_expr_slice(&self.scratch_exprs[start_args..]);
                            self.scratch_exprs.truncate(start_args);
                            left = arena.alloc_expr(ExprKind::MethodCall(left, name_span, args));
                        } else {
                            left = arena.alloc_expr(ExprKind::FieldAccess(left, name_span));
                        }
                    }
                }
                TokenKind::LBracket => {
                    self.advance();
                    if let Some(idx_expr) = self.parse_expr(arena, 0) {
                        if self.peek() == TokenKind::RBracket {
                            self.advance();
                            left = arena.alloc_expr(ExprKind::IndexAccess(left, idx_expr));
                        } else if self.peek() == TokenKind::Comma || self.peek() == TokenKind::RBracket {
                            let start_types = self.scratch_types.len();
                            if let Some(ty) = self.expr_to_type(idx_expr, arena) {
                                self.scratch_types.push(ty);
                            }
                            while !self.is_at_end() && self.peek() != TokenKind::RBracket {
                                let prev_pos = self.pos;
                                self.match_kind(TokenKind::Comma);
                                if let Some(t) = self.parse_type(arena) {
                                    self.scratch_types.push(t);
                                }
                                if self.pos == prev_pos {
                                    self.advance();
                                }
                            }
                            self.expect(TokenKind::RBracket);
                            let types = arena.alloc_type_slice(&self.scratch_types[start_types..]);
                            self.scratch_types.truncate(start_types);
                            left = arena.alloc_expr(ExprKind::GenericInst(left, types));
                        }
                    }
                }
                TokenKind::Question => {
                    self.advance();
                    left = arena.alloc_expr(ExprKind::OrReturn {
                        expr: left,
                        error_override: None,
                    });
                }
                TokenKind::OrReturn => {
                    self.advance();
                    let err_override = if self.is_expr_start() && !self.at_newline_or_stmt_end() {
                        Some(self.parse_expr(arena, 0)?)
                    } else {
                        None
                    };
                    left = arena.alloc_expr(ExprKind::OrReturn {
                        expr: left,
                        error_override: err_override,
                    });
                }
                TokenKind::OrElse => {
                    self.advance();
                    let fallback = self.parse_expr(arena, 0)?;
                    left = arena.alloc_expr(ExprKind::OrElse { expr: left, fallback });
                }
                TokenKind::As => {
                    self.advance();
                    let target_ty = self.parse_type(arena)?;
                    left = arena.alloc_expr(ExprKind::Cast(left, target_ty));
                }
                _ => break,
            }
        }
        Some(left)
    }

    fn expr_to_type(&mut self, expr_id: ExprId, arena: &mut AstArena) -> Option<TypeId> {
        match arena.exprs[expr_id.0 as usize] {
            ExprKind::Ident(s, l) => Some(arena.alloc_type(TypeKind::Named((s, l)))),
            _ => None,
        }
    }

    fn parse_prefix(&mut self, arena: &mut AstArena) -> Option<ExprId> {
        match self.peek() {
            TokenKind::IntLit => {
                let t = self.tokens[self.pos];
                let start = t.start() as usize;
                let len = t.len() as usize;
                self.advance();
                let bytes = &self.src.as_bytes()[start..start + len];
                let val = parse_int_bytes(bytes);
                Some(arena.alloc_expr(ExprKind::IntLit(val)))
            }
            TokenKind::FloatLit => {
                let pos = self.pos;
                self.advance();
                let text = self.token_str(pos);
                let val = if text.as_bytes().contains(&b'_') {
                    text.replace('_', "").parse::<f64>().unwrap_or(0.0)
                } else {
                    text.parse::<f64>().unwrap_or(0.0)
                };
                Some(arena.alloc_expr(ExprKind::FloatLit(val)))
            }
            TokenKind::StringLit => {
                let span = self.span();
                self.advance();
                Some(arena.alloc_expr(ExprKind::StringLit(span.0, span.1)))
            }
            TokenKind::True => {
                self.advance();
                Some(arena.alloc_expr(ExprKind::BoolLit(true)))
            }
            TokenKind::False => {
                self.advance();
                Some(arena.alloc_expr(ExprKind::BoolLit(false)))
            }
            TokenKind::Ident | TokenKind::Flags | TokenKind::Underscore => {
                let span = self.span();
                self.advance();
                if self.peek() == TokenKind::Dot {
                    let start_spans = self.scratch_spans.len();
                    self.scratch_spans.push(span);
                    while self.peek() == TokenKind::Dot {
                        self.advance();
                        let ispan = self.span();
                        if self.expect_member_name() {
                            self.scratch_spans.push(ispan);
                        } else {
                            break;
                        }
                    }
                    let path_len = self.scratch_spans.len() - start_spans;
                    if path_len > 1 && self.peek() != TokenKind::LParen {
                        let path = arena.alloc_span_slice(&self.scratch_spans[start_spans..]);
                        self.scratch_spans.truncate(start_spans);
                        Some(arena.alloc_expr(ExprKind::Path(path)))
                    } else if path_len > 1 {
                        let last = self.scratch_spans.pop().unwrap();
                        let path = arena.alloc_span_slice(&self.scratch_spans[start_spans..]);
                        self.scratch_spans.truncate(start_spans);
                        let base = arena.alloc_expr(ExprKind::Path(path));
                        self.advance();
                        let start_args = self.scratch_exprs.len();
                        let start_named = self.scratch_named_args.len();
                        let mut is_named = false;
                        while !self.is_at_end() && self.peek() != TokenKind::RParen {
                            let prev_pos = self.pos;
                            if self.peek() == TokenKind::DotDot {
                                is_named = true;
                                let start_span = self.span();
                                self.advance();
                                let mut end_span = start_span;
                                if self.peek() == TokenKind::Ident {
                                    end_span = self.span();
                                    self.advance();
                                }
                                let total_span = (start_span.0, (end_span.0 + end_span.1) - start_span.0);
                                let dummy_val = arena.alloc_expr(ExprKind::IntLit(0));
                                self.scratch_named_args.push(NamedArg {
                                    name: total_span,
                                    value: dummy_val,
                                });
                            } else if (self.peek() == TokenKind::Ident || (self.peek() as u8) <= (TokenKind::Flags as u8)) && self.pos + 1 < self.tokens.len() && (self.tokens[self.pos + 1].kind() == TokenKind::Colon || self.tokens[self.pos + 1].kind() == TokenKind::Eq) {
                                is_named = true;
                                let nspan = self.span();
                                self.advance();
                                self.advance();
                                if let Some(val) = self.parse_expr(arena, 0) {
                                    self.scratch_named_args.push(NamedArg {
                                        name: nspan,
                                        value: val,
                                    });
                                }
                            } else if let Some(arg) = self.parse_expr(arena, 0) {
                                self.scratch_exprs.push(arg);
                            }
                            if !self.match_kind(TokenKind::Comma) {
                                break;
                            }
                            if self.pos == prev_pos {
                                self.advance();
                            }
                        }
                        self.expect(TokenKind::RParen);

                        if is_named {
                            if self.scratch_exprs.len() > start_args {
                                let pos_args: Vec<_> = self.scratch_exprs[start_args..]
                                    .iter()
                                    .map(|&arg| NamedArg { name: (0, 0), value: arg })
                                    .collect();
                                self.scratch_named_args.splice(start_named..start_named, pos_args);
                            }
                            let named_args = arena.alloc_named_arg_slice(&self.scratch_named_args[start_named..]);
                            self.scratch_named_args.truncate(start_named);
                            self.scratch_exprs.truncate(start_args);
                            let fa = arena.alloc_expr(ExprKind::FieldAccess(base, last));
                            Some(arena.alloc_expr(ExprKind::NamedCall(fa, named_args)))
                        } else {
                            let args = arena.alloc_expr_slice(&self.scratch_exprs[start_args..]);
                            self.scratch_exprs.truncate(start_args);
                            self.scratch_named_args.truncate(start_named);
                            Some(arena.alloc_expr(ExprKind::MethodCall(base, last, args)))
                        }
                    } else {
                        self.scratch_spans.truncate(start_spans);
                        Some(arena.alloc_expr(ExprKind::Ident(span.0, span.1)))
                    }
                } else {
                    Some(arena.alloc_expr(ExprKind::Ident(span.0, span.1)))
                }
            }
            TokenKind::Minus => {
                self.advance();
                let sub = self.parse_expr(arena, 13)?;
                Some(arena.alloc_expr(ExprKind::Unary(UnaryOp::Neg, sub)))
            }
            TokenKind::Ref | TokenKind::Borrow => {
                self.advance();
                let sub = self.parse_expr(arena, 13)?;
                Some(arena.alloc_expr(ExprKind::Unary(UnaryOp::Ref, sub)))
            }
            TokenKind::Mut => {
                self.advance();
                let sub = self.parse_expr(arena, 13)?;
                Some(arena.alloc_expr(ExprKind::Unary(UnaryOp::Mut, sub)))
            }
            TokenKind::Spawn => {
                self.advance();
                let sub = self.parse_expr(arena, 12)?;
                Some(arena.alloc_expr(ExprKind::Spawn(sub)))
            }
            TokenKind::Bang => {
                self.advance();
                let sub = self.parse_expr(arena, 13)?;
                Some(arena.alloc_expr(ExprKind::Unary(UnaryOp::Not, sub)))
            }
            TokenKind::Tilde => {
                self.advance();
                let sub = self.parse_expr(arena, 13)?;
                Some(arena.alloc_expr(ExprKind::Unary(UnaryOp::BitNot, sub)))
            }
            TokenKind::LParen => {
                self.advance();
                let expr = self.parse_expr(arena, 0)?;
                self.expect(TokenKind::RParen);
                Some(expr)
            }
            TokenKind::If => self.parse_if_expr(arena),
            TokenKind::Match => self.parse_match_expr(arena),
            _ => None,
        }
    }

    fn peek_precedence(&self) -> u8 {
        match self.peek() {
            TokenKind::PipePipe => 1,
            TokenKind::AmpAmp => 2,
            TokenKind::Pipe => 3,
            TokenKind::Caret => 4,
            TokenKind::Amp => 5,
            TokenKind::EqEq | TokenKind::NotEq | TokenKind::Lt | TokenKind::Gt | TokenKind::LtEq | TokenKind::GtEq => 6,
            TokenKind::DotDot => 7,
            TokenKind::LtLt | TokenKind::GtGt => 8,
            TokenKind::Plus | TokenKind::Minus => 9,
            TokenKind::Star | TokenKind::Slash | TokenKind::Percent => 10,
            TokenKind::As => 11,
            TokenKind::Question | TokenKind::OrReturn | TokenKind::OrElse => 12,
            TokenKind::LParen | TokenKind::Dot | TokenKind::LBracket => 13,
            _ => 0,
        }
    }

    #[inline(always)]
    fn is_expr_start(&self) -> bool {
        if self.is_at_end() {
            return false;
        }
        match self.peek() {
            TokenKind::IntLit
            | TokenKind::FloatLit
            | TokenKind::StringLit
            | TokenKind::True
            | TokenKind::False
            | TokenKind::Ident
            | TokenKind::Flags
            | TokenKind::Underscore
            | TokenKind::Minus
            | TokenKind::Ref
            | TokenKind::Borrow
            | TokenKind::Mut
            | TokenKind::Spawn
            | TokenKind::Bang
            | TokenKind::Tilde
            | TokenKind::LParen
            | TokenKind::If
            | TokenKind::Match => true,
            _ => false,
        }
    }

    #[inline(always)]
    fn at_newline_or_stmt_end(&self) -> bool {
        if self.is_at_end() {
            return true;
        }
        match self.peek() {
            TokenKind::Newline
            | TokenKind::Dedent
            | TokenKind::Eof
            | TokenKind::RParen
            | TokenKind::RBrace
            | TokenKind::RBracket
            | TokenKind::Comma
            | TokenKind::Colon => true,
            _ => false,
        }
    }

    fn is_at_end(&self) -> bool {
        self.pos >= self.tokens.len() || self.tokens[self.pos].kind() == TokenKind::Eof
    }

    pub fn parse_program_parallel(
        tokens: &'a [Token],
        src: &'a str,
        master_arena: &mut AstArena,
        mut num_threads: usize,
    ) -> (List<DeclId>, Vec<Diagnostic>) {
        if num_threads == 0 {
            num_threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(8);
        }
        let chunks = find_chunk_boundaries(tokens, src, num_threads);
        if chunks.len() <= 1 {
            let mut parser = Parser::new(tokens, src).with_lazy_bodies(true);
            let decls = parser.parse_program(master_arena);
            return (decls, parser.diagnostics);
        }

        let results: Vec<(AstArena, Vec<Diagnostic>)> = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(chunks.len());
            for (start, end) in chunks {
                let chunk_tokens = &tokens[start..end];
                let base_offset = start as u32;
                handles.push(s.spawn(move || {
                    let mut local_arena = AstArena::new();
                    let mut parser = Parser::new(chunk_tokens, src)
                        .with_lazy_bodies(true)
                        .with_base_token_offset(base_offset);
                    parser.parse_program(&mut local_arena);
                    (local_arena, parser.diagnostics)
                }));
            }
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        let initial_len = master_arena.decl_list.len() as u32;
        let mut all_diagnostics = Vec::new();
        for (local_arena, diags) in results {
            all_diagnostics.extend(diags);
            master_arena.merge(local_arena);
        }
        let final_len = master_arena.decl_list.len() as u32;
        let decls = List::new(initial_len, final_len - initial_len);
        (decls, all_diagnostics)
    }
}

#[inline]
pub fn is_top_level_decl_boundary(tokens: &[Token], src: &str, i: usize) -> bool {
    if i >= tokens.len() {
        return false;
    }
    let tok = tokens[i];
    let is_decl_starter = matches!(
        tok.kind(),
        TokenKind::Fn
            | TokenKind::Const
            | TokenKind::Struct
            | TokenKind::Enum
            | TokenKind::Table
            | TokenKind::Sys
            | TokenKind::View
            | TokenKind::Proto
            | TokenKind::Bind
            | TokenKind::Use
            | TokenKind::Pipeline
    );
    if !is_decl_starter {
        return false;
    }
    let start = tok.start() as usize;
    if start == 0 || (start == 3 && src.as_bytes().starts_with(b"\xef\xbb\xbf")) {
        return true;
    }
    let src_bytes = src.as_bytes();
    if start <= src_bytes.len() && src_bytes[start - 1] == b'\n' {
        return true;
    }
    false
}

pub fn find_chunk_boundaries(tokens: &[Token], src: &str, num_chunks: usize) -> Vec<(usize, usize)> {
    if tokens.is_empty() || num_chunks <= 1 {
        return vec![(0, tokens.len())];
    }

    let t_len = tokens.len();
    let mut boundaries = Vec::with_capacity(num_chunks + 1);
    boundaries.push(0);

    for k in 1..num_chunks {
        let target = (t_len * k) / num_chunks;
        let mut found = None;

        // Search forward from target
        for pos in target..t_len {
            if is_top_level_decl_boundary(tokens, src, pos) {
                found = Some(pos);
                break;
            }
        }

        // If not found forward, search backward from target
        if found.is_none() {
            let prev_bound = *boundaries.last().unwrap();
            if target > prev_bound + 1 {
                for pos in (prev_bound + 1..target).rev() {
                    if is_top_level_decl_boundary(tokens, src, pos) {
                        found = Some(pos);
                        break;
                    }
                }
            }
        }

        if let Some(b) = found {
            if b > *boundaries.last().unwrap() && b < t_len {
                boundaries.push(b);
            }
        }
    }

    boundaries.push(t_len);

    let mut chunks = Vec::with_capacity(boundaries.len() - 1);
    for i in 0..boundaries.len() - 1 {
        let start = boundaries[i];
        let end = boundaries[i + 1];
        if start < end {
            chunks.push((start, end));
        }
    }
    if chunks.is_empty() {
        chunks.push((0, t_len));
    }
    chunks
}
