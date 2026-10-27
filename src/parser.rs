use crate::ast::*;
use crate::token::{TokenKind, Tokens};

#[inline(always)]
fn parse_int_bytes(bytes: &[u8]) -> i128 {
    let mut val: i128 = 0;
    let mut neg = false;
    for &b in bytes {
        if b == b'-' {
            neg = true;
        } else if b >= b'0' && b <= b'9' {
            val = val * 10 + (b - b'0') as i128;
        }
    }
    if neg { -val } else { val }
}

pub struct Parser<'a> {
    tokens: &'a Tokens,
    src: &'a str,
    pos: usize,
}

impl<'a> Parser<'a> {
    pub fn new(tokens: &'a Tokens, src: &'a str) -> Self {
        Self { tokens, src, pos: 0 }
    }

    pub fn parse_program(&mut self, arena: &mut AstArena) -> List<DeclId> {
        let mut decls = Vec::with_capacity(32);
        while !self.is_at_end() {
            let prev_pos = self.pos;
            self.skip_newlines();
            if self.is_at_end() {
                break;
            }
            if let Some(decl) = self.parse_decl(arena) {
                decls.push(decl);
            } else {
                self.advance();
            }
            if self.pos == prev_pos {
                self.advance();
            }
        }
        arena.alloc_decl_list(decls)
    }

    fn peek(&self) -> TokenKind {
        if self.pos < self.tokens.len() {
            self.tokens[self.pos].kind
        } else {
            TokenKind::Eof
        }
    }

    fn span(&self) -> (u32, u32) {
        if self.pos < self.tokens.len() {
            (self.tokens[self.pos].start, self.tokens[self.pos].len)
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

    fn expect(&mut self, kind: TokenKind) -> bool {
        self.match_kind(kind)
    }

    fn skip_newlines(&mut self) {
        while self.peek() == TokenKind::Newline {
            self.advance();
        }
    }

    fn parse_decl(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        match self.peek() {
            TokenKind::Use => self.parse_use(arena),
            TokenKind::Struct => self.parse_struct(arena),
            TokenKind::Enum => self.parse_enum(arena),
            TokenKind::Fn => self.parse_fn(arena),
            TokenKind::Table => self.parse_table(arena),
            TokenKind::Sys => self.parse_sys(arena),
            TokenKind::View => self.parse_view(arena),
            TokenKind::Proto => self.parse_proto(arena),
            TokenKind::Bind => self.parse_bind(arena),
            _ => None,
        }
    }

    fn parse_use(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let start = self.span().0;
        let mut len = self.span().1;
        while !self.is_at_end() && self.peek() != TokenKind::Newline {
            len = self.tokens[self.pos].start + self.tokens[self.pos].len - start;
            self.advance();
        }
        Some(arena.alloc_decl(DeclKind::Use((start, len))))
    }

    fn parse_struct(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let mut fields = Vec::new();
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
                if self.expect(TokenKind::Ident) {
                    self.expect(TokenKind::Colon);
                    let ty = self.parse_type(arena)?;
                    fields.push(Param {
                        is_ref,
                        is_mut,
                        is_own,
                        name: fname_span,
                        ty,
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
        let fields = arena.alloc_params(fields);
        Some(arena.alloc_decl(DeclKind::Struct {
            name: name_span,
            fields,
        }))
    }

    fn parse_enum(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let mut variants = Vec::new();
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
                        let mut types = Vec::new();
                        while !self.is_at_end() && self.peek() != TokenKind::RParen {
                            let iprev = self.pos;
                            if let Some(t) = self.parse_type(arena) {
                                types.push(t);
                            }
                            if !self.match_kind(TokenKind::Comma) {
                                break;
                            }
                            if self.pos == iprev {
                                self.advance();
                            }
                        }
                        self.expect(TokenKind::RParen);
                        payload = Some(arena.alloc_type_list(types));
                    }
                    variants.push(EnumVariant {
                        name: vname,
                        payload,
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
        let variants = arena.alloc_variants(variants);
        Some(arena.alloc_decl(DeclKind::Enum {
            name: name_span,
            variants,
        }))
    }

    fn parse_set_block_items(&mut self, arena: &mut AstArena) -> Vec<SetParam> {
        let mut set_params = Vec::new();
        self.expect(TokenKind::Colon);
        self.skip_newlines();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                let sname_span = self.span();
                if self.expect(TokenKind::Ident) {
                    self.expect(TokenKind::Colon);
                    if let Some(ty) = self.parse_type(arena) {
                        self.expect(TokenKind::Eq);
                        if let Some(default_val) = self.parse_expr(arena, 0) {
                            set_params.push(SetParam {
                                name: sname_span,
                                ty,
                                default_val,
                            });
                        }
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
        set_params
    }

    fn parse_fn(&mut self, arena: &mut AstArena) -> Option<DeclId> {
        self.advance();
        let name_span = self.span();
        self.expect(TokenKind::Ident);
        self.expect(TokenKind::LParen);

        let mut params = Vec::new();
        while !self.is_at_end() && self.peek() != TokenKind::RParen {
            let prev_pos = self.pos;
            let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
            let is_mut = self.match_kind(TokenKind::Mut);
            let is_own = self.match_kind(TokenKind::Own);
            let pname = self.span();
            if self.expect(TokenKind::Ident) {
                self.expect(TokenKind::Colon);
                if let Some(ty) = self.parse_type(arena) {
                    params.push(Param {
                        is_ref,
                        is_mut,
                        is_own,
                        name: pname,
                        ty,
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

        let mut return_type = None;
        if self.match_kind(TokenKind::Arrow) {
            return_type = self.parse_type(arena);
        }

        let mut from_source = None;
        if self.match_kind(TokenKind::From) {
            from_source = Some(self.span());
            self.expect(TokenKind::Ident);
        }

        let mut set_params = Vec::new();
        if self.match_kind(TokenKind::Set) {
            set_params = self.parse_set_block_items(arena);
        }

        self.skip_newlines();
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let mut stmts = Vec::new();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                if self.match_kind(TokenKind::Set) {
                    if self.peek() == TokenKind::Colon {
                        let items = self.parse_set_block_items(arena);
                        set_params.extend(items);
                    } else {
                        let sname_span = self.span();
                        if self.expect(TokenKind::Ident) {
                            self.expect(TokenKind::Colon);
                            if let Some(ty) = self.parse_type(arena) {
                                self.expect(TokenKind::Eq);
                                if let Some(default_val) = self.parse_expr(arena, 0) {
                                    set_params.push(SetParam {
                                        name: sname_span,
                                        ty,
                                        default_val,
                                    });
                                }
                            }
                        }
                    }
                    self.skip_newlines();
                } else {
                    break;
                }
            }

            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                if let Some(stmt) = self.parse_stmt(arena) {
                    stmts.push(stmt);
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }

        let body = arena.alloc_stmt_list(stmts);
        let params = arena.alloc_params(params);
        let set_params = arena.alloc_set_params(set_params);
        Some(arena.alloc_decl(DeclKind::Function {
            name: name_span,
            params,
            return_type,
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
                let cap_ident = self.tokens.get_str(self.pos, self.src);
                if cap_ident == "cap" {
                    self.advance();
                    self.expect(TokenKind::Eq);
                    if self.peek() == TokenKind::IntLit {
                        let start = self.tokens[self.pos].start as usize;
                        let len = self.tokens[self.pos].len as usize;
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

        let mut fields = Vec::new();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                let fname_span = self.span();
                if self.expect(TokenKind::Ident) {
                    self.expect(TokenKind::Colon);
                    let ty = self.parse_type(arena)?;
                    fields.push(Param {
                        is_ref: false,
                        is_mut: false,
                        is_own: false,
                        name: fname_span,
                        ty,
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
        let fields = arena.alloc_params(fields);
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

        let mut params = Vec::new();
        while !self.is_at_end() && self.peek() != TokenKind::RParen {
            let prev_pos = self.pos;
            let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
            let is_mut = self.match_kind(TokenKind::Mut);
            let is_own = self.match_kind(TokenKind::Own);
            let pname = self.span();
            if self.expect(TokenKind::Ident) {
                self.expect(TokenKind::Colon);
                if let Some(ty) = self.parse_type(arena) {
                    params.push(Param {
                        is_ref,
                        is_mut,
                        is_own,
                        name: pname,
                        ty,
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
        let body = self.parse_block(arena);
        let params = arena.alloc_params(params);
        Some(arena.alloc_decl(DeclKind::Sys {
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

        let mut fields = Vec::new();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                let fname_span = self.span();
                if self.expect(TokenKind::Ident) {
                    self.expect(TokenKind::Colon);
                    let ty = self.parse_type(arena)?;
                    fields.push(Param {
                        is_ref: false,
                        is_mut: false,
                        is_own: false,
                        name: fname_span,
                        ty,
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
        let fields = arena.alloc_params(fields);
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

        let mut slots = Vec::new();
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
                        let mut params = Vec::new();
                        while !self.is_at_end() && self.peek() != TokenKind::RParen {
                            let prev_p = self.pos;
                            let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
                            let is_mut = self.match_kind(TokenKind::Mut);
                            let is_own = self.match_kind(TokenKind::Own);
                            let pname = self.span();
                            if self.expect(TokenKind::Ident) {
                                self.expect(TokenKind::Colon);
                                if let Some(ty) = self.parse_type(arena) {
                                    params.push(Param {
                                        is_ref,
                                        is_mut,
                                        is_own,
                                        name: pname,
                                        ty,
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
                        let mut reads = Vec::new();
                        if self.match_kind(TokenKind::Reads) {
                            self.expect(TokenKind::LParen);
                            while !self.is_at_end() && self.peek() != TokenKind::RParen {
                                reads.push(self.span());
                                self.expect(TokenKind::Ident);
                                if !self.match_kind(TokenKind::Comma) {
                                    break;
                                }
                            }
                            self.expect(TokenKind::RParen);
                        }
                        let mut writes = Vec::new();
                        if self.match_kind(TokenKind::Writes) {
                            self.expect(TokenKind::LParen);
                            while !self.is_at_end() && self.peek() != TokenKind::RParen {
                                writes.push(self.span());
                                self.expect(TokenKind::Ident);
                                if !self.match_kind(TokenKind::Comma) {
                                    break;
                                }
                            }
                            self.expect(TokenKind::RParen);
                        }
                        let params = arena.alloc_params(params);
                        let reads = arena.alloc_span_list(reads);
                        let writes = arena.alloc_span_list(writes);
                        slots.push(ProtoSlot {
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
        let slots = arena.alloc_proto_slots(slots);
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

        let mut mappings = Vec::new();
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
                    mappings.push(BindMapping { slot, sys_fn });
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
        let mappings = arena.alloc_bind_mappings(mappings);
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

        let name_span = self.span();
        if self.expect(TokenKind::Ident) {
            if self.match_kind(TokenKind::LBracket) {
                let mut type_args = Vec::new();
                while !self.is_at_end() && self.peek() != TokenKind::RBracket {
                    let prev_pos = self.pos;
                    if let Some(t) = self.parse_type(arena) {
                        type_args.push(t);
                    }
                    if !self.match_kind(TokenKind::Comma) {
                        break;
                    }
                    if self.pos == prev_pos {
                        self.advance();
                    }
                }
                self.expect(TokenKind::RBracket);
                let type_args = arena.alloc_type_list(type_args);
                Some(arena.alloc_type(TypeKind::Generic(name_span, type_args)))
            } else {
                Some(arena.alloc_type(TypeKind::Named(name_span)))
            }
        } else {
            None
        }
    }

    fn parse_block(&mut self, arena: &mut AstArena) -> List<StmtId> {
        let mut stmts = Vec::new();
        self.skip_newlines();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                if let Some(stmt) = self.parse_stmt(arena) {
                    stmts.push(stmt);
                }
                self.skip_newlines();
                if self.pos == prev_pos {
                    self.advance();
                }
            }
            self.match_kind(TokenKind::Dedent);
        }
        arena.alloc_stmt_list(stmts)
    }

    fn parse_stmt(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        match self.peek() {
            TokenKind::Mut | TokenKind::Ref | TokenKind::Borrow | TokenKind::Own => self.parse_var_decl(arena),
            TokenKind::If => self.parse_if(arena),
            TokenKind::Loop => self.parse_loop(arena),
            TokenKind::Match => self.parse_match_stmt(arena),
            TokenKind::Return => self.parse_return(arena),
            TokenKind::Scope => self.parse_scope(arena),
            TokenKind::Parallel | TokenKind::Gpu => self.parse_parallel(arena),
            TokenKind::With => self.parse_with(arena),
            TokenKind::Break => {
                self.advance();
                Some(arena.alloc_stmt(StmtKind::Break))
            }
            TokenKind::Continue => {
                self.advance();
                Some(arena.alloc_stmt(StmtKind::Continue))
            }
            _ => self.parse_expr_or_assign(arena),
        }
    }

    fn parse_var_decl(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        let is_mut = self.match_kind(TokenKind::Mut);
        let is_ref = self.match_kind(TokenKind::Borrow) || self.match_kind(TokenKind::Ref);
        let _is_own = self.match_kind(TokenKind::Own);
        let name_span = self.span();
        if !self.expect(TokenKind::Ident) {
            return None;
        }

        let mut ty = None;
        if self.match_kind(TokenKind::Colon) {
            ty = self.parse_type(arena);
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

    fn parse_if(&mut self, arena: &mut AstArena) -> Option<StmtId> {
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
                let then_branch = self.parse_block(arena);
                let mut else_branch = List::EMPTY;
                self.skip_newlines();
                if self.match_kind(TokenKind::Else) {
                    self.expect(TokenKind::Colon);
                    else_branch = self.parse_block(arena);
                }
                let if_expr = arena.alloc_expr(ExprKind::IfLet(pat, expr, then_branch, else_branch));
                return Some(arena.alloc_stmt(StmtKind::Expr(if_expr)));
            }
            self.pos = saved_pos;
        }

        let cond = self.parse_expr(arena, 0)?;
        self.expect(TokenKind::Colon);
        let then_branch = self.parse_block(arena);
        let mut else_branch = List::EMPTY;
        self.skip_newlines();
        if self.match_kind(TokenKind::Else) {
            self.expect(TokenKind::Colon);
            else_branch = self.parse_block(arena);
        }

        let if_expr = arena.alloc_expr(ExprKind::If(cond, then_branch, else_branch));
        Some(arena.alloc_stmt(StmtKind::Expr(if_expr)))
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

        if self.peek() == TokenKind::Ident && self.pos + 1 < self.tokens.len() && self.tokens[self.pos + 1].kind == TokenKind::In {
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

    fn parse_parallel(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        let is_gpu = self.match_kind(TokenKind::Gpu);
        self.expect(TokenKind::Parallel);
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
        let target = self.parse_expr(arena, 0)?;
        self.expect(TokenKind::Colon);
        let body = self.parse_block(arena);
        Some(arena.alloc_stmt(StmtKind::With {
            is_mut,
            target,
            body,
        }))
    }

    fn parse_match_stmt(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        self.advance();
        let expr = self.parse_expr(arena, 0)?;
        self.expect(TokenKind::Colon);
        self.skip_newlines();

        let mut arms = Vec::new();
        if self.match_kind(TokenKind::Indent) {
            while !self.is_at_end() && self.peek() != TokenKind::Dedent {
                let prev_pos = self.pos;
                self.skip_newlines();
                if self.peek() == TokenKind::Dedent {
                    break;
                }
                if let Some(pat) = self.parse_pattern(arena) {
                    self.expect(TokenKind::Colon);
                    let body = self.parse_block(arena);
                    arms.push(MatchArm { pat, body });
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

        let arms = arena.alloc_match_arms(arms);
        let match_expr = arena.alloc_expr(ExprKind::Match(expr, arms));
        Some(arena.alloc_stmt(StmtKind::Expr(match_expr)))
    }

    fn parse_return(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        self.advance();
        if self.peek() == TokenKind::Newline || self.peek() == TokenKind::Dedent || self.peek() == TokenKind::Eof {
            Some(arena.alloc_stmt(StmtKind::Return(None)))
        } else {
            let expr = self.parse_expr(arena, 0);
            Some(arena.alloc_stmt(StmtKind::Return(expr)))
        }
    }

    fn parse_expr_or_assign(&mut self, arena: &mut AstArena) -> Option<StmtId> {
        let is_ident = self.peek() == TokenKind::Ident;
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
        } else if is_ident && self.peek() == TokenKind::Colon && self.pos == start_pos + 1 {
            let name_span = self.tokens[start_pos].start;
            let name_len = self.tokens[start_pos].len;
            self.advance();
            let ty = self.parse_type(arena);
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
        } else {
            Some(arena.alloc_stmt(StmtKind::Expr(expr)))
        }
    }

    fn parse_pattern(&mut self, arena: &mut AstArena) -> Option<PatternId> {
        let first_span = self.span();
        if self.expect(TokenKind::Ident) {
            if self.match_kind(TokenKind::Dot) {
                let second_span = self.span();
                if self.expect(TokenKind::Ident) {
                    if self.match_kind(TokenKind::LParen) {
                        let mut sub_pats = Vec::new();
                        while !self.is_at_end() && self.peek() != TokenKind::RParen {
                            let prev_pos = self.pos;
                            if let Some(p) = self.parse_pattern(arena) {
                                sub_pats.push(p);
                            }
                            if !self.match_kind(TokenKind::Comma) {
                                break;
                            }
                            if self.pos == prev_pos {
                                self.advance();
                            }
                        }
                        self.expect(TokenKind::RParen);
                        let sub_pats = arena.alloc_pattern_list(sub_pats);
                        return Some(arena.alloc_pattern(PatternKind::TupleOrCall(
                            second_span,
                            sub_pats,
                        )));
                    }
                    return Some(arena.alloc_pattern(PatternKind::Path(first_span, second_span)));
                }
            } else if self.match_kind(TokenKind::LParen) {
                let mut sub_pats = Vec::new();
                while !self.is_at_end() && self.peek() != TokenKind::RParen {
                    let prev_pos = self.pos;
                    if let Some(p) = self.parse_pattern(arena) {
                        sub_pats.push(p);
                    }
                    if !self.match_kind(TokenKind::Comma) {
                        break;
                    }
                    if self.pos == prev_pos {
                        self.advance();
                    }
                }
                self.expect(TokenKind::RParen);
                let sub_pats = arena.alloc_pattern_list(sub_pats);
                return Some(arena.alloc_pattern(PatternKind::TupleOrCall(
                    first_span,
                    sub_pats,
                )));
            }
            Some(arena.alloc_pattern(PatternKind::Ident(first_span)))
        } else {
            None
        }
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
                | TokenKind::DotDot => {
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
                        _ => unreachable!(),
                    };
                    left = arena.alloc_expr(ExprKind::Binary(op, left, right));
                }
                TokenKind::LParen => {
                    self.advance();
                    let mut args = Vec::new();
                    let mut named_args = Vec::new();
                    let mut is_named = false;

                    while !self.is_at_end() && self.peek() != TokenKind::RParen {
                        let prev_pos = self.pos;
                        if self.peek() == TokenKind::Ident && self.pos + 1 < self.tokens.len() && self.tokens[self.pos + 1].kind == TokenKind::Colon {
                            is_named = true;
                            let nspan = self.span();
                            self.advance();
                            self.advance();
                            if let Some(val) = self.parse_expr(arena, 0) {
                                named_args.push(NamedArg {
                                    name: nspan,
                                    value: val,
                                });
                            }
                        } else if let Some(arg) = self.parse_expr(arena, 0) {
                            args.push(arg);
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
                        let named_args = arena.alloc_named_args(named_args);
                        left = arena.alloc_expr(ExprKind::NamedCall(left, named_args));
                    } else {
                        let args = arena.alloc_expr_list(args);
                        left = arena.alloc_expr(ExprKind::Call(left, args));
                    }
                }
                TokenKind::Dot => {
                    self.advance();
                    let name_span = self.span();
                    if self.expect(TokenKind::Ident) {
                        if self.peek() == TokenKind::LParen {
                            self.advance();
                            let mut args = Vec::new();
                            while !self.is_at_end() && self.peek() != TokenKind::RParen {
                                let prev_pos = self.pos;
                                if let Some(arg) = self.parse_expr(arena, 0) {
                                    args.push(arg);
                                }
                                if !self.match_kind(TokenKind::Comma) {
                                    break;
                                }
                                if self.pos == prev_pos {
                                    self.advance();
                                }
                            }
                            self.expect(TokenKind::RParen);
                            let args = arena.alloc_expr_list(args);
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
                            let mut types = Vec::new();
                            if let Some(ty) = self.expr_to_type(idx_expr, arena) {
                                types.push(ty);
                            }
                            while !self.is_at_end() && self.peek() != TokenKind::RBracket {
                                let prev_pos = self.pos;
                                self.match_kind(TokenKind::Comma);
                                if let Some(t) = self.parse_type(arena) {
                                    types.push(t);
                                }
                                if self.pos == prev_pos {
                                    self.advance();
                                }
                            }
                            self.expect(TokenKind::RBracket);
                            let types = arena.alloc_type_list(types);
                            left = arena.alloc_expr(ExprKind::GenericInst(left, types));
                        }
                    }
                }
                TokenKind::Question => {
                    self.advance();
                    left = arena.alloc_expr(ExprKind::Try(left));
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
                let start = self.tokens[self.pos].start as usize;
                let len = self.tokens[self.pos].len as usize;
                self.advance();
                let bytes = &self.src.as_bytes()[start..start + len];
                let val = parse_int_bytes(bytes);
                Some(arena.alloc_expr(ExprKind::IntLit(val)))
            }
            TokenKind::FloatLit => {
                let text = self.tokens.get_str(self.pos, self.src);
                self.advance();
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
            TokenKind::Ident => {
                let span = self.span();
                self.advance();
                if self.peek() == TokenKind::Dot {
                    let mut path = vec![span];
                    while self.peek() == TokenKind::Dot {
                        self.advance();
                        let ispan = self.span();
                        if self.expect(TokenKind::Ident) {
                            path.push(ispan);
                        } else {
                            break;
                        }
                    }
                    if path.len() > 1 && self.peek() != TokenKind::LParen {
                        let path = arena.alloc_span_list(path);
                        Some(arena.alloc_expr(ExprKind::Path(path)))
                    } else if path.len() > 1 {
                        let last = path.pop().unwrap();
                        let path = arena.alloc_span_list(path);
                        let base = arena.alloc_expr(ExprKind::Path(path));
                        self.advance();
                        let mut args = Vec::new();
                        while !self.is_at_end() && self.peek() != TokenKind::RParen {
                            let prev_pos = self.pos;
                            if let Some(arg) = self.parse_expr(arena, 0) {
                                args.push(arg);
                            }
                            if !self.match_kind(TokenKind::Comma) {
                                break;
                            }
                            if self.pos == prev_pos {
                                self.advance();
                            }
                        }
                        self.expect(TokenKind::RParen);
                        let args = arena.alloc_expr_list(args);
                        Some(arena.alloc_expr(ExprKind::MethodCall(base, last, args)))
                    } else {
                        Some(arena.alloc_expr(ExprKind::Ident(span.0, span.1)))
                    }
                } else {
                    Some(arena.alloc_expr(ExprKind::Ident(span.0, span.1)))
                }
            }
            TokenKind::Minus => {
                self.advance();
                let sub = self.parse_expr(arena, 7)?;
                Some(arena.alloc_expr(ExprKind::Unary(UnaryOp::Neg, sub)))
            }
            TokenKind::Ref | TokenKind::Borrow => {
                self.advance();
                let sub = self.parse_expr(arena, 7)?;
                Some(arena.alloc_expr(ExprKind::Unary(UnaryOp::Ref, sub)))
            }
            TokenKind::Mut => {
                self.advance();
                let sub = self.parse_expr(arena, 7)?;
                Some(arena.alloc_expr(ExprKind::Unary(UnaryOp::Mut, sub)))
            }
            TokenKind::Spawn => {
                self.advance();
                let sub = self.parse_expr(arena, 6)?;
                Some(arena.alloc_expr(ExprKind::Spawn(sub)))
            }
            TokenKind::Bang => {
                self.advance();
                let sub = self.parse_expr(arena, 7)?;
                Some(arena.alloc_expr(ExprKind::Unary(UnaryOp::Not, sub)))
            }
            TokenKind::LParen => {
                self.advance();
                let expr = self.parse_expr(arena, 0)?;
                self.expect(TokenKind::RParen);
                Some(expr)
            }
            _ => None,
        }
    }

    fn peek_precedence(&self) -> u8 {
        match self.peek() {
            TokenKind::DotDot => 1,
            TokenKind::EqEq | TokenKind::NotEq | TokenKind::Lt | TokenKind::Gt | TokenKind::LtEq | TokenKind::GtEq => 2,
            TokenKind::Plus | TokenKind::Minus => 3,
            TokenKind::Star | TokenKind::Slash | TokenKind::Percent => 4,
            TokenKind::Question => 5,
            TokenKind::LParen | TokenKind::Dot | TokenKind::LBracket => 6,
            _ => 0,
        }
    }

    fn is_at_end(&self) -> bool {
        self.pos >= self.tokens.len() || self.tokens[self.pos].kind == TokenKind::Eof
    }
}
