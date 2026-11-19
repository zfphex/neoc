use std::path::Path;
use crate::ast::*;
use crate::token::TokenKind;
use super::json::escape_json;
use super::protocol::path_to_uri;
use super::state::{position_for_offset, token_at_position, ServerState};

pub fn find_definition(state: &mut ServerState, uri: &str, line: u32, col: u32) -> Option<String> {
    let analysis = state.analyze(uri)?;
    let offset = super::state::file_and_offset_for_position(analysis, uri, line, col)?;
    let (tok_idx, kind, _span, text) = token_at_position(analysis, uri, line, col)?;

    // Special case: cursor on module name in 'use module'
    if kind == TokenKind::Ident && tok_idx > 0 {
        let prev_tok = analysis.tokens.get(tok_idx - 1);
        if prev_tok.kind() == TokenKind::Use {
            for file in &analysis.tokens.source_map.files {
                let file_path = Path::new(&file.name);
                let stem = file_path.file_stem().and_then(|s| s.to_str()).unwrap_or("");
                if stem == text {
                    let target_uri = path_to_uri(file_path);
                    return Some(format!(
                        r#"{{"uri":"{}","range":{{"start":{{"line":0,"character":0}},"end":{{"line":0,"character":0}}}}}}"#,
                        escape_json(&target_uri)
                    ));
                }
            }
        }
    }

    if kind != TokenKind::Ident {
        return None;
    }

    let ident = text;
    let prev_tok = if tok_idx > 0 { Some(analysis.tokens.get(tok_idx - 1)) } else { None };
    let next_tok = if tok_idx + 1 < analysis.tokens.len() { Some(analysis.tokens.get(tok_idx + 1)) } else { None };

    let prev_is_fn = prev_tok.map(|t| t.kind()) == Some(TokenKind::Fn);
    let prev_is_struct = prev_tok.map(|t| t.kind()) == Some(TokenKind::Struct);
    let prev_is_dot = prev_tok.map(|t| t.kind()) == Some(TokenKind::Dot);
    let next_is_paren = next_tok.map(|t| t.kind()) == Some(TokenKind::LParen);
    let next_is_colon = next_tok.map(|t| t.kind()) == Some(TokenKind::Colon);

    let mut target_span = None;

    // 1. Set builder method: .x(30.0) or .width(350.0)
    if prev_is_dot && target_span.is_none() {
        if let Some(target) = super::state::find_set_builder_target(analysis, tok_idx) {
            target_span = Some(target.span);
        }
    }

    // 2. Function declaration or function call: fn foo(...) or foo(...)
    if (prev_is_fn || next_is_paren) && target_span.is_none() {
        for &did in &analysis.decls {
            let decl = &analysis.arena.decls[did.0 as usize];
            if let DeclKind::Function { name, .. } | DeclKind::Sys { name, .. } | DeclKind::Pipeline { name, .. } = decl {
                let fn_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if fn_name == ident {
                    target_span = Some(*name);
                    break;
                }
            } else if let DeclKind::Struct { name, .. } = decl {
                let s_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if s_name == ident {
                    target_span = Some(*name);
                    break;
                }
            }
        }
    }

    // 2. Struct declaration: struct Foo
    if prev_is_struct && target_span.is_none() {
        for &did in &analysis.decls {
            let decl = &analysis.arena.decls[did.0 as usize];
            if let DeclKind::Struct { name, .. } = decl {
                let s_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if s_name == ident {
                    target_span = Some(*name);
                    break;
                }
            }
        }
    }

    // 3. Member access or struct field position: obj.field or field: val or .x(...) set builder
    if (prev_is_dot || (next_is_colon && !prev_is_fn)) && target_span.is_none() {
        if prev_is_dot {
            if let Some(target) = super::state::find_set_builder_target(analysis, tok_idx) {
                target_span = Some(target.span);
            }
        }
        // If next_is_colon, check if it's a function parameter first (e.g. fn foo(ident: type))
        if target_span.is_none() && next_is_colon {
            if let Some(scope_items) = super::state::find_enclosing_function_scope(analysis, offset) {
                for item in &scope_items {
                    if item.name == ident && item.is_param {
                        target_span = Some(item.span);
                        break;
                    }
                }
            }
        }
        if target_span.is_none() {
            for &did in &analysis.decls {
                let decl = &analysis.arena.decls[did.0 as usize];
                match decl {
                    DeclKind::Struct { fields, .. } | DeclKind::View { fields, .. } => {
                        for f in analysis.arena.param_slice(*fields) {
                            let f_name = &analysis.combined_src[f.name.0 as usize..f.name.0 as usize + f.name.1 as usize];
                            if f_name == ident {
                                target_span = Some(f.name);
                                break;
                            }
                        }
                    }
                    DeclKind::Table { fields, .. } => {
                        for f in analysis.arena.table_field_slice(*fields) {
                            let f_name = &analysis.combined_src[f.name.0 as usize..f.name.0 as usize + f.name.1 as usize];
                            if f_name == ident {
                                target_span = Some(f.name);
                                break;
                            }
                        }
                    }
                    _ => {}
                }
                if target_span.is_some() {
                    break;
                }
            }
        }
    }

    // 4. Standard variable or parameter reference: check local scope FIRST
    if target_span.is_none() {
        if let Some(scope_items) = super::state::find_enclosing_function_scope(analysis, offset) {
            for item in &scope_items {
                if item.name == ident {
                    target_span = Some(item.span);
                    break;
                }
            }
        }
    }

    // 5. Search top-level declarations in arena if not found in local scope
    if target_span.is_none() {
        for &did in &analysis.decls {
        let decl = &analysis.arena.decls[did.0 as usize];
        match decl {
            DeclKind::Const { name, .. } => {
                let c_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if c_name == ident {
                    target_span = Some(*name);
                    break;
                }
            }
            DeclKind::Function { name, params, .. } => {
                let fn_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if fn_name == ident {
                    target_span = Some(*name);
                    break;
                }
                // Check if cursor is on this function's parameters
                let p_slice = analysis.arena.param_slice(*params);
                for p in p_slice {
                    let p_name = &analysis.combined_src[p.name.0 as usize..p.name.0 as usize + p.name.1 as usize];
                    if p_name == ident {
                        target_span = Some(p.name);
                        break;
                    }
                }
                if target_span.is_some() {
                    break;
                }
            }
            DeclKind::Struct { name, fields, .. } => {
                let s_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if s_name == ident {
                    target_span = Some(*name);
                    break;
                }
                let f_slice = analysis.arena.param_slice(*fields);
                for f in f_slice {
                    let f_name = &analysis.combined_src[f.name.0 as usize..f.name.0 as usize + f.name.1 as usize];
                    if f_name == ident {
                        target_span = Some(f.name);
                        break;
                    }
                }
                if target_span.is_some() {
                    break;
                }
            }
            DeclKind::Enum { name, variants } => {
                let e_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if e_name == ident {
                    target_span = Some(*name);
                    break;
                }
                let v_slice = analysis.arena.variant_slice(*variants);
                for v in v_slice {
                    let v_name = &analysis.combined_src[v.name.0 as usize..v.name.0 as usize + v.name.1 as usize];
                    if v_name == ident {
                        target_span = Some(v.name);
                        break;
                    }
                }
                if target_span.is_some() {
                    break;
                }
            }
            DeclKind::Flags { name, variants, .. } => {
                let f_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if f_name == ident {
                    target_span = Some(*name);
                    break;
                }
                let v_slice = analysis.arena.flag_variant_slice(*variants);
                for v in v_slice {
                    let v_name = &analysis.combined_src[v.name.0 as usize..v.name.0 as usize + v.name.1 as usize];
                    if v_name == ident {
                        target_span = Some(v.name);
                        break;
                    }
                }
                if target_span.is_some() {
                    break;
                }
            }
            DeclKind::Table { name, fields, .. } => {
                let t_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if t_name == ident {
                    target_span = Some(*name);
                    break;
                }
                let f_slice = analysis.arena.table_field_slice(*fields);
                for f in f_slice {
                    let f_name = &analysis.combined_src[f.name.0 as usize..f.name.0 as usize + f.name.1 as usize];
                    if f_name == ident {
                        target_span = Some(f.name);
                        break;
                    }
                }
                if target_span.is_some() {
                    break;
                }
            }
            DeclKind::View { name, fields } => {
                let v_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if v_name == ident {
                    target_span = Some(*name);
                    break;
                }
                let f_slice = analysis.arena.param_slice(*fields);
                for f in f_slice {
                    let f_name = &analysis.combined_src[f.name.0 as usize..f.name.0 as usize + f.name.1 as usize];
                    if f_name == ident {
                        target_span = Some(f.name);
                        break;
                    }
                }
                if target_span.is_some() {
                    break;
                }
            }
            DeclKind::Proto { name, slots } => {
                let p_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if p_name == ident {
                    target_span = Some(*name);
                    break;
                }
                let s_slice = analysis.arena.proto_slot_slice(*slots);
                for s in s_slice {
                    let slot_name = &analysis.combined_src[s.name.0 as usize..s.name.0 as usize + s.name.1 as usize];
                    if slot_name == ident {
                        target_span = Some(s.name);
                        break;
                    }
                }
                if target_span.is_some() {
                    break;
                }
            }
            DeclKind::Sys { name, .. } | DeclKind::Pipeline { name, .. } => {
                let s_name = &analysis.combined_src[name.0 as usize..name.0 as usize + name.1 as usize];
                if s_name == ident {
                    target_span = Some(*name);
                    break;
                }
            }
            DeclKind::Use(_) | DeclKind::Bind { .. } => {}
        }
    }
    }

    // Fallback: check set parameters across all functions
    if target_span.is_none() {
        for f in &analysis.sema.functions {
            if let Some(sp) = f.set_params.iter().find(|p| p.name == ident) {
                target_span = Some(sp.span);
                break;
            }
        }
    }

    // 2. If not found in declarations, search local variable assignment (e.g. ident = ...)
    if target_span.is_none() {
        for (i, tok) in analysis.tokens.as_slice().iter().enumerate() {
            if tok.kind() == TokenKind::Ident && i + 1 < analysis.tokens.len() {
                let next_tok = analysis.tokens.get(i + 1);
                if next_tok.kind() == TokenKind::Eq {
                    let tok_text = &analysis.combined_src[tok.start() as usize..(tok.start() + tok.len()) as usize];
                    if tok_text == ident {
                        target_span = Some((tok.start(), tok.len()));
                        break;
                    }
                }
            }
        }
    }

    let (tgt_offset, tgt_len) = target_span?;
    let (target_uri, start_line, start_col) = position_for_offset(analysis, tgt_offset)?;
    let end_col = start_col + tgt_len;

    Some(format!(
        r#"{{"uri":"{}","range":{{"start":{{"line":{},"character":{}}},"end":{{"line":{},"character":{}}}}}}}"#,
        escape_json(&target_uri),
        start_line,
        start_col,
        start_line,
        end_col
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_go_to_definition_user_and_builtins() {
        let mut state = ServerState::new();
        let uri = "file:///def_test.neo";
        let src = r#"fn user_helper() -> i32:
    return 42

fn main() -> i64:
    x = user_helper()
    c = clock_cycles()
    return 0
"#;
        state.set_document(uri, src.to_string());

        // Line 4: `    x = user_helper()` (user_helper at col 10)
        let def_user = find_definition(&mut state, uri, 4, 10).expect("must find definition for user_helper");
        assert!(def_user.contains("def_test.neo"), "user_helper must resolve to local document: {}", def_user);

        // Line 5: `    c = clock_cycles()` (inlined builtins return None as intended)
        let def_clock = find_definition(&mut state, uri, 5, 10);
        assert!(def_clock.is_none(), "inlined builtins return None for definition");
    }
}
