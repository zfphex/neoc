use rustc_hash::FxHashMap;
use crate::ast::DeclKind;
use crate::token::TokenKind;
use super::state::ServerState;

pub const LEGEND_TYPES: &[&str] = &[
    "keyword",    // 0
    "type",       // 1
    "function",   // 2
    "struct",     // 3
    "parameter",  // 4
    "variable",   // 5
    "property",   // 6
    "string",     // 7
    "number",     // 8
    "operator",   // 9
];

pub fn get_semantic_tokens(state: &mut ServerState, uri: &str) -> String {
    let analysis = match state.analyze(uri) {
        Some(a) => a,
        None => return r#"{"data":[]}"#.to_string(),
    };

    let mut file_base = 0;
    let mut file_end = analysis.combined_src.len() as u32;
    for file in &analysis.tokens.source_map.files {
        if file.name == uri || uri.ends_with(&file.name) {
            file_base = file.base_offset;
            file_end = file.end_offset;
            break;
        }
    }

    // Pre-collect exact declaration spans from AST
    let mut span_types: FxHashMap<(u32, u32), u32> = FxHashMap::default();
    for &did in &analysis.decls {
        let decl = &analysis.arena.decls[did.0 as usize];
        match decl {
            DeclKind::Struct { name, fields } => {
                span_types.insert(*name, 3); // struct
                for f in analysis.arena.param_slice(*fields) {
                    span_types.insert(f.name, 6); // property / struct field
                }
            }
            DeclKind::Table { name, fields, .. } => {
                span_types.insert(*name, 3); // struct / table
                for f in analysis.arena.table_field_slice(*fields) {
                    span_types.insert(f.name, 6); // property
                }
            }
            DeclKind::View { name, fields } => {
                span_types.insert(*name, 3); // struct / view
                for f in analysis.arena.param_slice(*fields) {
                    span_types.insert(f.name, 6); // property
                }
            }
            DeclKind::Enum { name, variants } => {
                span_types.insert(*name, 1); // type
                for v in analysis.arena.variant_slice(*variants) {
                    span_types.insert(v.name, 6); // property / variant
                }
            }
            DeclKind::Flags { name, variants, .. } => {
                span_types.insert(*name, 1); // type
                for v in analysis.arena.flag_variant_slice(*variants) {
                    span_types.insert(v.name, 6); // property
                }
            }
            DeclKind::Function { name, params, set_params, .. } => {
                span_types.insert(*name, 2); // function
                for p in analysis.arena.param_slice(*params) {
                    span_types.insert(p.name, 4); // parameter
                }
                for sp in analysis.arena.set_param_slice(*set_params) {
                    span_types.insert(sp.name, 4); // set parameter (e.g. from frames:)
                }
            }
            DeclKind::Proto { name, slots } => {
                span_types.insert(*name, 1); // type
                for s in analysis.arena.proto_slot_slice(*slots) {
                    span_types.insert(s.name, 2); // slot function
                    for p in analysis.arena.param_slice(s.params) {
                        span_types.insert(p.name, 4); // parameter
                    }
                }
            }
            DeclKind::Sys { name, params, .. } | DeclKind::Pipeline { name, params, .. } => {
                span_types.insert(*name, 2); // function
                for p in analysis.arena.param_slice(*params) {
                    span_types.insert(p.name, 4); // parameter
                }
            }
            DeclKind::Bind { name, proto, .. } => {
                span_types.insert(*name, 3);
                span_types.insert(*proto, 1);
            }
            DeclKind::Use(_) => {}
        }
    }

    let mut data: Vec<u32> = Vec::new();
    let mut prev_line = 0;
    let mut prev_col = 0;

    let tokens_slice = analysis.tokens.as_slice();

    for (i, tok) in tokens_slice.iter().enumerate() {
        let start = tok.start();
        if start < file_base || start >= file_end {
            continue;
        }

        let kind = tok.kind();
        let len = tok.len();
        if len == 0 {
            continue;
        }

        let type_idx = match kind {
            TokenKind::Fn | TokenKind::Struct | TokenKind::Enum | TokenKind::Table |
            TokenKind::View | TokenKind::Proto | TokenKind::Bind | TokenKind::Use |
            TokenKind::Match | TokenKind::If | TokenKind::Else | TokenKind::Loop |
            TokenKind::For | TokenKind::In | TokenKind::Return | TokenKind::Break |
            TokenKind::Continue | TokenKind::Parallel | TokenKind::Scope | TokenKind::Spawn |
            TokenKind::Gpu | TokenKind::Borrow | TokenKind::Own | TokenKind::Ref |
            TokenKind::Mut | TokenKind::Flags | TokenKind::Pipeline | TokenKind::Par |
            TokenKind::With | TokenKind::As | TokenKind::Where | TokenKind::Reads |
            TokenKind::Writes | TokenKind::From | TokenKind::Set => Some(0),

            TokenKind::StringLit => Some(7),
            TokenKind::IntLit | TokenKind::FloatLit => Some(8),

            TokenKind::Plus | TokenKind::Minus | TokenKind::Star | TokenKind::Slash |
            TokenKind::Percent | TokenKind::Eq | TokenKind::EqEq | TokenKind::NotEq |
            TokenKind::Lt | TokenKind::Gt | TokenKind::LtEq | TokenKind::GtEq |
            TokenKind::Arrow | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq |
            TokenKind::SlashEq | TokenKind::Amp | TokenKind::Pipe | TokenKind::Caret => Some(9),

            TokenKind::Ident => {
                let span = (start, len);
                if let Some(&exact_type) = span_types.get(&span) {
                    Some(exact_type)
                } else {
                    let prev_tok = if i > 0 { Some(tokens_slice[i - 1]) } else { None };
                    let next_tok = if i + 1 < tokens_slice.len() { Some(tokens_slice[i + 1]) } else { None };

                    if next_tok.map(|t| t.kind()) == Some(TokenKind::Colon) && prev_tok.map(|t| t.kind()) != Some(TokenKind::Fn) {
                        // Named argument or field position: e.g. mouse_x: mx
                        Some(6) // property
                    } else if prev_tok.map(|t| t.kind()) == Some(TokenKind::Dot) {
                        // Member access: obj.field or obj.method()
                        if next_tok.map(|t| t.kind()) == Some(TokenKind::LParen) {
                            Some(2) // method function call
                        } else {
                            Some(6) // property
                        }
                    } else if next_tok.map(|t| t.kind()) == Some(TokenKind::LParen) {
                        // Function or struct call: foo(...) or Ui(...)
                        let text = &analysis.combined_src[start as usize..(start + len) as usize];
                        if analysis.sema.struct_map.contains_key(text) {
                            Some(3) // struct constructor
                        } else if analysis.sema.enum_map.contains_key(text) {
                            Some(1) // type
                        } else {
                            Some(2) // function call (includes alloc_slice, etc.)
                        }
                    } else {
                        let text = &analysis.combined_src[start as usize..(start + len) as usize];
                        if prev_tok.map(|t| t.kind()) == Some(TokenKind::Fn) {
                            Some(2) // function declaration
                        } else if crate::sema::is_runtime_builtin(text) || matches!(text, "alloc_slice" | "alloc_bytes" | "print" | "println" | "assert_eq" | "len" | "assert") {
                            Some(2) // builtin function
                        } else if analysis.sema.struct_map.contains_key(text) {
                            Some(3) // struct
                        } else if analysis.sema.enum_map.contains_key(text) || analysis.sema.flag_map.contains_key(text) {
                            Some(1) // type / enum
                        } else if matches!(text, "i8"|"i16"|"i32"|"i64"|"u8"|"u16"|"u32"|"u64"|"f32"|"f64"|"bool"|"str"|"void") {
                            Some(1) // primitive type
                        } else if text.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false) {
                            Some(1) // PascalCase type
                        } else if let Some(scope_items) = super::state::find_enclosing_function_scope(analysis, start) {
                            if scope_items.iter().any(|it| it.name == text && it.is_param) {
                                Some(4) // parameter
                            } else {
                                Some(5) // variable
                            }
                        } else {
                            Some(5) // variable
                        }
                    }
                }
            }
            _ => None,
        };

        if let Some(t_idx) = type_idx {
            let (_, line, col) = match super::state::position_for_offset(analysis, start) {
                Some(p) => p,
                None => continue,
            };

            let delta_line = line.saturating_sub(prev_line);
            let delta_col = if delta_line == 0 {
                col.saturating_sub(prev_col)
            } else {
                col
            };

            data.push(delta_line);
            data.push(delta_col);
            data.push(len);
            data.push(t_idx);
            data.push(0); // modifier flags

            prev_line = line;
            prev_col = col;
        }
    }

    let items_str: Vec<String> = data.iter().map(|d| d.to_string()).collect();
    format!(r#"{{"data":[{}]}}"#, items_str.join(","))
}
