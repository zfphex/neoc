use rustc_hash::FxHashMap;
use crate::ast::{DeclKind, SetParam};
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

pub const LEGEND_MODIFIERS: &[&str] = &[
    "readonly",   // bit 0 (1 << 0 = 1) -> variable.readonly in VS Code (#4FC1FF, Rust blue)
    "static",     // bit 1 (1 << 1 = 2)
];

fn is_screaming_snake_case(s: &str) -> bool {
    let mut has_upper = false;
    for c in s.chars() {
        if c.is_ascii_uppercase() {
            has_upper = true;
        } else if !c.is_ascii_digit() && c != '_' {
            return false;
        }
    }
    has_upper
}

fn add_type_spans(
    arena: &crate::ast::AstArena,
    sema: &crate::sema::Sema,
    src: &str,
    ty_id: crate::ast::TypeId,
    span_types: &mut FxHashMap<(u32, u32), (u32, u32)>,
) {
    if (ty_id.0 as usize) >= arena.types.len() {
        return;
    }
    match arena.types[ty_id.0 as usize] {
        crate::ast::TypeKind::Named(span) => {
            let start = span.0 as usize;
            let len = span.1 as usize;
            if start + len <= src.len() {
                let text = &src[start..start + len];
                let token_type = if sema.struct_map.contains_key(text) {
                    3 // struct
                } else {
                    1 // type
                };
                span_types.insert(span, (token_type, 0));
            }
        }
        crate::ast::TypeKind::Generic(span, args) => {
            let start = span.0 as usize;
            let len = span.1 as usize;
            if start + len <= src.len() {
                let text = &src[start..start + len];
                let token_type = if sema.struct_map.contains_key(text) {
                    3 // struct
                } else {
                    1 // type
                };
                span_types.insert(span, (token_type, 0));
            }
            for &arg in arena.type_slice(args) {
                add_type_spans(arena, sema, src, arg, span_types);
            }
        }
        crate::ast::TypeKind::Slice(inner) => {
            add_type_spans(arena, sema, src, inner, span_types);
        }
    }
}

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

    // Pre-collect exact declaration spans from AST: (token_type, modifier_flags)
    let mut span_types: FxHashMap<(u32, u32), (u32, u32)> = FxHashMap::default();
    for &did in &analysis.decls {
        let decl = &analysis.arena.decls[did.0 as usize];
        match decl {
            DeclKind::Const { name, ty, .. } => {
                let start = name.0 as usize;
                let len = name.1 as usize;
                let is_cap = if start + len <= analysis.combined_src.len() {
                    is_screaming_snake_case(&analysis.combined_src[start..start + len])
                } else {
                    false
                };
                let mod_flags = if is_cap { 1 } else { 0 }; // 1 = readonly (#4FC1FF, Rust blue)
                span_types.insert(*name, (5, mod_flags)); // 5: variable
                if let Some(t) = ty {
                    add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, *t, &mut span_types);
                }
            }
            DeclKind::Struct { name, fields, .. } => {
                span_types.insert(*name, (3, 0)); // struct
                for f in analysis.arena.param_slice(*fields) {
                    span_types.insert(f.name, (6, 0)); // property / struct field
                    add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, f.ty, &mut span_types);
                }
            }
            DeclKind::Table { name, fields, .. } => {
                span_types.insert(*name, (3, 0)); // struct / table
                for f in analysis.arena.table_field_slice(*fields) {
                    span_types.insert(f.name, (6, 0)); // property
                    add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, f.ty, &mut span_types);
                }
            }
            DeclKind::View { name, fields } => {
                span_types.insert(*name, (3, 0)); // struct / view
                for f in analysis.arena.param_slice(*fields) {
                    span_types.insert(f.name, (6, 0)); // property
                    add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, f.ty, &mut span_types);
                }
            }
            DeclKind::Enum { name, variants } => {
                span_types.insert(*name, (1, 0)); // type
                for v in analysis.arena.variant_slice(*variants) {
                    span_types.insert(v.name, (6, 0)); // property / variant
                    if let Some(payload_list) = v.payload {
                        for &ty_id in analysis.arena.type_slice(payload_list) {
                            add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, ty_id, &mut span_types);
                        }
                    }
                }
            }
            DeclKind::Flags { name, underlying_type, variants } => {
                span_types.insert(*name, (1, 0)); // type
                if let Some(uty) = underlying_type {
                    add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, *uty, &mut span_types);
                }
                for v in analysis.arena.flag_variant_slice(*variants) {
                    span_types.insert(v.name, (6, 0)); // property
                }
            }
            DeclKind::Function { owner_type, name, params, return_types, set_params, .. } => {
                if let Some(ot) = owner_type {
                    span_types.insert(*ot, (1, 0)); // type
                }
                span_types.insert(*name, (2, 0)); // function
                for p in analysis.arena.param_slice(*params) {
                    span_types.insert(p.name, (4, 0)); // parameter
                    add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, p.ty, &mut span_types);
                }
                for &rty in analysis.arena.type_slice(*return_types) {
                    add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, rty, &mut span_types);
                }
                for sp in analysis.arena.set_param_slice(*set_params) {
                    match sp {
                        SetParam::Field { name, ty, .. } => {
                            span_types.insert(*name, (4, 0)); // set parameter
                            add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, *ty, &mut span_types);
                        }
                        SetParam::StructSpread { name, overrides, alias } => {
                            span_types.insert(*name, (1, 0)); // struct type
                            if let Some(alias_span) = alias {
                                span_types.insert(*alias_span, (4, 0)); // set struct parameter
                            }
                            for ov in analysis.arena.named_arg_slice(*overrides) {
                                span_types.insert(ov.name, (4, 0)); // property/parameter
                            }
                        }
                    }
                }
            }
            DeclKind::Proto { name, slots } => {
                span_types.insert(*name, (1, 0)); // type
                for s in analysis.arena.proto_slot_slice(*slots) {
                    span_types.insert(s.name, (2, 0)); // slot function
                    for p in analysis.arena.param_slice(s.params) {
                        span_types.insert(p.name, (4, 0)); // parameter
                        add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, p.ty, &mut span_types);
                    }
                    if let Some(rty) = s.return_type {
                        add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, rty, &mut span_types);
                    }
                }
            }
            DeclKind::Sys { name, params, .. } | DeclKind::Pipeline { name, params, .. } => {
                span_types.insert(*name, (2, 0)); // function
                for p in analysis.arena.param_slice(*params) {
                    span_types.insert(p.name, (4, 0)); // parameter
                    add_type_spans(&analysis.arena, &analysis.sema, &analysis.combined_src, p.ty, &mut span_types);
                }
            }
            DeclKind::Bind { name, proto, .. } => {
                span_types.insert(*name, (3, 0));
                span_types.insert(*proto, (1, 0));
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
            TokenKind::Fn | TokenKind::Const | TokenKind::Struct | TokenKind::Enum | TokenKind::Table |
            TokenKind::View | TokenKind::Proto | TokenKind::Bind | TokenKind::Use |
            TokenKind::Match | TokenKind::If | TokenKind::Else | TokenKind::Loop |
            TokenKind::In | TokenKind::Return | TokenKind::Break |
            TokenKind::Continue | TokenKind::Parallel | TokenKind::Scope | TokenKind::Spawn |
            TokenKind::Gpu | TokenKind::Borrow | TokenKind::Own | TokenKind::Ref |
            TokenKind::Mut | TokenKind::Flags | TokenKind::Pipeline | TokenKind::Par |
            TokenKind::With | TokenKind::Defer | TokenKind::As | TokenKind::Where | TokenKind::Reads |
            TokenKind::Writes | TokenKind::From | TokenKind::Set | TokenKind::Profile |
            TokenKind::OrReturn | TokenKind::OrElse => Some((0, 0)),

            TokenKind::StringLit => Some((7, 0)),
            TokenKind::IntLit | TokenKind::FloatLit => Some((8, 0)),

            TokenKind::Plus | TokenKind::Minus | TokenKind::Star | TokenKind::Slash |
            TokenKind::Percent | TokenKind::Eq | TokenKind::EqEq | TokenKind::NotEq |
            TokenKind::Lt | TokenKind::Gt | TokenKind::LtEq | TokenKind::GtEq |
            TokenKind::Arrow | TokenKind::PlusEq | TokenKind::MinusEq | TokenKind::StarEq |
            TokenKind::SlashEq | TokenKind::Amp | TokenKind::Pipe | TokenKind::Caret => Some((9, 0)),

            TokenKind::Ident => {
                let span = (start, len);
                if let Some(&exact_type) = span_types.get(&span) {
                    Some(exact_type)
                } else {
                    let prev_tok = if i > 0 { Some(tokens_slice[i - 1]) } else { None };
                    let next_tok = if i + 1 < tokens_slice.len() { Some(tokens_slice[i + 1]) } else { None };

                    let is_decl_or_arrow = prev_tok.map(|t| matches!(t.kind(),
                        TokenKind::Fn | TokenKind::Const | TokenKind::Struct | TokenKind::Enum | TokenKind::Flags |
                        TokenKind::Table | TokenKind::View | TokenKind::Proto | TokenKind::Bind |
                        TokenKind::Arrow | TokenKind::Mut | TokenKind::Ref | TokenKind::Borrow | TokenKind::Own
                    )).unwrap_or(false);

                    let prev_is_call_arg_delim = prev_tok.map(|t| matches!(t.kind(),
                        TokenKind::LParen | TokenKind::Comma
                    )).unwrap_or(false);

                    if next_tok.map(|t| t.kind()) == Some(TokenKind::Colon) && prev_is_call_arg_delim && !is_decl_or_arrow {
                        // Named argument position in call/struct constructor: e.g. foo(mouse_x: mx) or Point(x: 10)
                        Some((6, 0)) // property
                    } else if prev_tok.map(|t| t.kind()) == Some(TokenKind::Dot) {
                        // Member access: obj.field or obj.method()
                        if next_tok.map(|t| t.kind()) == Some(TokenKind::LParen) {
                            Some((2, 0)) // method function call
                        } else {
                            Some((6, 0)) // property
                        }
                    } else if next_tok.map(|t| t.kind()) == Some(TokenKind::LParen) {
                        // Function or struct call: foo(...) or Ui(...)
                        let text = &analysis.combined_src[start as usize..(start + len) as usize];
                        if analysis.sema.struct_map.contains_key(text) {
                            Some((3, 0)) // struct constructor
                        } else if analysis.sema.enum_map.contains_key(text) {
                            Some((1, 0)) // type
                        } else {
                            Some((2, 0)) // function call (includes alloc_slice, etc.)
                        }
                    } else {
                        let text = &analysis.combined_src[start as usize..(start + len) as usize];
                        if prev_tok.map(|t| t.kind()) == Some(TokenKind::Fn) {
                            Some((2, 0)) // function declaration
                        } else if prev_tok.map(|t| t.kind()) == Some(TokenKind::Const) {
                            let mod_flags = if is_screaming_snake_case(text) { 1 } else { 0 };
                            Some((5, mod_flags)) // capital const: (5, 1) Rust blue; lowercase: (5, 0) light blue
                        } else if prev_tok.map(|t| t.kind()) == Some(TokenKind::Arrow) {
                            if analysis.sema.struct_map.contains_key(text) {
                                Some((3, 0)) // struct
                            } else {
                                Some((1, 0)) // type
                            }
                        } else if prev_tok.map(|t| matches!(t.kind(), TokenKind::Mut | TokenKind::Ref | TokenKind::Borrow | TokenKind::Own)).unwrap_or(false) {
                            Some((5, 0)) // variable declaration (light blue)
                        } else if let Some(scope_items) = super::state::find_enclosing_function_scope(analysis, start) {
                            if let Some(item) = scope_items.iter().find(|it| it.name == text) {
                                if item.is_param {
                                    Some((4, 0)) // parameter (light blue)
                                } else if is_screaming_snake_case(text) {
                                    Some((5, 1)) // uppercase local constant (Rust blue)
                                } else {
                                    Some((5, 0)) // local variable (light blue)
                                }
                            } else if crate::sema::is_runtime_builtin(text)
                                || crate::sema::match_reflect_intrinsic(text).is_some()
                                || crate::sema::match_math_intrinsic(text).is_some()
                                || matches!(text, "alloc_slice" | "alloc_bytes" | "print" | "write" | "debug" | "assert_eq" | "len" | "assert" | "str_len" | "str_byte") {
                                Some((2, 0)) // builtin function
                            } else if analysis.sema.const_map.contains_key(text) {
                                let mod_flags = if is_screaming_snake_case(text) { 1 } else { 0 };
                                Some((5, mod_flags)) // capital const: (5, 1) Rust blue; lowercase: (5, 0) light blue
                            } else if analysis.sema.struct_map.contains_key(text) {
                                Some((3, 0)) // struct
                            } else if analysis.sema.enum_map.contains_key(text) || analysis.sema.flag_map.contains_key(text) {
                                Some((1, 0)) // type / enum
                            } else if matches!(text, "i8"|"i16"|"i32"|"i64"|"u8"|"u16"|"u32"|"u64"|"f32"|"f64"|"bool"|"str"|"void") {
                                Some((1, 0)) // primitive type
                            } else if is_screaming_snake_case(text) {
                                Some((5, 1)) // uppercase constant (Rust blue)
                            } else if text.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false) {
                                Some((1, 0)) // PascalCase type (teal/green)
                            } else if analysis.sema.fn_map.contains_key(text) {
                                Some((2, 0)) // function name
                            } else {
                                Some((5, 0)) // variable (light blue)
                            }
                        } else if crate::sema::is_runtime_builtin(text)
                            || crate::sema::match_reflect_intrinsic(text).is_some()
                            || crate::sema::match_math_intrinsic(text).is_some()
                            || matches!(text, "alloc_slice" | "alloc_bytes" | "print" | "write" | "debug" | "assert_eq" | "len" | "assert" | "str_len" | "str_byte") {
                            Some((2, 0)) // builtin function
                        } else if analysis.sema.const_map.contains_key(text) {
                            let mod_flags = if is_screaming_snake_case(text) { 1 } else { 0 };
                            Some((5, mod_flags)) // capital const: (5, 1) Rust blue; lowercase: (5, 0) light blue
                        } else if analysis.sema.struct_map.contains_key(text) {
                            Some((3, 0)) // struct
                        } else if analysis.sema.enum_map.contains_key(text) || analysis.sema.flag_map.contains_key(text) {
                            Some((1, 0)) // type / enum
                        } else if matches!(text, "i8"|"i16"|"i32"|"i64"|"u8"|"u16"|"u32"|"u64"|"f32"|"f64"|"bool"|"str"|"void") {
                            Some((1, 0)) // primitive type
                        } else if is_screaming_snake_case(text) {
                            Some((5, 1)) // uppercase constant (Rust blue)
                        } else if text.chars().next().map(|c| c.is_ascii_uppercase()).unwrap_or(false) {
                            Some((1, 0)) // PascalCase type (teal/green)
                        } else if analysis.sema.fn_map.contains_key(text) {
                            Some((2, 0)) // function name
                        } else {
                            Some((5, 0)) // variable (light blue)
                        }
                    }
                }
            }
            _ => None,
        };

        if let Some((t_idx, m_idx)) = type_idx {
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
            data.push(m_idx); // modifier flags (1 for readonly)

            prev_line = line;
            prev_col = col;
        }
    }

    let items_str: Vec<String> = data.iter().map(|d| d.to_string()).collect();
    format!(r#"{{"data":[{}]}}"#, items_str.join(","))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_return_type_semantic_token() {
        let mut state = ServerState::new();
        let uri = "file:///test.neo";
        let src = r#"struct DamageTracker:
    prev_mx: f32

fn damage_tracker_create() -> DamageTracker:
    return DamageTracker(prev_mx: 0.0)
"#;
        state.set_document(uri, src.to_string());
        let res = get_semantic_tokens(&mut state, uri);
        
        // Parse the json data array
        let prefix = r#"{"data":["#;
        let suffix = r#"]}"#;
        assert!(res.starts_with(prefix) && res.ends_with(suffix));
        let inner = &res[prefix.len()..res.len() - suffix.len()];
        let numbers: Vec<u32> = inner.split(',').filter_map(|s| s.parse().ok()).collect();
        assert!(!numbers.is_empty(), "semantic tokens should not be empty");

        // The tokens are in 5-tuples: (delta_line, delta_col, len, token_type, modifiers)
        // Find the token with length 13 (which is DamageTracker, len("DamageTracker") == 13)
        // on the line containing `damage_tracker_create`
        let mut found_return_type = false;
        let mut current_line = 0;
        for chunk in numbers.chunks_exact(5) {
            current_line += chunk[0];
            let len = chunk[2];
            let token_type = chunk[3];
            // Line 3 (0-indexed: 0=struct, 1=field, 2=blank, 3=fn damage_tracker_create() -> DamageTracker:)
            if current_line == 3 && len == 13 {
                assert_eq!(token_type, 3, "DamageTracker return type should be token_type 3 (struct), found {}", token_type);
                found_return_type = true;
            }
        }
        assert!(found_return_type, "Must find DamageTracker return type token on line 3");
    }

    #[test]
    fn test_profile_and_reflection_semantic_tokens() {
        let mut state = ServerState::new();
        let uri = "file:///test_profile.neo";
        let src = r#"struct Vec3:
    x: f32

fn main() -> i64:
    profile "physics":
        c = clock_cycles()
        name = type_name(Vec3)
    return 0
"#;
        state.set_document(uri, src.to_string());
        let res = get_semantic_tokens(&mut state, uri);
        let prefix = r#"{"data":["#;
        let suffix = r#"]}"#;
        assert!(res.starts_with(prefix) && res.ends_with(suffix));
        let inner = &res[prefix.len()..res.len() - suffix.len()];
        let numbers: Vec<u32> = inner.split(',').filter_map(|s| s.parse().ok()).collect();

        let mut current_line = 0;
        let mut found_profile_kw = false;
        let mut found_clock_fn = false;
        let mut found_type_name_fn = false;

        for chunk in numbers.chunks_exact(5) {
            current_line += chunk[0];
            let len = chunk[2];
            let token_type = chunk[3];
            // On line 4: `    profile "physics":`
            if current_line == 4 && len == 7 && token_type == 0 {
                found_profile_kw = true;
            }
            // On line 5: `        c = clock_cycles()`
            if current_line == 5 && len == 12 && token_type == 2 {
                found_clock_fn = true;
            }
            // On line 6: `        name = type_name(Vec3)`
            if current_line == 6 && len == 9 && token_type == 2 {
                found_type_name_fn = true;
            }
        }
        assert!(found_profile_kw, "profile keyword must be classified as keyword (0)");
        assert!(found_clock_fn, "clock_cycles must be classified as function (2)");
        assert!(found_type_name_fn, "type_name must be classified as function (2)");
    }

    #[test]
    fn test_local_var_named_max() {
        let mut state = ServerState::new();
        let uri = "file:///test_max.neo";
        let src = r#"fn summary_stats(a: i32, b: i32, c: i32) -> (i32, i32, i32, i32, i32):
    sum = a + b + c
    count = 3
    avg = sum / count
    mut min = a
    if b < min:
        min = b
    if c < min:
        min = c
    mut max = a
    if b > max:
        max = b
    if c > max:
        max = c
    return min, max, sum, count, avg
"#;
        state.set_document(uri, src.to_string());
        let res = get_semantic_tokens(&mut state, uri);
        
        let prefix = r#"{"data":["#;
        let suffix = r#"]}"#;
        let inner = &res[prefix.len()..res.len() - suffix.len()];
        let numbers: Vec<u32> = inner.split(',').filter_map(|s| s.parse().ok()).collect();
        let mut cur_line = 0;
        let mut cur_col = 0;
        let mut tokens_found = Vec::new();
        for chunk in numbers.chunks_exact(5) {
            if chunk[0] > 0 {
                cur_line += chunk[0];
                cur_col = chunk[1];
            } else {
                cur_col += chunk[1];
            }
            let len = chunk[2];
            let tok_type = chunk[3];
            let line_text = src.lines().nth(cur_line as usize).unwrap_or("");
            let tok_text = if (cur_col as usize) + (len as usize) <= line_text.len() {
                &line_text[cur_col as usize..(cur_col + len) as usize]
            } else {
                "?"
            };
            println!("Line {:2}, col {:2}, len {:2}, type {:2} ({}): '{}'", cur_line + 1, cur_col, len, tok_type, LEGEND_TYPES.get(tok_type as usize).unwrap_or(&"?"), tok_text);
            if tok_text == "max" || tok_text == "min" {
                tokens_found.push((cur_line + 1, tok_text.to_string(), tok_type));
            }
        }

        assert_eq!(tokens_found.len(), 12, "Should find 12 occurrences of min/max");
        for (line, name, tok_type) in &tokens_found {
            assert_eq!(*tok_type, 5, "Token '{}' on line {} should be classified as variable (5), found {}", name, line, tok_type);
        }
    }

    #[test]
    fn test_constant_semantic_tokens() {
        let mut state = ServerState::new();
        let uri = "file:///test_const_tokens.neo";
        let src = "const pi: f64 = 3.14\nconst PI: f64 = 3.14\nfn foo(deg: f64) -> f64:\n    return deg * (pi / PI)\n";
        state.set_document(uri, src.to_string());
        let res = get_semantic_tokens(&mut state, uri);
        let prefix = r#"{"data":["#;
        let suffix = r#"]}"#;
        let inner = &res[prefix.len()..res.len() - suffix.len()];
        let numbers: Vec<u32> = inner.split(',').filter_map(|s| s.parse().ok()).collect();
        let mut cur_line = 0;
        let mut cur_col = 0;
        let mut tokens_found = Vec::new();
        for chunk in numbers.chunks_exact(5) {
            if chunk[0] > 0 {
                cur_line += chunk[0];
                cur_col = chunk[1];
            } else {
                cur_col += chunk[1];
            }
            let len = chunk[2];
            let tok_type = chunk[3];
            let tok_mod = chunk[4];
            let line_text = src.lines().nth(cur_line as usize).unwrap_or("");
            let tok_text = if (cur_col as usize) + (len as usize) <= line_text.len() {
                &line_text[cur_col as usize..(cur_col + len) as usize]
            } else {
                "?"
            };
            tokens_found.push((cur_line + 1, tok_text.to_string(), tok_type, tok_mod));
        }

        // Verify `const` on line 1 and 2 is keyword (0)
        let const_tokens: Vec<_> = tokens_found.iter().filter(|t| t.1 == "const").collect();
        assert_eq!(const_tokens.len(), 2);
        for t in const_tokens {
            assert_eq!(t.2, 0, "const must be classified as keyword (0)");
        }

        // Verify `pi` is classified as variable (5) with modifier 0 (light blue)
        let pi_tokens: Vec<_> = tokens_found.iter().filter(|t| t.1 == "pi").collect();
        assert_eq!(pi_tokens.len(), 2, "Should find 2 occurrences of pi");
        for t in pi_tokens {
            assert_eq!(t.2, 5, "pi must be classified as variable (5)");
            assert_eq!(t.3, 0, "pi must have modifier 0 (light blue)");
        }

        // Verify uppercase `PI` is classified as variable (5) with modifier 1 (readonly -> Rust blue #4FC1FF)
        let cap_pi_tokens: Vec<_> = tokens_found.iter().filter(|t| t.1 == "PI").collect();
        assert_eq!(cap_pi_tokens.len(), 2, "Should find 2 occurrences of uppercase PI");
        for t in cap_pi_tokens {
            assert_eq!(t.2, 5, "PI must be classified as variable (5)");
            assert_eq!(t.3, 1, "PI must have readonly modifier (1 -> #4FC1FF)");
        }

        // Verify `deg` is parameter (4) with modifier 0
        let deg_tokens: Vec<_> = tokens_found.iter().filter(|t| t.1 == "deg").collect();
        assert_eq!(deg_tokens.len(), 2, "Should find 2 occurrences of deg");
        for t in deg_tokens {
            assert_eq!(t.2, 4, "deg must be classified as parameter (4)");
            assert_eq!(t.3, 0, "deg must have modifier 0");
        }
    }
}
