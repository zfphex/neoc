use super::json::escape_json;
use super::state::{format_sem_type, token_at_position, ServerState};
use crate::sema::{PassMode, SemType};
use crate::token::TokenKind;

pub fn get_hover(state: &mut ServerState, uri: &str, line: u32, col: u32) -> Option<String> {
    let analysis = state.analyze(uri)?;
    let offset = super::state::file_and_offset_for_position(analysis, uri, line, col)?;
    let (tok_idx, kind, _span, text) = token_at_position(analysis, uri, line, col)?;

    let mut markdown = String::new();

    if kind == TokenKind::Ident {
        let ident = text;
        let prev_tok = if tok_idx > 0 { Some(analysis.tokens.get(tok_idx - 1)) } else { None };
        let next_tok = if tok_idx + 1 < analysis.tokens.len() { Some(analysis.tokens.get(tok_idx + 1)) } else { None };

        let prev_is_fn = prev_tok.map(|t| t.kind()) == Some(TokenKind::Fn);
        let prev_is_struct = prev_tok.map(|t| t.kind()) == Some(TokenKind::Struct);
        let prev_is_dot = prev_tok.map(|t| t.kind()) == Some(TokenKind::Dot);
        let next_is_paren = next_tok.map(|t| t.kind()) == Some(TokenKind::LParen);
        let next_is_colon = next_tok.map(|t| t.kind()) == Some(TokenKind::Colon);

        // 1. Set builder method: e.g. .x(30.0) or .width(350.0)
        if prev_is_dot {
            if let Some(target) = super::state::find_set_builder_target(analysis, tok_idx) {
                markdown.push_str("```neolang\n");
                markdown.push_str(&format!("(set parameter) {}.{}: {}\n", target.fn_name, target.param_name, target.ty_str));
                markdown.push_str("```\n");
            }
        }

        // 2. Function declaration or function call: ident(...)
        if markdown.is_empty() && (prev_is_fn || next_is_paren) {
            for f in &analysis.sema.functions {
                if f.name == ident {
                    let params_str: Vec<String> = f.params.iter().map(|p| {
                        let name = &analysis.combined_src[p.0.0 as usize..p.0.0 as usize + p.0.1 as usize];
                        let ty_str = format_sem_type(&analysis.sema, p.1);
                        match p.2 {
                            PassMode::BorrowMut => format!("mut {}: {}", name, ty_str),
                            PassMode::Own => format!("own {}: {}", name, ty_str),
                            PassMode::Borrow => format!("{}: {}", name, ty_str),
                        }
                    }).collect();
                    let ret_str = if f.ret_type != SemType::Void {
                        format!(" -> {}", format_sem_type(&analysis.sema, f.ret_type))
                    } else {
                        String::new()
                    };
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("fn {}({}){}\n", f.name, params_str.join(", "), ret_str));
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 2. Struct declaration or constructor call: Foo(...)
        if markdown.is_empty() && (prev_is_struct || next_is_paren) {
            for s in &analysis.sema.structs {
                if s.name == ident {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("struct {}:\n", s.name));
                    for field in &s.fields {
                        markdown.push_str(&format!("    {}: {}\n", field.name, format_sem_type(&analysis.sema, field.ty)));
                    }
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 3. Member access: obj.field or set builder call: .x(...)
        if markdown.is_empty() && prev_is_dot {
            if let Some(target) = super::state::find_set_builder_target(analysis, tok_idx) {
                markdown.push_str("```neolang\n");
                markdown.push_str(&format!("(set parameter) {}.{}: {}\n", target.fn_name, target.param_name, target.ty_str));
                markdown.push_str("```\n");
            } else {
                for s in &analysis.sema.structs {
                    for field in &s.fields {
                        if field.name.as_ref() == ident {
                            markdown.push_str("```neolang\n");
                            markdown.push_str(&format!("(field) {}.{}: {}\n", s.name, field.name, format_sem_type(&analysis.sema, field.ty)));
                            markdown.push_str("```\n");
                            break;
                        }
                    }
                    if !markdown.is_empty() {
                        break;
                    }
                }
            }
        }

        // 4. Named argument or struct field position: field: val or field: type
        if markdown.is_empty() && next_is_colon && !prev_is_fn {
            // First check if it is a local parameter in a function declaration: fn foo(ident: type)
            if let Some(scope_items) = super::state::find_enclosing_function_scope(analysis, offset) {
                for item in &scope_items {
                    if item.name == ident && item.is_param {
                        markdown.push_str("```neolang\n");
                        if !item.ty_str.is_empty() {
                            markdown.push_str(&format!("({}) {}: {}\n", item.kind_label, item.name, item.ty_str));
                        } else {
                            markdown.push_str(&format!("({}) {}\n", item.kind_label, item.name));
                        }
                        markdown.push_str("```\n");
                        break;
                    }
                }
            }
            if markdown.is_empty() {
                for s in &analysis.sema.structs {
                    for field in &s.fields {
                        if field.name.as_ref() == ident {
                            markdown.push_str("```neolang\n");
                            markdown.push_str(&format!("(field) {}.{}: {}\n", s.name, field.name, format_sem_type(&analysis.sema, field.ty)));
                            markdown.push_str("```\n");
                            break;
                        }
                    }
                    if !markdown.is_empty() {
                        break;
                    }
                }
            }
        }

        // 5. Check enclosing local scope FIRST (parameters, set parameters, local variables)
        if markdown.is_empty() {
            if let Some(scope_items) = super::state::find_enclosing_function_scope(analysis, offset) {
                for item in &scope_items {
                    if item.name == ident {
                        markdown.push_str("```neolang\n");
                        if !item.ty_str.is_empty() {
                            markdown.push_str(&format!("({}) {}: {}\n", item.kind_label, item.name, item.ty_str));
                        } else {
                            markdown.push_str(&format!("({}) {}\n", item.kind_label, item.name));
                        }
                        markdown.push_str("```\n");
                        break;
                    }
                }
            }
        }

        // 6. Global Function fallback
        if markdown.is_empty() {
            for f in &analysis.sema.functions {
                if f.name == ident {
                    let params_str: Vec<String> = f.params.iter().map(|p| {
                        let name = &analysis.combined_src[p.0.0 as usize..p.0.0 as usize + p.0.1 as usize];
                        let ty_str = format_sem_type(&analysis.sema, p.1);
                        match p.2 {
                            PassMode::BorrowMut => format!("mut {}: {}", name, ty_str),
                            PassMode::Own => format!("own {}: {}", name, ty_str),
                            PassMode::Borrow => format!("{}: {}", name, ty_str),
                        }
                    }).collect();
                    let ret_str = if f.ret_type != SemType::Void {
                        format!(" -> {}", format_sem_type(&analysis.sema, f.ret_type))
                    } else {
                        String::new()
                    };
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("fn {}({}){}\n", f.name, params_str.join(", "), ret_str));
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 7. Struct fallback
        if markdown.is_empty() {
            for s in &analysis.sema.structs {
                if s.name == ident {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("struct {}:\n", s.name));
                    for field in &s.fields {
                        markdown.push_str(&format!("    {}: {}\n", field.name, format_sem_type(&analysis.sema, field.ty)));
                    }
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 8. Enum or Enum Variant
        if markdown.is_empty() {
            for e in &analysis.sema.enums {
                if e.name == ident {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("enum {}:\n", e.name));
                    for v in &e.variants {
                        markdown.push_str(&format!("    {}\n", v.name));
                    }
                    markdown.push_str("```\n");
                    break;
                }
                for v in &e.variants {
                    if v.name == ident {
                        markdown.push_str("```neolang\n");
                        markdown.push_str(&format!("(variant) {}.{}\n", e.name, v.name));
                        markdown.push_str("```\n");
                        break;
                    }
                }
                if !markdown.is_empty() {
                    break;
                }
            }
        }

        // 9. Table
        if markdown.is_empty() {
            for t in &analysis.sema.tables {
                if t.name == ident {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("table {}\n", t.name));
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 10. Set parameter fallback
        if markdown.is_empty() {
            for f in &analysis.sema.functions {
                if let Some(sp) = f.set_params.iter().find(|p| p.name == ident) {
                    markdown.push_str("```neolang\n");
                    markdown.push_str(&format!("(set parameter) {}.{}: {}\n", f.name, sp.name, format_sem_type(&analysis.sema, sp.ty)));
                    markdown.push_str("```\n");
                    break;
                }
            }
        }

        // 11. Built-in intrinsics
        if markdown.is_empty() {
            match ident {
                "alloc_slice" => markdown.push_str("```neolang\nfn alloc_slice(T: type, count: usize) -> [T]\n```\nAllocates a contiguous slice of `count` elements of type `T` on the heap or region."),
                "alloc_bytes" => markdown.push_str("```neolang\nfn alloc_bytes(size: usize) -> [u8]\n```\nAllocates a raw byte buffer of `size` bytes."),
                "print" => markdown.push_str("```neolang\nfn print(val: any) -> void\n```\nPrints value to standard output."),
                "println" => markdown.push_str("```neolang\nfn println(val: any) -> void\n```\nPrints value followed by a newline to standard output."),
                "assert" => markdown.push_str("```neolang\nfn assert(condition: bool) -> void\n```\nAsserts condition is true; panics otherwise."),
                "assert_eq" => markdown.push_str("```neolang\nfn assert_eq(a: any, b: any) -> void\n```\nAsserts two values are equal; panics with debug information otherwise."),
                "len" => markdown.push_str("```neolang\nfn len(container: any) -> i32\n```\nReturns element count of slice, table, string, or collection."),
                "sqrt" => markdown.push_str("```neolang\nfn sqrt(x: f32 | f64) -> f32 | f64\n```\nReturns square root of a floating-point number."),
                "min" => markdown.push_str("```neolang\nfn min(a: T, b: T) -> T\n```\nReturns minimum of two values."),
                "max" => markdown.push_str("```neolang\nfn max(a: T, b: T) -> T\n```\nReturns maximum of two values."),
                "abs" => markdown.push_str("```neolang\nfn abs(x: T) -> T\n```\nReturns absolute value of a number."),
                "clamp" => markdown.push_str("```neolang\nfn clamp(val: T, min: T, max: T) -> T\n```\nClamps value between min and max bounds."),
                "str_len" => markdown.push_str("```neolang\nfn str_len(s: str) -> i64\n```\nReturns byte length of a string."),
                "str_byte" => markdown.push_str("```neolang\nfn str_byte(s: str, idx: i64) -> u8\n```\nReturns byte at index `idx` in string."),
                _ => {}
            }
        }
    } else {
        // Keyword hover hints
        let kw_doc = match kind {
            TokenKind::Fn => Some("`fn` declares a function with typed parameters and optional return type (`-> T`)."),
            TokenKind::Struct => Some("`struct` declares a product type with named fields."),
            TokenKind::Enum => Some("`enum` declares a sum type with distinct variants."),
            TokenKind::Table => Some("`table` declares a Struct-of-Arrays (SoA) contiguous memory container."),
            TokenKind::View => Some("`view` declares a slice or subview into an existing table or buffer."),
            TokenKind::Match => Some("`match` pattern-matches on values, enum variants, or flags."),
            TokenKind::Parallel => Some("`parallel` executes statements in a work-stealing threadpool."),
            TokenKind::Spawn => Some("`spawn` dispatches a fiber or task concurrently."),
            TokenKind::Borrow => Some("`borrow` blocks take explicit shared or mutable references."),
            TokenKind::Mut => Some("`mut` specifies mutable binding or parameter."),
            TokenKind::With => Some("`with` executes a scoped block with direct or mutable access to a target."),
            TokenKind::As => Some("`as` performs explicit type casting or defines an alias."),
            TokenKind::Where => Some("`where` adds a conditional guard filter to loops."),
            TokenKind::Reads => Some("`reads` declares read permission requirements."),
            TokenKind::Writes => Some("`writes` declares write permission requirements."),
            TokenKind::Use => Some("`use` imports declarations from another `.neo` module."),
            _ => None,
        };
        if let Some(doc) = kw_doc {
            markdown.push_str(doc);
        }
    }

    if markdown.is_empty() {
        return None;
    }

    Some(format!(
        r#"{{"contents":{{"kind":"markdown","value":"{}"}}}}"#,
        escape_json(&markdown)
    ))
}
