use super::json::escape_json;
use super::protocol::symbol_kind;
use super::state::ServerState;
use crate::ast::*;

pub fn get_document_symbols(state: &mut ServerState, uri: &str) -> String {
    let analysis = match state.analyze(uri) {
        Some(a) => a,
        None => return "[]".to_string(),
    };

    // Find the file slice in SourceMap
    let mut file_base = 0;
    let mut file_end = analysis.combined_src.len() as u32;
    for file in &analysis.tokens.source_map.files {
        if file.name == uri || uri.ends_with(&file.name) {
            file_base = file.base_offset;
            file_end = file.end_offset;
            break;
        }
    }

    let mut syms = Vec::new();

    for &did in &analysis.decls {
        let decl = &analysis.arena.decls[did.0 as usize];
        let (name_span, owner_span, kind_id) = match decl {
            DeclKind::Function {
                owner_type, name, ..
            } => (*name, *owner_type, symbol_kind::FUNCTION),
            DeclKind::Const { name, .. } => (*name, None, symbol_kind::CONSTANT),
            DeclKind::Struct { name, .. } => (*name, None, symbol_kind::STRUCT),
            DeclKind::Enum { name, .. } => (*name, None, symbol_kind::ENUM),
            DeclKind::Flags { name, .. } => (*name, None, symbol_kind::ENUM),
            DeclKind::Table { name, .. } => (*name, None, symbol_kind::STRUCT),
            DeclKind::View { name, .. } => (*name, None, symbol_kind::INTERFACE),
            DeclKind::Proto { name, .. } => (*name, None, symbol_kind::INTERFACE),
            DeclKind::Pipeline { name, .. } => (*name, None, symbol_kind::FUNCTION),
            DeclKind::Sys { name, .. } => (*name, None, symbol_kind::FUNCTION),
            _ => continue,
        };

        if name_span.0 < file_base || name_span.0 >= file_end {
            continue; // Symbol belongs to another file
        }

        let name_str =
            crate::sema::Sema::qualified_fn_name(&analysis.combined_src, owner_span, name_span);
        let loc = analysis
            .tokens
            .source_map
            .lookup(&analysis.combined_src, name_span.0);
        let line = loc.line.saturating_sub(1) as u32;
        let col = loc.col.saturating_sub(1) as u32;
        let end_col = col + name_span.1;

        syms.push(format!(
            r#"{{"name":"{}","kind":{},"range":{{"start":{{"line":{},"character":{}}},"end":{{"line":{},"character":{}}}}},"selectionRange":{{"start":{{"line":{},"character":{}}},"end":{{"line":{},"character":{}}}}}}}"#,
            escape_json(&name_str),
            kind_id,
            line, col, line, end_col,
            line, col, line, end_col
        ));
    }

    format!("[{}]", syms.join(","))
}
