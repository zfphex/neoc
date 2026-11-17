use rustc_hash::FxHashMap;
use super::completion::get_completions;
use super::definition::find_definition;
use super::hover::get_hover;
use super::json::{escape_json, JsonParser};
use super::semantic_tokens::{get_semantic_tokens, LEGEND_MODIFIERS, LEGEND_TYPES};
use super::state::{DiagnosticItem, ServerState};
use super::symbols::get_document_symbols;
use super::transport::Transport;

pub struct LspServer {
    transport: Transport,
    state: ServerState,
}

impl LspServer {
    pub fn new() -> Self {
        Self {
            transport: Transport::new(),
            state: ServerState::new(),
        }
    }

    pub fn run(&mut self) -> Result<(), Box<dyn std::error::Error>> {
        while let Some(raw_msg) = self.transport.read_message()? {
            let msg = match JsonParser::parse(&raw_msg) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("[neolang-lsp] JSON parse error: {}", err);
                    continue;
                }
            };

            let method = msg.get("method").and_then(|v| v.as_str()).unwrap_or("");
            let id = msg.get("id");

            match method {
                "initialize" => {
                    let root_uri = msg.get_path(&["params", "rootUri"]).and_then(|v| v.as_str());
                    if let Some(uri) = root_uri {
                        self.state.workspace_root = super::protocol::uri_to_path(uri);
                    }

                    let types_json: Vec<String> = LEGEND_TYPES.iter().map(|t| format!("\"{}\"", t)).collect();
                    let modifiers_json: Vec<String> = LEGEND_MODIFIERS.iter().map(|m| format!("\"{}\"", m)).collect();
                    let caps = format!(
                        r#"{{"capabilities":{{"textDocumentSync":1,"definitionProvider":true,"completionProvider":{{"triggerCharacters":[".",":"," "]}},"hoverProvider":true,"documentSymbolProvider":true,"semanticTokensProvider":{{"legend":{{"tokenTypes":[{}],"tokenModifiers":[{}]}},"full":true}}}}}}"#,
                        types_json.join(","),
                        modifiers_json.join(",")
                    );

                    let res = format!(
                        r#"{{"jsonrpc":"2.0","id":{},"result":{}}}"#,
                        id.map(|v| v.serialize_id()).unwrap_or_else(|| "null".into()),
                        caps
                    );
                    self.transport.send(&res)?;
                }
                "initialized" => {
                    // Handshake confirmed
                }
                "textDocument/didOpen" => {
                    if let Some(uri) = msg.get_path(&["params", "textDocument", "uri"]).and_then(|v| v.as_str()) {
                        if let Some(text) = msg.get_path(&["params", "textDocument", "text"]).and_then(|v| v.as_str()) {
                            self.state.set_document(uri, text.to_string());
                            self.publish_diagnostics(uri)?;
                        }
                    }
                }
                "textDocument/didChange" => {
                    if let Some(uri) = msg.get_path(&["params", "textDocument", "uri"]).and_then(|v| v.as_str()) {
                        if let Some(changes) = msg.get_path(&["params", "contentChanges"]).and_then(|v| v.as_array()) {
                            if let Some(first_change) = changes.first() {
                                if let Some(new_text) = first_change.get("text").and_then(|v| v.as_str()) {
                                    self.state.set_document(uri, new_text.to_string());
                                    self.publish_diagnostics(uri)?;
                                }
                            }
                        }
                    }
                }
                "textDocument/didClose" => {
                    if let Some(uri) = msg.get_path(&["params", "textDocument", "uri"]).and_then(|v| v.as_str()) {
                        self.state.remove_document(uri);
                    }
                }
                "textDocument/definition" => {
                    let mut result_json = "null".to_string();
                    if let Some(uri) = msg.get_path(&["params", "textDocument", "uri"]).and_then(|v| v.as_str()) {
                        let line = msg.get_path(&["params", "position", "line"]).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let col = msg.get_path(&["params", "position", "character"]).and_then(|v| v.as_u64()).unwrap_or(0) as u32;

                        if let Some(def_loc) = find_definition(&mut self.state, uri, line, col) {
                            result_json = def_loc;
                        }
                    }

                    let res = format!(
                        r#"{{"jsonrpc":"2.0","id":{},"result":{}}}"#,
                        id.map(|v| v.serialize_id()).unwrap_or_else(|| "null".into()),
                        result_json
                    );
                    self.transport.send(&res)?;
                }
                "textDocument/completion" => {
                    let mut result_json = "[]".to_string();
                    if let Some(uri) = msg.get_path(&["params", "textDocument", "uri"]).and_then(|v| v.as_str()) {
                        let line = msg.get_path(&["params", "position", "line"]).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let col = msg.get_path(&["params", "position", "character"]).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        result_json = get_completions(&mut self.state, uri, line, col);
                    }

                    let res = format!(
                        r#"{{"jsonrpc":"2.0","id":{},"result":{}}}"#,
                        id.map(|v| v.serialize_id()).unwrap_or_else(|| "null".into()),
                        result_json
                    );
                    self.transport.send(&res)?;
                }
                "textDocument/hover" => {
                    let mut result_json = "null".to_string();
                    if let Some(uri) = msg.get_path(&["params", "textDocument", "uri"]).and_then(|v| v.as_str()) {
                        let line = msg.get_path(&["params", "position", "line"]).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let col = msg.get_path(&["params", "position", "character"]).and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        if let Some(h) = get_hover(&mut self.state, uri, line, col) {
                            result_json = h;
                        }
                    }

                    let res = format!(
                        r#"{{"jsonrpc":"2.0","id":{},"result":{}}}"#,
                        id.map(|v| v.serialize_id()).unwrap_or_else(|| "null".into()),
                        result_json
                    );
                    self.transport.send(&res)?;
                }
                "textDocument/documentSymbol" => {
                    let mut result_json = "[]".to_string();
                    if let Some(uri) = msg.get_path(&["params", "textDocument", "uri"]).and_then(|v| v.as_str()) {
                        result_json = get_document_symbols(&mut self.state, uri);
                    }

                    let res = format!(
                        r#"{{"jsonrpc":"2.0","id":{},"result":{}}}"#,
                        id.map(|v| v.serialize_id()).unwrap_or_else(|| "null".into()),
                        result_json
                    );
                    self.transport.send(&res)?;
                }
                "textDocument/semanticTokens/full" => {
                    let mut result_json = r#"{"data":[]}"#.to_string();
                    if let Some(uri) = msg.get_path(&["params", "textDocument", "uri"]).and_then(|v| v.as_str()) {
                        result_json = get_semantic_tokens(&mut self.state, uri);
                    }

                    let res = format!(
                        r#"{{"jsonrpc":"2.0","id":{},"result":{}}}"#,
                        id.map(|v| v.serialize_id()).unwrap_or_else(|| "null".into()),
                        result_json
                    );
                    self.transport.send(&res)?;
                }
                "shutdown" => {
                    let res = format!(
                        r#"{{"jsonrpc":"2.0","id":{},"result":null}}"#,
                        id.map(|v| v.serialize_id()).unwrap_or_else(|| "null".into())
                    );
                    self.transport.send(&res)?;
                }
                "exit" => {
                    break;
                }
                _ => {
                    // Unknown method - if it had an ID, send empty result or method not found
                    if let Some(req_id) = id {
                        let res = format!(r#"{{"jsonrpc":"2.0","id":{},"result":null}}"#, req_id.serialize_id());
                        self.transport.send(&res)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn publish_diagnostics(&mut self, uri: &str) -> Result<(), Box<dyn std::error::Error>> {
        let analysis = match self.state.analyze(uri) {
            Some(a) => a,
            None => return Ok(()),
        };

        // Group diagnostics by URI
        let mut grouped: FxHashMap<String, Vec<&DiagnosticItem>> = FxHashMap::default();
        for diag in &analysis.diagnostics {
            grouped.entry(diag.uri.clone()).or_default().push(diag);
        }

        // Always ensure queried URI is reported (even if empty)
        grouped.entry(uri.to_string()).or_default();

        for (target_uri, diags) in grouped {
            let diags_json: Vec<String> = diags.iter().map(|d| {
                format!(
                    r#"{{"range":{{"start":{{"line":{},"character":{}}},"end":{{"line":{},"character":{}}}}},"severity":{},"message":"{}"}}"#,
                    d.start_line, d.start_col, d.end_line, d.end_col, d.severity, escape_json(&d.message)
                )
            }).collect();

            let notification = format!(
                r#"{{"jsonrpc":"2.0","method":"textDocument/publishDiagnostics","params":{{"uri":"{}","diagnostics":[{}]}}}}"#,
                escape_json(&target_uri),
                diags_json.join(",")
            );
            self.transport.send(&notification)?;
        }

        Ok(())
    }
}
