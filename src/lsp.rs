//! Language Server Protocol (LSP) server for Neolang (`neoc lsp`).
//!
//! Uses `jzon` for lightweight, zero-transitive-dependency JSON-RPC handling
//! over stdio (`Content-Length` framing).

use crate::ast::TopItem;
use crate::config::CompileOptions;
use crate::driver::compile_source;
use crate::parser::scan_top_level;
use crate::span::{DiagBag, FileId, Interner, Severity, SourceFile, Span};
use jzon::{JsonValue, array, object};
use rustc_hash::FxHashMap;
use std::io::{self, BufRead, Write};
use std::path::{Path, PathBuf};

// ---------------------------------------------------------------------------
// LSP protocol constants & URI helpers
// ---------------------------------------------------------------------------

pub mod symbol_kind {
    pub const MODULE: u32 = 2;
    pub const CLASS: u32 = 5;
    pub const METHOD: u32 = 6;
    pub const ENUM: u32 = 10;
    pub const INTERFACE: u32 = 11;
    pub const FUNCTION: u32 = 12;
    pub const CONSTANT: u32 = 14;
    pub const STRUCT: u32 = 23;
}

pub mod diagnostic_severity {
    pub const ERROR: u32 = 1;
    pub const WARNING: u32 = 2;
}

pub fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let stripped = uri.strip_prefix("file://").unwrap_or(uri);
    let mut decoded = String::with_capacity(stripped.len());
    let mut chars = stripped.chars();
    while let Some(c) = chars.next() {
        if c == '%' {
            let h1 = chars.next()?;
            let h2 = chars.next()?;
            let hex = [h1, h2].iter().collect::<String>();
            if let Ok(byte) = u8::from_str_radix(&hex, 16) {
                decoded.push(byte as char);
            }
        } else {
            decoded.push(c);
        }
    }

    #[cfg(windows)]
    {
        if decoded.starts_with('/') && decoded.chars().nth(2) == Some(':') {
            decoded.remove(0);
        } else if let Some(s) = decoded.strip_prefix("/?/") {
            decoded = s.to_string();
        } else if let Some(s) = decoded.strip_prefix("?/") {
            decoded = s.to_string();
        }
    }

    Some(PathBuf::from(decoded))
}

pub fn path_to_uri(path: &Path) -> String {
    let s = path.to_string_lossy();
    let s = s.strip_prefix(r"\\?\").unwrap_or(&s);
    let p = s.replace('\\', "/");
    #[cfg(windows)]
    {
        format!("file:///{}", p.trim_start_matches('/'))
    }
    #[cfg(not(windows))]
    {
        format!("file://{p}")
    }
}

// ---------------------------------------------------------------------------
// Stdio JSON-RPC Content-Length Transport
// ---------------------------------------------------------------------------

pub struct Transport<R = io::BufReader<io::Stdin>, W = io::Stdout> {
    reader: R,
    writer: W,
}

impl Transport<io::BufReader<io::Stdin>, io::Stdout> {
    pub fn new() -> Self {
        Self {
            reader: io::BufReader::new(io::stdin()),
            writer: io::stdout(),
        }
    }
}

impl Default for Transport<io::BufReader<io::Stdin>, io::Stdout> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: BufRead, W: Write> Transport<R, W> {
    pub fn with_io(reader: R, writer: W) -> Self {
        Self { reader, writer }
    }

    pub fn read_message(&mut self) -> io::Result<Option<String>> {
        let mut content_length = None;
        let mut line = String::new();

        loop {
            line.clear();
            let bytes_read = self.reader.read_line(&mut line)?;
            if bytes_read == 0 {
                return Ok(None);
            }
            let trimmed = line.trim();
            if trimmed.is_empty() {
                break;
            }
            if let Some((name, val)) = trimmed.split_once(':') {
                if name.eq_ignore_ascii_case("Content-Length") {
                    content_length = val.trim().parse::<usize>().ok();
                }
            }
        }

        if let Some(len) = content_length {
            let mut body = vec![0u8; len];
            self.reader.read_exact(&mut body)?;
            let text = String::from_utf8(body)
                .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            Ok(Some(text))
        } else {
            Ok(None)
        }
    }

    pub fn send(&mut self, value: &JsonValue) -> io::Result<()> {
        let payload = value.dump();
        write!(
            self.writer,
            "Content-Length: {}\r\n\r\n{}",
            payload.len(),
            payload
        )?;
        self.writer.flush()
    }
}

// ---------------------------------------------------------------------------
// Document Analysis Helpers
// ---------------------------------------------------------------------------

fn span_to_lsp_range(file: &SourceFile, span: Span) -> JsonValue {
    let start = file.line_col(span.start);
    let end = file.line_col(span.end.max(span.start));
    object! {
        start: {
            line: start.line.saturating_sub(1),
            character: start.col.saturating_sub(1),
        },
        end: {
            line: end.line.saturating_sub(1),
            character: end.col.saturating_sub(1),
        },
    }
}

pub fn analyze_diagnostics(name: &str, text: &str) -> JsonValue {
    let src_file = SourceFile::new(FileId(0), name, text);
    let mut out = array![];

    let diags = match compile_source(name, text, CompileOptions::default()) {
        Ok(prog) => prog.diags,
        Err(diags) => diags,
    };

    for d in diags.items() {
        let sev = match d.severity {
            Severity::Error => diagnostic_severity::ERROR,
            Severity::Warning => diagnostic_severity::WARNING,
        };
        let message = match d.rule {
            Some(rule) => format!("[{rule}] {}", d.message),
            None => d.message.clone(),
        };
        let _ = out.push(object! {
            range: span_to_lsp_range(&src_file, d.span),
            severity: sev,
            source: "neoc",
            message: message,
        });
    }

    out
}

pub fn document_symbols(name: &str, text: &str) -> JsonValue {
    let src_file = SourceFile::new(FileId(0), name, text);
    let mut interner = Interner::new();
    let mut diags = DiagBag::new();
    let items = scan_top_level(text, 0, text.len(), FileId(0), &mut interner, &mut diags);

    let mut symbols = array![];
    for item in &items {
        match item {
            TopItem::Struct(s) => {
                let range = span_to_lsp_range(&src_file, s.span);
                let _ = symbols.push(object! {
                    name: interner.resolve(s.name),
                    kind: symbol_kind::STRUCT,
                    range: range.clone(),
                    selectionRange: range,
                });
            }
            TopItem::Enum(e) => {
                let range = span_to_lsp_range(&src_file, e.span);
                let _ = symbols.push(object! {
                    name: interner.resolve(e.name),
                    kind: symbol_kind::ENUM,
                    range: range.clone(),
                    selectionRange: range,
                });
            }
            TopItem::Flags(f) => {
                let range = span_to_lsp_range(&src_file, f.span);
                let _ = symbols.push(object! {
                    name: interner.resolve(f.name),
                    kind: symbol_kind::ENUM,
                    range: range.clone(),
                    selectionRange: range,
                });
            }
            TopItem::View(v) => {
                let range = span_to_lsp_range(&src_file, v.span);
                let _ = symbols.push(object! {
                    name: interner.resolve(v.name),
                    kind: symbol_kind::INTERFACE,
                    range: range.clone(),
                    selectionRange: range,
                });
            }
            TopItem::Const(c) => {
                let range = span_to_lsp_range(&src_file, c.span);
                let _ = symbols.push(object! {
                    name: interner.resolve(c.name),
                    kind: symbol_kind::CONSTANT,
                    range: range.clone(),
                    selectionRange: range,
                });
            }
            TopItem::Callable(f) => {
                let full_span = if f.body_span.end > f.header_span.end {
                    f.header_span.merge(f.body_span)
                } else {
                    f.header_span
                };
                let (name, kind) = if let Some(owner) = f.owner_type {
                    (
                        format!("{}.{}", interner.resolve(owner), interner.resolve(f.name)),
                        symbol_kind::METHOD,
                    )
                } else {
                    (interner.resolve(f.name).to_string(), symbol_kind::FUNCTION)
                };
                let _ = symbols.push(object! {
                    name: name,
                    kind: kind,
                    range: span_to_lsp_range(&src_file, full_span),
                    selectionRange: span_to_lsp_range(&src_file, f.header_span),
                });
            }
            TopItem::ExternBlock(fns, _) => {
                for ef in fns {
                    let range = span_to_lsp_range(&src_file, ef.span);
                    let _ = symbols.push(object! {
                        name: interner.resolve(ef.name),
                        kind: symbol_kind::FUNCTION,
                        range: range.clone(),
                        selectionRange: range,
                    });
                }
            }
            TopItem::Use(_) => {}
        }
    }

    symbols
}

// ---------------------------------------------------------------------------
// LSP Server
// ---------------------------------------------------------------------------

pub struct LspServer<R = io::BufReader<io::Stdin>, W = io::Stdout> {
    transport: Transport<R, W>,
    documents: FxHashMap<String, String>,
    workspace_root: Option<PathBuf>,
}

impl LspServer<io::BufReader<io::Stdin>, io::Stdout> {
    pub fn new() -> Self {
        Self {
            transport: Transport::new(),
            documents: FxHashMap::default(),
            workspace_root: None,
        }
    }
}

impl Default for LspServer<io::BufReader<io::Stdin>, io::Stdout> {
    fn default() -> Self {
        Self::new()
    }
}

impl<R: BufRead, W: Write> LspServer<R, W> {
    pub fn with_io(reader: R, writer: W) -> Self {
        Self {
            transport: Transport::with_io(reader, writer),
            documents: FxHashMap::default(),
            workspace_root: None,
        }
    }

    pub fn workspace_root(&self) -> Option<&Path> {
        self.workspace_root.as_deref()
    }

    pub fn run(&mut self) -> io::Result<()> {
        while let Some(raw_msg) = self.transport.read_message()? {
            let msg = match jzon::parse(&raw_msg) {
                Ok(v) => v,
                Err(err) => {
                    eprintln!("[neoc-lsp] JSON parse error: {err}");
                    continue;
                }
            };

            let method = msg["method"].as_str().unwrap_or("");
            let id = &msg["id"];

            match method {
                "initialize" => {
                    if let Some(uri) = msg["params"]["rootUri"].as_str() {
                        self.workspace_root = uri_to_path(uri);
                    }
                    let res = object! {
                        jsonrpc: "2.0",
                        id: id.clone(),
                        result: {
                            capabilities: {
                                textDocumentSync: 1,
                                documentSymbolProvider: true,
                            },
                            serverInfo: {
                                name: "neoc",
                                version: env!("CARGO_PKG_VERSION"),
                            },
                        },
                    };
                    self.transport.send(&res)?;
                }
                "initialized" => {}
                "textDocument/didOpen" => {
                    if let (Some(uri), Some(text)) = (
                        msg["params"]["textDocument"]["uri"].as_str(),
                        msg["params"]["textDocument"]["text"].as_str(),
                    ) {
                        self.documents.insert(uri.to_string(), text.to_string());
                        self.publish_diagnostics(uri)?;
                    }
                }
                "textDocument/didChange" => {
                    if let Some(uri) = msg["params"]["textDocument"]["uri"].as_str() {
                        if let Some(new_text) = msg["params"]["contentChanges"][0]["text"].as_str()
                        {
                            self.documents.insert(uri.to_string(), new_text.to_string());
                            self.publish_diagnostics(uri)?;
                        }
                    }
                }
                "textDocument/didClose" => {
                    if let Some(uri) = msg["params"]["textDocument"]["uri"].as_str() {
                        self.documents.remove(uri);
                        let clear = object! {
                            jsonrpc: "2.0",
                            method: "textDocument/publishDiagnostics",
                            params: {
                                uri: uri,
                                diagnostics: [],
                            },
                        };
                        self.transport.send(&clear)?;
                    }
                }
                "textDocument/documentSymbol" => {
                    let result = msg["params"]["textDocument"]["uri"]
                        .as_str()
                        .and_then(|uri| {
                            self.documents
                                .get(uri)
                                .map(|text| document_symbols(uri, text))
                        })
                        .unwrap_or_else(|| array![]);
                    let res = object! {
                        jsonrpc: "2.0",
                        id: id.clone(),
                        result: result,
                    };
                    self.transport.send(&res)?;
                }
                "shutdown" => {
                    let res = object! {
                        jsonrpc: "2.0",
                        id: id.clone(),
                        result: JsonValue::Null,
                    };
                    self.transport.send(&res)?;
                }
                "exit" => break,
                _ => {
                    if !id.is_null() {
                        let res = object! {
                            jsonrpc: "2.0",
                            id: id.clone(),
                            result: JsonValue::Null,
                        };
                        self.transport.send(&res)?;
                    }
                }
            }
        }
        Ok(())
    }

    fn publish_diagnostics(&mut self, uri: &str) -> io::Result<()> {
        let diags = self
            .documents
            .get(uri)
            .map(|text| analyze_diagnostics(uri, text))
            .unwrap_or_else(|| array![]);
        let notif = object! {
            jsonrpc: "2.0",
            method: "textDocument/publishDiagnostics",
            params: {
                uri: uri,
                diagnostics: diags,
            },
        };
        self.transport.send(&notif)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn frame(v: &JsonValue) -> String {
        let s = v.dump();
        format!("Content-Length: {}\r\n\r\n{s}", s.len())
    }

    #[test]
    fn lsp_initialize_diagnostics_and_symbols() {
        let valid_src =
            "struct Point:\n    x: i32\n    y: i32\n\nfn main() -> i32:\n    return 0\n";
        let broken_src = "fn main() -> i32:\n    return unknown_var\n";

        let mut input = String::new();
        input.push_str(&frame(&object! {
            jsonrpc: "2.0",
            id: 1,
            method: "initialize",
            params: { rootUri: "file:///tmp/demo" },
        }));
        input.push_str(&frame(&object! {
            jsonrpc: "2.0",
            method: "textDocument/didOpen",
            params: { textDocument: { uri: "file:///tmp/demo/main.neo", text: valid_src } },
        }));
        input.push_str(&frame(&object! {
            jsonrpc: "2.0",
            id: 2,
            method: "textDocument/documentSymbol",
            params: { textDocument: { uri: "file:///tmp/demo/main.neo" } },
        }));
        input.push_str(&frame(&object! {
            jsonrpc: "2.0",
            method: "textDocument/didChange",
            params: {
                textDocument: { uri: "file:///tmp/demo/main.neo" },
                contentChanges: [{ text: broken_src }],
            },
        }));
        input.push_str(&frame(&object! {
            jsonrpc: "2.0",
            id: 3,
            method: "shutdown",
        }));
        input.push_str(&frame(&object! {
            jsonrpc: "2.0",
            method: "exit",
        }));

        let mut out = Vec::new();
        let mut server = LspServer::with_io(Cursor::new(input.into_bytes()), &mut out);
        server.run().unwrap();

        let mut reader = Transport::with_io(Cursor::new(out), Vec::new());
        let init = jzon::parse(&reader.read_message().unwrap().unwrap()).unwrap();
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["serverInfo"]["name"], "neoc");

        let diag_ok = jzon::parse(&reader.read_message().unwrap().unwrap()).unwrap();
        assert_eq!(diag_ok["method"], "textDocument/publishDiagnostics");
        assert_eq!(diag_ok["params"]["diagnostics"].len(), 0);

        let syms = jzon::parse(&reader.read_message().unwrap().unwrap()).unwrap();
        assert_eq!(syms["id"], 2);
        assert_eq!(syms["result"].len(), 2);
        assert_eq!(syms["result"][0]["name"], "Point");
        assert_eq!(syms["result"][1]["name"], "main");

        let diag_err = jzon::parse(&reader.read_message().unwrap().unwrap()).unwrap();
        assert_eq!(diag_err["method"], "textDocument/publishDiagnostics");
        assert!(diag_err["params"]["diagnostics"].len() >= 1);

        let shut = jzon::parse(&reader.read_message().unwrap().unwrap()).unwrap();
        assert_eq!(shut["id"], 3);
        assert!(shut["result"].is_null());
    }
}
