pub mod completion;
pub mod definition;
pub mod hover;
pub mod json;
pub mod protocol;
pub mod semantic_tokens;
pub mod server;
pub mod state;
pub mod symbols;
pub mod transport;

pub fn run_lsp_server() {
    let mut server = server::LspServer::new();
    if let Err(err) = server.run() {
        eprintln!("[neolang-lsp] Fatal server error: {}", err);
    }
}
