use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::thread;

use crate::ast::AstArena;
use crate::lexer::Lexer;
use crate::parser::Parser;
use crate::token::Tokens;

pub struct ParsedFile {
    pub path: PathBuf,
    pub source: String,
    pub tokens: Tokens,
    pub arena: AstArena,
}

#[derive(Default)]
pub struct ParallelPipeline {
    num_threads: usize,
}

impl ParallelPipeline {
    pub fn new() -> Self {
        let num_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self { num_threads }
    }

    pub fn parse_files(&self, paths: &[PathBuf]) -> Vec<ParsedFile> {
        if paths.is_empty() {
            return Vec::new();
        }

        let num_threads = self.num_threads.min(paths.len());
        let next_idx = Arc::new(AtomicUsize::new(0));

        let paths_arc = Arc::new(paths.to_vec());
        let mut handles = Vec::with_capacity(num_threads);

        for _ in 0..num_threads {
            let idx_ref = Arc::clone(&next_idx);
            let paths_ref = Arc::clone(&paths_arc);

            let handle = thread::spawn(move || {
                let mut results = Vec::new();

                loop {
                    let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= paths_ref.len() {
                        break;
                    }

                    let path = &paths_ref[i];
                    if let Ok(source) = fs::read_to_string(path) {
                        let mut tokens = Tokens::with_capacity(4096);
                        let mut arena = AstArena::new();

                        let mut lexer = Lexer::new(&source);
                        lexer.lex(&mut tokens);

                        let mut parser = Parser::new(&tokens, &source);
                        let _decls = parser.parse_program(&mut arena);

                        results.push(ParsedFile {
                            path: path.clone(),
                            source,
                            tokens,
                            arena,
                        });
                    }
                }
                results
            });

            handles.push(handle);
        }

        let mut all_results = Vec::with_capacity(paths.len());
        for handle in handles {
            if let Ok(res) = handle.join() {
                all_results.extend(res);
            }
        }
        all_results
    }
}

