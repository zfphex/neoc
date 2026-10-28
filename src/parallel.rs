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
                let mut tokens = Tokens::with_capacity(4096);
                let mut parser_scratch = crate::parser::ParserScratch::new();

                loop {
                    let i = idx_ref.fetch_add(1, Ordering::Relaxed);
                    if i >= paths_ref.len() {
                        break;
                    }

                    let path = &paths_ref[i];
                    if let Ok(source) = fs::read_to_string(path) {
                        let mut arena = AstArena::new();
                        tokens.clear();

                        let mut lexer = Lexer::new(&source);
                        lexer.lex(&mut tokens);

                        let mut parser = Parser::new_with_scratch(&tokens, &source, parser_scratch).with_lazy_bodies(true);
                        let _decls = parser.parse_program(&mut arena);
                        parser_scratch = parser.take_scratch();

                        results.push(ParsedFile {
                            path: path.clone(),
                            source,
                            tokens: tokens.clone(),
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

pub struct ParallelDispatcher {
    num_threads: usize,
}

impl Default for ParallelDispatcher {
    fn default() -> Self {
        Self::new()
    }
}

impl ParallelDispatcher {
    pub fn new() -> Self {
        let num_threads = thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4);
        Self { num_threads }
    }

    pub fn dispatch_rows<F>(&self, total_rows: u32, f: F)
    where
        F: Fn(u32, u32) + Send + Sync + 'static + Copy,
    {
        if total_rows == 0 {
            return;
        }

        let threads = self.num_threads.min(total_rows as usize).max(1);
        let chunk_size = (total_rows + threads as u32 - 1) / threads as u32;
        let mut handles = Vec::with_capacity(threads);

        for t in 0..threads {
            let start = t as u32 * chunk_size;
            let end = ((t as u32 + 1) * chunk_size).min(total_rows);
            if start >= end {
                break;
            }

            let handle = thread::spawn(move || {
                f(start, end);
            });
            handles.push(handle);
        }

        for handle in handles {
            let _ = handle.join();
        }
    }

    pub fn dispatch_two_tasks<F1, F2>(
        &self,
        conflict: bool,
        task_a: F1,
        task_b: F2,
    ) where
        F1: FnOnce() + Send + 'static,
        F2: FnOnce() + Send + 'static,
    {
        if conflict {
            task_a();
            task_b();
        } else {
            let handle_a = thread::spawn(task_a);
            let handle_b = thread::spawn(task_b);
            let _ = handle_a.join();
            let _ = handle_b.join();
        }
    }
}

