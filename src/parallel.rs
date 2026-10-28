use std::fs;
use std::path::PathBuf;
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
        let next_chunk = std::sync::atomic::AtomicUsize::new(0);
        const CHUNK_SIZE: usize = 8;
        let mut all_results = Vec::with_capacity(paths.len());

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads);
            for _ in 0..num_threads {
                let handle = s.spawn(|| {
                    let mut results = Vec::with_capacity(paths.len() / num_threads + CHUNK_SIZE);
                    let mut parser = Parser::new(&[], "").with_lazy_bodies(true);

                    loop {
                        let start_idx = next_chunk.fetch_add(CHUNK_SIZE, std::sync::atomic::Ordering::Relaxed);
                        if start_idx >= paths.len() {
                            break;
                        }
                        let end_idx = (start_idx + CHUNK_SIZE).min(paths.len());

                        for i in start_idx..end_idx {
                            let path = &paths[i];
                            if let Ok(source) = fs::read_to_string(path) {
                                let mut arena = AstArena::with_decl_capacity(64);
                                let mut tokens = Tokens::with_capacity(source.len() / 3);

                                let mut lexer = Lexer::new(&source);
                                lexer.lex(&mut tokens);

                                unsafe {
                                    let tok_slice = std::slice::from_raw_parts(tokens.as_ptr(), tokens.len());
                                    let src_slice = std::str::from_utf8_unchecked(std::slice::from_raw_parts(source.as_ptr(), source.len()));
                                    parser.reset(tok_slice, src_slice);
                                    let _decls = parser.parse_program(&mut arena);
                                    parser.reset(&[], "");
                                }

                                results.push(ParsedFile {
                                    path: path.clone(),
                                    source,
                                    tokens,
                                    arena,
                                });
                            }
                        }
                    }
                    results
                });
                handles.push(handle);
            }

            for handle in handles {
                if let Ok(res) = handle.join() {
                    all_results.extend(res);
                }
            }
        });

        all_results
    }

    pub fn parse_sources<P: AsRef<std::path::Path> + Clone + Send + Sync>(&self, sources: &[(&str, P)]) -> Vec<ParsedFile> {
        if sources.is_empty() {
            return Vec::new();
        }

        let num_threads = self.num_threads.min(sources.len());
        let next_chunk = std::sync::atomic::AtomicUsize::new(0);
        const CHUNK_SIZE: usize = 8;
        let mut all_results = Vec::with_capacity(sources.len());

        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(num_threads);
            for _ in 0..num_threads {
                let handle = s.spawn(|| {
                    let mut results = Vec::with_capacity(sources.len() / num_threads + CHUNK_SIZE);
                    let mut parser = Parser::new(&[], "").with_lazy_bodies(true);

                    loop {
                        let start_idx = next_chunk.fetch_add(CHUNK_SIZE, std::sync::atomic::Ordering::Relaxed);
                        if start_idx >= sources.len() {
                            break;
                        }
                        let end_idx = (start_idx + CHUNK_SIZE).min(sources.len());

                        for i in start_idx..end_idx {
                            let (source_str, _path) = &sources[i];
                            let mut arena = AstArena::with_decl_capacity(64);
                            let mut tokens = Tokens::with_capacity(source_str.len() / 3);

                            let mut lexer = Lexer::new(source_str);
                            lexer.lex(&mut tokens);

                            unsafe {
                                let tok_slice = std::slice::from_raw_parts(tokens.as_ptr(), tokens.len());
                                let src_slice = std::str::from_utf8_unchecked(std::slice::from_raw_parts(source_str.as_ptr(), source_str.len()));
                                parser.reset(tok_slice, src_slice);
                                let _decls = parser.parse_program(&mut arena);
                                parser.reset(&[], "");
                            }

                            results.push(ParsedFile {
                                path: PathBuf::new(),
                                source: String::new(),
                                tokens,
                                arena,
                            });
                        }
                    }
                    results
                });
                handles.push(handle);
            }

            for handle in handles {
                if let Ok(res) = handle.join() {
                    all_results.extend(res);
                }
            }
        });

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

