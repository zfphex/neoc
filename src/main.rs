use std::fs;
use std::time::Instant;
use neolang::parallel::ParallelPipeline;

fn main() {
    let mut files = Vec::new();
    let dir = if fs::metadata("benchmark_codebase").is_ok() {
        "benchmark_codebase"
    } else {
        "examples"
    };

    if let Ok(entries) = fs::read_dir(dir) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path.extension().map_or(false, |ext| ext == "neo") {
                files.push(path);
            }
        }
    }

    let pipeline = ParallelPipeline::new();
    let start = Instant::now();
    let results = pipeline.parse_files(&files);
    let duration = start.elapsed();

    println!("Parsed {} files in {:?}", results.len(), duration);

    let total_tokens: usize = results.iter().map(|r| r.tokens.len()).sum();
    let total_exprs: usize = results.iter().map(|r| r.arena.exprs.len()).sum();
    let total_stmts: usize = results.iter().map(|r| r.arena.stmts.len()).sum();
    let total_decls: usize = results.iter().map(|r| r.arena.decls.len()).sum();

    println!(
        "Total Tokens: {}, Total AST Nodes (Exprs: {}, Stmts: {}, Decls: {})",
        total_tokens, total_exprs, total_stmts, total_decls
    );
}
