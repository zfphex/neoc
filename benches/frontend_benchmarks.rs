use criterion::{criterion_group, criterion_main, Criterion};
use neolang::ast::{AstArena, ExprKind, StmtKind};
use neolang::lexer::Lexer;
use neolang::parallel::ParallelPipeline;
use neolang::parser::Parser;
use neolang::token::Tokens;
use std::fs;
use std::path::PathBuf;

fn bench_lexer(c: &mut Criterion) {
    let src = fs::read_to_string("benchmark_codebase/module_000.neo").unwrap();
    c.bench_function("lexer_single_file", |b| {
        let mut tokens = Tokens::new();
        b.iter(|| {
            tokens.clear();
            let mut lexer = Lexer::new(&src);
            lexer.lex(&mut tokens);
        });
    });
}

fn bench_parser(c: &mut Criterion) {
    let src = fs::read_to_string("benchmark_codebase/module_000.neo").unwrap();
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(&src);
    lexer.lex(&mut tokens);

    c.bench_function("parser_single_file", |b| {
        let mut arena = AstArena::new();
        b.iter(|| {
            arena.clear();
            let mut parser = Parser::new(&tokens, &src);
            let _decls = parser.parse_program(&mut arena);
        });
    });
}

fn bench_ast_arena(c: &mut Criterion) {
    c.bench_function("ast_arena_alloc_clear", |b| {
        let mut arena = AstArena::new();
        b.iter(|| {
            arena.clear();
            for i in 0..1000 {
                let e1 = arena.alloc_expr(ExprKind::IntLit(i));
                let e2 = arena.alloc_expr(ExprKind::IntLit(i + 1));
                let _s = arena.alloc_stmt(StmtKind::Expr(e1));
                let _s2 = arena.alloc_stmt(StmtKind::Expr(e2));
            }
        });
    });
}

fn bench_parallel_pipeline(c: &mut Criterion) {
    let mut paths = Vec::with_capacity(500);
    for i in 0..500 {
        paths.push(PathBuf::from(format!("benchmark_codebase/module_{:03}.neo", i)));
    }
    let pipeline = ParallelPipeline::new();

    c.bench_function("pipeline_500_files", |b| {
        b.iter(|| {
            let _results = pipeline.parse_files(&paths);
        });
    });
}

criterion_group!(benches, bench_lexer, bench_parser, bench_ast_arena, bench_parallel_pipeline);
criterion_main!(benches);
