use criterion::{criterion_group, criterion_main, Criterion};
use neolang::ast::{AstArena, ExprKind, StmtKind};
use neolang::compiler::Compiler;
use neolang::lexer::Lexer;
use neolang::parallel::ParallelPipeline;
use neolang::parser::Parser;
use neolang::sema::Sema;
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

    c.bench_function("parser_lazy_single_file", |b| {
        let mut arena = AstArena::new();
        b.iter(|| {
            arena.clear();
            let mut parser = Parser::new(&tokens, &src).with_lazy_bodies(true);
            let _decls = parser.parse_program(&mut arena);
        });
    });
}

fn bench_sema(c: &mut Criterion) {
    let src = fs::read_to_string("benchmark_codebase/module_000.neo").unwrap();
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(&src);
    lexer.lex(&mut tokens);
    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, &src);
    let decls = parser.parse_program(&mut arena);

    c.bench_function("sema_single_file", |b| {
        b.iter(|| {
            let mut sema = Sema::new();
            sema.register_decls(&arena, &src, decls);
        });
    });
}

fn bench_codegen(c: &mut Criterion) {
    let src = fs::read_to_string("benchmark_codebase/module_000.neo").unwrap();
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(&src);
    lexer.lex(&mut tokens);
    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, &src);
    let decls = parser.parse_program(&mut arena);
    let mut sema = Sema::new();
    sema.register_decls(&arena, &src, decls);

    c.bench_function("codegen_single_file", |b| {
        b.iter(|| {
            let mut compiler = Compiler::new(&mut arena, &src, &sema);
            let _module = compiler.compile_program(decls);
        });
    });
}

fn bench_end_to_end_single_file(c: &mut Criterion) {
    let src = fs::read_to_string("benchmark_codebase/module_000.neo").unwrap();
    c.bench_function("end_to_end_single_file", |b| {
        let mut tokens = Tokens::new();
        let mut arena = AstArena::new();
        b.iter(|| {
            tokens.clear();
            arena.clear();
            let mut lexer = Lexer::new(&src);
            lexer.lex(&mut tokens);
            let mut parser = Parser::new(&tokens, &src);
            let decls = parser.parse_program(&mut arena);
            let mut sema = Sema::new();
            sema.register_decls(&arena, &src, decls);
            let mut compiler = Compiler::new(&mut arena, &src, &sema);
            let _module = compiler.compile_program(decls);
        });
    });

    c.bench_function("end_to_end_lazy_single_file", |b| {
        let mut tokens = Tokens::new();
        let mut arena = AstArena::new();
        b.iter(|| {
            tokens.clear();
            arena.clear();
            let mut lexer = Lexer::new(&src);
            lexer.lex(&mut tokens);
            let mut parser = Parser::new(&tokens, &src).with_lazy_bodies(true);
            let decls = parser.parse_program(&mut arena);
            let mut sema = Sema::new();
            sema.register_signatures(&arena, &src, decls);
            let mut compiler = Compiler::new(&mut arena, &src, &sema);
            let _module = compiler.compile_program(decls);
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

    let mut in_memory_sources: Vec<(String, PathBuf)> = Vec::with_capacity(500);
    for p in &paths {
        in_memory_sources.push((fs::read_to_string(p).unwrap(), p.clone()));
    }
    let source_refs: Vec<(&str, &PathBuf)> = in_memory_sources.iter().map(|(s, p)| (s.as_str(), p)).collect();

    c.bench_function("pipeline_500_in_memory", |b| {
        b.iter(|| {
            let _results = pipeline.parse_sources(&source_refs);
        });
    });
}

criterion_group!(benches, bench_lexer, bench_parser, bench_sema, bench_codegen, bench_end_to_end_single_file, bench_ast_arena, bench_parallel_pipeline);
criterion_main!(benches);

