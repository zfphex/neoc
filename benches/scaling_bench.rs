use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::lexer::Lexer;
use neolang::parser::{Parser, ParserScratch};
use neolang::sema::Sema;
use neolang::token::Tokens;
use std::fs;
use std::time::Duration;

fn load_sources(count: usize) -> Vec<String> {
    let mut sources = Vec::with_capacity(count);
    for i in 0..count {
        let p = format!("benchmark_codebase/module_{:03}.neo", i);
        sources.push(fs::read_to_string(&p).unwrap_or_else(|e| {
            panic!("Failed to read benchmark codebase file {}: {}", p, e)
        }));
    }
    sources
}

fn bench_scaling_end_to_end(c: &mut Criterion) {
    let sources = load_sources(500);

    let mut group = c.benchmark_group("compiler_scaling");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    for &n in &[1, 10, 50, 100, 500] {
        group.bench_with_input(BenchmarkId::new("end_to_end", n), &n, |b, &n| {
            b.iter(|| {
                let mut arena = AstArena::new();
                let mut all_decls = Vec::new();
                let mut combined_src = String::new();
                let mut combined_tokens = Tokens::with_capacity(n * 4096);
                let mut parser_scratch = ParserScratch::new();

                for src in &sources[0..n] {
                    let base_offset = combined_src.len() as u32;
                    combined_src.push_str(src);
                    combined_src.push('\n');

                    let mut lexer = Lexer::new_with_offset(src, base_offset);
                    let start_tok_idx = combined_tokens.len();
                    lexer.lex_append(&mut combined_tokens);

                    let mut parser = Parser::new_with_scratch(&combined_tokens, &combined_src, parser_scratch)
                        .with_pos(start_tok_idx)
                        .with_lazy_bodies(true);
                    let decls = parser.parse_program(&mut arena);
                    all_decls.extend_from_slice(arena.decl_slice(decls));
                    parser_scratch = parser.take_scratch();
                }
                let decl_list = arena.alloc_decl_list(all_decls);

                let mut sema = Sema::new();
                sema.register_signatures(&arena, &combined_src, decl_list);
                sema.validate_all_functions(&arena, &combined_src, decl_list);

                let mut compiler = Compiler::new(&mut arena, &combined_src, &sema).with_tokens(&combined_tokens);
                let module = compiler.compile_program(decl_list);
                black_box(module);
            });
        });
    }
    group.finish();
}

fn bench_scaling_sema(c: &mut Criterion) {
    let sources = load_sources(500);

    let mut group = c.benchmark_group("scaling_sema_signatures");
    group.sample_size(10);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));

    for &n in &[1, 10, 50, 100, 500] {
        let mut arena = AstArena::new();
        let mut all_decls = Vec::new();
        let mut combined_src = String::new();
        let mut combined_tokens = Tokens::with_capacity(n * 4096);
        let mut parser_scratch = ParserScratch::new();

        for src in &sources[0..n] {
            let base_offset = combined_src.len() as u32;
            combined_src.push_str(src);
            combined_src.push('\n');

            let mut lexer = Lexer::new_with_offset(src, base_offset);
            let start_tok_idx = combined_tokens.len();
            lexer.lex_append(&mut combined_tokens);

            let mut parser = Parser::new_with_scratch(&combined_tokens, &combined_src, parser_scratch)
                .with_pos(start_tok_idx)
                .with_lazy_bodies(true);
            let decls = parser.parse_program(&mut arena);
            all_decls.extend_from_slice(arena.decl_slice(decls));
            parser_scratch = parser.take_scratch();
        }
        let decl_list = arena.alloc_decl_list(all_decls);

        group.bench_with_input(BenchmarkId::new("register_signatures", n), &n, |b, _| {
            b.iter(|| {
                let mut sema = Sema::new();
                sema.register_signatures(&arena, &combined_src, decl_list);
                black_box(sema);
            });
        });
    }
    group.finish();
}

fn bench_field_lookup(c: &mut Criterion) {
    let sources = load_sources(500);

    let mut arena = AstArena::new();
    let mut all_decls = Vec::new();
    let mut combined_src = String::new();
    let mut tokens = Tokens::with_capacity(sources.len() * 4096);
    let mut parser_scratch = ParserScratch::new();
    for src in &sources {
        let base_offset = combined_src.len() as u32;
        combined_src.push_str(src);
        combined_src.push('\n');

        let mut lexer = Lexer::new_with_offset(src, base_offset);
        let start_tok_idx = tokens.len();
        lexer.lex_append(&mut tokens);

        let mut parser = Parser::new_with_scratch(&tokens, &combined_src, parser_scratch)
            .with_pos(start_tok_idx)
            .with_lazy_bodies(true);
        let decls = parser.parse_program(&mut arena);
        all_decls.extend_from_slice(arena.decl_slice(decls));
        parser_scratch = parser.take_scratch();
    }
    let decl_list = arena.alloc_decl_list(all_decls);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, &combined_src, decl_list);

    let test_src_first = r#"
fn bench_first(d: Data_0_0) -> u32:
    d.val_0
"#;
    let test_src_last = r#"
fn bench_last(d: Data_499_14) -> u32:
    d.val_14
"#;

    let base_first = combined_src.len() as u32;
    combined_src.push_str(test_src_first);
    let mut lexer = Lexer::new_with_offset(test_src_first, base_first);
    let mut tokens1 = Tokens::new();
    lexer.lex(&mut tokens1);
    let mut parser = Parser::new(&tokens1, &combined_src);
    let d_first = parser.parse_program(&mut arena);
    sema.register_signatures(&arena, &combined_src, d_first);

    let base_last = combined_src.len() as u32;
    combined_src.push_str(test_src_last);
    let mut lexer2 = Lexer::new_with_offset(test_src_last, base_last);
    let mut tokens2 = Tokens::new();
    lexer2.lex(&mut tokens2);
    let mut parser2 = Parser::new(&tokens2, &combined_src);
    let d_last = parser2.parse_program(&mut arena);
    sema.register_signatures(&arena, &combined_src, d_last);

    let mut group = c.benchmark_group("struct_field_lookup");
    group.bench_function("first_struct_field", |b| {
        b.iter(|| {
            let mut compiler = Compiler::new(&mut arena, &combined_src, &sema);
            let module = compiler.compile_program(d_first);
            black_box(module);
        });
    });
    group.bench_function("last_struct_field", |b| {
        b.iter(|| {
            let mut compiler = Compiler::new(&mut arena, &combined_src, &sema);
            let module = compiler.compile_program(d_last);
            black_box(module);
        });
    });
    group.finish();
}

criterion_group!(
    benches,
    bench_scaling_end_to_end,
    bench_scaling_sema,
    bench_field_lookup
);
criterion_main!(benches);
