use std::fs;
use std::time::Instant;
use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::lexer::Lexer;
use neolang::parser::{Parser, ParserScratch};
use neolang::sema::Sema;
use neolang::token::Tokens;

fn measure_scaling_and_bottlenecks() {
    println!("\n=== NEOLANG COMPILER PERFORMANCE & SCALING PROFILE ===");

    let counts = [1, 10, 50, 100, 500];

    for &n in &counts {
        let mut sources = Vec::with_capacity(n);
        for i in 0..n {
            let p = format!("benchmark_codebase/module_{:03}.neo", i);
            sources.push(fs::read_to_string(&p).unwrap());
        }

        // Measure Lexing
        let t_lex_start = Instant::now();
        let mut total_tokens = 0;
        for src in &sources {
            let mut tokens = Tokens::with_capacity(4096);
            let mut lexer = Lexer::new(src);
            lexer.lex(&mut tokens);
            total_tokens += tokens.len();
        }
        let t_lex = t_lex_start.elapsed();

        // Measure Parsing
        let t_parse_start = Instant::now();
        let mut arena = AstArena::new();
        let mut all_decls = Vec::new();
        let mut combined_src = String::new();
        let mut combined_tokens = Tokens::with_capacity(sources.len() * 4096);
        let mut parser_scratch = ParserScratch::new();
        for src in sources.iter() {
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
        let t_parse = t_parse_start.elapsed();
        let decl_list = arena.alloc_decl_list(all_decls);

        // Measure Sema with phase breakdown
        let t_sema_start = Instant::now();
        let mut sema = Sema::new();
        let t_sema_pass1_start = Instant::now();
        sema.register_signatures(&arena, &combined_src, decl_list);
        let t_sema_pass1 = t_sema_pass1_start.elapsed();

        let t_sema_pass2_start = Instant::now();
        sema.validate_all_functions(&arena, &combined_src, decl_list);
        let t_sema_pass2 = t_sema_pass2_start.elapsed();
        let t_sema_total = t_sema_start.elapsed();

        // Measure Codegen with phase breakdown
        let t_codegen_start = Instant::now();
        let mut compiler = Compiler::new(&mut arena, &combined_src, &sema).with_tokens(&combined_tokens);
        let module = compiler.compile_program(decl_list);
        let t_codegen = t_codegen_start.elapsed();

        let total_time = t_lex + t_parse + t_sema_total + t_codegen;

        println!(
            "Files: {:3} | Decls: {:5} | Tokens: {:7} | Lex: {:7.2?} | Parse: {:7.2?} | Sema1: {:7.2?} | Sema2: {:7.2?} | Codegen: {:7.2?} | Total: {:7.2?}",
            n, decl_list.len, total_tokens, t_lex, t_parse, t_sema_pass1, t_sema_pass2, t_codegen, total_time
        );
        println!(
            "           Asm bytes: {:8} | Structs: {} | Enums: {} | Sema errs: {}",
            module.asm.code.len(), sema.structs.len(), sema.enums.len(), sema.errors.len()
        );
    }
}

fn measure_field_access_quadratic_lookup() {
    let mut sources = Vec::new();
    for i in 0..500 {
        let p = format!("benchmark_codebase/module_{:03}.neo", i);
        sources.push(fs::read_to_string(&p).unwrap());
    }

    let mut arena = AstArena::new();
    let mut all_decls = Vec::new();
    let mut combined_src = String::new();
    let mut tokens = Tokens::with_capacity(sources.len() * 4096);
    let mut parser_scratch = ParserScratch::new();
    for src in sources.iter() {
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

    // Now test compiling a function accessing a field in the FIRST struct vs LAST struct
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
    let mut tokens = Tokens::new();
    lexer.lex(&mut tokens);
    let mut parser = Parser::new(&tokens, &combined_src);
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

    let iters = 10_000;

    let t0 = Instant::now();
    for _ in 0..iters {
        let mut compiler = Compiler::new(&mut arena, &combined_src, &sema);
        let _ = compiler.compile_program(d_first);
    }
    let t_first = t0.elapsed();

    let t1 = Instant::now();
    for _ in 0..iters {
        let mut compiler = Compiler::new(&mut arena, &combined_src, &sema);
        let _ = compiler.compile_program(d_last);
    }
    let t_last = t1.elapsed();

    println!("\n=== STRUCT FIELD LOOKUP BENCHMARK ({} iterations) ===", iters);
    println!("Total registered structs: {}", sema.structs.len());
    println!("Field in first struct (Data_0_0.val_0):  {:8.2?} ({:.2?} / compile)", t_first, t_first / iters);
    println!("Field in last struct (Data_499_14.val_14): {:8.2?} ({:.2?} / compile)", t_last, t_last / iters);
    println!("Slowdown ratio: {:.1}x", t_last.as_nanos() as f64 / t_first.as_nanos().max(1) as f64);
}

fn main() {
    measure_scaling_and_bottlenecks();
    measure_field_access_quadratic_lookup();
}
