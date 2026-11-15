use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::table::TableStorage;
use neolang::token::Tokens;

#[test]
fn test_sys_complex_expression_register_clobber() {
    let src = r#"
table Quads(cap = 64):
    rect_x: f32
    rect_y: f32
    dist: f32

sys calc_dist(mut q: Quads, mx: f32, my: f32):
    loop i in q.rows:
        q.dist[i] = (q.rect_x[i] - mx) * (q.rect_x[i] - mx) + (q.rect_y[i] - my) * (q.rect_y[i] - my)
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let sys_offset = module.sys_offsets[0].expect("sys offset");
    let mut table = TableStorage::new(&[4, 4, 4], 64);
    for i in 0..8 {
        table.spawn();
        let rx = table.column_ptr(0) as *mut f32;
        let ry = table.column_ptr(1) as *mut f32;
        let dst = table.column_ptr(2) as *mut f32;
        unsafe {
            *rx.add(i) = 10.0 + i as f32;
            *ry.add(i) = 20.0 + i as f32;
            *dst.add(i) = 0.0;
        }
    }

    let jit = JitEngine::new(&module.asm.code).expect("jit");
    let sys_fn: extern "C" fn(*mut neolang::table::TableHeader, u64, u64) = unsafe {
        std::mem::transmute((jit.exec_mem as *const u8).add(sys_offset))
    };
    let mut header = table.as_header();
    let mx_bits = 5.0f32.to_bits() as u64;
    let my_bits = 8.0f32.to_bits() as u64;
    sys_fn(&mut header, mx_bits, my_bits);

    let dst = table.column_ptr(2) as *mut f32;
    for i in 0..8 {
        let x = 10.0 + i as f32;
        let y = 20.0 + i as f32;
        let dx = x - 5.0;
        let dy = y - 8.0;
        let expected = dx * dx + dy * dy;
        let actual = unsafe { *dst.add(i) };
        println!("row {}: expected={}, actual={}", i, expected, actual);
        assert!((actual - expected).abs() < 1e-4, "row {} mismatch: got {}, expected {}", i, actual, expected);
    }
}

#[test]
fn test_sys_local_variables_in_loop() {
    let src = r#"
table Particles(cap = 64):
    pos: f32
    vel: f32

sys step_sim(mut p: Particles, dt: f32):
    loop i in p.rows:
        delta = p.vel[i] * dt
        p.pos[i] += delta
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let sys_offset = module.sys_offsets[0].expect("sys offset");
    let mut table = TableStorage::new(&[4, 4], 64);
    for i in 0..8 {
        table.spawn();
        let pos = table.column_ptr(0) as *mut f32;
        let vel = table.column_ptr(1) as *mut f32;
        unsafe {
            *pos.add(i) = 100.0;
            *vel.add(i) = 2.0;
        }
    }

    let jit = JitEngine::new(&module.asm.code).expect("jit");
    let sys_fn: extern "C" fn(*mut neolang::table::TableHeader, u64) = unsafe {
        std::mem::transmute((jit.exec_mem as *const u8).add(sys_offset))
    };
    let mut header = table.as_header();
    let dt_bits = 0.5f32.to_bits() as u64;
    sys_fn(&mut header, dt_bits);

    let pos = table.column_ptr(0) as *mut f32;
    for i in 0..8 {
        let expected = 100.0 + 2.0 * 0.5;
        let actual = unsafe { *pos.add(i) };
        println!("row {}: expected={}, actual={}", i, expected, actual);
        assert!((actual - expected).abs() < 1e-4, "row {} mismatch: got {}, expected {}", i, actual, expected);
    }
}

#[test]
fn test_sys_i32_columns() {
    let src = r#"
table Points(cap = 64):
    x: i32
    y: i32

sys step_points(mut p: Points, delta: i32):
    loop i in p.rows:
        p.x[i] = p.y[i] * delta
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let sys_offset = module.sys_offsets[0].expect("sys offset");
    let mut table = TableStorage::new(&[4, 4], 64);
    for i in 0..8 {
        table.spawn();
        let x = table.column_ptr(0) as *mut i32;
        let y = table.column_ptr(1) as *mut i32;
        unsafe {
            *x.add(i) = 10;
            *y.add(i) = 5;
        }
    }

    let jit = JitEngine::new(&module.asm.code).expect("jit");
    let sys_fn: extern "C" fn(*mut neolang::table::TableHeader, i64) = unsafe {
        std::mem::transmute((jit.exec_mem as *const u8).add(sys_offset))
    };
    let mut header = table.as_header();
    sys_fn(&mut header, 3);

    let x = table.column_ptr(0) as *mut i32;
    for i in 0..8 {
        let expected = 5 * 3;
        let actual = unsafe { *x.add(i) };
        println!("row {}: expected={}, actual={}", i, expected, actual);
        assert_eq!(actual, expected, "row {} mismatch: got {}, expected {}", i, actual, expected);
    }
}

#[test]
fn test_sys_tail_contamination() {
    let src = r#"
table Particles(cap = 64):
    pos: f32

sys step_pos(mut p: Particles, dt: f32):
    loop i in p.rows:
        p.pos[i] += dt
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let sys_offset = module.sys_offsets[0].expect("sys offset");
    let mut table = TableStorage::new(&[4], 64);
    // Spawn only 3 rows
    for i in 0..3 {
        table.spawn();
        let pos = table.column_ptr(0) as *mut f32;
        unsafe {
            *pos.add(i) = 10.0;
        }
    }
    // Put a sentinel value in rows 3..7 (unallocated rows)
    let pos = table.column_ptr(0) as *mut f32;
    for i in 3..8 {
        unsafe {
            *pos.add(i) = 999.0;
        }
    }

    let jit = JitEngine::new(&module.asm.code).expect("jit");
    let sys_fn: extern "C" fn(*mut neolang::table::TableHeader, u64) = unsafe {
        std::mem::transmute((jit.exec_mem as *const u8).add(sys_offset))
    };
    let mut header = table.as_header();
    let dt_bits = 1.0f32.to_bits() as u64;
    sys_fn(&mut header, dt_bits);

    // Active rows should be updated
    for i in 0..3 {
        let actual = unsafe { *pos.add(i) };
        assert_eq!(actual, 11.0);
    }

    // Rows beyond count (3..8) should NOT be modified!
    for i in 3..8 {
        let actual = unsafe { *pos.add(i) };
        println!("unallocated row {}: actual={}", i, actual);
        assert_eq!(actual, 999.0, "row {} was corrupted by SIMD overshoot: got {}", i, actual);
    }
}

#[test]
fn test_sys_more_than_8_columns() {
    let src = r#"
table Wide(cap = 64):
    c0: f32
    c1: f32
    c2: f32
    c3: f32
    c4: f32
    c5: f32
    c6: f32
    c7: f32
    c8: f32
    c9: f32

sys step_wide(mut w: Wide):
    loop i in w.rows:
        w.c9[i] = w.c0[i] + w.c1[i] + w.c2[i] + w.c3[i] + w.c4[i] + w.c5[i] + w.c6[i] + w.c7[i] + w.c8[i]
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let sys_offset = module.sys_offsets[0].expect("sys offset");
    let mut table = TableStorage::new(&[4; 10], 64);
    for i in 0..8 {
        table.spawn();
        for col in 0..9 {
            let ptr = table.column_ptr(col) as *mut f32;
            unsafe { *ptr.add(i) = 1.0; }
        }
        let c9 = table.column_ptr(9) as *mut f32;
        unsafe { *c9.add(i) = 0.0; }
    }

    let jit = JitEngine::new(&module.asm.code).expect("jit");
    let sys_fn: extern "C" fn(*mut neolang::table::TableHeader) = unsafe {
        std::mem::transmute((jit.exec_mem as *const u8).add(sys_offset))
    };
    let mut header = table.as_header();
    sys_fn(&mut header);

    let c9 = table.column_ptr(9) as *mut f32;
    for i in 0..8 {
        let actual9 = unsafe { *c9.add(i) };
        println!("row {}: c9={}", i, actual9);
        assert_eq!(actual9, 9.0, "c9 not updated");
    }
}

#[test]
fn test_sys_where_masking_with_tail() {
    let src = r#"
table Particles(cap = 16):
    active: f32
    speed: f32

sys update_particles(mut p: Particles):
    loop i in p.rows where p.active[i]:
        p.speed[i] += 10.0
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let sys_offset = module.sys_offsets[0].expect("sys offset found");
    let mut table = TableStorage::new(&[4, 4], 16);
    for i in 0..11 {
        table.spawn();
        let act = table.column_ptr(0) as *mut f32;
        let spd = table.column_ptr(1) as *mut f32;
        unsafe {
            *act.add(i) = if i % 2 == 0 { 1.0 } else { 0.0 };
            *spd.add(i) = 5.0;
        }
    }
    let spd = table.column_ptr(1) as *mut f32;
    for i in 11..16 {
        unsafe {
            *spd.add(i) = 999.0;
        }
    }

    let jit = JitEngine::new(&module.asm.code).expect("jit");
    let sys_fn: extern "C" fn(*mut neolang::table::TableHeader) = unsafe {
        std::mem::transmute((jit.exec_mem as *const u8).add(sys_offset))
    };
    let mut header = table.as_header();
    sys_fn(&mut header);

    for i in 0..11 {
        unsafe {
            let expected = if i % 2 == 0 { 15.0 } else { 5.0 };
            assert_eq!(*spd.add(i), expected, "row {} mismatch: got {}, expected {}", i, *spd.add(i), expected);
        }
    }
    for i in 11..16 {
        unsafe {
            assert_eq!(*spd.add(i), 999.0, "unallocated row {} contaminated", i);
        }
    }
}
