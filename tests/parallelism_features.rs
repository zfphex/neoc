use neolang::ast::AstArena;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::table::TableStorage;
use neolang::token::Tokens;

#[test]
fn test_pipeline_hazard_auto_batching_sema() {
    let src = r#"
struct Vec2:
    x: f32
    y: f32

table Particles(cap = 1024):
    pos: Vec2
    vel: Vec2
    health: f32

sys update_physics(mut p: Particles, dt: f32):
    loop i in 0..10:
        p.pos.x[i] += p.vel.x[i] * dt
        p.pos.y[i] += p.vel.y[i] * dt

sys decay_health(mut p: Particles, rate: f32):
    loop i in 0..10:
        p.health[i] += rate

sys render_particles(mut p: Particles):
    loop i in 0..10:
        p.pos.x[i] += p.health[i]

pipeline simulate_frame(p: Particles, dt: f32):
    update_physics(p, dt)
    decay_health(p, 0.5)
    render_particles(p)

fn main() -> i32:
    return 42
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    // Verify pipeline was registered
    assert_eq!(sema.pipelines.len(), 1);
    let pipe = &sema.pipelines[0];
    assert_eq!(pipe.name, "simulate_frame");
    assert_eq!(pipe.params.len(), 2);

    // Verify hazard auto-batching:
    // Batch 1: update_physics + decay_health (disjoint columns: [pos.x, pos.y] vs [health])
    // Batch 2: render_particles (touches pos.x and health -> hazard conflict with Batch 1, separated by barrier!)
    assert_eq!(
        pipe.batches.len(),
        2,
        "Expected 2 batches, found {}",
        pipe.batches.len()
    );
    assert_eq!(
        pipe.batches[0].call_stmts.len(),
        2,
        "Batch 0 should have 2 concurrent systems"
    );
    assert_eq!(
        pipe.batches[1].call_stmts.len(),
        1,
        "Batch 1 should have 1 system after barrier"
    );
}

#[test]
fn test_view_projection_and_safety_checks() {
    let src = r#"
struct Vec2:
    x: f32
    y: f32

table Asteroids(cap = 1024):
    id: i32
    mass: f32
    pos: Vec2
    vel: Vec2

view Moving:
    pos: Vec2
    vel: Vec2

sys step_moving(mut m: Moving, dt: f32):
    par loop m in m:
        m.pos.x += m.vel.x * dt
        m.pos.y += m.vel.y * dt

sys invalid_access(mut m: Moving):
    par loop m in m:
        m.mass += 1.0

fn main() -> i32:
    return 1
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    // invalid_access touches 'mass' which is not in view Moving!
    let has_view_violation = sema
        .errors
        .iter()
        .any(|e| e.contains("accesses table columns outside of declared view 'Moving'"));
    assert!(
        has_view_violation,
        "Expected view violation error in: {:?}",
        sema.errors
    );
}

#[test]
fn test_table_append_all_storage() {
    // Column layout: col 0 = u32 (4 bytes), col 1 = f32 (4 bytes)
    let elem_sizes = vec![4, 4];
    let mut t1 = TableStorage::new(&elem_sizes, 16);
    let mut t2 = TableStorage::new(&elem_sizes, 16);

    // Populate t1 with 5 rows
    for i in 0..5 {
        let h = t1.spawn();
        let row = t1.get_row(h).unwrap();
        unsafe {
            let col0 = *t1.header.columns.add(0) as *mut u32;
            let col1 = *t1.header.columns.add(1) as *mut f32;
            *col0.add(row as usize) = i as u32;
            *col1.add(row as usize) = (i as f32) * 1.5;
        }
    }
    assert_eq!(t1.header.count, 5);

    // Populate t2 with 10 rows
    for i in 0..10 {
        let h = t2.spawn();
        let row = t2.get_row(h).unwrap();
        unsafe {
            let col0 = *t2.header.columns.add(0) as *mut u32;
            let col1 = *t2.header.columns.add(1) as *mut f32;
            *col0.add(row as usize) = (100 + i) as u32;
            *col1.add(row as usize) = ((100 + i) as f32) * 2.0;
        }
    }
    assert_eq!(t2.header.count, 10);

    // Append all rows from t2 to t1
    t1.append_all(&t2);
    assert_eq!(t1.header.count, 15);

    // Verify first 5 rows
    for i in 0..5 {
        unsafe {
            let col0 = *t1.header.columns.add(0) as *mut u32;
            let col1 = *t1.header.columns.add(1) as *mut f32;
            assert_eq!(*col0.add(i), i as u32);
            assert_eq!(*col1.add(i), (i as f32) * 1.5);
        }
    }

    // Verify appended 10 rows
    for i in 0..10 {
        unsafe {
            let col0 = *t1.header.columns.add(0) as *mut u32;
            let col1 = *t1.header.columns.add(1) as *mut f32;
            assert_eq!(*col0.add(5 + i), (100 + i) as u32);
            assert_eq!(*col1.add(5 + i), ((100 + i) as f32) * 2.0);
        }
    }
}

#[test]
fn test_par_loop_jit_execution() {
    let src = r#"
fn sum_parallel() -> i32:
    mut total = 0
    par loop i in 0..1000:
        total += 1
    return total

fn main() -> i32:
    return sum_parallel()
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema)
            .with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "ARM64 errors: {:?}",
            arm_module.errors
        );
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            let res = main_fn();
            assert!(res > 0, "Expected positive loop result, got {}", res);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
        let module = compiler.compile_program(decls);
        assert!(
            module.errors.is_empty(),
            "x86_64 errors: {:?}",
            module.errors
        );
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            let res = main_fn();
            assert!(res > 0, "Expected positive loop result, got {}", res);
        }
    }
}

#[test]
fn test_worker_thread_pool_persistence_and_rapid_par_loop() {
    let src = r#"
fn run_rapid_par_loop() -> i32:
    mut count = 0
    loop iter in 0..20:
        par loop i in 0..300:
            count += 1
    return count

fn main() -> i32:
    return run_rapid_par_loop()
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema)
            .with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "ARM64 errors: {:?}",
            arm_module.errors
        );
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            let res = main_fn();
            assert!(
                res > 0,
                "Expected positive loop result across 20 rapid par for dispatches, got {}",
                res
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
        let module = compiler.compile_program(decls);
        assert!(
            module.errors.is_empty(),
            "x86_64 errors: {:?}",
            module.errors
        );
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            let res = main_fn();
            assert!(
                res > 0,
                "Expected positive loop result across 20 rapid par for dispatches, got {}",
                res
            );
        }
    }
}

#[test]
fn test_table_append_all_method_call_jit() {
    let src = r#"
table Quads(cap = 128):
    id: i32

fn main() -> i32:
    q1 = Quads(cap = 32)
    q1.spawn()
    q1.spawn()

    q2 = Quads(cap = 32)
    q2.spawn()
    q2.spawn()
    q2.spawn()

    q1.append_all(q2)
    return q1.len()
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema)
            .with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "ARM64 errors: {:?}",
            arm_module.errors
        );
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            let count = main_fn();
            assert_eq!(
                count, 5,
                "Expected 2 + 3 = 5 rows after append_all, got {}",
                count
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
        let module = compiler.compile_program(decls);
        assert!(
            module.errors.is_empty(),
            "x86_64 errors: {:?}",
            module.errors
        );
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            let count = main_fn();
            assert_eq!(
                count, 5,
                "Expected 2 + 3 = 5 rows after append_all, got {}",
                count
            );
        }
    }
}

#[test]
fn test_pipeline_execution_jit() {
    let src = r#"
table Points(cap = 128):
    x: i32
    y: i32
    z: i32

sys step_x(mut p: Points, delta: i32):
    loop i in 0..10:
        p.x[i] += delta

sys step_y(mut p: Points, delta: i32):
    loop i in 0..10:
        p.y[i] += delta

sys step_z(mut p: Points):
    loop i in 0..10:
        p.z[i] += p.x[i] + p.y[i]

pipeline run_points(p: Points, d: i32):
    step_x(p, d)
    step_y(p, d)
    step_z(p)

fn main() -> i32:
    pts = Points(cap = 32)
    loop i in 0..10:
        pts.spawn()
    run_points(pts, 5)
    return pts.len()
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);

    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema)
            .with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(
            arm_module.errors.is_empty(),
            "ARM64 errors: {:?}",
            arm_module.errors
        );
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            let count = main_fn();
            assert_eq!(
                count, 10,
                "Expected 10 points processed through pipeline, got {}",
                count
            );
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
        let module = compiler.compile_program(decls);
        assert!(
            module.errors.is_empty(),
            "x86_64 errors: {:?}",
            module.errors
        );
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 =
                unsafe { std::mem::transmute((jit.exec_mem as *const u8).add(entry)) };
            let count = main_fn();
            assert_eq!(
                count, 10,
                "Expected 10 points processed through pipeline, got {}",
                count
            );
        }
    }
}

#[test]
fn test_par_loop_coarse_nested_and_fb_fill() {
    let src = r#"
fn branch_par_helper(x: i32, use_par: bool) -> i32:
    out: [i32] = alloc_slice(i32, 8)
    if !use_par:
        loop i in 0..8:
            out[i] = i
    else:
        par loop i in 0..8:
            out[i] = i
    return x + out[7]

fn main() -> i32:
    if branch_par_helper(100, false) != 107:
        return 4
    if branch_par_helper(100, true) != 107:
        return 5

    out: [i32] = alloc_slice(i32, 16)
    par loop i in 0..16:
        mut inner = 0
        par loop j in 0..4:
            inner += j + 1
        out[i] = i * 10 + inner

    mut sum = 0
    loop i in 0..16:
        if out[i] != i * 10 + 10:
            return 1
        sum += out[i]

    fb: [u32] = alloc_slice(u32, 64 * 256)
    loop frame in 0..200:
        bands = 2 + (frame % 15)
        par loop band in 0..bands:
            by0 = band * 16
            neolang_fb_fill_rect(fb, 64, 0, by0, 64, 16, (band + 1) as u32)

    par loop band in 0..16:
        by0 = band * 16
        neolang_fb_fill_rect(fb, 64, 0, by0, 64, 16, (band + 1) as u32)

    loop y in 0..256:
        expected = ((y / 16) + 1) as u32
        if fb[y * 64] != expected || fb[y * 64 + 63] != expected:
            return 2

    if sum != 1360:
        return 3
    return 0
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    sema.validate_all_functions(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema)
        .with_tokens(&tokens);
    let arm_module = arm_compiler.compile_program(decls);
    assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);

    #[cfg(target_arch = "x86_64")]
    {
        let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
        let module = compiler.compile_program(decls);
        assert!(module.errors.is_empty(), "x86_64 errors: {:?}", module.errors);
        let entry = module.entry_point.expect("main found");
        let jit = JitEngine::new(&module.asm.code).expect("jit alloc");
        let code = jit.exec_at_offset(entry);
        assert_eq!(code, 0, "Expected 0, got {}", code);
    }
}
