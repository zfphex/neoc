use neolang::ast::AstArena;
use neolang::jit::JitEngine;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::{Sema, TableAccessMask};
use neolang::table::TableStorage;
use neolang::token::Tokens;
use neolang::x86_64::{Assembler, Reg};

#[test]
fn test_frontend_data_oriented_grammar() {
    let src = r#"
struct Vec2:
    x: f32
    y: f32

table Particles(cap = 65536):
    pos: Vec2
    vel: Vec2
    health: f32
    active: bool

view Collider:
    pos: Vec2
    vel: Vec2
    radius: f32

proto Integrator:
    step: sys(mut c: Collider, dt: f32) reads(pos, vel) writes(pos)
    dampen: sys(mut c: Collider, factor: f32) reads(vel) writes(vel)

bind EulerPhysics as Integrator:
    step = euler_step
    dampen = linear_dampen

sys integrate_motion(mut p: Particles, dt: f32):
    loop i in p.rows where p.active[i]:
        p.pos.x[i] += p.vel.x[i] * dt
        p.pos.y[i] += p.vel.y[i] * dt

fn first_half(data: [f32]) -> [f32] from data:
    data[0..data.len() / 2]

fn main():
    scope:
        task1 = spawn integrate_motion(world.particles, 0.016)
    parallel:
        integrate_motion(world.particles, 0.016)
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    assert_eq!(decls.len, 8);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert_eq!(sema.tables.len(), 1);
    let particles = &sema.tables[0];
    assert_eq!(particles.columns.len(), 6);
    assert_eq!(particles.column_map.get("pos.x"), Some(&0));
    assert_eq!(particles.column_map.get("pos.y"), Some(&1));
    assert_eq!(particles.column_map.get("vel.x"), Some(&2));
    assert_eq!(particles.column_map.get("vel.y"), Some(&3));
    assert_eq!(particles.column_map.get("health"), Some(&4));
    assert_eq!(particles.column_map.get("active"), Some(&5));

    assert_eq!(sema.sys_funcs.len(), 1);
    let sys = &sema.sys_funcs[0];
    assert_eq!(sys.access_mask.read_mask, 0b101111);
    assert_eq!(sys.access_mask.write_mask, 0b000011);
}

#[test]
fn test_hazard_conflict_logic() {
    let mask_a = TableAccessMask {
        read_mask: 0b0011,
        write_mask: 0b0001,
    };
    let mask_b = TableAccessMask {
        read_mask: 0b0001,
        write_mask: 0b0000,
    };
    assert!(mask_a.conflicts_with(mask_b));

    let mask_c = TableAccessMask {
        read_mask: 0b1100,
        write_mask: 0b0000,
    };
    let mask_d = TableAccessMask {
        read_mask: 0b1100,
        write_mask: 0b0000,
    };
    assert!(!mask_c.conflicts_with(mask_d));
}

#[test]
fn test_runtime_table_soa_handles() {
    let mut table = TableStorage::new(&[4, 4, 4, 1], 16);

    let h1 = table.spawn();
    let h2 = table.spawn();

    assert_eq!(table.count, 2);
    assert_eq!(table.get_row(h1), Some(0));
    assert_eq!(table.get_row(h2), Some(1));

    let col0 = table.column_ptr(0) as *mut f32;
    unsafe {
        *col0.add(0) = 100.0;
        *col0.add(1) = 250.0;
    }

    assert!(table.destroy(h1));
    assert_eq!(table.count, 1);
    assert_eq!(table.get_row(h1), None);
    assert_eq!(table.get_row(h2), Some(0));

    unsafe {
        assert_eq!(*col0.add(0), 250.0);
    }
}

#[test]
#[cfg(target_arch = "x86_64")]
fn test_x86_64_jit_execution() {
    let mut asm = Assembler::new();
    asm.prologue(0);
    asm.mov_reg_imm64(Reg::Rax, 40);
    asm.mov_reg_imm64(Reg::Rcx, 2);
    asm.add_reg_reg(Reg::Rax, Reg::Rcx);
    asm.epilogue();

    if let Some(jit) = JitEngine::new(&asm.code) {
        let result = jit.exec_fn();
        assert_eq!(result, 42);
    }
}

#[test]
#[cfg(target_arch = "aarch64")]
fn test_aarch64_jit_execution() {
    let mut asm = neolang::aarch64::Arm64Assembler::new();
    asm.prologue(0);
    asm.mov_reg_imm64(neolang::aarch64::AReg::X0, 40);
    asm.mov_reg_imm64(neolang::aarch64::AReg::X1, 2);
    asm.add_reg_reg(neolang::aarch64::AReg::X0, neolang::aarch64::AReg::X1);
    asm.epilogue(0);

    if let Some(jit) = JitEngine::new(&asm.code) {
        let result = jit.exec_fn();
        assert_eq!(result, 42);
    }
}

#[test]
fn test_x86_64_rel32_backpatch() {
    let mut asm = Assembler::new();
    asm.prologue(0);
    asm.call_rel32(1);
    asm.epilogue();

    let target_offset = asm.code.len();
    asm.mov_reg_imm64(Reg::Rax, 99);
    asm.emit_u8(0xC3);

    let symbol_offsets = vec![None, Some(target_offset)];
    asm.backpatch(&symbol_offsets);

    let patch_off = asm.relocs[0].patch_offset;
    let rel32_bytes = &asm.code[patch_off..patch_off + 4];
    let rel32 = i32::from_le_bytes(rel32_bytes.try_into().unwrap());
    assert_eq!(patch_off + 4 + rel32 as usize, target_offset);
}

#[test]
fn test_protocol_bind_mask_validation() {
    let src = r#"
table Particles:
    pos_x: f32
    vel_x: f32

proto Integrator:
    step: sys(mut p: Particles, dt: f32) reads(pos_x, vel_x) writes(pos_x)

sys valid_step(mut p: Particles, dt: f32):
    loop i in p.rows:
        p.pos_x[i] += p.vel_x[i] * dt

sys invalid_step(mut p: Particles, dt: f32):
    loop i in p.rows:
        p.vel_x[i] += p.pos_x[i] * dt

bind ValidPhysics as Integrator:
    step = valid_step

bind InvalidPhysics as Integrator:
    step = invalid_step
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert_eq!(sema.binds.len(), 2);
    assert!(sema.check_bind(0).is_ok());
    assert!(sema.check_bind(1).is_err());
}

#[test]
fn test_pe_emitter_output() {
    let mut asm = Assembler::new();
    asm.mov_reg_imm64(Reg::Rax, 0);
    asm.emit_u8(0xC3);

    let pe = neolang::pe::PeEmitter::new(&asm.code, 0);
    let path = std::path::PathBuf::from("target/test_binary.exe");
    assert!(pe.write_exe(&path).is_ok());
    assert!(path.exists());
    let metadata = std::fs::metadata(&path).unwrap();
    assert!(metadata.len() >= 1024);
}

#[test]
#[cfg(all(target_os = "macos", target_arch = "aarch64"))]
fn test_macho_emitter_output() {
    let mut asm = neolang::aarch64::Arm64Assembler::new();
    asm.prologue(0);
    asm.mov_reg_imm64(neolang::aarch64::AReg::X0, 42);
    asm.epilogue(0);

    let macho = neolang::macho::MachOEmitter::new(&asm.code, 0);
    let path = std::path::PathBuf::from("target/test_binary_macho");
    assert!(macho.write_exe(&path).is_ok());
    assert!(path.exists());
    let metadata = std::fs::metadata(&path).unwrap();
    assert!(metadata.len() >= 1024);
}

#[test]
fn test_end_to_end_jit_source_execution() {
    let src = r#"
fn compute_square(x: i32) -> i32:
    return x * x

fn main() -> i32:
    mut total = 0
    loop i in 1..5:
        total += compute_square(i)
    return total
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let main_offset = module.entry_point.expect("main entry point found");

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(main_offset);
        assert_eq!(result, 30);
    }
}

#[test]
fn test_ufcs_method_call_desugaring() {
    let src = r#"
fn multiply(a: i32, b: i32) -> i32:
    return a * b

fn main() -> i32:
    mut num = 7
    return num.multiply(6)
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let main_offset = module.entry_point.expect("main entry point found");

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(main_offset);
        assert_eq!(result, 42);
    }
}

#[test]
fn test_region_bump_allocator() {
    let mut region = neolang::region::Region::new();
    let slice1 = region.alloc_slice(&[10i64, 20, 30, 40]);
    assert_eq!(slice1.len(), 4);
    assert_eq!(slice1[0], 10);
    assert_eq!(slice1[3], 40);

    let slice2 = region.alloc_slice(&[1.5f32, 2.5, 3.5]);
    assert_eq!(slice2.len(), 3);
    assert_eq!(slice2[1], 2.5);

    region.reset();
    let slice3 = region.alloc_slice(&[99u32, 100]);
    assert_eq!(slice3.len(), 2);
    assert_eq!(slice3[0], 99);
}

#[test]
fn test_reflection_registry_and_metadata() {
    let mut reg = neolang::reflection::ReflectionRegistry::new();
    reg.register_struct(neolang::reflection::ReflectStruct {
        name: "Vec2".to_string(),
        total_size: 8,
        fields: vec![
            neolang::reflection::ReflectField {
                name: "x".to_string(),
                offset: 0,
                size: 4,
                type_name: "f32".to_string(),
            },
            neolang::reflection::ReflectField {
                name: "y".to_string(),
                offset: 4,
                size: 4,
                type_name: "f32".to_string(),
            },
        ],
    });

    reg.register_table(neolang::reflection::ReflectTable {
        name: "Particles".to_string(),
        cap: Some(65536),
        columns: vec![
            neolang::reflection::ReflectColumn {
                name: "pos.x".to_string(),
                bit_idx: 0,
                elem_size: 4,
            },
            neolang::reflection::ReflectColumn {
                name: "pos.y".to_string(),
                bit_idx: 1,
                elem_size: 4,
            },
        ],
    });

    assert!(reg.get_struct("Vec2").is_some());
    assert!(reg.get_table("Particles").is_some());

    let bytes = reg.serialize_to_bytes();
    assert!(bytes.starts_with(b"NEOREFL1"));

    let pe = neolang::pe::PeEmitter::with_reflection(&[0xC3], 0, &bytes);
    let path = std::path::PathBuf::from("target/test_reflected.exe");
    assert!(pe.write_exe(&path).is_ok());
    assert!(path.exists());
}

#[test]
fn test_parallel_dispatcher_rows_and_hazards() {
    let dispatcher = neolang::parallel::ParallelDispatcher::new();
    let mut data = vec![0u32; 1000];
    let ptr = data.as_mut_ptr() as usize;

    dispatcher.dispatch_rows(1000, move |start, end| {
        let base = ptr as *mut u32;
        for i in start..end {
            unsafe {
                *base.add(i as usize) = i * 2;
            }
        }
    });

    for i in 0..1000 {
        assert_eq!(data[i], i as u32 * 2);
    }

    use std::sync::atomic::{AtomicU32, Ordering};
    use std::sync::Arc;

    let flag_a = Arc::new(AtomicU32::new(0));
    let flag_b = Arc::new(AtomicU32::new(0));

    let fa = Arc::clone(&flag_a);
    let fb = Arc::clone(&flag_b);

    dispatcher.dispatch_two_tasks(
        false,
        move || {
            fa.store(1, Ordering::SeqCst);
        },
        move || {
            fb.store(2, Ordering::SeqCst);
        },
    );

    assert_eq!(flag_a.load(Ordering::SeqCst), 1);
    assert_eq!(flag_b.load(Ordering::SeqCst), 2);
}

#[test]
fn test_runtime_builtin_calls() {
    let src = r#"
fn main() -> i32:
    assert_eq(10 + 5, 15)
    print(15)
    return 15
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let main_offset = module.entry_point.expect("main entry point found");

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(main_offset);
        assert_eq!(result, 15);
    }
}

#[test]
fn test_print_no_args_execution() {
    let src = r#"
fn main() -> i32:
    print()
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

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let main_offset = module.entry_point.expect("main entry point found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(main_offset);
        assert_eq!(result, 42);
    }
}

#[test]
fn test_sys_avx2_vector_execution() {
    let src = r#"
struct Vec2:
    x: f32
    y: f32

table Particles(cap = 65536):
    pos: Vec2
    vel: Vec2

sys integrate_motion(mut p: Particles, dt: f32):
    loop i in p.rows:
        p.pos.x[i] += p.vel.x[i] * dt
        p.pos.y[i] += p.vel.y[i] * dt
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let sys_offset = module.sys_offsets[0].expect("sys offset found");

    let mut table = TableStorage::new(&[4, 4, 4, 4], 64);
    for i in 0..16 {
        table.spawn();
        let px = table.column_ptr(0) as *mut f32;
        let py = table.column_ptr(1) as *mut f32;
        let vx = table.column_ptr(2) as *mut f32;
        let vy = table.column_ptr(3) as *mut f32;
        unsafe {
            *px.add(i) = 10.0 + i as f32;
            *py.add(i) = 20.0 + i as f32;
            *vx.add(i) = 2.0;
            *vy.add(i) = 4.0;
        }
    }

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let sys_fn: extern "C" fn(*mut neolang::table::TableHeader, u64) = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(sys_offset))
        };
        let mut header = table.as_header();
        let dt_bits = 0.5f32.to_bits() as u64;
        sys_fn(&mut header, dt_bits);

        let px = table.column_ptr(0) as *mut f32;
        let py = table.column_ptr(1) as *mut f32;
        for i in 0..16 {
            unsafe {
                let expected_x = (10.0 + i as f32) + 2.0 * 0.5;
                let expected_y = (20.0 + i as f32) + 4.0 * 0.5;
                assert_eq!(*px.add(i), expected_x);
                assert_eq!(*py.add(i), expected_y);
            }
        }
    }
}

#[test]
fn test_arbitrary_sys_columns_and_operations() {
    let src = r#"
table Enemies(cap = 1024):
    health: f32
    shield: f32
    armor: f32

sys apply_damage(mut e: Enemies, mult: f32):
    loop i in e.rows:
        e.health[i] -= e.shield[i] * mult
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let sys_offset = module.sys_offsets[0].expect("sys offset found");

    let mut table = TableStorage::new(&[4, 4, 4], 64);
    for i in 0..8 {
        table.spawn();
        let h = table.column_ptr(0) as *mut f32;
        let s = table.column_ptr(1) as *mut f32;
        let a = table.column_ptr(2) as *mut f32;
        unsafe {
            *h.add(i) = 100.0;
            *s.add(i) = 10.0 + (i as f32) * 2.0;
            *a.add(i) = 5.0;
        }
    }

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let sys_fn: extern "C" fn(*mut neolang::table::TableHeader, u64) = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(sys_offset))
        };
        let mut header = table.as_header();
        let mult_bits = 1.5f32.to_bits() as u64;
        sys_fn(&mut header, mult_bits);

        let h = table.column_ptr(0) as *mut f32;
        for i in 0..8 {
            unsafe {
                let shield_val = 10.0 + (i as f32) * 2.0;
                let expected_h = 100.0 - shield_val * 1.5;
                assert_eq!(*h.add(i), expected_h);
            }
        }
    }
}


#[test]
fn test_control_flow_and_branching() {
    let src = r#"
fn test_loop() -> i32:
    mut total: i32 = 0
    mut count: i32 = 0
    loop:
        count += 1
        if count == 3:
            continue
        total += count
        if count >= 5:
            break
    total

fn test_cond_loop() -> i32:
    mut x: i32 = 0
    mut acc: i32 = 0
    loop x < 4:
        acc += x
        x += 1
    acc

fn main() -> i32:
    mut res: i32 = 0
    if 5 > 3:
        res += 10
    else:
        res += 100
    res += test_loop()
    res += test_cond_loop()
    res
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let main_offset = module.entry_point.expect("main entry point found");
    println!("code len: {}, func_offsets: {:?}", module.asm.code.len(), module.func_offsets);
    println!("code: {:02x?}", &module.asm.code);
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(main_offset);
        assert_eq!(result, 28);
    }
}


#[test]
fn test_operators_and_scalar_exprs() {
    let src = r#"
fn check_div(a: i32, b: i32) -> Result[i32, i32]:
    if b == 0:
        return Result.Err(99)
    Result.Ok(a / b)

fn try_div(a: i32, b: i32) -> Result[i32, i32]:
    val = check_div(a, b)?
    Result.Ok(val + (a % b))

fn main() -> i32:
    mut r1: i32 = 0
    if 10 == 10:
        r1 += 1
    if 5 != 4:
        r1 += 2
    if 3 < 5:
        r1 += 4
    if 5 <= 5:
        r1 += 8
    if 6 > 4:
        r1 += 16
    if 4 >= 4:
        r1 += 32

    neg = -10
    not_val = !0
    r1 += -neg
    r1 += not_val

    ok_res = try_div(17, 5)
    match ok_res:
        Result.Ok(v):
            r1 += v
        Result.Err(e):
            r1 += e

    err_res = try_div(10, 0)
    match err_res:
        Result.Ok(v):
            r1 += v
        Result.Err(e):
            r1 += e

    r1
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let main_offset = module.entry_point.expect("main entry point found");
    println!("code len: {}, func_offsets: {:?}", module.asm.code.len(), module.func_offsets);
    println!("code: {:02x?}", &module.asm.code);
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(main_offset);
        assert_eq!(result, 178);
    }
}


#[test]
fn test_aggregate_types_and_memory() {
    let src = r#"
struct Point:
    x: i32
    y: i32

fn test_struct() -> i32:
    mut p = Point(10, 20)
    p.x += 5
    p.y += 10
    p.x + p.y

fn test_opt(opt: Option) -> i32:
    if let Option.Some(v) = opt:
        return (v * 2) as i32
    else:
        return -1

table Enemies(cap = 100):
    hp: i32

fn sum_slice(data: [i32]) -> i32:
    mut total: i32 = 0
    loop i in 0..data.len():
        total += data[i]
    total

fn subslice_and_sum(data: [i32]) -> i32:
    sub = data[1..4]
    mut total: i32 = 0
    loop i in 0..sub.len():
        total += sub[i]
    total

fn subslice_iter(data: [i32]) -> i32:
    sub = data[1..4]
    mut total: i32 = 0
    loop i in sub:
        total += i
    total

fn test_handle(tbl: Enemies, h: i32) -> i32:
    mut res: i32 = 0
    if e in tbl[h]:
        res = e + 1
    else:
        res = 999
    res

fn main() -> i32:
    mut total: i32 = 0
    total += test_struct()
    total += test_opt(Option.Some(21))
    total += test_opt(Option.None)
    total
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);
    assert!(compiler.errors.is_empty(), "compiler errors: {:?}", compiler.errors);
    assert!(module.errors.is_empty(), "module errors: {:?}", module.errors);

    let main_offset = module.entry_point.expect("main entry point found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(main_offset);
        assert_eq!(result, 86);

        let test_handle_id = sema.fn_map["test_handle"];
        let test_handle_off = module.func_offsets[test_handle_id as usize].unwrap();
        let test_handle_fn: extern "C" fn(*mut neolang::table::TableHeader, u64) -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(test_handle_off))
        };

        let mut table = neolang::table::TableStorage::new(&[4], 16);
        let h1 = table.spawn();
        let mut header = table.as_header();

        let h1_u64 = ((h1.generation as u64) << 32) | (h1.slot_idx as u64);
        let dense_plus_one = test_handle_fn(&mut header, h1_u64);
        assert_eq!(dense_plus_one, 1);

        let stale_u64 = (((h1.generation + 1) as u64) << 32) | (h1.slot_idx as u64);
        let stale_res = test_handle_fn(&mut header, stale_u64);
        assert_eq!(stale_res, 999);

        let nums = [10i32, 20, 30, 40, 50];
        let slice_repr = [nums.as_ptr() as u64, nums.len() as u64];

        let sum_slice_id = sema.fn_map["sum_slice"];
        let sum_slice_off = module.func_offsets[sum_slice_id as usize].unwrap();
        let sum_slice_fn: extern "C" fn(*const u64) -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(sum_slice_off))
        };
        assert_eq!(sum_slice_fn(slice_repr.as_ptr()), 150);

        let subslice_fn_id = sema.fn_map["subslice_and_sum"];
        let subslice_fn_off = module.func_offsets[subslice_fn_id as usize].unwrap();
        let subslice_fn: extern "C" fn(*const u64) -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(subslice_fn_off))
        };
        assert_eq!(subslice_fn(slice_repr.as_ptr()), 90);

        let subslice_iter_id = sema.fn_map["subslice_iter"];
        let subslice_iter_off = module.func_offsets[subslice_iter_id as usize].unwrap();
        let subslice_iter_fn: extern "C" fn(*const u64) -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(subslice_iter_off))
        };
        assert_eq!(subslice_iter_fn(slice_repr.as_ptr()), 90);
    }
}


#[test]
fn test_simd_where_masking_and_reductions() {
    let src = r#"
table Particles(cap = 16):
    active: f32
    speed: f32

sys update_particles(mut p: Particles):
    loop i in p.rows where p.active[i]:
        p.speed[i] += 10.0

fn test_reductions(p: Particles) -> i32:
    mut total: i32 = 0
    total += p.speed.sum()
    total += p.speed.min()
    total += p.speed.max()
    total += p.active.any()
    total
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let sys_offset = module.sys_offsets[0].expect("sys offset found");
    let test_reductions_id = sema.fn_map["test_reductions"];
    let test_reductions_off = module.func_offsets[test_reductions_id as usize].unwrap();

    let mut table = neolang::table::TableStorage::new(&[4, 4], 16);
    for i in 0..8 {
        table.spawn();
        let act = table.column_ptr(0) as *mut f32;
        let spd = table.column_ptr(1) as *mut f32;
        unsafe {
            *act.add(i) = if i % 2 == 0 { 1.0 } else { 0.0 };
            *spd.add(i) = 5.0;
        }
    }

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let sys_fn: extern "C" fn(*mut neolang::table::TableHeader) = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(sys_offset))
        };
        let mut header = table.as_header();
        sys_fn(&mut header);

        let _act = table.column_ptr(0) as *mut f32;
        let spd = table.column_ptr(1) as *mut f32;
        for i in 0..8 {
            unsafe {
                if i % 2 == 0 {
                    assert_eq!(*spd.add(i), 15.0);
                } else {
                    assert_eq!(*spd.add(i), 5.0);
                }
            }
        }

        let mut int_table = neolang::table::TableStorage::new(&[4, 4], 16);
        for i in 0..4 {
            int_table.spawn();
            let act = int_table.column_ptr(0) as *mut i32;
            let spd = int_table.column_ptr(1) as *mut i32;
            unsafe {
                *act.add(i) = if i == 0 { 1 } else { 0 };
                *spd.add(i) = (i as i32 + 1) * 10;
            }
        }
        let mut int_header = int_table.as_header();
        let test_reductions_fn: extern "C" fn(*mut neolang::table::TableHeader) -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(test_reductions_off))
        };
        let res = test_reductions_fn(&mut int_header);
        assert_eq!(res, 100 + 10 + 40 + 1);
    }
}

#[test]
fn test_concurrency_scope_spawn() {
    let src = r#"
struct Shared:
    v1: i32
    v2: i32

fn worker1(s: Shared, dummy: i32):
    s.v1 = 100

fn worker2(s: Shared, dummy: i32):
    s.v2 = 200

fn test_scope() -> i32:
    s = Shared(v1: 0, v2: 0)
    scope:
        spawn worker1(s, 0)
        spawn worker2(s, 0)
    s.v1 + s.v2

fn test_parallel() -> i32:
    s = Shared(v1: 0, v2: 0)
    parallel:
        worker1(s, 0)
        worker2(s, 0)
    s.v1 + s.v2
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let test_scope_id = sema.fn_map["test_scope"];
    let test_scope_off = module.func_offsets[test_scope_id as usize].unwrap();

    let test_parallel_id = sema.fn_map["test_parallel"];
    let test_parallel_off = module.func_offsets[test_parallel_id as usize].unwrap();

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let f_scope: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(test_scope_off))
        };
        let res_scope = f_scope();
        assert_eq!(res_scope, 300);

        let f_parallel: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(test_parallel_off))
        };
        let res_parallel = f_parallel();
        assert_eq!(res_parallel, 300);
    }
}

#[test]
fn test_multi_file_compilation() {
    let tmp = std::env::temp_dir().join(format!("neolang_mod_{}", std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).unwrap().as_nanos()));
    std::fs::create_dir_all(&tmp).unwrap();

    let math_src = r#"
fn add_nums(a: i32, b: i32) -> i32:
    a + b

fn mul_nums(a: i32, b: i32) -> i32:
    a * b
"#;
    std::fs::write(tmp.join("math.neo"), math_src).unwrap();

    let main_src = r#"
use math

fn compute() -> i32:
    add_nums(15, 25) + mul_nums(3, 4)

fn main() -> i32:
    compute()
"#;
    let main_path = tmp.join("main.neo");
    std::fs::write(&main_path, main_src).unwrap();

    let res = neolang::compiler::Compiler::compile_project_file(&main_path);
    assert!(res.is_ok(), "compilation error: {:?}", res.err());
    let (module, sema, _arena, _src) = res.unwrap();

    assert!(sema.fn_map.contains_key("add_nums"));
    assert!(sema.fn_map.contains_key("mul_nums"));
    assert!(sema.fn_map.contains_key("compute"));
    assert!(sema.fn_map.contains_key("main"));
    assert!(module.entry_point.is_some());

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let entry = module.entry_point.unwrap();
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 52);
    }

    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_ownership_struct_borrow_rejection() {
    let src = r#"
struct InvalidBorrow:
    borrow x: i32

struct InvalidMut:
    mut y: i32

struct ValidSlice:
    items: [i32]
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert!(sema.errors.iter().any(|e| e.contains("Struct InvalidBorrow field x cannot be a borrow")));
    assert!(sema.errors.iter().any(|e| e.contains("Struct InvalidMut field y cannot be a borrow")));
    assert!(!sema.errors.iter().any(|e| e.contains("ValidSlice")));
}

#[test]
fn test_ownership_affine_move_and_use_after_move() {
    let src = r#"
fn consume(own val: i32):
    val

fn main():
    mut x: i32 = 42
    consume(x)
    consume(x)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert!(sema.errors.iter().any(|e| e.contains("Use of moved value: x")));
}

#[test]
fn test_ownership_with_block_borrow_rules() {
    let src = r#"
fn consume(own val: i32):
    val

fn test_cannot_move():
    mut x: i32 = 10
    with mut x:
        consume(x)

fn test_cannot_double_borrow():
    mut y: i32 = 20
    with mut y:
        with mut y:
            y += 1
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert!(sema.errors.iter().any(|e| e.contains("Cannot move borrowed value: x")));
    assert!(sema.errors.iter().any(|e| e.contains("Cannot borrow y as mutable while already borrowed")));
}

#[test]
fn test_ownership_suspension_safety() {
    let src = r#"
fn dummy():
    1

fn main():
    mut x: i32 = 100
    with x:
        spawn dummy()
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert!(sema.errors.iter().any(|e| e.contains("Active borrow of x cannot cross suspension point")));
}

#[test]
fn test_ownership_return_provenance() {
    let src = r#"
fn invalid_missing_from(data: [i32]) -> [i32]:
    data

fn invalid_provenance(data: [i32], other: [i32]) -> [i32] from data:
    other

fn valid_provenance(data: [i32]) -> [i32] from data:
    data[0..2]
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert!(sema.errors.iter().any(|e| e.contains("must declare its source parameter via 'from <param>'")));
    assert!(sema.errors.iter().any(|e| e.contains("Return expression does not derive from source parameter: data")));
}

#[test]
fn test_ownership_with_block_jit_execution() {
    let src = r#"
struct Point:
    x: i32
    y: i32

fn main() -> i32:
    mut p = Point(x: 10, y: 20)
    with mut p:
        p.x += 5
        p.y += 10
    p.x + p.y
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 45);
    }
}

#[test]
fn test_set_block_builder_calls() {
    let src = r#"
fn button(ui: i32, label: i32) -> i32:
    set width: i32 = 80
    set height: i32 = 28
    set color: i32 = 12345

    return ui + label + width + height + color

fn calc(base: i32) -> i32:
    set factor: i32 = 2

    return base * factor

fn main() -> i32:
    a = button(1, 2)
    b = button(10, 20).width(100).color(500)
    mut ui_val = 10
    c = ui_val.button(20).width(calc(50).factor(3))
    return a + b + c
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 25667);
    }
}

#[test]
fn test_lazy_function_and_sys_compilation() {
    let src = r#"
table Particles:
    active: i32
    pos_x: f32
    vel_x: f32

sys integrate(mut p: Particles, dt: f32):
    loop i in p.rows where p.active[i]:
        p.pos_x[i] += p.vel_x[i] * dt

fn square(x: i32) -> i32:
    return x * x

fn add(a: i32, b: i32) -> i32:
    return a + b

fn main() -> i32:
    s = square(7)
    return add(s, 3)
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);

    // Verify all functions and sys bodies were parsed lazily in Pass 1
    let slice = arena.decl_slice(decls);
    let mut lazy_count = 0;
    for &d in slice {
        match arena.decls[d.0 as usize] {
            neolang::ast::DeclKind::Function { body, .. } => {
                assert!(body.is_lazy());
                lazy_count += 1;
            }
            neolang::ast::DeclKind::Sys { body, .. } => {
                assert!(body.is_lazy());
                lazy_count += 1;
            }
            _ => {}
        }
    }
    assert_eq!(lazy_count, 4); // integrate, square, add, main

    // Verify AST statements and expressions in arena are EMPTY during Pass 1
    assert_eq!(arena.stmts.len(), 0);
    assert_eq!(arena.exprs.len(), 0);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0);

    // Verify sys access mask is initially 0 prior to Pass 1.5
    assert_eq!(sema.sys_funcs[0].access_mask.read_mask, 0);
    assert_eq!(sema.sys_funcs[0].access_mask.write_mask, 0);

    // Now compile in Pass 1.5 (streams each body and restores arena checkpoint)
    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema);
    let module = compiler.compile_program(decls);

    // Verify that after compiling all functions, AST statements and expressions were recycled
    assert_eq!(arena.stmts.len(), 0);
    assert_eq!(arena.exprs.len(), 0);

    // Verify code generation and JIT execution
    let entry = module.entry_point.expect("main entry point found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        // 7*7 = 49; 49 + 3 = 52
        assert_eq!(main_fn(), 52);
    }
}

#[test]
fn test_phase1_inline_validation_in_lazy_bodies() {
    let src = r#"
fn consume(own val: i32):
    val

fn test_move_violation():
    mut x: i32 = 42
    consume(x)
    consume(x)

fn test_borrow_violation():
    mut y: i32 = 20
    with mut y:
        with mut y:
            y += 1
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    // Pass 1: Signatures registered, bodies skipped -> 0 errors
    sema.register_signatures(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0);

    // Pass 1.5: In-line validation executes on demand during codegen
    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);

    // Both functions must fail validation during Pass 1.5
    assert!(
        module.errors.iter().any(|e| e.contains("Use of moved value: x")),
        "Expected move error, got: {:?}", module.errors
    );
    assert!(
        module.errors.iter().any(|e| e.contains("Cannot borrow y as mutable while already borrowed")),
        "Expected borrow error, got: {:?}", module.errors
    );
}

#[test]
fn test_phase2_zero_relex_tokens_and_l1_cache_recycling() {
    let src = r#"
fn add(a: i32, b: i32) -> i32:
    return a + b

fn mult(x: i32, y: i32) -> i32:
    return x * y

fn main() -> i32:
    return mult(add(3, 4), 2)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);

    // Check that bodies are LazyTokens with valid slices
    let slice = arena.decl_slice(decls);
    for &d in slice {
        if let neolang::ast::DeclKind::Function { body, .. } = arena.decls[d.0 as usize] {
            let (start_tok, count) = body.lazy_tokens().expect("Body must be LazyTokens");
            assert!(count > 0);
            assert!((start_tok + count) as usize <= tokens.len());
        }
    }

    // Verify AST statement arena is 0 in Pass 1
    assert_eq!(arena.stmts.len(), 0);
    assert_eq!(arena.exprs.len(), 0);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Compilation errors: {:?}", module.errors);

    // Verify AST statements and expressions in arena are completely recycled to 0 after Pass 1.5
    assert_eq!(arena.stmts.len(), 0);
    assert_eq!(arena.exprs.len(), 0);

    // Execute via JIT to verify correctness: (3 + 4) * 2 = 14
    let entry = module.entry_point.expect("main entry point found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 14);
    }
}

#[test]
fn test_phase3_jit_mask_memoization_and_concurrency_hazards() {
    let src = r#"
table Particles:
    pos_x: f32
    vel_x: f32

proto PhysicsProto:
    step: sys(mut p: Particles, dt: f32) reads(pos_x) writes(pos_x)

sys sys_a(mut p: Particles, dt: f32):
    loop i in p.rows:
        p.pos_x[i] += p.vel_x[i] * dt

sys sys_b(mut p: Particles, dt: f32):
    loop i in p.rows:
        p.pos_x[i] += 1.0

bind InvalidBind as PhysicsProto:
    step = sys_a

fn conflict_caller():
    parallel:
        sys_a()
        sys_b()
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);

    // Verify JIT mask memoization on Sema
    let sys_a_id = *sema.sys_map.get("sys_a").unwrap();
    assert!(sema.sys_funcs[sys_a_id as usize].memoized_mask.read().unwrap().is_none());

    // Compute mask on-demand
    let mask_a = sema.get_or_compute_sys_mask(sys_a_id, &arena, src, Some(&tokens));
    assert!(mask_a.write_mask != 0);
    assert!(mask_a.read_mask != 0);
    // Memoized cache should now be Some
    assert!(sema.sys_funcs[sys_a_id as usize].memoized_mask.read().unwrap().is_some());

    // Codegen should detect the write-write race hazard in conflict_caller's parallel block
    // and also protocol bind check in InvalidBind (sys_a reads vel_x which is not declared in PhysicsProto)
    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(
        module.errors.iter().any(|e| e.contains("Concurrency race hazard detected between sys 'sys_a' and 'sys_b' in parallel block")),
        "Expected race hazard error, got: {:?}", module.errors
    );
    assert!(
        module.errors.iter().any(|e| e.contains("Mask check failed for sys_a in bind InvalidBind")),
        "Expected protocol bind error, got: {:?}", module.errors
    );
}

#[test]
fn test_phase4_parallel_codegen_equivalence() {
    let mut src = String::new();
    for i in 0..20 {
        src.push_str(&format!("fn func_{}(x: i32) -> i32:\n    return x + {}\n\n", i, i));
    }
    src.push_str("fn main() -> i32:\n    mut res: i32 = 0\n");
    for i in 0..20 {
        src.push_str(&format!("    res = func_{}(res)\n", i));
    }
    src.push_str("    return res\n");

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(&src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, &src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, &src, decls);

    // Compile sequentially
    let mut seq_compiler = neolang::compiler::Compiler::new(&mut arena, &src, &sema)
        .with_tokens(&tokens)
        .with_parallel(false);
    let seq_module = seq_compiler.compile_program(decls);
    assert!(seq_module.errors.is_empty(), "Sequential errors: {:?}", seq_module.errors);
    let seq_entry = seq_module.entry_point.expect("seq main");

    // Compile in parallel
    let mut par_compiler = neolang::compiler::Compiler::new(&mut arena, &src, &sema)
        .with_tokens(&tokens)
        .with_parallel(true);
    let par_module = par_compiler.compile_program(decls);
    assert!(par_module.errors.is_empty(), "Parallel errors: {:?}", par_module.errors);
    let par_entry = par_module.entry_point.expect("par main");

    // Both should yield 0 + 1 + ... + 19 = 190
    if let Some(jit) = JitEngine::new(&seq_module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(seq_entry))
        };
        assert_eq!(main_fn(), 190);
    }
    if let Some(jit) = JitEngine::new(&par_module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(par_entry))
        };
        assert_eq!(main_fn(), 190);
    }
}

#[test]
fn test_stage4_parallel_parsing_equivalence() {
    let mut src = String::new();
    for i in 0..50 {
        src.push_str(&format!("fn add_{}(x: i32) -> i32:\n    return x + {}\n\n", i, i));
    }
    src.push_str("fn main() -> i32:\n    mut total: i32 = 0\n");
    for i in 0..50 {
        src.push_str(&format!("    total = add_{}(total)\n", i));
    }
    src.push_str("    return total\n");

    let tokens = Lexer::lex_parallel(&src, 0);

    // Sequential parse
    let mut seq_arena = AstArena::new();
    let mut seq_parser = Parser::new(&tokens, &src).with_lazy_bodies(true);
    let seq_decls = seq_parser.parse_program(&mut seq_arena);

    // Parallel parse
    let mut par_arena = AstArena::new();
    let (par_decls, par_diags) = Parser::parse_program_parallel(&tokens, &src, &mut par_arena, 4);
    assert!(par_diags.is_empty(), "Parallel parsing diagnostics: {:?}", par_diags);

    assert_eq!(seq_decls.len, par_decls.len);
    assert_eq!(seq_arena.decls.len(), par_arena.decls.len());

    let mut sema = Sema::new();
    sema.register_signatures(&par_arena, &src, par_decls);
    assert!(sema.errors.is_empty());

    let mut compiler = neolang::compiler::Compiler::new(&mut par_arena, &src, &sema)
        .with_tokens(&tokens)
        .with_parallel(true);
    let module = compiler.compile_program(par_decls);
    assert!(module.errors.is_empty());
    let entry = module.entry_point.expect("main");

    // 0 + 1 + ... + 49 = 49 * 50 / 2 = 1225
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 1225);
    }
}

#[test]
fn test_phase5_reachability_dead_code_elimination() {
    let src = r#"
fn consume(own val: i32):
    val

fn dead_unused_with_errors():
    mut x: i32 = 42
    consume(x)
    consume(x)

fn reachable_worker(a: i32) -> i32:
    return a * 3

fn main() -> i32:
    return reachable_worker(7)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src).with_lazy_bodies(true);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);

    // Case 1: Without reachability, dead_unused_with_errors is parsed & validated, failing compilation
    let mut comp_no_reach = neolang::compiler::Compiler::new(&mut arena, src, &sema)
        .with_tokens(&tokens)
        .with_reachability(false);
    let mod_no_reach = comp_no_reach.compile_program(decls);
    assert!(
        mod_no_reach.errors.iter().any(|e| e.contains("Use of moved value: x")),
        "Expected error without reachability, got: {:?}", mod_no_reach.errors
    );

    // Case 2: With reachability enabled, dead_unused_with_errors is completely skipped!
    let mut comp_reach = neolang::compiler::Compiler::new(&mut arena, src, &sema)
        .with_tokens(&tokens)
        .with_reachability(true);
    let mod_reach = comp_reach.compile_program(decls);
    assert!(mod_reach.errors.is_empty(), "Expected 0 errors with reachability, got: {:?}", mod_reach.errors);

    let entry = mod_reach.entry_point.expect("main entry point found");
    if let Some(jit) = JitEngine::new(&mod_reach.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 21);
    }
}

#[test]
fn test_struct_return_across_functions() {
    let src = r#"
struct Point:
    x: i32
    y: i32

fn make_point(a: i32, b: i32) -> Point:
    return Point(x: a, y: b)

fn dummy(z: i32) -> i32:
    return z * 2

fn main() -> i32:
    p = make_point(15, 25)
    d = dummy(7)
    return p.x + p.y + d
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main entry point found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(entry);
        assert_eq!(result, 54); // 15 + 25 + 14 = 54
    }
}

#[test]
#[cfg(feature = "window")]
fn test_window_module_compilation() {
    let tmp_path = std::path::PathBuf::from("target/test_window_import.neo");
    std::fs::write(&tmp_path, r#"
use window

fn helper_calc(w: i32, h: i32) -> i32:
    return w + h

fn main() -> i32:
    esc = KeyCode.Escape
    sp = KeyCode.Space
    return helper_calc(esc, sp)
"#).unwrap();

    let (module, sema, _arena, _src) = neolang::compiler::Compiler::compile_project_file(&tmp_path).expect("compilation succeeds");
    assert!(sema.errors.is_empty(), "Expected 0 sema errors: {:?}", sema.errors);

    let entry = module.entry_point.expect("main entry point found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(entry);
        assert_eq!(result, 59); // 27 + 32
    }

    let _ = std::fs::remove_file(&tmp_path);
}

#[test]
fn test_struct_field_disambiguation() {
    let src = r#"
struct Small:
    x: i32
    y: i32

struct Large:
    pad1: i32
    pad2: i32
    pad3: i32
    x: i32

fn make_small(v: i32) -> Small:
    return Small(x: v, y: 100)

fn make_large(v: i32) -> Large:
    return Large(pad1: 1, pad2: 2, pad3: 3, x: v)

fn main() -> i32:
    s = make_small(42)
    l = make_large(99)
    return s.x + l.x
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main entry point found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(entry);
        assert_eq!(result, 141); // 42 + 99 = 141
    }
}

#[test]
fn test_slice_i64_element_scaling() {
    let src = r#"
fn get_second(data: [i64]) -> i64:
    return data[1]

fn main() -> i32:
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

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Errors: {:?}", module.errors);

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let nums: [i64; 2] = [0x1111_2222_3333_4444, 0x5555_6666_7777_8888];
        let slice_repr = [nums.as_ptr() as u64, nums.len() as u64];

        let get_id = sema.fn_map["get_second"];
        let get_off = module.func_offsets[get_id as usize].unwrap();
        let get_fn: extern "C" fn(*const u64) -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(get_off))
        };
        assert_eq!(get_fn(slice_repr.as_ptr()), 0x5555_6666_7777_8888);
    }
}

#[test]
fn test_scoped_container_protocol_basic() {
    let src = r#"
# No 'proto Scope:' declaration needed - provided by built-in prelude!
struct UiState:
    depth: i32
    active_row: i32

bind UiState as Scope:
    exit = pop

fn row(mut ui: UiState, id: i32) -> i32:
    ui.depth += 1
    ui.active_row = id
    return id

fn pop(mut ui: UiState):
    ui.depth -= 1
    ui.active_row = 0

fn main() -> i32:
    mut ui = UiState(depth: 0, active_row: 0)
    with ui.row(42):
        if ui.depth != 1:
            return 1
        if ui.active_row != 42:
            return 1
    # After scope exit, pop(ui) must have been called
    if ui.depth != 0:
        return 2
    if ui.active_row != 0:
        return 2
    return 100
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 100);
    }
}

#[test]
fn test_scoped_container_protocol_paired_end() {
    let src = r#"
proto Scope:
    panel: fn(mut self)

struct UiPanelContext:
    depth: i32
    status: i32

bind UiPanelContext as Scope:
    panel = end_panel

fn panel(mut ui: UiPanelContext, id: i32) -> i32:
    ui.depth += 1
    ui.status = id
    return id

fn end_panel(mut ui: UiPanelContext):
    ui.depth -= 1
    ui.status = 999

fn main() -> i32:
    mut ui = UiPanelContext(depth: 0, status: 0)
    with ui.panel(55):
        if ui.depth != 1:
            return 1
        if ui.status != 55:
            return 1
    # After scope exit, end_panel must have been called
    if ui.depth != 0:
        return 2
    if ui.status != 999:
        return 2
    return 200
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 200);
    }
}

#[test]
fn test_scoped_container_protocol_fluent_set_builder() {
    let src = r#"
proto Scope:
    exit: fn(mut self)

struct UiFluent:
    depth: i32
    row_id: i32
    gap_val: i32

bind UiFluent as Scope:
    exit = pop

fn row(mut ui: UiFluent, id: i32) -> i32:
    set gap: i32 = 4
    ui.depth += 1
    ui.row_id = id
    ui.gap_val = gap
    return id

fn pop(mut ui: UiFluent):
    ui.depth -= 1

fn main() -> i32:
    mut ui = UiFluent(depth: 0, row_id: 0, gap_val: 0)
    with ui.row(10).gap(16):
        if ui.depth != 1:
            return 1
        if ui.row_id != 10:
            return 1
        if ui.gap_val != 16:
            return 1
    if ui.depth != 0:
        return 2
    return 300
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 300);
    }
}

#[test]
fn test_set_builder_setter_name_collision_with_standalone_fn() {
    let src = r#"
struct WidgetResult:
    val: i32

fn width(dummy: i32) -> i32:
    return dummy * 2

fn widget(dummy: i32) -> WidgetResult:
    set width: i32 = 10
    set height: i32 = 20
    return WidgetResult(val: width + height)

fn main() -> i32:
    res = widget(1).width(50).height(50)
    return res.val
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 100);
    }
}

#[test]
fn test_scoped_container_protocol_nested_lifo() {
    let src = r#"
proto Scope:
    panel: fn(mut self)
    row: fn(mut self)

struct UiNested:
    depth: i32
    order: i32

bind UiNested as Scope:
    panel = end_panel
    row = end_row

fn panel(mut ui: UiNested) -> i32:
    ui.depth += 1
    ui.order += 1000
    return 1

fn end_panel(mut ui: UiNested):
    ui.depth -= 1
    ui.order += 4

fn row(mut ui: UiNested) -> i32:
    ui.depth += 1
    ui.order += 200
    return 2

fn end_row(mut ui: UiNested):
    ui.depth -= 1
    ui.order += 30

fn main() -> i32:
    mut ui = UiNested(depth: 0, order: 0)
    with ui.panel():
        with ui.row():
            ui.depth = 2
    # Sequence of order:
    # 1000 (panel enter) -> 200 (row enter) -> 30 (row exit) -> 4 (panel exit)
    # Total order = 1234
    if ui.depth != 0:
        return 1
    if ui.order != 1234:
        return ui.order
    return 400
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 400);
    }
}

#[test]
fn test_scoped_container_protocol_early_return() {
    let src = r#"
proto Scope:
    exit: fn(mut self)

struct EarlyContext:
    depth: i32

bind EarlyContext as Scope:
    exit = pop

fn row(mut ctx: EarlyContext) -> i32:
    ctx.depth += 1
    return 1

fn pop(mut ctx: EarlyContext):
    ctx.depth -= 1

fn helper(mut ctx: EarlyContext) -> i32:
    with ctx.row():
        if ctx.depth == 1:
            return 77
    return 0

fn main() -> i32:
    mut ctx = EarlyContext(depth: 0)
    res = helper(ctx)
    if res != 77:
        return 1
    # Even on early return, pop(ctx) must have executed!
    if ctx.depth != 0:
        return 2
    return 500
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 500);
    }
}

#[test]
fn test_scoped_container_protocol_token_watermark() {
    let src = r#"
proto Scope:
    exit: fn(mut self)

struct ArenaContext:
    watermark: i32

bind ArenaContext as Scope:
    exit = restore

fn checkpoint(mut a: ArenaContext) -> i32:
    prev = a.watermark
    a.watermark += 100
    return prev

fn restore(mut a: ArenaContext, prev: i32):
    a.watermark = prev

fn main() -> i32:
    mut a = ArenaContext(watermark: 50)
    with a.checkpoint():
        if a.watermark != 150:
            return 1
    # restore(a, prev) must have restored watermark to 50
    if a.watermark != 50:
        return 2
    return 600
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 600);
    }
}

#[test]
fn test_scoped_container_without_bind_fails() {
    let src = r#"
struct UnboundType:
    val: i32

fn action(mut u: UnboundType) -> i32:
    return 1

fn main() -> i32:
    mut u = UnboundType(val: 0)
    with u.action():
        pass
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
    assert!(!sema.errors.is_empty(), "Expected error for unbound type in with block");
    assert!(
        sema.errors[0].contains("does not implement protocol 'Scope'"),
        "Unexpected error: {:?}",
        sema.errors
    );
}

#[test]
fn test_alloc_bytes_returns_bounded_slice() {
    let src = r#"
struct Arena:
    id: i32

fn main() -> i32:
    arena = Arena(id: 1)
    raw_buf: [u8] = arena.alloc_bytes(1024)
    raw_buf[0] = 42
    raw_buf[1] = 58
    sub: [u8] = raw_buf[0..2]
    return raw_buf.len() + sub[0] + sub[1]
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        // raw_buf.len() is 1024, sub[0] is 42, sub[1] is 58 -> 1024 + 42 + 58 = 1124
        assert_eq!(main_fn(), 1124);
    }
}

#[test]
fn test_alloc_slice_typed_elements() {
    let src = r#"
struct Arena:
    id: i32

struct Node:
    id: i32
    val: i32

fn main() -> i32:
    arena = Arena(id: 1)
    nodes: [Node] = arena.alloc_slice(Node, 16384)
    nodes[0] = Node(id: 7, val: 42)
    nodes[1] = Node(id: 8, val: 100)
    return nodes.len() + nodes[0].val + nodes[1].id
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        // nodes.len() is 16384, nodes[0].val is 42, nodes[1].id is 8 -> 16384 + 42 + 8 = 16434
        assert_eq!(main_fn(), 16434);
    }
}

#[test]
fn test_alloc_provenance_tracking() {
    let src = r#"
struct Arena:
    id: i32

fn valid_alloc_provenance(arena: Arena) -> [u8] from arena:
    return arena.alloc_bytes(1024)

fn invalid_alloc_provenance_missing_from(arena: Arena) -> [u8]:
    return arena.alloc_bytes(1024)

fn invalid_alloc_provenance_mismatched_from(arena: Arena, other: Arena) -> [u8] from arena:
    return other.alloc_bytes(1024)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert!(sema.errors.iter().any(|e| e.contains("returning a slice must declare its source parameter via 'from <param>'")));
    assert!(sema.errors.iter().any(|e| e.contains("Return expression does not derive from source parameter: arena")));
}

#[test]
fn test_alloc_alu_operations_rejected() {
    let src = r#"
struct Arena:
    id: i32

fn test_alu(arena: Arena):
    raw_buf: [u8] = arena.alloc_bytes(1024)
    x = raw_buf * 3
    y = raw_buf / 2
    z = raw_buf + 1
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    assert!(sema.errors.iter().any(|e| e.contains("Binary operation Mul is not allowed on slice type")));
    assert!(sema.errors.iter().any(|e| e.contains("Binary operation Div is not allowed on slice type")));
    assert!(sema.errors.iter().any(|e| e.contains("Binary operation Add is not allowed on slice type")));
}

#[test]
fn test_region_watermark_checkpoint_restore() {
    let src = r#"
struct Arena:
    id: i32

fn main() -> i32:
    arena = Arena(id: 1)
    cp = neolang_region_checkpoint()
    buf1: [u8] = arena.alloc_bytes(512)
    neolang_region_restore(cp)
    buf2: [u8] = arena.alloc_bytes(512)
    if buf1.ptr == buf2.ptr:
        return 1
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
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let main_fn: extern "C" fn() -> i64 = unsafe {
            std::mem::transmute((jit.exec_mem as *const u8).add(entry))
        };
        assert_eq!(main_fn(), 1, "Watermark rollback did not restore allocation pointer");
    }
}

#[test]
fn test_first_class_table_construction_default_cap() {
    let src = r#"
table Node(cap = 16384):
    value: i32
    weight: f32

fn main() -> i32:
    nodes = Node(cap = 16384)
    if nodes.count == 0 && nodes.capacity == 16384:
        return 1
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
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 1);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 1);
        }
    }
}

#[test]
fn test_first_class_table_construction_explicit_cap() {
    let src = r#"
table Units(cap = 64):
    hp: f32
    team: i32

fn main() -> i32:
    u1 = Units(128)
    u2 = Units(cap = 256)
    return u1.capacity + u2.capacity
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 384);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 384);
        }
    }
}

#[test]
fn test_table_spawn_and_handle_verification() {
    let src = r#"
table Enemies(cap = 32):
    health: f32
    armor: f32

fn check_handle(enemies: Enemies, h: i64) -> i32:
    if enemy in enemies[h]:
        return 100
    else:
        return 0

fn main() -> i32:
    enemies = Enemies(cap = 32)
    h1 = enemies.spawn()
    h2 = enemies.spawn()
    r1 = check_handle(enemies, h1)
    enemies.destroy(h1)
    r2 = check_handle(enemies, h1)
    r3 = check_handle(enemies, h2)
    return r1 + r2 + r3 + enemies.len()
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 201);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 201);
        }
    }
}

#[test]
fn test_direct_sys_invocation_from_neolang() {
    let src = r#"
table Particles(cap = 64):
    x: f32
    y: f32

sys step_sim(mut p: Particles, dt: f32):
    loop i in p.rows:
        p.x[i] += dt

fn main() -> i32:
    pts = Particles(cap = 64)
    pts.spawn()
    pts.spawn()
    step_sim(pts, 1.0)
    return pts.count
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 2);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 2);
        }
    }
}

#[test]
fn test_scalar_float_operations_in_ordinary_functions() {
    let src = r#"
fn add_f32(a: f32, b: f32) -> f32:
    return a + b

fn sub_f32(a: f32, b: f32) -> f32:
    return a - b

fn mul_f32(a: f32, b: f32) -> f32:
    return a * b

fn div_f32(a: f32, b: f32) -> f32:
    return a / b

fn neg_f32(a: f32) -> f32:
    return -a

fn add_f64(a: f64, b: f64) -> f64:
    return a + b

fn sub_f64(a: f64, b: f64) -> f64:
    return a - b

fn mul_f64(a: f64, b: f64) -> f64:
    return a * b

fn div_f64(a: f64, b: f64) -> f64:
    return a / b

fn neg_f64(a: f64) -> f64:
    return -a

fn test_f32_ops() -> i32:
    mut score: i32 = 0
    a: f32 = 12.5
    b: f32 = 2.5

    sum = add_f32(a, b)
    if sum == 15.0:
        score += 1

    diff = sub_f32(a, b)
    if diff == 10.0:
        score += 2

    prod = mul_f32(a, b)
    if prod == 31.25:
        score += 4

    quot = div_f32(a, b)
    if quot == 5.0:
        score += 8

    neg = neg_f32(a)
    if neg == -12.5:
        score += 16

    if a > b:
        score += 32
    if a >= 12.5:
        score += 64
    if b < a:
        score += 128
    if b <= 2.5:
        score += 256
    if a != b:
        score += 512

    mut c: f32 = 10.0
    c += 5.0
    c -= 3.0
    c *= 2.0
    c /= 4.0
    if c == 6.0:
        score += 1024

    return score

fn test_f64_ops() -> i32:
    mut score: i32 = 0
    a: f64 = 100.5
    b: f64 = 20.1

    sum = add_f64(a, b)
    if sum > 120.5:
        score += 1

    diff = sub_f64(a, b)
    if diff > 80.3:
        score += 2

    prod = mul_f64(a, b)
    if prod > 2000.0:
        score += 4

    quot = div_f64(a, b)
    if quot == 5.0:
        score += 8

    neg = neg_f64(a)
    if neg == -100.5:
        score += 16

    mut d: f64 = 50.0
    d += 10.0
    d -= 20.0
    d *= 2.0
    d /= 8.0
    if d == 10.0:
        score += 32

    if a > b:
        score += 64
    if a >= 100.5:
        score += 128
    if b < a:
        score += 256
    if b <= 20.1:
        score += 512
    if a != b:
        score += 1024

    mixed_sum: f64 = a + 0.5
    if mixed_sum == 101.0:
        score += 2048

    mixed_sub: f64 = a - 0.5
    if mixed_sub == 100.0:
        score += 4096

    return score

fn main() -> i32:
    print_f32(3.14)
    print_f64(2.718281828)
    s1 = test_f32_ops()
    s2 = test_f64_ops()
    return s1 + s2
"#;

    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);

    // Verify x86_64 compilation
    {
        let mut x86_compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let x86_module = x86_compiler.compile_program(decls);
        assert!(x86_module.errors.is_empty(), "x86_64 errors: {:?}", x86_module.errors);
        assert!(!x86_module.asm.code.is_empty());
    }

    // Verify ARM64 compilation & JIT execution on aarch64
    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 10238);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let module = compiler.compile_program(decls);
        assert!(module.errors.is_empty(), "x86_64 errors: {:?}", module.errors);
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 10238);
        }
    }
}

#[test]
fn test_table_column_fn_indexing() {
    let src = r#"
table Nodes(cap = 16):
    rect_x: f32
    rect_y: f32

fn populate_and_read(nodes: Nodes) -> i32:
    nodes.rect_x[0] = 100.0
    nodes.rect_x[1] = 200.0
    nodes.rect_y[0] = 50.0
    nodes.rect_y[1] = 75.0
    val_x0 = nodes.rect_x[0]
    val_x1 = nodes.rect_x[1]
    val_y1 = nodes.rect_y[1]
    mut score: i32 = 0
    if val_x0 == 100.0:
        score += 100
    if val_x1 == 200.0:
        score += 200
    if val_y1 == 75.0:
        score += 75
    return score

fn main() -> i32:
    nodes = Nodes(cap = 16)
    return populate_and_read(nodes)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 375);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 375);
        }
    }
}

#[test]
fn test_table_storage_lexical_arena_recycle() {
    let src = r#"
table Nodes(cap = 64):
    rect_x: f32
    rect_y: f32

fn frame() -> i32:
    nodes = Nodes(cap = 64)
    nodes.rect_x[0] = 42.0
    nodes.rect_y[0] = 84.0
    x = nodes.rect_x[0]
    y = nodes.rect_y[0]
    mut score: i32 = 0
    if x == 42.0:
        score += 42
    if y == 84.0:
        score += 84
    return score

fn main() -> i32:
    cp = neolang_region_checkpoint()
    r1 = frame()
    neolang_region_restore(cp)
    r2 = frame()
    neolang_region_restore(cp)
    return r1 + r2
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 252);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 252);
        }
    }
}

#[test]
fn test_struct_with_slice_fields_and_soa_wrapping() {
    let src = r#"
table Nodes(cap = 16):
    rect_x: f32
    rect_y: f32

struct NodeSoA:
    x: [f32]
    y: [f32]

fn wrap_soa(nodes: Nodes) -> NodeSoA from nodes:
    return NodeSoA(x: nodes.rect_x, y: nodes.rect_y)

fn main() -> i32:
    nodes = Nodes(cap = 16)
    soa = wrap_soa(nodes)
    soa.x[0] = 55.0
    soa.y[0] = 45.0
    from_tbl_x = nodes.rect_x[0]
    from_soa_y = soa.y[0]
    mut score: i32 = 0
    if from_tbl_x == 55.0:
        score += 55
    if from_soa_y == 45.0:
        score += 45
    return score
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM64 errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 100);
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        let entry = module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 100);
        }
    }
}

#[test]
fn test_sys_invocation_preserves_caller_registers() {
    let src = r#"
table Node(cap = 16):
    rect_x: f32
    alpha: f32

sys sys_cull(mut n: Node, limit: f32):
    loop i in n.rows:
        n.alpha[i] = 0.0

fn main() -> i32:
    a = 10
    b = 20
    c = 30
    d = 40
    n = Node(cap = 16)
    n.push(Node.Row(rect_x = 1000.0, alpha = 1.0))
    sys_cull(n, 800.0)
    return a + b + c + d + n.count
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM Module errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 10 + 20 + 30 + 40 + 1);
        }
    }
}

#[test]
fn test_ui_container_nesting_fitted_sizing_and_systems() {
    let src = r#"
table Node(cap = 16384):
    parent: u16 = 0
    flags: u16 = 0
    pref_w: f32 = 0.0
    pref_h: f32 = 0.0
    pad: f32 = 0.0
    gap: f32 = 0.0
    rect_x: f32 = 0.0
    rect_y: f32 = 0.0
    rect_w: f32 = 0.0
    rect_h: f32 = 0.0
    alpha: f32 = 1.0

flags FlowDirection: u8:
    Down = 0
    Right = 1

struct Frame:
    node_idx: i32
    flow: i32
    x: f32
    y: f32
    cursor_x: f32
    cursor_y: f32
    pad: f32
    gap: f32
    max_child_w: f32
    max_child_h: f32

struct Ui:
    nodes: Node
    frames: [Frame]
    depth: i32

fn pop(mut ui: Ui):
    if ui.depth > 0:
        finished_depth = ui.depth - 1
        fn_idx = ui.frames[finished_depth].node_idx
        tbl = ui.nodes

        mut fitted_w: f32 = ui.frames[finished_depth].max_child_w
        mut fitted_h: f32 = ui.frames[finished_depth].max_child_h

        if ui.frames[finished_depth].flow == FlowDirection.Down:
            if fitted_h > ui.frames[finished_depth].gap:
                fitted_h -= ui.frames[finished_depth].gap
        else:
            if fitted_w > ui.frames[finished_depth].gap:
                fitted_w -= ui.frames[finished_depth].gap

        pad2 = ui.frames[finished_depth].pad * 2.0
        if tbl.pref_w[fn_idx] == 0.0:
            tbl.rect_w[fn_idx] = fitted_w + pad2
        if tbl.pref_h[fn_idx] == 0.0:
            tbl.rect_h[fn_idx] = fitted_h + pad2

        final_w = tbl.rect_w[fn_idx]
        final_h = tbl.rect_h[fn_idx]

        ui.depth -= 1

        if ui.depth > 0:
            p_depth = ui.depth - 1
            if ui.frames[p_depth].flow == FlowDirection.Down:
                step_y = final_h + ui.frames[p_depth].gap
                ui.frames[p_depth].cursor_y += step_y
                if final_w > ui.frames[p_depth].max_child_w:
                    ui.frames[p_depth].max_child_w = final_w
                ui.frames[p_depth].max_child_h += step_y
            else:
                step_x = final_w + ui.frames[p_depth].gap
                ui.frames[p_depth].cursor_x += step_x
                ui.frames[p_depth].max_child_w += step_x
                if final_h > ui.frames[p_depth].max_child_h:
                    ui.frames[p_depth].max_child_h = final_h

bind Ui as Scope:
    exit = pop

fn emit_node(mut ui: Ui, w: f32, h: f32) -> i32:
    mut rx: f32 = 0.0
    mut ry: f32 = 0.0
    mut p_idx: i32 = 0

    if ui.depth > 0:
        cur_depth = ui.depth - 1
        p_idx = ui.frames[cur_depth].node_idx

        if ui.frames[cur_depth].flow == FlowDirection.Down:
            rx = ui.frames[cur_depth].x + ui.frames[cur_depth].pad
            ry = ui.frames[cur_depth].cursor_y
            ui.frames[cur_depth].cursor_y += h + ui.frames[cur_depth].gap
            if w > ui.frames[cur_depth].max_child_w:
                ui.frames[cur_depth].max_child_w = w
            ui.frames[cur_depth].max_child_h += h + ui.frames[cur_depth].gap
        else:
            rx = ui.frames[cur_depth].cursor_x
            ry = ui.frames[cur_depth].y + ui.frames[cur_depth].pad
            ui.frames[cur_depth].cursor_x += w + ui.frames[cur_depth].gap
            ui.frames[cur_depth].max_child_w += w + ui.frames[cur_depth].gap
            if h > ui.frames[cur_depth].max_child_h:
                ui.frames[cur_depth].max_child_h = h

    return ui.nodes.push(Node.Row(
        parent: p_idx as u16,
        pref_w: w,
        pref_h: h,
        rect_x: rx,
        rect_y: ry,
        rect_w: w,
        rect_h: h,
        ..default
    ))

fn push_frame(mut ui: Ui, node_idx: i32, flow: i32, x: f32, y: f32, pad: f32, gap: f32):
    d = ui.depth
    ui.frames[d] = Frame(
        node_idx: node_idx,
        flow: flow,
        x: x,
        y: y,
        cursor_x: x + pad,
        cursor_y: y + pad,
        pad: pad,
        gap: gap,
        max_child_w: 0.0,
        max_child_h: 0.0
    )
    ui.depth += 1

fn panel(mut ui: Ui) -> i32:
    set x: f32 = 20.0
    set y: f32 = 20.0
    set width: f32 = 300.0
    set height: f32 = 400.0
    set pad: f32 = 12.0
    set gap: f32 = 8.0

    idx = ui.nodes.push(Node.Row(
        parent: 0 as u16,
        pref_w: width,
        pref_h: height,
        pad: pad,
        gap: gap,
        rect_x: x,
        rect_y: y,
        rect_w: width,
        rect_h: height,
        ..default
    ))
    ui.push_frame(idx, FlowDirection.Down, x, y, pad, gap)
    return idx

fn row(mut ui: Ui) -> i32:
    set pad: f32 = 4.0
    set gap: f32 = 10.0

    cur_d = ui.depth - 1
    rx = ui.frames[cur_d].x + ui.frames[cur_d].pad
    ry = ui.frames[cur_d].cursor_y
    p_idx = ui.frames[cur_d].node_idx

    idx = ui.nodes.push(Node.Row(
        parent: p_idx as u16,
        pref_w: 0.0,
        pref_h: 0.0,
        pad: pad,
        gap: gap,
        rect_x: rx,
        rect_y: ry,
        rect_w: 0.0,
        rect_h: 0.0,
        ..default
    ))
    ui.push_frame(idx, FlowDirection.Right, rx, ry, pad, gap)
    return idx

fn button(mut ui: Ui, label: str) -> i32:
    set width: f32 = 120.0
    set height: f32 = 32.0
    return emit_node(ui, width, height)

sys sys_cull(mut n: Node, screen_w: f32):
    loop i in n.rows:
        n.alpha[i] = screen_w - n.rect_x[i]

fn main() -> i32:
    nodes = Node(cap = 16384)
    frames: [Frame] = alloc_slice(Frame, 32)
    mut ui = Ui(nodes: nodes, frames: frames, depth: 0)

    with ui.panel():
        ui.button("Top Button").width(100.0).height(30.0)
        with ui.row():
            ui.button("B1").width(80.0).height(25.0)
            ui.button("B2").width(90.0).height(25.0)
        ui.button("Bottom Button").width(100.0).height(30.0)

    sys_cull(nodes, 800.0)

    tbl = ui.nodes
    mut score: i32 = 0
    if tbl.rect_w[2] == 188.0 && tbl.rect_h[2] == 33.0:
        score += 1
    if tbl.rect_y[5] == 111.0:
        score += 2
    if tbl.alpha[1] == 768.0:
        score += 4
    return score
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    #[cfg(target_arch = "aarch64")]
    {
        let mut arm_compiler = neolang::compiler_arm64::Arm64Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
        let arm_module = arm_compiler.compile_program(decls);
        assert!(arm_module.errors.is_empty(), "ARM Module errors: {:?}", arm_module.errors);
        let entry = arm_module.entry_point.expect("main found");
        if let Some(jit) = JitEngine::new(&arm_module.asm.code) {
            let main_fn: extern "C" fn() -> i64 = unsafe {
                std::mem::transmute((jit.exec_mem as *const u8).add(entry))
            };
            assert_eq!(main_fn(), 7);
        }
    }
}

#[test]
fn test_slice_iteration_comprehensive() {
    let src = r#"
struct SliceHolder:
    ptr: i64
    len: i64

struct Buffer:
    a: i32
    b: i32
    c: i32
    d: i32
    e: i32

fn sum_iter(data: [i32]) -> i32:
    mut total: i32 = 0
    loop x in data:
        total += x
    total

fn subslice_iter(data: [i32]) -> i32:
    sub = data[1..4]
    mut total: i32 = 0
    loop x in sub:
        total += x
    total

fn subslice_where_iter(data: [i32]) -> i32:
    sub = data[1..5]
    mut total: i32 = 0
    loop x in sub where x > 25:
        total += x
    total

fn subslice_control_flow(data: [i32]) -> i32:
    sub = data[0..5]
    mut total: i32 = 0
    loop x in sub:
        if x == 20:
            continue
        if x == 50:
            break
        total += x
    total

fn main() -> i32:
    buf = Buffer(a: 10, b: 20, c: 30, d: 40, e: 50)
    s = SliceHolder(ptr: buf, len: 5)
    r1 = sum_iter(s)
    r2 = subslice_iter(s)
    r3 = subslice_where_iter(s)
    r4 = subslice_control_flow(s)
    # r1: 10+20+30+40+50 = 150
    # r2: 20+30+40 = 90
    # r3: 30+40+50 = 120
    # r4: 10+30+40 = 80
    r1 + r2 + r3 + r4
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(entry);
        assert_eq!(result, 150 + 90 + 120 + 80);
    }
}

#[test]
fn test_simd_reductions_negative_numbers() {
    let src = r#"
table Particles(cap = 16):
    active: i32
    speed: i32

struct Buf4:
    a: i32
    b: i32
    c: i32
    d: i32

struct ColPtrs:
    c0: i64
    c1: i64

struct TableHeaderMock:
    count: i32
    capacity: i32
    free_head: i32
    pad: i32
    slots: i64
    dense_to_slot: i64
    columns: i64

fn compute_stats(p: Particles) -> i32:
    s = p.speed.sum()
    mi = p.speed.min()
    ma = p.speed.max()
    return s + mi + ma

fn main() -> i32:
    act = Buf4(a: 1, b: 0, c: 0, d: 0)
    spd = Buf4(a: -10, b: -20, c: -30, d: -40)
    cols = ColPtrs(c0: act, c1: spd)
    tbl = TableHeaderMock(count: 4, capacity: 16, free_head: 0, pad: 0, slots: 0, dense_to_slot: 0, columns: cols)
    return compute_stats(tbl)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(entry);
        assert_eq!(result as i32, -150);
    }
}

#[test]
fn test_simd_reductions_vector_and_remainder() {
    let src = r#"
table Particles(cap = 16):
    active: i32
    speed: i32

struct Buf8:
    a: i32
    b: i32
    c: i32
    d: i32
    e: i32
    f: i32
    g: i32
    h: i32

struct ColPtrs:
    c0: i64
    c1: i64

struct TableHeaderMock:
    count: i32
    capacity: i32
    free_head: i32
    pad: i32
    slots: i64
    dense_to_slot: i64
    columns: i64

fn compute_stats(p: Particles) -> i32:
    s = p.speed.sum()
    mi = p.speed.min()
    ma = p.speed.max()
    return s + mi + ma

fn main() -> i32:
    act = Buf8(a: 1, b: 0, c: 0, d: 0, e: 0, f: 0, g: 0, h: 0)
    spd = Buf8(a: 10, b: -20, c: 30, d: -40, e: 50, f: -60, g: 70, h: 0)
    cols = ColPtrs(c0: act, c1: spd)
    tbl = TableHeaderMock(count: 7, capacity: 16, free_head: 0, pad: 0, slots: 0, dense_to_slot: 0, columns: cols)
    return compute_stats(tbl)
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(entry);
        assert_eq!(result as i32, 50);
    }
}

#[test]
fn test_set_struct_spread_as_alias() {
    let src = r#"
struct LayoutProps:
    x: i32 = 1
    y: i32 = 2
    width: i32 = 100
    height: i32 = 50
    pad: i32 = 4
    gap: i32 = 6
    align: i32 = 0

fn consume(p: LayoutProps) -> i32:
    set:
        color: i32 = 10
        rad: i32 = 3
    return p.x + p.y + p.width + p.height + p.pad + p.gap + p.align + color + rad

fn panel(base: i32) -> i32:
    set:
        LayoutProps(width = 320, height = 400, pad = 12, gap = 8) as props
        color: i32 = 5
    return base + consume(props).color(color).rad(8)

fn plain() -> i32:
    set LayoutProps as props
    return consume(props)

fn main() -> i32:
    a = panel(100).width(200).align(7)
    b = panel(0).gap(2)
    c = plain().x(10)
    # a = 100 + (1 + 2 + 200 + 400 + 12 + 8 + 7 + 5 + 8) = 743
    # b = 0 + (1 + 2 + 320 + 400 + 12 + 2 + 0 + 5 + 8) = 750
    # c = (10 + 2 + 100 + 50 + 4 + 6 + 0 + 10 + 3) = 185
    return a + b + c
"#;
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_decls(&arena, src, decls);
    assert_eq!(sema.errors.len(), 0, "Sema errors: {:?}", sema.errors);

    let mut compiler = neolang::compiler::Compiler::new(&mut arena, src, &sema).with_tokens(&tokens);
    let module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Module errors: {:?}", module.errors);

    let entry = module.entry_point.expect("main found");
    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(entry);
        assert_eq!(result as i32, 743 + 750 + 185);
    }
}
