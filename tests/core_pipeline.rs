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
    active: b8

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
fn test_end_to_end_jit_source_execution() {
    let src = r#"
fn compute_square(x: int) -> int:
    return x * x

fn main() -> int:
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

    let mut compiler = neolang::compiler::Compiler::new(&arena, src, &sema);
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
fn multiply(a: int, b: int) -> int:
    return a * b

fn main() -> int:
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

    let mut compiler = neolang::compiler::Compiler::new(&arena, src, &sema);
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
fn main() -> int:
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

    let mut compiler = neolang::compiler::Compiler::new(&arena, src, &sema);
    let module = compiler.compile_program(decls);

    let main_offset = module.entry_point.expect("main entry point found");

    if let Some(jit) = JitEngine::new(&module.asm.code) {
        let result = jit.exec_at_offset(main_offset);
        assert_eq!(result, 15);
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

    let mut compiler = neolang::compiler::Compiler::new(&arena, src, &sema);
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

    let mut compiler = neolang::compiler::Compiler::new(&arena, src, &sema);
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
