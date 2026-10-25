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
