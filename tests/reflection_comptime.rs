use neolang::ast::AstArena;
use neolang::compiler::Compiler;
use neolang::lexer::Lexer;
use neolang::parser::Parser;
use neolang::sema::Sema;
use neolang::token::Tokens;

fn compile_and_run(src: &str) -> i64 {
    compile_and_run_opt(src, false, false)
}

fn compile_and_run_with_reflection(src: &str) -> i64 {
    compile_and_run_opt(src, true, false)
}

fn compile_and_run_parallel(src: &str) -> i64 {
    compile_and_run_opt(src, false, true)
}

fn compile_and_run_opt(src: &str, reflection: bool, parallel: bool) -> i64 {
    let mut tokens = Tokens::new();
    let mut lexer = Lexer::new(src);
    lexer.lex(&mut tokens);

    let mut arena = AstArena::new();
    let mut parser = Parser::new(&tokens, src);
    let decls = parser.parse_program(&mut arena);

    let mut sema = Sema::new();
    sema.register_signatures(&arena, src, decls);
    assert!(sema.errors.is_empty(), "Sema errors: {:?}", sema.errors);

    let mut compiler = Compiler::new(&mut arena, src, &sema)
        .with_tokens(&tokens)
        .with_parallel(parallel)
        .with_reflection(reflection);
    let mut module = compiler.compile_program(decls);
    assert!(module.errors.is_empty(), "Codegen errors: {:?}", module.errors);

    module.exec_entry().expect("main function executed")
}

#[test]
fn test_comptime_reflection_struct() {
    let src = r#"
struct Vec2:
    x: i32
    y: i32

fn main() -> i64:
    sz = size_of(Vec2)
    cnt = field_count(Vec2)
    off0 = field_offset(Vec2, 0)
    off1 = field_offset(Vec2, 1)
    
    # Check values: sz=8, cnt=2, off0=0, off1=4
    if sz != 8:
        return 1
    if cnt != 2:
        return 2
    if off0 != 0:
        return 3
    if off1 != 4:
        return 4
    return 100
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 100);
}

#[test]
fn test_comptime_reflection_method_syntax() {
    let src = r#"
struct Point3D:
    x: f32
    y: f32
    z: f32

fn main() -> i64:
    p = Point3D(1.0, 2.0, 3.0)
    sz = p.size_of()
    cnt = p.field_count()
    
    if sz != 12:
        return 1
    if cnt != 3:
        return 2
    return 200
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 200);
}

#[test]
fn test_comptime_reflection_enum_and_flags() {
    let src = r#"
enum Status:
    Pending
    Active
    Error(i32)

flags Permissions:
    Read
    Write
    Execute

fn main() -> i64:
    e_cnt = variant_count(Status)
    f_cnt = variant_count(Permissions)
    v0 = variant_value(Permissions, 0)
    v1 = variant_value(Permissions, 1)
    v2 = variant_value(Permissions, 2)
    
    if e_cnt != 3:
        return 1
    if f_cnt != 3:
        return 2
    if v0 != 1:
        return 3
    if v1 != 2:
        return 4
    if v2 != 4:
        return 5
    return 300
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 300);
}

#[test]
fn test_comptime_reflection_table() {
    let src = r#"
table Enemies(cap = 64):
    health: f32
    armor: f32
    level: i32

fn main() -> i64:
    cols = column_count(Enemies)
    sz0 = column_size(Enemies, 0)
    sz2 = column_size(Enemies, 2)
    
    if cols != 3:
        return 1
    if sz0 != 4:
        return 2
    if sz2 != 4:
        return 3
    return 400
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 400);
}

#[test]
fn test_comptime_reflection_strings_and_print() {
    let src = r#"
struct Hero:
    name: i64
    hp: i32

fn main() -> i64:
    tname = type_name(Hero)
    f0 = field_name(Hero, 0)
    f1 = field_name(Hero, 1)
    
    print(tname)
    print(f0)
    print(f1)
    
    return 500
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 500);
}

#[test]
fn test_comptime_reflection_type_id_and_align() {
    let src = r#"
struct Mesh:
    vertex_count: i32
    index_count: i32

fn main() -> i64:
    sz = size_of(Mesh)
    cnt = field_count(Mesh)
    al = align_of(Mesh)
    tid = type_id(Mesh)
    fty0 = field_type(Mesh, 0)
    
    if sz != 8:
        return 1
    if cnt != 2:
        return 2
    if al != 8:
        return 3
    if tid == 0:
        return 4
    if fty0 == 0:
        return 5
    return 600
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 600);
}

#[test]
fn test_runtime_dynamic_reflection() {
    let src = r#"
struct Point:
    x: i64
    y: i64

fn main() -> i64:
    p = Point(x: 42, y: 99)
    tid = type_id(Point)
    v0 = reflect_get(p, tid, 0)
    v1 = reflect_get(p, tid, 1)
    if v0 != 42:
        return 1
    if v1 != 99:
        return 2
    reflect_set(p, tid, 0, 123)
    v0_new = reflect_get(p, tid, 0)
    if v0_new != 123:
        return 3
    return 777
"#;
    let res = compile_and_run_with_reflection(src);
    assert_eq!(res, 777);
}

#[test]
fn test_runtime_dynamic_reflection_print() {
    let src = r#"
struct Point:
    x: i64
    y: i64

fn main() -> i64:
    p = Point(x: 10, y: 20)
    tid = type_id(Point)
    reflect_print(p, tid)
    return 888
"#;
    let res = compile_and_run_with_reflection(src);
    assert_eq!(res, 888);
}

#[test]
fn test_unrolled_field_iteration_type() {
    let src = r#"
struct Vector3:
    x: i32
    y: i32
    z: i32

fn main() -> i64:
    mut total_offset = 0
    loop field in fields_of(Vector3):
        total_offset += field.offset
    # offsets are 0, 4, 8 -> sum is 12
    if total_offset != 12:
        return 1
    return 999
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 999);
}

#[test]
fn test_unrolled_field_iteration_values() {
    let src = r#"
struct Data:
    a: i32
    b: i32
    c: i32

fn main() -> i64:
    d = Data(a: 10, b: 20, c: 30)
    mut sum = 0
    loop f in fields_of(d):
        sum += f.value
    # 10 + 20 + 30 = 60
    if sum != 60:
        return 1
    return 1000
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1000);
}

#[test]
fn test_unrolled_field_iteration_method_syntax() {
    let src = r#"
struct Transform:
    px: i32
    py: i32
    pz: i32

fn main() -> i64:
    t = Transform(px: 1, py: 2, pz: 3)
    mut sum = 0
    loop f in t.fields_of():
        sum += f.value
    return sum
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 6);
}

#[test]
fn test_unrolled_field_iteration_print() {
    let src = r#"
struct Mesh:
    vertices: i32
    indices: i32
    uvs: i32

fn main() -> i64:
    m = Mesh(vertices: 100, indices: 300, uvs: 200)
    loop f in fields_of(m):
        print(f.name)
        print(f.value)
    return 777
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 777);
}

#[test]
fn test_nested_unrolled_field_iteration() {
    let src = r#"
struct Inner:
    a: i32
    b: i32

struct Outer:
    x: i32
    y: i32

fn main() -> i64:
    mut count = 0
    loop f1 in fields_of(Outer):
        loop f2 in fields_of(Inner):
            count += 1
    # 2 fields in Outer * 2 fields in Inner = 4
    if count != 4:
        return 1
    return 1234
"#;
    let res = compile_and_run(src);
    assert_eq!(res, 1234);
}

#[test]
fn test_parallel_compilation_with_reflection_strings() {
    let src = r#"
struct DataA:
    val_a: i32
    val_b: i32

struct DataB:
    val_c: i32
    val_d: i32

fn worker1() -> i64:
    name = type_name(DataA)
    f0 = field_name(DataA, 0)
    print(name)
    print(f0)
    return 10

fn worker2() -> i64:
    name = type_name(DataB)
    f0 = field_name(DataB, 0)
    print(name)
    print(f0)
    return 20

fn main() -> i64:
    return worker1() + worker2()
"#;
    let res = compile_and_run_parallel(src);
    assert_eq!(res, 30);
}

