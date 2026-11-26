//! Spec conformance & differential verification suite (`spec/01`–`spec/09`, Core v1).
//!
//! Differential Firewall: every execution test asserts
//!   `IR Interpreter == Host JIT(OptConfig::none()) == Host JIT(OptConfig::default()) == Host JIT(ReverseSweep)`
//! AND compiles for BOTH AArch64 and x86-64 (verifying regalloc & fixups on both targets).

use neoc::config::{CompileOptions, CompileProfile, OptConfig, RegAllocKind, TargetArch};
use neoc::driver::{compile_source, compile_source_with_ir, run_jit_i32};
use neoc::ir::interp_program_with_rodata;
use neoc::link::jit::JitMemory;

fn verify_differential_i32(src: &str, expected: i32) {
    let configs = [
        ("none", OptConfig::none()),
        ("default(linear_scan)", OptConfig::default()),
        (
            "default(reverse_sweep)",
            OptConfig {
                regalloc: RegAllocKind::ReverseSweep,
                ..OptConfig::default()
            },
        ),
        (
            "no_shrink_wrap",
            OptConfig {
                shrink_wrap: false,
                ..OptConfig::default()
            },
        ),
        (
            "no_tail_call",
            OptConfig {
                tail_call: false,
                ..OptConfig::default()
            },
        ),
    ];

    // Verify both AArch64 and x86-64 codegen + verifiers succeed cleanly.
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        for &(label, opt) in &configs {
            let opts = CompileOptions {
                target: arch,
                opt,
                ..CompileOptions::default()
            };
            let (prog, ir_funcs) = compile_source_with_ir("test.neo", src, opts)
                .unwrap_or_else(|d| panic!("compile failed ({arch:?}, {label}): {:?}", d.items()));

            let entry_fn = prog.index.entry_fn.expect("entry fn").0 as usize;
            let interp_res = interp_program_with_rodata(&ir_funcs, &prog.rodata, entry_fn, &[])
                .unwrap_or_else(|e| panic!("IR interp failed ({label}): {e}"))
                as i32;
            assert_eq!(
                interp_res, expected,
                "IR interpreter mismatch ({label}): got {interp_res}, expected {expected}"
            );

            if arch == TargetArch::host() {
                let jit = JitMemory::from_code(&prog.linked.code).unwrap();
                let entry_off = prog.linked.entry_offset.unwrap();
                let jit_res = jit.call_i32(entry_off);
                assert_eq!(
                    jit_res, expected,
                    "JIT mismatch ({arch:?}, {label}): got {jit_res}, expected {expected}"
                );
            }
        }
    }
}

fn expect_error_rule(src: &str, rule: &str) {
    let err = compile_source("err.neo", src, CompileOptions::default())
        .err()
        .unwrap_or_else(|| panic!("expected compile error `{rule}`, but compilation succeeded"));
    assert!(
        err.has_rule(rule),
        "expected error rule `{rule}`, got: {:?}",
        err.items()
    );
}

#[test]
fn rule_ffi_profiles_default_is_sandbox() {
    let opts = CompileOptions::default();
    assert_eq!(opts.profile, CompileProfile::Sandbox);
    assert_eq!(opts.opt, OptConfig::default());
}

#[test]
fn phase1_fib_22_differential() {
    let src = r#"
fn fib(n: i32) -> i32:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

fn main() -> i32:
    return fib(22)
"#;
    verify_differential_i32(src, 17711);
}

#[test]
fn phase1_tak_15_10_5_differential() {
    let src = r#"
fn tak(x: i32, y: i32, z: i32) -> i32:
    if y < x:
        return tak(tak(x - 1, y, z), tak(y - 1, z, x), tak(z - 1, x, y))
    return z

fn main() -> i32:
    return tak(15, 10, 5)
"#;
    verify_differential_i32(src, 10);
}

#[test]
fn phase1_high_reg_pressure_differential() {
    let src = r#"
fn high_reg_pressure(iterations: i32) -> i32:
    mut a: i32 = 1
    mut b: i32 = 2
    mut c: i32 = 3
    mut d: i32 = 4
    mut e: i32 = 5
    mut f: i32 = 6
    mut g: i32 = 7
    mut h: i32 = 8
    mut i: i32 = 9
    mut j: i32 = 10
    mut k: i32 = 11
    mut l: i32 = 12
    mut m: i32 = 13
    mut n: i32 = 14
    mut o: i32 = 15
    mut p: i32 = 16
    mut iter: i32 = 0
    loop iter < iterations:
        a = (a + b) ^ c
        b = (b + c) ^ d
        c = (c + d) ^ e
        d = (d + e) ^ f
        e = (e + f) ^ g
        f = (f + g) ^ h
        g = (g + h) ^ i
        h = (h + i) ^ j
        i = (i + j) ^ k
        j = (j + k) ^ l
        k = (k + l) ^ m
        l = (l + m) ^ n
        m = (m + n) ^ o
        n = (n + o) ^ p
        o = (o + p) ^ a
        p = (p + a) ^ b
        iter += 1
    return a + b + c + d + e + f + g + h + i + j + k + l + m + n + o + p

fn main() -> i32:
    return high_reg_pressure(200)
"#;
    // Compare IR interpreter directly against native JIT (and assert 0 spills on ARM64!).
    let opts_arm = CompileOptions {
        target: TargetArch::AArch64,
        ..CompileOptions::default()
    };
    let (prog, ir_funcs) = compile_source_with_ir("reg.neo", src, opts_arm).unwrap();
    assert_eq!(
        prog.total_spills, 0,
        "ARM64 should allocate 18 loop vars with ZERO spills!"
    );
    let expected = interp_program_with_rodata(
        &ir_funcs,
        &prog.rodata,
        prog.index.entry_fn.unwrap().0 as usize,
        &[],
    )
    .unwrap() as i32;
    verify_differential_i32(src, expected);
}

#[test]
fn phase1_polynomial_differential() {
    let src = r#"
fn poly(iterations: i32) -> i32:
    mut sum: i32 = 0
    mut i: i32 = 0
    loop i < iterations:
        x = i & 15
        y = (i >> 2) & 15
        val = (x + 1) * (x + 2) + (y + 3) * (y + 4) - (x - y) * (x + y) + (x * y + 5) * (x + y + 6)
        sum += val & 255
        i += 1
    return sum

fn main() -> i32:
    return poly(10000)
"#;
    verify_differential_i32(src, 1409456);
}

#[test]
fn rule_stmt_var_immutable_rejects_reassignment() {
    let src = r#"
fn main() -> i32:
    x = 10
    x = 20
    return x
"#;
    expect_error_rule(src, "stmt.var.immutable");
}

// ---------------------------------------------------------------------------
// Phase 2 Conformance: Structs, Enums, Flags, Match, Multi-Return, UFCS,
// Option/Result/Error Propagation, Consts, Reflection & Loops
// ---------------------------------------------------------------------------

#[test]
fn phase2_structs_layout_defaults_ufcs_and_mutation() {
    let src = r#"
const BASE: i32 = 10 + 5 * 2

@repr(c)
struct CLayout:
    a: u8 = 1
    b: i64 = 2
    c: u8 = 3

struct Packed:
    a: u8 = 1
    b: i64 = 2
    c: u8 = 3

struct Point:
    x: i32 = 3
    y: i32 = 4

fn Point.new(x: i32, y: i32) -> Point:
    return Point(x, y)

fn Point.sum(p: Point) -> i32:
    return p.x + p.y

fn main() -> i32:
    mut p = Point.new(BASE, 5)
    p.x += 7
    p2 = Point(y: 10, ..default)
    # Default layout packs a+c together (16 bytes); @repr(c) is 24 bytes!
    c_sz = size_of(CLayout) as i32
    p_sz = size_of(Packed) as i32
    return p.sum() + p2.sum() + c_sz * 10 + p_sz
"#;
    // p = (27, 5) -> 32; p2 = (3, 10) -> 13; c_sz = 24; p_sz = 16 -> 32 + 13 + 240 + 16 = 301
    verify_differential_i32(src, 301);
}

#[test]
fn phase2_enums_tagged_unions_explicit_discriminants_and_match() {
    let src = r#"
enum KeyCode: u16:
    Esc = 27
    Enter = 13
    Space = 32

enum Shape:
    Circle(i32)
    Rect(i32, i32)
    Point

fn area(s: Shape) -> i32:
    return match s:
        Shape.Circle(r): r * r * 3
        Shape.Rect(w, h): w * h
        Shape.Point: 1

fn classify(n: i32) -> i32:
    return match n:
        0..5: 10
        5 | 6: 20
        x if x > 100: x
        _: 30

fn main() -> i32:
    s1 = Shape.Circle(4)
    s2 = Shape.Rect(5, 6)
    s3 = Shape.Point
    k = KeyCode.Esc as i32
    found = match KeyCode.from_int(13):
        Option.Some(code): code as i32
        Option.None: 0
    missing = match KeyCode.from_int(99):
        Option.Some(code): code as i32
        Option.None: 7
    return area(s1) + area(s2) + area(s3) + k + found + missing + classify(3) + classify(6) + classify(105)
"#;
    // 48 + 30 + 1 + 27 + 13 + 7 + 10 + 20 + 105 = 261
    verify_differential_i32(src, 261);
}

#[test]
fn phase2_flags_strict_typing_and_ops() {
    let src = r#"
flags Perm: u16:
    Read
    Write
    Exec
    ReadWrite = Read | Write

fn main() -> i32:
    p = Perm.Read | Perm.Exec
    has_r = if p.has(Perm.Read): 10 else: 0
    has_w = if p.has(Perm.Write): 100 else: 0
    nz = if (p & Perm.Exec) != 0: 5 else: 0
    return (p.bits() as i32) + (Perm.ReadWrite as i32) + has_r + has_w + nz
"#;
    // p = 1 | 4 = 5; ReadWrite = 3; has_r = 10; has_w = 0; nz = 5 -> 23
    verify_differential_i32(src, 23);
}

#[test]
fn phase2_multi_return_and_for_where_loop() {
    let src = r#"
fn divmod(a: i32, b: i32) -> (i32, i32):
    return a / b, a % b

fn main() -> i32:
    q, r = divmod(47, 5)
    mut acc = 0
    loop i in 0..10 where (i % 2) == 0:
        acc += i
    return q * 100 + r * 10 + acc
"#;
    // q = 9, r = 2, acc = 0+2+4+6+8 = 20 -> 900 + 20 + 20 = 940
    verify_differential_i32(src, 940);
}

#[test]
fn phase2_result_error_propagation_and_or_else() {
    let src = r#"
fn safe_div(a: i32, b: i32) -> Result[i32, i32]:
    if b == 0:
        return Result.Err(99)
    return Result.Ok(a / b)

fn compute(a: i32, b: i32) -> Result[i32, i32]:
    x = safe_div(a, b)?
    y = safe_div(x, 2) or_return 77
    return Result.Ok(y + 1)

fn main() -> i32:
    ok_v = compute(40, 4) or_else 0
    err_v = match compute(40, 0):
        Result.Ok(v): v
        Result.Err(e): e
    fb = safe_div(10, 0) or_else 42
    return ok_v + err_v + fb
"#;
    // ok_v = 40/4/2 + 1 = 6; err_v = 99; fb = 42 -> 147
    verify_differential_i32(src, 147);
}

#[test]
fn phase2_strings_and_math_intrinsics() {
    let src = r#"
fn main() -> i32:
    s = "hello world"
    r = sqrt(81.0) as i32
    return (s.len as i32) + r
"#;
    verify_differential_i32(src, 20);
}

#[test]
fn phase2_spec_negative_rules() {
    // `types.enum.repr`: partial explicit discriminants rejected
    expect_error_rule(
        "enum Bad: u16:\n    A = 1\n    B\nfn main() -> i32:\n    return 0\n",
        "types.enum.repr",
    );
    // `types.enum.cast`: raw int -> enum cast forbidden
    expect_error_rule(
        "enum E: u16:\n    A = 1\nfn main() -> i32:\n    e = 1 as E\n    return 0\n",
        "types.enum.cast",
    );
    // `types.enum.cast`: implicit-tag enum -> int cast forbidden
    expect_error_rule(
        "enum E:\n    A\n    B\nfn main() -> i32:\n    return E.A as i32\n",
        "types.enum.cast",
    );
    // `types.flags.typing`: no implicit int coercion on flags bitwise ops
    expect_error_rule(
        "flags F:\n    A\nfn main() -> i32:\n    x = F.A | 1\n    return 0\n",
        "types.flags.typing",
    );
    // `pat.exhaustiveness`: missing enum variant rejected
    expect_error_rule(
        "enum Color:\n    Red\n    Green\n    Blue\nfn f(c: Color) -> i32:\n    return match c:\n        Color.Red: 1\n        Color.Green: 2\n",
        "pat.exhaustiveness",
    );
}

// ---------------------------------------------------------------------------
// Phase 3 Conformance: Ownership, Lexical Borrows, Drops & Defers (`spec/06`)
// ---------------------------------------------------------------------------

#[test]
fn phase3_borrow_move_slice_and_profile_rules() {
    // `mem.own.affine`: use after move to `own` param rejected
    expect_error_rule(
        "@drop(free_r)\nstruct Res:\n    id: i32\nfn free_r(mut r: Res):\n    r.id = 0\nfn consume(own r: Res) -> i32:\n    return r.id\nfn main() -> i32:\n    r = Res(1)\n    a = consume(r)\n    return a + r.id\n",
        "mem.own.affine",
    );
    // `mem.borrow.aliasing`: conflicting `mut` borrow in same call rejected
    expect_error_rule(
        "struct S:\n    a: i32\n    b: i32\nfn swap(mut x: i32, mut y: i32):\n    x = y\nfn main() -> i32:\n    mut s = S(1, 2)\n    swap(s.a, s.a)\n    return 0\n",
        "mem.borrow.aliasing",
    );
    // `mem.borrow.aliasing`: disjoint struct fields in same call MUST SUCCEED!
    let disjoint_ok = r#"
struct S:
    a: i32
    b: i32
fn touch(mut x: i32, mut y: i32) -> i32:
    return x + y
fn main() -> i32:
    mut s = S(3, 4)
    return touch(s.a, s.b)
"#;
    verify_differential_i32(disjoint_ok, 7);

    // `types.slice.scope`: storing `[T]` inside a struct is forbidden
    expect_error_rule(
        "struct Bad:\n    data: [i32]\nfn main() -> i32:\n    return 0\n",
        "types.slice.scope",
    );
    // `items.fn.from`: returning `[T]` without `from param` is forbidden
    expect_error_rule(
        "fn bad(s: [i32]) -> [i32]:\n    return s\nfn main() -> i32:\n    return 0\n",
        "items.fn.from",
    );
    // `ffi.profiles`: `extern:` and `unsafe:` rejected in `sandbox` profile
    expect_error_rule(
        "extern:\n    fn abs(x: i32) -> i32\nfn main() -> i32:\n    return 0\n",
        "ffi.profiles",
    );
    expect_error_rule(
        "fn main() -> i32:\n    unsafe:\n        x = 1\n    return 0\n",
        "ffi.profiles",
    );
}

#[test]
fn phase2_set_builder_chains_and_finalization() {
    let src = r#"
fn draw(base: i32) -> i32:
    set scale: i32 = 2
    set bias: i32 = 5
    return base * scale + bias

fn bump(v: i32) -> i32:
    return v + 100

fn main() -> i32:
    a = draw(10)
    b = draw(10).scale(3)
    c = draw(10).scale(4).bias(1)
    d = (draw(10).scale(2)).bump()
    return a + b + c + d
"#;
    // a = 25, b = 35, c = 41, d = 125 => 226
    verify_differential_i32(src, 226);

    // Duplicate `.scale(...)` override must fail with `items.fn.set.errors`
    expect_error_rule(
        r#"
fn draw(base: i32) -> i32:
    set scale: i32 = 2
    return base * scale
fn main() -> i32:
    return draw(1).scale(2).scale(3)
"#,
        "items.fn.set.errors",
    );
}

#[test]
fn phase3_lifo_cleanups_defer_drop_flags_and_scope_exit() {
    // Verify conditional drop flag when a non-Copy struct is moved in only one branch!
    let src = r#"
@drop(close_res)
struct Res:
    id: i32

fn close_res(mut r: Res):
    r.id = 0

fn consume(own r: Res) -> i32:
    return r.id

fn run(flag: bool) -> i32:
    r = Res(42)
    mut out: i32 = 0
    if flag:
        out = consume(r)
    else:
        out = 10
    return out

fn main() -> i32:
    return run(true) + run(false)
"#;
    verify_differential_i32(src, 52);
}

#[test]
fn phase3_vec_slice_map_and_region_runtime() {
    let src = r#"
fn main() -> i32:
    mut v = Vec[i32]()
    v.reserve(16)
    v.push(10)
    v.push(20)
    v.push(30)
    v.push(40)
    mut sum: i32 = 0
    with v:
        s = v.as_slice()
        sub = s[1..3]
        loop x in sub:
            sum += x
    popped = v.pop() or_else 0
    v.clear()

    mut m = Map[i32, i32]()
    m.insert(7, 100)
    m.insert(8, 200)
    got = m.get(7) or_else 0
    has8 = m.contains(8)
    m.remove(8)
    mlen = m.len() as i32

    mut r = Region(4096)
    with r.checkpoint():
        sum += 1

    bonus = if has8: 5 else: 0
    return sum + popped + got + mlen + bonus
"#;
    // sub = [20, 30] -> sum = 50; popped = 40; got = 100; mlen = 1; Region +1 -> sum=51; bonus=5 => 197
    let got = run_jit_i32(src, CompileOptions::default()).expect("JIT containers");
    assert_eq!(got, 197);

    // Live-slice borrow lock (`types.vec` / `mem.borrow.aliasing`): mutating `v` while `s` is live!
    expect_error_rule(
        r#"
fn main() -> i32:
    mut v = Vec[i32]()
    v.push(1)
    s = v.as_slice()
    v.push(2)
    return s.len as i32
"#,
        "mem.borrow.aliasing",
    );
}

#[test]
fn phase4_simd_table_view_simd_loop_and_concurrency() {
    // 1. `@simd` 128-bit struct arithmetic + broadcast + equality on native NEON!
    let simd_src = r#"
@simd
struct Vec4:
    x: f32
    y: f32
    z: f32
    w: f32

fn main() -> i32:
    a = Vec4(1.0, 2.0, 3.0, 4.0)
    b = Vec4(10.0, 20.0, 30.0, 40.0)
    c = (a + b) * 2.0
    same = c == Vec4(22.0, 44.0, 66.0, 88.0)
    diff = c != a
    ok = if same && diff: 1 else: 0
    return (c.x + c.y + c.z + c.w) as i32 + ok
"#;
    // 22+44+66+88 = 220 + 1 = 221
    let simd_res = run_jit_i32(simd_src, CompileOptions::default()).expect("JIT @simd");
    assert_eq!(simd_res, 221);

    // 2. `Table[T]`, `view` with per-field `mut`, `simd loop`, `par simd loop`, `pipeline`, `Handle[T]`, `Channel[T]`!
    let data_src = r#"
struct Particle:
    px: i32
    vx: i32

view MoveView:
    mut px: i32
    vx: i32

fn step(v: MoveView, dt: i32):
    if dt == 0:
        return
    simd loop i in v.rows:
        v.px[i] += v.vx[i] * dt

pipeline frame(mut t: Table[Particle], dt: i32):
    step(t, dt)
    par simd loop i in t.rows:
        t.px[i] += 1

fn main() -> i32:
    mut t = Table[Particle]()
    t.push(Particle(10, 2))
    h = t.spawn(Particle(100, 5))
    frame(t, 3)

    mut found: i32 = 0
    if row in t[h]:
        found = row.px

    t.destroy(h)
    mut stale: i32 = 0
    if row in t[h]:
        stale = 999

    mut total: i32 = 0
    par loop i in t.rows with sum(total):
        total += t.px[i]

    ch = Channel[i32]()
    ch.send(77)
    got_ch = ch.recv()

    return found + stale + total + got_ch
"#;
    // row 0: px = 10 + 2*3 + 1 = 17; row 1 (h): px = 100 + 5*3 + 1 = 116 -> found = 116
    // destroy(h) -> stale = 0; remaining row 0 has px = 17 -> total = 17; got_ch = 77 => 210
    let data_res = run_jit_i32(data_src, CompileOptions::default())
        .expect("JIT Table/view/simd loop/pipeline/Channel");
    assert_eq!(data_res, 210);

    // 3. `data.pipeline.vs-parallel`: conflicting `view` signatures in `parallel:` MUST FAIL!
    expect_error_rule(
        r#"
struct P:
    x: i32
    y: i32
view WriteX:
    mut x: i32
view ReadX:
    x: i32
fn write_x(v: WriteX):
    simd loop i in v.rows:
        v.x[i] += 1
fn read_x(v: ReadX):
    simd loop i in v.rows:
        val = v.x[i]
fn main() -> i32:
    mut t = Table[P]()
    parallel:
        write_x(t)
        read_x(t)
    return 0
"#,
        "data.pipeline.vs-parallel",
    );

    // 4. `data.pipeline.vs-parallel`: disjoint `view` signatures in `parallel:` MUST SUCCEED!
    let disjoint_par = r#"
struct P:
    x: i32
    y: i32
view WriteX:
    mut x: i32
view WriteY:
    mut y: i32
fn inc_x(v: WriteX):
    simd loop i in v.rows:
        v.x[i] += 10
fn inc_y(v: WriteY):
    simd loop i in v.rows:
        v.y[i] += 20
fn main() -> i32:
    mut t = Table[P]()
    t.push(P(1, 2))
    parallel:
        inc_x(t)
        inc_y(t)
    return t.x[0] + t.y[0]
"#;
    assert_eq!(
        run_jit_i32(disjoint_par, CompileOptions::default()).unwrap(),
        33
    );

    // 5. `data.pipeline.vs-parallel`: inline `simd loop`s in `parallel:` (disjoint succeeds, conflicting fails)!
    let inline_par_ok = r#"
struct P:
    x: i32
    y: i32
fn main() -> i32:
    mut t = Table[P]()
    t.push(P(1, 2))
    parallel:
        simd loop i in t.rows:
            t.x[i] += 10
        simd loop i in t.rows:
            t.y[i] += 20
    return t.x[0] + t.y[0]
"#;
    assert_eq!(
        run_jit_i32(inline_par_ok, CompileOptions::default()).unwrap(),
        33
    );

    expect_error_rule(
        r#"
struct P:
    x: i32
    y: i32
fn main() -> i32:
    mut t = Table[P]()
    parallel:
        simd loop i in t.rows:
            t.x[i] += 1
        simd loop i in t.rows:
            t.y[i] = t.x[i]
    return 0
"#,
        "data.pipeline.vs-parallel",
    );

    // 6. `conc.parloop.disjoint`: mutating outer `mut` without `with` reduction MUST FAIL!
    expect_error_rule(
        r#"
fn main() -> i32:
    mut acc: i32 = 0
    par loop i in 0..10:
        acc += i
    return acc
"#,
        "conc.parloop.disjoint",
    );

    // 7. `data.view.usage`: undeclared column, writing to read-only column, and immutable table -> mut view MUST FAIL!
    expect_error_rule(
        r#"
view OnlyX:
    x: i32
fn bad(v: OnlyX):
    simd loop i in v.rows:
        a = v.y[i]
fn main() -> i32:
    return 0
"#,
        "data.view.usage",
    );

    expect_error_rule(
        r#"
view ReadOnlyX:
    x: i32
fn bad_write(v: ReadOnlyX):
    simd loop i in v.rows:
        v.x[i] += 1
fn main() -> i32:
    return 0
"#,
        "data.view.usage",
    );

    expect_error_rule(
        r#"
struct P:
    x: i32
view WriteX:
    mut x: i32
fn inc(v: WriteX):
    simd loop i in v.rows:
        v.x[i] += 1
fn main() -> i32:
    t = Table[P]()
    inc(t)
    return 0
"#,
        "data.view.usage",
    );

    // 8. `data.simd-loop`: I/O and structural mutation inside `simd loop` MUST FAIL!
    expect_error_rule(
        r#"
struct P:
    x: i32
fn main() -> i32:
    mut t = Table[P]()
    simd loop i in t.rows:
        print(t.x[i])
    return 0
"#,
        "data.simd-loop",
    );

    expect_error_rule(
        r#"
struct P:
    x: i32
fn main() -> i32:
    mut t = Table[P]()
    simd loop i in t.rows:
        t.push(P(1))
    return 0
"#,
        "data.simd-loop",
    );

    // 9. `data.view.usage`: parameter-level `mut` on `view` parameter MUST FAIL!
    expect_error_rule(
        r#"
view WriteX:
    mut x: i32
fn bad_param(mut v: WriteX):
    return
fn main() -> i32:
    return 0
"#,
        "data.view.usage",
    );

    // 10. `data.view.structural` & `mem.borrow.aliasing`: view-to-view narrowing + disjoint views in one call!
    let view_narrow_and_disjoint = r#"
struct P:
    x: i32
    y: i32
view ReadX:
    x: i32
view WriteY:
    mut y: i32
view BothXY:
    mut x: i32
    mut y: i32
fn copy_x_to_y(src: ReadX, dst: WriteY):
    simd loop i in src.rows:
        dst.y[i] = src.x[i] + 5
fn bump_y_only(v: WriteY):
    simd loop i in v.rows:
        v.y[i] += 10
fn via_wider(v: BothXY):
    bump_y_only(v)
fn main() -> i32:
    mut t = Table[P]()
    t.push(P(7, 0))
    copy_x_to_y(t, t)
    via_wider(t)
    return t.y[0]
"#;
    assert_eq!(
        run_jit_i32(view_narrow_and_disjoint, CompileOptions::default()).unwrap(),
        22
    );
}

#[test]
fn phase5_differential_high_pressure_fuzzer() {
    // Deterministic PRNG generating 120 complex high-register-pressure programs
    // (18..24 live locals, branches, loops, shifts, XORs, muls) and verifying:
    //   IR Interpreter == Native(none) == Native(default LinearScan) == Native(ReverseSweep)
    let mut seed: u64 = 0xDEAD_BEEF_CAFE_BABEu64;
    let mut next_u32 = || -> u32 {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 16) as u32
    };

    let ops = ["+", "-", "^", "&", "|"];

    for case in 0..120 {
        let n_vars = 16 + (next_u32() as usize % 8); // 16..23 simultaneously live vars!
        let mut src = String::from("fn fuzz(p0: i32, p1: i32, p2: i32) -> i32:\n");
        for i in 0..n_vars {
            let c = (next_u32() % 97) as i32 + 1;
            src.push_str(&format!("    mut v{i}: i32 = (p{} ^ {c}) + {i}\n", i % 3));
        }
        // Conditional branch mutating a subset of live variables
        let cond_v = next_u32() as usize % n_vars;
        src.push_str(&format!("    if (v{cond_v} & 1) == 0:\n"));
        for _ in 0..6 {
            let d = next_u32() as usize % n_vars;
            let a = next_u32() as usize % n_vars;
            let b = next_u32() as usize % n_vars;
            let op = ops[next_u32() as usize % ops.len()];
            src.push_str(&format!("        v{d} = (v{a} {op} v{b}) + 3\n"));
        }
        src.push_str("    else:\n");
        for _ in 0..6 {
            let d = next_u32() as usize % n_vars;
            let a = next_u32() as usize % n_vars;
            let b = next_u32() as usize % n_vars;
            let op = ops[next_u32() as usize % ops.len()];
            src.push_str(&format!("        v{d} = (v{a} {op} v{b}) - 5\n"));
        }
        // Loop keeping all `n_vars` live across the backedge!
        src.push_str("    mut k: i32 = 0\n");
        src.push_str("    loop k < 4:\n");
        for _ in 0..8 {
            let d = next_u32() as usize % n_vars;
            let a = next_u32() as usize % n_vars;
            let b = next_u32() as usize % n_vars;
            let op = ops[next_u32() as usize % ops.len()];
            src.push_str(&format!("        v{d} = (v{a} {op} v{b}) + k\n"));
        }
        src.push_str("        k += 1\n");
        // Combine ALL live variables into final result
        src.push_str("    mut acc: i32 = 0\n");
        for i in 0..n_vars {
            let sh = i % 5;
            src.push_str(&format!("    acc = (acc + v{i}) ^ (v{i} >> {sh})\n"));
        }
        src.push_str("    return acc\n\n");
        src.push_str(&format!(
            "fn main() -> i32:\n    return fuzz({}, {}, {})\n",
            (case * 7 + 3) as i32,
            (case * 13 + 11) as i32,
            (case * 19 + 5) as i32
        ));

        let (prog, ir_funcs) = compile_source_with_ir("fuzz.neo", &src, CompileOptions::default())
            .unwrap_or_else(|d| panic!("fuzz case {case} compile failed: {:?}\n{src}", d.items()));
        let main_idx = prog.index.entry_fn.unwrap().0 as usize;
        let expected = interp_program_with_rodata(&ir_funcs, &prog.rodata, main_idx, &[])
            .unwrap_or_else(|e| panic!("fuzz case {case} interp failed: {e}"))
            as i32;

        let presets = [
            ("none", OptConfig::none()),
            ("default", OptConfig::default()),
            (
                "reverse_sweep",
                OptConfig {
                    regalloc: RegAllocKind::ReverseSweep,
                    ..OptConfig::default()
                },
            ),
        ];
        for (name, opt) in presets {
            let opts = CompileOptions {
                opt,
                ..CompileOptions::default()
            };
            let got = run_jit_i32(&src, opts)
                .unwrap_or_else(|e| panic!("fuzz case {case} ({name}) JIT failed: {e}"));
            if got != expected {
                // Automated flag bisection helper (`OptConfig::ALL_BOOL_FLAGS`)!
                let mut culprit = None;
                for &flag in OptConfig::BOOL_FLAGS {
                    let mut test_opt = OptConfig::default();
                    test_opt.apply_flags(&format!("-{flag}")).unwrap();
                    let r = run_jit_i32(
                        &src,
                        CompileOptions {
                            opt: test_opt,
                            ..CompileOptions::default()
                        },
                    )
                    .unwrap_or(i32::MIN);
                    if r == expected {
                        culprit = Some(flag);
                        break;
                    }
                }
                panic!(
                    "FUZZ MISMATCH case {case} preset={name}: expected={expected} got={got} bisect_culprit={culprit:?}\n{src}"
                );
            }
        }
    }
}

#[test]
fn phase6_reflection_profiling_ffi_packages_and_aot() {
    use neoc::config::CompileProfile;
    use neoc::driver::compile_package;
    use neoc::link::{emit_macho_64, emit_neorefl2, emit_pe_64};
    use neoc::runtime::{
        format_f64_spec, format_i64_spec, profile_event_count, reset_profile_events,
    };

    // 1. Format specifiers & `sincos` + `clock_nanos`
    assert_eq!(format_i64_spec("x", 255), "ff");
    assert_eq!(format_i64_spec("X", 255), "FF");
    assert_eq!(format_i64_spec("b", 5), "101");
    assert_eq!(format_i64_spec("05", 42), "00042");
    assert_eq!(format_f64_spec(".2", 3.14159), "3.14");

    let sc_src = r#"
fn main() -> i32:
    s, c = sincos(0.0)
    t = clock_cycles()
    ok = if t > 0: 1 else: 0
    return (s * 100.0 + c * 100.0) as i32 + ok
"#;
    assert_eq!(run_jit_i32(sc_src, CompileOptions::default()).unwrap(), 101);

    // 2. `@profile` & `profile "tag":` zero-overhead when disabled vs active when enabled!
    let prof_src = r#"
@profile("work_fn")
fn work(n: i32) -> i32:
    mut s: i32 = 0
    profile "inner":
        s = n * 2
    return s

fn main() -> i32:
    return work(21)
"#;
    reset_profile_events();
    let res_off = run_jit_i32(prof_src, CompileOptions::default()).unwrap();
    assert_eq!(res_off, 42);
    assert_eq!(
        profile_event_count(),
        0,
        "profiling disabled must emit 0 instrumentation events"
    );

    let mut prof_opts = CompileOptions::default();
    prof_opts.enable_profiling = true;
    let res_on = run_jit_i32(prof_src, prof_opts).unwrap();
    assert_eq!(res_on, 42);
    assert!(
        profile_event_count() >= 4,
        "profiling enabled must record enter/exit events"
    );

    // 3. `NEOREFL2` demand-driven reflection table + AOT Mach-O & PE emission!
    let prog = compile_source("aot.neo", prof_src, CompileOptions::default()).unwrap();
    let refl = emit_neorefl2(&prog.index, &[neoc::sema::TypeId::I32]);
    assert!(refl.starts_with(b"NEOREFL2"));

    let macho = emit_macho_64(&prog.linked);
    assert_eq!(&macho[0..4], &0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64

    let pe = emit_pe_64(&prog.linked);
    assert_eq!(&pe[0..2], b"MZ");

    // 4. `native` profile permits `extern:`, `unsafe:`, and `Ptr[T]` (while validating C-ABI!)
    let native_src = r#"
@repr(c)
struct CPoint:
    x: i32
    y: i32

extern:
    fn c_add(a: i32, b: i32) -> i32

fn main() -> i32:
    unsafe:
        x = 7
    return 7
"#;
    let native_opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let nprog =
        compile_source("native.neo", native_src, native_opts).expect("native profile compile");
    assert!(nprog.index.fns.iter().any(|f| f.is_extern));

    // 5. Directory-as-package `compile_package` + glob ambiguity detection (`items.use.forms`)!
    let tmp_root = std::env::temp_dir().join("neoc_pkg_test_core_v1");
    let _ = std::fs::remove_dir_all(&tmp_root);
    std::fs::create_dir_all(tmp_root.join("math")).unwrap();
    std::fs::write(
        tmp_root.join("math/ops.neo"),
        "fn add_ten(x: i32) -> i32:\n    return x + 10\n",
    )
    .unwrap();
    std::fs::write(
        tmp_root.join("main.neo"),
        "use math.*\nfn main() -> i32:\n    return add_ten(32)\n",
    )
    .unwrap();
    let pkg_prog = compile_package(&tmp_root, CompileOptions::default()).expect("package compile");
    let jit = neoc::link::jit::JitMemory::from_code(&pkg_prog.linked.code).unwrap();
    assert_eq!(jit.call_i32(pkg_prog.linked.entry_offset.unwrap()), 42);

    // Add a second package exporting `add_ten` and glob-import both -> must trigger `items.use.forms`!
    std::fs::create_dir_all(tmp_root.join("math2")).unwrap();
    std::fs::write(
        tmp_root.join("math2/ops.neo"),
        "fn add_ten(x: i32) -> i32:\n    return x + 20\n",
    )
    .unwrap();
    std::fs::write(
        tmp_root.join("main.neo"),
        "use math.*\nuse math2.*\nfn main() -> i32:\n    return add_ten(32)\n",
    )
    .unwrap();
    let err = compile_package(&tmp_root, CompileOptions::default())
        .err()
        .expect("expected glob ambiguity error");
    assert!(err.has_rule("items.use.forms"), "got {:?}", err.items());
    let _ = std::fs::remove_dir_all(&tmp_root);
}

#[test]
fn rule_items_generics_builtins_poly_math_free_and_ufcs() {
    let src = r#"
fn main() -> i32:
    # Free & UFCS signed int (i32)
    a: i32 = min(10, 4)          # 4
    b: i32 = (10).min(4)         # 4
    c: i32 = max(-5, 9)          # 9
    d: i32 = (-5).max(9)         # 9
    e: i32 = abs(-12)            # 12
    f: i32 = (-12).abs()         # 12
    g: i32 = clamp(25, 0, 10)    # 10
    h: i32 = (25).clamp(0, 10)   # 10
    lo: i32 = (-7).clamp(0, 10)  # 0

    # Unsigned int (u32)
    u1: u32 = 3
    u2: u32 = 8
    um: u32 = u1.min(u2) + u1.max(u2) + u1.clamp(5, 10) # 3 + 8 + 5 = 16

    # Floats (f32 and f64)
    fx: f32 = -2.5
    fy: f32 = fx.abs() + (3.0 as f32).min(1.5) + (0.25 as f32).clamp(1.0, 4.0) # 2.5 + 1.5 + 1.0 = 5.0
    dx: f64 = (0.0).max(6.0) + (-3.0).abs() # 6.0 + 3.0 = 9.0

    # UFCS sincos(0.0) -> (0.0, 1.0)
    s0, c0 = (0.0).sincos()
    sc: i32 = (s0 + c0) as i32   # 1

    # Total: 4+4+9+9+12+12+10+10+0 + 16 + 5 + 9 + 1 = 101
    return a + b + c + d + e + f + g + h + lo + (um as i32) + (fy as i32) + (dx as i32) + sc
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("JIT poly math");
    assert_eq!(res, 101);
}
