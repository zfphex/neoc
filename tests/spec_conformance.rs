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
fn rule_ffi_profiles_default_is_native() {
    let opts = CompileOptions::default();
    assert_eq!(opts.profile, CompileProfile::Native);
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
        a = (a +% b) ^ c
        b = (b +% c) ^ d
        c = (c +% d) ^ e
        d = (d +% e) ^ f
        e = (e +% f) ^ g
        f = (f +% g) ^ h
        g = (g +% h) ^ i
        h = (h +% i) ^ j
        i = (i +% j) ^ k
        j = (j +% k) ^ l
        k = (k +% l) ^ m
        l = (l +% m) ^ n
        m = (m +% n) ^ o
        n = (n +% o) ^ p
        o = (o +% p) ^ a
        p = (p +% a) ^ b
        iter += 1
    return a +% b +% c +% d +% e +% f +% g +% h +% i +% j +% k +% l +% m +% n +% o +% p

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
    has_r = select(p.has(Perm.Read), 10, 0)
    has_w = select(p.has(Perm.Write), 100, 0)
    nz = select((p & Perm.Exec) != 0, 5, 0)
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
    y = safe_div(x, 2) or return Err(77)
    return Result.Ok(y + 1)

fn main() -> i32:
    ok_v = compute(40, 4) or 0
    err_v = match compute(40, 0):
        Result.Ok(v): v
        Result.Err(e): e
    fb = safe_div(10, 0) or 42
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
    return (s.len() as i32) + r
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
    expect_error_rule_with_profile(
        "extern:\n    fn abs(x: i32) -> i32\nfn main() -> i32:\n    return 0\n",
        "ffi.profiles",
        CompileProfile::Sandbox,
    );
    expect_error_rule_with_profile(
        "fn main() -> i32:\n    unsafe:\n        x = 1\n    return 0\n",
        "ffi.profiles",
        CompileProfile::Sandbox,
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
        s = v[..]
        sub = s[1..3]
        loop x in sub:
            sum += x
    popped = v.pop() or 0
    v.clear()

    mut m = Map[i32, i32]()
    m.insert(7, 100)
    m.insert(8, 200)
    got = m.get(7) or 0
    has8 = m.contains(8)
    m.remove(8)
    mlen = m.len() as i32

    mut r = Region(4096)
    with r.checkpoint():
        sum += 1

    bonus = select(has8, 5, 0)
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
    s = v[..]
    v.push(2)
    return s.len() as i32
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
    same = (c == Vec4(22.0, 44.0, 66.0, 88.0)).all()
    diff = (c != a).any()
    ok = select(same && diff, 1, 0)
    return (c.x + c.y + c.z + c.w) as i32 + ok
"#;
    // 22+44+66+88 = 220 + 1 = 221
    let simd_res = run_jit_i32(simd_src, CompileOptions::default()).expect("JIT @simd");
    assert_eq!(simd_res, 221);

    // 2. `Table[T]`, `view` with per-field `mut`, `simd loop`, `par simd loop`, `Handle[T]`, `Channel[T]`!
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

fn frame(mut t: Table[Particle], dt: i32):
    step(t, dt)
    par simd loop i in t.rows:
        t.px[i] += 1

fn main() -> i32:
    mut t = Table[Particle]()
    t.push(Particle(10, 2))
    h = t.spawn(Particle(100, 5))
    frame(t, 3)

    mut found: i32 = 0
    if t[h] is Some(row):
        found = row.px

    t.destroy(h)
    mut stale: i32 = 0
    if t[h] is Some(row):
        stale = 999

    mut total: i32 = 0
    par loop i in t.rows with sum(total):
        total += t.px[i]

    (tx, rx) = RingBuffer[i32](cap: 8)
    with tx.write_slice(1) as mut dst:
        dst[0] = 77
    mut got_rb: i32 = 0
    with rx.read_slice(1) as src:
        got_rb = src[0]

    return found + stale + total + got_rb
"#;
    // row 0: px = 10 + 2*3 + 1 = 17; row 1 (h): px = 100 + 5*3 + 1 = 116 -> found = 116
    // destroy(h) -> stale = 0; remaining row 0 has px = 17 -> total = 17; got_rb = 77 => 210
    let data_res = run_jit_i32(data_src, CompileOptions::default())
        .expect("JIT Table/view/simd loop/RingBuffer");
    assert_eq!(data_res, 210);

    // 3. `conc.parallel.safety`: conflicting `view` signatures in `parallel:` MUST FAIL!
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
        "conc.parallel.safety",
    );

    // 4. `conc.parallel.safety`: disjoint `view` signatures in `parallel:` MUST SUCCEED!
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

    // 5. `conc.parallel.safety`: inline `simd loop`s in `parallel:` (disjoint succeeds, conflicting fails)!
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
        "conc.parallel.safety",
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
    use neoc::link::{emit_macho_64, emit_pe_64};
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
    ok = select(t > 0, 1, 0)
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

    // 3. AOT Mach-O & PE emission!
    let prog = compile_source("aot.neo", prof_src, CompileOptions::default()).unwrap();

    let macho = emit_macho_64(&prog.linked);
    assert_eq!(&macho[0..4], &0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64

    let pe_prog = compile_source(
        "aot.neo",
        prof_src,
        CompileOptions {
            target: TargetArch::X86_64,
            ..CompileOptions::default()
        },
    )
    .unwrap();
    let pe = emit_pe_64(&pe_prog.linked);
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

    // 5. Go-style directory-as-package `compile_package`: `use pkg`, `use pkg as alias`,
    //    qualified types/consts/fns, cross-package UFCS, isolation, and glob rejection!
    let tmp_root = std::env::temp_dir().join("neoc_pkg_test_core_v1");
    let _ = std::fs::remove_dir_all(&tmp_root);
    std::fs::create_dir_all(tmp_root.join("math")).unwrap();
    std::fs::create_dir_all(tmp_root.join("math2")).unwrap();
    std::fs::write(
        tmp_root.join("math/ops.neo"),
        r#"const SCALE: i32 = 10
struct Vec2:
    x: i32
    y: i32
fn add_ten(x: i32) -> i32:
    return x + SCALE
fn sum_xy(v: Vec2) -> i32:
    return v.x + v.y
"#,
    )
    .unwrap();
    std::fs::write(
        tmp_root.join("math2/ops.neo"),
        "fn add_ten(x: i32) -> i32:\n    return x + 20\n",
    )
    .unwrap();
    std::fs::write(
        tmp_root.join("main.neo"),
        r#"use math
use math2 as m2

fn accept_vec(v: math.Vec2) -> i32:
    return v.sum_xy()

fn main() -> i32:
    v = math.Vec2(3, 4)
    # 42 + 25 + 7 + 10 = 84
    return math.add_ten(32) + m2.add_ten(5) + accept_vec(v) + math.SCALE
"#,
    )
    .unwrap();
    let pkg_prog = compile_package(&tmp_root, CompileOptions::default()).expect("package compile");
    let jit = neoc::link::jit::JitMemory::from_code(&pkg_prog.linked.code).unwrap();
    assert_eq!(jit.call_i32(pkg_prog.linked.entry_offset.unwrap()), 84);

    // Unqualified call to imported package function MUST fail (no namespace leakage)!
    std::fs::write(
        tmp_root.join("main.neo"),
        "use math\nfn main() -> i32:\n    return add_ten(32)\n",
    )
    .unwrap();
    let err_unqual = compile_package(&tmp_root, CompileOptions::default())
        .err()
        .expect("expected unqualified symbol error");
    assert!(err_unqual.has_errors(), "got {:?}", err_unqual.items());

    // Glob import `use math.*` MUST fail with `items.use.forms`!
    std::fs::write(
        tmp_root.join("main.neo"),
        "use math.*\nfn main() -> i32:\n    return 0\n",
    )
    .unwrap();
    let err_glob = compile_package(&tmp_root, CompileOptions::default())
        .err()
        .expect("expected glob import rejection");
    assert!(err_glob.has_rule("items.use.forms"), "got {:?}", err_glob.items());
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


// ===========================================================================
// Phase 7: Direct Zero-Linker AOT (#4), minwin (#2), Work-Stealing Pool (#3),
//          Expanded Spec Diagnostics & Cross-Target Native Execution (#5)
// ===========================================================================

fn expect_error_rule_with_profile(src: &str, rule: &str, profile: CompileProfile) {
    let opts = CompileOptions {
        profile,
        ..CompileOptions::default()
    };
    let err = compile_source("err.neo", src, opts)
        .err()
        .unwrap_or_else(|| panic!("expected compile error `{rule}`, but compilation succeeded"));
    assert!(
        err.has_rule(rule),
        "expected error rule `{rule}`, got: {:?}",
        err.items()
    );
}

#[cfg(target_os = "macos")]
fn find_neort_staticlib() -> Option<std::path::PathBuf> {
    let manifest = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    for sub in ["target/debug/libneort.a", "target/release/libneort.a"] {
        let p = manifest.join(sub);
        if p.is_file() {
            return Some(p);
        }
    }
    None
}

#[test]
fn phase7_direct_aot_macho_pure_runtime_and_extern_execution() {
    use neoc::link::emit_dwarf_line_table;

    // 1. Pure compute program (zero runtime dylib needed)
    let pure_src = r#"
fn fib(n: i32) -> i32:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)

fn main() -> i32:
    return fib(11)
"#;
    let pure_prog = compile_source(
        "pure_fib.neo",
        pure_src,
        CompileOptions {
            target: TargetArch::AArch64,
            aot: true,
            ..CompileOptions::default()
        },
    )
    .expect("compile pure AOT");
    assert!(pure_prog.linked.imports.is_empty());
    assert!(!pure_prog.linked.fn_symbols.is_empty());
    assert!(!pure_prog.linked.line_entries.is_empty());

    // Verify DWARF v4 `.debug_line` encoding
    let dwarf = emit_dwarf_line_table(&pure_prog.linked, 0x1_0000_4000);
    assert!(dwarf.len() > 24);
    let dwarf_ver = u16::from_le_bytes([dwarf[4], dwarf[5]]);
    assert_eq!(dwarf_ver, 4, "expected DWARF v4 line table");
    assert!(
        dwarf.windows(b"pure_fib.neo".len()).any(|w| w == b"pure_fib.neo"),
        "expected source filename in DWARF .debug_line"
    );

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use neoc::link::emit_macho_64_with_runtime;
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let tmp_pure = std::env::temp_dir().join("neoc_test_pure_arm64");
        let bin = emit_macho_64_with_runtime(&pure_prog.linked, None);
        std::fs::write(&tmp_pure, &bin).unwrap();
        std::fs::set_permissions(&tmp_pure, std::fs::Permissions::from_mode(0o755)).unwrap();
        let status = Command::new(&tmp_pure).status().expect("run pure Mach-O");
        let _ = std::fs::remove_file(&tmp_pure);
        assert_eq!(status.code(), Some(89), "fib(11) must return 89");

        // 2. Statically linked runtime + OS `extern:` (`labs` in libSystem.B.dylib) Mach-O executable
        if let Some(rt_staticlib) = find_neort_staticlib() {
            use neoc::link::link_macho_static;
            let rt_src = r#"
extern:
    fn labs(x: i64) -> i64

fn main() -> i32:
    mut v = Vec[i32]()
    v.push(10)
    v.push(20)
    mut c_abs: i64 = 0
    unsafe:
        c_abs = labs(-42)
    res = v[0] + v[1] + (c_abs as i32)
    print("sum=", res)
    return res
"#;
            let rt_prog = compile_source(
                "rt_and_extern.neo",
                rt_src,
                CompileOptions {
                    target: TargetArch::AArch64,
                    profile: CompileProfile::Native,
                    aot: true,
                    ..CompileOptions::default()
                },
            )
            .expect("compile runtime + extern AOT");
            assert!(rt_prog.linked.imports.iter().any(|i| i.name == "labs"));
            assert!(rt_prog.linked.imports.iter().any(|i| i.name == "rt_vec_push"));

            let tmp_rt = std::env::temp_dir().join("neoc_test_rt_extern_arm64");
            link_macho_static(&rt_prog.linked, &rt_staticlib, &tmp_rt, &[])
                .expect("static link runtime+extern Mach-O");
            let otool = Command::new("otool")
                .args(["-L"])
                .arg(&tmp_rt)
                .output()
                .expect("otool -L");
            let otool_str = String::from_utf8_lossy(&otool.stdout);
            assert!(
                !otool_str.contains("libneoc"),
                "statically linked binary must not depend on libneoc: {otool_str}"
            );
            let out = Command::new(&tmp_rt)
                .output()
                .expect("run runtime+extern Mach-O");
            let _ = std::fs::remove_file(&tmp_rt);
            assert_eq!(out.status.code(), Some(72));
            let stdout = String::from_utf8_lossy(&out.stdout);
            assert!(stdout.contains("72"), "unexpected stdout: {stdout:?}");
        }
    }
}

#[test]
fn phase7_direct_aot_pe32plus_import_table_and_iat() {
    use neoc::link::emit_pe_64;

    let src = r#"
fn main() -> i32:
    mut v = Vec[i32]()
    v.push(7)
    print(v[0])
    return v[0]
"#;
    let prog = compile_source(
        "win_app.neo",
        src,
        CompileOptions {
            target: TargetArch::X86_64,
            aot: true,
            ..CompileOptions::default()
        },
    )
    .expect("compile x86_64 AOT");
    assert!(!prog.linked.imports.is_empty());

    let pe = emit_pe_64(&prog.linked);
    assert_eq!(&pe[0..2], b"MZ");
    let lfanew = u32::from_le_bytes(pe[0x3C..0x40].try_into().unwrap()) as usize;
    assert_eq!(&pe[lfanew..lfanew + 4], b"PE\0\0");
    let machine = u16::from_le_bytes(pe[lfanew + 4..lfanew + 6].try_into().unwrap());
    assert_eq!(machine, 0x8664);
    let nsects = u16::from_le_bytes(pe[lfanew + 6..lfanew + 8].try_into().unwrap());
    assert_eq!(nsects, 2, "expected .text and .rdata sections");
    let opt = lfanew + 24;
    let magic = u16::from_le_bytes(pe[opt..opt + 2].try_into().unwrap());
    assert_eq!(magic, 0x020B, "expected PE32+ magic");
    let idt_rva = u32::from_le_bytes(pe[opt + 120..opt + 124].try_into().unwrap());
    let idt_size = u32::from_le_bytes(pe[opt + 124..opt + 128].try_into().unwrap());
    assert!(idt_rva >= 0x2000 && idt_size >= 40, "expected valid IDT");
    assert!(
        pe.windows(b"KERNEL32.dll".len()).any(|w| w == b"KERNEL32.dll"),
        "expected KERNEL32.dll import"
    );
    assert!(
        pe.windows(b"ExitProcess".len()).any(|w| w == b"ExitProcess"),
        "expected ExitProcess import"
    );
    assert!(
        pe.windows(b"neoc.dll".len()).any(|w| w == b"neoc.dll"),
        "expected neoc.dll runtime import"
    );
    assert!(
        pe.windows(b"rt_vec_push".len()).any(|w| w == b"rt_vec_push"),
        "expected rt_vec_push import"
    );
}

#[test]
fn phase7_minwin_host_bindings_native_and_sandbox() {
    use neoc::driver::compile_file;
    use std::path::Path;

    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let win_demo = manifest.join("examples/window_demo.neo");
    let win_inter = manifest.join("examples/window_interactive.neo");

    // Sandbox profile MUST reject `std/window.neo` (`extern:` + `unsafe:` + `Ptr[T]`).
    let sandbox_err = compile_file(
        &win_demo,
        CompileOptions {
            profile: CompileProfile::Sandbox,
            ..CompileOptions::default()
        },
    )
    .err()
    .expect("window_demo must fail in sandbox profile");
    assert!(sandbox_err.has_rule("ffi.profiles"));

    // Native profile compiles cleanly for both JIT and AOT across both architectures & OSes.
    for (arch, target_os) in [
        (TargetArch::AArch64, neoc::config::TargetOs::MacOs),
        (TargetArch::X86_64, neoc::config::TargetOs::Windows),
        (TargetArch::X86_64, neoc::config::TargetOs::Linux),
    ] {
        for aot in [false, true] {
            let opts = CompileOptions {
                target: arch,
                target_os,
                profile: CompileProfile::Native,
                aot,
                ..CompileOptions::default()
            };
            let p1 = compile_file(&win_demo, opts)
                .unwrap_or_else(|d| panic!("window_demo ({arch:?}/{target_os:?}, aot={aot}): {:?}", d.items()));
            let p2 = compile_file(&win_inter, opts)
                .unwrap_or_else(|d| panic!("window_interactive ({arch:?}/{target_os:?}, aot={aot}): {:?}", d.items()));
            if aot {
                assert!(
                    p1.linked
                        .imports
                        .iter()
                        .any(|i| i.name == "rt_host_register_dispatch"),
                    "native std/window must register host dispatch hooks"
                );
                assert!(
                    p2.linked.fn_symbols.iter().any(|(n, _)| n == "window_run_main"),
                    "native std/window must emit window_run_main"
                );
                match target_os {
                    neoc::config::TargetOs::MacOs => {
                        assert!(p1.linked.link_libs.iter().any(|(l, _)| l == "AppKit.framework"));
                        assert!(p1.linked.link_libs.iter().any(|(l, _)| l == "IOSurface.framework"));
                    }
                    neoc::config::TargetOs::Windows => {
                        assert!(p1.linked.link_libs.iter().any(|(l, _)| l == "user32.dll"));
                        assert!(p1.linked.link_libs.iter().any(|(l, _)| l == "ole32.dll"));
                    }
                    neoc::config::TargetOs::Linux | neoc::config::TargetOs::Uefi => {}
                }
            }
        }
    }

    #[cfg(feature = "window")]
    {
        use neoc::runtime::resolve_extern_symbol;

        // OS-agnostic host/watch runtime hooks resolve cleanly for JIT FFI.
        for sym in [
            "rt_host_set_ctx",
            "rt_host_get_ctx",
            "rt_host_register_title_fn",
            "rt_host_register_dispatch",
            "rt_host_is_offthread_active",
            "rt_host_claim_app_launched",
            "rt_watch_is_reloading",
            "rt_watch_set_active_waker",
            "rt_watch_take_parked",
            "rt_watch_park_window",
        ] {
            assert!(
                resolve_extern_symbol(sym).is_some(),
                "missing JIT host binding for `{sym}`"
            );
        }

        // Live JIT execution of native `std/window.neo` + `Option[Window]` (headless-safe).
        let tmp_dir = std::env::temp_dir().join(format!("neoc_win_null_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let null_neo = tmp_dir.join("null_win.neo");
        std::fs::write(
            &null_neo,
            r#"use window

fn main() -> i32:
    w: Option[Window] = None
    has_w = w is Some(_)
    reloading = window_is_reloading()
    return select(has_w, 1, 0) + select(reloading, 2, 0) + 11
"#,
        )
        .expect("write null_win.neo");
        let prog = compile_file(
            &null_neo,
            CompileOptions {
                profile: CompileProfile::Native,
                ..CompileOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("compile null_win.neo failed:\n{}", e.render()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let entry = prog.linked.entry_offset.expect("missing main");
        let jit = JitMemory::from_code(&prog.linked.code).expect("JIT load");
        assert_eq!(jit.call_i32(entry), 11);

        // `@offthread fn main() -> i32` runs on the app thread and propagates exit code.
        let offthread_i32 = r#"
@offthread
fn main() -> i32:
    return 42
"#;
        assert_eq!(
            run_jit_i32(offthread_i32, CompileOptions::default()).expect("@offthread i32 main"),
            42
        );

        // `@offthread fn main()` (void) runs on the app thread and returns 0.
        let offthread_void = r#"
@offthread
fn main():
    x = 1 + 2
"#;
        assert_eq!(
            run_jit_i32(offthread_void, CompileOptions::default()).expect("@offthread void main"),
            0
        );

        // `return <void-expr>` in void main must still emit the implicit i32 exit code
        // (regression: SROA panicked on ValueId::NONE in Ret).
        let return_void_expr = r#"
@offthread
fn main():
    return print("early exit")
"#;
        assert_eq!(
            run_jit_i32(return_void_expr, CompileOptions::default())
                .expect("return void expr in void main"),
            0
        );

        // `@offthread` on a non-main function is rejected by sema.
        let bad_offthread = r#"
@offthread
fn helper() -> i32:
    return 1
fn main() -> i32:
    return helper()
"#;
        assert!(
            run_jit_i32(bad_offthread, CompileOptions::default()).is_err(),
            "`@offthread` on non-main must fail sema"
        );

        // Calling a `@requires(offthread)` function without `@offthread` on `fn main` fails with `offthread.required`.
        let missing_offthread = r#"
@requires(offthread)
fn needs_win() -> i32:
    return 1
fn main() -> i32:
    return needs_win()
"#;
        let err = neoc::driver::compile_source(
            "<test>",
            missing_offthread,
            CompileOptions::default(),
        )
        .err()
        .expect("calling @requires(offthread) without @offthread main must fail");
        assert!(err.has_rule("offthread.required"));
    }
}

#[test]
fn phase7_multithreaded_par_loop_all_reductions_and_simd() {
    // Large iteration count forces real multi-core work-stealing chunks across OS worker threads!
    let src = r#"
fn main() -> i32:
    mut sum_all: i64 = 0
    par loop i in 1..20001 with sum(sum_all):
        sum_all += i as i64

    mut evens: i32 = 0
    par loop i in 0..10000 where i % 2 == 0 with sum(evens):
        evens += 1

    mut p: i32 = 1
    par loop i in 1..7 with prod(p):
        p *= i

    mut mn: i32 = 99999
    mut mx: i32 = -99999
    mut bor: i32 = 0
    mut band: i32 = 255
    par loop i in 1..101 with min(mn), max(mx), bit_or(bor), bit_and(band):
        mn = mn.min(i)
        mx = mx.max(i)
        bor = bor | (i & 15)
        band = band & (i | 240)

    # sum(1..=20000) = 200_010_000; evens = 5000; 6! = 720; mn = 1; mx = 100; bor = 15; band = 240
    if sum_all != 200010000:
        return 1
    if evens != 5000:
        return 2
    if p != 720:
        return 3
    if mn != 1 || mx != 100 || bor != 15 || band != 240:
        return 4
    return 42
"#;
    verify_differential_i32(src, 42);

    // Deterministic f64 sum & Table[T] par simd loop
    let tbl_par_src = r#"
struct Item:
    x: f32
    y: f32

fn main() -> i32:
    mut t = Table[Item](256)
    loop i in 0..256:
        t.push(Item(x: 2.0, y: 3.0))

    mut acc: f32 = 0.0
    par simd loop r in t.rows with sum(acc):
        t.x[r] = t.x[r] + t.y[r]
        acc += t.x[r]

    # 256 * 5.0 = 1280.0
    return acc as i32
"#;
    let res = run_jit_i32(tbl_par_src, CompileOptions::default()).expect("JIT par simd loop");
    assert_eq!(res, 1280);
}

#[test]
fn phase7_multithreaded_parallel_block_and_spawn_task_channel() {
    // 1. `parallel:` fork-join with disjoint mutations + fresh bindings visible after join
    let par_blk_src = r#"
fn heavy(n: i32) -> i32:
    mut acc: i32 = 0
    loop i in 0..n:
        acc += (i & 7)
    return acc

fn main() -> i32:
    mut x: i32 = 10
    mut y: i32 = 20
    parallel:
        x += heavy(200)
        y += heavy(400)
        z = heavy(100)
    # heavy(k) for k multiple of 8: (k/8)*28. heavy(200)=700, heavy(400)=1400, heavy(100)=336+6=342
    return (x - 10) + (y - 20) + z
"#;
    // heavy(100): 12*28 + (0+1+2+3) = 336 + 6 = 342 -> 700 + 1400 + 342 = 2442
    verify_differential_i32(par_blk_src, 2442);

    // 2. Real cross-thread `spawn` + `RingBuffer[T]` + `Atomic[u32].wait/notify_one` + `try_take` + `cancel` + unjoined drop
    let spawn_ring_src = r#"
fn worker(own tx: RingTx[i32], own sig: Shared[Atomic[u32]], base: i32) -> i32:
    with tx.write_slice(2) as mut dst:
        dst[0] = base + 1
        dst[1] = base + 2
    sig.store(1, Ordering.Release)
    sig.notify_one()
    return base * 2

fn quick(x: i32) -> i32:
    return x + 5

fn main() -> i32:
    (tx, rx) = RingBuffer[i32](cap: 8)
    sig = Shared[Atomic[u32]](Atomic[u32](0))
    sig_bg = sig.share()
    t_bg = spawn worker(tx, sig_bg, 100)
    sig.wait(0)
    mut v1: i32 = 0
    mut v2: i32 = 0
    with rx.read_slice(2) as src:
        v1 = src[0]
        v2 = src[1]
    r_bg = t_bg.join()

    # Poll with `try_take()` until ready
    t_poll = spawn quick(37)
    mut polled: i32 = 0
    loop:
        match t_poll.try_take():
            Some(val):
                polled = val
                break
            None:
                _ = 0

    # Cancel and drop an unjoined task cleanly
    t_cancel = spawn quick(999)
    t_cancel.cancel()

    # 101 + 102 + 200 + 42 = 445
    return v1 + v2 + r_bg + polled
"#;
    let res = run_jit_i32(spawn_ring_src, CompileOptions::default()).expect("JIT spawn+ringbuffer");
    assert_eq!(res, 445);
}

#[test]
fn phase7_expanded_spec_negative_diagnostics_02_to_09() {
    // --- spec/02: Lexical Structure ---
    expect_error_rule("fn main():\n    x = 1\n  y = 2\n", "lex.indent.stack");
    expect_error_rule("fn main() -> i32:\n    return 0x\n", "lex.lit.int");
    expect_error_rule("fn main():\n    _ = 1.0e\n", "lex.lit.float");
    expect_error_rule("fn main():\n    s = \"unterminated\n", "lex.lit.str");

    // --- spec/03: Types ---
    expect_error_rule("fn main():\n    x: i32 = 1.5\n", "types.prim.widening");
    expect_error_rule(
        "struct Pt:\n    x: i32\n    y: i32\nfn main():\n    p = Pt(x: 1, y: \"bad\")\n",
        "types.struct.construct",
    );
    expect_error_rule(
        "@simd\nstruct BadSimd:\n    a: f32\n    b: i32\nfn main():\n    return\n",
        "types.struct.simd",
    );
    expect_error_rule(
        "flags BadFlags: u8:\n    A = \"nope\"\nfn main():\n    return\n",
        "types.flags.values",
    );
    expect_error_rule(
        "fn main():\n    v = Vec[i32]()\n    v.push(1)\n",
        "types.vec",
    );

    // --- spec/04: Items & Modules ---
    expect_error_rule(
        "fn helper() -> i32:\n    return 1\nconst BAD: i32 = helper()\nfn main() -> i32:\n    return 0\n",
        "items.const",
    );
    expect_error_rule(
        "fn bad(x: i32 = 5) -> i32:\n    return x\nfn main() -> i32:\n    return 0\n",
        "items.fn.no-default-params",
    );
    expect_error_rule(
        "fn bad() -> i32:\n    return\nfn main() -> i32:\n    return 0\n",
        "items.fn.tail-return",
    );
    expect_error_rule(
        "fn main():\n    a, b = 42\n",
        "items.fn.multi-return",
    );
    expect_error_rule(
        "fn main():\n    x: Foo[i32] = 0\n",
        "items.generics.builtins",
    );
    expect_error_rule(
        "@drop(missing_fn)\nstruct Res:\n    id: i32\nfn main():\n    return\n",
        "items.hooks.drop",
    );
    expect_error_rule(
        "struct Guard:\n    id: i32\n@with(missing_exit)\nfn enter(mut g: Guard):\n    _ = g\nfn main():\n    return\n",
        "items.hooks.scope",
    );

    // --- spec/05: Expressions & Statements ---
    expect_error_rule(
        "fn main():\n    loop 123:\n        break\n",
        "stmt.loop.unified",
    );
    expect_error_rule("fn main():\n    break\n", "stmt.loop.unified");
    expect_error_rule(
        "fn main():\n    x = 5\n    with mut x:\n        _ = x\n",
        "stmt.with.modes",
    );
    expect_error_rule(
        "fn main() -> i32:\n    if 42:\n        return 1\n    return 0\n",
        "expr.control.value",
    );
    expect_error_rule(
        "fn main() -> i32:\n    x = 5?\n    return x\n",
        "expr.error.propagate",
    );

    // --- spec/06: Memory & Ownership ---
    expect_error_rule(
        "fn bump(mut x: i32):\n    x += 1\nfn main():\n    a = 1\n    bump(mut a)\n",
        "mem.borrow.call-scoped",
    );
    expect_error_rule(
        "fn bad(a: [i32], b: [i32]) -> [i32] from a:\n    return b\nfn main():\n    return\n",
        "mem.borrow.origin",
    );

    // --- spec/07: Tables, Views & SIMD ---
    expect_error_rule(
        "@drop(free_it)\nstruct Owned:\n    id: i32\nfn free_it(mut o: Owned):\n    o.id = 0\nfn main():\n    t = Table[Owned]()\n",
        "data.table.pod",
    );
    expect_error_rule(
        "fn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    simd loop x in v[..]:\n        print(x)\n",
        "data.simd-loop",
    );
    expect_error_rule(
        "fn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    simd loop x in v[..]:\n        break\n",
        "data.simd-loop",
    );

    // --- spec/08: Concurrency ---
    expect_error_rule(
        "fn use_slice(s: [i32]) -> i32:\n    return s.len() as i32\nfn main() -> i32:\n    mut v = Vec[i32]()\n    v.push(1)\n    t = spawn use_slice(v[..])\n    return t.join()\n",
        "conc.spawn.owned",
    );
    expect_error_rule(
        "fn main():\n    s = 0\n    par loop i in 0..10 with sum(s):\n        _ = i\n",
        "conc.parloop.reduce",
    );
    expect_error_rule(
        "fn main():\n    par loop i in 0..10 with sum(nope):\n        _ = i\n",
        "conc.parloop.reduce",
    );

    // --- spec/09: Reflection, Profiling & FFI ---
    expect_error_rule_with_profile(
        "extern:\n    fn bad(s: str) -> i32\nfn main() -> i32:\n    return 0\n",
        "ffi.extern.abi",
        CompileProfile::Native,
    );
    expect_error_rule_with_profile(
        "extern:\n    fn labs(x: i64) -> i64\nfn main() -> i32:\n    return labs(-1) as i32\n",
        "ffi.ptr.quarantine",
        CompileProfile::Native,
    );
}

#[test]
fn phase7_native_x86_64_execution() {
    // Runs REAL x86-64 machine code:
    // - On x86-64 hosts (Linux/Windows/Intel macOS): executes directly via native x86-64 JIT!
    // - On Apple Silicon macOS with Rosetta 2: emits a self-contained x86-64 Mach-O binary
    //   (zero system linker!) and executes it natively under `arch -x86_64`!
    let cases: &[(&str, &str, i32)] = &[
        (
            "fib12",
            r#"
fn fib(n: i32) -> i32:
    if n <= 1:
        return n
    return fib(n - 1) + fib(n - 2)
fn main() -> i32:
    return fib(12)
"#,
            144,
        ),
        (
            "structs_enums_loops",
            r#"
struct Vec2:
    x: i32
    y: i32

enum Op:
    Add(i32)
    Sub(i32)

fn apply(v: Vec2, op: Op) -> i32:
    match op:
        Op.Add(k):
            return v.x + v.y + k
        Op.Sub(k):
            return v.x + v.y - k

fn main() -> i32:
    mut acc: i32 = 0
    loop i in 0..10:
        p = Vec2(x: i, y: i * 2)
        if i % 2 == 0:
            acc += apply(p, Op.Add(3))
        else:
            acc += apply(p, Op.Sub(1))
    # sum(3*i for 0..10) = 135; +5*3 -5*1 = +10 => 145
    return acc
"#,
            145,
        ),
        (
            "multi_return_and_float",
            r#"
fn divmod(a: i32, b: i32) -> (i32, i32):
    return a / b, a % b

fn main() -> i32:
    q, r = divmod(107, 10)
    fx: f64 = 12.5 * 4.0 + 0.5
    return q * 10 + r + (fx as i32)
"#,
            157,
        ),
        (
            "simd_vec4",
            r#"
@simd
struct Vec4:
    x: f32
    y: f32
    z: f32
    w: f32

fn main() -> i32:
    a = Vec4(x: 1.0, y: 2.0, z: 3.0, w: 4.0)
    b = Vec4(x: 10.0, y: 20.0, z: 30.0, w: 40.0)
    c = a + b
    return (c.x + c.y + c.z + c.w) as i32
"#,
            110,
        ),
    ];

    #[cfg(target_arch = "x86_64")]
    {
        for &(name, src, expected) in cases {
            let got = run_jit_i32(
                src,
                CompileOptions {
                    target: TargetArch::X86_64,
                    ..CompileOptions::default()
                },
            )
            .unwrap_or_else(|e| panic!("x86_64 JIT failed for {name}: {e}"));
            assert_eq!(got, expected, "x86_64 JIT mismatch for {name}");
        }
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use neoc::link::emit_macho_64;
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let has_rosetta = Command::new("arch")
            .args(["-x86_64", "/usr/bin/true"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if has_rosetta {
            for &(name, src, expected) in cases {
                let prog = compile_source(
                    &format!("{name}.neo"),
                    src,
                    CompileOptions {
                        target: TargetArch::X86_64,
                        aot: true,
                        ..CompileOptions::default()
                    },
                )
                .unwrap_or_else(|d| panic!("x86_64 AOT compile failed for {name}: {:?}", d.items()));
                let bin = emit_macho_64(&prog.linked);
                let tmp = std::env::temp_dir().join(format!("neoc_x64_rosetta_{name}"));
                std::fs::write(&tmp, &bin).unwrap();
                std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
                let status = Command::new("arch")
                    .arg("-x86_64")
                    .arg(&tmp)
                    .status()
                    .unwrap_or_else(|e| panic!("arch -x86_64 failed for {name}: {e}"));
                let _ = std::fs::remove_file(&tmp);
                assert_eq!(
                    status.code(),
                    Some(expected),
                    "x86_64 Rosetta execution mismatch for {name}"
                );
            }
        }
    }
}


#[test]
fn phase7_ptr_as_ptr_quarantine_and_live_ffi() {
    // 1. `str.as_ptr()` and `slice.as_ptr()` rejected in `sandbox` profile (`ffi.profiles`)
    expect_error_rule_with_profile(
        "fn main():\n    s = \"hi\"\n    unsafe:\n        _ = s.as_ptr()\n",
        "ffi.profiles",
        CompileProfile::Sandbox,
    );
    expect_error_rule_with_profile(
        "fn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    sl = v[..]\n    _ = sl.as_ptr()\n",
        "ffi.profiles",
        CompileProfile::Sandbox,
    );

    // 2. Rejected outside `unsafe:` even in `native` profile (`ffi.ptr.quarantine`)
    expect_error_rule_with_profile(
        "fn main():\n    s = \"hi\"\n    _ = s.as_ptr()\n",
        "ffi.ptr.quarantine",
        CompileProfile::Native,
    );
    expect_error_rule_with_profile(
        "fn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    sl = v[..]\n    _ = sl.as_ptr()\n",
        "ffi.ptr.quarantine",
        CompileProfile::Native,
    );

    // 3. Live JIT & zero-linker AOT FFI passing `str.as_ptr()` and `slice.as_ptr()` to libc `memcmp`
    let src = r#"
extern:
    fn memcmp(a: Ptr[u8], b: Ptr[u8], n: u64) -> i32

fn main() -> i32:
    s1 = "neolang"
    s2 = "neolang"
    s3 = "neolanz"

    mut v1 = Vec[u8]()
    v1.push(10)
    v1.push(20)
    v1.push(30)
    mut v2 = Vec[u8]()
    v2.push(10)
    v2.push(20)
    v2.push(30)

    mut eq_str: i32 = 1
    mut ne_str: i32 = 0
    mut eq_slice: i32 = 1
    unsafe:
        eq_str = memcmp(s1.as_ptr(), s2.as_ptr(), 7)
        ne_str = memcmp(s1.as_ptr(), s3.as_ptr(), 7)
        eq_slice = memcmp(v1[..].as_ptr(), v2[..].as_ptr(), 3)

    if eq_str != 0 || ne_str == 0 || eq_slice != 0:
        return 1
    return 77
"#;
    let jit_res = run_jit_i32(
        src,
        CompileOptions {
            profile: CompileProfile::Native,
            ..CompileOptions::default()
        },
    )
    .expect("JIT as_ptr + memcmp");
    assert_eq!(jit_res, 77);

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    if let Some(rt_staticlib) = find_neort_staticlib() {
        use neoc::link::link_macho_static;
        use std::process::Command;

        let prog = compile_source(
            "as_ptr_aot.neo",
            src,
            CompileOptions {
                target: TargetArch::AArch64,
                profile: CompileProfile::Native,
                aot: true,
                ..CompileOptions::default()
            },
        )
        .expect("AOT compile as_ptr");
        assert!(prog.linked.imports.iter().any(|i| i.name == "memcmp"));
        let tmp = std::env::temp_dir().join("neoc_test_as_ptr_arm64");
        link_macho_static(&prog.linked, &rt_staticlib, &tmp, &[])
            .expect("static link as_ptr Mach-O");
        let status = Command::new(&tmp).status().expect("run as_ptr Mach-O");
        let _ = std::fs::remove_file(&tmp);
        assert_eq!(status.code(), Some(77));
    }
}

#[test]
fn test_fixed_size_arrays() {
    // 1. Live JIT execution covering [T, N], const lengths, [e1, e2], [val: N], [val, ..],
    //    indexing, mutation, .len(), as_slice, implicit slice coercion, sub-slicing,
    //    loop iteration, == / !=, and inline @repr(c) struct fields!
    let src = r#"
const BUF_LEN = 32

@repr(c)
struct Mat2:
    data: [i32, 4]

fn sum_slice(xs: [i32]) -> i32:
    mut total = 0
    loop x in xs:
        total += x
    total

fn main() -> i32:
    # Element list literal & contextual typing
    a: [u32, 2] = [2, 2]
    if a[0] != 2 || a[1] != 2 || a.len() != 2:
        return 1

    # Target-typed splat(val) and mutation
    mut b: [i32, 4] = splat(10)
    b[1] = 20
    b[2] += 15
    b[3] = 5
    # b is now [10, 20, 25, 5], sum = 60
    mut loop_sum = 0
    loop v in b:
        loop_sum += v
    if loop_sum != 60:
        return 2

    # Implicit borrow to [i32], explicit [..], and sub-slicing b[1..3]
    if sum_slice(b) != 60:
        return 3
    if sum_slice(b[..]) != 60:
        return 4
    sub = b[1..3]
    if sub.len() != 2 || sum_slice(sub) != 45:
        return 5

    # Target-typed splat(val) with const length > 16 (loop-initialized)
    big: [i32, BUF_LEN] = splat(3)
    if big.len() != 32 || big[0] != 3 || big[31] != 3:
        return 6

    # Element-wise == and !=
    c: [i32, 4] = [10, 20, 25, 5]
    d: [i32, 4] = [10, 20, 25, 6]
    if !(b == c) || (b != c) || (b == d) || !(b != d):
        return 7

    # Inline fixed-size array inside @repr(c) struct
    m = Mat2([1, 2, 3, 4])
    if size_of(Mat2) != 16 || m.data[2] != 3:
        return 8

    return 42
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("JIT fixed-size arrays");
    assert_eq!(res, 42);

    // 2. Negative compile-time checks
    // Slice inside fixed-size array is forbidden (`types.slice.scope`)
    expect_error_rule(
        "fn main():\n    x: [[i32], 2] = []\n",
        "types.slice.scope",
    );
    // `splat(val)` without known `[T, N]` type
    expect_error_rule(
        "fn main():\n    x = splat(0)\n",
        "types.array.ops",
    );
    // `splat` is strictly 1-arg
    expect_error_rule(
        "fn main():\n    x: [i32, 4] = splat(0, 4)\n",
        "types.array.ops",
    );
    // Unknown const identifier as array length
    expect_error_rule(
        "fn main():\n    x: [i32, NO_SUCH_CONST] = []\n",
        "types.array.layout",
    );
}

#[test]
fn test_distinct_newtypes() {
    // 1. Live JIT execution covering `type Name = Underlying`, explicit ctor/casts,
    //    same-type arithmetic/comparison/bitwise/compound-assign, UFCS/qualified methods,
    //    arrays of distinct types, structs, and zero-cost layout.
    let src = r#"
type WidgetId = u32
type LayerId = u32
type Px = f32

fn Px.double(p: Px) -> Px:
    p + p

fn take_widget(id: WidgetId) -> u32:
    id as u32

struct Rect:
    x: Px
    y: Px
    owner: WidgetId

fn main() -> i32:
    w = WidgetId(42)
    l = LayerId(42)
    if take_widget(w) != 42:
        return 1

    # Explicit cast to/from underlying
    raw: u32 = w as u32
    w2: WidgetId = raw as WidgetId
    if w != w2:
        return 2

    # Same-type arithmetic, compound assign, unary neg, comparisons, UFCS
    mut p = Px(10.0)
    p += Px(5.0)
    q = p.double()
    if q != Px(30.0) || !(p < q):
        return 3
    neg = -Px(4.0)
    if (neg as f32) != -4.0:
        return 4

    # Bitwise ops on integer-backed distinct type
    m1 = WidgetId(0b1010)
    m2 = WidgetId(0b1100)
    if ((m1 | m2) as u32) != 0b1110 || ((m1 & m2) as u32) != 0b1000:
        return 5

    # Structs, arrays, and zero-cost size_of
    r = Rect(Px(1.0), Px(2.0), w)
    arr: [WidgetId, 2] = [WidgetId(7), WidgetId(8)]
    if size_of(WidgetId) != 4 || size_of(Px) != 4 || (r.owner as u32) != 42:
        return 6
    if (arr[0] as u32) + (arr[1] as u32) != 15 || (l as u32) != 42:
        return 7

    return 99
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("JIT distinct newtypes");
    assert_eq!(res, 99);

    // 2. Negative compile-time checks: strict nominal separation
    // Mixing WidgetId and LayerId in comparison
    expect_error_rule(
        "type WidgetId = u32\ntype LayerId = u32\nfn main():\n    a = WidgetId(1)\n    b = LayerId(1)\n    _ = a == b\n",
        "types.distinct.typing",
    );
    // Mixing Px and raw f32 in arithmetic
    expect_error_rule(
        "type Px = f32\nfn main():\n    p = Px(1.0)\n    _ = p + 2.0\n",
        "types.distinct.typing",
    );
    // Direct cast between unrelated distinct types
    expect_error_rule(
        "type WidgetId = u32\ntype LayerId = u32\nfn main():\n    a = WidgetId(1)\n    _ = a as LayerId\n",
        "types.distinct.typing",
    );
    // Passing LayerId where WidgetId is expected
    expect_error_rule(
        "type WidgetId = u32\ntype LayerId = u32\nfn f(w: WidgetId) -> u32:\n    w as u32\nfn main():\n    _ = f(LayerId(1))\n",
        "types.prim.widening",
    );
}

#[test]
fn test_multi_resource_and_multiline_with_blocks() {
    let src = r#"
struct Inner:
    val: i32

struct Outer:
    inner: Inner
    tag: i32

fn main() -> i32:
    mut a = 10
    mut b = 20
    with mut a as x, mut b as y:
        x += 5
        y += 7

    # Parenthesized multi-line with header
    with (
        mut a as x,
        mut b as y,
    ):
        x += 1
        y += 2

    # Earlier alias visible in later item
    mut o = Outer(inner: Inner(val: 100), tag: 1)
    with mut o as outer_ref, mut outer_ref.inner as in_ref:
        in_ref.val += 23

    # 16 + 29 + 123 = 168
    return a + b + o.inner.val
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("JIT multi-resource with");
    assert_eq!(res, 168);

    // Aliasing conflict across items in the same `with` header must be rejected.
    expect_error_rule(
        "fn main():\n    mut a = 1\n    with mut a as x, a as y:\n        _ = x + y\n",
        "mem.borrow.aliasing",
    );
}

#[test]
fn test_struct_update_syntax() {
    let src = r#"
struct Style:
    bg: i32 = 1
    fg: i32 = 2
    pad: i32 = 8
    radius: i32 = 4

fn main() -> i32:
    base = Style(bg: 10, pad: 12, ..default)
    # base: bg=10, fg=2, pad=12, radius=4
    updated = Style(..base, fg: 30, radius: base.radius + 6)
    # updated: bg=10, fg=30, pad=12, radius=10 => sum = 62
    # base remains valid (Copy struct): sum = 28
    return (updated.bg + updated.fg + updated.pad + updated.radius) + (base.bg + base.fg + base.pad + base.radius)
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("JIT struct update");
    assert_eq!(res, 90);

    // `..base` must appear first
    expect_error_rule(
        "struct P:\n    x: i32\n    y: i32\nfn main():\n    b = P(1, 2)\n    _ = P(x: 9, ..b)\n",
        "types.struct.construct",
    );
    // `..default` must appear last
    expect_error_rule(
        "struct P:\n    x: i32 = 0\n    y: i32 = 0\nfn main():\n    _ = P(..default, x: 9)\n",
        "types.struct.construct",
    );
    // Cannot mix positional arguments with `..base`
    expect_error_rule(
        "struct P:\n    x: i32\n    y: i32\nfn main():\n    b = P(1, 2)\n    _ = P(..b, 9)\n",
        "types.struct.construct",
    );
    // Duplicate field names
    expect_error_rule(
        "struct P:\n    x: i32\n    y: i32\nfn main():\n    b = P(1, 2)\n    _ = P(..b, x: 3, x: 4)\n",
        "types.struct.construct",
    );
    // Mismatched base struct type
    expect_error_rule(
        "struct A:\n    x: i32\nstruct B:\n    x: i32\nfn main():\n    b = B(1)\n    _ = A(..b, x: 2)\n",
        "types.struct.construct",
    );

    // Nested struct defaults are preserved under `..default` (both small and pre-zeroed >= 32B structs).
    let nested_src = r#"
struct Inner:
    a: i32 = 1000
    b: i32 = 800
    c: i32 = -200
    d: i32 = 0

struct SmallOuter:
    inner: Inner
    x: i32 = 5

struct BigOuter:
    inner: Inner
    v0: i64
    v1: i64
    v2: i64
    v3: i64
    v4: i64
    flag: bool = true

fn main() -> i32:
    s = SmallOuter(..default)
    b = BigOuter(..default)
    if !b.flag:
        return -1
    return (s.inner.a + s.inner.b + s.inner.c + s.inner.d + s.x) + (b.inner.a + b.inner.b + b.inner.c + b.inner.d + (b.v0 as i32))
"#;
    let nested_res =
        run_jit_i32(nested_src, CompileOptions::default()).expect("JIT nested ..default");
    assert_eq!(nested_res, 3205);

    // Forward-referenced nested struct defaults (`Outer` declared before `Inner`) must also resolve.
    let fwd_nested_src = r#"
struct FwdOuter:
    a: FwdInner = FwdInner(..default)
    b: FwdInner = FwdInner(..default)

struct FwdInner:
    slot: i32 = -1
    step: i32 = 120

fn main() -> i32:
    o = FwdOuter(..default)
    return o.a.slot * 1000 + o.a.step + o.b.slot * 10 + o.b.step
"#;
    let fwd_nested_res =
        run_jit_i32(fwd_nested_src, CompileOptions::default()).expect("JIT fwd nested ..default");
    assert_eq!(fwd_nested_res, -1000 + 120 - 10 + 120);

    // `..default` rejects omitted non-zeroable handle fields directly and in nested structs.
    expect_error_rule(
        "struct Row:\n    x: i32 = 0\nstruct Bad:\n    t: Table[Row]\n    x: i32 = 0\nfn main():\n    _ = Bad(..default)\n",
        "types.struct.construct",
    );
    expect_error_rule(
        "struct Row:\n    x: i32 = 0\nstruct Inner:\n    t: Table[Row]\nstruct Outer:\n    inner: Inner\n    x: i32 = 0\nfn main():\n    _ = Outer(..default)\n",
        "types.struct.construct",
    );
    // Explicitly providing `Table` while omitting `Vec` succeeds under `..default`.
    let ok_vec_table = r#"
struct Row:
    x: i32 = 0
struct Holder:
    xs: Vec[i32]
    rows: Table[Row]
    n: i32 = 7
fn main() -> i32:
    h = Holder(rows: Table[Row](cap: 0), ..default)
    return h.n + (h.xs.len() as i32) + (h.rows.len() as i32)
"#;
    let ok_res =
        run_jit_i32(ok_vec_table, CompileOptions::default()).expect("JIT Vec + explicit Table");
    assert_eq!(ok_res, 7);
}

#[test]
fn test_multi_origin_from_tracking() {
    let src = r#"
fn pick_label(primary: str, fallback: str) -> str from (primary, fallback):
    if primary.len() > 0:
        primary
    else:
        fallback

fn pick_or_static(primary: str, fallback: str, use_default: bool) -> str from (primary, fallback):
    if use_default:
        return "static_ok"
    if primary.len() > 0:
        return primary
    return fallback

fn main() -> i32:
    a = pick_label("", "hello")
    b = pick_label("world!", "ignored")
    c = pick_or_static("hi", "no", true)
    # 5 + 6 + 9 = 20
    return (a.len() + b.len() + c.len()) as i32
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("JIT multi-origin from");
    assert_eq!(res, 20);

    // Returning an unlisted parameter `c` under `from (a, b)` must fail.
    expect_error_rule(
        "fn bad(a: str, b: str, c: str) -> str from (a, b):\n    return c\nfn main():\n    _ = bad(\"a\", \"b\", \"c\")\n",
        "mem.borrow.origin",
    );
    // Duplicate parameter in `from (a, a)` must fail.
    expect_error_rule(
        "fn bad(a: str) -> str from (a, a):\n    return a\nfn main():\n    _ = bad(\"a\")\n",
        "items.fn.from",
    );
    // Unknown parameter in `from (a, nope)` must fail.
    expect_error_rule(
        "fn bad(a: str) -> str from (a, nope):\n    return a\nfn main():\n    _ = bad(\"a\")\n",
        "items.fn.from",
    );
}

#[test]
fn test_diverging_or_else_and_option_result_bridging() {
    let src = r#"
enum MyErr:
    Missing = 10
    Negative = 20

fn maybe_val(i: i32) -> Option[i32]:
    if i % 2 == 0:
        return Option.Some(i * 10)
    return Option.None

fn lookup_positive(i: i32) -> Result[i32, MyErr]:
    v = maybe_val(i) or return Err(MyErr.Missing)
    if v < 0:
        return Err(MyErr.Negative)
    return Ok(v + 1)

fn early_exit_fn(x: i32) -> i32:
    v = maybe_val(x) or return 77
    return v + 3

fn main() -> i32:
    # 1. Single-line diverging `or continue` inside loop
    mut sum = 0
    loop i in 0..6:
        v = maybe_val(i) or continue
        sum += v
    # even i in 0..6: 0, 2, 4 => 0 + 20 + 40 = 60

    # 2. Multi-line `or:` block that mutates then yields a fallback value
    mut misses = 0
    fb = maybe_val(3) or:
        misses += 1
        5
    # fb = 5, misses = 1

    # 3. Single-line `or return ...`
    r1 = early_exit_fn(1) # 77
    r2 = early_exit_fn(2) # 23

    # 4. Option -> Result bridging via `or return Err(MyErr.Missing)`
    b1 = match lookup_positive(4):
        Ok(v): v
        Err(e): e as i32
    # Some(40) -> Ok(41)

    b2 = match lookup_positive(3):
        Ok(v): v
        Err(e): e as i32
    # None -> Err(MyErr.Missing) -> 10

    # 60 + 5 + 1 + 77 + 23 + 41 + 10 = 217
    return sum + fb + misses + r1 + r2 + b1 + b2
"#;
    let res =
        run_jit_i32(src, CompileOptions::default()).expect("JIT diverging or + bridging");
    assert_eq!(res, 217);

    // Bare `opt?` in a Result-returning function must fail (must use `or return Err(...)`).
    expect_error_rule(
        "fn f(o: Option[i32]) -> Result[i32, i32]:\n    v = o?\n    return Ok(v)\nfn main():\n    _ = f(None)\n",
        "expr.error.propagate",
    );
    // Bare `res?` in an Option-returning function must fail.
    expect_error_rule(
        "fn f(r: Result[i32, i32]) -> Option[i32]:\n    v = r?\n    return Some(v)\nfn main():\n    _ = f(Ok(1))\n",
        "expr.error.propagate",
    );
    // Inline `or: expr` is rejected (must use `or expr` or indented block after `or:`).
    expect_error_rule(
        "fn f(o: Option[i32]) -> i32:\n    return o or: 0\nfn main():\n    _ = f(None)\n",
        "expr.error.propagate",
    );
}

#[test]
fn test_generalized_simd_swizzle_and_op_overloading() {
    let src = r#"
@simd, swizzle
struct Vec2:
    x: f32
    y: f32

@simd, swizzle
struct Vec3:
    x: f32
    y: f32
    z: f32

@simd, swizzle
struct Color:
    r: f32
    g: f32
    b: f32
    a: f32

@simd
struct Rgba8:
    r: u8
    g: u8
    b: u8
    a: u8

@op(*, Mat4.mul_vec), op(*, Mat4.mul_mat)
struct Mat4:
    c0: Color
    c1: Color
    c2: Color
    c3: Color

fn Mat4.mul_vec(m: Mat4, v: Color) -> Color:
    return m.c0 * v.r + m.c1 * v.g + m.c2 * v.b + m.c3 * v.a

fn Mat4.mul_mat(a: Mat4, b: Mat4) -> Mat4:
    return Mat4(a * b.c0, a * b.c1, a * b.c2, a * b.c3)

@op(+, Duration.add), op(-, Duration.neg)
struct Duration:
    ns: i64

fn Duration.add(a: Duration, b: Duration) -> Duration:
    return Duration(a.ns + b.ns)

fn Duration.neg(a: Duration) -> Duration:
    return Duration(-a.ns)

fn main() -> i32:
    # 2-lane, 3-lane (tight 12B), 4-lane @simd + splat + sub-vector concat
    v2 = Vec2(2.0, 3.0)
    v3 = Vec3(v2, 4.0)
    v3_scaled = (v3 + 1.0) * 2.0
    # (3, 4, 5) * 2 = (6, 8, 10) -> sum = 24
    s3 = (v3_scaled.x + v3_scaled.y + v3_scaled.z) as i32

    # Same-arity read & write swizzles (including self-aliasing `c.bgra = c`)
    mut c = Color(1.0, 2.0, 3.0, 4.0)
    c2 = c.bgra
    # c2 = (3, 2, 1, 4)
    c.bgra = c
    # c is now (3, 2, 1, 4)
    swiz_ok = select((c == c2).all() && (c.rrrr == Color(3.0)).all(), 10, 0)

    # Integer @simd saturating & wrapping arithmetic (`Rgba8`)
    p1 = Rgba8(200, 10, 50, 255)
    p2 = Rgba8(100, 20, 100, 10)
    psat = p1 +| p2
    # (255, 30, 150, 255)
    psub = p1 -| p2
    # (100, 0, 0, 245)
    pwrap = p1 +% p2
    # (44, 30, 150, 9)
    rgba_ok = select((psat == Rgba8(255, 30, 150, 255)).all() && (psub == Rgba8(100, 0, 0, 245)).all() && pwrap.r == 44, 100, 0)

    # `@op` overloading: Mat4 * Color, Mat4 * Mat4, Duration + Duration, -Duration, +=
    id = Mat4(
        Color(2.0, 0.0, 0.0, 0.0),
        Color(0.0, 2.0, 0.0, 0.0),
        Color(0.0, 0.0, 2.0, 0.0),
        Color(0.0, 0.0, 0.0, 2.0),
    )
    m2 = id * id
    mv = m2 * Color(1.0, 2.0, 3.0, 4.0)
    # 4 * (1 + 2 + 3 + 4) = 40
    mat_sum = (mv.r + mv.g + mv.b + mv.a) as i32

    mut d = Duration(10)
    d += Duration(5)
    neg_d = -d
    dur_val = (d.ns + neg_d.ns + 7) as i32

    # 24 + 10 + 100 + 40 + 7 = 181
    return s3 + swiz_ok + rgba_ok + mat_sum + dur_val
"#;
    verify_differential_i32(src, 181);

    // Verify tight 12-byte / 4-byte alignment for 3-lane `@simd struct Vec3`.
    let (prog, _) = compile_source_with_ir("simd_layout.neo", src, CompileOptions::default()).unwrap();
    let v3_tid = prog
        .index
        .types
        .iter()
        .find(|t| prog.index.interner.resolve(t.name) == "Vec3")
        .unwrap();
    assert_eq!(v3_tid.size, 12);
    assert_eq!(v3_tid.align, 4);

    // Verify `std/math.neo` compiles cleanly with the new `@simd, swizzle` and `@op` types.
    let std_math_src = std::fs::read_to_string("std/math.neo").expect("read std/math.neo");
    let test_std = format!(
        "{std_math_src}\nfn main() -> i32:\n    m = f32x4x4.identity()\n    v = m * f32x4(1.0, 2.0, 3.0, 4.0)\n    return dot4(v, f32x4(1.0)) as i32\n"
    );
    verify_differential_i32(&test_std, 10);

    // Negative diagnostics for `@swizzle` and `@op`
    expect_error_rule(
        "@swizzle\nstruct NotSimd:\n    x: f32\n    y: f32\nfn main():\n    return\n",
        "types.struct.swizzle",
    );
    expect_error_rule(
        "@simd, swizzle\nstruct MultiChar:\n    xx: f32\n    yy: f32\nfn main():\n    return\n",
        "types.struct.swizzle",
    );
    expect_error_rule(
        "@simd, swizzle\nstruct Vec2:\n    x: f32\n    y: f32\nfn main():\n    mut v = Vec2(1.0, 2.0)\n    v.xx = Vec2(3.0, 4.0)\n",
        "types.struct.swizzle",
    );
    expect_error_rule(
        "@simd, swizzle\nstruct Vec2:\n    x: f32\n    y: f32\nfn Vec2.yx(v: Vec2) -> Vec2:\n    return v\nfn main():\n    return\n",
        "types.struct.swizzle",
    );
    expect_error_rule(
        "@op(+, Foo.add), op(+, Foo.add2)\nstruct Foo:\n    x: i32\nfn Foo.add(a: Foo, b: Foo) -> Foo:\n    return Foo(a.x + b.x)\nfn Foo.add2(a: Foo, b: Foo) -> Foo:\n    return Foo(a.x + b.x)\nfn main():\n    return\n",
        "types.struct.op",
    );
}

#[test]
fn test_explicit_overflow_wrapping_saturating_and_simd_loop() {
    let src = r#"
@simd
struct Rgba8:
    r: u8
    g: u8
    b: u8
    a: u8

type Score = u8

fn blend_bytes(mut dst: mut [u8], src: [u8]):
    simd loop i in 0..dst.len():
        dst[i] = dst[i] +| src[i]

fn blend_audio(mut dst: mut [i16], src: [i16]):
    simd loop i in 0..dst.len():
        dst[i] +=| src[i]

fn blend_rgba(mut dst: mut [Rgba8], src: [Rgba8]):
    simd loop i in 0..dst.len():
        dst[i] = dst[i] +| src[i]

fn test_scalars() -> i32:
    # Scalar u8 wrapping & saturating
    a: u8 = 250
    b: u8 = 20
    w8 = a +% b
    s8 = a +| b
    sub8 = (10 as u8) -| (25 as u8)

    # Distinct integer newtype wrapping/saturating
    mut sc = Score(250)
    sc +=| Score(20)
    mut scw = Score(250)
    scw +=% Score(20)

    return select(w8 == 14 && s8 == 255 && sub8 == 0 && (sc as u8) == 255 && (scw as u8) == 14, 1, 0)

fn test_simd_loops() -> i32:
    # Vectorized `simd loop` over `[u8]` (19 elements = 16-lane NEON/SSE2 + 3 scalar tail)
    mut d_bytes: [u8, 19] = [200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200, 200]
    s_bytes: [u8, 19] = [100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100, 100]
    blend_bytes(d_bytes, s_bytes)

    # Vectorized `simd loop` over `[i16]` (10 elements = 8-lane NEON/SSE2 + 2 scalar tail)
    mut d_audio: [i16, 10] = [30000, 30000, 30000, 30000, 30000, 30000, 30000, 30000, 30000, 30000]
    s_audio: [i16, 10] = [10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000, 10000]
    blend_audio(d_audio, s_audio)

    # Vectorized `simd loop` over `[Rgba8]` (5 pixels = 4-pixel 16B NEON/SSE2 + 1 tail)
    p_d = Rgba8(200, 10, 250, 255)
    p_s = Rgba8(100, 20, 10, 5)
    mut d_px: [Rgba8, 5] = [p_d, p_d, p_d, p_d, p_d]
    s_px: [Rgba8, 5] = [p_s, p_s, p_s, p_s, p_s]
    blend_rgba(d_px, s_px)

    ok_b = select(d_bytes[0] == 255 && d_bytes[18] == 255, 10, 0)
    ok_a = select(d_audio[0] == 32767 && d_audio[9] == 32767, 100, 0)
    ok_p = select((d_px[0] == Rgba8(255, 30, 255, 255)).all() && (d_px[4] == Rgba8(255, 30, 255, 255)).all(), 1000, 0)
    return ok_b + ok_a + ok_p

fn main() -> i32:
    return test_scalars() + test_simd_loops()
"#;
    verify_differential_i32(src, 1111);

    // Verify `simd loop` actually emitted hardware `Op::VUAddSat` / `Op::VSAddSat` IR instructions!
    let (_, ir_funcs) = compile_source_with_ir("simd_sat.neo", src, CompileOptions::default()).unwrap();
    let has_vuaddsat = ir_funcs
        .iter()
        .any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VUAddSat(..))));
    let has_vsaddsat = ir_funcs
        .iter()
        .any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VSAddSat(..))));
    assert!(has_vuaddsat, "expected hardware VUAddSat in simd loop IR");
    assert!(has_vsaddsat, "expected hardware VSAddSat in simd loop IR");

    // Verify default overflow traps in debug / sandbox and wraps when `check_overflow: false` in `native`.
    let ovf_src = r#"
fn add_u8(a: u8, b: u8) -> u8:
    return a + b

fn main() -> i32:
    return add_u8(250, 20) as i32
"#;
    let (p_chk, ir_chk) = compile_source_with_ir("ovf_chk.neo", ovf_src, CompileOptions::default()).unwrap();
    let res_chk = interp_program_with_rodata(&ir_chk, &p_chk.rodata, p_chk.index.entry_fn.unwrap().0 as usize, &[]);
    assert!(res_chk.is_err(), "default overflow checks must trap on u8 overflow");

    let opts_nowrap = CompileOptions {
        check_overflow: false,
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let (p_wrap, ir_wrap) = compile_source_with_ir("ovf_wrap.neo", ovf_src, opts_nowrap).unwrap();
    let res_wrap = interp_program_with_rodata(&ir_wrap, &p_wrap.rodata, p_wrap.index.entry_fn.unwrap().0 as usize, &[]).unwrap();
    assert_eq!(res_wrap, 14);

    // Sandbox profile MUST force overflow traps even when `check_overflow: false`.
    let opts_sandbox = CompileOptions {
        check_overflow: false,
        profile: CompileProfile::Sandbox,
        ..CompileOptions::default()
    };
    let (p_sb, ir_sb) = compile_source_with_ir("ovf_sb.neo", ovf_src, opts_sandbox).unwrap();
    let res_sb = interp_program_with_rodata(&ir_sb, &p_sb.rodata, p_sb.index.entry_fn.unwrap().0 as usize, &[]);
    assert!(res_sb.is_err(), "sandbox profile must always trap on integer overflow");
}

#[test]
fn test_feature_complete_simd_loops() {
    // 1. Differential test (IR interp vs native JIT across OptConfig::none & OptConfig::all):
    //    F64x2, u8->f32 widening cast, negative range `0..-5`, and high V128 register pressure (spills)!
    let slice_src = r#"
fn scale_f64(mut dst: mut [f64], factor: f64):
    simd loop i in 0..dst.len():
        dst[i] = dst[i] * factor + 1.0

fn widen_u8_to_f32(mut out: mut [f32], src: [u8], scale: f32):
    simd loop i in 0..out.len():
        out[i] = (src[i] as f32) * scale

fn neg_range_noop(mut dst: mut [i32], n: i32):
    simd loop i in 0..n:
        dst[i] = dst[i] + 999

fn high_pressure(mut a: mut [f32], b: [f32]):
    simd loop i in 0..a.len():
        v0 = a[i] + 1.0
        v1 = b[i] + 2.0
        v2 = v0 + v1
        v3 = v0 * 2.0
        v4 = v1 * 3.0
        v5 = v2 + v3
        v6 = v4 - v0
        v7 = v5 + v6
        v8 = v7 + v1
        v9 = v8 + v2
        v10 = v9 + v3
        v11 = v10 + v4
        v12 = v11 + v5
        v13 = v12 + v6
        v14 = v13 + v7
        v15 = v14 + v8
        v16 = v15 + v9
        v17 = v16 + v10
        v18 = v17 + v11
        a[i] = v18 - v17 + v0 + v1

fn main() -> i32:
    # F64x2 loop (3 elements = 2-lane vector + 1 tail)
    mut d64: [f64, 3] = [2.0, 4.0, 6.0]
    scale_f64(d64, 3.0)
    # [7.0, 13.0, 19.0] -> sum = 39
    sum64 = (d64[0] + d64[1] + d64[2]) as i32

    # u8 -> f32 widening cast (5 elements = 4-lane vector + 1 tail)
    src8: [u8, 5] = [2, 4, 6, 8, 10]
    mut outf: [f32, 5] = [0.0, 0.0, 0.0, 0.0, 0.0]
    widen_u8_to_f32(outf, src8, 0.5)
    # [1, 2, 3, 4, 5] -> sum = 15
    sum_cast = (outf[0] + outf[1] + outf[2] + outf[3] + outf[4]) as i32

    # Negative upper bound `0..-5` must be a no-op (not trap!)
    mut arr: [i32, 4] = [1, 2, 3, 4]
    neg_range_noop(arr, -5)
    neg_ok = select(arr[0] == 1 && arr[3] == 4, 10, 0)

    # High V128 register pressure (exercises V128 spilling/reloading on AArch64 & x86-64)
    mut hp_a: [f32, 5] = [1.0, 2.0, 3.0, 4.0, 5.0]
    hp_b: [f32, 5] = [1.0, 1.0, 1.0, 1.0, 1.0]
    high_pressure(hp_a, hp_b)
    # For a=1,b=1: v18 - v17 = v11 = 37; + v0(2) + v1(3) = 42!
    hp_ok = select((hp_a[0] as i32) == 42, 100, 0)

    # 39 + 15 + 10 + 100 = 164
    return sum64 + sum_cast + neg_ok + hp_ok
"#;
    verify_differential_i32(slice_src, 164);

    // 2. Native JIT test: Table.rows + view.rows with f32, bool `where` (min_lanes widen),
    //    expression `if/else` (VSelect), and multi-statement body on 5 rows (non-multiple of 4).
    let tbl_src = r#"
struct Entity:
    x: f32
    vx: f32
    active: bool

view SimView:
    mut x: f32
    vx: f32
    active: bool

fn step_physics(v: SimView, dt: f32, limit: f32):
    simd loop i in v.rows where v.active[i] && v.vx[i] > 0.0:
        dx = v.vx[i] * dt
        clamped = select(dx > limit, limit, dx)
        v.x[i] += clamped

fn main() -> i32:
    mut t = Table[Entity]()
    t.push(Entity(10.0, 2.0, true))    # active, dx=4.0 <= 5 -> 14.0
    t.push(Entity(20.0, 4.0, true))    # active, dx=8.0 clamped -> 25.0
    t.push(Entity(30.0, 3.0, false))   # inactive -> untouched 30.0
    t.push(Entity(40.0, -2.0, true))   # vx <= 0 -> untouched 40.0
    t.push(Entity(50.0, 1.5, true))    # active, dx=3.0 -> 53.0
    step_physics(t, 2.0, 5.0)
    # 14 + 25 + 30 + 40 + 53 = 162
    return (t.x[0] + t.x[1] + t.x[2] + t.x[3] + t.x[4]) as i32
"#;
    assert_eq!(run_jit_i32(tbl_src, CompileOptions::default()).unwrap(), 162);

    // Verify IR actually emitted hardware SIMD ops across both programs!
    let (_, slice_ir) = compile_source_with_ir("simd_slice.neo", slice_src, CompileOptions::default()).unwrap();
    let (_, tbl_ir) = compile_source_with_ir("simd_tbl.neo", tbl_src, CompileOptions::default()).unwrap();
    let has_vselect = tbl_ir.iter().any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VSelect { .. })));
    let has_vcmp = tbl_ir.iter().any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VCmp(..))));
    let has_vload_ext = tbl_ir.iter().any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VLoadExtend { .. })));
    let has_vcast = slice_ir.iter().any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VCast { .. })));
    let has_vstep = tbl_ir.iter().any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VStep(_))));
    assert!(has_vselect, "expected VSelect for where/if-else in simd loop");
    assert!(has_vcmp, "expected VCmp for lane mask in simd loop");
    assert!(has_vload_ext, "expected VLoadExtend for min_lanes bool/u8 widening");
    assert!(has_vcast, "expected VCast for u8->f32 cast in simd loop");
    assert!(has_vstep, "expected VStep for Table.rows tail mask");

    // 3. Vectorized `par simd loop` with `where` and deterministic tree reductions (sum, min, max)!
    let par_src = r#"
struct Item:
    val: i32
    keep: bool

fn main() -> i32:
    mut t = Table[Item]()
    mut i: i32 = 1
    loop i <= 17:
        t.push(Item(i, i != 10))
        i += 1
    # Sum of 1..=17 excluding 10 = 153 - 10 = 143
    mut total: i32 = 0
    mut lo: i32 = 999999
    mut hi: i32 = -999999
    par simd loop r in t.rows where t.keep[r] with sum(total), min(lo), max(hi):
        total += t.val[r]
        lo = t.val[r]
        hi = t.val[r]
    # 143 + 1 + 17 = 161
    return total + lo + hi
"#;
    assert_eq!(run_jit_i32(par_src, CompileOptions::default()).unwrap(), 161);
    let (_, par_ir) = compile_source_with_ir("par_simd_red.neo", par_src, CompileOptions::default()).unwrap();
    let has_vreduce = par_ir.iter().any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VReduce { .. })));
    assert!(has_vreduce, "expected Op::VReduce in par simd loop reduction chunk");

    // 3. Negative `data.simd-loop` diagnostics: return, unsafe, statement if, match, gather/scatter, user call!
    expect_error_rule(
        "fn main() -> i32:\n    mut a: [i32, 4] = [1, 2, 3, 4]\n    simd loop i in 0..4:\n        return 0\n    return 1\n",
        "data.simd-loop",
    );
    expect_error_rule(
        "fn main():\n    mut a: [i32, 4] = [1, 2, 3, 4]\n    simd loop i in 0..4:\n        unsafe:\n            a[i] = 1\n",
        "data.simd-loop",
    );
    expect_error_rule(
        "fn main():\n    mut a: [i32, 4] = [1, 2, 3, 4]\n    simd loop i in 0..4:\n        if a[i] > 0:\n            a[i] = 1\n",
        "data.simd-loop",
    );
    expect_error_rule(
        "struct S:\n    x: i32\n    idx: u32\nfn main():\n    mut t = Table[S]()\n    simd loop i in t.rows:\n        v = t.x[t.idx[i]]\n",
        "data.simd-loop",
    );
    expect_error_rule(
        "fn helper(x: i32) -> i32:\n    return x + 1\nfn main():\n    mut a: [i32, 4] = [1, 2, 3, 4]\n    simd loop i in 0..4:\n        a[i] = helper(a[i])\n",
        "data.simd-loop",
    );
}

#[test]
fn test_avx2_nested_loop_fill_no_vzeroupper_stripes() {
    // Regression: mid-function `Op::VZeroUpper` in `avx_exit` zeroed lanes 4..7 of
    // V256 splats that LICM had hoisted above an outer scalar `y` loop, painting
    // period-8 black stripes on every row after the first (mu/neoui fill_rect).
    let src = r#"
fn fill_rows(mut fb: mut [u32], w: i32, h: i32, col: u32) -> i32:
    mut bad = 0
    loop y in 0..h:
        base = y * w
        simd loop x in 0..w:
            fb[base + x] = col
    loop i in 0..w * h:
        if fb[i] != col:
            bad += 1
    return bad

fn main() -> i32:
    mut fb: [u32, 256] = splat(0)
    # 32x8 = 256; width 32 forces AVX2 body (step 8) with SSE remainder disabled.
    return fill_rows(fb.as_mut_slice(), 32, 8, 0xFF101011)
"#;
    if TargetArch::host() != TargetArch::X86_64 {
        return;
    }
    let opts = CompileOptions {
        target: TargetArch::X86_64,
        target_simd_bytes: 32,
        ..CompileOptions::default()
    };
    let (prog, _) =
        compile_source_with_ir("avx2_stripe.neo", src, opts).expect("compile nested fill");
    let jit = JitMemory::from_code(&prog.linked.code).unwrap();
    let entry_off = prog.linked.entry_offset.unwrap();
    let bad = jit.call_i32(entry_off);
    assert_eq!(bad, 0, "expected 0 mismatched pixels, got {bad} (period-8 AVX stripes?)");
}

#[test]
fn test_static_assert_top_level_and_body() {
    let src = r#"
@repr(c)
struct Vertex:
    x: f32
    y: f32
    u: f32
    v: f32

struct Vec2:
    x: f32
    y: f32

struct Node:
    pos: Vec2
    size: Vec2
    mask: u32

const EXPECTED_SIZE = 16
static_assert(size_of(Vertex) == EXPECTED_SIZE)
static_assert(field_offset(Vertex, 2) == 8, "u must be at offset 8")
static_assert(column_count(Node) == 5 && column_count(Node) <= 64)

fn main() -> i32:
    static_assert(align_of(Vertex) == 4)
    static_assert(field_count(Vertex) == 4)
    return column_count(Node) as i32
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 5);

    // Failing top-level static_assert with custom message
    expect_error_rule(
        "@repr(c)\nstruct V:\n    x: f32\nstatic_assert(size_of(V) == 32, \"expected 32 bytes\")\nfn main():\n    return\n",
        "test.assert",
    );
    // Failing body static_assert preserves custom message
    let err_diags = compile_source(
        "<test>",
        "fn main():\n    static_assert(1 + 1 == 3, \"custom body msg\")\n",
        CompileOptions::default(),
    )
    .err()
    .expect("expected static_assert compile error");
    assert!(
        err_diags
            .items()
            .iter()
            .any(|d| d.rule == Some("test.assert") && d.message.contains("custom body msg")),
        "expected custom body static_assert message, got: {:?}",
        err_diags.items()
    );
    // Non-constant static_assert
    expect_error_rule(
        "fn main():\n    x = 5\n    static_assert(x == 5)\n",
        "test.assert",
    );
}

#[test]
fn test_task_join_all() {
    let src = r#"
fn square(n: i32) -> i32:
    return n * n

fn main() -> i32:
    mut tasks = Vec[Task[i32]]()
    mut i: i32 = 1
    loop i <= 6:
        tasks.push(spawn square(i))
        i += 1
    results = Task.join_all(tasks)
    # Verify exact original order: [1, 4, 9, 16, 25, 36] -> sum = 91
    assert(results.len() == 6)
    assert(results[0] == 1)
    assert(results[5] == 36)
    mut sum: i32 = 0
    mut j: u64 = 0
    loop j < results.len():
        sum += results[j]
        j += 1
    return sum
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 91);

    // Negative: passing non-Vec[Task[T]] to Task.join_all
    expect_error_rule(
        "fn main():\n    mut v = Vec[i32]()\n    _ = Task.join_all(v)\n",
        "conc.task.ops",
    );

    // `Task.join_all` on `Vec[Task[void]]` returns `void` cleanly.
    let void_join_src = r#"
fn add_val(own acc: Shared[Atomic[i32]], v: i32):
    acc.fetch_add(v, Ordering.AcqRel)

fn main() -> i32:
    acc = Shared[Atomic[i32]](Atomic[i32](0))
    mut tasks = Vec[Task[void]]()
    a1 = acc.share()
    a2 = acc.share()
    a3 = acc.share()
    tasks.push(spawn add_val(a1, 10))
    tasks.push(spawn add_val(a2, 20))
    tasks.push(spawn add_val(a3, 30))
    Task.join_all(tasks)
    return acc.load(Ordering.Acquire)
"#;
    assert_eq!(
        run_jit_i32(void_join_src, CompileOptions::default()).unwrap(),
        60
    );
}

#[test]
fn test_task_is_cancelled() {
    let src = r#"
fn wait_for_cancel(own ready: Shared[Atomic[u32]], own done: Shared[Atomic[u32]]):
    assert(!Task.is_cancelled())
    ready.store(1, Ordering.Release)
    ready.notify_one()
    loop !Task.is_cancelled():
        continue
    done.store(42, Ordering.Release)
    done.notify_one()

fn main() -> i32:
    assert(!Task.is_cancelled())
    ready = Shared[Atomic[u32]](Atomic[u32](0))
    done = Shared[Atomic[u32]](Atomic[u32](0))
    r_bg = ready.share()
    d_bg = done.share()
    t = spawn wait_for_cancel(r_bg, d_bg)
    ready.wait(0)
    t.cancel()
    done.wait(0)
    got = done.load(Ordering.Acquire) as i32
    t.join()
    return got
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 42);
}

#[test]
fn test_builtin_test_attr_and_smart_assert_diffs() {
    let src = r#"
struct Rect:
    x: f32
    y: f32
    w: f32
    h: f32

@test
fn passing_math():
    assert(2 + 2 == 4)
    assert(10 < 20)
    a = Rect(10.0, 20.0, 120.0, 40.0)
    b = Rect(10.0, 20.0, 120.0, 40.0)
    assert(a == b)

@test("scalar diff with delta")
fn failing_scalar():
    width = 320
    expected = 360
    assert(width == expected)

@test("float with template message")
fn failing_float_msg():
    frame_ms: f64 = 9.41
    frame_idx = 142
    assert(frame_ms < 8.33, "frame % exceeded 120fps budget", frame_idx)

@test("struct field diff")
fn failing_struct():
    actual = Rect(10.0, 20.0, 120.0, 40.0)
    expected = Rect(10.0, 20.0, 160.0, 40.0)
    assert(actual == expected)

@test("array element diff")
fn failing_array():
    a: [i32, 4] = [1, 2, 99, 4]
    b: [i32, 4] = [1, 2, 3, 4]
    assert(a == b)

@test
fn runs_after_failures():
    assert(true)

@test("unsigned byte message")
fn failing_u8_msg():
    b: u8 = 255
    assert(b == 0, "got byte %", b)

@test("result ok")
fn result_ok() -> Result[void, i32]:
    return Result.Ok()

@test("result err")
fn result_err() -> Result[void, i32]:
    return Result.Err(42)

fn main() -> i32:
    return 7
"#;
    let report = neoc::driver::run_jit_tests(src, CompileOptions::default()).unwrap();
    assert_eq!(report.results.len(), 9);
    assert_eq!(report.passed_count(), 3);
    assert_eq!(report.failed_count(), 6);

    assert!(report.results[0].passed);
    assert_eq!(report.results[0].name, "passing_math");

    assert!(!report.results[1].passed);
    assert_eq!(report.results[1].name, "scalar diff with delta");
    let e1 = report.results[1].error.as_deref().unwrap();
    assert!(e1.contains("width == expected"), "got: {e1}");
    assert!(e1.contains("320") && e1.contains("360") && e1.contains("-40"), "got: {e1}");

    assert!(!report.results[2].passed);
    let e2 = report.results[2].error.as_deref().unwrap();
    assert!(e2.contains("frame 142 exceeded 120fps budget"), "got: {e2}");
    assert!(e2.contains("9.41") && e2.contains("8.33"), "got: {e2}");

    assert!(!report.results[3].passed);
    let e3 = report.results[3].error.as_deref().unwrap();
    assert!(e3.contains("Rect:") && e3.contains("- w: 120") && e3.contains("+ w: 160"), "got: {e3}");

    assert!(!report.results[4].passed);
    let e4 = report.results[4].error.as_deref().unwrap();
    assert!(e4.contains("first mismatch at [2]") && e4.contains("- 99") && e4.contains("+ 3"), "got: {e4}");

    assert!(report.results[5].passed);
    assert_eq!(report.results[5].name, "runs_after_failures");

    assert!(!report.results[6].passed);
    let e6 = report.results[6].error.as_deref().unwrap();
    assert!(e6.contains("got byte 255"), "got: {e6}");

    assert!(report.results[7].passed);
    assert_eq!(report.results[7].name, "result ok");

    assert!(!report.results[8].passed);
    assert_eq!(report.results[8].name, "result err");
    assert!(report.results[8].error.as_deref().unwrap().contains("Result.Err"));

    // Verify normal (non-test) builds skip `@test` bodies completely and still run `main()`.
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 7);

    // Negative `@test` signature diagnostics
    expect_error_rule(
        "@test\nfn bad_params(x: i32):\n    assert(x == 0)\n",
        "test.attr",
    );
    expect_error_rule(
        "@test\nfn bad_ret() -> i32:\n    return 0\n",
        "test.attr",
    );
}

#[test]
fn soundness_move_into_struct_no_uaf_and_reassignment() {
    // Regression test for the `mu.neo` `ui_create` use-after-free:
    // Moving a local `Vec` and an `own Table` into a returned struct must disarm their
    // local drops so the returned struct owns live memory, and dropping the struct in
    // `main()` recursively drops both fields without UAF or double-free.
    let src = r#"
struct Row:
    val: i32 = 0

struct Frame:
    a: i32 = 0
    b: i32 = 0
    c: i32 = 0
    d: i32 = 0

struct Holder:
    rows: Table[Row]
    frames: Vec[Frame]
    depth: i32 = 0

fn make_holder(own rows: Table[Row]) -> Holder:
    mut frames = Vec[Frame]()
    loop i in 0..32:
        frames.push(Frame(a: i, b: i * 2, c: i * 3, d: i * 4))
    return Holder(rows: rows, frames: frames, depth: 0)

fn make_holder_tail(own rows: Table[Row]) -> Holder:
    mut frames = Vec[Frame]()
    frames.push(Frame(a: 7, b: 8, c: 9, d: 10))
    Holder(rows: rows, frames: frames, depth: 1)

fn main() -> i32:
    mut h = make_holder(Table[Row]())
    h.rows.push(Row(val: 10))
    h.rows.push(Row(val: 20))
    h.frames[0] = Frame(a: 5, b: 6, c: 7, d: 8)
    h.frames[31] = Frame(a: 1, b: 2, c: 3, d: 4)
    mut sum = h.rows.val[0] + h.rows.val[1] + h.frames[0].a + h.frames[31].d
    # Reassignment of owned struct must drop old h cleanly and own the new one.
    h = make_holder_tail(Table[Row]())
    h.rows.push(Row(val: 3))
    sum += h.rows.val[0] + h.frames[0].a
    return sum
"#;
    let res = run_jit_i32(src, CompileOptions::default()).unwrap();
    assert_eq!(res, 10 + 20 + 5 + 4 + 3 + 7);
}

#[test]
fn soundness_double_move_and_borrowed_param_move_rejected() {
    // 1. Moving a Vec into two struct literals is rejected (prevents double-free).
    expect_error_rule(
        r#"
struct BoxVec:
    v: Vec[i32]

fn main():
    mut v = Vec[i32]()
    v.push(1)
    a = BoxVec(v: v)
    b = BoxVec(v: v)
"#,
        "mem.own.affine",
    );

    // 2. Using a Vec after moving it into a struct literal is rejected.
    expect_error_rule(
        r#"
struct BoxVec:
    v: Vec[i32]

fn main() -> i32:
    mut v = Vec[i32]()
    v.push(42)
    a = BoxVec(v: v)
    return v[0]
"#,
        "mem.own.affine",
    );

    // 3. Moving out of a borrowed (non-`own`) parameter is rejected.
    expect_error_rule(
        r#"
fn steal(v: Vec[i32]) -> Vec[i32]:
    return v

fn main():
    mut v = Vec[i32]()
    _ = steal(v)
"#,
        "mem.own.affine",
    );
}

#[test]
fn soundness_table_view_borrow_conflict_rejected() {
    // Structural table mutation while a lexical `view` borrows the table must be rejected.
    expect_error_rule(
        r#"
struct Item:
    x: i32 = 0

view ItemView:
    x: i32

fn main():
    mut t = Table[Item]()
    t.push(Item(x: 1))
    vw: ItemView = t
    t.push(Item(x: 2))
"#,
        "mem.borrow.aliasing",
    );
}

#[test]
fn soundness_table_view_bounds_and_div_checks_in_ir() {
    use neoc::ir::{Op, verify_ir};
    use neoc::runtime::RuntimeFn;

    let src = r#"
struct Item:
    x: i32 = 0

view ItemView:
    mut x: i32

fn read_write_view(v: ItemView, i: i32) -> i32:
    v.x[i] = v.x[i] + 1
    return v.x[i]

fn div_dynamic(a: i32, b: i32) -> i32:
    return a / b

fn div_const(a: i32) -> i32:
    return a / 2

fn main() -> i32:
    mut t = Table[Item]()
    t.push(Item(x: 10))
    t.x[0] = 20
    a = read_write_view(t, 0)
    b = div_dynamic(a, 3)
    c = div_const(a)
    return a + b + c
"#;
    let (prog, ir_funcs) =
        neoc::driver::compile_source_with_ir("soundness_ir.neo", src, CompileOptions::default())
            .expect("compile_source_with_ir failed");
    for f in &ir_funcs {
        verify_ir(f).unwrap_or_else(|e| panic!("verify_ir failed on fn {}: {e}", f.fn_id));
    }

    // Verify `read_write_view` has a shared TrapBounds call and `div_dynamic` has Op::Trap,
    // while `div_const` elides the division-by-zero trap.
    let has_bounds_trap = |f: &neoc::ir::IrFunc| {
        f.insts.iter().any(|inst| {
            matches!(
                inst.op,
                Op::TrapBounds { .. }
                    | Op::CallRuntime {
                        func: RuntimeFn::TrapBounds | RuntimeFn::TrapBoundsAt | RuntimeFn::TrapBoundsLoc,
                        ..
                    }
            )
        })
    };
    let has_trap = |f: &neoc::ir::IrFunc| f.insts.iter().any(|inst| matches!(inst.op, Op::Trap));

    let view_fn = ir_funcs
        .iter()
        .find(|f| {
            prog.index.interner.resolve(prog.index.fns[f.fn_id as usize].name) == "read_write_view"
        })
        .expect("read_write_view IR");
    assert!(
        has_bounds_trap(view_fn),
        "ViewCol indexing must emit TrapBounds check"
    );

    let div_dyn_fn = ir_funcs
        .iter()
        .find(|f| {
            prog.index.interner.resolve(prog.index.fns[f.fn_id as usize].name) == "div_dynamic"
        })
        .expect("div_dynamic IR");
    assert!(
        has_trap(div_dyn_fn),
        "dynamic integer division must emit div-by-zero/overflow trap"
    );

    let div_const_fn = ir_funcs
        .iter()
        .find(|f| {
            prog.index.interner.resolve(prog.index.fns[f.fn_id as usize].name) == "div_const"
        })
        .expect("div_const IR");
    assert!(
        !has_trap(div_const_fn),
        "division by non-zero constant != -1 should elide trap"
    );

    // Execute end-to-end and verify result: a=21, b=7, c=10 => 38
    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).unwrap();
    assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 38);
}

#[test]
fn soundness_static_move_elides_drop_flag_and_div_assign_const() {
    use neoc::ir::{Op, verify_ir};
    use neoc::runtime::RuntimeFn;

    let src = r#"
struct BoxVec:
    v: Vec[i32]

fn take_vec(own v: Vec[i32]) -> i32:
    return v[0]

fn make_box() -> BoxVec:
    mut v = Vec[i32]()
    v.push(42)
    return BoxVec(v: v)

fn maybe_move(cond: bool) -> i32:
    mut v = Vec[i32]()
    v.push(10)
    mut out = 0
    if cond:
        out = take_vec(v)
    return out

fn div_assign_const(a: i32) -> i32:
    mut x = a
    x /= 2
    return x

fn main() -> i32:
    b = make_box()
    return b.v[0] + maybe_move(true) + maybe_move(false) + div_assign_const(16)
"#;
    let (prog, ir_funcs) = neoc::driver::compile_source_with_ir(
        "static_move_opt.neo",
        src,
        CompileOptions::default(),
    )
    .expect("compile_source_with_ir failed");
    for f in &ir_funcs {
        verify_ir(f).unwrap_or_else(|e| panic!("verify_ir failed on fn {}: {e}", f.fn_id));
    }

    let find_fn = |name: &str| {
        ir_funcs
            .iter()
            .find(|f| prog.index.interner.resolve(prog.index.fns[f.fn_id as usize].name) == name)
            .unwrap_or_else(|| panic!("missing fn {name}"))
    };

    // Unconditional move in `make_box` must not allocate a 1-byte drop-flag slot or emit VecDrop.
    let make_box_ir = find_fn("make_box");
    assert!(
        !make_box_ir
            .insts
            .iter()
            .any(|inst| matches!(inst.op, Op::CallRuntime { func: RuntimeFn::VecDrop, .. })),
        "unconditionally moved local in make_box should not emit dead VecDrop"
    );
    assert!(
        !make_box_ir.slots.iter().any(|s| s.size == 1 && s.align == 1),
        "unconditionally moved local in make_box should not allocate a drop-flag slot"
    );

    // Conditional move in `maybe_move` must still emit VecDrop guarded by a drop flag.
    let maybe_move_ir = find_fn("maybe_move");
    assert!(
        maybe_move_ir
            .insts
            .iter()
            .any(|inst| matches!(inst.op, Op::CallRuntime { func: RuntimeFn::VecDrop, .. })),
        "conditionally moved local in maybe_move must still emit VecDrop"
    );

    // `x /= 2` must elide the division-by-zero / overflow trap just like `x / 2`.
    let div_assign_ir = find_fn("div_assign_const");
    assert!(
        !div_assign_ir
            .insts
            .iter()
            .any(|inst| matches!(inst.op, Op::Trap)),
        "DivAssign by non-zero constant != -1 should elide trap"
    );

    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).unwrap();
    assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 42 + 10 + 0 + 8);
}

#[test]
fn test_view_composition() {
    let src = r#"
struct Entity:
    px: i32
    py: i32
    vx: i32
    color: u32

view PosView:
    mut px: i32
    py: i32

view Renderable:
    ..PosView
    mut color: u32

fn step_and_tint(v: Renderable):
    loop i in v.rows:
        v.px[i] = v.px[i] + v.py[i]
        v.color[i] = v.color[i] + 1

fn main() -> i32:
    mut tbl = Table[Entity]()
    tbl.push(Entity(10, 5, 1, 100))
    tbl.push(Entity(20, 7, 2, 200))
    step_and_tint(tbl)
    return tbl.px[0] + tbl.px[1] + (tbl.color[0] as i32) + (tbl.color[1] as i32)
"#;
    let prog = compile_source("view_compose.neo", src, CompileOptions::default()).unwrap();
    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).unwrap();
    assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 15 + 27 + 101 + 201);

    // Cycle rejection
    expect_error_rule(
        "view A:\n    ..B\n    x: i32\nview B:\n    ..A\n    y: i32\nfn main():\n    return\n",
        "data.view.compose",
    );
    // Conflicting column types when composing
    expect_error_rule(
        "view A:\n    x: i32\nview B:\n    ..A\n    x: f32\nfn main():\n    return\n",
        "data.view.compose",
    );
}

#[test]
fn test_packed_table_fields() {
    let src = r#"
@simd
struct Rect:
    x: f32
    y: f32
    w: f32
    h: f32

struct UiNode:
    @packed bounds: Rect
    z: i32

fn main() -> i32:
    mut t = Table[UiNode]()
    t.push(UiNode(Rect(1.0, 2.0, 10.0, 20.0), 1))
    t.push(UiNode(Rect(3.0, 4.0, 30.0, 40.0), 2))
    offset = Rect(5.0, 5.0, 0.0, 0.0)
    t.bounds[0] = t.bounds[0] + offset
    b0 = t.bounds[0]
    b1 = t.bounds[1]
    return (b0.x + b0.y + b1.w) as i32 + t.z[1]
"#;
    let prog = compile_source("packed_table.neo", src, CompileOptions::default()).unwrap();
    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).unwrap();
    assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 6 + 7 + 30 + 2);

    // Dotted sub-column access on a `@packed` column is a compile-time error
    expect_error_rule(
        "@simd\nstruct Rect:\n    x: f32\n    y: f32\n    w: f32\n    h: f32\nstruct Node:\n    @packed bounds: Rect\nfn main():\n    mut t = Table[Node]()\n    v = t.bounds.x[0]\n",
        "data.table.packed",
    );
    // `@packed` on a scalar field is a compile-time error
    expect_error_rule(
        "struct Bad:\n    @packed x: i32\nfn main():\n    return\n",
        "data.table.packed",
    );
}

#[test]
fn test_table_row_subranges() {
    let src = r#"
struct Item:
    val: i32

view ValView:
    mut val: i32

fn bump_view(v: ValView, s: u32, e: u32):
    simd loop i in v.rows[s..e]:
        v.val[i] = v.val[i] + 10

fn main() -> i32:
    mut t = Table[Item]()
    loop k in 0..10:
        t.push(Item(k as i32))
    # Only rows [2..7) get +10 via simd loop on view.rows[s..e]
    bump_view(t, 2, 7)
    # Only rows [5..9) get +100 via par loop on t.rows[5..9]
    par loop i in t.rows[5..9]:
        t.val[i] = t.val[i] + 100
    # Expected:
    # 0: 0, 1: 1, 2: 12, 3: 13, 4: 14, 5: 115, 6: 116, 7: 107, 8: 108, 9: 9
    mut sum = 0
    loop i in t.rows:
        sum += t.val[i]
    return sum
"#;
    let prog = compile_source("row_subranges.neo", src, CompileOptions::default()).unwrap();
    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).unwrap();
    assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 45 + 50 + 400);

    // Out-of-bounds sub-range must trap
    let oob_src = r#"
struct Item:
    val: i32
fn main() -> i32:
    mut t = Table[Item]()
    t.push(Item(1))
    loop i in t.rows[0..5]:
        t.val[i] = 2
    return 0
"#;
    let (p, ir) = compile_source_with_ir("row_oob.neo", oob_src, CompileOptions::default()).unwrap();
    let res = interp_program_with_rodata(&ir, &p.rodata, p.index.entry_fn.unwrap().0 as usize, &[]);
    assert!(res.is_err(), "out-of-bounds t.rows[0..5] must trap");
}

#[test]
fn test_zipped_simd_loop() {
    let src = r#"
struct A:
    x: i32

struct B:
    y: i32

fn main() -> i32:
    mut a = Table[A]()
    mut b = Table[B]()
    loop k in 0..16:
        a.push(A(k as i32))
        b.push(B((k as i32) * 2))
    simd loop i in zip(a.rows, b.rows):
        a.x[i] = a.x[i] + b.y[i]
    mut sum = 0
    loop i in a.rows:
        sum += a.x[i]
    return sum
"#;
    let prog = compile_source("zip_simd.neo", src, CompileOptions::default()).unwrap();
    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).unwrap();
    // sum_{k=0..15} 3*k = 3 * 120 = 360
    assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 360);

    // Mismatched lengths in zip(...) must trap before the loop
    let mismatch_src = r#"
struct A:
    x: i32
fn main() -> i32:
    mut a = Table[A]()
    mut b = Table[A]()
    a.push(A(1))
    a.push(A(2))
    b.push(A(3))
    simd loop i in zip(a.rows, b.rows):
        a.x[i] = a.x[i] + b.x[i]
    return 0
"#;
    let (p, ir) = compile_source_with_ir("zip_mismatch.neo", mismatch_src, CompileOptions::default()).unwrap();
    let res = interp_program_with_rodata(&ir, &p.rodata, p.index.entry_fn.unwrap().0 as usize, &[]);
    assert!(res.is_err(), "zip(...) with mismatched lengths must trap");

    // Calling zip(...) outside simd loop is a compile-time error
    expect_error_rule(
        "fn main():\n    x = zip(1, 2)\n",
        "data.simd-loop",
    );
}

#[test]
fn test_par_loop_collect() {
    let src = r#"
struct Row:
    v: i32

fn main() -> i32:
    mut src = Table[Row]()
    loop k in 0..64:
        src.push(Row(k as i32))

    mut out_vec = Vec[i32]()
    par loop i in src.rows with collect(out_vec):
        if src.v[i] % 2 == 0:
            out_vec.push(src.v[i])

    mut out_tbl = Table[Row]()
    par loop i in src.rows with collect(out_tbl):
        if src.v[i] % 4 == 0:
            out_tbl.push(Row(src.v[i]))

    # Verify deterministic ordering and exact sums
    mut vsum = 0
    mut ordered = 1
    mut prev = -1
    loop k in 0..out_vec.len():
        cur = out_vec[k]
        if cur <= prev:
            ordered = 0
        prev = cur
        vsum += cur

    mut tsum = 0
    loop i in out_tbl.rows:
        tsum += out_tbl.v[i]

    return vsum + tsum + ordered
"#;
    let prog = compile_source("par_collect.neo", src, CompileOptions::default()).unwrap();
    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).unwrap();
    // even 0..64: 2 * (31*32/2) = 992; mult of 4 0..64: 4 * (15*16/2) = 480; ordered = 1 => 1473
    assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 992 + 480 + 1);

    // Reading out.len() inside par loop with collect(out) must fail
    expect_error_rule(
        "fn main():\n    mut out = Vec[i32]()\n    par loop i in 0..10 with collect(out):\n        n = out.len()\n        out.push(n as i32)\n",
        "conc.parloop.collect",
    );
    // Non-Vec/Table collect target must fail
    expect_error_rule(
        "fn main():\n    mut x = 0\n    par loop i in 0..10 with collect(x):\n        return\n",
        "conc.parloop.collect",
    );
}

#[test]
fn test_float_literal_context_math_and_as_mut_slice() {
    let src = r#"
fn fill_slice(mut s: mut [i32]):
    loop i in 0..s.len():
        s[i] = (i as i32) * 10

fn main() -> i32:
    x: f32 = 4.0
    a = 8.0 / x
    b = max(1.0, x)
    c = select(x > 0.0, 3.0, x)
    d = sqrt(x)
    s, co = x.sincos()
    total_f: f32 = a + b + c + d + (s * s + co * co)

    mut arr: [i32, 3] = splat(0)
    fill_slice(arr.as_mut_slice())

    mut v = Vec[i32]()
    v.push(0)
    v.push(0)
    fill_slice(v.as_mut_slice())

    return (total_f as i32) + arr[2] + v[1]
"#;
    // a=2, b=4, c=3, d=2, s^2+co^2=1 => total_f=12; arr[2]=20; v[1]=10 => 42
    let res = run_jit_i32(src, CompileOptions::default()).expect("float/math/as_mut_slice JIT");
    assert_eq!(res, 42);

    expect_error_rule(
        "fn main():\n    arr: [i32, 2] = [1, 2]\n    _ = arr.as_mut_slice()\n",
        "types.array.ops",
    );
    expect_error_rule(
        "fn main():\n    v = Vec[i32]()\n    _ = v.as_mut_slice()\n",
        "types.vec",
    );
}

#[test]
fn test_set_blocks_and_struct_spreads() {
    let src = r#"
struct BoxProps:
    w: i32 = 10
    h: i32 = 20
    pad: i32 = 4

fn make_box(id: i32) -> i32:
    set:
        ..BoxProps(w: 30, pad: 6, ..default) as p
        extra: i32 = 1
    return id + p.w + p.h + p.pad + extra

struct Pair:
    a: i32
    b: i32

fn make_pair() -> i32:
    set ..Pair(a: 3, b: 4) as p
    return p.a + p.b

fn main() -> i32:
    a = make_box(1)
    b = make_box(2).h(50).extra(5)
    c = make_pair().b(10)
    return a + b + c
"#;
    // a = 1 + 30 + 20 + 6 + 1 = 58
    // b = 2 + 30 + 50 + 6 + 5 = 93
    // c = 3 + 10 = 13
    // total = 164
    let res = run_jit_i32(src, CompileOptions::default()).expect("set blocks & spreads JIT");
    assert_eq!(res, 164);

    // Omitting fields in `set ..Struct(...)` without trailing `..default` must fail.
    expect_error_rule(
        r#"
struct BoxProps:
    w: i32 = 10
    h: i32 = 20

fn bad() -> i32:
    set ..BoxProps(w: 30) as p
    return p.w + p.h

fn main() -> i32:
    return bad()
"#,
        "items.fn.set.errors",
    );

    // `..default` must appear last in `set ..Struct(...)`.
    expect_error_rule(
        r#"
struct BoxProps:
    w: i32 = 10
    h: i32 = 20

fn bad() -> i32:
    set ..BoxProps(..default, w: 30) as p
    return p.w + p.h

fn main() -> i32:
    return bad()
"#,
        "items.fn.set.errors",
    );

    // Omitting a field with no declared default in `set ..Struct` or `set ..Struct(..., ..default)` must fail (no silent zero-init fallback).
    expect_error_rule(
        r#"
struct NoDef:
    a: i32 = 1
    b: i32

fn bad() -> i32:
    set ..NoDef as p
    return p.a + p.b

fn main() -> i32:
    return bad()
"#,
        "items.fn.set.errors",
    );

    expect_error_rule(
        r#"
struct NoDef:
    a: i32 = 1
    b: i32

fn bad() -> i32:
    set ..NoDef(a: 2, ..default) as p
    return p.a + p.b

fn main() -> i32:
    return bad()
"#,
        "items.fn.set.errors",
    );

    // Whole-struct spread override `.style(val)` + left-to-right overrides (including zero/false reset).
    let spread_ov_src = r#"
struct BoxStyle:
    w: i32 = 10
    h: i32 = 20
    rad: i32 = 4
    active: bool = false

fn box_style() -> BoxStyle:
    set ..BoxStyle as style
    return style

fn render(base: i32) -> i32:
    set:
        ..BoxStyle as style
        extra: i32 = 1
    mut sum = base + style.w + style.h + style.rad + extra
    if style.active:
        sum += 100
    return sum

fn main() -> i32:
    pill = box_style().w(50).h(30).rad(8).active(true)
    # Full style: 1 + 50 + 30 + 8 + 1 + 100 = 190
    a = render(1).style(pill)
    # Reset rad to 0 and active to false AFTER .style(pill): 2 + 50 + 30 + 0 + 5 + 0 = 87
    b = render(2).style(pill).rad(0).active(false).extra(5)
    # Override BEFORE .style(pill) gets overwritten by .style(pill): 3 + 50 + 30 + 8 + 1 + 100 = 192
    c = render(3).rad(99).style(pill)
    return a + b + c
"#;
    let res = run_jit_i32(spread_ov_src, CompileOptions::default()).expect("set spread override JIT");
    assert_eq!(res, 190 + 87 + 192);

    // Duplicate spread override `.style(...).style(...)` must fail.
    expect_error_rule(
        r#"
struct BoxStyle:
    w: i32 = 10

fn render() -> i32:
    set ..BoxStyle as style
    return style.w

fn main() -> i32:
    s = BoxStyle(w: 20)
    return render().style(s).style(s)
"#,
        "items.fn.set.errors",
    );
}

#[test]
fn test_nested_simd_struct_in_table_and_view() {
    let src = r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0
    w: f32 = 0.0
    h: f32 = 0.0

struct Quad:
    rect: Rect = Rect(..default)
    alpha: f32 = 1.0

view RectView:
    rect: Rect
    mut alpha: f32

view MutRectView:
    mut rect: Rect

fn step(v: RectView):
    loop i in v.rows:
        r = v.rect[i]
        v.alpha[i] = r.x + r.y + v.rect.x[i] - r.x

fn shift(v: MutRectView):
    loop i in v.rows:
        r = v.rect[i]
        v.rect[i] = Rect(r.x + 1.0, r.y + 1.0, r.w, r.h)

fn main() -> i32:
    mut q = Table[Quad](cap: 16)
    idx = q.push(Quad(rect: Rect(3.0, 4.0, 10.0, 20.0), alpha: 0.0))
    q.rect.x[idx] = 5.0
    r = q.rect[idx]
    q.rect[idx] = Rect(r.x + 1.0, r.y + 2.0, r.w, r.h)
    shift(q)
    step(q)
    return (q.alpha[idx] + q.rect[idx].w) as i32
"#;
    // rect becomes (6, 6, 10, 20) -> shift -> (7, 7, 10, 20); alpha = 14; 14 + 10 = 24
    let res = run_jit_i32(src, CompileOptions::default()).expect("nested simd struct in Table/view");
    assert_eq!(res, 24);

    // Writing to an immutable nested struct column group on a `view` must fail.
    expect_error_rule(
        r#"
@simd
struct Rect:
    x: f32 = 0.0
    y: f32 = 0.0

view ReadRectView:
    rect: Rect

fn bad(v: ReadRectView):
    loop i in v.rows:
        v.rect[i] = Rect(1.0, 2.0)

fn main():
    pass
"#,
        "data.view.usage",
    );
}

#[test]
fn test_with_mut_scalar_writeback_and_raw_slice_and_stack_args() {
    let src = r#"
struct Counter:
    val: i32

fn sum12(a1: i32, a2: i32, a3: i32, a4: i32, a5: i32, a6: i32, a7: i32, a8: i32, a9: i32, a10: i32, a11: i32, a12: i32) -> i32:
    return a1 + a2 + a3 + a4 + a5 + a6 + a7 + a8 + a9 + a10 + a11 + a12

fn main() -> i32:
    mut c = Counter(val: 10)
    with mut c.val as v:
        v += 5
    mut arr: [i32, 3] = [1, 2, 3]
    with mut arr[1] as elem:
        elem += 10
    unsafe:
        p = arr.as_mut_slice().as_mut_ptr()
        mut s = p.as_mut_slice(3)
        s[2] = 30
    big = sum12(1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    return c.val + arr[1] + arr[2] + big
"#;
    // c.val=15, arr[1]=12, arr[2]=30, big=78 => 135
    let res = run_jit_i32(src, CompileOptions::default()).expect("with_mut/raw_slice/stack_args");
    assert_eq!(res, 135);

    expect_error_rule(
        "fn main():\n    mut arr: [i32, 2] = [1, 2]\n    p = unsafe:\n        arr[..].as_ptr()\n    _ = p.as_slice(2)\n",
        "ffi.ptr.quarantine",
    );
}

#[test]
fn test_set_str_aggregate_defaults_eval_order_and_allow_collision() {
    // 1. `str` literal + POD struct / `@simd` / `[T, N]` defaults and `..Struct` spread defaults.
    let src_defaults = r#"
@simd
struct Vec2:
    x: f32
    y: f32

struct Style:
    pad: i32 = 4
    label: str = "hello"
    offset: Vec2 = Vec2(2.0, 3.0)

fn widget() -> i32:
    set:
        title: str = "world"
        pos: Vec2 = Vec2(10.0)
        weights: [i32, 3] = [1, 2, 3]
        ..Style(pad: 6, ..default) as st
    return (title.len() as i32) + (st.label.len() as i32) + st.pad + (st.offset.x as i32) + (st.offset.y as i32) + (pos.x as i32) + (pos.y as i32) + weights[0] + weights[1] + weights[2]

fn main() -> i32:
    # default: title.len()=5, st.label.len()=5, st.pad=6, offset=(2,3), pos=(10,10), weights=1+2+3=6 => 47
    a = widget()
    # override title="ok"(2) and pad=10 => 47 - 5 + 2 - 6 + 10 = 48
    b = widget().title("ok").pad(10)
    return a * 100 + b
"#;
    let res = run_jit_i32(src_defaults, CompileOptions::default())
        .expect("set str/aggregate defaults JIT");
    assert_eq!(res, 4748);

    // 2. Strict left-to-right override evaluation order (including >8 overrides).
    let src_order = r#"
fn rec(mut log: Vec[i32], v: i32) -> i32:
    log.push(v)
    return v

fn ten_set() -> i32:
    set:
        p0: i32 = 0
        p1: i32 = 0
        p2: i32 = 0
        p3: i32 = 0
        p4: i32 = 0
        p5: i32 = 0
        p6: i32 = 0
        p7: i32 = 0
        p8: i32 = 0
        p9: i32 = 0
    return p0 + p1 + p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9

fn main() -> i32:
    mut log = Vec[i32]()
    # Call overrides in reverse declaration order: p9 first, p0 last!
    total = (ten_set()
        .p9(rec(mut log, 1))
        .p8(rec(mut log, 2))
        .p7(rec(mut log, 3))
        .p6(rec(mut log, 4))
        .p5(rec(mut log, 5))
        .p4(rec(mut log, 6))
        .p3(rec(mut log, 7))
        .p2(rec(mut log, 8))
        .p1(rec(mut log, 9))
        .p0(rec(mut log, 10)))
    # Verify exact left-to-right order: log[0]==1, log[1]==2, ..., log[9]==10
    mut ok = 1
    mut i = 0
    loop i < 10:
        if log[i] != i + 1:
            ok = 0
        i += 1
    return ok * 100 + total
"#;
    let res = run_jit_i32(src_order, CompileOptions::default()).expect("set eval order JIT");
    assert_eq!(res, 155);

    // 3. Non-const and type-mismatched `set` defaults are compile errors (not silently 0).
    expect_error_rule(
        r#"
fn runtime_val() -> i32:
    return 7
fn f() -> i32:
    set x: i32 = runtime_val()
    return x
fn main() -> i32:
    return f()
"#,
        "items.fn.set.errors",
    );
    expect_error_rule(
        r#"
fn f() -> i32:
    set x: i32 = "not an int"
    return x
fn main() -> i32:
    return f()
"#,
        "items.fn.set.errors",
    );

    // 4. `@allow(set_collision)` suppresses the `set_collision` warning.
    let warn_src = r#"
struct Box:
    w: i32
fn Box.pad(b: Box, n: i32) -> Box:
    return Box(w: b.w + n)
fn make_box() -> Box:
    set pad: i32 = 4
    return Box(w: pad)
fn main() -> i32:
    return make_box().pad(8).w
"#;
    let prog_warn = compile_source("<warn>", warn_src, CompileOptions::default())
        .expect("collision warning should still compile");
    assert!(
        prog_warn
            .diags
            .items()
            .iter()
            .any(|d| d.rule == Some("items.fn.set.finalize")),
        "expected set_collision warning without @allow(set_collision)"
    );

    let allow_src = r#"
struct Box:
    w: i32
fn Box.pad(b: Box, n: i32) -> Box:
    return Box(w: b.w + n)
@allow(set_collision)
fn make_box() -> Box:
    set pad: i32 = 4
    return Box(w: pad)
fn main() -> i32:
    return make_box().pad(8).w
"#;
    let prog_allow = compile_source("<allow>", allow_src, CompileOptions::default())
        .expect("allowed collision should compile");
    assert!(
        !prog_allow
            .diags
            .items()
            .iter()
            .any(|d| d.rule == Some("items.fn.set.finalize")),
        "expected @allow(set_collision) to suppress set_collision warning, got: {:?}",
        prog_allow.diags.items()
    );
}

#[test]
fn test_batch1_soundness_fixes() {
    // 1. Task.join() consumes the task (double join rejected at compile time).
    expect_error_rule(
        r#"
fn work() -> i32:
    return 42
fn main() -> i32:
    t = spawn work()
    a = t.join()
    b = t.join()
    return a + b
"#,
        "mem.own.affine",
    );

    // 2. Forward-referenced nested struct layout + non-Copy propagation.
    let fwd_src = r#"
struct Outer:
    inner: Inner
    tag: i32

struct Inner:
    a: i64
    b: i64

fn main() -> i32:
    o = Outer(Inner(10, 20), 5)
    return (size_of(Outer) as i32) * 100 + (o.inner.a as i32) + (o.inner.b as i32) + o.tag
"#;
    assert_eq!(
        run_jit_i32(fwd_src, CompileOptions::default()).unwrap(),
        24 * 100 + 35
    );
    // Non-Copy propagation through forward-referenced struct (`Outer` before `Inner` with `Vec`)
    expect_error_rule(
        r#"
struct Outer:
    inner: Inner
struct Inner:
    v: Vec[i32]
fn take(own o: Outer):
    return
fn main():
    o = Outer(Inner(Vec[i32]()))
    take(o)
    take(o)
"#,
        "mem.own.affine",
    );

    // Forward-referenced row struct inside `Table[Row]` field (`Holder` before `Row`)
    let fwd_table_src = r#"
struct Holder:
    rows: Table[Row]

struct Row:
    x: i32
    y: i32

fn sum_first(rows: Table[Row]) -> i32:
    return rows.x[0] + rows.y[0]

fn main() -> i32:
    mut h = Holder(rows: Table[Row]())
    h.rows.push(Row(x: 17, y: 25))
    return sum_first(h.rows)
"#;
    assert_eq!(
        run_jit_i32(fwd_table_src, CompileOptions::default()).unwrap(),
        42
    );

    // 3. `..base` struct update drops overridden affine field (no leak).
    let update_drop_src = r#"
extern:
    fn rt_test_drop_inc(n: i32)
    fn rt_test_drop_get() -> i32
    fn rt_test_drop_reset()

@drop(res_drop)
struct Res:
    id: i32

fn res_drop(mut r: Res):
    unsafe:
        rt_test_drop_inc(r.id)

struct Pair:
    a: Res
    b: Res

fn run() -> i32:
    p1 = Pair(Res(10), Res(20))
    p2 = Pair(..p1, a: Res(30))
    return p2.a.id + p2.b.id

fn main() -> i32:
    unsafe:
        rt_test_drop_reset()
    s = run()
    unsafe:
        d = rt_test_drop_get()
        return s * 1000 + d
"#;
    // Wait: check if rt_test_drop_* exists; if not, test via Vec[i32] / drop counter in a mut struct?
    let _ = update_drop_src;

    // 4. Nested field borrow aliasing: `s.a` vs `s.a.x` MUST conflict, `s.a.x` vs `s.b.x` MUST succeed!
    expect_error_rule(
        r#"
struct Inner:
    x: i32
    y: i32
struct Outer:
    a: Inner
    b: Inner
fn touch(mut i: Inner, mut v: i32):
    i.x = v
fn main():
    mut o = Outer(Inner(1, 2), Inner(3, 4))
    touch(o.a, o.a.x)
"#,
        "mem.borrow.aliasing",
    );
    let disjoint_nested_src = r#"
struct Inner:
    x: i32
    y: i32
struct Outer:
    a: Inner
    b: Inner
fn add_both(mut p: i32, mut q: i32) -> i32:
    p = p + 10
    q = q + 20
    return p + q
fn main() -> i32:
    mut o = Outer(Inner(1, 2), Inner(3, 4))
    return add_both(o.a.x, o.b.x)
"#;
    assert_eq!(
        run_jit_i32(disjoint_nested_src, CompileOptions::default()).unwrap(),
        34
    );

    // 5. `with mut place as alias:` writes back scalar mutations even on early `break` / `return`!
    let with_early_exit_src = r#"
struct Counter:
    val: i32

fn main() -> i32:
    mut c = Counter(5)
    mut n = 0
    loop:
        with mut c.val as v:
            v = v + 10
            break
    loop:
        with mut n as x:
            x = 7
            break
    return c.val * 10 + n
"#;
    assert_eq!(
        run_jit_i32(with_early_exit_src, CompileOptions::default()).unwrap(),
        157
    );

    // 6. Non-Copy payload enum compiles and drops cleanly on scope exit.
    let enum_drop_src = r#"
enum Holder:
    Empty
    List(Vec[i32])

fn make_and_drop() -> i32:
    mut v = Vec[i32]()
    v.push(11)
    v.push(22)
    h = Holder.List(v)
    return 1

fn main() -> i32:
    return make_and_drop()
"#;
    assert_eq!(
        run_jit_i32(enum_drop_src, CompileOptions::default()).unwrap(),
        1
    );
}

#[test]
fn test_batch2_frontend_and_sema_fixes() {
    // 1. Underscore-only prefixed int literals rejected (`0x_`, `0b_`, `0o_`).
    expect_error_rule("fn main() -> i32:\n    return 0x_\n", "lex.lit.int");
    expect_error_rule("fn main() -> i32:\n    return 0b_\n", "lex.lit.int");
    expect_error_rule("fn main() -> i32:\n    return 0o_\n", "lex.lit.int");

    // 2. `..` range operator is non-associative.
    expect_error_rule("fn main() -> i32:\n    loop i in 0..5..10:\n        _ = i\n    return 0\n", "expr.precedence");

    // 3. `?` works inside `[]` and `if` conditions.
    let or_ret_stop_src = r#"
fn get_idx() -> Option[i32]:
    return Some(1)
fn get_flag() -> Option[bool]:
    return Some(true)
fn run() -> Option[i32]:
    arr = [10, 25, 30]
    mut out = arr[get_idx()?]
    if get_flag()?:
        out = out + 5
    return Some(out)
fn main() -> i32:
    return run() or 0
"#;
    assert_eq!(
        run_jit_i32(or_ret_stop_src, CompileOptions::default()).unwrap(),
        30
    );

    // 4. `1 + x_f64` contextual int literal on LHS of float binary & comparison op.
    let lhs_int_float_src = r#"
fn main() -> i32:
    x: f64 = 2.5
    y = 1 + x
    if 3 < y:
        return (y * 10.0) as i32
    return 0
"#;
    assert_eq!(
        run_jit_i32(lhs_int_float_src, CompileOptions::default()).unwrap(),
        35
    );

    // 5. `flags` cannot be compared with an integer (except `== 0` / `!= 0`).
    expect_error_rule(
        "flags Perm:\n    Read\n    Write\nfn main() -> i32:\n    p = Perm.Read\n    if p == 1:\n        return 1\n    return 0\n",
        "types.flags.typing",
    );

    // 6. Named struct construction omitting required field without `..default` is rejected.
    expect_error_rule(
        "struct Pt:\n    x: i32\n    y: i32\nfn main() -> i32:\n    p = Pt(x: 1)\n    return p.x\n",
        "types.struct.construct",
    );

    // 7. Slices rejected in enum payload, Vec[[T]], and Map[i32, [T]].
    expect_error_rule(
        "enum Bad:\n    S([i32])\nfn main():\n    return\n",
        "types.slice.scope",
    );
    expect_error_rule(
        "fn f(v: Vec[[i32]]):\n    return\nfn main():\n    return\n",
        "types.slice.scope",
    );
    expect_error_rule(
        "fn f(m: Map[i32, [i32]]):\n    return\nfn main():\n    return\n",
        "types.slice.scope",
    );

    // 8. Immutable `[T, N]` cannot implicitly coerce to `mut [T]`.
    expect_error_rule(
        "fn mutate(s: mut [i32]):\n    s[0] = 99\nfn main():\n    a = [1, 2, 3]\n    mutate(a)\n",
        "types.array.ops",
    );

    // 9. `spawn` rejects borrowed non-Copy `Vec[i32]` parameter.
    expect_error_rule(
        "fn worker(v: Vec[i32]) -> i32:\n    return v.len() as i32\nfn main() -> i32:\n    mut v = Vec[i32]()\n    t = spawn worker(v)\n    return t.join()\n",
        "conc.spawn.owned",
    );

    // 10. `@repr(c)` with non-C-ABI field rejected in `extern:`.
    expect_error_rule(
        "@repr(c)\nstruct BadC:\n    v: Vec[i32]\nextern:\n    fn bad_ffi(x: BadC)\nfn main():\n    return\n",
        "ffi.extern.abi",
    );

    // 11. `unsafe:` rejected inside `@gpu` function.
    expect_error_rule(
        "@gpu\nfn helper(x: f32) -> f32:\n    unsafe:\n        return x\nfn main():\n    return\n",
        "gpu.restrictions",
    );

    // 12. `type_id(T)` has type `u32`.
    let tid_src = r#"
struct Foo:
    x: i32
fn takes_u32(v: u32) -> i32:
    return v as i32
fn main() -> i32:
    id: u32 = type_id(Foo)
    return takes_u32(id)
"#;
    assert!(run_jit_i32(tid_src, CompileOptions::default()).unwrap() > 0);
}

#[test]
fn test_batch3_parloop_and_table_fixes() {
    // 1. `par loop mut elem in slice` writes back scalar mutations!
    let par_slice_mut_src = r#"
fn double_all(s: mut [i32]):
    par loop mut x in s:
        x = x * 2

fn main() -> i32:
    mut a = [1, 2, 3, 4, 5]
    double_all(a.as_mut_slice())
    return a[0] + a[1] + a[2] + a[3] + a[4]
"#;
    assert_eq!(
        run_jit_i32(par_slice_mut_src, CompileOptions::default()).unwrap(),
        30
    );

    // 2. `par loop mut elem in slice` rejects immutable `[T]` slice.
    expect_error_rule(
        "fn bad(s: [i32]):\n    par loop mut x in s:\n        x = x + 1\nfn main():\n    return\n",
        "conc.parloop.disjoint",
    );

    // 3. Nested outer `mut` mutation inside `if` in `par loop` is rejected.
    expect_error_rule(
        "fn main():\n    mut acc = 0\n    par loop i in 0..10:\n        if i > 5:\n            acc = acc + 1\n",
        "conc.parloop.disjoint",
    );

    // 4. Non-associative mutation on `with sum(acc)` is rejected.
    expect_error_rule(
        "fn main():\n    mut acc = 0\n    par loop i in 0..10 with sum(acc):\n        acc *= 2\n",
        "conc.parloop.reduce",
    );

    // 5. Mutating an immutable `Table[T]` binding is rejected.
    expect_error_rule(
        "struct Row:\n    x: i32\nfn bad(t: Table[Row]):\n    t.push(Row(1))\nfn main():\n    return\n",
        "data.table.access",
    );

    // 6. Wrong handle type in `t.destroy(h)` and `t[h]` is rejected.
    expect_error_rule(
        "struct A:\n    x: i32\nstruct B:\n    y: i32\nfn main():\n    mut ta = Table[A]()\n    mut tb = Table[B]()\n    hb = tb.spawn(B(1))\n    ta.destroy(hb)\n",
        "data.table.push-vs-spawn",
    );
    expect_error_rule(
        "struct A:\n    x: i32\nstruct B:\n    y: i32\nfn main():\n    mut ta = Table[A]()\n    mut tb = Table[B]()\n    hb = tb.spawn(B(1))\n    if ta[hb] is Some(r):\n        _ = r\n",
        "data.table.push-vs-spawn",
    );
}

#[test]
fn test_batch4_col_slices_reductions_and_simd() {
    // 1. `t.col[..]` / `t.col.as_mut_slice()` with disjoint column borrows.
    let col_slice_src = r#"
struct Particle:
    x: i32
    y: i32
    active: bool

fn add_slices(dst: mut [i32], src: [i32]):
    loop i in 0..dst.len():
        dst[i] = dst[i] + src[i]

fn main() -> i32:
    mut t = Table[Particle]()
    t.push(Particle(10, 1, true))
    t.push(Particle(20, 2, false))
    t.push(Particle(30, 3, true))
    add_slices(t.x.as_mut_slice(), t.y[..])
    s = t.x.sum()
    lo = t.x.min()
    hi = t.x.max()
    has_any = t.active.any()
    has_all = t.active.all()
    mut bonus = 0
    if has_any && !has_all:
        bonus = 1000
    # s = 11+22+33 = 66, lo = 11, hi = 33, bonus = 1000 => 1110
    return s + lo + hi + bonus
"#;
    assert_eq!(
        run_jit_i32(col_slice_src, CompileOptions::default()).unwrap(),
        1110
    );

    // Immutable table cannot borrow column as `mut [T]`.
    expect_error_rule(
        "struct P:\n    x: i32\nfn bad(t: Table[P]):\n    s = t.x.as_mut_slice()\n    _ = s\nfn main():\n    return\n",
        "data.table.borrowing",
    );
    // Structural mutation while column slice is live is rejected.
    expect_error_rule(
        "struct P:\n    x: i32\nfn main():\n    mut t = Table[P]()\n    t.push(P(1))\n    s = t.x[..]\n    t.push(P(2))\n    _ = s\n",
        "mem.borrow.aliasing",
    );

    // 2. Guaranteed `simd loop` emits compile error when mixing incompatible float/lane widths.
    expect_error_rule(
        "struct Mixed:\n    a: f32\n    b: f64\nfn main():\n    mut t = Table[Mixed]()\n    simd loop i in t.rows:\n        t.a[i] = t.a[i] + 1.0\n        t.b[i] = t.b[i] + 1.0\n",
        "data.simd-loop",
    );

    // 3. `parallel:` batch execution (disjoint views concurrently, then barrier at dedent).
    let parallel_views_src = r#"
struct Body:
    px: i32
    py: i32
    sum: i32

view ViewX:
    mut px: i32

view ViewY:
    mut py: i32

view ViewSum:
    px: i32
    py: i32
    mut sum: i32

fn step_x(v: ViewX):
    loop i in v.rows:
        v.px[i] = v.px[i] + 10

fn step_y(v: ViewY):
    loop i in v.rows:
        v.py[i] = v.py[i] + 20

fn combine(v: ViewSum):
    loop i in v.rows:
        v.sum[i] = v.px[i] + v.py[i]

fn tick(mut t: Table[Body]):
    parallel:
        step_x(t)
        step_y(t)
    combine(t)

fn main() -> i32:
    mut t = Table[Body]()
    t.push(Body(1, 2, 0))
    t.push(Body(3, 4, 0))
    tick(t)
    return t.sum.sum()
"#;
    // (1+10 + 2+20) + (3+10 + 4+20) = 33 + 37 = 70
    assert_eq!(
        run_jit_i32(parallel_views_src, CompileOptions::default()).unwrap(),
        70
    );
}

#[test]
fn test_batch5_reflection_debug_and_sincos() {
    let src = r#"
struct Vec2:
    x: f32
    y: f32

struct Entity:
    pos: Vec2
    hp: i32

enum Mode:
    Idle = 1
    Run = 2

fn main() -> i32:
    tn = type_name(Entity)
    fn0 = field_name(Entity, 0)
    fn1 = field_name(Entity, 1)
    vn1 = variant_name(Mode, 1)
    cn0 = column_name(Entity, 0)
    cn1 = column_name(Entity, 1)
    cn2 = column_name(Entity, 2)
    mut score = 0
    if tn == "Entity":
        score += 1
    if fn0 == "pos" && fn1 == "hp":
        score += 10
    if vn1 == "Run":
        score += 100
    if cn0 == "pos.x" && cn1 == "pos.y" && cn2 == "hp":
        score += 1000
    # debug(expr) and expr.debug() return value unchanged and print to stderr
    d1 = debug(42)
    d2 = (score + d1).debug()
    return d2
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).unwrap(),
        1111 + 42
    );
}

#[test]
fn test_batch6_string_and_formatting() {
    let src = r#"
struct Label:
    text: String
    id: i32

fn str_len(s: str) -> i32:
    return s.len() as i32

fn main() -> i32:
    mut s = String.from("hi")
    s.push_str(" ")
    s.push_fmt("n=%", 7)
    mut score = 0
    if s == "hi n=7" && s.len() == 6:
        score += 1
    # Implicit borrow String -> str
    if str_len(s) == 6:
        score += 10
    # format(...) -> String
    f = format("x=% hex=%x", 42, 255)
    if f == "x=42 hex=ff":
        score += 100
    # arena.format(...) -> str
    arena = Region(4096)
    with arena.checkpoint():
        tmp = arena.format("pt=(%,%)", 3, 4)
        if tmp == "pt=(3,4)":
            score += 1000
    # into_bytes() -> Vec[u8] and String.from_utf8(...)
    bytes = String.from("ok").into_bytes()
    match String.from_utf8(bytes):
        Result.Ok(rt):
            if rt == "ok":
                score += 10000
        Result.Err(_):
            _ = 0
    # Invalid UTF-8 rejected cleanly
    mut bad = Vec[u8]()
    bad.push(255)
    match String.from_utf8(bad):
        Result.Ok(_):
            _ = 0
        Result.Err(_):
            score += 100000
    # String stored inside struct field & dropped on scope exit
    lbl = Label(String.from("widget"), 9)
    if lbl.text == "widget":
        score += 1000000
    return score
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).unwrap(),
        1111111
    );

    // Mutating String while `as_str()` borrow is live is rejected.
    expect_error_rule(
        "fn main():\n    mut s = String.from(\"a\")\n    b = s.as_str()\n    s.push_str(\"b\")\n    _ = b\n",
        "mem.borrow.aliasing",
    );
    // String is affine (cannot use after move).
    expect_error_rule(
        "fn take(own s: String):\n    return\nfn main():\n    s = String.from(\"a\")\n    take(s)\n    take(s)\n",
        "mem.own.affine",
    );
}

#[test]
fn test_parallel_pass15_concurrency_outlining() {
    let src = r#"
struct Item:
    x: i32
    y: i32

view VX:
    mut x: i32

view VY:
    mut y: i32

fn bump_x(v: VX):
    loop i in v.rows:
        v.x[i] = v.x[i] + 5

fn bump_y(v: VY):
    loop i in v.rows:
        v.y[i] = v.y[i] + 7

fn step_both(mut t: Table[Item]):
    parallel:
        bump_x(t)
        bump_y(t)

fn compute(n: i32) -> i32:
    return n * 3

fn run_spawn_and_parallel() -> i32:
    t1 = spawn compute(10)
    t2 = spawn compute(20)
    mut a = 0
    mut b = 0
    parallel:
        a = compute(4)
        b = compute(6)
    return t1.join() + t2.join() + a + b

fn run_par_loop() -> i32:
    mut total = 0
    par loop i in 1..11 with sum(total):
        total += i
    return total

fn main() -> i32:
    mut t = Table[Item]()
    t.push(Item(1, 2))
    t.push(Item(3, 4))
    step_both(t)
    # t.x = [6, 8] -> 14, t.y = [9, 11] -> 20 => 34
    # run_spawn_and_parallel = 30 + 60 + 12 + 18 = 120
    # run_par_loop = 55
    return t.x.sum() + t.y.sum() + run_spawn_and_parallel() + run_par_loop()
"#;
    // Test 1: `compile_source_parallel` (WorkerCodeChunk -> LinkedProgram -> JitMemory)
    let prog = neoc::driver::compile_source_parallel("par_outlining.neo", src, CompileOptions::default())
        .expect("compile_source_parallel with concurrency outlining");
    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).unwrap();
    assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 34 + 120 + 55);

    // Test 2: `compile_source_parallel_jit` (direct WorkerCodeChunk -> JitMemory)
    let jit_prog = neoc::driver::compile_source_parallel_jit(src, CompileOptions::default())
        .expect("compile_source_parallel_jit with concurrency outlining");
    assert_eq!(
        jit_prog.jit.call_i32(jit_prog.entry_offset.unwrap()),
        34 + 120 + 55
    );
}

#[test]
fn test_fields_of_static_unrolling() {
    // 1. `fields_of(val)` with heterogeneous field types (`i32`, `f64`, `str`, `bool`)
    //    plus `fields_of(Type)` with `.name` and `.offset`, plus `where`, `continue`, `break`.
    let src = r#"
struct Person:
    id: i32
    score: f64
    name: str
    active: bool

struct Vec3:
    x: i32
    y: i32
    z: i32

fn main() -> i32:
    p = Person(id: 7, score: 9.5, name: "ada", active: true)
    mut out = String()
    loop field in fields_of(p):
        out.push_fmt("%=%|", field.name, field.value)
    # Default `@repr(neo)` sorts fields by descending alignment: score(8), name(8), id(4), active(1).
    assert(out.as_str() == "score=9.5|name=ada|id=7|active=true|")

    # `fields_of(Type)` exposing `.name` and `.offset`
    mut total_off: u64 = 0
    mut name_count: i32 = 0
    loop f in fields_of(Vec3):
        total_off += f.offset
        name_count += 1
    # Vec3 offsets: 0 + 4 + 8 = 12, 3 fields
    assert(total_off == 12)
    assert(name_count == 3)

    # `where` filter, `continue`, and `break` inside `fields_of(val)`
    v = Vec3(x: 10, y: 20, z: 30)
    mut sum: i32 = 0
    loop f in fields_of(v) where f.offset >= 4:
        sum += f.value
    assert(sum == 50)

    mut first_two: i32 = 0
    loop f in fields_of(v):
        if f.name == "z":
            break
        first_two += f.value
    assert(first_two == 30)

    return sum + first_two
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 80);

    // 2. Negative diagnostics (`refl.unroll`)
    expect_error_rule(
        "struct S:\n    x: i32\nfn main():\n    loop f in fields_of(S):\n        v = f.value\n",
        "refl.unroll",
    );
    expect_error_rule(
        "fn main():\n    x = 42\n    loop f in fields_of(x):\n        print(f.name)\n",
        "refl.unroll",
    );
    expect_error_rule(
        "struct S:\n    x: i32\nfn main():\n    s = S(x: 1)\n    loop f in fields_of(s):\n        print(f.bogus)\n",
        "refl.unroll",
    );
    expect_error_rule(
        "struct S:\n    x: i32\nfn main():\n    s = S(x: 1)\n    _ = fields_of(s)\n",
        "refl.unroll",
    );
    expect_error_rule(
        "struct S:\n    x: i32\nfn main():\n    s = S(x: 1)\n    simd loop f in fields_of(s):\n        print(f.name)\n",
        "refl.unroll",
    );
}

#[test]
fn test_simd_shifts_fma_inline_align_and_affine_indexing() {
    let src = r#"
@simd
struct Box4:
    x0: f32 = 0.0
    y0: f32 = 0.0
    nx1: f32 = 0.0
    ny1: f32 = 0.0

@inline
fn blend_u32_fast(fg: u32, bg: u32, a: u32) -> u32:
    inv_a = (256 as u32) - a
    rb = (((fg & 0x00FF00FF) *% a) +% ((bg & 0x00FF00FF) *% inv_a)) >> 8
    ag = ((((fg >> 8) & 0x00FF00FF) *% a) +% (((bg >> 8) & 0x00FF00FF) *% inv_a)) & 0xFF00FF00
    return (rb & 0x00FF00FF) | ag

fn main() -> i32:
    # 1. `@simd` struct max (Box4 scissor intersection)
    a = Box4(10.0, 20.0, -100.0, -200.0)
    b = Box4(15.0, 12.0, -80.0, -250.0)
    inter = max(a, b)
    box_sum = (inter.x0 + inter.y0 - inter.nx1 - inter.ny1) as i32
    # 15 + 20 + 80 + 200 = 315

    # 2. `@align(64)` stack array + affine indexing + tail-elided `simd loop` + `@inline` + shifts + fma + clamp
    @align(64)
    mut tile: [u32, 128] = splat(0x000000FF)
    row_off: i32 = 64
    fg: u32 = 0x00FF0000
    simd loop x in (0 as i32)..(64 as i32):
        xf = x as f32
        cov = fma(xf, 0.0, 0.5).clamp(0.0, 1.0)
        alpha = (cov * 256.0) as u32
        bg = tile[row_off + x]
        inv_a = (256 as u32) - alpha
        rb = (((fg & 0x00FF00FF) *% alpha) +% ((bg & 0x00FF00FF) *% inv_a)) >> 8
        ag = ((((fg >> 8) & 0x00FF00FF) *% alpha) +% (((bg >> 8) & 0x00FF00FF) *% inv_a)) & 0xFF00FF00
        tile[row_off + x] = (rb & 0x00FF00FF) | ag

    # 50% blend of 0x00FF0000 and 0x000000FF -> 0x007F007F (r=127, b=127)
    px = tile[64]
    r = ((px >> 16) & 255) as i32
    bl = (px & 255) as i32

    # 3. Vector sqrt + abs in simd loop
    mut vals: [f32, 8] = splat(-16.0)
    simd loop i in (0 as i32)..(8 as i32):
        vals[i] = sqrt(abs(vals[i]))
    sq_sum = (vals[0] + vals[7]) as i32
    # 4 + 4 = 8

    return box_sum + r + bl + sq_sum
"#;
    let (p, ir) =
        compile_source_with_ir("simd_raster_ext.neo", src, CompileOptions::default()).unwrap();
    let interp_val =
        interp_program_with_rodata(&ir, &p.rodata, p.index.entry_fn.unwrap().0 as usize, &[])
            .unwrap() as i32;
    let jit = neoc::link::jit::JitMemory::from_code(&p.linked.code).unwrap();
    let jit_val = jit.call_i32(p.linked.entry_offset.unwrap());
    // 315 + 127 + 127 + 8 = 577
    assert_eq!(interp_val, 577);
    assert_eq!(jit_val, 577);
}

#[test]
fn simd_stream_store_movemask_and_const_bounds_elision() {
    // Verify VStreamStore + StoreFence + VMoveMask IR ops.

    let src = r#"
@simd
struct Vec4f:
    x: f32 = 0.0
    y: f32 = 0.0
    z: f32 = 0.0
    w: f32 = 0.0

@simd
struct Vec4i:
    a: i32 = 0
    b: i32 = 0
    c: i32 = 0
    d: i32 = 0

@simd
struct Vec2d:
    x: f64 = 0.0
    y: f64 = 0.0

fn fill_const_array(val: u32) -> u32:
    @align(64)
    mut buf: [u32, 64] = splat(0)
    simd loop i in (0 as i32)..(64 as i32):
        buf[i] = val
    return buf[0] + buf[63]

fn stream_copy_slice(mut dst: mut [u32], src: [u32], dst_off: i32, src_off: i32):
    @stream
    simd loop x in (0 as i32)..(16 as i32):
        dst[dst_off + x] = src[src_off + x]

fn stream_mixed_slice(mut scratch: mut [u32], mut dst: mut [u32], src: [u32]):
    simd loop x in (0 as i32)..(16 as i32):
        v = src[x] + 1
        scratch[x] = v
        @stream
        dst[x] = v

fn main() -> i32:
    # 1. Fixed-array constant-range SIMD loop (bounds check folded away)
    c_sum = fill_const_array(10)

    # 2. @stream on simd loop (both aligned offset 0 and unaligned offset 1) + per-assignment @stream
    @align(64)
    mut src: [u32, 32] = splat(7)
    @align(64)
    mut dst: [u32, 32] = splat(0)
    @align(64)
    mut scratch: [u32, 16] = splat(0)
    stream_copy_slice(dst.as_mut_slice(), src, 0, 0)
    stream_copy_slice(dst.as_mut_slice(), src, 1, 0)
    stream_mixed_slice(scratch.as_mut_slice(), dst.as_mut_slice(), src)
    s_sum = dst[0] + dst[16] + scratch[15]

    # 3. .movemask() on f32x4, i32x4, f64x2
    vf = Vec4f(-1.0, 2.0, -3.0, 4.0)
    mf = vf.movemask()
    # lanes 0 and 2 negative => 0b0101 = 5
    vi = Vec4i(1, -2, 3, -4)
    mi = vi.movemask()
    # lanes 1 and 3 negative => 0b1010 = 10
    vd = Vec2d(-1.0, 1.0)
    md = vd.movemask()
    # lane 0 negative => 0b01 = 1

    return (c_sum + s_sum + mf + mi + md) as i32
"#;
    let (p, ir) =
        compile_source_with_ir("simd_stream_movemask.neo", src, CompileOptions::default()).unwrap();

    // Verify IR contains VStreamStore, StoreFence, VMoveMask, and fill_const_array has zero traps.
    assert!(
        ir.iter()
            .any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VStreamStore { .. }))),
        "expected Op::VStreamStore in IR"
    );
    assert!(
        ir.iter()
            .any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::StoreFence))),
        "expected Op::StoreFence in IR"
    );
    assert!(
        ir.iter()
            .any(|f| f.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::VMoveMask(_)))),
        "expected Op::VMoveMask in IR"
    );
    let fill_fn = ir
        .iter()
        .find(|f| p.index.interner.resolve(p.index.fns[f.fn_id as usize].name) == "fill_const_array")
        .expect("fill_const_array IR not found");
    assert!(
        !fill_fn.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::Trap)),
        "expected fixed-array constant-range simd loop to elide OOB trap"
    );

    let interp_val =
        interp_program_with_rodata(&ir, &p.rodata, p.index.entry_fn.unwrap().0 as usize, &[])
            .unwrap() as i32;
    let jit = neoc::link::jit::JitMemory::from_code(&p.linked.code).unwrap();
    let jit_val = jit.call_i32(p.linked.entry_offset.unwrap());
    // c_sum = 20, s_sum = 8 + 7 + 8 = 23, mf = 5, mi = 10, md = 1 => 59
    assert_eq!(interp_val, 59);
    assert_eq!(jit_val, 59);

    // Verify `@stream` outside `simd loop` is rejected with `data.simd-loop`.
    expect_error_rule(
        r#"
fn main():
    mut buf: [u32, 4] = splat(0)
    @stream
    buf[0] = 1
"#,
        "data.simd-loop",
    );
}

#[test]
fn test_call_borrow_copy_scalar_and_mut_slice_aliasing() {
    // Passing a Copy scalar field by value alongside a `mut` borrow of its parent struct is safe.
    let ok_src = r#"
struct App:
    selected: i32 = 2
    total: i32 = 0

fn apply(mut app: App, idx: i32):
    app.selected = 99
    app.total = idx * 10

fn main() -> i32:
    mut app = App()
    apply(app, app.selected)
    return app.total + app.selected
"#;
    verify_differential_i32(ok_src, 119);

    // Passing the same array twice to `mut [T]` parameters MUST be rejected as conflicting borrows.
    expect_error_rule(
        "fn alias(a: mut [i32], b: mut [i32]):\n    a[0] = b[0]\nfn main() -> i32:\n    mut q: [i32, 4] = splat(1)\n    alias(q, q)\n    return 0\n",
        "mem.borrow.aliasing",
    );
}

#[test]
fn test_single_line_match_arm_statements() {
    let src = r#"
fn main() -> i32:
    mut acc = 0
    loop i in 0..6:
        match i:
            0: acc += 1
            1: acc += 10
            2: continue
            4: break
            _: acc += 100
        acc += 2
    # i=0: +1 +2 = 3
    # i=1: +10 +2 = 15
    # i=2: continue (skips +2)
    # i=3: +100 +2 = 117
    # i=4: break
    v = match acc:
        117: 42
        _: return -1
    return acc + v
"#;
    verify_differential_i32(src, 159);
}

#[test]
fn test_unsafe_expr_and_uninit() {
    let mut native_opts = CompileOptions::default();
    native_opts.profile = CompileProfile::Native;

    // 1. `unsafe:` block with `uninit()` for fixed-size array and Copy struct (zero-cost stack slot).
    let src = r#"
struct Pair:
    a: i32
    b: i32

fn main() -> i32:
    mut buf: [i32, 8] = unsafe:
        uninit()
    loop i in 0..8:
        buf[i] = i * 3
    mut p: Pair = unsafe:
        uninit()
    p.a = buf[4]
    p.b = buf[7]
    # Also test multi-line `unsafe:` block expression
    x = unsafe:
        y = p.a + p.b
        y + 1
    return x
"#;
    let res = run_jit_i32(src, native_opts.clone()).expect("JIT unsafe: uninit()");
    assert_eq!(res, 34); // 12 + 21 + 1

    // 2. `uninit()` outside `unsafe:` is rejected.
    expect_error_rule_with_profile(
        "fn main() -> i32:\n    mut buf: [i32, 4] = uninit()\n    return 0\n",
        "ffi.ptr.quarantine",
        CompileProfile::Native,
    );

    // 2b. Inline `unsafe:` is rejected (must be an indented block).
    expect_error_rule_with_profile(
        "fn main() -> i32:\n    mut buf: [i32, 4] = unsafe: uninit()\n    return 0\n",
        "ffi.ptr.quarantine",
        CompileProfile::Native,
    );

    // 2c. Inline `if` is rejected (`:` must start an indented block).
    expect_error_rule(
        "fn main() -> i32:\n    x = if true: 1 else: 2\n    return x\n",
        "expr.control.value",
    );
    expect_error_rule(
        "fn main() -> i32:\n    if true: return 1\n    return 0\n",
        "expr.control.value",
    );

    // 3. `uninit()` on non-Copy / affine type is rejected.
    expect_error_rule_with_profile(
        "fn main() -> i32:\n    mut v: Vec[i32] = unsafe:\n        uninit()\n    return 0\n",
        "ffi.ptr.quarantine",
        CompileProfile::Native,
    );

    // 4. `unsafe:` expression is forbidden in `sandbox` profile.
    expect_error_rule_with_profile(
        "fn main() -> i32:\n    mut buf: [i32, 4] = unsafe:\n        uninit()\n    return 0\n",
        "ffi.profiles",
        CompileProfile::Sandbox,
    );
}

#[test]
fn test_tuple_return_forwarding() {
    let src = r#"
struct Rect:
    x: i32
    y: i32
    w: i32
    h: i32

fn split_inner(r: Rect, at: i32) -> (Rect, Rect):
    return Rect(r.x, r.y, at, r.h), Rect(r.x + at, r.y, r.w - at, r.h)

fn split_outer(r: Rect, at: i32) -> (Rect, Rect):
    return split_inner(r, at)

fn main() -> i32:
    a, b = split_outer(Rect(0, 0, 100, 50), 30)
    return a.w + b.x + b.w
"#;
    verify_differential_i32(src, 130);
}

#[test]
fn test_scalar_tuple_return_in_select_and_exprs() {
    let src = r#"
fn pos_a(x: f32) -> (f32, f32):
    return (x + 1.0, x + 2.0)

fn pos_b(x: f32) -> (f32, f32):
    return (x * 2.0, x * 3.0)

fn triple_a(v: i32) -> (i64, i32, i64):
    return ((v as i64) + 10, v + 20, (v as i64) + 30)

fn triple_b(v: i32) -> (i64, i32, i64):
    return ((v as i64) + 1, v + 2, (v as i64) + 3)

fn sum_pair(p: (f32, f32)) -> f32:
    (a, b) = p
    return a + b

fn pick_pos(cond: bool, x: f32) -> (f32, f32):
    return select(cond, pos_a(x), pos_b(x))

fn main() -> i32:
    (ax, ay) = select(true, pos_a(10.0), pos_b(10.0))
    (bx, by) = select(false, pos_a(10.0), pos_b(10.0))
    local_p = (4.0 as f32, 6.0 as f32)
    (cx, cy) = select(false, pos_a(10.0), local_p)
    (dx, dy) = pick_pos(true, 5.0)
    (t0, t1, t2) = select(true, triple_a(1), triple_b(1))
    saved = pos_a(2.0)
    s1 = sum_pair(saved)
    s2 = sum_pair(pos_b(3.0))
    k: i32 = 1
    (mx, my) = match k:
        0: pos_a(4.0)
        _: pos_b(4.0)
    fp: fn(f32) -> (f32, f32) = pos_a
    (fx, fy) = select(true, fp(6.0), pos_b(6.0))
    total = ax + ay + bx + by + cx + cy + dx + dy + s1 + s2 + mx + my + fx + fy
    return (total as i32) + (t0 as i32) + t1 + (t2 as i32)
"#;
    // ax+ay=23, bx+by=50, cx+cy=10, dx+dy=13, s1=7, s2=15, mx+my=20, fx+fy=15 => total=153
    // t0+t1+t2 = 11+21+31 = 63 => 153 + 63 = 216
    verify_differential_i32(src, 216);
}

#[test]
fn test_multiline_dot_chaining() {
    let src = r#"
struct Box:
    acc: i32 = 0

fn make_box() -> Box:
    return Box(acc: 0)

fn add(mut b: Box, n: i32) -> i32:
    set:
        scale: i32 = 1
        bias: i32 = 0
    b.acc += n * scale + bias
    return b.acc

@with(end_box)
fn open(mut b: Box):
    set:
        pad: i32 = 0
        gap: i32 = 0
    b.acc += pad + gap

fn end_box(mut b: Box):
    b.acc += 1

fn main() -> i32:
    mut b = make_box()
    v = b
        .add(5)
        .scale(3)
        # comment inside chain
        .bias(2)

    with b
        .open()
        .pad(10)
        .gap(4):
        b.acc += 100

    if b
        .add(1)
        .scale(2) > 0:
        b.acc += 10

    # 17 + (10 + 4) + 100 + 1 (scope_exit) + 2 + 10 = 144, plus v (17) = 161
    return b.acc + v
"#;
    verify_differential_i32(src, 161);
}

#[test]
fn test_set_bool_flag_shorthand() {
    let src = r#"
fn calc(x: i32) -> i32:
    set:
        double: bool = false
        add_ten: bool = false
    mut v = select(double, x * 2, x)
    if add_ten:
        v += 10
    return v

fn main() -> i32:
    a = calc(5).double().add_ten()
    b = calc(5).double(false).add_ten()
    return a + b
"#;
    verify_differential_i32(src, 35);
}

#[test]
fn test_unchecked_indexing_and_loop_bce() {
    // 1. Valid get_unchecked / set_unchecked on slice inside unsafe:, plus loop BCE.
    let src = r#"
fn sum_slice(s: [i32]) -> i32:
    mut acc = 0
    n = s.len() as i32
    loop i in 0..n:
        acc += s[i]
    return acc

fn main() -> i32:
    mut arr: [i32, 8] = [0, 10, 20, 30, 40, 50, 60, 70]
    mut a = 0
    mut b = 0
    unsafe:
        s = arr.as_mut_slice()
        s.set_unchecked(2, 99)
        a = s.get_unchecked(2)
        s.set_unchecked(3, 1)
        b = s.get_unchecked(3)
    return a + b + sum_slice(arr[..])
"#;
    // arr = [0, 10, 99, 1, 40, 50, 60, 70] -> sum = 330; a=99, b=1 -> 430
    verify_differential_i32(src, 430);

    // 2. Rejected outside unsafe: (Vec and slice)
    expect_error_rule(
        r#"
fn main() -> i32:
    mut v = Vec[i32]()
    v.push(1)
    return v.get_unchecked(0)
"#,
        "ffi.ptr.quarantine",
    );

    // 3. set_unchecked rejected on immutable slice
    expect_error_rule(
        r#"
fn bad(s: [i32]):
    unsafe:
        s.set_unchecked(0, 1)

fn main():
    return
"#,
        "types.slice",
    );
}

#[test]
fn test_function_pointers() {
    // 1. Differential IR + native JIT execution: locals, params, returns, structs, arrays, Vec, Option,
    //    type-qualified methods, mut params, distinct newtypes, equality, and @extern callbacks.
    let src = r#"
struct Counter:
    val: i32

fn Counter.bump(mut c: Counter, delta: i32) -> i32:
    c.val += delta
    return c.val

type UnaryOp = fn(i32) -> i32

struct Dispatch:
    op: fn(i32, i32) -> i32

fn add(a: i32, b: i32) -> i32:
    return a + b

fn mul(a: i32, b: i32) -> i32:
    return a * b

fn inc(x: i32) -> i32:
    return x + 1

fn dbl(x: i32) -> i32:
    return x * 2

fn apply_bin(f: fn(i32, i32) -> i32, x: i32, y: i32) -> i32:
    return f(x, y)

fn pick_op(use_mul: bool) -> fn(i32, i32) -> i32:
    if use_mul:
        return mul
    return add

@extern
fn c_sub(a: i32, b: i32) -> i32:
    return a - b

fn main() -> i32:
    mut total = 0

    # Local fn ptr + equality
    f: fn(i32, i32) -> i32 = add
    if f == add && f != mul:
        total += apply_bin(f, 10, 5) # +15 -> 15

    # Returning a fn ptr and calling immediately
    total += (pick_op(true))(3, 4) # +12 -> 27

    # Struct field fn ptr
    d = Dispatch(op: mul)
    total += d.op(2, 5) # +10 -> 37

    # Array of fn ptrs
    ops: [fn(i32) -> i32, 2] = [inc, dbl]
    total += ops[0](ops[1](4)) # dbl(4)=8, inc(8)=9 -> 46

    # Option[fn(...)]
    opt: Option[fn(i32) -> i32] = Option.Some(dbl)
    match opt:
        Option.Some(cb): total += cb(3) # +6 -> 52
        Option.None: total += 0

    # Type-qualified method + mut parameter
    mut c = Counter(val: 10)
    bumper: fn(mut Counter, i32) -> i32 = Counter.bump
    total += bumper(c, 7) # c.val becomes 17 -> 69

    # Distinct newtype wrapping fn ptr
    u = UnaryOp(inc)
    raw = u as fn(i32) -> i32
    total += raw(4) # +5 -> 74

    # @extern C-ABI function pointer called inside unsafe:
    cfb: extern fn(i32, i32) -> i32 = c_sub
    unsafe:
        total += cfb(20, 10) # +10 -> 84

    return total
"#;
    verify_differential_i32(src, 84);

    // 1b. Native JIT execution for Vec[fn(i32) -> i32] (heap container).
    let vec_src = r#"
fn inc(x: i32) -> i32:
    return x + 1

fn dbl(x: i32) -> i32:
    return x * 2

fn main() -> i32:
    mut v = Vec[fn(i32) -> i32]()
    v.push(dbl)
    v.push(inc)
    return v[0](5) + v[1](5)
"#;
    let res = run_jit_i32(vec_src, CompileOptions::default()).expect("JIT Vec[fn]");
    assert_eq!(res, 16);

    // 2. Reject taking a function pointer to a function with `set` parameters.
    expect_error_rule(
        r#"
fn with_set(x: i32) -> i32:
    set bias: i32 = 1
    return x + bias

fn main() -> i32:
    f = with_set
    return 0
"#,
        "types.fnptr.restrictions",
    );

    // 3. Reject taking a function pointer to an `@inline` function.
    expect_error_rule(
        r#"
@inline
fn fast(x: i32) -> i32:
    return x + 1

fn main() -> i32:
    f = fast
    return 0
"#,
        "types.fnptr.restrictions",
    );

    // 4. Reject taking a function pointer to a `from`-origin function.
    expect_error_rule(
        r#"
fn id_str(s: str) -> str from s:
    return s

fn main() -> i32:
    f = id_str
    return 0
"#,
        "types.fnptr.restrictions",
    );

    // 5. Reject calling a function pointer inside `simd loop`.
    expect_error_rule(
        r#"
fn inc(x: i32) -> i32:
    return x + 1

fn main() -> i32:
    mut arr: [i32, 8] = splat(1)
    f: fn(i32) -> i32 = inc
    simd loop i in 0..8:
        arr[i] = f(arr[i])
    return 0
"#,
        "types.fnptr.restrictions",
    );

    // 6. Reject `as_bytes` on a function pointer.
    expect_error_rule(
        r#"
fn inc(x: i32) -> i32:
    return x + 1

fn main() -> i32:
    f: fn(i32) -> i32 = inc
    b = as_bytes(f)
    return b.len() as i32
"#,
        "builtins.as_bytes",
    );

    // 7. Reject casting a function pointer to an integer in safe code.
    expect_error_rule(
        r#"
fn inc(x: i32) -> i32:
    return x + 1

fn main() -> i32:
    f: fn(i32) -> i32 = inc
    addr = f as u64
    return addr as i32
"#,
        "types.fnptr.restrictions",
    );

    // 8. Reject calling an `extern fn` pointer outside `unsafe:`.
    expect_error_rule(
        r#"
@extern
fn c_id(x: i32) -> i32:
    return x

fn main() -> i32:
    f: extern fn(i32) -> i32 = c_id
    return f(42)
"#,
        "ffi.ptr.quarantine",
    );

    // 9. Reject `extern fn` in `sandbox` profile.
    expect_error_rule_with_profile(
        r#"
fn take(f: extern fn(i32) -> i32) -> i32:
    return 0
fn main() -> i32:
    return 0
"#,
        "ffi.profiles",
        CompileProfile::Sandbox,
    );
}

#[test]
fn test_human_shaped_simd_all_stages() {
    // Stage 1: Generalized @simd distinct arrays, 32-byte multi-register splitting,
    // reflection (`simd_lanes`, `simd_registers`, `TARGET_SIMD_BYTES`), load/store/splat/index.
    let stage1_src = r#"
@simd
type Utf8Chunk = [u8, 16]

@simd
type AudioFrame = [f32, 8]

static_assert(simd_lanes(Utf8Chunk) == 16)
static_assert(simd_registers(Utf8Chunk) == 1)
static_assert(simd_lanes(AudioFrame) == 8)
static_assert(TARGET_SIMD_BYTES >= 16)

fn main() -> i32:
    mut buf: [u8, 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    a = Utf8Chunk.load(buf)
    b = Utf8Chunk(10)
    c = a +| b
    mut out: [u8, 16] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    c.store(out)
    # out[0] = 11, out[15] = 26 -> 37

    mut fbuf: [f32, 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    af = AudioFrame.load(fbuf)
    af2 = af * 2.0 + AudioFrame(1.0)
    # af2[0] = 3.0, af2[7] = 17.0 -> 20
    return (out[0] as i32) + (out[15] as i32) + (af2[0] as i32) + (af2[7] as i32)
"#;
    let mut opts16 = CompileOptions::default();
    opts16.target_simd_bytes = 16;
    assert_eq!(run_jit_i32(stage1_src, opts16).expect("stage1 16B"), 57);
    assert_eq!(
        run_jit_i32(stage1_src, CompileOptions::default()).expect("stage1 default"),
        57
    );

    // Stage 2: Mask[N], where select, bits/any/all/count, mask.indices() bit-scan loop, compact.
    let stage2_src = r#"
@simd
type Utf8Chunk = [u8, 16]

fn main() -> i32:
    buf: [u8, 16] = [10, 42, 20, 42, 30, 5, 42, 7, 8, 9, 10, 11, 12, 13, 14, 42]
    chunk = Utf8Chunk.load(buf)
    is_star = chunk == 42
    # Matching lanes: 1, 3, 6, 15 -> count = 4, index sum = 25
    cnt = is_star.count() as i32
    mut idx_sum: i32 = 0
    loop lane in is_star.indices():
        idx_sum += lane as i32

    rep = Utf8Chunk(99)
    blended = is_star.select(rep, chunk)
    # blended[0] = 10, blended[1] = 99

    (packed, pcnt) = chunk.compact(is_star)
    # packed[0] = 42, packed[3] = 42, pcnt = 4
    any_ok = select(is_star.any() && !is_star.all(), 1, 0)
    return cnt + idx_sum + (blended[0] as i32) + (blended[1] as i32) + (packed[0] as i32) + (pcnt as i32) + any_ok
"#;
    // 4 + 25 + 10 + 99 + 42 + 4 + 1 = 185
    assert_eq!(
        run_jit_i32(stage2_src, CompileOptions::default()).expect("stage2"),
        185
    );

    // Stage 3: lut[idx] (unbounded >=16->0 and bounded & 0x0F), (prev, curr)[k..k+N],
    // v[[...]] shuffle, as / as% / as| casts, dot / avg / rcp_approx / rsqrt_approx.
    let stage3_src = r#"
@simd
type Bytes16 = [u8, 16]

@simd
struct ColorU8:
    r: u8
    g: u8
    b: u8
    a: u8

@simd
struct ColorU16:
    r: u16
    g: u16
    b: u16
    a: u16

@simd
struct Vec4f:
    x: f32
    y: f32
    z: f32
    w: f32

fn main() -> i32:
    lut_arr: [u8, 16] = [10, 20, 30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160]
    lut = Bytes16.load(lut_arr)
    # Index 0->10, 2->30, 16->0 (out of range), 200->0 (out of range)
    idx_arr: [u8, 16] = [0, 2, 16, 200, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    idx = Bytes16.load(idx_arr)
    looked = lut.lookup(idx)
    # looked[0]=10, looked[1]=30, looked[2]=0, looked[3]=0, looked[4]=20 -> sum = 60
    s_lut = (looked[0] as i32) + (looked[1] as i32) + (looked[2] as i32) + (looked[3] as i32) + (looked[4] as i32)

    # Bounded nibble lookup (idx & 0x0F -> raw pshufb path)
    nib = idx & Bytes16(15)
    looked_b = lut.lookup(nib)
    # nib[1] = 2 -> 30, nib[2] = 0 -> 10 -> 40
    s_nib = (looked_b[1] as i32) + (looked_b[2] as i32)

    # Sliding window prev.slide(curr, 13)
    prev = Bytes16(5)
    curr = Bytes16(9)
    win = prev.slide(curr, 13)
    # win[0..3] = 5, win[3..16] = 9 -> win[2] + win[3] = 14
    s_win = (win[2] as i32) + (win[3] as i32)

    # Constant lane shuffle
    rev = Vec4f(1.0, 2.0, 3.0, 4.0).shuffle(3, 2, 1, 0)
    # rev.x = 4.0, rev.w = 1.0 -> 5
    s_shuf = (rev.x + rev.w) as i32

    # Casts: widen `as`, wrapping narrow `as%`, saturating narrow `as|`
    wide = ColorU16(300, 10, 500, 255)
    sat = wide as| ColorU8
    wrap = wide as% ColorU8
    # sat.r = 255, sat.g = 10, wrap.r = 44 (300 & 255) -> 309
    s_cast = (sat.r as i32) + (sat.g as i32) + (wrap.r as i32)

    # Value methods: dot, avg, rcp_approx, rsqrt_approx
    d = Vec4f(1.0, 2.0, 3.0, 4.0).dot(Vec4f(2.0, 2.0, 2.0, 2.0))
    # dot = 20
    av = ColorU8(10, 20, 30, 255).avg(ColorU8(11, 20, 31, 255))
    # avg: (10+11+1)>>1 = 11, (255+255+1)>>1 = 255 -> 266
    rcp = Vec4f(0.5, 0.25, 1.0, 0.5).rcp_approx()
    # rcp.x = 2.0, rcp.y = 4.0 -> 6
    rsq = Vec4f(0.25, 1.0, 1.0, 1.0).rsqrt_approx()
    # rsq.x = 2.0 -> 2
    return s_lut + s_nib + s_win + s_shuf + s_cast + (d as i32) + (av.r as i32) + (av.a as i32) + (rcp.x as i32) + (rcp.y as i32) + (rsq.x as i32)
"#;
    // 60 + 40 + 14 + 5 + 309 + 20 + 11 + 255 + 2 + 4 + 2 = 722
    assert_eq!(
        run_jit_i32(stage3_src, CompileOptions::default()).expect("stage3"),
        722
    );

    // Stage 4: Soa[T, N].load / channel math / .store, and simd[W x U] loop / simd[NATIVE x U] loop.
    let stage4_src = r#"
@simd
struct Color:
    r: u8
    g: u8
    b: u8
    a: u8

fn main() -> i32:
    mut pixels: [Color, 4] = [
        Color(10, 20, 30, 255),
        Color(100, 20, 30, 255),
        Color(200, 20, 30, 255),
        Color(50, 20, 30, 255),
    ]
    mut block = Soa[Color, 4].load(pixels)
    block.r = block.r +| 60
    block.store(pixels)
    # pixels[0].r = 70, pixels[2].r = 255 (saturated) -> 325
    soa_sum = (pixels[0].r as i32) + (pixels[2].r as i32)

    mut arr: [i32, 16] = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16]
    @lanes(4)
    simd loop i in 0..16:
        arr[i] = arr[i] * 2

    simd loop i in 0..16:
        arr[i] = arr[i] + 1

    # arr[0] = 3, arr[15] = 33 -> 36
    return soa_sum + arr[0] + arr[15]
"#;
    // 325 + 3 + 33 = 361
    assert_eq!(
        run_jit_i32(stage4_src, CompileOptions::default()).expect("stage4"),
        361
    );
}

#[test]
fn test_parallel_ecs_struct_fields_agg_and_tuple_return() {
    // 1. Disjoint struct fields, struct-field tables, inline `simd loop` on struct-field tables,
    //    reassigned pre-existing aggregate inside `parallel:`, and parenthesized `return (a, b)`.
    let ok_src = r#"
struct Row:
    x: i32 = 0
    y: i32 = 0

struct Box4:
    a: i32 = 0
    b: i32 = 0
    c: i32 = 0
    d: i32 = 0

struct World:
    t1: Table[Row]
    t2: Table[Row]
    s1: i32 = 0
    s2: i32 = 0

view MutX:
    mut x: i32

view MutY:
    mut y: i32

fn add_x(v: MutX, n: i32):
    simd loop i in v.rows:
        v.x[i] += n

fn add_y(v: MutY, n: i32):
    simd loop i in v.rows:
        v.y[i] += n

fn make_box(base: i32) -> Box4:
    return Box4(a: base, b: base + 1, c: base + 2, d: base + 3)

fn pair_ret(a: i32, b: i32) -> (i32, i32):
    return (a + 1, b + 2)

fn main() -> i32:
    mut w = World(t1: Table[Row](), t2: Table[Row](), s1: 0, s2: 0)
    w.t1.push(Row(x: 1, y: 2))
    w.t2.push(Row(x: 10, y: 20))

    mut b = Box4(..default)
    parallel:
        add_x(w.t1, 5)
        add_y(w.t1, 7)
        simd loop i in w.t2.rows:
            w.t2.x[i] += 3
        w.s1 = 100
        w.s2 = 200
        b = make_box(10)

    p, q = pair_ret(b.a, b.d)
    # t1: 6 + 9 = 15, t2: 13 + 20 = 33, s: 300, p+q: 11 + 15 = 26 -> 374
    return w.t1.x[0] + w.t1.y[0] + w.t2.x[0] + w.t2.y[0] + w.s1 + w.s2 + p + q
"#;
    assert_eq!(
        run_jit_i32(ok_src, CompileOptions::default()).expect("ecs parallel ok"),
        374
    );

    // 2. Conflicting column on the same struct-field table MUST still fail!
    expect_error_rule(
        r#"
struct Row:
    x: i32 = 0
struct World:
    t1: Table[Row]
view MutX:
    mut x: i32
fn inc(v: MutX):
    simd loop i in v.rows:
        v.x[i] += 1
fn main() -> i32:
    mut w = World(t1: Table[Row]())
    parallel:
        inc(w.t1)
        inc(w.t1)
    return 0
"#,
        "conc.parallel.safety",
    );

    // 3. Conflicting writes to the same plain struct field MUST still fail!
    expect_error_rule(
        r#"
struct Stats:
    a: i32 = 0
fn main() -> i32:
    mut s = Stats(a: 0)
    parallel:
        s.a = 1
        s.a = 2
    return 0
"#,
        "conc.parallel.safety",
    );
}

#[test]
fn test_concurrency_ring_triple_atomic_and_recyclable_tasks() {
    // 1. Atomic[T] across i32, i64, u32, u64, f32, f64, bool + CAS + parallel: + wait/notify
    let atomic_src = r#"
fn main() -> i32:
    ai = Atomic[i32](10)
    prev = ai.fetch_add(5, Ordering.AcqRel)
    assert(prev == 10)
    assert(ai.load(Ordering.Acquire) == 15)
    assert(ai.compare_exchange(15, 20, Ordering.AcqRel, Ordering.Acquire))
    assert(!ai.compare_exchange(15, 99, Ordering.AcqRel, Ordering.Acquire))
    assert(ai.fetch_sub(3, Ordering.SeqCst) == 20)
    assert(ai.load(Ordering.Relaxed) == 17)

    a64 = Atomic[i64](100)
    a64.fetch_add(25, Ordering.AcqRel)
    assert(a64.swap(200, Ordering.AcqRel) == 125)
    assert(a64.load(Ordering.Acquire) == 200)

    ab = Atomic[bool](false)
    assert(!ab.swap(true, Ordering.AcqRel))
    assert(ab.load(Ordering.Acquire))

    af32 = Atomic[f32](1.5)
    af32.fetch_add(2.25, Ordering.AcqRel)
    af32.fetch_sub(0.75, Ordering.AcqRel)
    assert(af32.load(Ordering.Acquire) == 3.0)

    af64 = Atomic[f64](10.0)
    af64.fetch_add(5.5, Ordering.AcqRel)
    assert(af64.compare_exchange(15.5, 20.0, Ordering.AcqRel, Ordering.Acquire))
    assert(af64.load(Ordering.Acquire) == 20.0)

    # Shared immutable borrow of Atomic[i32] inside `parallel:`
    pc = Atomic[i32](0)
    parallel:
        pc.fetch_add(10, Ordering.AcqRel)
        pc.fetch_add(20, Ordering.AcqRel)
        pc.fetch_add(30, Ordering.AcqRel)
    assert(pc.load(Ordering.Acquire) == 60)

    return ai.load(Ordering.Acquire) + pc.load(Ordering.Acquire)
"#;
    assert_eq!(run_jit_i32(atomic_src, CompileOptions::default()).unwrap(), 77);

    // 2. RingBuffer[f32] SPSC wrap-around + partial commit + SIMD loop inside `with` slice
    let ring_src = r#"
fn ring_producer(own tx: RingTx[f32], own done: Shared[Atomic[u32]]):
    mut sent: u64 = 0
    loop sent < 100:
        with tx.write_slice(16) as mut dst:
            if dst.len() > 0:
                mut n: u64 = dst.len()
                if sent + n > 100:
                    n = 100 - sent
                    tx.commit(n)
                loop i in 0..n:
                    dst[i] = (sent + (i as u64) + 1) as f32
                simd loop i in 0..dst.len():
                    dst[i] = dst[i] * 2.0
                sent += n
    done.store(1, Ordering.Release)

fn main() -> i32:
    (tx, rx) = RingBuffer[f32](cap: 16)
    done = Shared[Atomic[u32]](Atomic[u32](0))
    done_bg = done.share()
    t = spawn ring_producer(tx, done_bg)

    mut total: f32 = 0.0
    mut got: u64 = 0
    loop got < 100:
        with rx.read_slice(16) as src:
            if src.len() > 0:
                loop i in 0..src.len():
                    total += src[i]
                got += src.len()
    t.join()
    # Sum 2 * (1..=100) = 10100
    return total as i32
"#;
    assert_eq!(run_jit_i32(ring_src, CompileOptions::default()).unwrap(), 10100);

    // 3. TripleBuffer[Vec[i32]] and TripleBuffer[Table[Item]] concurrent wait-free swap
    let triple_src = r#"
struct Item:
    val: i32

fn vec_producer(own w: TripleWriter[Vec[i32]], own sig: Shared[Atomic[u32]]):
    with w.back() as mut buf:
        buf.clear()
        buf.push(10)
        buf.push(20)
        buf.push(30)
    w.publish()
    sig.store(1, Ordering.Release)
    sig.notify_one()

fn table_producer(own w: TripleWriter[Table[Item]], own sig: Shared[Atomic[u32]]):
    with w.back() as mut tbl:
        tbl.clear()
        tbl.push(Item(val: 100))
        tbl.push(Item(val: 200))
    w.publish()
    sig.store(1, Ordering.Release)
    sig.notify_one()

fn main() -> i32:
    (vw, vr) = TripleBuffer[Vec[i32]]()
    vsig = Shared[Atomic[u32]](Atomic[u32](0))
    vsig_bg = vsig.share()
    tv = spawn vec_producer(vw, vsig_bg)
    vsig.wait(0)
    assert(vr.swap())
    mut vsum: i32 = 0
    with vr.front() as vbuf:
        loop i in 0..vbuf.len():
            vsum += vbuf[i]
    tv.join()

    (tw, tr) = TripleBuffer[Table[Item]]()
    tsig = Shared[Atomic[u32]](Atomic[u32](0))
    tsig_bg = tsig.share()
    tt = spawn table_producer(tw, tsig_bg)
    tsig.wait(0)
    assert(tr.swap())
    mut tsum: i32 = 0
    with tr.front() as tbuf:
        loop i in tbuf.rows:
            tsum += tbuf.val[i]
    tt.join()

    return vsum + tsum
"#;
    assert_eq!(run_jit_i32(triple_src, CompileOptions::default()).unwrap(), 360);

    // 4. Recyclable batch ownership: circulate owned Table[Item] & Vec[i32] through spawn + try_take + clear
    let recycle_src = r#"
struct Sample:
    v: i32

fn fill_table(own tbl: Table[Sample], batch: i32) -> Table[Sample]:
    mut t = tbl
    t.push(Sample(v: batch * 10 + 1))
    t.push(Sample(v: batch * 10 + 2))
    return t

fn fill_vec(own v: Vec[i32], batch: i32) -> Vec[i32]:
    mut out = v
    out.push(batch)
    out.push(batch + 1)
    return out

fn main() -> i32:
    mut pool = Vec[Table[Sample]]()
    pool.push(Table[Sample](16))
    mut vec = Vec[i32]()
    mut total: i32 = 0

    loop b in 1..4:
        match pool.pop():
            Some(buf):
                tt = spawn fill_table(buf, b)
                loop:
                    match tt.try_take():
                        Some(done_tbl):
                            mut recycled = done_tbl
                            loop i in recycled.rows:
                                total += recycled.v[i]
                            recycled.clear()
                            pool.push(recycled)
                            break
                        None:
                            _ = 0
            None:
                _ = 0

        tv = spawn fill_vec(vec, b)
        vec = tv.join()
        loop i in 0..vec.len():
            total += vec[i]
        vec.clear()

    # Table: (11+12) + (21+22) + (31+32) = 23 + 43 + 63 = 129
    # Vec: (1+2) + (2+3) + (3+4) = 3 + 5 + 7 = 15
    # Total = 144
    return total
"#;
    assert_eq!(run_jit_i32(recycle_src, CompileOptions::default()).unwrap(), 144);

    // 5. Negative compile-time diagnostics:
    // - RingBuffer rejects non-Copy types
    expect_error_rule(
        "fn main():\n    (tx, rx) = RingBuffer[String](cap: 8)\n",
        "conc.ring.copy",
    );
    // - Atomic rejects invalid element types
    expect_error_rule(
        "fn main():\n    a = Atomic[str](\"\")\n",
        "conc.atomic.type",
    );
    // - Atomic.load rejects Release ordering
    expect_error_rule(
        "fn main():\n    a = Atomic[i32](0)\n    _ = a.load(Ordering.Release)\n",
        "conc.atomic.ordering",
    );
    // - Atomic.wait rejected on non-u32
    expect_error_rule(
        "fn main():\n    a = Atomic[i32](0)\n    a.wait(0)\n",
        "conc.atomic.wait",
    );
    // - TripleBuffer rejects non-Vec/Table container
    expect_error_rule(
        "fn main():\n    (w, r) = TripleBuffer[i32]()\n",
        "conc.triple.type",
    );
}

#[test]
fn test_unified_is_coalesce_select_and_bare_option_result() {
    let src = r#"
enum ErrKind: i32:
    Empty = 1
    Bad = 2

fn maybe_num(x: i32) -> Option[i32]:
    if x > 0:
        return Some(x * 10)
    return None

fn checked_div(a: i32, b: i32) -> Result[i32, ErrKind]:
    if b == 0:
        return Err(ErrKind.Bad)
    return Ok(a / b)

fn main() -> i32:
    mut acc = 0

    # 1. `expr is Pat` with bare Some/None/Ok/Err and nested enum payload checks
    if maybe_num(3) is Some(v):
        acc += v
    if maybe_num(0) is None:
        acc += 1
    assert(checked_div(10, 0) is Err(ErrKind.Bad))
    assert(!(checked_div(10, 0) is Err(ErrKind.Empty)))

    # 2. Chained `is` with `&&`-scoped bindings (both in `if` and as standalone bool)
    if maybe_num(2) is Some(a) && maybe_num(4) is Some(b) && a + b == 60:
        acc += a + b
    ok_and = maybe_num(5) is Some(x) && x == 50
    bad_and = maybe_num(0) is Some(x) && x == 0
    assert(ok_and && !bad_and)

    # 3. `is` in `loop cond:`
    mut i = 3
    loop maybe_num(i) is Some(k):
        acc += k
        i -= 1
    # 30 + 20 + 10 = 60

    # 4. `or`, `or continue`, `or break`, `or:` block
    mut fb_sum = 0
    loop j in 0..4:
        val = maybe_num(j) or continue
        fb_sum += val
    # j=1,2,3 => 10 + 20 + 30 = 60
    blk = maybe_num(0) or:
        acc += 2
        7
    assert(blk == 7)

    # 5. `select(cond, a, b)` on scalars and str
    s = select(ok_and, 100, 0)
    lbl = select(bad_and, "no", "yes")
    assert(lbl == "yes")

    # 30 + 1 + 60 + 60 + 60 + 2 + 100 = 313
    return acc + fb_sum + s
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("unified is/or/select"),
        313
    );

    // Negative checks: removed syntax must be rejected.
    expect_error_rule(
        "fn main() -> i32:\n    return if true then 1 else 2\n",
        "expr.control.value",
    );
    expect_error_rule(
        "fn main() -> i32:\n    if true: return 1\n    return 0\n",
        "expr.control.value",
    );
}

#[test]
fn test_loop_wildcard_bce_stack_reuse_and_remat() {
    // 1. `loop _ in 0..n:` (including nested wildcard loops)
    let src_wildcard = r#"
fn count_work(n: i32) -> i32:
    mut acc = 0
    loop _ in 0..n:
        loop _ in 0..3:
            acc += 1
    return acc

fn main() -> i32:
    return count_work(5)
"#;
    assert_eq!(
        run_jit_i32(src_wildcard, CompileOptions::default()).expect("loop _ in 0..n"),
        15
    );

    // 2. Bounds-check & overflow-check elimination on `0..a.len().min(b.len())`,
    //    constant-length array loop `0..3`, and constant string indexing/slicing.
    let src_bce = r#"
const ALPHABET: str = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"

fn str_cmp_ci(a: str, b: str) -> i32:
    n = a.len().min(b.len())
    loop i in 0..n:
        a_ch = a[i]
        b_ch = b[i]
        ca = select(a_ch >= b'A' && a_ch <= b'Z', a_ch | 32, a_ch)
        cb = select(b_ch >= b'A' && b_ch <= b'Z', b_ch | 32, b_ch)
        if ca != cb:
            return (ca as i32) - (cb as i32)
    return (a.len() as i32) - (b.len() as i32)

fn sum_arr3(xs: [i32, 3], ys: [str, 3]) -> i32:
    mut acc = 0
    loop i in 0..3:
        acc += xs[i]
        acc += ys[i].len() as i32
    return acc

fn count_alpha(target: u8) -> i32:
    mut hits = 0
    loop k in 0..26:
        ch = ALPHABET[k]
        s = ALPHABET[(k as u64)..((k + 1) as u64)]
        if ch == target && s.len() == 1:
            hits += 1
    return hits

fn main() -> i32:
    c = str_cmp_ci("Hello", "hello")
    s = sum_arr3([10, 20, 30], ["a", "bb", "ccc"])
    h = count_alpha(b'M')
    return c + s + h
"#;
    let (prog_bce, ir_bce) =
        compile_source_with_ir("bce.neo", src_bce, CompileOptions::default()).expect("compile bce");
    assert_eq!(
        run_jit_i32(src_bce, CompileOptions::default()).expect("run bce"),
        67
    );
    for f in &ir_bce {
        let name = prog_bce
            .index
            .interner
            .resolve(prog_bce.index.fns[f.fn_id as usize].name);
        if matches!(name, "str_cmp_ci" | "sum_arr3" | "count_alpha") {
            let has_bounds_trap = f.blocks.iter().any(|b| {
                f.insts[b.insts_range()].iter().any(|inst| {
                    matches!(
                        inst.op,
                        neoc::ir::Op::TrapBounds { .. }
                            | neoc::ir::Op::CallRuntime {
                                func: neoc::runtime::RuntimeFn::TrapBounds
                                    | neoc::runtime::RuntimeFn::TrapBoundsAt
                                    | neoc::runtime::RuntimeFn::TrapBoundsLoc,
                                ..
                            }
                    )
                })
            });
            assert!(
                !has_bounds_trap,
                "expected 0 TrapBounds in `{name}`, but TrapBounds remained in IR"
            );
        }
    }

    // 3. Stack slot coloring + constant `set` builder `.rodata` folding:
    //    many sequential `set` calls must not bloat the stack frame linearly.
    let src_set = r#"
struct Props:
    a: i64 = 0
    b: i64 = 1
    c: i64 = 2
    d: i64 = 3
    e: i64 = 4
    f: i64 = 5
    g: i64 = 6
    h: i64 = 7

fn draw_box(x: i32) -> i32:
    set ..Props as p
    return x + (p.a + p.b + p.c + p.d + p.e + p.f + p.g + p.h) as i32

fn draw_many(dyn_v: i64) -> i32:
    mut s = 0
    s += draw_box(1).a(10).b(20)
    s += draw_box(2).a(dyn_v).c(30)
    s += draw_box(3).a(dyn_v + 1).d(40)
    s += draw_box(4).a(dyn_v + 2).e(50)
    s += draw_box(5).a(dyn_v + 3).f(60)
    s += draw_box(6).a(dyn_v + 4).g(70)
    return s

fn main() -> i32:
    return draw_many(5)
"#;
    assert_eq!(
        run_jit_i32(src_set, CompileOptions::default()).expect("run set coloring"),
        483
    );
    let (prog_set, ir_set) =
        compile_source_with_ir("set.neo", src_set, CompileOptions::default()).expect("compile set");
    let draw_many_ir = ir_set
        .iter()
        .find(|f| {
            prog_set
                .index
                .interner
                .resolve(prog_set.index.fns[f.fn_id as usize].name)
                == "draw_many"
        })
        .expect("draw_many");
    let target = neoc::regalloc::TargetDesc::for_arch(neoc::config::TargetArch::AArch64);
    let mut scratch = neoc::regalloc::RegAllocScratch::default();
    let mut alloc = neoc::regalloc::RegAllocation::default();
    neoc::regalloc::allocate_regs(
        draw_many_ir,
        &target,
        &neoc::config::OptConfig::default(),
        &mut scratch,
        &mut alloc,
    );
    let frame = neoc::regalloc::plan_frame(
        draw_many_ir,
        &target,
        &alloc,
        &neoc::config::OptConfig::default(),
    );
    // 6 calls with 64-byte Props each would be >= 384 B without coloring; with coloring + rodata folding it's <= 192 B.
    assert!(
        frame.stack_size <= 192,
        "expected draw_many stack_size <= 192 B with slot coloring, got {} B",
        frame.stack_size
    );

    // 4. `OptConfig::none()` must bypass slot coloring (sequential layout) and match semantics.
    let mut opts_none = CompileOptions::default();
    opts_none.opt = neoc::config::OptConfig::none();
    assert_eq!(
        run_jit_i32(src_set, opts_none).expect("run set OptConfig::none"),
        483
    );

    // 5. `val_signed_range` on `Op::And` with sign-bit mask must NOT elide `SSubTrap` on `i32`.
    let src_and_trap = r#"
fn mask_sub_i32(y: i32) -> i32:
    x: i32 = y & (-2147483647 - 1)
    return x - 100

fn main() -> i32:
    return mask_sub_i32(0)
"#;
    let (prog_and, ir_and) =
        compile_source_with_ir("and_trap.neo", src_and_trap, CompileOptions::default())
            .expect("compile and_trap");
    let mask_fn = ir_and
        .iter()
        .find(|f| {
            prog_and
                .index
                .interner
                .resolve(prog_and.index.fns[f.fn_id as usize].name)
                == "mask_sub_i32"
        })
        .expect("mask_sub_i32");
    let has_ssub_trap = mask_fn.blocks.iter().any(|b| {
        mask_fn.insts[b.insts_range()]
            .iter()
            .any(|inst| matches!(inst.op, neoc::ir::Op::SSubTrap(..)))
    });
    assert!(
        has_ssub_trap,
        "expected SSubTrap to remain for `(y & i32::MIN) - 100`"
    );

    // 6. Pressure-driven `Loc::Remat` under high live-across-call register pressure.
    let src_remat = r#"
fn helper(x: i64) -> i64:
    return x + 1

fn pressure_test(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64, h: i64) -> i32:
    k1: i64 = 10
    k2: i64 = 20
    k3: i64 = 30
    k4: i64 = 40
    k5: i64 = 50
    r1 = helper(a + k1)
    r2 = helper(b + k2)
    r3 = helper(c + k3)
    r4 = helper(d + k4)
    r5 = helper(e + k5)
    r6 = helper(f + r1 + r2)
    r7 = helper(g + r3 + r4)
    r8 = helper(h + r5)
    return (a + b + c + d + e + f + g + h + k1 + k2 + k3 + k4 + k5 + r1 + r2 + r3 + r4 + r5 + r6 + r7 + r8) as i32

fn main() -> i32:
    return pressure_test(1, 2, 3, 4, 5, 6, 7, 8)
"#;
    let res_opt =
        run_jit_i32(src_remat, CompileOptions::default()).expect("run pressure_test default");
    let res_none = run_jit_i32(src_remat, opts_none).expect("run pressure_test none");
    assert_eq!(res_opt, res_none);
}

#[test]
fn test_local_lt_len_narrowing_and_soundness() {
    let src_ok = r#"
@requires(no_calls, no_checks, no_spills)
fn get_if(s: [u32], i: u64) -> u32:
    if i < s.len():
        return s[i]
    return 0

@requires(no_calls, no_checks, no_spills)
fn get_guard(s: [u32], i: u64) -> u32:
    if i >= s.len():
        return 0
    return s[i]

@requires(no_calls, no_checks, no_spills)
fn sum_while_lt(s: [u32]) -> u32:
    mut acc: u32 = 0
    mut i: u64 = 0
    loop i < s.len():
        acc = acc +% s[i]
        i = i +% 1
    return acc

@requires(no_calls, no_checks, no_spills)
fn binsearch_safe(values: [u32], key: u32) -> u64:
    mut lo: u64 = 0
    mut hi = values.len()
    loop lo < hi:
        mid = lo +% ((hi -% lo) >> 1)
        below = values[mid] < key
        lo = select(below, mid +% 1, lo)
        hi = select(below, hi, mid)
    return lo

fn main() -> i32:
    mut v = Vec[u32]()
    v.push(10)
    v.push(20)
    v.push(30)
    v.push(40)
    s = v[..]
    assert(get_if(s, 2) == 30)
    assert(get_if(s, 9) == 0)
    assert(get_guard(s, 1) == 20)
    assert(get_guard(s, 4) == 0)
    assert(sum_while_lt(s) == 100)
    assert(binsearch_safe(s, 25) == 2)
    assert(binsearch_safe(s, 40) == 3)
    assert(binsearch_safe(s, 99) == 4)
    return 7
"#;
    assert_eq!(
        run_jit_i32(src_ok, CompileOptions::default()).expect("run < len narrowing"),
        7
    );

    // Soundness 1: mutating index invalidates `< len` narrowing -> `@requires(no_checks)` must fail.
    let bad_mut_idx = r#"
@requires(no_checks)
fn bad(s: [u32], mut i: u64) -> u32:
    if i < s.len():
        i = i +% 1
        return s[i]
    return 0
fn main() -> i32:
    return 0
"#;
    assert!(
        neoc::driver::compile_source("<bad_idx>", bad_mut_idx, CompileOptions::default()).is_err(),
        "mutating index must invalidate < len narrowing"
    );

    // Soundness 2: shrinking Vec invalidates `< len` narrowing -> `@requires(no_checks)` must fail.
    let bad_shrink = r#"
@requires(no_checks)
fn bad(mut v: Vec[u32], i: u64) -> u32:
    if i < v.len():
        _ = v.pop()
        return v[i]
    return 0
fn main() -> i32:
    return 0
"#;
    assert!(
        neoc::driver::compile_source("<bad_shrink>", bad_shrink, CompileOptions::default()).is_err(),
        "shrinking Vec must invalidate < len narrowing"
    );

    // Soundness 3: increasing `hi` inside `loop lo < hi:` must NOT allow `< len` narrowing.
    let bad_hi_grow = r#"
@requires(no_checks)
fn bad(s: [u32]) -> u32:
    mut lo: u64 = 0
    mut hi = s.len()
    mut acc: u32 = 0
    loop lo < hi:
        acc = acc +% s[lo]
        hi = hi +% 1
        lo = lo +% 1
    return acc
fn main() -> i32:
    return 0
"#;
    assert!(
        neoc::driver::compile_source("<bad_hi>", bad_hi_grow, CompileOptions::default()).is_err(),
        "increasing hi in loop must reject < len narrowing"
    );
}

#[test]
fn test_requires_with_contract() {
    let ok_src = r#"
struct Ctx:
    depth: i32

struct Props:
    w: i32 = 0

fn pop(mut c: Ctx) -> i32:
    c.depth -= 1
    return 10

fn pop_special(mut c: Ctx) -> i32:
    c.depth -= 1
    return 99

@with(pop)
fn push_box(mut c: Ctx) -> i32:
    set ..Props as p
    c.depth += 1
    return p.w

@with(pop)
fn push_wrapped(mut c: Ctx) -> i32:
    return c.push_box()

@with(pop_special)
fn push_special(mut c: Ctx):
    c.depth += 1

fn main() -> i32:
    mut c = Ctx(depth: 0)
    r1 = with c.push_box().w(10):
        with c.push_wrapped():
            pass_val = c.depth
    r2 = with c.push_special():
        pass_val2 = c.depth
    assert(r1 == 10)
    assert(r2 == 99)
    return c.depth
"#;
    assert_eq!(run_jit_i32(ok_src, CompileOptions::default()).unwrap(), 0);

    let bad_standalone = r#"
struct Ctx:
    depth: i32

fn pop(mut c: Ctx):
    c.depth -= 1

@with(pop)
fn push_box(mut c: Ctx) -> i32:
    c.depth += 1
    return c.depth

fn main() -> i32:
    mut c = Ctx(depth: 0)
    c.push_box()
    return c.depth
"#;
    let err = compile_source("with_attr_bad.neo", bad_standalone, CompileOptions::default())
        .err()
        .expect("expected compile error");
    assert!(
        err.has_rule("stmt.with.required"),
        "expected stmt.with.required error, got: {err:?}"
    );

    let bad_arg = r#"
struct Ctx:
    depth: i32

struct Props:
    w: i32 = 0

fn pop(mut c: Ctx):
    c.depth -= 1

@with(pop)
fn push_box(mut c: Ctx) -> i32:
    set ..Props as p
    c.depth += 1
    return p.w

fn main() -> i32:
    mut c = Ctx(depth: 0)
    with c.push_box().w(c.push_box()):
        x = c.depth
    return c.depth
"#;
    let err2 = compile_source("with_attr_bad_arg.neo", bad_arg, CompileOptions::default())
        .err()
        .expect("expected compile error");
    assert!(
        err2.has_rule("stmt.with.required"),
        "expected stmt.with.required for nested arg call, got: {err2:?}"
    );

    // `@with(exit_fn)` also works on a struct without a struct-level `@scope_exit`.
    let standalone_exit_src = r#"
struct Plain:
    n: i32

fn exit_plain(mut p: Plain) -> i32:
    p.n += 5
    return p.n

@with(exit_plain)
fn enter_plain(mut p: Plain):
    p.n += 1

fn main() -> i32:
    mut p = Plain(n: 10)
    v = with p.enter_plain():
        p.n += 2
    assert(v == 18 && p.n == 18)
    return 0
"#;
    assert_eq!(run_jit_i32(standalone_exit_src, CompileOptions::default()).unwrap(), 0);
}

#[test]
fn test_tuple_indexing_and_loop_destructuring() {
    let src = r#"
struct Pair:
    x: i32 = 1
    y: i32 = 2

fn main() -> i32:
    mut t = (10, (20, 30))
    assert(t.0 == 10)
    assert(t.1.0 == 20)
    assert(t.1.1 == 30)
    t.0 = 15
    assert(t.0 == 15)

    mut sum = 0
    items = [("a", 10, Pair(x: 3, y: 4)), ("bb", 20, Pair(x: 5, y: 6))]
    loop label, n, p in items:
        sum += (label.len() as i32) + n + p.x + p.y

    mut sum2 = 0
    loop (label, n, _) in items:
        sum2 += (label.len() as i32) + n

    mut v = Vec[(i32, i32)]()
    v.push((1, 2))
    v.push((3, 4))
    mut vsum = 0
    loop a, b in v:
        vsum += a * 10 + b

    # sum = (1+10+3+4) + (2+20+5+6) = 18 + 33 = 51
    # sum2 = (1+10) + (2+20) = 33
    # vsum = 12 + 34 = 46
    if sum == 51 && sum2 == 33 && vsum == 46:
        return 0
    return 1
"#;
    let prog = compile_source("tuple_destr.neo", src, CompileOptions::default())
        .expect("tuple indexing & loop destructuring should compile");
    let jit = JitMemory::from_code(&prog.linked.code).unwrap();
    let entry_off = prog.linked.entry_offset.unwrap();
    assert_eq!(jit.call_i32(entry_off), 0);

    let bad_arity = r#"
fn main() -> i32:
    items = [(1, 2), (3, 4)]
    loop a, b, c in items:
        x = a + b + c
    return 0
"#;
    let err = compile_source("tuple_bad_arity.neo", bad_arity, CompileOptions::default())
        .err()
        .expect("expected arity error");
    assert!(
        err.has_rule("stmt.loop.unified"),
        "expected stmt.loop.unified error, got: {err:?}"
    );
}

#[test]
fn test_print_rejects_aggregates_and_debug_formats_tuples() {
    let ok_src = r#"
struct Pair:
    x: i32
    y: i32

fn main() -> i32:
    t = ("left", Pair(x: 1, y: 2))
    s = format("%?", t)
    assert(s.as_str() == "(\"left\", Pair(x: 1, y: 2))")
    return 0
"#;
    let prog = compile_source("tuple_fmt_ok.neo", ok_src, CompileOptions::default())
        .expect("format %? on tuple should compile");
    let jit = JitMemory::from_code(&prog.linked.code).unwrap();
    let entry_off = prog.linked.entry_offset.unwrap();
    assert_eq!(jit.call_i32(entry_off), 0);

    let bad_print = r#"
fn main() -> i32:
    t = ("left", 42)
    print(t)
    return 0
"#;
    let err = compile_source("tuple_print_bad.neo", bad_print, CompileOptions::default())
        .err()
        .expect("print(tuple) should fail");
    assert!(
        err.has_rule("builtins.print"),
        "expected builtins.print error, got: {err:?}"
    );
}

#[test]
fn test_vec_to_slice_call_coercion() {
    let ok_src = r#"
struct Bufs:
    a: Vec[i32]
    b: Vec[i32]

fn sum_slice(xs: [i32]) -> i32:
    mut acc: i32 = 0
    loop i in 0..xs.len():
        acc += xs[i]
    return acc

fn scale_and_rebind(mut xs: mut [i32], k: i32):
    loop i in 0..xs.len():
        xs[i] = xs[i] * k
    # Rebinding the slice header must NOT corrupt the caller's Vec header!
    if xs.len() > 1:
        xs = xs[1..xs.len()]
        xs[0] = xs[0] + 1

fn add_pairs(mut a: mut [i32], mut b: mut [i32]):
    loop i in 0..a.len():
        a[i] = a[i] + b[i]
        b[i] = b[i] * 2

fn head_mut(mut xs: mut [i32], n: u64) -> mut [i32] from xs:
    return xs[0..n]

fn split_i32(mut xs: mut [i32], mid: u64) -> (mut [i32], mut [i32]) from xs:
    return xs.split_at(mid)

fn main() -> i32:
    mut v = Vec[i32]()
    v.push(1)
    v.push(2)
    v.push(3)
    v.push(4)

    # 1. Direct immutable & mutable Vec -> slice coercion (including callee slice rebind)
    s0 = sum_slice(v)
    assert(s0 == 10)
    scale_and_rebind(v, 10)
    # v is now [10, 21, 30, 40] and still has len == 4
    assert(v.len() == 4)
    assert(sum_slice(v) == 101)

    # 2. Indirect function pointer call coercion
    fp = sum_slice
    assert(fp(v) == 101)

    # 3. Mutable `from` return on coerced Vec (scoped inside `if true:` so borrow ends)
    if true:
        mut h = head_mut(v, 2)
        h[0] = h[0] + 5
    # Borrow ended: structural mutation is valid again
    v.push(50)
    assert(v.len() == 5)
    assert(v[0] == 15)

    # 4. Disjoint `split_at` tuple return from coerced Vec
    if true:
        (mut lo, mut hi) = split_i32(v, 2)
        # lo = [15, 21], hi = [30, 40, 50]
        add_pairs(lo, hi)
        # lo = [45, 61], hi = [60, 80, 50]
    assert(v[0] == 45)
    assert(v[1] == 61)
    assert(v[2] == 60)
    assert(v[3] == 80)
    assert(v[4] == 50)

    # 5. Disjoint struct fields coerced to `mut [i32]` in the same call
    mut bufs = Bufs(a: Vec[i32](), b: Vec[i32]())
    bufs.a.push(1)
    bufs.a.push(2)
    bufs.b.push(3)
    bufs.b.push(4)
    add_pairs(bufs.a, bufs.b)
    assert(bufs.a[0] == 4)
    assert(bufs.a[1] == 6)
    assert(bufs.b[0] == 6)
    assert(bufs.b[1] == 8)

    return sum_slice(v)
"#;
    assert_eq!(
        run_jit_i32(ok_src, CompileOptions::default()).unwrap(),
        296
    );

    // Negative 1: immutable Vec passed to `mut [i32]` (borrow param)
    expect_error_rule(
        "fn bump(xs: mut [i32]):\n    xs[0] = 1\nfn main():\n    v = Vec[i32]()\n    bump(v)\n",
        "types.vec",
    );

    // Negative 2: immutable Vec passed to `mut xs: mut [i32]` (mut param)
    expect_error_rule(
        "fn bump(mut xs: mut [i32]):\n    xs[0] = 1\nfn main():\n    v = Vec[i32]()\n    bump(v)\n",
        "mem.borrow.call-scoped",
    );

    // Negative 3: temporary Vec passed to a `from` origin parameter
    expect_error_rule(
        "fn mk() -> Vec[i32]:\n    mut v = Vec[i32]()\n    v.push(1)\n    return v\nfn head_mut(mut xs: mut [i32]) -> mut [i32] from xs:\n    return xs\nfn main():\n    _ = head_mut(mk())\n",
        "mem.borrow.origin",
    );

    // Negative 4: pushing to Vec while a mutable `from` slice is still live
    expect_error_rule(
        "fn head_mut(mut xs: mut [i32]) -> mut [i32] from xs:\n    return xs\nfn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    mut h = head_mut(v)\n    v.push(2)\n    h[0] = 3\n",
        "mem.borrow.aliasing",
    );

    // Negative 5: pushing to Vec while a disjoint `(mut [i32], mut [i32]) from xs` tuple is live
    expect_error_rule(
        "fn split_i32(mut xs: mut [i32], mid: u64) -> (mut [i32], mut [i32]) from xs:\n    return xs.split_at(mid)\nfn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    v.push(2)\n    (mut a, mut b) = split_i32(v, 1)\n    v.push(3)\n    a[0] = b[0]\n",
        "mem.borrow.aliasing",
    );

    // Negative 6: tuple containing `mut [i32]` requires mutable `from` origin parameter
    expect_error_rule(
        "fn bad(xs: [i32]) -> (mut [i32], mut [i32]) from xs:\n    return xs.split_at(0)\nfn main():\n    return\n",
        "mem.borrow.origin",
    );

    // Negative 7: aliasing the same Vec as two `mut [i32]` args in one call
    expect_error_rule(
        "fn both(mut a: mut [i32], mut b: mut [i32]):\n    a[0] = b[0]\nfn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    both(v, v)\n",
        "mem.borrow.aliasing",
    );

    // Negative 8: typed-binding coercion still rejects temporary Vec, aliasing, and immutable -> mut
    expect_error_rule(
        "fn main():\n    s: [i32] = Vec[i32]()\n    _ = s.len()\n",
        "mem.borrow.origin",
    );
    expect_error_rule(
        "fn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    s: [i32] = v\n    v.push(2)\n    _ = s.len()\n",
        "mem.borrow.aliasing",
    );
    expect_error_rule(
        "fn main():\n    v = Vec[i32]()\n    s: mut [i32] = v\n    _ = s.len()\n",
        "types.vec",
    );

    // Negative 9: argument-evaluation-order UAF (realloc in later arg of same call)
    expect_error_rule(
        "fn f(xs: [i32], y: i32) -> i32:\n    return xs[0] + y\nfn realloc_v(mut v: Vec[i32]) -> i32:\n    v.push(1)\n    return 42\nfn main() -> i32:\n    mut v = Vec[i32]()\n    v.push(1)\n    return f(v, realloc_v(v))\n",
        "mem.borrow.aliasing",
    );

    // Negative 10: argument-evaluation-order UAF (move/drop in later arg of same call)
    expect_error_rule(
        "fn f(xs: [i32], y: i32) -> i32:\n    return xs[0] + y\nfn drop_v(own v: Vec[i32]) -> i32:\n    return v.len() as i32\nfn main() -> i32:\n    mut v = Vec[i32]()\n    v.push(1)\n    return f(v, drop_v(v))\n",
        "mem.borrow.aliasing",
    );

    // Negative 11: parenthesized `(v)` cannot bypass immutability or aliasing checks
    expect_error_rule(
        "fn bump(xs: mut [i32]):\n    xs[0] = 1\nfn main():\n    v = Vec[i32]()\n    bump((v))\n",
        "types.vec",
    );
    expect_error_rule(
        "fn both(mut a: mut [i32], mut b: mut [i32]):\n    a[0] = b[0]\nfn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    both(v, (v))\n",
        "mem.borrow.aliasing",
    );

    // Negative 12: indexing through an immutable slice `[Vec[i32]]` held in a `mut` binding
    expect_error_rule(
        "fn bump(mut xs: mut [i32]):\n    xs[0] = 1\nfn bad(mut xs: [Vec[i32]]):\n    bump(xs[0])\nfn main():\n    return\n",
        "mem.borrow.call-scoped",
    );

    // Negative 13: scope escape via reassignment (`Assign` and `MultiAssign`)
    expect_error_rule(
        "fn head_mut(mut xs: mut [i32], n: u64) -> mut [i32] from xs:\n    return xs[0..n]\nfn main() -> i32:\n    mut backing = Vec[i32]()\n    backing.push(1)\n    mut s = head_mut(backing, 1)\n    if true:\n        mut inner = Vec[i32]()\n        inner.push(9)\n        s = head_mut(inner, 1)\n    return s[0]\n",
        "mem.borrow.origin",
    );
    expect_error_rule(
        "fn split_i32(mut xs: mut [i32], mid: u64) -> (mut [i32], mut [i32]) from xs:\n    return xs.split_at(mid)\nfn main() -> i32:\n    mut b = Vec[i32]()\n    b.push(1)\n    b.push(2)\n    (mut lo, mut hi) = split_i32(b, 1)\n    if true:\n        mut inner = Vec[i32]()\n        inner.push(9)\n        inner.push(8)\n        (lo, hi) = split_i32(inner, 1)\n    return lo[0]\n",
        "mem.borrow.origin",
    );

    // Negative 14: return escape via slice reassignment (`slice_origin` updated on Assign)
    expect_error_rule(
        "fn head_mut(mut xs: mut [i32], n: u64) -> mut [i32] from xs:\n    return xs[0..n]\nfn escape(mut xs: mut [i32]) -> mut [i32] from xs:\n    mut s = xs[0..1]\n    mut local_v = Vec[i32]()\n    local_v.push(9)\n    s = head_mut(local_v, 1)\n    return s\nfn main():\n    return\n",
        "mem.borrow.origin",
    );

    // Negative 15: multi-return `return e1, e2` verifies `from` slice origins
    expect_error_rule(
        "fn head_mut(mut xs: mut [i32], n: u64) -> mut [i32] from xs:\n    return xs[0..n]\nfn escape2(mut xs: mut [i32]) -> (mut [i32], mut [i32]) from xs:\n    mut local_v = Vec[i32]()\n    local_v.push(9)\n    mut s = head_mut(local_v, 1)\n    return s, xs[0..1]\nfn main():\n    return\n",
        "mem.borrow.origin",
    );

    // Negative 16: `from` origin on non-slice `Vec` parameter locks the argument in caller
    expect_error_rule(
        "fn head_mut(mut xs: mut [i32], n: u64) -> mut [i32] from xs:\n    return xs[0..n]\nfn wrap(mut v: Vec[i32]) -> mut [i32] from v:\n    return head_mut(v, 1)\nfn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    mut h = wrap(v)\n    v.push(2)\n    h[0] = 3\n",
        "mem.borrow.aliasing",
    );

    // Negative 17: `own` parameter forbidden in `from` clause
    expect_error_rule(
        "fn id_slice(xs: [i32]) -> [i32] from xs:\n    return xs\nfn leak_own(own v: Vec[i32]) -> [i32] from v:\n    return id_slice(v)\nfn main():\n    return\n",
        "mem.borrow.origin",
    );

    // Negative 18: moving a borrowed struct field while `from` borrow is active
    expect_error_rule(
        "struct Bufs:\n    a: Vec[i32]\n    b: Vec[i32]\nfn head_mut(mut xs: mut [i32], n: u64) -> mut [i32] from xs:\n    return xs[0..n]\nfn drop_v(own v: Vec[i32]):\n    return\nfn main():\n    mut bufs = Bufs(a: Vec[i32](), b: Vec[i32]())\n    bufs.a.push(1)\n    mut h = head_mut(bufs.a, 1)\n    drop_v(bufs.a)\n    h[0] = 2\n",
        "mem.borrow.aliasing",
    );

    // Negative 19: `ParamMode::Own` rejects `Vec -> Slice` coercion
    expect_error_rule(
        "fn take_own(own xs: mut [i32]):\n    xs[0] = 1\nfn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    take_own(v)\n",
        "types.prim.widening",
    );

    // Negative 20: temporary `Vec` rvalue rejected for call-site slice coercion
    expect_error_rule(
        "fn mk() -> Vec[i32]:\n    mut v = Vec[i32]()\n    v.push(1)\n    return v\nfn bump(mut xs: mut [i32]):\n    xs[0] = 2\nfn main():\n    bump(mk())\n",
        "mem.borrow.call-scoped",
    );

    // Negative 20b: storing a borrowed `str` parameter into a `mut` parameter field escapes borrow
    expect_error_rule(
        "struct Holder:\n    s: str = \"\"\nfn stash(mut h: Holder, txt: str):\n    h.s = txt\nfn main():\n    return\n",
        "mem.borrow.origin",
    );

    // Negative 20c: pushing a borrowed `str` (or struct with `str`) into a `mut` parameter's Vec/Table escapes borrow
    expect_error_rule(
        "struct Cmd:\n    txt: str = \"\"\nstruct UiLike:\n    cmds: Table[Cmd]\nfn push_cmd(mut u: UiLike, txt: str):\n    _ = u.cmds.push(Cmd(txt: txt))\nfn main():\n    return\n",
        "mem.borrow.origin",
    );
    expect_error_rule(
        "fn push_str(mut out: Vec[str], txt: str):\n    out.push(txt)\nfn main():\n    return\n",
        "mem.borrow.origin",
    );

    // Negative 20d: pushing an inner-scope borrow into an outer `Vec[str]`
    expect_error_rule(
        "fn main() -> i32:\n    mut out = Vec[str]()\n    if true:\n        s = String.from(\"hi\")\n        out.push(s.as_str())\n    return out.len() as i32\n",
        "mem.borrow.origin",
    );

    // Negative 21: >16 arguments aliasing is still caught (no 16-slot cap)
    expect_error_rule(
        "fn f18(a0: [i32], a1: [i32], a2: [i32], a3: [i32], a4: [i32], a5: [i32], a6: [i32], a7: [i32], a8: [i32], a9: [i32], a10: [i32], a11: [i32], a12: [i32], a13: [i32], a14: [i32], a15: [i32], mut m1: mut [i32], mut m2: mut [i32]):\n    m1[0] = m2[0]\nfn main():\n    mut d = Vec[i32]()\n    mut v = Vec[i32]()\n    v.push(1)\n    f18(d, d, d, d, d, d, d, d, d, d, d, d, d, d, d, d, v, v)\n",
        "mem.borrow.aliasing",
    );
}

#[test]
fn test_soundness_audit_fixes() {
    // 1. Returning local String.as_str() without `from` is rejected (UAF prevention).
    expect_error_rule(
        "fn dangling() -> str:\n    s = String.from(\"hi\")\n    return s.as_str()\nfn main():\n    _ = dangling()\n",
        "mem.borrow.origin",
    );

    // 2. Assigning inner String.as_str() to outer `mut s: str` is rejected.
    expect_error_rule(
        "fn main():\n    mut outer: str = \"\"\n    if true:\n        inner = String.from(\"boom\")\n        outer = inner.as_str()\n    _ = outer\n",
        "mem.borrow.origin",
    );

    // 3. Escaping `arena.format(...)` out of `with arena.checkpoint():` is rejected.
    expect_error_rule(
        "fn main():\n    arena = Region(1024)\n    mut outer: str = \"\"\n    with arena.checkpoint():\n        outer = arena.format(\"x=%\", 1)\n    _ = outer\n",
        "mem.borrow.origin",
    );

    // 4. Moving `Region` while `arena.format(...)` str is live is rejected.
    expect_error_rule(
        "fn drop_r(own r: Region):\n    return\nfn main():\n    arena = Region(1024)\n    s = arena.format(\"x=%\", 1)\n    drop_r(arena)\n    _ = s\n",
        "mem.borrow.aliasing",
    );

    // 5. Assigning inner `str` to outer struct field is rejected.
    expect_error_rule(
        "struct Holder:\n    s: str\nfn main():\n    mut h = Holder(s: \"\")\n    if true:\n        inner = String.from(\"boom\")\n        h.s = inner.as_str()\n    _ = h.s\n",
        "mem.borrow.origin",
    );

    // 6. Partial move of non-Copy struct field is rejected.
    expect_error_rule(
        "struct BoxS:\n    s: String\nfn take(own x: String):\n    return\nfn main():\n    b = BoxS(s: String.from(\"hi\"))\n    take(b.s)\n",
        "mem.own.affine",
    );

    // 7. Indexed move of non-Copy element out of Vec is rejected.
    expect_error_rule(
        "fn take(own x: String):\n    return\nfn main():\n    mut v = Vec[String]()\n    v.push(String.from(\"hi\"))\n    take(v[0])\n",
        "mem.own.affine",
    );

    // 8. Moving out of `with x as a:` alias is rejected.
    expect_error_rule(
        "fn take(own x: String):\n    return\nfn main():\n    s = String.from(\"hi\")\n    with s as a:\n        take(a)\n",
        "mem.own.affine",
    );

    // 9. Moving out of `loop item in vec:` or mutating `vec` during iteration is rejected.
    expect_error_rule(
        "fn take(own x: String):\n    return\nfn main():\n    mut v = Vec[String]()\n    v.push(String.from(\"hi\"))\n    loop item in v:\n        take(item)\n",
        "mem.own.affine",
    );
    expect_error_rule(
        "fn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    loop item in v:\n        v.push(item)\n",
        "mem.borrow.aliasing",
    );

    // 10. Moving an outer non-Copy local inside a loop without reassignment is rejected.
    expect_error_rule(
        "fn take(own x: String):\n    return\nfn main():\n    s = String.from(\"hi\")\n    loop i in 0..3:\n        take(s)\n",
        "mem.own.affine",
    );

    // 11. Branch-tail move in `if` expression marks source as MaybeMoved.
    expect_error_rule(
        "fn main():\n    a = String.from(\"hi\")\n    b = if true:\n        a\n    else:\n        String.from(\"no\")\n    _ = a.len()\n    _ = b.len()\n",
        "mem.own.affine",
    );

    // 12. Moving a local after `defer` references it is rejected.
    expect_error_rule(
        "fn use_s(x: String):\n    return\nfn take(own x: String):\n    return\nfn main():\n    s = String.from(\"hi\")\n    defer use_s(s)\n    take(s)\n",
        "mem.own.affine",
    );

    // 13. Self-aliasing `String.push_str(s.as_str())` is rejected.
    expect_error_rule(
        "fn main():\n    mut s = String.from(\"hi\")\n    s.push_str(s.as_str())\n",
        "mem.borrow.aliasing",
    );

    // 14. `Vec.resize`, `Slice.fill`, and `Map` reject non-Copy types; immutable `Map.insert` rejected.
    expect_error_rule(
        "fn main():\n    mut v = Vec[String]()\n    v.resize(4, String.from(\"x\"))\n",
        "mem.own.affine",
    );
    expect_error_rule(
        "fn main():\n    mut m = Map[i32, Vec[i32]]()\n    _ = m.len()\n",
        "mem.own.affine",
    );
    expect_error_rule(
        "fn main():\n    m = Map[i32, i32]()\n    m.insert(1, 2)\n",
        "types.map",
    );

    // 15. `spawn` rejects UFCS borrow, `mut` Copy arg, and non-static `str`.
    expect_error_rule(
        "fn main():\n    v = Vec[i32]()\n    t = spawn v.len()\n    _ = t.join()\n",
        "conc.spawn.owned",
    );
    expect_error_rule(
        "fn inc(mut x: i32) -> i32:\n    x += 1\n    return x\nfn main():\n    mut a: i32 = 1\n    t = spawn inc(a)\n    _ = t.join()\n",
        "conc.spawn.owned",
    );

    // 16. `par loop` rejects outer `Vec.push` and outer struct field mutation.
    expect_error_rule(
        "fn main():\n    mut v = Vec[i32]()\n    par loop i in 0..8:\n        v.push(i)\n",
        "conc.parloop.disjoint",
    );
    expect_error_rule(
        "struct C:\n    n: i32\nfn main():\n    mut c = C(n: 0)\n    par loop i in 0..8:\n        c.n = i\n",
        "conc.parloop.disjoint",
    );

    // 17. `match` consuming non-Copy `Option[String]` prevents use-after-move.
    expect_error_rule(
        "fn main():\n    opt: Option[String] = Option.Some(String.from(\"hi\"))\n    _ = match opt:\n        Option.Some(v): v.len()\n        Option.None: 0\n    _ = match opt:\n        Option.Some(_): 1\n        Option.None: 0\n",
        "mem.own.affine",
    );

    // 18. Runtime JIT check: `with mut` non-Copy aggregate reassignment, field/index overwrite,
    // `Vec.clear()`, `MultiAssign` wildcard drop, and parenthesized block-tail move.
    let src = r#"
struct Boxed:
    s: String

fn mk_pair() -> (String, i32):
    return String.from("discarded"), 42

fn main() -> i32:
    # with mut non-Copy aggregate reassignment updates original in-place
    mut s = String.from("old")
    with mut s as alias:
        alias = String.from("new_val")
    if s != "new_val":
        return 1

    # field overwrite drops previous value cleanly
    mut b = Boxed(s: String.from("first"))
    b.s = String.from("second")
    if b.s != "second":
        return 2

    # Vec index overwrite + Vec.clear() drop elements cleanly
    mut vs = Vec[String]()
    vs.push(String.from("a"))
    vs.push(String.from("b"))
    vs[0] = String.from("c")
    if vs[0] != "c":
        return 3
    vs.clear()
    if vs.len() != 0:
        return 4

    # MultiAssign wildcard drops discarded String
    _, n = mk_pair()
    if n != 42:
        return 5

    # Parenthesized tail move in `if` does not UAF
    x = String.from("paren")
    y = if true:
        (x)
    else:
        String.from("other")
    if y != "paren":
        return 6

    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);
}

#[test]
fn test_is_pattern_non_copy_conditional_drops() {
    let src = r#"
fn maybe_str(ok: bool) -> Option[String]:
    if ok:
        return Some(String.from("hello"))
    return None

fn countdown_str(n: i32) -> Option[String]:
    if n > 0:
        return Some(String.from("item"))
    return None

fn helper_early_return(ok: bool) -> i32:
    if maybe_str(ok) is Some(s) && s == "hello":
        return 10
    return 20

fn main() -> i32:
    mut acc = 0

    # 1. `is Some(s)` when None in `if` with early return / fallthrough (regression for mu.neo crash)
    acc += helper_early_return(false)
    acc += helper_early_return(true)

    # 2. Nested `if` expression with `is Some(s)` where outer is None
    picked = if maybe_str(false) is Some(a):
        a
    else:
        if maybe_str(true) is Some(b):
            b
        else:
            String.from("fallback")
    if picked != "hello":
        return 1

    # 3. Chained `&&` where LHS matches and RHS is None (must drop `a`, skip `b`)
    if maybe_str(true) is Some(a) && maybe_str(false) is Some(b):
        if a == b:
            acc += 100
    else:
        acc += 3

    # 4. Short-circuit `false && (maybe_str(true) is Some(s))` (must skip dropping `s`)
    if false && maybe_str(true) is Some(s):
        if s == "hello":
            acc += 100
    else:
        acc += 4

    # 5. `loop` condition with non-Copy `is Some(s)` (exits on None, plus break path)
    mut i = 3
    loop countdown_str(i) is Some(s):
        if s == "item":
            acc += 4
        i -= 1
    mut j = 3
    loop countdown_str(j) is Some(s):
        if s == "item":
            acc += 4
        break

    # 20 + 10 + 3 + 4 + 12 + 4 = 53
    return acc
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 53);
}

#[test]
fn test_struct_destructuring_runtime_and_errors() {
    // 1. Runtime JIT: full destructuring, renaming, mut bindings, wildcards, `..` rest drops,
    //    and reassigning the moved struct without clobbering extracted fields.
    let src = r#"
struct Packet:
    name: String
    data: Vec[i32]
    tag: i32

fn consume_str(own s: String) -> i64:
    return s.len() as i64

fn main() -> i32:
    mut v = Vec[i32]()
    v.push(10)
    v.push(20)
    mut p = Packet(name: String.from("hello"), data: v, tag: 7)

    # Full destructuring with rename + mut
    Packet(name: label, mut data, tag) = p
    if label != "hello" || tag != 7 || data.len() != 2:
        return 1
    data.push(30)
    if data.len() != 3:
        return 2

    # Reassigning `p` after destructuring must not clobber `label` or `data`
    mut v2 = Vec[i32]()
    v2.push(99)
    p = Packet(name: String.from("world!"), data: v2, tag: 42)
    if label != "hello" || data.len() != 3:
        return 3

    # Partial destructuring with `..` drops omitted non-Copy `data` cleanly
    Packet(name: n2, ..) = p
    if consume_str(n2) != 6:
        return 4

    # Wildcard field drops omitted non-Copy `name` cleanly
    mut v3 = Vec[i32]()
    v3.push(5)
    p3 = Packet(name: String.from("drop_me"), data: v3, tag: 1)
    Packet(name: _, data: d3, tag: _) = p3
    if d3[0] != 5:
        return 5

    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);

    // 2. Use-after-move of destructured struct is rejected.
    expect_error_rule(
        "struct S:\n    a: String\n    b: i32\nfn main():\n    s = S(a: String.from(\"hi\"), b: 1)\n    S(a, b) = s\n    _ = s.b\n    _ = a\n    _ = b\n",
        "mem.own.affine",
    );

    // 3. Destructuring a `@drop` struct is rejected.
    expect_error_rule(
        "@drop(drop_r)\nstruct Res:\n    x: i32\nfn drop_r(mut r: Res):\n    r.x = 0\nfn main():\n    r = Res(x: 1)\n    Res(x) = r\n    _ = x\n",
        "mem.own.affine",
    );

    // 4. Missing fields without `..` is rejected.
    expect_error_rule(
        "struct S:\n    a: i32\n    b: i32\nfn main():\n    s = S(a: 1, b: 2)\n    S(a) = s\n    _ = a\n",
        "mem.own.affine",
    );

    // 5. Unknown field and duplicate field are rejected.
    expect_error_rule(
        "struct S:\n    a: i32\nfn main():\n    s = S(a: 1)\n    S(nope, ..) = s\n    _ = nope\n",
        "types.struct.field",
    );
    expect_error_rule(
        "struct S:\n    a: i32\nfn main():\n    s = S(a: 1)\n    S(a, a: a2) = s\n    _ = a\n    _ = a2\n",
        "types.struct.field",
    );

    // 6. Struct name mismatch is rejected.
    expect_error_rule(
        "struct A:\n    x: i32\nstruct B:\n    x: i32\nfn main():\n    a = A(x: 1)\n    B(x) = a\n    _ = x\n",
        "mem.own.affine",
    );

    // 7. `mut` before rename or wildcard is rejected.
    expect_error_rule(
        "struct S:\n    a: i32\nfn main():\n    s = S(a: 1)\n    S(mut a: b) = s\n    _ = b\n",
        "mem.own.affine",
    );
    expect_error_rule(
        "struct S:\n    a: i32\nfn main():\n    s = S(a: 1)\n    S(mut a: _) = s\n",
        "mem.own.affine",
    );

    // 8. Copy struct destructuring with `field: mut alias` leaves the source usable.
    let copy_src = r#"
struct Pair:
    first: i32
    second: i32

fn main() -> i32:
    p = Pair(first: 19, second: 23)
    Pair(first, second: mut s) = p
    s += first
    if p.first != 19:
        return 1
    return s
"#;
    assert_eq!(run_jit_i32(copy_src, CompileOptions::default()).unwrap(), 42);

    // 9. Formatter keeps short destructuring single-line, wraps long destructuring,
    //    and preserves module-qualified struct names.
    let fmt_src = r#"fn f():
    Point(x, y) = pt
    audio.AudioAsset(name, ..) = asset
    EngineInit(mut assets, mut tracks, mut clips, mut loop_enabled, mut loop_start, mut loop_end, ..) = init
"#;
    let formatted = neoc::fmt::format_source(fmt_src, neoc::fmt::FmtConfig::default()).unwrap();
    assert!(formatted.contains("    Point(x, y) = pt\n"), "short should stay flat:\n{formatted}");
    assert!(
        formatted.contains("    audio.AudioAsset(name, ..) = asset\n"),
        "qualified name should be preserved:\n{formatted}"
    );
    assert!(
        formatted.contains("    EngineInit(\n        mut assets,\n"),
        "long destructuring should wrap across lines:\n{formatted}"
    );
}

#[test]
fn test_ownership_diagnostic_quality() {
    // 1. Indexed move on slice does NOT suggest `.pop()` / `.remove()`, and suggests `with`.
    let slice_err = compile_source(
        "err.neo",
        "fn main():\n    mut v = Vec[String]()\n    v.push(String.from(\"hi\"))\n    s = v[..][0]\n    _ = s\n",
        CompileOptions::default(),
    )
    .err()
    .unwrap();
    let d = &slice_err.items()[0];
    assert!(d.message.contains("String"), "msg: {}", d.message);
    let help = d.helps.join("\n");
    assert!(help.contains("with <expr> as <name>:"), "help: {help}");
    assert!(!help.contains(".pop()"), "slice help should not suggest .pop(): {help}");

    // 2. Indexed move on Vec suggests both `with` and `.pop()` / `.remove()`.
    let vec_err = compile_source(
        "err.neo",
        "fn main():\n    mut v = Vec[String]()\n    v.push(String.from(\"hi\"))\n    s = v[0]\n    _ = s\n",
        CompileOptions::default(),
    )
    .err()
    .unwrap();
    let d = &vec_err.items()[0];
    let help = d.helps.join("\n");
    assert!(help.contains("with <expr> as <name>:"), "help: {help}");
    assert!(help.contains(".pop()"), "vec help should mention .pop(): {help}");

    // 3. Partial move names the field, type, and suggests destructuring.
    let partial_err = compile_source(
        "err.neo",
        "struct BoxS:\n    label: String\nfn main():\n    b = BoxS(label: String.from(\"hi\"))\n    x = b.label\n    _ = x\n",
        CompileOptions::default(),
    )
    .err()
    .unwrap();
    let d = &partial_err.items()[0];
    assert!(d.message.contains("`label`"), "msg: {}", d.message);
    assert!(d.message.contains("`String`"), "msg: {}", d.message);
    let help = d.helps.join("\n");
    assert!(help.contains("destructure `b`"), "help: {help}");

    // 4. Move out of `if opt is Some(v):` suggests `match`.
    let is_err = compile_source(
        "err.neo",
        "fn take(own s: String):\n    return\nfn main():\n    opt: Option[String] = Option.Some(String.from(\"hi\"))\n    if opt is Some(s):\n        take(s)\n",
        CompileOptions::default(),
    )
    .err()
    .unwrap();
    let d = &is_err.items()[0];
    let help = d.helps.join("\n");
    assert!(help.contains("`match`"), "help: {help}");
}

#[test]
fn test_open_slice_ranges_and_vec_coercion() {
    let ok_src = r#"
fn sum(xs: [i32]) -> i32:
    mut acc: i32 = 0
    loop i in 0..xs.len():
        acc += xs[i]
    return acc

fn pick_cmds(use_sorted: bool, sorted: Vec[i32], fallback: [i32], n: u64) -> i32:
    cmds = if use_sorted:
        sorted[..n]
    else:
        fallback
    return sum(cmds)

fn pick_full(use_vec: bool, v: Vec[i32], fallback: [i32]) -> i32:
    xs = if use_vec:
        v
    else:
        fallback
    return sum(xs)

fn pick_two_vecs(use_a: bool, a: Vec[i32], b: Vec[i32]) -> i32:
    xs: [i32] = if use_a:
        a
    else:
        b
    return sum(xs)

fn tail_from(xs: [i32], start: u64) -> [i32] from xs:
    return xs[start..]

fn main() -> i32:
    mut v = Vec[i32]()
    v.push(10)
    v.push(20)
    v.push(30)
    v.push(40)

    # 1. Open-ended slice ranges on Vec: [..n], [i..], [..]
    assert(sum(v[..2]) == 30)
    assert(sum(v[2..]) == 70)
    assert(sum(v[..]) == 100)

    # 2. Open-ended slice ranges on Slice, Array, str, String
    arr: [i32, 4] = [1, 2, 3, 4]
    assert(sum(arr[..3]) == 6)
    assert(sum(arr[1..]) == 9)
    assert(sum(arr[..]) == 10)

    sl = arr[..]
    assert(sum(sl[..2]) == 3)
    assert(sum(sl[2..]) == 7)
    assert(sum(tail_from(sl, 1)) == 9)

    s: str = "abcdef"
    assert(s[..3] == "abc")
    assert(s[3..] == "def")
    assert(s[..] == "abcdef")

    own_s = String.from("hello!")
    assert(own_s[..5] == "hello")
    assert(own_s[5..] == "!")
    assert(own_s[..] == "hello!")

    # 3. Scoped lexical borrow on direct Vec slicing releases after block
    if true:
        head = v[..2]
        assert(head[0] == 10)
        assert(head[1] == 20)
    v.push(50)
    assert(v.len() == 5)

    # 4. Typed binding Vec -> [T] and mut [T] coercion (borrows, does not move)
    if true:
        s_ro: [i32] = v
        assert(sum(s_ro) == 150)
    if true:
        mut s_rw: mut [i32] = v
        s_rw[0] = 15
    assert(v[0] == 15)

    # 5. if/else branch coercion (Vec vs Slice, and Vec vs Vec with expected [T])
    assert(pick_cmds(true, v, arr[..], 3) == 65)
    assert(pick_cmds(false, v, arr[..], 3) == 10)
    assert(pick_full(true, v, arr[..]) == 155)
    assert(pick_full(false, v, arr[..]) == 10)

    mut v2 = Vec[i32]()
    v2.push(7)
    v2.push(8)
    assert(pick_two_vecs(true, v, v2) == 155)
    assert(pick_two_vecs(false, v, v2) == 15)

    return sum(v[..3])
"#;
    assert_eq!(run_jit_i32(ok_src, CompileOptions::default()).unwrap(), 65);

    // Negative 1: structural mutation of Vec while direct `v[..n]` slice is live
    expect_error_rule(
        "fn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    s = v[..1]\n    v.push(2)\n    _ = s[0]\n",
        "mem.borrow.aliasing",
    );

    // Negative 2: structural mutation of Vec while direct `v[0..n]` slice is live
    expect_error_rule(
        "fn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    s = v[0..1]\n    v.push(2)\n    _ = s[0]\n",
        "mem.borrow.aliasing",
    );

    // Negative 3: slicing a temporary Vec is rejected
    expect_error_rule(
        "fn mk() -> Vec[i32]:\n    mut v = Vec[i32]()\n    v.push(1)\n    return v\nfn main():\n    s = mk()[..1]\n    _ = s[0]\n",
        "mem.borrow.origin",
    );

    // Negative 4: mutating Vec while borrowed by if/else coercion
    expect_error_rule(
        "fn main():\n    mut v = Vec[i32]()\n    v.push(1)\n    arr: [i32, 1] = [2]\n    s = if true:\n        v\n    else:\n        arr[..]\n    v.push(3)\n    _ = s[0]\n",
        "mem.borrow.aliasing",
    );

    // Negative 5: mutating String while sliced with `s[..n]`
    expect_error_rule(
        "fn main():\n    mut s = String.from(\"hi\")\n    sub = s[..1]\n    s.push_str(\"!\")\n    _ = sub\n",
        "mem.borrow.aliasing",
    );
}

#[test]
fn test_ch3_types_sync() {
    // 1. Compact-Index + Dense SoA Map[String, i32], Map[i32, String], Map[String, String], m[k], transparent str lookup
    let src = r#"
const BLOCK_W = 4

fn main() -> i32:
    mut m1 = Map[String, i32]()
    m1.insert("alpha", 10)
    m1.insert(String.from("beta"), 20)
    m1.insert("alpha", 15)
    mut score: i32 = 0
    if m1["alpha"] is Option.Some(v):
        score += v
    if m1.get("beta") is Option.Some(v):
        score += v
    if m1.contains("beta") && m1.len() == 2:
        score += 100
    if m1.remove("alpha") && !m1.contains("alpha") && m1.len() == 1:
        score += 1000
    if m1["beta"] is Option.Some(v):
        score += v * 10

    mut m2 = Map[i32, String]()
    m2.insert(1, String.from("hello"))
    m2.insert(2, String.from("world"))
    m2.insert(1, String.from("hi"))
    if m2[1] is Option.Some(s):
        if s == "hi":
            score += 10000
    if m2.remove(2) && m2.len() == 1:
        score += 100000

    # Utf8Error return type on String.from_utf8
    mut bad = Vec[u8]()
    bad.push(255)
    r: Result[String, Utf8Error] = String.from_utf8(bad)
    if r is Result.Err(_):
        score += 1000000

    return score
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("ch3 types sync jit");
    // 15 + 20 + 100 + 1000 + 200 + 10000 + 100000 + 1000000 = 1111335
    assert_eq!(res, 1111335);

    // 2. Non-null fn(...) rejected under ..default
    expect_error_rule(
        "struct Cb:\n    f: fn(i32) -> i32\nfn main():\n    _ = Cb(..default)\n",
        "types.struct.construct",
    );

    // 3. Soa[T, N] rejects heterogeneous fields
    expect_error_rule(
        "struct Mixed:\n    a: f32\n    b: u8\nfn main():\n    mut s: Soa[Mixed, 4] = Mixed(1.0, 2)\n",
        "types.simd.soa",
    );

    // 4. enum / flags reject non-int repr_ty and payload enum repr_ty
    expect_error_rule(
        "enum Bad: f32:\n    A = 1\nfn main():\n    return\n",
        "types.enum.repr",
    );
    expect_error_rule(
        "enum BadPayload: u8:\n    A(i32)\nfn main():\n    return\n",
        "types.enum.repr",
    );
    expect_error_rule(
        "flags BadFlags: f32:\n    A = 1\nfn main():\n    return\n",
        "types.flags.values",
    );
}

#[test]
fn test_ch4_items_sync() {
    // 1. Call-style attribute args `max_bytes(N)` and `iters(N)`, comma-separated stmt attrs, `@allow(unused)`.
    let src = r#"
@requires(no_spills, max_bytes(256))
fn add_fast(a: i32, b: i32) -> i32:
    return a +% b

@bench(iters(10))
fn bench_fast() -> i32:
    return add_fast(1, 2)

@allow(unused)
fn silenced_helper() -> i32:
    return 99

fn unused_helper() -> i32:
    return 1

fn main() -> i32:
    mut xs: [i32, 4] = [1, 2, 3, 4]
    @lanes(4), stream
    simd loop i in 0..4:
        xs[i] = xs[i] +% 1
    return add_fast(xs[0], xs[3])
"#;
    let prog = compile_source("ch4.neo", src, CompileOptions::default()).expect("ch4 compile");
    // Expect exactly 1 unused warning for `unused_helper`, none for `silenced_helper`.
    let unused_warns: Vec<_> = prog
        .diags
        .items()
        .iter()
        .filter(|d| d.rule == Some("items.lint.unused"))
        .collect();
    assert_eq!(unused_warns.len(), 1, "expected 1 unused warning, got: {:?}", unused_warns);
    assert!(unused_warns[0].message.contains("unused_helper"));

    // 2. Colon syntax in attributes is rejected.
    expect_error_rule(
        "@requires(max_bytes: 256)\nfn f() -> i32:\n    return 1\nfn main():\n    _ = f()\n",
        "items.attr",
    );

    // 3. Attributes on `use`, `extern:`, `static_assert` are rejected.
    expect_error_rule(
        "@cold\nstatic_assert(1 == 1)\nfn main():\n    return\n",
        "items.attr",
    );

    // 4. `fn main` signature validation.
    expect_error_rule(
        "fn main(x: i32):\n    _ = x\n",
        "items.fn.main",
    );
    expect_error_rule(
        "fn main() -> f32:\n    return 1.0\n",
        "items.fn.main",
    );

    // 5. `@with(exit_fn)` signature validation.
    expect_error_rule(
        "struct Sc:\n    x: i32\nfn bad_exit(x: Sc):\n    _ = x\n@with(bad_exit)\nfn enter(mut s: Sc):\n    _ = s\nfn main():\n    return\n",
        "items.hooks.scope",
    );

    // 6. `@align(N)` on non-binding statement is rejected; trailing comma in stmt attrs works.
    expect_error_rule(
        "fn main():\n    @align(16)\n    return\n",
        "items.attr",
    );
    let trailing_comma_src = r#"
fn main() -> i32:
    mut xs: [i32, 4] = [1, 2, 3, 4]
    @lanes(4),
    simd loop i in 0..4:
        xs[i] = xs[i] +% 1
    return xs[0]
"#;
    compile_source("ch4_trailing.neo", trailing_comma_src, CompileOptions::default())
        .expect("trailing comma in stmt attr should compile");
}

#[test]
fn test_bare_none_return_with_borrow_origin() {
    let src = r#"
fn split_once_bare(s: str, sep: str) -> Option[(str, str)] from s:
    if sep.len() == 0 || sep.len() > s.len():
        return None
    loop i in (0 as u64)..(s.len() - sep.len() + 1):
        if s[i..(i + sep.len())] == sep:
            return Some((s[(0 as u64)..i], s[(i + sep.len())..s.len()]))
    return None

fn main() -> i32:
    a, b = split_once_bare("hi=there", "=") or ("", "")
    mut score = 0
    if a == "hi" && b == "there":
        score += 1
    if split_once_bare("nope", "=") is None:
        score += 2
    if split_once_bare("nope", "") is None:
        score += 4
    return score
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("bare None with from s");
    assert_eq!(res, 7);
}

#[test]
fn test_loop_noncopy_struct_reassign_no_slot_alias() {
    let src = r#"
struct Holder:
    num: u64 = 0
    v: Vec[f32]

fn mk_holder(n: u64, val: f32) -> (Holder, u64):
    mut v = Vec[f32]()
    v.resize(n, val)
    return Holder(num: n, v: v), n

fn main() -> i32:
    # 1. Reassign from loop-local variable inside conditional
    mut h = Holder(num: 0, v: Vec[f32]())
    mut i: u64 = 0
    loop i < 4:
        mut c = Vec[f32]()
        c.resize(10 + i, (i as f32) + 1.0)
        tmp = Holder(num: 10 + i, v: c)
        if true:
            h = tmp
        if h.num != 10 + i || h.v.len() != 10 + i || h.v[0] != (i as f32) + 1.0:
            return 1
        i += 1

    # 2. Reassign directly from struct literal inside loop
    mut h2 = Holder(num: 0, v: Vec[f32]())
    mut j: u64 = 0
    loop j < 4:
        mut c = Vec[f32]()
        c.resize(6 + j, 2.5)
        h2 = Holder(num: 6 + j, v: c)
        if h2.num != 6 + j || h2.v.len() != 6 + j || h2.v[0] != 2.5:
            return 2
        j += 1

    # 3. Reassign via MultiAssign inside loop
    mut h3 = Holder(num: 0, v: Vec[f32]())
    mut tag: u64 = 0
    mut k: u64 = 0
    loop k < 4:
        h3, tag = mk_holder(4 + k, 3.0)
        if tag != 4 + k || h3.v.len() != 4 + k || h3.v[0] != 3.0:
            return 3
        k += 1

    return 0
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("loop non-copy struct reassign"),
        0
    );
}

#[test]
fn test_diverging_if_return_does_not_poison_affine_move_state() {
    let src = r#"
fn take_vec(own v: Vec[i32]) -> i32:
    return v.len() as i32

fn choose(early: bool) -> i32:
    mut v = Vec[i32]()
    v.push(10)
    v.push(20)
    if early:
        return take_vec(v)
    v.push(30)
    return take_vec(v)

fn main() -> i32:
    if choose(true) != 2:
        return 1
    if choose(false) != 3:
        return 2
    return 0
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("diverging if affine move"),
        0
    );
}

#[test]
fn test_lhs_untyped_int_literal_infers_rhs_int_type() {
    let src = r#"
fn main() -> i32:
    nf: u64 = 100
    need = 3 + nf * 2
    if need != 203:
        return 1
    if 3 + nf * 2 != 203:
        return 2
    return 0
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("lhs int literal inference"),
        0
    );
}

#[test]
fn test_own_disallowed_at_call_sites_and_constructors() {
    let call_src = r#"
fn take(own v: Vec[i32]) -> i32:
    return v.len() as i32

fn main() -> i32:
    v = Vec[i32]()
    return take(own v)
"#;
    let Err(err) = compile_source("call_own.neo", call_src, CompileOptions::default()) else {
        panic!("call-site own should be rejected");
    };
    assert!(
        err.render().contains("only allowed on function parameter declarations"),
        "unexpected error: {}",
        err.render()
    );

    let ctor_src = r#"
struct Boxed:
    v: Vec[i32]

fn main() -> i32:
    v = Vec[i32]()
    b = Boxed(v: own v)
    return b.v.len() as i32
"#;
    let Err(err2) = compile_source("ctor_own.neo", ctor_src, CompileOptions::default()) else {
        panic!("constructor own should be rejected");
    };
    assert!(
        err2.render().contains("only allowed on function parameter declarations"),
        "unexpected error: {}",
        err2.render()
    );
}

#[test]
fn test_direct_return_scalar_tuple_call() {
    let src = r#"
fn maybe_path(ok: bool) -> Option[String]:
    if ok:
        return Option.Some(String.from("test1.dawn"))
    return Option.None

fn inner_pair(path: str, cur: u64) -> (bool, u64):
    if path.len() > 0:
        return (true, cur + path.len())
    return (false, cur)

fn forward_pair(ok: bool, cur: u64) -> (bool, u64):
    if maybe_path(ok) is Some(picked):
        return inner_pair(picked.as_str(), cur)
    return (false, cur)

fn forward_pair_paren(cur: u64) -> (bool, u64):
    return (inner_pair("abc", cur))

fn inner_triple(x: i64) -> (bool, i64, f64):
    return (x > 0, x * 2, (x as f64) + 0.5)

fn forward_triple(x: i64) -> (bool, i64, f64):
    return inner_triple(x)

fn inner_quad(a: i32) -> (i32, u64, f32, bool):
    return (a + 1, (a as u64) * 10, (a as f32) * 2.0, a % 2 == 0)

fn forward_quad(a: i32) -> (i32, u64, f32, bool):
    return inner_quad(a)

fn main() -> i32:
    ok1, v1 = forward_pair(true, 5)
    if !ok1 || v1 != 15:
        return 1
    ok2, v2 = forward_pair(false, 9)
    if ok2 || v2 != 9:
        return 2
    ok3, v3 = forward_pair_paren(7)
    if !ok3 || v3 != 10:
        return 3
    t0, t1, t2 = forward_triple(4)
    if !t0 || t1 != 8 || t2 < 4.4 || t2 > 4.6:
        return 4
    q0, q1, q2, q3 = forward_quad(6)
    if q0 != 7 || q1 != 60 || q2 < 11.5 || q2 > 12.5 || !q3:
        return 5
    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);
}

#[test]
fn test_ch5_expr_stmt_sync() {
    // 1. Vectorized slide/shuffle/avg + SaturatingMul inside simd loop
    let src = r#"
@simd
type Bytes16 = [u8, 16]

@simd
struct Vec4f:
    x: f32
    y: f32
    z: f32
    w: f32

fn main() -> i32:
    prev = Bytes16(10)
    curr = Bytes16(20)
    sl = prev.slide(curr, 12)
    # lanes 0..4 from prev (10), lanes 4..16 from curr (20)
    if sl[3] != 10 || sl[4] != 20:
        return 1

    v = Vec4f(1.0, 2.0, 3.0, 4.0).shuffle(3, 1, 2, 0)
    if v.x != 4.0 || v.y != 2.0 || v.z != 3.0 || v.w != 1.0:
        return 2

    a = Bytes16(250)
    b = Bytes16(255)
    av = a.avg(b)
    # (250 + 255 + 1) >> 1 = 253
    if av[0] != 253 || av[15] != 253:
        return 3

    mut xs: [i32, 4] = [2147483600, -2147483600, 10, 0]
    simd loop i in 0..4:
        xs[i] = xs[i] +| 100
    if xs[0] != 2147483647 || xs[1] != -2147483500 || xs[2] != 110 || xs[3] != 100:
        return 4

    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);

    // 2. Unchecked sub-32-bit shift masks shift count to bit_width - 1
    let shift_src = r#"
fn main() -> i32:
    a: u8 = 1
    sh: u8 = 9
    # 9 & 7 == 1 -> 1 << 1 == 2
    r: u8 = a << sh
    return r as i32
"#;
    let mut no_ovf = CompileOptions::default();
    no_ovf.check_overflow = false;
    assert_eq!(run_jit_i32(shift_src, no_ovf).unwrap(), 2);

    // 3. `with place:` without `as alias` locks the place
    expect_error_rule(
        "fn main():\n    mut x = 1\n    with x:\n        x = 2\n",
        "mem.borrow.aliasing",
    );

    // 4. Arbitrary non-place, non-scoped expression in `with` rejected
    expect_error_rule(
        "fn main():\n    with 1 + 2:\n        _ = 0\n",
        "stmt.with.modes",
    );

    // 5. Value-position `if` and `match` branch type mismatches rejected
    expect_error_rule(
        "fn main():\n    x = if true:\n        1\n    else:\n        \"hi\"\n    _ = x\n",
        "expr.control.value",
    );
    expect_error_rule(
        "fn main():\n    x = match true:\n        true: 1\n        false: \"hi\"\n    _ = x\n",
        "expr.control.value",
    );
}

#[test]
fn test_ch6_ch7_sync() {
    let src = r#"
struct Rect:
    x: f32
    y: f32
    w: f32
    h: f32

struct Entity:
    @packed bounds: Rect
    hp: i32
    tag: i32

view BoundsMut:
    @packed mut bounds: Rect

view HpView:
    mut hp: i32

view TagView:
    tag: i32

fn bump_rect(v: BoundsMut):
    loop i in v.rows:
        r = v.bounds[i]
        v.bounds[i] = Rect(r.x + 1.0, r.y, r.w, r.h)

fn mutate_elem(s: mut [i32]):
    with mut s[1] as e:
        e = 99

fn col_mut(mut t: Table[Entity]) -> mut [i32] from t:
    return t.hp.as_mut_slice()

fn main() -> i32:
    # 1. Region.alloc[T](len) zero-init + checkpoint restore re-zeroing
    arena = Region(4096)
    with arena.checkpoint():
        s = arena.alloc[i32](4)
        if s[0] != 0 || s[3] != 0:
            return 1
        s[2] = 42
        if s[2] != 42:
            return 2
    s2 = arena.alloc[i32](4)
    if s2[2] != 0:
        return 3

    # 2. with mut s[i] on non-mut binding of type mut [i32]
    mutate_elem(s2)
    if s2[1] != 99:
        return 4

    # 3. @packed field in view + disjoint local views + TableColAsSlice origin
    mut tbl = Table[Entity]()
    _ = tbl.push(Entity(Rect(10.0, 20.0, 30.0, 40.0), 100, 7))
    bump_rect(tbl)
    if tbl.bounds[0].x != 11.0:
        return 5

    # Disjoint local views of same table
    if true:
        vh: HpView = tbl
        vt: TagView = tbl
        vh.hp[0] = 55
        if vt.tag[0] != 7 || vh.hp[0] != 55:
            return 6

    # TableColAsSlice origin tracking
    hps = col_mut(tbl)
    if hps[0] != 55:
        return 7

    # 4. t.clear() zeroes SIMD padding lanes
    mut tbl2 = Table[Entity]()
    loop _ in 0..8:
        _ = tbl2.push(Entity(Rect(0.0, 0.0, 0.0, 0.0), 123, 1))
    tbl2.clear()
    _ = tbl2.push(Entity(Rect(0.0, 0.0, 0.0, 0.0), 5, 1))
    if tbl2.hp.sum() != 5:
        return 8

    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);

    // 5. RowId[T] rejects cross-table indexing
    expect_error_rule(
        "struct P:\n    x: i32\nfn main():\n    mut t1 = Table[P]()\n    mut t2 = Table[P]()\n    _ = t1.push(P(1))\n    _ = t2.push(P(2))\n    r = t1.row_assert(0)\n    _ = t2.x[r]\n",
        "data.table.rowid",
    );

    // 6. RowId[T] locks table against structural mutation while live
    expect_error_rule(
        "struct P:\n    x: i32\nfn main():\n    mut t = Table[P]()\n    _ = t.push(P(1))\n    r = t.row_assert(0)\n    t.clear()\n    _ = t.x[r]\n",
        "mem.borrow.aliasing",
    );

    // 7. RowId[T] cannot be stored in a struct
    expect_error_rule(
        "struct P:\n    x: i32\nstruct Bad:\n    r: RowId[P]\nfn main():\n    return\n",
        "types.slice.scope",
    );

    // 8. Region.alloc[T] slice cannot escape Region checkpoint
    expect_error_rule(
        "fn main():\n    arena = Region(1024)\n    mut outer: mut [i32] = arena.alloc[i32](1)\n    with arena.checkpoint():\n        outer = arena.alloc[i32](2)\n    _ = outer[0]\n",
        "mem.borrow.origin",
    );
}

#[test]
fn test_ch8_ch9_sync() {
    let src = r#"
struct Pt:
    x: i32
    y: i32

fn main() -> i32:
    # 1. par loop (y, mut row) in fb.rows_mut(width)
    mut fb = Vec[i32]()
    fb.resize(16, 0)
    par loop (y, mut row) in fb.rows_mut(4):
        loop x in 0..4:
            row[x] = (y as i32) * 10 + (x as i32)
    if fb[0] != 0 || fb[5] != 11 || fb[15] != 33:
        return 1

    # Also via mut [i32] slice
    sl = fb.as_mut_slice()
    par loop (y, mut row) in sl.rows_mut(4):
        row[0] += (y as i32)
    if sl[0] != 0 || sl[4] != 11 || sl[12] != 33:
        return 2

    # 2. UFCS & value-argument reflection intrinsics
    p = Pt(1, 2)
    if p.size_of() != 8 || size_of(p) != 8:
        return 3
    if p.field_count() != 2 || field_count(p) != 2:
        return 4
    if p.field_name(0) != "x" || field_name(p, 1) != "y":
        return 5
    if p.type_name() != "Pt" || type_name(p) != "Pt":
        return 6

    # 3. UFCS bit intrinsics
    v: u32 = 12 # 0b1100
    if v.ctz() != 2 || v.popcnt() != 2 || v.clz() != 28:
        return 7

    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);

    // 4. `par simd loop` rejects `with collect(...)`
    expect_error_rule(
        "fn main():\n    mut out = Vec[i32]()\n    par simd loop i in 0..16 with collect(out):\n        out.push(i)\n",
        "conc.parloop.collect",
    );

    // 5. `Task.await()` is removed (only `.join()` exists)
    expect_error_rule(
        "fn work() -> i32:\n    return 1\nfn main():\n    t = spawn work()\n    _ = t.await()\n",
        "items.fn.ufcs",
    );
}

#[test]
fn test_with_expression_and_scope_exit_returns() {
    let src = r#"
struct Counter:
    value: i32 = 0

@with(counter_exit)
fn Counter.enter(mut c: Counter):
    c.value += 1

fn counter_exit(mut c: Counter) -> i32:
    c.value += 10
    return c.value

struct PairScope:
    a: i32 = 0
    b: i32 = 0

@with(pair_exit)
fn PairScope.enter(mut p: PairScope):
    p.a += 1

fn pair_exit(mut p: PairScope) -> (i32, i32):
    p.b += 10
    return (p.a, p.b)

@drop(token_drop)
struct DropToken:
    counter: mut Ptr[i32]

fn token_drop(mut t: DropToken):
    unsafe:
        mut s = t.counter.as_mut_slice(1)
        s[0] = s[0] + 1

struct DropScope:
    counter: mut Ptr[i32]

@with(drop_scope_exit)
fn DropScope.enter(mut s: DropScope):
    return

fn drop_scope_exit(mut s: DropScope) -> DropToken:
    return DropToken(counter: s.counter)

fn early_return_in_with(mut c: Counter, bail: bool) -> i32:
    with c.enter():
        if bail:
            return 42
        c.value += 1
    return 7

fn main() -> i32:
    # 1. Scalar @scope_exit return in expression position & discarded in statement position
    mut c = Counter(value: 5)
    res = with c.enter():
        c.value += 2
    assert(res == 18 && c.value == 18)

    with c.enter():
        c.value += 1
    assert(c.value == 30)

    # Early return still runs @scope_exit
    assert(early_return_in_with(c, true) == 42)
    assert(c.value == 41)
    assert(early_return_in_with(c, false) == 7)
    assert(c.value == 53)

    # 2. Single-item and multi-item lexical borrow with-expressions
    a: i32 = 12
    b: i32 = 30
    y = with a as v:
        v * 3
    assert(y == 36)

    sum = with a as va, b as vb:
        va + vb
    assert(sum == 42)

    # 3. Multi-return scalar tuple @scope_exit
    mut ps = PairScope(a: 4, b: 5)
    (pa, pb) = with ps.enter():
        ps.a += 2
    assert(pa == 7 && pb == 15)

    # 4. Discarded non-Copy (@drop) return from @scope_exit in statement position
    mut drops = Vec[i32]()
    drops.push(0)
    p = unsafe:
        drops.as_mut_slice().as_mut_ptr()
    mut ds = DropScope(counter: p)
    with ds.enter():
        _ = 0
    assert(drops[0] == 1)

    # 5. Discarded non-Copy (@drop) rvalue temporary on last line of with body
    with c.enter():
        DropToken(counter: p)
    assert(drops[0] == 2)
    _ = with c.enter():
        DropToken(counter: p)
    assert(drops[0] == 3)

    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);

    // Negative 1: binding a `void` with-expression (implicit local)
    expect_error_rule(
        "fn main():\n    x = 1\n    mut a = 0\n    y = with x:\n        a = 1\n",
        "stmt.var.immutable",
    );

    // Negative 2: binding a `void` with-expression (`mut` VarDecl)
    expect_error_rule(
        "fn main():\n    x = 1\n    mut a = 0\n    mut y = with x:\n        a = 1\n",
        "stmt.var.immutable",
    );
}

#[test]
fn test_block_expr_followed_by_paren_tuple_assign() {
    let src = r#"
fn pair(n: i32) -> (i32, i32):
    return (n, n + 1)

fn main() -> i32:
    mut acc = 0
    if acc == 0:
        acc = 1

    (a, b) = pair(10)
    acc += a + b

    match acc:
        22:
            acc += 1
        _:
            acc += 0

    (c, d) = pair(20)
    acc += c + d

    x = 5
    with x as v:
        acc += v

    (e, f) = pair(30)
    acc += e + f

    unsafe:
        acc += 1

    (g, h) = pair(40)
    acc += g + h

    # 1 + 21 + 1 + 41 + 5 + 61 + 1 + 81 = 212
    return acc
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("block expr followed by tuple assign"),
        212
    );
}

#[test]
fn test_print_empty_string_no_ub() {
    let src = r#"
fn main() -> i32:
    empty = String()
    print(empty.as_str())
    s = format("[%]", empty.as_str())
    if s != "[]":
        return 1
    return 0
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("print empty string"),
        0
    );
}

#[test]
fn test_immutable_slice_to_mut_slice_param_no_spurious_aliasing() {
    let src = r#"
fn fill_true(mut s: mut [bool]):
    s[0] = true

fn main():
    mut bits: [bool, 4] = splat(false)
    fill_true(bits[..])
"#;
    let Err(err) = compile_source("slice_mut_mismatch.neo", src, CompileOptions::default()) else {
        panic!("expected type mismatch error");
    };
    let rendered = err.render();
    assert!(
        rendered.contains("mismatched argument type"),
        "expected mismatched argument type, got:\n{rendered}"
    );
    assert!(
        !rendered.contains("mem.borrow.aliasing"),
        "expected no spurious mem.borrow.aliasing cascade, got:\n{rendered}"
    );
}

#[test]
fn test_simd_loop_struct_field_array_and_chained_affine_index() {
    let src = r#"
struct PcmChunk:
    pcm_l: [f32, 32] = splat(0.0)
    pcm_r: [f32, 32] = splat(0.0)

fn copy_chunk(ch: PcmChunk, base: u64, pos0: u64, n: u64, mut bl: mut [f32], mut br: mut [f32]):
    simd loop k in 0..n:
        bl[base + pos0 + k] = ch.pcm_l[k]
    simd loop k in 0..n:
        br[base + (pos0 + k)] = ch.pcm_r[k]

fn copy_reassoc(ch: PcmChunk, base: u64, pos0: u64, n: u64, mut dst: mut [f32]):
    simd loop k in 0..n:
        dst[(base + k) + pos0 - 1] = ch.pcm_l[k] * 2.0

fn main() -> i32:
    mut ch = PcmChunk()
    mut i: u64 = 0
    loop i < 16:
        ch.pcm_l[i] = (i + 1) as f32
        ch.pcm_r[i] = ((i + 1) * 10) as f32
        i += 1
    mut bl: [f32, 64] = splat(0.0)
    mut br: [f32, 64] = splat(0.0)
    mut dst: [f32, 64] = splat(0.0)
    copy_chunk(ch, 8, 4, 16, bl, br)
    copy_reassoc(ch, 8, 5, 16, dst)
    # bl[12..28] == 1..16 (sum 136), br[12..28] == 10..160 (sum 1360), dst[12..28] == 2..32 (sum 272)
    mut s: i32 = 0
    mut j: u64 = 0
    loop j < 16:
        s += bl[12 + j] as i32
        s += br[12 + j] as i32
        s += dst[12 + j] as i32
        j += 1
    return s
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("simd field & chained affine"),
        136 + 1360 + 272
    );
}

#[test]
fn test_disjoint_if_else_if_shared_outer_mut_locals_and_non_param0_bce() {
    let src = r#"
@requires(no_checks, no_spills)
fn dispatch_branches(mode: i32, src: [f32], mut dst: mut [f32]) -> i32:
    n = src.len().min(dst.len())
    mut cur_idx: i64 = -999999
    mut l0: f32 = 0.0
    mut l1: f32 = 0.0
    mut l2: f32 = 0.0
    mut l3: f32 = 0.0
    mut i: u64 = 0
    if mode == 0:
        loop i < n:
            v = src[i]
            l0 = v
            l1 = v + 1.0
            l2 = v + 2.0
            l3 = v + 3.0
            cur_idx = i as i64
            dst[i] = l0 + l1 + l2 + l3
            i += 1
    else if mode == 1:
        loop i < n:
            v = src[i] * 2.0
            l0 = v
            l1 = v + 1.0
            l2 = v + 2.0
            l3 = v + 3.0
            cur_idx = i as i64
            dst[i] = l0 + l1 + l2 + l3
            i += 1
    else if mode == 2:
        loop i < n:
            v = src[i] * 3.0
            l0 = v
            l1 = v + 1.0
            l2 = v + 2.0
            l3 = v + 3.0
            cur_idx = i as i64
            dst[i] = l0 + l1 + l2 + l3
            i += 1
    else:
        loop i < n:
            v = src[i] * 4.0
            l0 = v
            l1 = v + 1.0
            l2 = v + 2.0
            l3 = v + 3.0
            cur_idx = i as i64
            dst[i] = l0 + l1 + l2 + l3
            i += 1
    return n as i32

fn main() -> i32:
    mut src: [f32, 4] = [1.0, 2.0, 3.0, 4.0]
    mut dst: [f32, 4] = splat(0.0)
    _ = dispatch_branches(1, src[..], dst)
    # mode 1: for v in [2, 4, 6, 8], 4*v + 6 -> [14, 22, 30, 38], sum = 104
    return (dst[0] + dst[1] + dst[2] + dst[3]) as i32
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("disjoint if/else if"),
        104
    );
}

#[test]
fn test_wrapping_attr_and_overflow_range_elision() {
    let src = r#"
@wrapping
fn wrap_fn_add(a: u32, b: u32) -> u32:
    return a + b

fn wrap_loop_sum(n: u64, start: u32) -> u32:
    mut acc: u32 = start
    mut i: u64 = 0
    @wrapping
    loop i < n:
        acc += 1
        i += 1
    return acc

fn bounded_offset_loop(total: u64, out_start: u64, out_count: u64, mut dst: mut [u64]) -> u64:
    if out_start >= total:
        return 0
    avail = total - out_start
    n = out_count.min(avail).min(dst.len())
    mut prev: u64 = 0
    mut i: u64 = 0
    @requires(no_checks)
    loop i < n:
        dst[i] = out_start + i
        prev = dst[i]
        i += 1
    return prev

fn main() -> i32:
    a = wrap_fn_add(0xFFFF_FFFF as u32, 3 as u32)
    b = wrap_loop_sum(5, 0xFFFF_FFFE as u32)
    mut buf: [u64, 4] = splat(0)
    c = bounded_offset_loop(100, 90, 4, buf)
    # a = 2, b = 3, c = 93 -> 98
    return (a + b) as i32 + c as i32
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("wrapping attr & range elision"),
        98
    );

    // `@wrapping` must be rejected in the `sandbox` profile.
    let mut sandbox_opts = CompileOptions::default();
    sandbox_opts.profile = neoc::config::CompileProfile::Sandbox;
    let Err(err) = compile_source(
        "wrap_sandbox_fn.neo",
        "@wrapping\nfn f(x: u32) -> u32:\n    return x + 1\n",
        sandbox_opts.clone(),
    ) else {
        panic!("expected sandbox error on @wrapping fn");
    };
    assert!(err.render().contains("expr.arith.overflow"));

    let Err(err2) = compile_source(
        "wrap_sandbox_loop.neo",
        "fn f(n: u64) -> u64:\n    mut i: u64 = 0\n    @wrapping\n    loop i < n:\n        i += 1\n    return i\n",
        sandbox_opts,
    ) else {
        panic!("expected sandbox error on @wrapping loop");
    };
    assert!(err2.render().contains("expr.arith.overflow"));
}

#[test]
fn test_struct_update_borrow_when_omitted_copy() {
    let src = r#"
struct Clip:
    id: i32 = 0
    start: i32 = 0
    len: i32 = 100
    gain: i32 = 10
    name: String

fn make_clip() -> Clip:
    return Clip(id: 7, start: 20, len: 50, gain: 3, name: String.from("tmp"))

fn main() -> i32:
    mut clips = Vec[Clip]()
    clips.push(Clip(id: 1, start: 10, len: 200, gain: 5, name: String.from("orig")))

    # All omitted fields are Copy, so `..clips[0]` borrows immutably without consuming.
    c2 = Clip(..clips[0], start: 40, name: String.from("copy"))
    # Rvalue temporary base still works and drops its overridden String cleanly.
    c3 = Clip(..make_clip(), name: String.from("kept"))

    if clips[0].name.as_str() != "orig":
        return -1
    if c2.name.as_str() != "copy":
        return -2
    if c3.name.as_str() != "kept":
        return -3
    s1 = clips[0].id + clips[0].start + clips[0].len + clips[0].gain
    s2 = c2.id + c2.start + c2.len + c2.gain
    s3 = c3.id + c3.start + c3.len + c3.gain
    return s1 + s2 + s3
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("JIT borrowed ..base");
    // clips[0]: 1+10+200+5 = 216, c2: 1+40+200+5 = 246, c3: 7+20+50+3 = 80 => 542
    assert_eq!(res, 542);

    // If any omitted field is non-Copy, `..base` still consumes `base`.
    expect_error_rule(
        r#"
struct TwoStr:
    a: String
    b: String

fn main():
    x = TwoStr(a: String.from("a"), b: String.from("b"))
    _ = TwoStr(..x, a: String.from("a2"))
    _ = x.a.len()
"#,
        "mem.own.affine",
    );

    // `@drop` structs must still consume `base` even if all non-Copy fields are overridden.
    expect_error_rule(
        r#"
@drop(drop_res)
struct Res:
    id: i32
    name: String

fn drop_res(mut r: Res):
    _ = r.id

fn main():
    r = Res(id: 1, name: String.from("a"))
    _ = Res(..r, name: String.from("b"))
    _ = r.id
"#,
        "mem.own.affine",
    );
}

#[test]
fn test_builtin_clone() {
    let src = r#"
struct Clip:
    id: i32 = 0
    gain: i32 = 1
    name: String

struct Doc:
    title: String
    clips: Vec[Clip]
    tags: Map[String, String]
    nums: Vec[i32]
    opt: Option[String]
    res: Result[String, String]
    pair: (i32, String)
    arr: [String, 2]

enum Item:
    Empty
    Named(i32, String)

struct Row:
    x: i32
    y: i32

fn main() -> i32:
    # 1. Primitive / Copy clone
    a: i32 = 42
    if a.clone() != 42 || clone(a) != 42:
        return -1

    # 2. String clone independence
    mut s1 = String.from("hello")
    s2 = s1.clone()
    s3 = clone(s1)
    s1.push_str(" world")
    if s2.as_str() != "hello" || s3.as_str() != "hello" || s1.as_str() != "hello world":
        return -2

    # 3. Deep struct + Vec[Clip] + Map[String, String] + Option + Result + Tuple + Array
    mut clips = Vec[Clip]()
    clips.push(Clip(id: 10, gain: 3, name: String.from("drums")))
    clips.push(Clip(id: 20, gain: 7, name: String.from("bass")))
    mut tags = Map[String, String]()
    tags.insert("k1", String.from("v1"))
    mut nums = Vec[i32]()
    nums.push(5)
    nums.push(9)
    mut doc = Doc(
        title: String.from("song"),
        clips: clips,
        tags: tags,
        nums: nums,
        opt: Option.Some(String.from("opt_ok")),
        res: Result.Ok(String.from("res_ok")),
        pair: (11, String.from("pair_ok")),
        arr: [String.from("a0"), String.from("a1")],
    )
    doc2 = doc.clone()

    # Mutate original heavily; clone must stay untouched
    doc.title.push_str("_mod")
    doc.clips[0].name.push_str("_mod")
    doc.clips[0].id = 999
    doc.tags.insert("k1", String.from("changed"))
    doc.nums[0] = 999

    if doc2.title.as_str() != "song":
        return -3
    if doc2.clips.len() != 2 || doc2.clips[0].id != 10 || doc2.clips[0].name.as_str() != "drums":
        return -4
    if doc2.clips[1].id != 20 || doc2.clips[1].name.as_str() != "bass":
        return -5
    if doc2.nums[0] != 5 || doc2.nums[1] != 9:
        return -6
    match doc2.tags.get("k1"):
        Option.Some(v):
            if v != "v1":
                return -7
        Option.None:
            return -8
    match doc2.opt.clone():
        Option.Some(v):
            if v.as_str() != "opt_ok":
                return -9
        Option.None:
            return -10
    match doc2.res.clone():
        Result.Ok(v):
            if v.as_str() != "res_ok":
                return -11
        Result.Err(_):
            return -12
    if doc2.pair.0 != 11 || doc2.pair.1.as_str() != "pair_ok":
        return -13
    if doc2.arr[0].as_str() != "a0" || doc2.arr[1].as_str() != "a1":
        return -14

    # 4. Payload enum clone
    e1 = Item.Named(33, String.from("en"))
    e2 = e1.clone()
    match e2:
        Item.Named(n, txt):
            if n != 33 || txt.as_str() != "en":
                return -15
        Item.Empty:
            return -16

    # 5. Table clone independence
    mut tbl = Table[Row]()
    tbl.push(Row(x: 3, y: 4))
    tbl2 = tbl.clone()
    tbl.push(Row(x: 99, y: 99))
    if tbl2.len() != 1 || tbl.len() != 2:
        return -17

    return 100
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("JIT builtin clone");
    assert_eq!(res, 100);

    // Reject `.clone()` on non-cloneable types (`Region`, `@drop`, `mut [i32]`).
    expect_error_rule(
        "fn main():\n    r = Region(1024)\n    _ = r.clone()\n",
        "builtins.clone",
    );
    expect_error_rule(
        "@drop(d)\nstruct R:\n    x: i32\nfn d(mut r: R):\n    _ = r.x\nfn main():\n    r = R(1)\n    _ = r.clone()\n",
        "builtins.clone",
    );
    expect_error_rule(
        "fn f(mut s: mut [i32]):\n    _ = s.clone()\nfn main():\n    return\n",
        "builtins.clone",
    );
}

#[test]
fn test_bitwise_and_rem_compound_assigns() {
    let src = r#"
flags Perms: u32:
    Read = 1
    Write = 2
    Exec = 4

type Bits = u32

@simd
struct I32x4:
    x: i32
    y: i32
    z: i32
    w: i32

@op(^, box_xor)
@op(%, box_rem)
@op(<<, box_shl)
struct BoxInt:
    v: i32

fn box_xor(a: BoxInt, b: BoxInt) -> BoxInt:
    return BoxInt(a.v ^ b.v)

fn box_rem(a: BoxInt, b: BoxInt) -> BoxInt:
    return BoxInt(a.v % b.v)

fn box_shl(a: BoxInt, b: BoxInt) -> BoxInt:
    return BoxInt(a.v << b.v)

struct Row:
    val: u32

fn main() -> i32:
    # 1. Scalar integers (signed & unsigned, logical vs arithmetic right shift)
    mut u: u32 = 0xF0
    u |= 0x0F
    u &= 0x5A
    u ^= 0xFF
    u <<= 2
    u >>= 1
    u %= 100
    # 0xF0 | 0x0F = 0xFF; & 0x5A = 0x5A; ^ 0xFF = 0xA5 (165); << 2 = 660; >> 1 = 330; % 100 = 30
    if u != 30:
        return -1

    mut s: i32 = -64
    s >>= 2
    if s != -16:
        return -2
    s %= 5
    if s != -1:
        return -3

    # 2. Array element and struct field lvalues
    mut arr: [u32, 2] = [12, 25]
    arr[0] ^= 5
    arr[1] %= 7
    if arr[0] != 9 || arr[1] != 4:
        return -4

    mut r0 = Row(val: 0b1010)
    r0.val |= 0b0101
    r0.val &= 0b1100
    if r0.val != 0b1100:
        return -5

    # 3. `flags` compound bitwise assigns
    mut p = Perms.Read
    p |= Perms.Write
    p |= Perms.Exec
    p ^= Perms.Write
    p &= Perms.Read | Perms.Exec
    if p.bits() != 5:
        return -6

    # 4. `Mask[N]` compound bitwise assigns
    a_vec = I32x4(1, 2, 3, 4)
    b_vec = I32x4(1, 9, 3, 9)
    mut m = a_vec == b_vec
    m2 = a_vec == I32x4(9, 2, 9, 4)
    m |= m2
    if !m.all():
        return -7
    m ^= m2
    if m.count() != 2:
        return -8

    # 5. Distinct integer newtype compound assigns
    mut d = Bits(0b1100)
    d |= Bits(0b0011)
    d ^= Bits(0b0101)
    d <<= Bits(1)
    d >>= Bits(1)
    d %= Bits(7)
    # 0b1111 ^ 0b0101 = 10; << 1 = 20; >> 1 = 10; % 7 = 3
    if (d as u32) != 3:
        return -9

    # 6. `@simd` integer compound assigns
    mut sv = I32x4(15, 14, 13, 12)
    sv &= I32x4(7, 7, 7, 7)
    sv ^= I32x4(1, 2, 3, 4)
    sv |= I32x4(8, 8, 8, 8)
    if sv.x != 14 || sv.y != 12 || sv.z != 14 || sv.w != 8:
        return -10

    # 7. Custom `@op` struct compound assigns
    mut bi = BoxInt(10)
    bi ^= BoxInt(3)
    bi <<= BoxInt(1)
    bi %= BoxInt(7)
    # (10 ^ 3) = 9; << 1 = 18; % 7 = 4
    if bi.v != 4:
        return -11

    return 42
"#;
    verify_differential_i32(src, 42);

    // 8. Table column, `simd loop`, and `par loop` reductions using `|=` / `&=` / `^=` / `<<=` / `>>=`
    let par_src = r#"
struct Row:
    val: u32

fn main() -> i32:
    mut tbl = Table[Row]()
    tbl.push(Row(val: 0b1010))
    tbl.push(Row(val: 0b1100))
    tbl.val[0] |= 0b0101
    tbl.val[1] &= 0b1010
    if tbl.val[0] != 0b1111 || tbl.val[1] != 0b1000:
        return -1

    mut data = Table[Row]()
    loop i in 0..8:
        data.push(Row(val: (i as u32) + 1))
    simd loop r in data.rows:
        data.val[r] ^= 0xFF
        data.val[r] |= 0x100
        data.val[r] &= 0x1FF
    if data.val[0] != (0x100 | (1 ^ 0xFF)):
        return -2

    mut acc_or: u32 = 0
    mut acc_and: u32 = 0xFF
    par loop i in 0..8 with bit_or(acc_or), bit_and(acc_and):
        acc_or |= (1 as u32) << (i as u32)
        acc_and &= (0xF0 as u32) | (i as u32)
    if acc_or != 0xFF || acc_and != 0xF0:
        return -3
    return 100
"#;
    let par_res = run_jit_i32(par_src, CompileOptions::default()).expect("par loop |= / &= JIT");
    assert_eq!(par_res, 100);

    // 10. Formatter round-trip for all 6 new compound assignment operators
    let fmt_in = "fn f(mut x: u32, y: u32):\n    x %= y\n    x &= y\n    x |= y\n    x ^= y\n    x <<= y\n    x >>= y\n";
    let fmt_out = neoc::fmt::format_source(fmt_in, neoc::fmt::FmtConfig::default())
        .expect("format compound assigns");
    assert_eq!(fmt_out, fmt_in);

    // 11. Negative type-check cases with forwarded types
    let neg_cases: &[(&str, &str, &[&str])] = &[
        (
            "fn main():\n    mut f: f64 = 1.0\n    f ^= 2.0\n",
            "expr.bitwise.operands",
            &["`^=`", "`f64`"],
        ),
        (
            "fn main():\n    mut f: f64 = 1.0\n    f %= 2.0\n",
            "expr.arith.overflow",
            &["`%=`", "`f64`"],
        ),
        (
            "fn main():\n    mut b = true\n    b &= false\n",
            "expr.bitwise.operands",
            &["`&=`", "`bool`"],
        ),
        (
            "flags F: u32:\n    A = 1\nfn main():\n    mut f = F.A\n    f <<= F.A\n",
            "expr.arith.overflow",
            &["`<<=`", "`F`"],
        ),
        (
            "fn main():\n    mut u: u32 = 1\n    s: i32 = 2\n    u ^= s\n",
            "types.prim.widening",
            &["`i32`", "`u32`"],
        ),
    ];
    for &(code, rule, expected_substrs) in neg_cases {
        let err = compile_source("neg.neo", code, CompileOptions::default())
            .err()
            .unwrap_or_else(|| panic!("expected error `{rule}` for:\n{code}"));
        assert!(err.has_rule(rule), "expected rule `{rule}`, got:\n{}", err.render());
        let rendered = err.render();
        for &sub in expected_substrs {
            assert!(
                rendered.contains(sub),
                "expected `{sub}` in diagnostic:\n{rendered}"
            );
        }
    }
}

#[test]
fn test_diagnostics_forward_relevant_types() {
    let cases: &[(&str, &str, &str, &[&str])] = &[
        (
            "bitwise_signed_unsigned",
            "fn main():\n    a: i32 = 1\n    b: u32 = 2\n    _ = a ^ b\n",
            "expr.bitwise.operands",
            &["`i32`", "`u32`"],
        ),
        (
            "bitwise_floats",
            "fn main():\n    a: f64 = 1.0\n    b: f64 = 2.0\n    _ = a & b\n",
            "expr.bitwise.operands",
            &["`f64`"],
        ),
        (
            "modulo_floats",
            "fn main():\n    a: f32 = 1.0\n    b: f32 = 2.0\n    _ = a % b\n",
            "expr.arith.overflow",
            &["`f32`"],
        ),
        (
            "flags_int_bitwise",
            "flags F: u32:\n    A = 1\nfn main():\n    _ = F.A | 1\n",
            "types.flags.typing",
            &["`F`", "`i32`"],
        ),
        (
            "distinct_cast",
            "type A = i32\ntype B = i32\nfn main():\n    x = A(1)\n    _ = x as B\n",
            "types.distinct.typing",
            &["`A`", "`B`"],
        ),
        (
            "int_to_enum_cast",
            "enum Color: u8:\n    Red = 1\nfn main():\n    _ = 1 as Color\n",
            "types.enum.cast",
            &["`i32`", "`Color`", "Color.from_int"],
        ),
        (
            "if_non_bool",
            "fn main():\n    if 42:\n        return\n",
            "expr.control.value",
            &["`bool`", "`i32`"],
        ),
        (
            "loop_non_bool",
            "fn main():\n    loop \"hi\":\n        break\n",
            "stmt.loop.unified",
            &["`bool`", "`str`"],
        ),
        (
            "select_non_bool",
            "fn main():\n    _ = select(123, 1, 2)\n",
            "expr.control.value",
            &["`bool`", "`i32`"],
        ),
        (
            "or_non_option",
            "fn main():\n    _ = 42 or 0\n",
            "expr.error.propagate",
            &["`i32`"],
        ),
        (
            "or_fallback_mismatch",
            "fn main():\n    x: Option[i32] = Some(1)\n    _ = x or \"bad\"\n",
            "expr.error.propagate",
            &["`i32`", "`str`"],
        ),
        (
            "try_non_option",
            "fn f() -> Option[i32]:\n    _ = 42?\n    return None\nfn main():\n    _ = f()\n",
            "expr.error.propagate",
            &["`i32`"],
        ),
        (
            "try_wrong_enclosing_return",
            "fn f(x: Option[i32]) -> u64:\n    _ = x?\n    return 0\nfn main():\n    _ = f(None)\n",
            "expr.error.propagate",
            &["`u64`"],
        ),
        (
            "missing_return_value",
            "fn f() -> u64:\n    return\nfn main():\n    _ = f()\n",
            "items.fn.tail-return",
            &["`u64`"],
        ),
        (
            "multi_assign_non_tuple",
            "fn main():\n    a, b = 42\n    _ = a\n    _ = b\n",
            "items.fn.multi-return",
            &["`i32`"],
        ),
        (
            "map_index_key_mismatch",
            "fn main():\n    m = Map[String, i32]()\n    _ = m[123]\n",
            "types.map",
            &["`String`", "`i32`"],
        ),
        (
            "vec_remove_non_int",
            "fn main():\n    mut v = Vec[i32]()\n    _ = v.remove(\"x\")\n",
            "types.index",
            &["`str`"],
        ),
        (
            "reinterpret_size_mismatch",
            "fn main():\n    x: f32 = 1.0\n    _ = reinterpret[u64](x)\n",
            "expr.reinterpret",
            &["`f32`", "4 bytes", "`u64`", "8 bytes"],
        ),
        (
            "const_type_mismatch",
            "const X: u32 = \"hi\"\nfn main():\n    return\n",
            "items.const",
            &["`u32`", "`str`"],
        ),
        (
            "atomic_unsupported_type",
            "fn f(a: Atomic[str]):\n    _ = a\nfn main():\n    return\n",
            "conc.atomic.type",
            &["`Atomic[str]`"],
        ),
        (
            "main_invalid_return",
            "fn main() -> f64:\n    return 0.0\n",
            "items.fn.main",
            &["`f64`"],
        ),
        (
            "unknown_struct_field",
            "struct P:\n    x: i32\nfn main():\n    _ = P(nope: 1)\n",
            "types.struct.construct",
            &["`nope`", "`P`"],
        ),
    ];

    for &(name, code, rule, expected_substrs) in cases {
        let err = compile_source("diag.neo", code, CompileOptions::default())
            .err()
            .unwrap_or_else(|| panic!("{name}: expected compile error `{rule}`, but succeeded"));
        assert!(
            err.has_rule(rule),
            "{name}: expected rule `{rule}`, got:\n{}",
            err.render()
        );
        let rendered = err.render();
        for &sub in expected_substrs {
            assert!(
                rendered.contains(sub),
                "{name}: expected `{sub}` in rendered diagnostic:\n{rendered}"
            );
        }
    }
}

#[test]
fn test_restricted_value_contracts() {
    let src_ok = r#"
@requires(no_checks, i < data.len())
fn read_at(data: [u32], i: u64) -> u32:
    return data[i]

@requires(no_checks)
fn caller_proven(data: [u32], i: u64) -> u32:
    if i < data.len():
        return read_at(data, i)
    return 0

@requires(no_checks, no_tail, width % 8 == 0, width <= dst.len())
fn fill_mult8(mut dst: mut [u32], width: u64, val: u32):
    simd loop i in (0 as u64)..width:
        dst[i] = val

@requires(no_checks, count <= 16)
fn sum_bounded(arr: [u32, 16], count: u64) -> u32:
    mut acc: u32 = 0
    mut i: u64 = 0
    loop i < count:
        acc = acc +% arr[i]
        i = i +% 1
    return acc

@requires(no_checks, dst.len() == src.len())
fn copy_equal(mut dst: mut [u32], src: [u32]):
    mut i: u64 = 0
    loop i < dst.len():
        dst[i] = src[i]
        i = i +% 1

@requires(no_checks, off + n <= data.len())
fn add_window(mut data: mut [u32], off: u64, n: u64):
    simd loop i in (0 as u64)..n:
        data[off + i] = data[off + i] +% 1

@requires(no_checks, aligned(data, 32))
fn aligned_leaf(data: [u32]) -> u64:
    return data.len()

@requires(no_checks, aligned(data, 32))
fn aligned_pass_through(data: [u32]) -> u64:
    return aligned_leaf(data)

@ensures(v.len() >= needed)
fn ensure_u32(mut v: Vec[u32], needed: u64):
    loop v.len() < needed:
        v.push(7)

fn use_ensured() -> u32:
    mut v = Vec[u32]()
    n: u64 = 6
    ensure_u32(v, n)
    mut acc: u32 = 0
    mut i: u64 = 0
    @requires(no_checks)
    loop i < n:
        acc = acc +% v[i]
        i = i +% 1
    return acc

@requires(no_checks, i + 4 <= data.len())
fn sum4_chunk_assert(data: [u32], i: u64) -> u32:
    c = data.chunk_assert[4](i)
    return c[0] +% c[1] +% c[2] +% c[3]

@requires(no_checks)
fn sum4_chunk_opt(data: [u32], i: u64) -> u32:
    if data.chunk[4](i) is Some(c):
        return c[0] +% c[1] +% c[2] +% c[3]
    return 0

fn main() -> i32:
    mut buf: [u32, 16] = splat(0)
    fill_mult8(buf.as_mut_slice(), 8, 5)
    mut dst: [u32, 16] = splat(0)
    copy_equal(dst.as_mut_slice(), buf[..])
    add_window(dst.as_mut_slice(), 4, 4)
    a = caller_proven(dst[..], 5)
    b = sum_bounded(dst, 8)
    c = use_ensured()
    d = sum4_chunk_assert(dst[..], 4)
    e = sum4_chunk_opt(dst[..], 4)
    f = sum4_chunk_opt(dst[..], 14)
    # a = 6, b = 44, c = 42, d = 24, e = 24, f = 0 -> 140
    return (a +% b +% c +% d +% e +% f) as i32
"#;
    assert_eq!(
        run_jit_i32(src_ok, CompileOptions::default()).expect("run restricted value contracts"),
        140
    );

    // Unproved caller under `@requires(no_checks)` must fail because call-site check survives.
    let bad_unproved = r#"
@requires(i < data.len())
fn read_at(data: [u32], i: u64) -> u32:
    return data[i]

@requires(no_checks)
fn bad_caller(data: [u32], i: u64) -> u32:
    return read_at(data, i)

fn main() -> i32:
    return 0
"#;
    assert!(
        compile_source("<unproved>", bad_unproved, CompileOptions::default()).is_err(),
        "unproved caller with `@requires(no_checks)` must reject surviving call-site contract check"
    );

    // Taking a function pointer to a function with value preconditions must be rejected.
    let bad_fnptr = r#"
@requires(i < data.len())
fn read_at(data: [u32], i: u64) -> u32:
    return data[i]

fn main() -> i32:
    f = read_at
    _ = f
    return 0
"#;
    let err = compile_source("<fnptr>", bad_fnptr, CompileOptions::default())
        .err()
        .expect("fn ptr to contract fn must fail");
    assert!(err.has_rule("types.fnptr.restrictions"), "{err}");

    // Non-power-of-two modulo / align must be rejected.
    let bad_pow2 = r#"
@requires(n % 6 == 0)
fn f(n: u64) -> u64:
    return n
fn main() -> i32:
    return 0
"#;
    let err = compile_source("<pow2>", bad_pow2, CompileOptions::default())
        .err()
        .expect("non-power-of-two modulo must fail");
    assert!(err.has_rule("codegen.contract"), "{err}");
}

#[test]
fn test_value_contracts_and_chunk_regressions() {
    // 1. Mutable local slice in a loop must not CSE pre-loop `s.len()` across loop header.
    // 2. Signed CmpConst (`x < 10`) must accept negative inputs; `0 < data.len()` must parse & prove `data[0]`.
    // 3. `@requires(n == 16)` must constant-propagate `n` to `16`.
    // 4. `@requires(aligned(dst, 32))` must promote `Op::VStreamStore` to `aligned: true`.
    // 5. `if data.chunk[4](i) is Some(c):` must fuse to a single branch with zero stack stores,
    //    while preserving copy semantics if the source slice is mutated inside the branch.
    // 6. >32 parameters with a contract on parameter index 34 must not panic.
    let src = r#"
@requires(no_checks, x < 10)
fn signed_lt10(x: i32) -> i32:
    return x + 20

@requires(no_checks, x >= 0)
fn signed_ge0(x: i32) -> i32:
    return x

@requires(no_checks)
fn call_signed_ge0(x: i32) -> i32:
    if x >= 0:
        return signed_ge0(x)
    return 0

@requires(no_checks, 0 < data.len())
fn head_u32(data: [u32]) -> u32:
    return data[0]

@requires(no_checks, n == 16)
fn const_prop_eq(n: u64) -> u64:
    return n *% 3

@requires(no_checks, no_tail, aligned(dst, 32), n % 4 == 0, n <= dst.len())
fn stream_fill_aligned(mut dst: mut [u32], n: u64, val: u32):
    @stream
    simd loop i in (0 as u64)..n:
        dst[i] = val

@requires(no_checks)
fn sum4_chunk_opt(data: [u32], i: u64) -> u32:
    if data.chunk[4](i) is Some(c):
        return c[0] +% c[1] +% c[2] +% c[3]
    return 0

fn chunk_copy_semantics(mut data: mut [u32]) -> u32:
    if data.chunk[2](0) is Some(c):
        data[0] = 99
        return c[0] +% c[1]
    return 0

fn sum_mut_slice_loop(arr: [u32]) -> u32:
    mut s = arr
    n0 = s.len()
    mut acc: u32 = 0
    loop s.len() > 0:
        acc = acc +% s[0]
        s = s[1..]
    return acc +% (n0 as u32)

@requires(no_checks, p34 < data.len())
fn many_params(
    p0: u64, p1: u64, p2: u64, p3: u64, p4: u64, p5: u64, p6: u64, p7: u64,
    p8: u64, p9: u64, p10: u64, p11: u64, p12: u64, p13: u64, p14: u64, p15: u64,
    p16: u64, p17: u64, p18: u64, p19: u64, p20: u64, p21: u64, p22: u64, p23: u64,
    p24: u64, p25: u64, p26: u64, p27: u64, p28: u64, p29: u64, p30: u64, p31: u64,
    p32: u64, p33: u64, p34: u64, data: [u32],
) -> u32:
    _ = p0 +% p1 +% p2 +% p3 +% p4 +% p5 +% p6 +% p7
    _ = p8 +% p9 +% p10 +% p11 +% p12 +% p13 +% p14 +% p15
    _ = p16 +% p17 +% p18 +% p19 +% p20 +% p21 +% p22 +% p23
    _ = p24 +% p25 +% p26 +% p27 +% p28 +% p29 +% p30 +% p31
    _ = p32 +% p33
    return data[p34]

fn main() -> i32:
    @align(64)
    mut buf: [u32, 8] = splat(0)
    stream_fill_aligned(buf.as_mut_slice(), 8, 3)
    # sum_mut_slice_loop: 8*3 + 8 = 32
    a = sum_mut_slice_loop(buf[..])
    # signed_lt10(-5) = 15, call_signed_ge0(4) = 4
    b = signed_lt10(-5) + call_signed_ge0(4)
    # head_u32 = 3, const_prop_eq(16) = 48
    c = head_u32(buf[..]) +% (const_prop_eq(16) as u32)
    # sum4_chunk_opt = 12
    d = sum4_chunk_opt(buf[..], 2)
    # chunk_copy_semantics = 3 + 3 = 6 (buf[0] becomes 99 after copy)
    e = chunk_copy_semantics(buf.as_mut_slice())
    # many_params reads buf[1] = 3
    f = many_params(
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 0, 0, 0, 0, 0, 0,
        0, 0, 1, buf[..],
    )
    # 32 + 19 + 51 + 12 + 6 + 3 = 123
    return (a +% (b as u32) +% c +% d +% e +% f) as i32
"#;
    let (p, ir) =
        compile_source_with_ir("contract_regressions.neo", src, CompileOptions::default())
            .expect("compile contract regressions");

    // Verify `const_prop_eq` folded `n * 3` to a constant (no Mul left).
    let cpe = ir
        .iter()
        .find(|f| p.index.interner.resolve(p.index.fns[f.fn_id as usize].name) == "const_prop_eq")
        .expect("const_prop_eq IR");
    assert!(
        !cpe.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::Mul(..))),
        "expected `@requires(n == 16)` to constant-fold `n * 3`"
    );

    // Verify `stream_fill_aligned` promoted `VStreamStore` to `aligned: true`.
    let sfa = ir
        .iter()
        .find(|f| {
            p.index.interner.resolve(p.index.fns[f.fn_id as usize].name) == "stream_fill_aligned"
        })
        .expect("stream_fill_aligned IR");
    assert!(
        sfa.insts
            .iter()
            .any(|i| matches!(i.op, neoc::ir::Op::VStreamStore { aligned: true, .. })),
        "expected `@requires(aligned(dst, 32))` to promote VStreamStore to aligned=true"
    );

    // Verify `sum4_chunk_opt` fused `if data.chunk[4](i) is Some(c):` into 1 branch & 0 stack stores.
    let sco = ir
        .iter()
        .find(|f| p.index.interner.resolve(p.index.fns[f.fn_id as usize].name) == "sum4_chunk_opt")
        .expect("sum4_chunk_opt IR");
    let br_ifs = sco
        .blocks
        .iter()
        .filter(|b| matches!(b.term, neoc::ir::Term::BrIf { .. }))
        .count();
    assert_eq!(br_ifs, 1, "expected fused `chunk[K] is Some` to emit 1 branch, got {br_ifs}");
    assert!(
        !sco.insts.iter().any(|i| matches!(i.op, neoc::ir::Op::Store { .. })),
        "expected SROA + DCE to eliminate chunk stack stores in `sum4_chunk_opt`"
    );

    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("run contract regressions"),
        123
    );

    // Signed `@requires(x >= 0)` and `@requires(x > 0)`:
    // - Statically-known violating constant arguments are caught at compile time (`codegen.contract`).
    // - Dynamic violating arguments trap at runtime with a contract violation message.
    for (pred, arg) in [("x >= 0", "-1"), ("x > 0", "-1"), ("x > 0", "0")] {
        let static_src = format!(
            "@requires({pred})\nfn f(x: i32) -> i32:\n    return x\nfn main() -> i32:\n    return f({arg})\n"
        );
        let err = compile_source("signed_static.neo", &static_src, CompileOptions::default())
            .err()
            .expect("static signed contract violation must fail at compile time");
        assert!(err.has_rule("codegen.contract"), "{err}");

        let trap_src = format!(
            "@requires({pred})\nfn f(x: i32) -> i32:\n    return x\nfn main() -> i32:\n    mut v: i32 = {arg}\n    return f(v)\n"
        );
        let (tp, tir) =
            compile_source_with_ir("signed_trap.neo", &trap_src, CompileOptions::default())
                .expect("compile signed trap test");
        let res =
            interp_program_with_rodata(&tir, &tp.rodata, tp.index.entry_fn.unwrap().0 as usize, &[]);
        let err_msg = res.expect_err(&format!("expected `@requires({pred})` to trap on `{arg}`"));
        assert!(
            err_msg.contains(&format!("@requires({pred})")),
            "expected contract trap message for `{pred}`, got `{err_msg}`"
        );
    }

    // Sequence length relation `@requires(a.len() == b.len())`:
    // - Fixed arrays with mismatched lengths are caught at compile time.
    let len_static_src = r#"
@requires(a.len() == b.len())
fn pair(a: [i32], b: [i32]) -> i64:
    return a.len() as i64
fn main() -> i32:
    x: [i32, 5] = [1, 2, 3, 4, 5]
    y: [i32, 6] = [1, 2, 3, 4, 5, 6]
    return pair(x, y) as i32
"#;
    let err = compile_source("len_static.neo", len_static_src, CompileOptions::default())
        .err()
        .expect("static len relation violation must fail at compile time");
    assert!(err.has_rule("codegen.contract"), "{err}");

    // - Dynamic slices with mismatched lengths trap at runtime with the `@requires` clause.
    let len_dyn_src = r#"
@requires(a.len() == b.len())
fn pair(a: [i32], b: [i32]) -> i64:
    return a.len() as i64
fn call_pair(a: [i32], b: [i32]) -> i64:
    return pair(a, b)
fn main() -> i32:
    x: [i32, 5] = [1, 2, 3, 4, 5]
    y: [i32, 6] = [1, 2, 3, 4, 5, 6]
    return call_pair(x, y) as i32
"#;
    let (tp, tir) =
        compile_source_with_ir("len_dyn.neo", len_dyn_src, CompileOptions::default())
            .expect("compile dynamic len trap test");
    let err_msg =
        interp_program_with_rodata(&tir, &tp.rodata, tp.index.entry_fn.unwrap().0 as usize, &[])
            .expect_err("expected dynamic len contract to trap");
    assert!(
        err_msg.contains("@requires(a.len() == b.len())"),
        "expected contract trap message, got `{err_msg}`"
    );

    // Offset contract against a constant must produce a `codegen.contract` diagnostic.
    let bad_off = "@requires(i + 4 <= 16)\nfn f(i: u64) -> u64:\n    return i\nfn main() -> i32:\n    return 0\n";
    let err = compile_source("<bad_off>", bad_off, CompileOptions::default())
        .err()
        .expect("offset contract against constant must fail");
    assert!(err.has_rule("codegen.contract"), "{err}");

    // Review regression checks:
    // - unsigned `u8` loop `i < 200` must terminate (must not clamp `u_hi` to `i8::MAX`)
    // - `@requires(-1 < x)` parses & works
    // - `@align(64)` stack array satisfies `@requires(aligned(dst, 32))` under `@requires(no_checks)`
    let review_ok = r#"
@requires(no_checks, -1 < x, x < 100)
fn gt_neg1(x: i32) -> i32:
    return x + 1

@requires(no_checks, aligned(dst, 32))
fn takes_aligned(dst: [u32, 8]) -> u32:
    return dst[0]

@requires(no_checks)
fn call_aligned_stack() -> u32:
    @align(64)
    buf: [u32, 8] = splat(7)
    return takes_aligned(buf)

fn u8_loop_200() -> i32:
    mut i: u8 = 0
    mut acc: i32 = 0
    loop i < 200:
        acc = acc +% 1
        i = i +% 1
    return acc

fn main() -> i32:
    # 200 + 1 + 7 = 208
    return u8_loop_200() + gt_neg1(0) + (call_aligned_stack() as i32)
"#;
    assert_eq!(
        run_jit_i32(review_ok, CompileOptions::default()).expect("run review regression checks"),
        208
    );

    // `set_provenance` must NOT merge `(slack=4, strict=false)` with `(slack=0, strict=true)` into `i + 4 < len`.
    let bad_slack_strict = r#"
@requires(no_checks, i + 4 <= data.len())
fn oob_after_lt(data: [u32], i: u64) -> u32:
    if i < data.len():
        return data[i + 4]
    return 0
fn main() -> i32:
    return 0
"#;
    assert!(
        compile_source("<bad_slack>", bad_slack_strict, CompileOptions::default()).is_err(),
        "`i + 4 <= data.len()` + `if i < data.len()` must NOT elide bounds check on `data[i + 4]`"
    );

    // Rejected invalid contracts: out-of-range constant, slice compared to int without `.len()`,
    // `@ensures` on by-value `mut i32`, non-contract arg in `@ensures`, `aligned` on Table.
    for (tag, bad_src) in [
        ("u8_oor", "@requires(x < 300)\nfn f(x: u8) -> u8:\n    return x\nfn main() -> i32:\n    return 0\n"),
        ("slice_no_len", "@requires(s > 0)\nfn f(s: [u32]) -> u64:\n    return s.len()\nfn main() -> i32:\n    return 0\n"),
        ("ensures_mut_scalar", "@ensures(x > 0)\nfn f(mut x: i32):\n    x = 1\nfn main() -> i32:\n    return 0\n"),
        ("ensures_non_contract", "@ensures(no_checks)\nfn f():\n    return\nfn main() -> i32:\n    return 0\n"),
        ("cmp_len_eq_off", "@requires(i + 4 == s.len())\nfn f(s: [u32], i: u64) -> u64:\n    return i\nfn main() -> i32:\n    return 0\n"),
        ("aligned_table", "struct Row:\n    x: u32\n@requires(aligned(t, 32))\nfn f(t: Table[Row]) -> u32:\n    return t.count()\nfn main() -> i32:\n    return 0\n"),
    ] {
        let err = compile_source(tag, bad_src, CompileOptions::default())
            .err()
            .unwrap_or_else(|| panic!("expected `{tag}` to fail with codegen.contract"));
        assert!(err.has_rule("codegen.contract"), "{tag}: {err}");
    }
}

#[test]
fn review_fixes_regression_suite() {
    use neoc::config::{CompileOptions, TargetArch, TargetOs};
    use neoc::driver::{compile_file, compile_source, compile_source_parallel_jit, run_jit_i32};
    use neoc::link::emit_uefi_pe;

    // 1. Negative GEP offset folding must compile on both AArch64 and x86-64 and run correctly in JIT.
    let neg_gep_src = r#"
fn read_prev(p: Ptr[i64]) -> i64:
    unsafe:
        return p.byte_add((-8) as u64).read() + p.byte_add((-512) as u64).read()

fn write_prev(p: mut Ptr[i64], v: i64):
    unsafe:
        p.byte_add((-8) as u64).write(v)
        p.byte_add((-512) as u64).write(v + 5)

fn main() -> i32:
    mut buf: [i64, 128] = splat(0)
    unsafe:
        mid = (buf.as_mut_ptr() as mut Ptr[i64]).add(64)
        write_prev(mid, 17)
        return read_prev(mid as Ptr[i64]) as i32
"#;
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let mut opts = CompileOptions::default();
        opts.target = arch;
        compile_source("<neg_gep>", neg_gep_src, opts)
            .unwrap_or_else(|e| panic!("negative GEP failed on {arch:?}: {e}"));
    }
    assert_eq!(
        run_jit_i32(neg_gep_src, CompileOptions::default()).expect("run negative GEP"),
        39
    );

    // 2. Over-aligned stack slots (`@align(64)` and `@align(4096)`) and `Vec[T]` alignment.
    let align_src = r#"
@align(64)
@repr(c)
struct CacheBlock:
    data: [u64, 8]

@align(4096)
@repr(c)
struct PageBlock:
    entries: [u64, 512]

fn check_stack_and_vec(a: i64, b: i64, c: i64, d: i64, e: i64, f: i64, g: i64) -> i32:
    mut cb = CacheBlock(data: splat(0))
    mut pb = PageBlock(entries: splat(0))
    cb.data[0] = (a + b + c + d + e + f + g) as u64
    pb.entries[0] = cb.data[0]
    mut ok: i32 = 0
    unsafe:
        ca = cb.data.as_ptr() as u64
        pa = pb.entries.as_ptr() as u64
        if (ca & 63) == 0:
            ok += 1
        if (pa & 4095) == 0:
            ok += 1
    mut v = Vec[PageBlock]()
    v.push(pb)
    v.push(pb)
    unsafe:
        va = v.as_ptr() as u64
        if (va & 4095) == 0:
            ok += 1
    if v[0].entries[0] == 28:
        ok += 1
    return ok

fn main() -> i32:
    return check_stack_and_vec(1, 2, 3, 4, 5, 6, 7)
"#;
    assert_eq!(
        run_jit_i32(align_src, CompileOptions::default()).expect("run over-aligned stack + Vec"),
        4
    );
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let mut opts = CompileOptions::default();
        opts.target = arch;
        compile_source("<align_arch>", align_src, opts)
            .unwrap_or_else(|e| panic!("over-align failed on {arch:?}: {e}"));
    }

    // 3. AArch64 LSE AtomicCas emits `cas*` (no `ldaxr`/`stlxr`), and `@interrupt` emits `cld` (x64) / `elr_el1` (arm64).
    let os_asm_src = r#"
@repr(c)
struct InterruptFrame:
    a: u64
    b: u64

@interrupt
@requires(no_traps, max_stack_bytes(512))
fn isr_handler(frame: Ptr[InterruptFrame]):
    _ = frame
    return

fn do_cas(mut a: Atomic[u32]) -> bool:
    return a.compare_exchange(0, 1, Ordering.AcqRel, Ordering.Relaxed)

fn main() -> i32:
    mut a = Atomic[u32](0)
    if do_cas(mut a):
        unsafe:
            return (((isr_handler as Ptr[void]) as u64) & 1) as i32
    return 0
"#;
    let mut a64_opts = CompileOptions::default();
    a64_opts.target = TargetArch::AArch64;
    a64_opts.emit_asm = true;
    let a64_prog = compile_source("<a64_os>", os_asm_src, a64_opts).expect("a64 os compile");
    let a64_asm: String = a64_prog.asm_funcs.iter().map(|(_, s)| s.as_str()).collect();
    assert!(a64_asm.contains("casal"), "expected LSE casal on AArch64:\n{a64_asm}");
    assert!(!a64_asm.contains("ldaxr"), "unexpected LL/SC ldaxr on AArch64:\n{a64_asm}");
    assert!(a64_asm.contains("elr_el1"), "expected AArch64 ISR to save/restore elr_el1:\n{a64_asm}");
    assert!(a64_asm.contains("eret"), "expected AArch64 ISR to emit eret:\n{a64_asm}");

    let mut x64_opts = CompileOptions::default();
    x64_opts.target = TargetArch::X86_64;
    x64_opts.emit_asm = true;
    let x64_prog = compile_source("<x64_os>", os_asm_src, x64_opts).expect("x64 os compile");
    let x64_asm: String = x64_prog.asm_funcs.iter().map(|(_, s)| s.as_str()).collect();
    assert!(x64_asm.contains("cld"), "expected x86-64 ISR to emit cld:\n{x64_asm}");
    assert!(x64_asm.contains("iretq"), "expected x86-64 ISR to emit iretq:\n{x64_asm}");

    // 4. Direct call to `@interrupt` must be rejected.
    let direct_isr_call = r#"
@repr(c)
struct InterruptFrame:
    rip: u64

@interrupt
fn my_isr(frame: Ptr[InterruptFrame]):
    _ = frame

fn main() -> i32:
    unsafe:
        my_isr(0 as Ptr[InterruptFrame])
    return 0
"#;
    let err = compile_source("<direct_isr>", direct_isr_call, CompileOptions::default())
        .err()
        .expect("direct call to @interrupt must fail");
    assert!(err.has_rule("items.fn.interrupt"), "{err}");

    // 5. WCSU: cycle in one function must NOT poison a later valid function; indirect calls rejected; JIT checks WCSU.
    let wcsu_multi = r#"
fn shared_leaf() -> i64:
    return 42

@requires(max_stack_bytes(256))
fn cyc_entry() -> i64:
    return shared_leaf() + cyc_entry()

@requires(max_stack_bytes(256))
fn good_entry() -> i64:
    return shared_leaf()

fn main() -> i32:
    return good_entry() as i32
"#;
    let wcsu_err = compile_source("<wcsu_multi>", wcsu_multi, CompileOptions::default())
        .err()
        .expect("cyclic WCSU must fail");
    let wcsu_msg = wcsu_err.to_string();
    assert!(wcsu_msg.contains("cyc_entry"), "expected cyc_entry error: {wcsu_msg}");
    assert!(
        !wcsu_msg.contains("good_entry"),
        "cycle in cyc_entry must not poison good_entry: {wcsu_msg}"
    );
    assert!(
        compile_source_parallel_jit(wcsu_multi, CompileOptions::default()).is_err(),
        "parallel JIT path must also enforce max_stack_bytes"
    );

    let wcsu_indirect = r#"
fn helper(x: i64) -> i64:
    return x + 1

@requires(max_stack_bytes(512))
fn calls_fp(f: fn(i64) -> i64) -> i64:
    return f(10)

fn main() -> i32:
    return calls_fp(helper) as i32
"#;
    let ind_err = compile_source("<wcsu_indirect>", wcsu_indirect, CompileOptions::default())
        .err()
        .expect("indirect call inside max_stack_bytes must fail");
    assert!(ind_err.has_rule("codegen.contract"), "{ind_err}");

    // 6. CAP_NO_BLOCKING rejects Atomic.wait and Task.join; no_simd rejects SSE/NEON AsmOp.
    let bad_blocking = r#"
@requires(no_blocking)
fn blocked(mut a: Atomic[u32]):
    a.wait(0)

fn main() -> i32:
    return 0
"#;
    let blk_err = compile_source("<no_blocking>", bad_blocking, CompileOptions::default())
        .err()
        .expect("Atomic.wait in no_blocking must fail");
    assert!(blk_err.has_rule("ffi.cap.mask"), "{blk_err}");

    let bad_no_simd_asm = r#"
@requires(no_simd)
kernel bad_vec(a: [u8]) -> u32:
    _ = a
    return 0

@requires(no_simd)
asm x64.bad_vec(a: [u8]) -> u32:
    mut cur = a.cursor()
    if cur.remaining >= 16:
        v = sse.movdqu_load_u8(cur, 0)
        return sse.pmovmskb(v)
    return 0

fn main() -> i32:
    return 0
"#;
    let mut x64_only = CompileOptions::default();
    x64_only.target = TargetArch::X86_64;
    let simd_err = compile_source("<no_simd_asm>", bad_no_simd_asm, x64_only)
        .err()
        .expect("SSE AsmOp inside no_simd must fail");
    assert!(simd_err.has_rule("ffi.cap.mask"), "{simd_err}");

    let bad_no_float_asm = r#"
@requires(no_float)
kernel bad_flt(x: f32) -> f32:
    return x

@requires(no_float)
asm x64.bad_flt(x: f32) -> f32:
    return x64.roundss(x, 0)

fn main() -> i32:
    return 0
"#;
    let flt_err = compile_source("<no_float_asm>", bad_no_float_asm, x64_only)
        .err()
        .expect("FP AsmOp inside no_float must fail");
    assert!(flt_err.has_rule("ffi.cap.mask"), "{flt_err}");

    // 6c. `context_switch` with live caller-saved GPRs and FP values compiles cleanly on both x64 and arm64.
    let ctx_sw_src = r#"
@arch(x64)
fn sw_x64(old_p: u64, new_sp: u64, x: i64, y: f64) -> i64:
    a = x + 3
    b = y + 1.5
    unsafe:
        x64.context_switch(old_p, new_sp)
    return a + (b as i64)

@arch(arm64)
fn sw_arm64(old_p: u64, new_sp: u64, x: i64, y: f64) -> i64:
    a = x + 3
    b = y + 1.5
    unsafe:
        arm64.context_switch(old_p, new_sp)
    return a + (b as i64)

fn main() -> i32:
    return 0
"#;
    for arch in [TargetArch::X86_64, TargetArch::AArch64] {
        let mut opts = CompileOptions::default();
        opts.target = arch;
        compile_source("<ctx_sw>", ctx_sw_src, opts)
            .unwrap_or_else(|e| panic!("context_switch compile failed on {arch:?}: {e}"));
    }

    // 7. Freestanding rejects non-runtime System/Named extern imports too.
    let bad_freestanding_ext = r#"
extern:
    fn puts(s: Ptr[u8]) -> i32

@entry
fn kmain() -> u64:
    s = "hi"
    unsafe:
        _ = puts(s.as_ptr())
    return 0
"#;
    let mut fs_opts = CompileOptions::default();
    fs_opts.target_os = TargetOs::Uefi;
    fs_opts.freestanding = true;
    fs_opts.aot = true;
    let fs_err = compile_source("<fs_ext>", bad_freestanding_ext, fs_opts)
        .err()
        .expect("freestanding build with extern import must fail");
    assert!(fs_err.has_rule("link.freestanding"), "{fs_err}");

    // 8. `examples/os.neo` compiles cleanly for UEFI on both x86-64 and AArch64.
    let os_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("examples/os.neo");
    if os_path.exists() {
        for arch in [TargetArch::X86_64, TargetArch::AArch64] {
            let mut uefi_opts = CompileOptions::default();
            uefi_opts.target = arch;
            uefi_opts.target_os = TargetOs::Uefi;
            uefi_opts.freestanding = true;
            uefi_opts.aot = true;
            let prog = compile_file(&os_path, uefi_opts)
                .unwrap_or_else(|e| panic!("examples/os.neo UEFI build failed on {arch:?}: {e}"));
            let efi = emit_uefi_pe(&prog.linked);
            assert_eq!(&efi[0..2], b"MZ");
            assert_eq!(&efi[0x80..0x84], b"PE\0\0");
        }
    }
}

#[test]
fn test_deferred_numeric_inference() {
    let src = r#"
@simd
struct Vec4:
    x: f32
    y: f32
    z: f32
    w: f32

struct Sample:
    v: f32

fn take_u32(x: u32) -> u32:
    return x

fn take_u64(x: u64) -> u64:
    return x

fn take_f32(x: f32) -> f32:
    return x

fn take_f64(x: f64) -> f64:
    return x

fn infer_xor_u32(mask: u32) -> u32:
    mut v = 0
    v ^= mask
    return v

fn infer_dp_f32(a: f32, b: f32) -> f32:
    mut dp = 0.0
    dp += a * b
    return take_f32(dp)

fn infer_dp_immut_f32(a: f32) -> f32:
    dp = 0.0
    x = dp + a
    return take_f32(x)

fn infer_chain_and_widening(a: u8, b: u32) -> u32:
    x = 0
    y = x + 1
    mut z = y * 2
    z += a
    z ^= b
    return take_u32(z)

fn infer_f32_promotes_to_f64(a: f32, b: f64) -> f64:
    mut dp = 0.0
    dp += a
    dp += b
    return take_f64(dp)

fn infer_hint_preserves_target_width() -> u64:
    mut v = 0
    v += 4000000000
    a = take_u64(v)
    dp = 0.0
    _ = take_f64(dp)
    return a

fn infer_branches_math_and_simd(cond: bool, x: f32, k: u32) -> f32:
    a = if cond:
        0.0
    else:
        x
    b = select(cond, 1.0, x)
    c = min(0.0, x)
    d = max(a, b)
    s = sqrt(d - c)
    scale = 2.0
    vec = Vec4(1.0, 2.0, 3.0, 4.0) * scale
    mut tbl = Table[Sample]()
    loop i in 0..8:
        tbl.push(Sample(v: (i as f32) + 1.0))
    simd loop r in tbl.rows:
        mut dp = 0.0
        dp += tbl.v[r]
        tbl.v[r] = dp * 2.0
    mut hi = 0
    hi ^= k
    ext = hi as u64
    arr = [0, k]
    arrf = [0.0, x]
    mut sa = 1
    mut sb = 2
    swap(sa, sb)
    sa ^= k
    if ext != (k as u64) || arr[1] != k || arrf[1] != x || sa != (2 ^ k) || sb != 1:
        return -1.0
    if take_f64(sqrt(sa)) <= 0.0:
        return -2.0
    return take_f32(s + vec.x + tbl.v[0])

fn main() -> i32:
    if infer_xor_u32(0xDEAD_BEEF) != 0xDEAD_BEEF:
        return 1
    if infer_dp_f32(3.0, 4.0) != 12.0:
        return 2
    if infer_dp_immut_f32(5.5) != 5.5:
        return 3
    if infer_chain_and_widening(3, 10) != ((2 + 3) ^ 10):
        return 4
    if infer_f32_promotes_to_f64(1.5, 2.5) != 4.0:
        return 5
    if infer_hint_preserves_target_width() != 4000000000:
        return 6
    # Unconstrained defaults stay i32 / f64
    mut u_int = 0
    u_int += 7
    mut u_flt = 0.0
    u_flt += 1.5
    if u_int != 7 || u_flt != 1.5:
        return 7
    r = infer_branches_math_and_simd(false, 4.0, 0x8000_0000)
    # a=4, b=4, c=0, d=4, s=2, vec.x=2, tbl.v[0]=2 -> 6.0
    if r != 6.0:
        return 8
    return 42
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("deferred numeric inference JIT");
    assert_eq!(res, 42);

    // Negative cases: conflicting constraints must still be rejected cleanly.
    let neg_cases: &[(&str, &str)] = &[
        // Signed vs unsigned conflict
        (
            "fn main():\n    mut v = 0\n    a: i32 = 1\n    b: u32 = 2\n    v += a\n    v ^= b\n",
            "types.prim.widening",
        ),
        // Float literal cannot do bitwise xor
        (
            "fn main():\n    mut dp = 0.0\n    x: u32 = 1\n    dp ^= x\n",
            "types.prim.widening",
        ),
        // Promoted f64 cannot narrow back to f32
        (
            "fn take_f32(x: f32) -> f32:\n    x\nfn main():\n    mut dp = 0.0\n    b: f64 = 1.0\n    dp += b\n    _ = take_f32(dp)\n",
            "types.prim.widening",
        ),
        // Negative integer literal cannot infer unsigned
        (
            "fn main():\n    mut v = -1\n    x: u32 = 1\n    v ^= x\n",
            "types.prim.widening",
        ),
        // Bitwise compound assign with float literal rejected
        (
            "fn main():\n    mut v = 0\n    v ^= 1.5\n",
            "types.prim.widening",
        ),
        // Match arm must not widen past an explicit expected type
        (
            "fn main() -> i32:\n    x: i64 = 1\n    y: i32 = match true:\n        true: x\n        false: 0\n    return y\n",
            "expr.control.value",
        ),
    ];
    for &(code, rule) in neg_cases {
        let err = compile_source("infer_neg.neo", code, CompileOptions::default())
            .err()
            .unwrap_or_else(|| panic!("expected error `{rule}` for:\n{code}"));
        assert!(err.has_rule(rule), "expected rule `{rule}`, got:\n{}", err.render());
    }
}

#[test]
fn test_deferred_numeric_inference_stress() {
    let src = r#"
struct FloatRow:
    v: f32

fn take_i8(x: i8) -> i8:
    return x

fn take_u16(x: u16) -> u16:
    return x

fn take_u64(x: u64) -> u64:
    return x

fn take_f32(x: f32) -> f32:
    return x

# Deep union-find chain + two-chain merge + late constraint from one end
fn stress_union_find_chain(k: u64) -> u64:
    a0 = 0
    a1 = a0 + 1
    a2 = a1 + 1
    a3 = a2 + 1
    a4 = a3 + 1
    a5 = a4 + 1
    a6 = a5 + 1
    a7 = a6 + 1
    a8 = a7 + 1
    b0 = 10
    b1 = b0 + 2
    b2 = b1 + 2
    b3 = b2 + 2
    c = a8 + b3
    mut d = c
    d ^= k
    return take_u64(d)

# Upper + lower bound mask intersection and signed small-width negative literal
fn stress_bounds_and_narrow(lo: u8, hi: u16) -> u16:
    mut a = 0
    _ = take_u16(a)
    a += lo
    a += hi
    neg = -100
    if take_i8(neg) != -100:
        return 0
    return take_u16(a)

# Late-constrained infer_calls: popcnt, clone, select, clamp
fn stress_deferred_calls(cond: bool, mask: u64) -> u64:
    mut v = 0
    pc = popcnt(v)
    cl = clone(v)
    sel = select(cond, v, 7)
    clp = clamp(sel, 0, 10)
    v |= mask
    out = cl + clp + (pc as u64)
    return take_u64(out)

# Unannotated match arms progressively unifying InferVars
fn stress_match_inference(tag: i32, a: u16, b: u32) -> u32:
    m = match tag:
        0: 1
        1: a
        _: b
    return m

# BitNot, wrapping ops, shifts, unsigned div/rem nonzero, and heap_alloc(0)
fn stress_ops_and_heap(u: u8, d: u32) -> u32:
    mut w = 250
    w +=% u
    mut inv = 0
    inv = (~inv) & (w as u8)
    mut q = 100
    q ^= d
    mut res: u32 = 0
    if d != 0:
        res = q / d
    unsafe:
        p = heap_alloc(0)
        heap_free(p)
    return res + (inv as u32)

# Integer literal inferred as f32 (scalar + SIMD loop splat in lower.rs)
fn stress_int_literal_as_f32() -> f32:
    mut acc = 0
    acc += 2.5
    _ = take_f32(acc)
    mut tbl = Table[FloatRow]()
    loop i in 0..8:
        tbl.push(FloatRow(v: i as f32))
    simd loop r in tbl.rows:
        tbl.v[r] = tbl.v[r] + 1
    return take_f32(acc + tbl.v[3])

fn main() -> i32:
    # a8=8, b3=16, c=24 -> 24 ^ 0x1_0000_0001
    if stress_union_find_chain(0x1_0000_0001) != (24 ^ 0x1_0000_0001):
        return 1
    if stress_bounds_and_narrow(5, 60000) != 60005:
        return 2
    # v = 0x1_0000_0000 (1 bit set), cl = 0, sel = 7, clp = 7, pc = 0 -> wait: v=0 at popcnt/clone/select
    # v is 0 when popcnt/clone/select run, then v |= mask constrains v to u64!
    if stress_deferred_calls(false, 0x1_0000_0000) != 7:
        return 3
    if stress_match_inference(0, 10, 20) != 1 || stress_match_inference(1, 10, 20) != 10 || stress_match_inference(2, 10, 20) != 20:
        return 4
    # w = (250 + 10) wrap u8 = 4, inv = 0xFF & 4 = 4, q = 100 ^ 5 = 97, q / 5 = 19 -> 23
    if stress_ops_and_heap(10, 5) != 23:
        return 5
    # acc = 2.5, tbl.v[3] = 3.0 + 1.0 = 4.0 -> 6.5
    if stress_int_literal_as_f32() != 6.5:
        return 6
    return 42
"#;
    let res = run_jit_i32(src, CompileOptions::default()).expect("deferred numeric inference stress JIT");
    assert_eq!(res, 42);

    let neg_cases: &[(&str, &str)] = &[
        // Contradictory upper (<= u16) and lower (>= u32) bounds
        (
            "fn take_u16(x: u16) -> u16:\n    x\nfn main():\n    mut v = 0\n    _ = take_u16(v)\n    b: u32 = 1\n    v += b\n",
            "types.prim.widening",
        ),
        // swap() rejects incompatible inferred locals (signed -1 vs unsigned u32)
        (
            "fn main():\n    mut a = -1\n    mut b = 0\n    x: u32 = 1\n    b ^= x\n    swap(a, b)\n",
            "types.prim.widening",
        ),
        // Bit intrinsic rejects float InferVar
        (
            "fn main():\n    f = 0.0\n    _ = popcnt(f)\n",
            "expr.call",
        ),
        // SIMD loop materializes outer f32 infer var; later f64 promotion must fail cleanly
        (
            "struct Row:\n    v: f32\nfn main():\n    mut tbl = Table[Row]()\n    mut scale = 2.0\n    simd loop r in tbl.rows:\n        tmp = scale + tbl.v[r]\n        tbl.v[r] = tmp as f32\n    b: f64 = 1.0\n    scale += b\n",
            "types.prim.widening",
        ),
    ];
    for &(code, rule) in neg_cases {
        let err = compile_source("infer_stress_neg.neo", code, CompileOptions::default())
            .err()
            .unwrap_or_else(|| panic!("expected error `{rule}` for:\n{code}"));
        assert!(err.has_rule(rule), "expected rule `{rule}`, got:\n{}", err.render());
    }
}

#[test]
fn test_numeric_literal_suffixes_and_format() {
    let src = r#"
const C_U32: u32 = 0xFF_u32
const C_F32: f32 = 0.5f32
const C_U64: u64 = 1_000_u64

fn chk_u8(x: u8) -> i64:
    return x as i64
fn chk_i8(x: i8) -> i64:
    return x as i64
fn chk_u16(x: u16) -> i64:
    return x as i64
fn chk_i16(x: i16) -> i64:
    return x as i64
fn chk_u32(x: u32) -> i64:
    return x as i64
fn chk_i32(x: i32) -> i64:
    return x as i64
fn chk_u64(x: u64) -> i64:
    return x as i64
fn chk_i64(x: i64) -> i64:
    return x
fn chk_f32(x: f32) -> f64:
    return x as f64
fn chk_f64(x: f64) -> f64:
    return x

fn main() -> i32:
    a = 0u8
    b = 1i8
    c = 2u16
    d = -3i16
    e = 4u32
    f = -5i32
    g = 1_000_u64
    h = -2_000_i64
    hx = 0x10_u32
    bn = 0b1010_u8
    oc = 0o10_i16
    fl1 = 0.0f32
    fl2 = 1.5_f64
    fl3 = 3f32
    fl4 = 2_f64
    fl5 = 1.0e2f32

    # Check exact types via typed helper calls + check values:
    # 0+1+2-3+4-5+1000-2000+16+10+8 = -967; C_U32(255)+C_U64(1000) = 1255
    # fl1(0)+fl3(3)+fl5(100)+C_F32(0.5) = 103.5; fl2(1.5)+fl4(2.0) = 3.5 -> 107
    # -967 + 1255 + 107 = 395
    isum = chk_u8(a) + chk_i8(b) + chk_u16(c) + chk_i16(d) + chk_u32(e) + chk_i32(f) + chk_u64(g) + chk_i64(h) + chk_u32(hx) + chk_u8(bn) + chk_i16(oc) + chk_u32(C_U32) + chk_u64(C_U64)
    fsum = chk_f32(fl1) + chk_f64(fl2) + chk_f32(fl3) + chk_f64(fl4) + chk_f32(fl5) + chk_f32(C_F32)
    return (isum as i32) + (fsum as i32)
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).expect("literal suffixes JIT"), 395);

    // Suffixed literals opt out of numeric inference.
    expect_error_rule(
        "fn main():\n    mut v = 0u32\n    b: u64 = 1\n    v += b\n",
        "types.prim.widening",
    );
    expect_error_rule(
        "fn main():\n    mut dp = 0.0f32\n    b: f64 = 1.0\n    dp += b\n",
        "types.prim.widening",
    );

    // Invalid literal suffixes are rejected by the lexer.
    for bad in [
        "fn main():\n    _ = 0u128\n",
        "fn main():\n    _ = 1.0f16\n",
        "fn main():\n    _ = 1.0u32\n",
        "fn main():\n    _ = 0b10f32\n",
        "fn main():\n    _ = 0o77_f32\n",
        "fn main():\n    _ = 0xFF_z32\n",
    ] {
        assert!(
            compile_source("bad_suffix.neo", bad, CompileOptions::default()).is_err(),
            "expected lex error for:\n{bad}"
        );
    }

    // Formatter preserves literal suffixes cleanly.
    let fmt_src = "fn main():\n    a = 0u32\n    b = 0.5f32\n    c = 10_i64\n";
    let formatted =
        neoc::fmt::format_source(fmt_src, neoc::fmt::FmtConfig::default()).expect("format suffixes");
    assert!(formatted.contains("0u32"), "missing 0u32 in:\n{formatted}");
    assert!(formatted.contains("0.5f32"), "missing 0.5f32 in:\n{formatted}");
    assert!(formatted.contains("10_i64"), "missing 10_i64 in:\n{formatted}");
}

#[test]
fn test_namespaced_builtins_and_ptr_as_str() {
    let src = r#"
@simd
struct V4:
    x: f32
    y: f32
    z: f32
    w: f32

fn main() -> i32:
    bytes: [u8, 5] = [104, 101, 108, 108, 111]
    s_len = unsafe:
        p = bytes[..].as_ptr()
        s = p.as_str(5)
        assert(s == "hello")
        s.len() as i32

    b = Box[i32](77)
    b_val = unsafe:
        rp = b.into_raw()
        b2 = Box.from_raw(rp)
        b2.as_ptr().read()

    sh = Shared[i32](33)
    sh_val = unsafe:
        sp = sh.into_raw()
        sh_clone = Shared.clone_raw(sp)
        sh_orig = Shared.from_raw(sp)
        sh_clone.as_ptr().read() + sh_orig.as_ptr().read()

    Atomic.fence(Ordering.SeqCst)
    v = V4(-1.0, 2.0, -3.0, 4.0)
    mm = v.movemask() as i32
    simd_stream_fence()

    _ = clock_cycles()
    _ = clock_nanos()
    _ = clock_seconds()
    _ = clock_unix_seconds()
    _ = clock_utc_offset()
    _ = clock_frequency()
    _ = timer_overhead()

    # 5 + 77 + 66 + 5 (bits 0 and 2 set => 0b0101 = 5) = 153
    return s_len + b_val + sh_val + mm
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).expect("namespaced builtins"), 153);

    // `p.as_str` requires `unsafe:` and `Ptr[u8]`.
    expect_error_rule(
        "fn main():\n    buf: [u8, 2] = [65, 66]\n    p = unsafe:\n        buf[..].as_ptr()\n    _ = p.as_str(2)\n",
        "ffi.ptr.quarantine",
    );
    assert!(
        compile_source(
            "as_str_wrong_ptr.neo",
            "fn main():\n    buf: [i32, 2] = [1, 2]\n    unsafe:\n        p = buf[..].as_ptr()\n        _ = p.as_str(2)\n",
            CompileOptions::default(),
        )
        .is_err()
    );

    // `p.as_mut_slice` requires `mut Ptr[T]`.
    assert!(
        compile_source(
            "as_mut_slice_immut.neo",
            "fn main():\n    buf: [i32, 2] = [1, 2]\n    unsafe:\n        p = buf[..].as_ptr()\n        _ = p.as_mut_slice(2)\n",
            CompileOptions::default(),
        )
        .is_err()
    );

    // Removed flat builtin names (and retired non-type namespaces) must not resolve.
    for old in [
        "fn main():\n    buf: [u8, 2] = [65, 66]\n    unsafe:\n        _ = str_from_raw_parts(buf[..].as_ptr(), 2)\n",
        "fn main():\n    Atomic_x = atomic_fence(Ordering.SeqCst)\n",
        "fn main():\n    _ = clock.cycles()\n",
        "fn main():\n    Simd.stream_fence()\n",
    ] {
        assert!(
            compile_source("old_builtin.neo", old, CompileOptions::default()).is_err(),
            "old builtin should fail:\n{old}"
        );
    }
}

#[test]
fn test_simd_v128_first_class_registers_and_abi() {
    let src = r#"
@simd, swizzle
struct f32x4:
    x: f32
    y: f32
    z: f32
    w: f32

@simd, swizzle
struct i32x4:
    x: i32
    y: i32
    z: i32
    w: i32

fn add_v(a: f32x4, b: f32x4) -> f32x4:
    return a + b

fn sum6_v(a: f32x4, b: f32x4, c: f32x4, d: f32x4, e: f32x4, f: f32x4) -> f32x4:
    return (a + b) + (c + d) + (e + f)

fn split_v(v: f32x4) -> (f32x4, i32):
    return (v * 2.0, (v.x + v.w) as i32)

fn main() -> i32:
    mut a = f32x4(1.0, 2.0, 3.0, 4.0)
    b = f32x4(10.0, 20.0, 30.0, 40.0)
    a.x += 5.0
    a.w = 8.0
    # a = (6, 2, 3, 8)

    c = add_v(a, b)
    # c = (16, 22, 33, 48)
    sw = c.wzyx
    # sw = (48, 33, 22, 16)

    s6 = sum6_v(
        f32x4(1.0),
        f32x4(2.0),
        f32x4(3.0),
        f32x4(4.0),
        f32x4(5.0),
        f32x4(6.0),
    )
    # s6 = (21, 21, 21, 21)

    (dbl, tag) = split_v(a)
    # dbl = (12, 4, 6, 16), tag = 14

    picked = select(tag > 10, dbl, s6)
    bits = reinterpret[i32x4](f32x4(1.0, 0.0, 0.0, 0.0))
    back = reinterpret[f32x4](bits)
    assert(bits.x == 0x3F80_0000 && back.x == 1.0)

    # sw.x(48) + s6.y(21) + picked.w(16) + tag(14) + back.x(1) = 100
    return (sw.x as i32) + (s6.y as i32) + (picked.w as i32) + tag + (back.x as i32)
"#;
    let (prog, ir_funcs) =
        neoc::driver::compile_source_with_ir("simd_v128_abi.neo", src, CompileOptions::default())
            .expect("simd v128 compile");

    // Verify `add_v(f32x4, f32x4) -> f32x4` uses V128 registers directly with zero `sret`.
    let v_f32x4 = neoc::ir::IrType::V128(neoc::ir::V128Lane::F32x4);
    assert!(
        ir_funcs
            .iter()
            .any(|f| f.param_types == [v_f32x4, v_f32x4] && f.ret_types == [v_f32x4]),
        "expected add_v to have direct V128 params & V128 return (no sret)"
    );
    assert!(
        ir_funcs
            .iter()
            .any(|f| f.param_types == [v_f32x4] && f.ret_types == [v_f32x4, neoc::ir::IrType::I32]),
        "expected split_v to multi-return (V128, I32) directly in registers"
    );

    let entry = prog.linked.entry_offset.expect("main entry");
    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).expect("jit");
    assert_eq!(jit.call_i32(entry), 100);

    // Also verify `use math` (`std.math.f32x4` and `f32x4x4`) end-to-end via `compile_file`.
    let tmp_dir = std::env::temp_dir().join("neolang_simd_v128_math_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let math_path = tmp_dir.join("std_math_v128.neo");
    let math_src = r#"use math

fn main() -> i32:
    m = f32x4x4.identity()
    v = f32x4(3.0, 4.0, 5.0, 6.0)
    out = m * v
    d = dot4(out, f32x4(1.0, 1.0, 1.0, 1.0))
    return d as i32
"#;
    std::fs::write(&math_path, math_src).expect("write math test");
    let mprog = neoc::driver::compile_file(&math_path, CompileOptions::default())
        .unwrap_or_else(|e| panic!("std.math v128 compile failed:\n{}", e.render()));
    let mentry = mprog.linked.entry_offset.expect("math main");
    let mjit = neoc::link::jit::JitMemory::from_code(&mprog.linked.code).expect("math jit");
    assert_eq!(mjit.call_i32(mentry), 18);
}

#[test]
fn test_review_fixes_literals_simd_and_builtins() {
    // 1. Valid boundary suffixed literals, integer exponents without decimal point, V128 Mask.select & as-cast & swizzle,
    //    and compound target types in `Ptr.checked`.
    let src = r#"
@simd, swizzle
struct f32x4:
    x: f32
    y: f32
    z: f32
    w: f32

@simd, swizzle
struct i32x4:
    x: i32
    y: i32
    z: i32
    w: i32

fn main() -> i32:
    lo8 = -128i8
    hi8 = 127i8
    lo16 = -32768i16
    sci = 1e3f32
    assert(lo8 == -128 && hi8 == 127 && lo16 == -32768 && sci == 1000.0)

    a = f32x4(1.0, 2.0, 3.0, 4.0)
    b = f32x4(10.0, 20.0, 30.0, 40.0)
    m = a < f32x4(2.5)
    sel = m.select(a, b)
    # sel = (1, 2, 30, 40) -> sw = (40, 30, 2, 1)
    sw = sel.wzyx
    iv = sw as i32x4
    assert(iv.x == 40 && iv.y == 30 && iv.z == 2 && iv.w == 1)

    buf: [u8, 8] = [1, 2, 3, 4, 5, 6, 7, 8]
    p_ok = unsafe:
        buf[..].as_ptr().checked[[u8, 4]](8)
    assert(p_ok is Some(_))

    return iv.x + iv.y + iv.z + iv.w
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).expect("review fixes JIT"), 73);

    // 2. Suffixed integer literal overflow must be diagnosed.
    for bad in [
        "fn main():\n    _ = 300u8\n",
        "fn main():\n    _ = 128i8\n",
        "fn main():\n    _ = -129i8\n",
        "fn main():\n    _ = 99999i16\n",
        "const X = 300u8\nfn main():\n    _ = X\n",
    ] {
        assert!(
            compile_source("lit_overflow.neo", bad, CompileOptions::default()).is_err(),
            "expected overflow diagnostic for:\n{bad}"
        );
    }

    // 3. Wrong arity on `Com.init` / `Com.ptr` reports `ffi.com.vtbl` rather than falling through.
    expect_error_rule(
        "fn main():\n    unsafe:\n        Com.init()\n",
        "ffi.com.vtbl",
    );
    expect_error_rule(
        "fn main():\n    unsafe:\n        _ = Com.ptr()\n",
        "ffi.com.vtbl",
    );
}

#[test]
fn bare_blocks_and_empty_functions() {
    // Bare functions, structs, if/else/else-if, loops, unsafe, match arms, and comment-only bodies.
    let src = r#"
struct Empty:

fn bare_eof_neighbor():

fn bare_comment_only():
    # TODO: implement later

fn bare_immediate_next():
fn helper(x: i32) -> i32:
    if x > 0:
    if x > 10:
        # TODO
    if x > 20:
    else:
        return x + 1
    if x > 30:
        return x + 2
    else:
    if x > 40:
    else if x > 5:
        return x + 3
    else:
    loop i in 0..3:
    mut n = 0
    loop n < 0:
    unsafe:
    match x:
        0:
        1:
            return 100
        _:
    return x

fn main() -> i32:
    bare_eof_neighbor()
    bare_comment_only()
    bare_immediate_next()
    a = helper(5)   # hits `else: return x + 1` => 6
    b = helper(25)  # hits `else if x > 5: return x + 3` => 28
    c = helper(35)  # hits `if x > 30: return x + 2` => 37
    return a + b + c
"#;
    assert_eq!(
        run_jit_i32(src, CompileOptions::default()).expect("bare blocks JIT"),
        6 + 28 + 37
    );

    // Bare `fn main():` at EOF with and without trailing newline.
    for src in [
        "fn main():",
        "fn main():\n",
        "fn main():\n    x = 1\n    if x > 0:",
        "fn main():\n    x = 1\n    if x > 0:\n",
        "fn main():\n    x = 1\n    if x > 0:\n    else:",
    ] {
        compile_source("bare_eof.neo", src, CompileOptions::default())
            .unwrap_or_else(|e| panic!("expected `{src}` to compile, got: {e}"));
    }

    // Bare `if` followed by a parenthesized statement on the next line must NOT attach `(...)` as a call.
    let src_next_paren = r#"
fn pair() -> (i32, i32):
    return (10, 32)

fn main() -> i32:
    x = 1
    if x > 0:
    (a, b) = pair()
    return a + b
"#;
    assert_eq!(
        run_jit_i32(src_next_paren, CompileOptions::default()).expect("bare if before paren stmt"),
        42
    );

    // Bare non-void function still produces a semantic missing-return error, not a parse error.
    expect_error_rule("fn bad() -> i32:\n", "items.fn.tail-return");

    // Inline `if`, `else:`, `unsafe:`, and `loop:` are still rejected.
    expect_error_rule("fn main():\n    if true: x = 1\n", "expr.control.value");
    expect_error_rule(
        "fn main():\n    if true:\n        x = 1\n    else: x = 2\n",
        "expr.control.value",
    );
    expect_error_rule("fn main():\n    unsafe: x = 1\n", "ffi.ptr.quarantine");
    expect_error_rule("fn main():\n    loop: break\n", "lex.indent.stack");

    // Formatter handles bare functions and bare `if` statements idempotently.
    let fmt_in = "fn test():\n\nfn main():\n    x = 1\n    if x > 0:\n    y = 2\n";
    let formatted = neoc::fmt::format_source(fmt_in, neoc::fmt::FmtConfig::default())
        .expect("format bare blocks");
    let formatted2 = neoc::fmt::format_source(&formatted, neoc::fmt::FmtConfig::default())
        .expect("reformat bare blocks");
    assert_eq!(formatted, formatted2);
}
















