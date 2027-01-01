//! End-to-end regression suite for compiler and runtime soundness fixes.

use neoc::config::{CompileOptions, CompileProfile, OptConfig, TargetArch, TargetOs};
use neoc::driver::{compile_source, compile_source_with_ir, run_jit_i32};
use neoc::ir::Op;
use neoc::sema::CompiledShader;
use std::process::Command;

fn expect_err(src: &str, profile: CompileProfile, expected_rule: Option<&str>) {
    let opts = CompileOptions {
        profile,
        ..CompileOptions::default()
    };
    let err = compile_source("soundness_neg.neo", src, opts)
        .err()
        .unwrap_or_else(|| panic!("expected compile error, but compiled cleanly:\n{src}"));
    if let Some(rule) = expected_rule {
        assert!(
            err.has_rule(rule),
            "expected rule `{rule}`, got:\n{}\nfor:\n{src}",
            err.render()
        );
    }
}

fn run_ok(src: &str) -> i32 {
    run_jit_i32(src, CompileOptions::default())
        .unwrap_or_else(|e| panic!("expected JIT success, got:\n{e}\nfor:\n{src}"))
}

#[test]
fn sema_ownership_move_soundness_rejections() {
    // 1. Stealing borrowed param via `with` / `unsafe:` tail expression
    expect_err(
        r#"
fn steal(v: Vec[i32]) -> Vec[i32]:
    dummy = 0
    return with dummy:
        v
fn main():
    v = Vec[i32]()
    _ = steal(v)
"#,
        CompileProfile::Sandbox,
        Some("mem.own.affine"),
    );
    expect_err(
        r#"
fn double_free():
    dummy = 0
    v = Vec[i32]()
    v2 = with dummy:
        v
    _ = v
    _ = v2
fn main():
    double_free()
"#,
        CompileProfile::Sandbox,
        Some("mem.own.affine"),
    );
    expect_err(
        r#"
fn steal_unsafe(v: Vec[i32]) -> Vec[i32]:
    return unsafe:
        v
fn main():
    v = Vec[i32]()
    _ = steal_unsafe(v)
"#,
        CompileProfile::Native,
        Some("mem.own.affine"),
    );

    // 2. Move before `break` inside loop must invalidate binding after loop
    expect_err(
        r#"
fn consume(own v: Vec[i32]):
    _ = v
fn main():
    v = Vec[i32]()
    loop:
        if true:
            consume(v)
            break
    consume(v)
"#,
        CompileProfile::Sandbox,
        Some("mem.own.affine"),
    );

    // 3. Move inside `loop cond:` or `where` filter
    expect_err(
        r#"
fn take(own v: Vec[i32]) -> bool:
    _ = v
    return true
fn main():
    v = Vec[i32]()
    loop take(v):
        break
"#,
        CompileProfile::Sandbox,
        Some("mem.own.affine"),
    );
    expect_err(
        r#"
fn take(own v: Vec[i32]) -> bool:
    _ = v
    return true
fn main():
    v = Vec[i32]()
    loop i in 0..2 where take(v):
        _ = i
"#,
        CompileProfile::Sandbox,
        Some("mem.own.affine"),
    );

    // 4. Moving pattern binding in `match` guard before fallthrough
    expect_err(
        r#"
fn take(own s: String) -> bool:
    _ = s
    return false
fn main():
    opt = Some(String.from("hi"))
    match opt:
        Some(s) if take(s):
            _ = 1
        Some(s2):
            print(s2)
        None:
            _ = 0
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.aliasing"),
    );

    // 5. `defer` MoveLock vs tail return expression
    expect_err(
        r#"
fn bad() -> Vec[i32]:
    mut v = Vec[i32]()
    v.push(1)
    defer v.clear()
    v
fn main():
    _ = bad()
"#,
        CompileProfile::Sandbox,
        Some("mem.own.affine"),
    );
}

#[test]
fn sema_borrow_origin_and_concurrency_rejections() {
    // 6. Borrow escape through `if` expression and shadowed `match` binding
    expect_err(
        r#"
fn main():
    mut escaped: str = ""
    escaped = if true:
        s = String.from("dangling")
        s[..]
    else:
        ""
    print(escaped)
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.origin"),
    );
    expect_err(
        r#"
fn uaf(outer: String) -> str from outer:
    match Some(String.from("dangling")):
        Some(outer): outer[..]
        None: outer[..]
fn main():
    s = String.from("ok")
    print(uaf(s))
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.origin"),
    );

    // 7. Block expression must preserve outer borrow lock
    expect_err(
        r#"
fn main():
    mut v = String.from("hello")
    s = if true:
        v[..]
    else:
        ""
    v.clear()
    print(s)
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.aliasing"),
    );

    // 8. `if opt is Some(s):` must lock scrutinee against mutation
    expect_err(
        r#"
fn main():
    mut opt: Option[String] = Some(String.from("hello"))
    if opt is Some(s):
        opt = None
        print(s)
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.aliasing"),
    );

    // 9. `Box[[i32]]`, `Shared[mut [i32]]`, `RingBuffer[str]` forbidden
    expect_err(
        r#"
fn bad() -> Box[[i32]]:
    mut v = Vec[i32]()
    v.push(1)
    return Box[[i32]](v[..])
fn main():
    _ = bad()
"#,
        CompileProfile::Sandbox,
        None,
    );
    expect_err(
        r#"
fn main():
    (mut tx, _rx) = RingBuffer[str](4)
    _ = tx.capacity()
"#,
        CompileProfile::Sandbox,
        None,
    );

    // 10. `RowId[T]` from another table rejected
    expect_err(
        r#"
struct P:
    x: f32
fn bad_rowid() -> f32:
    mut big = Table[P]()
    big.push(P(x: 1.0))
    mut empty = Table[P]()
    r = big.row(0) or return 0.0
    return empty.x[r]
fn main():
    _ = bad_rowid()
"#,
        CompileProfile::Sandbox,
        Some("data.table.rowid"),
    );

    // 11. `Table -> View` column aliasing & `View -> View` duplicate mut view
    expect_err(
        r#"
struct P:
    x: f32
view MutX:
    mut x: f32
fn alias(s: mut [f32], v: MutX):
    s[0] = 1.0
    v.x[0] = 2.0
fn main():
    mut t = Table[P]()
    t.push(P(x: 0.0))
    alias(t.x.as_mut_slice(), t)
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.aliasing"),
    );
    expect_err(
        r#"
view Wide:
    mut a: f32
    mut b: f32
view OnlyB:
    mut b: f32
fn touch_b(v: OnlyB):
    v.b[0] += 1.0
fn race(v: Wide):
    parallel:
        touch_b(v)
        v.b[0] += 1.0
fn main():
    _ = 0
"#,
        CompileProfile::Sandbox,
        Some("conc.parallel.safety"),
    );

    // 12. `Array -> mut [T]` coercion on immutable array rejected
    expect_err(
        r#"
fn main():
    arr = [1, 2, 3]
    mut s: mut [i32] = []
    s = arr
    s[0] = 99
"#,
        CompileProfile::Sandbox,
        None,
    );

    // 13. `swap(outer, inner)` borrow escape rejected
    expect_err(
        r#"
fn main():
    mut outer: str = ""
    if true:
        s = String.from("dangling")
        mut inner: str = s[..]
        swap(outer, inner)
    print(outer)
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.origin"),
    );

    // 14. `Map[K, String]` borrow lock & `String.lines()` borrow lock
    expect_err(
        r#"
fn main():
    mut m = Map[i32, String]()
    m.insert(1, String.from("hello"))
    opt = m[1]
    m.remove(1)
    if opt is Some(s):
        print(s)
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.aliasing"),
    );
    expect_err(
        r#"
fn main():
    mut s = String.from("a\nb\n")
    loop line in s.lines():
        s.clear()
        print(line)
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.aliasing"),
    );

    // 15. `Shared[T]` mutation & consuming method rejected
    expect_err(
        r#"
fn main():
    mut s = Shared[Vec[i32]](Vec[i32]())
    s.push(42)
"#,
        CompileProfile::Sandbox,
        None,
    );
    expect_err(
        r#"
fn main():
    s = Shared[String](String.from("hello"))
    _ = s.into_bytes()
"#,
        CompileProfile::Sandbox,
        None,
    );

    // 16. `TripleBuffer` move-out & `publish()` inside `with w.back()` rejected
    expect_err(
        r#"
fn main():
    (mut w, _r) = TripleBuffer[Vec[i32]]()
    mut stolen = Vec[i32]()
    with w.back() as mut buf:
        stolen = buf
    _ = stolen
"#,
        CompileProfile::Sandbox,
        Some("mem.own.affine"),
    );
    expect_err(
        r#"
fn main():
    (mut w, _r) = TripleBuffer[Vec[i32]]()
    with w.back() as mut buf:
        w.publish()
        buf.push(1)
"#,
        CompileProfile::Sandbox,
        Some("mem.borrow.aliasing"),
    );

    // 17. `parallel:` Vec.push & `with mut` hazards + `par loop` indexed write & `mut [T]` call
    expect_err(
        r#"
fn main():
    mut v = Vec[i32]()
    parallel:
        v.push(1)
        v.push(2)
"#,
        CompileProfile::Sandbox,
        Some("conc.parallel.safety"),
    );
    expect_err(
        r#"
fn main():
    mut arr = [0, 0, 0, 0]
    par loop i in 0..10:
        arr[0] += i
"#,
        CompileProfile::Sandbox,
        Some("conc.parloop.disjoint"),
    );
    expect_err(
        r#"
fn write_slice(s: mut [i32]):
    s[0] = 1
fn main():
    mut v = Vec[i32]()
    v.push(0)
    par loop _ in 0..10:
        write_slice(v)
"#,
        CompileProfile::Sandbox,
        Some("conc.parloop.disjoint"),
    );
}

#[test]
fn sema_types_profiles_contracts_and_frontend_rejections() {
    // 1. Unchecked `ExprKind::Index` on arbitrary struct rejected
    expect_err(
        r#"
@repr(c)
struct FakeSlice:
    ptr: u64
    len: u64
fn main() -> i32:
    mut fake = FakeSlice(0x41414141u64, 100u64)
    return fake[0]
"#,
        CompileProfile::Sandbox,
        Some("types.index"),
    );

    // 2. `std/pwn.neo` spoofing must NOT bypass sandbox
    let opts = CompileOptions {
        profile: CompileProfile::Sandbox,
        ..CompileOptions::default()
    };
    let err = compile_source(
        "std/pwn.neo",
        "fn main():\n    unsafe:\n        _ = 1\n",
        opts,
    )
    .err()
    .expect("std/pwn.neo must fail in sandbox");
    assert!(err.has_rule("ffi.profiles"));

    // 3. Null `fn()` via `..default` / `Region.alloc` / `RingBuffer[fn()]` rejected
    expect_err(
        r#"
fn noop():
    return
struct Inner:
    cb: fn() = noop
struct Outer:
    inner: Inner
fn main():
    o = Outer(..default)
    o.inner.cb()
"#,
        CompileProfile::Sandbox,
        None,
    );
    expect_err(
        r#"
fn main():
    (mut tx, _rx) = RingBuffer[fn()](4)
    _ = tx.capacity()
"#,
        CompileProfile::Sandbox,
        None,
    );

    // 4. `Table[Bad]` forward-ref POD bypass rejected
    expect_err(
        r#"
struct Holder:
    t: Table[Bad]
struct Bad:
    s: String
fn main():
    mut t = Table[Bad]()
    _ = t.count()
"#,
        CompileProfile::Sandbox,
        Some("data.table.pod"),
    );

    // 5. `@shared` rejected in sandbox, and padding / non-POD rejected in native
    expect_err(
        r#"
@shared
struct Shm:
    a: u32
fn main():
    _ = 0
"#,
        CompileProfile::Sandbox,
        Some("ffi.profiles"),
    );
    expect_err(
        r#"
@shared
struct ShmPad:
    a: u8
    b: u64
fn main():
    _ = 0
"#,
        CompileProfile::Native,
        Some("ffi.shared.struct"),
    );

    // 6. `Volatile[String]` rejected
    expect_err(
        r#"
struct BadVol:
    v: Volatile[String]
fn main():
    _ = 0
"#,
        CompileProfile::Native,
        Some("ffi.volatile"),
    );

    // 7. `PatKind::Or` mismatched binding types rejected
    expect_err(
        r#"
enum Val:
    Str(String)
    Int(i64)
fn main():
    v = Val.Int(1)
    match v:
        Val.Str(x) | Val.Int(x):
            _ = x
"#,
        CompileProfile::Sandbox,
        None,
    );

    // 8. Const-zero pointer cast `(1 - 1) as Ptr[u8]` rejected
    expect_err(
        r#"
const Z: u64 = 0
fn main():
    unsafe:
        _ = (1 - 1) as Ptr[u8]
        _ = Z as Ptr[u8]
"#,
        CompileProfile::Native,
        Some("ffi.ptr.nonnull"),
    );

    // 9. `@requires(no_alloc)` cast forgery & `spawn` `main_thread` escape rejected
    expect_err(
        r#"
@requires(no_alloc)
type RtFn = fn()
fn allocates():
    mut v = Vec[i32]()
    v.push(1)
@requires(no_alloc)
fn audio_cb():
    f: fn() = allocates
    rt: RtFn = f as RtFn
    rt()
fn main():
    audio_cb()
"#,
        CompileProfile::Sandbox,
        None,
    );
    expect_err(
        r#"
@requires(main_thread)
fn ui_only():
    return
@requires(main_thread)
fn main():
    t = spawn ui_only()
    t.join()
"#,
        CompileProfile::Sandbox,
        Some("ffi.cap.mask"),
    );

    // 10. Numeric literal range & unsigned negation & const-eval unsigned u64
    expect_err(
        "fn main():\n    a: u8 = 1000\n    _ = a\n",
        CompileProfile::Sandbox,
        None,
    );
    expect_err(
        "fn main():\n    b: u8 = -1\n    _ = b\n",
        CompileProfile::Sandbox,
        None,
    );
    assert_eq!(
        run_ok(
            r#"
const BIG_DIV: u64 = 0xFFFFFFFFFFFFFFFFu64 / 2u64
static_assert(0xFFFFFFFFFFFFFFFFu64 > 0u64)
static_assert(BIG_DIV == 0x7FFFFFFFFFFFFFFFu64)
fn main() -> i32:
    return 1
"#
        ),
        1
    );

    // 11. `@repr(packed)` with `Atomic[u64]` rejected
    expect_err(
        r#"
@repr(packed)
struct BadPacked:
    pad: u8
    a: Atomic[u64]
fn main():
    _ = 0
"#,
        CompileProfile::Native,
        None,
    );

    // 12. `simd loop` loop-carried dependency rejected
    expect_err(
        r#"
fn prefix(mut a: mut [f32]):
    simd loop i in 0..(a.len() - 1):
        a[i + 1] = a[i] + 1.0
fn main():
    _ = 0
"#,
        CompileProfile::Sandbox,
        Some("data.simd-loop"),
    );

    // 13. Multiline raw string in Pass 1 body skipping must not inject declarations
    assert_eq!(
        run_ok(
            r##"
fn raw_body() -> str:
    return r"hello
fn injected():
    return"
fn main() -> i32:
    return raw_body().len() as i32
"##
        ),
        31
    );
}

#[test]
fn asm_verifier_soundness_rejections() {
    // 1. `StructSpread::Base` bypass
    expect_err(
        r#"
struct Pair:
    x: u32
    y: u32
kernel bypass(s: [u32]) -> u32:
    return 0
asm x64.bypass(s: [u32]) -> u32:
    mut c = s.cursor()
    p = Pair(..Pair(x: 0, y: x64.ldr_u32(c, 1000)), x: 1)
    return p.y
fn main() -> i32:
    return 0
"#,
        CompileProfile::Sandbox,
        Some("asm.safety"),
    );

    // 2. `LoopCond.cond` pre-loop env leak
    expect_err(
        r#"
kernel oob(s: [u32]) -> u32:
    return 0
asm x64.oob(s: [u32]) -> u32:
    mut c = s.cursor()
    if c.remaining >= 4:
        loop x64.ldr_u32(c, 0) != 0:
            if c.remaining >= 4:
                c.advance(4)
            else:
                break
    return 0
fn main() -> i32:
    return 0
"#,
        CompileProfile::Sandbox,
        Some("asm.safety"),
    );

    // 3. `defer` cursor advance rejected
    expect_err(
        r#"
kernel def_oob(mut s: [u32]):
    return
asm x64.def_oob(mut s: [u32]):
    mut c = s.cursor()
    if c.remaining >= 4:
        profile "p":
            defer if c.remaining >= 4:
                c.advance(4)
        x64.str_u32(c, 0, 1)
fn main():
    return
"#,
        CompileProfile::Sandbox,
        Some("asm.safety"),
    );

    // 4. Non-POD / ZST `.cursor()` rejected
    expect_err(
        r#"
kernel bad_str(mut s: [String]):
    return
asm x64.bad_str(mut s: [String]):
    mut c = s.cursor()
    _ = c.remaining
fn main():
    return
"#,
        CompileProfile::Sandbox,
        None,
    );

    // 5. `continue` before `advance` & reassign after `advance` rejected
    expect_err(
        r#"
kernel inf_cont(s: [u32]):
    return
asm x64.inf_cont(s: [u32]):
    mut c = s.cursor()
    loop c.remaining >= 4:
        if x64.ldr_u32(c, 0) == 0:
            continue
        c.advance(4)
fn main():
    return
"#,
        CompileProfile::Sandbox,
        Some("asm.safety"),
    );
    expect_err(
        r#"
kernel inf_reassign(s: [u32]):
    return
asm x64.inf_reassign(s: [u32]):
    mut c = s.cursor()
    loop c.remaining >= 4:
        c.advance(4)
        c = s.cursor()
fn main():
    return
"#,
        CompileProfile::Sandbox,
        Some("asm.safety"),
    );
}

#[test]
fn lowering_runtime_opt_and_codegen_execution_fixes() {
    // 1. Reassigning `mut` scalar-IR Box param writes back without double-free/UAF
    assert_eq!(
        run_ok(
            r#"
struct Cell:
    v: i32
fn replace_box(mut b: Box[Cell]):
    b = Box[Cell](Cell(v: 99))
fn main() -> i32:
    mut b = Box[Cell](Cell(v: 1))
    replace_box(b)
    return b.v
"#
        ),
        99
    );

    // 2. `MultiAssign` swap `a, b = b, a` on owned `String` (no double-free!)
    assert_eq!(
        run_ok(
            r#"
fn main() -> i32:
    mut a = String.from("alpha")
    mut b = String.from("beta_longer")
    a, b = b, a
    assert(a == "beta_longer")
    assert(b == "alpha")
    return (a.len() + b.len()) as i32
"#
        ),
        16
    );

    // 3. `with mut b as a:` on addr-taken & parenthesized Box
    assert_eq!(
        run_ok(
            r#"
struct Cell:
    v: i32
fn main() -> i32:
    mut b = Box[Cell](Cell(v: 1))
    mut c = Box[Cell](Cell(v: 2))
    swap(b, c)
    with mut b as a:
        a = Box[Cell](Cell(v: 30))
    with mut (b) as a2:
        a2 = Box[Cell](Cell(v: 42))
    return b.v + c.v
"#
        ),
        43
    );

    // 4. `Vec[Box[Cell]].remove` / `swap_remove` & `Vec[Big]` self-element push/insert/resize
    assert_eq!(
        run_ok(
            r#"
struct Cell:
    v: i32
struct Big:
    a: i64
    b: i64
    c: i64
    d: i64
fn main() -> i32:
    mut vb = Vec[Box[Cell]]()
    vb.push(Box[Cell](Cell(v: 10)))
    vb.push(Box[Cell](Cell(v: 20)))
    b0 = vb.swap_remove(0)
    b1 = vb.remove(0)
    mut v = Vec[Big]()
    loop i in 0..8:
        v.push(Big(a: i as i64, b: 1, c: 2, d: 3))
    v.push(v[0])
    v.insert(0, v[1])
    v.resize(32, v[0])
    assert(v[0].a == 1)
    assert(v[31].a == 1)
    return b0.v + b1.v + (v[0].a as i32)
"#
        ),
        31
    );

    // 5. `Table` destroy + push + spawn + swap_remove handle consistency + `swap(t.x[0], t.x[1])`
    assert_eq!(
        run_ok(
            r#"
struct Row:
    x: i32
fn main() -> i32:
    mut t = Table[Row]()
    h0 = t.spawn(Row(x: 10))
    assert(t.destroy(h0))
    _ = t.push(Row(x: 20))
    h1 = t.spawn(Row(x: 30))
    t.swap_remove(t.row_assert(0))
    if t[h1] is Some(row):
        assert(row.x == 30)
    else:
        return -1
    _ = t.push(Row(x: 77))
    swap(t.x[0], t.x[1])
    assert(t.x[0] == 77)
    assert(t.x[1] == 30)
    return t.x[0] + t.x[1]
"#
        ),
        107
    );

    // 6. `par loop` capturing 128-bit `@simd` Vec4 + `parallel:` moving/declaring Strings
    assert_eq!(
        run_ok(
            r#"
@simd
struct Vec4:
    x: f32
    y: f32
    z: f32
    w: f32
fn drop_s(own s: String):
    _ = s
fn main() -> i32:
    v = Vec4(1.0, 2.0, 3.0, 4.0)
    mut sum: f32 = 0.0
    par loop _i in 0..10 with sum(sum):
        sum += v.x + v.w
    a = String.from("moved_in_parallel")
    parallel:
        drop_s(a)
        fresh = String.from("from_parallel")
    assert(fresh == "from_parallel")
    return sum as i32
"#
        ),
        50
    );

    // 7. `simd loop` `i - 4` offset, `t.rows` + slice tail, `u16 -> u8` narrowing, `i64` ashr/abs/cast, unsigned `u8 > u8`, `NaN > 0.0`
    assert_eq!(
        run_ok(
            r#"
struct P:
    x: f32
fn main() -> i32:
    src: [f32, 8] = [10.0, 20.0, 30.0, 40.0, 50.0, 60.0, 70.0, 80.0]
    mut dst: [f32, 8] = splat(0.0)
    simd loop i in 4..8:
        dst[i] = src[i - 4]
    assert(dst[4] == 10.0 && dst[7] == 40.0)

    u16s: [u16, 8] = [1, 2, 3, 4, 5, 6, 7, 8]
    mut u8s: [u8, 8] = splat(0u8)
    simd loop i in 0..8:
        u8s[i] = u16s[i] as u8
    assert(u8s[0] == 1u8 && u8s[1] == 2u8 && u8s[7] == 8u8)

    mut s64: [i64, 4] = [-8, -4, 4, 8]
    simd loop i in 0..4:
        s64[i] = s64[i] >> 1
    assert(s64[0] == -4 && s64[1] == -2 && s64[2] == 2 && s64[3] == 4)

    mut a64: [i64, 4] = [-10, -20, 30, -40]
    simd loop i in 0..4:
        a64[i] = abs(a64[i])
    assert(a64[0] == 10 && a64[1] == 20 && a64[2] == 30 && a64[3] == 40)

    ua: [u8, 16] = splat(200u8)
    ub: [u8, 16] = splat(10u8)
    mut uo: [u8, 16] = splat(0u8)
    simd loop i in 0..16:
        uo[i] = select(ua[i] > ub[i], 1u8, 0u8)
    assert(uo[0] == 1u8 && uo[15] == 1u8)

    nan_v = 0.0f32 / 0.0f32
    fa: [f32, 4] = [nan_v, 2.0, nan_v, -1.0]
    fb: [f32, 4] = [0.0, 1.0, 0.0, 0.0]
    mut fo: [f32, 4] = splat(9.0)
    simd loop i in 0..4:
        fo[i] = select(fa[i] > fb[i], 1.0, 0.0)
    assert(fo[0] == 0.0 && fo[1] == 1.0 && fo[2] == 0.0 && fo[3] == 0.0)

    mut t = Table[P]()
    loop k in 0..5:
        t.push(P(x: (k + 1) as f32))
    mut out5: [f32, 5] = splat(0.0)
    simd loop i in t.rows:
        out5[i] = t.x[i]
    assert(out5[4] == 5.0)
    return 1
"#
        ),
        1
    );

    // 8. Narrow `i8`/`u8` div & shr, `u64` float cast >= 2^63, `as|` saturating float-to-int, `loop 0..n` negative signed `n`, `Slice.split_at(u32)`, `Ptr.checked(-1)`, dynamic `Atomic`
    assert_eq!(
        run_ok(
            r#"
fn narrow_ops(arr: [i8], u: u8) -> i32:
    q: i8 = arr[0] / arr[1]
    s: i8 = arr[0] >> 1i8
    uq: u8 = (~u) / 2u8
    us: u8 = (~u) >> 1u8
    assert(q == -5i8)
    assert(s == -5i8)
    assert(uq == 127u8)
    assert(us == 127u8)
    return 1

fn dyn_atomic(mut a64: Atomic[u64], mut a16: Atomic[u16], ord: Ordering) -> u64:
    a16.store(0x1234u16, ord)
    assert(a16.load(ord) == 0x1234u16)
    old = a64.fetch_xor(0x0Fu64, ord)
    return old ^ a64.load(ord)

fn main() -> i32:
    a_i8: [i8, 2] = [-10i8, 2i8]
    _ = narrow_ops(a_i8[..], 0u8)

    big_f: f64 = 10_000_000_000_000_000_000.0
    big_u: u64 = big_f as u64
    assert(big_u > 9_223_372_036_854_775_808u64)

    assert((100.0 as| u64) == 100u64)
    assert((1.0e30 as| i64) == 9223372036854775807i64)
    assert(((-1.0e30) as| i64) == (-9223372036854775807i64 - 1i64))
    nan_d: f64 = 0.0 / 0.0
    assert((nan_d as| i32) == 0)

    neg_n: i32 = -1
    mut cnt: i32 = 0
    if neg_n != 0:
        loop _ in 0..neg_n:
            cnt += 1
    assert(cnt == 0)

    arr4: [i32, 4] = [1, 2, 3, 4]
    mid: u32 = 2
    l, r = arr4[..].split_at(mid)
    assert(l.len() == 2 && r.len() == 2 && r[0] == 3)

    mut x: u64 = 7
    unsafe:
        p = x.as_ptr()
        neg_avail: i32 = -1
        assert(!(p.checked[u64](neg_avail) is Some(_)))

    mut a64 = Atomic[u64](0xF0u64)
    mut a16 = Atomic[u16](0u16)
    assert(dyn_atomic(a64, a16, Ordering.SeqCst) == 0x0Fu64)

    # Pattern fixes: unsigned IntRange, PatKind::Str, PatKind::Or with bindings
    u200: u8 = 200u8
    in_rng = match u200:
        0..250: 1
        _: 0
    assert(in_rng == 1)
    sm = match "world":
        "hello": 1
        "world": 2
        _: 3
    assert(sm == 2)
    return 1
"#
        ),
        1
    );

    // 9. Optimizer: narrow ConstInt masking, LoadMeta alias invalidation, `@inline` TailCall, `--opt=-const_fold` Mul
    let (_, ir_u8) = compile_source_with_ir(
        "opt_u8.neo",
        r#"
fn check_u8(s: [u8]) -> u8:
    n: u8 = s.len() as u8
    zero: u8 = 128u8 +% 128u8
    idx: u8 = n - zero
    return s[idx as u64]
fn main() -> i32:
    return 0
"#,
        CompileOptions::default(),
    )
    .expect("compile opt_u8");
    let has_trap = ir_u8[0]
        .insts
        .iter()
        .any(|i| matches!(i.op, Op::TrapBounds { .. }));
    assert!(
        has_trap,
        "TrapBounds MUST NOT be elided when zero = 128u8 +% 128u8"
    );

    let (_, ir_meta) = compile_source_with_ir(
        "opt_meta.neo",
        r#"
fn stale(vecs: mut [Vec[i32]], j: u64) -> i32:
    if vecs[0].len() > 0:
        vecs[j].clear()
        return vecs[0][0]
    return 0
fn main() -> i32:
    return 0
"#,
        CompileOptions::default(),
    )
    .expect("compile opt_meta");
    let trap_count = ir_meta[0]
        .insts
        .iter()
        .filter(|i| matches!(i.op, Op::TrapBounds { .. }))
        .count();
    assert!(
        trap_count >= 2,
        "vecs[0][0] TrapBounds MUST NOT be elided after vecs[j].clear() (found {trap_count})"
    );

    assert_eq!(
        run_ok(
            r#"
fn leaf(x: i64) -> i64:
    return x + 1
@inline
fn wrap(x: i64) -> i64:
    return leaf(x)
fn main() -> i32:
    a = wrap(20)
    return (a * 2) as i32
"#
        ),
        42
    );

    let mut no_cf = CompileOptions::default();
    no_cf.opt = OptConfig {
        const_fold: false,
        ..OptConfig::default()
    };
    assert_eq!(
        run_jit_i32("fn main() -> i32:\n    return 2 * 3\n", no_cf).unwrap(),
        6
    );

    // 10. Regalloc: `layout_stack_slots` must NOT alias slot passed to void call
    assert_eq!(
        run_ok(
            r#"
struct RefBox:
    p: Ptr[i64]
fn bind(mut dst: RefBox, buf: [i64, 16]):
    unsafe:
        dst.p = buf.as_ptr()
fn main() -> i32:
    dummy: i64 = 0
    buf: [i64, 16] = splat(7)
    mut rb = unsafe:
        RefBox(p: dummy.as_ptr())
    bind(rb, buf)
    other: [i64, 16] = splat(99)
    _ = other[0]
    unsafe:
        return rb.p.read() as i32
"#
        ),
        7
    );
}

#[test]
fn aarch64_and_gpu_soundness_compilation() {
    // AArch64 cross-compile checks: LSE discarded SeqCst RMW, stack CAS, narrow div/shr, large ISR + popcnt
    let arm_src = r#"
@repr(c)
struct InterruptFrame:
    elr: u64
    spsr: u64

@interrupt
fn isr_large(frame: Ptr[InterruptFrame]):
    mut buf: [u8, 8192] = splat(0u8)
    unsafe:
        buf[0] = frame.elr.popcnt() as u8

fn cas_and_rmw(mut a: Atomic[i64]) -> bool:
    _ = a.fetch_add(1, Ordering.SeqCst)
    return a.compare_exchange(1, 2, Ordering.SeqCst, Ordering.Acquire)

fn narrow_arm(arr: [i8], u: u8) -> i32:
    q: i8 = arr[0] / arr[1]
    s: i8 = arr[0] >> 1i8
    uq: u8 = (~u) / 2u8
    return (q as i32) + (s as i32) + (uq as i32)

fn main() -> i32:
    mut a = Atomic[i64](0)
    _ = cas_and_rmw(a)
    arr: [i8, 2] = [-10i8, 2i8]
    return narrow_arm(arr[..], 0u8)
"#;
    let arm_opts = CompileOptions {
        target: TargetArch::AArch64,
        target_os: TargetOs::Linux,
        ..CompileOptions::default()
    };
    let arm_prog = compile_source("arm_sound.neo", arm_src, arm_opts)
        .unwrap_or_else(|e| panic!("AArch64 soundness compile failed:\n{}", e.render()));
    assert!(!arm_prog.linked.code.is_empty());

    // GPU sandbox rejections
    expect_err(
        r#"
struct Root:
    ro: GpuSlice[u32]
@gpu(compute)
fn bad(root: Gpu[Root]):
    _ = root.ro.ptr()
fn main():
    return
"#,
        CompileProfile::Sandbox,
        Some("gpu.profiles.safety"),
    );
    expect_err(
        r#"
struct Root:
    x: u32
@gpu(compute)
fn bad(root: Gpu[Root]):
    _ = root.add(1)
fn main():
    return
"#,
        CompileProfile::Sandbox,
        Some("gpu.profiles.safety"),
    );

    // GPU SPIR-V / MSL soundness: u8x4 + f32x4, bool in Root, const global, if expr, MultiAssign, ParamMode::Mut, @uniform_skip, implicit widening, StructInit reordered
    let gpu_src = r#"
@simd
struct u32x3:
    x: u32
    y: u32
    z: u32

@simd
struct u8x4:
    r: u8
    g: u8
    b: u8
    a: u8

@simd
struct f32x4:
    x: f32
    y: f32
    z: f32
    w: f32

struct Pair:
    tag: u8
    val: f32

struct Root:
    px: GpuSliceRw[u8x4]
    out: GpuSliceRw[u32]
    pairs: GpuSliceRw[Pair]
    tint: f32x4
    flag: bool

const SCALE: u32 = 3

fn bump(mut v: u32):
    v = v + SCALE

@gpu(compute, 64, 1, 1)
fn k(root: Gpu[Root]):
    idx = gpu.thread_id().x
    if idx < root.out.len():
        mut a: u32 = idx
        mut b: u32 = 7
        a, b = b, a
        bump(a)
        _ = root.tint
        root.px[idx] = u8x4(255u8, 0u8, 0u8, 255u8)
        root.pairs[idx] = Pair(1u8, 2.0f32)
        s: u32 = if root.flag:
            a
        else:
            b
        @uniform_skip
        if idx == 0:
            root.out[idx] = s + ((idx == 0) as u32)

fn main():
    return
"#;
    let gpu_prog = compile_source(
        "gpu_sound.neo",
        gpu_src,
        CompileOptions {
            profile: CompileProfile::Sandbox,
            ..CompileOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("GPU soundness shader failed:\n{}", e.render()));
    assert!(!gpu_prog.index.gpu_shaders.is_empty());

    // Validate with `spirv-val` if available on this host.
    if Command::new("spirv-val").arg("--version").output().is_ok() {
        let dir = std::env::temp_dir().join("neoc_soundness_spv");
        let _ = std::fs::create_dir_all(&dir);
        for (fid, sh) in &gpu_prog.index.gpu_shaders {
            if let CompiledShader::Spirv(bytes) = sh {
                let p = dir.join(format!("gpu_sound_{}.spv", fid.0));
                std::fs::write(&p, bytes).unwrap();
                let out = Command::new("spirv-val")
                    .args(["--target-env", "vulkan1.3", "--scalar-block-layout"])
                    .arg(&p)
                    .output()
                    .unwrap();
                assert!(
                    out.status.success(),
                    "spirv-val failed:\n{}",
                    String::from_utf8_lossy(&out.stderr)
                );
            }
        }
    }
}

#[test]
fn soundness_pass1_chunk_split_raw_strings_and_attrs() {
    use neoc::lexer::split_top_level_chunks;

    // 1. No-raw-string fast path: never splits between `@inline` and `fn`, or inside multiline parens.
    let mut no_raw = String::new();
    for i in 0..300 {
        no_raw.push_str(&format!(
            "@inline\nfn f_{i}(a: i32) -> i32:\n    x = (\n1 +\n2 +\na)\n    return x\n"
        ));
    }
    let chunks = split_top_level_chunks(no_raw.as_bytes(), 4);
    assert!(chunks.len() > 1, "expected multi-chunk split");
    for &(s, e) in &chunks {
        let slice = &no_raw[s..e];
        if s > 0 {
            assert!(
                slice.starts_with("@inline\nfn "),
                "chunk split broke attribute or body boundary: {:?}",
                &slice[..slice.len().min(40)]
            );
        }
    }

    // 2. Raw-string fallback path: never splits inside a multiline `r#"..."#` containing column-0 `fn`.
    let mut with_raw = String::new();
    with_raw.push_str("fn first() -> str:\n    s = r#\"\n");
    for i in 0..400 {
        with_raw.push_str(&format!("fn fake_{i}():\n    return {i}\n"));
    }
    with_raw.push_str("\"#\n    return s\n");
    for i in 0..300 {
        with_raw.push_str(&format!("fn real_{i}() -> i32:\n    return {i}\n"));
    }
    let raw_end = with_raw.find("\"#\n").unwrap();
    let chunks_raw = split_top_level_chunks(with_raw.as_bytes(), 4);
    for &(s, _) in &chunks_raw {
        assert!(
            s == 0 || s > raw_end,
            "chunk split landed at {s} inside multiline raw string ending at {raw_end}"
        );
    }
}
