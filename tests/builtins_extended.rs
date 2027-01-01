//! Integration tests for extended math, string/hashing/UTF-8, Vec/slice, clock, and PRNG builtins.

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;
use std::fs;

fn run_neo(name: &str, src: &str) -> i32 {
    let tmp_dir = std::env::temp_dir().join("neolang_builtins_extended_test");
    let _ = fs::create_dir_all(&tmp_dir);
    let neo_path = tmp_dir.join(format!("{name}.neo"));
    fs::write(&neo_path, src).expect("write temp neo file");
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let prog = compile_file(&neo_path, opts).unwrap_or_else(|e| {
        panic!("compile failed for {name}:\n{}", e.render());
    });
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_code(&prog.linked.code).expect("load JIT");
    jit.call_i32(entry)
}

#[test]
fn math_rounding_exp_lerp_sign() {
    let src = r#"use math

fn main() -> i32:
    # f32 rounding
    a: f32 = 2.3
    b: f32 = 2.5
    c: f32 = -2.5
    d: f32 = -2.3
    assert(floor(a) == 2.0)
    assert(ceil(a) == 3.0)
    assert(round(a) == 2.0)
    assert(trunc(a) == 2.0)
    assert(round(b) == 3.0)
    assert(round(c) == -3.0)
    assert(floor(d) == -3.0)
    assert(ceil(d) == -2.0)
    assert(trunc(d) == -2.0)

    # UFCS on f64
    x: f64 = 3.7
    assert(x.floor() == 3.0)
    assert(x.ceil() == 4.0)
    assert(x.round() == 4.0)
    assert(x.trunc() == 3.0)

    # exp and E
    e1 = exp(1.0)
    assert(abs(e1 - E) < 0.000001)
    assert(abs(exp(0.0 as f32) - 1.0) < 0.0001)

    # lerp (scalar & SIMD)
    assert(abs(lerp(10.0 as f32, 20.0 as f32, 0.25 as f32) - 12.5) < 0.0001)
    v0 = f32x4(0.0, 10.0, 20.0, 30.0)
    v1 = f32x4(10.0, 20.0, 30.0, 40.0)
    vt = f32x4(0.5, 0.5, 0.5, 0.5)
    vm = lerp(v0, v1, vt)
    assert(abs(vm.x - 5.0) < 0.0001)
    assert(abs(vm.w - 35.0) < 0.0001)

    # sign
    assert(sign(5.0 as f32) == 1.0)
    assert(sign(-5.0 as f32) == -1.0)
    assert(sign(0.0 as f32) == 0.0)
    assert(sign(42 as i32) == 1)
    assert(sign(-42 as i32) == -1)
    assert(sign(0 as i32) == 0)
    assert(sign(7 as u32) == 1)
    assert(sign(0 as u32) == 0)

    return 0
"#;
    assert_eq!(run_neo("math_rounding_exp_lerp_sign", src), 0);
}

#[test]
fn string_hash_case_and_utf8_chars() {
    let src = r#"fn main() -> i32:
    # FxHash-style str.hash() & String.hash()
    h1 = "hello".hash()
    h2 = "hello".hash()
    h3 = "world".hash()
    assert(h1 == h2)
    assert(h1 != h3)

    long_a = "The quick brown fox jumps over the lazy dog!"
    long_b = "The quick brown fox jumps over the lazy dog?"
    assert(long_a.hash() != long_b.hash())

    s_owned = String.from("hello")
    assert(s_owned.hash() == h1)

    # Case-insensitive comparison
    assert("Arca".cmp_ignore_ascii_case("arca") == 0)
    assert("Arca".eq_ignore_ascii_case("ARCA"))
    assert(!"Arca".eq_ignore_ascii_case("Bjork"))
    assert("apple".cmp_ignore_ascii_case("Banana") < 0)
    assert("Zebra".cmp_ignore_ascii_case("alpha") > 0)
    assert(s_owned.eq_ignore_ascii_case("HELLO"))

    # ASCII u8 helpers
    assert(b'A'.to_ascii_lower() == b'a')
    assert(b'z'.to_ascii_lower() == b'z')
    assert(b'm'.to_ascii_upper() == b'M')
    assert(b'5'.to_ascii_upper() == b'5')

    # UTF-8 str.chars() across 1, 2, 3, and 4 byte codepoints (yielding `char`)
    utf = "Aé·🎵"
    mut cps = Vec[char]()
    loop cp in utf.chars():
        cps.push(cp)
    assert(cps.len() == 4)
    assert(cps[0] == 'A' && (cps[0] as u32) == 0x41)
    assert(cps[1] == 'é' && (cps[1] as u32) == 0xE9)
    assert(cps[2] == '·' && (cps[2] as u32) == 0xB7)
    assert(cps[3] == '🎵' && (cps[3] as u32) == 0x1F3B5)

    return 0
"#;
    assert_eq!(run_neo("string_hash_case_and_utf8_chars", src), 0);
}

#[test]
fn vec_and_slice_insert_remove_find() {
    let src = r#"fn main() -> i32:
    mut v = Vec[i32]()
    v.push(10)
    v.push(20)
    v.push(30)
    v.push(40)

    # remove + insert (drag-and-drop reorder)
    moved = v.remove(1)
    assert(moved == 20)
    assert(v.len() == 3)
    v.insert(3, moved)
    assert(v.len() == 4)
    assert(v[0] == 10 && v[1] == 30 && v[2] == 40 && v[3] == 20)

    # insert at front
    v.insert(0, 5)
    assert(v.len() == 5 && v[0] == 5 && v[1] == 10)

    # index_of and contains on Vec
    assert(v.contains(30))
    assert(!v.contains(99))
    idx_ok = match v.index_of(40):
        Some(i): i == 3
        None: false
    assert(idx_ok)
    none_ok = match v.index_of(999):
        Some(_): false
        None: true
    assert(none_ok)

    # index_of and contains on slice
    sl = v[..]
    assert(sl.contains(20))
    assert(!sl.contains(123))
    sl_idx_ok = match sl.index_of(20):
        Some(i): i == 4
        None: false
    assert(sl_idx_ok)

    # str elements in Vec
    mut names = Vec[str]()
    names.push("alpha")
    names.push("beta")
    assert(names[0] == "alpha" && names[1] == "beta")
    names.insert(1, "gamma")
    assert(names.contains("gamma"))
    g_ok = match names.index_of("gamma"):
        Some(i): i == 1
        None: false
    assert(g_ok)
    removed_s = names.remove(1)
    assert(removed_s == "gamma")
    assert(!names.contains("gamma"))

    return 0
"#;
    assert_eq!(run_neo("vec_and_slice_insert_remove_find", src), 0);
}

#[test]
fn clock_seconds_and_std_rand() {
    let src = r#"use rand

fn main() -> i32:
    t0 = clock_seconds()
    t1 = clock_seconds()
    assert(t0 >= 0.0)
    assert(t1 >= t0)

    mut r1 = Rng.seeded(12345)
    mut r2 = Rng.seeded(12345)
    a = r1.next_u64()
    b = r2.next_u64()
    assert(a == b)
    c = r1.next_u64()
    assert(a != c)

    loop i in 0..100:
        v = r1.range(10, 20)
        assert(v >= 10 && v < 20)
        f = r1.next_f32()
        assert(f >= 0.0 && f < 1.0)

    mut r_clk = Rng.from_clock()
    _ = r_clk.next_u32()
    return 0
"#;
    assert_eq!(run_neo("clock_seconds_and_std_rand", src), 0);
}

#[test]
fn const_match_tuple_patterns_borrow_origin_and_string_edit() {
    let src = r#"use str

const OP_ADD: i32 = 1
const OP_SUB: i32 = 2
const OP_MUL: i32 = 3

fn eval_op(op: i32) -> i32:
    return match op:
        OP_ADD | OP_SUB: 10
        (OP_MUL): 30
        _: 0

fn extract_val(line: str) -> Option[str] from line:
    if line.split_once(";") is Some((tok, _)):
        if tok.split_once("=") is Some((k, v)):
            if k == "key":
                return Some(v)
    return None

fn main() -> i32:
    assert(eval_op(OP_ADD) == 10)
    assert(eval_op(OP_SUB) == 10)
    assert(eval_op(OP_MUL) == 30)
    assert(eval_op(99) == 0)

    if extract_val("key=hello;rest") is Some(v):
        assert(v == "hello")
    else:
        assert(false)
    assert(extract_val("other=1;rest") is None)

    mut s = String.from("hi")
    s.push('!')
    assert(s.len() == 3 && s == "hi!")
    assert(s.pop() is Some('!'))
    assert(s.len() == 2 && s == "hi")
    s.push('\u{00E9}')
    assert(s.len() == 4 && s == "hié")
    assert(s.pop() is Some('é'))
    assert(s.len() == 2 && s == "hi")
    s.truncate(1)
    assert(s.len() == 1 && s == "h")
    s.truncate(99)
    assert(s.len() == 1)
    return 0
"#;
    assert_eq!(run_neo("const_match_tuple_borrow_string", src), 0);

    // Verify raw `.len` field on built-in types is rejected with `.len()` hint.
    let bad = r#"fn main():
    s = "abc"
    _ = s.len
"#;
    let dir = std::env::temp_dir().join("neolang_builtins_extended_test");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("reject_raw_len.neo");
    std::fs::write(&path, bad).unwrap();
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let err = match compile_file(&path, opts) {
        Err(e) => e,
        Ok(_) => panic!("raw .len on str must fail"),
    };
    let rendered = err.render();
    assert!(rendered.contains("use `.len()` instead"), "got:\n{rendered}");

    // Verify tuple arity mismatch, non-scalar const pattern, and String.truncate arg type fail.
    for (name, code, expect) in [
        (
            "tuple_arity.neo",
            "fn main() -> i32:\n    t = (1, 2)\n    return match t:\n        (a, b, c): a + b + c\n        _: 0\n",
            "tuple pattern has 3 elements, expected 2",
        ),
        (
            "str_const_pat.neo",
            "const TAG: str = \"ok\"\nfn main() -> i32:\n    s = \"no\"\n    return match s:\n        TAG: 1\n        _: 0\n",
            "only scalar constants",
        ),
        (
            "truncate_bad_arg.neo",
            "fn main():\n    mut s = String.from(\"hi\")\n    s.truncate(\"bad\")\n",
            "`String.truncate` expects `u64`",
        ),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, code).unwrap();
        let e = match compile_file(&p, opts.clone()) {
            Err(e) => e.render(),
            Ok(_) => panic!("{name} must fail"),
        };
        assert!(e.contains(expect), "{name}: expected `{expect}`, got:\n{e}");
    }
}

#[test]
fn vec_and_slice_predicate_methods() {
    let src = r#"struct Item:
    id: u64
    active: bool

struct NamedRow:
    id: u64
    name: String
    keep: bool

fn is_even(x: i32) -> bool:
    return (x % 2) == 0

fn is_neg(x: i32) -> bool:
    return x < 0

fn is_pos(x: i32) -> bool:
    return x > 0

fn item_active(it: Item) -> bool:
    return it.active

fn row_keep(r: NamedRow) -> bool:
    return r.keep

fn row_is_target(r: NamedRow) -> bool:
    return r.name.as_str() == "beta"

fn check_slice_ops(xs: [i32]) -> i32:
    assert(xs.position(is_even) is Some(1))
    assert(xs.position(is_neg) is None)
    assert(xs.any(is_even))
    assert(!xs.any(is_neg))
    assert(xs.all(is_pos))
    assert(!xs.all(is_even))
    assert(xs.count(is_even) == 2)
    assert(xs.count(is_neg) == 0)
    assert(xs.find(is_even) is Some(2))
    assert(xs.find(is_neg) is None)
    return 0

fn main() -> i32:
    # Empty Vec edge cases
    mut empty = Vec[i32]()
    assert(empty.position(is_even) is None)
    assert(!empty.any(is_even))
    assert(empty.all(is_even))
    assert(empty.count(is_even) == 0)
    assert(empty.find(is_even) is None)

    # Scalar Vec & Slice
    mut nums = Vec[i32]()
    nums.push(1)
    nums.push(2)
    nums.push(3)
    nums.push(4)
    assert(nums.position(is_even) is Some(1))
    assert(nums.position(is_neg) is None)
    assert(nums.any(is_even))
    assert(!nums.any(is_neg))
    assert(nums.all(is_pos))
    assert(!nums.all(is_even))
    assert(nums.count(is_even) == 2)
    assert(nums.find(is_even) is Some(2))
    assert(nums.find(is_neg) is None)

    with mut nums.as_mut_slice() as s:
        assert(check_slice_ops(s) == 0)

    # Copy struct Vec (including find)
    mut items = Vec[Item]()
    items.push(Item(id: 10, active: false))
    items.push(Item(id: 20, active: true))
    items.push(Item(id: 30, active: true))
    assert(items.position(item_active) is Some(1))
    assert(items.count(item_active) == 2)
    found = items.find(item_active)
    assert(found is Some(it) && it.id == 20)

    # Non-Copy struct Vec (with String field) — borrows element without moving
    mut rows = Vec[NamedRow]()
    rows.push(NamedRow(id: 1, name: String.from("alpha"), keep: false))
    rows.push(NamedRow(id: 2, name: String.from("beta"), keep: true))
    rows.push(NamedRow(id: 3, name: String.from("gamma"), keep: true))
    assert(rows.position(row_is_target) is Some(1))
    assert(rows.any(row_keep))
    assert(!rows.all(row_keep))
    assert(rows.count(row_keep) == 2)
    return 0
"#;
    assert_eq!(run_neo("vec_and_slice_predicate_methods", src), 0);

    // `@inline` predicates passed directly to Vec/slice predicate methods devirtualize & inline.
    let inline_pred_src = r#"struct Voice:
    id: u64
    active: bool

@inline
fn voice_active(v: Voice) -> bool:
    return v.active

fn main() -> i32:
    mut vs = Vec[Voice]()
    vs.push(Voice(id: 1, active: false))
    vs.push(Voice(id: 2, active: true))
    vs.push(Voice(id: 3, active: false))
    assert(vs.any(voice_active))
    assert(!vs.all(voice_active))
    assert(vs.position(voice_active) is Some(1))
    assert(vs.count(voice_active) == 1)
    assert(vs.find(voice_active) is Some(v) && v.id == 2)
    vs.retain(voice_active)
    assert(vs.len() == 1 && vs[0].id == 2)
    assert(vs.remove_first(voice_active))
    assert(vs.len() == 0)
    return 0
"#;
    assert_eq!(run_neo("vec_inline_pred_devirt", inline_pred_src), 0);

    // Non-Copy Vec.find and slice.find must be rejected at compile time.
    let dir = std::env::temp_dir().join("neolang_builtins_extended_test");
    std::fs::create_dir_all(&dir).unwrap();
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let bad_find = r#"struct Row:
    name: String

fn pred(r: Row) -> bool:
    return r.name.len() > 0

fn main():
    mut v = Vec[Row]()
    _ = v.find(pred)
"#;
    let p = dir.join("reject_non_copy_find.neo");
    std::fs::write(&p, bad_find).unwrap();
    let err = match compile_file(&p, opts) {
        Err(e) => e.render(),
        Ok(_) => panic!("Vec.find on non-Copy must fail"),
    };
    assert!(err.contains("requires a `Copy` element type"), "got:\n{err}");
}

#[test]
fn vec_mutating_removal_methods() {
    let src = r#"struct Named:
    id: u64
    label: String

fn is_even(x: i32) -> bool:
    return (x % 2) == 0

fn is_gt_10(x: i32) -> bool:
    return x > 10

fn keep_odd_id(n: Named) -> bool:
    return (n.id % 2) == 1

fn is_id_two(n: Named) -> bool:
    return n.id == 2

fn is_id_nine(n: Named) -> bool:
    return n.id == 9

fn main() -> i32:
    # swap_remove on scalars
    mut a = Vec[i32]()
    a.push(10)
    a.push(20)
    a.push(30)
    a.push(40)
    r0 = a.swap_remove(1)
    assert(r0 == 20 && a.len() == 3)
    assert(a[0] == 10 && a[1] == 40 && a[2] == 30)
    # swap_remove last element (idx == len - 1)
    r1 = a.swap_remove(2)
    assert(r1 == 30 && a.len() == 2)
    assert(a[0] == 10 && a[1] == 40)

    # swap_remove on non-Copy struct with String
    mut ns = Vec[Named]()
    ns.push(Named(id: 1, label: String.from("one")))
    ns.push(Named(id: 2, label: String.from("two")))
    ns.push(Named(id: 3, label: String.from("three")))
    removed = ns.swap_remove(0)
    assert(removed.id == 1 && removed.label.as_str() == "one")
    assert(ns.len() == 2)
    assert(ns[0].id == 3 && ns[0].label.as_str() == "three")
    assert(ns[1].id == 2 && ns[1].label.as_str() == "two")

    # retain on scalars (mixed, empty, none)
    mut b = Vec[i32]()
    b.push(1)
    b.push(2)
    b.push(3)
    b.push(4)
    b.push(5)
    b.push(6)
    b.retain(is_even)
    assert(b.len() == 3 && b[0] == 2 && b[1] == 4 && b[2] == 6)
    b.retain(is_gt_10)
    assert(b.len() == 0)
    b.retain(is_even)
    assert(b.len() == 0)

    # retain on non-Copy struct with String (drops rejected elements cleanly)
    mut rows = Vec[Named]()
    rows.push(Named(id: 1, label: String.from("a")))
    rows.push(Named(id: 2, label: String.from("b")))
    rows.push(Named(id: 3, label: String.from("c")))
    rows.push(Named(id: 4, label: String.from("d")))
    rows.retain(keep_odd_id)
    assert(rows.len() == 2)
    assert(rows[0].id == 1 && rows[0].label.as_str() == "a")
    assert(rows[1].id == 3 && rows[1].label.as_str() == "c")

    # remove_first on scalars
    mut c = Vec[i32]()
    c.push(1)
    c.push(2)
    c.push(3)
    c.push(4)
    assert(c.remove_first(is_even))
    assert(c.len() == 3 && c[0] == 1 && c[1] == 3 && c[2] == 4)
    assert(!c.remove_first(is_gt_10))
    assert(c.len() == 3)

    # remove_first on non-Copy struct with String
    mut rs = Vec[Named]()
    rs.push(Named(id: 1, label: String.from("x")))
    rs.push(Named(id: 2, label: String.from("y")))
    rs.push(Named(id: 3, label: String.from("z")))
    assert(rs.remove_first(is_id_two))
    assert(rs.len() == 2)
    assert(rs[0].id == 1 && rs[0].label.as_str() == "x")
    assert(rs[1].id == 3 && rs[1].label.as_str() == "z")
    assert(!rs.remove_first(is_id_nine))
    return 0
"#;
    assert_eq!(run_neo("vec_mutating_removal_methods", src), 0);
}

#[test]
fn vec_sort_and_sort_by_key() {
    let src = r#"struct Clip:
    id: u64
    order_key: f64
    name: String

fn clip_id(c: Clip) -> u64:
    return c.id

fn clip_order(c: Clip) -> f64:
    return c.order_key

fn neg_i32(x: i32) -> i32:
    return -x

fn main() -> i32:
    # Vec.sort() on signed ints (>16 elems to exercise introsort partition)
    mut ints = Vec[i32]()
    mut k: i32 = 25
    loop k > 0:
        ints.push(k - 12)
        k -= 1
    ints.sort()
    assert(ints.len() == 25)
    mut i: u64 = 1
    loop i < ints.len():
        assert(ints[i - 1] <= ints[i])
        i += 1
    assert(ints[0] == -11 && ints[24] == 13)

    # Vec.sort() on u64 and f32
    mut us = Vec[u64]()
    us.push(100)
    us.push(5)
    us.push(42)
    us.push(5)
    us.sort()
    assert(us[0] == 5 && us[1] == 5 && us[2] == 42 && us[3] == 100)

    mut fs = Vec[f32]()
    fs.push(3.5)
    fs.push(-1.25)
    fs.push(0.0)
    fs.push(2.0)
    fs.sort()
    assert(fs[0] == -1.25 && fs[1] == 0.0 && fs[2] == 2.0 && fs[3] == 3.5)

    # Vec.sort() on empty & single element
    mut empty = Vec[i64]()
    empty.sort()
    assert(empty.len() == 0)
    empty.push(7)
    empty.sort()
    assert(empty.len() == 1 && empty[0] == 7)

    # Vec.sort_by_key() on non-Copy struct with u64 and f64 keys
    mut clips = Vec[Clip]()
    clips.push(Clip(id: 30, order_key: 2.5, name: String.from("c")))
    clips.push(Clip(id: 10, order_key: 9.0, name: String.from("a")))
    clips.push(Clip(id: 20, order_key: -1.0, name: String.from("b")))
    clips.sort_by_key(clip_id)
    assert(clips[0].id == 10 && clips[0].name.as_str() == "a")
    assert(clips[1].id == 20 && clips[1].name.as_str() == "b")
    assert(clips[2].id == 30 && clips[2].name.as_str() == "c")

    clips.sort_by_key(clip_order)
    assert(clips[0].id == 20 && clips[0].name.as_str() == "b")
    assert(clips[1].id == 30 && clips[1].name.as_str() == "c")
    assert(clips[2].id == 10 && clips[2].name.as_str() == "a")

    # Vec.sort_by_key() on scalar Vec (descending via negation)
    mut desc = Vec[i32]()
    desc.push(3)
    desc.push(1)
    desc.push(4)
    desc.push(2)
    desc.sort_by_key(neg_i32)
    assert(desc[0] == 4 && desc[1] == 3 && desc[2] == 2 && desc[3] == 1)
    return 0
"#;
    assert_eq!(run_neo("vec_sort_and_sort_by_key", src), 0);

    // Non-numeric Vec.sort and Vec.sort_by_key must be rejected at compile time.
    let dir = std::env::temp_dir().join("neolang_builtins_extended_test");
    std::fs::create_dir_all(&dir).unwrap();
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    for (name, code, expect) in [
        (
            "reject_sort_struct.neo",
            "struct S:\n    x: i32\nfn main():\n    mut v = Vec[S]()\n    v.sort()\n",
            "`Vec.sort` requires an ordered numeric element type",
        ),
        (
            "reject_sort_by_key_str.neo",
            "struct S:\n    x: i32\nfn k(s: S) -> str:\n    return \"a\"\nfn main():\n    mut v = Vec[S]()\n    v.sort_by_key(k)\n",
            "`Vec.sort_by_key` key type must be an ordered numeric type",
        ),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, code).unwrap();
        let err = match compile_file(&p, opts.clone()) {
            Err(e) => e.render(),
            Ok(_) => panic!("{name} must fail"),
        };
        assert!(err.contains(expect), "{name}: expected `{expect}`, got:\n{err}");
    }
}

#[test]
fn table_col_mask_queries_and_mask_first() {
    let src = r#"use math

struct SendRow:
    src_track_id: u64
    dst_track_id: u64
    gain: f32
    active: bool

fn main() -> i32:
    # Mask[N].first() on @simd masks
    va = f32x4(1.0, 5.0, 2.0, 8.0)
    vb = f32x4(3.0, 3.0, 3.0, 3.0)
    m_gt = va > vb
    assert(m_gt.count() == 2)
    assert(m_gt.first() is Some(1))
    m_none = va > f32x4(9.0, 9.0, 9.0, 9.0)
    assert(m_none.first() is None)

    # Empty Table edge cases
    mut sends = Table[SendRow]()
    assert((sends.dst_track_id == 2).count() == 0)
    assert(!(sends.dst_track_id == 2).any())
    assert((sends.dst_track_id == 2).all())
    assert((sends.dst_track_id == 2).first() is None)
    assert(sends.active.count() == 0)

    # Populate 19 rows (exercises both 128-bit SIMD chunks and scalar tail!)
    mut i: u64 = 0
    loop i < 19:
        src_t: u64 = (i % 3) + 1
        dst_t: u64 = (i % 5) + 1
        g: f32 = (i as f32) * 0.1
        act = (i % 2) == 0
        sends.push(SendRow(src_track_id: src_t, dst_track_id: dst_t, gain: g, active: act))
        i += 1

    # Single-column queries: count / any / all / first
    # dst_track_id == 1 for i in {0, 5, 10, 15} -> 4 rows
    assert((sends.dst_track_id == 1).count() == 4)
    assert((sends.dst_track_id == 1).any())
    assert(!(sends.dst_track_id == 1).all())
    assert((sends.dst_track_id == 99).count() == 0)
    assert(!(sends.dst_track_id == 99).any())
    assert((sends.dst_track_id < 10).all())
    assert(sends.active.count() == 10)

    # Compound `&`, `|`, `!` column masks
    # src == 1 (i % 3 == 0) AND dst == 1 (i % 5 == 0) -> i in {0, 15}
    both = ((sends.src_track_id == 1) & (sends.dst_track_id == 1)).count()
    assert(both == 2)
    # Column vs column comparison (`src_track_id == dst_track_id`)
    # i in {0, 1, 2, 15, 16, 17} -> 6 rows
    assert((sends.src_track_id == sends.dst_track_id).count() == 6)
    # Negation `!`
    assert((!(sends.dst_track_id == 1)).count() == 15)
    # Float column comparison (gain >= 1.5 -> i in {15, 16, 17, 18})
    assert((sends.gain >= 1.49).count() == 4)

    # .first() returns Option[RowId[SendRow]] usable directly with Table.get / Table indexing
    match ((sends.src_track_id == 2) & (sends.dst_track_id == 2)).first():
        Some(rid):
            row = sends.get(rid)
            assert(row.src_track_id == 2 && row.dst_track_id == 2)
        None:
            assert(false)

    # .collect_ids() returns Vec[RowId[SendRow]]
    ids = (sends.dst_track_id == 1).collect_ids()
    assert(ids.len() == 4)
    assert(sends.get(ids[0]).dst_track_id == 1)
    assert(sends.get(ids[3]).dst_track_id == 1)

    # Sparse-skipping `loop id in col_mask:`
    mut sum_src: u64 = 0
    mut seen: u64 = 0
    loop rid in (sends.dst_track_id == 1):
        sum_src += sends.get(rid).src_track_id
        seen += 1
    # i = 0 (src=1), 5 (src=3), 10 (src=2), 15 (src=1) -> sum = 7
    assert(seen == 4 && sum_src == 7)

    # Works cleanly after Table.destroy (dense swap-remove)
    mut t2 = Table[SendRow]()
    h0 = t2.spawn(SendRow(src_track_id: 10, dst_track_id: 20, gain: 0.5, active: true))
    _ = t2.spawn(SendRow(src_track_id: 10, dst_track_id: 30, gain: 0.5, active: false))
    _ = t2.spawn(SendRow(src_track_id: 10, dst_track_id: 20, gain: 0.5, active: true))
    t2.destroy(h0)
    assert((t2.dst_track_id == 20).count() == 1)
    assert(t2.active.count() == 1)
    return 0
"#;
    assert_eq!(run_neo("table_col_mask_queries_and_mask_first", src), 0);

    // Combining ColMasks from two different Table types must fail at compile time.
    let dir = std::env::temp_dir().join("neolang_builtins_extended_test");
    std::fs::create_dir_all(&dir).unwrap();
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let bad = r#"struct A:
    x: u64
struct B:
    x: u64
fn main():
    mut a = Table[A]()
    mut b = Table[B]()
    _ = ((a.x == 1) & (b.x == 1)).count()
"#;
    let p = dir.join("reject_mismatched_col_mask.neo");
    std::fs::write(&p, bad).unwrap();
    let err = match compile_file(&p, opts) {
        Err(e) => e.render(),
        Ok(_) => panic!("mismatched ColMask tables must fail"),
    };
    assert!(
        err.contains("predicates from the same `Table` or `view`"),
        "got:\n{err}"
    );
}

#[test]
fn vec_extend_and_ptr_add_builtins() {
    let src = r#"struct Pair:
    a: i32
    b: f32

fn main() -> i32:
    # Vec[f32].extend from slice, array, Vec, empty slice, and self-aliasing
    mut vf = Vec[f32]()
    vf.push(1.0)
    arr: [f32, 3] = [2.0, 3.0, 4.0]
    vf.extend(arr)
    assert(vf.len() == 4)
    assert(vf[0] == 1.0)
    assert(vf[3] == 4.0)

    mut vf2 = Vec[f32]()
    vf2.push(5.0)
    vf2.push(6.0)
    vf.extend(vf2)
    assert(vf.len() == 6)
    assert(vf[4] == 5.0)
    assert(vf[5] == 6.0)

    # Empty sub-slice
    vf.extend(vf2[0..0])
    assert(vf.len() == 6)

    # Sub-slice extend
    vf.extend(vf2[1..2])
    assert(vf.len() == 7)
    assert(vf[6] == 6.0)

    # Self-extending Vec (must survive reallocation without dangling)
    vf.extend(vf)
    assert(vf.len() == 14)
    assert(vf[7] == 1.0)
    assert(vf[13] == 6.0)

    # Vec[u8].extend from str and slice
    mut vb = Vec[u8]()
    vb.extend("hel")
    vb.extend("lo!")
    assert(vb.len() == 6)
    assert(vb[0] == b'h')
    assert(vb[5] == b'!')

    # Vec[Pair].extend with struct elements
    mut vp = Vec[Pair]()
    pa: [Pair, 2] = [Pair(a: 10, b: 1.5), Pair(a: 20, b: 2.5)]
    vp.extend(pa)
    assert(vp.len() == 2)
    assert(vp[0].a == 10)
    assert(vp[1].a == 20)
    assert(vp[1].b == 2.5)

    # Ptr[T].add and Ptr[T].byte_add
    unsafe:
        pf = vf.as_ptr()
        pf_off = pf.add(2)
        s = pf_off.as_slice(2)
        assert(s[0] == 3.0)
        assert(s[1] == 4.0)

        # byte_add on Ptr[u8] and Ptr[void]
        pb = vb.as_ptr()
        pb_off = pb.byte_add(3)
        sb = pb_off.as_slice(3)
        assert(sb[0] == b'l')
        assert(sb[1] == b'o')
        assert(sb[2] == b'!')

        pv = pb as Ptr[void]
        pv_off = pv.byte_add(2) as Ptr[u8]
        sb2 = pv_off.as_slice(1)
        assert(sb2[0] == b'l')

        # add on struct pointer scales by sizeof(Pair) == 8
        pp = vp.as_ptr()
        pp1 = pp.add(1)
        sp1 = pp1.as_slice(1)
        assert(sp1[0].a == 20)
        assert(sp1[0].b == 2.5)

    return 0
"#;
    assert_eq!(run_neo("vec_extend_and_ptr_add_builtins", src), 0);

    // Compile-time rejections for Ptr.add / Ptr.byte_add quarantine rules
    let dir = std::env::temp_dir().join("neolang_builtins_extended_test");
    std::fs::create_dir_all(&dir).unwrap();

    // 1. Ptr.add outside unsafe: must fail
    let bad_unsafe = r#"fn main():
    mut v = Vec[f32]()
    mut p: Option[Ptr[f32]] = None
    unsafe:
        p = Some(v.as_ptr())
    if p is Some(q):
        _ = q.add(1)
"#;
    let p1 = dir.join("reject_ptr_add_safe.neo");
    std::fs::write(&p1, bad_unsafe).unwrap();
    let err1 = match compile_file(
        &p1,
        CompileOptions {
            profile: CompileProfile::Native,
            ..CompileOptions::default()
        },
    ) {
        Err(e) => e.render(),
        Ok(_) => panic!("Ptr.add outside unsafe must fail"),
    };
    assert!(err1.contains("requires an `unsafe:` block"), "got:\n{err1}");

    // 2. Ptr[void].add must fail and suggest byte_add
    let bad_void = r#"fn main():
    mut x: u8 = 0
    unsafe:
        p = x.as_ptr() as Ptr[void]
        _ = p.add(1)
"#;
    let p2 = dir.join("reject_ptr_void_add.neo");
    std::fs::write(&p2, bad_void).unwrap();
    let err2 = match compile_file(
        &p2,
        CompileOptions {
            profile: CompileProfile::Native,
            ..CompileOptions::default()
        },
    ) {
        Err(e) => e.render(),
        Ok(_) => panic!("Ptr[void].add must fail"),
    };
    assert!(err2.contains("use `byte_add`"), "got:\n{err2}");
}

#[test]
fn char_type_and_utf8_guarantee_enforcement() {
    // 1. Runtime coverage: char literals, b'...' byte literals, char.from_u32, len_utf8,
    //    casts, comparisons, match ranges, format/print, String.push/pop/truncate/as_ptr,
    //    str.is_empty/is_char_boundary/from_utf8, and multi-byte std/str.neo helpers.
    let src = r#"use str

fn main() -> i32:
    # char literals & len_utf8
    c1: char = 'A'
    c2: char = 'é'
    c3: char = '€'
    c4: char = '🎵'
    assert(c1.len_utf8() == 1)
    assert(c2.len_utf8() == 2)
    assert(c3.len_utf8() == 3)
    assert(c4.len_utf8() == 4)
    assert('\n'.len_utf8() == 1 && '\x7F'.len_utf8() == 1 && '\u{1F3B5}' == c4)

    # char.from_u32 validation
    assert(char.from_u32(0) is Some('\0'))
    assert(char.from_u32(0x41) is Some('A'))
    assert(char.from_u32(0xD7FF) is Some(_))
    assert(char.from_u32(0xD800) is None)
    assert(char.from_u32(0xDFFF) is None)
    assert(char.from_u32(0xE000) is Some(_))
    assert(char.from_u32(0x10FFFF) is Some(_))
    assert(char.from_u32(0x110000) is None)
    assert(char.from_u32(0xFFFFFFFF) is None)

    # Lossless casts & comparisons & match
    b: u8 = b'Z'
    assert((b as char) == 'Z')
    assert((c4 as u32) == 0x1F3B5)
    assert((c4 as u64) == 0x1F3B5)
    assert('a' < 'z' && 'é' > 'z' && '🎵' > '€')
    is_lower = match 'm':
        'a'..'z': true
        _: false
    assert(is_lower)
    assert(format("ch=%!", 'é') == "ch=é!")

    # String.push(char), String.pop() -> Option[char], s.chars() roundtrip
    mut s = String()
    assert(s.is_empty())
    assert("".is_empty())
    assert(!"a".is_empty())
    s.push('A')
    s.push('é')
    s.push('€')
    s.push('🎵')
    assert(s.len() == 10 && s == "Aé€🎵")

    mut rebuilt = String()
    loop ch in s.chars():
        rebuilt.push(ch)
    assert(rebuilt == s)

    # is_char_boundary on str and String
    # Byte layout: 'A' [0], 'é' [1..3], '€' [3..6], '🎵' [6..10]
    assert(s.is_char_boundary(0))
    assert(s.is_char_boundary(1))
    assert(!s.is_char_boundary(2))
    assert(s.is_char_boundary(3))
    assert(!s.is_char_boundary(4))
    assert(!s.is_char_boundary(5))
    assert(s.is_char_boundary(6))
    assert(!s.is_char_boundary(7))
    assert(!s.is_char_boundary(8))
    assert(!s.is_char_boundary(9))
    assert(s.is_char_boundary(10))
    assert(!s.is_char_boundary(11))

    with s.as_str() as raw:
        assert(raw.is_char_boundary(0) && !raw.is_char_boundary(2) && raw.is_char_boundary(6))
        assert(raw[0..1] == "A")
        assert(raw[1..3] == "é")
        assert(raw[3..6] == "€")
        assert(raw[6..10] == "🎵")
        assert(raw[3..] == "€🎵")
        assert(raw[..3] == "Aé")
        assert(raw[1..1] == "")

    # String.as_ptr() -> Ptr[u8]
    unsafe:
        p: Ptr[u8] = s.as_ptr()
        assert(p[0] == b'A')
        assert(p[1] == 0xC3)
        assert(p[2] == 0xA9)

    # Valid pop & truncate on char boundaries
    assert(s.pop() is Some('🎵'))
    assert(s == "Aé€")
    s.truncate(3)
    assert(s == "Aé")
    s.truncate(99)
    assert(s == "Aé")
    s.truncate(0)
    assert(s.is_empty())
    assert(s.pop() is None)

    # std/str.neo split_once and insert_char on multi-byte UTF-8
    pair_ok = match "éa=🎵b".split_once("="):
        Some((l, r)): l == "éa" && r == "🎵b"
        None: false
    assert(pair_ok)
    pair2_ok = match "é🎵z".split_once("🎵"):
        Some((l, r)): l == "é" && r == "z"
        None: false
    assert(pair2_ok)
    mut ed = String.from("A🎵")
    new_pos = ed.insert_char(1, 'é')
    assert(new_pos == 3 && ed == "Aé🎵")
    ed.remove_range(1, 3)
    assert(ed == "A🎵")

    # Zero-copy str.from_utf8 on [u8], Vec[u8], and [u8, N]
    ok_arr: [u8, 4] = [b'A', 0xC3, 0xA9, b'!']
    arr_ok = match str.from_utf8(ok_arr):
        Ok(st): st == "Aé!"
        Err(_): false
    assert(arr_ok)

    mut v_ok = Vec[u8]()
    v_ok.extend("🎵ok")
    vec_ok = match str.from_utf8(v_ok):
        Ok(st): st == "🎵ok"
        Err(_): false
    assert(vec_ok)

    bad_arr: [u8, 2] = [0xC3, 0x28]
    bad_err = match str.from_utf8(bad_arr):
        Ok(_): false
        Err(_): true
    assert(bad_err)

    return 0
"#;
    assert_eq!(run_neo("char_type_and_utf8_guarantee", src), 0);

    // 2. Compile-time rejections
    let dir = std::env::temp_dir().join("neolang_utf8_tests");
    std::fs::create_dir_all(&dir).unwrap();
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };

    for (name, code, expect) in [
        ("empty_char.neo", "fn main():\n    _ = ''\n", "empty character literal"),
        ("multi_char.neo", "fn main():\n    _ = 'ab'\n", "single Unicode scalar"),
        ("surrogate_char.neo", "fn main():\n    _ = '\\u{D800}'\n", "invalid Unicode scalar"),
        ("high_hex_char.neo", "fn main():\n    _ = '\\xFF'\n", "ASCII"),
        ("empty_byte.neo", "fn main():\n    _ = b''\n", "empty byte literal"),
        ("non_ascii_byte.neo", "fn main():\n    _ = b'é'\n", "single ASCII"),
        ("push_byte.neo", "fn main():\n    mut s = String()\n    s.push(b'a')\n", "expects `char`, found `u8`"),
        ("push_u8.neo", "fn main():\n    mut s = String()\n    x: u8 = 0xFF\n    s.push(x)\n", "expects `char`, found `u8`"),
        ("cast_u32_to_char.neo", "fn main():\n    x: u32 = 0xD800\n    _ = x as char\n", "char.from_u32"),
        ("str_index_assign.neo", "fn main():\n    mut s: str = \"hi\"\n    s[0] = b'x'\n", "cannot mutate bytes of immutable `str`"),
        ("from_utf8_dangling.neo", "fn bad() -> Result[str, Utf8Error]:\n    mut v = Vec[u8]()\n    v.push(65)\n    return str.from_utf8(v)\nfn main():\n    _ = bad()\n", "from"),
        ("from_utf8_alias_mut.neo", "fn main():\n    mut v = Vec[u8]()\n    v.push(65)\n    r = str.from_utf8(v)\n    v.push(66)\n    _ = r\n", "borrowed"),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, code).unwrap();
        let err = match compile_file(&p, opts.clone()) {
            Err(e) => e.render(),
            Ok(_) => panic!("{name} must fail to compile"),
        };
        assert!(err.contains(expect), "{name}: expected `{expect}`, got:\n{err}");
    }

    // 3. Runtime `runtime.utf8` traps on non-char-boundary slicing & truncation
    for (name, code) in [
        ("trap_str_slice_hi.neo", "fn main():\n    s = \"Aé\"\n    _ = s[0..2]\n"),
        ("trap_str_slice_lo.neo", "fn main():\n    s = \"Aé\"\n    _ = s[2..3]\n"),
        ("trap_string_slice.neo", "fn main():\n    s = String.from(\"🎵\")\n    _ = s[..2]\n"),
        ("trap_string_truncate.neo", "fn main():\n    mut s = String.from(\"Aé\")\n    s.truncate(2)\n"),
        ("trap_remove_range.neo", "use str\nfn main():\n    mut s = String.from(\"Aé\")\n    s.remove_range(0, 2)\n"),
        ("trap_insert_str.neo", "use str\nfn main():\n    mut s = String.from(\"Aé\")\n    _ = s.insert_str(2, \"x\")\n"),
    ] {
        let p = dir.join(name);
        std::fs::write(&p, code).unwrap();
        let prog = compile_file(&p, opts.clone()).unwrap_or_else(|e| {
            panic!("{name} failed to compile:\n{}", e.render());
        });
        let entry = prog.linked.entry_offset.expect("missing main");
        let jit = JitMemory::from_code(&prog.linked.code).expect("JIT load");
        let fn_ptr = jit.fn_ptr(entry);
        let res = neoc::runtime::run_jit_test_catching(fn_ptr, None);
        let msg = res.expect_err(&format!("{name} should have trapped with runtime.utf8"));
        assert!(msg.contains("runtime.utf8"), "{name}: expected runtime.utf8 trap, got: {msg}");
    }
}
