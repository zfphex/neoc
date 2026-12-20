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
    assert(('A' as u8).to_ascii_lower() == ('a' as u8))
    assert(('z' as u8).to_ascii_lower() == ('z' as u8))
    assert(('m' as u8).to_ascii_upper() == ('M' as u8))
    assert(('5' as u8).to_ascii_upper() == ('5' as u8))

    # UTF-8 str.chars() across 1, 2, 3, and 4 byte codepoints
    utf = "Aé·🎵"
    mut cps = Vec[u32]()
    loop cp in utf.chars():
        cps.push(cp)
    assert(cps.len() == 4)
    assert(cps[0] == 0x41)
    assert(cps[1] == 0xE9)
    assert(cps[2] == 0xB7)
    assert(cps[3] == 0x1F3B5)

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
    s.push_char(0x00E9)
    assert(s.len() == 4)
    assert(s.pop_char())
    assert(s.len() == 2 && s == "hi")
    s.truncate(1)
    assert(s.len() == 1 && s == "h")
    s.truncate(99)
    assert(s.len() == 1)
    return 0
"#;
    assert_eq!(run_neo("const_match_tuple_borrow_string", src), 0);

    // Verify raw `.len` field on built-in types is rejected with `.len()` hint.
    let bad = r#"fn main() -> u64:
    s = "abc"
    return s.len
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
