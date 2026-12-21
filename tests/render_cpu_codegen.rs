use neoc::config::{CompileOptions, TargetArch};
use neoc::driver::{compile_source, run_jit_i32};

fn run(src: &str) {
    let result = run_jit_i32(src, CompileOptions::default()).unwrap();
    assert_eq!(result, 0);
}

fn asm(src: &str, name: &str, target: TargetArch) -> String {
    let opts = CompileOptions {
        target,
        target_simd_bytes: 16,
        emit_asm: true,
        ..Default::default()
    };
    let p = compile_source("kernel.neo", src, opts).unwrap_or_else(|e| panic!("{e}"));
    p.asm_funcs.into_iter().find(|(n, _)| n == name).unwrap().1
}

#[test]
fn inferred_mask_and_inline_tuple_returns() {
    let src = r#"
@inline
fn one(x: u32) -> (u32, u32):
    return (x, x +% 1)

@inline
fn several(x: u32) -> (u32, u32, u32, u32):
    if x == 0:
        return (4, 3, 2, 1)
    a, b = one(x)
    return (a, b, 3, 4)

fn take_box(x: u32) -> u32:
    return x

fn pack(seed: u32) -> u32:
    box = 0x20000000 | (((seed & 31) + 1) << 16)
    return take_box(box)

@requires(no_calls)
fn use_results(x: u32) -> u32:
    a, b, c, d = several(x)
    return a | (b << 8) | (c << 16) | (d << 24)

fn main() -> i32:
    assert(pack(3) == 0x20040000)
    assert(use_results(1) == 0x04030201)
    assert(use_results(0) == 0x01020304)
    return 0
"#;
    run(src);
    for target in [TargetArch::AArch64, TargetArch::X86_64] {
        let body = asm(src, "use_results", target);
        assert!(!body.contains("several") && !body.contains("one"), "{body}");
    }
    let recursive = "@inline\nfn retry(n: u32) -> u32:\n    if n == 0:\n        return 0\n    return retry(n - 1)\nfn main() -> i32:\n    return retry(3) as i32\n";
    assert!(
        compile_source("recursive.neo", recursive, Default::default())
            .err()
            .unwrap()
            .has_rule("codegen.inline")
    );
    let bad = "fn bad(a: i32, b: u32) -> i32:\n    return a | b\nfn main() -> i32:\n    return bad(1, 2)\n";
    assert!(
        compile_source("bad.neo", bad, Default::default())
            .err()
            .unwrap()
            .has_rule("expr.bitwise.operands")
    );
}

#[test]
fn leaf_and_loop_contracts_are_checked_in_both_modes() {
    for inspect in [false, true] {
        let opts = CompileOptions {
            inspect,
            ..Default::default()
        };
        for src in [
            "fn callee(x: i32) -> i32:\n    return x\n@requires(no_calls)\nfn main() -> i32:\n    return callee(3)\n",
            "fn callee(x: i32) -> i32:\n    return x\nfn main() -> i32:\n    mut x = 0\n    @requires(no_calls)\n    loop i in 0..4:\n        x = callee(i)\n    return x\n",
            "fn main() -> i32:\n    mut x = 0\n    @requires(no_checks)\n    loop i in 0..4:\n        x += i\n    return x\n",
        ] {
            let error = compile_source("contract.neo", src, opts)
                .err()
                .expect("contract ignored");
            assert!(error.has_rule("codegen.contract"), "{error}");
        }
    }
    run(
        "fn inc(x: i32) -> i32:\n    return x + 1\nfn main() -> i32:\n    mut x = inc(0)\n    @requires(no_calls, no_spills)\n    loop i in 0..4:\n        x = x +% i\n    return inc(x) - 8\n",
    );
}

#[test]
fn reinterpret_preserves_bits_and_lane_boundaries() {
    let src = r#"
@simd
type Pair = [u16, 2]
@simd
type Bytes = [u8, 4]
fn f2u(x: f32) -> u32:
    return reinterpret[u32](x)
fn u2f(x: u32) -> f32:
    return reinterpret[f32](x)
fn square(dst: mut [u32], src: [u32], n: i32):
    simd loop i in (0 as i32)..n:
        halves = reinterpret[Pair](src[i])
        dst[i] = reinterpret[u32](halves *% halves +% halves)
fn add_bytes(dst: mut [u32], src: [u32], n: i32):
    simd loop i in (0 as i32)..n:
        bs = reinterpret[Bytes](src[i])
        dst[i] = reinterpret[u32](bs +% bs)
fn main() -> i32:
    bits: u32 = 0x7FC01234
    assert(f2u(u2f(bits)) == bits)
    assert(u2f(0x3F800000 as u32) == 1.0)
    assert(reinterpret[u64](-0.0 as f64) == 0x8000000000000000)
    p = reinterpret[Pair](bits)
    assert(p[0] == 0x1234 && p[1] == 0x7FC0)
    bytes = reinterpret[Bytes](p)
    assert(bytes[0] == 0x34 && bytes[3] == 0x7F)
    mut a = Vec[u32]()
    mut b = Vec[u32]()
    a.resize(17, 0x0002FFFF)
    b.resize(17, 0)
    square(b.as_mut_slice(), a, 17)
    loop j in 0..17:
        assert(b[j] == 0x00060000)
    a.clear()
    a.resize(17, 0x80018001)
    add_bytes(b.as_mut_slice(), a, 17)
    loop j in 0..17:
        assert(b[j] == 0x00020002)
    return 0
"#;
    run(src);
    assert!(asm(src, "square", TargetArch::AArch64).contains(".8h"));
    assert!(asm(src, "square", TargetArch::X86_64).contains("pmullw"));
    assert!(asm(src, "add_bytes", TargetArch::AArch64).contains(".16b"));
    assert!(asm(src, "f2u", TargetArch::AArch64).contains("fmov"));
    assert!(asm(src, "u2f", TargetArch::AArch64).contains("fmov"));
    assert!(asm(src, "f2u", TargetArch::X86_64).contains("movd"));
    assert!(asm(src, "u2f", TargetArch::X86_64).contains("movq"));
    for expr in [
        "reinterpret[u64](1 as u32)",
        "reinterpret[u8](true)",
        "reinterpret[bool](0 as u8)",
        "reinterpret[u32]()",
        "reinterpret[u32](1, 2)",
    ] {
        let bad = format!("fn main() -> i32:\n    _ = {expr}\n    return 0\n");
        assert!(
            compile_source("bad.neo", &bad, Default::default())
                .err()
                .unwrap()
                .has_rule("expr.reinterpret")
        );
    }
}

#[test]
fn packed_byte_mix_and_consecutive_indices() {
    let src = concat!(
        include_str!("../std/packed.neo"),
        r#"
fn run_kernel(dst: mut [u32], input: [u32], n: i32):
    simd loop i in (0 as i32)..n:
        a = input[i]
        b = 0x19FDE202 as u32
        w = (i as u32) *% 0x01030507
        inv = w ^ 0xFFFFFFFF
        mask: u32 = 0x00FF00FF
        even = reinterpret[u32](reinterpret[Halfwords](a & mask) *% reinterpret[Halfwords](inv & mask)) +% reinterpret[u32](reinterpret[Halfwords](b & mask) *% reinterpret[Halfwords](w & mask))
        odd = reinterpret[u32](reinterpret[Halfwords]((a >> 8) & mask) *% reinterpret[Halfwords]((inv >> 8) & mask)) +% reinterpret[u32](reinterpret[Halfwords]((b >> 8) & mask) *% reinterpret[Halfwords]((w >> 8) & mask))
        x = even +% 0x00800080
        y = odd +% 0x00800080
        lo = ((x +% ((x >> 8) & mask)) >> 8) & mask
        hi = (y +% ((y >> 8) & mask)) & 0xFF00FF00
        dst[i] = lo | hi

fn coords(out: mut [f32], n: i32):
    simd loop i in (3 as i32)..n:
        out[i] = 0.25 + (i as f32)

fn main() -> i32:
    lhs = reinterpret[Halfwords](0xFFFF0002 as u32)
    rhs = reinterpret[Halfwords](0x0002FFFF as u32)
    assert(reinterpret[u32](lhs *% rhs) == 0xFFFEFFFE)
    mut a = Vec[u32]()
    mut b = Vec[u32]()
    mut f = Vec[f32]()
    a.resize(259, 0)
    b.resize(259, 0)
    f.resize(259, 0.0)
    loop i in 0..259:
        a[i] = (i as u32) *% 0x763CBA19
    loop n in 0..260:
        run_kernel(b.as_mut_slice(), a, n)
        coords(f.as_mut_slice(), n)
        loop i in 0..n:
            if i >= 3:
                assert(f[i] == (i as f32) + 0.25)
            weights = (i as u32) *% 0x01030507
            loop j in 0..4:
                s = (j as u32) * 8
                x = (a[i] >> s) & 255
                y = ((0x19FDE202 as u32) >> s) & 255
                w = (weights >> s) & 255
                assert(((b[i] >> s) & 255) == (x * (255 - w) + y * w + 127) / 255)
    return 0
"#
    );
    run(src);
    let arm = asm(src, "run_kernel", TargetArch::AArch64);
    assert!(
        arm.lines()
            .any(|s| s.contains("mul v") && s.contains(".8h")),
        "{arm}"
    );
    assert!(asm(src, "run_kernel", TargetArch::X86_64).contains("pmullw"));
    let wide = src.replace("    @lanes(4)\n", "");
    let opts = CompileOptions {
        target: TargetArch::X86_64,
        target_simd_bytes: 32,
        emit_asm: true,
        ..Default::default()
    };
    let p = compile_source("wide.neo", &wide, opts).unwrap_or_else(|e| panic!("{e}"));
    assert!(
        p.asm_funcs
            .iter()
            .any(|(n, body)| n == "run_kernel" && body.contains("pmullw"))
    );
    let coords = asm(src, "coords", TargetArch::AArch64);
    assert!(
        coords.contains("add v") && coords.matches("ins v").count() <= 4,
        "{coords}"
    );
}

#[test]
fn sorted_search_reuses_the_same_flags() {
    let src = concat!(
        include_str!("../std/search.neo"),
        r#"
fn main() -> i32:
    ids: [u32, 5] = [2, 4, 4, 7, 9]
    assert(lower_bound(ids, 4) == 1)
    assert(lower_bound(ids, 10) == 5)
    assert(lower_bound(ids[..0], 3) == 0)
    return 0
"#
    );
    run(src);
    let body = asm(src, "lower_bound", TargetArch::AArch64);
    assert_eq!(body.matches("csel").count(), 2, "{body}");
    assert!(!body.contains("cset"), "{body}");
}

#[test]
fn small_simd_reinterpret_avoids_stack_allocations() {
    let src = r#"
@simd
type Halfwords = [u16, 2]

@simd
type Bytes = [u8, 4]

@simd
type Vec2f = [f32, 2]

fn mul_wide_bytes(a: u32, b: u32) -> u32:
    x = reinterpret[Halfwords](a & 0x00FF00FF)
    y = reinterpret[Halfwords](b & 0x00FF00FF)
    return reinterpret[u32](x *% y)

fn sum_bytes_via_halfwords(x: u32) -> u32:
    h = reinterpret[Halfwords](x)
    b = reinterpret[Bytes](h)
    return (b[0] as u32) + (b[1] as u32) + (b[2] as u32) + (b[3] as u32)

fn add_vec2f_bits(a: u64, b: u64) -> u64:
    va = reinterpret[Vec2f](a)
    vb = reinterpret[Vec2f](b)
    return reinterpret[u64](va + vb)

fn main() -> i32:
    assert(mul_wide_bytes(0x00020003, 0x00040005) == 0x0008000F)
    assert(sum_bytes_via_halfwords(0x01020304) == 10)
    # (1.0, 2.0) + (3.0, 4.0) == (4.0, 6.0)
    # lo=2.0 (0x40000000), hi=1.0 (0x3F800000); lo=4.0 (0x40800000), hi=3.0 (0x40400000)
    # result: lo=6.0 (0x40C00000), hi=4.0 (0x40800000)
    assert(add_vec2f_bits(0x3F80000040000000, 0x4040000040800000) == 0x4080000040C00000)
    return 0
"#;
    run(src);
    for func in ["mul_wide_bytes", "sum_bytes_via_halfwords", "add_vec2f_bits"] {
        let arm = asm(src, func, TargetArch::AArch64);
        assert!(!arm.contains("sp,"), "{func} (aarch64) allocated stack:\n{arm}");
        let x86 = asm(src, func, TargetArch::X86_64);
        assert!(!x86.contains("sub rsp"), "{func} (x86_64) allocated stack:\n{x86}");
    }
}

#[test]
fn simd_cast_const_and_tuple_slice_destructure() {
    let src = r#"
const HASH_PRIME: u32 = 0x9E3779B1

fn mix_const_and_mask(mut buf: mut [u32], n: i32, a: u32):
    simd loop i in (0 as i32)..n:
        x = (buf[i] & 0x00FF00FF) *% a
        buf[i] = ((0xFF000000 as u32) | ((x ^ HASH_PRIME) >> 8))

fn unpack_pair(items: [(f32, u32)]) -> (f32, u32, f32, u32):
    p0, c0 = items[0]
    p1, c1 = items[1]
    return (p0, c0, p1, c1)

fn main() -> i32:
    mut buf: [u32, 8] = splat(0x11223344)
    mix_const_and_mask(buf.as_mut_slice(), 8, 3)
    expected = (0xFF000000 as u32) | ((((0x00220044 as u32) *% (3 as u32)) ^ HASH_PRIME) >> 8)
    assert(buf[0] == expected && buf[7] == expected)
    p0, c0, p1, c1 = unpack_pair([(0.25, 0x11223344 as u32), (0.75, 0x55667788 as u32)])
    assert(p0 == 0.25 && c0 == 0x11223344)
    assert(p1 == 0.75 && c1 == 0x55667788)
    return 0
"#;
    run(src);
    let x86 = asm(src, "mix_const_and_mask", TargetArch::X86_64);
    assert!(x86.contains("pmulld"), "{x86}");
    assert!(!x86.contains("pmovzxdq"), "{x86}");
}

#[test]
fn asm_kernel_emits_neon_and_avx2_instructions() {
    let src = r#"
kernel blend(mut dst: mut [u32], val: u32):
    loop i in 0..dst.len():
        dst[i] = dst[i] +% val

@requires(no_calls, no_checks, no_spills)
asm arm64.blend(mut dst: mut [u32], val: u32):
    v = neon.dup_u32(val)
    mut cur = dst.cursor()
    loop cur.remaining >= 4:
        a = neon.ld1_u32(cur, 0)
        neon.st1_u32(cur, 0, neon.add_u32(a, v))
        cur.advance(4)
    loop cur.remaining >= 1:
        arm64.str_u32(cur, 0, arm64.ldr_u32(cur, 0) + val)
        cur.advance(1)

@requires(no_calls, no_checks, no_spills)
asm avx2.blend(mut dst: mut [u32], val: u32):
    v = avx2.vpbroadcastd(val)
    mut cur = dst.cursor()
    loop cur.remaining >= 8:
        a = avx2.vmovdqu_load_u32(cur, 0)
        avx2.vmovdqu_store_u32(cur, 0, avx2.vpaddd(a, v))
        cur.advance(8)
    loop cur.remaining >= 1:
        x64.str_u32(cur, 0, x64.ldr_u32(cur, 0) + val)
        cur.advance(1)

fn main() -> i32:
    mut buf: [u32, 16] = splat(1)
    blend(buf, 2)
    return (buf[0] -% 3) as i32
"#;
    run(src);
    let p_avx2 = compile_source(
        "asm_avx2.neo",
        src,
        CompileOptions {
            target: TargetArch::X86_64,
            target_simd_bytes: 32,
            emit_asm: true,
            ..Default::default()
        },
    )
    .unwrap_or_else(|e| panic!("{e}"));
    assert!(
        p_avx2.asm_funcs.iter().any(|(_, body)| body.contains("ymm")),
        "expected AVX2 ymm codegen in asm avx2.blend"
    );
}
