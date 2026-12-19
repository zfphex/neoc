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
    square(b.as_mut_slice(), a.as_slice(), 17)
    loop j in 0..17:
        assert(b[j] == 0x00060000)
    a.clear()
    a.resize(17, 0x80018001)
    add_bytes(b.as_mut_slice(), a.as_slice(), 17)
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
fn kernel(dst: mut [u32], input: [u32], n: i32):
    @lanes(4)
    simd loop i in (0 as i32)..n:
        dst[i] = mix_bytes(input[i], 0x19FDE202, (i as u32) *% 0x01030507)

fn coords(out: mut [f32], n: i32):
    @lanes(4)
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
        kernel(b.as_mut_slice(), a.as_slice(), n)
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
    let arm = asm(src, "kernel", TargetArch::AArch64);
    assert!(
        arm.lines()
            .any(|s| s.contains("mul v") && s.contains(".8h")),
        "{arm}"
    );
    assert!(asm(src, "kernel", TargetArch::X86_64).contains("pmullw"));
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
            .any(|(n, body)| n == "kernel" && body.contains("vpmullw"))
    );
    let coords = asm(src, "coords", TargetArch::AArch64);
    assert!(
        coords.contains("add v") && coords.matches("ins v").count() <= 4,
        "{coords}"
    );
}

#[test]
fn block_views_rowid_nonzero_and_single_pass_idioms() {
    let src = r#"
struct Item:
    x: u32
    y: u32

fn paint_and_copy(dst: mut [u32], src: [u32], off: u64, rows: u32, stride: u32, col: u32):
    fill = Block[u32, 32].splat(col)
    loop row in dst.strided_blocks_mut[32](off, rows, stride):
        row.stream_store(fill)
    loop (d, s) in zip(dst.strided_blocks_mut[32](off, rows, stride), src.strided_blocks[32](0, rows, 32)):
        d.stream_store(s.load())
    simd_stream_fence()

fn divmod_and_madd(n: u32, cols: u32, a: u32, b: u32, c: u32) -> u64:
    if cols == 0:
        return 0
    q = n / cols
    r = n % cols
    return (c as u64) + (a as u64) * (b as u64) + (q as u64) + (r as u64)

fn sum_row(t: Table[Item], idx: u64) -> u32:
    r = t.row_assert(idx)
    return t.x[r] +% t.y[r]

fn main() -> i32:
    mut src: [u32, 64] = splat(0)
    mut dst: [u32, 80] = splat(9)
    loop i in 0..64:
        src[i] = (i as u32) + 1
    paint_and_copy(dst.as_mut_slice(), src.as_slice(), 1, 2, 36, 7)
    assert(dst[0] == 9 && dst[1] == 1 && dst[32] == 32 && dst[33] == 9)
    assert(dst[37] == 33 && dst[68] == 64 && dst[69] == 9)
    assert(divmod_and_madd(17, 5, 100000, 100000, 7) == 10000000012)
    mut t = Table[Item](cap: 4)
    t.push(Item(x: 10, y: 20))
    t.push(Item(x: 30, y: 40))
    assert(sum_row(t, 1) == 70)
    return 0
"#;
    run(src);
    let arm_paint = asm(src, "paint_and_copy", TargetArch::AArch64);
    assert!(arm_paint.contains("stnp q"), "{arm_paint}");
    assert!(arm_paint.contains("ldp q"), "{arm_paint}");
    let arm_dm = asm(src, "divmod_and_madd", TargetArch::AArch64);
    assert_eq!(arm_dm.matches("udiv").count(), 1, "{arm_dm}");
    assert!(arm_dm.contains("msub"), "{arm_dm}");
    assert!(arm_dm.contains("umaddl"), "{arm_dm}");
    let arm_row = asm(src, "sum_row", TargetArch::AArch64);
    assert_eq!(arm_row.matches("b.hs").count(), 1, "{arm_row}");
    asm(src, "paint_and_copy", TargetArch::X86_64);
    asm(src, "divmod_and_madd", TargetArch::X86_64);
}

#[test]
fn sorted_search_reuses_the_same_flags() {
    let src = concat!(
        include_str!("../std/search.neo"),
        r#"
fn main() -> i32:
    ids: [u32, 5] = [2, 4, 4, 7, 9]
    assert(lower_bound(ids.as_slice(), 4) == 1)
    assert(lower_bound(ids.as_slice(), 10) == 5)
    assert(lower_bound(ids.as_slice()[0..0], 3) == 0)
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

fn asm_avx2(src: &str, name: &str) -> String {
    let opts = CompileOptions {
        target: TargetArch::X86_64,
        target_simd_bytes: 32,
        emit_asm: true,
        ..Default::default()
    };
    let p = compile_source("kernel.neo", src, opts).unwrap_or_else(|e| panic!("{e}"));
    p.asm_funcs.into_iter().find(|(n, _)| n == name).unwrap().1
}

#[test]
fn avx2_simd_loop_single_vector_loop_and_where_filter() {
    let src = r#"
fn blend_span_simd(mut dst: mut [u32], col: u32, a256: u32):
    inv_a = (256 as u32) -% a256
    sr_b = (col & 0x00FF00FF) *% a256
    sg = (col & 0x0000FF00) *% a256
    n = dst.len as i32
    simd loop i in (0 as i32)..n:
        bg = dst[i]
        rb = (sr_b +% ((bg & 0x00FF00FF) *% inv_a)) & 0xFF00FF00
        g = (sg +% ((bg & 0x0000FF00) *% inv_a)) & 0x00FF0000
        dst[i] = (0xFF000000 as u32) | ((rb | g) >> 8)

fn clamp_pos_where(mut dst: mut [f32], src: [f32]):
    n = dst.len as i32
    simd loop i in (0 as i32)..n where src[i] > 0.0:
        dst[i] = src[i] * 2.0

fn main() -> i32:
    mut px: [u32, 13] = splat(0xFF102030)
    blend_span_simd(px.as_mut_slice(), 0xFF804020, 128)
    assert(px[0] == px[7] && px[7] == px[12])
    mut out: [f32, 11] = splat(-1.0)
    src: [f32, 11] = [-2.0, 1.5, 0.0, 3.0, -5.0, 4.0, 2.5, -1.0, 6.0, 0.5, -3.0]
    clamp_pos_where(out.as_mut_slice(), src.as_slice())
    assert(out[0] == -1.0 && out[1] == 3.0 && out[2] == -1.0 && out[3] == 6.0)
    assert(out[8] == 12.0 && out[9] == 1.0 && out[10] == -1.0)
    return 0
"#;
    run(src);
    let blend_x86 = asm_avx2(src, "blend_span_simd");
    assert!(blend_x86.contains("ymm"), "expected AVX2 ymm codegen:\n{blend_x86}");
    // Verify the middle 4-lane SSE fallback loop is gone (no legacy SSE movups/pmulld).
    assert!(
        !blend_x86.contains("\n    movups ") && !blend_x86.contains("\n    pmulld "),
        "unexpected legacy 128-bit SSE loop in AVX2 simd loop:\n{blend_x86}"
    );
    let where_x86 = asm_avx2(src, "clamp_pos_where");
    assert!(where_x86.contains("ymm"), "expected AVX2 ymm codegen for where-filtered simd loop:\n{where_x86}");
    assert!(
        !where_x86.contains("\n    mulps "),
        "unexpected legacy 128-bit SSE loop in AVX2 where-filtered simd loop:\n{where_x86}"
    );
}

#[test]
fn block_casts_cmp_select_masks_ramp_and_nway_zip() {
    let src = r#"
fn tiles_differ(a: [u32], b: [u32]) -> bool:
    @requires(no_calls, no_checks, no_spills)
    loop (ca, cb) in zip(a.blocks[8](), b.blocks[8]()):
        if (ca.load() != cb.load()).any():
            return true
    return false

fn block_cast_and_select(mut out: mut [i32], a: [f32], b: [f32]):
    loop (dst, sa, sb) in zip(out.blocks_mut[8](), a.blocks[8](), b.blocks[8]()):
        va = sa.load()
        vb = sb.load()
        m = (va > 0.0) && (vb >= va)
        chosen = select(m, (va + vb).cast[i32](), 0)
        chosen2 = m.select(chosen, -1)
        dst.store(chosen2)

fn fill_ramp_f32(mut out: mut [f32], start: f32):
    mut cur = start
    loop dst in out.blocks_mut[16]():
        dst.store(Block[f32, 16].ramp(cur))
        cur = cur + 16.0

fn check_unsigned_cmp(a: [u32], b: [u32]) -> i32:
    mut any_gt = false
    mut all_le = true
    mut none_eq = true
    loop (ca, cb) in zip(a.blocks[8](), b.blocks[8]()):
        va = ca.load()
        vb = cb.load()
        if (va > vb).any():
            any_gt = true
        if !(va <= vb).all():
            all_le = false
        if !(va == vb).none():
            none_eq = false
    return select(any_gt, 1, 0) + select(all_le, 2, 0) + select(none_eq, 4, 0)

fn main() -> i32:
    a: [u32, 16] = splat(0x11223344)
    mut b: [u32, 16] = splat(0x11223344)
    assert(!tiles_differ(a.as_slice(), b.as_slice()))
    b[13] = 0x55667788
    assert(tiles_differ(a.as_slice(), b.as_slice()))

    fa: [f32, 8] = [-1.0, 2.5, 3.0, 4.2, 0.0, 1.5, 5.0, 2.0]
    fb: [f32, 8] = [5.0, 2.5, 2.0, 6.8, 1.0, 3.5, 5.0, 1.0]
    mut out: [i32, 8] = splat(0)
    block_cast_and_select(out.as_mut_slice(), fa.as_slice(), fb.as_slice())
    assert(out[0] == -1)
    assert(out[1] == 5)
    assert(out[2] == -1)
    assert(out[3] == 11)
    assert(out[4] == -1)
    assert(out[5] == 5)
    assert(out[6] == 10)
    assert(out[7] == -1)

    mut ramp: [f32, 32] = splat(0.0)
    fill_ramp_f32(ramp.as_mut_slice(), 1.5)
    assert(ramp[0] == 1.5 && ramp[7] == 8.5 && ramp[15] == 16.5 && ramp[31] == 32.5)

    # Unsigned comparison with high bit set (0x80000000 > 1u32, whereas signed would be <)
    ua: [u32, 8] = splat(1)
    ub: [u32, 8] = splat(0x80000000)
    assert(check_unsigned_cmp(ua.as_slice(), ub.as_slice()) == 6) # all_le + none_eq
    assert(check_unsigned_cmp(ub.as_slice(), ua.as_slice()) == 5) # any_gt + none_eq
    return 0
"#;
    run(src);
    let diff_x86 = asm_avx2(src, "tiles_differ");
    assert!(diff_x86.contains("vmovmskps"), "expected AVX2 vmovmskps:\n{diff_x86}");
    let cast_x86 = asm_avx2(src, "block_cast_and_select");
    assert!(cast_x86.contains("vcvttps2dq"), "expected AVX2 vcvttps2dq:\n{cast_x86}");
    let cast_arm = asm(src, "block_cast_and_select", TargetArch::AArch64);
    assert!(cast_arm.contains("fcvtzs"), "expected AArch64 fcvtzs:\n{cast_arm}");
}
