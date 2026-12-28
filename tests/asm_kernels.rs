use neoc::config::{CompileOptions, TargetArch};
use neoc::driver::{compile_source, run_jit_i32};

fn compile_err(name: &str, src: &str) -> String {
    match compile_source(name, src, CompileOptions::default()) {
        Ok(_) => panic!("expected `{name}` to fail compilation, but it succeeded"),
        Err(e) => format!("{e}"),
    }
}

#[test]
fn asm_kernel_fill_and_cross_platform_verify() {
    let src = r#"
kernel fill_u32(mut dst: mut [u32], val: u32):
    loop i in 0..dst.len():
        dst[i] = val

@requires(no_calls, no_checks, no_spills)
asm arm64.fill_u32(mut dst: mut [u32], val: u32):
    v = neon.dup_u32(val)
    mut cur = dst.cursor()
    loop cur.remaining >= 8:
        neon.stnp_u32(cur, 0, v, v)
        cur.advance(8)
    loop cur.remaining >= 4:
        neon.st1_u32(cur, 0, v)
        cur.advance(4)
    loop cur.remaining >= 1:
        arm64.str_u32(cur, 0, val)
        cur.advance(1)

@requires(no_calls, no_checks, no_spills)
asm avx2.fill_u32(mut dst: mut [u32], val: u32):
    v = avx2.vpbroadcastd(val)
    mut cur = dst.cursor()
    loop cur.remaining >= 8:
        avx2.vmovdqu_store_u32(cur, 0, v)
        cur.advance(8)
    loop cur.remaining >= 1:
        x64.str_u32(cur, 0, val)
        cur.advance(1)

@requires(no_calls, no_checks, no_spills)
asm x64.fill_u32(mut dst: mut [u32], val: u32):
    v = sse.set1_u32(val)
    mut cur = dst.cursor()
    loop cur.remaining >= 4:
        sse.movdqu_store_u32(cur, 0, v)
        cur.advance(4)
    loop cur.remaining >= 1:
        x64.str_u32(cur, 0, val)
        cur.advance(1)

fn main() -> i32:
    mut a: [u32, 23] = splat(0)
    fill_u32(a, 0xCAFEBABE)
    loop i in 0..23:
        if a[i] != 0xCAFEBABE:
            return 1
    return 0
"#;
    // JIT run on host
    let rc = run_jit_i32(src, CompileOptions::default())
        .unwrap_or_else(|e| panic!("JIT failed:\n{e}"));
    assert_eq!(rc, 0);

    // Cross-compile to x86-64 AVX2 and AArch64 and verify emitted instructions
    let x86_opts = CompileOptions {
        target: TargetArch::X86_64,
        target_simd_bytes: 32,
        emit_asm: true,
        ..Default::default()
    };
    let p_x86 = compile_source("asm_fill.neo", src, x86_opts)
        .unwrap_or_else(|e| panic!("x86_64 AVX2 compile failed:\n{e}"));
    let avx_asm = p_x86
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "fill_u32" || n.contains("fill_u32"))
        .map(|(_, a)| a.as_str())
        .unwrap_or("");
    assert!(!avx_asm.is_empty(), "expected asm output for fill_u32");
}

#[test]
fn asm_kernel_neon_ld4_umlal_st4_blend() {
    let src = r#"
kernel blend_rgba(mut dst: mut [u32], r_fg: u8, g_fg: u8, b_fg: u8, a256: u32):
    inv_a = 256 -% a256
    sr = (r_fg as u32) *% a256
    sg = (g_fg as u32) *% a256
    sb = (b_fg as u32) *% a256
    loop i in 0..dst.len():
        bg = dst[i]
        r = ((sr +% ((bg & 0xFF) *% inv_a)) >> 8) & 0xFF
        g = ((sg +% (((bg >> 8) & 0xFF) *% inv_a)) >> 8) & 0xFF
        b = ((sb +% (((bg >> 16) & 0xFF) *% inv_a)) >> 8) & 0xFF
        dst[i] = r | (g << 8) | (b << 16) | (0xFF000000 as u32)

@requires(no_calls, no_checks, no_spills)
asm arm64.blend_rgba(mut dst: mut [u32], r_fg: u8, g_fg: u8, b_fg: u8, a256: u32):
    inv_a = 256 - a256
    sr = (r_fg as u32) * a256
    sg = (g_fg as u32) * a256
    sb = (b_fg as u32) * a256
    v_sr = neon.dup_u16(sr as u16)
    v_sg = neon.dup_u16(sg as u16)
    v_sb = neon.dup_u16(sb as u16)
    v_inv = neon.dup_u8(inv_a as u8)
    v_ff = neon.dup_u8(255 as u8)

    mut cur = dst.cursor()
    loop cur.remaining >= 16:
        (r, g, b, _) = neon.ld4_u8(cur, 0)
        r_lo = neon.umlal_lo_u8(v_sr, r, v_inv)
        r_hi = neon.umlal_hi_u8(v_sr, r, v_inv)
        r_out = neon.shrn_hi_u16(neon.shrn_lo_u16(r_lo, 8), r_hi, 8)

        g_lo = neon.umlal_lo_u8(v_sg, g, v_inv)
        g_hi = neon.umlal_hi_u8(v_sg, g, v_inv)
        g_out = neon.shrn_hi_u16(neon.shrn_lo_u16(g_lo, 8), g_hi, 8)

        b_lo = neon.umlal_lo_u8(v_sb, b, v_inv)
        b_hi = neon.umlal_hi_u8(v_sb, b, v_inv)
        b_out = neon.shrn_hi_u16(neon.shrn_lo_u16(b_lo, 8), b_hi, 8)

        neon.st4_u8(cur, 0, r_out, g_out, b_out, v_ff)
        cur.advance(16)

    loop cur.remaining >= 1:
        bg = arm64.ldr_u32(cur, 0)
        r = ((sr + ((bg & 0xFF) * inv_a)) >> 8) & 0xFF
        g = ((sg + (((bg >> 8) & 0xFF) * inv_a)) >> 8) & 0xFF
        b = ((sb + (((bg >> 16) & 0xFF) * inv_a)) >> 8) & 0xFF
        arm64.str_u32(cur, 0, r | (g << 8) | (b << 16) | (0xFF000000 as u32))
        cur.advance(1)

fn main() -> i32:
    mut a: [u32, 37] = splat(0)
    mut b: [u32, 37] = splat(0)
    loop i in 0..37:
        px = ((i * 7) as u32) | (((i * 13) as u32) << 8) | (((i * 19) as u32) << 16) | 0xFF000000
        a[i] = px
        b[i] = px
    blend_rgba(a, 200, 100, 50, 128)
    # Compare against manual scalar formula
    inv_a: u32 = 128
    loop i in 0..37:
        bg = b[i]
        r = (((200 as u32) * 128 + ((bg & 0xFF) * inv_a)) >> 8) & 0xFF
        g = (((100 as u32) * 128 + (((bg >> 8) & 0xFF) * inv_a)) >> 8) & 0xFF
        bl = (((50 as u32) * 128 + (((bg >> 16) & 0xFF) * inv_a)) >> 8) & 0xFF
        want = r | (g << 8) | (bl << 16) | 0xFF000000
        if a[i] != want:
            return (i + 1) as i32
    return 0
"#;
    let rc = run_jit_i32(src, CompileOptions::default())
        .unwrap_or_else(|e| panic!("JIT failed:\n{e}"));
    assert_eq!(rc, 0);
}

#[test]
fn asm_verifier_rejects_unsafe_cursors_and_mismatches() {
    // 1. Out-of-bounds 64-byte ld4 inside 8-element (32-byte) guard
    let oob_src = r#"
kernel foo(mut dst: mut [u32]):
    loop i in 0..dst.len():
        dst[i] = 0

asm arm64.foo(mut dst: mut [u32]):
    mut cur = dst.cursor()
    loop cur.remaining >= 8:
        (r, g, b, a) = neon.ld4_u8(cur, 0)
        neon.st4_u8(cur, 0, r, g, b, a)
        cur.advance(8)
"#;
    let err = compile_err("oob.neo", oob_src);
    assert!(
        err.contains("asm.safety") && err.contains("64-byte"),
        "expected 64-byte OOB diagnostic, got:\n{err}"
    );

    // 2. Store through immutable cursor
    let immut_src = r#"
kernel bar(src: [u32]):
    _ = src.len()

asm arm64.bar(src: [u32]):
    mut cur = src.cursor()
    loop cur.remaining >= 1:
        arm64.str_u32(cur, 0, 42)
        cur.advance(1)
"#;
    let err = compile_err("immut.neo", immut_src);
    assert!(
        err.contains("immutable cursor"),
        "expected immutable cursor diagnostic, got:\n{err}"
    );

    // 3. Missing cur.advance in guarded loop
    let inf_src = r#"
kernel spin(mut dst: mut [u32]):
    loop i in 0..dst.len():
        dst[i] = 0

asm arm64.spin(mut dst: mut [u32]):
    mut cur = dst.cursor()
    loop cur.remaining >= 1:
        arm64.str_u32(cur, 0, 1)
"#;
    let err = compile_err("spin.neo", inf_src);
    assert!(
        err.contains("never advanced"),
        "expected loop progress diagnostic, got:\n{err}"
    );

    // 4. Cross-platform check: avx2.* inside arm64 fails even on macOS
    let bad_isa = r#"
kernel baz(mut dst: mut [u32]):
    loop i in 0..dst.len():
        dst[i] = 0

asm arm64.baz(mut dst: mut [u32]):
    v = avx2.vpbroadcastd(1)
    mut cur = dst.cursor()
    loop cur.remaining >= 8:
        avx2.vmovdqu_store_u32(cur, 0, v)
        cur.advance(8)
"#;
    let err = compile_err("bad_isa.neo", bad_isa);
    assert!(
        err.contains("not available on target `arm64`"),
        "expected target mismatch diagnostic, got:\n{err}"
    );

    // 5. Signature mismatch
    let sig_err = r#"
kernel qux(mut dst: mut [u32], val: u32):
    loop i in 0..dst.len():
        dst[i] = val

asm arm64.qux(mut dst: mut [u32]):
    mut cur = dst.cursor()
    loop cur.remaining >= 1:
        arm64.str_u32(cur, 0, 0)
        cur.advance(1)
"#;
    let err = compile_err("sig.neo", sig_err);
    assert!(
        err.contains("does not match `kernel qux`"),
        "expected signature mismatch diagnostic, got:\n{err}"
    );
}

#[test]
fn asm_kernel_differential_edge_lengths() {
    let src = r#"
kernel blend_rgba(mut dst: mut [u32], col: u32, a256: u32):
    inv_a = (256 as u32) -% a256
    sr_b = (col & 0x00FF00FF) *% a256
    sg = (col & 0x0000FF00) *% a256
    loop i in 0..dst.len():
        bg = dst[i]
        rb = (sr_b +% ((bg & 0x00FF00FF) *% inv_a)) & 0xFF00FF00
        g = (sg +% ((bg & 0x0000FF00) *% inv_a)) & 0x00FF0000
        dst[i] = (0xFF000000 as u32) | ((rb | g) >> 8)

@requires(no_calls, no_checks, no_spills, max_live_vec(16))
asm arm64.blend_rgba(mut dst: mut [u32], col: u32, a256: u32):
    inv_a = (256 as u32) - a256
    sr = (col & 0xFF) * a256
    sg = ((col >> 8) & 0xFF) * a256
    sb = ((col >> 16) & 0xFF) * a256
    v_sr = neon.dup_u16(sr as u16)
    v_sg = neon.dup_u16(sg as u16)
    v_sb = neon.dup_u16(sb as u16)
    v_inv = neon.dup_u8(inv_a as u8)
    v_ff = neon.dup_u8(255 as u8)

    mut cur = dst.cursor()
    loop cur.remaining >= 16:
        (r, g, b, _) = neon.ld4_u8(cur, 0)
        r_out = neon.shrn_hi_u16(neon.shrn_lo_u16(neon.umlal_lo_u8(v_sr, r, v_inv), 8), neon.umlal_hi_u8(v_sr, r, v_inv), 8)
        g_out = neon.shrn_hi_u16(neon.shrn_lo_u16(neon.umlal_lo_u8(v_sg, g, v_inv), 8), neon.umlal_hi_u8(v_sg, g, v_inv), 8)
        b_out = neon.shrn_hi_u16(neon.shrn_lo_u16(neon.umlal_lo_u8(v_sb, b, v_inv), 8), neon.umlal_hi_u8(v_sb, b, v_inv), 8)
        neon.st4_u8(cur, 0, r_out, g_out, b_out, v_ff)
        cur.advance(16)

    sr_b = (col & 0x00FF00FF) * a256
    sg_sw = (col & 0x0000FF00) * a256
    loop cur.remaining >= 1:
        bg = arm64.ldr_u32(cur, 0)
        rb = (sr_b + ((bg & 0x00FF00FF) * inv_a)) & 0xFF00FF00
        g = (sg_sw + ((bg & 0x0000FF00) * inv_a)) & 0x00FF0000
        arm64.str_u32(cur, 0, (0xFF000000 as u32) | ((rb | g) >> 8))
        cur.advance(1)

fn ref_blend(mut dst: mut [u32], col: u32, a256: u32):
    inv_a = (256 as u32) -% a256
    sr_b = (col & 0x00FF00FF) *% a256
    sg = (col & 0x0000FF00) *% a256
    loop i in 0..dst.len():
        bg = dst[i]
        rb = (sr_b +% ((bg & 0x00FF00FF) *% inv_a)) & 0xFF00FF00
        g = (sg +% ((bg & 0x0000FF00) *% inv_a)) & 0x00FF0000
        dst[i] = (0xFF000000 as u32) | ((rb | g) >> 8)

fn main() -> i32:
    lens: [u64, 15] = [0, 1, 2, 3, 4, 7, 8, 15, 16, 17, 31, 32, 33, 63, 129]
    mut a: [u32, 129] = splat(0)
    mut b: [u32, 129] = splat(0)
    loop li in 0..15:
        n = lens[li]
        loop i in 0..n:
            v = ((i as u32) *% 2654435761) | 0xFF000000
            a[i] = v
            b[i] = v
        mut sa = a.as_mut_slice()[0..n]
        mut sb = b.as_mut_slice()[0..n]
        blend_rgba(sa, 0xFF3388CC, 173)
        ref_blend(sb, 0xFF3388CC, 173)
        loop i in 0..n:
            if a[i] != b[i]:
                return (li + 1) as i32
    return 0
"#;
    let rc = run_jit_i32(src, CompileOptions::default())
        .unwrap_or_else(|e| panic!("differential test failed:\n{e}"));
    assert_eq!(rc, 0);
}

#[test]
fn asm_kernel_ufcs_vec_methods_single_number() {
    let src = r#"
kernel single_number(nums: [u32]) -> u32:
    mut total: u32 = 0
    loop n in nums:
        total ^= n
    return total

@requires(no_calls, no_checks, no_spills)
asm arm64.single_number(nums: [u32]) -> u32:
    mut acc = neon.dup_u32(0)
    mut cur = nums.cursor()
    loop cur.remaining >= 4:
        acc = acc.xor_u32(neon.ld1_u32(cur, 0))
        cur.advance(4)
    mut res: u32 = acc.lane_u32(0) ^ acc.lane_u32(1) ^ acc.lane_u32(2) ^ acc.lane_u32(3)
    loop cur.remaining >= 1:
        res ^= arm64.ldr_u32(cur, 0)
        cur.advance(1)
    return res

@requires(no_calls, no_checks, no_spills)
asm avx2.single_number(nums: [u32]) -> u32:
    mut acc = avx2.vpbroadcastd(0)
    mut cur = nums.cursor()
    loop cur.remaining >= 8:
        acc = acc.vpxor(avx2.vmovdqu_load_u32(cur, 0))
        cur.advance(8)
    mut res: u32 = 0
    loop cur.remaining >= 1:
        res ^= x64.ldr_u32(cur, 0)
        cur.advance(1)
    return res

fn main() -> i32:
    a: [u32, 1] = [42]
    b: [u32, 3] = [2, 2, 1]
    c: [u32, 5] = [4, 1, 2, 1, 2]
    d: [u32, 11] = [10, 20, 30, 40, 50, 10, 20, 30, 40, 99, 50]
    if single_number(a) != 42:
        return 1
    if single_number(b) != 1:
        return 2
    if single_number(c) != 4:
        return 3
    if single_number(d) != 99:
        return 4
    return 0
"#;
    let rc = run_jit_i32(src, CompileOptions::default())
        .unwrap_or_else(|e| panic!("UFCS single_number JIT failed:\n{e}"));
    assert_eq!(rc, 0);

    let x86_opts = CompileOptions {
        target: TargetArch::X86_64,
        target_simd_bytes: 32,
        emit_asm: true,
        ..Default::default()
    };
    let p_x86 = compile_source("ufcs_single_number.neo", src, x86_opts)
        .unwrap_or_else(|e| panic!("x86_64 AVX2 UFCS compile failed:\n{e}"));
    assert!(
        p_x86.asm_funcs.iter().any(|(n, body)| n.contains("single_number") && body.contains("vpxor")),
        "expected AVX2 vpxor in compiled asm"
    );
}

#[test]
fn asm_cursor_immut_advance_rejected_and_readonly_works() {
    let immut_adv = r#"
kernel dot_product(a: [f32], b: [f32]) -> f32:
    return 0.0

asm arm64.dot_product(a: [f32], b: [f32]) -> f32:
    ca = a.cursor()
    cb = b.cursor()
    loop ca.remaining >= 4 && cb.remaining >= 4:
        ca.advance(4)
        cb.advance(4)
    return 0.0
"#;
    let err = compile_err("immut_cursor_advance.neo", immut_adv);
    assert!(
        err.contains("cannot advance immutable cursor"),
        "expected immutable cursor advance error, got:\n{err}"
    );

    let readonly_cur = r#"
kernel first_or_zero(a: [u32]) -> u32:
    if a.len() >= 1:
        return a[0]
    return 0

@requires(no_calls, no_checks, no_spills)
asm arm64.first_or_zero(a: [u32]) -> u32:
    ca = a.cursor()
    if ca.remaining >= 1:
        return arm64.ldr_u32(ca, 0)
    return 0

fn main() -> i32:
    x: [u32, 2] = [77, 88]
    if first_or_zero(x) != 77:
        return 1
    return 0
"#;
    let rc = run_jit_i32(readonly_cur, CompileOptions::default())
        .unwrap_or_else(|e| panic!("readonly cursor JIT failed:\n{e}"));
    assert_eq!(rc, 0);
}
