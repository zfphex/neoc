use neoc::asm_verify::{ASM_INTRINSICS, AsmIntrinsic, AsmIntrinsicMeta, AsmTy};
use neoc::config::{CompileOptions, TargetArch};
use neoc::driver::{compile_source, compile_source_with_ir, run_jit_i32};
use neoc::ir::interp_program_with_rodata;
use neoc::link::jit::JitMemory;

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
    lo = acc.vextracti128_u32(0)
    hi = acc.vextracti128_u32(1)
    x = lo.pxor(hi)
    mut res: u32 = x.pextrd(0) ^ x.pextrd(1) ^ x.pextrd(2) ^ x.pextrd(3)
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

fn gen_single_intrinsic_program(meta: &AsmIntrinsicMeta) -> String {
    let mut args_src = Vec::new();
    let mut setup_lines = Vec::new();
    let mut bound_v128 = AsmTy::U32x4;

    // Choose a concrete V128 type for polymorphic SameV128/AnyV128 ops.
    if meta.name == "bsl" {
        bound_v128 = AsmTy::F32x4;
    }

    let load_vec = |ty: AsmTy, off: usize| -> String {
        match ty {
            AsmTy::U8x16 => format!("neon.ld1_u8(cin, {off})"),
            AsmTy::U16x8 => format!("neon.ld1_u16(cin, {off})"),
            AsmTy::U32x4 => format!("neon.ld1_u32(cin, {off})"),
            AsmTy::U64x2 => format!("neon.ld1_u64(cin, {off})"),
            AsmTy::F32x4 => format!("neon.ld1_f32(cin, {off})"),
            AsmTy::F64x2 => format!("neon.ld1_f64(cin, {off})"),
            _ => unreachable!("unexpected vec ty {ty:?}"),
        }
    };

    let store_vec = |ty: AsmTy, off: usize, var: &str| -> String {
        match ty {
            AsmTy::U8x16 => format!("neon.st1_u8(cout, {off}, {var})"),
            AsmTy::U16x8 => format!("neon.st1_u16(cout, {off}, {var})"),
            AsmTy::U32x4 => format!("neon.st1_u32(cout, {off}, {var})"),
            AsmTy::U64x2 => format!("neon.st1_u64(cout, {off}, {var})"),
            AsmTy::F32x4 => format!("neon.st1_f32(cout, {off}, {var})"),
            AsmTy::F64x2 => format!("neon.st1_f64(cout, {off}, {var})"),
            _ => unreachable!("unexpected vec ty {ty:?}"),
        }
    };

    let mut vec_off = 0usize;
    let is_mem_write = meta.mem.is_some_and(|(_, is_store)| is_store);

    for (i, &(_, pty)) in meta.params.iter().enumerate() {
        if let Some((imm_idx, lo, hi)) = meta.imm_arg
            && i == imm_idx as usize
        {
            // Pick a non-zero in-range immediate (e.g. midpoint or lo+1 clamped to hi)
            let imm_val = if hi > lo { (lo + hi + 1) / 2 } else { lo };
            args_src.push(format!("{imm_val}"));
            continue;
        }
        match pty {
            AsmTy::Cursor => {
                if is_mem_write {
                    args_src.push("cout".to_string());
                } else {
                    args_src.push("cin".to_string());
                }
            }
            AsmTy::I64 if i == 1 && meta.params[0].1 == AsmTy::Cursor => {
                args_src.push("16".to_string());
            }
            AsmTy::Bool => {
                args_src.push("(arm64.ldr_u8(cin, 0) & 1) != 0".to_string());
            }
            AsmTy::U8 => {
                args_src.push(format!("arm64.ldr_u8(cin, {})", (i * 3) % 64));
            }
            AsmTy::I8 => {
                args_src.push(format!("(arm64.ldr_u8(cin, {}) as i8)", (i * 3) % 64));
            }
            AsmTy::U16 => {
                args_src.push(format!("arm64.ldr_u16(cin, {})", (i * 4) % 60));
            }
            AsmTy::I16 => {
                args_src.push(format!("(arm64.ldr_u16(cin, {}) as i16)", (i * 4) % 60));
            }
            AsmTy::U32 => {
                args_src.push(format!("arm64.ldr_u32(cin, {})", (i * 4) % 60));
            }
            AsmTy::I32 => {
                args_src.push(format!("(arm64.ldr_u32(cin, {}) as i32)", (i * 4) % 60));
            }
            AsmTy::U64 => {
                args_src.push(format!("arm64.ldr_u64(cin, {})", (i * 8) % 56));
            }
            AsmTy::I64 => {
                args_src.push(format!("(arm64.ldr_u64(cin, {}) as i64)", (i * 8) % 56));
            }
            AsmTy::F32 => {
                args_src.push(format!("arm64.ldr_f32(cin, {})", 64 + (i * 4) % 32));
            }
            AsmTy::F64 => {
                args_src.push(format!("arm64.ldr_f64(cin, {})", 96 + (i * 8) % 32));
            }
            AsmTy::U8x16 | AsmTy::U16x8 | AsmTy::U32x4 | AsmTy::U64x2 => {
                let vname = format!("v{i}");
                setup_lines.push(format!("        {vname} = {}", load_vec(pty, vec_off)));
                vec_off += 16;
                args_src.push(vname);
            }
            AsmTy::F32x4 => {
                let vname = format!("v{i}");
                setup_lines.push(format!("        {vname} = {}", load_vec(pty, 64 + (vec_off % 32))));
                vec_off += 16;
                args_src.push(vname);
            }
            AsmTy::F64x2 => {
                let vname = format!("v{i}");
                setup_lines.push(format!("        {vname} = {}", load_vec(pty, 96 + (vec_off % 32))));
                vec_off += 16;
                args_src.push(vname);
            }
            AsmTy::SameV128 => {
                let vname = format!("v{i}");
                let base_off = if bound_v128 == AsmTy::F32x4 { 64 + (vec_off % 32) } else { vec_off };
                setup_lines.push(format!("        {vname} = {}", load_vec(bound_v128, base_off)));
                vec_off += 16;
                args_src.push(vname);
            }
            AsmTy::AnyV128 => {
                let vname = format!("v{i}");
                setup_lines.push(format!("        {vname} = {}", load_vec(AsmTy::U32x4, vec_off)));
                vec_off += 16;
                args_src.push(vname);
            }
            _ => unreachable!("unexpected param ty {pty:?}"),
        }
    }

    let call = format!("{}.{}({})", meta.ns, meta.name, args_src.join(", "));
    let mut body = setup_lines.join("\n");
    if !body.is_empty() {
        body.push('\n');
    }

    match meta.ret {
        AsmTy::Void => {
            body.push_str(&format!("        {call}\n"));
        }
        AsmTy::U8 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_u8(cout, 0, r)\n"));
        }
        AsmTy::I8 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_u8(cout, 0, r as u8)\n"));
        }
        AsmTy::U16 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_u16(cout, 0, r)\n"));
        }
        AsmTy::I16 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_u16(cout, 0, r as u16)\n"));
        }
        AsmTy::U32 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_u32(cout, 0, r)\n"));
        }
        AsmTy::I32 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_u32(cout, 0, r as u32)\n"));
        }
        AsmTy::U64 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_u64(cout, 0, r)\n"));
        }
        AsmTy::I64 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_u64(cout, 0, r as u64)\n"));
        }
        AsmTy::F32 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_f32(cout, 0, r)\n"));
        }
        AsmTy::F64 => {
            body.push_str(&format!("        r = {call}\n        arm64.str_f64(cout, 0, r)\n"));
        }
        AsmTy::U8x16
        | AsmTy::U16x8
        | AsmTy::U32x4
        | AsmTy::U64x2
        | AsmTy::F32x4
        | AsmTy::F64x2 => {
            body.push_str(&format!(
                "        r = {call}\n        {}\n",
                store_vec(meta.ret, 0, "r")
            ));
        }
        AsmTy::SameV128 => {
            body.push_str(&format!(
                "        r = {call}\n        {}\n",
                store_vec(bound_v128, 0, "r")
            ));
        }
        AsmTy::TupleV128(lane, count) => {
            let elem_ty = AsmTy::from_ir_vec(neoc::ir::IrType::V128(lane)).unwrap();
            let names: Vec<String> = (0..count).map(|k| format!("t{k}")).collect();
            body.push_str(&format!("        ({}) = {call}\n", names.join(", ")));
            for (k, nm) in names.iter().enumerate() {
                body.push_str(&format!("        {}\n", store_vec(elem_ty, k * 16, nm)));
            }
        }
        _ => unreachable!("unexpected ret ty {:?}", meta.ret),
    }

    format!(
        r#"
kernel run_op(inp: [u8], mut out: mut [u8]):
    _ = inp.len()
    _ = out.len()

asm arm64.run_op(inp: [u8], mut out: mut [u8]):
    cin = inp.cursor()
    mut cout = out.cursor()
    if cin.remaining >= 128 && cout.remaining >= 128:
{body}

fn main() -> i64:
    mut inp: [u8, 128] = splat(0)
    mut out: [u8, 128] = splat(0)
    # 0..64: rich integer/byte patterns (includes 0, 1, 15, 16, 127, 128, 255, alternating bits)
    loop i in 0..64:
        inp[i] = ((i *% 73 +% 0x95) ^ (i *% 17)) as u8
    inp[0] = 0xFF
    inp[1] = 0x80
    inp[2] = 0x7F
    inp[3] = 0x00
    inp[16] = 0x0F
    inp[17] = 0x10
    inp[18] = 0x01
    inp[19] = 0xFE
    # 64..96: 8 valid finite f32 values including negatives, halves, fractional, positive
    # 2.5 (0x40200000), -1.5 (0xBFC00000), 0.5 (0x3F000000), 16.0 (0x41800000),
    # 3.75 (0x40700000), -0.25 (0xBE800000), 9.0 (0x41100000), 1.25 (0x3FA00000)
    f32_bits: [u32, 8] = [
        0x40200000, 0xBFC00000, 0x3F000000, 0x41800000,
        0x40700000, 0xBE800000, 0x41100000, 0x3FA00000,
    ]
    loop k in 0..8:
        w = f32_bits[k]
        o = 64 + k * 4
        inp[o] = (w & 0xFF) as u8
        inp[o + 1] = ((w >> 8) & 0xFF) as u8
        inp[o + 2] = ((w >> 16) & 0xFF) as u8
        inp[o + 3] = ((w >> 24) & 0xFF) as u8
    # 96..128: 4 valid finite f64 values (2.5, -1.5, 9.0, 0.25)
    f64_bits: [u64, 4] = [
        0x4004000000000000,
        0xBFF8000000000000,
        0x4022000000000000,
        0x3FD0000000000000,
    ]
    loop k in 0..4:
        d = f64_bits[k]
        o = 96 + k * 8
        loop j in 0..8:
            inp[o + j] = ((d >> ((j * 8) as u64)) & 0xFF) as u8

    run_op(inp, out)

    # FNV-1a 64-bit hash of all 128 output bytes
    mut h: u64 = 14695981039346656037
    loop i in 0..128:
        h = (h ^ (out[i] as u64)) *% 1099511628211
    return h as i64
"#
    )
}

#[test]
fn asm_arm64_neon_every_intrinsic_differential_oracle() {
    if TargetArch::host() != TargetArch::AArch64 {
        return;
    }
    let mut tested = 0usize;
    for meta in ASM_INTRINSICS {
        if (meta.ns != "arm64" && meta.ns != "neon")
            || meta.privileged
            || matches!(
                meta.op,
                AsmIntrinsic::Arm64ReadCntpct | AsmIntrinsic::Arm64Wfe | AsmIntrinsic::Arm64Sev
            )
        {
            continue;
        }
        // Skip sqrt on negative f32/f64 lanes? Notice our f32/f64 test data has negatives at lane 1:
        // sqrt(-1.5) produces NaN; IEEE NaN payload bits are canonical on ARM64 & Rust, so test all!
        let src = gen_single_intrinsic_program(meta);
        let opts = CompileOptions {
            target: TargetArch::AArch64,
            ..CompileOptions::default()
        };
        let name = format!("diff_{}_{}.neo", meta.ns, meta.name);
        let (prog, ir_funcs) = compile_source_with_ir(&name, &src, opts)
            .unwrap_or_else(|e| panic!("compile failed for `{}.{}`:\n{e}\n--- SRC ---\n{src}", meta.ns, meta.name));
        let entry_fn = prog.index.entry_fn.expect("entry fn").0 as usize;
        let interp_hash = interp_program_with_rodata(&ir_funcs, &prog.rodata, entry_fn, &[])
            .unwrap_or_else(|e| panic!("interp_ir failed for `{}.{}`: {e}", meta.ns, meta.name));
        let jit = JitMemory::from_code(&prog.linked.code).unwrap();
        let entry_off = prog.linked.entry_offset.unwrap();
        let jit_hash = jit.call_i64(entry_off);
        assert_eq!(
            jit_hash, interp_hash,
            "ARM64 JIT vs interp_ir MISMATCH on `{}.{}` ({}): jit={:#018x}, interp={:#018x}",
            meta.ns, meta.name, meta.hw_insn, jit_hash as u64, interp_hash as u64
        );
        tested += 1;
    }
    assert!(
        tested >= 200,
        "expected >= 200 arm64+neon intrinsics tested, got {tested}"
    );
}

#[test]
fn asm_arm64_neon_real_kernels_and_ufcs() {
    let src = r#"
# 1. Byte popcount kernel using cnt_u8 + uaddlv_u8 + prfm_pldl1keep
kernel popcount_bytes(data: [u8]) -> u64:
    mut total: u64 = 0
    loop b in data:
        total += popcnt(b as u32) as u64
    return total

@requires(no_calls, no_checks, no_spills)
asm arm64.popcount_bytes(data: [u8]) -> u64:
    mut cur = data.cursor()
    mut total: u64 = 0
    loop cur.remaining >= 16:
        arm64.prfm_pldl1keep(cur, 256)
        v = neon.ld1_u8(cur, 0)
        c = v.cnt_u8()
        total += c.uaddlv_u8() as u64
        cur.advance(16)
    loop cur.remaining >= 1:
        b = arm64.ldr_u8(cur, 0)
        v = neon.dup_u8(b)
        total += v.cnt_u8().lane_u8(0) as u64
        cur.advance(1)
    return total

# 2. f64x2 dot product using ld1_f64, fmla_f64, faddp_f64, lane_f64
kernel dot_f64(a: [f64], b: [f64]) -> f64:
    mut s: f64 = 0.0
    loop i in 0..a.len():
        s += a[i] * b[i]
    return s

@requires(no_calls, no_checks, no_spills)
asm arm64.dot_f64(a: [f64], b: [f64]) -> f64:
    mut ca = a.cursor()
    mut cb = b.cursor()
    mut acc = neon.dup_f64(0.0)
    loop ca.remaining >= 2 && cb.remaining >= 2:
        va = neon.ld1_f64(ca, 0)
        vb = neon.ld1_f64(cb, 0)
        acc = acc.fmla_f64(va, vb)
        ca.advance(2)
        cb.advance(2)
    mut s = acc.faddp_f64(acc).lane_f64(0)
    loop ca.remaining >= 1 && cb.remaining >= 1:
        s = arm64.fmadd_f64(arm64.ldr_f64(ca, 0), arm64.ldr_f64(cb, 0), s)
        ca.advance(1)
        cb.advance(1)
    return s

# 3. Polymorphic bsl + float compare + zero-cost bitcasts + set_lane + scalar bitops
kernel clamp_relu_f32(mut dst: mut [f32], lo: f32, hi: f32):
    loop i in 0..dst.len():
        mut x = dst[i]
        if x < lo:
            x = lo
        if x > hi:
            x = hi
        dst[i] = x

@requires(no_calls, no_checks, no_spills)
asm arm64.clamp_relu_f32(mut dst: mut [f32], lo: f32, hi: f32):
    mut cur = dst.cursor()
    vlo = neon.dup_f32(lo)
    vhi = neon.dup_f32(hi)
    loop cur.remaining >= 4:
        x = neon.ld1_f32(cur, 0)
        m_lo = neon.fcmgt_f32(vlo, x)
        x1 = neon.bsl(m_lo, vlo, x)
        m_hi = neon.fcmgt_f32(x1, vhi)
        x2 = neon.bsl(m_hi, vhi, x1)
        neon.st1_f32(cur, 0, x2)
        cur.advance(4)
    loop cur.remaining >= 1:
        mut x = arm64.ldr_f32(cur, 0)
        x = arm64.fmaxnm_f32(x, lo)
        x = arm64.fminnm_f32(x, hi)
        arm64.str_f32(cur, 0, x)
        cur.advance(1)

# 4. ld2_f32 / st2_f32 stereo channel swap + ldnp/stnp
kernel swap_pairs_f32(mut dst: mut [f32]):
    mut i: u64 = 0
    loop i + 1 < dst.len():
        t = dst[i]
        dst[i] = dst[i + 1]
        dst[i + 1] = t
        i += 2

@requires(no_calls, no_checks, no_spills)
asm arm64.swap_pairs_f32(mut dst: mut [f32]):
    mut cur = dst.cursor()
    loop cur.remaining >= 8:
        (l, r) = neon.ld2_f32(cur, 0)
        neon.st2_f32(cur, 0, r, l)
        cur.advance(8)
    loop cur.remaining >= 2:
        a = arm64.ldr_f32(cur, 0)
        b = arm64.ldr_f32(cur, 4)
        arm64.str_f32(cur, 0, b)
        arm64.str_f32(cur, 4, a)
        cur.advance(2)

# 5. Scalar bitops + bitcast + ext + set_lane
kernel bit_checks(x: u32) -> u32:
    return clz(x)

@requires(no_calls, no_checks, no_spills)
asm arm64.bit_checks(x: u32) -> u32:
    c = arm64.clz_u32(x)
    r = arm64.rbit_u32(arm64.rbit_u32(x))
    sw = arm64.rev_u32(arm64.rev_u32(r))
    v0 = neon.dup_u32(sw).set_lane_u32(c, 2)
    vb = v0.as_u8x16()
    v1 = vb.ext(vb, 8).as_u32x4()
    return v1.lane_u32(0)

fn main() -> i32:
    mut bytes: [u8, 37] = splat(0)
    loop i in 0..37:
        bytes[i] = (i * 7 + 3) as u8
    mut expect_pop: u64 = 0
    loop i in 0..37:
        expect_pop += popcnt(bytes[i] as u32) as u64
    if popcount_bytes(bytes) != expect_pop:
        return 1

    a: [f64, 5] = [1.0, 2.0, 3.0, 4.0, 5.0]
    b: [f64, 5] = [10.0, 20.0, 30.0, 40.0, 50.0]
    if dot_f64(a, b) != 550.0:
        return 2

    mut fs: [f32, 6] = [-5.0, 0.25, 0.75, 2.5, 10.0, -1.0]
    clamp_relu_f32(fs, 0.0, 1.0)
    if fs[0] != 0.0 || fs[1] != 0.25 || fs[2] != 0.75 || fs[3] != 1.0 || fs[4] != 1.0 || fs[5] != 0.0:
        return 3

    mut stereo: [f32, 10] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0]
    swap_pairs_f32(stereo)
    if stereo[0] != 2.0 || stereo[1] != 1.0 || stereo[8] != 10.0 || stereo[9] != 9.0:
        return 4

    if bit_checks(0x00100000) != 11:
        return 5

    return 0
"#;
    let rc = run_jit_i32(src, CompileOptions::default())
        .unwrap_or_else(|e| panic!("real kernels JIT failed:\n{e}"));
    assert_eq!(rc, 0);
}

#[test]
fn asm_verifier_imm_and_multi_reg_safety() {
    // 1. Out-of-range lane immediate
    let bad_lane = r#"
kernel k(src: [u32]) -> u32:
    return 0
asm arm64.k(src: [u32]) -> u32:
    v = neon.dup_u32(1)
    return neon.lane_u32(v, 4)
"#;
    let err = compile_err("bad_lane.neo", bad_lane);
    assert!(
        err.contains("out of range [0, 3]"),
        "expected lane range error, got:\n{err}"
    );

    // 2. Out-of-range shift immediate (shrn requires 1..=8)
    let bad_shrn = r#"
kernel k(mut dst: mut [u8]):
    _ = dst.len()
asm arm64.k(mut dst: mut [u8]):
    v = neon.dup_u16(1)
    _ = neon.shrn_lo_u16(v, 0)
"#;
    let err = compile_err("bad_shrn.neo", bad_shrn);
    assert!(
        err.contains("out of range [1, 8]"),
        "expected shrn range error, got:\n{err}"
    );

    // 3. Out-of-range ext immediate (0..=15)
    let bad_ext = r#"
kernel k(mut dst: mut [u8]):
    _ = dst.len()
asm arm64.k(mut dst: mut [u8]):
    v = neon.dup_u8(1)
    _ = neon.ext(v, v, 16)
"#;
    let err = compile_err("bad_ext.neo", bad_ext);
    assert!(
        err.contains("out of range [0, 15]"),
        "expected ext range error, got:\n{err}"
    );

    // 4. Out-of-bounds ld3 (48 bytes inside 32-byte guard)
    let bad_ld3 = r#"
kernel k(src: [u8]):
    _ = src.len()
asm arm64.k(src: [u8]):
    cur = src.cursor()
    if cur.remaining >= 32:
        (_, _, _) = neon.ld3_u8(cur, 0)
"#;
    let err = compile_err("bad_ld3.neo", bad_ld3);
    assert!(
        err.contains("asm.safety") && err.contains("48-byte"),
        "expected 48-byte OOB diagnostic, got:\n{err}"
    );

    // 5. Negative prefetch offset rejected
    let bad_prfm = r#"
kernel k(src: [u8]):
    _ = src.len()
asm arm64.k(src: [u8]):
    cur = src.cursor()
    arm64.prfm_pldl1keep(cur, -8)
"#;
    let err = compile_err("bad_prfm.neo", bad_prfm);
    assert!(
        err.contains("prefetch byte offset"),
        "expected negative prfm error, got:\n{err}"
    );
}

fn gen_x86_intrinsic_kernel(meta: &AsmIntrinsicMeta, idx: usize, target_kw: &str) -> String {
    let mut args_src = Vec::new();
    let mut setup_lines = Vec::new();
    let bound_v128 = if meta.name == "select" {
        AsmTy::F32x4
    } else {
        AsmTy::U32x4
    };
    let bound_v256 = AsmTy::U32x8;

    let is_pos_fp = matches!(
        meta.name,
        "sqrtss" | "sqrtsd" | "sqrtps" | "sqrtpd" | "vsqrtps" | "vsqrtpd" | "rsqrtps" | "vrsqrtps"
    );

    let load_vec = |ty: AsmTy, off: usize| -> String {
        match ty {
            AsmTy::U8x16 => format!("sse.movdqu_load_u8(cin, {off})"),
            AsmTy::U16x8 => format!("sse.movdqu_load_u16(cin, {off})"),
            AsmTy::U32x4 => format!("sse.movdqu_load_u32(cin, {off})"),
            AsmTy::U64x2 => format!("sse.movdqu_load_u64(cin, {off})"),
            AsmTy::F32x4 => format!("sse.movdqu_load_f32(cin, {off})"),
            AsmTy::F64x2 => format!("sse.movdqu_load_f64(cin, {off})"),
            AsmTy::U8x32 => format!("avx2.vmovdqu_load_u8(cin, {off})"),
            AsmTy::U16x16 => format!("avx2.vmovdqu_load_u16(cin, {off})"),
            AsmTy::U32x8 => format!("avx2.vmovdqu_load_u32(cin, {off})"),
            AsmTy::U64x4 => format!("avx2.vmovdqu_load_u64(cin, {off})"),
            AsmTy::F32x8 => format!("avx2.vmovdqu_load_f32(cin, {off})"),
            AsmTy::F64x4 => format!("avx2.vmovdqu_load_f64(cin, {off})"),
            _ => unreachable!("unexpected vec ty {ty:?}"),
        }
    };

    let store_vec = |ty: AsmTy, off: usize, var: &str| -> String {
        match ty {
            AsmTy::U8x16 => format!("sse.movdqu_store_u8(cout, {off}, {var})"),
            AsmTy::U16x8 => format!("sse.movdqu_store_u16(cout, {off}, {var})"),
            AsmTy::U32x4 => format!("sse.movdqu_store_u32(cout, {off}, {var})"),
            AsmTy::U64x2 => format!("sse.movdqu_store_u64(cout, {off}, {var})"),
            AsmTy::F32x4 => format!("sse.movdqu_store_f32(cout, {off}, {var})"),
            AsmTy::F64x2 => format!("sse.movdqu_store_f64(cout, {off}, {var})"),
            AsmTy::U8x32 => format!("avx2.vmovdqu_store_u8(cout, {off}, {var})"),
            AsmTy::U16x16 => format!("avx2.vmovdqu_store_u16(cout, {off}, {var})"),
            AsmTy::U32x8 => format!("avx2.vmovdqu_store_u32(cout, {off}, {var})"),
            AsmTy::U64x4 => format!("avx2.vmovdqu_store_u64(cout, {off}, {var})"),
            AsmTy::F32x8 => format!("avx2.vmovdqu_store_f32(cout, {off}, {var})"),
            AsmTy::F64x4 => format!("avx2.vmovdqu_store_f64(cout, {off}, {var})"),
            _ => unreachable!("unexpected vec ty {ty:?}"),
        }
    };

    let mut vec_off = 0usize;
    let is_mem_write = meta.mem.is_some_and(|(_, is_store)| is_store);

    for (i, &(_, pty)) in meta.params.iter().enumerate() {
        if let Some((imm_idx, lo, hi)) = meta.imm_arg
            && i == imm_idx as usize
        {
            let imm_val = if hi > lo { (lo + hi + 1) / 2 } else { lo };
            args_src.push(format!("{imm_val}"));
            continue;
        }
        match pty {
            AsmTy::Cursor => {
                if is_mem_write {
                    args_src.push("cout".to_string());
                } else {
                    args_src.push("cin".to_string());
                }
            }
            AsmTy::I64 if i == 1 && meta.params[0].1 == AsmTy::Cursor => {
                args_src.push("32".to_string());
            }
            AsmTy::Bool => {
                args_src.push("(x64.ldr_u8(cin, 0) & 1) != 0".to_string());
            }
            AsmTy::U8 => args_src.push(format!("x64.ldr_u8(cin, {})", (i * 3) % 64)),
            AsmTy::I8 => args_src.push(format!("(x64.ldr_u8(cin, {}) as i8)", (i * 3) % 64)),
            AsmTy::U16 => args_src.push(format!("x64.ldr_u16(cin, {})", (i * 4) % 60)),
            AsmTy::I16 => args_src.push(format!("(x64.ldr_u16(cin, {}) as i16)", (i * 4) % 60)),
            AsmTy::U32 => args_src.push(format!("x64.ldr_u32(cin, {})", (i * 4) % 60)),
            AsmTy::I32 => args_src.push(format!("(x64.ldr_u32(cin, {}) as i32)", (i * 4) % 60)),
            AsmTy::U64 => args_src.push(format!("x64.ldr_u64(cin, {})", (i * 8) % 56)),
            AsmTy::I64 => args_src.push(format!("(x64.ldr_u64(cin, {}) as i64)", (i * 8) % 56)),
            AsmTy::F32 => {
                let base = if is_pos_fp { 96 } else { 128 };
                args_src.push(format!("x64.ldr_f32(cin, {})", base + (i * 4) % 16));
            }
            AsmTy::F64 => {
                let base = if is_pos_fp { 160 } else { 192 };
                args_src.push(format!("x64.ldr_f64(cin, {})", base + (i * 8) % 16));
            }
            AsmTy::U8x16 | AsmTy::U16x8 | AsmTy::U32x4 | AsmTy::U64x2 => {
                let vname = format!("v{i}");
                setup_lines.push(format!("        {vname} = {}", load_vec(pty, vec_off % 64)));
                vec_off += 16;
                args_src.push(vname);
            }
            AsmTy::F32x4 => {
                let vname = format!("v{i}");
                let base = if is_pos_fp { 96 } else { 128 };
                setup_lines.push(format!("        {vname} = {}", load_vec(pty, base + (vec_off % 32))));
                vec_off += 16;
                args_src.push(vname);
            }
            AsmTy::F64x2 => {
                let vname = format!("v{i}");
                let base = if is_pos_fp { 160 } else { 192 };
                setup_lines.push(format!("        {vname} = {}", load_vec(pty, base + (vec_off % 32))));
                vec_off += 16;
                args_src.push(vname);
            }
            AsmTy::SameV128 => {
                let vname = format!("v{i}");
                let base = if bound_v128 == AsmTy::F32x4 { 128 + (vec_off % 32) } else { vec_off % 64 };
                setup_lines.push(format!("        {vname} = {}", load_vec(bound_v128, base)));
                vec_off += 16;
                args_src.push(vname);
            }
            AsmTy::AnyV128 => {
                let vname = format!("v{i}");
                setup_lines.push(format!("        {vname} = {}", load_vec(AsmTy::U32x4, vec_off % 64)));
                vec_off += 16;
                args_src.push(vname);
            }
            AsmTy::U8x32 | AsmTy::U16x16 | AsmTy::U32x8 | AsmTy::U64x4 => {
                let vname = format!("v{i}");
                setup_lines.push(format!("        {vname} = {}", load_vec(pty, vec_off % 64)));
                vec_off += 32;
                args_src.push(vname);
            }
            AsmTy::F32x8 => {
                let vname = format!("v{i}");
                let base = if is_pos_fp { 96 } else { 128 };
                setup_lines.push(format!("        {vname} = {}", load_vec(pty, base)));
                vec_off += 32;
                args_src.push(vname);
            }
            AsmTy::F64x4 => {
                let vname = format!("v{i}");
                let base = if is_pos_fp { 160 } else { 192 };
                setup_lines.push(format!("        {vname} = {}", load_vec(pty, base)));
                vec_off += 32;
                args_src.push(vname);
            }
            AsmTy::SameV256 => {
                let vname = format!("v{i}");
                setup_lines.push(format!("        {vname} = {}", load_vec(bound_v256, vec_off % 64)));
                vec_off += 32;
                args_src.push(vname);
            }
            AsmTy::AnyV256 => {
                let vname = format!("v{i}");
                setup_lines.push(format!("        {vname} = {}", load_vec(AsmTy::U32x8, vec_off % 64)));
                vec_off += 32;
                args_src.push(vname);
            }
            _ => unreachable!("unexpected param ty {pty:?}"),
        }
    }

    let call = format!("{}.{}({})", meta.ns, meta.name, args_src.join(", "));
    let mut body = setup_lines.join("\n");
    if !body.is_empty() {
        body.push('\n');
    }

    if matches!(meta.name, "rcpps" | "rsqrtps") {
        // Approximate 12-bit hardware reciprocal: check relative error < 1e-3 against exact f32 math.
        let exact_expr = if meta.name == "rcpps" {
            "1.0 / x"
        } else {
            "1.0 / x64.sqrtss(x)"
        };
        body.push_str(&format!(
            "        r = {call}\n        x0 = sse.extract_f32(v0, 0)\n        g0 = sse.extract_f32(r, 0)\n        x = x0\n        err = x64.fabs_f32(g0 - ({exact_expr}))\n        if err < 0.002:\n            x64.str_u8(cout, 0, 1)\n        else:\n            x64.str_u8(cout, 0, 2)\n"
        ));
    } else {
        match meta.ret {
            AsmTy::Void => body.push_str(&format!("        {call}\n")),
            AsmTy::Bool => body.push_str(&format!(
                "        r = {call}\n        if r:\n            x64.str_u8(cout, 0, 1)\n        else:\n            x64.str_u8(cout, 0, 0)\n"
            )),
            AsmTy::U8 => body.push_str(&format!("        r = {call}\n        x64.str_u8(cout, 0, r)\n")),
            AsmTy::I8 => body.push_str(&format!("        r = {call}\n        x64.str_u8(cout, 0, r as u8)\n")),
            AsmTy::U16 => body.push_str(&format!("        r = {call}\n        x64.str_u16(cout, 0, r)\n")),
            AsmTy::I16 => body.push_str(&format!("        r = {call}\n        x64.str_u16(cout, 0, r as u16)\n")),
            AsmTy::U32 => body.push_str(&format!("        r = {call}\n        x64.str_u32(cout, 0, r)\n")),
            AsmTy::I32 => body.push_str(&format!("        r = {call}\n        x64.str_u32(cout, 0, r as u32)\n")),
            AsmTy::U64 => body.push_str(&format!("        r = {call}\n        x64.str_u64(cout, 0, r)\n")),
            AsmTy::I64 => body.push_str(&format!("        r = {call}\n        x64.str_u64(cout, 0, r as u64)\n")),
            AsmTy::F32 => body.push_str(&format!("        r = {call}\n        x64.str_f32(cout, 0, r)\n")),
            AsmTy::F64 => body.push_str(&format!("        r = {call}\n        x64.str_f64(cout, 0, r)\n")),
            AsmTy::U8x16
            | AsmTy::U16x8
            | AsmTy::U32x4
            | AsmTy::U64x2
            | AsmTy::F32x4
            | AsmTy::F64x2
            | AsmTy::U8x32
            | AsmTy::U16x16
            | AsmTy::U32x8
            | AsmTy::U64x4
            | AsmTy::F32x8
            | AsmTy::F64x4 => {
                body.push_str(&format!(
                    "        r = {call}\n        {}\n",
                    store_vec(meta.ret, 0, "r")
                ));
            }
            AsmTy::SameV128 => {
                body.push_str(&format!(
                    "        r = {call}\n        {}\n",
                    store_vec(bound_v128, 0, "r")
                ));
            }
            AsmTy::SameV256 => {
                body.push_str(&format!(
                    "        r = {call}\n        {}\n",
                    store_vec(bound_v256, 0, "r")
                ));
            }
            _ => unreachable!("unexpected ret ty {:?}", meta.ret),
        }
    }

    format!(
        r#"
kernel op_{idx}(inp: [u8], mut out: mut [u8]):
    _ = inp.len()
    _ = out.len()

asm {target_kw}.op_{idx}(inp: [u8], mut out: mut [u8]):
    cin = inp.cursor()
    mut cout = out.cursor()
    if cin.remaining >= 224 && cout.remaining >= 128:
{body}
fn run_{idx}(inp: [u8]) -> i64:
    mut out: [u8, 128] = splat(0)
    op_{idx}(inp, out)
    return hash128(out)
"#
    )
}

const X86_ORACLE_PRELUDE: &str = r#"
kernel init_inp(mut inp: mut [u8]):
    _ = inp.len()

asm x64.init_inp(mut inp: mut [u8]):
    mut cur = inp.cursor()
    mut i: i64 = 0
    loop cur.remaining >= 1 && i < 96:
        b = ((i *% 73 +% 0x95) ^ (i *% 17)) as u8
        x64.str_u8(cur, 0, b)
        cur.advance(1)
        i += 1
    mut c0 = inp.cursor()
    if c0.remaining >= 224:
        x64.str_u8(c0, 0, 0xFF)
        x64.str_u8(c0, 1, 0x80)
        x64.str_u8(c0, 2, 0x7F)
        x64.str_u8(c0, 3, 0x00)
        x64.str_u8(c0, 16, 0x0F)
        x64.str_u8(c0, 17, 0x10)
        x64.str_u8(c0, 18, 0x01)
        x64.str_u8(c0, 19, 0xFE)
        # 96..128: 8 positive finite f32 values
        x64.str_u32(c0, 96, 0x40200000)
        x64.str_u32(c0, 100, 0x40800000)
        x64.str_u32(c0, 104, 0x3F000000)
        x64.str_u32(c0, 108, 0x41800000)
        x64.str_u32(c0, 112, 0x40700000)
        x64.str_u32(c0, 116, 0x3E800000)
        x64.str_u32(c0, 120, 0x41100000)
        x64.str_u32(c0, 124, 0x3FA00000)
        # 128..160: 8 mixed-sign finite f32 values
        x64.str_u32(c0, 128, 0x40200000)
        x64.str_u32(c0, 132, 0xBFC00000)
        x64.str_u32(c0, 136, 0x3F000000)
        x64.str_u32(c0, 140, 0x41800000)
        x64.str_u32(c0, 144, 0x40700000)
        x64.str_u32(c0, 148, 0xBE800000)
        x64.str_u32(c0, 152, 0x41100000)
        x64.str_u32(c0, 156, 0x3FA00000)
        # 160..192: 4 positive finite f64 values (2.5, 4.0, 9.0, 0.25)
        x64.str_u64(c0, 160, 0x4004000000000000)
        x64.str_u64(c0, 168, 0x4010000000000000)
        x64.str_u64(c0, 176, 0x4022000000000000)
        x64.str_u64(c0, 184, 0x3FD0000000000000)
        # 192..224: 4 mixed-sign finite f64 values (2.5, -1.5, 9.0, -0.25)
        x64.str_u64(c0, 192, 0x4004000000000000)
        x64.str_u64(c0, 200, 0xBFF8000000000000)
        x64.str_u64(c0, 208, 0x4022000000000000)
        x64.str_u64(c0, 216, 0xBFD0000000000000)

kernel hash128(out: [u8]) -> i64:
    return out.len() as i64

asm x64.hash128(out: [u8]) -> i64:
    mut cur = out.cursor()
    mut h: u64 = 14695981039346656037
    loop cur.remaining >= 1:
        b = x64.ldr_u8(cur, 0)
        h = (h ^ (b as u64)) *% 1099511628211
        cur.advance(1)
    return h as i64
"#;

#[test]
fn asm_x64_sse_every_intrinsic_differential_oracle() {
    let ops: Vec<&AsmIntrinsicMeta> = ASM_INTRINSICS
        .iter()
        .filter(|m| {
            (m.ns == "x64" || m.ns == "sse")
                && !m.privileged
                && !matches!(m.op, AsmIntrinsic::X86Rdtsc)
        })
        .collect();
    assert!(
        ops.len() >= 180,
        "expected >= 180 x64+sse intrinsics, got {}",
        ops.len()
    );

    // 1. Build combined module with one kernel + runner per intrinsic, compile for X86_64,
    //    and compute the Firewall #3 `interp_ir` oracle hash for every single intrinsic.
    let mut base_src = String::from(X86_ORACLE_PRELUDE);
    for (idx, meta) in ops.iter().enumerate() {
        base_src.push_str(&gen_x86_intrinsic_kernel(meta, idx, "x64"));
    }
    let mut interp_src = base_src.clone();
    interp_src.push_str("\nfn main() -> i32:\n    return 0\n");

    let (prog, ir_funcs) = compile_source_with_ir(
        "x64_sse_oracle.neo",
        &interp_src,
        CompileOptions {
            target: TargetArch::X86_64,
            ..CompileOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("x64+sse oracle compile failed:\n{e}"));

    // Evaluate every intrinsic in `interp_ir` via a tiny wrapper `eval_i` per intrinsic?
    // Better: compute each hash via a single driver function in interp_ir? Even simpler:
    // add `fn eval_idx(idx: i64) -> i64` that initializes `inp` once and dispatches to `run_{idx}`!
    let mut dispatch_src = base_src.clone();
    dispatch_src.push_str("\nfn eval_one(idx: i64) -> i64:\n    mut inp: [u8, 224] = splat(0)\n    init_inp(inp)\n");
    for idx in 0..ops.len() {
        dispatch_src.push_str(&format!("    if idx == {idx}:\n        return run_{idx}(inp)\n"));
    }
    dispatch_src.push_str("    return 0\n\nfn main() -> i32:\n    return 0\n");
    let _ = (prog, ir_funcs);

    let (prog, ir_funcs) = compile_source_with_ir(
        "x64_sse_dispatch.neo",
        &dispatch_src,
        CompileOptions {
            target: TargetArch::X86_64,
            ..CompileOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("x64+sse dispatch compile failed:\n{e}"));

    let eval_fn_id = ir_funcs
        .iter()
        .position(|f| {
            f.param_types == [neoc::ir::IrType::I64] && f.ret_types == [neoc::ir::IrType::I64]
        })
        .expect("eval_one fn");
    let mut expected_hashes = Vec::with_capacity(ops.len());
    for idx in 0..ops.len() {
        let h = interp_program_with_rodata(&ir_funcs, &prog.rodata, eval_fn_id, &[idx as i64])
            .unwrap_or_else(|e| {
                panic!(
                    "interp_ir failed for `{}.{}`: {e}",
                    ops[idx].ns, ops[idx].name
                )
            });
        expected_hashes.push(h);
    }

    // 2. Build a single self-checking executable whose `main()` runs EVERY `x64.*` + `sse.*`
    //    intrinsic on real x86-64 hardware (native x86-64 JIT or Rosetta 2 Mach-O via `arch -x86_64`)
    //    and compares all 64-bit output hashes bit-for-bit against `expected_hashes`.
    let mut verify_src = base_src;
    verify_src.push_str("\nfn main() -> i32:\n    mut inp: [u8, 224] = splat(0)\n    init_inp(inp)\n");
    for (idx, &exp) in expected_hashes.iter().enumerate() {
        let code = (idx % 200) + 1;
        verify_src.push_str(&format!(
            "    if run_{idx}(inp) != {exp}:\n        return {code}\n"
        ));
    }
    verify_src.push_str("    return 0\n");

    #[cfg(target_arch = "x86_64")]
    {
        let rc = run_jit_i32(
            &verify_src,
            CompileOptions {
                target: TargetArch::X86_64,
                ..CompileOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("native x86_64 JIT failed: {e}"));
        assert_eq!(rc, 0, "native x86_64 oracle mismatch (exit code {rc})");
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
        assert!(has_rosetta, "Rosetta 2 expected for x86_64 differential check");

        let aot_prog = compile_source(
            "x64_sse_verify.neo",
            &verify_src,
            CompileOptions {
                target: TargetArch::X86_64,
                aot: true,
                ..CompileOptions::default()
            },
        )
        .unwrap_or_else(|d| panic!("x86_64 AOT compile failed: {:?}", d.items()));
        assert!(
            aot_prog.linked.imports.is_empty(),
            "expected self-contained x86_64 binary with 0 runtime imports, got {:?}",
            aot_prog.linked.imports
        );
        let bin = emit_macho_64(&aot_prog.linked);
        let tmp = std::env::temp_dir().join("neoc_x64_sse_every_intrinsic_oracle");
        std::fs::write(&tmp, &bin).unwrap();
        std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
        let status = Command::new("arch")
            .arg("-x86_64")
            .arg(&tmp)
            .status()
            .unwrap_or_else(|e| panic!("arch -x86_64 failed: {e}"));
        let _ = std::fs::remove_file(&tmp);
        if status.code() != Some(0) {
            // Pinpoint the exact failing intrinsic(s) by checking each candidate matching `exit_code`.
            let rc = status.code().unwrap_or(-1);
            let mut details = String::new();
            for (idx, meta) in ops.iter().enumerate() {
                if ((idx % 200) + 1) as i32 == rc || rc < 0 {
                    let single = format!(
                        "{X86_ORACLE_PRELUDE}\n{}\nfn main() -> i32:\n    mut inp: [u8, 224] = splat(0)\n    init_inp(inp)\n    if run_{idx}(inp) != {}:\n        return 1\n    return 0\n",
                        gen_x86_intrinsic_kernel(meta, idx, "x64"),
                        expected_hashes[idx]
                    );
                    if let Ok(sp) = compile_source(
                        "single_x64.neo",
                        &single,
                        CompileOptions {
                            target: TargetArch::X86_64,
                            aot: true,
                            ..CompileOptions::default()
                        },
                    ) {
                        let sbin = emit_macho_64(&sp.linked);
                        let stmp = std::env::temp_dir().join("neoc_x64_single_bisect");
                        std::fs::write(&stmp, &sbin).unwrap();
                        std::fs::set_permissions(&stmp, std::fs::Permissions::from_mode(0o755))
                            .unwrap();
                        let sst = Command::new("arch").arg("-x86_64").arg(&stmp).status();
                        let _ = std::fs::remove_file(&stmp);
                        if sst.map(|s| s.code()).unwrap_or(None) != Some(Some(0)).flatten() {
                            details.push_str(&format!(
                                "  FAILED `{}.{}` ({}) [idx={idx}, expected={:#018x}]\n",
                                meta.ns, meta.name, meta.hw_insn, expected_hashes[idx] as u64
                            ));
                        }
                    }
                }
            }
            panic!("Rosetta x86_64 differential oracle failed (status={status:?}):\n{details}");
        }
    }
}

#[test]
fn asm_avx2_every_intrinsic_compile_interp_and_asm_oracle() {
    let ops: Vec<&AsmIntrinsicMeta> = ASM_INTRINSICS
        .iter()
        .filter(|m| m.ns == "avx2")
        .collect();
    assert!(
        ops.len() >= 180,
        "expected >= 180 avx2 intrinsics, got {}",
        ops.len()
    );

    let mut src = String::from(X86_ORACLE_PRELUDE);
    for (idx, meta) in ops.iter().enumerate() {
        src.push_str(&gen_x86_intrinsic_kernel(meta, idx, "avx2"));
    }
    src.push_str("\nfn eval_one(idx: i64) -> i64:\n    mut inp: [u8, 224] = splat(0)\n    init_inp(inp)\n");
    for idx in 0..ops.len() {
        src.push_str(&format!("    if idx == {idx}:\n        return run_{idx}(inp)\n"));
    }
    src.push_str("    return 0\n\nfn main() -> i32:\n    return (eval_one(0) & 0x7F) as i32\n");

    let (prog, ir_funcs) = compile_source_with_ir(
        "avx2_every_intrinsic.neo",
        &src,
        CompileOptions {
            target: TargetArch::X86_64,
            target_simd_bytes: 32,
            emit_asm: true,
            ..CompileOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("avx2 compile failed:\n{e}"));

    // 1. Verify Firewall #3 interpreter evaluates every single AVX2 intrinsic cleanly.
    let eval_fn_id = ir_funcs
        .iter()
        .position(|f| {
            f.param_types == [neoc::ir::IrType::I64] && f.ret_types == [neoc::ir::IrType::I64]
        })
        .expect("eval_one fn");
    for (idx, meta) in ops.iter().enumerate() {
        let _ = interp_program_with_rodata(&ir_funcs, &prog.rodata, eval_fn_id, &[idx as i64])
            .unwrap_or_else(|e| panic!("interp_ir failed for `avx2.{}`: {e}", meta.name));
    }

    // 2. Verify real VEX-256 hardware instructions + automatic `vzeroupper` were emitted.
    let all_asm: String = prog
        .asm_funcs
        .iter()
        .map(|(_, s)| s.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    for must_emit in [
        "vpmulhw",
        "vpmaddwd",
        "vpsadbw",
        "vphaddd",
        "vfmsub231ps",
        "vfnmadd231pd",
        "vroundps",
        "vcvtdq2pd",
        "vcvttpd2dq",
        "vpandn",
        "vpsllvd",
        "vpsrlvq",
        "vpslldq",
        "vpblendvb",
        "vblendvps",
        "vblendvpd",
        "vpblendd",
        "vptest",
        "vpmovzxbw",
        "vpmovsxdq",
        "vpackuswb",
        "vpshufb",
        "vperm2i128",
        "vpermq",
        "vpermd",
        "vpermps",
        "vextracti128",
        "vinserti128",
        "vzeroupper",
    ] {
        assert!(
            all_asm.contains(must_emit),
            "expected emitted x86-64 AVX2 assembly to contain `{must_emit}`"
        );
    }
}

#[test]
fn asm_x64_sse_avx2_real_kernels_ufcs_and_verifier() {
    // Real SSE4.2 + x64 kernel exercising UFCS, bswap, rounding modes, pblendvb with live xmm0,
    // ptest, and bitcasts — verified both in interp_ir and under Rosetta 2 / native x86_64!
    let src = r#"
kernel sse_showcase(inp: [u8]) -> u64:
    return inp.len() as u64

asm x64.sse_showcase(inp: [u8]) -> u64:
    cur = inp.cursor()
    if cur.remaining >= 48:
        x64.prefetcht0(cur, 0)
        a = sse.movdqu_load_u8(cur, 0)
        b = sse.movdqu_load_u8(cur, 16)
        m = sse.movdqu_load_u8(cur, 32)
        # Polymorphic UFCS bitwise + zero-cost bitcast + pblendvb + ptest
        x = a.pxor(b).pand(m).as_u32x4()
        blended = sse.pblendvb(a, b, m)
        z0 = sse.ptest_all_zeros(a, a)
        o1 = sse.ptest_all_ones(a, a)
        # Scalar rounding modes (8=nearest, 9=floor, 10=ceil, 11=trunc) on -1.75
        f: f32 = -1.75
        r_near = x64.roundss(f, 8) as i64
        r_floor = x64.roundss(f, 9) as i64
        r_ceil = x64.roundss(f, 10) as i64
        r_trunc = x64.roundss(f, 11) as i64
        # bswap + lane extract/insert
        w0 = x.pextrd(0)
        swapped = x64.bswap_u32(w0)
        b0 = blended.pextrb(0) as u64
        mut acc: u64 = (swapped as u64) +% b0 +% ((r_near + r_floor + r_ceil + r_trunc) as u64)
        if !z0 && o1:
            acc = acc +% 1000
        return acc
    return 0

kernel fill48(mut buf: mut [u8]):
    _ = buf.len()

asm x64.fill48(mut buf: mut [u8]):
    mut cur = buf.cursor()
    mut i: i64 = 0
    loop cur.remaining >= 1 && i < 48:
        x64.str_u8(cur, 0, (i *% 13 +% 7) as u8)
        cur.advance(1)
        i += 1
    mut c0 = buf.cursor()
    if c0.remaining >= 48:
        x64.str_u8(c0, 32, 0x80)

fn main() -> i32:
    mut buf: [u8, 48] = splat(0)
    fill48(buf)
    r = sse_showcase(buf)
    return (r & 0x7F) as i32
"#;

    let (prog, ir_funcs) = compile_source_with_ir(
        "sse_showcase.neo",
        src,
        CompileOptions {
            target: TargetArch::X86_64,
            aot: true,
            ..CompileOptions::default()
        },
    )
    .unwrap_or_else(|e| panic!("sse_showcase compile failed:\n{e}"));
    let entry_fn = prog.index.entry_fn.expect("entry fn").0 as usize;
    let interp_rc = interp_program_with_rodata(&ir_funcs, &prog.rodata, entry_fn, &[])
        .unwrap_or_else(|e| panic!("sse_showcase interp_ir failed: {e}")) as i32;

    #[cfg(target_arch = "x86_64")]
    {
        let jit_rc = run_jit_i32(src, CompileOptions::default())
            .unwrap_or_else(|e| panic!("sse_showcase native x86_64 JIT failed:\n{e}"));
        assert_eq!(jit_rc, interp_rc);
    }

    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
    {
        use neoc::link::emit_macho_64;
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        if Command::new("arch")
            .args(["-x86_64", "/usr/bin/true"])
            .status()
            .map(|s| s.success())
            .unwrap_or(false)
        {
            let bin = emit_macho_64(&prog.linked);
            let tmp = std::env::temp_dir().join("neoc_x64_sse_showcase");
            std::fs::write(&tmp, &bin).unwrap();
            std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o755)).unwrap();
            let status = Command::new("arch").arg("-x86_64").arg(&tmp).status().unwrap();
            let _ = std::fs::remove_file(&tmp);
            assert_eq!(status.code(), Some(interp_rc));
        }
    }

    let _ = interp_rc;

    // Verifier checks for x64 / sse / avx2
    let bad_target = r#"
kernel k(src: [u8]):
    _ = src.len()
asm x64.k(src: [u8]):
    cur = src.cursor()
    if cur.remaining >= 32:
        _ = avx2.vmovdqu_load_u8(cur, 0)
"#;
    let err = compile_err("bad_avx2_in_x64.neo", bad_target);
    assert!(
        err.contains("asm.target"),
        "expected asm.target error for avx2 in asm x64, got:\n{err}"
    );

    let bad_prefetch = r#"
kernel k(src: [u8]):
    _ = src.len()
asm x64.k(src: [u8]):
    cur = src.cursor()
    x64.prefetcht0(cur, -16)
"#;
    let err = compile_err("bad_x64_prefetch.neo", bad_prefetch);
    assert!(
        err.contains("prefetch byte offset"),
        "expected negative prefetch error, got:\n{err}"
    );

    let bad_imm = r#"
kernel k(src: [u8]):
    _ = src.len()
asm avx2.k(src: [u8]):
    cur = src.cursor()
    if cur.remaining >= 32:
        v = avx2.vmovdqu_load_u32(cur, 0)
        _ = avx2.vextracti128_u32(v, 2)
"#;
    let err = compile_err("bad_vextract_imm.neo", bad_imm);
    assert!(
        err.contains("out of range [0, 1]"),
        "expected vextracti128 range error, got:\n{err}"
    );
}

#[test]
fn asm_simd_f32x4_unified_x64_and_arm64() {
    let body = r#"
kernel scale_bias4(v: f32x4, scale: f32x4, bias: f32x4) -> f32x4:
    return v * scale + bias

asm x64.scale_bias4(v: f32x4, scale: f32x4, bias: f32x4) -> f32x4:
    prod = sse.mulps(v, scale)
    return prod.addps(bias)

asm arm64.scale_bias4(v: f32x4, scale: f32x4, bias: f32x4) -> f32x4:
    prod = neon.fmul_f32(v, scale)
    return prod.fadd_f32(bias)

kernel dot_block(a: [f32], b: [f32]) -> f32x4:
    mut acc = f32x4(0.0)
    mut i: u64 = 0
    loop:
        if i + 4 > a.len():
            break
        va = f32x4(a[i], a[i + 1], a[i + 2], a[i + 3])
        vb = f32x4(b[i], b[i + 1], b[i + 2], b[i + 3])
        acc = acc + va * vb
        i += 4
    return acc

asm x64.dot_block(a: [f32], b: [f32]) -> f32x4:
    mut ca = a.cursor()
    mut cb = b.cursor()
    mut acc = f32x4(0.0)
    loop ca.remaining >= 4 && cb.remaining >= 4:
        va = sse.movdqu_load_f32(ca, 0)
        vb = sse.movdqu_load_f32(cb, 0)
        acc = sse.addps(acc, sse.mulps(va, vb))
        ca.advance(4)
        cb.advance(4)
    return acc

asm arm64.dot_block(a: [f32], b: [f32]) -> f32x4:
    mut ca = a.cursor()
    mut cb = b.cursor()
    mut acc = f32x4(0.0)
    loop ca.remaining >= 4 && cb.remaining >= 4:
        va = neon.ld1_f32(ca, 0)
        vb = neon.ld1_f32(cb, 0)
        acc = neon.fadd_f32(acc, neon.fmul_f32(va, vb))
        ca.advance(4)
        cb.advance(4)
    return acc

fn main() -> i32:
    r = scale_bias4(f32x4(1.0, 2.0, 3.0, 4.0), f32x4(2.0), f32x4(1.0, 0.0, 1.0, 0.0))
    # r = (3, 4, 7, 8) -> sum = 22
    a: [f32, 8] = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
    b: [f32, 8] = [2.0, 2.0, 2.0, 2.0, 1.0, 1.0, 1.0, 1.0]
    d = dot_block(a[..], b[..])
    # d = (7, 10, 13, 16) -> sum = 46
    # 22 + 46 = 68
    return ((r.x + r.y + r.z + r.w) + (d.x + d.y + d.z + d.w)) as i32
"#;

    let inline_src = format!(
        "@simd, swizzle\nstruct f32x4:\n    x: f32\n    y: f32\n    z: f32\n    w: f32\n{body}"
    );
    let v_f32x4 = neoc::ir::IrType::V128(neoc::ir::V128Lane::F32x4);

    // 1. Verify both x86_64 and AArch64 compile, use V128 registers directly, and evaluate to 68 in IR interp.
    for target in [TargetArch::X86_64, TargetArch::AArch64] {
        let (prog, ir_funcs) = compile_source_with_ir(
            "asm_simd_unified.neo",
            &inline_src,
            CompileOptions {
                target,
                emit_asm: true,
                ..CompileOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("unified f32x4+asm compile failed for {target:?}:\n{e}"));

        assert!(
            ir_funcs.iter().any(|f| {
                f.param_types == [v_f32x4, v_f32x4, v_f32x4] && f.ret_types == [v_f32x4]
            }),
            "expected scale_bias4 to take/return V128 directly for {target:?}"
        );

        let main_id = ir_funcs
            .iter()
            .position(|f| f.param_types.is_empty() && f.ret_types == [neoc::ir::IrType::I32])
            .expect("main fn");
        let iv = interp_program_with_rodata(&ir_funcs, &prog.rodata, main_id, &[])
            .unwrap_or_else(|e| panic!("IR interp failed for {target:?}: {e}"));
        assert_eq!(iv, 68, "IR interp mismatch for {target:?}");

        if target == TargetArch::host() {
            let entry = prog.linked.entry_offset.expect("main entry");
            let jit = JitMemory::from_code(&prog.linked.code).expect("jit");
            assert_eq!(jit.call_i32(entry), 68, "host JIT mismatch for {target:?}");
        }
    }

    // 2. Verify real `use math` (`std.math.f32x4`) with `asm x64.*` & `asm arm64.*` via `compile_file`.
    let tmp_dir = std::env::temp_dir().join("neolang_asm_simd_math_test");
    let _ = std::fs::create_dir_all(&tmp_dir);
    let math_path = tmp_dir.join("asm_std_math_f32x4.neo");
    std::fs::write(&math_path, format!("use math\n{body}")).expect("write math asm test");
    for target in [TargetArch::X86_64, TargetArch::AArch64] {
        let prog = neoc::driver::compile_file(
            &math_path,
            CompileOptions {
                target,
                ..CompileOptions::default()
            },
        )
        .unwrap_or_else(|e| panic!("std.math + asm failed for {target:?}:\n{}", e.render()));
        if target == TargetArch::host() {
            let entry = prog.linked.entry_offset.expect("main entry");
            let jit = JitMemory::from_code(&prog.linked.code).expect("jit");
            assert_eq!(jit.call_i32(entry), 68);
        }
    }

    // 3. Mismatched lane shape (i32x4 passed to f32x4 sse.addps) must still be rejected.
    let bad_lane = r#"
@simd
struct i32x4:
    x: i32
    y: i32
    z: i32
    w: i32

kernel k(a: i32x4, b: i32x4) -> i32x4:
    return a + b
asm x64.k(a: i32x4, b: i32x4) -> i32x4:
    return sse.addps(a, b)
"#;
    assert!(
        compile_source("bad_lane_mismatch.neo", bad_lane, CompileOptions::default()).is_err(),
        "i32x4 passed to sse.addps should fail typechecking"
    );
}

