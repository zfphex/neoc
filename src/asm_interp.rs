//! Reference interpreter oracle for `Op::AsmOp` (Firewall #3: `interp_ir`).
//!
//! Keeps target-specific intrinsic semantics isolated from `src/ir.rs` so adding new
//! ARM64/NEON or x86-64 intrinsics never bloats the core IR interpreter and every
//! encoding can be differentially verified against compiled machine code.

use crate::asm_verify::AsmIntrinsic;
use crate::ir::ValueId;

#[inline]
pub fn v128_to_bytes(v: [u32; 8]) -> [u8; 16] {
    let mut b = [0u8; 16];
    for k in 0..4 {
        b[k * 4..k * 4 + 4].copy_from_slice(&v[k].to_le_bytes());
    }
    b
}

#[inline]
pub fn bytes_to_v128(b: [u8; 16]) -> [u32; 8] {
    let mut v = [0u32; 8];
    for k in 0..4 {
        v[k] = u32::from_le_bytes([b[k * 4], b[k * 4 + 1], b[k * 4 + 2], b[k * 4 + 3]]);
    }
    v
}

#[inline]
pub fn v256_to_bytes(v: [u32; 8]) -> [u8; 32] {
    let mut b = [0u8; 32];
    for k in 0..8 {
        b[k * 4..k * 4 + 4].copy_from_slice(&v[k].to_le_bytes());
    }
    b
}

#[inline]
pub fn bytes_to_v256(b: [u8; 32]) -> [u32; 8] {
    let mut v = [0u32; 8];
    for k in 0..8 {
        v[k] = u32::from_le_bytes([b[k * 4], b[k * 4 + 1], b[k * 4 + 2], b[k * 4 + 3]]);
    }
    v
}

#[inline]
pub fn v128_to_u16x8(v: [u32; 8]) -> [u16; 8] {
    let mut out = [0u16; 8];
    for k in 0..4 {
        out[k * 2] = (v[k] & 0xFFFF) as u16;
        out[k * 2 + 1] = (v[k] >> 16) as u16;
    }
    out
}

#[inline]
pub fn u16x8_to_v128(h: [u16; 8]) -> [u32; 8] {
    let mut v = [0u32; 8];
    for k in 0..4 {
        v[k] = (h[k * 2] as u32) | ((h[k * 2 + 1] as u32) << 16);
    }
    v
}

#[inline]
pub fn v128_to_u32x4(v: [u32; 8]) -> [u32; 4] {
    [v[0], v[1], v[2], v[3]]
}

#[inline]
pub fn u32x4_to_v128(w: [u32; 4]) -> [u32; 8] {
    [w[0], w[1], w[2], w[3], 0, 0, 0, 0]
}

#[inline]
pub fn v128_to_u64x2(v: [u32; 8]) -> [u64; 2] {
    [
        (v[0] as u64) | ((v[1] as u64) << 32),
        (v[2] as u64) | ((v[3] as u64) << 32),
    ]
}

#[inline]
pub fn u64x2_to_v128(d: [u64; 2]) -> [u32; 8] {
    [
        d[0] as u32,
        (d[0] >> 32) as u32,
        d[1] as u32,
        (d[1] >> 32) as u32,
        0,
        0,
        0,
        0,
    ]
}

#[inline]
pub fn v128_to_f32x4(v: [u32; 8]) -> [f32; 4] {
    [
        f32::from_bits(v[0]),
        f32::from_bits(v[1]),
        f32::from_bits(v[2]),
        f32::from_bits(v[3]),
    ]
}

#[inline]
pub fn f32x4_to_v128(f: [f32; 4]) -> [u32; 8] {
    [
        f[0].to_bits(),
        f[1].to_bits(),
        f[2].to_bits(),
        f[3].to_bits(),
        0,
        0,
        0,
        0,
    ]
}

#[inline]
pub fn v128_to_f64x2(v: [u32; 8]) -> [f64; 2] {
    let d = v128_to_u64x2(v);
    [f64::from_bits(d[0]), f64::from_bits(d[1])]
}

#[inline]
pub fn f64x2_to_v128(f: [f64; 2]) -> [u32; 8] {
    u64x2_to_v128([f[0].to_bits(), f[1].to_bits()])
}

fn arm64_fmaxnm_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_positive() || b.is_sign_positive() {
            0.0
        } else {
            -0.0
        }
    } else if a > b {
        a
    } else {
        b
    }
}

fn arm64_fminnm_f32(a: f32, b: f32) -> f32 {
    if a.is_nan() {
        b
    } else if b.is_nan() {
        a
    } else if a == 0.0 && b == 0.0 {
        if a.is_sign_negative() || b.is_sign_negative() {
            -0.0
        } else {
            0.0
        }
    } else if a < b {
        a
    } else {
        b
    }
}

fn x86_round_f32(x: f32, mode: u8) -> f32 {
    if (mode & 4) != 0 {
        return x.round_ties_even();
    }
    match mode & 3 {
        0 => x.round_ties_even(),
        1 => x.floor(),
        2 => x.ceil(),
        _ => x.trunc(),
    }
}

fn x86_round_f64(x: f64, mode: u8) -> f64 {
    if (mode & 4) != 0 {
        return x.round_ties_even();
    }
    match mode & 3 {
        0 => x.round_ties_even(),
        1 => x.floor(),
        2 => x.ceil(),
        _ => x.trunc(),
    }
}

#[inline]
fn x86_lane_un(
    is_v256: bool,
    a: [u32; 8],
    f: impl Fn(usize, [u8; 16]) -> [u8; 16],
) -> [u32; 8] {
    let ab = v256_to_bytes(a);
    let mut out = [0u8; 32];
    let lo = f(0, ab[0..16].try_into().unwrap());
    out[0..16].copy_from_slice(&lo);
    if is_v256 {
        let hi = f(1, ab[16..32].try_into().unwrap());
        out[16..32].copy_from_slice(&hi);
    }
    bytes_to_v256(out)
}

#[inline]
fn x86_lane_bin(
    is_v256: bool,
    a: [u32; 8],
    b: [u32; 8],
    f: impl Fn(usize, [u8; 16], [u8; 16]) -> [u8; 16],
) -> [u32; 8] {
    let ab = v256_to_bytes(a);
    let bb = v256_to_bytes(b);
    let mut out = [0u8; 32];
    let lo = f(0, ab[0..16].try_into().unwrap(), bb[0..16].try_into().unwrap());
    out[0..16].copy_from_slice(&lo);
    if is_v256 {
        let hi = f(1, ab[16..32].try_into().unwrap(), bb[16..32].try_into().unwrap());
        out[16..32].copy_from_slice(&hi);
    }
    bytes_to_v256(out)
}

#[inline]
fn b16_to_u16x8(b: [u8; 16]) -> [u16; 8] {
    let mut out = [0u16; 8];
    for i in 0..8 {
        out[i] = u16::from_le_bytes([b[i * 2], b[i * 2 + 1]]);
    }
    out
}

#[inline]
fn u16x8_to_b16(w: [u16; 8]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for i in 0..8 {
        out[i * 2..i * 2 + 2].copy_from_slice(&w[i].to_le_bytes());
    }
    out
}

#[inline]
fn b16_to_u32x4(b: [u8; 16]) -> [u32; 4] {
    let mut out = [0u32; 4];
    for i in 0..4 {
        out[i] = u32::from_le_bytes([b[i * 4], b[i * 4 + 1], b[i * 4 + 2], b[i * 4 + 3]]);
    }
    out
}

#[inline]
fn u32x4_to_b16(w: [u32; 4]) -> [u8; 16] {
    let mut out = [0u8; 16];
    for i in 0..4 {
        out[i * 4..i * 4 + 4].copy_from_slice(&w[i].to_le_bytes());
    }
    out
}

#[inline]
fn b16_to_u64x2(b: [u8; 16]) -> [u64; 2] {
    [
        u64::from_le_bytes(b[0..8].try_into().unwrap()),
        u64::from_le_bytes(b[8..16].try_into().unwrap()),
    ]
}

#[inline]
fn u64x2_to_b16(w: [u64; 2]) -> [u8; 16] {
    let mut out = [0u8; 16];
    out[0..8].copy_from_slice(&w[0].to_le_bytes());
    out[8..16].copy_from_slice(&w[1].to_le_bytes());
    out
}

/// Evaluates an `Op::AsmOp` in the IR reference interpreter (`interp_ir`).
/// Writes vector results to `vecs[dst]` (when `dst != ValueId::NONE`) and returns the scalar `i64` result.
pub fn eval_asm_op(
    op: AsmIntrinsic,
    arg_ids: &[ValueId],
    imm: u8,
    dst: ValueId,
    vals: &[i64],
    vecs: &mut [[u32; 8]],
) -> Result<i64, String> {
    use AsmIntrinsic as I;
    let vec_arg = |idx: usize| -> [u32; 8] { vecs[arg_ids[idx].0 as usize] };
    let val_arg = |idx: usize| -> i64 { vals[arg_ids[idx].0 as usize] };

    match op {
        // --- Prefetch hints (architectural no-op in interpreter) ---
        I::Arm64PrfmPldl1Keep | I::Arm64PrfmPldl1Strm => Ok(0),

        // --- Scalar ARM64 bit-ops ---
        I::Arm64RbitU32 => Ok(((val_arg(0) as u32).reverse_bits()) as i64),
        I::Arm64RbitU64 => Ok(((val_arg(0) as u64).reverse_bits()) as i64),
        I::Arm64RevU32 => Ok(((val_arg(0) as u32).swap_bytes()) as i64),
        I::Arm64RevU64 => Ok(((val_arg(0) as u64).swap_bytes()) as i64),

        // --- Multiply-accumulate / subtract ---
        I::NeonMlaU8 | I::NeonMlsU8 => {
            let mut acc = v128_to_bytes(vec_arg(0));
            let a = v128_to_bytes(vec_arg(1));
            let b = v128_to_bytes(vec_arg(2));
            let sub = matches!(op, I::NeonMlsU8);
            for i in 0..16 {
                let prod = a[i].wrapping_mul(b[i]);
                acc[i] = if sub { acc[i].wrapping_sub(prod) } else { acc[i].wrapping_add(prod) };
            }
            vecs[dst.0 as usize] = bytes_to_v128(acc);
            Ok(0)
        }
        I::NeonMlaU16 | I::NeonMlsU16 => {
            let mut acc = v128_to_u16x8(vec_arg(0));
            let a = v128_to_u16x8(vec_arg(1));
            let b = v128_to_u16x8(vec_arg(2));
            let sub = matches!(op, I::NeonMlsU16);
            for i in 0..8 {
                let prod = a[i].wrapping_mul(b[i]);
                acc[i] = if sub { acc[i].wrapping_sub(prod) } else { acc[i].wrapping_add(prod) };
            }
            vecs[dst.0 as usize] = u16x8_to_v128(acc);
            Ok(0)
        }
        I::NeonMlaU32 | I::NeonMlsU32 => {
            let mut acc = v128_to_u32x4(vec_arg(0));
            let a = v128_to_u32x4(vec_arg(1));
            let b = v128_to_u32x4(vec_arg(2));
            let sub = matches!(op, I::NeonMlsU32);
            for i in 0..4 {
                let prod = a[i].wrapping_mul(b[i]);
                acc[i] = if sub { acc[i].wrapping_sub(prod) } else { acc[i].wrapping_add(prod) };
            }
            vecs[dst.0 as usize] = u32x4_to_v128(acc);
            Ok(0)
        }
        I::NeonFmlsF32 => {
            let acc = v128_to_f32x4(vec_arg(0));
            let a = v128_to_f32x4(vec_arg(1));
            let b = v128_to_f32x4(vec_arg(2));
            let mut out = [0.0f32; 4];
            for i in 0..4 {
                out[i] = (-a[i]).mul_add(b[i], acc[i]);
            }
            vecs[dst.0 as usize] = f32x4_to_v128(out);
            Ok(0)
        }
        I::NeonFmlsF64 => {
            let acc = v128_to_f64x2(vec_arg(0));
            let a = v128_to_f64x2(vec_arg(1));
            let b = v128_to_f64x2(vec_arg(2));
            let out = [
                (-a[0]).mul_add(b[0], acc[0]),
                (-a[1]).mul_add(b[1], acc[1]),
            ];
            vecs[dst.0 as usize] = f64x2_to_v128(out);
            Ok(0)
        }

        // --- Widening multiply / multiply-add / add ---
        I::NeonUmullLoU8 | I::NeonUmullHiU8 | I::NeonSmullLoI8 | I::NeonSmullHiI8 => {
            let ab = v128_to_bytes(vec_arg(0));
            let bb = v128_to_bytes(vec_arg(1));
            let base = if matches!(op, I::NeonUmullHiU8 | I::NeonSmullHiI8) { 8 } else { 0 };
            let signed = matches!(op, I::NeonSmullLoI8 | I::NeonSmullHiI8);
            let mut out = [0u16; 8];
            for i in 0..8 {
                out[i] = if signed {
                    ((ab[base + i] as i8 as i16).wrapping_mul(bb[base + i] as i8 as i16)) as u16
                } else {
                    (ab[base + i] as u16).wrapping_mul(bb[base + i] as u16)
                };
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonUmullLoU16 | I::NeonUmullHiU16 | I::NeonSmullLoI16 | I::NeonSmullHiI16 => {
            let ah = v128_to_u16x8(vec_arg(0));
            let bh = v128_to_u16x8(vec_arg(1));
            let base = if matches!(op, I::NeonUmullHiU16 | I::NeonSmullHiI16) { 4 } else { 0 };
            let signed = matches!(op, I::NeonSmullLoI16 | I::NeonSmullHiI16);
            let mut out = [0u32; 4];
            for i in 0..4 {
                out[i] = if signed {
                    ((ah[base + i] as i16 as i32).wrapping_mul(bh[base + i] as i16 as i32)) as u32
                } else {
                    (ah[base + i] as u32).wrapping_mul(bh[base + i] as u32)
                };
            }
            vecs[dst.0 as usize] = u32x4_to_v128(out);
            Ok(0)
        }
        I::NeonUmullLoU32 | I::NeonUmullHiU32 | I::NeonSmullLoI32 | I::NeonSmullHiI32 => {
            let aw = v128_to_u32x4(vec_arg(0));
            let bw = v128_to_u32x4(vec_arg(1));
            let base = if matches!(op, I::NeonUmullHiU32 | I::NeonSmullHiI32) { 2 } else { 0 };
            let signed = matches!(op, I::NeonSmullLoI32 | I::NeonSmullHiI32);
            let mut out = [0u64; 2];
            for i in 0..2 {
                out[i] = if signed {
                    ((aw[base + i] as i32 as i64).wrapping_mul(bw[base + i] as i32 as i64)) as u64
                } else {
                    (aw[base + i] as u64).wrapping_mul(bw[base + i] as u64)
                };
            }
            vecs[dst.0 as usize] = u64x2_to_v128(out);
            Ok(0)
        }
        I::NeonUmlalLoU8 | I::NeonUmlalHiU8 | I::NeonSmlalLoI8 | I::NeonSmlalHiI8 => {
            let mut acc_h = v128_to_u16x8(vec_arg(0));
            let ab = v128_to_bytes(vec_arg(1));
            let bb = v128_to_bytes(vec_arg(2));
            let base = if matches!(op, I::NeonUmlalHiU8 | I::NeonSmlalHiI8) { 8 } else { 0 };
            let signed = matches!(op, I::NeonSmlalLoI8 | I::NeonSmlalHiI8);
            for i in 0..8 {
                let prod = if signed {
                    ((ab[base + i] as i8 as i16).wrapping_mul(bb[base + i] as i8 as i16)) as u16
                } else {
                    (ab[base + i] as u16).wrapping_mul(bb[base + i] as u16)
                };
                acc_h[i] = acc_h[i].wrapping_add(prod);
            }
            vecs[dst.0 as usize] = u16x8_to_v128(acc_h);
            Ok(0)
        }
        I::NeonUmlalLoU16 | I::NeonUmlalHiU16 | I::NeonSmlalLoI16 | I::NeonSmlalHiI16 => {
            let mut acc_w = v128_to_u32x4(vec_arg(0));
            let ah = v128_to_u16x8(vec_arg(1));
            let bh = v128_to_u16x8(vec_arg(2));
            let base = if matches!(op, I::NeonUmlalHiU16 | I::NeonSmlalHiI16) { 4 } else { 0 };
            let signed = matches!(op, I::NeonSmlalLoI16 | I::NeonSmlalHiI16);
            for i in 0..4 {
                let prod = if signed {
                    ((ah[base + i] as i16 as i32).wrapping_mul(bh[base + i] as i16 as i32)) as u32
                } else {
                    (ah[base + i] as u32).wrapping_mul(bh[base + i] as u32)
                };
                acc_w[i] = acc_w[i].wrapping_add(prod);
            }
            vecs[dst.0 as usize] = u32x4_to_v128(acc_w);
            Ok(0)
        }
        I::NeonUmlalLoU32 | I::NeonUmlalHiU32 | I::NeonSmlalLoI32 | I::NeonSmlalHiI32 => {
            let mut acc_d = v128_to_u64x2(vec_arg(0));
            let aw = v128_to_u32x4(vec_arg(1));
            let bw = v128_to_u32x4(vec_arg(2));
            let base = if matches!(op, I::NeonUmlalHiU32 | I::NeonSmlalHiI32) { 2 } else { 0 };
            let signed = matches!(op, I::NeonSmlalLoI32 | I::NeonSmlalHiI32);
            for i in 0..2 {
                let prod = if signed {
                    ((aw[base + i] as i32 as i64).wrapping_mul(bw[base + i] as i32 as i64)) as u64
                } else {
                    (aw[base + i] as u64).wrapping_mul(bw[base + i] as u64)
                };
                acc_d[i] = acc_d[i].wrapping_add(prod);
            }
            vecs[dst.0 as usize] = u64x2_to_v128(acc_d);
            Ok(0)
        }
        I::NeonUaddlLoU8 | I::NeonUaddlHiU8 => {
            let ab = v128_to_bytes(vec_arg(0));
            let bb = v128_to_bytes(vec_arg(1));
            let base = if matches!(op, I::NeonUaddlHiU8) { 8 } else { 0 };
            let mut out = [0u16; 8];
            for i in 0..8 {
                out[i] = (ab[base + i] as u16) + (bb[base + i] as u16);
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonUaddlLoU16 | I::NeonUaddlHiU16 => {
            let ah = v128_to_u16x8(vec_arg(0));
            let bh = v128_to_u16x8(vec_arg(1));
            let base = if matches!(op, I::NeonUaddlHiU16) { 4 } else { 0 };
            let mut out = [0u32; 4];
            for i in 0..4 {
                out[i] = (ah[base + i] as u32) + (bh[base + i] as u32);
            }
            vecs[dst.0 as usize] = u32x4_to_v128(out);
            Ok(0)
        }
        I::NeonUaddlLoU32 | I::NeonUaddlHiU32 => {
            let aw = v128_to_u32x4(vec_arg(0));
            let bw = v128_to_u32x4(vec_arg(1));
            let base = if matches!(op, I::NeonUaddlHiU32) { 2 } else { 0 };
            let out = [
                (aw[base] as u64) + (bw[base] as u64),
                (aw[base + 1] as u64) + (bw[base + 1] as u64),
            ];
            vecs[dst.0 as usize] = u64x2_to_v128(out);
            Ok(0)
        }

        // --- Narrowing ---
        I::NeonXtnLoU16 | I::NeonUqxtnLoU16 => {
            let src = v128_to_u16x8(vec_arg(0));
            let sat = matches!(op, I::NeonUqxtnLoU16);
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i] = if sat { src[i].min(u8::MAX as u16) as u8 } else { src[i] as u8 };
            }
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonXtnHiU16 | I::NeonUqxtnHiU16 => {
            let mut out = v128_to_bytes(vec_arg(0));
            let src = v128_to_u16x8(vec_arg(1));
            let sat = matches!(op, I::NeonUqxtnHiU16);
            for i in 0..8 {
                out[8 + i] = if sat { src[i].min(u8::MAX as u16) as u8 } else { src[i] as u8 };
            }
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonXtnLoU32 | I::NeonUqxtnLoU32 => {
            let src = v128_to_u32x4(vec_arg(0));
            let sat = matches!(op, I::NeonUqxtnLoU32);
            let mut out = [0u16; 8];
            for i in 0..4 {
                out[i] = if sat { src[i].min(u16::MAX as u32) as u16 } else { src[i] as u16 };
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonXtnHiU32 | I::NeonUqxtnHiU32 => {
            let mut out = v128_to_u16x8(vec_arg(0));
            let src = v128_to_u32x4(vec_arg(1));
            let sat = matches!(op, I::NeonUqxtnHiU32);
            for i in 0..4 {
                out[4 + i] = if sat { src[i].min(u16::MAX as u32) as u16 } else { src[i] as u16 };
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonXtnLoU64 | I::NeonUqxtnLoU64 => {
            let src = v128_to_u64x2(vec_arg(0));
            let sat = matches!(op, I::NeonUqxtnLoU64);
            let mut out = [0u32; 4];
            for i in 0..2 {
                out[i] = if sat { src[i].min(u32::MAX as u64) as u32 } else { src[i] as u32 };
            }
            vecs[dst.0 as usize] = u32x4_to_v128(out);
            Ok(0)
        }
        I::NeonXtnHiU64 | I::NeonUqxtnHiU64 => {
            let mut out = v128_to_u32x4(vec_arg(0));
            let src = v128_to_u64x2(vec_arg(1));
            let sat = matches!(op, I::NeonUqxtnHiU64);
            for i in 0..2 {
                out[2 + i] = if sat { src[i].min(u32::MAX as u64) as u32 } else { src[i] as u32 };
            }
            vecs[dst.0 as usize] = u32x4_to_v128(out);
            Ok(0)
        }
        I::NeonShrnLoU16 => {
            let src_h = v128_to_u16x8(vec_arg(0));
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i] = (src_h[i] >> imm) as u8;
            }
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonShrnHiU16 => {
            let mut out = v128_to_bytes(vec_arg(0));
            let src_h = v128_to_u16x8(vec_arg(1));
            for i in 0..8 {
                out[8 + i] = (src_h[i] >> imm) as u8;
            }
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonShrnLoU32 => {
            let src_w = v128_to_u32x4(vec_arg(0));
            let mut out = [0u16; 8];
            for i in 0..4 {
                out[i] = (src_w[i] >> imm) as u16;
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonShrnHiU32 => {
            let mut out = v128_to_u16x8(vec_arg(0));
            let src_w = v128_to_u32x4(vec_arg(1));
            for i in 0..4 {
                out[4 + i] = (src_w[i] >> imm) as u16;
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonShrnLoU64 => {
            let src_d = v128_to_u64x2(vec_arg(0));
            let mut out = [0u32; 4];
            for i in 0..2 {
                out[i] = (src_d[i] >> imm) as u32;
            }
            vecs[dst.0 as usize] = u32x4_to_v128(out);
            Ok(0)
        }
        I::NeonShrnHiU64 => {
            let mut out = v128_to_u32x4(vec_arg(0));
            let src_d = v128_to_u64x2(vec_arg(1));
            for i in 0..2 {
                out[2 + i] = (src_d[i] >> imm) as u32;
            }
            vecs[dst.0 as usize] = u32x4_to_v128(out);
            Ok(0)
        }

        // --- Float rounding ---
        I::NeonFrintnF32 | I::NeonFrintmF32 | I::NeonFrintpF32 | I::NeonFrintzF32 => {
            let a = v128_to_f32x4(vec_arg(0));
            let mut out = [0.0f32; 4];
            for i in 0..4 {
                out[i] = match op {
                    I::NeonFrintnF32 => a[i].round_ties_even(),
                    I::NeonFrintmF32 => a[i].floor(),
                    I::NeonFrintpF32 => a[i].ceil(),
                    _ => a[i].trunc(),
                };
            }
            vecs[dst.0 as usize] = f32x4_to_v128(out);
            Ok(0)
        }
        I::NeonFrintnF64 | I::NeonFrintmF64 | I::NeonFrintpF64 | I::NeonFrintzF64 => {
            let a = v128_to_f64x2(vec_arg(0));
            let mut out = [0.0f64; 2];
            for i in 0..2 {
                out[i] = match op {
                    I::NeonFrintnF64 => a[i].round_ties_even(),
                    I::NeonFrintmF64 => a[i].floor(),
                    I::NeonFrintpF64 => a[i].ceil(),
                    _ => a[i].trunc(),
                };
            }
            vecs[dst.0 as usize] = f64x2_to_v128(out);
            Ok(0)
        }

        // --- Bitwise & bit-ops ---
        I::NeonBic => {
            let a = vec_arg(0);
            let b = vec_arg(1);
            vecs[dst.0 as usize] = [a[0] & !b[0], a[1] & !b[1], a[2] & !b[2], a[3] & !b[3], 0, 0, 0, 0];
            Ok(0)
        }
        I::NeonCntU8 => {
            let mut b = v128_to_bytes(vec_arg(0));
            for x in &mut b {
                *x = x.count_ones() as u8;
            }
            vecs[dst.0 as usize] = bytes_to_v128(b);
            Ok(0)
        }
        I::NeonRev16U8 => {
            let mut b = v128_to_bytes(vec_arg(0));
            for c in b.chunks_exact_mut(2) {
                c.reverse();
            }
            vecs[dst.0 as usize] = bytes_to_v128(b);
            Ok(0)
        }
        I::NeonRev32U8 => {
            let mut b = v128_to_bytes(vec_arg(0));
            for c in b.chunks_exact_mut(4) {
                c.reverse();
            }
            vecs[dst.0 as usize] = bytes_to_v128(b);
            Ok(0)
        }
        I::NeonRev32U16 => {
            let mut h = v128_to_u16x8(vec_arg(0));
            for c in h.chunks_exact_mut(2) {
                c.reverse();
            }
            vecs[dst.0 as usize] = u16x8_to_v128(h);
            Ok(0)
        }
        I::NeonRev64U8 => {
            let mut b = v128_to_bytes(vec_arg(0));
            for c in b.chunks_exact_mut(8) {
                c.reverse();
            }
            vecs[dst.0 as usize] = bytes_to_v128(b);
            Ok(0)
        }
        I::NeonRev64U16 => {
            let mut h = v128_to_u16x8(vec_arg(0));
            for c in h.chunks_exact_mut(4) {
                c.reverse();
            }
            vecs[dst.0 as usize] = u16x8_to_v128(h);
            Ok(0)
        }
        I::NeonRev64U32 => {
            let mut w = v128_to_u32x4(vec_arg(0));
            w.swap(0, 1);
            w.swap(2, 3);
            vecs[dst.0 as usize] = u32x4_to_v128(w);
            Ok(0)
        }

        // --- Pairwise & across-lane horizontal reductions ---
        I::NeonFaddpF32 => {
            let a = v128_to_f32x4(vec_arg(0));
            let b = v128_to_f32x4(vec_arg(1));
            vecs[dst.0 as usize] = f32x4_to_v128([a[0] + a[1], a[2] + a[3], b[0] + b[1], b[2] + b[3]]);
            Ok(0)
        }
        I::NeonFaddpF64 => {
            let a = v128_to_f64x2(vec_arg(0));
            let b = v128_to_f64x2(vec_arg(1));
            vecs[dst.0 as usize] = f64x2_to_v128([a[0] + a[1], b[0] + b[1]]);
            Ok(0)
        }
        I::NeonAddpU8 => {
            let a = v128_to_bytes(vec_arg(0));
            let b = v128_to_bytes(vec_arg(1));
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i] = a[i * 2].wrapping_add(a[i * 2 + 1]);
                out[8 + i] = b[i * 2].wrapping_add(b[i * 2 + 1]);
            }
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonAddpU16 => {
            let a = v128_to_u16x8(vec_arg(0));
            let b = v128_to_u16x8(vec_arg(1));
            let mut out = [0u16; 8];
            for i in 0..4 {
                out[i] = a[i * 2].wrapping_add(a[i * 2 + 1]);
                out[4 + i] = b[i * 2].wrapping_add(b[i * 2 + 1]);
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonAddpU32 => {
            let a = v128_to_u32x4(vec_arg(0));
            let b = v128_to_u32x4(vec_arg(1));
            vecs[dst.0 as usize] = u32x4_to_v128([
                a[0].wrapping_add(a[1]),
                a[2].wrapping_add(a[3]),
                b[0].wrapping_add(b[1]),
                b[2].wrapping_add(b[3]),
            ]);
            Ok(0)
        }
        I::NeonAddpU64 => {
            let a = v128_to_u64x2(vec_arg(0));
            let b = v128_to_u64x2(vec_arg(1));
            vecs[dst.0 as usize] = u64x2_to_v128([a[0].wrapping_add(a[1]), b[0].wrapping_add(b[1])]);
            Ok(0)
        }
        I::NeonAddvU8 => {
            let sum = v128_to_bytes(vec_arg(0)).iter().fold(0u8, |a, &b| a.wrapping_add(b));
            Ok(sum as i64)
        }
        I::NeonAddvU16 => {
            let sum = v128_to_u16x8(vec_arg(0)).iter().fold(0u16, |a, &b| a.wrapping_add(b));
            Ok(sum as i64)
        }
        I::NeonAddvU32 => {
            let sum = v128_to_u32x4(vec_arg(0)).iter().fold(0u32, |a, &b| a.wrapping_add(b));
            Ok(sum as i64)
        }
        I::NeonUaddlvU8 => {
            let sum: u16 = v128_to_bytes(vec_arg(0)).iter().map(|&b| b as u16).sum();
            Ok(sum as i64)
        }
        I::NeonUaddlvU16 => {
            let sum: u32 = v128_to_u16x8(vec_arg(0)).iter().map(|&h| h as u32).sum();
            Ok(sum as i64)
        }
        I::NeonUaddlvU32 => {
            let sum: u64 = v128_to_u32x4(vec_arg(0)).iter().map(|&w| w as u64).sum();
            Ok(sum as i64)
        }
        I::NeonUmaxvU8 => Ok(*v128_to_bytes(vec_arg(0)).iter().max().unwrap() as i64),
        I::NeonUmaxvU16 => Ok(*v128_to_u16x8(vec_arg(0)).iter().max().unwrap() as i64),
        I::NeonUmaxvU32 => Ok(*v128_to_u32x4(vec_arg(0)).iter().max().unwrap() as i64),
        I::NeonUminvU8 => Ok(*v128_to_bytes(vec_arg(0)).iter().min().unwrap() as i64),
        I::NeonUminvU16 => Ok(*v128_to_u16x8(vec_arg(0)).iter().min().unwrap() as i64),
        I::NeonUminvU32 => Ok(*v128_to_u32x4(vec_arg(0)).iter().min().unwrap() as i64),
        I::NeonSmaxvI8 => {
            let m = v128_to_bytes(vec_arg(0)).iter().map(|&b| b as i8).max().unwrap();
            Ok((m as u8) as i64)
        }
        I::NeonSmaxvI16 => {
            let m = v128_to_u16x8(vec_arg(0)).iter().map(|&h| h as i16).max().unwrap();
            Ok((m as u16) as i64)
        }
        I::NeonSmaxvI32 => {
            let m = v128_to_u32x4(vec_arg(0)).iter().map(|&w| w as i32).max().unwrap();
            Ok((m as u32) as i64)
        }
        I::NeonSminvI8 => {
            let m = v128_to_bytes(vec_arg(0)).iter().map(|&b| b as i8).min().unwrap();
            Ok((m as u8) as i64)
        }
        I::NeonSminvI16 => {
            let m = v128_to_u16x8(vec_arg(0)).iter().map(|&h| h as i16).min().unwrap();
            Ok((m as u16) as i64)
        }
        I::NeonSminvI32 => {
            let m = v128_to_u32x4(vec_arg(0)).iter().map(|&w| w as i32).min().unwrap();
            Ok((m as u32) as i64)
        }
        I::NeonFmaxnmvF32 => {
            let f = v128_to_f32x4(vec_arg(0));
            let m = arm64_fmaxnm_f32(arm64_fmaxnm_f32(f[0], f[1]), arm64_fmaxnm_f32(f[2], f[3]));
            Ok(m.to_bits() as i64)
        }
        I::NeonFminnmvF32 => {
            let f = v128_to_f32x4(vec_arg(0));
            let m = arm64_fminnm_f32(arm64_fminnm_f32(f[0], f[1]), arm64_fminnm_f32(f[2], f[3]));
            Ok(m.to_bits() as i64)
        }

        // --- Permutes & shuffles ---
        I::NeonTbxU8 => {
            let mut out = v128_to_bytes(vec_arg(0));
            let lut = v128_to_bytes(vec_arg(1));
            let idx = v128_to_bytes(vec_arg(2));
            for i in 0..16 {
                let k = idx[i] as usize;
                if k < 16 {
                    out[i] = lut[k];
                }
            }
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonExt => {
            let a = v128_to_bytes(vec_arg(0));
            let b = v128_to_bytes(vec_arg(1));
            let mut cat = [0u8; 32];
            cat[..16].copy_from_slice(&a);
            cat[16..].copy_from_slice(&b);
            let mut out = [0u8; 16];
            let s = (imm & 15) as usize;
            out.copy_from_slice(&cat[s..s + 16]);
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonZip1U8 | I::NeonZip2U8 => {
            let a = v128_to_bytes(vec_arg(0));
            let b = v128_to_bytes(vec_arg(1));
            let base = if matches!(op, I::NeonZip2U8) { 8 } else { 0 };
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i * 2] = a[base + i];
                out[i * 2 + 1] = b[base + i];
            }
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonZip1U16 | I::NeonZip2U16 => {
            let a = v128_to_u16x8(vec_arg(0));
            let b = v128_to_u16x8(vec_arg(1));
            let base = if matches!(op, I::NeonZip2U16) { 4 } else { 0 };
            let mut out = [0u16; 8];
            for i in 0..4 {
                out[i * 2] = a[base + i];
                out[i * 2 + 1] = b[base + i];
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonZip1U32 | I::NeonZip1F32 | I::NeonZip2U32 | I::NeonZip2F32 => {
            let a = v128_to_u32x4(vec_arg(0));
            let b = v128_to_u32x4(vec_arg(1));
            let base = if matches!(op, I::NeonZip2U32 | I::NeonZip2F32) { 2 } else { 0 };
            vecs[dst.0 as usize] = u32x4_to_v128([a[base], b[base], a[base + 1], b[base + 1]]);
            Ok(0)
        }
        I::NeonZip1U64
        | I::NeonZip1F64
        | I::NeonUzp1U64
        | I::NeonUzp1F64
        | I::NeonTrn1U64
        | I::NeonTrn1F64 => {
            let a = v128_to_u64x2(vec_arg(0));
            let b = v128_to_u64x2(vec_arg(1));
            vecs[dst.0 as usize] = u64x2_to_v128([a[0], b[0]]);
            Ok(0)
        }
        I::NeonZip2U64
        | I::NeonZip2F64
        | I::NeonUzp2U64
        | I::NeonUzp2F64
        | I::NeonTrn2U64
        | I::NeonTrn2F64 => {
            let a = v128_to_u64x2(vec_arg(0));
            let b = v128_to_u64x2(vec_arg(1));
            vecs[dst.0 as usize] = u64x2_to_v128([a[1], b[1]]);
            Ok(0)
        }
        I::NeonUzp1U8 | I::NeonUzp2U8 => {
            let a = v128_to_bytes(vec_arg(0));
            let b = v128_to_bytes(vec_arg(1));
            let off = if matches!(op, I::NeonUzp2U8) { 1 } else { 0 };
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i] = a[i * 2 + off];
                out[8 + i] = b[i * 2 + off];
            }
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonUzp1U16 | I::NeonUzp2U16 => {
            let a = v128_to_u16x8(vec_arg(0));
            let b = v128_to_u16x8(vec_arg(1));
            let off = if matches!(op, I::NeonUzp2U16) { 1 } else { 0 };
            let mut out = [0u16; 8];
            for i in 0..4 {
                out[i] = a[i * 2 + off];
                out[4 + i] = b[i * 2 + off];
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonUzp1U32 | I::NeonUzp1F32 | I::NeonUzp2U32 | I::NeonUzp2F32 => {
            let a = v128_to_u32x4(vec_arg(0));
            let b = v128_to_u32x4(vec_arg(1));
            let off = if matches!(op, I::NeonUzp2U32 | I::NeonUzp2F32) { 1 } else { 0 };
            vecs[dst.0 as usize] = u32x4_to_v128([a[off], a[2 + off], b[off], b[2 + off]]);
            Ok(0)
        }
        I::NeonTrn1U8 | I::NeonTrn2U8 => {
            let a = v128_to_bytes(vec_arg(0));
            let b = v128_to_bytes(vec_arg(1));
            let off = if matches!(op, I::NeonTrn2U8) { 1 } else { 0 };
            let mut out = [0u8; 16];
            for i in 0..8 {
                out[i * 2] = a[i * 2 + off];
                out[i * 2 + 1] = b[i * 2 + off];
            }
            vecs[dst.0 as usize] = bytes_to_v128(out);
            Ok(0)
        }
        I::NeonTrn1U16 | I::NeonTrn2U16 => {
            let a = v128_to_u16x8(vec_arg(0));
            let b = v128_to_u16x8(vec_arg(1));
            let off = if matches!(op, I::NeonTrn2U16) { 1 } else { 0 };
            let mut out = [0u16; 8];
            for i in 0..4 {
                out[i * 2] = a[i * 2 + off];
                out[i * 2 + 1] = b[i * 2 + off];
            }
            vecs[dst.0 as usize] = u16x8_to_v128(out);
            Ok(0)
        }
        I::NeonTrn1U32 | I::NeonTrn1F32 | I::NeonTrn2U32 | I::NeonTrn2F32 => {
            let a = v128_to_u32x4(vec_arg(0));
            let b = v128_to_u32x4(vec_arg(1));
            let off = if matches!(op, I::NeonTrn2U32 | I::NeonTrn2F32) { 1 } else { 0 };
            vecs[dst.0 as usize] = u32x4_to_v128([a[off], b[off], a[2 + off], b[2 + off]]);
            Ok(0)
        }

        // --- x86-64 Scalar (`x64.*`) ---
        I::X86PrefetchT0 | I::X86PrefetchNta => Ok(0),
        I::X86BswapU32 => Ok((val_arg(0) as u32).swap_bytes() as u64 as i64),
        I::X86BswapU64 => Ok((val_arg(0) as u64).swap_bytes() as i64),
        I::X86Roundss => {
            let x = f32::from_bits(val_arg(0) as u32);
            Ok(x86_round_f32(x, imm).to_bits() as u64 as i64)
        }
        I::X86Roundsd => {
            let x = f64::from_bits(val_arg(0) as u64);
            Ok(x86_round_f64(x, imm).to_bits() as i64)
        }

        // --- x86-64 SSE4.2 & AVX2 (`sse.*` / `avx2.*`) ---
        I::SsePmulhw | I::Avx2Vpmulhw => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpmulhw), vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u16x8(a), b16_to_u16x8(b));
                let mut o = [0u16; 8];
                for i in 0..8 {
                    o[i] = (((wa[i] as i16 as i32) * (wb[i] as i16 as i32)) >> 16) as i16 as u16;
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::SsePmulhuw | I::Avx2Vpmulhuw => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpmulhuw), vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u16x8(a), b16_to_u16x8(b));
                let mut o = [0u16; 8];
                for i in 0..8 {
                    o[i] = (((wa[i] as u32) * (wb[i] as u32)) >> 16) as u16;
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::SsePmuludq | I::Avx2Vpmuludq => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpmuludq), vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u32x4(a), b16_to_u32x4(b));
                u64x2_to_b16([(wa[0] as u64) * (wb[0] as u64), (wa[2] as u64) * (wb[2] as u64)])
            });
            Ok(0)
        }
        I::SsePmuldq | I::Avx2Vpmuldq => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpmuldq), vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u32x4(a), b16_to_u32x4(b));
                u64x2_to_b16([
                    ((wa[0] as i32 as i64) * (wb[0] as i32 as i64)) as u64,
                    ((wa[2] as i32 as i64) * (wb[2] as i32 as i64)) as u64,
                ])
            });
            Ok(0)
        }
        I::SsePavgb | I::Avx2Vpavgb => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpavgb), vec_arg(0), vec_arg(1), |_, a, b| {
                let mut o = [0u8; 16];
                for i in 0..16 {
                    o[i] = (((a[i] as u16) + (b[i] as u16) + 1) >> 1) as u8;
                }
                o
            });
            Ok(0)
        }
        I::SsePavgw | I::Avx2Vpavgw => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpavgw), vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u16x8(a), b16_to_u16x8(b));
                let mut o = [0u16; 8];
                for i in 0..8 {
                    o[i] = (((wa[i] as u32) + (wb[i] as u32) + 1) >> 1) as u16;
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::SsePmaddwd | I::Avx2Vpmaddwd => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpmaddwd), vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u16x8(a), b16_to_u16x8(b));
                let mut o = [0u32; 4];
                for i in 0..4 {
                    let p0 = (wa[i * 2] as i16 as i32) * (wb[i * 2] as i16 as i32);
                    let p1 = (wa[i * 2 + 1] as i16 as i32) * (wb[i * 2 + 1] as i16 as i32);
                    o[i] = p0.wrapping_add(p1) as u32;
                }
                u32x4_to_b16(o)
            });
            Ok(0)
        }
        I::SsePmaddubsw | I::Avx2Vpmaddubsw => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpmaddubsw), vec_arg(0), vec_arg(1), |_, a, b| {
                let mut o = [0u16; 8];
                for i in 0..8 {
                    let p0 = (a[i * 2] as i32) * (b[i * 2] as i8 as i32);
                    let p1 = (a[i * 2 + 1] as i32) * (b[i * 2 + 1] as i8 as i32);
                    o[i] = (p0 + p1).clamp(-32768, 32767) as i16 as u16;
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::SsePsadbw | I::Avx2Vpsadbw => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpsadbw), vec_arg(0), vec_arg(1), |_, a, b| {
                let mut s0 = 0u64;
                let mut s1 = 0u64;
                for i in 0..8 {
                    s0 += (a[i] as i32 - b[i] as i32).unsigned_abs() as u64;
                    s1 += (a[8 + i] as i32 - b[8 + i] as i32).unsigned_abs() as u64;
                }
                u64x2_to_b16([s0, s1])
            });
            Ok(0)
        }
        I::SsePhaddw | I::Avx2Vphaddw | I::SsePhsubw | I::Avx2Vphsubw => {
            let is_sub = matches!(op, I::SsePhsubw | I::Avx2Vphsubw);
            let is_v256 = matches!(op, I::Avx2Vphaddw | I::Avx2Vphsubw);
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u16x8(a), b16_to_u16x8(b));
                let mut o = [0u16; 8];
                for i in 0..4 {
                    o[i] = if is_sub { wa[i * 2].wrapping_sub(wa[i * 2 + 1]) } else { wa[i * 2].wrapping_add(wa[i * 2 + 1]) };
                    o[4 + i] = if is_sub { wb[i * 2].wrapping_sub(wb[i * 2 + 1]) } else { wb[i * 2].wrapping_add(wb[i * 2 + 1]) };
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::SsePhaddd | I::Avx2Vphaddd | I::SsePhsubd | I::Avx2Vphsubd => {
            let is_sub = matches!(op, I::SsePhsubd | I::Avx2Vphsubd);
            let is_v256 = matches!(op, I::Avx2Vphaddd | I::Avx2Vphsubd);
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u32x4(a), b16_to_u32x4(b));
                let comb = |x: u32, y: u32| if is_sub { x.wrapping_sub(y) } else { x.wrapping_add(y) };
                u32x4_to_b16([comb(wa[0], wa[1]), comb(wa[2], wa[3]), comb(wb[0], wb[1]), comb(wb[2], wb[3])])
            });
            Ok(0)
        }
        I::SseHaddps | I::Avx2Vhaddps | I::SseHsubps | I::Avx2Vhsubps => {
            let is_sub = matches!(op, I::SseHsubps | I::Avx2Vhsubps);
            let is_v256 = matches!(op, I::Avx2Vhaddps | I::Avx2Vhsubps);
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u32x4(a), b16_to_u32x4(b));
                let comb = |x: u32, y: u32| {
                    let (fx, fy) = (f32::from_bits(x), f32::from_bits(y));
                    (if is_sub { fx - fy } else { fx + fy }).to_bits()
                };
                u32x4_to_b16([comb(wa[0], wa[1]), comb(wa[2], wa[3]), comb(wb[0], wb[1]), comb(wb[2], wb[3])])
            });
            Ok(0)
        }
        I::SseHaddpd | I::Avx2Vhaddpd | I::SseHsubpd | I::Avx2Vhsubpd => {
            let is_sub = matches!(op, I::SseHsubpd | I::Avx2Vhsubpd);
            let is_v256 = matches!(op, I::Avx2Vhaddpd | I::Avx2Vhsubpd);
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u64x2(a), b16_to_u64x2(b));
                let comb = |x: u64, y: u64| {
                    let (fx, fy) = (f64::from_bits(x), f64::from_bits(y));
                    (if is_sub { fx - fy } else { fx + fy }).to_bits()
                };
                u64x2_to_b16([comb(wa[0], wa[1]), comb(wb[0], wb[1])])
            });
            Ok(0)
        }
        I::SseRcpps | I::Avx2Vrcpps | I::SseRsqrtps | I::Avx2Vrsqrtps => {
            let is_rsqrt = matches!(op, I::SseRsqrtps | I::Avx2Vrsqrtps);
            let is_v256 = matches!(op, I::Avx2Vrcpps | I::Avx2Vrsqrtps);
            vecs[dst.0 as usize] = x86_lane_un(is_v256, vec_arg(0), |_, a| {
                let wa = b16_to_u32x4(a);
                let mut o = [0u32; 4];
                for i in 0..4 {
                    let x = f32::from_bits(wa[i]);
                    o[i] = (if is_rsqrt { 1.0f32 / x.sqrt() } else { 1.0f32 / x }).to_bits();
                }
                u32x4_to_b16(o)
            });
            Ok(0)
        }
        I::SseRoundps | I::Avx2Vroundps => {
            vecs[dst.0 as usize] = x86_lane_un(matches!(op, I::Avx2Vroundps), vec_arg(0), |_, a| {
                let wa = b16_to_u32x4(a);
                let mut o = [0u32; 4];
                for i in 0..4 {
                    o[i] = x86_round_f32(f32::from_bits(wa[i]), imm).to_bits();
                }
                u32x4_to_b16(o)
            });
            Ok(0)
        }
        I::SseRoundpd | I::Avx2Vroundpd => {
            vecs[dst.0 as usize] = x86_lane_un(matches!(op, I::Avx2Vroundpd), vec_arg(0), |_, a| {
                let wa = b16_to_u64x2(a);
                u64x2_to_b16([
                    x86_round_f64(f64::from_bits(wa[0]), imm).to_bits(),
                    x86_round_f64(f64::from_bits(wa[1]), imm).to_bits(),
                ])
            });
            Ok(0)
        }
        I::SseCvtps2dq | I::Avx2Vcvtps2dq => {
            vecs[dst.0 as usize] = x86_lane_un(matches!(op, I::Avx2Vcvtps2dq), vec_arg(0), |_, a| {
                let wa = b16_to_u32x4(a);
                let mut o = [0u32; 4];
                for i in 0..4 {
                    let f = f32::from_bits(wa[i]).round_ties_even();
                    o[i] = if f.is_nan() || f < (i32::MIN as f32) || f >= 2147483648.0f32 {
                        0x8000_0000u32
                    } else {
                        (f as i32) as u32
                    };
                }
                u32x4_to_b16(o)
            });
            Ok(0)
        }
        I::SseCvtdq2pd => {
            let a = v128_to_u32x4(vec_arg(0));
            vecs[dst.0 as usize] = f64x2_to_v128([(a[0] as i32) as f64, (a[1] as i32) as f64]);
            Ok(0)
        }
        I::Avx2Vcvtdq2pd => {
            let a = v128_to_u32x4(vec_arg(0));
            let mut out = [0u8; 32];
            for i in 0..4 {
                out[i * 8..i * 8 + 8].copy_from_slice(&((a[i] as i32) as f64).to_bits().to_le_bytes());
            }
            vecs[dst.0 as usize] = bytes_to_v256(out);
            Ok(0)
        }
        I::SseCvttpd2dq => {
            let a = v128_to_f64x2(vec_arg(0));
            let mut o = [0u32; 4];
            for i in 0..2 {
                let t = a[i].trunc();
                o[i] = if t.is_nan() || t < (i32::MIN as f64) || t > (i32::MAX as f64) {
                    0x8000_0000u32
                } else {
                    (t as i32) as u32
                };
            }
            vecs[dst.0 as usize] = u32x4_to_v128(o);
            Ok(0)
        }
        I::Avx2Vcvttpd2dq => {
            let ab = v256_to_bytes(vec_arg(0));
            let mut o = [0u32; 4];
            for i in 0..4 {
                let t = f64::from_bits(u64::from_le_bytes(ab[i * 8..i * 8 + 8].try_into().unwrap())).trunc();
                o[i] = if t.is_nan() || t < (i32::MIN as f64) || t > (i32::MAX as f64) {
                    0x8000_0000u32
                } else {
                    (t as i32) as u32
                };
            }
            vecs[dst.0 as usize] = u32x4_to_v128(o);
            Ok(0)
        }
        I::SseCvtps2pd => {
            let a = v128_to_f32x4(vec_arg(0));
            vecs[dst.0 as usize] = f64x2_to_v128([a[0] as f64, a[1] as f64]);
            Ok(0)
        }
        I::Avx2Vcvtps2pd => {
            let a = v128_to_f32x4(vec_arg(0));
            let mut out = [0u8; 32];
            for i in 0..4 {
                out[i * 8..i * 8 + 8].copy_from_slice(&(a[i] as f64).to_bits().to_le_bytes());
            }
            vecs[dst.0 as usize] = bytes_to_v256(out);
            Ok(0)
        }
        I::SseCvtpd2ps => {
            let a = v128_to_f64x2(vec_arg(0));
            vecs[dst.0 as usize] = f32x4_to_v128([a[0] as f32, a[1] as f32, 0.0, 0.0]);
            Ok(0)
        }
        I::Avx2Vcvtpd2ps => {
            let ab = v256_to_bytes(vec_arg(0));
            let mut o = [0.0f32; 4];
            for i in 0..4 {
                let f = f64::from_bits(u64::from_le_bytes(ab[i * 8..i * 8 + 8].try_into().unwrap()));
                o[i] = f as f32;
            }
            vecs[dst.0 as usize] = f32x4_to_v128(o);
            Ok(0)
        }
        I::Avx2Vfmsub231ps | I::Avx2Vfnmadd231ps => {
            let is_fnm = matches!(op, I::Avx2Vfnmadd231ps);
            let (acc, a, b) = (vec_arg(0), vec_arg(1), vec_arg(2));
            let mut o = [0u32; 8];
            for i in 0..8 {
                let (fc, fa, fb) = (f32::from_bits(acc[i]), f32::from_bits(a[i]), f32::from_bits(b[i]));
                o[i] = if is_fnm {
                    (-fa).mul_add(fb, fc)
                } else {
                    fa.mul_add(fb, -fc)
                }
                .to_bits();
            }
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::Avx2Vfmsub231pd | I::Avx2Vfnmadd231pd => {
            let is_fnm = matches!(op, I::Avx2Vfnmadd231pd);
            let (accb, ab, bb) = (v256_to_bytes(vec_arg(0)), v256_to_bytes(vec_arg(1)), v256_to_bytes(vec_arg(2)));
            let mut out = [0u8; 32];
            for i in 0..4 {
                let fc = f64::from_bits(u64::from_le_bytes(accb[i * 8..i * 8 + 8].try_into().unwrap()));
                let fa = f64::from_bits(u64::from_le_bytes(ab[i * 8..i * 8 + 8].try_into().unwrap()));
                let fb = f64::from_bits(u64::from_le_bytes(bb[i * 8..i * 8 + 8].try_into().unwrap()));
                let r = if is_fnm { (-fa).mul_add(fb, fc) } else { fa.mul_add(fb, -fc) };
                out[i * 8..i * 8 + 8].copy_from_slice(&r.to_bits().to_le_bytes());
            }
            vecs[dst.0 as usize] = bytes_to_v256(out);
            Ok(0)
        }
        I::SsePandn | I::Avx2Vpandn => {
            let (a, b) = (vec_arg(0), vec_arg(1));
            let n = if matches!(op, I::Avx2Vpandn) { 8 } else { 4 };
            let mut o = [0u32; 8];
            for i in 0..n {
                o[i] = (!a[i]) & b[i];
            }
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::SsePslldq | I::Avx2Vpslldq => {
            let s = imm as usize;
            vecs[dst.0 as usize] = x86_lane_un(matches!(op, I::Avx2Vpslldq), vec_arg(0), |_, a| {
                let mut o = [0u8; 16];
                if s < 16 {
                    for i in s..16 {
                        o[i] = a[i - s];
                    }
                }
                o
            });
            Ok(0)
        }
        I::SsePsrldq | I::Avx2Vpsrldq => {
            let s = imm as usize;
            vecs[dst.0 as usize] = x86_lane_un(matches!(op, I::Avx2Vpsrldq), vec_arg(0), |_, a| {
                let mut o = [0u8; 16];
                if s < 16 {
                    for i in 0..(16 - s) {
                        o[i] = a[i + s];
                    }
                }
                o
            });
            Ok(0)
        }
        I::SsePblendvb | I::Avx2Vpblendvb => {
            let (ab, bb, mb) = (v256_to_bytes(vec_arg(0)), v256_to_bytes(vec_arg(1)), v256_to_bytes(vec_arg(2)));
            let n = if matches!(op, I::Avx2Vpblendvb) { 32 } else { 16 };
            let mut out = [0u8; 32];
            for i in 0..n {
                out[i] = if (mb[i] & 0x80) != 0 { bb[i] } else { ab[i] };
            }
            vecs[dst.0 as usize] = bytes_to_v256(out);
            Ok(0)
        }
        I::SseBlendvps | I::Avx2Vblendvps => {
            let (a, b, m) = (vec_arg(0), vec_arg(1), vec_arg(2));
            let n = if matches!(op, I::Avx2Vblendvps) { 8 } else { 4 };
            let mut o = [0u32; 8];
            for i in 0..n {
                o[i] = if (m[i] & 0x8000_0000) != 0 { b[i] } else { a[i] };
            }
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::SseBlendvpd | I::Avx2Vblendvpd => {
            let (a, b, m) = (vec_arg(0), vec_arg(1), vec_arg(2));
            let n = if matches!(op, I::Avx2Vblendvpd) { 4 } else { 2 };
            let mut o = [0u32; 8];
            for i in 0..n {
                if (m[i * 2 + 1] & 0x8000_0000) != 0 {
                    o[i * 2] = b[i * 2];
                    o[i * 2 + 1] = b[i * 2 + 1];
                } else {
                    o[i * 2] = a[i * 2];
                    o[i * 2 + 1] = a[i * 2 + 1];
                }
            }
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::SsePblendw | I::Avx2Vpblendw => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpblendw), vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u16x8(a), b16_to_u16x8(b));
                let mut o = [0u16; 8];
                for i in 0..8 {
                    o[i] = if ((imm >> i) & 1) != 0 { wb[i] } else { wa[i] };
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::Avx2Vpblendd => {
            let (a, b) = (vec_arg(0), vec_arg(1));
            let mut o = [0u32; 8];
            for i in 0..8 {
                o[i] = if ((imm >> i) & 1) != 0 { b[i] } else { a[i] };
            }
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::SsePtestAllZeros | I::SsePtestAllOnes | I::Avx2VptestAllZeros | I::Avx2VptestAllOnes => {
            let (a, m) = (vec_arg(0), vec_arg(1));
            let n = if matches!(op, I::Avx2VptestAllZeros | I::Avx2VptestAllOnes) { 8 } else { 4 };
            let all_ones = matches!(op, I::SsePtestAllOnes | I::Avx2VptestAllOnes);
            let mut acc = 0u32;
            for i in 0..n {
                acc |= if all_ones { (!a[i]) & m[i] } else { a[i] & m[i] };
            }
            Ok((acc == 0) as i64)
        }
        I::SsePmovzxbw | I::SsePmovsxbw | I::Avx2Vpmovzxbw | I::Avx2Vpmovsxbw => {
            let signed = matches!(op, I::SsePmovsxbw | I::Avx2Vpmovsxbw);
            let n = if matches!(op, I::Avx2Vpmovzxbw | I::Avx2Vpmovsxbw) { 16 } else { 8 };
            let a = v128_to_bytes(vec_arg(0));
            let mut out = [0u8; 32];
            for i in 0..n {
                let v: u16 = if signed { (a[i] as i8) as i16 as u16 } else { a[i] as u16 };
                out[i * 2..i * 2 + 2].copy_from_slice(&v.to_le_bytes());
            }
            vecs[dst.0 as usize] = bytes_to_v256(out);
            Ok(0)
        }
        I::SsePmovzxbd | I::SsePmovsxbd | I::Avx2Vpmovzxbd | I::Avx2Vpmovsxbd => {
            let signed = matches!(op, I::SsePmovsxbd | I::Avx2Vpmovsxbd);
            let n = if matches!(op, I::Avx2Vpmovzxbd | I::Avx2Vpmovsxbd) { 8 } else { 4 };
            let a = v128_to_bytes(vec_arg(0));
            let mut o = [0u32; 8];
            for i in 0..n {
                o[i] = if signed { (a[i] as i8) as i32 as u32 } else { a[i] as u32 };
            }
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::SsePmovzxbq | I::SsePmovsxbq | I::Avx2Vpmovzxbq | I::Avx2Vpmovsxbq => {
            let signed = matches!(op, I::SsePmovsxbq | I::Avx2Vpmovsxbq);
            let n = if matches!(op, I::Avx2Vpmovzxbq | I::Avx2Vpmovsxbq) { 4 } else { 2 };
            let a = v128_to_bytes(vec_arg(0));
            let mut out = [0u8; 32];
            for i in 0..n {
                let v: u64 = if signed { (a[i] as i8) as i64 as u64 } else { a[i] as u64 };
                out[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
            }
            vecs[dst.0 as usize] = bytes_to_v256(out);
            Ok(0)
        }
        I::SsePmovzxwd | I::SsePmovsxwd | I::Avx2Vpmovzxwd | I::Avx2Vpmovsxwd => {
            let signed = matches!(op, I::SsePmovsxwd | I::Avx2Vpmovsxwd);
            let n = if matches!(op, I::Avx2Vpmovzxwd | I::Avx2Vpmovsxwd) { 8 } else { 4 };
            let a = v128_to_u16x8(vec_arg(0));
            let mut o = [0u32; 8];
            for i in 0..n {
                o[i] = if signed { (a[i] as i16) as i32 as u32 } else { a[i] as u32 };
            }
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::SsePmovzxwq | I::SsePmovsxwq | I::Avx2Vpmovzxwq | I::Avx2Vpmovsxwq => {
            let signed = matches!(op, I::SsePmovsxwq | I::Avx2Vpmovsxwq);
            let n = if matches!(op, I::Avx2Vpmovzxwq | I::Avx2Vpmovsxwq) { 4 } else { 2 };
            let a = v128_to_u16x8(vec_arg(0));
            let mut out = [0u8; 32];
            for i in 0..n {
                let v: u64 = if signed { (a[i] as i16) as i64 as u64 } else { a[i] as u64 };
                out[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
            }
            vecs[dst.0 as usize] = bytes_to_v256(out);
            Ok(0)
        }
        I::SsePmovzxdq | I::SsePmovsxdq | I::Avx2Vpmovzxdq | I::Avx2Vpmovsxdq => {
            let signed = matches!(op, I::SsePmovsxdq | I::Avx2Vpmovsxdq);
            let n = if matches!(op, I::Avx2Vpmovzxdq | I::Avx2Vpmovsxdq) { 4 } else { 2 };
            let a = v128_to_u32x4(vec_arg(0));
            let mut out = [0u8; 32];
            for i in 0..n {
                let v: u64 = if signed { (a[i] as i32) as i64 as u64 } else { a[i] as u64 };
                out[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
            }
            vecs[dst.0 as usize] = bytes_to_v256(out);
            Ok(0)
        }
        I::SsePackuswb | I::Avx2Vpackuswb | I::SsePacksswb | I::Avx2Vpacksswb => {
            let signed = matches!(op, I::SsePacksswb | I::Avx2Vpacksswb);
            let is_v256 = matches!(op, I::Avx2Vpackuswb | I::Avx2Vpacksswb);
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u16x8(a), b16_to_u16x8(b));
                let mut o = [0u8; 16];
                for i in 0..8 {
                    let va = wa[i] as i16;
                    let vb = wb[i] as i16;
                    o[i] = if signed { va.clamp(-128, 127) as i8 as u8 } else { va.clamp(0, 255) as u8 };
                    o[8 + i] = if signed { vb.clamp(-128, 127) as i8 as u8 } else { vb.clamp(0, 255) as u8 };
                }
                o
            });
            Ok(0)
        }
        I::SsePackusdw | I::Avx2Vpackusdw | I::SsePackssdw | I::Avx2Vpackssdw => {
            let signed = matches!(op, I::SsePackssdw | I::Avx2Vpackssdw);
            let is_v256 = matches!(op, I::Avx2Vpackusdw | I::Avx2Vpackssdw);
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u32x4(a), b16_to_u32x4(b));
                let mut o = [0u16; 8];
                for i in 0..4 {
                    let va = wa[i] as i32;
                    let vb = wb[i] as i32;
                    o[i] = if signed { va.clamp(-32768, 32767) as i16 as u16 } else { va.clamp(0, 65535) as u16 };
                    o[4 + i] = if signed { vb.clamp(-32768, 32767) as i16 as u16 } else { vb.clamp(0, 65535) as u16 };
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::SsePshufb | I::Avx2Vpshufb => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpshufb), vec_arg(0), vec_arg(1), |_, a, idx| {
                let mut o = [0u8; 16];
                for i in 0..16 {
                    o[i] = if (idx[i] & 0x80) != 0 { 0 } else { a[(idx[i] & 0x0F) as usize] };
                }
                o
            });
            Ok(0)
        }
        I::SsePshufd | I::Avx2Vpshufd => {
            vecs[dst.0 as usize] = x86_lane_un(matches!(op, I::Avx2Vpshufd), vec_arg(0), |_, a| {
                let wa = b16_to_u32x4(a);
                let mut o = [0u32; 4];
                for i in 0..4 {
                    o[i] = wa[((imm >> (i * 2)) & 3) as usize];
                }
                u32x4_to_b16(o)
            });
            Ok(0)
        }
        I::SsePshuflw | I::Avx2Vpshuflw => {
            vecs[dst.0 as usize] = x86_lane_un(matches!(op, I::Avx2Vpshuflw), vec_arg(0), |_, a| {
                let wa = b16_to_u16x8(a);
                let mut o = wa;
                for i in 0..4 {
                    o[i] = wa[((imm >> (i * 2)) & 3) as usize];
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::SsePshufhw | I::Avx2Vpshufhw => {
            vecs[dst.0 as usize] = x86_lane_un(matches!(op, I::Avx2Vpshufhw), vec_arg(0), |_, a| {
                let wa = b16_to_u16x8(a);
                let mut o = wa;
                for i in 0..4 {
                    o[4 + i] = wa[4 + ((imm >> (i * 2)) & 3) as usize];
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::SseShufps | I::Avx2Vshufps => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vshufps), vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u32x4(a), b16_to_u32x4(b));
                u32x4_to_b16([
                    wa[(imm & 3) as usize],
                    wa[((imm >> 2) & 3) as usize],
                    wb[((imm >> 4) & 3) as usize],
                    wb[((imm >> 6) & 3) as usize],
                ])
            });
            Ok(0)
        }
        I::SseShufpd | I::Avx2Vshufpd => {
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vshufpd), vec_arg(0), vec_arg(1), |lane, a, b| {
                let (wa, wb) = (b16_to_u64x2(a), b16_to_u64x2(b));
                let s = imm >> (lane * 2);
                u64x2_to_b16([wa[(s & 1) as usize], wb[((s >> 1) & 1) as usize]])
            });
            Ok(0)
        }
        I::SsePalignr | I::Avx2Vpalignr => {
            let s = imm as usize;
            vecs[dst.0 as usize] = x86_lane_bin(matches!(op, I::Avx2Vpalignr), vec_arg(0), vec_arg(1), |_, hi, lo| {
                let mut cat = [0u8; 32];
                cat[0..16].copy_from_slice(&lo);
                cat[16..32].copy_from_slice(&hi);
                let mut o = [0u8; 16];
                for i in 0..16 {
                    o[i] = if i + s < 32 { cat[i + s] } else { 0 };
                }
                o
            });
            Ok(0)
        }
        I::Avx2Vbroadcasti128U8 | I::Avx2Vbroadcasti128U32 | I::Avx2Vbroadcastf128F32 => {
            let a = vec_arg(0);
            vecs[dst.0 as usize] = [a[0], a[1], a[2], a[3], a[0], a[1], a[2], a[3]];
            Ok(0)
        }
        I::Avx2Vextracti128U8
        | I::Avx2Vextracti128U16
        | I::Avx2Vextracti128U32
        | I::Avx2Vextracti128U64
        | I::Avx2Vextractf128F32
        | I::Avx2Vextractf128F64 => {
            let a = vec_arg(0);
            let o = if (imm & 1) != 0 {
                [a[4], a[5], a[6], a[7], 0, 0, 0, 0]
            } else {
                [a[0], a[1], a[2], a[3], 0, 0, 0, 0]
            };
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::Avx2Vinserti128U8
        | I::Avx2Vinserti128U16
        | I::Avx2Vinserti128U32
        | I::Avx2Vinserti128U64
        | I::Avx2Vinsertf128F32
        | I::Avx2Vinsertf128F64 => {
            let mut o = vec_arg(0);
            let h = vec_arg(1);
            if (imm & 1) != 0 {
                o[4..8].copy_from_slice(&h[0..4]);
            } else {
                o[0..4].copy_from_slice(&h[0..4]);
            }
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::Avx2Vperm2i128 => {
            let (a, b) = (vec_arg(0), vec_arg(1));
            let pick = |ctrl: u8| -> [u32; 4] {
                if (ctrl & 0x08) != 0 {
                    [0; 4]
                } else {
                    match ctrl & 3 {
                        0 => [a[0], a[1], a[2], a[3]],
                        1 => [a[4], a[5], a[6], a[7]],
                        2 => [b[0], b[1], b[2], b[3]],
                        _ => [b[4], b[5], b[6], b[7]],
                    }
                }
            };
            let lo = pick(imm & 0x0F);
            let hi = pick((imm >> 4) & 0x0F);
            vecs[dst.0 as usize] = [lo[0], lo[1], lo[2], lo[3], hi[0], hi[1], hi[2], hi[3]];
            Ok(0)
        }
        I::Avx2Vpermq | I::Avx2Vpermpd => {
            let ab = v256_to_bytes(vec_arg(0));
            let mut q = [0u64; 4];
            for i in 0..4 {
                q[i] = u64::from_le_bytes(ab[i * 8..i * 8 + 8].try_into().unwrap());
            }
            let mut out = [0u8; 32];
            for i in 0..4 {
                let v = q[((imm >> (i * 2)) & 3) as usize];
                out[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes());
            }
            vecs[dst.0 as usize] = bytes_to_v256(out);
            Ok(0)
        }
        I::Avx2Vpermd | I::Avx2Vpermps => {
            let (idx, src) = (vec_arg(0), vec_arg(1));
            let mut o = [0u32; 8];
            for i in 0..8 {
                o[i] = src[(idx[i] & 7) as usize];
            }
            vecs[dst.0 as usize] = o;
            Ok(0)
        }
        I::SsePunpcklbw | I::Avx2Vpunpcklbw | I::SsePunpckhbw | I::Avx2Vpunpckhbw => {
            let hi = matches!(op, I::SsePunpckhbw | I::Avx2Vpunpckhbw);
            let is_v256 = matches!(op, I::Avx2Vpunpcklbw | I::Avx2Vpunpckhbw);
            let off = if hi { 8 } else { 0 };
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let mut o = [0u8; 16];
                for i in 0..8 {
                    o[i * 2] = a[off + i];
                    o[i * 2 + 1] = b[off + i];
                }
                o
            });
            Ok(0)
        }
        I::SsePunpcklwd | I::Avx2Vpunpcklwd | I::SsePunpckhwd | I::Avx2Vpunpckhwd => {
            let hi = matches!(op, I::SsePunpckhwd | I::Avx2Vpunpckhwd);
            let is_v256 = matches!(op, I::Avx2Vpunpcklwd | I::Avx2Vpunpckhwd);
            let off = if hi { 4 } else { 0 };
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u16x8(a), b16_to_u16x8(b));
                let mut o = [0u16; 8];
                for i in 0..4 {
                    o[i * 2] = wa[off + i];
                    o[i * 2 + 1] = wb[off + i];
                }
                u16x8_to_b16(o)
            });
            Ok(0)
        }
        I::SsePunpckldq
        | I::Avx2Vpunpckldq
        | I::SsePunpckhdq
        | I::Avx2Vpunpckhdq
        | I::SseUnpcklps
        | I::Avx2Vunpcklps
        | I::SseUnpckhps
        | I::Avx2Vunpckhps => {
            let hi = matches!(
                op,
                I::SsePunpckhdq | I::Avx2Vpunpckhdq | I::SseUnpckhps | I::Avx2Vunpckhps
            );
            let is_v256 = matches!(
                op,
                I::Avx2Vpunpckldq | I::Avx2Vpunpckhdq | I::Avx2Vunpcklps | I::Avx2Vunpckhps
            );
            let off = if hi { 2 } else { 0 };
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u32x4(a), b16_to_u32x4(b));
                u32x4_to_b16([wa[off], wb[off], wa[off + 1], wb[off + 1]])
            });
            Ok(0)
        }
        I::SsePunpcklqdq
        | I::Avx2Vpunpcklqdq
        | I::SsePunpckhqdq
        | I::Avx2Vpunpckhqdq
        | I::SseUnpcklpd
        | I::Avx2Vunpcklpd
        | I::SseUnpckhpd
        | I::Avx2Vunpckhpd => {
            let hi = matches!(
                op,
                I::SsePunpckhqdq | I::Avx2Vpunpckhqdq | I::SseUnpckhpd | I::Avx2Vunpckhpd
            );
            let is_v256 = matches!(
                op,
                I::Avx2Vpunpcklqdq | I::Avx2Vpunpckhqdq | I::Avx2Vunpcklpd | I::Avx2Vunpckhpd
            );
            let idx = if hi { 1 } else { 0 };
            vecs[dst.0 as usize] = x86_lane_bin(is_v256, vec_arg(0), vec_arg(1), |_, a, b| {
                let (wa, wb) = (b16_to_u64x2(a), b16_to_u64x2(b));
                u64x2_to_b16([wa[idx], wb[idx]])
            });
            Ok(0)
        }

        _ => Err(format!("interp_ir: unimplemented Op::AsmOp({op:?})")),
    }
}
