//! End-to-end Stage 1 GPU integration tests: Neolang (`std/gpu.neo`) -> `noapi` -> Metal 4.

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;
use std::path::Path;

fn native_opts() -> CompileOptions {
    CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    }
}

fn run_gpu_neo_jit(name: &str, src: &str) -> Result<i32, String> {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp");
    std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
    let file = dir.join(format!("{name}.neo"));
    std::fs::write(&file, src).map_err(|e| e.to_string())?;
    let compiled = compile_file(&file, native_opts()).map_err(|d| format!("{:?}", d.items()))?;
    let entry = compiled
        .linked
        .entry_offset
        .ok_or_else(|| "no `main` function found".to_string())?;
    let jit = JitMemory::from_code(&compiled.linked.code)?;
    Ok(jit.call_i32(entry))
}

#[test]
fn neolang_gpu_compute_and_barrier_jit() {
    let src = r##"
use gpu

@repr(c)
struct ComputeRoot:
    data: u64
    count: u32
    pad: u32

fn read_u32(b: [u8], off: u64) -> u32:
    b0 = b[off] as u32
    b1 = (b[off + 1] as u32) << 8
    b2 = (b[off + 2] as u32) << 16
    b3 = (b[off + 3] as u32) << 24
    return b0 | b1 | b2 | b3

fn main() -> i32:
    mut g = gpu_create()
    msl = "#include <metal_stdlib>\nusing namespace metal;\nstruct Root { device uint* data; uint count; };\nkernel void s1(constant Root& r [[buffer(0)]], uint gid [[thread_position_in_grid]]) { if (gid < r.count) r.data[gid] = gid + 10; }\nkernel void s2(constant Root& r [[buffer(0)]], uint gid [[thread_position_in_grid]]) { if (gid < r.count) r.data[gid] = r.data[gid] * 2; }\n"

    s1 = g.shader_compute("s1", msl, 64, 1, 1)
    s2 = g.shader_compute("s2", msl, 64, 1, 1)
    buf = g.buffer_alloc(16 * 4, 16)
    root = ComputeRoot(data: buf.gpu_addr, count: 16, pad: 0)

    with g.submit_scope():
        g.dispatch(s1, root.as_bytes(), 16, 1, 1)
        g.barrier()
        g.dispatch(s2, root.as_bytes(), 16, 1, 1)

    g.wait_last()

    mut out = Vec[u8]()
    mut i = 0
    loop i < 64:
        out.push(0)
        i += 1
    buf.read_bytes(0, mut out)

    # element 5 should be (5 + 10) * 2 = 30, element 11 should be (11 + 10) * 2 = 42
    v5 = read_u32(out.as_slice(), 5 * 4)
    v11 = read_u32(out.as_slice(), 11 * 4)

    g.free_buffer(buf)
    g.wait_idle()
    g.gpu_destroy()
    return (v5 + v11) as i32
"##;

    let res = run_gpu_neo_jit("test_gpu_compute", src).expect("Neolang GPU compute JIT failed");
    assert_eq!(res, 72);
}

#[test]
fn neolang_gpu_offscreen_raster_jit() {
    let src = r##"
use gpu

fn main() -> i32:
    mut g = gpu_create()
    msl = "#include <metal_stdlib>\nusing namespace metal;\nstruct VsOut { float4 pos [[position]]; };\nvertex VsOut vs_main(uint vid [[vertex_id]]) {\n    float2 pts[3] = { float2(-1.0, -1.0), float2(3.0, -1.0), float2(-1.0, 3.0) };\n    VsOut o; o.pos = float4(pts[vid], 0.0, 1.0); return o;\n}\nfragment float4 fs_main(VsOut in [[stage_in]]) { return float4(1.0, 0.0, 0.0, 1.0); }\n"

    vs = g.shader_vertex("vs_main", msl)
    fs = g.shader_fragment("fs_main", msl)
    tex = g.texture_create(8, 8, FORMAT_RGBA8_UNORM, USAGE_COLOR | USAGE_SAMPLED)
    mut empty = Vec[u8]()

    with g.submit_scope():
        with g.render_texture(tex, 0.0, 0.0, 0.0, 1.0):
            g.draw(vs, fs, DRAW_OPAQUE, empty.as_slice(), 0, 3)

    g.wait_last()

    mut pixels = Vec[u8]()
    mut i = 0
    loop i < 8 * 8 * 4:
        pixels.push(0)
        i += 1
    ok = g.texture_read(tex, mut pixels)

    # Center pixel (4, 4) should be R=255, G=0, B=0, A=255
    idx = (4 * 8 + 4) * 4
    r = pixels[idx] as i32
    gr = pixels[idx + 1] as i32
    a = pixels[idx + 3] as i32

    g.free_texture(tex)
    g.wait_idle()
    g.gpu_destroy()
    if !ok:
        return -1
    return r + gr + a
"##;

    let res = run_gpu_neo_jit("test_gpu_raster", src).expect("Neolang GPU raster JIT failed");
    assert_eq!(res, 510);
}

#[test]
fn neolang_gpu_triangle_example_compiles_native_and_rejects_sandbox() {
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    let tri = manifest.join("examples/gpu_triangle.neo");

    // Native profile compiles cleanly
    compile_file(&tri, native_opts()).expect("examples/gpu_triangle.neo must compile in native profile");

    // Sandbox profile must reject `use gpu` (extern/unsafe/Ptr quarantine)
    let sandbox_res = compile_file(
        &tri,
        CompileOptions {
            profile: CompileProfile::Sandbox,
            ..CompileOptions::default()
        },
    );
    assert!(
        sandbox_res.is_err(),
        "examples/gpu_triangle.neo must be rejected in sandbox profile"
    );
}

#[test]
fn as_bytes_pod_struct_array_slice_and_rejects_non_pod() {
    use neoc::driver::{compile_source, run_jit_i32};

    // Allowed in sandbox profile with zero unsafe!
    let ok_src = r#"
@repr(c)
struct Pair:
    a: u16
    b: u16

fn main() -> i32:
    p = Pair(a: 0x0201, b: 0x0403)
    b = p.as_bytes()
    arr: [u16, 2] = [0x0605, 0x0807]
    ab = as_bytes(arr)
    sb = arr.as_slice().as_bytes()
    if b.len != 4 || ab.len != 4 || sb.len != 4:
        return -1
    return (b[0] as i32) + (b[3] as i32) + (ab[0] as i32) + (sb[3] as i32)
"#;
    let sandbox_opts = CompileOptions {
        profile: CompileProfile::Sandbox,
        ..CompileOptions::default()
    };
    let val = run_jit_i32(ok_src, sandbox_opts).expect("as_bytes must work in sandbox profile");
    assert_eq!(val, 1 + 4 + 5 + 8);

    // Must reject non-POD types containing str/heap handles
    let bad_src = r#"
struct NonPod:
    name: str

fn main() -> i32:
    x = NonPod(name: "hi")
    _ = x.as_bytes()
    return 0
"#;
    let err = compile_source("<test>", bad_src, sandbox_opts)
        .err()
        .expect("as_bytes on NonPod must fail");
    assert!(
        err.has_rule("builtins.as_bytes"),
        "expected builtins.as_bytes diagnostic, got: {:?}",
        err.items()
    );
}

#[test]
fn neolang_gpu_typed_buffer_slice_compute_jit() {
    let src = r##"
use gpu

@repr(c)
struct SliceComputeRoot:
    input: GpuSlice[u32]
    output: GpuSliceRw[u32]

fn main() -> i32:
    mut g = gpu_create()
    msl = "#include <metal_stdlib>\nusing namespace metal;\nstruct U32Slice { device const uint* ptr; ulong len; };\nstruct U32SliceRw { device uint* ptr; ulong len; };\nstruct Root { U32Slice input; U32SliceRw output; };\nkernel void mul3(constant Root& r [[buffer(0)]], uint gid [[thread_position_in_grid]]) { if (gid < r.input.len) r.output.ptr[gid] = r.input.ptr[gid] * 3 + 1; }\n"

    cs = g.shader_compute("mul3", msl, 64, 1, 1)

    init_vals: [u32, 8] = [1, 2, 3, 4, 5, 6, 7, 8]
    in_buf = GpuBuffer[u32](g, init_vals)
    patch: [u32, 1] = [20]
    in_buf.write(2, patch)

    out_buf = GpuBuffer[u32](g, 8)
    root = SliceComputeRoot(input: in_buf.slice(), output: out_buf.slice_rw())

    if root.as_bytes().len != 32 || in_buf.len != 8 || root.input.len != 8:
        return -1

    with g.submit_scope():
        g.dispatch(cs, root.as_bytes(), 8, 1, 1)

    g.wait_last()

    res = out_buf.read()
    # res[0] = 1*3+1 = 4, res[2] = 20*3+1 = 61, res[7] = 8*3+1 = 25 -> sum = 90
    total = (res[0] + res[2] + res[7]) as i32

    in_buf.free(g)
    out_buf.free(g)
    g.wait_idle()
    g.gpu_destroy()
    return total
"##;

    let res = run_gpu_neo_jit("test_gpu_typed_buffer_slice", src)
        .expect("typed GpuBuffer/GpuSlice compute JIT failed");
    assert_eq!(res, 90);
}

#[test]
fn neolang_gpu_types_layout_and_safety_checks() {
    use neoc::driver::compile_source;

    // 1. Host CPU cannot index Gpu[T] or GpuSlice[T]
    let host_index_ptr = r#"
fn bad(p: Gpu[f32]) -> f32:
    return p[0]
"#;
    let err = compile_source("<test>", host_index_ptr, native_opts())
        .err()
        .expect("host indexing Gpu[f32] must fail");
    assert!(
        err.has_rule("gpu.types.ptrs"),
        "expected gpu.types.ptrs diagnostic, got: {:?}",
        err.items()
    );

    let host_index_slice = r#"
fn bad(s: GpuSlice[f32]) -> f32:
    return s[0]
"#;
    let err = compile_source("<test>", host_index_slice, native_opts())
        .err()
        .expect("host indexing GpuSlice[f32] must fail");
    assert!(
        err.has_rule("gpu.types.ptrs"),
        "expected gpu.types.ptrs diagnostic, got: {:?}",
        err.items()
    );

    // 2. Non-POD element types must be rejected
    let non_pod = r#"
fn bad(p: Gpu[Vec[i32]]):
    _ = p.addr()
"#;
    let err = compile_source("<test>", non_pod, native_opts())
        .err()
        .expect("Gpu[Vec[i32]] must fail POD check");
    assert!(
        err.has_rule("gpu.types.ptrs"),
        "expected gpu.types.ptrs diagnostic, got: {:?}",
        err.items()
    );

    // 3. Gpu[T] and GpuRw[T] are distinct types
    let ro_to_rw = r#"
fn take_rw(p: GpuRw[f32]) -> u64:
    return p.addr()

fn bad(p: Gpu[f32]) -> u64:
    return take_rw(p)
"#;
    assert!(
        compile_source("<test>", ro_to_rw, native_opts()).is_err(),
        "passing Gpu[f32] to GpuRw[f32] must fail type check"
    );

    // 4. Sizes match noapi: Gpu[T] = 8B, GpuSlice[T] = 16B
    let layout_src = r#"
@repr(c)
struct GpuLayoutCheck:
    p: Gpu[f32]
    s: GpuSlice[f32]

fn check_size(x: GpuLayoutCheck) -> u64:
    return x.as_bytes().len
"#;
    let prog = compile_source("<test>", layout_src, native_opts())
        .expect("GpuLayoutCheck must compile");
    let meta = prog
        .index
        .types
        .iter()
        .find(|m| {
            m.name != neoc::span::SymId::INVALID
                && prog.index.interner.resolve(m.name) == "GpuLayoutCheck"
        })
        .expect("GpuLayoutCheck TypeMeta");
    assert_eq!(meta.size, 24);
    assert_eq!(meta.align, 8);
}
