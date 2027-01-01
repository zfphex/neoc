//! End-to-end Stage 1 GPU integration tests: Neolang (`std/gpu.neo`) -> `noapi` -> Metal 4.

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
#[cfg(feature = "gpu")]
use neoc::link::jit::JitMemory;
use std::path::Path;
#[cfg(feature = "gpu")]
use std::sync::Mutex;

#[cfg(feature = "gpu")]
static GPU_LOCK: Mutex<()> = Mutex::new(());

fn native_opts() -> CompileOptions {
    CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    }
}

#[cfg(feature = "gpu")]
fn run_gpu_neo_jit(name: &str, src: &str) -> Result<i32, String> {
    let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());

    let dir = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("target/tmp")
        .join(name);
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

#[cfg(all(target_vendor = "apple", feature = "gpu"))]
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
    v5 = read_u32(out, 5 * 4)
    v11 = read_u32(out, 11 * 4)

    g.free_buffer(buf)
    g.wait_idle()
    g.gpu_destroy()
    return (v5 + v11) as i32
"##;

    let res = run_gpu_neo_jit("test_gpu_compute", src).expect("Neolang GPU compute JIT failed");
    assert_eq!(res, 72);
}

#[cfg(all(target_vendor = "apple", feature = "gpu"))]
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
            g.draw(vs, fs, DRAW_OPAQUE, empty, 0, 3)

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
    sb = arr[..].as_bytes()
    text = "é"
    utf8 = as_bytes(text)
    if utf8.len() != 2 || utf8[0] != 0xC3 || text.as_bytes()[1] != 0xA9:
        return -2
    if b.len() != 4 || ab.len() != 4 || sb.len() != 4:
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

#[cfg(all(target_vendor = "apple", feature = "gpu"))]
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

    if root.as_bytes().len() != 32 || in_buf.len() != 8 || root.input.len() != 8:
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
    return x.as_bytes().len()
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

#[cfg(feature = "gpu")]
#[test]
fn neolang_native_gpu_compute_shader_jit() {
    let src = r#"
use gpu
use math

@repr(c)
struct ComputeRoot:
    input: GpuSlice[u32]
    output: GpuSliceRw[u32]

@gpu
fn scale_add(x: u32) -> u32:
    return x * 5 + 3

@gpu(compute, 64, 1, 1)
fn run_kernel(root: Gpu[ComputeRoot]):
    gid = gpu.thread_id().x
    if (gid as u64) < root.input.len():
        root.output[gid] = scale_add(root.input[gid])

fn main() -> i32:
    mut g = gpu_create()
    cs = g.shader(run_kernel)

    vals: [u32, 6] = [1, 2, 3, 4, 5, 6]
    in_buf = GpuBuffer[u32](g, vals)
    out_buf = GpuBuffer[u32](g, 6)
    root = ComputeRoot(input: in_buf.slice(), output: out_buf.slice_rw())

    with g.submit_scope():
        g.dispatch(cs, root.as_bytes(), 6, 1, 1)

    g.wait_last()
    res = out_buf.read()
    # res[0] = 8, res[3] = 23, res[5] = 33 -> sum = 64
    total = (res[0] + res[3] + res[5]) as i32

    in_buf.free(g)
    out_buf.free(g)
    g.wait_idle()
    g.gpu_destroy()
    return total
"#;
    let res = run_gpu_neo_jit("test_native_gpu_compute", src)
        .expect("native @gpu(compute) shader JIT failed");
    assert_eq!(res, 64);
}

#[cfg(feature = "gpu")]
#[test]
fn neolang_native_gpu_raster_dual_math_and_bindless_jit() {
    let src = r#"
use gpu
use math

@repr(c)
struct Vertex:
    pos: f32x3
    color: f32x3

@repr(c)
struct DrawRoot:
    vertices: GpuSlice[Vertex]
    mvp: f32x4x4

struct VsOut:
    pos: f32x4
    color: f32x3

@gpu(vertex)
fn vs_main(root: Gpu[DrawRoot]) -> VsOut:
    v = root.vertices[gpu.vertex_id()]
    return VsOut(
        pos: root.mvp * f32x4(v.pos.x, v.pos.y, v.pos.z, 1.0),
        color: v.color,
    )

@gpu(fragment)
fn fs_main(inp: VsOut) -> f32x4:
    return f32x4(inp.color.x, inp.color.y, inp.color.z, 1.0)

fn main() -> i32:
    mut g = gpu_create()
    vs = g.shader(vs_main)
    fs = g.shader(fs_main)

    verts: [Vertex, 3] = [
        Vertex(pos: f32x3(-1.0, -1.0, 0.0), color: f32x3(0.0, 1.0, 0.0)),
        Vertex(pos: f32x3(3.0, -1.0, 0.0), color: f32x3(0.0, 1.0, 0.0)),
        Vertex(pos: f32x3(-1.0, 3.0, 0.0), color: f32x3(0.0, 1.0, 0.0)),
    ]
    vbuf = GpuBuffer[Vertex](g, verts)
    tex = g.texture_create(8, 8, FORMAT_RGBA8_UNORM, USAGE_COLOR | USAGE_SAMPLED)
    root = DrawRoot(vertices: vbuf.slice(), mvp: f32x4x4.identity())

    with g.submit_scope():
        with g.render_texture(tex, 0.0, 0.0, 0.0, 1.0):
            g.draw(vs, fs, DRAW_OPAQUE, root.as_bytes(), 0, 3)

    g.wait_last()

    mut pixels = Vec[u8]()
    mut i = 0
    loop i < 8 * 8 * 4:
        pixels.push(0)
        i += 1
    ok = g.texture_read(tex, mut pixels)

    # Center pixel (4, 4) should be R=0, G=255, B=0, A=255
    idx = (4 * 8 + 4) * 4
    r = pixels[idx] as i32
    gr = pixels[idx + 1] as i32
    a = pixels[idx + 3] as i32

    vbuf.free(g)
    g.free_texture(tex)
    g.wait_idle()
    g.gpu_destroy()
    if !ok:
        return -1
    return r + gr + a
"#;
    let res = run_gpu_neo_jit("test_native_gpu_raster", src)
        .expect("native @gpu(vertex)+@gpu(fragment) raster JIT failed");
    assert_eq!(res, 510);
}

#[cfg(target_vendor = "apple")]
#[test]
fn msl_branch_assignment_updates_outer_local() {
    use neoc::driver::compile_source;
    use neoc::sema::CompiledShader;

    let src = r#"
struct Root:
    pixels: GpuSliceRw[u32]

@gpu(compute)
fn paint(root: Gpu[Root]):
    mut color: u32 = 0
    if root.pixels.len() > 0:
        sample_color = root.pixels[0]
        color = sample_color
        root.pixels[0] = color
"#;
    let prog = compile_source("<test>", src, native_opts())
        .unwrap_or_else(|d| panic!("shader compilation failed: {:?}", d.items()));
    let CompiledShader::Msl(msl) = &prog.index.gpu_shaders[0].1 else {
        panic!("expected Metal shader");
    };
    assert!(msl.contains("uint _v_sample_color = "), "{msl}");
    assert!(
        msl.lines()
            .any(|line| line.trim() == "_v_color = _v_sample_color;"),
        "{msl}"
    );
}

#[test]
fn neolang_gpu_attr_restrictions_rejected() {
    use neoc::driver::compile_source;

    // 1. Writing through read-only GpuSlice[T] is rejected
    let ro_write = r#"
struct R:
    s: GpuSlice[u32]

@gpu(compute)
fn bad(r: Gpu[R]):
    r.s[0] = 1
"#;
    let err = compile_source("<test>", ro_write, native_opts())
        .err()
        .expect("writing through GpuSlice[u32] must fail");
    assert!(
        err.has_rule("gpu.types.ptrs"),
        "expected gpu.types.ptrs, got: {:?}",
        err.items()
    );

    // 2. Recursion inside @gpu is rejected
    let rec = r#"
@gpu
fn rec(x: u32) -> u32:
    if x == 0:
        return 0
    return rec(x - 1)

@gpu(compute)
fn entry():
    _ = rec(3)
"#;
    let err = compile_source("<test>", rec, native_opts())
        .err()
        .expect("recursion inside @gpu must fail");
    assert!(
        err.has_rule("gpu.restrictions"),
        "expected gpu.restrictions, got: {:?}",
        err.items()
    );

    // 3. Mutual recursion inside @gpu is rejected (must not stack overflow)
    let mutual_rec = r#"
@gpu
fn even(x: u32) -> u32:
    if x == 0:
        return 1
    return odd(x - 1)

@gpu
fn odd(x: u32) -> u32:
    if x == 0:
        return 0
    return even(x - 1)

@gpu(compute)
fn entry():
    _ = even(3)
"#;
    let err = compile_source("<test>", mutual_rec, native_opts())
        .err()
        .expect("mutual recursion inside @gpu must fail");
    assert!(
        err.has_rule("gpu.restrictions"),
        "expected gpu.restrictions, got: {:?}",
        err.items()
    );

    // 4. Calling @gpu function directly from CPU is rejected
    let cpu_call = r#"
@gpu(compute)
fn k():
    return

fn main() -> i32:
    k()
    return 0
"#;
    let err = compile_source("<test>", cpu_call, native_opts())
        .err()
        .expect("CPU calling @gpu fn directly must fail");
    assert!(
        err.has_rule("gpu.attr.entries"),
        "expected gpu.attr.entries, got: {:?}",
        err.items()
    );
}

#[cfg(feature = "gpu")]
#[test]
fn neolang_native_gpu_bindless_textures_and_control_flow_jit() {
    let src = r#"
use gpu
use math

@repr(c)
struct TexRoot:
    dst: Tex2dRw
    src: Tex2d
    samp: SamplerId
    out_buf: GpuSliceRw[u32]

@gpu(compute, 4, 4, 1)
fn fill_tex(root: Gpu[TexRoot]):
    tid = gpu.thread_id()
    if tid.x < 4 && tid.y < 4:
        c = i32x2(tid.x as i32, tid.y as i32)
        root.dst.write(c, f32x4(0.25, 0.5, 0.75, 1.0))

@gpu(compute, 1, 1, 1)
fn read_and_sample(root: Gpu[TexRoot]):
    tid = gpu.thread_id()
    if tid.x == 0:
        px = root.dst.read(i32x2(2, 2))
        sp = root.src.sample(root.samp, f32x2(0.5, 0.5))
        mut acc: u32 = 0
        loop i in 0..4:
            if i == 1:
                continue
            acc += (i as u32)
        gpu.group_barrier()
        # px.y ~= 0.5 (-> 50), sp.z ~= 0.75 (-> 75), acc = 0 + 2 + 3 = 5 => total 130
        a = (px.y * 100.0 + 0.5) as u32
        b = (sp.z * 100.0 + 0.5) as u32
        root.out_buf[0] = a + b + acc

fn main() -> i32:
    mut g = gpu_create()
    cs_fill = g.shader(fill_tex)
    cs_read = g.shader(read_and_sample)

    tex = g.texture_create(4, 4, FORMAT_RGBA8_UNORM, USAGE_STORAGE | USAGE_SAMPLED)
    samp = g.sampler_create()
    out_buf = GpuBuffer[u32](g, 4)

    root = TexRoot(
        dst: tex.storage(),
        src: tex.sampled(),
        samp: samp.sampler_id(),
        out_buf: out_buf.slice_rw(),
    )

    with g.submit_scope():
        g.dispatch(cs_fill, root.as_bytes(), 4, 4, 1)
        g.barrier()
        g.dispatch(cs_read, root.as_bytes(), 1, 1, 1)

    g.wait_last()
    res = out_buf.read()
    total = res[0] as i32

    out_buf.free(g)
    g.free_sampler(samp)
    g.free_texture(tex)
    g.wait_idle()
    g.gpu_destroy()
    return total
"#;
    let res = run_gpu_neo_jit("test_native_gpu_bindless_cf", src)
        .expect("native @gpu bindless texture + control flow JIT failed");
    assert_eq!(res, 130);
}

#[cfg(not(target_vendor = "apple"))]
#[test]
fn spirv_modules_pass_spirv_val() {
    use neoc::sema::CompiledShader;
    use std::process::Command;

    if Command::new("spirv-val").arg("--version").output().is_err() {
        return;
    }

    let validate = |name: &str, src: &str, profile: CompileProfile| {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("target/tmp");
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join(format!("{name}.neo"));
        std::fs::write(&file, src).unwrap();
        let opts = CompileOptions {
            profile,
            ..CompileOptions::default()
        };
        let prog = compile_file(&file, opts)
            .unwrap_or_else(|d| panic!("{name} failed to compile: {:?}", d.items()));
        assert!(!prog.index.gpu_shaders.is_empty());
        for (fid, sh) in &prog.index.gpu_shaders {
            let CompiledShader::Spirv(bytes) = sh else {
                panic!("expected SPIR-V shader on non-Apple target");
            };
            let spv_path = dir.join(format!("{name}_{}.spv", fid.0));
            std::fs::write(&spv_path, bytes).unwrap();
            let out = Command::new("spirv-val")
                .args(["--target-env", "vulkan1.3", "--scalar-block-layout"])
                .arg(&spv_path)
                .output()
                .expect("failed to invoke spirv-val");
            assert!(
                out.status.success(),
                "spirv-val failed for {name} fn {}:\n{}",
                fid.0,
                String::from_utf8_lossy(&out.stderr)
            );
        }
    };

    let compute_and_raster = r#"
use math

@repr(c)
struct Vertex:
    pos: f32x3
    color: f32x3

@repr(c)
struct Root:
    verts: GpuSlice[Vertex]
    out_vals: GpuSliceRw[u32]
    mvp: f32x4x4

struct VsOut:
    pos: f32x4
    color: f32x3

@gpu
fn helper(x: u32) -> u32:
    mut acc = x
    loop i in 0..4:
        acc += (i as u32)
    return acc

@gpu(compute, 64, 1, 1)
fn comp_main(r: Gpu[Root]):
    gid = gpu.thread_id().x
    if (gid as u64) < r.out_vals.len():
        r.out_vals[gid] = helper(gid)
    gpu.group_barrier()

@gpu(vertex)
fn vert_main(r: Gpu[Root]) -> VsOut:
    v = r.verts[gpu.vertex_id()]
    return VsOut(
        pos: r.mvp * f32x4(v.pos.x, v.pos.y, v.pos.z, 1.0),
        color: v.color,
    )

@gpu(fragment)
fn frag_main(inp: VsOut) -> f32x4:
    return f32x4(inp.color.x, inp.color.y, inp.color.z, 1.0)
"#;

    let bindless = r#"
use gpu
use math

@repr(c)
struct TexRoot:
    dst: Tex2dRw
    src: Tex2d
    samp: SamplerId

@gpu(compute, 4, 4, 1)
fn rw_tex(r: Gpu[TexRoot]):
    tid = gpu.thread_id()
    c = i32x2(tid.x as i32, tid.y as i32)
    v = r.src.sample(r.samp, f32x2(0.5, 0.5))
    old = r.dst.read(c)
    r.dst.write(c, v + old)
"#;

    validate("spv_native", compute_and_raster, CompileProfile::Native);
    validate("spv_sandbox", compute_and_raster, CompileProfile::Sandbox);
    validate("spv_bindless", bindless, CompileProfile::Native);
}

#[test]
fn neolang_gpu_multi_file_package_compilation() {
    use neoc::driver::compile_package;
    let tmp = std::env::temp_dir().join("neoc_gpu_multi_pkg_test");
    let _ = std::fs::remove_dir_all(&tmp);
    std::fs::create_dir_all(tmp.join("geom")).unwrap();
    std::fs::write(
        tmp.join("geom/ops.neo"),
        "fn double_val(x: f32) -> f32:\n    return x * 2.0\n",
    )
    .unwrap();
    std::fs::write(
        tmp.join("main.neo"),
        r#"
use geom
use math

@repr(c)
struct Root:
    data: GpuSliceRw[f32]

@gpu(compute, 64, 1, 1)
fn scale_kernel(r: Gpu[Root]):
    i = gpu.thread_id().x
    if i < r.data.len() as u32:
        r.data[i] = geom.double_val(r.data[i])

fn main() -> i32:
    return geom.double_val(21.0) as i32
"#,
    )
    .unwrap();

    let prog = compile_package(&tmp, CompileOptions::default()).unwrap_or_else(|d| {
        panic!("multi-file GPU package failed: {:?}", d.items());
    });
    assert!(prog.index.has_gpu_fns);
    assert_eq!(
        prog.index.gpu_shaders.len(),
        1,
        "expected 1 compiled shader from multi-file package"
    );
    let jit = neoc::link::jit::JitMemory::from_code(&prog.linked.code).unwrap();
    assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 42);
    let _ = std::fs::remove_dir_all(&tmp);
}

#[test]
fn test_ch10_gpu_atomics_static_samplers_and_tex_dims() {
    let src = r#"
use gpu
use math

@repr(c)
struct AtomicRoot:
    counters: GpuRw[u32]
    count: u32

@gpu(compute, 64, 1, 1)
fn atomic_sum_kernel(r: Gpu[AtomicRoot]):
    i = gpu.thread_id().x
    if i < r.count:
        _ = r.counters.atomic_add(0, 1)
        _ = r.counters.atomic_max(1, i)

@repr(c)
struct TexRoot:
    t3d: Tex3d
    tarr: Tex2dArray
    tcube: TexCube
    samp: SamplerId
    out: GpuRw[f32x4]

@gpu(compute, 1, 1, 1)
fn tex_dims_kernel(r: Gpu[TexRoot]):
    c0 = r.t3d.sample(r.samp, f32x3(0.5, 0.5, 0.5))
    c1 = r.tarr.sample(r.samp, f32x2(0.5, 0.5), 0)
    c2 = r.tcube.sample(r.samp, f32x3(0.0, 1.0, 0.0))
    r.out[0] = c0 + c1 + c2

fn main() -> i32:
    # Verify static SamplerId constants & helper + DrawState enum
    if (SAMPLER_LINEAR_CLAMP as u32) != 0 || (SAMPLER_NEAREST_MIRROR as u32) != 11:
        return 1
    if (static_sampler_id(true, true, 2) as u32) != 11:
        return 2
    if (DrawState.Opaque as u64) != DRAW_OPAQUE || (DrawState.DepthWrite as u64) != DRAW_DEPTH_WRITE:
        return 3

    mut g = gpu_create()
    if g.handle is None:
        return 0
    cs = g.shader(atomic_sum_kernel)
    _ = prewarm_compute(g, cs)
    mut init_vals = Vec[u32]()
    init_vals.push(0)
    init_vals.push(0)
    buf = GpuBuffer[u32](g, init_vals[..])
    root = AtomicRoot(buf.ptr_rw(), 128)
    with g.submit_scope():
        g.dispatch(cs, as_bytes(root), 128, 1, 1)
    wait_last(g)
    res = buf.read()
    buf.free(g)
    gpu_destroy(g)
    if res[0] != 128 || res[1] != 127:
        return 4
    return 0
"#;
    let tmp = std::env::temp_dir().join("neoc_ch10_gpu_atomics.neo");
    std::fs::write(&tmp, src).unwrap();
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let prog = compile_file(&tmp, opts).unwrap_or_else(|e| panic!("compile failed:\n{}", e.render()));
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(prog.index.gpu_shaders.len(), 2);
    #[cfg(feature = "gpu")]
    {
        let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let jit = JitMemory::from_code(&prog.linked.code).unwrap();
        assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 0);
    }
}

#[test]
fn test_gpu_bitwise_and_rem_compound_assigns() {
    let src = r#"
use gpu

@repr(c)
struct BitRoot:
    out: GpuRw[u32]

@gpu(compute, 1, 1, 1)
fn bitwise_compound_kernel(r: Gpu[BitRoot]):
    mut x: u32 = 0xF0
    x |= 0x0F
    x &= 0x5A
    x ^= 0xFF
    x <<= 2
    x >>= 1
    x %= 100
    r.out[0] = x

fn main() -> i32:
    mut g = gpu_create()
    if g.handle is None:
        return 0
    cs = g.shader(bitwise_compound_kernel)
    buf = GpuBuffer[u32](g, 1)
    root = BitRoot(buf.ptr_rw())
    with g.submit_scope():
        g.dispatch(cs, as_bytes(root), 1, 1, 1)
    wait_last(g)
    res = buf.read()
    buf.free(g)
    gpu_destroy(g)
    return res[0] as i32
"#;
    let tmp = std::env::temp_dir().join("neoc_gpu_bitwise_compound.neo");
    std::fs::write(&tmp, src).unwrap();
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let prog = compile_file(&tmp, opts).unwrap_or_else(|e| panic!("compile failed:\n{}", e.render()));
    let _ = std::fs::remove_file(&tmp);
    assert_eq!(prog.index.gpu_shaders.len(), 1);
    #[cfg(target_vendor = "apple")]
    {
        let (_, neoc::sema::CompiledShader::Msl(msl)) = &prog.index.gpu_shaders[0] else {
            panic!("expected MSL shader on Apple target");
        };
        for op in [" |= ", " &= ", " ^= ", " <<= ", " >>= ", " %= "] {
            assert!(msl.contains(op), "expected `{op}` in generated MSL:\n{msl}");
        }
    }
    #[cfg(feature = "gpu")]
    {
        let _guard = GPU_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let jit = JitMemory::from_code(&prog.linked.code).unwrap();
        assert_eq!(jit.call_i32(prog.linked.entry_offset.unwrap()), 30);
    }
}
