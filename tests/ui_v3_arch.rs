//! Verification suite for GPU `@uniform_skip`, Z-order tile sorting, and UI power governor.

use neoc::config::{CompileOptions, TargetArch};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;
use neoc::runtime::rt_ui_power_frame_report;

#[test]
fn test_v3_gpu_uniform_skip_msl_and_spirv() {
    let src = r#"
use gpu
use math

@repr(c)
struct TileRoot:
    out: GpuSliceRw[u32]

@gpu(compute, 64, 1, 1)
fn shade_tile(root: Gpu[TileRoot]):
    tid = gpu.thread_id().x
    @uniform_skip
    if tid < 16:
        root.out[tid] = 0xFFFFFFFF as u32

fn main() -> i32:
    return 0
"#;
    let tmp = std::path::Path::new("examples/_tmp_gpu_uniform_skip.neo");
    std::fs::write(tmp, src).unwrap();
    let mut opts = CompileOptions::default();
    opts.profile = neoc::config::CompileProfile::Native;
    let res = compile_file(tmp, opts);
    let _ = std::fs::remove_file(tmp);

    let res = res.unwrap_or_else(|e| panic!("GPU compile_file failed:\n{e}"));
    assert!(!res.index.gpu_shaders.is_empty(), "expected compiled GPU shader");
    for (_, sh) in &res.index.gpu_shaders {
        match sh {
            neoc::sema::CompiledShader::Msl(msl) => {
                assert!(
                    msl.contains("simd_any("),
                    "MSL shader must emit `simd_any(` for `@uniform_skip`: {msl}"
                );
            }
            neoc::sema::CompiledShader::Spirv(spv_bytes) => {
                let words: Vec<u32> = spv_bytes
                    .chunks_exact(4)
                    .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                    .collect();
                let has_vote_cap =
                    words.windows(2).any(|w| w[0] == ((2 << 16) | 17) && w[1] == 4428);
                let has_any_op = words.iter().any(|&w| (w & 0xFFFF) == 340);
                assert!(has_vote_cap, "SPIR-V must declare OpCapability GroupNonUniformVote (4428)");
                assert!(has_any_op, "SPIR-V must emit OpGroupNonUniformAny (340)");
            }
        }
    }
}

#[test]
fn test_v3_std_ui_z_order_sort() {
    let src = r#"
use ui.schema
use ui.tiles

fn main() -> i32:
    # Per-tile exact Z-order insertion sort
    mut prims = Table[UiPrim]()
    # Push high-Z popup FIRST (idx 0), low-Z background SECOND (idx 1)
    prims.push(UiPrim(x: 4.0, y: 4.0, w: 20.0, h: 20.0, color: UI_RED, z_key: pack_z_key(2, 0, 0), ..default))
    prims.push(UiPrim(x: 4.0, y: 4.0, w: 20.0, h: 20.0, color: UI_BLUE, z_key: pack_z_key(0, 0, 1), ..default))
    mut g = tile_grid_new(64, 64)
    tile_grid_mark_rect(mut g, 4.0, 4.0, 20.0, 20.0)
    tile_grid_bin_dirty(mut g, prims)
    assert(g.dirty_list.len == 1 && g.dirty_list[0] == 0)
    start = g.tile_offs[0] as u64
    # Low-Z background (idx 1) must be sorted BEFORE high-Z popup (idx 0)!
    assert(g.tile_prims[start] == 1)
    assert(g.tile_prims[start + 1] == 0)
    return 0
"#;
    let tmp = std::path::Path::new("examples/_tmp_ui_v3_arena_test.neo");
    std::fs::write(tmp, src).unwrap();
    let compiled = compile_file(tmp, CompileOptions::default());
    let _ = std::fs::remove_file(tmp);
    let compiled = compiled.unwrap_or_else(|e| panic!("compile_file failed:\n{e}"));
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    assert_eq!(jit.call_i32(compiled.linked.entry_offset.expect("entry")), 0);
}

#[test]
fn test_v3_power_governor_tiers_and_hysteresis() {
    assert_eq!(rt_ui_power_frame_report(0, 0), 0); // Sleep
    assert_eq!(rt_ui_power_frame_report(8, 200), 1); // CPU SIMD
    assert_eq!(rt_ui_power_frame_report(120, 4000), 2); // GPU + escalate QoS
    // 4 quiet frames de-escalate cleanly
    for _ in 0..4 {
        assert_eq!(rt_ui_power_frame_report(4, 150), 1);
    }
}

#[test]
fn test_v3_studio_demo_compiles_both_targets() {
    let demo = std::path::Path::new("examples/ui_studio_demo.neo");
    for arch in [TargetArch::AArch64, TargetArch::X86_64] {
        let mut opts = CompileOptions::default();
        opts.profile = neoc::config::CompileProfile::Native;
        opts.target = arch;
        let _compiled = compile_file(demo, opts)
            .unwrap_or_else(|e| panic!("ui_studio_demo.neo failed on {arch:?}:\n{e}"));
    }
}
