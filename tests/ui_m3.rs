#[cfg(feature = "gpu")]
use neoc::config::{CompileOptions, CompileProfile};
#[cfg(feature = "gpu")]
use neoc::driver::compile_file;
#[cfg(feature = "gpu")]
use neoc::link::jit::JitMemory;

#[cfg(feature = "gpu")]
#[test]
fn test_std_ui_m3_cpu_gpu_pixel_parity_and_idle_zero_wakeup() {
    let src = r#"
use gpu
use ui.schema
use ui.tiles
use ui.layout
use ui.render_cpu
use ui.render_gpu

fn abs_i32(v: i32) -> i32:
    if v < 0:
        return -v
    return v

fn main() -> i32:
    mut ui = ui_new(128, 128, 1.0)
    mut cpu = cpu_renderer_new(128, 128, UI_DARK_BG)
    mut g = gpu_create()
    mut gpu_r = gpu_renderer_new(mut g, 128, 128, UI_DARK_BG)

    # Render a centered scene with rounded rectangles + border
    ui_begin_frame(mut ui, 128, 128, -1.0, -1.0, false, false)
    tile_grid_mark_all_dirty(mut ui.tiles)
    with ui.center():
        with ui.flow_right(10.0, 0.0):
            ui_badge(mut ui, 40.0, 36.0, UI_RED, UI_WHITE, 2.0, 8.0)
            ui_badge(mut ui, 40.0, 36.0, UI_BLUE, UI_GREEN, 1.5, 6.0)
    ui_end_frame(mut ui)

    cpu_tiles = cpu_render_dirty_tiles(mut cpu, ui.tiles, ui.prims)
    gpu_tiles = gpu_render_dirty_tiles(mut gpu_r, mut g, ui.tiles, ui.prims)
    assert(cpu_tiles == gpu_tiles && gpu_tiles > 0)

    # Read back GPU RGBA8_UNORM texture and compare every pixel against CPU ARGB8888 backing buffer
    mut gpu_bytes = Vec[u8]()
    gpu_bytes.resize(128 * 128 * 4, 0)
    ok = g.texture_read(gpu_r.surface_tex, mut gpu_bytes)
    assert(ok)

    mut max_delta: i32 = 0
    mut i: u64 = 0
    loop i < 128 * 128:
        cpx = cpu.pixels[i]
        cr = ((cpx >> 16) & 0xFF) as i32
        cg = ((cpx >> 8) & 0xFF) as i32
        cb = (cpx & 0xFF) as i32
        ca = ((cpx >> 24) & 0xFF) as i32

        gr = gpu_bytes[i * 4] as i32
        gg = gpu_bytes[i * 4 + 1] as i32
        gb = gpu_bytes[i * 4 + 2] as i32
        ga = gpu_bytes[i * 4 + 3] as i32

        dr = abs_i32(cr - gr)
        dg = abs_i32(cg - gg)
        db = abs_i32(cb - gb)
        da = abs_i32(ca - ga)
        if dr > max_delta:
            max_delta = dr
        if dg > max_delta:
            max_delta = dg
        if db > max_delta:
            max_delta = db
        if da > max_delta:
            max_delta = da
        i += 1

    # CPU/GPU parity contract: max per-channel delta <= 1/255
    assert(max_delta <= 1)

    # Idle frame: clearing dirty tiles must return 0 (0 GPU wakeup)
    tile_grid_clear_dirty(mut ui.tiles)
    idle_gpu = gpu_render_dirty_tiles(mut gpu_r, mut g, ui.tiles, ui.prims)
    assert(idle_gpu == 0)

    gpu_renderer_free(mut gpu_r, mut g)
    g.wait_idle()
    g.gpu_destroy()
    return 0
"#;

    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_m3_test.neo");
    std::fs::write(&ws_tmp, src).expect("write ws temp neo file");
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let res = compile_file(&ws_tmp, opts);
    let _ = std::fs::remove_file(&ws_tmp);

    let compiled = match res {
        Ok(c) => c,
        Err(e) => panic!("ui_m3 compile_file failed:\n{e}"),
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let exit_code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(exit_code, 0);
}
