//! Release-mode UI Profiling & CPU/GPU Crossover Benchmark (`ui_bench`).
//!
//! Run with: `cargo run --release --bin ui_bench`
//! Measures:
//!   1. Idle hover gate (`ui_idle_check`) & `@ui` auto-skip latency (ns/op & cycles/op).
//!   2. 10,000-row clipped `virtual_list` scroll + layout + binning + rasterization.
//!   3. CPU SIMD dirty-tile rasterization + DamageRect blit vs GPU `@gpu(compute, 8, 8, 1)`
//!      sweep across dirty tile counts (1..full screen) at 1280x720 and 1920x1080 to find
//!      the exact hardware CPU/GPU crossover point.

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;

const BENCH_SRC: &str = r#"
use gpu
use ui.schema
use ui.tiles
use ui.font_atlas
use ui.layout
use ui.render_cpu
use ui.render_gpu

extern:
    fn neowin_clock_us() -> i64

fn clock_us() -> i64:
    unsafe:
        return neowin_clock_us()

@state
struct BenchState:
    counter: i32 = 0

@ui
fn bench_panel(mut ui: Ui, mut st: BenchState):
    _ = st.counter
    ui_rect(mut ui, 40.0, 20.0, UI_BLUE, 4.0)

# Simulates a CPU DamageRect blit of dirty 32x32 tiles from `src` to a persistent window framebuffer `dst`.
fn cpu_damage_rect_blit(src: [u32], mut dst: mut [u32], g: TileGrid):
    dirty_cnt = g.dirty_list.len
    w_u32 = g.width
    h_u32 = g.height
    mut di: u64 = 0
    loop di < dirty_cnt:
        tidx = g.dirty_list[di]
        tx = tidx % g.cols
        ty = tidx / g.cols
        tile_x0 = tx << 5
        tile_y0 = ty << 5
        mut copy_w: u32 = 32
        if tile_x0 + 32 > w_u32:
            copy_w = w_u32 - tile_x0
        mut copy_h: u32 = 32
        if tile_y0 + 32 > h_u32:
            copy_h = h_u32 - tile_y0
        mut row: u32 = 0
        loop row < copy_h:
            off = ((tile_y0 + row) * w_u32 + tile_x0) as i64
            if copy_w == 32:
                simd loop x in 0..32:
                    dst[off + x] = src[off + x]
            else:
                mut x: i64 = 0
                cw = copy_w as i64
                loop x < cw:
                    dst[off + x] = src[off + x]
                    x += 1
            row += 1
        di += 1

# Builds a realistic desktop UI scene (rounded cards + borders + subpixel-AA text) filling `w x h`.
fn build_desktop_scene(mut ui: Ui, mut f: UiFont, w: u32, h: u32):
    ui_begin_frame(mut ui, w, h, -1.0, -1.0, false, false)
    cols = (w / 160) as i32
    rows = (h / 72) as i32
    with ui.flow_down(8.0, 8.0):
        mut r: i32 = 0
        loop r < rows:
            with ui.flow_right(8.0, 0.0):
                mut c: i32 = 0
                loop c < cols:
                    _ = ui_button_label(mut ui, mut f, "Metric Card", 14.0, 148.0, 56.0, UI_PANEL_BG, UI_ACCENT, UI_WHITE, 8.0)
                    c += 1
            r += 1
    ui_end_frame(mut ui)

fn mark_n_tiles(mut g: TileGrid, n: u32):
    tile_grid_clear_dirty(mut g)
    mut count = n
    if count > g.num_tiles:
        count = g.num_tiles
    mut i: u32 = 0
    loop i < count:
        w_idx = (i >> 6) as u64
        bit = (1 as u64) << ((i & 63) as u64)
        g.dirty_words[w_idx] = g.dirty_words[w_idx] | bit
        i += 1

fn run_crossover_sweep(mut f: UiFont, mut g: Gpu, w: u32, h: u32):
    mut ui = ui_new(w, h, 1.0)
    mut cpu = cpu_renderer_new(w, h, UI_DARK_BG)
    mut gpu_r = gpu_renderer_new(mut g, w, h, UI_DARK_BG)
    mut fb_dst = Vec[u32]()
    fb_dst.resize((w as u64) * (h as u64), UI_DARK_BG)

    build_desktop_scene(mut ui, mut f, w, h)
    # Warm up CPU, GPU pipelines, and glyph atlas upload
    tile_grid_mark_all_dirty(mut ui.tiles)
    tile_grid_bin_dirty(mut ui.tiles, ui.prims)
    _ = cpu_render_dirty_tiles_with_atlas(mut cpu, ui.tiles, ui.prims, f.atlas.as_slice())
    _ = gpu_render_dirty_tiles_with_atlas(mut gpu_r, mut g, ui.tiles, ui.prims, f.atlas.as_slice(), f.atlas_gen)

    print("")
    print("=== Dirty-Tile Crossover Sweep: % x % (% total tiles, % prims) ===", w, h, ui.tiles.num_tiles, ui.prims.count)
    print("  tiles | pct | CPU rast (us) | CPU+Blit (us) | GPU comp (us) | winner")
    print("--------+-----+---------------+---------------+---------------+-------")

    counts: [u32, 10] = [1, 4, 8, 16, 32, 64, 128, 256, 512, 99999]
    mut ci: u64 = 0
    loop ci < 10:
        mut n = counts[ci]
        if n > ui.tiles.num_tiles:
            n = ui.tiles.num_tiles
        mark_n_tiles(mut ui.tiles, n)
        tile_grid_bin_dirty(mut ui.tiles, ui.prims)

        mut iters: i32 = 40
        if n >= 256:
            iters = 15

        # CPU rasterization only
        t0 = clock_us()
        mut k: i32 = 0
        loop k < iters:
            _ = cpu_render_dirty_tiles_with_atlas(mut cpu, ui.tiles, ui.prims, f.atlas.as_slice())
            k += 1
        t1 = clock_us()
        cpu_us = (t1 - t0) / (iters as i64)

        # CPU rasterization + DamageRect blit
        t2 = clock_us()
        k = 0
        loop k < iters:
            _ = cpu_render_dirty_tiles_with_atlas(mut cpu, ui.tiles, ui.prims, f.atlas.as_slice())
            cpu_damage_rect_blit(cpu.pixels.as_slice(), fb_dst.as_mut_slice(), ui.tiles)
            k += 1
        t3 = clock_us()
        cpu_blit_us = (t3 - t2) / (iters as i64)

        # GPU compute dirty tiles (steady-state atlas already uploaded)
        t4 = clock_us()
        k = 0
        loop k < iters:
            _ = gpu_render_dirty_tiles_with_atlas(mut gpu_r, mut g, ui.tiles, ui.prims, f.atlas.as_slice(), f.atlas_gen)
            k += 1
        t5 = clock_us()
        gpu_us = (t5 - t4) / (iters as i64)

        pct = (n * 100) / ui.tiles.num_tiles
        if cpu_blit_us <= gpu_us:
            print("  % | % | % | % | % | CPU", n, pct, cpu_us, cpu_blit_us, gpu_us)
        else:
            print("  % | % | % | % | % | GPU", n, pct, cpu_us, cpu_blit_us, gpu_us)

        if n == ui.tiles.num_tiles:
            break
        ci += 1

    gpu_renderer_free(mut gpu_r, mut g)

fn main() -> i32:
    ui_region_reset()
    ui_set_debug_damage(false)
    mut f = ui_font_load_system()
    mut g = gpu_create()

    # 1. Idle Hover Gate & @ui Auto-Skip (100,000 iterations)
    mut ui = ui_new(1280, 720, 1.0)
    mut st = BenchState(counter: 1)
    ui_begin_frame(mut ui, 1280, 720, -1.0, -1.0, false, false)
    _ = ui_button(mut ui, 100.0, 32.0, UI_BLUE, UI_ACCENT, 4.0)
    bench_panel(mut ui, mut st)
    ui_end_frame(mut ui)

    n_fast: i64 = 100000
    c0 = clock_cycles()
    t0 = clock_us()
    mut i: i64 = 0
    mut idle_hits: i64 = 0
    loop i < n_fast:
        if ui_idle_check(mut ui, 500.0, 500.0, false):
            idle_hits += 1
        i += 1
    t1 = clock_us()
    c1 = clock_cycles()
    assert(idle_hits == n_fast)
    idle_ns = ((t1 - t0) * 1000) / n_fast
    idle_cyc = (c1 - c0) / (n_fast as u64)

    c2 = clock_cycles()
    t2 = clock_us()
    i = 0
    loop i < n_fast:
        bench_panel(mut ui, mut st)
        i += 1
    t3 = clock_us()
    c3 = clock_cycles()
    skip_ns = ((t3 - t2) * 1000) / n_fast
    skip_cyc = (c3 - c2) / (n_fast as u64)

    print("=== Microbenchmarks (100k iters, --release) ===")
    print("  ui_idle_check : % ns/op (% cyc/op)", idle_ns, idle_cyc)
    print("  @ui auto-skip : % ns/op (% cyc/op)", skip_ns, skip_cyc)

    # 2. 10,000-row clipped virtual_list (layout + binning + CPU vs GPU rasterization)
    mut v_ui = ui_new(1280, 720, 1.0)
    mut v_cpu = cpu_renderer_new(1280, 720, UI_DARK_BG)
    mut v_gpu = gpu_renderer_new(mut g, 1280, 720, UI_DARK_BG)
    mut scroll = ScrollState(offset_y: 0.0, velocity_y: 0.0, row_h: 28.0)

    # Warm up glyphs & GPU
    ui_begin_frame(mut v_ui, 1280, 720, 200.0, 200.0, false, false)
    vr0 = ui_virtual_list_update(v_ui, mut scroll, 10000, 600.0, 640.0)
    with v_ui.virtual_list(600.0, 640.0, vr0):
        mut r = vr0.first
        loop r < vr0.end:
            ui_rect(mut v_ui, 600.0, 28.0, UI_PANEL_BG, 2.0)
            r += 1
    ui_end_frame(mut v_ui)
    _ = gpu_render_dirty_tiles_with_atlas(mut v_gpu, mut g, v_ui.tiles, v_ui.prims, f.atlas.as_slice(), f.atlas_gen)

    v_iters: i64 = 100
    t4 = clock_us()
    mut vi: i64 = 0
    loop vi < v_iters:
        ui_begin_frame(mut v_ui, 1280, 720, 200.0, 200.0, false, false)
        ui_feed_scroll(mut v_ui, -14.0, 1)
        vr = ui_virtual_list_update(v_ui, mut scroll, 10000, 600.0, 640.0)
        with v_ui.virtual_list(600.0, 640.0, vr):
            mut r = vr.first
            loop r < vr.end:
                mut rcol = UI_PANEL_BG
                if (r & 1) == 0:
                    rcol = UI_DARK_BG
                ui_rect(mut v_ui, 600.0, 28.0, rcol, 2.0)
                r += 1
        ui_end_frame(mut v_ui)
        tile_grid_clear_dirty(mut v_ui.tiles)
        vi += 1
    t5 = clock_us()
    v_layout_us = (t5 - t4) / v_iters

    # Full frame (layout + CPU rasterize vs layout + GPU rasterize) for 10k-row virtual_list (600x640 viewport = ~380 tiles)
    t6 = clock_us()
    vi = 0
    loop vi < 40:
        ui_begin_frame(mut v_ui, 1280, 720, 200.0, 200.0, false, false)
        ui_feed_scroll(mut v_ui, -14.0, 1)
        vr = ui_virtual_list_update(v_ui, mut scroll, 10000, 600.0, 640.0)
        with v_ui.virtual_list(600.0, 640.0, vr):
            mut r = vr.first
            loop r < vr.end:
                mut rcol = UI_PANEL_BG
                if (r & 1) == 0:
                    rcol = UI_DARK_BG
                ui_rect(mut v_ui, 600.0, 28.0, rcol, 2.0)
                r += 1
        ui_end_frame(mut v_ui)
        _ = cpu_render_dirty_tiles_with_atlas(mut v_cpu, v_ui.tiles, v_ui.prims, f.atlas.as_slice())
        tile_grid_clear_dirty(mut v_ui.tiles)
        vi += 1
    t7 = clock_us()
    v_cpu_total_us = (t7 - t6) / 40

    t8 = clock_us()
    vi = 0
    loop vi < 40:
        ui_begin_frame(mut v_ui, 1280, 720, 200.0, 200.0, false, false)
        ui_feed_scroll(mut v_ui, -14.0, 1)
        vr = ui_virtual_list_update(v_ui, mut scroll, 10000, 600.0, 640.0)
        with v_ui.virtual_list(600.0, 640.0, vr):
            mut r = vr.first
            loop r < vr.end:
                mut rcol = UI_PANEL_BG
                if (r & 1) == 0:
                    rcol = UI_DARK_BG
                ui_rect(mut v_ui, 600.0, 28.0, rcol, 2.0)
                r += 1
        ui_end_frame(mut v_ui)
        _ = gpu_render_dirty_tiles_with_atlas(mut v_gpu, mut g, v_ui.tiles, v_ui.prims, f.atlas.as_slice(), f.atlas_gen)
        tile_grid_clear_dirty(mut v_ui.tiles)
        vi += 1
    t9 = clock_us()
    v_gpu_total_us = (t9 - t8) / 40

    print("")
    print("=== 10,000-row Clipped virtual_list (600x640 viewport, 28px rows) ===")
    print("  layout + bin only   : % us/frame", v_layout_us)
    print("  layout + CPU SIMD   : % us/frame", v_cpu_total_us)
    print("  layout + GPU compute: % us/frame", v_gpu_total_us)

    # 2b. Sub-row AnimSlot scroll (0 layout, 32B anim sync + dirty-tile bin)
    a_idx = ui_anim_alloc(mut v_ui)
    ui_begin_frame(mut v_ui, 1280, 720, 200.0, 200.0, false, false)
    with v_ui.virtual_list_anim(600.0, 640.0, a_idx):
        mut r: u64 = 0
        loop r < 24:
            ui_rect(mut v_ui, 600.0, 28.0, UI_PANEL_BG, 2.0)
            r += 1
    ui_end_frame(mut v_ui)
    _ = gpu_render_regions_offscreen(mut v_gpu, mut g, v_ui.tiles, v_ui.prims, mut v_ui.regions, mut v_ui.anims, f.atlas.as_slice(), f.atlas_gen)
    tile_grid_clear_dirty(mut v_ui.tiles)

    t_anim0 = clock_us()
    vi = 0
    loop vi < 40:
        off_y = -((vi % 27) as f32)
        ui_anim_set_offset(mut v_ui, a_idx, 0.0, off_y, 0.0, 0.0, 600.0, 640.0)
        tile_grid_bin_dirty_regions(mut v_ui.tiles, v_ui.prims, v_ui.regions, v_ui.anims)
        _ = gpu_render_regions_offscreen(mut v_gpu, mut g, v_ui.tiles, v_ui.prims, mut v_ui.regions, mut v_ui.anims, f.atlas.as_slice(), f.atlas_gen)
        tile_grid_clear_dirty(mut v_ui.tiles)
        vi += 1
    t_anim1 = clock_us()
    print("  AnimSlot 0-layout GPU: % us/frame", (t_anim1 - t_anim0) / 40)

    # 2c. Single-region edit inside a 10,000-primitive multi-region scene
    mut r_ui = ui_new(1280, 720, 1.0)
    mut r_cpu = cpu_renderer_new(1280, 720, UI_DARK_BG)
    mut r_gpu = gpu_renderer_new(mut g, 1280, 720, UI_DARK_BG)
    ui_begin_frame(mut r_ui, 1280, 720, -1.0, -1.0, false, false)
    tile_grid_mark_all_dirty(mut r_ui.tiles)
    # 99 background regions x 100 prims = 9,900 prims, plus 1 hot region (slot 99) with 10 prims
    mut rg: u32 = 0
    loop rg < 100:
        with r_ui.region(rg):
            mut cnt_p: u32 = 100
            if rg == 99:
                cnt_p = 10
            mut pi: u32 = 0
            loop pi < cnt_p:
                ui_rect(mut r_ui, 8.0, 8.0, UI_PANEL_BG, 0.0)
                pi += 1
        rg += 1
    ui_end_frame(mut r_ui)
    _ = cpu_render_dirty_tiles_full(mut r_cpu, r_ui.tiles, r_ui.prims, r_ui.anims, f.atlas.as_slice())
    _ = gpu_render_regions_offscreen(mut r_gpu, mut g, r_ui.tiles, r_ui.prims, mut r_ui.regions, mut r_ui.anims, f.atlas.as_slice(), f.atlas_gen)
    tile_grid_clear_dirty(mut r_ui.tiles)

    t_reg0 = clock_us()
    vi = 0
    loop vi < 200:
        ui_begin_frame(mut r_ui, 1280, 720, -1.0, -1.0, false, false)
        with r_ui.region(99):
            mut pi: u32 = 0
            loop pi < 10:
                ui_rect(mut r_ui, 8.0, 8.0, UI_ACCENT, 0.0)
                pi += 1
        ui_end_frame(mut r_ui)
        _ = cpu_render_dirty_tiles_full(mut r_cpu, r_ui.tiles, r_ui.prims, r_ui.anims, f.atlas.as_slice())
        tile_grid_clear_dirty(mut r_ui.tiles)
        vi += 1
    t_reg1 = clock_us()
    print("  1-region edit (10k prims, CPU SIMD): % us/frame", (t_reg1 - t_reg0) / 200)
    gpu_renderer_free(mut r_gpu, mut g)

    gpu_renderer_free(mut v_gpu, mut g)

    # 3. CPU DamageRect blit vs GPU Compute crossover sweeps
    run_crossover_sweep(mut f, mut g, 1280, 720)
    run_crossover_sweep(mut f, mut g, 1920, 1080)

    ui_font_destroy(mut f)
    g.wait_idle()
    g.gpu_destroy()
    return 0
"#;

fn main() {
    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_bench.neo");
    std::fs::write(&ws_tmp, BENCH_SRC).expect("write temp ui_bench neo file");
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let res = compile_file(&ws_tmp, opts);
    let _ = std::fs::remove_file(&ws_tmp);

    let compiled = match res {
        Ok(c) => c,
        Err(e) => {
            eprintln!("ui_bench compile failed:\n{e}");
            std::process::exit(1);
        }
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(code, 0);
}
