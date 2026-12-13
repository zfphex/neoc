use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;

#[test]
fn test_std_ui_m4_tier2_flex_grow_wrapping_text_and_debug_damage() {
    let src = r#"
use font
use ui.schema
use ui.tiles
use ui.font_atlas
use ui.layout
use ui.render_cpu

fn main() -> i32:
    ui_region_reset()
    ui_set_debug_damage(false)
    mut ui = ui_new(320, 128, 1.0)
    mut cpu = cpu_renderer_new(320, 128, UI_DARK_BG)
    mut uf = ui_font_new(Font(handle: 0))

    # Single-pass `flex_row` with 1 fixed child (44px) + 2 flex children (weights 1.0 and 2.0)
    # Total width = 320, gap = 8 * 2 = 16, fixed = 44 -> remaining = 260 -> unit = 260 / 3 = 86.6667
    ui_begin_frame(mut ui, 320, 128, -1.0, -1.0, false, false)
    with ui.flex_row(8.0, 0.0):
        ui_rect(mut ui, 44.0, 32.0, UI_RED, 0.0)
        ui_flex_rect(mut ui, 1.0, 32.0, UI_GREEN, 0.0)
        ui_flex_rect(mut ui, 2.0, 32.0, UI_BLUE, 0.0)

    # Wrapping text inside `flex_col` (user code runs once; forward pass resolves wrapping)
    with ui.flex_col(4.0, 0.0):
        tw, th = ui_wrapped_text_box(mut ui, mut uf, "The quick brown fox jumps over the lazy dog repeatedly!", 16.0, UI_PANEL_BG)
        assert(tw <= 320.0 && th >= 39.0)

    # Offscreen / out-of-clip box must be culled during the emit pass
    with ui.clip_rect(40.0, 20.0):
        ui_rect(mut ui, 40.0, 20.0, UI_RED, 0.0)
        ui_rect(mut ui, 40.0, 20.0, UI_BLUE, 0.0)

    # No primitives emitted until ui_end_frame runs Layout + Emit passes
    assert(ui.prims.count == 0)
    ui_end_frame(mut ui)

    assert(ui.prims.count == 5)
    assert(ui.prims.x[0] == 0.0 && ui.prims.w[0] == 44.0)
    assert(ui.prims.x[1] == 52.0 && ui.prims.w[1] > 86.6 && ui.prims.w[1] < 86.7)
    assert(ui.prims.w[2] > 173.3 && ui.prims.w[2] < 173.4)
    assert(ui.prims.y[3] == 32.0 && ui.prims.w[3] <= 320.0 && ui.prims.h[3] >= 39.0)
    assert(uf.run_misses == 1)

    # Verify `--ui-debug-damage` heat map:
    # 1 redraw -> cool cyan/green tint on tile 0, untouched tile 2 stays UI_DARK_BG.
    # Repeated redraws -> heats up to hot red (R == 255, B == 0 on border).
    ui_set_debug_damage(true)
    assert(ui_debug_damage())

    tile_grid_clear_dirty(mut ui.tiles)
    tile_grid_mark_rect(mut ui.tiles, 0.0, 0.0, 20.0, 20.0)
    tile_grid_bin_dirty(mut ui.tiles, ui.prims)
    rendered = cpu_render_dirty_tiles(mut cpu, ui.tiles, ui.prims)
    assert(rendered == 1)
    cool_px = cpu.pixels[0]
    cool_r = (cool_px >> 16) & 0xFF
    cool_b = cool_px & 0xFF
    assert(cool_r == 0 && cool_b > 100)
    assert(cpu.pixels[64] == UI_DARK_BG)

    mut heat_step: i32 = 0
    loop heat_step < 8:
        tile_grid_clear_dirty(mut ui.tiles)
        tile_grid_mark_rect(mut ui.tiles, 0.0, 0.0, 20.0, 20.0)
        tile_grid_bin_dirty(mut ui.tiles, ui.prims)
        _ = cpu_render_dirty_tiles(mut cpu, ui.tiles, ui.prims)
        heat_step += 1
    hot_px = cpu.pixels[0]
    hot_r = (hot_px >> 16) & 0xFF
    hot_g = (hot_px >> 8) & 0xFF
    hot_b = hot_px & 0xFF
    assert(hot_r == 255 && hot_g < 40 && hot_b == 0)

    ui_set_debug_damage(false)
    assert(!ui_debug_damage())
    return 0
"#;

    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_m4_test.neo");
    std::fs::write(&ws_tmp, src).expect("write ws temp neo file");
    let opts = CompileOptions {
        profile: CompileProfile::Sandbox,
        ..CompileOptions::default()
    };
    let res = compile_file(&ws_tmp, opts);
    let _ = std::fs::remove_file(&ws_tmp);

    let compiled = match res {
        Ok(c) => c,
        Err(e) => panic!("ui_m4 sandbox compile_file failed:\n{e}"),
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let exit_code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(exit_code, 0);
}

#[test]
fn test_std_ui_m4_clock_cycles_regression_benchmarks() {
    let src = r#"
use ui.schema
use ui.tiles
use ui.layout

@state
struct BenchState:
    counter: i32 = 0

@ui
fn bench_panel(mut ui: Ui, mut st: BenchState):
    _ = st.counter
    ui_rect(mut ui, 40.0, 20.0, UI_BLUE, 4.0)

fn main() -> i32:
    ui_region_reset()
    mut ui = ui_new(1280, 720, 1.0)
    mut st = BenchState(counter: 1)

    # Seed one button + one @ui panel
    ui_begin_frame(mut ui, 1280, 720, -1.0, -1.0, false, false)
    _ = ui_button(mut ui, 100.0, 32.0, UI_BLUE, UI_ACCENT, 4.0)
    bench_panel(mut ui, mut st)
    ui_end_frame(mut ui)

    # 1. Idle hover gate benchmark (10,000 iterations)
    t0 = clock_cycles()
    mut i: i32 = 0
    mut idle_hits: i32 = 0
    loop i < 10000:
        if ui_idle_check(mut ui, 500.0, 500.0, false):
            idle_hits += 1
        i += 1
    t1 = clock_cycles()
    assert(idle_hits == 10000)
    idle_cycles_per_call = (t1 - t0) / 10000

    # 2. `@ui` auto-skip benchmark (10,000 iterations)
    t2 = clock_cycles()
    i = 0
    loop i < 10000:
        bench_panel(mut ui, mut st)
        i += 1
    t3 = clock_cycles()
    skip_cycles_per_call = (t3 - t2) / 10000

    # 3. 10,000-row virtual_list O(1) windowing benchmark (10,000 scroll steps)
    mut scroll = ScrollState(offset_y: 0.0, velocity_y: 0.0, row_h: 28.0)
    t4 = clock_cycles()
    i = 0
    mut row_acc: u64 = 0
    loop i < 10000:
        scroll.offset_y = (i as f32) * 1.5
        vr = ui_virtual_list_range(scroll, 10000, 720.0)
        row_acc += vr.end - vr.first
        i += 1
    t5 = clock_cycles()
    assert(row_acc > 0)
    vlist_cycles_per_call = (t5 - t4) / 10000

    print("UI M4 bench: idle_gate=% cyc/op, ui_auto_skip=% cyc/op, virtual_list=% cyc/op", idle_cycles_per_call, skip_cycles_per_call, vlist_cycles_per_call)

    # Sanity regression bounds (generous for debug/CI hosts, catches accidental O(N) regressions)
    assert(idle_cycles_per_call < 5000)
    assert(skip_cycles_per_call < 5000)
    assert(vlist_cycles_per_call < 1000)
    return 0
"#;

    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_m4_bench.neo");
    std::fs::write(&ws_tmp, src).expect("write ws temp neo file");
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let res = compile_file(&ws_tmp, opts);
    let _ = std::fs::remove_file(&ws_tmp);

    let compiled = match res {
        Ok(c) => c,
        Err(e) => panic!("ui_m4 bench compile_file failed:\n{e}"),
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let exit_code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(exit_code, 0);
}
