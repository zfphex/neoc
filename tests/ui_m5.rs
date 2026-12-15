use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;

#[test]
fn test_std_ui_m5_clipping_scroll_virtual_list_and_desktop_widgets() {
    let src = r#"
use ui.schema
use ui.tiles
use ui.font_atlas
use ui.layout
use ui.render_cpu

fn main() -> i32:
    _ = ui_frame_begin()
    mut ui = ui_new(320, 240, 1.0)
    mut f = ui_font_load_system()
    mut cpu = cpu_renderer_new(320, 240, UI_DARK_BG)

    # 1. Clip rect + clipped hit-test verification:
    # A 100x60 red rect inside a 40x30 clip_rect at (0, 0) must only paint inside [0..40, 0..30).
    # A button placed below y=30 inside the 40x30 clip_rect must NOT be clickable at (10, 45).
    ui_begin_frame(mut ui, 320, 240, 10.0, 45.0, true, true)
    tile_grid_mark_all_dirty(mut ui.tiles)
    mut clipped_btn_clicked = false
    with ui.clip_rect(40.0, 30.0):
        ui_rect(mut ui, 100.0, 30.0, UI_RED, 0.0)
        if ui_button(mut ui, 80.0, 30.0, UI_BLUE, UI_ACCENT, 0.0):
            clipped_btn_clicked = true
    ui_end_frame(mut ui)
    assert(!clipped_btn_clicked)

    rendered = cpu_render_dirty_tiles_with_atlas(mut cpu, ui.tiles, ui.prims, f.atlas.as_slice())
    assert(rendered > 0)
    # Inside clip rect (15, 15) -> UI_RED
    assert(cpu.pixels[15 * 320 + 15] == UI_RED)
    # Outside clip rect horizontally (60, 15) -> UI_DARK_BG
    assert(cpu.pixels[15 * 320 + 60] == UI_DARK_BG)
    # Outside clip rect vertically (15, 45) -> UI_DARK_BG
    assert(cpu.pixels[45 * 320 + 15] == UI_DARK_BG)

    # 2. Clipped 10,000-row virtual_list driven by ui_feed_scroll (win.scroll_events() bridge)
    mut scroll = ScrollState(offset_y: 0.0, velocity_y: 0.0, row_h: 20.0)
    ui_begin_frame(mut ui, 320, 240, 50.0, 50.0, false, false)
    ui_feed_scroll(mut ui, -3.0, 0)     # 3 wheel notches down = +120px
    ui_feed_scroll(mut ui, -10.0, 1)    # 10 precise trackpad px down = +10px -> total 130px
    vr = ui_virtual_list_update(ui, mut scroll, 10000, 200.0, 100.0)
    assert(scroll.offset_y == 130.0)
    assert(vr.first == 6)
    assert(vr.sub_off == -10.0)
    assert(vr.end - vr.first <= 8)
    with ui.virtual_list(200.0, 100.0, vr):
        mut r = vr.first
        loop r < vr.end:
            mut rcol = UI_BLUE
            if (r & 1) == 0:
                rcol = UI_GREEN
            ui_rect(mut ui, 200.0, 20.0, rcol, 0.0)
            r += 1
    ui_end_frame(mut ui)
    tile_grid_mark_all_dirty(mut ui.tiles)
    tile_grid_bin_dirty(mut ui.tiles, ui.prims)
    _ = cpu_render_dirty_tiles_with_atlas(mut cpu, ui.tiles, ui.prims, f.atlas.as_slice())
    # Row 6 starts at y = -10..+10 (even -> UI_GREEN), Row 7 at y = 10..30 (odd -> UI_BLUE)
    assert(cpu.pixels[5 * 320 + 10] == UI_GREEN)
    assert(cpu.pixels[15 * 320 + 10] == UI_BLUE)
    # Below viewport y = 105 -> clipped to UI_DARK_BG
    assert(cpu.pixels[105 * 320 + 10] == UI_DARK_BG)

    # 3. ui_checkbox: seed layout at (0, 0), then toggle on click
    mut checked = false
    ui_begin_frame(mut ui, 320, 240, -1.0, -1.0, false, false)
    checked = ui_checkbox(mut ui, mut f, "VSync", 16.0, checked)
    ui_end_frame(mut ui)
    assert(!checked)
    ui_begin_frame(mut ui, 320, 240, 10.0, 10.0, true, true)
    checked = ui_checkbox(mut ui, mut f, "VSync", 16.0, checked)
    ui_end_frame(mut ui)
    assert(checked)
    # Click outside does not toggle
    ui_begin_frame(mut ui, 320, 240, 250.0, 200.0, true, true)
    checked = ui_checkbox(mut ui, mut f, "VSync", 16.0, checked)
    ui_end_frame(mut ui)
    assert(checked)

    # 4. ui_slider: click at 25% -> drag to 75% (even if cursor moves vertically outside) -> release
    mut slider_val: f32 = 0.0
    # Frame A: seed layout at (0, 0, 200, 24)
    ui_begin_frame(mut ui, 320, 240, -1.0, -1.0, false, false)
    slider_val = ui_slider(mut ui, 200.0, 24.0, slider_val, 0.0, 100.0)
    ui_end_frame(mut ui)
    assert(slider_val == 0.0)
    # Frame B: click at x = 50 -> 25.0
    ui_begin_frame(mut ui, 320, 240, 50.0, 12.0, true, true)
    slider_val = ui_slider(mut ui, 200.0, 24.0, slider_val, 0.0, 100.0)
    ui_end_frame(mut ui)
    assert(slider_val > 24.9 && slider_val < 25.1)
    # Frame C: drag while mouse_down at x = 150, y = 120 (outside vertically, still captured!) -> 75.0
    ui_begin_frame(mut ui, 320, 240, 150.0, 120.0, true, false)
    slider_val = ui_slider(mut ui, 200.0, 24.0, slider_val, 0.0, 100.0)
    ui_end_frame(mut ui)
    assert(slider_val > 74.9 && slider_val < 75.1)
    # Frame D: mouse released -> drag ends
    ui_begin_frame(mut ui, 320, 240, 20.0, 12.0, false, false)
    slider_val = ui_slider(mut ui, 200.0, 24.0, slider_val, 0.0, 100.0)
    ui_end_frame(mut ui)
    assert(slider_val > 74.9 && slider_val < 75.1)

    # Inserting a same-sized button must not reuse the old slot's geometry.
    ui_begin_frame(mut ui, 320, 240, 8.0, 34.0, true, true)
    with ui.flow_down(6.0, 2.0):
        with ui.flow_right(4.0, 1.0):
            assert(!ui_button(mut ui, 60.0, 22.0, UI_BLUE, UI_GREEN, 0.0))
        assert(ui_button(mut ui, 60.0, 22.0, UI_BLUE, UI_GREEN, 0.0))
    ui_end_frame(mut ui)
    assert(ui.prims.y[1] == 32.0)

    # 5. ui_text_input: focus, type, backspace, left/right, enter submit, inner clip rect
    mut inp = text_input_new("hi")
    # Frame 1: click inside (0..180, 0..32) to focus
    ui_begin_frame(mut ui, 320, 240, 20.0, 16.0, true, true)
    _ = ui_text_input(mut ui, mut f, mut inp, 180.0, 32.0, 16.0)
    ui_end_frame(mut ui)
    assert(inp.focused)
    assert(inp.buf.len == 2)

    # Frame 2: type '!' via char, 'A' via key with shift, then Backspace, then Enter
    ui_begin_frame(mut ui, 320, 240, 20.0, 16.0, false, false)
    ui_feed_key(mut ui, 0x41, true)     # 'A' -> "hiA"
    ui_feed_key(mut ui, 0x25, false)    # Left -> cursor = 2 (before 'A')
    ui_feed_char(mut ui, 33)            # '!' -> "hi!A"
    ui_feed_key(mut ui, 0x0D, false)    # Enter -> submitted = true
    changed = ui_text_input(mut ui, mut f, mut inp, 180.0, 32.0, 16.0)
    ui_end_frame(mut ui)
    assert(changed)
    assert(inp.submitted)
    assert(inp.buf.len == 4)
    assert(inp.buf[0] == 104 && inp.buf[1] == 105 && inp.buf[2] == 33 && inp.buf[3] == 65)

    # Frame 3: Backspace deletes '!' -> "hiA"
    ui_begin_frame(mut ui, 320, 240, 20.0, 16.0, false, false)
    ui_feed_key(mut ui, 0x08, false)
    changed2 = ui_text_input(mut ui, mut f, mut inp, 180.0, 32.0, 16.0)
    ui_end_frame(mut ui)
    assert(changed2)
    assert(inp.buf.len == 3)
    assert(inp.buf[0] == 104 && inp.buf[1] == 105 && inp.buf[2] == 65)

    # Move a centered widget from a 1x to a 2x display at the same logical size.
    mut panel = ui_new(160, 120, 1.0)
    mut rows = ScrollState(row_h: 20.0, ..default)
    panel_range = ui_virtual_list_range(rows, 100, 50.0)
    ui_begin_frame(mut panel, 160, 120, -1.0, -1.0, false, false)
    with panel.center():
        with panel.virtual_list(60.0, 50.0, panel_range):
            _ = ui_button(mut panel, 80.0, 20.0, UI_BLUE, UI_ACCENT, 4.0)
            ui_text(mut panel, mut f, "H", 16.0, UI_WHITE)
    ui_end_frame(mut panel)
    assert(panel.prims.x[0] == 50.0 && panel.prims.y[0] == 35.0)

    panel.dpi = 2.0
    ui_begin_frame(mut panel, 320, 240, 105.0, 45.0, true, true)
    with panel.center():
        with panel.virtual_list(60.0, 50.0, panel_range):
            assert(ui_button(mut panel, 80.0, 20.0, UI_BLUE, UI_ACCENT, 4.0))
            ui_text(mut panel, mut f, "H", 16.0, UI_WHITE)
    ui_end_frame(mut panel)
    assert(panel.prims.x[0] == 100.0 && panel.prims.y[0] == 70.0)
    assert(panel.prims.w[0] == 160.0 && panel.prims.h[0] == 40.0)
    assert(panel.prims.border_w[0] == 2.0 && panel.prims.radii_packed[0] == 0x08080808)
    assert(panel.prims.clip_max_x[0] == 220.0 && panel.prims.clip_max_x[1] == 220.0)
    # The glyph must be rasterized at 32 pixels and sampled at native resolution.
    glyph = ui_glyph_cache_lookup(f, ui_glyph_key(f.ascii_gid[72], 128, 0))
    assert(glyph >= 0)
    assert(panel.prims.h[1] == (f.glyphs.height[glyph as u64] as f32))
    assert(!ui_idle_check(mut panel, 105.0, 45.0, false))
    panel.mouse_down = false
    assert(ui_idle_check(mut panel, 106.0, 45.0, false))
    assert(!ui_idle_check(mut panel, 115.0, 45.0, false))

    # Scroll near the lower right edge of the aligned viewport.
    ui_begin_frame(mut panel, 320, 240, 105.0, 80.0, false, false)
    ui_feed_scroll(mut panel, -3.5, 1)
    with panel.center():
        range = ui_virtual_list_update(panel, mut rows, 100, 60.0, 50.0)
        assert(range.sub_off == -3.5)
        with panel.virtual_list(60.0, 50.0, range):
            ui_rect(mut panel, 60.0, 20.0, UI_BLUE, 0.0)
    ui_end_frame(mut panel)
    assert(panel.prims.y[0] == 63.0)

    ui_font_destroy(mut f)
    return 0
"#;

    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_m5_widgets.neo");
    std::fs::write(&ws_tmp, src).expect("write ws temp neo file");
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let res = compile_file(&ws_tmp, opts);
    let _ = std::fs::remove_file(&ws_tmp);

    let compiled = match res {
        Ok(c) => c,
        Err(e) => panic!("ui_m5 widgets compile_file failed:\n{e}"),
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let exit_code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(exit_code, 0);
}

#[cfg(feature = "gpu")]
#[test]
fn test_std_ui_m5_clipped_rects_and_text_cpu_gpu_pixel_parity() {
    let src = r#"
use gpu
use ui.schema
use ui.tiles
use ui.font_atlas
use ui.layout
use ui.render_cpu
use ui.render_gpu

fn abs_i32(v: i32) -> i32:
    if v < 0:
        return -v
    return v

fn main() -> i32:
    mut ui = ui_new(256, 160, 1.0)
    mut f = ui_font_load_system()
    mut cpu = cpu_renderer_new(256, 160, UI_DARK_BG)
    mut g = gpu_create()
    mut gpu_r = gpu_renderer_new(mut g, 256, 160, UI_DARK_BG)

    mut inp = text_input_new("Clipped long text input value 1234567890")
    inp.focused = true

    ui_begin_frame(mut ui, 256, 160, -1.0, -1.0, false, false)
    tile_grid_mark_all_dirty(mut ui.tiles)
    with ui.center():
        with ui.flow_down(8.0, 0.0):
            # Centered clipped container with overflowing rounded rect + subpixel text
            with ui.clip_rect(140.0, 44.0):
                ui_badge(mut ui, 220.0, 28.0, UI_BLUE, UI_WHITE, 2.0, 8.0)
                ui_text(mut ui, mut f, "Overflowing clipped text!", 18.0, UI_WHITE)
            _ = ui_checkbox(mut ui, mut f, "Clipped", 15.0, true)
            _ = ui_slider(mut ui, 140.0, 20.0, 0.65, 0.0, 1.0)
            _ = ui_text_input(mut ui, mut f, mut inp, 140.0, 28.0, 15.0)
    ui_end_frame(mut ui)

    cpu_tiles = cpu_render_dirty_tiles_with_atlas(mut cpu, ui.tiles, ui.prims, f.atlas.as_slice())
    gpu_tiles = gpu_render_dirty_tiles_with_atlas(mut gpu_r, mut g, ui.tiles, ui.prims, f.atlas.as_slice(), f.atlas_gen)
    assert(cpu_tiles == gpu_tiles && gpu_tiles > 0)

    tw_u64 = gpu_r.tex_w as u64
    th_u64 = gpu_r.tex_h as u64
    mut gpu_bytes = Vec[u8]()
    gpu_bytes.resize(tw_u64 * th_u64 * 4, 0)
    ok = g.texture_read(gpu_r.surface_tex, mut gpu_bytes)
    assert(ok)

    mut max_delta: i32 = 0
    mut non_bg: i32 = 0
    mut py: u64 = 0
    loop py < 160:
        mut px: u64 = 0
        loop px < 256:
            cpx = cpu.pixels[py * 256 + px]
            if cpx != UI_DARK_BG:
                non_bg += 1
            cr = ((cpx >> 16) & 0xFF) as i32
            cg = ((cpx >> 8) & 0xFF) as i32
            cb = (cpx & 0xFF) as i32
            ca = ((cpx >> 24) & 0xFF) as i32

            g_off = (py * tw_u64 + px) * 4
            gr = gpu_bytes[g_off] as i32
            gg = gpu_bytes[g_off + 1] as i32
            gb = gpu_bytes[g_off + 2] as i32
            ga = gpu_bytes[g_off + 3] as i32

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
            px += 1
        py += 1

    assert(non_bg > 500)
    assert(max_delta <= 1)

    ui_font_destroy(mut f)
    gpu_renderer_free(mut gpu_r, mut g)
    g.wait_idle()
    g.gpu_destroy()
    return 0
"#;

    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_m5_gpu_parity.neo");
    std::fs::write(&ws_tmp, src).expect("write ws temp neo file");
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let res = compile_file(&ws_tmp, opts);
    let _ = std::fs::remove_file(&ws_tmp);

    let compiled = match res {
        Ok(c) => c,
        Err(e) => panic!("ui_m5 gpu parity compile_file failed:\n{e}"),
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let exit_code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(exit_code, 0);
}
