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
    ui_region_reset()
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
    # Frame D: mouse released -> active_id cleared
    ui_begin_frame(mut ui, 320, 240, 20.0, 12.0, false, false)
    slider_val = ui_slider(mut ui, 200.0, 24.0, slider_val, 0.0, 100.0)
    ui_end_frame(mut ui)
    assert(slider_val > 74.9 && slider_val < 75.1)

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
    anim = ui_anim_alloc(mut panel)
    ui_begin_frame(mut panel, 160, 120, -1.0, -1.0, false, false)
    with panel.center():
        with panel.virtual_list_anim(60.0, 50.0, anim):
            _ = ui_button(mut panel, 80.0, 20.0, UI_BLUE, UI_ACCENT, 4.0)
            ui_text(mut panel, mut f, "H", 16.0, UI_WHITE)
    ui_end_frame(mut panel)
    assert(panel.prims.x[0] == 50.0 && panel.prims.y[0] == 35.0)

    panel.dpi = 2.0
    ui_begin_frame(mut panel, 320, 240, 105.0, 45.0, true, true)
    with panel.center():
        with panel.virtual_list_anim(60.0, 50.0, anim):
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
    assert(panel.hovered_id == 1)
    assert(!ui_idle_check(mut panel, 115.0, 45.0, false))
    assert(panel.hovered_id == 0)

    # Scroll near the lower right edge of the aligned viewport.
    mut rows = ScrollState(row_h: 20.0, ..default)
    ui_begin_frame(mut panel, 320, 240, 105.0, 80.0, false, false)
    ui_feed_scroll(mut panel, -3.5, 1)
    with panel.center():
        range, _ = ui_virtual_list_scroll_anim(mut panel, mut rows, anim, 100, 60.0, 50.0, 0)
        assert(range.sub_off == -3.5)
    assert(panel.anims[anim as u64].offset_y == -7.0)
    ui_end_frame(mut panel)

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

#[cfg(feature = "gpu")]
#[test]
fn test_retained_ui_regions_hover_dirtying_and_anim_slot_cpu_gpu_parity() {
    let src = r#"
use gpu
use ui.schema
use ui.tiles
use ui.layout
use ui.render_cpu
use ui.render_gpu

@state
struct PanelAState:
    col: u32 = UI_RED

@state
struct PanelBState:
    col: u32 = UI_GREEN

@ui
fn panel_a(mut ui: Ui, st: PanelAState):
    with ui.auto_region():
        _ = ui_button(mut ui, 80.0, 40.0, st.col, UI_ACCENT, 4.0)

@ui
fn panel_b(mut ui: Ui, st: PanelBState):
    with ui.auto_region():
        ui_rect(mut ui, 80.0, 40.0, st.col, 4.0)

fn abs_i32(v: i32) -> i32:
    if v < 0:
        return -v
    return v

fn verify_parity(cpu: CpuRenderer, gpu_r: GpuRenderer, mut g: Gpu, w: u32, h: u32):
    mut gpu_bytes = Vec[u8]()
    gpu_bytes.resize((gpu_r.tex_w as u64) * (gpu_r.tex_h as u64) * 4, 0)
    ok = g.texture_read(gpu_r.surface_tex, mut gpu_bytes)
    assert(ok)
    mut max_delta: i32 = 0
    mut py: u32 = 0
    loop py < h:
        mut px: u32 = 0
        loop px < w:
            cpx = cpu.pixels[(py * w + px) as u64]
            cr = ((cpx >> 16) & 0xFF) as i32
            cg = ((cpx >> 8) & 0xFF) as i32
            cb = (cpx & 0xFF) as i32
            ca = ((cpx >> 24) & 0xFF) as i32

            g_off = ((py * gpu_r.tex_w + px) * 4) as u64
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
    assert(max_delta <= 1)

fn main() -> i32:
    ui_region_reset()
    ui_set_debug_damage(false)
    w: u32 = 256
    h: u32 = 128
    mut g = gpu_create()
    if g.handle == 0:
        return 0
    mut ui = ui_new(w, h, 1.0)
    mut cpu = cpu_renderer_new(w, h, UI_DARK_BG)
    mut gpu_r = gpu_renderer_new(mut g, w, h, UI_DARK_BG)
    mut st_a = PanelAState(col: UI_RED)
    mut st_b = PanelBState(col: UI_GREEN)
    empty_atlas: [u32, 0] = []

    # Frame 1: both @ui regions run (first frame marks all tiles dirty to initialize GPU surface_tex)
    _ = ui_frame_begin()
    ui_begin_frame(mut ui, w, h, 200.0, 100.0, false, false)
    tile_grid_mark_all_dirty(mut ui.tiles)
    with ui.flow_right(16.0, 8.0):
        panel_a(mut ui, st_a)
        panel_b(mut ui, st_b)
    ui_end_frame(mut ui)
    assert(ui.regions[1].ran_frame == 1 && ui.regions[2].ran_frame == 1)
    _ = cpu_render_dirty_tiles_full(mut cpu, ui.tiles, ui.prims, ui.anims, empty_atlas.as_slice())
    _ = gpu_render_regions_offscreen(mut gpu_r, mut g, ui.tiles, ui.prims, mut ui.regions, mut ui.anims, empty_atlas.as_slice(), 0)
    tile_grid_clear_dirty(mut ui.tiles)
    verify_parity(cpu, gpu_r, mut g, w, h)
    # Panel A at (8..88, 8..48) is red; Panel B at (104..184, 8..48) is green
    assert(cpu.pixels[(20 * (w as u64)) + 40] == UI_RED)
    assert(cpu.pixels[(20 * (w as u64)) + 140] == UI_GREEN)

    # Frame 2: idle check returns true (0 regions run)
    assert(ui_idle_check(mut ui, 200.0, 100.0, false))

    # Frame 3: mutate ONLY Panel A state -> Panel A runs (frame 2), Panel B skips (still frame 1) and keeps its green pixels!
    st_a.col = UI_BLUE
    assert(!ui_idle_check(mut ui, 200.0, 100.0, false))
    ui_begin_frame(mut ui, w, h, 200.0, 100.0, false, false)
    with ui.flow_right(16.0, 8.0):
        panel_a(mut ui, st_a)
        panel_b(mut ui, st_b)
    ui_end_frame(mut ui)
    assert(ui.regions[1].ran_frame == 2 && ui.regions[2].ran_frame == 1)
    _ = cpu_render_dirty_tiles_full(mut cpu, ui.tiles, ui.prims, ui.anims, empty_atlas.as_slice())
    _ = gpu_render_regions_offscreen(mut gpu_r, mut g, ui.tiles, ui.prims, mut ui.regions, mut ui.anims, empty_atlas.as_slice(), 0)
    tile_grid_clear_dirty(mut ui.tiles)
    verify_parity(cpu, gpu_r, mut g, w, h)
    assert(cpu.pixels[(20 * (w as u64)) + 40] == UI_BLUE)
    assert(cpu.pixels[(20 * (w as u64)) + 140] == UI_GREEN)

    # Frame 4: hover onto Panel A button -> targeted hover dirtying wakes ONLY Panel A (frame 3), NOT Panel B (still frame 1)!
    assert(!ui_idle_check(mut ui, 40.0, 20.0, false))
    ui_begin_frame(mut ui, w, h, 40.0, 20.0, false, false)
    with ui.flow_right(16.0, 8.0):
        panel_a(mut ui, st_a)
        panel_b(mut ui, st_b)
    ui_end_frame(mut ui)
    assert(ui.regions[1].ran_frame == 3 && ui.regions[2].ran_frame == 1)
    _ = cpu_render_dirty_tiles_full(mut cpu, ui.tiles, ui.prims, ui.anims, empty_atlas.as_slice())
    _ = gpu_render_regions_offscreen(mut gpu_r, mut g, ui.tiles, ui.prims, mut ui.regions, mut ui.anims, empty_atlas.as_slice(), 0)
    tile_grid_clear_dirty(mut ui.tiles)
    verify_parity(cpu, gpu_r, mut g, w, h)
    assert(cpu.pixels[(20 * (w as u64)) + 40] == UI_ACCENT)
    assert(cpu.pixels[(20 * (w as u64)) + 140] == UI_GREEN)

    # Frame 5: AnimSlot zero-layout offset + tint shift (CPU/GPU parity)
    mut ui2 = ui_new(w, h, 1.0)
    mut cpu2 = cpu_renderer_new(w, h, UI_DARK_BG)
    mut gpu_r2 = gpu_renderer_new(mut g, w, h, UI_DARK_BG)
    aidx = ui_anim_alloc(mut ui2)
    ui_begin_frame(mut ui2, w, h, -1.0, -1.0, false, false)
    tile_grid_mark_all_dirty(mut ui2.tiles)
    with ui2.virtual_list_anim(120.0, 100.0, aidx):
        ui_rect(mut ui2, 60.0, 30.0, UI_WHITE, 0.0)
    ui_end_frame(mut ui2)
    _ = cpu_render_dirty_tiles_full(mut cpu2, ui2.tiles, ui2.prims, ui2.anims, empty_atlas.as_slice())
    _ = gpu_render_regions_offscreen(mut gpu_r2, mut g, ui2.tiles, ui2.prims, mut ui2.regions, mut ui2.anims, empty_atlas.as_slice(), 0)
    tile_grid_clear_dirty(mut ui2.tiles)
    assert(cpu2.pixels[(15 * (w as u64)) + 20] == UI_WHITE)
    assert(cpu2.pixels[(55 * (w as u64)) + 20] == UI_DARK_BG)
    # A newly allocated slot must already have its identity tint before the first scroll.
    verify_parity(cpu2, gpu_r2, mut g, w, h)

    # Shift down by 40px and tint red via AnimSlot ONLY (0 layout!)
    ui_anim_set_offset(mut ui2, aidx, 0.0, 40.0, 0.0, 0.0, 120.0, 100.0)
    ui_anim_set_tint(mut ui2, aidx, UI_RED, 0.0, 0.0, 120.0, 100.0)
    tile_grid_bin_dirty_regions(mut ui2.tiles, ui2.prims, ui2.regions, ui2.anims)
    _ = cpu_render_dirty_tiles_full(mut cpu2, ui2.tiles, ui2.prims, ui2.anims, empty_atlas.as_slice())
    _ = gpu_render_regions_offscreen(mut gpu_r2, mut g, ui2.tiles, ui2.prims, mut ui2.regions, mut ui2.anims, empty_atlas.as_slice(), 0)
    verify_parity(cpu2, gpu_r2, mut g, w, h)
    assert(cpu2.pixels[(15 * (w as u64)) + 20] == UI_DARK_BG)
    assert(cpu2.pixels[(55 * (w as u64)) + 20] == UI_RED)

    gpu_renderer_free(mut gpu_r2, mut g)
    gpu_renderer_free(mut gpu_r, mut g)
    g.wait_idle()
    g.gpu_destroy()
    return 0
"#;

    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_m5_regions_anim.neo");
    std::fs::write(&ws_tmp, src).expect("write ws temp neo file");
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let res = compile_file(&ws_tmp, opts);
    let _ = std::fs::remove_file(&ws_tmp);

    let compiled = match res {
        Ok(c) => c,
        Err(e) => panic!("ui_m5 regions+anim compile_file failed:\n{e}"),
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let exit_code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(exit_code, 0);
}
