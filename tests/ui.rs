//! Integration tests for single-pass `std/ui.neo`:
//! - Single-pass flow/split/FillMinus layout, clipped hit-testing, and dirty-tile diffing
//! - Geometric safe-area idle gate (`input_changed`)
//! - Caller-owned `Scroll` auto-sync and `Scroll.virtual_range`

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;

fn run_neo(src: &str, tag: &str) -> i32 {
    let tmp = std::env::temp_dir().join(format!("neoc_ui_{}_{tag}.neo", std::process::id()));
    std::fs::write(&tmp, src).expect("write temp neo test");
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let res = compile_file(&tmp, opts);
    let _ = std::fs::remove_file(&tmp);
    let compiled = match res {
        Ok(c) => c,
        Err(e) => panic!("compile failed for {tag}:\n{e}"),
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    jit.call_i32(compiled.linked.entry_offset.expect("entry"))
}

#[test]
fn single_pass_layout_hit_and_dirty_tiles() {
    let src = r#"
use ui

fn main() -> i32:
    mut ui = Ui.headless(640, 480)
    mut fb = Vec[u32]()
    fb.resize(640 * 480, rgb(16, 16, 16))

    # Frame 1: mouse inside first button (x=30, y=30)
    ui.begin_raw(640, 480, 30.0, 30.0, true, true, 0, 0.016, 0.0)
    mut clicked_a = false
    mut clicked_b = false
    with ui.flow_down().pad(10).gap(10):
        a = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
        b = ui.rect().w(100).h(40).bg(rgb(50, 180, 100))
        c = ui.rect().w(-20).h(10).bg(rgb(90, 90, 90))
        assert(a.bounds.x == 10 && a.bounds.y == 10 && a.bounds.w == 100 && a.bounds.h == 40)
        assert(b.bounds.x == 10 && b.bounds.y == 60 && b.bounds.w == 100 && b.bounds.h == 40)
        assert(c.bounds.w == 600 && c.bounds.h == 10)
        clicked_a = a.clicked
        clicked_b = b.clicked
    assert(clicked_a && !clicked_b)
    d1 = ui.render_to_buffer(fb.as_mut_slice(), 640, 480, 1, rgb(16, 16, 16))
    assert(d1 > 0)

    # Frame 2: identical visuals -> 0 dirty tiles
    ui.begin_raw(640, 480, 30.0, 30.0, false, false, 0, 0.016, 0.016)
    with ui.flow_down().pad(10).gap(10):
        _ = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
        _ = ui.rect().w(100).h(40).bg(rgb(50, 180, 100))
        _ = ui.rect().w(-20).h(10).bg(rgb(90, 90, 90))
    d2 = ui.render_to_buffer(fb.as_mut_slice(), 640, 480, 1, rgb(16, 16, 16))
    assert(d2 == 0)

    # Frame 3: mouse leaves button -> hover color changes -> >0 dirty tiles
    ui.begin_raw(640, 480, 300.0, 300.0, false, false, 0, 0.016, 0.032)
    with ui.flow_down().pad(10).gap(10):
        _ = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
        _ = ui.rect().w(100).h(40).bg(rgb(50, 180, 100))
        _ = ui.rect().w(-20).h(10).bg(rgb(90, 90, 90))
    d3 = ui.render_to_buffer(fb.as_mut_slice(), 640, 480, 1, rgb(16, 16, 16))
    assert(d3 > 0)
    return 0
"#;
    assert_eq!(run_neo(src, "single_pass_layout"), 0);
}

#[test]
fn geometric_safe_area_idle_gate() {
    let src = r#"
use ui

fn main() -> i32:
    mut ui = Ui.headless(640, 480)
    mut fb = Vec[u32]()
    fb.resize(640 * 480, rgb(16, 16, 16))

    # Build frame with a single interactive button at (20, 20, 100, 40)
    ui.begin_raw(640, 480, 300.0, 300.0, false, false, 0, 0.016, 0.0)
    assert(ui.input_changed())
    with ui.place_down().x(20).y(20):
        _ = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
    _ = ui.render_to_buffer(fb.as_mut_slice(), 640, 480, 1, rgb(16, 16, 16))

    # Stationary pointer -> idle
    ui.begin_raw(640, 480, 300.0, 300.0, false, false, 0, 0.016, 0.016)
    assert(!ui.input_changed())

    # Move pointer across empty background (no boundary crossed) -> idle
    ui.begin_raw(640, 480, 450.0, 350.0, false, false, 0, 0.016, 0.032)
    assert(!ui.input_changed())
    ui.begin_raw(640, 480, 500.0, 400.0, false, false, 0, 0.016, 0.048)
    assert(!ui.input_changed())

    # Cross into button (20..120, 20..60) -> dirty!
    ui.begin_raw(640, 480, 50.0, 35.0, false, false, 0, 0.016, 0.064)
    assert(ui.input_changed())
    with ui.place_down().x(20).y(20):
        st = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
        assert(st.hovered)

    # Move inside the same button -> idle!
    ui.begin_raw(640, 480, 80.0, 45.0, false, false, 0, 0.016, 0.080)
    assert(!ui.input_changed())

    # Cross back out of the button -> dirty!
    ui.begin_raw(640, 480, 200.0, 200.0, false, false, 0, 0.016, 0.096)
    assert(ui.input_changed())
    return 0
"#;
    assert_eq!(run_neo(src, "idle_gate"), 0);
}

#[test]
fn virtual_list_range_and_scroll_sync() {
    let src = r#"
use ui

fn main() -> i32:
    mut ui = Ui.headless(640, 480)
    mut s = Scroll(..default)
    s.offset = 280.0
    vr = s.virtual_range(10000, 28.0, 280.0)
    assert(vr.first == 10)
    assert(vr.end == 22)
    assert(vr.sub_off == 0.0)

    # Frame 1: ui.scroll auto-records content_height/max_scroll on scope exit
    ui.begin_raw(640, 480, 50.0, 50.0, false, false, 0, 0.016, 0.0)
    with ui.scroll(s).bounds(Rect(0, 0, 200, 100)):
        mut i: i32 = 0
        loop i < 10:
            _ = ui.rect().w(200).h(30).bg(rgb(40, 40, 40))
            i += 1
    assert(ui.last_scroll.content_height == 300.0)
    assert(ui.last_scroll.max_scroll == 200.0)

    # Frame 2: next ui.scroll(s) automatically syncs s.content_height and s.max_scroll
    ui.begin_raw(640, 480, 50.0, 50.0, false, false, 0, 0.016, 0.016)
    with ui.scroll(s).bounds(Rect(0, 0, 200, 100)):
        mut i: i32 = 0
        loop i < 10:
            _ = ui.rect().w(200).h(30).bg(rgb(40, 40, 40))
            i += 1
    assert(s.content_height == 300.0)
    assert(s.max_scroll == 200.0)
    return 0
"#;
    assert_eq!(run_neo(src, "virtual_scroll"), 0);
}

#[test]
fn debug_damage_grid_overlays_and_cools() {
    let src = r#"
use ui

fn main() -> i32:
    mut ui = Ui.headless(256, 128)
    mut fb = Vec[u32]()
    bg = rgb(16, 16, 16)
    fb.resize(256 * 128, bg)

    # Initial frame with debug_damage off -> top-left tile border stays pure bg
    ui.begin_raw(256, 128, -1.0, -1.0, false, false, 0, 0.016, 0.0)
    _ = ui.rect().x(10).y(10).w(40).h(20).bg(rgb(50, 100, 200))
    _ = ui.render_to_buffer(fb.as_mut_slice(), 256, 128, 1, bg)
    assert(fb[0] == bg)

    # Enable debug_damage -> tile (0,0) gets heat=48 and opaque cyan border at pixel (0,0)
    ui.set_debug_damage(true)
    ui.begin_raw(256, 128, -1.0, -1.0, false, false, 0, 0.016, 0.016)
    _ = ui.rect().x(10).y(10).w(40).h(20).bg(rgb(50, 100, 200))
    d1 = ui.render_to_buffer(fb.as_mut_slice(), 256, 128, 1, bg)
    assert(d1 > 0)
    assert(ui.cache.tile_heat[0] == 48)
    assert(fb[0] != bg)
    assert(ui.animating)

    # Next unchanged frame cools heat by 12 (48 -> 36)
    ui.begin_raw(256, 128, -1.0, -1.0, false, false, 0, 0.016, 0.032)
    _ = ui.rect().x(10).y(10).w(40).h(20).bg(rgb(50, 100, 200))
    _ = ui.render_to_buffer(fb.as_mut_slice(), 256, 128, 1, bg)
    assert(ui.cache.tile_heat[0] == 36)
    return 0
"#;
    assert_eq!(run_neo(src, "debug_damage"), 0);
}

#[test]
fn paint_gradient_hit_and_drag_option() {
    let src = r#"
use ui

fn main() -> i32:
    mut ui = Ui.headless(320, 200)
    mut fb = Vec[u32]()
    bg = rgb(10, 10, 10)
    fb.resize(320 * 200, bg)

    r = Rect(0, 0, 300, 100)
    a, b, c = r.split_h3(0.2, 0.5, 0.3)
    assert(a.w == 60 && b.w == 150 && c.w == 90)

    # Not dragging -> None
    ui.begin_raw(320, 200, 50.0, 50.0, false, false, 0, 0.016, 0.0)
    assert(ui.drag_percentage_x(Rect(0, 0, 100, 20)) is None)

    # Dragging at x=50 inside [0..100] -> Some(0.5)
    ui.begin_raw(320, 200, 50.0, 10.0, true, true, 0, 0.016, 0.016)
    mut got_pct: f32 = -1.0
    if ui.drag_percentage_x(Rect(0, 0, 100, 20)) is Some(p):
        got_pct = p
    assert(got_pct > 0.49 && got_pct < 0.51)

    # Hit-test + gradient paint (verifies tuple-slice destructuring & stop hashing)
    st = ui.hit(Rect(0, 0, 100, 20))
    assert(st.clicked && st.hovered)
    ui.paint_gradient(
        Rect(0, 0, 64, 64),
        [(0.0, rgb(255, 0, 0)), (0.5, rgb(0, 255, 0)), (1.0, rgb(0, 0, 255))],
    )
    dirty = ui.render_to_buffer(fb.as_mut_slice(), 320, 200, 1, bg)
    assert(dirty > 0)
    assert(fb[0] == rgb(255, 0, 0))
    assert(fb[32 * 320] == rgb(0, 255, 0))
    assert(fb[63 * 320] != bg && fb[63 * 320] != rgb(255, 0, 0))

    ui.begin_raw(320, 200, 50.0, 10.0, false, false, 0, 0.016, 0.032)
    ui.paint_gradient(
        Rect(0, 0, 64, 64),
        [(0.0, rgb(255, 0, 0)), (0.5, rgb(0, 255, 0)), (1.0, rgb(0, 0, 255))],
    )
    assert(ui.render_to_buffer(fb.as_mut_slice(), 320, 200, 1, bg) == 0)

    ui.begin_raw(320, 200, 50.0, 10.0, false, false, 0, 0.016, 0.048)
    ui.paint_gradient(
        Rect(0, 0, 64, 64),
        [(0.0, rgb(255, 0, 0)), (0.5, rgb(255, 255, 0)), (1.0, rgb(0, 0, 255))],
    )
    assert(ui.render_to_buffer(fb.as_mut_slice(), 320, 200, 1, bg) > 0)

    # Caller-owned Anim (no IDs): snaps on first frame, then interpolates toward new target
    mut a = Anim(..default)
    v0 = ui.animate_f32(a, 10.0, 0.1, Ease.Linear)
    assert(v0 == 10.0)
    v1 = ui.animate_f32(a, 110.0, 0.1, Ease.Linear)
    assert(v1 == 10.0 && ui.animating)
    ui.begin_raw(320, 200, 50.0, 10.0, false, false, 0, 0.05, 0.066)
    v2 = ui.animate_f32(a, 110.0, 0.1, Ease.Linear)
    assert(v2 > 59.0 && v2 < 61.0)
    return 0
"#;
    assert_eq!(run_neo(src, "paint_gradient_drag"), 0);
}

#[test]
fn examples_compile_with_std_ui() {
    for path in [
        "examples/example_gui.neo",
        "examples/mu.neo",
        "examples/font_render_demo.neo",
    ] {
        let opts = CompileOptions {
            profile: CompileProfile::Native,
            ..CompileOptions::default()
        };
        if let Err(e) = compile_file(std::path::Path::new(path), opts) {
            panic!("failed to compile {path}:\n{e}");
        }
    }
}

#[test]
fn paint_line_arc_polyline_and_text_input() {
    let src = r#"use ui

fn main() -> i32:
    mut ui = Ui.headless(240, 120)
    mut buf = String.from("abc")
    mut focused = false
    mut fb = Vec[u32]()
    fb.resize(240 * 120, 0xFF000000)

    ui.begin_raw(240, 120, 40.0, 20.0, true, true, 0, 0.016, 0.016)
    ui.paint_line(10.0, 80.0, 100.0, 90.0, 2.0, 0xFFFF0000)
    ui.paint_polyline([(10.0, 100.0), (50.0, 110.0), (90.0, 100.0)], 2.0, 0xFF00FF00)
    pts: [(f32, f32), 3] = [(15.0, 95.0), (55.0, 105.0), (95.0, 95.0)]
    ui.paint_polyline(pts[..], 2.0, 0xFF00FFFF)
    ui.paint_arc(180.0, 70.0, 24.0, 0.0, 3.14, 3.0, 12, 0xFF0000FF)
    ti = ui.text_input(buf, focused, "Search...").x(10).y(10).w(120).h(28).depth(2)
    focused = ti.focused
    assert(focused)
    dirty = ui.render_to_buffer(fb.as_mut_slice(), 240, 120, 1, 0xFF000000)
    assert(dirty > 0)
    assert(ui.tris.len() > 20)
    assert(ui.rects.len() >= 2)
    assert(ui.max_depth >= 2)
    return 0
"#;
    assert_eq!(run_neo(src, "paint_line_arc_text_input"), 0);
}

#[test]
fn with_expr_returns_state_and_bounds() {
    let src = r#"use ui

@requires(with)
fn custom_card(mut u: Ui, title: str):
    start = u.depth
    u.flow_down().x(20).y(30).w(200).h(120).pad(10)
    u.text(title)
    u.flow_right().fill_wh().pad(4)
    u.group_frames(start)

fn early_exit_in_ui_with(mut u: Ui, bail: bool) -> i32:
    with u.box().x(0).y(0).w(50).h(50):
        if bail:
            return 42
        u.rect().w(10).h(10)
    return 7

fn main() -> i32:
    mut ui = Ui.headless(400, 300)
    ui.mouse_x = 40.0
    ui.mouse_y = 40.0
    ui.mouse_pressed = true
    ui.mouse_down = true

    st = with ui.box().x(10).y(10).w(100).h(80).pad(8):
        ob = ui.outer_bounds()
        ib = ui.inner_bounds()
        assert(ob.x == 10 && ob.y == 10 && ob.w == 100 && ob.h == 80)
        assert(ib.x == 18 && ib.y == 18 && ib.w == 84 && ib.h == 64)
        ui.rect().w(20).h(20)

    assert(st.hovered && st.clicked)
    assert(st.bounds.x == 10 && st.bounds.y == 10 && st.bounds.w == 100 && st.bounds.h == 80)
    assert(st.inner.x == 18 && st.inner.y == 18 && st.inner.w == 84 && st.inner.h == 64)

    st2 = with ui.box().x(200).y(200).w(50).h(50):
        ui.rect().w(10).h(10)
    assert(!st2.hovered && !st2.clicked)

    # Multi-frame @requires(with) custom container returns outermost State
    card_st = with custom_card(ui, "Hello"):
        ui.rect().w(10).h(10)
    assert(card_st.hovered && card_st.clicked)
    assert(card_st.bounds.x == 20 && card_st.bounds.y == 30 && card_st.bounds.w == 200 && card_st.bounds.h == 120)
    assert(ui.depth == 0)

    # Early return inside statement-position with (sret cleanup)
    assert(early_exit_in_ui_with(ui, true) == 42)
    assert(ui.depth == 0)
    assert(early_exit_in_ui_with(ui, false) == 7)
    assert(ui.depth == 0)
    return 0
"#;
    assert_eq!(run_neo(src, "with_expr_returns_state_and_bounds"), 0);
}
