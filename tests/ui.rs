//! Integration tests for single-pass `std/ui.neo`:
//! - Single-pass flow/split layout, clipped hit-testing, and dirty-tile diffing
//! - Geometric safe-area idle gate (`ui_idle_check` / `input_changed`)
//! - Caller-owned `Scroll` (`scroll_sync`) and stateless `virtual_list_range`

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;

fn run_neo(src: &str, tag: &str) -> i32 {
    let tmp = std::path::PathBuf::from(format!("examples/_tmp_test_{tag}.neo"));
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
    mut ui = ui_create_headless(640, 480)
    mut fb = Vec[u32]()
    fb.resize(640 * 480, rgb(16, 16, 16))

    # Frame 1: mouse inside first button (x=30, y=30)
    ui_begin(mut ui, 640, 480, 30.0, 30.0, true, true, 0, 0.016, 0.0)
    mut clicked_a = false
    mut clicked_b = false
    with ui.flow_down().pad(10).gap(10):
        a = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
        b = ui.rect().w(100).h(40).bg(rgb(50, 180, 100))
        assert(a.bounds.x == 10 && a.bounds.y == 10 && a.bounds.w == 100 && a.bounds.h == 40)
        assert(b.bounds.x == 10 && b.bounds.y == 60 && b.bounds.w == 100 && b.bounds.h == 40)
        clicked_a = a.clicked
        clicked_b = b.clicked
    assert(clicked_a && !clicked_b)
    d1 = render_ui_to_buffer(mut ui, fb.as_mut_slice(), 640, 480, 1, rgb(16, 16, 16))
    assert(d1 > 0)

    # Frame 2: identical visuals -> 0 dirty tiles
    ui_begin(mut ui, 640, 480, 30.0, 30.0, false, false, 0, 0.016, 0.016)
    with ui.flow_down().pad(10).gap(10):
        _ = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
        _ = ui.rect().w(100).h(40).bg(rgb(50, 180, 100))
    d2 = render_ui_to_buffer(mut ui, fb.as_mut_slice(), 640, 480, 1, rgb(16, 16, 16))
    assert(d2 == 0)

    # Frame 3: mouse leaves button -> hover color changes -> >0 dirty tiles
    ui_begin(mut ui, 640, 480, 300.0, 300.0, false, false, 0, 0.016, 0.032)
    with ui.flow_down().pad(10).gap(10):
        _ = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
        _ = ui.rect().w(100).h(40).bg(rgb(50, 180, 100))
    d3 = render_ui_to_buffer(mut ui, fb.as_mut_slice(), 640, 480, 1, rgb(16, 16, 16))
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
    mut ui = ui_create_headless(640, 480)
    mut fb = Vec[u32]()
    fb.resize(640 * 480, rgb(16, 16, 16))

    # Build frame with a single interactive button at (20, 20, 100, 40)
    ui_begin(mut ui, 640, 480, 300.0, 300.0, false, false, 0, 0.016, 0.0)
    assert(ui.input_changed())
    with ui.place_down().x(20).y(20):
        _ = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
    _ = render_ui_to_buffer(mut ui, fb.as_mut_slice(), 640, 480, 1, rgb(16, 16, 16))

    # Stationary pointer -> idle
    ui_begin(mut ui, 640, 480, 300.0, 300.0, false, false, 0, 0.016, 0.016)
    assert(!ui.input_changed())

    # Move pointer across empty background (no boundary crossed) -> idle
    ui_begin(mut ui, 640, 480, 450.0, 350.0, false, false, 0, 0.016, 0.032)
    assert(!ui.input_changed())
    ui_begin(mut ui, 640, 480, 500.0, 400.0, false, false, 0, 0.016, 0.048)
    assert(!ui.input_changed())

    # Cross into button (20..120, 20..60) -> dirty!
    ui_begin(mut ui, 640, 480, 50.0, 35.0, false, false, 0, 0.016, 0.064)
    assert(ui.input_changed())
    with ui.place_down().x(20).y(20):
        st = ui.rect().w(100).h(40).bg(rgb(50, 100, 200)).hover(rgb(80, 130, 230))
        assert(st.hovered)

    # Move inside the same button -> idle!
    ui_begin(mut ui, 640, 480, 80.0, 45.0, false, false, 0, 0.016, 0.080)
    assert(!ui.input_changed())

    # Cross back out of the button -> dirty!
    ui_begin(mut ui, 640, 480, 200.0, 200.0, false, false, 0, 0.016, 0.096)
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
    mut ui = ui_create_headless(640, 480)
    mut s = Scroll(..default)
    s.offset = 280.0
    vr = virtual_list_range(s, 10000, 28.0, 280.0)
    assert(vr.first == 10)
    assert(vr.end == 22)
    assert(vr.sub_off == 0.0)

    # Verify scroll_sync populates caller-owned Scroll without any slot table in Ui
    ui_begin(mut ui, 640, 480, 50.0, 50.0, false, false, 0, 0.016, 0.0)
    with ui.scroll(s).bounds(Rect(0, 0, 200, 100)):
        mut i: i32 = 0
        loop i < 10:
            _ = ui.rect().w(200).h(30).bg(rgb(40, 40, 40))
            i += 1
    scroll_sync(ui, s)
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
    mut ui = ui_create_headless(256, 128)
    mut fb = Vec[u32]()
    bg = rgb(16, 16, 16)
    fb.resize(256 * 128, bg)

    # Initial frame with debug_damage off -> top-left tile border stays pure bg
    ui_begin(mut ui, 256, 128, -1.0, -1.0, false, false, 0, 0.016, 0.0)
    _ = ui.rect().x(10).y(10).w(40).h(20).bg(rgb(50, 100, 200))
    _ = render_ui_to_buffer(mut ui, fb.as_mut_slice(), 256, 128, 1, bg)
    assert(fb[0] == bg)

    # Enable debug_damage -> tile (0,0) gets heat=48 and opaque cyan border at pixel (0,0)
    ui.set_debug_damage(true)
    ui_begin(mut ui, 256, 128, -1.0, -1.0, false, false, 0, 0.016, 0.016)
    _ = ui.rect().x(10).y(10).w(40).h(20).bg(rgb(50, 100, 200))
    d1 = render_ui_to_buffer(mut ui, fb.as_mut_slice(), 256, 128, 1, bg)
    assert(d1 > 0)
    assert(ui.cache.tile_heat[0] == 48)
    assert(fb[0] != bg)
    assert(ui.animating)

    # Next unchanged frame cools heat by 12 (48 -> 36)
    ui_begin(mut ui, 256, 128, -1.0, -1.0, false, false, 0, 0.016, 0.032)
    _ = ui.rect().x(10).y(10).w(40).h(20).bg(rgb(50, 100, 200))
    _ = render_ui_to_buffer(mut ui, fb.as_mut_slice(), 256, 128, 1, bg)
    assert(ui.cache.tile_heat[0] == 36)
    return 0
"#;
    assert_eq!(run_neo(src, "debug_damage"), 0);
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
