use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::{compile_file, compile_source, run_jit_i32};
use neoc::link::jit::JitMemory;

#[test]
fn test_state_rejects_repr_c_and_simd_and_enforces_affine() {
    let bad_repr = r#"
@state
@repr(c)
struct BadA:
    x: i32
fn main() -> i32:
    return 0
"#;
    let err = compile_source("bad_repr.neo", bad_repr, CompileOptions::default())
        .err()
        .expect("expected error");
    assert!(err.has_rule("ui.state.layout"), "expected ui.state.layout, got:\n{err}");

    let bad_simd = r#"
@state
@simd
struct BadB:
    x: f32
    y: f32
fn main() -> i32:
    return 0
"#;
    let err = compile_source("bad_simd.neo", bad_simd, CompileOptions::default())
        .err()
        .expect("expected error");
    assert!(err.has_rule("ui.state.layout"), "expected ui.state.layout, got:\n{err}");

    // `@state` must be affine (non-Copy): moving twice is a compile error
    let affine_err = r#"
@state
struct Player:
    hp: i32

fn take(own p: Player):
    _ = p.hp

fn main() -> i32:
    p = Player(hp: 10)
    take(own p)
    take(own p)
    return 0
"#;
    let err = compile_source("affine.neo", affine_err, CompileOptions::default())
        .err()
        .expect("expected error");
    assert!(err.has_errors(), "expected move error on @state");
}

#[test]
fn test_state_frame_level_invalidation_and_deferred_barriers() {
    let src = r#"
struct Stats:
    hp: i32 = 100

@state
struct PlayerState:
    stats: Stats = Stats(hp: 100)
    mana: i32 = 50

fn bump_stats(mut s: Stats):
    s.hp += 5

fn draw_hud(mut player: PlayerState, trigger_heal: bool):
    if trigger_heal:
        player.stats.hp += 10

fn main() -> i32:
    _ = ui_frame_begin()
    mut player = PlayerState(stats: Stats(hp: 100), mana: 50)
    assert(ui_frame_begin() == 0)

    # Passing `mut player` without writing MUST NOT dirty the frame mask
    draw_hud(mut player, false)
    assert(ui_frame_begin() == 0)

    # Mutating `player.stats.hp` inside a callee dirties the frame mask
    draw_hud(mut player, true)
    assert(player.stats.hp == 110)
    assert(ui_frame_begin() != 0)
    assert(ui_frame_begin() == 0)

    # External field write dirties the frame mask
    player.mana = 40
    assert(ui_frame_begin() != 0)
    assert(ui_frame_begin() == 0)

    # Passing a non-@state sub-struct `mut player.stats` to a helper dirties the frame mask
    bump_stats(mut player.stats)
    assert(player.stats.hp == 115)
    assert(ui_frame_begin() != 0)
    assert(ui_frame_begin() == 0)

    # Struct spread update dirties the frame mask
    player = PlayerState(..player, mana: 25)
    assert(player.stats.hp == 115 && player.mana == 25)
    assert(ui_frame_begin() != 0)
    assert(ui_frame_begin() == 0)

    return 0
"#;
    let code = run_jit_i32(src, CompileOptions::default()).expect("JIT failed");
    assert_eq!(code, 0);
}

#[test]
fn test_std_ui_m2_hit_test_idle_gate_hover_t_virtual_list_and_text_cache() {
    let src = r#"
use font
use ui.schema
use ui.tiles
use ui.font_atlas
use ui.layout

fn main() -> i32:
    _ = ui_frame_begin()
    mut ui = ui_new(256, 256, 1.0)

    # Frame 1: emit a button at (0, 0) size 80x32
    ui_begin_frame(mut ui, 256, 256, -1.0, -1.0, false, false)
    _ = ui_button(mut ui, 80.0, 32.0, UI_BLUE, UI_ACCENT, 4.0)
    ui_end_frame(mut ui)

    # Idle gate: moving mouse over empty space (hover 0 -> 0) with clean dirty mask returns true
    assert(ui_idle_check(mut ui, 200.0, 200.0, false))
    assert(ui_idle_check(mut ui, 210.0, 215.0, false))
    # Moving mouse onto the button changes hover (0 -> 1) -> NOT idle!
    assert(!ui_idle_check(mut ui, 15.0, 15.0, false))
    # Staying on the button without click -> idle again!
    assert(ui_idle_check(mut ui, 20.0, 15.0, false))

    assert(ui_idle_check(mut ui, 79.0, 31.0, false))
    assert(!ui_idle_check(mut ui, 80.0, 15.0, false))
    assert(ui_idle_check(mut ui, 90.0, 15.0, false))
    # A new layout invalidates the cached empty area.
    ui_begin_frame(mut ui, 256, 256, 90.0, 15.0, false, false)
    ui_rect(mut ui, 1.0, 32.0, UI_RED, 0.0)
    _ = ui_button(mut ui, 120.0, 32.0, UI_BLUE, UI_ACCENT, 4.0)
    ui_end_frame(mut ui)
    assert(!ui_idle_check(mut ui, 90.0, 32.0, false))

    # Caller-owned fade; rebuilding in a different order cannot mix values.
    t1 = ui_hover_t(mut ui, 10.0, 0.05, true, 0.0)
    t2 = ui_hover_t(mut ui, 10.0, 0.025, false, t1)
    assert(t2 > 0.24 && t2 < 0.26)
    assert(t1 > 0.49 && t1 < 0.51)
    assert(ui.anim_active)

    # Virtual list windowing + sub-row offset
    scroll = ScrollState(offset_y: 42.0, velocity_y: 0.0, row_h: 28.0)
    vr = ui_virtual_list_range(scroll, 1000, 112.0)
    assert(vr.first == 1)
    assert(vr.end == 7)
    assert(vr.sub_off < -13.9 && vr.sub_off > -14.1)

    # Content-addressed shaped-run cache on UiFont: miss on first call, 100% hit on repeat
    mut uf = ui_font_new(Font(handle: 0))
    w1, h1, hit1 = ui_font_measure_wrapped(mut uf, "HP: 100", 16.0, 0.0)
    assert(!hit1)
    assert(w1 > 0.0 && h1 > 0.0)
    ui_font_next_frame(mut uf)
    w2, h2, hit2 = ui_font_measure_wrapped(mut uf, "HP: 100", 16.0, 0.0)
    assert(hit2)
    assert(w1 == w2 && h1 == h2)
    assert(uf.run_hits == 1 && uf.run_misses == 1)

    return 0
"#;
    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_m2_test.neo");
    std::fs::write(&ws_tmp, src).expect("write ws temp neo file");
    let mut opts = CompileOptions::default();
    opts.profile = CompileProfile::Sandbox;
    let res = compile_file(&ws_tmp, opts);
    let _ = std::fs::remove_file(&ws_tmp);

    let compiled = match res {
        Ok(c) => c,
        Err(e) => panic!("sandbox compile_file failed:\n{e}"),
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let exit_code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(exit_code, 0);
}
