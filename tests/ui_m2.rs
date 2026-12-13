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
fn test_ui_signature_sized_snapshots() {
    let src = r#"
struct DummyUi:
    runs: i32

struct BigPod:
    data: [u64, 40]

@state
struct State:
    value: i32

@ui
fn draw_big(mut ui: DummyUi, big: BigPod, tail: i32):
    ui.runs += 1

@ui
fn draw_many(mut ui: DummyUi, a: State, b: State, c: State, d: State, e: State, f: State, g: State, h: State, last: State):
    ui.runs += 1

@ui
fn draw_empty(mut ui: DummyUi):
    ui.runs += 1

fn main() -> i32:
    ui_region_reset()
    mut ui = DummyUi(runs: 0)
    mut big = BigPod(data: splat(0))
    first = State(value: 1)
    mut last = State(value: 2)
    draw_empty(mut ui)
    draw_big(mut ui, big, 0)
    draw_many(mut ui, first, first, first, first, first, first, first, first, last)
    if ui.runs != 3:
        return 1
    draw_empty(mut ui)
    draw_big(mut ui, big, 0)
    draw_many(mut ui, first, first, first, first, first, first, first, first, last)
    if ui.runs != 3:
        return 2
    big.data[39] = 1
    draw_big(mut ui, big, 0)
    draw_big(mut ui, big, 1)
    if ui.runs != 5:
        return 3
    last.value += 1
    draw_many(mut ui, first, first, first, first, first, first, first, first, last)
    draw_many(mut ui, first, first, first, first, first, first, first, first, last)
    if ui.runs != 6:
        return 4
    return 0
"#;
    assert_eq!(run_jit_i32(src, CompileOptions::default()).unwrap(), 0);
}

#[test]
fn test_ui_purity_warnings() {

    // `clock_cycles()` inside `@ui` produces `ui.purity` warning
    let impure = r#"
struct DummyUi:
    runs: i32

@ui
fn draw_impure(mut ui: DummyUi):
    _ = clock_cycles()
    ui.runs += 1

fn main() -> i32:
    return 0
"#;
    let compiled = compile_source("impure.neo", impure, CompileOptions::default()).unwrap();
    assert!(
        compiled.diags.items().iter().any(|d| d.rule == Some("ui.purity")),
        "expected ui.purity warning"
    );

    // `@ui(always)` suppresses `ui.purity` warning
    let always_ok = r#"
struct DummyUi:
    runs: i32

@ui(always)
fn draw_always(mut ui: DummyUi):
    _ = clock_cycles()
    ui.runs += 1

fn main() -> i32:
    return 0
"#;
    let compiled = compile_source("always.neo", always_ok, CompileOptions::default()).unwrap();
    assert!(
        !compiled.diags.items().iter().any(|d| d.rule == Some("ui.purity")),
        "unexpected ui.purity warning on @ui(always)"
    );
}

#[test]
fn test_ui_auto_skip_deferred_barriers_and_table_auto_read_mask() {
    let src = r#"
struct DummyUi:
    hud_runs: i32 = 0
    inv_runs: i32 = 0

@state
struct PlayerState:
    hp: i32 = 100
    mana: i32 = 50

struct ItemRow:
    price: i32 = 0
    secret: i32 = 0

@ui
fn draw_hud(mut ui: DummyUi, mut player: PlayerState, trigger_heal: bool):
    ui.hud_runs += 1
    if trigger_heal:
        player.hp += 10

@ui
fn draw_prices(mut ui: DummyUi, items: Table[ItemRow]):
    ui.inv_runs += 1
    mut sum: i32 = 0
    loop i in 0..items.count:
        sum += items.price[i]
    _ = sum

fn main() -> i32:
    ui_region_reset()
    mut ui = DummyUi(..default)
    mut player = PlayerState(hp: 100, mana: 50)
    mut items = Table[ItemRow]()
    items.push(ItemRow(price: 10, secret: 1))

    # Frame 1: first run executes both @ui functions
    _ = ui_frame_begin()
    draw_hud(mut ui, mut player, false)
    draw_prices(mut ui, items)
    assert(ui.hud_runs == 1)
    assert(ui.inv_runs == 1)

    # Frame 2: passing `mut player` without writing MUST NOT self-dirty -> both skip!
    _ = ui_frame_begin()
    draw_hud(mut ui, mut player, false)
    draw_prices(mut ui, items)
    assert(ui.hud_runs == 1)
    assert(ui.inv_runs == 1)

    # Frame 3: mutate an UNREAD column (`items.secret`) -> `draw_prices` still skips!
    items.secret[0] = 99
    _ = ui_frame_begin()
    draw_prices(mut ui, items)
    assert(ui.inv_runs == 1)

    # Frame 4: mutate a READ column (`items.price`) -> `draw_prices` re-runs!
    items.price[0] = 25
    _ = ui_frame_begin()
    draw_prices(mut ui, items)
    assert(ui.inv_runs == 2)

    # Frame 5: clean again -> skips!
    _ = ui_frame_begin()
    draw_prices(mut ui, items)
    assert(ui.inv_runs == 2)

    # Frame 6: mutate `player.hp` externally -> hoisted write barrier dirties `draw_hud`!
    player.hp = 80
    _ = ui_frame_begin()
    draw_hud(mut ui, mut player, false)
    assert(ui.hud_runs == 2)

    # Frame 7: clean again -> `draw_hud` skips!
    _ = ui_frame_begin()
    draw_hud(mut ui, mut player, false)
    assert(ui.hud_runs == 2)

    # Frame 8: trigger heal inside `draw_hud` -> runs and mutates `player.hp` to 90
    _ = ui_frame_begin()
    draw_hud(mut ui, mut player, true)
    assert(ui.hud_runs == 3)
    assert(player.hp == 90)

    # Frame 9: `player` was dirtied inside Frame 8 -> next frame sees updated epoch
    _ = ui_frame_begin()
    draw_hud(mut ui, mut player, false)
    assert(ui.hud_runs == 4)

    # Frame 10: clean again -> skips!
    _ = ui_frame_begin()
    draw_hud(mut ui, mut player, false)
    assert(ui.hud_runs == 4)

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
    ui_region_reset()
    mut ui = ui_new(256, 256, 1.0)

    # Frame 1: emit a button at (0, 0) size 80x32
    ui_begin_frame(mut ui, 256, 256, -1.0, -1.0, false, false)
    _ = ui_button(mut ui, 80.0, 32.0, UI_BLUE, UI_ACCENT, 4.0)
    ui_end_frame(mut ui)

    # Single-tile hit-testing
    assert(tile_hit_test(ui.tiles, ui.hits, 10.0, 10.0) == 1)
    assert(tile_hit_test(ui.tiles, ui.hits, 200.0, 200.0) == 0)

    # Idle gate: moving mouse over empty space (hover 0 -> 0) with clean dirty mask returns true
    assert(ui_idle_check(mut ui, 200.0, 200.0, false))
    assert(ui_idle_check(mut ui, 210.0, 215.0, false))
    # Moving mouse onto the button changes hover (0 -> 1) -> NOT idle!
    assert(!ui_idle_check(mut ui, 15.0, 15.0, false))
    assert(ui.hovered_id == 1)
    # Staying on the button without click -> idle again!
    assert(ui_idle_check(mut ui, 20.0, 15.0, false))

    # Positional hover_t fade
    t1 = ui_hover_t(mut ui, 10.0, 0.05, true)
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
