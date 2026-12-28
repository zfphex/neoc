#import "template.typ": *

= User Interface (`std.ui`) #status("v2")

This chapter specifies Neolang's single-pass immediate-mode user interface library (`std/ui.neo`),
built with pure Neolang language features (`@with`, `with` blocks, `set` style builders,
`Table[T]` SoA command tables, and SIMD tile rasterization) with zero widget IDs, zero retained
layout trees, and zero UI-specific compiler intrinsics.

== Single-Pass Immediate-Mode Architecture

#rule("ui.arch.single-pass")[
  `std.ui` resolves layout, hit-testing, and primitive emission in a single top-down pass:
  - No widget IDs or cross-frame widget tables are retained.
  - Every container (`with ui.flow_down()...:`, `flow_right`, `flow_up`, `flow_left`, `box`,
    `place_*`, `scroll`, `scroll_x`, `clipped`) pushes a lightweight `Frame` onto a
    fixed-depth stack and pops it via `@with(ui_pop) -> State`, backpatching container
    background bounds on scope exit. Because `with` is an expression that yields its
    `@with` exit-hook return value, callers can capture container interaction state directly
    (`st = with ui.flow_right()...: ...; if st.clicked:`). Custom multi-frame
    `@with` container widgets call `ui.group_frames(start_depth)` so `ui_pop` pops
    all frames pushed by the widget in LIFO order and returns the outermost frame's `State`.
  - Frame geometry queries distinguish `ui.outer_bounds()` (current frame's outer rect),
    `ui.inner_bounds()` (current frame's inner padded rect), and `ui.current_frame_bounds()`
    (remaining flow-available rect inside the inner bounds), alongside `ui.hit(rect)` for
    custom 2D canvas hit-testing.
  - Explicit positioning uses `x: Option[i32] = None` and `y: Option[i32] = None` across all
    style structs (`FlowStyle`, `RectStyle`, `TextStyle`, `CircleStyle`, `TextInputStyle`),
    avoiding zero-sentinel ambiguity (`x(0)` places at `0`, while `None` uses flow/anchor
    placement).
  - Every leaf primitive (`ui.rect()`, `ui.text(...)`, `ui.circle()`) resolves its final screen
    `Rect`, performs clipped and depth-occluded hit-testing, and emits homogeneous SoA draw
    commands (`Table[RectCmd]`, `Table[CircleCmd]`, `Table[TriCmd]`, `Table[TextRunCmd]`,
    plus `grads: Vec[GradCmd]`) immediately, returning a `State` value (`hovered`, `clicked`,
    `double_clicked`, `right_clicked`, `middle_clicked`, `down`, `released`, `bounds`,
    `inner`). `TextStyle` supports single-line `.ellipsis(bool)` truncation, and
    `CircleStyle` / `paint_circle` support `border` and `border_thickness`. Immediate paint
    helpers (`paint_rect`, `paint_rect_f`, `paint_circle`, `paint_circle_at`,
    `paint_triangle`, `paint_text`, `paint_gradient`), headless-safe window/input queries
    (`Ui.window: Option[Window]` with `Ui.headless` storing `None`; `ui.is_open()`,
    `ui.close()`, `ui.pressed_keys()`, `ui.waker() -> Option[WindowWaker]`, `is_key_down`,
    `is_key_pressed`, `wants_keyboard`, modifier flags `shift_down` / `ctrl_down` /
    `alt_down` / `cmd_down`, and `right_down` / `right_pressed`), and frame
    animation helpers (`animate_f32`, `animate_i32`) are also provided.
    `clicked` is the single-frame press edge matching `ui.mouse_pressed`; `down` tracks the
    held button matching `ui.mouse_down`.
  - Elevated containers (`depth > 0`) record their outer bounds into a per-frame occlusion
    list (`occluders`, promoted to `prev_occluders` at frame start); `point_in_clipped`
    rejects hits at lower depths inside any higher-depth occluder, preventing hover and
    click passthrough behind modals and popovers.
  - `ui.text_input(buf, focused, placeholder)` (with `text_input_style()`) supports caret
    navigation (`Left`/`Right`/`Home`/`End`, `Ctrl`/`Logo` word jumps, `Shift` selection),
    `Ctrl`/`Logo`+`A`/`C`/`X`/`V` (via `std.window`'s `clipboard_get` / `clipboard_set`),
    `Backspace`/`Delete` (with word delete), mouse caret placement, drag-to-select,
    double-click word selection, `.select_all(bool)` on initial focus, optional stable
    `.id(u64)`, and reports `blurred: bool` when focus is lost.
  - Deterministic single-pass proportional layouts use `split_h`, `split_v`, `Rect.split_h3`,
    `fill_w` / `fill_h` / negative `FillMinus` dimensions, and reverse flows (`flow_left`, `flow_up`).
]

== Geometric Safe-Area Idle Gate and Virtualization

#rule("ui.idle.gate")[
  To minimize power draw on high-refresh displays during pointer motion, `Ui` records the clipped
  bounds of interactive calls into a per-frame `hit_rects: Vec[Rect]` buffer:
  - When a pointer-only move arrives with no button pressed and no active animation,
    `ui_idle_check(mut ui, mx, my, mclick) -> bool` checks `(mx, my)` against a cached safe
    rectangle in $O(1)$ (4 scalar comparisons).
  - On cache miss, it scans `hit_rects` to verify whether any interactive boundary was crossed
    and computes a new separating safe rectangle. When `true`, `ui.input_changed()` remains
    `false` and the application skips layout and rendering and sleeps in `ui.wait()`.
]

#rule("ui.scroll.virtual")[
  Scroll state (`Scroll`) is caller-owned. `ui.scroll(s)` and `ui.scroll_x(s)` are
  annotated `@with(ui_pop_scroll)`, so `sc = with ui.scroll(s):` returns a `ScrollState`
  (`max_scroll`, `content_height`, `scrolled`, `direction`, `state`) directly on scope exit
  and records the computed extent so the next scroll call synchronizes those values back
  into `s`. Large lists use `s.virtual_range(count, row_h, viewport_h) -> VirtualRange`
  (optionally with `.content_h(total_h)` / `.content_w(total_w)`) to emit only visible items
  in $O("visible items")$. Unstyled geometry and interaction helpers (`Scroll.thumb_rect`,
  `Scroll.drag_scrollbar`, `Scroll.ensure_visible`) allow callers to render custom
  scrollbars without prescribing styling.
]

== Per-Run Text and Dirty-Tile CPU SIMD Rasterization

#rule("ui.render.tiles")[
  Text stays as compact per-run `TextRunCmd` rows (width-cached and content-hashed) rather than
  eagerly expanding every character into individual primitives before damage detection:
  - `ui.render_to_buffer` (backed by `std/ui_render.neo`) hashes draw commands into $64 times 32$ tiles, diffs against the
    previous frame's tile hashes with SIMD, and rasterizes only dirty tiles directly into the
    framebuffer using L1-resident SIMD sweeps and subpixel TrueType rendering (`std.font_renderer`).
]
