#import "template.typ": *

= User Interface (`std.ui`) #status("v2")

This chapter specifies Neolang's single-pass immediate-mode user interface library (`std/ui.neo`),
built with pure Neolang language features (`@scope_exit`, `with` blocks, `set` style builders,
`Table[T]` SoA command tables, and SIMD tile rasterization) with zero widget IDs, zero retained
layout trees, and zero UI-specific compiler intrinsics.

== Single-Pass Immediate-Mode Architecture

#rule("ui.arch.single-pass")[
  `std.ui` resolves layout, hit-testing, and primitive emission in a single top-down pass:
  - No widget IDs or cross-frame widget tables are retained.
  - Every container (`with ui.flow_down()...:`, `flow_right`, `flow_up`, `flow_left`, `place_*`,
    `scroll`, `clipped`) pushes a lightweight `Frame` onto a fixed-depth stack and pops it via
    `@scope_exit(ui_pop)`, backpatching container background bounds on scope exit.
  - Every leaf primitive (`ui.rect()`, `ui.text(...)`, `ui.circle()`) resolves its final screen
    `Rect`, performs clipped hit-testing, and emits homogeneous SoA draw commands (`Table[RectCmd]`,
    `Table[CircleCmd]`, `Table[TriCmd]`, `Table[TextRunCmd]`, plus `grads: Vec[GradCmd]`)
    immediately, returning a `State` value (`hovered`, `clicked`, `double_clicked`, `down`,
    `released`, `bounds`, `inner`). Immediate paint helpers (`paint_rect`, `paint_rect_f`,
    `paint_circle`, `paint_circle_at`, `paint_triangle`, `paint_text`, `paint_gradient`) and
    frame animation helpers (`animate_f32`, `animate_i32`) are also provided.
    `clicked` is the single-frame press edge matching `ui.mouse_pressed`; `down` tracks the
    held button matching `ui.mouse_down`.
  - `ui.text_input(buf, focused, placeholder)` supports caret navigation (`Left`/`Right`/`Home`/`End`,
    `Ctrl` word jumps, `Shift` selection), `Ctrl+A`/`C`/`X`/`V` (via `std.window`'s
    `clipboard_get` / `clipboard_set`), `Backspace`/`Delete` (with `Ctrl` word delete),
    mouse caret placement, drag-to-select, double-click word selection, and `.select_all(bool)`
    on initial focus.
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
  Scroll state (`Scroll`) is caller-owned. On scope exit of `with ui.scroll(s):`, `ui_pop`
  records the computed `max_scroll` and `content_height` in `ui` (exposed via
  `ui.last_scroll`), and the next `ui.scroll(s)` call synchronizes those values back into
  `s`. Large lists use `s.virtual_range(count, row_h, viewport_h) -> VirtualRange` to emit
  only visible rows in $O("visible rows")$.
]

== Per-Run Text and Dirty-Tile CPU SIMD Rasterization

#rule("ui.render.tiles")[
  Text stays as compact per-run `TextRunCmd` rows (width-cached and content-hashed) rather than
  eagerly expanding every character into individual primitives before damage detection:
  - `ui.render_to_buffer` (backed by `std/ui_render.neo`) hashes draw commands into $64 times 32$ tiles, diffs against the
    previous frame's tile hashes with SIMD, and rasterizes only dirty tiles directly into the
    framebuffer using L1-resident SIMD sweeps and subpixel TrueType rendering (`std.font_renderer`).
]
