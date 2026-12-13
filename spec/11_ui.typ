#import "template.typ": *

= User Interface (`@state`, `@ui`, and `std.ui`) #status("v2")

This chapter specifies Neolang's data-oriented user interface architecture, combining
compiler-tracked reactive invalidation (`@state` and `@ui`), zero-closure indentation-scoped
layout (`@scope_exit` + `with`), a flat Structure-of-Arrays primitive table (`Table[UiPrim]`),
$32 times 32$ dirty-tile damage tracking, and pixel-parity CPU SIMD and native `@gpu`
compute rendering.

== Reactive State and UI Regions (`@state` & `@ui`)

#syntax[
```
StateAttr :
    "@state" NEWLINE

UiAttr :
    "@ui" ( "(" "always" ")" )? NEWLINE
```
]

#rule("ui.state.layout")[
  The `@state` attribute marks a `struct` for fine-grained reactive UI invalidation:
  - A `@state` struct is affine (non-`Copy`) and CANNOT be combined with `@repr(c)` or
    `@simd` (compile-time error `ui.state.layout`).
  - The compiler appends a hidden, 8-byte-aligned 24-byte trailing header
    `{ epoch: u64, region_mask: u64, state_id: u64 }` to the struct layout.
  - Mutating fields of a `@state` struct emits compiler-hoisted write barriers that
    increment `epoch` and atomically OR `region_mask` into the global `NEO_UI_DIRTY_MASK`
    bitset.
]

#rule("ui.table.reactive")[
  `Table[T]` headers natively participate in reactive UI invalidation:
  - Every `Table[T]` header carries a 64-bit `dirty_cols` bitmask, a `struct_epoch: u64`,
    and an atomic `region_mask: u64`.
  - Structural mutations (`push`, `clear`) increment `struct_epoch`, mark all columns dirty
    (`dirty_cols = !0`), and OR `region_mask` into `NEO_UI_DIRTY_MASK`.
  - Column element writes mark the corresponding column bit in `dirty_cols` and propagate
    `region_mask` into `NEO_UI_DIRTY_MASK`.
  - `TripleBuffer[Table[T]].swap()` marks all columns dirty on the newly published front
    table and propagates `region_mask` into `NEO_UI_DIRTY_MASK`.
]

#rule("ui.fn.sig")[
  Functions annotated with `@ui` or `@ui(always)` obey the following signature rules:
  - The first parameter MUST be a mutable struct (`mut ui: Ui`); otherwise the compiler
    emits `ui.fn.sig`.
  - Under `@ui` (tracked mode), every subsequent non-`Copy` struct parameter MUST be
    marked `@state`; passing an untracked non-`Copy` struct emits `ui.param.state`.
]

#rule("ui.region.cache")[
  Tracked `@ui` functions are automatically memoized in a thread-local region cache keyed by
  `(fn_id, state_id)`:
  - On entry, the compiler-emitted prologue checks:
    1. The `epoch` of each `@state` parameter.
    2. The `struct_epoch` and `dirty_cols` of each `Table[T]` parameter, masked against the
       compiler-inferred per-parameter column read mask—mutations to columns not read by the
       `@ui` function do NOT invalidate the region.
    3. A compiler-sized packed byte snapshot of all `Copy` value parameters.
  - When all tracked dependencies match the cached snapshot and the region's bit in the
    current frame dirty mask is clear, the function skips execution in $O(1)$.
  - Write barriers on `mut` `@state` parameters are deferred until actual field writes, so
    passing `mut s: State` to a `@ui` function without mutating it does NOT self-dirty the
    region.
]

#rule("ui.purity")[
  Calling untracked hardware clock intrinsics (`clock_cycles()`, `clock_nanos()`,
  `clock_frequency()`, `timer_overhead()`) or `extern:` functions inside a tracked `@ui`
  function emits a `ui.purity` warning. Annotating the function with `@ui(always)` (which
  bypasses region memoization and runs every frame) or `@allow(ui_untracked)` suppresses the
  warning.
]

#rule("ui.intrinsics")[
  The compiler provides four built-in UI runtime intrinsics:
  - `ui_frame_begin() -> u64` — atomically snapshots and clears `NEO_UI_DIRTY_MASK` for the
    upcoming frame and resets the active `@ui` parent stack.
  - `ui_region_reset()` — clears the thread-local `@ui` region cache and global dirty mask
    (for tests or window recreation).
  - `ui_debug_damage() -> bool` / `ui_set_debug_damage(on: bool)` — queries or toggles the
    live dirty-tile damage heat map (also enabled at launch via `--ui-debug-damage`).
]

== Example: Reactive `@state` and `@ui` Regions

```python
@state
struct PlayerState:
    hp:   i32 = 100
    mana: i32 = 50

struct ItemRow:
    price:  i32 = 0
    secret: i32 = 0

@ui
fn draw_hud(mut ui: Ui, mut f: UiFont, mut player: PlayerState):
    with ui.flow_down(12.0, 0.0):
        label = ui.frame_arena.format("HP: %", player.hp)
        ui_text(mut ui, mut f, label, 20.0, UI_WHITE)
        if ui_button_label(mut ui, mut f, "Heal +10", 15.0, 120.0, 36.0,
                           UI_GREEN, 0xFF66BB6A, UI_WHITE, 8.0):
            player.hp += 10

@ui
fn draw_prices(mut ui: Ui, mut f: UiFont, items: Table[ItemRow]):
    # Only reads `items.price`; mutating `items.secret` will NOT re-run this region.
    mut sum: i32 = 0
    loop i in 0..items.count:
        sum += items.price[i]
    ui_text(mut ui, mut f, ui.frame_arena.format("Total: %", sum), 16.0, UI_WHITE)
```

== Shared Primitive Schema (`std.ui.schema`)

#rule("ui.schema.prims")[
  `std.ui.schema` defines `UiPrim`, a flat 14-column Structure-of-Arrays primitive row stored
  in `Table[UiPrim]` (well within `Table[T]`'s 64-column limit):
  - Eight scalar geometry and clip columns (`x`, `y`, `w`, `h`, `clip_min_x`, `clip_min_y`,
    `clip_max_x`, `clip_max_y: f32`) enabling full-width SIMD layout and tile-binning sweeps.
  - Packed ARGB8888 `color: u32` and `border_color: u32` (`pack_rgba8(r, g, b, a)`),
    per-corner `radii_packed: u32` (`pack_radii(tl, tr, br, bl)`), `meta_packed: u32`
    (packing atlas coordinates for glyphs), `border_w: f32`, and
    `prim_flags: PrimFlags` (`RoundedRect`, `Border`, `Textured`, `Glyph`, `Clipped`).
]

== Scoped Layout, Input, and Core Widgets (`std.ui.layout`)

#rule("ui.layout.scopes")[
  `Ui` declares `@scope_exit(ui_pop_box)`, allowing containers to be authored as
  zero-closure indentation-scoped `with` blocks that push a `LayoutBox` onto the active
  parent scope and pop it on block exit:
  - Flow and alignment: `with ui.flow_down(gap, pad):`, `with ui.flow_right(gap, pad):`,
    `with ui.center():`, `with ui.align_right():`, and `with ui.align_bottom():`.
  - Clipping, scrolling, and virtualization: `with ui.clip_rect(w, h):` (intersects child
    clip bounds and hit-test rectangles), `with ui.scroll_area(mut scroll, w, h, content_h):`,
    and `with ui.virtual_list(w, h, range):`.
  - Single-pass flex containers: `with ui.flex_row(gap, pad):` and `with ui.flex_col(gap, pad):`.
]

#rule("ui.layout.pipeline")[
  Layout separates box declaration from primitive emission using a contiguous Structure-of-Arrays
  `Table[LayoutBox]` arena (`ui.boxes`, 31 columns with bit-packed `box_flags`):
  - *Build Pass (User Code Runs Once):* Containers and widgets append lightweight `LayoutBox`
    rows (parent index, sizing modes `SIZE_FIT` / `SIZE_FIXED` / `SIZE_GROW`, padding, gap,
    clipping, and widget payload) into `ui.boxes` without emitting primitives. Interactive
    widgets resolve immediate hover/click state against the previous frame's resolved bounds
    (`prev_hits` / `prev_scrolls`), falling back to a running scope estimate on frame 1.
  - *Layout Pass (`ui_layout_boxes`, In-Place SoA Math):*
    1. A reverse pass (`N - 1` down to `0`) computes bottom-up fit-content sizes, propagates
       `SIZE_GROW` requirements to `SIZE_FIT` ancestors, and accumulates per-container fixed
       sums and flex weight sums.
    2. A forward pass (`0` to `N - 1`) resolves `SIZE_GROW` / flex dimensions, width-dependent
       text wrapping, alignment and centering offsets, intersected clip rectangles, and final
       `(x, y, w, h)` coordinates.
  - *Emit Pass (`ui_emit_boxes`):* A single linear pass records resolved bounds for
    interactive widgets and scroll viewports, culls zero-size or out-of-clip boxes, and emits
    visible `UiPrim` rows and clipped `HitRect` entries at their exact final coordinates.
]

#rule("ui.layout.dpi")[
  Logical layout coordinates, widget dimensions, border widths, corner radii, clip
  rectangles, and font sizes scale by `ui.dpi` into physical framebuffer pixels. When a
  window's display scale factor changes, updating `ui.dpi` and resetting the glyph atlas
  (`ui_font_reset_atlas`) re-rasterizes glyphs at native resolution while keeping pointer
  hit-testing and virtual scrolling aligned.
]

#rule("ui.layout.frame")[
  A UI frame follows a deterministic zero-allocation lifecycle:
  - *Idle Gate:* `ui_idle_check(mut ui, mx, my, mclick) -> bool` performs single-tile
    hit-testing and checks active animations and reactive dirty bits; when `true`, the
    application may sleep on `win.wait_for_event()` with zero layout or rendering work.
  - *Frame Begin / Input / End:* `ui_begin_frame(mut ui, w, h, mx, my, mdown, mclick)`
    resets per-frame box, primitive, glyph, and hit tables; `ui_feed_scroll`, `ui_feed_key`, and
    `ui_feed_char` ingest window events; `with ui.frame_arena.checkpoint():` scopes
    zero-allocation `ui.frame_arena.format(...)` strings; and `ui_end_frame(mut ui)` runs
    `ui_layout_boxes`, emits visible primitives and hit rects via `ui_emit_boxes`, hashes
    primitives per $32 times 32$ tile against the previous frame to mark dirty tiles, and bins
    primitives and hit rects into `ui.tiles`.
  - *Animations:* `ui_hover_t(mut ui, speed, dt, hovered) -> f32` tracks smooth positional
    hover transitions and sets `ui.anim_active` while in motion.
]

#rule("ui.layout.widgets")[
  `std.ui.layout` provides core immediate-mode widgets backed by `Table[LayoutBox]`,
  `Table[UiPrim]`, and `TileGrid` hit-testing:
  - `ui_rect`, `ui_badge`, `ui_button`, `ui_button_label`, `ui_text`, `ui_flex_rect`, and
    `ui_wrapped_text_box`.
  - `ui_checkbox` (click-to-toggle boolean state), `ui_slider` (click and pointer-captured
    drag across `[min, max]`), and `ui_text_input` (`TextInputState` with focus, cursor
    navigation, character insertion, backspace, inner clipping, and Enter submission).
  - Virtualized lists (`ScrollState`, `VirtualRange`, `ui_virtual_list_range`,
    `ui_virtual_list_update`, `with ui.virtual_list(...)`) that emit only visible rows plus
    sub-row scroll offset, scaling to tens of thousands of rows in $O("visible rows")$.
]

== Tile Grid, Damage Tracking, and Hit-Testing (`std.ui.tiles`)

#rule("ui.tiles.grid")[
  `TileGrid` partitions the framebuffer into $32 times 32$-pixel tiles (`TILE_SHIFT = 5`,
  `TILE_SIZE = 32`):
  - Damage detection uses order-sensitive per-tile `u64` hashing (`tile_hashes` vs.
    `prev_tile_hashes` via `tile_grid_hash_and_bin`): each primitive's geometry, clip rect,
    and visual fields are mixed into every overlapped tile in Z-order, making invalidation
    immune to primitive index shifts and automatic for removed primitives.
  - Dirty tiles are OR'd into a zero-hash 64-bit-word bitset (`dirty_words`) compacted into
    `dirty_list` for rendering, with explicit helpers `tile_grid_mark_rect`,
    `tile_grid_mark_all_dirty`, `tile_grid_bin_dirty`, and `tile_grid_clear_dirty`.
  - Per-tile CSR-style index lists (`tile_counts`, `tile_offs`, `tile_prims`) bin only the
    primitives overlapping each dirty tile using cached tile bounds from the hash pass.
]

#rule("ui.tiles.hit")[
  Interactive widget bounds are stored in `Table[HitRect]` and binned into per-tile hit
  lists (`hit_counts`, `hit_offs`, `hit_prims`). `tile_hit_test(tiles, hits, x, y) -> u32`
  resolves the topmost widget under $(x, y)$ by scanning only the single $32 times 32$ tile
  containing the pointer, honoring all active `clip_rect` bounds.
]

== Text Shaping and Subpixel Glyph Atlas (`std.ui.font_atlas`)

#rule("ui.text.atlas")[
  `UiFont` (`std.ui.font_atlas`, initialized via `ui_font_load_system`) rasterizes TrueType
  outlines directly in Neolang using analytic signed-area scanline coverage followed by a
  5-tap energy-conserving ClearType FIR filter across 3 subpixel horizontal phases:
  - Rasterized glyphs are shelf-packed into a shared $512 times 512$ `0x00RRGGBB` coverage
    atlas (`atlas: Vec[u32]`, versioned by `atlas_gen: u32`) indexed by an open-addressed
    glyph cache (`Table[UiAtlasGlyph]`).
  - Both CPU and GPU renderers sample the exact same atlas buffer, guaranteeing identical
    subpixel text rendering across backends.
]

#rule("ui.text.cache")[
  `UiFont` (`std.ui.font_atlas`: `ui_font_measure_wrapped`, `ui_font_next_frame`) caches
  shaped text measurements and line-wrap dimensions in a flat content-addressed 8-way
  associative LRU slab keyed by `(hash(str), size_px_x16, max_w_x16)`. Cache misses compute
  dimensions from real TrueType advances, kerning, and line height (with monospace fallback
  when no font outline is bound), backing `ui_wrapped_text_box` with zero heap string
  allocations on repeated frames.
]

== Dual-Compiled SDF Shading and CPU/GPU Rendering

#rule("ui.render.sdf")[
  `std.ui.sdf` defines pure POD `@inline` shading routines—including `rounded_box_sdf`,
  `corner_radius_for`, `shade_rounded_rect`, and Porter-Duff source-over `blend_over_u32`—
  that are dual-compiled identically by the CPU SIMD renderer (`std.ui.render_cpu`) and the
  native GPU compute renderer (`std.ui.render_gpu`).
]

#rule("ui.render.cpu")[
  `CpuRenderer` (`std.ui.render_cpu`: `cpu_render_dirty_tiles`,
  `cpu_render_dirty_tiles_with_atlas`) is strictly single-threaded with zero thread-pool
  wakeups:
  - When `tiles.dirty_list.len == 0`, it returns `0` immediately.
  - Each dirty $32 times 32$ tile is rasterized into a 4 KiB L1d-resident scratch tile and
    flushed to the persistent backing buffer (`pixels: Vec[u32]`) using `@stream(unfenced)`
    `simd loop` followed by a single trailing `simd_stream_fence()`.
]

#rule("ui.render.gpu")[
  `GpuRenderer` (`std.ui.render_gpu`: `gpu_render_dirty_tiles`,
  `gpu_render_and_present_with_atlas`, `gpu_present_cpu_pixels`) executes the same
  dirty-tile pipeline on Metal 4 and Vulkan 1.4 via `@gpu(compute, 16, 16, 1)`
  (`ui_tile_compute`):
  - All tile inputs are passed through a 112-byte `@repr(c)` `UiTileRoot` struct (within the
    128-byte Vulkan push-constant limit) referencing a `Gpu[GpuPrimCols]` descriptor over the
    14 contiguous SoA primitive column buffers (uploaded directly from `Table[UiPrim]` with
    zero CPU AoS repacking), `dirty_tiles`, per-tile bin offsets/counts/indices, and the
    shared glyph atlas.
  - `gpu_present_cpu_pixels` uploads CPU-rasterized ARGB8888 (little-endian BGRA8) pixels
    directly into a persistent `FORMAT_BGRA8_UNORM` texture via `texture_write_u32` and
    blits to the swapchain in a single submission without a compute unpack pass.
  - When `tiles.dirty_list.len == 0`, the renderer returns `0` with zero GPU command
    submissions or device wakeups.
  - Applications may initialize `GpuRenderer` asynchronously via `spawn` while rendering
    immediately on `CpuRenderer`, and switch seamlessly between CPU SIMD and GPU compute
    backends at runtime.
]

#rule("ui.render.parity")[
  *CPU/GPU Pixel Parity and Damage Heat Map.* Because both renderers share `std.ui.sdf`,
  `TileGrid`, and the `UiFont` subpixel atlas, their output maintains a maximum per-channel
  difference of at most $1 / 255$ across rounded rectangles, borders, clipped regions, and
  subpixel-AA text. When `--ui-debug-damage` (or `ui_set_debug_damage(true)`) is active,
  both renderers overlay a per-tile redraw heat map progressing from cool cyan/green on
  single redraws to hot red on repeatedly dirtied tiles.
]
