#import "template.typ": *

= User Interface (`@state` and `std.ui`) #status("v2")

This chapter specifies Neolang's data-oriented user interface architecture, combining
compiler-tracked frame-level invalidation (`@state` and `NEO_UI_DIRTY_MASK`), zero-closure
indentation-scoped layout (`@scope_exit` + `with`), a flat Structure-of-Arrays primitive table
(`Table[UiPrim]`), $32 times 32$ dirty-tile damage tracking, and pixel-parity CPU SIMD and
native `@gpu` compute rendering.

== Reactive State Invalidation (`@state`)

#syntax[
```
StateAttr :
    "@state" NEWLINE
```
]

#rule("ui.state.layout")[
  The `@state` attribute marks a `struct` for frame-level reactive UI invalidation:
  - A `@state` struct is affine (non-`Copy`) and CANNOT be combined with `@repr(c)` or
    `@simd` (compile-time error `ui.state.layout`).
  - Mutating fields of a `@state` struct (or updating it via struct spread) emits
    compiler-hoisted inline write barriers using a relaxed test-before-atomic fast path:
    `if (load_relaxed(NEO_UI_DIRTY_MASK) & bits) != bits { atomic_or_relaxed(bits) }`. Once
    a dirty bit is set in the current frame, subsequent barriers skip the atomic RMW
    (`stset` / `lock or`) with zero runtime calls or caller-saved register clobbers.
  - Passing a whole `mut s: State` to a Neolang function does NOT eagerly dirty
    `NEO_UI_DIRTY_MASK`; write barriers fire only when fields are actually mutated (or when
    a sub-field is passed `mut` to a helper or an `extern:` call).
]

#rule("ui.table.reactive")[
  `Table[T]` headers track per-column dirty state:
  - Every `Table[T]` header carries a 64-bit `dirty_cols` bitmask and a `struct_epoch: u64`.
  - Structural mutations (`push`, `clear`) increment `struct_epoch` and mark all columns dirty
    (`dirty_cols = !0`).
  - Column element writes mark the corresponding column bit in `dirty_cols`.
  - `TripleBuffer[Table[T]].swap()` marks all columns dirty and bumps `struct_epoch` on the
    newly published front table.
]

#rule("ui.intrinsics")[
  The compiler provides three built-in UI runtime intrinsics:
  - `ui_frame_begin() -> u64` — lowered inline with a relaxed test-before-swap fast path
    (`if load_relaxed(NEO_UI_DIRTY_MASK) != 0 { atomic_swap_relaxed(0) } else { 0 }`) that
    atomically snapshots and clears `NEO_UI_DIRTY_MASK` without an atomic RMW or runtime call
    on idle frames. Used both by `ui_idle_check` (to skip idle frames) and after an
    immediate-mode build pass (to detect same-frame `@state` mutations that require a second
    layout pass).
  - `ui_debug_damage() -> bool` / `ui_set_debug_damage(on: bool)` — queries or toggles the
    live dirty-tile damage heat map (also enabled at launch via `--ui-debug-damage`).
]

== Example: Frame-Level `@state` Invalidation

```python
@state
struct PlayerState:
    hp:   i32 = 100
    mana: i32 = 50

fn draw_hud(mut ui: Ui, mut f: UiFont, mut player: PlayerState):
    with ui.flow_down(12.0, 0.0):
        label = ui.frame_arena.format("HP: %", player.hp)
        ui_text(mut ui, mut f, label, 20.0, UI_WHITE)
        if ui_button_label(mut ui, mut f, "Heal +10", 15.0, 120.0, 36.0,
                           UI_GREEN, 0xFF66BB6A, UI_WHITE, 8.0):
            player.hp += 10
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
  `Table[LayoutBox]` arena (`ui.boxes`, with bit-packed `box_flags`):
  - *Build Pass (User Code Runs Once):* Containers and widgets append lightweight `LayoutBox`
    rows (parent index, sizing modes `SIZE_FIT` / `SIZE_FIXED` / `SIZE_GROW`, padding, gap,
    clipping, and widget payload) into `ui.boxes` without emitting primitives. Interactive
    widgets use the current flow cursor and clip, never a widget ID or a previous slot.
    A synchronous hit test cannot depend on later siblings. For an aligned group, give
    its single child known dimensions (`with ui.panel(dir, w, h, gap, pad):`). Avoid
    placing interactive controls after unresolved flex spacers or inside aligned groups
    whose dimensions depend on later content; their input bounds can differ from paint.
  - *Layout Pass (`ui_layout_boxes`, In-Place SoA Math):*
    1. A reverse pass (`N - 1` down to `0`) computes bottom-up fit-content sizes, propagates
       `SIZE_GROW` requirements to `SIZE_FIT` ancestors, and accumulates per-container fixed
       sums and flex weight sums.
    2. A forward pass (`0` to `N - 1`) resolves `SIZE_GROW` / flex dimensions, width-dependent
       text wrapping, alignment and centering offsets, intersected clip rectangles, and final
       `(x, y, w, h)` coordinates.
  - *Emit Pass (`ui_emit_boxes`):* A linear pass culls zero-size or out-of-clip boxes
    and emits visible `UiPrim` rows at their final coordinates.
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
  - *Idle Gate:* `ui_idle_check(mut ui, mx, my, mclick) -> bool` checks pointer changes,
    active animations and reactive dirty bits; when `true`, the
    application may sleep on `win.wait_for_event()` with zero layout or rendering work.
  - *Frame Begin / Input / End:* `ui_begin_frame(mut ui, w, h, mx, my, mdown, mclick)`
    resets per-frame box, primitive and glyph tables; `ui_feed_scroll`, `ui_feed_key`, and
    `ui_feed_char` ingest window events; `with ui.frame_arena.checkpoint():` scopes
    zero-allocation `ui.frame_arena.format(...)` strings; and `ui_end_frame(mut ui)` runs
    `ui_layout_boxes`, emits visible primitives via `ui_emit_boxes`, hashes primitives per
    $32 times 32$ tile against the previous frame, and bins dirty primitives into `ui.tiles`.
  - *Animations:* `ui_hover_t(mut ui, speed, dt, hovered, previous) -> f32` advances a
    caller-owned value and sets `ui.anim_active` while in motion.
]

#rule("ui.layout.widgets")[
  `std.ui.layout` provides core immediate-mode widgets backed by `Table[LayoutBox]`,
  `Table[UiPrim]`, and geometric hit-testing:
  - `ui_rect`, `ui_badge`, `ui_button`, `ui_button_label`, `ui_text`, `ui_flex_rect`, and
    `ui_wrapped_text_box`.
  - `ui_checkbox` (click-to-toggle boolean state), `ui_slider` (drag while the press point
    lies in the current track, so moving a track can retarget a drag), and `ui_text_input`
    (`TextInputState` with focus, cursor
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
  The idle gate is constant time for a stationary pointer or movement within a cached
  safe rectangle. Otherwise it compares both points against clipped interactive boxes,
  stopping at the first change in containment. For each box, the safe area preserves
  either containment or one separating half-plane. It expires on the next build.
  There is no retained interaction target or cross-frame matching. Modal callers must
  suppress input to underlying controls.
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
  `cpu_render_dirty_tiles_with_atlas`) skips empty damage and runs serially below 256
  dirty tiles or four tile rows. Larger jobs split into four disjoint horizontal bands
  weighted by tile and primitive-reference counts (equal-height for debug damage).
  Each worker has 4 KiB scratch. `cpu_render_into` writes to a persistent, tightly packed
  output slice, allowing CPU windows to avoid an intermediate framebuffer copy.
]

#rule("ui.render.gpu")[
  `GpuRenderer` (`std.ui.render_gpu`: `gpu_render_dirty_tiles`,
  `gpu_render_and_present_with_atlas`, `gpu_present_cpu_pixels`) executes the same
  dirty-tile pipeline on Metal 4 and Vulkan 1.4 via `@gpu(compute, 16, 16, 1)`
  (`ui_tile_compute`):
  - All tile inputs are passed through an 88-byte `@repr(c)` `UiTileRoot` struct (within the
    128-byte Vulkan push-constant limit) referencing 3 SoA primitive slab buffers (`prim_f32`,
    `prim_u32`, `prim_flags`, uploaded directly from `Table[UiPrim]` with zero CPU AoS
    repacking), a packed `tile_meta` slab (`dirty`, `offs`, `counts`), per-tile bin indices,
    and the shared glyph atlas.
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
