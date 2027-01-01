#import "template.typ": *

= Native GPU Programming (`@gpu`) #status("v2")

This chapter specifies Neolang's *v2* native GPU programming model, built on a
modern "No Graphics API" architecture (backed by `noapi`) targeting *Metal 4* (via MSL)
and *Vulkan 1.4* (via SPIR-V). Core `@gpu` shader compilation, dual-compiled POD helpers,
64-bit BDA pointers/slices, and 2D bindless textures are supported alongside Core v1's
type system and `sandbox` / `native` profiles.

== Compilation Model & ABI Sharing

#rule("gpu.compile.direct")[
  `@gpu` functions are compiled directly by the Neolang compiler from the same Pass 1
  symbol table and `TypeMeta` layout table used for CPU code—with no separate shader
  language, no preprocessor macros, and no offline shader compiler:
  - The compiler emits *MSL* (Metal 4, Apple Silicon) or *SPIR-V* (Vulkan 1.4, desktop
    GPUs) for the active target backend directly from typed AST and `TypeMeta`, embedding
    each compiled entry point into `.rodata` and loading it explicitly on the host via
    `g.shader(entry_fn) -> GpuShader`.
  - All compiled shaders conform to `noapi`'s 3-rule Shader ABI:
    1. *Slot 0* carries a 64-bit Buffer Device Address (BDA) pointer to the per-draw or
       per-dispatch root struct (`constant Root& [[buffer(0)]]` in MSL; 64-bit BDA push
       constant in Vulkan).
    2. *Slot 1 (Metal) / Set 0 (Vulkan)* carries the global bindless resource table
       indexed by compact 32-bit handles.
    3. *Scalar host struct layout everywhere*—every POD struct shared between CPU and GPU
       uses its exact Pass 1 `TypeMeta` field offsets (`OpMemberDecorate Offset` under
       `scalarBlockLayout` in SPIR-V; `packed_*` types and explicit padding fields in
       MSL). One struct definition serves both host and device with zero `std140`/`std430`
       layout mismatch.
]

== Shader Attributes and Built-In Intrinsics

#syntax[
```
GpuAttr :
      "@gpu" NEWLINE
    | "@gpu" "(" "compute" ( "," INT "," INT "," INT )? ")" NEWLINE
    | "@gpu" "(" ( "vertex" | "fragment" ) ")" NEWLINE
```
]

#rule("gpu.attr.entries")[
  - `@gpu(compute)` (or `@gpu(compute, x, y, z)` to specify the threadgroup/workgroup size;
    defaults to `(64, 1, 1)`), `@gpu(vertex)`, and `@gpu(fragment)` mark GPU entry points.
  - `@gpu` marks a device-only helper function callable from `@gpu` entry points.
  - Pure POD helper functions (containing only scalar/vector math and no CPU heap or I/O,
    such as `std.math` vector/matrix operations) called from both CPU and `@gpu` code are
    automatically dual-compiled for both targets.
]

#rule("gpu.intrinsics")[
  Built-in shader invocation IDs, threadgroup primitives, and bindless resource operations
  are accessed as intrinsics rather than parameter attributes, keeping entry-point
  signatures clean:
  - Vertex / fragment: `gpu.vertex_id() -> u32`, `gpu.instance_id() -> u32`,
    `gpu.base_instance() -> u32`, `gpu.frag_coord() -> f32x4`.
  - Compute: `gpu.thread_id() -> u32x3`, `gpu.group_id() -> u32x3`,
    `gpu.local_id() -> u32x3`, `gpu.group_barrier()`.
  - Bindless textures: `tex.sample(sampler, uv) -> f32x4`, `tex.read(coord) -> f32x4`,
    `tex.write(coord, val)` lower directly to lookups in the global bindless table at
    slot 1.
]

#rule("gpu.restrictions")[
  Inside any `@gpu` function or dual-compiled helper reachable from `@gpu`:
  - CPU heap containers (`String`, `Vec[T]`, `Map[K, V]`, `str`), dynamic allocation,
    `extern:`, `unsafe:`, `defer`, `@drop`, `f64`, misaligned `@repr(packed)` structs,
    and direct or mutual recursion are compile-time errors.
  - Only POD structs, scalars, GPU vector/matrix types, device pointers/slices, and
    bindless handles are permitted.
]

== GPU Types

=== Vector and Matrix Primitives

#rule("gpu.types.math")[
  Any 2-, 3-, or 4-lane Core v1 `@simd` struct lowers directly to native NEON/SSE
  operations on CPU and native vector instructions (`OpTypeVector` in SPIR-V,
  `floatN`/`intN`/`uintN` in MSL) on GPU—with no separate shader-only vector type system.
  Wider CPU `@simd` types (8+ lanes) and `Soa[T, N]` are CPU-only; using them inside a
  `@gpu` function is a compile-time error.
  `std.math` defines standard vector and matrix structs (`f32x2`, `f32x3`, `f32x4`,
  `i32x2`, `i32x4`, `u32x3`, `f32x4x4`) as ordinary `@simd` / `@op` structs.
]

=== Device Pointers, Slices, and Buffers

#rule("gpu.types.ptrs")[
  Device memory is addressed through 64-bit Buffer Device Address (BDA) /
  `PhysicalStorageBuffer` / `device T*` built-in types:
  - `Gpu[T]` — 8-byte `Copy`, read-only 64-bit device pointer, supporting `.addr() -> u64`,
    `.add(offset: u64) -> Gpu[T]`, and `.as_rw() -> GpuRw[T]`.
  - `GpuRw[T]` — 8-byte `Copy`, read-write 64-bit device pointer, supporting `.addr() -> u64`,
    `.add(offset: u64) -> GpuRw[T]`, `.as_ro() -> Gpu[T]`, and (inside `@gpu` functions for
    `T ∈ {u32, i32}`) device atomics: `.atomic_add(off, val)`, `.atomic_sub(off, val)`,
    `.atomic_min(off, val)`, `.atomic_max(off, val)`, `.atomic_and(off, val)`,
    `.atomic_or(off, val)`, `.atomic_xor(off, val)`, `.atomic_exchange(off, val)`, and
    `.atomic_cas(off, expected, desired)`.
  - `GpuSlice[T]` / `GpuSliceRw[T]` — 16-byte `{ ptr: Gpu[T], len: u64 }` device slice
    supporting `.len` and bounds-checked indexing in shaders (`GpuSliceRw[T]` also provides
    `.as_ro() -> GpuSlice[T]`). For coalesced SoA GPU compute storage, group `GpuSlice[T]` /
    `GpuSliceRw[T]` column slices inside a plain POD root struct.
  - `GpuBuffer[T]` — explicit host handle constructed via `GpuBuffer[T](gpu, len_or_data)`
    for persistent sub-allocated GPU buffers, exposing `.ptr()`, `.ptr_rw()`, `.slice()`,
    `.slice_rw()`, `.write(offset, data)`, `.read()`, and retired via `buf.free(gpu)`.
  Host CPU code CANNOT dereference `Gpu[T]`, `GpuRw[T]`, or `GpuSlice[T]`; attempting to
  do so is a compile-time error.
]

=== Bindless Resource Handles

#rule("gpu.types.handles")[
  Shader-visible GPU resources are represented as compact *4-byte (`u32`) `Copy` bindless
  indices* into the global bindless resource table (no descriptor-set binding boilerplate):
  - `Tex2d` — 4-byte bindless sampled 2D texture index (`.sample(sampler, uv)`).
  - `Tex2dRw` — 4-byte bindless read-write storage 2D texture index (`.read(coord)`, `.write(coord, val)`).
  - `Tex3d` — 4-byte bindless sampled 3D texture index (`.sample(sampler, uvw)`).
  - `Tex2dArray` — 4-byte bindless sampled 2D texture array index (`.sample(sampler, uv, layer)`).
  - `TexCube` — 4-byte bindless sampled cube map index (`.sample(sampler, dir)`).
  - `SamplerId` — 4-byte bindless sampler index, with 12 pre-baked static sampler constants
    (`SAMPLER_LINEAR_CLAMP` .. `SAMPLER_NEAREST_MIRROR`, or `static_sampler_id(min_nearest, mag_nearest, addr)`
    with zero allocation and no `free` required), plus custom `sampler_create`/`free_sampler`.
  Host-side handles (`GpuTexture`, `GpuShader`, `GpuSurface`, `GpuSampler`) are lightweight
  explicit handles managed by `Gpu`.
]

== Example: Raster & Compute Shaders

```python
struct Vertex:
    pos: f32x3
    color: f32x3

struct DrawRoot:
    vertices: GpuSlice[Vertex]
    mvp: f32x4x4

struct VertexOut:
    pos: f32x4
    color: f32x3

@gpu(vertex)
fn tri_vert(root: Gpu[DrawRoot]) -> VertexOut:
    v = root.vertices[gpu.vertex_id()]
    return VertexOut(
        pos: root.mvp * f32x4(v.pos, 1.0),
        color: v.color,
    )

@gpu(fragment)
fn tri_frag(v_in: VertexOut) -> f32x4:
    return f32x4(v_in.color, 1.0)
```

== Host Execution & Memory Model (`std.gpu`)

#rule("gpu.host.root")[
  Shaders are compiled once on the host via the built-in `g.shader(entry_fn) -> GpuShader`
  (or `shader_compute`/`shader_vertex`/`shader_fragment`) and receive all inputs through a
  single *root struct* passed as bytes (`as_bytes(root)`) at slot 0. Frame recording and
  render passes are scoped `@with` guards on `Gpu` driven by `with`—eliminating
  manual `begin`/`end` calls, closures, descriptor sets, and manual PSO management. Render
  pipeline states are cached internally from `DrawState` (`DrawState.Opaque`,
  `DrawState.Alpha`, `DrawState.Premul`, `DrawState.Additive`, `DrawState.DepthWrite`, or
  packed `u64` constants `DRAW_OPAQUE`, `DRAW_ALPHA`, `DRAW_DEPTH_WRITE`), with optional
  `prewarm_compute(g, cs)` / `prewarm_render(g, vs, fs, state)` and `dispatch_ptr(g, cs, root_gpu, tx, ty, tz)`:
  ```python
  cs = g.shader(integrate_gpu)
  vs = g.shader(tri_vert)
  fs = g.shader(tri_frag)

  with g.frame(surface, width, height):
      g.dispatch(cs, as_bytes(sim_root), count, 1, 1)
      g.barrier()
      with g.render_surface(0.05, 0.05, 0.07, 1.0):
          g.draw(vs, fs, DRAW_OPAQUE, as_bytes(draw_root), 0, 3)
  ```
  Exiting the `with` blocks automatically ends the render pass (`render_surface` /
  `render_texture`) and submits/presents the frame in LIFO order.
]

#rule("gpu.host.memory")[
  A single lock-free `Gpu` object owns the device, command queue, bindless table, PSO
  cache, and resident memory pools (zero locks, zero reference counting):
  - *Shared Buffer Slab (TLSF)* — persistent host-visible GPU buffers allocated via
    `GpuBuffer[T](g, len_or_data)` using pure offset sub-allocation, retired via
    `buf.free(g)`.
  - *Private Texture Heap (TLSF)* — persistent hardware-compressed textures created via
    `g.texture_2d(...)`, with staging upload and readback, retired via `free_texture(g, tex)`.
  - *Per-Frame Bump Arenas* — `FRAMES_IN_FLIGHT`-partitioned transient host-visible memory
    for per-draw/per-dispatch root structs, reset in $O(1)$ once the frame's timeline
    semaphore retires.
]

#rule("gpu.host.sync")[
  Synchronization uses context-aware `g.barrier()` (keeping compute-to-compute
  synchronization intra-encoder without a full GPU stall) and 64-bit timeline semaphores
  (`MTLSharedEvent` / `VkSemaphore`) exposed via headless `with g.submit_scope():`,
  `g.last_ticket`, `wait_last(g)`, `g.wait(ticket)`, and `g.wait_idle()`.
]

#note[
  *Planned v2 GPU extensions:* Indexed and GPU-driven indirect commands (`draw_indexed`,
  `dispatch_indirect`, `draw_indirect`), `frame.scratch(data)`, and threadgroup-shared
  atomics.
]

== GPU Safety in `sandbox` vs. `native` Profiles

#rule("gpu.profiles.safety")[
  Neolang's two compilation profiles extend cleanly to GPU execution:
  - *`native` profile:* Permits raw zero-overhead `Gpu[T]` and `GpuRw[T]` BDA pointers
    alongside `GpuSlice[T]`, delivering full native Metal 4 / Vulkan 1.4 performance.
  - *`sandbox` profile (future browser):* Allows read-only field loads on the entry
    `root: Gpu[Root]` parameter, but forbids unbounded `Gpu[T]` / `GpuRw[T]` pointer
    indexing, `GpuSlice.ptr()`, `Gpu.add()`, `Gpu.as_rw()`, `GpuRw.atomic_*`, and writes
    through `Gpu[T]`, requiring `GpuSlice[T]` / `GpuSliceRw[T]` for buffer access. The
    compiler automatically emits bounds checks for `GpuSlice` and fixed `[T, N]` arrays
    and clamps static sampler indices (`< 12`) in the generated SPIR-V and MSL shaders,
    delivering 100% memory-safe modern GPU programming in the browser without WebGPU's
    legacy binding API.
]
