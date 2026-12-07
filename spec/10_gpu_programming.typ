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
  - The compiler emits *MSL* (Metal 4, Apple Silicon) directly from typed AST and
    `TypeMeta`, and *SPIR-V* (Vulkan 1.4, desktop GPUs), embedding each compiled entry
    point into `.rodata` as a language-agnostic shader artifact
    `(stage, entry, workgroup, msl, spirv)` loaded and cached on demand by `std.gpu`.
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
  Inside any `@gpu` function:
  - CPU heap containers (`String`, `Vec[T]`, `Map[K, V]`, `str`), dynamic allocation,
    `extern:`, `unsafe:`, `defer`, `@drop`, and recursion are compile-time errors.
  - Only POD structs, scalars, GPU vector/matrix types, device pointers/slices, bindless
    handles, and threadgroup-shared atomics are permitted.
]

== GPU Types

=== Vector, Matrix, and Half-Float Primitives

#rule("gpu.types.math")[
  Any 2-, 3-, or 4-lane Core v1 `@simd` struct lowers directly to native NEON/SSE
  operations on CPU and native vector instructions (`OpTypeVector` in SPIR-V,
  `floatN`/`intN`/`uintN` in MSL) on GPU—with no separate shader-only vector type system.
  Wider CPU `@simd` types (8+ lanes) and `Soa[T, N]` are CPU-only; using them inside a
  `@gpu` function is a compile-time error.
  `std.math` defines standard vector and matrix structs (`f32x2`, `f32x3`, `f32x4`,
  `i32x2`, `i32x4`, `u32x3`, `f32x4x4`) as ordinary `@simd` / `@op` structs, and Neolang
  v2 adds the `f16` (IEEE-754 half-precision float) scalar primitive for use inside `@simd`
  structs.
]

=== Device Pointers, Slices, Buffers, and Tables

#rule("gpu.types.ptrs")[
  Device memory is addressed through 64-bit Buffer Device Address (BDA) /
  `PhysicalStorageBuffer` / `device T*` built-in types:
  - `Gpu[T]` — 8-byte `Copy`, read-only 64-bit device pointer.
  - `GpuRw[T]` — 8-byte `Copy`, read-write 64-bit device pointer (supporting device pointer
    atomics).
  - `GpuSlice[T]` / `GpuSliceRw[T]` — 16-byte `{ ptr: Gpu[T], len: u64 }` device slice
    supporting `.len` and bounds-checked indexing in shaders.
  - `GpuBuffer[T]` — explicit `Copy` host handle to a persistent sub-allocated GPU buffer
    exposing `.ptr()`, `.ptr_rw()`, `.slice()`, `.slice_rw()`, `.write(offset, data)`, and
    `.read()`, retired via `gpu.free(buf)`.
  - `GpuTable[T]` — Structure-of-Arrays (SoA) column storage sub-allocated from the GPU
    buffer slab, providing coalesced memory access for GPU compute kernels matching CPU
    `Table[T]`.
  Host CPU code CANNOT dereference `Gpu[T]`, `GpuRw[T]`, or `GpuSlice[T]`; attempting to
  do so is a compile-time error.
]

=== Bindless Resource Handles

#rule("gpu.types.handles")[
  Shader-visible GPU resources are represented as compact *4-byte (`u32`) `Copy` bindless
  indices* into the global bindless resource table (no descriptor-set binding boilerplate):
  - `Tex2d` — 4-byte bindless sampled 2D texture index.
  - `Tex2dRw` — 4-byte bindless read-write storage 2D texture index.
  - `SamplerId` — 4-byte index into the 12 pre-baked static samplers
    (`2 min × 2 mag × 3 address` combinations; zero allocation and no `free` required).
  Additional texture dimensions (`Tex3d`, `Tex2dArray`, `TexCube`) extend the same 4-byte
  bindless index model. Host-side handles (`Texture`, `Shader`, `Surface`) are lightweight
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
  Shaders receive all inputs through a single *root struct* value (bump-allocated into the
  per-frame arena) or pre-existing `Gpu[RootStruct]` pointer (`dispatch_ptr` / `draw_ptr`)
  passed at slot 0. Frame recording and render passes are scoped `@scope_exit` guards
  driven by `with`—eliminating manual `begin`/`end` calls, closures, descriptor sets, and
  manual PSO management. Render pipeline states are cached internally from lightweight
  inline `DrawState` values (`DrawState.Opaque`, `DrawState.Alpha`,
  `DrawState.DepthWrite`, custom blend/depth/cull/topology), with optional
  `gpu.prewarm_render` / `gpu.prewarm_compute` to avoid first-frame compilation hitching:
  ```python
  with gpu.frame(surface, size) as frame:
      frame.dispatch(integrate_gpu, sim_root, u32x3(count, 1, 1))
      frame.barrier()
      with frame.render(Target.surface().clear(f32x4(0.05, 0.05, 0.07, 1.0))) as pass:
          pass.draw(tri_vert, tri_frag, DrawState.Opaque, draw_root, 0..3)
  ```
  Exiting the `with` blocks automatically ends the render pass and submits/presents the
  frame in LIFO order. Indexed (`draw_indexed`) and GPU-driven indirect
  (`dispatch_indirect`, `draw_indirect`) commands follow the same single-root convention.
]

#rule("gpu.host.memory")[
  A single lock-free `Gpu` object owns the device, command queue, bindless table, PSO
  cache, and resident memory pools (zero locks, zero reference counting):
  - *Shared Buffer Slab (TLSF)* — persistent host-visible GPU buffers (`gpu.buffer(data)`,
    `gpu.buffer_uninit(len)`, `GpuTable[T]`) using pure offset sub-allocation.
  - *Private Texture Heap (TLSF)* — persistent hardware-compressed (DCC / tiled) textures
    (`gpu.texture(desc, data)`), with automatic staging upload and `gpu.read_texture(tex)`
    readback.
  - *Per-Frame Bump Arenas* — `FRAMES_IN_FLIGHT`-partitioned transient host-visible memory
    for `frame.scratch(data)` and inline root structs, reset in $O(1)$ once the frame's
    timeline semaphore retires.
  - *Deferred Retirement* — explicit `gpu.free(resource)` schedules buffers and textures
    for automatic reclamation once currently in-flight GPU work finishes.
]

#rule("gpu.host.sync")[
  Synchronization uses context-aware `frame.barrier()` (keeping compute-to-compute
  synchronization intra-encoder without a full GPU stall), an explicit
  `frame.barrier_stages(before, after)` escape hatch, and 64-bit timeline semaphores
  (`MTLSharedEvent` / `VkSemaphore`) exposed via headless `with gpu.submit() as frame:`,
  `gpu.last_ticket() -> u64`, `gpu.wait(ticket)`, and `gpu.wait_idle()`.
]

== GPU Safety in `sandbox` vs. `native` Profiles

#rule("gpu.profiles.safety")[
  Neolang's two compilation profiles extend cleanly to GPU execution:
  - *`native` profile:* Permits raw zero-overhead `Gpu[T]` and `GpuRw[T]` BDA pointers
    alongside `GpuSlice[T]`, delivering full native Metal 4 / Vulkan 1.4 performance.
  - *`sandbox` profile (future browser):* Forbids unbounded `Gpu[T]` / `GpuRw[T]` pointer
    indexing and requires `GpuSlice[T]` / `GpuSliceRw[T]` (and `GpuTable[T]`). The
    compiler automatically emits bounds checks into the generated SPIR-V and MSL shaders,
    delivering 100% memory-safe modern GPU programming in the browser without WebGPU's
    legacy binding API.
]
