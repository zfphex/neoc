#import "template.typ": *

= Native GPU Programming (`@gpu`) #status("Deferred / v2")

This chapter specifies Neolang's planned *v2* native GPU programming model, built on a
modern "No Graphics API" architecture targeting *Metal 4* (via MSL) and *Vulkan 1.4*
(via SPIR-V). It is intentionally deferred past Core v1 while ensuring v1's type system,
attributes, and `sandbox` / `native` profiles remain forward-compatible.

== Compilation Model & ABI Sharing

#rule("gpu.compile.direct")[
  `@gpu` functions are compiled directly by the Neolang compiler from the same Pass 1
  symbol table and `TypeMeta` layout table used for CPU code—with no separate shader
  language, no preprocessor macros, and no offline shader compiler:
  - The compiler lowers `@gpu` bodies to a flat GPU IR and emits both *MSL* (Metal 4,
    Apple Silicon) and *SPIR-V* (Vulkan 1.4, desktop GPUs).
  - Every POD struct shared between CPU and GPU uses its exact Pass 1 host field offsets:
    the SPIR-V backend emits `OpMemberDecorate Offset` under `scalarBlockLayout`, and the
    MSL backend emits explicit padding fields. One struct definition serves both host and
    device with zero `std140`/`std430` layout mismatch.
]

== Shader Attributes and Built-In Intrinsics

#syntax[
```
GpuAttr :
      "@gpu" NEWLINE
    | "@gpu" "(" ( "compute" | "vertex" | "fragment" ) ")" NEWLINE
```
]

#rule("gpu.attr.entries")[
  - `@gpu(compute)`, `@gpu(vertex)`, and `@gpu(fragment)` mark GPU entry points.
  - `@gpu` marks a device-only helper function callable from `@gpu` entry points.
  - Pure POD helper functions (containing only scalar/vector math and no CPU heap or I/O)
    called from both CPU and `@gpu` code are automatically dual-compiled for both targets.
]

#rule("gpu.intrinsics")[
  Built-in shader invocation IDs and threadgroup primitives are accessed as intrinsics on
  the `gpu` namespace rather than parameter attributes, keeping entry-point signatures
  clean:
  - Vertex / fragment: `gpu.vertex_id() -> u32`, `gpu.instance_id() -> u32`,
    `gpu.base_instance() -> u32`, `gpu.frag_coord() -> f32x4`.
  - Compute: `gpu.thread_id() -> u32x3`, `gpu.group_id() -> u32x3`,
    `gpu.local_id() -> u32x3`, `gpu.group_barrier()`.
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
  `std.math` defines standard vector and matrix structs (`f32x2`, `f32x3`, `f32x4`,
  `i32x2`, `i32x4`, `u32x3`, `f32x4x4`) as ordinary `@simd` / `@op` structs, and Neolang
  v2 adds the `f16` (IEEE-754 half-precision float) scalar primitive for use inside `@simd`
  structs.
]

=== Device Pointers, Slices, and Tables

#rule("gpu.types.ptrs")[
  Device memory is addressed through 64-bit Buffer Device Address (BDA) /
  `PhysicalStorageBuffer` / `device T*` built-in types:
  - `Gpu[T]` — 8-byte `Copy`, read-only device pointer.
  - `GpuRw[T]` — 8-byte `Copy`, read-write device pointer (supporting device pointer
    atomics).
  - `GpuSlice[T]` / `GpuSliceRw[T]` — 16-byte `{ ptr: Gpu[T], len: u64 }` device slice
    supporting `.len` and bounds-checked indexing in shaders.
  - `GpuTable[T]` — Structure-of-Arrays (SoA) column storage allocated in `GpuHeap`,
    providing coalesced memory access for GPU compute kernels matching CPU `Table[T]`.
  Host CPU code CANNOT dereference `Gpu[T]`, `GpuRw[T]`, or `GpuSlice[T]`; attempting to
  do so is a compile-time error.
]

=== Bindless Resource Handles

#rule("gpu.types.handles")[
  GPU resources are represented as opaque 8-byte `Copy` handles backed by a unified
  bindless resource heap (no descriptor-set binding boilerplate):
  `Texture2d`, `Texture2dRw`, `Texture3d`, `Texture3dRw`, `Texture2dArray`,
  `TextureCube`, `Depth2d`, `Sampler`, `Pipeline`, and `Commands`.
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
fn tri_frag(in: VertexOut) -> f32x4:
    return f32x4(in.color, 1.0)
```

== Host Execution & Memory Model (`std.gpu`)

#rule("gpu.host.root")[
  Shaders receive all inputs through a single *root pointer* (`Gpu[RootStruct]`) passed
  via a 16-byte push constant (Vulkan) or argument table (Metal), eliminating descriptor
  sets and per-draw pipeline state permutations:
  ```python
  pass.dispatch(integrate_gpu, root, grid: u32x3(groups, 1, 1))
  pass.draw(tri_vert, tri_frag, root, 0..3)
  ```
]

#rule("gpu.host.memory")[
  GPU memory management is explicit and follows three placement roles:
  - `GpuArena` — per-frame bump allocator in host-visible device/BAR/shared memory for
    root structs and transient frame data (reset in $O(1)$ once the frame's timeline
    semaphore retires).
  - `GpuHeap` — TLSF sub-allocator in device-local VRAM for persistent buffers,
    `GpuTable[T]` columns, and textures (supporting deferred `free_later` retirement).
  - `Uploader` — batched ring buffer that records buffer/texture uploads into a single
    command submission and signals a timeline value.
]

#rule("gpu.host.sync")[
  Synchronization uses portable stage barriers (`pass.barrier(after, before)`) between
  compute and raster work, and 64-bit timeline semaphores (`MTLSharedEvent` /
  `VkSemaphore`) for CPU–GPU frame pacing and asynchronous asset uploads.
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
