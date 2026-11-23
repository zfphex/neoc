#import "template.typ": *

= Tables, Views, Systems, and Pipelines

This chapter defines Neolang's data-oriented core: Structure-of-Arrays (SoA) storage,
zero-monomorphization column projections, guaranteed-SIMD systems, and automatically
batched parallel pipelines.

== Tables (`Table[T]`) #status("Core v1")

#syntax[
```
TableType :
    "Table" "[" Type "]"
```
]

#rule("data.table.soa")[
  `Table[T]` is a built-in Structure-of-Arrays (SoA) container for any plain-old-data
  `struct T`. Each scalar field of `T` is stored in a separate 64-byte-aligned contiguous
  array. Nested structs inside `T` are recursively flattened into scalar columns (e.g.,
  `pos: Vec2` flattens into `pos.x` and `pos.y`).
]

#rule("data.table.col-limit")[
  The element struct `T` of a `Table[T]` MUST have at most *64 flattened scalar fields*.
  Each flattened column is assigned a fixed bit index `0..63` in declaration order for
  $O(1)$ bitwise hazard analysis.
]

#rule("data.table.pod")[
  `T` MUST be plain-old-data (POD) with no `@drop` destructor. Owned heap resources live
  outside the table and are referenced by `Handle[T]` or ID.
]

#rule("data.table.capacity")[
  Tables are *dynamically growable by default*, matching `Vec[T]`:
  - `Table[T]()` constructs an empty growable table.
  - `Table[T](cap: N)` (or `t.reserve(N)`) pre-allocates column storage for at least `N`
    rows (padded up to a whole SIMD vector width) and grows dynamically if exceeded.
  - `t.clear()` resets `count` to `0` in $O(1)$ while retaining allocated column buffers
    for reuse (ideal for per-frame UI tables).
  - Mutating table structure (`reserve`, `push`, `spawn`, `destroy`, `clear`) is a
    compile-time error while any column slice or `view` is borrowed.
]

#rule("data.table.simd-padding")[
  Every column buffer is padded past `count` up to a multiple of the target hardware SIMD
  lane width (e.g., 16/32/64 bytes). Padded lanes are zero-initialized and never exposed
  to user code, eliminating scalar tail loops in `sys` kernels.
]

=== Memory Layout, Append Order, and Handles

```text
Table[T]:
  count:         u32     # Live dense rows in 0..count
  capacity:      u32     # Allocated rows (padded to SIMD width)
  free_head:     u32     # Free slot-list head, or u32.MAX
  slots:         *Slot   # Lazily allocated on first spawn(): { dense_idx: u32, generation: u32 }
  dense_to_slot: *u32    # Lazily allocated on first spawn(): dense_idx -> slot_idx
  columns:       [*void] # One 64-byte-aligned array per flattened scalar field of T
```

#rule("data.table.push-vs-spawn")[
  A `Table[T]` supports both ordered append-only usage (such as UI node trees) and
  handle-indexed entity storage without extra syntax:
  - `t.push(val: T) -> u32` unpacks `val` into the next dense row and returns its dense
    index. Tables that only use `push` and `clear` never allocate `slots` or
    `dense_to_slot` (zero handle overhead) and guarantee stable append order (e.g.,
    `parent_idx < child_idx`).
  - `t.spawn(val: T) -> Handle[T]` lazily initializes the slot map on first use,
    allocates a dense row and generational slot, and returns an 8-byte
    `Handle[T] { slot_idx: u32, generation: u32 }`.
  - `if row in t[h]:` validates `h.generation == slots[h.slot_idx].generation` and yields
    a scoped row reference to `T` at `dense_idx`.
  - `t.destroy(h)` validates the generation, increments `slots[h.slot_idx].generation`,
    and performs swap-and-pop removal on the dense columns (updating `dense_to_slot`).
    Calling `destroy` invalidates stable row ordering.
]

== Views (`view`) #status("Core v1")

#syntax[
```
ViewDecl :
    "view" Identifier ":" NEWLINE
    INDENT StructField+ DEDENT
```
]

#rule("data.view.structural")[
  A `view` declares a structural subset of named, typed columns. Any `table` containing
  all columns required by a `view` (with matching names and types) coerces to that `view`
  with zero copy and zero monomorphization.
]

#rule("data.view.abi")[
  Passing a `table` to a `view` parameter passes `{ count: u32, col_ptrs: [*void; K] }`
  containing only the base pointers of the projected columns. Accessing a column not
  declared in the `view` is a compile-time error.
]

== Systems (`sys`) #status("Core v1")

#syntax[
```
SysDecl :
    "sys" Identifier "(" ParamList? ")" ":" NEWLINE
    INDENT Statement+ DEDENT
```
]

#rule("data.sys.simd")[
  A `sys` is a restricted data-parallel kernel over `Table[T]` columns, `view`
  projections, scalar slices (`[T]` / `mut [T]`), and scalar arguments. Inside a `sys`
  loop:
  - Allocations, I/O, handle lookups (`t[h]`), raw pointers, and non-inlinable calls are
    forbidden.
  - `loop i in t.rows where cond:` compiles `where` as a SIMD lane mask (masked-out lanes
    are left untouched), not a control-flow branch.
  - For `Table[T]` and `view` parameters, columns are 64-byte-aligned and SIMD-padded past
    `count`, so `sys` emits a pure vector loop with no scalar tail.
  - For `[T]` and `mut [T]` slice parameters, non-aliasing is guaranteed by Neolang's
    lexical `mut` borrow rules; `sys` emits unaligned SIMD loads/stores followed by a
    scalar/masked tail loop for any remaining `len % lanes` elements.
  - If the compiler cannot vectorize a `sys` loop, it MUST emit a compile-time error
    rather than silently falling back to scalar code.
]

#rule("data.sys.reductions")[
  Column reductions (`col.sum()`, `col.min()`, `col.max()`, `col.any()`, `col.all()`) use
  a fixed deterministic tree reduction order so floating-point results are identical
  across runs.
]

#rule("data.sys.masks")[
  For each `Table[T]` or `view` parameter, the compiler computes two 64-bit column access
  bitmasks (`read_mask: u64`, `write_mask: u64`) in a single top-down pass over the `sys`
  body. Compound assignments (`+=`, `-=`, etc.) set both bits. Inlined helper calls OR
  their masks into the caller.
]

== Pipelines (`pipeline`) and Hazard Checking #status("Core v1")

#syntax[
```
PipelineDecl :
    "pipeline" Identifier "(" ParamList? ")" ":" NEWLINE
    INDENT Statement+ DEDENT
```
]

#rule("data.pipeline.hazard")[
  Given two `sys` invocations $A$ and $B$ operating on the same table within a `pipeline`
  or `parallel:` block, a data hazard exists if and only if:
  $ "conflict"(A, B) = (A_"write" and (B_"read" or B_"write")) or (B_"write" and A_"read") != 0 $
  - Read-against-read is NOT a conflict.
  - Invocations on distinct tables NEVER conflict.
]

#rule("data.pipeline.batching")[
  Within a `pipeline`, the compiler accumulates the active batch's union masks. When a
  subsequent `sys` call has `"conflict" == 0` with the active batch, it is dispatched
  concurrently in the same batch on the thread pool. When `"conflict" != 0`, the compiler
  automatically inserts a synchronization barrier and starts a new batch.
]
