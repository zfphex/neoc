#import "template.typ": *

= Tables, Views, SIMD Loops, and Pipelines

This chapter defines Neolang's data-oriented core: Structure-of-Arrays (SoA) storage
(`Table[T]`), zero-monomorphization column projections with per-column mutability
(`view`), guaranteed-SIMD loops (`simd loop`), and automatically batched parallel
`pipeline`s.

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
]

#rule("data.table.simd-padding")[
  Every column buffer is padded past `count` up to a multiple of the target hardware SIMD
  lane width (e.g., 16/32/64 bytes). Padded lanes are zero-initialized and never exposed
  to user code, eliminating scalar tail loops in `simd loop`s.
]

=== Memory Layout, Access, and Handles

```text
Table[T]:
  count:         u32     # Live dense rows in 0..count
  capacity:      u32     # Allocated rows (padded to SIMD width)
  free_head:     u32     # Free slot-list head, or u32.MAX
  slots:         *Slot   # Lazily allocated on first spawn(): { dense_idx: u32, generation: u32 }
  dense_to_slot: *u32    # Lazily allocated on first spawn(): dense_idx -> slot_idx
  columns:       [*void] # One 64-byte-aligned array per flattened scalar field of T
```

#rule("data.table.access")[
  Table access is deliberately explicit about column vs. whole-row cost:
  - *Column access:* `t.col[i]` reads or writes a single scalar column at dense index
    `i: u32`. Indexing a nested struct column `t.bounds[i]` gathers/scatters only that
    nested struct's sub-columns (including `@simd` structs).
  - *Whole-row gather/scatter:* `t.get(i) -> T` gathers all columns at dense index `i`
    into a `T` value, and `t.set(i, val: T)` scatters `val` into all columns at `i`.
    Bare `t[i]` with an integer index is disallowed so whole-row gathers are never
    accidental in hot loops.
  - *Bulk splice:* `t1.append(t2)` appends all rows of `t2` into `t1` using bulk
    per-column `memcpy` (useful for merging thread-local table batches).
]

#rule("data.table.borrowing")[
  Column slices (`t.pos.x.as_slice()`) borrow *only that column's bit*, allowing disjoint
  columns of the same table (e.g., `mut t.pos.x` and `t.vel.x`) to be borrowed
  simultaneously. Structural mutations (`push`, `spawn`, `destroy`, `clear`, `reserve`,
  `append`) are compile-time errors while any column slice or `view` borrow is live.
]

#rule("data.table.push-vs-spawn")[
  A `Table[T]` supports both ordered append-only usage (such as UI node trees) and
  handle-indexed entity storage:
  - `t.push(val: T) -> u32` unpacks `val` into the next dense row and returns its dense
    index. Tables that only use `push` and `clear` never allocate `slots` or
    `dense_to_slot` (zero handle overhead) and guarantee stable append order (e.g.,
    `parent_idx < child_idx`).
  - `t.spawn(val: T) -> Handle[T]` lazily initializes the slot map on first use,
    allocates a dense row and generational slot, and returns an 8-byte
    `Handle[T] { slot_idx: u32, generation: u32 }`.
  - `if row in t[h]:` validates `h.slot_idx < slots.len` and
    `h.generation == slots[h.slot_idx].generation`, yielding a scoped row reference where
    `row.field` accesses `t.field[dense_idx]` directly without gathering unused columns.
    *(Passing a `Handle[T]` to a different `Table[T]` instance is bounds-checked and
    memory-safe, though logically invalid.)*
  - `t.destroy(h)` validates the generation, increments `slots[h.slot_idx].generation`,
    and performs swap-and-pop removal on the dense columns (updating `dense_to_slot`).
    Calling `destroy` invalidates stable row ordering.
]

== Views (`view`) #status("Core v1")

#syntax[
```
ViewDecl :
    "view" Identifier ":" NEWLINE
    INDENT ViewField+ DEDENT

ViewField :
    "mut"? Identifier ( "." Identifier )* ":" Type NEWLINE
```
]

#rule("data.view.structural")[
  A `view` declares a structural subset of named, typed columns along with per-column
  mutability. Fields MAY name either a whole nested struct (`bounds: Rect`, projecting
  all `bounds.*` columns) or a specific dotted sub-column (`bounds.x: f32`, restricting
  access strictly to that flattened column). Prefixing a field with `mut` (e.g.,
  `mut pos_x: f32`) grants read-write access to that column; fields without `mut` are
  read-only. Any `Table[T]` containing all required columns coerces to that `view` with
  zero copy and zero monomorphization.
]

#rule("data.view.usage")[
  Any `fn` or `pipeline` MAY accept `view` parameters (`v: Integrate`):
  - Per-column mutability lives directly on the `view` fields, so the compiler derives a
    parameter's exact 64-bit `(read_mask, write_mask)` from its signature without
    scanning the callee's body (preserving signature-only Pass 1 and parallel Pass 1.5).
  - Passing a `Table[T]` to a `view` with any `mut` field borrows those columns mutably
    and all remaining projected columns immutably; a `view` with no `mut` fields borrows
    all projected columns immutably.
  - At the ABI level, passing a `Table[T]` to a `view` parameter passes
    `{ count: u32, col_ptrs: [*void; K] }`.
  - Writing to a non-`mut` field, accessing any column not declared in the `view`,
    performing structural mutations (`push`, `spawn`, `destroy`, `clear`, `reserve`,
    `append`), or performing handle lookups (`t[h]`) through a `view` are compile-time
    errors.
]

== Guaranteed-SIMD Loops (`simd loop`) #status("Core v1")

#syntax[
```
SimdLoopStmt :
    "simd" "loop" Identifier "in" Expr ( "where" Expr )? ":" NEWLINE
    INDENT Statement+ DEDENT
```
]

#rule("data.simd-loop")[
  A `simd loop` is a guaranteed data-parallel vector loop that MAY appear inside any
  regular `fn` or `pipeline` (with no separate function kind or function coloring). It
  iterates over `Table[T].rows`, `view.rows`, or scalar slices (`[T]` / `mut [T]`):
  - Normal control flow, early returns, allocations, and structural table mutations remain
    legal in the enclosing `fn` before and after the loop.
  - Inside a `simd loop` body, allocations, I/O, structural table mutations, handle
    lookups (`t[h]`), raw pointers, and non-inlinable calls are compile-time errors.
  - `simd loop i in t.rows where cond:` compiles `where` as a SIMD lane mask (masked-out
    lanes are left untouched), not a control-flow branch.
  - For `Table[T]` and `view` columns, buffers are 64-byte-aligned and SIMD-padded past
    `count`, so `simd loop` emits a pure vector loop with no scalar tail.
  - For `[T]` and `mut [T]` slice parameters, non-aliasing is guaranteed by Neolang's
    lexical `mut` borrow rules; `simd loop` emits unaligned SIMD loads/stores followed by
    a scalar/masked tail loop for any remaining `len % lanes` elements.
  - If the compiler cannot vectorize a `simd loop`, it MUST emit a compile-time error
    rather than silently falling back to scalar code.
  - Prefixing with `par` (`par simd loop`) additionally distributes SIMD-aligned row or
    slice chunks across the runtime work-stealing thread pool (`conc.parloop.disjoint`).
]

#rule("data.simd-loop.reductions")[
  Column reductions (`col.sum()`, `col.min()`, `col.max()`, `col.any()`, `col.all()`) use
  a fixed deterministic tree reduction order so floating-point results are identical
  across runs.
]

== Pipelines (`pipeline`) and Hazard Checking #status("Core v1")

#syntax[
```
PipelineDecl :
    "pipeline" Identifier "(" ParamList? ")" ":" NEWLINE
    INDENT Statement+ DEDENT
```
]

#rule("data.pipeline.masks")[
  Within a `pipeline` or `parallel:` block, the compiler computes per-table 64-bit access
  bitmasks (`read_mask: u64`, `write_mask: u64`) for each statement without scanning
  callee function bodies:
  - *`fn` calls with `view` parameters:* Each `mut` field in the `view` sets both
    `read_mask` and `write_mask` bits; each non-`mut` field sets its `read_mask` bit.
  - *`fn` calls with column slices (`t.col` / `mut t.col`):* Sets that column's bit in
    `read_mask` (and `write_mask` when `mut`).
  - *`fn` calls with whole `Table[T]` parameters:* Immutable `t: Table[T]` sets
    `read_mask = u64::MAX`, `write_mask = 0`; mutable `mut t: Table[T]` sets
    `read_mask = u64::MAX`, `write_mask = u64::MAX` (acting as a full table barrier).
  - *Inline loops (`simd loop`, `par simd loop`, `loop`, `par loop`):* Loops written
    directly inside a `pipeline` or `parallel:` block have their `(read_mask, write_mask)`
    computed locally in a single AST pass over the loop body during Pass 1.5, allowing
    short passes to be written inline without wrapper functions or `view` declarations.
  - *Other statements:* Structural mutations (`push`, `spawn`, `destroy`, `clear`,
    `reserve`, `append`) and arbitrary statements flush the current batch and execute
    sequentially as a barrier in `pipeline`.
]

#rule("data.pipeline.hazard")[
  Given two statements $A$ and $B$ (function calls or inline loops) operating on the same
  table within a `pipeline` or `parallel:` block, a data hazard exists if and only if:
  $ "conflict"(A, B) = (A_"write" and (B_"read" or B_"write")) or (B_"write" and A_"read") != 0 $
  - Read-against-read is NOT a conflict.
  - Statements operating on distinct tables NEVER conflict.
]

#rule("data.pipeline.vs-parallel")[
  `pipeline` and `parallel:` use the same conflict check with complementary intent:
  - *`parallel:`* asserts that all branches MUST be independent; any hazard
    (`conflict != 0`) is a *compile-time error*.
  - *`pipeline`* executes statements in logical source order, automatically batching
    consecutive non-conflicting `fn` calls and inline loops concurrently on the thread
    pool and inserting a synchronization barrier whenever `conflict != 0`.
]
