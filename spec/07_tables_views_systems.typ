#import "template.typ": *

= Tables, Views, and SIMD Loops

This chapter defines Neolang's data-oriented core: Structure-of-Arrays (SoA) storage
(`Table[T]`), zero-monomorphization column projections with per-column mutability
(`view`), guaranteed-SIMD loops (`simd loop`), and compile-time hazard checking for
`parallel:` blocks.

== Tables (`Table[T]`) #status("Core v1")

#syntax[
```
TableType :
    "Table" "[" Type "]"
```
]

#rule("data.table.soa")[
  `Table[T]` is a built-in Structure-of-Arrays (SoA) container for any plain-old-data
  `struct T`. Each scalar field of `T` is stored in a separate cache-line-aligned contiguous
  array (64-byte aligned on x86-64; 128-byte aligned on AArch64). Nested structs inside `T`
  are recursively flattened into scalar columns (e.g., `pos: Vec2` flattens into `pos.x` and
  `pos.y`), unless annotated with `@packed` (`data.table.packed`).
]

#rule("data.table.col-limit")[
  The element struct `T` of a `Table[T]` MUST have at most *64 columns* (after flattening
  non-`@packed` nested structs). Each column is assigned a fixed bit index `0..63` in
  declaration order for $O(1)$ bitwise hazard analysis.
]

#rule("data.table.packed")[
  Annotating a nested POD or `@simd` struct field of `T` with `@packed` (e.g.,
  `@packed bounds: Rect`) opts that field out of SoA flattening:
  - The field occupies a single column bit (`0..63`) and is stored as a single
    cache-line-aligned (64-byte on x86-64, 128-byte on AArch64) contiguous array of
    interleaved values (e.g., 16-byte `Rect` elements),
    conserving column bits and avoiding multi-column gather/scatter when loading
    `t.bounds[i]` into a hardware vector register.
  - Because sub-fields of a `@packed` column are strided rather than contiguous, dotted
    sub-column access (`t.bounds.x[i]`) and dotted sub-column projection in a `view`
    (`bounds.x: f32`) are compile-time errors; `view`s project the whole packed column
    using `@packed` (`@packed bounds: Rect` or `@packed mut bounds: Rect`).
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
NeoTableHeader (hot, inline trailing column pointers):
  count:         u32     # Live dense rows in 0..count
  capacity:      u32     # Allocated rows (padded to SIMD width)
  num_cols:      u32     # Number of flattened / @packed columns
  _pad:          u32
  cold:          *NeoTableCold
  columns:       [*u8; num_cols]  # Inline at offset 24; each buffer is 64B/128B aligned

NeoTableCold (cold metadata, heap-allocated):
  free_head:     u32     # Free slot-list head, or u32.MAX
  slots:         Vec<Slot>  # Lazily populated on first spawn(): { dense_idx: u32, generation: u32 }
  dense_to_slot: Vec<u32>   # Lazily populated on first spawn(): dense_idx -> slot_idx
  col_elem_sizes: Vec<u32>
```

#rule("data.table.access")[
  Table access is deliberately explicit about column vs. whole-row cost:
  - *Row count:* `t.count` (or `t.count()` / `t.len()`) returns the live dense row count (`u32`).
  - *Column access:* `t.col[i]` reads or writes a single scalar column at dense index
    `i: u32`. Indexing a nested struct column `t.bounds[i]` gathers/scatters only that
    nested struct's sub-columns (including `@simd` structs).
  - *Whole-row gather/scatter:* `t.get(i) -> T` gathers all columns at dense index `i`
    into a `T` value, and `t.set(i, val: T)` scatters `val` into all columns at `i`.
    Bare `t[i]` with an integer index is disallowed so whole-row gathers are never
    accidental in hot loops.
  - *Bulk splice:* `t1.append(t2)` appends all rows of `t2` into `t1` using bulk
    per-column `memcpy` (useful for merging thread-local table batches).
  - *Row ranges and sub-ranges:* `t.rows` yields all dense row indices `0..t.count`.
    Contiguous row sub-ranges `t.rows[start..end]` (and `v.rows[start..end]` on a `view`)
    perform a single pre-range bounds check (`start <= end && end <= count`) and yield
    the dense row indices `start..end` while preserving table/view column access masks
    and hazard checking in `loop`, `simd loop`, `par loop`, and `par simd loop`.
]

#rule("data.table.rowid")[
  `RowId[T]` is a zero-cost, lexically scoped verified row index into a specific `Table[T]`
  instance (distinct from a generational `Handle[T]` and from the row value `T`):
  - *Construction:* `t.row(idx: u64) -> Option[RowId[T]]` performs one bounds check
    (`idx < t.count`), returning `Option.Some(r)` when in bounds and `Option.None` otherwise.
    `t.row_assert(idx: u64) -> RowId[T]` performs the same check and traps on out-of-bounds.
  - *Zero-overhead column access:* Indexing any column `t.col[r]` with `r: RowId[T]` bound
    to `t` emits a direct indexed load/store with *no runtime bounds check*. Passing a
    `RowId[T]` bound to a different table binding is a compile-time error.
  - *Lexical lifetime:* While a `RowId[T]` is live, `t` is immutably borrowed against
    structural mutations (`push`, `spawn`, `destroy`, `clear`, `reserve`, `append`), ensuring
    `r` remains valid for the entire scope without `unsafe:` or `get_unchecked`.
]

#rule("data.table.borrowing")[
  Column slices borrow *only that column's bit*:
  - `t.col[..] -> [T]` (and `t.col[a..b]`, `t.col[..b]`, `t.col[a..]`) borrows `col` immutably.
  - `t.col.as_mut_slice() -> mut [T]` borrows `col` mutably (requiring a `mut` table
    binding).
  Disjoint columns of the same table (e.g., `t.pos.x.as_mut_slice()` and
  `t.vel.x[..]`) MAY be borrowed simultaneously. Structural mutations (`push`,
  `spawn`, `destroy`, `clear`, `reserve`, `append`) are compile-time errors while any
  column slice or `view` borrow is live.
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
  - `t[h] -> Option[T]` validates `h.slot_idx < slots.len` and
    `h.generation == slots[h.slot_idx].generation`, gathering the row into `Option.Some(row)`
    when live or returning `Option.None` when stale (commonly consumed via
    `if t[h] is Some(row):`). *(Passing a `Handle[T]` to a different `Table[T]` instance is
    bounds-checked and memory-safe, though logically invalid.)*
  - `t.destroy(h) -> bool` validates the generation, increments
    `slots[h.slot_idx].generation`, performs swap-and-pop removal on the dense columns
    (updating `dense_to_slot`), and returns `true` if the handle was live (`false` if
    already stale). Calling `destroy` invalidates stable row ordering.
]

== Views (`view`) #status("Core v1")

#syntax[
```
ViewDecl :
    "view" Identifier ":" NEWLINE
    INDENT ViewItem+ DEDENT

ViewItem :
      ViewField
    | ".." Identifier NEWLINE

ViewField :
    ( "@packed" )? "mut"? Identifier ( "." Identifier )* ":" Type NEWLINE
```
]

#rule("data.view.structural")[
  A `view` declares a structural subset of named, typed columns along with per-column
  mutability. Fields MAY name either a whole nested struct (`bounds: Rect`, projecting
  all `bounds.*` columns, or `@packed bounds: Rect` projecting the single interleaved
  column for a `@packed` field) or a specific dotted sub-column (`bounds.x: f32`,
  restricting access strictly to that flattened column). Prefixing a field with `mut`
  (e.g., `mut pos_x: f32`) grants read-write access to that column; fields without `mut`
  are read-only.
  - *Table-to-view coercion:* Any `Table[T]` containing all required columns with matching
    types coerces to that `view` with zero copy and zero monomorphization.
  - *View-to-view coercion:* A `view` $A$ coerces with zero copy to a narrower `view` $B$
    when $A$ declares every column required by $B$ with matching types and compatible
    mutability (`mut` in $A$ MAY coerce to read-only or `mut` in $B$, whereas a read-only
    column in $A$ CANNOT coerce to a `mut` column in $B$).
]

#rule("data.view.compose")[
  A `view` declaration MAY embed one or more other `view`s using `..BaseView` (analogous
  to `set ..StructName`):
  - `..BaseView` expands all columns of `BaseView` into the declaring `view` during
    Pass 1 with zero runtime or ABI overhead.
  - Cycles in `view` embedding (`A` embeds `B` which embeds `A`) are compile-time errors.
  - If multiple embedded `view`s or explicit fields declare the same column path, their
    types MUST match (otherwise a compile-time error); the resulting column is `mut` if
    any declaration marks it `mut`.
]

#rule("data.view.usage")[
  Any `fn` MAY accept `view` parameters (`v: Integrate`):
  - Per-column mutability lives solely on the `view` fields, so `view` parameters MUST NOT
    be prefixed with parameter-level `mut` (writing `mut v: Integrate` is a compile-time
    error). The compiler derives a parameter's exact 64-bit `(read_mask, write_mask)` from
    its signature without scanning the callee's body (preserving signature-only Pass 1 and
    parallel Pass 1.5).
  - Passing a `Table[T]` to a `view` with any `mut` field requires a `mut` table binding,
    borrowing the `mut` columns mutably and all remaining projected columns immutably. A
    `view` with no `mut` fields borrows all projected columns immutably.
  - Multiple `view` arguments derived from the same `Table[T]` MAY be passed in a single
    call expression when their column masks do not conflict (`conflict(A, B) == 0`).
  - At the ABI level, passing a `Table[T]` or wider `view` to a `view` parameter passes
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
  A `simd loop` is a lightweight, guaranteed 128-bit data-parallel vector loop (`V128` +
  scalar tail) that MAY appear inside any regular `fn` (with no separate function kind or
  function coloring). It is intentionally scoped to straight-line element-wise arithmetic
  over `Table[T].rows`, `view.rows`, contiguous row sub-ranges (`t.rows[start..end]`,
  `v.rows[start..end]`), scalar slices (`[T]` / `mut [T]`), or integer coordinate ranges
  (`start..end`):
  - Inside a `simd loop` body, the following are compile-time errors: allocations, I/O,
    structural table mutations, handle lookups (`t[h]`), raw pointers, `unsafe:` blocks,
    user function calls (only built-in vector math intrinsics `min`, `max`, `clamp`, `abs`,
    `sqrt`, `fma`, and `select` are permitted), early exits (`break`, `continue`, `return`),
    nested loops, statement-level branching (`if`/`match` blocks with side effects), and
    data-dependent indirect indexing (gather/scatter).
  - Explicit wrapping (`+%`, `-%`, `*%`), saturating (`+|`, `-|`, `*|`), bitwise (`&`, `|`,
    `^`, `~`), and shift (`<<`, `>>`) integer operations, as well as `select(cond, a, b)` and
    vector math intrinsics (`min`, `max`, `clamp`, `abs`, `sqrt`, `fma`), lower directly to
    trap-free 128-bit hardware SIMD instructions.
  - For full `Table[T].rows` and `view.rows` columns, buffers are cache-line-aligned and
    SIMD-padded past `count`, so `simd loop` emits a pure vector loop with no scalar tail.
    For row sub-ranges and slices, `simd loop` emits a 128-bit vector loop followed by a
    scalar tail loop for remaining elements, unless the trip count carries a power-of-two
    multiple precondition (`@requires(n % K == 0)`) divisible by the vector lane width, in
    which case the scalar tail is omitted (satisfying `@requires(no_tail)`).
  - If the compiler cannot vectorize a `simd loop`, it MUST emit a compile-time error
    rather than silently falling back to scalar code. For custom vector widths (e.g., 256-bit
    AVX2), streaming stores, byte/RGBA de-interleaving, or multi-pass fusion, use a
    verified structured-asm kernel (`data.asm-kernels`).
  - Prefixing with `par` (`par simd loop`) distributes SIMD-aligned row or slice chunks
    across the runtime work-stealing thread pool (`conc.parloop.disjoint`).
]

== Verified Structured-Asm Kernels (`kernel` and `asm`) #status("Core v1")

#syntax[
```
KernelDecl :
    "kernel" Identifier "(" ParamList? ")" ( "->" Type )? ":" NEWLINE
    INDENT Statement+ DEDENT

AsmDecl :
    "asm" AsmTarget "." Identifier "(" ParamList? ")" ( "->" Type )? ":" NEWLINE
    INDENT Statement+ DEDENT

AsmTarget :
    "arm64" | "x64" | "avx2"
```
]

#rule("data.asm-kernels")[
  A `kernel` declaration defines a portable scalar reference implementation and dispatch
  entry point. Target-specific structured-assembly implementations are declared using the
  target namespace (`asm arm64.<name>`, `asm x64.<name>`, `asm avx2.<name>`):
  - *Signature matching (`asm.sig.mismatch`):* Every `asm <target>.<name>` MUST correspond
    to a `kernel <name>` in the same module with an identical parameter list (modes and types)
    and return type. Every target specialization has a unique symbol name and MAY also be
    invoked directly (e.g., `arm64.blend_span_u32(...)`) in tests and benchmarks.
  - *Automatic target dispatch:* Calling `<name>(...)` dispatches to the best matching
    `asm <target>.<name>` for the active build target (`arm64` on AArch64; `avx2` then
    `x64` on x86-64), falling back transparently to the portable `kernel` body if no
    specialization exists.
  - *1-to-1 ISA intrinsics (`asm.target`, `asm.intrinsic`):* Inside an `asm <target>.<name>`
    body, integer `+`, `-`, `*` wrap without overflow traps, and target-scoped hardware
    namespaces (`arm64.*`, `neon.*` on `arm64`; `x64.*`, `sse.*` on `x64`/`avx2`;
    `avx2.*` on `avx2`) map 1-to-1 to native instructions (including multi-output hardware
    ops such as `(r, g, b, a) = neon.ld4_u8(cur, 0)` and widening ops such as
    `neon.umlal_lo_u8` / `neon.shrn_lo_u16`). Using an intrinsic unavailable on `<target>`
    is a compile-time error.
  - *Unified 128-bit `@simd` interop:* 128-bit `@simd` structs and array newtypes (such as
    `std.math.f32x4`, `std.math.i32x4`, or `@simd type U8x16 = [u8, 16]`) share the `V128`
    register representation with `neon.*` and `sse.*` intrinsics. Values of matching lane
    shape pass directly into `asm` intrinsics and UFCS vector methods (e.g.,
    `prod.fadd_f32(bias)` / `prod.addps(bias)`) with zero casts, and intrinsic calls
    preserve the nominal `@simd` type on return when matching an operand or expected type.
  - *Privileged OS / hardware intrinsics (`asm.privileged`, `ffi.arch`):* Safe `asm`
    kernels forbid privileged ring-0 instructions. Instead, privileged hardware intrinsics
    (`x64.inb`/`inw`/`inl`, `outb`/`outw`/`outl`, `cli`, `sti`, `hlt`,
    `read_cr0`/`2`/`3`/`4`, `write_cr0`/`3`/`4`, `lgdt`, `lidt`, `ltr`, `invlpg`,
    `rdmsr`, `wrmsr`, `rdtsc`, `swapgs`, `context_switch`; `arm64.wfi`, `wfe`, `sev`,
    `isb`, `dsb_sy`, `dmb_sy`, `daif_set`, `daif_clr`, `read_tpidr_el1`/`write_tpidr_el1`,
    `read_vbar_el1`/`write_vbar_el1`, `read_ttbr0_el1`/`write_ttbr0_el1`,
    `read_sctlr_el1`/`write_sctlr_el1`, `read_cntpct`, `tlbi_vmalle1`, `context_switch`)
    are called directly from normal `fn` bodies annotated with `@arch(x64)` or
    `@arch(arm64)`, preserving normal overflow checks. Privileged intrinsics are forbidden
    in `--profile=sandbox`, require an `unsafe:` block, and act as optimization/memory
    barriers.
  - *Cross-platform compile-time memory safety (`asm.safety`):* Every `asm <target>.<name>`
    body is type-checked and verified on *all* host platforms (even when compiling for a
    different CPU architecture) by a fast abstract-interpretation cursor verifier:
    - Slice parameters create typed cursors via `mut cur = slice.cursor()`, starting with a
      guaranteed `min_remaining = 0` elements.
    - Guard conditions on `loop` and `if` of the form `cur.remaining >= N`,
      `cur.remaining > N`, `N <= cur.remaining`, or `N < cur.remaining` (as well as
      `and`-chained combinations over multiple cursors, with compile-time constant `N`)
      refine each guarded cursor's `min_remaining` inside the guarded block.
    - Memory intrinsics take `(cur, byte_offset, ...)` with a tracked local `Cursor` and a
      compile-time constant `byte_offset >= 0`. The verifier statically proves
      `byte_offset + access_bytes <= cur.min_remaining * size_of(T)`, and rejects stores
      through immutable cursors.
    - Every cursor-guarded loop MUST advance its guard cursor via `cur.advance(K)`
      (`0 < K <= cur.min_remaining`), which decrements `cur.min_remaining` by `K` for
      subsequent accesses in the same block and guarantees forward progress with zero
      runtime bounds checks.
    - At control-flow joins, `if`/`else` conservatively joins each cursor's `min_remaining`
      to `min(then_remaining, else_remaining)` (and marks a cursor advanced only if advanced
      along both branches), and after a `loop` exits all guarded cursors reset to
      `min_remaining = 0`.
]

#rule("data.simd-loop.reductions")[
  Column reductions (`col.sum()`, `col.min()`, `col.max()`, `col.any()`, `col.all()`) use
  a fixed deterministic reduction order (sequential left-to-right over dense rows
  `0..count`) so floating-point results are identical across runs.
]

== Column Hazard Checking for `parallel:` #status("Core v1")

#rule("data.parallel.masks")[
  Within a `parallel:` block, the compiler computes per-table 64-bit access
  bitmasks (`read_mask: u64`, `write_mask: u64`) and non-table binding/field access sets for
  each statement without scanning callee function bodies:
  - *`fn` calls with `view` parameters:* Each `mut` field in the `view` sets both
    `read_mask` and `write_mask` bits; each non-`mut` field sets its `read_mask` bit.
  - *`fn` calls with column slices (`t.col[..]` / `t.col.as_mut_slice()`):* Sets
    that column's bit in `read_mask` (and `write_mask` for `as_mut_slice()`).
  - *`fn` calls with whole `Table[T]` parameters:* Immutable `t: Table[T]` sets
    `read_mask = u64::MAX`, `write_mask = 0`; mutable `mut t: Table[T]` sets
    `read_mask = u64::MAX`, `write_mask = u64::MAX`.
  - *Non-table bindings:* Passing a non-table binding (or struct field) as a `mut`
    argument or assigning to it marks that binding (or field) as written; reading it marks
    it as read. Any read/write or write/write overlap on the same non-table binding or
    overlapping struct field is a conflict.
  - *Inline loops (`simd loop`, `par simd loop`, `loop`, `par loop`):* Loops written
    directly inside a `parallel:` block have their table masks and local
    accesses computed locally in a single AST pass over the loop body during Pass 1.5,
    allowing short passes to be written inline without wrapper functions or `view`
    declarations.
  - *Structural table mutations:* `push`, `spawn`, `destroy`, `clear`, `reserve`, and
    `append` set `write_mask = u64::MAX` on that table.
]

#rule("data.parallel.hazard")[
  Given two statements $A$ and $B$ (function calls or inline loops) within a `parallel:`
  block, a data hazard exists if and only if either:
  - For any shared `Table[T]` (including tables stored in struct fields):
    $ "conflict"(A, B) = (A_"write" and (B_"read" or B_"write")) or (B_"write" and A_"read") != 0 $
  - Or both statements access the same non-table binding (or overlapping struct field)
    with at least one write.
  Read-against-read is NOT a conflict, and statements operating on distinct tables,
  distinct struct fields, or distinct bindings NEVER conflict. Any hazard
  (`conflict != 0`) inside `parallel:` is a *compile-time error* (`conc.parallel.safety`).
]
