#import "template.typ": *

= Memory Model and Ownership

Neolang enforces memory safety and data-race freedom without garbage collection and
without Rust-style lifetime parameters. The model combines four orthogonal mechanisms:
*affine ownership*, *lexical borrowing*, *arena regions*, and *generational handles*.

== Affine Ownership #status("Core v1")

#rule("mem.own.affine")[
  Every non-Copy value has a single owner. Consuming a non-Copy binding — by passing it
  to an `own` parameter, binding or reassigning it to another variable, destructuring it
  into its fields (`S(a, b, ..) = s`), returning it, moving it into a
  struct/tuple/array/enum constructor (including `..base` spreads), or inserting it into
  a container (`Vec.push`, `Map.insert`, `spawn`, etc.) — moves ownership to the
  destination and invalidates the source binding. Using a moved binding is a compile-time
  error unless it is first reassigned. Partial moves of individual non-Copy fields
  (`s.field`) or indexed container elements (`v[i]`) are not permitted; use struct
  destructuring to move fields out of a struct, or `.pop()` / `.remove()` on `Vec`.
  Moving out of a borrowed parameter (`x: T` or `mut x: T`), lexical `with` alias, `is`
  pattern binding, or loop element is a compile-time error; parameters that transfer
  ownership MUST be declared `own`. Destructuring a struct annotated with `@drop(...)`
  is a compile-time error.
]

#rule("mem.own.copy")[
  Plain-old-data (POD) and handle/immutable-borrow types are `Copy` — trivially copied on
  pass/assignment without invalidating the source binding:
  - Primitives (`i8`..`u64`, `f32`, `f64`, `bool`, `str`, `Ordering`, `Utf8Error`),
    `flags`, `fn(...)` function pointers, `Handle[T]`, `RowId[T]`, `Ptr[T]`, `Mask[N]`,
    `Soa[T, N]`, `Gpu[T]`/`GpuRw[T]`, `GpuSlice[T]`/`GpuSliceRw[T]`,
    immutable slices `[T]`, and read-only `view`s (with no `mut` columns).
  - `@simd` structs, POD `struct`s (all `Copy` fields and no `@drop`), `enum`s with
    all-`Copy` payloads, tuples of `Copy` elements, `Option[T]` / `Result[T, E]` of `Copy`
    types, distinct `type` wrappers over `Copy` types, and `[T, N]` arrays of `Copy` types.
  Mutable borrows (`mut [T]` and `view`s with any `mut` column) are non-`Copy` to preserve
  exclusivity.
]

#rule("mem.own.clone")[
  Built-in `val.clone()` / `clone(val)` deep-copies any cloneable value while borrowing
  `val` immutably (unless shadowed by a user-defined `clone` function):
  - All `Copy` types (trivial copy), `String`, `Vec[T]`, `Map[K, V]`, `Table[T]`,
    and composite `struct`s (without `@drop`), `enum`s, tuples, arrays, `Option[T]`,
    `Result[T, E]`, and `distinct` wrappers whose fields/elements are recursively cloneable.
  - Non-cloneable resources (`Box[T]`, `Region`, `Task`, `Atomic`, `Shared`, `RingTx`/`RingRx`,
    `TripleWriter`/`TripleReader`, mutable borrows, and `@drop` structs) are rejected at
    compile time.
]

#rule("mem.own.drop")[
  When an owned non-Copy value (a built-in owned container such as `String`, `Vec`,
  `Box`, `Table`, `Map`, `Region`, `Task`, `Shared`, `RingTx`/`RingRx`, or
  `TripleWriter`/`TripleReader`, a struct annotated with `@drop(fn_name)`, or a
  composite containing owned fields/elements) leaves scope without having been moved, the
  compiler drops it in LIFO order interleaved with `defer` statements. For composite
  types, any `@drop(fn_name)` destructor runs first, followed by recursive drops of its
  owned fields/elements. Reassigning a live owned binding (`x = new_val`) drops the
  previous value before storing the new value.
]

#rule("mem.own.drop-flags")[
  If a binding is moved conditionally along some control-flow paths (e.g., inside an `if`
  branch), the compiler maintains a stack-allocated boolean drop flag initialized to
  `true`, cleared on move, and re-armed on reassignment.
]

== Parameter Passing Modes and Lexical Borrowing #status("Core v1")

#rule("mem.borrow.call-scoped")[
  Neolang has strictly three parameter passing modes, with no `ref` or `borrow` keywords:
  - `x: T` — temporary immutable (shared) borrow for the duration of the call.
  - `mut x: T` — temporary mutable (exclusive) borrow for the duration of the call.
  - `own x: T` — ownership transfer (move) into the callee.
]

#rule("mem.borrow.aliasing")[
  At any point in execution, a value (or independent struct field / table column /
  disjoint slice partition) MAY have either:
  - Any number of active immutable borrows, OR
  - Exactly one active mutable (`mut`) borrow.
  Distinct struct fields, distinct table columns, and `view` projections of the same
  `Table[T]` whose column `(read_mask, write_mask)` bitmasks satisfy `conflict(A, B) == 0`
  MAY be borrowed simultaneously (including as separate arguments in the same call
  expression).
]

#rule("mem.borrow.lexical")[
  Borrows CANNOT escape their lexical scope. They CANNOT be stored in structs, tables,
  globals, or detached tasks. Multi-statement borrows use an explicit `with place:` or
  `with mut place:` block (optionally with `as alias` and comma-separated multi-resource
  headers such as `with ui.panel().pad(8), mut state.selection as sel:`). When `with mut
  place as alias:` targets a local, struct field, or indexed element of an array, slice,
  or `Vec[T]`, `alias` binds directly to `place`'s storage so mutations through `alias`
  update `place` in-place for both aggregate and scalar types. Temporary borrows created
  within a statement whose result contains no borrow (discarded expression statements,
  bindings or assignments of non-borrowed types, and non-`is` boolean conditions) are
  released at the end of that statement rather than persisting to the end of the enclosing
  block.
]

#rule("mem.borrow.origin")[
  Functions returning a slice, view, or composite containing borrows MUST declare their
  origin(s) via `-> ReturnType from param_name` or `-> ReturnType from (p1, p2, ...)`.
  - The returned borrow is tied to the *shortest enclosing lexical scope* among the
    caller's arguments corresponding to the listed parameters.
  - While the returned borrow is live, all listed origin arguments remain borrowed
    (immutably for immutable returns; exclusively via `mut` for mutable returns, which
    requires every listed parameter to be mutable).
  - Inside the callee, every returned borrow MUST originate from one of the listed
    parameters or from static storage (such as a string literal or empty slice `[]`).
    In-place `is` pattern bindings over a place scrutinee (e.g., `if ui.window is Some(w):`)
    inherit the scrutinee's borrow provenance and origin.
]

== Regions (Arenas) #status("Core v1")

#rule("mem.region.bulk")[
  A `Region` (or linear arena) groups allocations sharing a common phase lifetime (such
  as a single UI frame) and releases all of them in $O(1)$ on scope exit, commonly via
  `with arena.checkpoint():` (`@with`). Regions support:
  - `arena.alloc[T](len: u64) -> mut [T] from arena`: zero-initializes and returns a
    lexically scoped mutable slice of `len` elements of any zero-initializable `Copy` type
    `T` backed by the arena.
  - `arena.format(template, args...) -> str from arena`: zero-heap temporary string
    construction returning a lexically scoped `str` slice backed by the arena.
]

#rule("mem.region.no-escape")[
  Slices or views allocated from a `Region` cannot outlive the region's lexical scope.
  Scoped concurrent tasks MUST join before any borrowed `Region` exits.
]

== Persistent Relationships (`Handle[T]`)

#rule("mem.handle.persistent")[
  Long-lived or cyclic relationships (UI widgets, parent/child links across frames, audio
  tracks, callbacks, detached tasks) MUST use typed generational `Handle[T]` values or
  explicit indices rather than references.
]

#rule("mem.swap")[
  Built-in `swap(a, b)` exchanges two mutable places of identical type `T` (including
  affine/owned types such as `Vec[T]`, `String`, and `Box[T]`) in $O(1)$ without running
  destructors or heap allocations.
]
