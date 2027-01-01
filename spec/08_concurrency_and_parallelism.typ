#import "template.typ": *

= Concurrency and Parallelism

Neolang divides concurrent execution into two clean, orthogonal mechanisms with zero
`async`/`await` function coloring:
- *Structured fork-join (`parallel:`, `par loop`):* All concurrent work
  completes before the enclosing block exits, so lexical borrows remain statically safe.
- *Non-blocking background tasks (`spawn` → `Task[T]`), `RingBuffer[T]`, `TripleBuffer[C]`,
  `Atomic[T]`, and `Shared[T]`:* Work that outlives a single frame (asset loading, audio streaming,
  background indexing) captures owned data only and communicates via lock-free/wait-free
  primitives or recyclable `Task[T]` batch buffers.

== Parallel Blocks (`parallel:`) #status("Core v1")

#syntax[
```
ParallelStmt :
    "parallel" ":" NEWLINE
    INDENT Statement+ DEDENT
```
]

#rule("conc.parallel.block")[
  Statements directly inside a `parallel:` block execute concurrently on the runtime
  worker pool (for both CPU work and parallel I/O requests) and join automatically at
  dedent. Bindings assigned inside `parallel:` (e.g., `user = http.get(...)`) are
  initialized once all branches join and are visible in the enclosing scope after the
  block.
]

#rule("conc.parallel.safety")[
  Parallel branches MAY share immutable borrows freely. Mutable access inside `parallel:`
  MUST be provably disjoint at compile time via:
  - Distinct variables or distinct struct fields,
  - Disjoint mutable slices produced by `.split_at(idx)`, or
  - Non-conflicting table column access masks from `view` signatures, column slices, or
    inline table loops (`conflict(A, B) == 0`).
]

== Background Tasks & Lock-Free Primitives (`spawn`, `Task[T]`, `RingBuffer[T]`, `TripleBuffer[C]`, `Atomic[T]`, `Shared[T]`) #status("Core v1")

#syntax[
```
SpawnExpr :
    "spawn" Expr
```
]

#rule("conc.spawn.owned")[
  `spawn f(args...)` schedules `f(args...)` to run asynchronously on the runtime worker
  pool and immediately returns an owned affine `Task[T]` handle. Every argument passed to
  `spawn` MUST be owned (`own`), `Copy`, or `Handle[T]`—lexical borrows CANNOT be passed
  to `spawn`.
]

#rule("conc.task.ops")[
  `Task[T]` is an affine built-in type supporting:
  - `task.try_take() -> Option[T]` — non-blocking poll (ideal for 120fps UI frame loops).
  - `task.join() -> T` — blocks until the task completes and consumes the handle.
  - `task.cancel()` — requests cancellation of an in-flight task.
  - `Task.is_cancelled() -> bool` — returns `true` inside a background task once
    `cancel()` has been called or its `Task[T]` handle has been dropped (`false` outside
    a task).
  - `Task.join_all(own tasks: Vec[Task[T]]) -> Vec[T]` — blocks until every task in
    `tasks` completes, consumes the handles, and returns the results in the original
    order (or returns `void` when `T` is `void`, complementing `parallel:` when the task
    count is dynamic).
  Dropping an unconsumed `Task[T]` automatically cancels/cleans it up. Pre-allocated
  `Table[T]` and `Vec[T]` buffers MAY be moved into `spawn` by value and
  returned inside `Task[T]` upon completion; combined with `try_take()` and `.clear()`,
  multi-frame streaming pipelines circulate a fixed pool of heap buffers with zero
  per-batch allocations.
]

#rule("conc.ring.spsc")[
  `(tx, rx) = RingBuffer[T](cap: N)` allocates a cache-line-padded bounded SPSC ring
  buffer (capacity rounded up to a power of two) and returns two affine endpoints
  `(RingTx[T], RingRx[T])`, statically enforcing single-producer/single-consumer access
  across `spawn`. `T` MUST be `Copy`, contain no lexical borrows, and be
  zero-initializable (all-zero bit pattern valid; non-null types such as `fn(...)` or
  `Ptr[T]` MUST be wrapped in `Option[...]`).
  - Producer: `with tx.write_slice(max) as mut dst:` yields a contiguous mutable `Slice[T]`
    (directly usable with `simd loop`) and atomically commits `dst.len` elements on block
    exit (`Release`), with an optional `tx.commit(n)` override for partial writes.
    `tx.available_write() -> u64` and `tx.capacity() -> u64` report available space and capacity.
  - Consumer: `with rx.read_slice(max) as src:` yields a contiguous immutable `Slice[T]`
    and atomically advances the read cursor on block exit (`Release`), with an optional
    `rx.consume(n)` override. `rx.available_read() -> u64` and `rx.capacity() -> u64`
    report readable elements and capacity.
]

#rule("conc.triple.swap")[
  `(writer, reader) = TripleBuffer[C]()` (or `TripleBuffer[Table[T]](cap)` with an optional
  initial row capacity) allocates a wait-free triple-buffered container swap for `C = Vec[T]`
  or `C = Table[T]` and returns `(TripleWriter[C], TripleReader[C])`.
  - Producer mutates the back buffer in place via `with writer.back() as mut buf:` (reusing
    capacity via `.clear()`) and publishes snapshots with `writer.publish()`.
  - Consumer atomically exchanges the front buffer at frame boundaries via `reader.swap() -> bool`
    and reads it via `with reader.front() as buf:`.
]

#rule("conc.atomic.ops")[
  `Atomic[T](init)` is an inline, non-`Copy`, zero-allocation lock-free scalar atomic for
  `T ∈ {i32, i64, u32, u64, f32, f64, bool}` as well as `Copy` null-niche pointer options
  (`Option[Ptr[U]]`, `Option[mut Ptr[U]]`, `Option[Id[U]]`, `Option[ComRef[U]]`,
  `Option[CStr]`, `Option[WStr]`, `Option[extern fn(...)]`)
  (`size_of(Atomic[T]) == size_of(T)`, `align_of(Atomic[T]) == align_of(T)`), valid inside
  regular structs, `@repr(c)` structs, `@shared` structs, and `parallel:` scopes across both
  `sandbox` and `native` profiles.
  All operations work through an immutable borrow with explicit memory orderings
  (`Ordering.Relaxed`, `Ordering.Acquire`, `Ordering.Release`, `Ordering.AcqRel`,
  `Ordering.SeqCst`); compile-time constant orderings lower directly to inline hardware
  atomic instructions (`ldr`/`ldar`/`str`/`stlr`/`ldadd`/`ldset`/`ldclr`/`swp`/`dmb` on
  AArch64 LSE; `mov`/`xchg`/`lock xadd`/`lock or`/`lock and`/`mfence` on x86-64):
  - `load(ord)`, `store(val, ord)`, `swap(val, ord)`, and
    `compare_exchange(expected, new, succ, fail) -> bool`.
  - Integer, `bool`, and nullable pointer `Atomic[T]` support `take(ord)` (with
    `ord ∈ {Relaxed, Acquire, AcqRel, SeqCst}`), which atomically drains the cell to
    `0`/`false`/`None` and returns the previous value, skipping the RMW write on the fast
    path when the cell is already zero/`None`.
  - Numeric `Atomic[T]` supports `fetch_add(delta, ord)` and `fetch_sub(delta, ord)`
    (via lock-free CAS loop for `f32`/`f64`); integer `Atomic[T]` additionally supports
    bitwise `fetch_or(mask, ord)` and `fetch_and(mask, ord)`.
  - `Atomic[u32]` additionally supports `wait(expected: u32)`,
    `wait_timeout(expected: u32, timeout_ms: i32) -> bool`, `notify_one()`, and
    `notify_all()` for sleeping/waking background workers without spin-polling.
  - `Atomic.fence(ord: Ordering)` emits a standalone memory fence, and
    `cpu_relax()` emits a spin-loop pause/yield hint (`yield` on AArch64, `pause` on
    x86-64).
]

#rule("conc.shared.ops")[
  `Shared[T](own val)` allocates an atomically reference-counted read-only handle
  (available in both `sandbox` and `native` profiles) for sharing owned data—such as
  `Shared[Atomic[u32]]` or immutable buffers—across `spawn` tasks without copying:
  - `s.share() -> Shared[T]` increments the atomic reference count and returns a new owned
    handle to the same allocation.
  - `Shared[T]` grants immutable borrows to the inner `T` (so `Shared[Atomic[T]]` supports
    atomic operations directly while preventing unsynchronized mutation of non-atomic fields).
  - In the `native` profile inside `unsafe:`, `s.as_ptr() -> Ptr[T]` borrows the payload
    pointer, and `s.into_raw()` / `Shared.from_raw(ptr)` / `Shared.clone_raw(ptr)` transfer or
    clone reference-counted ownership across opaque C callback `void*` boundaries.
  - Dropping the final `Shared[T]` handle runs `T`'s destructor and frees the allocation.
]

#note[
  Because `spawn` only ever captures owned data, its semantics are runtime-agnostic: v1
  executes tasks on the OS thread pool (safe for calling Rust/C FFI without small-stack
  overflows), while a future browser runtime can back `spawn` with async I/O or
  lightweight fibers with zero changes to Neolang source code.
]

== Parallel Loops (`par loop` and `par simd loop`) #status("Core v1")

#syntax[
```
ParallelLoopStmt :
    "par" "simd"? "loop" ParLoopTarget "in" Expr
    ( "where" Expr )?
    ( "with" WithClauseList )? ":" NEWLINE
    INDENT Statement+ DEDENT

ParLoopTarget :
      "mut"? Identifier
    | "(" Identifier "," "mut"? Identifier ")"

WithClauseList :
    WithClause ( "," WithClause )*

WithClause :
      ( "sum" | "prod" | "min" | "max" | "bit_or" | "bit_and" )
      "(" Identifier ")"
    | "collect" "(" Identifier ")"
```
]

#rule("conc.parloop.disjoint")[
  `par loop` distributes iterations across the runtime work-stealing thread pool (the
  runtime selects grain sizes automatically from hardware core count and SIMD width) and
  joins before the next statement executes. To guarantee data-race freedom without
  complex index analysis:
  - The loop iterates over a source that yields provably disjoint work per iteration:
    `Table[T].rows`, `view.rows`, contiguous row sub-ranges (`t.rows[start..end]`,
    `v.rows[start..end]`), integer ranges (`start..end`), `Vec[T]`, `mut elem in slice`, or
    `(y, mut row) in fb.rows_mut(width)` (on `mut [T]` or `mut Vec[T]`) for 2D
    scanline/tile iteration.
  - All other captured outer variables are read-only (shared borrows). Mutating an outer
    `mut` variable that is not declared in a `with` reduction or `collect` clause is a
    compile-time error.
  - Adding `simd` (`par simd loop`) combines thread-pool dispatch with guaranteed SIMD
    (`data.simd-loop`): it iterates over `Table[T].rows`, `view.rows`, contiguous row
    sub-ranges, integer ranges, scalar slices, or `zip(s1, s2, ...)` lockstep sources with
    a single loop target (not a 2D `(y, mut row)` tuple), obeys all `data.simd-loop` body
    restrictions, splits chunks on hardware SIMD lane boundaries, lowers `where` to a
    SIMD lane mask, and supports `with` associative reductions (accumulating per vector
    lane on each worker and combining lanes and workers in deterministic tree/chunk order).
    `with collect(...)` is supported on `par loop` (and rejected on `par simd loop`).
]

#rule("conc.parloop.reduce")[
  The optional `with` reduction clause declares associative per-thread accumulators
  (`sum`, `prod`, `min`, `max`, `bit_or`, `bit_and`):
  - Each worker thread accumulates into a private register initialized to the operator's
    identity (`0`, `1`, `MAX`, `MIN`, `0`, `!0`) with zero locks or atomics in the hot
    loop, and partial results are combined in a deterministic tree order on join (so
    floating-point `sum` is reproducible across runs).
  - Inside the loop body, a reduced variable MAY only be updated with its matching
    associative operation (e.g., `+=` / `-=` for `sum`, `*=` for `prod`, `|=` for
    `bit_or`, `&=` for `bit_and`); non-associative mutations are a compile-time error.
]

#rule("conc.parloop.collect")[
  The optional `with collect(out)` clause declares a lock-free per-worker output collector
  targeting an outer `mut` `Vec[T]` or `Table[T]`:
  - Each worker chunk appends into a private thread-local `Vec[T]` or `Table[T]` buffer
    with zero locks or atomics in the hot loop.
  - Inside the loop body, `out` MAY only be mutated via `.push(val)`. Reading `out.len` or
    `out.count`, indexing `out`, or calling `spawn`, `destroy`, `clear`, `reserve`, `resize`,
    or `append` on `out` inside the loop body are compile-time errors.
  - On join, partial buffers are spliced into `out` in deterministic chunk order—using
    bulk `memcpy` for `Vec[T]` and bulk per-column `memcpy` (`out.append(chunk_buf)`) for
    `Table[T]`—making parallel culling, filtering, and draw-list generation reproducible
    across runs.
]

#note[
  *Deferred / v2 extensions:* GPU compute dispatch (`gpu par loop`) is planned for v2 and
  intentionally omitted from Core v1.
]
