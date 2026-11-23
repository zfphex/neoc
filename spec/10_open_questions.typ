#import "template.typ": *

= Feature Triage & Design Decision Log

All 16 initial cross-feature design tensions (*T1–T16*) have been resolved for
*Neolang v1.0*. This chapter records the final decisions for reference alongside the
compiler implementation.

#table(
  columns: (auto, auto, 1fr, auto),
  inset: 6pt,
  stroke: 0.5pt + luma(210),
  [*ID*], [*Area*], [*Final Design Decision*], [*Status*],
  [T1], [Lexical], [Dropped `ref` & `borrow`; standardized on `par loop` + `parallel:`.], [*Resolved*],
  [T2], [Types], [Standardized on `bool`; `u64` len for `[T]`/`str`, `u32` for `Table`/`Handle`.], [*Resolved*],
  [T3], [Flags], [Strictly typed `flags`; explicit `as u16` / `.bits()` for raw int.], [*Resolved*],
  [T4], [Modules], [Directory = package; all public; `use pkg`, `as alias`, `.*` + receiver-package UFCS.], [*Resolved*],
  [T5], [`set` Chains], [No `= default` on `fn` params; auto-finalize; `set_collision` warning + `@allow`; duplicate setters/spreads error.], [*Resolved*],
  [T6], [Generics], [No user generics; built-ins only (`[T]`, `Vec[T]`, `Table[T]`, `Map[K, V]`, `Option`, `Result`, `Handle`, `Task`, `Channel`).], [*Resolved*],
  [T7], [Protocols], [Cut `proto`, `bind`, `reads`, `writes`; replaced `Drop`/`Scope` with `@drop(fn)` and `@scope_exit(fn)`.], [*Resolved*],
  [T8], [`with`], [Place -> lexical borrow (`with`/`with mut` + `as`); `@scope_exit` call -> RAII guard.], [*Resolved*],
  [T9], [`loop`], [Unified `loop:`, `loop cond:`, and `loop var in expr (where cond)?:`.], [*Resolved*],
  [T10], [Borrowing], [Strictly 3 parameter modes: `x: T`, `mut x: T`, `own x: T`.], [*Resolved*],
  [T11], [Tables], [Replaced `table` decl & `Row` with built-in growable `Table[Struct]` + lazy slot-map.], [*Resolved*],
  [T12], [SIMD / `sys`], [`sys` vectorizes `Table[T]`/`view` (zero-tail) and `[T]`/`mut [T]` slices (unaligned SIMD + tail).], [*Resolved*],
  [T13], [Concurrency], [Cut `scope:`; `parallel:` handles fork-join (CPU & I/O); `spawn` -> `Task[T]` + `Channel[T]` for owned background work.], [*Resolved*],
  [T14], [`par loop`], [`par my_sys(...)`, disjoint `par loop` + `with sum/min/max/...` reductions; `collect`/`gpu` deferred to v2.], [*Resolved*],
  [T15], [Reflection], [`reflect_set` requires `mut` borrow; demand-driven `NEOREFL2` emission on `type_id(T)` use.], [*Resolved*],
  [T16], [FFI / Rust], [`sandbox` vs. `native` profiles; `extern:` (platform C ABI), `unsafe:`, and `Ptr[T]`/`Ptr[void]` (no pointer arithmetic).], [*Resolved*],
)
