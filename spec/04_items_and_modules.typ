#import "template.typ": *

= Items, Functions, and Attributes

A Neolang source file consists of a sequence of top-level items:

#syntax[
```
SourceFile :
    FileAttribute* TopLevelItem* EOF

FileAttribute :
    "@!" AttrItem ( "," AttrItem )* ","? NEWLINE

TopLevelItem :
      Attribute* ( ConstDecl | DistinctTypeDecl | StructDecl | EnumDecl | FlagsDecl
                 | FunctionDecl | ViewDecl )
    | UseDecl | ExternDecl | StaticAssertDecl

Attribute :
    "@" AttrItem ( "," AttrItem )* ","? NEWLINE

AttrItem :
    AttrName ( "(" AttrArg ( "," AttrArg )* ","? ")" )?

AttrName :
    Identifier | Keyword

AttrArg :
      Identifier "(" AttrArg ")"
    | Identifier ( "." Identifier )*
    | "with"
    | StringLiteral
    | IntLiteral
    | OperatorToken
```
]

== Attributes (`@`) #status("Core v1")

#rule("items.attr")[
  Declarations (and statements where permitted) MAY be prefixed with one or more `@`
  attributes. Multiple attributes MAY be stacked on separate lines or combined on a single
  line separated by commas (e.g., `@simd, swizzle` is equivalent to `@simd` followed by
  `@swizzle`). File-level attributes prefixed with `@!` MAY appear at the top of a source
  file before any declarations (`@!requires(...)`, `@!arch(...)`, `@!os(...)`, `@!allow(...)`)
  and merge additively onto every function in that file. An `AttrName` MAY be either an
  `Identifier` or a reserved keyword (such as
  `@simd` or `@profile`). Core attributes in v1 are:
  - `@simd` — lays out a homogeneous numeric `struct` (2, 3, or power-of-two lanes up to
    64 bytes) or distinct numeric array (`@simd type Name = [T, N]`) in hardware vector
    registers with lane-wise arithmetic and structural SIMD operations.
  - `@swizzle` — enables zero-cost same-arity lane swizzles (e.g., `c.bgra`, `v.yx`) on a
    `@simd` struct whose fields are single ASCII letters.
  - `@packed` — marks a nested POD or `@simd` struct field inside a `Table[T]` element
    struct to remain interleaved as a single column rather than flattening into scalar
    sub-columns (`data.table.packed`).
  - `@op(symbol, fn_name)` — binds an operator (`+`, `*`, `+|`, etc.) on a `struct` to a
    concrete function `fn_name(Self, Rhs) -> Ret` (or unary `fn_name(Self) -> Ret`).
  - `@repr(c)` / `@repr(packed)` — lays out a `struct` in declaration order with C-ABI
    natural alignment (`@repr(c)`) or 1-byte packed alignment with zero padding
    (`@repr(packed)`).
  - `@drop(fn_name)` — registers a destructor `fn(mut x: T)` invoked automatically when
    an owned `T` leaves scope without being moved.
  - `@with` / `@with(fn_name)` — marks a `fn` as requiring a `with` block at call sites;
    the optional `fn_name` argument registers a per-function scope-exit hook
    `fn(mut x: T) -> R` (or `fn(mut x: T, s: S) -> R`) invoked automatically upon leaving
    the `with` container block.
  - `@profile` / `@profile("tag")` — instruments a `fn` with entry
    and exit profiler timestamps (defaulting to the function name; compiles to zero
    instructions when profiling is disabled).
  - `@test` / `@test("name")` — marks a zero-parameter function (`fn()` or
    `fn() -> Result[void, E]`) as a unit test executed by `neoc test` via the JIT;
    skipped completely in normal builds (zero codegen overhead).
  - `@bench` / `@bench("name")` / `@bench(N)` / `@bench(iters(N))` — marks a
    zero-parameter function as a microbenchmark executed by `neoc bench`.
  - `@allow(lint, ...)` — suppresses specified compiler warnings on a function, including
    `@allow(set_collision)` (on the callee) and `@allow(unused)` (silencing the
    `items.lint.unused` warning for unreferenced functions).
  - `@inline` — marks a `fn` for mandatory inlining at call sites.
    With inlining enabled, any surviving direct CPU call to an `@inline` function
    (including tuple-returning functions) is a compilation error.
  - `@cold` — hints that a `fn` or statement branch is unlikely to execute, guiding
    code layout and register allocation.
  - `@requires(...)` — enforces compile-time codegen/capability contracts and restricted
    value preconditions on a `fn` / `kernel` / `asm` (or codegen contracts `no_calls`,
    `no_checks`, `no_spills` on a `loop` / `simd loop`).
    - *Codegen & capability contracts:* `no_calls` forbids direct, indirect, runtime, and
      tail calls; `no_checks` forbids surviving bounds and overflow checks; `no_traps`
      forbids any surviving trap instruction (`TrapBounds`, overflow traps, division/remainder,
      `Trap`, or assert failure); `no_spills` forbids register spills; `no_tail` forbids a
      scalar tail loop on `simd loop`; `max_bytes(N)`, `max_stack_bytes(N)`,
      `max_live_gp(N)`, and `max_live_vec(N)` bound emitted code size, whole-call-graph
      worst-case stack usage (rejecting unbounded recursion), and allocated GP/vector
      registers; `no_alloc`, `no_lock`, `no_io`, `no_blocking`, `no_float`, `no_simd`,
      `main_thread`, `com_sta`, `com_mta`, `offthread`, and `interrupts_disabled` enforce
      execution-domain capabilities (`ffi.cap.mask`). These are compile-time assertions,
      not directives to elide safety checks.
    - *Restricted value preconditions:* `@requires(...)` MAY also list comma-separated
      decidable predicates over parameters using six closed forms (evaluated in $O(1)$ during
      Pass 1 without an SMT solver):
      1. `param op C` (`op` in `<`, `<=`, `>`, `>=`, `==`, `!=` against an integer literal `C`);
      2. `param % K == 0` (power-of-two `K >= 2`; when `K` is a multiple of a `simd loop`'s
         vector width, `simd loop i in 0..param` omits its scalar tail);
      3. `aligned(param, K)` (power-of-two byte alignment `K >= 2` for slice, array, `Vec`,
         `str`, or `Ptr` parameters);
      4. `param op seq.len()` or `param + C op seq.len()` (index/offset bound against a
         sequence parameter);
      5. `a + b <= seq.len()` or `a + b + C <= seq.len()` (window bound);
      6. `a.len() op b.len()` (length relation between two sequence parameters).
      Value preconditions are checked at every call site (emitting a runtime trap unless
      statically proven by the caller's SSA facts; an unproved call inside a `@requires(no_checks)`
      caller is a compile-time error) and assumed true on callee entry. Functions with value
      preconditions CANNOT be converted to raw `fn(...)` pointers (`types.fnptr.restrictions`).
  - `@ensures(...)` — declares restricted value postconditions on a `fn` / `kernel` / `asm`
    using the same six predicate forms over parameters (e.g., `@ensures(v.len() >= needed)`
    on a `mut Vec[T]` parameter). Postconditions are checked before callee returns (elided
    when statically proven) and assumed true in the caller immediately after the call.
  - `@offthread` — marks a top-level zero-parameter `fn main` (returning `void` or `i32`)
    to run off the OS main thread (useful for UI/window event-loop integration).
  - `@gpu` / `@gpu(vertex)` / `@gpu(fragment)` / `@gpu(compute)` / `@gpu(compute, x, y, z)`
    — marks a function as a GPU shader or helper (Chapter 10).
  - `@align(N)` — requests power-of-two byte alignment on a `struct` (`N <= 1048576`,
    e.g., `@align(4096)` for page tables), a function (`N <= 4096`), or a local stack
    binding / fixed-size array (`N <= 4096`, e.g., `@align(64) mut tile: [u32, 1024]`).
  - `@cache_align` — aligns to the target destructive-interference cache line (`64` bytes
    on `x86_64`, `128` bytes on `aarch64`): on a `struct`, raises alignment and rounds
    `size_of` to a cache-line multiple; on a struct field, aligns the field start and pads
    after the field to the next cache line to prevent false sharing; on a function or local
    stack binding, aligns entry or stack storage to a cache line.
  - `@uniform_skip` — marks an `if`, `simd loop`, or `par simd loop` for uniform
    all-inactive lane skipping (Chapter 7 / Chapter 11).
  - `@extern` — marks a top-level `fn` (in the `native` profile, with C-ABI-compatible
    parameters and return type) to use the platform C ABI so it may be passed as an
    `extern fn(...)` callback across FFI boundaries.
  - `@entry` — marks a top-level `fn` as the program's custom entry point (implying C ABI
    and C-ABI-compatible parameter/return validation without requiring `@extern`), used for
    freestanding and UEFI targets (`fn efi_main(image: Ptr[void], st: Ptr[EfiSystemTable]) -> u64`).
    Cannot be combined with `fn main` or another `@entry` function.
  - `@arch(x64)` / `@arch(arm64)` — scopes a `fn` to a specific CPU architecture (`ffi.arch`),
    permitting disjoint architecture-specific overloads sharing a name and enabling direct
    calls to hardware/privileged intrinsics (`x64.*`, `arm64.*`) inside `unsafe:` blocks.
  - `@interrupt` / `@interrupt(error_code)` — marks a `void`-returning top-level function
    as a hardware interrupt or exception handler (`CallConv::Interrupt`). Saves and restores
    all general-purpose registers, avoids floating-point/SIMD codegen, synthesizes
    `Ptr[InterruptFrame]` (plus `error_code: u64` for `@interrupt(error_code)`), returns
    via `iretq` (x86-64) or `eret` (AArch64), automatically requires
    `no_alloc, no_blocking, no_float, no_simd`, and grants `interrupts_disabled`.
]

== Imports (`use`) #status("Core v1")

#syntax[
```
UseDecl :
    "use" ImportPath ( "as" Identifier )? NEWLINE

ImportPath :
    Identifier ( "." Identifier )*
```
]

#rule("items.use.package")[
  Neolang programs are compiled from an entry `.neo` file (e.g., `neoc run main.neo`) with
  no module manifest files (`mod.rs`) and no visibility modifiers (`pub`/`priv`). Every
  top-level declaration and struct field is public.
]

#rule("items.use.forms")[
  A `use` declaration imports another `.neo` source file (resolved relative to the entry
  file's directory or the standard library `std/`):
  - `use math` / `use dsp` — imports the target `.neo` file's top-level declarations into
    the translation unit.
  - `use pkg as alias` — binds an imported package under an explicit namespace alias
    (`alias.sin(x)`, `alias.Vec2`) in multi-package compilation.
  Glob imports (`use pkg.*`) are intentionally disallowed.
]

#rule("items.use.ufcs-pkg")[
  When resolving a UFCS dot call `val.name(...)`, the compiler searches `Type.name` and
  matching free functions in `val`'s defining package in addition to the current scope,
  so callers never need to import methods individually.
]

== Constants (`const`) #status("Core v1")

#syntax[
```
ConstDecl :
    "const" Identifier ( ":" Type )? "=" Expr NEWLINE
```
]

#rule("items.const")[
  A `const` item binds an immutable compile-time constant expression. Constants have no
  runtime storage address and are inlined at each use site.
]

== Functions (`fn`) #status("Core v1")

#syntax[
```
FunctionDecl :
    "fn" ( Identifier "." )? Identifier
    "(" ParamList? ")"
    ( "->" ReturnType FromClause? )? ":" NEWLINE
    ( INDENT SetParam* Statement* DEDENT )?

FromClause :
    "from" ( Identifier | "(" Identifier ( "," Identifier )* ","? ")" )

Param :
    ( "own" | "mut" )? Identifier ":" Type

ReturnType :
      Type
    | "(" Type ( "," Type )+ ","? ")"

SetParam :
      "set" SetEntry NEWLINE
    | "set" ":" NEWLINE INDENT ( SetEntry NEWLINE )+ DEDENT

SetEntry :
      Identifier ":" Type "=" Expr
    | ".." Identifier ( "(" SetSpreadArgs ")" )? ( "as" Identifier )?

SetSpreadArgs :
      "..default" ","?
    | NamedArg ( "," NamedArg )* ( "," "..default" )? ","?
```
]

=== Program Entry Point (`main`)

#rule("items.fn.main")[
  An executable Neolang program begins execution at a top-level zero-parameter `fn main()`
  (implicitly exiting with status `0`), or `fn main() -> i32` / `fn main() -> i64` (exiting
  with the returned status code).
]

=== Uniform Function Call Syntax (UFCS) and Type-Qualified Namespaces

#rule("items.fn.ufcs")[
  Neolang has no classes or `impl` blocks. Any free function `fn foo(x: T, ...)` MAY be
  invoked either as `foo(x, ...)` or with dot syntax `x.foo(...)`.
]

#rule("items.fn.qualified")[
  A function declared as `fn Type.name(...)` is placed in `Type`'s namespace:
  - It MAY be called as `Type.name(...)` (used for constructors and factory functions).
  - If its first parameter has type `Type` (or `mut Type` / `own Type`), UFCS dot syntax
    `val.name(...)` resolves `Type.name` before falling back to free functions named `name`.
]

=== Return Values and Multi-Return

#rule("items.fn.tail-return")[
  A function MAY return explicitly via `return expr` or implicitly by evaluating a final
  tail expression at the end of its body (or at the end of every branch of a tail `if` or
  `match` expression). A `void` function MAY have an empty body (a bare `fn name():` with
  no indented statements underneath); a non-`void` function with an empty body is a
  compile-time return-type error.
]

#rule("items.fn.multi-return")[
  Functions MAY return multiple values `-> (T1, T2, ...)` via `return e1, e2, ...`.
  Callers destructure multi-returns with either `a, b = f(...)` or `(a, b) = f(...)`,
  supporting per-target `mut`, optional `: Type` annotations, and `_` wildcard discards.
  Arguments and return values are passed directly in registers, falling back automatically
  to stack slots (and an `sret` buffer for returns) whenever the count exceeds target
  register capacity.
]

=== Origin Tracking (`from`)

#rule("items.fn.from")[
  A function returning a non-owning view or slice (`[T]`, `mut [T]`, `view`, or a
  composite such as `Option`, `Result`, or a tuple containing them) MUST declare its
  memory origin(s) with `-> ReturnType from param_name` or
  `-> ReturnType from (p1, p2, ...)`. Functions returning `str` without `from` are
  permitted when every return path evaluates to a static string literal; returning a
  borrowed `str` derived from a parameter requires `from`. The compiler binds the returned
  borrow's lifetime to the shortest enclosing lexical scope among the caller's
  corresponding arguments, preventing dangling returns without lifetime parameters. Every
  identifier in `from` MUST name a distinct parameter of the function, and every return
  path MUST originate from one of the listed parameters or from static storage (such as a
  string literal).
]

=== Fluent Builder Parameters (`set`) #status("Core v1")

#rule("items.fn.no-default-params")[
  Regular function parameters in `fn(...)` MUST NOT have default values; all positional
  parameters are required. Default values are permitted exclusively on `struct` fields
  and `set` builder declarations.
]

#rule("items.fn.set.lowering")[
  A function body MAY begin with one or more `set` declarations—written either as
  individual `set` lines or grouped inside an indented `set:` block—defining named
  optional configuration properties with compile-time constant default values (including
  `str` literals and POD aggregate defaults), or struct spreads
  `..StructName` / `..StructName(overrides..., ..default) as alias`:
  - `..StructName` (without parentheses) exposes all fields of `StructName` using their
    declared struct defaults; every field of `StructName` MUST declare an explicit default
    value.
  - `..StructName(...)` overrides the defaults of the named fields for that function. If
    any field of `StructName` is omitted from the override list, `..default` MUST appear
    last in `(...)` (e.g., `..BoxProps(wh: 32.0, ..default) as p`), and every omitted
    field MUST declare an explicit default value on `StructName` (there is no silent
    zero-initialization fallback).
  - When a call `f(req_args...)` targets a function with `set` parameters, the call
    remains pending while chained `.prop(expr)` overrides are parsed. On finalization,
    all `set` fields (overridden values or their compile-time defaults) are passed as
    trailing parameters to `f` (in registers where available, spilling to the stack only
    beyond target register capacity).
  - Evaluation is strictly left-to-right: required arguments are evaluated first, then
    each chained `.prop(expr)` evaluates `expr` in call-chain order (allowing nested
    `set` calls) before `f` is invoked. For `bool`-typed `set` fields, `.flag()` with
    zero arguments is shorthand for `.flag(true)`. For `Option[T]`-typed `set` fields,
    `None` / `Option.None` are valid compile-time constant defaults, and passing a value
    of type `T` to `.prop(val)` automatically lifts it to `Option.Some(val)` (while
    explicit `Option[T]` values such as `None` or `Some(val)` are also accepted directly).
]

#rule("items.fn.set.finalize")[
  On each `.name` following a pending `set` call:
  - If followed by `(` and `name` matches a `set` parameter (including fields exposed by
    `set ..Struct`, or the struct alias `as alias` for a whole-struct override
    `.alias(struct_val)`), the call remains pending and the slot(s) are written.
  - Otherwise—on a field access `.field` without `(`, on a `.method(...)` whose name is
    not a `set` parameter, or on any non-`.` token—the compiler *auto-finalizes* the
    pending call, emits `call f`, and applies any remaining postfix operations to the
    return value.
  - If a `set` parameter shares a name with a type-qualified method `ReturnType.name` on
    the return type, the `set` parameter takes precedence inside the chain and the compiler
    emits a `set_collision` warning (suppressible via `@allow(set_collision)` on the
    callee). Parenthesizing `(f(...)).name()` forces immediate finalization to invoke the
    return type's method.
]

#rule("items.fn.set.errors")[
  - Setting the same `.prop(...)` more than once in a single builder chain is a
    compile-time error.
  - Declaring two `set` parameters (or struct spreads) in the same function that expose
    the same field name is a compile-time error.
  - A `set` default value or `..StructName(...)` spread override that is not a
    compile-time constant (or whose type does not match the declared field type) is a
    compile-time error.
  - In `set ..StructName(...)`, omitting any field of `StructName` without a trailing
    `..default`, placing `..default` anywhere other than last, repeating `..default` or a
    field override, passing a positional or unknown field override, or relying on a struct
    field that has no explicit `= default` value (in either `..StructName` or
    `..StructName(..., ..default)`) is a compile-time error.
]

== Built-In Parameterized Types & Polymorphism #status("Core v1")

#rule("items.generics.none")[
  Neolang intentionally does *not* support user-defined generic functions, structs, or
  enums. Eliminating user-level monomorphization guarantees predictable millisecond-scale
  compilation and avoids code bloat.
]

#rule("items.generics.builtins")[
  Type parameterization `[T]` is restricted to the compiler's built-in generic types:
  `[T]`, `Vec[T]`, `Box[T]`, `Table[T]`, `Map[K, V]`, `Option[T]`, `Result[T, E]`, `Handle[T]`,
  `RowId[T]`, `Mask[N]`, `Soa[T, N]`, `Cursor[T]`, `Ptr[T]`, `Task[T]`, `Atomic[T]`,
  `Shared[T]`, `RingTx[T]`, `RingRx[T]`, `TripleWriter[C]`, `TripleReader[C]`, `Gpu[T]`, `GpuRw[T]`,
  `GpuSlice[T]`, `GpuSliceRw[T]`, and `GpuBuffer[T]` (with `RingBuffer[T](cap)` and
  `TripleBuffer[C]()` as built-in pair constructors). Common polymorphic operations
  (`min`, `max`, `clamp`, `splat`, slice `.fill`, `.copy_from`, `.split_at`, and table
  column reductions) are provided as compiler built-in intrinsics.
]

#rule("items.generics.replacements")[
  User-defined polymorphism is expressed through zero-monomorphization language
  constructs:
  - *Data-oriented polymorphism:* Structural `view` parameters over `table` columns
    (Chapter 7), compiled once into a single machine-code body.
  - *Closed polymorphism:* Tagged `enum` types with exhaustive `match` dispatch.
  - *Structural introspection:* Static `fields_of` unrolling and $O(1)$ reflection
    intrinsics (Chapter 9).
]

== Lifecycle Hooks (`@drop`, `@with`) #status("Core v1")

#rule("items.hooks.drop")[
  Annotating a `struct` with `@drop(fn_name)` attaches `fn_name` (which MUST have
  signature `fn(mut x: T)`) as the type's destructor, invoked automatically in LIFO order
  when an owned `T` leaves scope without being moved (Chapter 6).
]

#rule("items.hooks.scope")[
  Annotating a function with `@with(fn_name)` requires calls to appear as a `with`
  container resource and attaches `fn_name` as its scope-exit hook in one of two forms:
  - *Receiver-based:* `T` is the entry function's first parameter type, and `fn_name` has
    signature `fn(mut x: T) -> R` or `fn(mut x: T, s: S) -> R`. On block exit, the compiler
    unconditionally invokes `fn_name(r)` (or `fn_name(r, state)` where `state` is the entry
    call's return value).
  - *Guard-returning:* `G` is the entry function's return type (or the unwrapped `Ok`/`Some`
    payload type when the call uses `?`), and `fn_name` has signature `fn(mut g: G) -> R`.
    Works for both zero-argument (`with objc_autoreleasepool():`) and parameterized
    (`with win_drop_lock(s) as g:`) guard constructors; on block exit, the compiler
    unconditionally invokes `fn_name(guard)`.
  When `with` is used in expression position and `R` is non-`void`, the `with` expression
  yields the value returned by `fn_name`; in statement position the return value is
  discarded.
]
