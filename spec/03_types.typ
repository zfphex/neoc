#import "template.typ": *

= Type System

Neolang is statically and nominally typed (with structural projection exclusively for
`view` parameters). Every type has a statically known size and alignment recorded in a
flat `TypeMeta` table.

#syntax[
```
Type :
      Identifier
    | Identifier "." Identifier
    | Identifier "[" TypeList "]"
    | "[" Type "]"
    | "mut" "[" Type "]"
    | "[" Type "," ArrayLen "]"
    | "(" Type ( "," Type )+ ","? ")"
    | "extern"? "fn" "(" FnParamTypeList? ")" ( "->" ReturnType )?

FnParamTypeList :
    FnParamType ( "," FnParamType )* ","?

FnParamType :
    ( "own" | "mut" )? Type

ArrayLen :
    IntLiteral | Identifier

TypeList :
    Type ( "," Type )* ","?
```
]

== Primitive Types #status("Core v1")

#table(
  columns: (auto, auto, auto, 1fr),
  inset: 5pt,
  stroke: 0.5pt + luma(210),
  [*Type*], [*Size*], [*Align*], [*Description*],
  [`void`], [0], [1], [Unit / absence of return value.],
  [`bool`], [1], [1], [Boolean (`0` = `false`, `1` = `true`).],
  [`i8`, `i16`, `i32`, `i64`], [1, 2, 4, 8], [1, 2, 4, 8], [Two's-complement signed integers.],
  [`u8`, `u16`, `u32`, `u64`], [1, 2, 4, 8], [1, 2, 4, 8], [Unsigned integers.],
  [`f32`, `f64`], [4, 8], [4, 8], [IEEE-754 single and double precision floats.],
  [`str`], [16], [8], [Immutable UTF-8 string slice `{ ptr: *u8, len: u64 }`.],
)

#rule("types.prim.widening")[
  Lossless numeric widening (e.g., `i8 -> i16 -> i32 -> i64`, `u8 -> u16 -> u32 -> u64`,
  `f32 -> f64`) MAY occur implicitly where unambiguous; narrowing or signed/unsigned
  conversions MUST use an explicit `expr as TargetType` cast.
]

#rule("types.prim.targets")[
  Neolang targets 64-bit x86-64 and AArch64 architectures. Accordingly, `str` and `[T]`
  use 64-bit lengths (`u64`) for native pointer arithmetic and exact Rust FFI layout
  compatibility, whereas `Table` row counts and `Handle[T]` fields use `u32` for dense
  8-byte register packing and SIMD lane density.
]

== Structs, `@repr(c)`, and `@simd` Structs #status("Core v1")

#syntax[
```
StructDecl :
    Attribute*
    "struct" Identifier ":" NEWLINE
    INDENT StructField+ DEDENT

StructField :
    Attribute* Identifier ":" Type ( "=" Expr )? NEWLINE
```
]

#rule("types.struct.layout")[
  A `struct` is a nominal product type. Fields MAY declare compile-time default
  expressions.
  - *Default layout:* The compiler MAY reorder fields (typically by descending alignment)
    to minimize internal padding. Field offsets are computed during Pass 1 and remain
    queryable via `field_offset(T, i)`, but default structs MUST NOT be assumed to match
    C struct layout.
  - *C-compatible layout (`@repr(c)`):* A struct annotated with `@repr(c)` is laid out in
    exact declaration order with standard C natural alignment and tail padding, matching
    C and Rust `#[repr(C)]` types across FFI boundaries.
]

#rule("types.struct.construct")[
  A struct value is constructed using positional arguments `T(e1, e2)`, named arguments
  `T(a: e1, b: e2)`, default-fill syntax `T(..default)` / `T(a: e1, ..default)`, or
  struct update syntax `T(..base, a: e1)`.
  - *Default-fill (`..default`):* `..default` is contextual default-fill syntax (never
    resolving to a local variable named `default`) and MUST appear *last* when combined
    with named arguments. Any omitted field MUST have a default value or be
    zero-initialized under `..default`.
  - *Struct update (`..base`):* `..base` MUST appear *first*, followed by one or more
    named field overrides (`T(..base, x: 10)`), where `base` has the exact same struct
    type `T`. Mixing positional arguments with `..base`, specifying more than one `..`
    spread, or repeating a field name is a compile-time error.
  - *Ownership under `..base`:* For `Copy` structs, omitted fields are copied from `base`
    (borrowing `base` immutably). For affine (non-`Copy`) structs, explicit field override
    expressions are evaluated before omitted fields are moved out of `base` and overridden
    fields of `base` are dropped, invalidating `base`.
]

#rule("types.struct.simd")[
  A struct annotated with `@simd` MUST consist of 2, 3, or 4 homogeneous numeric scalar
  fields (any of `f32`, `f64`, `i8`..`i64`, `u8`..`u64`). `@simd` structs unify CPU
  SIMD and GPU vector math under a single nominal type mechanism:
  - *Layout & ABI:* Fields are stored in declaration order with no reordering. 2-lane and
    4-lane `@simd` structs have natural power-of-two vector size and alignment
    (`size = align = N * size_of(T)`, capped at 16-byte alignment, e.g., `f32x2` is
    8/8, `f32x4` is 16/16, `Rgba8` of four `u8`s is 4/4). 3-lane `@simd` structs use
    tight memory layout (`size = 3 * size_of(T)`, `align = align_of(T)`, matching Vulkan
    `scalarBlockLayout` and compact vertex buffers) and are loaded/passed in hardware
    vector registers with lane 3 undefined. Values are passed and returned directly in
    hardware vector registers (`XMM0`–`XMM15` on x86-64, `D0`–`D31` / `Q0`–`Q31` on
    AArch64) and lower natively to SPIR-V `OpTypeVector` and MSL vectors in `@gpu` code.
  - *Construction:* Supports standard positional/named struct construction `T(e1, ...)`,
    scalar splat `T(scalar)` (broadcasting `scalar` to all lanes), and sub-vector
    concatenation from smaller `@simd` structs of the same lane type (e.g.,
    `Vec4(pos, 1.0)` or `Vec4(xy, zw)`).
  - *Operators:* Supports component-wise `+`, `-`, `*`, `/` between two values of the
    same `@simd` type, commutative scalar broadcast `+`, `-`, `*`, `/` with the lane's
    scalar type, and constant-time `==` and `!=` returning `bool`. Integer `@simd` structs
    additionally support component-wise `%`, bitwise (`&`, `|`, `^`, `~`, `<<`, `>>`),
    wrapping (`+%`, `-%`, `*%`), and saturating (`+|`, `-|`, `*|`) operators.
  - *Lane access:* Supports direct scalar field reads and in-place lane mutation
    (`v.x = 45.0`).
  - *Mask extraction:* The built-in `simd_movemask(v) -> u32` extracts the sign bit (MSB)
    of each lane of any `@simd` struct into bits `0..N` of a `u32` bitmask (with unused
    padding lanes on 2- or 3-lane structs masked to `0`), lowering to `movmskps` /
    `movmskpd` / `pmovmskb` on x86-64 and a register-only NEON/SWAR sequence on AArch64.
]

#rule("types.struct.swizzle")[
  Same-arity swizzle syntax is opt-in via the `@swizzle` attribute (typically written
  comma-separated as `@simd, swizzle`):
  - `@swizzle` MUST be combined with `@simd`, and every field of the struct MUST have a
    single-ASCII-letter name (e.g., `x`, `y`, `z`, `w` or `r`, `g`, `b`, `a`).
  - *Same-arity read swizzles:* A member access whose identifier consists of exactly $N$
    field letters from an $N$-lane `@simd, swizzle` struct (e.g., `c.bgra`, `c.rrrr` on a
    4-lane `Color`, or `v.yx` on a 2-lane `Vec2`) performs a hardware vector shuffle and
    always yields the struct's own nominal type (`Self`). Sub-vector extractions of a
    different arity are not swizzles—convert explicitly to a target struct or provide a
    type-qualified method (e.g., `fn Color.rgb(c: Color) -> Rgb`).
  - *Same-arity write swizzles:* Assigning a value of `Self` to a same-arity swizzle on a
    `mut` binding (e.g., `c.bgra = other`) mutates those lanes in place; repeating a lane
    in a write swizzle (e.g., `c.rrrr = other`) is a compile-time error.
  - *No silent collisions:* Declaring a type-qualified method `fn T.name` whose `name`
    matches a valid same-arity swizzle on a `@swizzle` struct is a compile-time error.
]

#rule("types.struct.op")[
  A `struct` MAY explicitly bind operators via one or more `@op(symbol, fn_name)`
  attributes on its declaration (just like `@drop(fn_name)`), keeping all operator
  bindings visible on the type itself with zero traits or orphan rules:
  ```python
  @op(*, Mat4.mul_vec), op(*, Mat4.mul_mat)
  struct Mat4:
      cols: [Vec4, 4]
  ```
  - Supported binary `symbol`s are `+`, `-`, `*`, `/`, `%`, `+%`, `-%`, `*%`, `+|`, `-|`,
    `*|`, `&`, `|`, `^`, `<<`, `>>`, `==`, `!=`, `<`, `<=`, `>`, and `>=`; supported unary
    `symbol`s are `-` and `~`.
  - For a binary operator, `fn_name` MUST accept `(Self, Rhs) -> Ret` (by value or
    immutable borrow); for a unary operator, `fn_name` MUST accept `(Self) -> Ret`.
  - During Pass 1, each `@op` registers `(Self, symbol, Rhs) -> fn_name` in `TypeMeta`.
    Multiple `@op` bindings for the same `symbol` are permitted when their `Rhs` types
    differ (e.g., `Mat4 * Vec4` and `Mat4 * Mat4`); duplicate `(Self, symbol, Rhs)`
    entries are a compile-time error.
  - Compound assignments (`+=`, `-=`, etc.) lower to `lhs = lhs op rhs` when `Ret == Self`.
]

== Enums (Tagged Unions) #status("Core v1")

#syntax[
```
EnumDecl :
    "enum" Identifier ( ":" Type )? ":" NEWLINE
    INDENT EnumVariant+ DEDENT

EnumVariant :
    Identifier ( "(" TypeList ")" | "=" Expr )? NEWLINE
```
]

#rule("types.enum.repr")[
  An `enum` is a nominal sum type (tagged union). Each variant is accessed via qualified
  syntax `EnumName.Variant` (or `EnumName.Variant(args...)`).
  - *Implicit-tag enums:* Omit all `= Expr` discriminants (the compiler assigns internal
    sequential tags `0, 1, 2, ...`). Payload-carrying variants store the tag followed by
    the maximum aligned payload size.
  - *Explicit-discriminant enums:* A fieldless enum MAY declare an optional underlying
    integer type (`enum KeyCode: u16:`, defaulting to `i32`). If any variant specifies
    `= Expr`, *every* variant in that enum MUST specify its value explicitly; silent
    C-style auto-incrementing is a compile-time error.
]

#rule("types.enum.cast")[
  - *Enum to integer (`e as T`):* Permitted *only* on fieldless explicit-discriminant
    enums. Casting an implicit-tag or payload-carrying enum to an integer is a
    compile-time error.
  - *Integer to enum:* Raw integer-to-enum casts (`x as EnumName`) are forbidden.
    Explicit-discriminant enums automatically provide a checked constructor
    `EnumName.from_int(val) -> Option[EnumName]`, returning `Option.None` if `val` does
    not match any variant.
]

#rule("types.enum.builtin")[
  The standard library / compiler provides built-in generic enums `Option[T]`
  (`Option.Some(T)`, `Option.None`) and `Result[T, E]` (`Result.Ok(T)`, `Result.Err(E)`).
]

== Flags (Typed Bitmasks) #status("Core v1")

#syntax[
```
FlagsDecl :
    "flags" Identifier ( ":" Type )? ":" NEWLINE
    INDENT FlagVariant+ DEDENT

FlagVariant :
    Identifier ( "=" Expr )? NEWLINE
```
]

#rule("types.flags.values")[
  A `flags` declaration defines a strongly typed bitmask backed by an unsigned or signed
  integer type (defaulting to `i32` if omitted).
  - Variants without an explicit `= Expr` are assigned sequential powers of two
    (`1 << 0`, `1 << 1`, `1 << 2`, ...).
  - Variants with `= Expr` are evaluated at compile time and MAY reference earlier
    variants via bitwise operators (`|`, `&`, `^`, `~`, `<<`, `>>`).
]

#rule("types.flags.typing")[
  `flags` types are strictly typed:
  - Bitwise operators `|`, `&`, `^`, and `~` on values of `FlagsType` yield `FlagsType`.
  - Implicit coercion between a `flags` type and its underlying integer is forbidden.
  - Extracting the raw integer representation requires an explicit cast (`f as u16`) or
    `.bits()`. Testing membership supports `(f & FlagsType.Mask) != 0` or `f.has(FlagsType.Mask)`.
]

== Fixed-Size Arrays (`[T, N]`) #status("Core v1")

#syntax[
```
ArrayType :
    "[" Type "," ArrayLen "]"

ArrayLen :
    IntLiteral | Identifier

ArrayLiteral :
    "[" ( Expr ( "," Expr )* ","? )? "]"
```
]

#rule("types.array.layout")[
  A fixed-size array `[T, N]` is an inline contiguous sequence of `N` elements of type `T`,
  where `N` is a non-negative integer literal or `const` identifier (compile-time
  arithmetic expressions are intentionally disallowed in type signatures).
  - *Layout:* Alignment equals `align_of(T)` and size equals `size_of(T) * N`, with zero
    heap allocation and zero monomorphization (`TypeMeta` records `(elem_type, len)`).
  - *ABI & GPU compatibility:* `[T, N]` lays out identically to C `T[N]` inside `@repr(c)`
    structs and GPU buffers.
  - *Ownership:* `[T, N]` is `Copy` if and only if `T` is `Copy`; arrays of affine types
    follow affine ownership and drop elements on scope exit.
]

#rule("types.array.ops")[
  - *Construction:* `[e1, e2, ...]` constructs an array from explicit elements. The
    built-in `splat(val)` intrinsic constructs a filled array of a `Copy` value, inferring
    the element type and length from the expected `[T, N]` target type.
  - *Indexing & length:* `a[i]` reads or (for `mut a`) mutates element `i` with bounds
    checking against `N`. `a.len` (or `a.len()`) yields `N` as `u64`.
  - *Slice coercion:* `a.as_slice()` borrows `[T, N]` as a lexically scoped `[T]` (or
    `mut [T]` for `mut a`). Fixed-size arrays also implicitly borrow as `[T]` (or `mut [T]`)
    when passed to a slice parameter, and support sub-slicing `a[start..end]`.
  - *Iteration & equality:* `loop x in a:` iterates over elements `0..N` in order. Values
    of the same `[T, N]` type support element-wise `==` and `!=` when `T` supports
    equality.
]

== Distinct Newtypes (`type`) #status("Core v1")

#syntax[
```
DistinctTypeDecl :
    "type" Identifier "=" Type NEWLINE
```
]

#rule("types.distinct.decl")[
  A `type Name = UnderlyingType` declaration defines a zero-cost distinct nominal wrapper
  type with the exact size, alignment, ABI representation, and `Copy`/affine semantics of
  `UnderlyingType`, recorded directly in Pass 1 `TypeMeta` with no generics or runtime
  overhead.
]

#rule("types.distinct.typing")[
  Distinct newtypes enforce strict nominal separation (e.g., preventing accidental mixing
  of `WidgetId` and `LayerId` both backed by `u32`):
  - *No implicit coercion:* A distinct type MUST NOT implicitly convert to or from its
    underlying type or any other distinct type.
  - *Explicit construction & unwrapping:* Values are constructed via `Name(expr)` (which
    supports contextual literal typing, e.g., `WidgetId(0)` or `Px(10.0)`) or explicit cast
    `expr as Name`, and unwrapped via explicit cast `val as UnderlyingType`.
  - *Same-type operations:* Values of the same distinct type support `==` and `!=`, and
    when backed by a numeric type support `<`, `<=`, `>`, `>=`, arithmetic (`+`, `-`, `*`,
    `/`, `%`, unary `-`), compound assignment (`+=`, `-=`, `*=`, `/=`), and (for integer
    backing types) wrapping/saturating arithmetic (`+%`, `-%`, `*%`, `+|`, `-|`, `*|` and
    their compound forms) and bitwise operators (`&`, `|`, `^`, `~`, `<<`, `>>`), yielding
    the same distinct type.
  - *Composition:* Distinct types support type-qualified methods (`fn Name.method(...)`)
    and UFCS, and MAY be used in `struct` fields, `@repr(c)` structs, `Table[T]` columns,
    `Map[K, V]` keys, `[T, N]`, and `Option[T]`.
]

== Slices #status("Core v1")

#syntax[
```
SliceType :
    "[" Type "]"
```
]

#rule("types.slice.repr")[
  A slice `[T]` is a non-owning fat pointer `{ ptr: *T, len: u64 }` (16 bytes, passed and
  returned in two 64-bit registers) referencing a contiguous sequence of elements of
  type `T`.
]

#rule("types.slice.ops")[
  - Sub-slicing `s[start..end]` produces a new `[T]` by pointer offset and length
    subtraction without allocation, with bounds checks.
  - `s.split_at(idx)` partitions a `mut [T]` into two provably disjoint mutable slices
    `(mut [T], mut [T])` safe for concurrent use in `parallel:` blocks.
  - Table columns, fixed-size arrays `[T, N]`, and `Vec[T]` borrow as `[T]` via
    `.as_slice()` and as `mut [T]` via `.as_mut_slice()` (requiring a `mut` binding; on
    table columns this acquires a read or write borrow on that column's access bit).
  - Inside an `unsafe:` block, `.get_unchecked(idx)` reads an element and `.set_unchecked(idx, val)`
    writes an element (requiring `mut [T]` or a `mut Vec[T]`) without a runtime bounds check.
]

#rule("types.slice.scope")[
  Slices (`[T]` and non-literal `str`) are *lexically scoped non-owning borrows* bound to
  the lifetime of their backing storage (an array, `Vec[T]`, `String`, table column, or
  `Region`):
  - A borrowed slice CANNOT escape the lexical scope of its owner and CANNOT be stored in
    a `struct`, `table`, global, or detached task (use `Handle[T]`, indices, or owned
    containers such as `String` and `Vec[T]` for persistent storage). String literals have
    static storage duration and MAY be used anywhere a `str` is expected.
  - While a `[T]` or `str` slice is live, its backing storage is immutably borrowed (and
    structural mutations such as `reserve`, `resize`, `spawn`, `destroy`, `push`, or `clear` are
    compile errors). While a `mut [T]` slice is live, its backing storage is exclusively
    borrowed.
  - Any function returning a slice (or composite containing slices, such as `Option[str]`,
    `Result[[T], E]`, or a tuple of slices) MUST declare its memory origin(s) via
    `-> ReturnType from param_name` or `-> ReturnType from (p1, p2, ...)`, binding the
    returned slice's lexical scope to the shortest enclosing lexical scope among the
    caller's corresponding arguments (see Chapter 6).
]

== Built-In Containers (`String`, `Vec[T]`, `Table[T]`, `Map[K, V]`) #status("Core v1")

#rule("types.string")[
  `String` is a compiler built-in, owned, growable, valid UTF-8 byte buffer
  `{ ptr: *u8, len: u64, cap: u64 }` (24 bytes, layout-compatible with `Vec[u8]` and Rust's
  `String`). Unlike non-owning `str` slices, `String` MAY be stored in `struct` fields,
  `Vec[String]`, and `Map[K, V]` keys or values.
  - *Ownership:* `String` follows affine ownership and frees its backing buffer
    automatically on scope exit (`Drop`).
  - *Construction & conversion:* `String()` (empty), `String.with_capacity(cap)`,
    `String.from(s: str)` (clones a `str` slice), `String.from_utf8(own bytes: Vec[u8]) ->
    Result[String, Utf8Error]`, and `s.into_bytes() -> Vec[u8]` (zero-copy ownership
    transfer).
  - *Mutation:* `s.push_str(text: str)`, `s.push_fmt(template, args...)`, `s.reserve(n)`,
    and `s.clear()` mutate the buffer in place while preserving UTF-8 validity.
  - *Borrowing:* `String` borrows as a lexically scoped `str` via `.as_str()` (and
    implicitly borrows as `str` when passed to a `str` parameter) and as `[u8]` via
    `.as_bytes()`. Mutating a `String` while a `str` or `[u8]` borrow is live is a
    compile-time error.
  - *Comparison & line iteration:* `str` and `String` support bytewise lexicographical
    comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`) and zero-copy line iteration via
    `loop line in s.lines():` (yielding `str` slices with trailing `\r` stripped).
]

#rule("types.vec")[
  `Vec[T]` is a compiler built-in, owned, growable contiguous Array-of-Structures (AoS)
  buffer `{ ptr: *T, len: u64, cap: u64 }` (24 bytes). It is intended for single-column
  dynamic buffers (such as pixel buffers `Vec[u32]`, byte buffers `Vec[u8]`, or handle
  queues `Vec[Handle[T]]`) where SoA layout is unnecessary.
  - `Vec[T]` follows affine ownership and frees its backing buffer automatically on scope
    exit (`Drop`).
  - `Vec[T]` supports `push(val)`, `pop() -> Option[T]`, `len() -> u64`, `clear()`,
    `reserve(cap: u64)`, `resize(len: u64, val: T)` (which extends with copies of `val` or
    truncates to `len`), and `sort_by(cmp: fn(T, T) -> bool)` (in-place sort using a
    non-null comparator function pointer).
  - `Vec[T]` borrows as a lexically scoped slice `[T]` via `.as_slice()` and as `mut [T]`
    via `.as_mut_slice()` (requiring a `mut` binding); mutating capacity or length (`push`,
    `pop`, `reserve`, `resize`, `sort_by`, `clear`) is a compile-time error while a slice
    borrow is live.
]

#rule("types.table")[
  `Table[T]` is a compiler built-in, owned, growable Structure-of-Arrays (SoA) container
  for any plain-old-data `struct T` with at most 64 flattened scalar fields. Every row is
  simply a value of type `T`; there is no separate `Row` wrapper type. Memory layout,
  SIMD padding, `view` projections, and generational `Handle[T]` operations are defined
  in Chapter 7.
]

#rule("types.map")[
  `Map[K, V]` is a compiler built-in, owned hash map for associative lookups (e.g., widget
  state caches, glyph atlases, asset tables).
  - Key type `K` MUST be a hashable POD type (integers, `bool`, `flags`, `Handle[T]`,
    `@simd` structs, or POD structs) or `String`.
  - `Map[String, V]` supports transparent lookup with borrowed `str` keys (e.g.,
    `m["panel"]` or `if v in m[key_slice]:`) without allocating a `String`.
  - `Map[K, V]` follows affine ownership and frees its storage automatically on scope
    exit (`Drop`). Lookup returns `Option[V]` (or a scoped borrow via `if v in m[k]:`).
]

== Function Pointers (`fn(...)`) #status("Core v1")

#syntax[
```
FnType :
    "extern"? "fn" "(" FnParamTypeList? ")" ( "->" ReturnType )?

FnParamTypeList :
    FnParamType ( "," FnParamType )* ","?

FnParamType :
    ( "own" | "mut" )? Type
```
]

#rule("types.fnptr.repr")[
  A function pointer type `fn(P1, P2, ...) -> Ret` (omitting `-> Ret` for `void` return)
  represents a non-null, stateless 8-byte pointer (size 8, align 8) to a top-level function.
  - *Structural typing:* Two function pointer types are identical if and only if their ABI
    (Neolang vs. `extern`), parameter count, per-parameter passing modes (`borrow`, `mut`,
    `own`), parameter types, and return type match exactly. Distinct nominal callback types
    are defined via `type Name = fn(...)`.
  - *Non-null & `Copy`:* Function pointers are `Copy`, support `==` and `!=`, and MAY be
    stored in `struct` fields, `Vec[T]`, `Map[K, V]`, `[T, N]`, `Option[T]`, and passed to
    `spawn` or `Channel[T]`. Nullable function pointers are represented as `Option[fn(...)]`.
  - *Obtaining & calling:* Referring to a top-level function (`f`, `pkg.f`, or `Type.method`)
    in expression position without an immediate `(` yields its function pointer value.
    Invoking a function-pointer-typed expression uses standard call syntax `cb(args...)` and
    enforces the same borrow/aliasing/move rules as a direct call.
]

#rule("types.fnptr.restrictions")[
  To preserve 1.5-pass compilation, memory safety, and zero-overhead SIMD/GPU lowering:
  - Taking a function pointer to a function with `set` parameters, an `@inline` function,
    or a function returning a `from`-tracked borrow is a compile-time error.
  - Function pointer types CANNOT declare `from` return origins.
  - Calling a function pointer inside a `simd loop` or `@gpu` function is a compile-time error.
  - Function pointers are NOT permitted in `as_bytes` (preventing address disclosure in
    `sandbox` builds) and CANNOT be cast to or from integers in safe code.
  - `extern fn(...) -> Ret` is restricted to the `native` profile, accepts only C-ABI-compatible
    parameter and return types, is valid in `@repr(c)` structs and `extern:` signatures, and
    requires an `unsafe:` block to call. Plain `fn(...) -> Ret` is memory-safe in both
    `sandbox` and `native` profiles.
]

== Views and Handles

Structural column projections (`view`) and generational handles (`Handle[T]`) are
first-class types defined normatively in Chapter 7.
