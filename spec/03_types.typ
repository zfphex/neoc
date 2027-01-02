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
    TypeArg ( "," TypeArg )* ","?

TypeArg :
    Type | IntLiteral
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
  [`u8`, `u16`, `u32`, `u64`], [1, 2, 4, 8], [1, 2, 4, 8], [Unsigned integers (`u8` also provides `.to_ascii_lower() -> u8` and `.to_ascii_upper() -> u8`).],
  [`f32`, `f64`], [4, 8], [4, 8], [IEEE-754 single and double precision floats.],
  [`char`], [4], [4], [Unicode scalar value (`0x0000`..`0xD7FF`, `0xE000`..`0x10FFFF`); supports `char.from_u32(v: u32) -> Option[char]` and `.len_utf8() -> u64`.],
  [`str`], [16], [8], [Immutable UTF-8 string slice `{ ptr: *u8, len: u64 }`.],
)

#rule("types.prim.widening")[
  Lossless numeric widening (e.g., `i8 -> i16 -> i32 -> i64`, `u8 -> u16 -> u32 -> u64`,
  `f32 -> f64`) MAY occur implicitly where unambiguous; narrowing or signed/unsigned
  conversions MUST use an explicit `expr as TargetType` cast.
]

#rule("types.prim.infer")[
  Within a function body, unsuffixed numeric literals and unannotated bindings initialized
  from them carry a deferred numeric inference variable rather than committing immediately
  to `i32` or `f64` (literals carrying an explicit suffix such as `0u32` or `0.0f32` have
  that concrete type immediately and opt out of inference). Each subsequent use intersects
  the variable's allowed numeric type set:
  - *Value flow:* Passing or assigning an inferred value to a concrete numeric target
    constrains it to that target or its lossless subtypes; receiving a concrete numeric
    operand (e.g., `v += x`, `v ^= mask`) constrains it to that operand or its lossless
    supertypes. Combining two inferred values unifies their allowed sets.
  - *Operator constraints:* Bitwise, shift, remainder, wrapping/saturating arithmetic,
    indexing, and bit-scan intrinsics (`ctz`, `clz`, `popcnt`) restrict the variable to
    integer types; float math intrinsics restrict it to `f32`/`f64`; `swap(a, b)` requires
    identical types.
  - *Conflicts:* Any operation that reduces the allowed set to empty (such as mixing signed
    and unsigned types, applying bitwise operations to a float literal, or narrowing after
    widening to a wider type) is a compile-time error.
  - *Finalization:* At type-forming boundaries (composite construction such as `Option`,
    `Result`, `Box`, `Ptr`, `[T]`, `Vec`, tuples, fixed arrays, `as_bytes`, `reinterpret`,
    `heap_alloc`, compile-time reflection, and `simd loop` exit) and at function end, any
    unresolved inference variable materializes to the constraining target's width when
    valid, the narrowest valid type if otherwise constrained, or the default (`i32`, `i64`
    for out-of-range integer literals, or `f64` for float literals) if unconstrained.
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
    ( INDENT StructField+ DEDENT )?

StructField :
    Attribute* Identifier ":" Type ( "=" Expr )? NEWLINE
```
]

#rule("types.struct.layout")[
  A `struct` is a nominal product type. A `struct` MAY have zero fields (a bare
  `struct Name:` with no indented body). Fields MAY declare compile-time default
  expressions.
  - *Default layout:* The compiler MAY reorder fields (typically by descending alignment)
    to minimize internal padding. Field offsets are computed during Pass 1 and remain
    queryable via `field_offset(T, i)`, but default structs MUST NOT be assumed to match
    C struct layout.
  - *C-compatible layout (`@repr(c)`):* A struct annotated with `@repr(c)` is laid out in
    exact declaration order with standard C natural alignment and tail padding, matching
    C and Rust `#[repr(C)]` types across FFI boundaries.
  - *Packed layout (`@repr(packed)`):* A struct annotated with `@repr(packed)` is laid out
    in exact declaration order with 1-byte field alignment and zero internal or tail
    padding (for hardware descriptors such as `GDTR`/`IDTR`, ACPI tables, and wire headers).
  - *Explicit alignment (`@align(N)`):* A struct annotated with `@align(N)` (power-of-two
    byte alignment `N <= 1048576`) raises the struct's alignment to at least `N` and rounds
    its total size up to a multiple of `N` (e.g., `@align(4096)` for hardware page tables).
  - *Cache-line isolation (`@cache_align`):* On a `struct`, raises alignment to the target
    cache-line size (`64` bytes on `x86_64`, `128` bytes on `aarch64`) and rounds `size_of`
    up to a multiple of that cache line. On a struct field, aligns the field's start offset
    to the target cache line and rounds the following field offset up to the next cache
    line so neither preceding nor following fields can share its cache line (invalid on
    fields of `@repr(packed)` structs).
]

#rule("types.struct.construct")[
  A struct value is constructed using positional arguments `T(e1, e2)`, named arguments
  `T(a: e1, b: e2)`, default-fill syntax `T(..default)` / `T(a: e1, ..default)`, or
  struct update syntax `T(..base, a: e1)`.
  - *Default-fill (`..default`):* `..default` is contextual default-fill syntax (never
    resolving to a local variable named `default`) and MUST appear *last* when combined
    with named arguments. Any omitted field MUST have a default value or be
    zero-initialized under `..default`. Types with non-zero invariants or runtime handles
    (`Table`, `Map`, `Region`, `Shared`, `Task`, `RingTx`, `RingRx`, `TripleWriter`,
    `TripleReader`, and `fn(...)` function pointers, or aggregates containing them without
    explicit defaults) CANNOT be zero-initialized under `..default`.
  - *Struct update (`..base`):* `..base` MUST appear *first*, followed by one or more
    named field overrides (`T(..base, x: 10)`), where `base` has the exact same struct
    type `T`. Mixing positional arguments with `..base`, specifying more than one `..`
    spread, or repeating a field name is a compile-time error.
  - *Ownership under `..base`:* For `Copy` structs, or non-`Copy` structs without `@drop`
    when every omitted field is `Copy`, omitted fields are copied from `base` (borrowing
    `base` immutably without consuming it). Otherwise, explicit field override expressions
    are evaluated before omitted fields are moved out of `base` and overridden fields of
    `base` are dropped, invalidating `base`.
]

#rule("types.struct.simd")[
  `@simd` applies to two declaration forms: homogeneous numeric `struct`s (2, 3, or any
  power-of-two lane count up to 64 bytes total) and distinct fixed-size array newtypes
  (`@simd type Name = [Scalar, N]` where `Scalar` is one of `f32`, `f64`, `i8`..`i64`,
  `u8`..`u64`, `N` is a power of two >= 2, and `N * size_of(Scalar) <= 64`). `@simd`
  types unify CPU SIMD and GPU vector math under nominal domain types:
  - *Layout & ABI:* Fields are stored in declaration order with no reordering. Power-of-two
    `@simd` types have `size = N * size_of(T)` and `align = min(size, 16)` (keeping stack
    frames 16-byte aligned with zero-penalty unaligned vector loads/stores on wider types).
    3-lane `@simd` structs use tight memory layout (`size = 3 * size_of(T)`,
    `align = align_of(T)`, matching Vulkan `scalarBlockLayout` and compact vertex buffers)
    and are loaded/passed in hardware vector registers with lane 3 undefined.
  - *Deterministic register lowering:* A `@simd` type of $B$ bytes maps mechanically to
    $ceil(B / W)$ hardware vector registers, where $W$ is `TARGET_SIMD_BYTES` (`16` on
    AArch64 NEON and baseline x86-64 SSE, `32` on x86-64 AVX2, `64` on AVX-512). Operations
    on types wider than $W$ split across $ceil(B / W)$ registers in lockstep. Values up to
    32 bytes are passed and returned directly in hardware vector registers (`XMM`/`YMM` on
    x86-64, `D`/`Q` pairs on AArch64); 2-, 3-, and 4-lane `@simd` structs also lower
    natively to SPIR-V `OpTypeVector` and MSL vectors in `@gpu` code.
  - *Construction:* `@simd` structs support positional/named construction `T(e1, ...)`,
    scalar splat `T(scalar)`, and sub-vector concatenation from smaller `@simd` structs of
    the same lane type (e.g., `Vec4(pos, 1.0)` or `Vec4(xy, zw)`). `@simd` array newtypes
    support scalar splat `T(scalar)`, array literal construction `T([e0, e1, ...])`, and
    slice loading `T.load(slice)` / `val.store(mut_slice)` (bounds-checked once for `N`
    elements).
  - *Operators:* Supports lane-wise `+`, `-`, `*`, `/` between two values of the same
    `@simd` type and commutative scalar broadcast `+`, `-`, `*`, `/` with the lane's scalar
    type. Integer `@simd` types additionally support lane-wise `%`, bitwise (`&`, `|`, `^`,
    `~`, `<<`, `>>`), wrapping (`+%`, `-%`, `*%`), and saturating (`+|`, `-|`, `*|`)
    operators.
  - *Comparisons & masks:* Lane-wise `==`, `!=`, `<`, `<=`, `>`, `>=` (between two `@simd`
    values of the same type, or with a scalar broadcast) return `Mask[N]` (see
    `types.simd.mask`). To test whole-vector equality as a `bool`, write `(a == b).all()`
    or `(a != b).any()`.
  - *Lane access:* `@simd` structs support direct scalar field reads and in-place lane
    mutation (`v.x = 45.0`). `@simd` array newtypes support scalar lane reads/writes
    `v[i]` and structural SIMD shuffles (`expr.simd.ops`).
  - *Mask extraction:* The method `v.movemask() -> u32` extracts the sign bit (MSB)
    of each lane of any `@simd` value (up to 32 lanes) into bits `0..N` of a `u32` bitmask
    (with unused padding lanes on 2- or 3-lane structs masked to `0`), lowering to
    `movmskps` / `movmskpd` / `pmovmskb` on x86-64 and a register-only NEON/SWAR sequence
    on AArch64.
  - *Register representation & `asm` interoperability:* 128-bit `@simd` types (e.g.
    `std.math.f32x4`, `std.math.i32x4`, `@simd type U8x16 = [u8, 16]`) are first-class
    `V128` scalar register values in CPU IR—passed and returned directly in `XMM`/`Q`
    registers (including multi-return tuples up to 4 scalar elements) with zero `sret`
    stack slots, spilling to 16-byte stack slots only when register argument slots are
    exhausted—and interoperate directly with `asm` SIMD intrinsics (`neon.*`, `sse.*`)
    without casts. `@repr(c) @simd` structs crossing `extern:` / C-ABI boundaries still
    follow platform C-ABI aggregate classification.
]

#rule("types.simd.mask")[
  `Mask[N]` is a built-in value type representing an $N$-lane SIMD predicate mask
  (produced by lane-wise comparisons on an $N$-lane `@simd` value):
  - *Lane select:* `m.select(a, b)` performs a branchless hardware vector select
    (`vblendv` / `bsl`) between two `@simd` values of matching lane count $N$ (both `a`
    and `b` are always evaluated).
  - *Bitwise & reduction methods:* `Mask[N]` supports bitwise `&`, `|`, `^`, `~`, plus
    `m.bits() -> u32` (or `u64` for `N == 64`), `m.any() -> bool`, `m.all() -> bool`, and
    `m.count() -> u32` (lowering to `movmsk*`/`ptest`/`umaxv`/`popcnt`).
  - *Bit-scan iteration:* `loop lane in m.indices():` iterates over set lane indices
    (`u32`) in ascending order, lowering deterministically to `m.bits()`, `ctz`, and
    `bits &= bits - 1` with zero allocation.
  - *Compaction:* `v.compact(m) -> (Self, u32)` packs all active lanes of a `@simd` value
    to the front and returns the packed vector and active lane count (lowering to native
    compress instructions on AVX-512 and a fixed LUT + `pshufb`/`tbl` + `popcnt` sequence
    on SSE/AVX2/NEON).
]

#rule("types.simd.soa")[
  `Soa[T, N]` is a built-in stack/register-resident Structure-of-Arrays block of $N$
  elements of a POD struct `T` (where `T` has 2 to 4 homogeneous numeric scalar fields and
  $N$ is a power of two with `N * size_of(field) <= 64`), pairing with heap `Table[T]` the
  same way `[T, N]` pairs with `Vec[T]`:
  - *Deinterleaving load & interleaving store:* `Soa[T, N].load(slice)` loads $N$
    interleaved AoS structs from a `[T]` slice (or `[T, N]` array) into $K$ per-field
    vector registers (emitting `ld2`/`ld3`/`ld4` on AArch64 NEON and a fixed
    unpack/transpose sequence on x86-64). `block.store(mut_slice)` interleaves the lanes
    back to AoS memory (`st2`/`st3`/`st4` on NEON). Bounds are checked once for length `N`
    (statically elided for `[T, N]` or constant-length slices `s[i..i+N]` checked against
    `i + N <= s.len`).
  - *Channel access:* Accessing a field `block.f` yields a `@simd` vector of $N$ lanes of
    `f`'s scalar type, supporting all `@simd` operators, `mask.select(...)`, casts (`as`,
    `as%`, `as|`), and in-place mutation (`block.r = block.r *| gain_r`). Casting
    `block.f as MySimdArray` converts zero-cost to any `@simd` distinct array newtype with
    matching element type and lane count.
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
    Attribute*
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
    Attribute*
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
    checking against `N`. When `N` is a compile-time power of two and `i` is statically
    masked to `0..N` (e.g., `x & (N - 1)` or a `u8` index into `[T, 256]`), the runtime
    bounds check is statically elided in $O(1)$. `a.len` (or `a.len()`) yields `N` as `u64`.
  - *Slice coercion:* `a[..]` borrows `[T, N]` as a lexically scoped `[T]` (and
    `a.as_mut_slice()` borrows `mut a` as `mut [T]`). Fixed-size arrays also implicitly
    borrow as `[T]` (or `mut [T]`) when passed to a slice parameter or bound to a typed
    slice variable, and support sub-slicing `a[start..end]`, `a[..end]`, `a[start..]`, and
    `a[..]`.
  - *Iteration & equality:* `loop x in a:` iterates over elements `0..N` in order. Values
    of the same `[T, N]` type support element-wise `==` and `!=` when `T` supports
    equality.
]

== Distinct Newtypes (`type`) #status("Core v1")

#syntax[
```
DistinctTypeDecl :
    Attribute* "type" Identifier "=" Type NEWLINE
```
]

#rule("types.distinct.decl")[
  A `type Name = UnderlyingType` declaration defines a zero-cost distinct nominal wrapper
  type with the exact size, alignment, ABI representation, and `Copy`/affine semantics of
  `UnderlyingType`, recorded directly in Pass 1 `TypeMeta` with no generics or runtime
  overhead. When annotated with `@simd` over a fixed-size numeric array `[Scalar, N]`
  (power-of-two `N >= 2`, `N * size_of(Scalar) <= 64`), it defines a register-backed
  `@simd` vector type (`types.struct.simd`).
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
    backing types) remainder/wrapping/saturating arithmetic (`%=`, `+%`, `-%`, `*%`, `+|`,
    `-|`, `*|` and their compound forms) and bitwise operators (`&`, `|`, `^`, `~`, `<<`,
    `>>` and their compound forms `&=`, `|=`, `^=`, `<<=`, `>>=`), yielding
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
  type `T`. Empty slices (`[]`) and empty string literals (`""`) initialize `ptr` to a
  non-null dangling pointer aligned to `align_of(T)` (with `len = 0`), so `.as_ptr()` is
  always non-null and properly aligned.
]

#rule("types.slice.ops")[
  - Sub-slicing `s[start..end]`, `s[..end]`, `s[start..]`, and `s[..]` produces a new `[T]`
    by pointer offset and length subtraction without allocation, with bounds checks.
  - `s.split_at(idx)` partitions a slice `[T]` into `([T], [T])` or a `mut [T]` into two
    provably disjoint mutable slices `(mut [T], mut [T])` safe for concurrent use in
    `parallel:` blocks.
  - Built-in slice methods include `.len() -> u64`, `.index_of(val: T) -> Option[u64]`,
    `.contains(val: T) -> bool`, `.as_bytes() -> [u8]` (for POD `T`), `.as_ptr() -> Ptr[T]`,
    and on `mut [T]`: `.fill(val: T)`, `.copy_from(src: [T])`, `.as_mut_ptr() -> mut Ptr[T]`.
  - The empty array literal `[]` coerces directly to an empty `[T]` or `mut [T]` (with
    dangling `align_of(T)` pointer and `len = 0`) wherever the expected slice type is known
    (typed bindings, function arguments, and `return []`).
  - Table columns, fixed-size arrays `[T, N]`, and `Vec[T]` borrow as `[T]` via `[..]`
    (and `Vec[T]` / `[T, N]` also implicitly coerce to `[T]` at call sites, typed bindings,
    and `if`/`else` branches), and as `mut [T]` via `.as_mut_slice()` (requiring a `mut`
    binding; on table columns this acquires a read or write borrow on that column's access
    bit).
  - *Fixed-size chunk views:* For slices (`[T]`, `mut [T]`), `str`, `String`, `Vec[T]`, and
    fixed-size arrays (`[T, N]`) with `Copy` element type `T` (`u8` for `str`/`String`) and
    compile-time constant `K` in `1..=4096`:
    - `s.chunk[K](i) -> Option[[T, K]]` checks `i + K <= s.len()` once and returns
      `Some([T, K])` when in range or `None` otherwise; constant-index reads `c[0]`..`c[K - 1]`
      on the resulting array require zero bounds checks.
    - `s.chunk_assert[K](i) -> [T, K]` performs a single `i + K <= s.len()` bounds check
      (elided when statically proven, such as via `@requires(i + K <= s.len())` or a
      dominating guard) and traps if out of bounds.
  - *Block & strided block views:* For numeric scalar slices `[T]` / `mut [T]`, fixed-size
    arrays `[T, L]`, `Vec[T]`, and `Table`/`view` columns with valid compile-time block width
    `N` (integer literal or `const` identifier):
    - `s.blocks[N]()` / `s.blocks_mut[N]()` iterates over `s.len / N` contiguous `N`-element
      blocks with zero per-iteration bounds checks (ignoring any trailing `< N` elements).
    - `s.strided_blocks[N](off: u64, rows: u32, stride: u32)` and
      `s.strided_blocks_mut[N](off: u64, rows: u32, stride: u32)` perform a *single* upfront
      rectangle bounds check (`rows == 0 || off + (rows - 1) * stride + N <= s.len`), then
      yield `rows` non-overlapping `N`-element block cursors spaced by `stride` elements with
      zero bounds checks inside the loop.
    - `zip(a, b)` iterates two block views in lockstep for `min(a.rows, b.rows)` steps.
  - Inside an `unsafe:` block, `.get_unchecked(idx)` reads an element and `.set_unchecked(idx, val)`
    writes an element (requiring `mut [T]` or a `mut Vec[T]`) without a runtime bounds check.
]

== Verified Assembly Cursors (`Cursor[T]`) #status("Core v1")

#rule("types.cursor.repr")[
  Inside `asm <target>.<name>` functions (`data.asm-kernels`), calling `.cursor()` on a
  slice (`[T]` or `mut [T]`) creates a lexically scoped `Cursor[T]` (or `mut Cursor[T]`),
  represented as a 16-byte `(ptr, remaining)` pair promoted to two general-purpose registers:
  - `cur.remaining -> u64` returns the remaining element count.
  - `cur.advance(N)` advances the pointer by `N * size_of(T)` bytes and decrements
    `cur.remaining` by `N` (`N` must be a positive compile-time constant).
  - Every `asm` memory load/store intrinsic takes `(cur, byte_offset, ...)` and is statically
    verified at compile time against enclosing `loop cur.remaining >= N:` / `if cur.remaining >= N:`
    guards (`asm.safety`), requiring zero runtime bounds checks.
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

== Built-In Containers (`String`, `Vec[T]`, `Box[T]`, `Table[T]`, `Map[K, V]`) #status("Core v1")

#rule("types.string")[
  `String` is a compiler built-in, owned, growable, valid UTF-8 byte buffer
  `{ ptr: *u8, len: u64, cap: u64 }` (24 bytes, layout-compatible with `Vec[u8]` and Rust's
  `String`). Empty `String()` values initialize `ptr` to a non-null dangling pointer (`1`)
  with `len = 0, cap = 0`. Unlike non-owning `str` slices, `String` MAY be stored in `struct` fields,
  `Vec[String]`, and `Map[K, V]` keys or values.
  - *Ownership:* `String` follows affine ownership and frees its backing buffer
    automatically on scope exit (`Drop`).
  - *Construction & conversion:* `String()` (empty), `String.with_capacity(cap)`,
    `String.from(s: str)` (clones a `str` slice), `String.from_utf8(own bytes: Vec[u8]) ->
    Result[String, Utf8Error]`, `str.from_utf8(bytes: [u8]) -> Result[str, Utf8Error]`
    (zero-copy validated borrow from `bytes`), and `s.into_bytes() -> Vec[u8]` (zero-copy
    ownership transfer).
  - *Mutation:* `s.push(c: char)`, `s.pop() -> Option[char]`, `s.push_str(text: str)`,
    `s.push_fmt(template, args...)`, `s.truncate(new_len: u64)` (traps with `runtime.utf8`
    if `new_len < s.len()` and `new_len` is not a UTF-8 char boundary), `s.reserve(n)`, and
    `s.clear()` mutate the buffer in place while preserving UTF-8 validity. Raw-byte
    index mutation (`s[i] = b`) on `str` or `String` is a compile-time error. `std.str`
    also provides UTF-8 edit helpers: `s.remove_range(lo, hi)`,
    `s.replace_range(lo, hi, part) -> u64`, `s.insert_str(pos, part) -> u64`, and
    `s.insert_char(pos, c: char) -> u64`.
  - *Borrowing:* `String` borrows as a lexically scoped `str` via `.as_str()` (and
    implicitly borrows as `str` when passed to a `str` parameter) and as `[u8]` via
    `.as_bytes()`. Mutating a `String` while a `str` or `[u8]` borrow is live is a
    compile-time error.
  - *Inspection, comparison, & iteration:* `str` and `String` support `.len() -> u64`,
    `.is_empty() -> bool`, `.is_char_boundary(idx: u64) -> bool`, `.hash() -> u64`,
    `.cmp_ignore_ascii_case(other: str) -> i32`, `.eq_ignore_ascii_case(other: str) -> bool`,
    `.as_ptr() -> Ptr[u8]` (inside `unsafe:` in `native` profile), sub-slicing
    `s[lo..hi] -> str` (trapping with `runtime.utf8` if `lo` or `hi` is not a UTF-8 char
    boundary), bytewise lexicographical comparison (`==`, `!=`, `<`, `<=`, `>`, `>=`),
    Unicode scalar iteration via `loop ch in s.chars():` (yielding `char`), and zero-copy
    line iteration via `loop line in s.lines():` (yielding `str` slices with trailing `\r`
    stripped). `String` additionally exposes `.cap() -> u64`.
]

#rule("types.vec")[
  `Vec[T]` is a compiler built-in, owned, growable contiguous Array-of-Structures (AoS)
  buffer `{ ptr: *T, len: u64, cap: u64 }` (24 bytes). Empty `Vec[T]()` values initialize
  `ptr` to a non-null dangling pointer aligned to `align_of(T)` with `len = 0, cap = 0`
  (reallocation and deallocation are guarded on `cap > 0`). It is intended for single-column
  dynamic buffers (such as pixel buffers `Vec[u32]`, byte buffers `Vec[u8]`, or handle
  queues `Vec[Handle[T]]`) where SoA layout is unnecessary.
  - `Vec[T]` follows affine ownership and frees its backing buffer automatically on scope
    exit (`Drop`).
  - `Vec[T]` supports `push(val)`, `pop() -> Option[T]`, `insert(idx: u64, val: T)`,
    `remove(idx: u64) -> T`, `len() -> u64`, `index_of(val: T) -> Option[u64]`,
    `contains(val: T) -> bool`, `clear()`, `reserve(cap: u64)`, `resize(len: u64, val: T)`
    (which extends with copies of `val` or truncates to `len`), `extend(src: [T])`
    (for `Copy` types `T`, appending elements from a slice, array, `Vec[T]`, or `str` when
    `T` is `u8` in a single reserve + copy), `sort_by(cmp: fn(T, T) -> bool)`
    (in-place sort using a non-null comparator function pointer), `as_ptr() -> Ptr[T]`, and
    `as_mut_ptr() -> mut Ptr[T]`.
  - `Vec[T]` borrows as a lexically scoped slice `[T]` via `[..]` (or sub-slicing
    `v[a..b]`, `v[..b]`, `v[a..]`, and implicit coercion at call sites, typed bindings, and
    `if`/`else` branches) and as `mut [T]` via `.as_mut_slice()` (requiring a `mut` binding);
    mutating capacity or length (`push`, `pop`, `reserve`, `resize`, `extend`, `sort_by`, `clear`) is a
    compile-time error while a slice borrow is live.
]

#rule("types.box")[
  `Box[T]` is a compiler built-in, uniquely owned, single-value heap allocation (8 bytes,
  8-byte aligned, non-`Copy`, non-null). It is forbidden inside `@requires(no_alloc)`,
  `simd loop`, and `@gpu` functions:
  - *Construction:* `Box[T](val)` or type-inferred `Box(val)` allocates storage on the
    heap, moves `val` into it, and returns an owned `Box[T]`. (If a user-defined `struct Box`
    is in scope, bare `Box(...)` resolves to that struct.)
  - *Auto-deref:* Accessing fields (`b.field`) and built-in methods on `b: Box[T]`
    automatically dereferences the inner `T`; mutating fields (`b.field = v`) requires a
    `mut b: Box[T]` binding.
  - *Null-pointer niche:* `Option[Box[T]]` uses the null-pointer niche (8 bytes, `0` =
    `None`, non-zero = `Some(b)`), conditionally dropping the inner `T` and freeing memory
    only when `Some`.
  - *Destruction:* Dropping a `Box[T]` automatically drops the inner `T` (if non-`Copy`)
    and frees the heap allocation.
  - *Raw FFI handoff (`native` profile + `unsafe:`):* `b.as_ptr() -> Ptr[T]`,
    `b.as_mut_ptr() -> mut Ptr[T]` (requiring `mut b`),
    `b.into_raw() -> mut Ptr[T]` (consumes `b` without freeing), and
    `Box.from_raw(p: mut Ptr[T]) -> Box[T]` (reclaims ownership).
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
  state caches, glyph atlases, asset tables), backed by a cache-friendly Compact-Index +
  Dense SoA layout (open-addressed `u8` H2 control tags + `u32` dense slot indices indexing
  into contiguous dense key/value buffers and a contiguous string-key arena).
  - Key type `K` and value type `V` MUST each be a `Copy` type (integers, `bool`, `flags`,
    `Handle[T]`, `@simd` structs, POD structs) or `String`.
  - `Map[String, V]` supports transparent lookup, membership test, removal, and insertion
    with borrowed `str` keys (e.g., `m["panel"]`, `m.get(key_slice)`, `m.contains("panel")`)
    without allocating a `String`.
  - `Map[K, V]` follows affine ownership and frees its storage (including owned `String`
    values) automatically on scope exit (`Drop`).
  - Methods: `m.insert(k, v)`, `m.get(k)` / `m[k]` (returning `Option[V]` for `Copy` `V`,
    or `Option[str]` borrowed from `m` for `Map[K, String]`), `m.contains(k) -> bool`,
    `m.remove(k) -> bool`, and `m.len() -> u64`.
]

== Tuples #status("Core v1")

#rule("types.tuple")[
  A tuple type `(T1, T2, ...)` is an anonymous structural product type laid out in field
  order with natural alignment. A tuple is `Copy` if and only if all of its element types
  are `Copy`. Tuple elements are accessed by zero-based index (`t.0`, `t.1`) or via
  multi-assignment / loop destructuring (`(a, b) = t`).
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
    `spawn`. Nullable function pointers are represented as `Option[fn(...)]` (use
    `RingBuffer[Option[fn(...)]]` when sending function pointers through a ring buffer,
    since `RingBuffer[T]` requires zero-initializable `T`).
  - *Obtaining & calling:* Referring to a top-level function (`f`, `pkg.f`, or `Type.method`)
    in expression position without an immediate `(` yields its function pointer value.
    Invoking a function-pointer-typed expression uses standard call syntax `cb(args...)` and
    enforces the same borrow/aliasing/move rules as a direct call.
]

#rule("types.fnptr.restrictions")[
  To preserve 1.5-pass compilation, memory safety, and zero-overhead SIMD/GPU lowering:
  - Taking a function pointer to a function with `set` parameters, an `@inline` function,
    a function returning a `from`-tracked borrow, or a function with value preconditions
    (`@requires(...)` value contracts) is a compile-time error.
  - Function pointer types CANNOT declare `from` return origins.
  - Calling a function pointer inside a `simd loop` or `@gpu` function is a compile-time error.
  - Function pointers are NOT permitted in `as_bytes` (preventing address disclosure in
    `sandbox` builds) and CANNOT be cast to or from integers (even inside `unsafe:`). In
    the `native` profile inside an `unsafe:` block, a function pointer MAY be cast one-way
    to `Ptr[void]` (`cb as Ptr[void]`) for C FFI interop. `@interrupt`, `@naked`, and
    incompatible-`@arch` top-level function names cannot form callable `fn(...)` values,
    but their raw code address MAY likewise be cast via `f as Ptr[void]` inside `unsafe:`
    in `native` (e.g., to populate interrupt or descriptor tables).
  - `extern fn(...) -> Ret` is restricted to the `native` profile, accepts only C-ABI-compatible
    parameter and return types, is valid in `@repr(c)` structs and `extern:` signatures, and
    requires an `unsafe:` block to call. Plain `fn(...) -> Ret` is memory-safe in both
    `sandbox` and `native` profiles.
]

== Views and Handles

Structural column projections (`view`) and generational handles (`Handle[T]`) are
first-class types defined normatively in Chapter 7.
