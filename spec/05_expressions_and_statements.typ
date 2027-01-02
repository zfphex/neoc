#import "template.typ": *

= Expressions, Statements, and Patterns

== Statements

#syntax[
```
Statement :
      Attribute* ( VarDeclStmt | AssignStmt | LoopStmt | ParallelLoopStmt | Expr NEWLINE )
    | MultiAssignStmt
    | StructDestructStmt
    | ReturnStmt
    | ParallelStmt
    | WithStmt
    | UnsafeStmt
    | ProfileStmt
    | DeferStmt
    | "break" NEWLINE
    | "continue" NEWLINE
```
]

=== Variable Bindings and Assignment #status("Core v1")

#syntax[
```
VarDeclStmt :
    "mut"? Identifier ( ":" Type )? "=" Expr NEWLINE

AssignStmt :
    LValue ( "=" | "+=" | "-=" | "*=" | "/=" | "%="
           | "+=%" | "-=%" | "*=%" | "+=|" | "-=|" | "*=|"
           | "&=" | "|=" | "^=" | "<<=" | ">>=" ) Expr NEWLINE

MultiAssignStmt :
      "_" "=" Expr NEWLINE
    | MultiTarget ( "," MultiTarget )+ "=" Expr ( "," Expr )* NEWLINE
    | "(" MultiTarget ( "," MultiTarget )+ ")" "=" Expr ( "," Expr )* NEWLINE

MultiTarget :
      "_"
    | "mut"? Identifier ( ":" Type )?

StructDestructStmt :
    ( Identifier "." )? Identifier "(" StructFieldTargetList? ")" "=" Expr NEWLINE

StructFieldTargetList :
      ".." ","?
    | StructFieldTarget ( "," StructFieldTarget )* ( "," ".." )? ","?

StructFieldTarget :
      "mut"? Identifier
    | Identifier ":" ( "_" | "mut"? Identifier )
```
]

#rule("stmt.var.immutable")[
  Local variable bindings are immutable by default (`x = 10`). Reassignment or in-place
  field/element mutation requires `mut` (`mut x = 10`).
]

#rule("stmt.var.shadowing")[
  Assigning to an undeclared identifier introduces a new immutable local binding in the
  current lexical scope. Assigning to an already declared `mut` binding updates it in
  place. Attempting to assign to an immutable binding is a compile-time error.
]

#rule("stmt.destruct.struct")[
  A struct destructuring statement `S(a, mut b, c: alias, d: _, ..) = expr` (or
  package-qualified `pkg.S(...) = expr`) consumes `expr` and binds its fields into new
  local variables in the current scope:
  - The named struct MUST resolve in the current file (or imported package) to the type
    of `expr`.
  - Each field target uses shorthand (`field` or `mut field`), explicit rename
    (`field: alias` or `field: mut alias`), or wildcard discard (`field: _`). Duplicate
    or unknown fields are compile-time errors.
  - All fields of the struct MUST be listed unless `..` is present. Any omitted or
    wildcard-discarded non-Copy fields are dropped immediately.
  - Destructuring a non-Copy struct moves `expr` as a whole (see `mem.own.affine`).
    Destructuring a struct annotated with `@drop(...)` is a compile-time error because
    its destructor requires all fields to remain intact.
]

=== `defer` Statements #status("Core v1")

#syntax[
```
DeferStmt :
    "defer" Expr NEWLINE
```
]

#rule("stmt.defer.lifo")[
  A `defer` statement schedules `Expr` to execute when the enclosing lexical block exits
  (whether by fallthrough, `return`, `break`, `continue`, or `?` / `or`). Multiple
  `defer` statements and `Drop` cleanups in the same block execute in unified LIFO
  (reverse declaration) order.
]

=== `with` Blocks #status("Core v1")

#syntax[
```
WithStmt :
    "with" ( WithItemList | "(" WithItemList ")" ) ":" NEWLINE
    INDENT Statement+ DEDENT

WithItemList :
    WithItem ( "," WithItem )* ","?

WithItem :
    "mut"? Expr ( "as" "mut"? Identifier )?
```
]

#rule("stmt.with.modes")[
  A `with` statement binds one or more resources in a single header (optionally wrapped in
  parentheses `with (a, b):` for multi-line formatting). A multi-item `with item1, item2:`
  block desugars strictly into nested `with` blocks (`with item1: with item2: ...`):
  - Items are acquired left-to-right, and an `as alias` introduced by an earlier item is
    in scope for subsequent items in the same `with` header.
  - Cleanup hooks (`@with(fn_name)`) and lexical borrows release in strict LIFO (reverse)
    order on block exit, including if acquiring a later item exits early (e.g., via
    `?` / `or`). Standard aliasing rules (`mem.borrow.aliasing`) apply across all
    items.

  Each `WithItem` lowers cleanly into one of two forms based on the syntactic and type
  form of `Expr`:
  1. *Lexical Borrow Block (place expression):* When `Expr` is a place (`x`, `a.b`,
     `slice[i]`), `with Expr:` establishes a shared borrow and `with mut Expr:` (or
     `with Expr as mut alias:`) establishes an exclusive borrow for the duration of the
     indented block. If `as alias` is present, `alias` names the borrowed place within the
     block.
  2. *Scoped Container / RAII Guard (call expression):* When `Expr` is a scoped container
     call (`Region.checkpoint()`, `RingTx.write_slice(...)`, `RingRx.read_slice(...)`,
     `TripleWriter.back()`, `TripleReader.front()`) or a call to a `@with` / `@with(fn_name)`
     function, entering the block evaluates `Expr` (binding its return value to `alias` if
     `as alias` is present), executes the body, and unconditionally invokes its scope-exit
     cleanup on block exit. `mut` (before `Expr` or after `as`) is permitted only when the
     scoped call yields a mutable resource (`mut [T]`, `RingTx.write_slice`, or
     `TripleWriter.back`).
  3. Any other expression in `with` is a compile-time error.

  A `with` block may also be used in expression position (e.g., `st = with ui.flow_right(): ...`):
  - If the outermost `with` item invokes a `@with(fn_name)` exit hook with a non-`void` return
    type `R`, the `with` expression evaluates to the value of type `R` returned by that
    exit hook on normal scope exit (and `never` if the body diverges).
  - Otherwise (lexical borrow blocks or `void` exit hooks), the `with` expression
    evaluates to the value of the final expression in its body (computed before cleanups
    and borrow releases run).
]

#rule("stmt.with.required")[
  A function annotated with `@with` or `@with(fn_name)` may only be called as the resource
  expression (or root of a `set`-builder method chain) of a `with` statement, or from inside
  another `@with` function. Calling it outside a `with` header is a compile-time error.
]

=== Loops #status("Core v1")

#syntax[
```
LoopStmt :
      "loop" ":" Block
    | "loop" Expr ":" Block
    | "simd"? "loop" LoopVar "in" Expr ( "where" Expr )? ":" Block

LoopVar :
      "_"
    | Identifier
    | LoopVarElem ( "," LoopVarElem )+
    | "(" LoopVarElem ( "," LoopVarElem )+ ","? ")"

LoopVarElem :
    "_" | Identifier
```
]

#rule("stmt.loop.unified")[
  Neolang uses a single `loop` keyword for all three loop forms:
  - *Infinite loop:* `loop:` repeats until exited by `break` or `return`.
  - *Condition loop:* `loop cond:` evaluates `cond: bool` before each iteration and exits
    when `false`.
  - *Iterator loop:* `loop var in expr (where cond)?:` iterates over ranges (`0..n`),
    fixed-size arrays (`[T, N]`), slices (`[T]`), `Vec[T]`, `str`/`String` `.lines()` and
    `.chars()`, `Mask[N].indices()`, table/view row ranges (`p.rows`,
    `p.rows[start..end]`), or compile-time reflection iterators (`fields_of(t)`).
    Tuple elements support multi-variable destructuring
    (`loop a, b in ...:` or `loop (a, b) in ...:`), and `_` discards unused loop
    variables. Prefixing with `simd` (`simd loop`) requires guaranteed 128-bit SIMD
    vectorization over straight-line element-wise arithmetic and emits a compile-time error
    if the loop cannot vectorize.
]

== Expressions

=== Operator Precedence

From highest to lowest precedence:

#table(
  columns: (auto, 1fr, auto),
  inset: 5pt,
  stroke: 0.5pt + luma(210),
  [*Level*], [*Operators*], [*Associativity*],
  [1], [Postfix: `f(...)`, `x.f`, `x[i]`, `x?`, `x as T`, `x as% T`, `x as| T`], [Left],
  [2], [Unary prefix: `-x`, `!x`, `~x`], [Right],
  [3], [Multiplicative: `*`, `/`, `%`, `*%`, `*|`], [Left],
  [4], [Additive: `+`, `-`, `+%`, `-%`, `+|`, `-|`], [Left],
  [5], [Bitwise shift: `<<`, `>>`], [Left],
  [6], [Bitwise AND: `&`], [Left],
  [7], [Bitwise XOR: `^`], [Left],
  [8], [Bitwise OR: `|`], [Left],
  [9], [Range: `..`], [Non-assoc],
  [10], [Comparison / pattern test: `==`, `!=`, `<`, `<=`, `>`, `>=`, `is`], [Left],
  [11], [Logical AND: `&&`], [Left],
  [12], [Logical OR: `||`], [Left],
  [13], [Fallback / unwrap: `or`, `or:`], [Left],
)

#rule("expr.eval.order")[
  Sub-expressions and function arguments are evaluated strictly left-to-right. Logical
  `&&` and `||` short-circuit (the right operand is not evaluated if the left operand
  determines the result). Out-of-bounds slice, array, `Vec`, `str`, `Table`, and `view`
  indexing (including negative signed indices), integer division or modulo by zero, and
  signed `MIN / -1` or `MIN % -1` overflow trap cleanly (guaranteeing memory safety in
  both `sandbox` and `native` profiles).
  - *Local non-zero narrowing:* After a dominating guard `if x == 0: return / continue / break`,
    inside the `then` branch of `if x != 0:`, or after `assert(x != 0)` (until `x` is
    reassigned), the compiler records `x` as statically non-zero in $O(1)$. Dividing or
    taking modulo by a statically non-zero unsigned integer emits no zero-divisor trap, and
    `loop _ in 0..x:` omits its empty-range entry branch.
  - *SSA range, known-bits & provenance narrowing:* In the single-pass dominator-tree
    optimizer, each SSA value lazily tracks unsigned/signed intervals, a known-zero bitmask,
    and up to two length/offset provenance bounds. Facts are seeded from branch guards
    (`if i < s.len():`, `if i >= s.len(): return`, `loop i < s.len():`), dominating runtime
    checks, `@requires(...)` / `@ensures(...)` value contracts, loop monotonic upper bounds
    (including binary-search midpoint updates `lo + (hi - lo) / 2` and `min`/`select`
    chains), bitmasks (`x & (N - 1)`), logical shifts, `ctz`/`clz`/`popcnt`, and integer
    casts (`SExt`, `ZExt`, `Trunc`). Structural metadata loads (slice `len`/`ptr`, `Vec.len`,
    `Table.count`) are treated as invariant across element stores. Any runtime bounds check,
    overflow trap, or call-site contract check statically implied by these facts is elided
    in $O(1)$ per instruction; `@requires(no_checks)` verifies that none survive.
]

#rule("expr.lowering.idioms")[
  Target-specific scalar instruction idioms are selected deterministically during single-pass
  codegen without exposing ISA-specific math builtins in the surface language:
  - *Widening 32×32→64 multiply and multiply-add:* `(a as u64) * (b as u64)` (where `a, b: u32`)
    lowers to `umull` on AArch64 (and 64-bit `imul` without overflow trap on x86-64);
    `(a as u64) * (b as u64) + (c as u64)` lowers to `umaddl` on AArch64.
  - *Paired division and remainder:* Adjacent `q = a / b` and `r = a % b` with identical
    operands lower to `udiv` + `msub` on AArch64 and a single `div`/`idiv` on x86-64.
  - *Scaled-index addressing:* Loads and stores at `base + (idx << k)` (where `1 << k`
    matches the element byte size) fuse into `ldr`/`str [base, idx, lsl #k]` on AArch64 and
    SIB addressing `[base + idx*scale]` on x86-64.
  - *Range & known-bits check elision:* Unsigned/signed ranges, known-zero bitmasks
    (`x & (N - 1)`, logical right shifts, `ctz`/`clz`/`popcnt`, `aligned(ptr, K)`),
    widening/narrowing casts, and length provenance fold provably-safe bounds, shift-width,
    and overflow traps statically (e.g., eliding shift-width traps on `1 << (x & 63)`,
    bounds checks on masked array indices, and `s.chunk_assert[K](i)` checks covered by
    `@requires(i + K <= s.len())`).
  - *Direct `.rodata` byte tables & dense `match` LUTs:* Immutable 1-byte-aligned `const`
    arrays (`[u8, N]`/`[i8, N]`) address `.rodata` directly without stack copies, and dense
    integer `match` expressions returning compile-time integer constants lower to `.rodata`
    lookup tables.
]

#rule("expr.arith.overflow")[
  Integer arithmetic overflow is never undefined behavior and has explicit semantics on
  all integer scalars (`i8`..`i64`, `u8`..`u64`), distinct integer newtypes, and integer
  `@simd` structs:
  - *Default arithmetic (`+`, `-`, `*`, unary `-`, `<<`, `>>`):* On integer scalars and
    distinct integer newtypes, traps cleanly on integer overflow (or shift count
    `>= bit_width`) whenever overflow checks are enabled (the default for all builds and
    mandatory in the `sandbox` profile). When overflow checks are disabled in `native`
    builds (`--overflow-checks=off`), default arithmetic wraps in two's-complement and
    shifts mask the shift count to `bit_width - 1`. On integer `@simd` structs and inside
    `simd loop`, default arithmetic wraps in two's-complement for direct hardware vector
    throughput.
  - *Wrapping arithmetic (`+%`, `-%`, `*%`, and `+=%`, `-=%`, `*=%`):* Always wraps modulo
    $2^N$ in two's-complement across all profiles and build modes, and never traps.
  - *Saturating arithmetic (`+|`, `-|`, `*|`, and `+=|`, `-=|`, `*=|`):* Always clamps
    results to the target type's `[MIN, MAX]` range across all profiles and build modes,
    and never traps.
]

#rule("expr.bit.intrinsics")[
  Built-in integer bit-scan and population-count intrinsics operate on any integer scalar
  (`i8`..`i64`, `u8`..`u64`) or distinct integer newtype and return `u32` with deterministic,
  trap-free semantics on all inputs (including `0`):
  - `ctz(x) -> u32`: Counts trailing zero bits; returns the operand's bit width (`8`, `16`,
    `32`, or `64`) when `x == 0`. Lowers to `rbit`+`clz` on AArch64 and branchless
    `bsf`+`cmovne` on x86-64.
  - `clz(x) -> u32`: Counts leading zero bits; returns the operand's bit width when `x == 0`.
    Lowers to `clz` on AArch64 and branchless `bsr`+`cmovne`+`xor` on x86-64.
  - `popcnt(x) -> u32`: Counts the number of set (`1`) bits in the operand's width (zero-extending
    sub-32-bit types). Lowers to NEON `cnt.8b`+`addv` on AArch64 and `popcnt` on x86-64.
]

#rule("expr.reinterpret")[
  `reinterpret[T](x)` reinterprets the bit pattern of `x` as type `T` without numeric
  conversion, preserving signed zeros and NaN payloads. Both source and target types must
  be numeric scalars, numeric `@simd` types, or `asm` vector values of equal byte size;
  booleans, pointers, and arbitrary aggregates are rejected. Scalar bitcasts lower to
  register moves (`fmov` on AArch64, `movd`/`movq` on x86-64); 128-bit `@simd` and `asm`
  vector bitcasts (such as `reinterpret[i32x4](v)` and `reinterpret[f32x4](bits)`) stay in
  vector registers with zero stack spills; inside `simd loop`, reinterpreting between
  packed 32-bit values and `[i16|u16, 2]` or `[i8|u8, 4]` lanes lowers to zero-cost vector
  bitcasts.
]

#rule("expr.simd.ops")[
  SIMD value methods and explicit casts lower deterministically to hardware vector
  instructions with no raw register intrinsics:
  - *Parallel byte lookup (`lut.lookup(idx)`):* Indexes a 16-byte `@simd` `u8`/`i8` array
    by a 16-byte `@simd` `u8` array without trapping on out-of-range lanes (keeping `[]`
    strictly for bounds-checked scalar indexing). Lanes with `idx < 16` return
    `lut[idx]`; lanes with `idx >= 16` deterministically return `0` on all targets. On
    AArch64 this lowers to a single `tbl` instruction; on x86-64 it lowers to
    `paddusb(idx, 0x70)` + `pshufb` (eliding `paddusb` when `idx` is statically bounded
    to `< 16`, such as `x & 0x0F` or `x >> 4`). A 32-byte lookup lowers to a fixed
    two-register `tbl` sequence on NEON and `vperm2i128` + `vpshufb` on AVX2.
  - *Cross-vector sliding window (`prev.slide(curr, k)`):* Extracts $N$ contiguous lanes
    starting at compile-time constant lane offset `k` (`0 <= k <= N`) across `prev`
    followed by `curr`, lowering to vector byte permutes (`tbl`/`pshufb`) + `or` on
    16-byte vectors.
  - *Constant lane shuffle (`v.shuffle(i0, i1, ...)`):* Rearranges an $N$-lane `@simd`
    value using $N$ compile-time constant integer indices in `0..N`, lowering to a single
    hardware byte-permute instruction (`tbl` on AArch64, `pshufb` on x86-64) for all
    16-byte `@simd` types.
  - *Explicit casts (`as`, `as%`, `as|`):* Element-wise casts between `@simd` types of
    matching lane count (and between integer/float scalars) use `as` for explicit
    widening, truncating narrowing, or int/float conversion, `as%` for explicit wrapping
    narrowing, and `as|` for explicit saturating narrowing (clamping to the target lane's
    `[MIN, MAX]`).
  - *Lane select (`mask.select(a, b)`):* Given `mask: Mask[N]` and two $N$-lane `@simd`
    values `a` and `b` of the same type, selects lanes from `a` where `mask` is set and
    `b` otherwise, lowering to `vblendv`/`blendv` on x86-64 and `bsl` on AArch64.
  - *Hardware value methods:* `a.fma(b, c)` (guaranteed FMA `vfmadd`/`fmadd`), `a.dot(b)`
    (deterministic dot product), `a.avg(b)` (overflow-free vectorized rounding average
    `(a + b + 1) >> 1`), and `x.rcp_approx()` / `x.rsqrt_approx()` (vectorized reciprocal
    and reciprocal square-root).
  - *Streaming stores:* `v.stream_store(mut_slice)` emits non-temporal stores bypassing
    cache (`movntdq` on x86-64, `stnp` on AArch64), and `simd_stream_fence()` emits the
    matching store-ordering fence (`sfence` on x86-64, `dmb st` on AArch64).
]

=== `if`, `is`, `select`, and `match` Expressions #status("Core v1")

#syntax[
```
IfExpr :
    "if" Expr ":" Block
    ( "else" ( IfExpr | ":" Block ) )?

IsExpr :
    Expr "is" Pattern

MatchExpr :
    "match" Expr ":" NEWLINE
    ( INDENT MatchArm+ DEDENT )?

MatchArm :
    Pattern ( "if" Expr )? ":" ( Stmt NEWLINE | Block )

UnsafeExpr :
    "unsafe" ":" Block
```
]

#rule("expr.control.value")[
  `if`, `match`, and `unsafe:` MAY be used in expression position. `:` always introduces
  a block on the next line (`if cond:`, `else:`, `unsafe:`, `or:`), which MAY be empty
  (evaluating to `void`, with no `pass` keyword required); inline `if`, `else:`,
  `unsafe:`, and `or:` on the same line are not supported. For inline value selection, use
  the built-in `select(cond, a, b)` intrinsic (which also lowers to vector blend inside
  `simd loop`). Single-line `match` arms accept any single-line statement (expression,
  assignment, `return`, `break`, or `continue`). When used as an expression, every branch
  MUST evaluate to a compatible type (or diverge via `return`, `break`, `continue`), and
  the final expression of each branch is its yielded value.
]

#rule("expr.is.pattern")[
  `expr is Pattern` evaluates to `bool` and tests whether `expr` matches `Pattern`. Any
  bindings introduced by `Pattern` remain in scope across the right-hand side of `&&`,
  inside the `then` block of an enclosing `if` condition, and inside the body of an
  enclosing `loop cond:` condition. The four built-in `Option`/`Result` constructors
  `Some`, `None`, `Ok`, and `Err` MAY be written bare in both expressions and patterns;
  all other enum variants remain explicitly qualified (`EnumName.Variant`).
]

=== Error Propagation (`?`, `or`) #status("Core v1")

#syntax[
```
ErrorExpr :
      Expr "?"
    | Expr "or" ( DivergeStmt | Expr | ":" Block )

DivergeStmt :
      "break"
    | "continue"
    | "return" ( Expr ( "," Expr )* )?
```
]

#rule("expr.error.propagate")[
  Given an expression `e` of type `Result[T, E]` or `Option[T]`:
  - *Direct propagation (`e?`):*
    - When `e: Result[T, E]` in a function returning `Result[U, E]`, evaluates to `v: T` on
      `Ok(v)`, or runs all active `defer`, `Drop`, and `@with` cleanups in
      LIFO order and returns `Err(err)` on `Err(err)`.
    - When `e: Option[T]` in a function returning `Option[U]`, evaluates to `v: T` on
      `Some(v)`, or runs LIFO cleanups and returns `None` on `None`.
  - *Fallback & diverging `or`:*
    - `e or fallback` evaluates to `v: T` on `Ok(v)` / `Some(v)` without evaluating
      `fallback` (short-circuiting), and evaluates and yields `fallback: T` on `Err(_)` /
      `None`.
    - `e or return ...`, `e or break`, and `e or continue` execute the diverging
      statement on `Err(_)` / `None` (running all active LIFO cleanups in exited scopes),
      also serving for error conversion and `Option` $->$ `Result` bridging
      (`e or return Err(my_err)`).
    - `e or:` followed by an indented `Block` yields a fallback value of type `T` or
      diverges via `return`, `break`, or `continue`.
  - Any mismatched operand/return-type combination (such as bare `opt?` in a
    `Result`-returning function) is a compile-time error.
]

== Patterns

#syntax[
```
Pattern :
      "_"
    | "-"? IntLiteral ( ".." "-"? IntLiteral )?
    | ByteLiteral ( ".." ByteLiteral )?
    | StringLiteral
    | BoolLiteral
    | Identifier
    | Identifier "." Identifier ( "(" PatternList? ")" )?
    | Identifier "(" PatternList? ")"
    | Pattern ( "|" Pattern )+
```
]

#rule("pat.exhaustiveness")[
  `match` expressions on `enum`, `Option[T]`, `Result[T, E]`, and `bool` values MUST cover
  all variants/values or include a wildcard `_` arm. Guarded arms (`pat if cond:`) do not
  contribute to exhaustiveness coverage. Or-patterns (`A | B`) and match guards
  (`pat if cond:`) are supported.
]
