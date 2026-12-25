#import "template.typ": *

= Reflection, Profiling, and Interoperability

== Reflection #status("Core v1")

Neolang provides zero-overhead compile-time reflection backed directly by the compiler's
`TypeMeta` index:

=== Compile-Time $O(1)$ Intrinsics

#rule("refl.comptime")[
  The following intrinsics evaluate to compile-time constants with zero runtime overhead
  (available both as free functions and via UFCS on values):
  - `type_name(T) -> str`, `size_of(T) -> u64`, `align_of(T) -> u64`, `type_id(T) -> u32`
  - Structs: `field_count(T)`, `field_name(T, idx)`, `field_offset(T, idx)`
  - Enums & Flags: `variant_count(T)`, `variant_name(T, idx)`, `variant_value(T, idx)`
  - Tables: `column_count(T)`, `column_name(T, idx)`
  - SIMD: `simd_lanes(T) -> u32`, `simd_registers(T) -> u32` (exact hardware vector
    register count on the active target: `ceil(size_of(T) / TARGET_SIMD_BYTES)`), and
    compile-time target constant `TARGET_SIMD_BYTES: u32` (`16`, `32`, or `64`).
]

=== Static Field Unrolling (`fields_of`)

#rule("refl.unroll")[
  `loop field in fields_of(val):` (or `fields_of(Type)`) is statically unrolled during
  code generation with zero runtime metadata lookup and zero AST duplication, exposing
  `field.name`, `field.offset`, and (for value targets) `field.value`.
]

== Built-In Profiling #status("Core v1")

#syntax[
```
ProfileAttr :
    "@profile" ( "(" StringLiteral ")" )? NEWLINE

ProfileStmt :
    "profile" StringLiteral ":" NEWLINE
    INDENT Statement+ DEDENT
```
]

#rule("prof.block")[
  Profiling is supported at both function and block granularity:
  - `@profile` (or `@profile("tag")`) on a `fn` automatically
    records hardware cycle timestamps on entry and across all exit paths (using the
    function name if no tag is given).
  - A `profile "tag":` block records entry and exit timestamps around an arbitrary
    statement block.
  When compiled without profiling enabled, both `@profile` and `profile` blocks compile
  to zero instructions.
]

#rule("prof.intrinsics")[
  Hardware timing intrinsics `clock_cycles()`, `clock_nanos()`, `clock_seconds() -> f64`,
  `clock_frequency()`, and `timer_overhead()` expose calibrated sub-nanosecond counters
  directly.
]

== Built-In I/O, Debug, and Math Intrinsics #status("Core v1")

#rule("builtins.io")[
  Neolang provides built-in formatted output, variadic string building, template
  formatting, and inline debugging:
  - `fmt(args...) -> String` concatenates displayable arguments back-to-back with no
    inserted spaces into a newly allocated owned `String` (e.g.
    `fmt(bar, ".", beat)` or `fmt("Loaded ", path, " in ", ms.f(2), "ms")`).
  - Inline formatting modifiers are recognized directly on arguments to `fmt`, `print`,
    and `write` with zero extra allocations: `.f(n)` (float precision, `0..=99`),
    `.pad(n)` (zero-padded integer width, `1..=99`), `.hex()` / `.HEX()` (lowercase and
    uppercase hexadecimal integers), `.bin()` (binary integers), and `.dbg()` (structural
    debug output for any type).
  - `print(...)` writes to stdout followed by a newline; `write(...)` writes without a
    newline. Multi-argument calls print space-separated values or substitute into a
    leading `%` template string.
  - `format(template, args...) -> String` formats a `%` template into a newly allocated
    owned `String`. `s.push_fmt(template, args...)` appends formatted output into an
    existing `mut String` in place, and `arena.format(template, args...) -> str from arena`
    formats directly into a `Region` without heap allocation. Template specifiers follow
    the ordered grammar `%[<|>][width][.digits][x|X|b|?]` (plus `%%` / `\%` for a literal
    `%`); a `.` not followed by digits is preserved as literal text (so `"%.%"` and
    `"%.history"` keep their literal dot).
  - `debug(expr)` (also callable via UFCS as `expr.debug()`) prints `[file:line:col]` and
    a structural representation of `expr` (supporting primitives, `str`, `String`,
    structs, enums, and slices) to stderr, and returns `expr` unchanged.
]

#rule("builtins.math")[
  Hardware-accelerated math intrinsics are built in and callable either as free functions
  or via UFCS (`x.cos()`, `x.clamp(0.0, 1.0)`):
  - Transcendental & rounding intrinsics: `sin`, `cos`, `tan`, `asin`, `acos`, `atan`,
    `atan2`, `sqrt`, `pow`, `exp`, `log`, `log10`, `floor`, `ceil`, `round`, `trunc`, and
    multi-return `sincos(x) -> (T, T)` (preserving `f32 -> f32` or `f64 -> f64`).
  - Polymorphic numeric intrinsics: `min`, `max`, `abs`, `clamp`, `fma`, `lerp`, and `sign`.
  - Bit-scan & popcount intrinsics (`expr.bit.intrinsics`): `ctz`, `clz`, and `popcnt`
    (callable as `ctz(x)` or `x.ctz()`).
]

#rule("builtins.as_bytes")[
  `as_bytes(val) -> [u8]` (also callable via UFCS as `val.as_bytes()`, `slice.as_bytes()`,
  and `string.as_bytes()`) returns a zero-copy read-only `[u8]` byte view of any POD value
  (primitives, payloadless enums, `flags`, distinct wrappers over POD types, fixed-size
  `[T, N]` arrays of POD, and structs whose fields are all POD and have no `@drop`), or of
  any slice `[T]` of a POD element type, or of the UTF-8 contents of a `str` or `String`:
  - Calling `as_bytes` on a composite containing heap handles, pointers, slices, `str`, or `@drop`
    is a compile-time error.
  - Because the returned `[u8]` slice is read-only and bounds-checked, `as_bytes` is memory-safe
    and permitted in both `native` and `sandbox` profiles without `unsafe:`.
]

== Built-In Testing and Assertions (`@test`, `assert`) #status("Core v1")

#syntax[
```
TestAttr :
    "@test" ( "(" StringLiteral ")" )? NEWLINE
```
]

#rule("test.attr")[
  Annotating a top-level zero-parameter function (`fn()` or `fn() -> Result[void, E]`)
  with `@test` (or `@test("display name")`) registers it as a unit test:
  - In normal (non-test) builds, `@test` functions are skipped during Pass 1.5 and emit
    zero code into the output binary.
  - Under `neoc test`, Pass 1 collects all `@test` functions, Pass 1.5 compiles them in
    parallel, and the built-in runner executes them in-process via the JIT, reporting
    pass/fail status, failure diagnostics, and elapsed time.
]

#rule("test.assert")[
  Neolang provides a single smart built-in `assert(expr, msg...)` intrinsic (plus
  compile-time `static_assert`) that requires no macros and reuses the compiler's source
  spans and structural debug formatting (`%?`):
  - `assert(expr, msg...)` evaluates `expr: bool` with standard strict semantics (including
    strict IEEE-754 float equality). When the top-level expression is a binary comparison
    (`==`, `!=`, `<`, `<=`, `>`, `>=`), the compiler evaluates `lhs` and `rhs` once in
    left-to-right order and, on the cold failure path only, prints `[file:line:col]`, the
    source expression, any optional trailing message formatted with `%` template syntax,
    and both operand values—rendering a structural field or element diff for structs,
    enums, and slices (and numeric delta for scalar comparisons). For non-comparison
    boolean expressions, failure prints `[file:line:col]`, the source expression, and the
    optional message.
  - `static_assert(cond, "msg"?)` — compile-time assertion evaluated against constant
    expressions and $O(1)$ reflection intrinsics (`size_of`, `align_of`, `field_offset`,
    `column_count`, `simd_lanes`, `simd_registers`, `TARGET_SIMD_BYTES`); aborts
    compilation with the optional message if `cond` is `false`.
  Inside a `@test` function, a failed runtime assertion aborts only the active test and
  reports a structured failure to the runner without terminating the test process; outside
  `@test`, it prints the diagnostic to stderr and traps cleanly.
]

== Compilation Profiles (`sandbox` vs. `native`) & FFI #status("Core v1")

Neolang supports both *fully memory-safe sandboxed applications* (e.g., untrusted code
running inside a future browser platform) and *native desktop/host applications*
interoperating with Rust or C libraries through two compiler profiles.

=== Compilation Profiles

#rule("ffi.profiles")[
  Every compilation targets one of two profiles:
  - *`sandbox` profile:* Guarantees complete memory safety. `extern:`, `unsafe:`, and
    `Ptr[T]` are *rejected at compile time*. Programs interact with the outside world
    exclusively through safe host packages (`use host.window`, `use host.http`).
  - *`native` profile:* Permits `extern:` declarations, `unsafe:` blocks, and `Ptr[T]`
    pointers strictly for calling platform C-ABI / Rust `extern "C"` functions and
    wrapping them in safe `@drop` types.
]

=== Foreign Function Declarations (`extern:`)

#syntax[
```
ExternDecl :
    "extern" ":" NEWLINE
    INDENT ExternFn+ DEDENT

ExternFn :
    "fn" Identifier "(" ParamList? ")" ( "->" Type )? NEWLINE

UnsafeStmt :
    "unsafe" ":" NEWLINE
    INDENT Statement+ DEDENT
```
]

#rule("ffi.extern.abi")[
  Because Neolang targets 64-bit x86-64 and AArch64 exclusively, `extern:` always uses
  the target platform's standard C ABI (SysV / Win64 on x86-64, AAPCS64 on AArch64).
  Parameters and return types in `extern:` declarations MUST be C-ABI-compatible:
  primitives, `@repr(c)` structs, `[T, N]` arrays of C-ABI types, distinct `type` wrappers
  over C-ABI types, `extern fn(...)` function pointers, or `Ptr[T]` / `Ptr[void]`.
]

#rule("ffi.ptr.quarantine")[
  `Ptr[T]` (and opaque `Ptr[void]`) is an 8-byte raw pointer available *only* in the
  `native` profile for crossing FFI boundaries:
  - Raw pointer dereferencing, indexing, and bulk pointer fill/copy methods are NOT
    supported (use `kernel` + `asm <target>.<name>` with `Cursor[T]`, or `RowId[T]`, for safe,
    zero-overhead memory kernels). Forward pointer offsetting is available inside `unsafe:`
    blocks via `ptr.add(count: u64) -> Ptr[T]` (advancing by `count * sizeof(T)` bytes;
    rejected on `Ptr[void]`) and `ptr.byte_add(bytes: u64) -> Ptr[T]` (advancing by `bytes`
    bytes for any `T`, including `Ptr[void]`).
  - Invoking any `extern:` function, obtaining a raw pointer via `slice.as_ptr()` /
    `str.as_ptr()`, offsetting a raw pointer via `ptr.add(...)` / `ptr.byte_add(...)`,
    bridging a raw FFI buffer into a lexically scoped, bounds-checked
    slice via `slice_from_raw_parts(ptr: Ptr[T], len: u64) -> [T]` /
    `slice_from_raw_parts_mut(ptr: Ptr[T], len: u64) -> mut [T]`, or allocating
    uninitialized `Copy` storage via the target-typed `uninit()` intrinsic MUST occur
    inside an indented `unsafe:` block. `uninit()` is restricted to `Copy` types (rejected
    on affine or `@drop` types) and emits no zero-initialization writes for stack
    aggregates.
  - Idiomatic native libraries quarantine all `extern:` and `unsafe:` code inside a small
    wrapper module exposing safe `@drop` structs and bounded slices so application and UI
    code remains 100% safe and portable to the `sandbox` profile.
]

=== Standard File & Environment Module (`std/file.neo`)

#rule("std.file")[
  The standard `file` module (`use file`, `--profile=native`, backed by `neort`) provides a
  minimal, safe file and environment API with all `extern:` and `unsafe:` calls quarantined
  inside the module:
  - *Types:* `FileError` (`NotFound`, `PermissionDenied`, `InvalidUtf8`, `Io`), `FileMode`
    (`Read`, `Write`, `Append`), and `File` (a `@drop(file_close)` RAII handle that closes
    deterministically on scope exit).
  - *Handle operations:* `file_open(path: str, mode: FileMode) -> Result[File, FileError]`,
    `file_size(f: File) -> Result[u64, FileError]`, `file_read(mut f: File, mut buf: mut [u8]) -> Result[u64, FileError]`,
    `file_write(mut f: File, data: [u8]) -> Result[u64, FileError]`, and idempotent
    `file_close(mut f: File)`.
  - *One-shot helpers & environment:* `read_bytes(path: str) -> Result[Vec[u8], FileError]`
    (single-allocation read via `Vec.resize`), `read_string(path: str) -> Result[String, FileError]`
    (zero-copy UTF-8 validation via `String.from_utf8`), `write_bytes(path: str, data: [u8]) -> Result[u64, FileError]`,
    `write_string(path: str, text: str) -> Result[u64, FileError]`, `file_exists(path: str) -> bool`,
    and `env_var(name: str) -> Option[String]`, plus CLI argument accessors
    `arg_count() -> i64` and `arg(idx: i64) -> Option[String]`.
]

=== Standard String Helpers (`std/str.neo`)

#rule("std.str")[
  The standard `str` module (`use str`, pure safe Neolang, available in both `sandbox` and
  `native` profiles) provides zero-allocation string helpers and `enum ParseError: i32`
  (`Empty`, `Invalid`, `Overflow`):
  - `split_once(s: str, sep: str) -> Option[(str, str)] from s`: splits `s` on the first
    occurrence of `sep`, returning `Option.None` if `sep` is empty or not found.
  - `parse_i32(s: str) -> Result[i32, ParseError]` and
    `parse_f32(s: str) -> Result[f32, ParseError]`: strict decimal number parsing (rejecting
    empty input, trailing characters, and `i32` overflow).
]

=== Compiler Codegen Inspector (`neoc inspect`, `neoc asm`, `neoc audit`)

#rule("tooling.inspect")[
  `neoc inspect <file.neo>` compiles a module in-memory for any supported target
  (`--target aarch64`, `aarch64-neon`, `x86_64`, `x86_64-sse`, `x86_64-avx2`, or
  `x86_64-avx512`) and reports per-function code size, register usage, stack frame bytes,
  spill counts, emitted safety/trap tags (`bounds`, `overflow`, `drop`, `simd_tail`),
  static check elisions (`RowId`, `NonZero`, `<len`), and `Block[T, N]` lowering widths,
  with optional `--fn=NAME`, `--layout=TYPE`, and `--regs` flags. Annotated disassembly is
  emitted via `neoc asm <file.neo>`, and whole-file codegen ranking via
  `neoc audit <file.neo> [--sort=...] [--top=N]`.
]
