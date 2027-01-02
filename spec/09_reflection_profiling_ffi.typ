#import "template.typ": *

= Reflection, Profiling, and Tooling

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
  `clock_unix_seconds() -> i64`, `clock_utc_offset() -> i64`, `clock_frequency()`, and
  `timer_overhead()` expose calibrated sub-nanosecond counters directly.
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
    multi-return `sincos(x) -> (T, T)` (all preserving `f32 -> f32` or `f64 -> f64` natively).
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
  - Compiler-inserted internal or tail padding bytes in initialized POD structs are
    zero-initialized so `as_bytes` never exposes uninitialized stack or heap memory.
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

== Standard Library Modules & Codegen Tooling #status("Core v1")

#note[
  Compilation profiles (`sandbox` vs. `native`), `extern:`, `unsafe:`, `Ptr[T]`, COM, and
  Objective-C interoperability are specified in Chapter 12.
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
  - *One-shot helpers, environment & process exit:* `read_bytes(path: str) -> Result[Vec[u8], FileError]`
    (single-allocation read via `Vec.resize`), `read_string(path: str) -> Result[String, FileError]`
    (zero-copy UTF-8 validation via `String.from_utf8`), `write_bytes(path: str, data: [u8]) -> Result[u64, FileError]`,
    `write_string(path: str, text: str) -> Result[u64, FileError]`, `file_exists(path: str) -> bool`,
    `env_var(name: str) -> Option[String]`, CLI argument accessors
    `arg_count() -> i64` and `arg(idx: i64) -> Option[String]`, and
    `fast_exit(code: i32)` (terminates the process immediately with exit status `code` via
    `TerminateProcess` on Windows or `_exit` on Unix without running C/C++ teardown
    handlers; under `neoc flamegraph`, flushes the active profiler session and writes its
    output before terminating).
]

=== Standard String Helpers (`std/str.neo`)

#rule("std.str")[
  The standard `str` module (`use str`, pure safe Neolang, available in both `sandbox` and
  `native` profiles) provides string search, parsing, UTF-8/UTF-16 conversion, in-place
  editing, hex codecs, and `enum ParseError: i32` (`Empty`, `Invalid`, `Overflow`):
  - *Search & splitting:* `str.split_once(s: str, sep: str) -> Option[(str, str)] from s`
    (splits `s` on the first occurrence of `sep`, returning `Option.None` if `sep` is empty
    or not found), `str.contains(hay: str, needle: str) -> bool`, and
    `str.ends_with_ignore_ascii_case(s: str, suffix: str) -> bool`.
  - *Decimal parsing:* `str.parse_i32(s: str) -> Result[i32, ParseError]` and
    `str.parse_f32(s: str) -> Result[f32, ParseError]` (strict parsing rejecting empty
    input, trailing characters, and `i32` overflow).
  - *`String` editing:* `String.remove_range(mut s: String, lo: u64, hi: u64)`,
    `String.replace_range(mut s: String, lo: u64, hi: u64, part: str) -> u64`,
    `String.insert_str(mut s: String, pos: u64, part: str) -> u64`, and
    `String.insert_char(mut s: String, pos: u64, c: char) -> u64` (clamping byte indices
    and returning the updated byte cursor).
  - *UTF-8, UTF-16 & NUL-delimited buffers:* `bytes_until_nul(buf: [u8]) -> [u8] from buf`,
    `utf16_until_nul(buf: [u16]) -> [u16] from buf`,
    `String.from_utf8_lossy(bytes: [u8]) -> String`,
    `String.from_utf16(units: [u16]) -> Option[String]`,
    `String.from_utf16_lossy(units: [u16]) -> String`,
    `char.encode_utf16(c: char, mut dst: mut [u16]) -> u64`,
    `str.encode_utf16(s: str, mut dst: mut [u16]) -> u64`, and
    `str.to_utf16(s: str) -> Vec[u16]`.
  - *Hexadecimal codecs:* `hex_encode_upper(bytes: [u8]) -> String` and
    `hex_decode(s: str, mut out: mut [u8]) -> bool` (case-insensitive decode into a
    pre-sized destination slice of length `s.len() / 2`).
]

=== Packed Bits & Endian Byte Helpers (`std/packed.neo`)

#rule("std.packed")[
  The standard `packed` module (`use packed`, pure safe Neolang, available in both
  `sandbox` and `native` profiles) provides `@inline` packed-byte arithmetic, IEEE-754 bit
  casts, and explicit little/big-endian byte-slice codecs:
  - *Packed-byte blending:* `@simd type Halfwords = [u16, 2]`,
    `mul_wide_bytes(a: u32, b: u32) -> u32`, `round_pack_bytes(even: u32, odd: u32) -> u32`,
    and `mix_bytes(a: u32, b: u32, weights: u32) -> u32`.
  - *IEEE-754 float bit casts:* `f32.to_bits(v: f32) -> u32`,
    `f32.from_bits(bits: u32) -> f32`, `f64.to_bits(v: f64) -> u64`, and
    `f64.from_bits(bits: u64) -> f64` (zero-overhead `reinterpret` bitcasts).
  - *Explicit endian loads, stores & appends:* `read_u16_le` / `read_u32_le` / `read_u64_le`
    and `read_u16_be` / `read_u32_be` / `read_u64_be` (`(b: [u8], off: u64) -> u16|u32|u64`),
    `write_u16_le` / `write_u32_le` / `write_u64_le` and `write_u16_be` / `write_u32_be` /
    `write_u64_be` (`(mut b: mut [u8], off: u64, v: u16|u32|u64)`), and `push_u16_le` /
    `push_u32_le` / `push_u64_le` and `push_u16_be` / `push_u32_be` / `push_u64_be`
    (`(mut out: Vec[u8], v: u16|u32|u64)`).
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
