#import "template.typ": *

= Native Interoperability: FFI, COM, and Objective-C

This chapter specifies Neolang's compilation profiles (`sandbox` and `native`) and its
native interoperability mechanisms for C libraries, COM and inline vtable interfaces,
Objective-C frameworks, execution-domain capabilities, and cross-process shared memory.

== Compilation Profiles, `unsafe:`, and Raw Pointers #status("Core v1")

#rule("ffi.profiles")[
  Every compilation targets one of two profiles:
  - *`sandbox` profile:* Rejects `extern:`, `unsafe:`, `Ptr[T]`, `vtable`, `Com[V]`,
    `ComRef[V]`, `Vtbl[V]`, `objc`, `Id[Tag]`, `Objc[Tag]`, `Volatile[T]`, `@link`, and
    `@shared` at compile time. External interaction uses safe host packages
    (`use host.window`, `use host.http`).
  - *`native` profile:* Permits foreign interoperability declarations, `unsafe:` blocks,
    and `Ptr[T]` pointers.
]

#syntax[
```
UnsafeStmt :
    "unsafe" ":" NEWLINE
    INDENT Statement+ DEDENT
```
]

#rule("ffi.ptr.quarantine")[
  `Ptr[T]` (read-only `const T*`), `mut Ptr[T]` (mutable `T*`), and `Ptr[void]` /
  `mut Ptr[void]` are 8-byte *non-null* raw pointers available only in the `native`
  profile. Every operation on `Ptr[T]` / `mut Ptr[T]` MUST occur inside an `unsafe:` block:
  - Field access (`ptr.field`), indexing (`ptr[i]`), scalar load/store (`ptr.read() -> T`,
    `ptr.write(val: T)`), and pointer offsetting (`ptr.add(count: u64) -> Ptr[T]` advancing
    by `count * size_of(T)` bytes, rejected on `Ptr[void]`; `ptr.byte_add(bytes: u64) -> Ptr[T]`
    advancing by `bytes` bytes). Writes (`ptr.field = ...`, `ptr[i] = ...`, `ptr.write(...)`)
    require `mut Ptr[T]`.
  - Obtaining raw pointers via `val.as_ptr() -> Ptr[T]` (for any value, slice, `Vec[T]`,
    `Box[T]`, `Shared[T]`, or `str`) and `val.as_mut_ptr() -> mut Ptr[T]` (requiring a `mut`
    binding, `mut [T]`, or `mut Box[T]`). Empty containers and empty slices return non-null
    dangling pointers aligned to `align_of(T)`.
  - Forming bounded slices via `ptr.as_slice(len: u64) -> [T]`,
    `ptr.as_mut_slice(len: u64) -> mut [T]` (requiring `mut Ptr[T]`), and borrowed UTF-8
    strings via `ptr.as_str(len: u64) -> str` (on `Ptr[u8]`; the caller MUST guarantee the
    `len` bytes are valid UTF-8, or use `str.from_utf8(ptr.as_slice(len))` to validate
    untrusted foreign buffers).
  - Owned single-value heap handoff (`b.into_raw() -> mut Ptr[T]`,
    `Box.from_raw(ptr: mut Ptr[T]) -> Box[T]`), raw heap allocation
    (`heap_alloc(own val: T) -> mut Ptr[T]`, `heap_free(ptr: mut Ptr[T])`), raw
    `Shared[T]` ownership handoff across opaque C callbacks
    (`s.into_raw() -> Ptr[T]`,
    `Shared.from_raw(ptr: Ptr[T]) -> Shared[T]`,
    `Shared.clone_raw(ptr: Ptr[T]) -> Shared[T]`), and raw COM / Objective-C ownership
    handoff (`c.into_raw() -> ComRef[V]`, `Com.from_raw(r: ComRef[V]) -> Com[V]`,
    `o.into_raw() -> Id[Tag]`, `Objc.from_raw(id: Id[Tag]) -> Objc[Tag]`).
  - Direct `as` casts from owning `Com[V]` or `Objc[Tag]` handles to borrowed handles,
    raw pointers, or integers are rejected at compile time; callers MUST explicitly choose
    `.as_ref()` / `.as_id()` to borrow or `.into_raw()` to transfer ownership.
  - Invoking any foreign declaration (`extern:`, `vtable`, or `objc`) and allocating
    uninitialized `Copy` storage via `uninit()` (restricted to `Copy` types; emits no
    zero-initialization writes for stack aggregates).
]

#rule("ffi.ptr.dangling")[
  Borrowed handles produced by `Objc[Tag].as_id()` or `Com[V].as_ref()` (including raw
  pointers or `Option` / struct / tuple wrappers derived from them) MUST NOT outlive a
  local owning handle that is released at scope exit:
  - Returning a borrowed handle derived from a local owning `Objc[Tag]` / `Com[V]`, or
    storing it into an outer binding or through a pointer / `mut` parameter while the
    owning local remains live (unmoved) on exit from its declaring scope, is a
    compile-time error (`ffi.ptr.dangling`).
  - Moving the owning local out before scope exit (e.g., via `out.write(Some(owner))` or
    returning `owner`) or transferring ownership explicitly with `.into_raw()` satisfies
    the check.
]

#rule("ffi.ptr.nonnull")[
  `Ptr[T]`, `mut Ptr[T]`, `CStr`, `WStr`, `Id[Tag]`, and `ComRef[V]` are strictly non-null
  so that `Option[Ptr[T]]` (and `Option[Box[T]]`) null-pointer niche optimization is sound:
  - Casting literal `0` to any pointer or borrowed handle type (`0 as Ptr[T]`,
    `0 as mut Ptr[T]`, `0 as CStr`, `0 as WStr`, `0 as Id[Tag]`, `0 as ComRef[V]`) is a
    compile-time error both inside and outside `unsafe:`; nullable pointers MUST use
    `Option[Ptr[T]]` with `None`.
  - Non-null pointer fields and `Box[T]` fields cannot be zero-initialized via `..default`.
  - Inside `unsafe:`, `CStr` provides `c.len() -> u64` (NUL-terminated byte length),
    `c.as_bytes() -> [u8]` (borrowed byte slice covering `c[0..c.len()]`), and
    `c.as_str() -> str` (borrowed UTF-8 slice covering `c[0..c.len()]`; the caller MUST
    guarantee the bytes before NUL are valid UTF-8, or validate with
    `str.from_utf8(c.as_bytes())`), and `WStr` provides `w.len() -> u64` (NUL-terminated
    UTF-16 code-unit length) and `w.as_slice() -> [u16]` (borrowed slice covering
    `w[0..w.len()]`).
  - Non-zero integer-to-pointer casts (such as Win32 pseudo-handles `(-4 as i64) as Ptr[void]`
    or `(32512 as u64) as Ptr[u16]`) remain permitted inside `unsafe:`.
]

== Foreign Declarations (`extern:`), Linking (`@link`), and OS Targeting (`@os`)

#syntax[
```
ExternDecl :
    Attribute* "extern" ":" NEWLINE
    INDENT ( ExternFn | ExternStatic )+ DEDENT

ExternStatic :
    Attribute* "static" Identifier ":" Type NEWLINE

ExternFn :
    Attribute* "fn" Identifier "(" ExternParamList? ")" ( "->" Type FromClause? )? NEWLINE

ExternParam :
    Identifier ":" "mut"? Type ( "=" DerivedLenExpr )?

DerivedLenExpr :
    Identifier "." ( "len" | "byte_len" )
```
]

=== Target ABI and Boundary Sanitization

#rule("ffi.extern.abi")[
  Neolang targets 64-bit `x86_64` (SysV / Win64) and `AArch64` (AAPCS64). All `extern:`
  functions use the target platform's standard 64-bit C ABI. Parameters and return types
  in `extern:` declarations MUST be `AbiSafe` (primitives, `@repr(c)` structs of `AbiSafe`
  fields, `[T, N]` arrays of `AbiSafe` types, `@open` enums, `flags`, distinct `type`
  wrappers over `AbiSafe` types, `extern fn(...)` and `Option[extern fn(...)]` function
  pointers, `Ptr[T]`, `mut Ptr[T]`, `Ptr[void]`, `mut Ptr[void]`, `Com[V]`, `ComRef[V]`,
  `Id[Tag]`, `CStr`, or `WStr`), or lowered by a parameter contract (`ffi.extern.contracts`).
  External C global data symbols (`extern: static sym: T`, supporting `@os`, `@link`, and
  `@cname`) declare `AbiSafe` foreign globals accessed inside `unsafe:` by value or by
  address (`sym.as_ptr()`), lowering to GOT/indirect symbol loads (`_dispatch_main_q`,
  `kIOSurface*`, etc.).
]

#rule("ffi.gate.sanitize")[
  Values returning from foreign code pass through a compiler-emitted validity gate at the
  call site:
  - Foreign `bool` returns (marshaled as `u8` or `i32`) are normalized with `val != 0`.
  - Null-pointer-niche `Option[T]` (`Option[Ptr[T]]`, `Option[mut Ptr[T]]`,
    `Option[DistinctHandle]` over pointer types, `Option[extern fn(...)]`,
    `Option[Com[V]]`, `Option[ComRef[V]]`, `Option[Id[Tag]]`, `Option[Objc[Tag]]`,
    `Option[CStr]`, and `Option[WStr]`) is an 8-byte `AbiSafe` type for both foreign
    parameters and returns mapping `0` to `Option.None`, and is covariant across
    compatible null-niche inner types (e.g., `Option[mut Ptr[T]]` to `Option[Ptr[void]]`
    or `Option[Objc[Sub]]` to `Option[Id[Super]]`). (`Option[Box[T]]` and
    `Option[TrampolineSlot[F]]` also use the 8-byte null-pointer niche internally but are
    not `AbiSafe`.)
  - Enums annotated `@open` accept arbitrary underlying integer values and require a
    wildcard `_` arm in `match`.
]

=== Library and Framework Linking (`@link`) #status("v2")

#rule("ffi.link")[
  `@link("target")` or `@link("target", weak)` on an `extern:` block records the import
  target directly in the binary output:
  - *macOS frameworks (`.framework` suffix):* `@link("CoreAudio.framework")` emits a
    Mach-O `LC_LOAD_DYLIB` (or `LC_LOAD_WEAK_DYLIB` with `weak`) for
    `/System/Library/Frameworks/CoreAudio.framework/CoreAudio`.
  - *macOS dynamic libraries:* `@link("libobjc.A.dylib")` (or `@link("objc")`) resolves
    `/usr/lib/libobjc.A.dylib`. Paths prefixed with `@rpath/` or `@loader_path/` are
    emitted verbatim.
  - *Windows DLLs:* `@link("ole32.dll")` (or `@link("ole32")`) emits a PE import entry
    for `ole32.dll`.
  - *Linux shared objects:* `@link("libasound.so.2")` emits an ELF `DT_NEEDED` entry
    verbatim.
  - *Unqualified `extern:`* resolves against the default runtime and `--load=...`
    libraries.
  Multiple `@link(...)` attributes MAY be stacked on one `extern:` block.
]

=== OS Targeting (`@os`) #status("v2")

#rule("ffi.os")[
  `@os(target)` (`macos`, `windows`, `linux`, `uefi`, or a comma-separated list such as
  `@os(macos, linux)`) scopes a top-level `extern:`, `fn`, `struct`, `enum`, `flags`,
  `type`, `const`, `vtable`, or `objc` item to the listed operating system(s):
  - All `@os(...)` declarations and function bodies are parsed and type-checked on every
    host platform.
  - Multiple declarations with *disjoint* `@os(...)` masks (e.g., `@os(macos)`,
    `@os(windows)`, and `@os(linux)` definitions of `struct PlatformWindow` or
    `fn _win_platform_create`) MAY share the same name. Inside an `@os(X)` item, type and
    function lookup resolves against `X`'s OS variant; portable items resolve the active
    target OS variant, allowing portable structs to embed OS-specific types directly by
    value without `Ptr[void]` type erasure.
  - Calling an `@os(X)` function without a matching disjoint overload covering the active
    OS scope is a compile-time error (`ffi.cap.mask`).
  - Code generation and `@link(...)` imports are emitted only for items matching the active
    target OS.
  - Built-in compile-time `u8` constants `TARGET_OS`, `OS_MACOS`, `OS_WINDOWS`, and
    `OS_LINUX` expose the active target OS for conditional logic and constant evaluation.
]

```neo
@ok(== 0)
type OSStatus = i32

@ok(>= 0)
type HResult = i32

@ok(== 0)
type TResult = i32

@os(macos), link("CoreAudio.framework")
extern:
    @cname("AudioDeviceCreateIOProcID")
    fn audio_device_create_io_proc(
        dev: u32,
        proc: extern fn(u32, Ptr[void], Ptr[void], Ptr[void], Ptr[void], Ptr[void], Ptr[void]) -> i32,
        proc_id: mut Ptr[Ptr[void]],
    ) -> Result[Ptr[void], OSStatus] from proc_id

@os(windows), link("ole32.dll")
extern:
    @cname("CoInitializeEx")
    fn co_initialize_ex(reserved: Option[Ptr[void]], coinit: u32) -> Result[void, HResult]
    @cname("CoUninitialize")
    fn co_uninitialize()

@os(windows), link("kernel32.dll")
extern:
    @cname("LoadLibraryW")
    fn load_library_w(path: WStr) -> Option[Ptr[void]]
    @cname("FreeLibrary")
    fn free_library(module: Ptr[void]) -> i32

@os(linux), link("libasound.so.2")
extern:
    fn snd_pcm_open(pcm: mut Ptr[Option[Ptr[void]]], name: CStr, stream: i32, mode: i32) -> i32
```

=== Parameter and Call Lowering Contracts #status("v2")

#rule("ffi.extern.contracts")[
  The following attributes lower at the call site in $O("args")$ time:
  - *Symbol name (`@cname("Symbol")`):* Prefix attribute binding a Neolang `fn` or struct
    field to an exact foreign symbol or field name. When omitted, the Neolang identifier
    is used verbatim.
  - *Status lifting (`@ok(op C)`) & `from` out-parameters:* Annotating a distinct
    integer or `bool` status type (`@ok(== 0) type OSStatus = i32`,
    `@ok(>= 0) type HResult = i32`, `@ok(!= -1) type PosixFd = i32`,
    `@ok(== true) type ClapOk = bool`, supporting `==`, `!=`, `<`, `<=`, `>`, `>=` against an
    integer constant or `==`/`!=` against `true`/`false`, defaulting to `== 0` when omitted)
    allows foreign declarations to return `Result[..., Status]`:
    - `-> Result[void, Status]`: compares `raw_ret op C` inline at the call site and returns
      `Result.Ok(())` or `Result.Err(raw_ret)`.
    - `-> Result[T, Status] from p` (or `-> Result[(T1, T2, ...), Status] from (p1, p2, ...)`):
      each named `p: mut Ptr[T]` parameter is omitted at the call site; the compiler
      allocates uninitialized stack storage for `T`, passes its address in `p`'s ABI slot,
      checks `raw_ret op C`, and exposes the initialized `T` only on the `Ok` branch.
    - Any `mut Ptr[T]` parameter not listed in `from` remains a normal caller-passed
      parameter (`x.as_mut_ptr()`).
    - Foreign declarations returning plain `Status` (not `Result[..., Status]`), as well as
      Neolang `@com_fn` implementations, return raw `Status` directly without lifting.
  - *Derived slice lengths (`len: IntType = buf.len` / `buf.byte_len`):* A `[T]` or
    `mut [T]` parameter in `extern:` or `vtable` passes `buf.ptr` in its ABI slot and is
    valid only when referenced by a companion integer parameter (`= buf.len` or
    `= buf.byte_len`). Derived parameters are omitted at call sites, cannot be overridden
    manually, and perform a checked narrowing conversion when the target integer type is
    narrower than `u64`. Derived parameters may appear before, after, or non-adjacent to
    their slice parameter.
]

=== Foreign Strings and Scratch Regions (`CStr`, `WStr`, `Region.stack`) #status("v2")

#rule("ffi.strings.region")[
  `CStr` and `WStr` are 8-byte non-null, `Copy`, `AbiSafe` borrowed pointer types
  representing null-terminated byte (`Ptr[u8]`) and UTF-16 (`Ptr[u16]`) strings:
  - *Literals:* Plain compile-time string literals (`"..."`) coerce contextually to `CStr`
    (UTF-8 with trailing `0u8`) or `WStr` (UTF-16LE with trailing `0u16`) in `.rodata`
    when the expected type is `CStr` or `WStr`.
  - *Dynamic conversion via `Region`:*
    - `arena.cstr(s: str) -> CStr from arena` copies `s` with a trailing `0u8` into
      `arena`.
    - `arena.wstr(s: str) -> WStr from arena` encodes `s` as UTF-16LE with a trailing
      `0u16` into `arena`.
    - Both return borrows lexically tied to `arena` (`mem.borrow.origin`) and are valid in
      both `extern:` arguments and `@repr(c)` struct fields within `arena`'s scope.
  - *Stack-backed regions (`Region.stack[N]()`):* Creates a `Region` backed by an
    `N`-byte inline stack buffer. Allocations bump inside the stack buffer and spill to a
    chained heap chunk only if `N` bytes are exceeded (spilling is a compile-time error in
    `@requires(no_alloc)` scopes).
]

```neo
@os(windows)
fn open_dll(path: str) -> Option[Ptr[void]]:
    mut scratch = Region.stack[512]()
    return load_library_w(scratch.wstr(path))
```

=== Callbacks and Static Trampolines #status("v2")

#rule("ffi.extern.callback")[
  Foreign callback parameters use explicit `extern fn(...)` (or `Option[extern fn(...)]`)
  function pointers referring to `@extern` Neolang functions, paired with caller-managed
  `user_data` (`Ptr[T]` or `Handle[T]`) when the foreign API accepts a context pointer.
]

#rule("ffi.extern.trampoline")[
  For foreign callbacks without a `user_data` parameter, `@trampoline` (or `@trampoline(N)`
  for an explicit pool capacity `N`, defaulting to `4`) emits `N` static entry stubs in
  `.text` paired with an `N`-entry atomic context table. Acquiring an entry returns a
  `@drop` `TrampolineSlot` that yields a plain `extern fn(...)` pointer.
]

== VTables and COM (`vtable`, `Com[V]`, `Vtbl[V]`) #status("v2")

#syntax[
```
VtableDecl :
    Attribute* "vtable" Identifier ( ":" Identifier )? ":" NEWLINE
    INDENT VtableMember+ DEDENT

VtableMember :
      Attribute* Identifier ":" Type NEWLINE
    | Attribute* "fn" Identifier "(" ExternParamList? ")" ( "->" Type )? NEWLINE
```
]

=== Foreign VTable Consumption (`Com[V]`, `ComRef[V]`, and Inline Tables)

#rule("ffi.vtable.layout")[
  A `vtable V` (optionally extending one base `vtable Base` by prefixing `Base`'s slots in
  declaration order) defines a binary dispatch table layout in Pass 1:
  - *COM mode (`@vtable(com, id(<const [u8, 16]>), ...)`):* Both `Com[V]` and `ComRef[V]`
    are 8-byte non-null pointers to a vtable pointer (`obj -> vtbl -> fn[slot]`):
    - `id(...)` accepts any compile-time `[u8, 16]` constant, including plain byte arrays
      or the $O(1)$ compile-time intrinsics `uuid("...")` (canonical RFC 4122 big-endian)
      and `guid("...")` (mixed-endian Microsoft GUID layout: `u32 LE, u16 LE, u16 LE, [u8, 8] BE`).
    - A root COM `vtable` defaults to the active target platform's native IID byte order
      (`iid_order(ms)` on Windows, `iid_order(be)` on macOS and Linux) and MAY explicitly
      override it with `iid_order(be)` or `iid_order(ms)` (mixed-endian Microsoft GUID
      layout: `u32 LE, u16 LE, u16 LE, [u8, 8] BE`) alongside `no_interface(<const i32>)`;
      both are inherited by every derived `vtable` so derived interfaces always declare
      canonical `uuid("...")` IDs once.
    - `Com[V]` is an owned affine (non-`Copy`) handle with `@drop(com_release)` calling
      `release` on scope exit when not moved. Cloning calls `add_ref`.
    - `ComRef[V]` is a borrowed `Copy`, `AbiSafe` handle with no `add_ref` or `release`
      calls. `Com[V]` implicitly borrows as `ComRef[V]` at call sites and converts via
      `c.as_ref()` for `@repr(c)` C parameter structs (such as `ProcessData`). Inside
      `unsafe:`, `c.into_raw() -> ComRef[V]` consumes `Com[V]` without calling `release`,
      and `Com.from_raw(r: ComRef[V]) -> Com[V]` adopts an owned reference back into RAII.
    - Teardown order with dynamic libraries (`DynLib`) follows Neolang's LIFO field and
      local drop order (`mem.own.drop`): declaring `DynLib` before `Com[V]` fields ensures
      all COM interfaces are released before the library is unloaded.
  - *Inline mode (`@vtable(inline)` or `@vtable(inline, id(<const CStr>))`):* The struct
    stores data fields and function pointers directly (`obj -> fn[slot]`).
  - *Nullable slots (`@nullable`):* Calling a `@nullable` `fn` slot checks the slot pointer
    for null and returns `Option[Ret]` (or performs a no-op for `void` returns).
]

#rule("ffi.vtable.dispatch")[
  Calling a `vtable` slot via `V.slot(handle, args...)` or UFCS `handle.slot(args...)`
  resolves the slot index in $O(1)$ from Pass 1 `TypeMeta` and emits a single indirect
  call. Inherited slots from `Base` resolve to their prefix indices in $O(1)$.
]

#rule("ffi.vtable.query")[
  Capability queries are typed by target `vtable`:
  - `Com.iid[Target]() -> [u8, 16]` returns the compile-time platform-ordered 16-byte COM
    IID for a COM `vtable` declaring `id(...)` (safe in the `native` profile without
    `unsafe:`).
  - `Com.query[Target](src: ComRef[Base]) -> Result[Com[Target], i32]` invokes
    `query_interface` with `Target`'s compile-time `id` (`[u8, 16]`) and returns an owned
    `Com[Target]` on `0`.
  - `Com.ext_query[Target](src: Ptr[InlineVtable]) -> Option[Ptr[Target]] from src` invokes
    `get_extension` with `Target`'s compile-time `id` (`CStr`) and ties the returned
    pointer to `src`'s lexical scope.
  - `with Com.query[Target](src) as dst:` acquires `Target` on entry and calls `release`
    on every exit path.
]

```neo
@vtable(com, id(IID_FUNKNOWN), no_interface(K_NO_INTERFACE))
vtable FUnknown:
    fn query_interface(p: ComRef[FUnknown], iid: Ptr[[u8, 16]], obj: mut Ptr[Ptr[void]]) -> Result[Ptr[void], TResult] from obj
    fn add_ref(p: ComRef[FUnknown]) -> u32
    fn release(p: ComRef[FUnknown]) -> u32

@vtable(com, id(IID_IAUDIO_PROCESSOR))
vtable IAudioProcessor : FUnknown:
    fn set_bus_arrangements(
        p: ComRef[IAudioProcessor],
        ins: [u64],  n_in: i32 = ins.len,
        outs: [u64], n_out: i32 = outs.len,
    ) -> Result[void, TResult]
    fn get_latency_samples(p: ComRef[IAudioProcessor]) -> u32
    fn setup_processing(p: ComRef[IAudioProcessor], setup: Ptr[ProcessSetup]) -> Result[void, TResult]
    fn set_processing(p: ComRef[IAudioProcessor], state: u8) -> Result[void, TResult]
    @requires(no_alloc, no_lock, no_io)
    fn process(p: ComRef[IAudioProcessor], data: mut Ptr[ProcessData]) -> Result[void, TResult]

@vtable(inline)
vtable ClapPlugin:
    desc: Ptr[ClapPluginDescriptor]
    plugin_data: Ptr[void]
    fn init(p: Ptr[ClapPlugin]) -> bool
    fn destroy(p: Ptr[ClapPlugin])
    @requires(no_alloc, no_lock, no_io)
    fn process(p: Ptr[ClapPlugin], data: Ptr[ClapProcess]) -> i32
    fn get_extension(p: Ptr[ClapPlugin], id: CStr) -> Ptr[void]
    @nullable
    fn on_main_thread(p: Ptr[ClapPlugin])

@vtable(inline, id("clap.gui"))
vtable ClapPluginGui:
    fn is_api_supported(p: Ptr[ClapPlugin], api: CStr, is_floating: bool) -> bool
    fn get_size(p: Ptr[ClapPlugin], w: mut Ptr[u32], h: mut Ptr[u32]) -> Result[(u32, u32), ClapOk] from (w, h)
```

=== Implementing COM Objects (`Vtbl[V]` and `@com_fn`)

#rule("ffi.com.vtbl")[
  A `@repr(c)` struct exposes one or more COM interfaces by declaring a `Vtbl[V]` field
  for each interface:
  - Each `Vtbl[V]` field is an 8-byte pointer to the static vtable generated for
    `(Struct, field)`.
  - Top-level functions bind to vtable slots with `@com_fn(Struct.vtbl_field, V.slot_name)`
    and take `mut h: Struct` (or `h: Struct`) as their first parameter.
  - For any `Vtbl[V]` field at non-zero byte offset `delta = field_offset(Struct, vtbl_field)`,
    Pass 1.5 emits a 2-instruction tail-call thunk (`sub arg0, delta; jmp target`).
  - `QueryInterface`, `AddRef`, and `Release` are dispatched via a static read-only
    per-type descriptor table (`(id, byte_offset)` entries for all `Vtbl[V]` fields on
    `Struct`, refcount field offset, optional `@com_drop` pointer, and `no_interface`
    constant) backed by shared `neort` helpers:
    - `QueryInterface` matches the requested IID against the descriptor table (mapping the
      root COM `vtable`'s `id` to offset `0`), adjusts `this`, calls `AddRef`, and returns
      `no_interface` on miss.
    - If `Struct` declares an `@com_refs` `Atomic[u32]` field, `AddRef` and `Release`
      perform atomic increment/decrement and invoke the struct's optional
      `@com_drop(fn_name)` cleanup function when the count reaches `0`.
    - If `Struct` has no `@com_refs` field (e.g., host-owned flat-array objects), `AddRef`
      and `Release` return `1`.
    - Any explicit `@com_fn(...)` binding overrides the synthesized default.
  - `Com.init(mut s: Struct)` initializes all `Vtbl[V]` fields in `s`, and
    `Com.ptr(s.vtbl_field) -> ComRef[V]` returns a borrowed interface pointer to that
    field.
]

```neo
@repr(c)
struct Vst3HostObj:
    handler:  Vtbl[IComponentHandler]    # offset 0x00 (primary vtbl / FUnknown)
    handler2: Vtbl[IComponentHandler2]   # offset 0x08
    frame:    Vtbl[IPlugFrame]           # offset 0x10
    slot:     u32                        # host-owned array slot (no @com_refs needed)
    gen:      u32

@com_fn(Vst3HostObj.handler, IComponentHandler.perform_edit)
fn vst3_perform_edit(h: Vst3HostObj, id: u32, norm: f64) -> TResult:
    queue_param_edit(h.slot, h.gen, id, norm)
    return TResult(0)

@com_fn(Vst3HostObj.frame, IPlugFrame.resize_view)
@requires(main_thread)
fn vst3_resize_view(h: Vst3HostObj, view: ComRef[IPlugView], r: Ptr[ViewRect]) -> TResult:
    unsafe:
        queue_gui_resize(h.slot, h.gen, r.right - r.left, r.bottom - r.top)
    return TResult(0)
```

== Objective-C Interoperability (`objc`) #status("v2")

#syntax[
```
ObjcDecl :
    Attribute* "objc" Identifier ( ":" Identifier )? ":" NEWLINE
    INDENT ObjcMember+ DEDENT

ObjcMember :
      Attribute* "fn" Identifier "(" ExternParamList? ")" ( "->" Type )? NEWLINE
    | Attribute* "fn" Identifier "(" ParamList? ")" ( "->" Type )? ":" NEWLINE
      INDENT Statement+ DEDENT
```
]

#rule("ffi.objc.send")[
  An `objc Name : Super:` block with signature-only `fn` items declares bindings to a
  foreign Objective-C class (or protocol) and lowers message sends directly in $O(1)$:
  - *Zero-overhead selectors:* Every `@sel("...")` string is emitted into
    `__TEXT,__objc_methname` with a pointer in `__DATA,__objc_selrefs` (plus
    `__DATA,__objc_imageinfo`), patched in-place by `dyld` at load time. Loading a
    selector is a single load instruction with no `sel_registerName` call.
  - *Zero-overhead class references:* `Name` emits an external `_OBJC_CLASS_$_Name` entry
    in `__DATA,__objc_classrefs` resolved by `dyld` at load time, with no `objc_getClass`
    call. Any `fn` whose first parameter is not `Id[Name]` or `Objc[Name]` (such as
    `NSView.alloc()`) sends its message to that class reference.
  - *Dispatch:* Sends invoke `libobjc.A.dylib` directly via GOT/dylib imports (no per-send
    runtime lookup wrapper). On `AArch64`, sends emit `objc_msgSend`. On `x86_64`, the
    compiler selects `objc_msgSend`, `objc_msgSend_stret`, or `objc_msgSend_fpret` from
    the return type's ABI classification. Instance methods are callable as
    `Name.method(obj, ...)` or via UFCS as `obj.method(...)`.
  - *Hot-loop `IMP` caching:* `Objc.imp(obj, Name.method)` resolves `methodForSelector:`
    once and returns a typed `extern fn(...)` function pointer for direct calls inside
    inner loops (such as Metal command encoding).
  - *Subtyping and ownership:* `objc Child : Parent:` declares nominal subtyping so
    `Id[Child]` passes where `Id[Parent]` is expected. `Objc[Tag]` is an owned handle
    with `@drop(objc_release)`; `Id[Tag]` is a borrowed handle with zero retain/release
    calls. `Objc[Tag]` implicitly borrows as `Id[Super]` at call sites, converts explicitly
    via `o.as_id() -> Id[Tag]`, and inside `unsafe:` transfers RAII ownership via
    `o.into_raw() -> Id[Tag]` and `Objc.from_raw(id: Id[Tag]) -> Objc[Tag]`. Autorelease
    pools are provided by `std.objc` (`use objc` + `with objc_autoreleasepool():`).
]

#rule("ffi.objc.subclass")[
  An `objc Name : Super:` block with function bodies defines a Neolang Objective-C
  subclass:
  - Registration is performed lazily on first use via one-time runtime initialization
    (`objc_allocateClassPair`, `class_addIvar`, `class_addMethod`,
    `objc_registerClassPair`), incurring zero app-startup overhead while producing the
    same runtime `objc_class` dispatch speed as static classes.
  - `@ivar(StateStruct)` attaches a plain Neolang struct as a real Objective-C instance
    variable on `Name`, with automatic cleanup in `dealloc`. External code reads or mutates
    the ivar via `with Name.ivar(v) as st:` / `with mut Name.ivar(v) as st:`.
  - Each `fn` body carries `@sel("...")` and takes `(v: Id[Super], mut st: StateStruct, ...)`
    (or `(v: Id[Super], st: StateStruct, ...)` / `(v: Id[Super], ...)` when `@ivar` is
    omitted). The compiler emits a 2-instruction ivar-offset thunk passing `st` directly.
  - `@grants(...)` MAY be placed on an `objc` subclass block (inheriting across all
    subclass method bodies) or on individual method bodies—for example,
    `@grants(main_thread)` on an `NSView` subclass whose callbacks AppKit guarantees run
    on Thread 0.
  - `Objc.super(Super.method, v, args...)` lowers directly to `objc_msgSendSuper`.
]

```neo
@os(macos), link("AppKit.framework")
objc NSView : NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSView]
    @sel("initWithFrame:")
    fn init(own v: Objc[NSView], r: NSRect) -> Objc[NSView]
    @sel("hitTest:"), requires(main_thread)
    fn hit_test(v: Id[NSView], pt: NSPoint) -> Option[Id[NSView]]
    @sel("setFrame:"), requires(main_thread)
    fn set_frame(v: Id[NSView], r: NSRect)

@os(macos)
struct ClipViewState:
    plugin_slot: u32 = 0
    plugin_gen: u32 = 0
    clip_rect: NSRect = NSRect(..default)

@os(macos), ivar(ClipViewState)
objc DawnClipView : NSView:
    @sel("isFlipped")
    fn is_flipped(v: Id[NSView], st: ClipViewState) -> bool:
        return true

    @sel("hitTest:")
    fn hit_test(v: Id[NSView], st: ClipViewState, pt: NSPoint) -> Option[Id[NSView]]:
        if !rect_contains(st.clip_rect, pt):
            return Option.None
        unsafe:
            return Objc.super(NSView.hit_test, v, pt)
```

== Execution-Domain Capabilities (`@requires` Bitmask) #status("v2")

#rule("ffi.cap.mask")[
  Every function stores two 64-bit capability masks in its Pass 1 symbol entry:
  - `forbids: u64` — disallowed operations (`no_alloc`, `no_lock`, `no_io`, `no_blocking`,
    `no_float`, `no_simd`). In addition to call-graph propagation, `no_float` rejects scalar
    floating-point IR ops, and `no_simd` rejects vector IR ops and forces GP-only `Memcpy`.
  - `needs: u64` — required caller capabilities (`main_thread`, `com_sta`, `com_mta`,
    `offthread`, `interrupts_disabled`, `os_macos`, `os_windows`, `os_linux`, `os_uefi`).

  At each call site inside a lexical scope with active masks `(scope_forbids, scope_grants)`:
  - If `(callee.uses & scope_forbids) != 0`, compilation fails.
  - If `(callee.needs & ~scope_grants) != 0`, compilation fails.

  Distinct `fn(...)` pointer type declarations MAY carry `@requires(...)` masks above the
  `type` item (such as `@requires(no_alloc, no_lock, no_io)` above
  `type RtDspFn = fn(mut [f32])`). Assigning a function to a qualified `fn(...)` pointer
  checks compatibility against the target mask in $O(1)$, and indirect calls check the
  pointer type's mask against the active scope in $O(1)$.
]

#rule("ffi.cap.mint")[
  Domain capabilities are granted lexically by `@with` functions annotated `@grants(cap)`,
  or directly inside `@grants(cap)` `objc` subclass blocks/methods:
  - `with com_sta():` calls `CoInitializeEx(..., COINIT_APARTMENTTHREADED)` on entry, adds
    `com_sta` to `scope_grants`, and calls `CoUninitialize()` on exit.
  - A function annotated `@requires(cap)` or `@os(target)` grants that capability inside
    its own body and propagates the requirement to its callers.
  - An `@interrupt` handler automatically forbids `no_alloc, no_blocking, no_float, no_simd`
    and grants `interrupts_disabled` inside its body.
]

=== Architecture Targeting (`@arch`) #status("v2")

#rule("ffi.arch")[
  `@arch(target)` (`x64`, `arm64`, or `@arch(x64, arm64)`) scopes a top-level `fn` to the
  listed CPU architecture(s), following the same disjoint-overload model as `@os(...)`:
  - All `@arch(...)` bodies are parsed and type-checked on every host platform, while
    inactive-architecture functions are skipped during code generation.
  - Multiple functions with disjoint `@arch(...)` masks (e.g., `@arch(x64) fn arch_halt()`
    and `@arch(arm64) fn arch_halt()`) MAY share the same name; calls from portable code
    dispatch to the active target's implementation.
  - Calling an `@arch(...)`-restricted function without a covering disjoint overload, or
    calling `x64.*` / `arm64.*` hardware intrinsics outside a matching `@arch(...)` scope,
    is a compile-time error.
]

=== Freestanding and UEFI Compilation (`--os=uefi`, `--freestanding`) #status("v2")

#rule("ffi.freestanding")[
  Building with `--os=uefi` (which implies `--freestanding` and `--format=uefi`) or
  `--freestanding` compiles standalone bare-metal binaries with zero external linker:
  - Any surviving `neort` runtime import fails compilation (`link.freestanding`).
  - Bounds traps (`Op::TrapBounds`) lower directly to hardware traps (`ud2` / `brk #0xFFF0`)
    and Windows 4 KB stack probes are omitted.
  - `Atomic[T].compare_exchange` with constant orderings lowers inline (`lock cmpxchg` on
    x86-64; ARMv8.1 LSE `cas`/`casal` on AArch64).
  - `--format=uefi` emits a self-contained PE32+ image (`Subsystem = 10`,
    `IMAGE_SUBSYSTEM_EFI_APPLICATION`) for x86-64 (`0x8664`, Win64 ABI) or AArch64
    (`0xAA64`, AAPCS64) with zero imports, direct `AddressOfEntryPoint` to `@entry`, and
    a minimal `.reloc` section.
  - `@requires(no_simd)` (or file-level `@!requires(no_simd)`) disables AVX2 and
    auto-vectorization, forces general-purpose register `Memcpy` loops, and rejects any
    surviving SIMD IR operations.
]

== Volatile Memory, `@shared` Structs, and Checked Pointer Overlays #status("v2")

#rule("ffi.volatile")[
  `Volatile[T]` (for any fixed-size POD type `T`) represents externally mutable storage
  such as cross-process shared memory, DMA buffers, or memory-mapped I/O registers:
  - Plain immutable or mutable slice borrows (`[T]`, `mut [T]`) cannot be formed directly
    into `Volatile[T]` storage.
  - Scalar accesses use `v.load() -> T` and `v.store(val: T)` (single volatile load/store,
    both acting as memory barriers for CSE and store-to-load forwarding).
  - Bulk transfers use `volatile_copy(dst, src, count: u64)`, where `dst` is a mutable
    slice, array, or `mut Ptr` and `src` is a slice, array, or `Ptr` of matching element
    type `T` or `Volatile[T]`, lowering to volatile/monotonic chunked bulk loads and
    stores.
]

#rule("ffi.shared.struct")[
  `@shared` on a `struct` implies `@repr(c)` and enforces three Pass 1 rules in
  $O("fields")$:
  - Every field MUST be a fixed-size POD primitive, inline `Atomic[T]`, `Volatile[T]`, or
    another `@shared` struct or fixed array. Pointers, slices, `String`, `Vec`, `Box[T]`,
    `Shared[T]`, and `@drop` types are rejected.
  - Every field's byte offset MUST equal the exact end offset of the previous field
    (`offset == prev_end`). Implicit alignment padding is a compile-time error; explicit
    `_pad: [u8, K]` fields are required.
  - Every non-`Atomic` field inside a `@shared` struct is implicitly treated as
    `Volatile[T]` (disallowing direct slice borrows and lowering reads, writes, and bulk
    copies through `ffi.volatile`).
]

#rule("ffi.overlay")[
  Two $O(1)$ zero-copy primitives support variable-length foreign records:
  - *Flexible array members (`@flex(len(field_name))`):* A trailing slice field on a
    `@repr(c)` struct yields a lexically scoped `view` slice (`from hdr`) at
    `ptr + field_offset` of length `hdr.field_name`.
  - *Checked pointer casts (`ptr.checked[T](avail_bytes) -> Option[Ptr[T]]` /
    `Option[mut Ptr[T]]`):* Inside `unsafe:`, callable on either `Ptr[U]` or `Option[Ptr[U]]`,
    verifies `ptr != 0`, `avail_bytes >= size_of(T)`, and `(ptr & (align_of(T) - 1)) == 0`
    in branchless arithmetic, preserving `mut` qualification and returning `Option.None` if
    any check fails.
]

== Fault Isolation (`std.fault`) and Sidecar ABI Verification #status("v2")

#rule("ffi.fault")[
  Hardware fault recovery for closed-source foreign binaries (access violations,
  divide-by-zero, illegal instructions) is provided by the `native`-profile standard
  library module `std.fault` (`try_fault`), backed by a small `neort` trampoline rather
  than compiler codegen:
  - `try_fault(f, mut ctx) -> Result[void, ForeignFault]` invokes the `void`-returning
    function `f(mut ctx)` inside a dedicated recovery frame (writing any output directly
    into `mut ctx`), where `f` carries `@requires(no_lock)` (and creates no `@drop` locals
    across the protected call).
  - On Windows, `neort` uses table-driven Win64 SEH (`__try`/`__except`, zero happy-path
    setup overhead). On macOS and Linux, `neort` uses `_setjmp` / `sigsetjmp(..., 0)` with
    a thread-local jump slot and a one-time `SA_SIGINFO | SA_ONSTACK` signal handler
    (zero syscalls, zero allocations, zero locks on the happy path).
]

#rule("ffi.verify")[
  Any `@repr(c)` struct, `vtable`, or `extern:` block/function MAY carry
  `@abi_verify("header.h", "C::Name")` (or `@abi_verify("header.h")` on an `extern:` block):
  - Ignored in normal builds (`neoc build`, `neoc check`) with zero cost and no C/C++
    header dependency.
  - Under `neoc test --verify-abi` (with optional `--abi-include=DIR`), Pass 1 batches
    checks for all annotated items across the compilation into a single temporary C++ file
    and invokes the host C++ compiler once (`-fsyntax-only`):
    - `@repr(c)` structs: `static_assert` checks `sizeof`, `alignof`, and `offsetof` per
      field (mapping renamed fields via `@cname("...")`).
    - `extern:` functions: checks exact C function-pointer parameter and return types.
    - `vtable`s: checks method signatures and slot offsets against the named C/C++ type.
]

== Single-Pass Complexity Summary

#table(
  columns: (auto, 1fr, auto),
  inset: 6pt,
  stroke: 0.5pt + luma(200),
  fill: (x, y) => if y == 0 { accent-light } else { none },
  [*Feature*], [*Compiler Mechanism in `neoc`*], [*Complexity*],
  [`@os` & `@link`], [OS bitmask + PE / Mach-O / ELF import emission], [$O(1)$ per item],
  [`vtable` & `Vtbl[V]`], [Flat slot table in `TypeMeta`; static COM descriptor + 2-insn thunk], [$O(1)$ per call/fn],
  [`objc` & `@ivar`], [Mach-O `__objc_selrefs` / `__objc_classrefs` + direct `objc_msgSend` GOT + lazy subclass init], [$O(1)$ per call/fn],
  [`Com[V]` / `ComRef[V]` / `Objc[T]`], [Affine move + `@drop` + `Copy` borrowed handles], [$O(1)$ per stmt],
  [`@requires` capabilities], [64-bit `forbids` / `needs` bitmask on `fn` and `fn(...)` types], [$O(1)$ per call],
  [`Volatile[T]`, `@shared` & `Ptr.checked`], [Linear field scan + volatile bulk copy + branchless ptr check], [$O("fields")$],
  [`from` out-params / derived len / `CStr` / `WStr`], [Direct call-site arg lowering + `Region` scratch + validity gate], [$O("args")$],
  [`@abi_verify`], [Opt-in sidecar `static_assert` emitter], [$O(N)$ opt-in],
)
