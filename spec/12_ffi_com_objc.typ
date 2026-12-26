#import "template.typ": *

= Native Interoperability: FFI, COM, and Objective-C

This chapter specifies Neolang's compilation profiles (`sandbox` and `native`) and its
native interoperability mechanisms for C libraries, COM and inline vtable interfaces,
Objective-C frameworks, execution-domain capabilities, and cross-process shared memory.

== Compilation Profiles, `unsafe:`, and Raw Pointers #status("Core v1")

#rule("ffi.profiles")[
  Every compilation targets one of two profiles:
  - *`sandbox` profile:* Rejects `extern:`, `unsafe:`, `Ptr[T]`, `vtable`, `Com[V]`,
    `ComRef[V]`, `Vtbl[V]`, `objc`, `Id[Tag]`, `Objc[Tag]`, `Volatile[T]`, `@link`,
    `@shared`, and `@fault_boundary` at compile time. External interaction uses safe host
    packages (`use host.window`, `use host.http`).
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
  `Ptr[T]` and `Ptr[void]` are 8-byte raw pointers available only in the `native` profile:
  - Dereferencing, indexing, and bulk fill/copy methods on `Ptr[T]` are not supported.
  - Pointer offsetting is available inside `unsafe:` blocks via `ptr.add(count: u64) -> Ptr[T]`
    (advancing by `count * size_of(T)` bytes; rejected on `Ptr[void]`) and
    `ptr.byte_add(bytes: u64) -> Ptr[T]` (advancing by `bytes` bytes for any `T`,
    including `Ptr[void]`).
  - Calling raw `extern:` functions, obtaining raw pointers via `slice.as_ptr()` or
    `str.as_ptr()`, offsetting pointers via `ptr.add(...)` or `ptr.byte_add(...)`,
    forming slices via `slice_from_raw_parts(ptr: Ptr[T], len: u64) -> [T]` or
    `slice_from_raw_parts_mut(ptr: Ptr[T], len: u64) -> mut [T]`, and allocating
    uninitialized `Copy` storage via `uninit()` MUST occur inside an `unsafe:` block.
  - `uninit()` is restricted to `Copy` types (rejected on affine or `@drop` types) and
    emits no zero-initialization writes for stack aggregates.
]

== Foreign Declarations (`extern:`), Linking (`@link`), and OS Targeting (`@os`)

#syntax[
```
ExternDecl :
    Attribute* "extern" ":" NEWLINE
    INDENT ExternFn+ DEDENT

ExternFn :
    Attribute* "fn" Identifier "(" ExternParamList? ")" ( "->" Type )? NEWLINE

ExternParam :
    Attribute* ( "out" | "mut" )? Identifier ":" Type ( "=" DerivedLenExpr )?

DerivedLenExpr :
      Identifier "." ( "len" | "byte_len" )
    | "min" "(" Identifier "." ( "len" | "byte_len" )
            ( "," Identifier "." ( "len" | "byte_len" ) )+ ")"
```
]

=== Target ABI and Boundary Sanitization

#rule("ffi.extern.abi")[
  Neolang targets 64-bit `x86_64` (SysV / Win64) and `AArch64` (AAPCS64). All `extern:`
  functions use the target platform's standard 64-bit C ABI. Parameters and return types
  in `extern:` declarations MUST be `AbiSafe` (primitives, `@repr(c)` structs of `AbiSafe`
  fields, `[T, N]` arrays of `AbiSafe` types, `@open` enums, `flags`, distinct `type`
  wrappers over `AbiSafe` types, `extern fn(...)` function pointers, `Ptr[T]`, `Ptr[void]`,
  `Com[V]`, `ComRef[V]`, `Id[Tag]`, `CStr`, or `WStr`), or lowered by a parameter contract
  (`ffi.extern.contracts`).
]

#rule("ffi.gate.sanitize")[
  Values returning from foreign code pass through a compiler-emitted validity gate at the
  call site:
  - Foreign `bool` returns (marshaled as `u8` or `i32`) are normalized with `val != 0`.
  - Foreign pointer and handle returns typed `Option[Ptr[T]]`, `Option[Com[V]]`,
    `Option[ComRef[V]]`, `Option[Id[Tag]]`, `Option[CStr]`, or `Option[WStr]` map `0` to
    `Option.None`.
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
  `@os(target)` (`macos`, `windows`, `linux`, or a comma-separated list such as
  `@os(macos, linux)`) scopes a top-level `extern:`, `fn`, `struct`, `const`, or `vtable`
  to the listed operating system(s):
  - All `@os(...)` declarations and function bodies are parsed and type-checked on every
    host platform.
  - Calling an `@os(X)` function from portable code or from a different `@os(Y)` function
    is a compile-time error (`ffi.cap.mask`).
  - Code generation and `@link(...)` imports are emitted only for items matching the active
    target OS.
]

```neo
@inline fn zero_ok(rc: i32) -> bool:    return rc == 0
@inline fn hresult_ok(hr: i32) -> bool: return hr >= 0

@ok(zero_ok)    type OSStatus = i32
@ok(hresult_ok) type HResult  = i32
@ok(zero_ok)    type TResult  = i32

@os(macos), link("CoreAudio.framework")
extern:
    fn audio_device_create_io_proc(
        dev: u32,
        @callback(async) proc: extern fn(u32, Ptr[void], Ptr[void], Ptr[void], Ptr[void], Ptr[void], Ptr[void]) -> i32,
        out proc_id: Ptr[void],
    ) -> OSStatus @cname("AudioDeviceCreateIOProcID")

@os(windows), link("ole32.dll")
extern:
    fn co_initialize_ex(reserved: Ptr[void], coinit: u32) -> HResult @cname("CoInitializeEx")
    fn co_uninitialize() @cname("CoUninitialize")

@os(windows), link("kernel32.dll")
extern:
    fn load_library_w(path: WStr) -> Option[Ptr[void]] @cname("LoadLibraryW")
    fn free_library(module: Ptr[void]) -> i32 @cname("FreeLibrary")

@os(linux), link("libasound.so.2")
extern:
    fn snd_pcm_open(out pcm: Ptr[void], name: CStr, stream: i32, mode: i32) -> i32
```

=== Parameter and Call Lowering Contracts #status("v2")

#rule("ffi.extern.contracts")[
  The following attributes lower at the call site in $O("args")$ time:
  - *Symbol name (`@cname("Symbol")`):* Binds a Neolang identifier to an exact foreign
    symbol name. When omitted, the Neolang identifier is used verbatim.
  - *Status types (`@ok(fn_name)`) & `out` parameters:* Annotating a distinct `AbiSafe`
    status type (`@ok(pred) type Status = Base`, where `pred` is a normal `fn(Base) -> bool`)
    lifts calls returning `Status` into a `Result` at the call site:
    - With no `out` parameters: returns `Result[void, Status]`.
    - With one or more `out name: T` parameters: allocates uninitialized stack storage for
      each `out` parameter, passes `Ptr[T]` to the callee, evaluates `pred(raw_ret)`, and
      returns `Result[T, Status]` (or `Result[(T1, T2, ...), Status]`), discarding
      uninitialized `out` slots on failure.
    - Plain return types without `@ok(...)` are not lifted.
  - *Derived slice lengths (`len: IntType = buf.len` / `buf.byte_len`):* A `[T]` or
    `mut [T]` parameter in `extern:` or `vtable` passes `buf.ptr` in its ABI slot and is
    valid only when referenced by a companion integer parameter (`= buf.len`,
    `= buf.byte_len`, or `= min(a.len, b.len, ...)`). Derived parameters are omitted at
    call sites, cannot be overridden manually, and perform a checked narrowing conversion
    when the target integer type is narrower than `u64`. Derived parameters may appear
    before, after, or non-adjacent to their slice parameter.
]

=== Foreign Strings and Scratch Regions (`CStr`, `WStr`, `Region.stack`) #status("v2")

#rule("ffi.strings.region")[
  `CStr` and `WStr` are 8-byte non-null, `Copy`, `AbiSafe` borrowed pointer types
  representing null-terminated byte (`Ptr[u8]`) and UTF-16 (`Ptr[u16]`) strings:
  - *Literals:* Compile-time string literals coerce to `CStr` in `.rodata`. Compile-time
    wide string literals (`w"..."`) coerce to `WStr` in `.rodata`.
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
  Foreign APIs taking a paired `(callback_fn, user_data)` argument MAY annotate the
  parameter with `@callback(sync)` or `@callback(async)`:
  - *`@callback(sync)`* accepts an inline closure capturing local variables on the stack
    and passes a static `extern "C"` thunk with the stack environment pointer. Captured
    references are valid only for the duration of the call.
  - *`@callback(async)`* accepts only a `Handle[T]`, `Ptr[T]`, or an owned `@drop`
    registration guard that unregisters the callback before freeing its state.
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
  - *COM mode (`@vtable(com, id = <const [u8, 16]>, ...)`):* Both `Com[V]` and `ComRef[V]`
    are 8-byte non-null pointers to a vtable pointer (`obj -> vtbl -> fn[slot]`):
    - `id` accepts any compile-time `[u8, 16]` constant, including plain byte arrays or the
      $O(1)$ compile-time intrinsics `guid("...")` (mixed-endian Microsoft GUID) and
      `uuid("...")` (big-endian RFC 4122 UUID).
    - A root COM `vtable` specifies `no_interface = <const i32>` (inherited by derived
      vtables) for the return code emitted by synthesized `QueryInterface` on miss.
    - `Com[V]` is an owned affine (non-`Copy`) handle with `@drop(com_release)` calling
      `release` on scope exit when not moved. Cloning calls `add_ref`.
    - `ComRef[V]` is a borrowed `Copy`, `AbiSafe` handle with no `add_ref` or `release`
      calls. `Com[V]` implicitly borrows as `ComRef[V]` at call sites and converts via
      `c.as_ref()` for `@repr(c)` C parameter structs (such as `ProcessData`).
    - Teardown order with dynamic libraries (`DynLib`) follows Neolang's LIFO field and
      local drop order (`mem.own.drop`): declaring `DynLib` before `Com[V]` fields ensures
      all COM interfaces are released before the library is unloaded.
  - *Inline mode (`@vtable(inline)` or `@vtable(inline, id = <const CStr>)`):* The struct
    stores data fields and function pointers directly (`obj -> fn[slot]`).
  - *Nullable slots (`@nullable`):* Calling a `@nullable fn` slot checks the slot pointer
    for null and returns `Option[Ret]` (or performs a no-op for `void` returns).
]

#rule("ffi.vtable.dispatch")[
  Calling a `vtable` slot via `V.slot(handle, args...)` or UFCS `handle.slot(args...)`
  resolves the slot index in $O(1)$ from Pass 1 `TypeMeta` and emits a single indirect
  call. Inherited slots from `Base` resolve to their prefix indices in $O(1)$.
]

#rule("ffi.vtable.query")[
  Capability queries are typed by target `vtable`:
  - `com_query[Target](src: ComRef[Base]) -> Result[Com[Target], i32]` invokes
    `query_interface` with `Target`'s compile-time `id` (`[u8, 16]`) and returns an owned
    `Com[Target]` on `0`.
  - `ext_query[Target](src: Ptr[InlineVtable]) -> Option[Ptr[Target]] from src` invokes
    `get_extension` with `Target`'s compile-time `id` (`CStr`) and ties the returned
    pointer to `src`'s lexical scope.
  - `with com_query[Target](src) as dst:` acquires `Target` on entry and calls `release`
    on every exit path.
]

```neo
@vtable(com, id = IID_FUNKNOWN, no_interface = K_NO_INTERFACE)
vtable FUnknown:
    fn query_interface(p: ComRef[FUnknown], iid: Ptr[[u8, 16]], out obj: Ptr[void]) -> TResult
    fn add_ref(p: ComRef[FUnknown]) -> u32
    fn release(p: ComRef[FUnknown]) -> u32

@vtable(com, id = IID_IAUDIO_PROCESSOR)
vtable IAudioProcessor : FUnknown:
    fn set_bus_arrangements(
        p: ComRef[IAudioProcessor],
        ins: [u64],  n_in: i32 = ins.len,
        outs: [u64], n_out: i32 = outs.len,
    ) -> TResult
    fn get_latency_samples(p: ComRef[IAudioProcessor]) -> u32
    fn setup_processing(p: ComRef[IAudioProcessor], setup: Ptr[ProcessSetup]) -> TResult
    fn set_processing(p: ComRef[IAudioProcessor], state: u8) -> TResult
    @requires(no_alloc, no_lock, no_io) fn process(p: ComRef[IAudioProcessor], mut data: Ptr[ProcessData]) -> TResult

@vtable(inline)
vtable ClapPlugin:
    desc: Ptr[ClapPluginDescriptor]
    plugin_data: Ptr[void]
    fn init(p: Ptr[ClapPlugin]) -> bool
    fn destroy(p: Ptr[ClapPlugin])
    @requires(no_alloc, no_lock, no_io) fn process(p: Ptr[ClapPlugin], data: Ptr[ClapProcess]) -> i32
    fn get_extension(p: Ptr[ClapPlugin], id: CStr) -> Ptr[void]
    @nullable fn on_main_thread(p: Ptr[ClapPlugin])

@vtable(inline, id = "clap.gui")
vtable ClapPluginGui:
    fn is_api_supported(p: Ptr[ClapPlugin], api: CStr, is_floating: bool) -> bool
    fn get_size(p: Ptr[ClapPlugin], out w: u32, out h: u32) -> bool
```

=== Implementing COM Objects (`Vtbl[V]` and `@com_fn`)

#rule("ffi.com.vtbl")[
  A `@repr(c)` struct exposes one or more COM interfaces by declaring a `Vtbl[V]` field
  for each interface:
  - Each `Vtbl[V]` field is an 8-byte pointer to the static vtable generated for
    `(Struct, field)`.
  - Top-level functions bind to vtable slots with `@com_fn(Struct.vtbl_field, V.slot_name)`
    and take `h: Ptr[Struct]` as their first parameter.
  - For any `Vtbl[V]` field at non-zero byte offset `delta = field_offset(Struct, vtbl_field)`,
    Pass 1.5 emits a 2-instruction tail-call thunk (`sub arg0, delta; jmp target`).
  - `QueryInterface` is synthesized at the end of Pass 1 over a static table of
    `(id, byte_offset)` pairs for all `Vtbl[V]` fields on `Struct`, mapping the root COM
    `vtable`'s `id` to offset `0` and returning its `no_interface` constant on miss.
  - `AddRef` and `Release` are synthesized automatically:
    - If `Struct` declares an `@com_refs` `Atomic[u32]` field, `AddRef` and `Release`
      perform atomic increment/decrement and invoke the struct's optional
      `@com_drop(fn_name)` cleanup function when the count reaches `0`.
    - If `Struct` has no `@com_refs` field (e.g., host-owned flat-array objects), `AddRef`
      and `Release` return `1`.
    - Any explicit `@com_fn(...)` binding overrides the synthesized default.
  - `com_init(mut s: Struct)` initializes all `Vtbl[V]` fields in `s`, and
    `com_ptr(s.vtbl_field) -> ComRef[V]` returns a borrowed interface pointer to that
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
fn vst3_perform_edit(h: Ptr[Vst3HostObj], id: u32, norm: f64) -> i32:
    queue_param_edit(h.slot, h.gen, id, norm)
    return 0

@com_fn(Vst3HostObj.frame, IPlugFrame.resize_view)
@requires(main_thread)
fn vst3_resize_view(h: Ptr[Vst3HostObj], view: ComRef[IPlugView], r: Ptr[ViewRect]) -> i32:
    queue_gui_resize(h.slot, h.gen, r.right - r.left, r.bottom - r.top)
    return 0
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
  - *Dispatch:* On `AArch64`, sends emit `objc_msgSend`. On `x86_64`, the compiler selects
    `objc_msgSend`, `objc_msgSend_stret`, or `objc_msgSend_fpret` from the return type's
    ABI classification. Instance methods are callable as `Name.method(obj, ...)` or via
    UFCS as `obj.method(...)`.
  - *Hot-loop `IMP` caching:* `objc_imp(obj, Name.method)` resolves `methodForSelector:`
    once and returns a typed `extern fn(...)` function pointer for direct calls inside
    inner loops (such as Metal command encoding).
  - *Subtyping and ownership:* `objc Child : Parent:` declares nominal subtyping so
    `Id[Child]` passes where `Id[Parent]` is expected. `Objc[Tag]` is an owned handle
    with `@drop(objc_release)`; `Id[Tag]` is a borrowed handle with zero retain/release
    calls. Autorelease pools use `with objc_autoreleasepool():`.
]

#rule("ffi.objc.subclass")[
  An `objc Name : Super:` block with function bodies defines a Neolang Objective-C
  subclass:
  - Registration is performed lazily on first use via one-time runtime initialization
    (`objc_allocateClassPair`, `class_addIvar`, `class_addMethod`,
    `objc_registerClassPair`), incurring zero app-startup overhead while producing the
    same runtime `objc_class` dispatch speed as static classes.
  - `@ivar(StateStruct)` attaches a plain Neolang struct as a real Objective-C instance
    variable on `Name`, with automatic cleanup in `dealloc`.
  - Each `fn` body carries `@sel("...")` and takes `(v: Id[Super], st: Ptr[StateStruct], ...)`
    explicitly (or `(v: Id[Super], ...)` when `@ivar` is omitted). The compiler emits a
    2-instruction ivar-offset thunk passing `st` directly.
  - `objc_super(Super.method, v, args...)` lowers directly to `objc_msgSendSuper`.
]

```neo
@os(macos), link("AppKit.framework")
objc NSView : NSObject:
    @sel("alloc")          fn alloc() -> Objc[NSView]
    @sel("initWithFrame:") fn init(own v: Objc[NSView], r: NSRect) -> Objc[NSView]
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
    fn is_flipped(v: Id[NSView], st: Ptr[ClipViewState]) -> bool:
        return true

    @sel("hitTest:")
    fn hit_test(v: Id[NSView], st: Ptr[ClipViewState], pt: NSPoint) -> Option[Id[NSView]]:
        if !rect_contains(st.clip_rect, pt):
            return Option.None
        return objc_super(NSView.hit_test, v, pt)
```

== Execution-Domain Capabilities (`@requires` Bitmask) #status("v2")

#rule("ffi.cap.mask")[
  Every function stores two 64-bit capability masks in its Pass 1 symbol entry:
  - `forbids: u64` — disallowed operations (`no_alloc`, `no_lock`, `no_io`).
  - `needs: u64` — required caller capabilities (`main_thread`, `com_sta`, `com_mta`,
    `offthread`, `os_macos`, `os_windows`, `os_linux`).

  At each call site inside a lexical scope with active masks `(scope_forbids, scope_grants)`:
  - If `(callee.uses & scope_forbids) != 0`, compilation fails.
  - If `(callee.needs & ~scope_grants) != 0`, compilation fails.

  Function pointer types MAY carry optional `@requires(...)` masks (such as
  `@requires(no_alloc, no_lock, no_io) fn(mut [f32])`). Assigning a function to a
  qualified `fn(...)` pointer checks compatibility against the target mask in $O(1)$, and
  indirect calls check the pointer type's mask against the active scope in $O(1)$.
]

#rule("ffi.cap.mint")[
  Domain capabilities are granted lexically by `@with` functions annotated `@grants(cap)`:
  - `with com_sta():` calls `CoInitializeEx(..., COINIT_APARTMENTTHREADED)` on entry, adds
    `com_sta` to `scope_grants`, and calls `CoUninitialize()` on exit.
  - `dispatch_main(...)` grants `main_thread` inside its `@callback(sync)` body.
  - A function annotated `@requires(cap)` or `@os(target)` grants that capability inside
    its own body and propagates the requirement to its callers.
]

== Volatile Memory, `@shared` Structs, and Binary Overlays #status("v2")

#rule("ffi.volatile")[
  `Volatile[T]` (for any fixed-size POD type `T`) represents externally mutable storage
  such as cross-process shared memory, DMA buffers, or memory-mapped I/O registers:
  - Plain immutable or mutable slice borrows (`[T]`, `mut [T]`) cannot be formed directly
    into `Volatile[T]` storage.
  - Scalar accesses use `v.load() -> T` and `v.store(val: T)` (single volatile load/store).
  - Bulk transfers use `volatile_copy_in(mut dst: mut [T], src: [Volatile[T], N], count: u64)`
    and `volatile_copy_out(mut dst: [Volatile[T], N], src: [T], count: u64)`, lowering to
    SIMD volatile/monotonic bulk loads and stores.
]

#rule("ffi.shared.struct")[
  `@shared` on a `struct` implies `@repr(c)` and enforces three Pass 1 rules in
  $O("fields")$:
  - Every field MUST be a fixed-size POD primitive, `Atomic[T]`, `Volatile[T]`, or another
    `@shared` struct or fixed array. Pointers, slices, `String`, `Vec`, and `@drop` types
    are rejected.
  - Every field's byte offset MUST equal the exact end offset of the previous field
    (`offset == prev_end`). Implicit alignment padding is a compile-time error; explicit
    `_pad: [u8, K]` fields are required.
  - Every non-`Atomic` field inside a `@shared` struct is implicitly treated as
    `Volatile[T]` (disallowing direct slice borrows and lowering reads, writes, and bulk
    copies through `ffi.volatile`).
]

#rule("ffi.overlay")[
  Two $O(1)$ zero-copy view primitives support variable-length foreign records:
  - *Flexible array members (`@flex(len = field_name)`):* A trailing slice field on a
    `@repr(c)` struct yields a lexically scoped `view` slice (`from hdr`) at
    `ptr + field_offset` of length `hdr.field_name`.
  - *Size-checked header overlays (`overlay_as[Variant](hdr, expected_tag)`):* Checks
    `hdr.tag == expected_tag && hdr.size >= size_of(Variant)` and returns
    `Option[Ptr[Variant]]`.
]

== Fault Boundaries and Sidecar ABI Verification #status("v2")

#rule("ffi.fault")[
  A `@fault_boundary` block wraps a foreign call to catch hardware faults (access
  violations, divide-by-zero, illegal instructions) and returns
  `Result[T, ForeignFault]`:
  - Inside a `@fault_boundary` expression, acquiring locks and creating or moving owned
    non-`Copy` / `@drop` locals are compile-time errors. Only `Copy` / `AbiSafe` / `@shared`
    values may cross the boundary.
  - Lowers to Win64 SEH (`__try`/`__except`) on Windows and thread-local Mach exception or
    `sigaltstack` recovery on macOS and Linux.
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
  [`vtable` & `Vtbl[V]`], [Flat slot table in `TypeMeta`; constant `offsetof` + 2-insn thunk], [$O(1)$ per call/fn],
  [`objc` & `@ivar`], [Mach-O `__objc_selrefs` / `__objc_classrefs` + lazy subclass init + ivar thunk], [$O(1)$ per call/fn],
  [`Com[V]` / `ComRef[V]` / `Objc[T]`], [Affine move + `@drop` + `Copy` borrowed handles], [$O(1)$ per stmt],
  [`@requires` capabilities], [64-bit `forbids` / `needs` bitmask on `fn` and `fn(...)` types], [$O(1)$ per call],
  [`Volatile[T]`, `@shared` & `@overlay`], [Linear field scan + volatile bulk ops], [$O("fields")$],
  [`out` / derived len / `CStr` / `WStr`], [Direct call-site arg lowering + `Region` scratch + validity gate], [$O("args")$],
  [`@abi_verify`], [Opt-in sidecar `static_assert` emitter], [$O(N)$ opt-in],
)
