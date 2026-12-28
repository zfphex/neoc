//! Integration & execution tests for Chapter 12 (FFI, COM, ObjC, Capabilities,
//! Volatile/@shared, Overlays, Fault Isolation, ABI Verification) and inline
//! `Atomic[T]` / `Shared[T]` (`spec/08`, `spec/12`).

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::{compile_file, compile_source, generate_abi_verify_cpp, run_abi_verify};
use neoc::link::jit::JitMemory;

fn native_opts() -> CompileOptions {
    CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    }
}

fn sandbox_opts() -> CompileOptions {
    CompileOptions {
        profile: CompileProfile::Sandbox,
        ..CompileOptions::default()
    }
}

fn run_jit_i32(src: &str) -> i32 {
    let prog = compile_source("ffi_v2_test.neo", src, native_opts())
        .unwrap_or_else(|e| panic!("compile failed:\n{}", e.render()));
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_code(&prog.linked.code).expect("JIT load");
    jit.call_i32(entry)
}

fn expect_compile_err(src: &str, opts: CompileOptions, expected_substr: &str) {
    match compile_source("ffi_v2_neg.neo", src, opts) {
        Ok(_) => panic!("expected compile error containing `{expected_substr}`, but succeeded"),
        Err(err) => {
            let rendered = err.render();
            assert!(
                rendered.contains(expected_substr),
                "expected error containing `{expected_substr}`, got:\n{rendered}"
            );
        }
    }
}

#[test]
fn inline_atomic_layout_and_shared_handle() {
    let src = r#"
struct Wrapper:
    counter: Atomic[u32]
    tag: u32 = 7

type A32 = Atomic[u32]
type A64 = Atomic[u64]
type ABool = Atomic[bool]

fn main() -> i32:
    assert(size_of(A32) == 4)
    assert(size_of(A64) == 8)
    assert(size_of(ABool) == 1)

    w = Wrapper(..default)
    assert(w.counter.load(Ordering.Acquire) == 0)
    w.counter.fetch_add(11, Ordering.AcqRel)
    assert(w.counter.load(Ordering.Acquire) == 11)

    s = Shared[Wrapper](Wrapper(..default))
    s2 = s.share()
    s.counter.fetch_add(19, Ordering.AcqRel)
    assert(s2.counter.load(Ordering.Acquire) == 19)
    assert(s2.tag == 7)
    return (s2.counter.load(Ordering.Acquire) + s2.tag) as i32
"#;
    assert_eq!(run_jit_i32(src), 26);
}

#[test]
fn volatile_load_store_and_slice_borrow_rejection() {
    let src = r#"
fn main() -> i32:
    mut v = Volatile[u32](10)
    unsafe:
        assert(v.load() == 10)
        v.store(42)
        return v.load() as i32
"#;
    assert_eq!(run_jit_i32(src), 42);

    expect_compile_err(
        r#"
fn bad(mut arr: [Volatile[u32], 4]):
    sl = arr.as_mut_slice()
    let _ = sl
"#,
        native_opts(),
        "Volatile",
    );
    expect_compile_err(
        r#"
fn bad(arr: [Volatile[u32], 4]):
    sl = arr[0..2]
    let _ = sl
"#,
        native_opts(),
        "Volatile",
    );
    // Element type mismatch in `volatile_copy` must be rejected by sema.
    expect_compile_err(
        r#"
fn bad():
    mut dst: [i32, 4] = [0, 0, 0, 0]
    src: [f64, 4] = [1.0, 2.0, 3.0, 4.0]
    unsafe:
        volatile_copy(dst.as_mut_slice(), src, 4)
"#,
        native_opts(),
        "element type mismatch",
    );
}

#[test]
fn contextual_keywords_valid_as_identifiers() {
    let src = r#"
struct Cfg:
    flags: i32 = 1
    view: i32 = 2
    vtable: i32 = 3
    objc: i32 = 4

fn sum_ctx(flags: i32, view: i32, vtable: i32, objc: i32) -> i32:
    return flags + view + vtable + objc

fn main() -> i32:
    c = Cfg(..default)
    return sum_ctx(c.flags, c.view, c.vtable, c.objc)
"#;
    assert_eq!(run_jit_i32(src), 10);
}

#[test]
fn raw_ptr_read_write_index_field_and_mutability() {
    let src = r#"
@repr(c)
struct Pair:
    x: i32 = 0
    y: i32 = 0

fn main() -> i32:
    mut arr: [i32, 3] = [10, 20, 30]
    mut p = Pair(x: 3, y: 4)
    mut res: i32 = 0
    unsafe:
        ap = arr.as_mut_slice().as_mut_ptr()
        ap[1] = 25
        res += ap[0] + ap[1] + ap[2]
        pp = p.as_mut_ptr()
        res += pp.x + pp.y
        mut v: i32 = 7
        vp = v.as_mut_ptr()
        vp.write(9)
        res += vp.read()
    return res
"#;
    assert_eq!(run_jit_i32(src), 10 + 25 + 30 + 3 + 4 + 9);

    // Immutable Ptr[i32] rejects `.write(...)`
    expect_compile_err(
        r#"
fn main():
    x: i32 = 1
    unsafe:
        p = x.as_ptr()
        p.write(2)
"#,
        native_opts(),
        "mut Ptr[T]",
    );
}

#[test]
fn region_stack_cstr_wstr_and_contextual_wide_literals() {
    let src = r#"
fn take_wstr(w: WStr) -> i32:
    unsafe:
        wp = w as Ptr[u16]
        assert(wp[0] == 90)
        assert(wp[1] == 0)
        return wp[0] as i32

fn main() -> i32:
    mut scratch = Region.stack[256]()
    cs = scratch.cstr("hi")
    ws = scratch.wstr("AB")
    mut sum: i32 = 0
    unsafe:
        cp = cs as Ptr[u8]
        assert(cp[0] == 104)
        assert(cp[1] == 105)
        assert(cp[2] == 0)
        wp = ws as Ptr[u16]
        assert(wp[0] == 65)
        assert(wp[1] == 66)
        assert(wp[2] == 0)
        sum = (cp[0] as i32) + (wp[0] as i32) + take_wstr("Z")
    return sum
"#;
    assert_eq!(run_jit_i32(src), 104 + 65 + 90);
}

#[test]
fn volatile_copy_and_ptr_checked() {
    let src = r#"
@repr(c)
struct EvHdr:
    size: u32 = 0
    kind: u16 = 0
    _pad: u16 = 0

@repr(c)
struct EvNote:
    hdr: EvHdr
    key: i32 = 0

fn main() -> i32:
    mut src_arr: [f32, 4] = [1.0, 2.0, 3.0, 4.0]
    mut dst_arr: [f32, 4] = [0.0, 0.0, 0.0, 0.0]
    unsafe:
        volatile_copy(dst_arr.as_mut_slice(), src_arr, 4)
    assert(dst_arr[0] == 1.0 && dst_arr[3] == 4.0)

    mut ev = EvNote(hdr: EvHdr(size: size_of(EvNote) as u32, kind: 5, _pad: 0), key: 60)
    mut out: i32 = 0
    unsafe:
        hp = ev.as_ptr() as Ptr[EvHdr]
        if hp.kind == 5:
            if ptr_checked[EvNote](hp, hp.size) is Some(n):
                out = n.key
        # Too small -> None
        if ptr_checked[EvNote](hp, 4 as u32) is Some(_):
            out = -1
        # Null pointer -> None
        null_p = 0 as Ptr[EvHdr]
        if ptr_checked[EvNote](null_p, 64 as u32) is Some(_):
            out = -2
    return out
"#;
    assert_eq!(run_jit_i32(src), 60);
}

#[test]
fn open_enum_requires_wildcard_arm() {
    expect_compile_err(
        r#"
@open
enum Status : i32:
    Ok = 0
    Err = 1

fn check(s: Status) -> i32:
    match s:
        Status.Ok: return 1
        Status.Err: return 2
"#,
        native_opts(),
        "@open",
    );
}

#[test]
fn os_and_capability_masks_enforced() {
    // Calling @os(windows) from portable fn fails
    expect_compile_err(
        r#"
@os(windows)
fn win_only() -> i32:
    return 1

fn portable() -> i32:
    return win_only()
"#,
        native_opts(),
        "incompatible OS scope",
    );

    // Calling @requires(main_thread) without grant fails
    expect_compile_err(
        r#"
@requires(main_thread)
fn ui_only():
    return

fn worker():
    ui_only()
"#,
        native_opts(),
        "capability",
    );

    // Heap allocation inside @requires(no_alloc) fails
    expect_compile_err(
        r#"
@requires(no_alloc)
fn audio_cb():
    mut v = Vec[i32]()
    v.push(1)
"#,
        native_opts(),
        "no_alloc",
    );
}

#[test]
fn try_fault_recovers_ok_and_sigsegv() {
    let src = r#"
struct Ctx:
    ptr: Ptr[i32]
    val: i32
    out: i32

@requires(no_lock)
fn good_fn(mut c: Ctx):
    c.out = c.val + 2

@requires(no_lock)
fn crash_fn(mut c: Ctx):
    unsafe:
        c.out = c.ptr.read()

fn main() -> i32:
    mut c1 = Ctx(ptr: 0 as Ptr[i32], val: 40, out: 0)
    mut r1: i32 = 0
    match try_fault(good_fn, c1):
        Ok(_): r1 = c1.out
        Err(_): r1 = -1

    mut c2 = Ctx(ptr: 0 as Ptr[i32], val: 0, out: 0)
    mut faulted: i32 = 0
    match try_fault(crash_fn, c2):
        Ok(_): faulted = 0
        Err(_): faulted = 1

    return r1 + faulted
"#;
    assert_eq!(run_jit_i32(src), 43);
}

#[test]
fn abi_verify_generates_static_asserts() {
    let src = r#"
@repr(c), abi_verify("my_header.h", "C::MyStruct")
struct MyStruct:
    @cname("firstField")
    first_field: u32 = 0
    second: u64 = 0
"#;
    let prog = compile_source("abi.neo", src, native_opts()).expect("compile");
    let (cpp, count) = generate_abi_verify_cpp(&prog.index);
    assert_eq!(count, 1);
    assert!(cpp.contains("#include <my_header.h>"));
    assert!(cpp.contains("static_assert(sizeof(C::MyStruct) == 16"));
    assert!(cpp.contains("static_assert(alignof(C::MyStruct) == 8"));
    assert!(cpp.contains("static_assert(offsetof(C::MyStruct, firstField) == 0"));
    assert!(cpp.contains("static_assert(offsetof(C::MyStruct, second) == 8"));
}

#[test]
fn sandbox_profile_rejects_ffi_constructs() {
    for (snippet, needle) in [
        ("fn f(v: Volatile[u32]):\n    return\n", "sandbox"),
        ("@vtable(inline)\nvtable V:\n    fn f(p: Ptr[V])\n", "sandbox"),
        ("objc Foo:\n    @sel(\"x\")\n    fn x()\n", "sandbox"),
        ("fn f(p: mut Ptr[u8]):\n    return\n", "sandbox"),
    ] {
        expect_compile_err(snippet, sandbox_opts(), needle);
    }
}


#[test]
fn com_object_multi_interface_thunks_qi_and_refcount() {
    let src = r#"
const IID_UNK: [u8, 16] = uuid("00000000-0000-0000-C000-000000000046")
const IID_A: [u8, 16] = uuid("11111111-2222-3333-4444-555555555555")
const IID_B: [u8, 16] = uuid("66666666-7777-8888-9999-AAAAAAAAAAAA")
const K_NO_INTERFACE: i32 = -2147467262

@vtable(com, id(IID_UNK), no_interface(K_NO_INTERFACE))
vtable IUnk:
    fn query_interface(p: ComRef[IUnk], iid: Ptr[[u8, 16]], out: mut Ptr[Ptr[void]]) -> i32
    fn add_ref(p: ComRef[IUnk]) -> u32
    fn release(p: ComRef[IUnk]) -> u32

@vtable(com, id(IID_A))
vtable IAlpha : IUnk:
    fn get_a(p: ComRef[IAlpha], delta: i32) -> i32

@vtable(com, id(IID_B))
vtable IBeta : IUnk:
    fn get_b(p: ComRef[IBeta], mult: i32) -> i32

@repr(c), com_drop(host_drop)
struct HostObj:
    a_vtbl: Vtbl[IAlpha]
    b_vtbl: Vtbl[IBeta]
    @com_refs
    refs: Atomic[u32]
    val: i32
    dropped: mut Ptr[i32]

@com_fn(HostObj.a_vtbl, IAlpha.get_a)
fn host_get_a(h: HostObj, delta: i32) -> i32:
    return h.val + delta

@com_fn(HostObj.b_vtbl, IBeta.get_b)
fn host_get_b(h: HostObj, mult: i32) -> i32:
    return h.val * mult

fn host_drop(mut h: HostObj):
    unsafe:
        h.dropped.write(99)

fn main() -> i32:
    mut drop_flag: [i32, 1] = [0]
    mut total: i32 = 0
    unsafe:
        mut obj = HostObj(
            a_vtbl: uninit(),
            b_vtbl: uninit(),
            refs: Atomic[u32](1),
            val: 10,
            dropped: drop_flag.as_mut_slice().as_mut_ptr(),
        )
        com_init(obj)
        a_ref = com_ptr(obj.a_vtbl)
        b_ref = com_ptr(obj.b_vtbl)
        total += a_ref.get_a(5)   # 15
        total += b_ref.get_b(3)   # 30 (uses non-zero offset adjustment thunk!)
        # Synthesized QueryInterface from IAlpha -> IBeta
        match com_query[IBeta](a_ref):
            Ok(b_owned):
                total += b_owned.get_b(2) # 20 (and b_owned drops on scope exit, decrementing refs)
            Err(_):
                return -1
        # Release final ref -> triggers @com_drop(host_drop)
        rem = a_ref.release()
        assert(rem == 0)
    assert(drop_flag[0] == 99)
    return total + drop_flag[0]
"#;
    assert_eq!(run_jit_i32(src), 15 + 30 + 20 + 99);
}

#[test]
fn inline_vtable_nullable_non_void_and_derived_len() {
    let src = r#"
@vtable(inline)
vtable MyOps:
    fn sum_buf(p: Ptr[MyOps], buf: [i32], n: i32 = buf.len) -> i32
    @nullable
    fn maybe_add(p: Ptr[MyOps], x: i32) -> i32

@repr(c)
struct MyOpsImpl:
    sum_buf: fn(Ptr[MyOps], Ptr[i32], i32) -> i32
    maybe_add: Ptr[void]

fn impl_sum(p: Ptr[MyOps], data: Ptr[i32], n: i32) -> i32:
    mut acc: i32 = 0
    mut i: i32 = 0
    unsafe:
        loop i < n:
            acc += data[i as u64]
            i += 1
    return acc

fn impl_add(p: Ptr[MyOps], x: i32) -> i32:
    return x + 100

fn main() -> i32:
    mut arr: [i32, 3] = [4, 5, 6]
    mut ops = MyOpsImpl(
        sum_buf: impl_sum,
        maybe_add: 0 as Ptr[void],
    )
    mut res: i32 = 0
    unsafe:
        p = ops.as_ptr() as Ptr[MyOps]
        res += p.sum_buf(arr.as_mut_slice())
        if p.maybe_add(7) is Some(v):
            res += v
        else:
            res += 1
        ops.maybe_add = impl_add as Ptr[void]
        if p.maybe_add(7) is Some(v):
            res += v
    return res
"#;
    assert_eq!(run_jit_i32(src), 15 + 1 + 107);
}

#[test]
fn try_fault_aggregate_ctx_writeback() {
    let src = r#"
struct Pair64:
    a: i64
    b: i64

struct Ctx:
    base: i64
    pair: Pair64

@requires(no_lock)
fn make_pair(mut c: Ctx):
    c.pair = Pair64(a: c.base + 10, b: c.base + 20)

fn main() -> i32:
    mut c = Ctx(base: 5, pair: Pair64(a: 0, b: 0))
    match try_fault(make_pair, c):
        Ok(_): return (c.pair.a + c.pair.b) as i32
        Err(_): return -1
"#;
    assert_eq!(run_jit_i32(src), 40);
}

#[test]
fn requires_no_alloc_enforced_on_direct_calls() {
    let err = compile_source(
        "cap_diag.neo",
        r#"
fn helper_may_alloc() -> i32:
    return 1

@requires(no_alloc)
fn audio_cb() -> i32:
    return helper_may_alloc()
"#,
        native_opts(),
    )
    .err()
    .expect("must fail")
    .render();
    assert!(err.contains("no_alloc"), "got:\n{err}");
    assert!(
        !err.contains("main_thread"),
        "forbids mask must not collide with needs mask:\n{err}"
    );
}

#[test]
fn fn_ptr_requires_masks_enforced() {
    // Function without `@requires(no_alloc)` cannot be assigned to `@requires(no_alloc)` fn ptr type.
    expect_compile_err(
        r#"
@requires(no_alloc)
type RtFn = fn(i32) -> i32

fn may_alloc(x: i32) -> i32:
    return x + 1

fn main() -> i32:
    f: RtFn = RtFn(may_alloc)
    return f(1)
"#,
        native_opts(),
        "RtFn",
    );

    // Calling a `@requires(main_thread)` fn ptr from a non-main_thread fn fails.
    expect_compile_err(
        r#"
@requires(main_thread)
type UiFn = fn(i32) -> i32

fn worker(f: UiFn) -> i32:
    return f(1)
"#,
        native_opts(),
        "capability",
    );

    // Valid `@requires(no_alloc)` assignment and indirect call succeeds.
    let src = r#"
@requires(no_alloc)
type RtFn = fn(i32) -> i32

@requires(no_alloc)
fn dsp_step(x: i32) -> i32:
    return x * 3

@requires(no_alloc)
fn run_dsp(f: RtFn, x: i32) -> i32:
    return f(x)

fn main() -> i32:
    f = RtFn(dsp_step)
    return run_dsp(f, 14)
"#;
    assert_eq!(run_jit_i32(src), 42);
}

#[test]
fn trampoline_pool_acquire_dispatch_and_drop() {
    let src = r#"
@trampoline(2)
type RawCb = extern fn(i32) -> i32

fn my_handler(ctx: Ptr[i32], x: i32) -> i32:
    unsafe:
        return ctx.read() + x

fn main() -> i32:
    mut c1: i32 = 100
    mut c2: i32 = 200
    mut total: i32 = 0
    unsafe:
        p1 = c1.as_ptr() as Ptr[void]
        p2 = c2.as_ptr() as Ptr[void]
        if RawCb.acquire(my_handler, p1) is Some(s1):
            f1 = s1.fn_ptr() as extern fn(i32) -> i32
            total += f1(5)
            if RawCb.acquire(my_handler, p2) is Some(s2):
                f2 = s2.fn_ptr() as extern fn(i32) -> i32
                total += f2(7)
                # Pool capacity is 2 -> 3rd acquire must return None
                if RawCb.acquire(my_handler, p1) is Some(_):
                    return -1
        # s1 and s2 were dropped above -> acquiring again must succeed!
        if RawCb.acquire(my_handler, p1) is Some(s3):
            f3 = s3.fn_ptr() as extern fn(i32) -> i32
            total += f3(1)
        else:
            return -2
    return total
"#;
    assert_eq!(run_jit_i32(src), 105 + 207 + 101);
}

#[test]
fn dynlib_std_module_open_and_sym() {
    #[cfg(target_os = "macos")]
    let lib_path = "/usr/lib/libSystem.B.dylib";
    #[cfg(target_os = "linux")]
    let lib_path = "libc.so.6";
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    let lib_path = "";

    if lib_path.is_empty() {
        return;
    }
    let src = format!(
        r#"use dynlib

fn main() -> i32:
    mut ok: i32 = 0
    unsafe:
        if dynlib_open("{lib_path}") is Some(lib):
            if lib.sym("abs") is Some(p):
                f = p as extern fn(i32) -> i32
                ok = f(-42)
        if dynlib_open("/nonexistent/lib_does_not_exist_12345.dylib") is Some(_):
            return -1
    return ok
"#
    );
    let tmp_dir = std::env::temp_dir().join(format!("neoc_dynlib_test_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&tmp_dir);
    let neo_path = tmp_dir.join("test_dynlib.neo");
    std::fs::write(&neo_path, &src).expect("write test_dynlib.neo");
    let prog = compile_file(&neo_path, native_opts())
        .unwrap_or_else(|e| panic!("compile_file failed:\n{}", e.render()));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_code(&prog.linked.code).expect("JIT load");
    assert_eq!(jit.call_i32(entry), 42);
}

#[test]
fn objc_real_execution_subclass_ivar_and_macho_fixups() {
    let src = r#"
@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]
    @sel("init")
    fn init(own v: Objc[NSObject]) -> Objc[NSObject]
    @sel("hash")
    fn hash(v: Id[NSObject]) -> u64
    @sel("isEqual:")
    fn is_equal(v: Id[NSObject], other: Id[NSObject]) -> bool

@os(macos)
struct CounterState:
    value: i32 = 0

@os(macos), ivar(CounterState)
objc NeoCounterObj : NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NeoCounterObj]
    @sel("init")
    fn init(own v: Objc[NeoCounterObj]) -> Objc[NeoCounterObj]
    @sel("bumpBy:")
    fn bump_by(v: Id[NSObject], mut st: CounterState, delta: i32) -> i32:
        st.value += delta
        return st.value
    @sel("hash")
    fn hash(v: Id[NSObject], st: CounterState) -> u64:
        unsafe:
            base = objc_super(NSObject.hash, v)
            return base + (st.value as u64)

@os(macos)
fn run_objc() -> i32:
    mut out: i32 = 0
    unsafe:
        obj = NSObject.init(NSObject.alloc())
        assert(obj.is_equal(obj))
        assert(obj.hash() != 0)
        c = NeoCounterObj.init(NeoCounterObj.alloc())
        r1 = c.bump_by(10)
        r2 = c.bump_by(32)
        assert(r1 == 10 && r2 == 42)
        assert(c.hash() != 0)
        out = r2
    return out

@os(macos)
fn main() -> i32:
    return run_objc()
"#;
    // Verify AOT Mach-O emits real chained fixups for `_OBJC_CLASS_$_NSObject`,
    // `__objc_selrefs` rebases, direct `_objc_msgSend` GOT import, and excludes Neolang subclass from `__objc_classrefs`.
    let mut opts = native_opts();
    opts.target_os = neoc::config::TargetOs::MacOs;
    opts.aot = true;
    let prog = compile_source("objc_test.neo", src, opts)
        .unwrap_or_else(|e| panic!("compile failed:\n{}", e.render()));
    assert!(prog.linked.objc_selectors.contains(&"alloc".to_string()));
    assert!(prog.linked.objc_selectors.contains(&"isEqual:".to_string()));
    assert!(prog.linked.objc_classes.iter().any(|(c, _)| c == "NSObject"));
    assert!(!prog.linked.objc_classes.iter().any(|(c, _)| c == "NeoCounterObj"));
    assert!(!prog.linked.objc_selref_patches.is_empty());
    assert!(!prog.linked.objc_classref_patches.is_empty());
    assert!(prog.linked.imports.iter().any(|i| {
        i.name == "objc_msgSend" && i.lib == neoc::link::ImportLib::Named("libobjc.A.dylib".into())
    }));
    assert!(!prog.linked.imports.iter().any(|i| i.name == "rt_objc_msg_send_ptr"));

    let macho = neoc::link::emit_macho_64(&prog.linked);
    assert!(macho.windows(15).any(|w| w == b"__objc_methname"));
    assert!(macho.windows(14).any(|w| w == b"__objc_selrefs"));
    assert!(macho.windows(16).any(|w| w == b"__objc_classrefs"));
    assert!(macho.windows(16).any(|w| w == b"__objc_imageinfo"));
    assert!(macho.windows(22).any(|w| w == b"_OBJC_CLASS_$_NSObject"));

    // Execute real Objective-C messages, `@ivar` state mutation, `objc_super`, and `std.objc` autoreleasepool on macOS!
    #[cfg(target_os = "macos")]
    {
        assert_eq!(run_jit_i32(src), 42);
        let pool_src = "use objc\n\n@os(macos)\nfn main() -> i32:\n    with objc_autoreleasepool():\n        return 7\n";
        let tmp_dir = std::env::temp_dir().join(format!("neoc_objc_pool_{}", std::process::id()));
        let _ = std::fs::create_dir_all(&tmp_dir);
        let neo_path = tmp_dir.join("test_pool.neo");
        std::fs::write(&neo_path, pool_src).expect("write test_pool.neo");
        let pool_prog = compile_file(&neo_path, native_opts())
            .unwrap_or_else(|e| panic!("compile_file failed:\n{}", e.render()));
        let _ = std::fs::remove_dir_all(&tmp_dir);
        let entry = pool_prog.linked.entry_offset.expect("missing main");
        let jit = JitMemory::from_code(&pool_prog.linked.code).expect("JIT load");
        assert_eq!(jit.call_i32(entry), 7);
    }
}

#[test]
fn link_libs_emitted_for_macho_elf_and_pe() {
    // ELF64 AOT: PT_INTERP + DT_NEEDED + .dynsym + .rela.dyn GOT binding
    let linux_src = r#"
@os(linux), link("libasound.so.2")
extern:
    fn snd_pcm_open(pcm: mut Ptr[Ptr[void]], name: CStr, stream: i32, mode: i32) -> i32

@os(linux)
fn call_alsa() -> i32:
    mut p: Ptr[void] = 0 as Ptr[void]
    unsafe:
        return snd_pcm_open(p.as_mut_ptr(), "default", 0, 0)

@os(linux)
fn main() -> i32:
    return call_alsa()
"#;
    let mut lopts = native_opts();
    lopts.target_os = neoc::config::TargetOs::Linux;
    lopts.aot = true;
    let lprog = compile_source("linux_link.neo", linux_src, lopts).expect("compile linux");
    assert!(lprog.linked.link_libs.iter().any(|(t, _)| t == "libasound.so.2"));
    assert!(lprog.linked.imports.iter().any(|i| i.name == "snd_pcm_open"));
    let elf = neoc::link::emit_elf_64(&lprog.linked);
    assert_eq!(&elf[0..4], b"\x7fELF");
    assert!(elf.windows(14).any(|w| w == b"libasound.so.2"));
    assert!(elf.windows(12).any(|w| w == b"snd_pcm_open"));
    assert!(elf.windows(10).any(|w| w == b"/ld-linux-"));

    // PE32+ AOT: real `ole32.dll` import descriptor with `CoUninitialize` Hint/Name entry
    let win_src = r#"
@os(windows), link("ole32.dll")
extern:
    fn CoUninitialize()

@os(windows)
fn call_win():
    unsafe:
        CoUninitialize()

@os(windows)
fn main() -> i32:
    call_win()
    return 0
"#;
    let mut wopts = native_opts();
    wopts.target_os = neoc::config::TargetOs::Windows;
    wopts.target = neoc::config::TargetArch::X86_64;
    wopts.aot = true;
    let wprog = compile_source("win_link.neo", win_src, wopts).expect("compile win");
    assert!(wprog.linked.link_libs.iter().any(|(t, _)| t == "ole32.dll"));
    assert!(wprog.linked.imports.iter().any(|i| {
        i.name == "CoUninitialize" && i.lib == neoc::link::ImportLib::Named("ole32.dll".into())
    }));
    let pe = neoc::link::emit_pe_64(&wprog.linked);
    assert_eq!(&pe[0..2], b"MZ");
    assert!(pe.windows(9).any(|w| w == b"ole32.dll"));
    assert!(pe.windows(14).any(|w| w == b"CoUninitialize"));

    // Mach-O AOT: real `CoreAudio.framework` LC_LOAD_DYLIB + `_AudioObjectShow` chained fixup
    let mac_src = r#"
@os(macos), link("CoreAudio.framework")
extern:
    fn AudioObjectShow(id: u32)

@os(macos)
fn call_mac():
    unsafe:
        AudioObjectShow(1)

@os(macos)
fn main() -> i32:
    call_mac()
    return 0
"#;
    let mut mopts = native_opts();
    mopts.target_os = neoc::config::TargetOs::MacOs;
    mopts.aot = true;
    let mprog = compile_source("mac_link.neo", mac_src, mopts).expect("compile mac");
    assert!(mprog.linked.link_libs.iter().any(|(t, _)| t == "CoreAudio.framework"));
    assert!(mprog.linked.imports.iter().any(|i| {
        i.name == "AudioObjectShow"
            && i.lib == neoc::link::ImportLib::Named("CoreAudio.framework".into())
    }));
    let macho = neoc::link::emit_macho_64(&mprog.linked);
    let fw = b"/System/Library/Frameworks/CoreAudio.framework/CoreAudio";
    assert!(macho.windows(fw.len()).any(|w| w == fw));
    assert!(macho.windows(16).any(|w| w == b"_AudioObjectShow"));
}

#[test]
fn abi_verify_vtable_checks_slots() {
    let src = r#"
@vtable(inline), abi_verify("clap/plugin.h", "clap_plugin")
vtable ClapPlugin:
    desc: Ptr[void]
    fn init(p: Ptr[ClapPlugin]) -> bool
"#;
    let prog = compile_source("abi_vt.neo", src, native_opts()).expect("compile");
    let (cpp, count) = generate_abi_verify_cpp(&prog.index);
    assert_eq!(count, 1);
    assert!(cpp.contains("static_assert(sizeof(clap_plugin) == 16"));
    assert!(cpp.contains("static_assert(offsetof(clap_plugin, desc) == 0"));
    assert!(cpp.contains("static_assert(offsetof(clap_plugin, init) == 8"));
}

#[test]
fn try_fault_recovers_repeated_faults_and_region_spills() {
    let src = r#"
use fault

struct DerefCtx:
    addr: i64
    out: i32

@requires(no_lock)
fn crash_deref(mut ctx: DerefCtx):
    unsafe:
        p = ctx.addr as Ptr[i32]
        ctx.out = p.read()

fn main() -> i32:
    mut bad = DerefCtx(addr: 0, out: 0)
    mut caught = 0
    unsafe:
        if try_fault(crash_deref, bad) is Err(_):
            caught += 1
        if try_fault(crash_deref, bad) is Err(_):
            caught += 1
    mut scratch = Region.stack[32]()
    loop i in 0..16:
        _ = scratch.wstr("hello_wide_spill")
    return caught
"#;
    let rc = run_jit_i32(src);
    assert_eq!(rc, 2);
}

#[test]
fn region_checkpoint_restore_preserves_spilled_allocations() {
    let src = r#"
fn main() -> i32:
    mut scratch = Region.stack[32]()
    # Force a spill into chunk 1 BEFORE checkpointing.
    _ = scratch.cstr("0123456789abcdef0123456789abcdef_spill")
    kept = scratch.cstr("KEEP_ME")
    with scratch.checkpoint():
        # Allocate more inside checkpoint (even spilling further).
        loop i in 0..8:
            _ = scratch.cstr("temp_data_after_checkpoint_0123456789")
    # Allocate fresh string after restore — must NOT overwrite `kept`!
    _ = scratch.cstr("XXXXXXXX")
    mut first: i32 = 0
    unsafe:
        p = kept as Ptr[u8]
        assert(p[0] == 75 && p[1] == 69 && p[2] == 69 && p[3] == 80)
        first = p[0] as i32
    return first
"#;
    assert_eq!(run_jit_i32(src), 75);
}

#[test]
fn abi_verify_runs_host_cpp_compiler_end_to_end() {
    let dir = std::env::temp_dir().join(format!("neoc_abi_hdr_{}", std::process::id()));
    let _ = std::fs::create_dir_all(&dir);
    let hdr_path = dir.join("neo_abi_test.h");
    std::fs::write(
        &hdr_path,
        r#"
#pragma once
#include <cstdint>
struct NeoTestPair {
    uint32_t firstField;
    uint64_t second;
};
extern "C" int32_t neo_test_add(int32_t a, int32_t b);
"#,
    )
    .expect("write test header");

    let ok_src = r#"
@repr(c), abi_verify("neo_abi_test.h", "NeoTestPair")
struct NeoTestPair:
    @cname("firstField")
    first_field: u32 = 0
    second: u64 = 0

@abi_verify("neo_abi_test.h")
extern:
    fn neo_test_add(a: i32, b: i32) -> i32
"#;
    let prog = compile_source("abi_ok.neo", ok_src, native_opts()).expect("compile");
    let inc = vec![dir.to_string_lossy().into_owned()];
    let verified = run_abi_verify(&prog.index, &inc).expect("host c++ abi_verify should pass");
    assert_eq!(verified, 2);

    // Deliberate layout mismatch must fail `run_abi_verify`.
    let bad_src = r#"
@repr(c), abi_verify("neo_abi_test.h", "NeoTestPair")
struct NeoTestPair:
    @cname("firstField")
    first_field: u64 = 0
    second: u64 = 0
"#;
    let bad_prog = compile_source("abi_bad.neo", bad_src, native_opts()).expect("compile bad");
    assert!(run_abi_verify(&bad_prog.index, &inc).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn ffi_sema_validation_catches_bad_contracts_and_com_objc_errors() {
    // `@com_fn` referencing nonexistent field
    expect_compile_err(
        r#"
@vtable(com, id(uuid("00000000-0000-0000-C000-000000000046")))
vtable IUnk:
    fn query_interface(p: ComRef[IUnk], iid: Ptr[[u8, 16]], out: mut Ptr[Ptr[void]]) -> i32
    fn add_ref(p: ComRef[IUnk]) -> u32
    fn release(p: ComRef[IUnk]) -> u32

@repr(c)
struct BadCom:
    x: i32

@com_fn(BadCom.missing, IUnk.add_ref)
fn bad_impl(h: BadCom) -> u32:
    return 1
"#,
        native_opts(),
        "does not exist",
    );

    // `extern:` slice param without derived length
    expect_compile_err(
        r#"
extern:
    fn bad_slice(buf: [u8]) -> i32
"#,
        native_opts(),
        "derived length",
    );

    // `try_fault` rejecting function without `@requires(no_lock)`
    expect_compile_err(
        r#"
fn not_no_lock(mut c: i32):
    _ = c

fn main() -> i32:
    mut x: i32 = 1
    match try_fault(not_no_lock, x):
        Ok(_): return x
        Err(_): return -1
"#,
        native_opts(),
        "no_lock",
    );

    // `try_fault` rejecting non-void return
    expect_compile_err(
        r#"
@requires(no_lock)
fn returns_int(mut c: i32) -> i32:
    return c

fn main() -> i32:
    mut x: i32 = 1
    match try_fault(returns_int, x):
        Ok(_): return x
        Err(_): return -1
"#,
        native_opts(),
        "void",
    );

    // `Option[extern fn(...)]` C-ABI compatibility and `TARGET_OS` compile-time constant
    let c_abi_src = r#"
@repr(c)
struct CCallbacks:
    on_tick: Option[extern fn(i32) -> i32]

extern:
    fn register_cbs(cb: Ptr[CCallbacks])

fn main() -> i32:
    assert(TARGET_OS == OS_MACOS || TARGET_OS == OS_WINDOWS || TARGET_OS == OS_LINUX)
    return 1
"#;
    assert_eq!(run_jit_i32(c_abi_src), 1);

    // `objc_super` with non-method argument rejected cleanly (no silent FnId(0))
    expect_compile_err(
        r#"
fn main():
    x: i32 = 1
    unsafe:
        objc_super(x, x)
"#,
        native_opts(),
        "objc_super",
    );
}

#[test]
fn fmt_formats_extern_vtable_and_objc_without_fallback() {
    let src = r#"@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]

@os(macos)
struct St:
    x: i32 = 0

@os(macos), ivar(St)
objc MyObj : NSObject:
    @sel("ping")
    fn ping(v: Id[NSObject], st: St) -> i32:
        return st.x + 1
"#;
    let formatted = neoc::fmt::format_source(src, neoc::fmt::FmtConfig::default())
        .expect("format_source should succeed without raw fallback");
    assert!(formatted.contains("objc MyObj : NSObject:"));
    assert!(formatted.contains("return st.x + 1"));
    // Idempotent second pass
    let formatted2 = neoc::fmt::format_source(&formatted, neoc::fmt::FmtConfig::default())
        .expect("second format pass");
    assert_eq!(formatted, formatted2);
}
