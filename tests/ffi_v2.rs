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
            if hp.checked[EvNote](hp.size) is Some(n):
                out = n.key
        # Too small -> None
        if hp.checked[EvNote](4 as u32) is Some(_):
            out = -1
        # Null pointer -> None
        null_p: Option[Ptr[EvHdr]] = None
        if null_p.checked[EvNote](64 as u32) is Some(_):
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
    addr: u64
    val: i32
    out: i32

@requires(no_lock)
fn good_fn(mut c: Ctx):
    c.out = c.val + 2

@requires(no_lock)
fn crash_fn(mut c: Ctx):
    unsafe:
        c.out = (c.addr as Ptr[i32]).read()

fn main() -> i32:
    mut c1 = Ctx(addr: 0, val: 40, out: 0)
    mut r1: i32 = 0
    match try_fault(good_fn, c1):
        Ok(_): r1 = c1.out
        Err(_): r1 = -1

    mut c2 = Ctx(addr: 0, val: 0, out: 0)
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
        Com.init(obj)
        a_ref = Com.ptr(obj.a_vtbl)
        b_ref = Com.ptr(obj.b_vtbl)
        total += a_ref.get_a(5)   # 15
        total += b_ref.get_b(3)   # 30 (uses non-zero offset adjustment thunk!)
        # Synthesized QueryInterface from IAlpha -> IBeta
        match Com.query[IBeta](a_ref):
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
    maybe_add: Option[Ptr[void]]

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
        maybe_add: None,
    )
    mut res: i32 = 0
    unsafe:
        p = ops.as_ptr() as Ptr[MyOps]
        res += p.sum_buf(arr.as_mut_slice())
        if p.maybe_add(7) is Some(v):
            res += v
        else:
            res += 1
        ops.maybe_add = Some(impl_add as Ptr[void])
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
            base = Objc.super(NSObject.hash, v)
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
    fn snd_pcm_open(pcm: mut Ptr[Option[Ptr[void]]], name: CStr, stream: i32, mode: i32) -> i32

@os(linux)
fn call_alsa() -> i32:
    mut p: Option[Ptr[void]] = None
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
        Objc.super(x, x)
"#,
        native_opts(),
        "Objc.super",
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

#[test]
fn b1_b2_b3_b4_b5_b6_b7_ffi_abi_niche_dealloc_and_cross_win64() {
    // B2: Null-pointer niche for Option[Ptr/extern fn/ComRef/Id] == 8 bytes
    let niche_src = r#"
type Hwnd = Ptr[void]
type OptPtrU8 = Option[Ptr[u8]]
type OptHwnd = Option[Hwnd]
type OptExternCb = Option[extern fn(i32) -> i32]

@repr(c)
struct NullableFields:
    p: Option[Ptr[u8]] = Option.None
    h: Option[Hwnd] = Option.None
    cb: Option[extern fn(i32) -> i32] = Option.None

static_assert(size_of(OptPtrU8) == 8)
static_assert(size_of(OptHwnd) == 8)
static_assert(size_of(OptExternCb) == 8)
static_assert(size_of(NullableFields) == 24)

fn maybe_ptr(ok: bool, p: Ptr[i32]) -> Option[Ptr[i32]]:
    if ok:
        return Option.Some(p)
    return Option.None

fn read_or_zero(ok: bool, p: Ptr[i32]) -> Option[Ptr[i32]]:
    q = maybe_ptr(ok, p)?
    return Option.Some(q)

fn main() -> i32:
    x: i32 = 37
    mut out: i32 = 0
    unsafe:
        p = x.as_ptr()
        if read_or_zero(true, p) is Some(q):
            out += q.read()
        if read_or_zero(false, p) is Some(_):
            return -1
        f = NullableFields(..default)
        if f.p is Some(_):
            return -2
        if f.h is Some(_):
            return -3
    return out
"#;
    assert_eq!(run_jit_i32(niche_src), 37);

    // B1: COM @com_fn receiving 8-byte by-value `@repr(c)` struct `Point { x: i32, y: i32 }`
    let com_pt_src = r#"
const IID_UNK: [u8, 16] = uuid("00000000-0000-0000-C000-000000000046")
const IID_PT:  [u8, 16] = uuid("22222222-3333-4444-5555-666666666666")

@repr(c)
struct Pt:
    x: i32 = 0
    y: i32 = 0

@vtable(com, id(IID_UNK))
vtable IUnk:
    fn query_interface(p: ComRef[IUnk], iid: Ptr[[u8, 16]], out: mut Ptr[Ptr[void]]) -> i32
    fn add_ref(p: ComRef[IUnk]) -> u32
    fn release(p: ComRef[IUnk]) -> u32

@vtable(com, id(IID_PT))
vtable IPtTarget : IUnk:
    fn on_point(p: ComRef[IPtTarget], key: u32, pt: Pt) -> i32

@repr(c)
struct PtObj:
    vtbl: Vtbl[IPtTarget]
    bias: i32

@com_fn(PtObj.vtbl, IPtTarget.on_point)
fn pt_on_point(h: PtObj, key: u32, pt: Pt) -> i32:
    return h.bias + (key as i32) + pt.x * 10 + pt.y

fn main() -> i32:
    mut res: i32 = 0
    unsafe:
        mut obj = PtObj(vtbl: uninit(), bias: 5)
        Com.init(obj)
        r = Com.ptr(obj.vtbl)
        res = r.on_point(2, Pt(x: 3, y: 7))
    return res
"#;
    assert_eq!(run_jit_i32(com_pt_src), 5 + 2 + 30 + 7);

    // B5: Cross-compiling x86_64 Windows emits Win64 ABI (`ecx`/`edx`, NOT SysV `edi`/`esi`)
    let mut wopts = native_opts();
    wopts.target = neoc::config::TargetArch::X86_64;
    wopts.target_os = neoc::config::TargetOs::Windows;
    wopts.aot = true;
    wopts.emit_asm = true;
    let wprog = compile_source(
        "win64_abi.neo",
        "@os(windows)\nfn add_win(a: i32, b: i32) -> i32:\n    return a + b\n@os(windows)\nfn main() -> i32:\n    return add_win(1, 2)\n",
        wopts,
    )
    .expect("compile win64");
    let add_asm = wprog
        .asm_funcs
        .iter()
        .find(|f| f.0 == "add_win")
        .map(|f| f.1.as_str())
        .unwrap_or("");
    assert!(
        add_asm.contains("ecx") || add_asm.contains("edx") || add_asm.contains("rcx"),
        "expected Win64 ABI regs (rcx/rdx), got:\n{add_asm}"
    );
    assert!(
        !add_asm.contains("edi") && !add_asm.contains("esi"),
        "must not use SysV ABI regs (edi/esi) on Win64:\n{add_asm}"
    );

    // B1 + B2 + B3 + B4 + B6 + B7 on real macOS AppKit/Foundation:
    // - HFA `NSRect` (32B, 4xf64) by-value arg (`initWithFrame:`) & return (`bounds`)
    // - Null-niche `Option[Id[NSObject]]` return (`window` -> None) & `Id` -> `Ptr[u8]` cast
    // - `@ivar` with `@drop` field cleaned up automatically in synthesized `dealloc`
    #[cfg(target_os = "macos")]
    {
        let mac_src = r#"
@os(macos), repr(c)
struct NSPoint:
    x: f64 = 0.0
    y: f64 = 0.0

@os(macos), repr(c)
struct NSSize:
    w: f64 = 0.0
    h: f64 = 0.0

@os(macos), repr(c)
struct NSRect:
    origin: NSPoint = NSPoint(..default)
    size: NSSize    = NSSize(..default)

@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]
    @sel("init")
    fn init(own v: Objc[NSObject]) -> Objc[NSObject]

@os(macos), link("AppKit.framework")
objc NSView : NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSView]
    @sel("initWithFrame:")
    fn init_with_frame(own v: Objc[NSView], r: NSRect) -> Objc[NSView]
    @sel("bounds")
    fn bounds(v: Id[NSView]) -> NSRect
    @sel("window")
    fn window(v: Id[NSView]) -> Option[Id[NSObject]]

@os(macos), drop(drop_flag_guard)
struct DropFlagGuard:
    flag: Option[mut Ptr[i32]]

@os(macos)
fn drop_flag_guard(mut g: DropFlagGuard):
    if g.flag is Some(f):
        unsafe:
            f.write(77)
        g.flag = None

@os(macos)
struct TrackedIvar:
    guard: DropFlagGuard

@os(macos), ivar(TrackedIvar)
objc NeoDropTestObj : NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NeoDropTestObj]
    @sel("init")
    fn init(own v: Objc[NeoDropTestObj]) -> Objc[NeoDropTestObj]
    @sel("setFlagPtr:")
    fn set_flag_ptr(v: Id[NSObject], mut st: TrackedIvar, p: mut Ptr[i32]):
        st.guard = DropFlagGuard(flag: Some(p))

@os(macos)
type OptIdNSObj = Option[Id[NSObject]]

static_assert(size_of(OptIdNSObj) == 8)

@os(macos)
fn main() -> i32:
    mut dropped: [i32, 1] = [0]
    mut sum: i32 = 0
    unsafe:
        r = NSRect(origin: NSPoint(x: 10.0, y: 20.0), size: NSSize(w: 320.0, h: 240.0))
        v = NSView.init_with_frame(NSView.alloc(), r)
        b = v.bounds()
        assert(b.size.w == 320.0 && b.size.h == 240.0)
        assert(v.window() is None)
        raw_p = v.as_id() as Ptr[u8]
        assert((raw_p as u64) != 0)
        sum += (b.size.w as i32) + (b.size.h as i32)
        if true:
            obj = NeoDropTestObj.init(NeoDropTestObj.alloc())
            obj.set_flag_ptr(dropped.as_mut_slice().as_mut_ptr())
        assert(dropped[0] == 77)
        sum += dropped[0]
    return sum
"#;
        assert_eq!(run_jit_i32(mac_src), 320 + 240 + 77);
    }
}

#[test]
fn m2_m3_m4_extern_static_atomic_bitwise_wait_timeout_shared_raw_and_heap_com() {
    // M3 + M4: Atomic fetch_or/fetch_and, wait_timeout, atomic_fence, Shared raw bridge, heap_alloc/heap_free, heap com_init
    let src = r#"
const IID_UNK: [u8, 16] = uuid("00000000-0000-0000-C000-000000000046")
const IID_HEAP: [u8, 16] = uuid("33333333-4444-5555-6666-777777777777")

@vtable(com, id(IID_UNK))
vtable IUnk:
    fn query_interface(p: ComRef[IUnk], iid: Ptr[[u8, 16]], out: mut Ptr[Ptr[void]]) -> i32
    fn add_ref(p: ComRef[IUnk]) -> u32
    fn release(p: ComRef[IUnk]) -> u32

@vtable(com, id(IID_HEAP))
vtable IHeapObj : IUnk:
    fn add_val(p: ComRef[IHeapObj], x: i32) -> i32

@repr(c), com_drop(heap_obj_drop)
struct HeapComObj:
    vtbl: Vtbl[IHeapObj]
    @com_refs
    refs: Atomic[u32]
    base: i32
    flag: mut Ptr[i32]

@com_fn(HeapComObj.vtbl, IHeapObj.add_val)
fn heap_obj_add(h: HeapComObj, x: i32) -> i32:
    return h.base + x

fn heap_obj_drop(p: mut Ptr[HeapComObj]):
    unsafe:
        p.flag.write(88)
        heap_free(p)

struct SharedData:
    bits: Atomic[u64]
    seq: Atomic[u32]

fn main() -> i32:
    mut dropped: [i32, 1] = [0]
    s = Shared[SharedData](SharedData(bits: Atomic[u64](0), seq: Atomic[u32](1)))
    s.bits.fetch_or(0x55, Ordering.Relaxed)
    s.bits.fetch_and(0x0F, Ordering.Relaxed)
    assert(s.bits.load(Ordering.Acquire) == 0x05)
    Atomic.fence(Ordering.SeqCst)
    # wait_timeout with matching expected value and 1ms timeout returns false (timed out)
    assert(!s.seq.wait_timeout(1, 1))
    # wait_timeout with mismatched expected value returns true immediately
    assert(s.seq.wait_timeout(0, 100))

    mut out: i32 = s.bits.load(Ordering.Relaxed) as i32
    unsafe:
        p = s.into_raw()
        s2 = Shared.clone_raw(p)
        s1 = Shared.from_raw(p)
        s2.bits.fetch_or(0x10, Ordering.Relaxed)
        out += s1.bits.load(Ordering.Acquire) as i32

        hp = heap_alloc(HeapComObj(
            vtbl: uninit(),
            refs: Atomic[u32](1),
            base: 10,
            flag: dropped.as_mut_slice().as_mut_ptr(),
        ))
        Com.init(hp)
        cref = Com.ptr(hp.vtbl)
        out += cref.add_val(7)
        rem = cref.release()
        assert(rem == 0)
    assert(dropped[0] == 88)
    return out + dropped[0]
"#;
    assert_eq!(run_jit_i32(src), 5 + 21 + 17 + 88);

    // M2: `extern: static` on macOS (both JIT execution and AOT Mach-O GOT bind!)
    #[cfg(target_os = "macos")]
    {
        let ext_static_src = r#"
@os(macos)
extern:
    static _dispatch_main_q: u8

@os(macos), link("IOSurface.framework")
extern:
    static kIOSurfaceWidth: Ptr[void]
    static kIOSurfaceHeight: Ptr[void]

@os(macos)
fn main() -> i32:
    mut ok: i32 = 0
    unsafe:
        q = _dispatch_main_q.as_ptr()
        w = kIOSurfaceWidth
        h = kIOSurfaceHeight
        if (q as u64) != 0:
            ok += 1
        if (w as u64) != 0:
            ok += 10
        if (h as u64) != 0 && h != w:
            ok += 100
    return ok
"#;
        assert_eq!(run_jit_i32(ext_static_src), 111);

        let mut opts = native_opts();
        opts.target_os = neoc::config::TargetOs::MacOs;
        opts.aot = true;
        let prog = compile_source("ext_static_aot.neo", ext_static_src, opts).expect("compile AOT");
        assert!(prog.linked.extern_data_patches.iter().any(|(_, s)| s == "_dispatch_main_q"));
        assert!(prog.linked.extern_data_patches.iter().any(|(_, s)| s == "kIOSurfaceWidth"));
        let macho = neoc::link::emit_macho_64(&prog.linked);
        assert!(macho.windows(17).any(|w| w == b"__dispatch_main_q"));
        assert!(macho.windows(16).any(|w| w == b"_kIOSurfaceWidth"));
    }
}

#[test]
fn inline_atomics_lse_and_x86_codegen() {
    let src = r#"
struct AtomicBox:
    flag: Atomic[bool]
    cnt: Atomic[u32]
    bits: Atomic[u64]

fn exercise_atomics(mut b: AtomicBox) -> i32:
    b.flag.store(true, Ordering.Release)
    f0 = b.flag.load(Ordering.Acquire)
    f1 = b.flag.swap(false, Ordering.AcqRel)
    f2 = b.flag.load(Ordering.Relaxed)

    b.cnt.store(10, Ordering.SeqCst)
    c0 = b.cnt.fetch_add(5, Ordering.AcqRel)
    _ = b.cnt.fetch_add(3, Ordering.Release)
    _ = b.cnt.fetch_add(2, Ordering.SeqCst)
    c1 = b.cnt.fetch_sub(4, Ordering.Relaxed)
    _ = b.cnt.fetch_sub(1, Ordering.Relaxed)
    c2 = b.cnt.swap(99, Ordering.Acquire)
    c3 = b.cnt.load(Ordering.SeqCst)

    b.bits.store(0x0F, Ordering.Relaxed)
    _ = b.bits.fetch_or(0xF0, Ordering.Relaxed)
    b0 = b.bits.fetch_or(0x100, Ordering.AcqRel)
    _ = b.bits.fetch_and(0xFF, Ordering.Relaxed)
    b1 = b.bits.fetch_and(0x0F, Ordering.Acquire)
    b2 = b.bits.load(Ordering.Acquire)

    Atomic.fence(Ordering.Acquire)
    Atomic.fence(Ordering.Release)
    Atomic.fence(Ordering.SeqCst)

    assert(f0 && f1 && !f2)
    assert(c0 == 10 && c1 == 20 && c2 == 15 && c3 == 99)
    assert(b0 == 0xFF && b1 == 0xFF && b2 == 0x0F)
    return (c3 as i32) + (b2 as i32)

fn main() -> i32:
    mut b = AtomicBox(
        flag: Atomic[bool](false),
        cnt: Atomic[u32](0),
        bits: Atomic[u64](0),
    )
    return exercise_atomics(b)
"#;
    assert_eq!(run_jit_i32(src), 99 + 15);

    // Verify AArch64 LSE inline instructions (zero rt_atomic_* calls).
    let mut a64_opts = native_opts();
    a64_opts.target = neoc::config::TargetArch::AArch64;
    a64_opts.target_os = neoc::config::TargetOs::MacOs;
    a64_opts.emit_asm = true;
    let a64 = compile_source("atomics_a64.neo", src, a64_opts).expect("compile aarch64");
    let a64_asm = a64
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "exercise_atomics")
        .map(|(_, a)| a.as_str())
        .expect("exercise_atomics a64");
    assert!(!a64_asm.contains("rt_atomic_"), "unexpected rt_atomic call in aarch64:\n{a64_asm}");
    assert!(a64_asm.contains("stlrb "), "missing stlrb:\n{a64_asm}");
    assert!(a64_asm.contains("ldarb "), "missing ldarb:\n{a64_asm}");
    assert!(a64_asm.contains("swpalb "), "missing swpalb:\n{a64_asm}");
    assert!(a64_asm.contains("staddl "), "missing staddl:\n{a64_asm}");
    assert!(a64_asm.contains("ldaddal "), "missing ldaddal:\n{a64_asm}");
    assert!(a64_asm.contains("stset "), "missing stset:\n{a64_asm}");
    assert!(a64_asm.contains("ldsetal "), "missing ldsetal:\n{a64_asm}");
    assert!(a64_asm.contains("stclr "), "missing stclr:\n{a64_asm}");
    assert!(a64_asm.contains("ldclra "), "missing ldclra:\n{a64_asm}");
    assert!(a64_asm.contains("dmb ishld"), "missing dmb ishld:\n{a64_asm}");
    assert!(a64_asm.contains("dmb ish\n") || a64_asm.ends_with("dmb ish"), "missing dmb ish:\n{a64_asm}");

    // Verify x86-64 inline lock instructions (zero rt_atomic_* calls).
    let mut x64_opts = native_opts();
    x64_opts.target = neoc::config::TargetArch::X86_64;
    x64_opts.target_os = neoc::config::TargetOs::Windows;
    x64_opts.emit_asm = true;
    let x64 = compile_source("atomics_x64.neo", src, x64_opts).expect("compile x86_64");
    let x64_asm = x64
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "exercise_atomics")
        .map(|(_, a)| a.as_str())
        .expect("exercise_atomics x64");
    assert!(!x64_asm.contains("rt_atomic_"), "unexpected rt_atomic call in x86_64:\n{x64_asm}");
    assert!(x64_asm.contains("lock xadd "), "missing lock xadd:\n{x64_asm}");
    assert!(x64_asm.contains("lock or "), "missing lock or:\n{x64_asm}");
    assert!(x64_asm.contains("lock and "), "missing lock and:\n{x64_asm}");
    assert!(x64_asm.contains("lock cmpxchg "), "missing lock cmpxchg:\n{x64_asm}");
    assert!(x64_asm.contains("xchg "), "missing xchg:\n{x64_asm}");
    assert!(x64_asm.contains("mfence"), "missing mfence:\n{x64_asm}");
}

#[test]
fn dense_match_lut_semantics_and_codegen() {
    let src = r#"
fn map_ret(k: i32) -> i32:
    match k:
        -3: return 300
        -1 | 0: return 10
        1: return 11
        2: return 22
        2: return 999
        4: return 44
        5: return 55
        _: return -1

fn map_expr(k: u16) -> i32:
    v: i32 = match k:
        0: 100
        1: 101
        2: 102
        4 | 5: 104
        6: 106
        8: 108
        _: -7
    return v

fn main() -> i32:
    assert(map_ret(-4) == -1)
    assert(map_ret(-3) == 300)
    assert(map_ret(-2) == -1)
    assert(map_ret(-1) == 10)
    assert(map_ret(0) == 10)
    assert(map_ret(1) == 11)
    assert(map_ret(2) == 22)
    assert(map_ret(3) == -1)
    assert(map_ret(4) == 44)
    assert(map_ret(5) == 55)
    assert(map_ret(6) == -1)
    assert(map_ret(1000) == -1)

    assert(map_expr(0) == 100)
    assert(map_expr(2) == 102)
    assert(map_expr(3) == -7)
    assert(map_expr(4) == 104)
    assert(map_expr(5) == 104)
    assert(map_expr(8) == 108)
    assert(map_expr(9) == -7)
    assert(map_expr(65535) == -7)
    return map_ret(-3) + map_expr(8)
"#;
    assert_eq!(run_jit_i32(src), 300 + 108);

    // Verify both functions lower to compact LUTs rather than branch chains.
    let mut opts = native_opts();
    opts.target = neoc::config::TargetArch::AArch64;
    opts.target_os = neoc::config::TargetOs::MacOs;
    opts.emit_asm = true;
    let prog = compile_source("lut_check.neo", src, opts).expect("compile lut");
    for name in ["map_ret", "map_expr"] {
        let asm = prog
            .asm_funcs
            .iter()
            .find(|(n, _)| n == name)
            .map(|(_, a)| a.as_str())
            .expect(name);
        let insns = asm.lines().filter(|l| l.starts_with("    ")).count();
        assert!(insns <= 16, "expected compact LUT for {name}, got {insns} insns:\n{asm}");
        assert!(asm.contains("@rodata#"), "expected rodata LUT in {name}:\n{asm}");
    }
}

#[test]
fn slice_from_raw_parts_scalarizes_constant_index() {
    let src = r#"
fn read_third(p: Ptr[i32]) -> i32:
    unsafe:
        s = p.as_slice(4)
        return s[2]

fn main() -> i32:
    mut arr: [i32, 4] = [10, 20, 37, 40]
    unsafe:
        return read_third(arr.as_mut_slice().as_mut_ptr())
"#;
    assert_eq!(run_jit_i32(src), 37);

    let mut opts = native_opts();
    opts.target = neoc::config::TargetArch::AArch64;
    opts.target_os = neoc::config::TargetOs::MacOs;
    opts.emit_asm = true;
    let prog = compile_source("slice_scalar.neo", src, opts).expect("compile slice_scalar");
    let asm = prog
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "read_third")
        .map(|(_, a)| a.as_str())
        .expect("read_third");
    // Should scalarize without spilling a 16-byte slice fat pointer to the stack.
    assert!(!asm.contains("sub sp,"), "unexpected stack frame in read_third:\n{asm}");
    let insns = asm.lines().filter(|l| l.starts_with("    ")).count();
    assert!(insns <= 8, "expected tiny read_third, got {insns} insns:\n{asm}");
}

#[test]
fn box_drop_into_from_raw_and_option_niche() {
    let src = r#"
@drop(tracked_drop)
struct Tracked:
    val: i32
    counter: mut Ptr[i32]

fn tracked_drop(mut t: Tracked):
    unsafe:
        t.counter.write(t.counter.read() + t.val)

type BoxTracked = Box[Tracked]
type OptBox = Option[Box[Tracked]]
static_assert(size_of(BoxTracked) == 8)
static_assert(align_of(BoxTracked) == 8)
static_assert(size_of(OptBox) == 8)

fn main() -> i32:
    mut drops: [i32, 1] = [0]
    unsafe:
        cp = drops.as_mut_slice().as_mut_ptr()

        # 1. Box(val) + auto-deref reads & mut field writes + automatic @drop
        if true:
            mut b = Box(Tracked(val: 10, counter: cp))
            assert(b.val == 10)
            b.val = 12
            assert(b.as_ptr().val == 12)
            b.as_mut_ptr().val = 15
            assert(b.val == 15)
        assert(drops[0] == 15)

        # 2. box_into_raw / box_from_raw roundtrip
        if true:
            b2 = Box[Tracked](Tracked(val: 20, counter: cp))
            raw = b2.into_raw()
            assert((raw as u64) != 0)
            assert(drops[0] == 15)
            b2_back = Box.from_raw(raw)
            assert(b2_back.val == 20)
        assert(drops[0] == 35)

        # 3. Option[Box[T]] 8-byte null-niche (None does not drop, Some drops)
        if true:
            none_b: Option[Box[Tracked]] = None
            assert(none_b is None)
            some_b: Option[Box[Tracked]] = Some(Box(Tracked(val: 7, counter: cp)))
            assert(some_b is Some(_))
        assert(drops[0] == 42)

    return drops[0]
"#;
    assert_eq!(run_jit_i32(src), 42);
}

#[test]
fn nonnull_ptr_rejects_zero_cast_and_allows_nonzero() {
    expect_compile_err(
        r#"
fn main():
    p = 0 as Ptr[i32]
    _ = p
"#,
        native_opts(),
        "is non-null",
    );

    expect_compile_err(
        r#"
fn main():
    unsafe:
        p = 0 as mut Ptr[u8]
        _ = p
"#,
        native_opts(),
        "is non-null",
    );

    expect_compile_err(
        r#"
fn main():
    unsafe:
        p = 0 as CStr
        _ = p
"#,
        native_opts(),
        "is non-null",
    );

    // Non-zero pseudo-handles (e.g. Win32 -4 / -3 / 32512) remain allowed inside `unsafe:`.
    let ok_src = r#"
fn main() -> i32:
    unsafe:
        h1 = (-4 as i64) as Ptr[void]
        h2 = (32512 as u64) as Ptr[u16]
        if (h1 as i64) == -4 && (h2 as u64) == 32512:
            return 1
    return 0
"#;
    assert_eq!(run_jit_i32(ok_src), 1);
}

#[test]
fn dangling_nonnull_empty_vec_string_str_and_slice() {
    let src = r#"
fn empty_slice(dummy: [u64]) -> [u64] from dummy:
    _ = dummy
    return []

fn empty_mut_slice(mut dummy: mut [u32]) -> mut [u32] from dummy:
    _ = dummy.len()
    return []

fn main() -> i32:
    mut v = Vec[u64]()
    mut s = String()
    lit: str = ""
    mut seed: [u32, 1] = [0]
    sl: [u64] = empty_slice([])
    msl: mut [u32] = empty_mut_slice(seed.as_mut_slice())

    unsafe:
        vp = v.as_ptr() as u64
        sp = s.as_str().as_ptr() as u64
        lp = lit.as_ptr() as u64
        slp = sl.as_ptr() as u64
        mslp = msl.as_ptr() as u64

        assert(vp != 0 && (vp % 8) == 0)
        assert(sp != 0)
        assert(lp != 0)
        assert(slp != 0 && (slp % 8) == 0 && sl.len() == 0)
        assert(mslp != 0 && (mslp % 4) == 0 && msl.len() == 0)

    # Pushing, extending, cloning, and dropping from dangling empty state work cleanly.
    v.push(100)
    v.push(200)
    extra: [u64, 2] = [300, 400]
    v.extend(extra)
    assert(v.len() == 4 && v[0] == 100 && v[3] == 400)

    s.push_str("ok")
    assert(s.len() == 2 && s.as_str() == "ok")

    mut v_empty = Vec[u32]()
    v_clone = v_empty.clone()
    unsafe:
        assert((v_clone.as_ptr() as u64) != 0)

    return 42
"#;
    assert_eq!(run_jit_i32(src), 42);
}

#[test]
fn atomic_take_and_inline_vec_string_clear() {
    let src = r#"
struct TakeBox:
    flag: Atomic[bool]
    delta: Atomic[i32]
    mask: Atomic[u32]
    bits: Atomic[u64]

fn exercise_take_and_clear(mut b: TakeBox, mut nums: Vec[i32], mut text: String) -> i32:
    # Already zero -> returns zero without mutating
    assert(!b.flag.take(Ordering.AcqRel))
    assert(b.delta.take(Ordering.Relaxed) == 0)
    assert(b.mask.take(Ordering.Acquire) == 0)
    assert(b.bits.take(Ordering.SeqCst) == 0)

    # Set non-zero -> take returns old value and resets to zero
    b.flag.store(true, Ordering.Release)
    b.delta.store(-17, Ordering.Relaxed)
    b.mask.store(0x5A, Ordering.Release)
    b.bits.store(0x1234_5678_9ABC, Ordering.Release)

    assert(b.flag.take(Ordering.AcqRel))
    assert(!b.flag.load(Ordering.Relaxed))
    assert(!b.flag.take(Ordering.Acquire))

    d = b.delta.take(Ordering.Relaxed)
    assert(d == -17 && b.delta.load(Ordering.Relaxed) == 0)

    m = b.mask.take(Ordering.Acquire)
    assert(m == 0x5A && b.mask.load(Ordering.Relaxed) == 0)

    u = b.bits.take(Ordering.SeqCst)
    assert(u == 0x1234_5678_9ABC && b.bits.load(Ordering.Relaxed) == 0)

    nums.clear()
    text.clear()
    assert(nums.len() == 0 && text.len() == 0)
    return (m as i32) - d

fn main() -> i32:
    mut b = TakeBox(
        flag: Atomic[bool](false),
        delta: Atomic[i32](0),
        mask: Atomic[u32](0),
        bits: Atomic[u64](0),
    )
    mut nums = Vec[i32]()
    nums.push(1)
    nums.push(2)
    mut text = String.from("hello")
    mut strs = Vec[String]()
    strs.push(String.from("a"))
    strs.push(String.from("b"))
    strs.clear()
    assert(strs.len() == 0)
    return exercise_take_and_clear(b, nums, text)
"#;
    assert_eq!(run_jit_i32(src), 0x5A + 17);

    // Verify zero rt_atomic_* and zero rt_vec_clear calls on AArch64 and x86_64.
    for target in [neoc::config::TargetArch::AArch64, neoc::config::TargetArch::X86_64] {
        let mut opts = native_opts();
        opts.target = target;
        opts.target_os = neoc::config::TargetOs::MacOs;
        opts.emit_asm = true;
        let prog = compile_source("take_clear.neo", src, opts).expect("compile take_clear");
        let asm = prog
            .asm_funcs
            .iter()
            .find(|(n, _)| n == "exercise_take_and_clear")
            .map(|(_, a)| a.as_str())
            .expect("exercise_take_and_clear asm");
        assert!(!asm.contains("rt_atomic_"), "unexpected rt_atomic call ({target:?}):\n{asm}");
        assert!(!asm.contains("rt_vec_clear"), "unexpected rt_vec_clear call ({target:?}):\n{asm}");
    }

    // Sema rejects pure Release ordering and float Atomics for `.take(...)`.
    let bad_rel = r#"
fn main() -> i32:
    a = Atomic[u32](1)
    _ = a.take(Ordering.Release)
    return 0
"#;
    let err_rel = compile_source("bad_take_rel.neo", bad_rel, native_opts())
        .err()
        .expect("Release ordering should be rejected for take")
        .render();
    assert!(err_rel.contains("conc.atomic.ordering"), "got: {err_rel}");

    let bad_f32 = r#"
fn main() -> i32:
    a = Atomic[f32](1.0)
    _ = a.take(Ordering.Relaxed)
    return 0
"#;
    let err_f32 = compile_source("bad_take_f32.neo", bad_f32, native_opts())
        .err()
        .expect("Atomic[f32].take should be rejected")
        .render();
    assert!(err_f32.contains("conc.atomic.type"), "got: {err_f32}");
}

#[test]
fn vectorized_slice_fill_atomic_opt_ptr_swap_and_cstr() {
    let src = r#"
fn fill_u32_buf(mut s: mut [u32], v: u32):
    s.fill(v)

fn fill_u8_buf(mut s: mut [u8], v: u8):
    s.fill(v)

fn fill_u64_buf(mut s: mut [u64], v: u64):
    s.fill(v)

fn fill_f32_buf(mut s: mut [f32], v: f32):
    s.fill(v)

struct PtrAtomBox:
    slot: Atomic[Option[mut Ptr[u32]]]

fn exercise_ptr_atomic(mut b: PtrAtomBox, p1: mut Ptr[u32], p2: mut Ptr[u32]) -> u32:
    assert(b.slot.load(Ordering.Acquire) is None)
    assert(b.slot.take(Ordering.AcqRel) is None)
    b.slot.store(Some(p1), Ordering.Release)
    prev = b.slot.swap(Some(p2), Ordering.AcqRel)
    assert(prev is Some(_))
    assert(b.slot.compare_exchange(Some(p2), Some(p1), Ordering.AcqRel, Ordering.Acquire))
    taken = b.slot.take(Ordering.SeqCst)
    assert(b.slot.load(Ordering.Relaxed) is None)
    if taken is Some(tp):
        unsafe:
            return tp[0]
    return 0

fn main() -> i32:
    # 1. Vectorized slice.fill across edge lengths + >64KB streaming threshold
    lens: [u64, 13] = [0, 1, 3, 4, 7, 8, 15, 16, 31, 32, 33, 137, 20000]
    loop n in lens:
        mut vu32 = Vec[u32]()
        vu32.resize(n, 0)
        unsafe:
            mut s32 = vu32.as_mut_ptr().as_mut_slice(n)
            fill_u32_buf(s32, 0xCAFEBABE)
        loop i in 0..n:
            assert(vu32[i] == 0xCAFEBABE)

    mut vu8 = Vec[u8]()
    vu8.resize(275, 0)
    unsafe:
        mut s8 = vu8.as_mut_ptr().as_mut_slice(275)
        fill_u8_buf(s8, 0xA5)
    loop i in 0..275:
        assert(vu8[i] == 0xA5)

    mut vu64 = Vec[u64]()
    vu64.resize(99, 0)
    unsafe:
        mut s64 = vu64.as_mut_ptr().as_mut_slice(99)
        fill_u64_buf(s64, 0x0123_4567_89AB_CDEF)
    loop i in 0..99:
        assert(vu64[i] == 0x0123_4567_89AB_CDEF)

    mut vf32 = Vec[f32]()
    vf32.resize(77, 0.0)
    unsafe:
        mut sf = vf32.as_mut_ptr().as_mut_slice(77)
        fill_f32_buf(sf, 3.5)
    loop i in 0..77:
        assert(vf32[i] == 3.5)

    # 2. Atomic[Option[mut Ptr[u32]]]
    mut x: u32 = 123
    mut y: u32 = 456
    mut pb = PtrAtomBox(slot: Atomic[Option[mut Ptr[u32]]](None))
    mut res: u32 = 0
    unsafe:
        res = exercise_ptr_atomic(pb, x.as_mut_ptr(), y.as_mut_ptr())
    assert(res == 123)

    # 3. Builtin swap(a, b) on scalars, arrays, and owned Vec[String]
    mut sa: i32 = 10
    mut sb: i32 = 25
    swap(sa, sb)
    assert(sa == 25 && sb == 10)

    mut arr: [i32, 3] = [1, 2, 3]
    swap(arr[0], arr[2])
    assert(arr[0] == 3 && arr[2] == 1)

    mut v1 = Vec[String]()
    v1.push(String.from("alpha"))
    v1.push(String.from("beta"))
    mut v2 = Vec[String]()
    v2.push(String.from("gamma"))
    swap(v1, v2)
    assert(v1.len() == 1 && v1[0].as_str() == "gamma")
    assert(v2.len() == 2 && v2[0].as_str() == "alpha" && v2[1].as_str() == "beta")

    # 4. CStr.len() and CStr.as_str()
    bytes: [u8, 6] = [104, 101, 108, 108, 111, 0]
    unsafe:
        cs = bytes.as_ptr() as CStr
        assert(cs.len() == 5)
        assert(cs.as_str() == "hello")

    return (res as i32) + sa
"#;
    assert_eq!(run_jit_i32(src), 123 + 25);

    // Verify vectorized fill codegen on AArch64 (stnp + stp) and x86-64 AVX2 (vmovdqu)
    let mut a64_opts = native_opts();
    a64_opts.target = neoc::config::TargetArch::AArch64;
    a64_opts.target_os = neoc::config::TargetOs::MacOs;
    a64_opts.emit_asm = true;
    let a64 = compile_source("fill_a64.neo", src, a64_opts).expect("compile fill a64");
    let a64_fill = a64
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "fill_u32_buf")
        .map(|(_, a)| a.as_str())
        .expect("fill_u32_buf a64");
    assert!(a64_fill.contains("stnp "), "expected stnp in a64 fill_u32_buf:\n{a64_fill}");
    assert!(a64_fill.contains("stp "), "expected stp in a64 fill_u32_buf:\n{a64_fill}");

    let mut avx_opts = native_opts();
    avx_opts.target = neoc::config::TargetArch::X86_64;
    avx_opts.target_os = neoc::config::TargetOs::Linux;
    avx_opts.target_simd_bytes = 32;
    avx_opts.emit_asm = true;
    let avx = compile_source("fill_avx2.neo", src, avx_opts).expect("compile fill avx2");
    let avx_fill = avx
        .asm_funcs
        .iter()
        .find(|(n, _)| n == "fill_u32_buf")
        .map(|(_, a)| a.as_str())
        .expect("fill_u32_buf avx2");
    assert!(avx_fill.contains("vmovdqu "), "expected vmovdqu in avx2 fill_u32_buf:\n{avx_fill}");

    // Negative sema tests: fetch_add on pointer atomic, Atomic[Option[Box[T]]], CStr.len outside unsafe
    let bad_ptr_add = r#"
fn main() -> i32:
    a = Atomic[Option[Ptr[u8]]](None)
    _ = a.fetch_add(None, Ordering.Relaxed)
    return 0
"#;
    let err1 = compile_source("bad_ptr_add.neo", bad_ptr_add, native_opts())
        .err()
        .expect("fetch_add on pointer atomic must fail")
        .render();
    assert!(err1.contains("conc.atomic.type"), "got: {err1}");

    let bad_box_atom = r#"
fn main() -> i32:
    _ = Atomic[Option[Box[u32]]](None)
    return 0
"#;
    let err2 = compile_source("bad_box_atom.neo", bad_box_atom, native_opts())
        .err()
        .expect("Atomic[Option[Box[T]]] must fail")
        .render();
    assert!(err2.contains("conc.atomic.type"), "got: {err2}");

    let bad_cstr_safe = r#"
fn check(c: CStr) -> u64:
    return c.len()
fn main() -> i32:
    return 0
"#;
    let err3 = compile_source("bad_cstr_safe.neo", bad_cstr_safe, native_opts())
        .err()
        .expect("CStr.len outside unsafe must fail")
        .render();
    assert!(err3.contains("ffi.ptr.quarantine"), "got: {err3}");

    let bad_swap_alias = r#"
fn main() -> i32:
    mut x = 1
    swap(x, x)
    return x
"#;
    let err4 = compile_source("bad_swap_alias.neo", bad_swap_alias, native_opts())
        .err()
        .expect("swap(x, x) aliasing must fail")
        .render();
    assert!(err4.contains("mem.borrow.aliasing"), "got: {err4}");
}

#[test]
fn ok_inline_comparison_status_lifting() {
    let src = r#"
@ok(== 0)
type ZeroStatus = i32

@ok(>= 0)
type HRes = i32

@ok(!= -1)
type PosixRc = i32

@ok(!= 0)
type WinOk = u32

@ok(== true)
type ClapOk = bool

@vtable(inline)
vtable StatusOps:
    fn check_zero(p: Ptr[StatusOps], code: i32) -> Result[void, ZeroStatus]
    fn get_hr(p: Ptr[StatusOps], code: i32, out: mut Ptr[i32]) -> Result[i32, HRes] from out
    fn check_posix(p: Ptr[StatusOps], code: i32) -> Result[void, PosixRc]
    fn check_win(p: Ptr[StatusOps], code: u32) -> Result[void, WinOk]
    fn check_clap(p: Ptr[StatusOps], ok: bool) -> Result[void, ClapOk]

@repr(c)
struct StatusOpsImpl:
    check_zero: fn(Ptr[StatusOps], i32) -> i32
    get_hr: fn(Ptr[StatusOps], i32, mut Ptr[i32]) -> i32
    check_posix: fn(Ptr[StatusOps], i32) -> i32
    check_win: fn(Ptr[StatusOps], u32) -> u32
    check_clap: fn(Ptr[StatusOps], bool) -> bool

fn impl_zero(p: Ptr[StatusOps], code: i32) -> i32:
    return code

fn impl_hr(p: Ptr[StatusOps], code: i32, out: mut Ptr[i32]) -> i32:
    unsafe:
        out.write(code + 100)
    return code

fn impl_posix(p: Ptr[StatusOps], code: i32) -> i32:
    return code

fn impl_win(p: Ptr[StatusOps], code: u32) -> u32:
    return code

fn impl_clap(p: Ptr[StatusOps], ok: bool) -> bool:
    return ok

fn main() -> i32:
    mut ops = StatusOpsImpl(
        check_zero: impl_zero,
        get_hr: impl_hr,
        check_posix: impl_posix,
        check_win: impl_win,
        check_clap: impl_clap,
    )
    mut score: i32 = 0
    unsafe:
        p = ops.as_ptr() as Ptr[StatusOps]
        if p.check_zero(0) is Ok(_):
            score += 1
        if p.check_zero(1) is Err(e):
            assert((e as i32) == 1)
            score += 2
        if p.get_hr(0) is Ok(v):
            assert(v == 100)
            score += 4
        if p.get_hr(5) is Ok(v):
            assert(v == 105)
            score += 8
        if p.get_hr(-2147467259) is Err(e):
            assert((e as i32) == -2147467259)
            score += 16
        if p.check_posix(0) is Ok(_):
            score += 32
        if p.check_posix(-1) is Err(e):
            assert((e as i32) == -1)
            score += 64
        if p.check_win(1) is Ok(_):
            score += 128
        if p.check_win(0) is Err(e):
            assert((e as u32) == 0)
            score += 256
        if p.check_clap(true) is Ok(_):
            score += 512
        if p.check_clap(false) is Err(e):
            assert(!(e as bool))
            score += 1024
    return score
"#;
    assert_eq!(
        run_jit_i32(src),
        1 + 2 + 4 + 8 + 16 + 32 + 64 + 128 + 256 + 512 + 1024
    );

    // Formatting round-trip preserves `@ok(== 0)`, `@ok(>= 0)`, `@ok(!= -1)`, `@ok(== true)`.
    let formatted =
        neoc::fmt::format_source(src, neoc::fmt::FmtConfig::default()).expect("format ok");
    assert!(formatted.contains("@ok(== 0)"), "{formatted}");
    assert!(formatted.contains("@ok(>= 0)"), "{formatted}");
    assert!(formatted.contains("@ok(!= -1)"), "{formatted}");
    assert!(formatted.contains("@ok(!= 0)"), "{formatted}");
    assert!(formatted.contains("@ok(== true)"), "{formatted}");

    // Old `@ok(fn_name)` and non-integer `@ok(...)` are rejected.
    expect_compile_err(
        r#"
fn zero_ok(rc: i32) -> bool:
    return rc == 0

@ok(zero_ok)
type Bad = i32

fn main() -> i32:
    return 0
"#,
        native_opts(),
        "ffi.extern.contracts",
    );

    expect_compile_err(
        r#"
@ok(== 0)
type BadFloat = f32

fn main() -> i32:
    return 0
"#,
        native_opts(),
        "ffi.extern.contracts",
    );
}

#[test]
fn com_and_objc_into_from_raw_and_dangling_escape_checks() {
    // 1. Runtime round-trip for `Com[V].into_raw()` / `Com.from_raw(r)`:
    //    `into_raw()` suppresses RAII Release at scope exit; `Com.from_raw(r)` runs it on drop.
    let com_src = r#"
const IID_UNK: [u8, 16] = uuid("00000000-0000-0000-C000-000000000046")
const IID_RAW: [u8, 16] = uuid("44444444-5555-6666-7777-888888888888")

@vtable(com, id(IID_UNK))
vtable IUnk:
    fn query_interface(p: ComRef[IUnk], iid: Ptr[[u8, 16]], out: mut Ptr[Ptr[void]]) -> i32
    fn add_ref(p: ComRef[IUnk]) -> u32
    fn release(p: ComRef[IUnk]) -> u32

@vtable(com, id(IID_RAW))
vtable IRawTest : IUnk:
    fn get_val(p: ComRef[IRawTest]) -> i32

@repr(c), com_drop(raw_com_drop)
struct RawComObj:
    vtbl: Vtbl[IRawTest]
    @com_refs
    refs: Atomic[u32]
    val: i32
    dropped: mut Ptr[i32]

@com_fn(RawComObj.vtbl, IRawTest.get_val)
fn raw_com_get_val(h: RawComObj) -> i32:
    return h.val

fn raw_com_drop(mut h: RawComObj):
    unsafe:
        h.dropped.write(h.dropped.read() + 1)

fn main() -> i32:
    mut drops: [i32, 1] = [0]
    unsafe:
        mut obj = RawComObj(
            vtbl: uninit(),
            refs: Atomic[u32](1),
            val: 42,
            dropped: drops.as_mut_slice().as_mut_ptr(),
        )
        Com.init(obj)
        base = Com.ptr(obj.vtbl)
        mut stashed: Option[ComRef[IRawTest]] = None
        if Com.query[IRawTest](base) is Ok(owned):
            assert(owned.get_val() == 42)
            stashed = Some(owned.into_raw())
        # Owner left scope via `into_raw()`, so refcount is still 2 (1 initial + 1 from query)
        assert(drops[0] == 0)
        assert(obj.refs.load(Ordering.Acquire) == 2)
        if stashed is Some(r):
            adopted = Com.from_raw(r)
            assert(adopted.get_val() == 42)
        # Dropping `adopted` released the queried ref (refcount 2 -> 1)
        assert(obj.refs.load(Ordering.Acquire) == 1)
        assert(drops[0] == 0)
        # Adopting the initial ref and dropping it triggers `raw_com_drop`
        if true:
            _ = Com.from_raw(base)
        assert(drops[0] == 1)
    return 42 + drops[0]
"#;
    assert_eq!(run_jit_i32(com_src), 43);

    // 2. Runtime round-trip for `Objc[T].as_id()` / `Objc[T].into_raw()` / `Objc.from_raw(id)` (macOS).
    #[cfg(target_os = "macos")]
    {
        let objc_src = r#"
@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]
    @sel("init")
    fn init(own v: Objc[NSObject]) -> Objc[NSObject]

@os(macos), drop(objc_raw_drop_guard)
struct ObjcRawDropGuard:
    flag: Option[mut Ptr[i32]]

@os(macos)
fn objc_raw_drop_guard(mut g: ObjcRawDropGuard):
    if g.flag is Some(f):
        unsafe:
            f.write(f.read() + 1)
        g.flag = None

@os(macos)
struct ObjcRawIvar:
    guard: ObjcRawDropGuard

@os(macos), ivar(ObjcRawIvar)
objc NeoRawTransferObj : NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NeoRawTransferObj]
    @sel("init")
    fn init(own v: Objc[NeoRawTransferObj]) -> Objc[NeoRawTransferObj]
    @sel("setFlagPtr:")
    fn set_flag_ptr(v: Id[NSObject], mut st: ObjcRawIvar, p: mut Ptr[i32]):
        st.guard = ObjcRawDropGuard(flag: Some(p))

@os(macos)
fn main() -> i32:
    mut drops: [i32, 1] = [0]
    unsafe:
        mut raw_slot: Option[mut Ptr[void]] = None
        if true:
            obj = NeoRawTransferObj.init(NeoRawTransferObj.alloc())
            obj.set_flag_ptr(drops.as_mut_slice().as_mut_ptr())
            raw_slot = Some(obj.into_raw() as mut Ptr[void])
        # `into_raw()` transferred ownership out — object must still be alive!
        assert(drops[0] == 0)
        if raw_slot is Some(p):
            adopted = Objc.from_raw(p as Id[NeoRawTransferObj])
            assert((adopted.as_id() as u64) != 0)
        # Dropping `adopted` runs `objc_release` -> `dealloc` -> `objc_raw_drop_guard`
        assert(drops[0] == 1)
    return drops[0]
"#;
        assert_eq!(run_jit_i32(objc_src), 1);
    }

    // 3. Direct `as` cast out of owning `Com[V]` or `Objc[T]` is rejected with actionable guidance.
    expect_compile_err(
        r#"
const IID_UNK: [u8, 16] = uuid("00000000-0000-0000-C000-000000000046")
@vtable(com, id(IID_UNK))
vtable IUnk:
    fn query_interface(p: ComRef[IUnk], iid: Ptr[[u8, 16]], out: mut Ptr[Ptr[void]]) -> i32
    fn add_ref(p: ComRef[IUnk]) -> u32
    fn release(p: ComRef[IUnk]) -> u32

fn bad(own c: Com[IUnk]) -> ComRef[IUnk]:
    unsafe:
        return c as ComRef[IUnk]

fn main() -> i32:
    return 0
"#,
        native_opts(),
        "ffi.ptr.quarantine",
    );

    expect_compile_err(
        r#"
@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]
    @sel("init")
    fn init(own v: Objc[NSObject]) -> Objc[NSObject]

@os(macos)
fn bad() -> mut Ptr[void]:
    unsafe:
        o = NSObject.init(NSObject.alloc())
        return o as mut Ptr[void]

fn main() -> i32:
    return 0
"#,
        native_opts(),
        "ffi.ptr.quarantine",
    );

    // 4. Escaping borrowed handle via `return` from a local owning `Objc[T]` is rejected (`ffi.ptr.dangling`).
    expect_compile_err(
        r#"
@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]
    @sel("init")
    fn init(own v: Objc[NSObject]) -> Objc[NSObject]

@os(macos)
fn bad_return() -> Option[mut Ptr[void]]:
    unsafe:
        o = NSObject.init(NSObject.alloc())
        raw = o.as_id() as mut Ptr[void]
        return Some(raw)

fn main() -> i32:
    return 0
"#,
        native_opts(),
        "ffi.ptr.dangling",
    );

    // 5. Escaping borrowed handle into a pointer-backed struct field while owning local drops is rejected (`ffi.ptr.dangling`).
    expect_compile_err(
        r#"
@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]
    @sel("init")
    fn init(own v: Objc[NSObject]) -> Objc[NSObject]

@os(macos)
struct Holder:
    raw: Option[mut Ptr[void]] = None

@os(macos)
fn bad_store(h: mut Ptr[Holder]):
    unsafe:
        o = NSObject.init(NSObject.alloc())
        h.raw = Some(o.as_id() as mut Ptr[void])

fn main() -> i32:
    return 0
"#,
        native_opts(),
        "ffi.ptr.dangling",
    );

    // 6. Escaping borrowed handle when the owning local IS moved out before scope exit is allowed.
    let moved_owner_ok_src = r#"
@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]
    @sel("init")
    fn init(own v: Objc[NSObject]) -> Objc[NSObject]

@os(macos)
struct OutBox:
    raw: Option[Id[NSObject]] = None
    owner: Option[Objc[NSObject]] = None

@os(macos)
fn ok_move_owner(out: mut Ptr[OutBox]):
    unsafe:
        o = NSObject.init(NSObject.alloc())
        out.raw = Some(o.as_id())
        out.owner = Some(o)

fn main() -> i32:
    return 0
"#;
    assert_eq!(run_jit_i32(moved_owner_ok_src), 0);

    // 7. Using an owning handle after `.into_raw()` is rejected as use-after-move.
    expect_compile_err(
        r#"
@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]
    @sel("init")
    fn init(own v: Objc[NSObject]) -> Objc[NSObject]

@os(macos)
fn bad_uam():
    unsafe:
        o = NSObject.init(NSObject.alloc())
        _ = o.into_raw()
        _ = o.as_id()

fn main() -> i32:
    return 0
"#,
        native_opts(),
        "mem.own.affine",
    );

    // 8. Calling `.into_raw()` or `.from_raw()` outside `unsafe:` is rejected (`ffi.ptr.quarantine`).
    expect_compile_err(
        r#"
@os(macos), link("Foundation.framework")
objc NSObject:
    @sel("alloc")
    fn alloc() -> Objc[NSObject]
    @sel("init")
    fn init(own v: Objc[NSObject]) -> Objc[NSObject]

@os(macos)
fn bad_safe(own o: Objc[NSObject]) -> Id[NSObject]:
    return o.into_raw()

fn main() -> i32:
    return 0
"#,
        native_opts(),
        "ffi.ptr.quarantine",
    );
}
