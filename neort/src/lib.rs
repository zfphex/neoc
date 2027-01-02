//! Neolang Runtime Library (`neort`).
//!
//! Built as both:
//! - `rlib` for zero-overhead in-process JIT execution inside `neoc`
//! - `staticlib` (`libneort.a`) for standalone AOT Neolang executables
//!
//! Safety: all raw memory management and C-ABI bindings are quarantined inside `neort`.

#![allow(unsafe_code)]

/// Defines C-ABI `#[unsafe(no_mangle)] pub extern "C" fn` entry points and
/// automatically generates the matching JIT symbol resolver function.
#[macro_export]
macro_rules! export_rt {
    ($resolver:ident; $(
        $(#[$meta:meta])*
        fn $name:ident ( $($arg:ident : $ty:ty),* $(,)? ) $(-> $ret:ty)? $body:block
    )*) => {
        $(
            $(#[$meta])*
            #[unsafe(no_mangle)]
            pub extern "C" fn $name( $($arg : $ty),* ) $(-> $ret)? $body
        )*

        pub fn $resolver(name: &str) -> Option<usize> {
            match name {
                $( stringify!($name) => Some($name as *const () as usize), )*
                _ => None,
            }
        }
    };
}

pub mod audio;
pub mod core;
pub mod file;
pub mod font;
pub mod gpu;
pub mod hash;
pub mod ui_perf;
pub mod walk;

pub use crate::core::*;

#[cfg(not(feature = "gpu"))]
extern "C" fn rt_gpu_feature_disabled() -> ! {
    eprintln!("neort error: GPU runtime function called, but `neort` was built without the `gpu` feature");
    std::process::abort();
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_app_run_main(entry: extern "C" fn() -> i32) -> i32 {
    if core::rt_host_is_offthread_active() != 0 {
        return entry();
    }
    let entry_addr = entry as usize;
    let handle = std::thread::Builder::new()
        .name("neolang-main".to_string())
        .stack_size(8 * 1024 * 1024)
        .spawn(move || {
            let _prof_thread = crate::core::register_profile_thread("neolang-main");
            let f: extern "C" fn() -> i32 = unsafe { std::mem::transmute(entry_addr) };
            f()
        })
        .expect("neort: failed to spawn app thread");
    handle.join().unwrap_or(1)
}

unsafe extern "C" {
    fn sin(x: f64) -> f64;
    fn cos(x: f64) -> f64;
    fn tan(x: f64) -> f64;
    fn asin(x: f64) -> f64;
    fn acos(x: f64) -> f64;
    fn atan(x: f64) -> f64;
    fn atan2(y: f64, x: f64) -> f64;
    fn sqrt(x: f64) -> f64;
    fn pow(x: f64, y: f64) -> f64;
    fn floor(x: f64) -> f64;
    fn ceil(x: f64) -> f64;
    fn round(x: f64) -> f64;
    fn trunc(x: f64) -> f64;
    fn exp(x: f64) -> f64;
    fn log(x: f64) -> f64;
    fn log10(x: f64) -> f64;
    fn sinf(x: f32) -> f32;
    fn cosf(x: f32) -> f32;
    fn tanf(x: f32) -> f32;
    fn asinf(x: f32) -> f32;
    fn acosf(x: f32) -> f32;
    fn atanf(x: f32) -> f32;
    fn atan2f(y: f32, x: f32) -> f32;
    fn powf(x: f32, y: f32) -> f32;
    fn expf(x: f32) -> f32;
    fn logf(x: f32) -> f32;
    fn log10f(x: f32) -> f32;
}

macro_rules! define_runtime_fns {
    (@addr $sym:ident) => { $sym as *const () as usize };
    (@addr $sym:ident : $addr_expr:expr) => { $addr_expr };
    ($(
        $variant:ident => $sym_name:ident $(: $addr_expr:expr)?
    ),* $(,)?) => {
        /// Compiler-known runtime entry points invoked via `Op::CallRuntime`.
        #[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
        #[repr(u16)]
        pub enum RuntimeFn {
            $( $variant, )*
        }

        impl RuntimeFn {
            pub const ALL: &'static [Self] = &[ $( Self::$variant, )* ];

            /// Returns the raw C-ABI function pointer address for JIT emission.
            pub fn addr(self) -> usize {
                match self {
                    $( Self::$variant => define_runtime_fns!(@addr $sym_name $(: $addr_expr)?), )*
                }
            }

            /// Canonical C-ABI symbol name exported by `libneort.a` for AOT linking.
            pub const fn symbol_name(self) -> &'static str {
                match self {
                    $( Self::$variant => stringify!($sym_name), )*
                }
            }

            pub fn from_u16(raw: u16) -> Option<Self> {
                Self::ALL.get(raw as usize).copied()
            }

            pub fn from_symbol_name(name: &str) -> Option<Self> {
                Self::ALL.iter().copied().find(|&f| f.symbol_name() == name)
            }
        }

        /// Returns all compiled runtime function `(address, symbol_name)` pairs for profiler attribution.
        pub fn runtime_symbol_addrs() -> Vec<(usize, &'static str)> {
            let mut out = Vec::with_capacity(RuntimeFn::ALL.len());
            for &f in RuntimeFn::ALL {
                let a = f.addr();
                if a != 0 {
                    out.push((a, f.symbol_name()));
                }
            }
            out
        }
    };
}

#[cfg(feature = "gpu")]
macro_rules! gpu_addr {
    ($sym:ident) => {
        crate::gpu::$sym as *const () as usize
    };
}

#[cfg(not(feature = "gpu"))]
macro_rules! gpu_addr {
    ($sym:ident) => {
        rt_gpu_feature_disabled as *const () as usize
    };
}

define_runtime_fns! {
    // Vec[T]
    VecNew              => rt_vec_new,
    VecPush             => rt_vec_push,
    VecPop              => rt_vec_pop,
    VecInsert           => rt_vec_insert,
    VecRemove           => rt_vec_remove,
    VecReserve          => rt_vec_reserve,
    VecClear            => rt_vec_clear,
    VecResize           => rt_vec_resize,
    VecExtend           => rt_vec_extend,
    VecSortBy           => rt_vec_sort_by,
    VecSort             => rt_vec_sort,
    VecSortByKey        => rt_vec_sort_by_key,
    VecAppend           => rt_vec_append,
    VecCloneCopy        => rt_vec_clone_copy,
    VecDrop             => rt_vec_drop,

    // Map[K, V]
    MapNew              => rt_map_new,
    MapInsert           => rt_map_insert,
    MapGet              => rt_map_get,
    MapContains         => rt_map_contains,
    MapRemove           => rt_map_remove,
    MapLen              => rt_map_len,
    MapClone            => rt_map_clone,
    MapDrop             => rt_map_drop,

    // Region (linear bump arena)
    RegionNew           => rt_region_new,
    RegionAlloc         => rt_region_alloc,
    RegionCheckpoint    => rt_region_checkpoint,
    RegionRestore       => rt_region_restore,
    RegionDrop          => rt_region_drop,
    RegionStackInit     => rt_region_stack_init,
    RegionCstr          => rt_region_cstr,
    RegionWstr          => rt_region_wstr,

    // Chapter 12 Native Interop Runtime Helpers (`spec/12`)
    VolatileCopy        => rt_volatile_copy,
    ComVtblGetOrInit    => rt_com_vtbl_get_or_init,
    ComQueryInterface   => rt_com_query_interface,
    ComAddRef           => rt_com_add_ref,
    ComRelease          => rt_com_release,
    TrampolineAcquire   => rt_trampoline_acquire,
    TrampolineGetFn     => rt_trampoline_get_fn,
    TrampolineGetCtx    => rt_trampoline_get_ctx,
    TrampolineFnPtr     => rt_trampoline_fn_ptr,
    TrampolineRelease   => rt_trampoline_release,
    TryFault            => rt_try_fault,
    ObjcRelease         => rt_objc_release,
    ObjcSel             => rt_objc_sel,
    ObjcClass           => rt_objc_class,
    ObjcImp             => rt_objc_imp,
    ObjcMsgSend         => objc_msgSend      : crate::core::objc_msg_send_addr(),
    ObjcMsgSendSuper    => objc_msgSendSuper : crate::core::objc_msg_send_super_addr(),
    ObjcMsgSendFpret    => objc_msgSend_fpret: crate::core::objc_msg_send_fpret_addr(),
    ObjcMsgSendStret    => objc_msgSend_stret: crate::core::objc_msg_send_stret_addr(),
    ObjcMsgSendSuperStret => objc_msgSendSuper_stret : crate::core::objc_msg_send_super_stret_addr(),
    ObjcRegisterSubclass => rt_objc_register_subclass,
    ObjcIvarPtr         => rt_objc_ivar_ptr,
    ObjcIvarPtrFast     => rt_objc_ivar_ptr_fast,

    // Table[T] (SoA, 64B-aligned, SIMD-padded, lazy slot map)
    TableNew            => rt_table_new,
    TableClone          => rt_table_clone,
    TableCloneEmpty     => rt_table_clone_empty,
    TableReserve        => rt_table_reserve,
    TableClear          => rt_table_clear,
    TablePushRow        => rt_table_push_row,
    TableSpawnRow       => rt_table_spawn_row,
    TableDestroyHandle  => rt_table_destroy_handle,
    TableSwapRemove     => rt_table_swap_remove,
    TableResolveHandle  => rt_table_resolve_handle,
    TableAppend         => rt_table_append,
    TableDrop           => rt_table_drop,

    // Concurrency Primitives (`spec/08`)
    // Atomic[T]
    AtomicLoad8         => rt_atomic_load_8,
    AtomicLoad32        => rt_atomic_load_32,
    AtomicLoad64        => rt_atomic_load_64,
    AtomicStore8        => rt_atomic_store_8,
    AtomicStore32       => rt_atomic_store_32,
    AtomicStore64       => rt_atomic_store_64,
    AtomicSwap8         => rt_atomic_swap_8,
    AtomicSwap32        => rt_atomic_swap_32,
    AtomicSwap64        => rt_atomic_swap_64,
    AtomicFetchAdd32    => rt_atomic_fetch_add_32,
    AtomicFetchAdd64    => rt_atomic_fetch_add_64,
    AtomicFetchSub32    => rt_atomic_fetch_sub_32,
    AtomicFetchSub64    => rt_atomic_fetch_sub_64,
    AtomicFetchOr32     => rt_atomic_fetch_or_32,
    AtomicFetchOr64     => rt_atomic_fetch_or_64,
    AtomicFetchAnd32    => rt_atomic_fetch_and_32,
    AtomicFetchAnd64    => rt_atomic_fetch_and_64,
    AtomicFetchAddF32   => rt_atomic_fetch_add_f32,
    AtomicFetchSubF32   => rt_atomic_fetch_sub_f32,
    AtomicFetchAddF64   => rt_atomic_fetch_add_f64,
    AtomicFetchSubF64   => rt_atomic_fetch_sub_f64,
    AtomicFence         => rt_atomic_fence,
    AtomicCas8          => rt_atomic_cas_8,
    AtomicCas32         => rt_atomic_cas_32,
    AtomicCas64         => rt_atomic_cas_64,
    AtomicWait32        => rt_atomic_wait_32,
    AtomicWaitTimeout32 => rt_atomic_wait_timeout_32,
    AtomicNotifyOne32   => rt_atomic_notify_one_32,
    AtomicNotifyAll32   => rt_atomic_notify_all_32,
    AtomicWake32Fn      => rt_atomic_wake_32_fn,
    HeapAlloc           => rt_heap_alloc,
    HeapFree            => rt_heap_free,
    HostSetCtx          => rt_host_set_ctx,
    HostGetCtx          => rt_host_get_ctx,
    HostRegisterTitleFn => rt_host_register_title_fn,
    HostRegisterDispatch => rt_host_register_dispatch,
    HostIsOffthreadActive => rt_host_is_offthread_active,
    HostDispatchMainSync => rt_host_dispatch_main_sync,
    HostDispatchMainAsync => rt_host_dispatch_main_async,
    HostClaimAppLaunched => rt_host_claim_app_launched,
    WatchIsReloading    => rt_watch_is_reloading,
    WatchSetActiveWaker => rt_watch_set_active_waker,
    WatchTakeParked     => rt_watch_take_parked,
    WatchParkWindow     => rt_watch_park_window,

    // Shared[T] (Atomically Reference-Counted Read-Only Handle)
    SharedNew           => rt_shared_new,
    SharedClone         => rt_shared_clone,
    SharedDec           => rt_shared_dec,
    SharedFree          => rt_shared_free,

    // RingBuffer[T] (Bounded SPSC)
    RingNew             => rt_ring_new,
    RingDrop            => rt_ring_drop,
    RingCapacity        => rt_ring_capacity,
    RingAvailableWrite  => rt_ring_available_write,
    RingAvailableRead   => rt_ring_available_read,
    RingWriteBegin      => rt_ring_write_begin,
    RingWriteCommitSet  => rt_ring_write_commit_set,
    RingWriteEnd        => rt_ring_write_end,
    RingReadBegin       => rt_ring_read_begin,
    RingReadConsumeSet  => rt_ring_read_consume_set,
    RingReadEnd         => rt_ring_read_end,

    // TripleBuffer[Vec[T] | Table[T]] (Wait-Free Container Swap)
    TripleNewVec        => rt_triple_new_vec,
    TripleNewTable      => rt_triple_new_table,
    TripleDrop          => rt_triple_drop,
    TripleBackPtr       => rt_triple_back_ptr,
    TripleFrontPtr      => rt_triple_front_ptr,
    TriplePublish       => rt_triple_publish,
    TripleSwap          => rt_triple_swap,

    // Concurrency & Work-Stealing ThreadPool (`spec/08`)
    ParFor              => rt_par_for,
    ParallelRun         => rt_parallel_run,
    TaskSpawn           => rt_task_spawn,
    TaskJoin            => rt_task_join,
    TaskJoinAll         => rt_task_join_all,
    TaskTryTake         => rt_task_try_take,
    TaskCancel          => rt_task_cancel,
    TaskIsCancelled     => rt_task_is_cancelled,
    TaskDrop            => rt_task_drop,
    AppRunMain          => rt_app_run_main,

    // Profiling & Clock
    ClockCycles         => rt_clock_cycles,
    ClockNanos          => rt_clock_nanos,
    ClockSeconds        => rt_clock_seconds,
    ClockUnixSeconds    => rt_clock_unix_seconds,
    ClockUtcOffset      => rt_clock_utc_offset,
    ClockFrequency      => rt_clock_frequency,
    TimerOverhead       => rt_timer_overhead,
    ProfileEnter        => rt_profile_enter,
    ProfileExit         => rt_profile_exit,
    ProfileThreadEnter  => rt_profile_thread_enter,
    ProfileThreadExit   => rt_profile_thread_exit,
    FastExit            => rt_fast_exit,

    // I/O & Debug
    PrintI64            => rt_print_i64,
    PrintU64            => rt_print_u64,
    PrintF64            => rt_print_f64,
    PrintBool           => rt_print_bool,
    PrintChar           => rt_print_char,
    PrintStr            => rt_print_str,
    PrintFormattedI64   => rt_print_fmt_i64,
    PrintFormattedF64   => rt_print_fmt_f64,
    PrintDebugVal       => rt_print_debug_val,
    PrintNewline        => rt_print_newline,
    PrintSpace          => rt_print_space,

    // Math intrinsics (bound directly to C libm / libSystem — zero wrapper code)
    MathSin             => sin,
    MathCos             => cos,
    MathTan             => tan,
    MathAsin            => asin,
    MathAcos            => acos,
    MathAtan            => atan,
    MathAtan2           => atan2,
    MathSqrt            => sqrt,
    MathPow             => pow,
    MathFloor           => floor,
    MathCeil            => ceil,
    MathRound           => round,
    MathTrunc           => trunc,
    MathExp             => exp,
    MathLog             => log,
    MathLog10           => log10,
    MathSinf            => sinf,
    MathCosf            => cosf,
    MathTanf            => tanf,
    MathAsinf           => asinf,
    MathAcosf           => acosf,
    MathAtanf           => atanf,
    MathAtan2f          => atan2f,
    MathPowf            => powf,
    MathExpf            => expf,
    MathLogf            => logf,
    MathLog10f          => log10f,

    // Traps & Assertions
    TrapBounds          => rt_trap_bounds,
    TrapBoundsAt        => rt_trap_bounds_at,
    TrapBoundsLoc       => rt_trap_bounds_loc,
    TrapContractLoc     => rt_trap_contract_loc,
    TrapDivZero         => rt_trap_div_zero,
    TrapOverflow        => rt_trap_overflow,
    TrapUtf8            => rt_trap_utf8,
    TrapUtf8Loc         => rt_trap_utf8_loc,
    AssertFailBool      => rt_assert_fail_bool,
    AssertFailCmp       => rt_assert_fail_cmp,
    DebugPrint          => rt_debug_print,
    StringPushStr       => rt_string_push_str,
    StringPushChar      => rt_string_push_char,
    StringPopChar       => rt_string_pop_char,
    StringFromUtf8      => rt_string_from_utf8,
    StrFromUtf8         => rt_str_from_utf8,
    StrCmp              => rt_str_cmp,
    StrCmpCi            => rt_str_cmp_ci,
    StrHash             => rt_str_hash,
    StrNextLine         => rt_str_next_line,
    StrNextChar         => rt_str_next_char,
    FmtBegin            => rt_fmt_begin,
    FmtEndString        => rt_fmt_end_string,
    FmtEndPush          => rt_fmt_end_push,
    FmtEndRegion        => rt_fmt_end_region,

    // GPU Buffer & Shader Host Intrinsics (`std/gpu.neo` / `noapi`)
    GpuBufferAlloc      => neolang_gpu_buffer_alloc      : gpu_addr!(neolang_gpu_buffer_alloc),
    GpuBufferAllocInit  => neolang_gpu_buffer_alloc_init : gpu_addr!(neolang_gpu_buffer_alloc_init),
    GpuBufferWrite      => neolang_gpu_buffer_write      : gpu_addr!(neolang_gpu_buffer_write),
    GpuBufferRead       => neolang_gpu_buffer_read       : gpu_addr!(neolang_gpu_buffer_read),
    GpuBufferFree       => neolang_gpu_buffer_free       : gpu_addr!(neolang_gpu_buffer_free),
    GpuShaderMsl        => neolang_gpu_shader_msl        : gpu_addr!(neolang_gpu_shader_msl),
    GpuShaderSpirv      => neolang_gpu_shader_spirv      : gpu_addr!(neolang_gpu_shader_spirv),
}

const MAX_LOADED_LIBS: usize = 64;
static LOADED_LIBS: [std::sync::atomic::AtomicUsize; MAX_LOADED_LIBS] =
    [const { std::sync::atomic::AtomicUsize::new(0) }; MAX_LOADED_LIBS];
static LOADED_LIB_COUNT: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

/// Loads an external C-ABI shared library (`.dll` / `.dylib` / `.so`) so `extern:` symbols
/// exported by it resolve automatically in JIT mode and `neort_stub` executables.
pub fn load_dynamic_library(path: &str) -> Result<(), String> {
    use std::sync::atomic::Ordering;
    #[cfg(windows)]
    let h = {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn LoadLibraryW(name: *const u16) -> *mut ::core::ffi::c_void;
            fn GetLastError() -> u32;
        }
        let wide: Vec<u16> = path.encode_utf16().chain(std::iter::once(0)).collect();
        let h = unsafe { LoadLibraryW(wide.as_ptr()) };
        if h.is_null() {
            let err = unsafe { GetLastError() };
            return Err(format!("LoadLibraryW failed for `{path}` (error {err})"));
        }
        h
    };
    #[cfg(unix)]
    let h = {
        use std::ffi::{CStr, CString};
        unsafe extern "C" {
            fn dlopen(filename: *const i8, flag: i32) -> *mut ::core::ffi::c_void;
            fn dlerror() -> *const i8;
        }
        let cpath = CString::new(path).map_err(|_| format!("invalid path `{path}`"))?;
        #[cfg(target_vendor = "apple")]
        let flags = 0x2 | 0x8; // RTLD_NOW | RTLD_GLOBAL
        #[cfg(not(target_vendor = "apple"))]
        let flags = 0x2 | 0x100; // RTLD_NOW | RTLD_GLOBAL
        let h = unsafe { dlopen(cpath.as_ptr(), flags) };
        if h.is_null() {
            let err = unsafe { dlerror() };
            let msg = if err.is_null() {
                "unknown error".to_string()
            } else {
                unsafe { CStr::from_ptr(err) }.to_string_lossy().into_owned()
            };
            return Err(format!("dlopen failed for `{path}`: {msg}"));
        }
        h
    };
    // Deduplicate already-loaded library handles across repeated JIT compilations / reloads.
    let cur_n = LOADED_LIB_COUNT.load(Ordering::Acquire).min(MAX_LOADED_LIBS);
    for slot in &LOADED_LIBS[..cur_n] {
        if slot.load(Ordering::Acquire) == h as usize {
            return Ok(());
        }
    }
    let idx = LOADED_LIB_COUNT.fetch_add(1, Ordering::AcqRel);
    if idx < MAX_LOADED_LIBS {
        LOADED_LIBS[idx].store(h as usize, Ordering::Release);
        Ok(())
    } else {
        Err(format!("too many loaded libraries (max {MAX_LOADED_LIBS})"))
    }
}

/// Resolves an `extern:` C-ABI symbol address for JIT execution.
/// Checks built-in `neort` bindings (`audio`, `file`, `font`, `gpu`, `hash`, `ui_perf`, `core`), `--load` DLLs, and OS libraries.
pub fn resolve_extern_symbol(name: &str) -> Option<usize> {
    if let Some(addr) = audio::resolve_audio_symbol(name) {
        return Some(addr);
    }
    if let Some(addr) = file::resolve_file_symbol(name) {
        return Some(addr);
    }
    if let Some(addr) = font::resolve_font_symbol(name) {
        return Some(addr);
    }
    if let Some(addr) = gpu::resolve_gpu_symbol(name) {
        return Some(addr);
    }
    if let Some(addr) = hash::resolve_hash_symbol(name) {
        return Some(addr);
    }
    if let Some(addr) = ui_perf::resolve_ui_perf_symbol(name) {
        return Some(addr);
    }
    if let Some(rt) = RuntimeFn::from_symbol_name(name) {
        return Some(rt.addr());
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        unsafe extern "C" {
            fn dlsym(handle: *mut ::core::ffi::c_void, symbol: *const i8) -> *mut ::core::ffi::c_void;
        }
        #[cfg(target_os = "macos")]
        const RTLD_DEFAULT: *mut ::core::ffi::c_void = (-2isize) as *mut ::core::ffi::c_void;
        #[cfg(not(target_os = "macos"))]
        const RTLD_DEFAULT: *mut ::core::ffi::c_void = std::ptr::null_mut();
        if let Ok(cname) = CString::new(name) {
            let n_loaded = LOADED_LIB_COUNT
                .load(std::sync::atomic::Ordering::Acquire)
                .min(MAX_LOADED_LIBS);
            for slot in &LOADED_LIBS[..n_loaded] {
                let h = slot.load(std::sync::atomic::Ordering::Acquire) as *mut ::core::ffi::c_void;
                if !h.is_null() {
                    let ptr = unsafe { dlsym(h, cname.as_ptr()) };
                    if !ptr.is_null() {
                        return Some(ptr as usize);
                    }
                }
            }
            let ptr = unsafe { dlsym(RTLD_DEFAULT, cname.as_ptr()) };
            if !ptr.is_null() {
                return Some(ptr as usize);
            }
        }
    }
    #[cfg(windows)]
    {
        use std::ffi::CString;
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetModuleHandleA(name: *const i8) -> *mut ::core::ffi::c_void;
            fn GetProcAddress(
                module: *mut ::core::ffi::c_void,
                proc_name: *const i8,
            ) -> *mut ::core::ffi::c_void;
        }
        if let Ok(cname) = CString::new(name) {
            let n_loaded = LOADED_LIB_COUNT
                .load(std::sync::atomic::Ordering::Acquire)
                .min(MAX_LOADED_LIBS);
            for slot in &LOADED_LIBS[..n_loaded] {
                let h = slot.load(std::sync::atomic::Ordering::Acquire) as *mut ::core::ffi::c_void;
                if !h.is_null() {
                    let p = unsafe { GetProcAddress(h, cname.as_ptr()) };
                    if !p.is_null() {
                        return Some(p as usize);
                    }
                }
            }
            for dll in [None, Some("kernel32.dll\0"), Some("ucrtbase.dll\0"), Some("msvcrt.dll\0")] {
                let h = unsafe {
                    match dll {
                        None => GetModuleHandleA(std::ptr::null()),
                        Some(d) => GetModuleHandleA(d.as_ptr() as *const i8),
                    }
                };
                if !h.is_null() {
                    let p = unsafe { GetProcAddress(h, cname.as_ptr()) };
                    if !p.is_null() {
                        return Some(p as usize);
                    }
                }
            }
        }
    }
    None
}
