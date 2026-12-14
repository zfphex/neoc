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
pub mod ui_power;
pub mod window;

pub use crate::core::*;
pub use crate::ui_power::*;

#[cfg(not(feature = "gpu"))]
extern "C" fn rt_gpu_feature_disabled() -> ! {
    eprintln!("neort error: GPU runtime function called, but `neort` was built without the `gpu` feature");
    std::process::abort();
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_app_run_main(entry: extern "C" fn() -> i32) -> i32 {
    #[cfg(feature = "window")]
    {
        neowin::run_main(entry)
    }
    #[cfg(not(feature = "window"))]
    {
        let _ = entry;
        eprintln!("neort error: `@offthread` requires `neort` built with the `window` feature");
        std::process::abort();
    }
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

/// Compiler-known runtime static data symbols addressed via `Op::RuntimeDataAddr`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum RuntimeData {
    UiDirtyMask,
    UiTick,
}

impl RuntimeData {
    pub const ALL: &'static [Self] = &[Self::UiDirtyMask, Self::UiTick];

    /// Returns the raw address of the static symbol for JIT emission.
    pub fn addr(self) -> usize {
        match self {
            Self::UiDirtyMask => (&raw const NEO_UI_DIRTY_MASK) as usize,
            Self::UiTick => (&raw const NEO_UI_TICK) as usize,
        }
    }

    /// Canonical C-ABI symbol name exported by `libneort` / `libneoc` for AOT linking.
    pub const fn symbol_name(self) -> &'static str {
        match self {
            Self::UiDirtyMask => "NEO_UI_DIRTY_MASK",
            Self::UiTick => "NEO_UI_TICK",
        }
    }

    pub fn from_u16(raw: u16) -> Option<Self> {
        Self::ALL.get(raw as usize).copied()
    }

    pub fn from_symbol_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|&d| d.symbol_name() == name)
    }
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
    VecSortBy           => rt_vec_sort_by,
    VecAppend           => rt_vec_append,
    VecDrop             => rt_vec_drop,

    // Map[K, V]
    MapNew              => rt_map_new,
    MapInsert           => rt_map_insert,
    MapGet              => rt_map_get,
    MapContains         => rt_map_contains,
    MapRemove           => rt_map_remove,
    MapLen              => rt_map_len,
    MapDrop             => rt_map_drop,

    // Region (linear bump arena)
    RegionNew           => rt_region_new,
    RegionAlloc         => rt_region_alloc,
    RegionCheckpoint    => rt_region_checkpoint,
    RegionRestore       => rt_region_restore,
    RegionDrop          => rt_region_drop,

    // Table[T] (SoA, 64B-aligned, SIMD-padded, lazy slot map)
    TableNew            => rt_table_new,
    TableCloneEmpty     => rt_table_clone_empty,
    TableReserve        => rt_table_reserve,
    TableClear          => rt_table_clear,
    TablePushRow        => rt_table_push_row,
    TableSpawnRow       => rt_table_spawn_row,
    TableDestroyHandle  => rt_table_destroy_handle,
    TableResolveHandle  => rt_table_resolve_handle,
    TableAppend         => rt_table_append,
    TableDrop           => rt_table_drop,
    TableEnableUiTrack  => rt_table_enable_ui_tracking,
    TableMarkRowDirty   => rt_table_mark_row_dirty,
    TableMarkRangeDirty => rt_table_mark_rows_range_dirty,
    TableRowSlot        => rt_table_row_slot,

    // UI Dirty Mask, 2-Slot Tick Protocol & Debug Damage
    UiDirtyMaskTake     => rt_ui_dirty_mask_take,
    UiDirtyMaskOr       => rt_ui_dirty_mask_or,
    UiFrameBegin        => rt_ui_frame_begin,
    UiTickLoad          => rt_ui_tick_load,
    UiTickAdvance       => rt_ui_tick_advance,
    StateRollSlot       => rt_state_roll_slot,
    StateReadDirty      => rt_state_read_dirty,
    UiDebugDamage       => rt_ui_debug_damage,
    UiSetDebugDamage    => rt_ui_set_debug_damage,
    UiPowerFrameReport  => rt_ui_power_frame_report,

    // Concurrency Primitives (`spec/08`)
    // Atomic[T]
    AtomicNew32         => rt_atomic_new_32,
    AtomicNew64         => rt_atomic_new_64,
    AtomicShare32       => rt_atomic_share_32,
    AtomicShare64       => rt_atomic_share_64,
    AtomicDrop32        => rt_atomic_drop_32,
    AtomicDrop64        => rt_atomic_drop_64,
    AtomicLoad32        => rt_atomic_load_32,
    AtomicLoad64        => rt_atomic_load_64,
    AtomicStore32       => rt_atomic_store_32,
    AtomicStore64       => rt_atomic_store_64,
    AtomicSwap32        => rt_atomic_swap_32,
    AtomicSwap64        => rt_atomic_swap_64,
    AtomicFetchAdd32    => rt_atomic_fetch_add_32,
    AtomicFetchAdd64    => rt_atomic_fetch_add_64,
    AtomicFetchSub32    => rt_atomic_fetch_sub_32,
    AtomicFetchSub64    => rt_atomic_fetch_sub_64,
    AtomicFetchAddF32   => rt_atomic_fetch_add_f32,
    AtomicFetchSubF32   => rt_atomic_fetch_sub_f32,
    AtomicFetchAddF64   => rt_atomic_fetch_add_f64,
    AtomicFetchSubF64   => rt_atomic_fetch_sub_f64,
    AtomicCas32         => rt_atomic_cas_32,
    AtomicCas64         => rt_atomic_cas_64,
    AtomicWait32        => rt_atomic_wait_32,
    AtomicNotifyOne32   => rt_atomic_notify_one_32,
    AtomicNotifyAll32   => rt_atomic_notify_all_32,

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
    ClockFrequency      => rt_clock_frequency,
    TimerOverhead       => rt_timer_overhead,
    ProfileEnter        => rt_profile_enter,
    ProfileExit         => rt_profile_exit,

    // I/O & Debug
    PrintI64            => rt_print_i64,
    PrintF64            => rt_print_f64,
    PrintBool           => rt_print_bool,
    PrintStr            => rt_print_str,
    PrintFormattedI64   => rt_print_fmt_i64,
    PrintFormattedF64   => rt_print_fmt_f64,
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

    // Traps & Assertions
    TrapBounds          => rt_trap_bounds,
    TrapDivZero         => rt_trap_div_zero,
    TrapOverflow        => rt_trap_overflow,
    AssertFailBool      => rt_assert_fail_bool,
    AssertFailCmp       => rt_assert_fail_cmp,
    DebugPrint          => rt_debug_print,
    StringPushStr       => rt_string_push_str,
    StringFromUtf8      => rt_string_from_utf8,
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

/// Resolves an `extern:` C-ABI symbol address for JIT execution.
/// Checks built-in `neort` bindings (`window`, `font`, `gpu`, `core`) and OS dynamic libraries (`dlsym`).
pub fn resolve_extern_symbol(name: &str) -> Option<usize> {
    if let Some(addr) = window::resolve_window_symbol(name) {
        return Some(addr);
    }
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
    if let Some(rt) = RuntimeFn::from_symbol_name(name) {
        return Some(rt.addr());
    }
    if let Some(rd) = RuntimeData::from_symbol_name(name) {
        return Some(rd.addr());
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
