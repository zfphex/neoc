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

pub mod core;
pub mod font;
pub mod gpu;
pub mod window;

pub use crate::core::*;

#[cfg(not(feature = "gpu"))]
extern "C" fn rt_gpu_feature_disabled() -> ! {
    eprintln!("neort error: GPU runtime function called, but `neort` was built without the `gpu` feature");
    std::process::abort();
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
}

macro_rules! define_runtime_fns {
    ($(
        $variant:ident => $sym_name:ident : $addr_expr:expr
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
                    $( Self::$variant => $addr_expr, )*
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

define_runtime_fns! {
    // Vec[T]
    VecNew              => rt_vec_new               : rt_vec_new as *const () as usize,
    VecPush             => rt_vec_push              : rt_vec_push as *const () as usize,
    VecPop              => rt_vec_pop               : rt_vec_pop as *const () as usize,
    VecReserve          => rt_vec_reserve           : rt_vec_reserve as *const () as usize,
    VecClear            => rt_vec_clear             : rt_vec_clear as *const () as usize,
    VecAppend           => rt_vec_append            : rt_vec_append as *const () as usize,
    VecDrop             => rt_vec_drop              : rt_vec_drop as *const () as usize,

    // Map[K, V]
    MapNew              => rt_map_new               : rt_map_new as *const () as usize,
    MapInsert           => rt_map_insert            : rt_map_insert as *const () as usize,
    MapGet              => rt_map_get               : rt_map_get as *const () as usize,
    MapContains         => rt_map_contains          : rt_map_contains as *const () as usize,
    MapRemove           => rt_map_remove            : rt_map_remove as *const () as usize,
    MapLen              => rt_map_len               : rt_map_len as *const () as usize,
    MapDrop             => rt_map_drop              : rt_map_drop as *const () as usize,

    // Region (linear bump arena)
    RegionNew           => rt_region_new            : rt_region_new as *const () as usize,
    RegionAlloc         => rt_region_alloc          : rt_region_alloc as *const () as usize,
    RegionCheckpoint    => rt_region_checkpoint     : rt_region_checkpoint as *const () as usize,
    RegionRestore       => rt_region_restore        : rt_region_restore as *const () as usize,
    RegionDrop          => rt_region_drop           : rt_region_drop as *const () as usize,

    // Table[T] (SoA, 64B-aligned, SIMD-padded, lazy slot map)
    TableNew            => rt_table_new             : rt_table_new as *const () as usize,
    TableCloneEmpty     => rt_table_clone_empty     : rt_table_clone_empty as *const () as usize,
    TableReserve        => rt_table_reserve         : rt_table_reserve as *const () as usize,
    TableClear          => rt_table_clear           : rt_table_clear as *const () as usize,
    TablePushRow        => rt_table_push_row        : rt_table_push_row as *const () as usize,
    TableSpawnRow       => rt_table_spawn_row       : rt_table_spawn_row as *const () as usize,
    TableDestroyHandle  => rt_table_destroy_handle  : rt_table_destroy_handle as *const () as usize,
    TableResolveHandle  => rt_table_resolve_handle  : rt_table_resolve_handle as *const () as usize,
    TableAppend         => rt_table_append          : rt_table_append as *const () as usize,
    TableDrop           => rt_table_drop            : rt_table_drop as *const () as usize,

    // Channel[T]
    ChannelNew          => rt_channel_new           : rt_channel_new as *const () as usize,
    ChannelSend         => rt_channel_send          : rt_channel_send as *const () as usize,
    ChannelRecv         => rt_channel_recv          : rt_channel_recv as *const () as usize,
    ChannelTryRecv      => rt_channel_try_recv      : rt_channel_try_recv as *const () as usize,
    ChannelDrop         => rt_channel_drop          : rt_channel_drop as *const () as usize,

    // Concurrency & Work-Stealing ThreadPool (`spec/08`)
    ParFor              => rt_par_for               : rt_par_for as *const () as usize,
    ParallelRun         => rt_parallel_run          : rt_parallel_run as *const () as usize,
    TaskSpawn           => rt_task_spawn            : rt_task_spawn as *const () as usize,
    TaskJoin            => rt_task_join             : rt_task_join as *const () as usize,
    TaskJoinAll         => rt_task_join_all         : rt_task_join_all as *const () as usize,
    TaskTryTake         => rt_task_try_take         : rt_task_try_take as *const () as usize,
    TaskCancel          => rt_task_cancel           : rt_task_cancel as *const () as usize,
    TaskDrop            => rt_task_drop             : rt_task_drop as *const () as usize,

    // Profiling & Clock
    ClockCycles         => rt_clock_cycles          : rt_clock_cycles as *const () as usize,
    ClockNanos          => rt_clock_nanos           : rt_clock_nanos as *const () as usize,
    ClockFrequency      => rt_clock_frequency       : rt_clock_frequency as *const () as usize,
    TimerOverhead       => rt_timer_overhead        : rt_timer_overhead as *const () as usize,
    ProfileEnter        => rt_profile_enter         : rt_profile_enter as *const () as usize,
    ProfileExit         => rt_profile_exit          : rt_profile_exit as *const () as usize,

    // I/O & Debug
    PrintI64            => rt_print_i64             : rt_print_i64 as *const () as usize,
    PrintF64            => rt_print_f64             : rt_print_f64 as *const () as usize,
    PrintBool           => rt_print_bool            : rt_print_bool as *const () as usize,
    PrintStr            => rt_print_str             : rt_print_str as *const () as usize,
    PrintFormattedI64   => rt_print_fmt_i64         : rt_print_fmt_i64 as *const () as usize,
    PrintFormattedF64   => rt_print_fmt_f64         : rt_print_fmt_f64 as *const () as usize,
    PrintNewline        => rt_print_newline         : rt_print_newline as *const () as usize,
    PrintSpace          => rt_print_space           : rt_print_space as *const () as usize,

    // Math intrinsics (bound directly to C libm / libSystem — zero wrapper code)
    MathSin             => sin                      : sin as *const () as usize,
    MathCos             => cos                      : cos as *const () as usize,
    MathTan             => tan                      : tan as *const () as usize,
    MathAsin            => asin                     : asin as *const () as usize,
    MathAcos            => acos                     : acos as *const () as usize,
    MathAtan            => atan                     : atan as *const () as usize,
    MathAtan2           => atan2                    : atan2 as *const () as usize,
    MathSqrt            => sqrt                     : sqrt as *const () as usize,
    MathPow             => pow                      : pow as *const () as usize,

    // Traps & Assertions
    TrapBounds          => rt_trap_bounds           : rt_trap_bounds as *const () as usize,
    TrapDivZero         => rt_trap_div_zero         : rt_trap_div_zero as *const () as usize,
    TrapOverflow        => rt_trap_overflow         : rt_trap_overflow as *const () as usize,
    AssertFailBool      => rt_assert_fail_bool      : rt_assert_fail_bool as *const () as usize,
    AssertFailCmp       => rt_assert_fail_cmp       : rt_assert_fail_cmp as *const () as usize,
    DebugPrint          => rt_debug_print           : rt_debug_print as *const () as usize,
    StringPushStr       => rt_string_push_str       : rt_string_push_str as *const () as usize,
    StringFromUtf8      => rt_string_from_utf8      : rt_string_from_utf8 as *const () as usize,
    FmtBegin            => rt_fmt_begin             : rt_fmt_begin as *const () as usize,
    FmtEndString        => rt_fmt_end_string        : rt_fmt_end_string as *const () as usize,
    FmtEndPush          => rt_fmt_end_push          : rt_fmt_end_push as *const () as usize,
    FmtEndRegion        => rt_fmt_end_region        : rt_fmt_end_region as *const () as usize,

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
    if let Some(addr) = font::resolve_font_symbol(name) {
        return Some(addr);
    }
    if let Some(addr) = gpu::resolve_gpu_symbol(name) {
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
