//! Runtime support library for Neolang Core v1 (`runtime.rs`).
//!
//! Houses runtime backing operations for `Vec[T]`, `Map[K, V]`, `Region`,
//! 64B-aligned SIMD-padded `Table[T]`, work-stealing `ThreadPool`, `Task[T]`,
//! `Channel[T]`, `Profiler`, formatted `print`/`write`/`debug`, and math intrinsics.
//!
//! Safety: all raw memory management is quarantined strictly inside this module.

#![allow(unsafe_code)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;

/// Compiler-known runtime entry points invoked via `Op::CallRuntime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum RuntimeFn {
    // Vec[T]
    VecNew,
    VecPush,
    VecPop,
    VecReserve,
    VecClear,
    VecAppend,
    VecDrop,

    // Map[K, V]
    MapNew,
    MapInsert,
    MapGet,
    MapContains,
    MapRemove,
    MapLen,
    MapDrop,

    // Region (linear bump arena)
    RegionNew,
    RegionAlloc,
    RegionCheckpoint,
    RegionRestore,
    RegionDrop,

    // Table[T] (SoA, 64B-aligned, SIMD-padded, lazy slot map)
    TableNew,
    TableCloneEmpty,
    TableReserve,
    TableClear,
    TablePushRow,
    TableSpawnRow,
    TableDestroyHandle,
    TableResolveHandle,
    TableAppend,
    TableDrop,

    // Channel[T]
    ChannelNew,
    ChannelSend,
    ChannelRecv,
    ChannelTryRecv,
    ChannelDrop,

    // Concurrency & Work-Stealing ThreadPool (`spec/08`)
    ParFor,
    ParallelRun,
    TaskSpawn,
    TaskJoin,
    TaskJoinAll,
    TaskTryTake,
    TaskCancel,
    TaskDrop,

    // Profiling & Clock
    ClockCycles,
    ClockNanos,
    ClockFrequency,
    TimerOverhead,
    ProfileEnter,
    ProfileExit,

    // I/O & Debug
    PrintI64,
    PrintF64,
    PrintBool,
    PrintStr,
    PrintFormattedI64,
    PrintFormattedF64,
    PrintNewline,
    PrintSpace,

    // Math intrinsics
    MathSin,
    MathCos,
    MathTan,
    MathAsin,
    MathAcos,
    MathAtan,
    MathAtan2,
    MathSqrt,
    MathPow,

    // Traps & Assertions
    TrapBounds,
    TrapDivZero,
    TrapOverflow,
    AssertMsgBegin,
    AssertFailBool,
    AssertFailCmp,
    DebugPrint,
    StringPushStr,
    StringFromUtf8,
    FmtBegin,
    FmtEndString,
    FmtEndPush,
    FmtEndRegion,

    // GPU Buffer & Shader Host Intrinsics (`std/gpu.neo` / `noapi`)
    GpuBufferAlloc,
    GpuBufferAllocInit,
    GpuBufferWrite,
    GpuBufferRead,
    GpuBufferFree,
    GpuShaderMsl,
    GpuShaderSpirv,
}

impl RuntimeFn {
    /// Returns the raw C-ABI function pointer address for JIT emission.
    pub fn addr(self) -> usize {
        match self {
            Self::VecNew => rt_vec_new as *const () as usize,
            Self::VecPush => rt_vec_push as *const () as usize,
            Self::VecPop => rt_vec_pop as *const () as usize,
            Self::VecReserve => rt_vec_reserve as *const () as usize,
            Self::VecClear => rt_vec_clear as *const () as usize,
            Self::VecAppend => rt_vec_append as *const () as usize,
            Self::VecDrop => rt_vec_drop as *const () as usize,
            Self::MapNew => rt_map_new as *const () as usize,
            Self::MapInsert => rt_map_insert as *const () as usize,
            Self::MapGet => rt_map_get as *const () as usize,
            Self::MapContains => rt_map_contains as *const () as usize,
            Self::MapRemove => rt_map_remove as *const () as usize,
            Self::MapLen => rt_map_len as *const () as usize,
            Self::MapDrop => rt_map_drop as *const () as usize,
            Self::RegionNew => rt_region_new as *const () as usize,
            Self::RegionAlloc => rt_region_alloc as *const () as usize,
            Self::RegionCheckpoint => rt_region_checkpoint as *const () as usize,
            Self::RegionRestore => rt_region_restore as *const () as usize,
            Self::RegionDrop => rt_region_drop as *const () as usize,
            Self::TableNew => rt_table_new as *const () as usize,
            Self::TableCloneEmpty => rt_table_clone_empty as *const () as usize,
            Self::TableReserve => rt_table_reserve as *const () as usize,
            Self::TableClear => rt_table_clear as *const () as usize,
            Self::TablePushRow => rt_table_push_row as *const () as usize,
            Self::TableSpawnRow => rt_table_spawn_row as *const () as usize,
            Self::TableDestroyHandle => rt_table_destroy_handle as *const () as usize,
            Self::TableResolveHandle => rt_table_resolve_handle as *const () as usize,
            Self::TableAppend => rt_table_append as *const () as usize,
            Self::TableDrop => rt_table_drop as *const () as usize,
            Self::ChannelNew => rt_channel_new as *const () as usize,
            Self::ChannelSend => rt_channel_send as *const () as usize,
            Self::ChannelRecv => rt_channel_recv as *const () as usize,
            Self::ChannelTryRecv => rt_channel_try_recv as *const () as usize,
            Self::ChannelDrop => rt_channel_drop as *const () as usize,
            Self::ParFor => rt_par_for as *const () as usize,
            Self::ParallelRun => rt_parallel_run as *const () as usize,
            Self::TaskSpawn => rt_task_spawn as *const () as usize,
            Self::TaskJoin => rt_task_join as *const () as usize,
            Self::TaskJoinAll => rt_task_join_all as *const () as usize,
            Self::TaskTryTake => rt_task_try_take as *const () as usize,
            Self::TaskCancel => rt_task_cancel as *const () as usize,
            Self::TaskDrop => rt_task_drop as *const () as usize,
            Self::ClockCycles => rt_clock_cycles as *const () as usize,
            Self::ClockNanos => rt_clock_nanos as *const () as usize,
            Self::ClockFrequency => rt_clock_frequency as *const () as usize,
            Self::TimerOverhead => rt_timer_overhead as *const () as usize,
            Self::ProfileEnter => rt_profile_enter as *const () as usize,
            Self::ProfileExit => rt_profile_exit as *const () as usize,
            Self::PrintI64 => rt_print_i64 as *const () as usize,
            Self::PrintF64 => rt_print_f64 as *const () as usize,
            Self::PrintBool => rt_print_bool as *const () as usize,
            Self::PrintStr => rt_print_str as *const () as usize,
            Self::PrintFormattedI64 => rt_print_fmt_i64 as *const () as usize,
            Self::PrintFormattedF64 => rt_print_fmt_f64 as *const () as usize,
            Self::PrintNewline => rt_print_newline as *const () as usize,
            Self::PrintSpace => rt_print_space as *const () as usize,
            Self::MathSin => rt_sin as *const () as usize,
            Self::MathCos => rt_cos as *const () as usize,
            Self::MathTan => rt_tan as *const () as usize,
            Self::MathAsin => rt_asin as *const () as usize,
            Self::MathAcos => rt_acos as *const () as usize,
            Self::MathAtan => rt_atan as *const () as usize,
            Self::MathAtan2 => rt_atan2 as *const () as usize,
            Self::MathSqrt => rt_sqrt as *const () as usize,
            Self::MathPow => rt_pow as *const () as usize,
            Self::TrapBounds => rt_trap_bounds as *const () as usize,
            Self::TrapDivZero => rt_trap_div_zero as *const () as usize,
            Self::TrapOverflow => rt_trap_overflow as *const () as usize,
            Self::AssertMsgBegin => rt_assert_msg_begin as *const () as usize,
            Self::AssertFailBool => rt_assert_fail_bool as *const () as usize,
            Self::AssertFailCmp => rt_assert_fail_cmp as *const () as usize,
            Self::DebugPrint => rt_debug_print as *const () as usize,
            Self::StringPushStr => rt_string_push_str as *const () as usize,
            Self::StringFromUtf8 => rt_string_from_utf8 as *const () as usize,
            Self::FmtBegin => rt_fmt_begin as *const () as usize,
            Self::FmtEndString => rt_fmt_end_string as *const () as usize,
            Self::FmtEndPush => rt_fmt_end_push as *const () as usize,
            Self::FmtEndRegion => rt_fmt_end_region as *const () as usize,
            Self::GpuBufferAlloc => crate::runtime_gpu::neolang_gpu_buffer_alloc as *const () as usize,
            Self::GpuBufferAllocInit => {
                crate::runtime_gpu::neolang_gpu_buffer_alloc_init as *const () as usize
            }
            Self::GpuBufferWrite => crate::runtime_gpu::neolang_gpu_buffer_write as *const () as usize,
            Self::GpuBufferRead => crate::runtime_gpu::neolang_gpu_buffer_read as *const () as usize,
            Self::GpuBufferFree => crate::runtime_gpu::neolang_gpu_buffer_free as *const () as usize,
            Self::GpuShaderMsl => crate::runtime_gpu::neolang_gpu_shader_msl as *const () as usize,
            Self::GpuShaderSpirv => {
                crate::runtime_gpu::neolang_gpu_shader_spirv as *const () as usize
            }
        }
    }

    /// Canonical C-ABI symbol name exported by `libneoc` for AOT linking.
    pub const fn symbol_name(self) -> &'static str {
        match self {
            Self::VecNew => "rt_vec_new",
            Self::VecPush => "rt_vec_push",
            Self::VecPop => "rt_vec_pop",
            Self::VecReserve => "rt_vec_reserve",
            Self::VecClear => "rt_vec_clear",
            Self::VecAppend => "rt_vec_append",
            Self::VecDrop => "rt_vec_drop",
            Self::MapNew => "rt_map_new",
            Self::MapInsert => "rt_map_insert",
            Self::MapGet => "rt_map_get",
            Self::MapContains => "rt_map_contains",
            Self::MapRemove => "rt_map_remove",
            Self::MapLen => "rt_map_len",
            Self::MapDrop => "rt_map_drop",
            Self::RegionNew => "rt_region_new",
            Self::RegionAlloc => "rt_region_alloc",
            Self::RegionCheckpoint => "rt_region_checkpoint",
            Self::RegionRestore => "rt_region_restore",
            Self::RegionDrop => "rt_region_drop",
            Self::TableNew => "rt_table_new",
            Self::TableCloneEmpty => "rt_table_clone_empty",
            Self::TableReserve => "rt_table_reserve",
            Self::TableClear => "rt_table_clear",
            Self::TablePushRow => "rt_table_push_row",
            Self::TableSpawnRow => "rt_table_spawn_row",
            Self::TableDestroyHandle => "rt_table_destroy_handle",
            Self::TableResolveHandle => "rt_table_resolve_handle",
            Self::TableAppend => "rt_table_append",
            Self::TableDrop => "rt_table_drop",
            Self::ChannelNew => "rt_channel_new",
            Self::ChannelSend => "rt_channel_send",
            Self::ChannelRecv => "rt_channel_recv",
            Self::ChannelTryRecv => "rt_channel_try_recv",
            Self::ChannelDrop => "rt_channel_drop",
            Self::ParFor => "rt_par_for",
            Self::ParallelRun => "rt_parallel_run",
            Self::TaskSpawn => "rt_task_spawn",
            Self::TaskJoin => "rt_task_join",
            Self::TaskJoinAll => "rt_task_join_all",
            Self::TaskTryTake => "rt_task_try_take",
            Self::TaskCancel => "rt_task_cancel",
            Self::TaskDrop => "rt_task_drop",
            Self::ClockCycles => "rt_clock_cycles",
            Self::ClockNanos => "rt_clock_nanos",
            Self::ClockFrequency => "rt_clock_frequency",
            Self::TimerOverhead => "rt_timer_overhead",
            Self::ProfileEnter => "rt_profile_enter",
            Self::ProfileExit => "rt_profile_exit",
            Self::PrintI64 => "rt_print_i64",
            Self::PrintF64 => "rt_print_f64",
            Self::PrintBool => "rt_print_bool",
            Self::PrintStr => "rt_print_str",
            Self::PrintFormattedI64 => "rt_print_fmt_i64",
            Self::PrintFormattedF64 => "rt_print_fmt_f64",
            Self::PrintNewline => "rt_print_newline",
            Self::PrintSpace => "rt_print_space",
            Self::MathSin => "rt_sin",
            Self::MathCos => "rt_cos",
            Self::MathTan => "rt_tan",
            Self::MathAsin => "rt_asin",
            Self::MathAcos => "rt_acos",
            Self::MathAtan => "rt_atan",
            Self::MathAtan2 => "rt_atan2",
            Self::MathSqrt => "rt_sqrt",
            Self::MathPow => "rt_pow",
            Self::TrapBounds => "rt_trap_bounds",
            Self::TrapDivZero => "rt_trap_div_zero",
            Self::TrapOverflow => "rt_trap_overflow",
            Self::AssertMsgBegin => "rt_assert_msg_begin",
            Self::AssertFailBool => "rt_assert_fail_bool",
            Self::AssertFailCmp => "rt_assert_fail_cmp",
            Self::DebugPrint => "rt_debug_print",
            Self::StringPushStr => "rt_string_push_str",
            Self::StringFromUtf8 => "rt_string_from_utf8",
            Self::FmtBegin => "rt_fmt_begin",
            Self::FmtEndString => "rt_fmt_end_string",
            Self::FmtEndPush => "rt_fmt_end_push",
            Self::FmtEndRegion => "rt_fmt_end_region",
            Self::GpuBufferAlloc => "neolang_gpu_buffer_alloc",
            Self::GpuBufferAllocInit => "neolang_gpu_buffer_alloc_init",
            Self::GpuBufferWrite => "neolang_gpu_buffer_write",
            Self::GpuBufferRead => "neolang_gpu_buffer_read",
            Self::GpuBufferFree => "neolang_gpu_buffer_free",
            Self::GpuShaderMsl => "neolang_gpu_shader_msl",
            Self::GpuShaderSpirv => "neolang_gpu_shader_spirv",
        }
    }

    pub const ALL: &'static [Self] = &[
        Self::VecNew,
        Self::VecPush,
        Self::VecPop,
        Self::VecReserve,
        Self::VecClear,
        Self::VecAppend,
        Self::VecDrop,
        Self::MapNew,
        Self::MapInsert,
        Self::MapGet,
        Self::MapContains,
        Self::MapRemove,
        Self::MapLen,
        Self::MapDrop,
        Self::RegionNew,
        Self::RegionAlloc,
        Self::RegionCheckpoint,
        Self::RegionRestore,
        Self::RegionDrop,
        Self::TableNew,
        Self::TableCloneEmpty,
        Self::TableReserve,
        Self::TableClear,
        Self::TablePushRow,
        Self::TableSpawnRow,
        Self::TableDestroyHandle,
        Self::TableResolveHandle,
        Self::TableAppend,
        Self::TableDrop,
        Self::ChannelNew,
        Self::ChannelSend,
        Self::ChannelRecv,
        Self::ChannelTryRecv,
        Self::ChannelDrop,
        Self::ParFor,
        Self::ParallelRun,
        Self::TaskSpawn,
        Self::TaskJoin,
        Self::TaskJoinAll,
        Self::TaskTryTake,
        Self::TaskCancel,
        Self::TaskDrop,
        Self::ClockCycles,
        Self::ClockNanos,
        Self::ClockFrequency,
        Self::TimerOverhead,
        Self::ProfileEnter,
        Self::ProfileExit,
        Self::PrintI64,
        Self::PrintF64,
        Self::PrintBool,
        Self::PrintStr,
        Self::PrintFormattedI64,
        Self::PrintFormattedF64,
        Self::PrintNewline,
        Self::PrintSpace,
        Self::MathSin,
        Self::MathCos,
        Self::MathTan,
        Self::MathAsin,
        Self::MathAcos,
        Self::MathAtan,
        Self::MathAtan2,
        Self::MathSqrt,
        Self::MathPow,
        Self::TrapBounds,
        Self::TrapDivZero,
        Self::TrapOverflow,
        Self::AssertMsgBegin,
        Self::AssertFailBool,
        Self::AssertFailCmp,
        Self::DebugPrint,
        Self::StringPushStr,
        Self::StringFromUtf8,
        Self::FmtBegin,
        Self::FmtEndString,
        Self::FmtEndPush,
        Self::FmtEndRegion,
        Self::GpuBufferAlloc,
        Self::GpuBufferAllocInit,
        Self::GpuBufferWrite,
        Self::GpuBufferRead,
        Self::GpuBufferFree,
        Self::GpuShaderMsl,
        Self::GpuShaderSpirv,
    ];

    pub fn from_u16(raw: u16) -> Option<Self> {
        Self::ALL.iter().copied().find(|&f| f as u16 == raw)
    }

    pub fn from_symbol_name(name: &str) -> Option<Self> {
        Self::ALL.iter().copied().find(|&f| f.symbol_name() == name)
    }
}

/// Resolves an `extern:` C-ABI symbol address for JIT execution.
/// Checks built-in `minwin` bindings, `neoc` runtime symbols, and OS dynamic libraries (`dlsym`).
pub fn resolve_extern_symbol(name: &str) -> Option<usize> {
    if let Some(addr) = crate::runtime_window::resolve_window_symbol(name) {
        return Some(addr);
    }
    if let Some(addr) = crate::runtime_font::resolve_font_symbol(name) {
        return Some(addr);
    }
    if let Some(addr) = crate::runtime_gpu::resolve_gpu_symbol(name) {
        return Some(addr);
    }
    if let Some(rt) = RuntimeFn::from_symbol_name(name) {
        return Some(rt.addr());
    }
    #[cfg(unix)]
    {
        use std::ffi::CString;
        unsafe extern "C" {
            fn dlsym(handle: *mut core::ffi::c_void, symbol: *const i8) -> *mut core::ffi::c_void;
        }
        #[cfg(target_os = "macos")]
        const RTLD_DEFAULT: *mut core::ffi::c_void = (-2isize) as *mut core::ffi::c_void;
        #[cfg(not(target_os = "macos"))]
        const RTLD_DEFAULT: *mut core::ffi::c_void = std::ptr::null_mut();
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
            fn GetModuleHandleA(name: *const i8) -> *mut core::ffi::c_void;
            fn GetProcAddress(
                module: *mut core::ffi::c_void,
                proc_name: *const i8,
            ) -> *mut core::ffi::c_void;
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

// ---------------------------------------------------------------------------
// 1. Vec[T] (24-byte header: { ptr: *mut u8, len: u64, cap: u64 })
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct NeoVec {
    pub ptr: *mut u8,
    pub len: u64,
    pub cap: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_new(out: *mut NeoVec) {
    unsafe {
        (*out).ptr = std::ptr::null_mut();
        (*out).len = 0;
        (*out).cap = 0;
    }
}

#[inline]
fn layout_checked(bytes: usize, align: usize) -> Layout {
    match Layout::from_size_align(bytes, align) {
        Ok(l) => l,
        Err(_) => {
            eprintln!("neoc runtime abort: allocation layout overflow ({bytes} bytes, align {align})");
            std::process::abort();
        }
    }
}

#[inline]
unsafe fn alloc_zeroed_checked(bytes: usize, align: usize) -> *mut u8 {
    let layout = layout_checked(bytes, align);
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_reserve(v: *mut NeoVec, elem_size: u64, new_cap: u64) {
    if v.is_null() {
        rt_trap_bounds();
    }
    unsafe {
        let v = &mut *v;
        if new_cap <= v.cap {
            return;
        }
        let Some(cap) = new_cap.max(8).checked_next_power_of_two() else {
            eprintln!("neoc runtime abort: Vec capacity overflow");
            std::process::abort();
        };
        let esz = (elem_size as usize).max(1);
        let Some(new_bytes) = (cap as usize).checked_mul(esz) else {
            eprintln!("neoc runtime abort: Vec byte-size overflow");
            std::process::abort();
        };
        let new_ptr = alloc_zeroed_checked(new_bytes, 16);
        if !v.ptr.is_null() {
            if v.len > 0 {
                std::ptr::copy_nonoverlapping(v.ptr, new_ptr, v.len as usize * esz);
            }
            let old_layout = Layout::from_size_align_unchecked(v.cap as usize * esz, 16);
            dealloc(v.ptr, old_layout);
        }
        v.ptr = new_ptr;
        v.cap = cap;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_push(v: *mut NeoVec, elem_size: u64, elem_ptr: *const u8) {
    unsafe {
        let (len, cap) = {
            let rv = &*v;
            (rv.len, rv.cap)
        };
        if len == cap {
            let next = if cap == 0 { 8 } else { cap * 2 };
            rt_vec_reserve(v, elem_size, next);
        }
        let rv = &mut *v;
        let esz = elem_size as usize;
        let dst = rv.ptr.add(rv.len as usize * esz);
        std::ptr::copy_nonoverlapping(elem_ptr, dst, esz);
        rv.len += 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_pop(v: *mut NeoVec, elem_size: u64, out_ptr: *mut u8) -> u8 {
    unsafe {
        let rv = &mut *v;
        if rv.len == 0 {
            return 0;
        }
        rv.len -= 1;
        let esz = elem_size as usize;
        let src = rv.ptr.add(rv.len as usize * esz);
        std::ptr::copy_nonoverlapping(src, out_ptr, esz);
        1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_clear(v: *mut NeoVec) {
    unsafe {
        (*v).len = 0;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_append(dst: *mut NeoVec, src: *const NeoVec, elem_size: u64) {
    unsafe {
        let s = &*src;
        if s.len == 0 {
            return;
        }
        let d_len = (*dst).len;
        rt_vec_reserve(dst, elem_size, d_len + s.len);
        let d = &mut *dst;
        let esz = elem_size as usize;
        std::ptr::copy_nonoverlapping(
            s.ptr,
            d.ptr.add(d.len as usize * esz),
            s.len as usize * esz,
        );
        d.len += s.len;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_drop(v: *mut NeoVec, elem_size: u64) {
    unsafe {
        let rv = &mut *v;
        if !rv.ptr.is_null() && rv.cap > 0 {
            let esz = (elem_size as usize).max(1);
            let layout = Layout::from_size_align(rv.cap as usize * esz, 16).unwrap();
            dealloc(rv.ptr, layout);
        }
        rv.ptr = std::ptr::null_mut();
        rv.len = 0;
        rv.cap = 0;
    }
}

// ---------------------------------------------------------------------------
// 2. Map[K, V] (Byte-keyed open-addressed hash map, supports POD & str keys)
// ---------------------------------------------------------------------------

struct NeoMapImpl {
    key_size: usize,
    val_size: usize,
    entries: rustc_hash::FxHashMap<Vec<u8>, Vec<u8>>,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_new(key_size: u64, val_size: u64) -> *mut u8 {
    let m = Box::new(NeoMapImpl {
        key_size: key_size as usize,
        val_size: val_size as usize,
        entries: rustc_hash::FxHashMap::default(),
    });
    Box::into_raw(m) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_insert(map: *mut u8, key_ptr: *const u8, val_ptr: *const u8) {
    unsafe {
        let m = &mut *(map as *mut NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size).to_vec();
        let v = std::slice::from_raw_parts(val_ptr, m.val_size).to_vec();
        m.entries.insert(k, v);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_get(map: *mut u8, key_ptr: *const u8, out_val: *mut u8) -> u8 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size);
        if let Some(v) = m.entries.get(k) {
            std::ptr::copy_nonoverlapping(v.as_ptr(), out_val, m.val_size);
            1
        } else {
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_contains(map: *mut u8, key_ptr: *const u8) -> u8 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size);
        m.entries.contains_key(k) as u8
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_remove(map: *mut u8, key_ptr: *const u8) -> u8 {
    unsafe {
        let m = &mut *(map as *mut NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size);
        m.entries.remove(k).is_some() as u8
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_len(map: *mut u8) -> u64 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        m.entries.len() as u64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_drop(map: *mut u8) {
    if !map.is_null() {
        unsafe {
            drop(Box::from_raw(map as *mut NeoMapImpl));
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Region (O(1) bump arena with checkpoint/restore)
// ---------------------------------------------------------------------------

struct NeoRegion {
    buf: *mut u8,
    cap: usize,
    offset: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_new(cap_bytes: u64) -> *mut u8 {
    let cap = (cap_bytes as usize).max(4096);
    let buf = unsafe { alloc_zeroed_checked(cap, 64) };
    Box::into_raw(Box::new(NeoRegion {
        buf,
        cap,
        offset: 0,
    })) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_alloc(reg: *mut u8, size: u64, align: u64) -> *mut u8 {
    if reg.is_null() {
        rt_trap_bounds();
    }
    unsafe {
        let r = &mut *(reg as *mut NeoRegion);
        let a = (align as usize).max(1);
        let Some(aligned_sum) = r.offset.checked_add(a - 1) else {
            eprintln!("neoc runtime abort: Region offset overflow");
            std::process::abort();
        };
        let aligned = aligned_sum & !(a - 1);
        let Some(end) = aligned.checked_add(size as usize) else {
            eprintln!("neoc runtime abort: Region allocation size overflow");
            std::process::abort();
        };
        if end > r.cap {
            eprintln!("neoc runtime abort: Region capacity exceeded ({end} > {})", r.cap);
            std::process::abort();
        }
        r.offset = end;
        r.buf.add(aligned)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_checkpoint(reg: *mut u8) -> u64 {
    unsafe { (*(reg as *const NeoRegion)).offset as u64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_restore(reg: *mut u8, checkpoint: u64) {
    unsafe {
        (*(reg as *mut NeoRegion)).offset = checkpoint as usize;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_drop(reg: *mut u8) {
    if !reg.is_null() {
        unsafe {
            let r = Box::from_raw(reg as *mut NeoRegion);
            let layout = Layout::from_size_align(r.cap, 64).unwrap();
            dealloc(r.buf, layout);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Table[T] (`spec/07`: 64B-aligned, SIMD-padded SoA, lazy generational slots)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TableSlot {
    pub dense_idx: u32,
    pub generation: u32,
}

/// Byte offset of the inline trailing `[*mut u8; num_cols]` column-pointer array inside `NeoTableHeader`.
pub const TABLE_COL_PTRS_OFFSET: usize = 24;

#[repr(C)]
pub struct NeoTableHeader {
    pub count: u32,              // offset 0 (matches View count)
    pub capacity: u32,           // offset 4
    pub num_cols: u32,           // offset 8
    pub _pad: u32,               // offset 12
    pub cold: *mut NeoTableCold, // offset 16
    // offset 24: inline trailing `[*mut u8; num_cols]`
}

const _: () = assert!(std::mem::size_of::<NeoTableHeader>() == TABLE_COL_PTRS_OFFSET);

pub struct NeoTableCold {
    pub free_head: u32,
    pub slots: Vec<TableSlot>,
    pub dense_to_slot: Vec<u32>,
    pub col_elem_sizes: Vec<u32>,
}

fn table_header_layout(num_cols: u32) -> Layout {
    let col_bytes = (num_cols as usize)
        .checked_mul(std::mem::size_of::<*mut u8>())
        .expect("table col_ptrs size overflow");
    let total = TABLE_COL_PTRS_OFFSET
        .checked_add(col_bytes)
        .expect("table header size overflow");
    Layout::from_size_align(total, std::mem::align_of::<NeoTableHeader>()).unwrap()
}

#[inline]
unsafe fn table_col_ptrs<'a>(tbl: *const u8, num_cols: u32) -> &'a [*mut u8] {
    unsafe {
        let base = tbl.add(TABLE_COL_PTRS_OFFSET) as *const *mut u8;
        std::slice::from_raw_parts(base, num_cols as usize)
    }
}

#[inline]
unsafe fn table_col_ptrs_mut<'a>(tbl: *mut u8, num_cols: u32) -> &'a mut [*mut u8] {
    unsafe {
        let base = tbl.add(TABLE_COL_PTRS_OFFSET) as *mut *mut u8;
        std::slice::from_raw_parts_mut(base, num_cols as usize)
    }
}

const SIMD_PAD_ROWS: u32 = 16; // Pads up to 16-row multiples (64 bytes for 32-bit lanes)

fn pad_capacity(cap: u32) -> u32 {
    let min_cap = cap.max(SIMD_PAD_ROWS);
    (min_cap + SIMD_PAD_ROWS - 1) & !(SIMD_PAD_ROWS - 1)
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_new(
    num_cols: u32,
    elem_sizes_ptr: *const u32,
    initial_cap: u32,
) -> *mut u8 {
    let elem_sizes = unsafe { std::slice::from_raw_parts(elem_sizes_ptr, num_cols as usize) };
    let cold = Box::into_raw(Box::new(NeoTableCold {
        free_head: u32::MAX,
        slots: Vec::new(),
        dense_to_slot: Vec::new(),
        col_elem_sizes: elem_sizes.to_vec(),
    }));
    let layout = table_header_layout(num_cols);
    let raw = unsafe {
        let raw = alloc_zeroed_checked(layout.size(), layout.align());
        std::ptr::write(
            raw as *mut NeoTableHeader,
            NeoTableHeader {
                count: 0,
                capacity: 0,
                num_cols,
                _pad: 0,
                cold,
            },
        );
        raw
    };
    if initial_cap > 0 {
        rt_table_reserve(raw, initial_cap);
    }
    raw
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_clone_empty(src_tbl: *const u8) -> *mut u8 {
    unsafe {
        let s = &*(src_tbl as *const NeoTableHeader);
        let cold = &*s.cold;
        rt_table_new(s.num_cols, cold.col_elem_sizes.as_ptr(), 0)
    }
}

/// Cache-line alignment for `Table[T]` SoA column buffers:
/// 128 bytes on AArch64 (Apple M-series cache line) and 64 bytes on x86-64.
const TABLE_COL_ALIGN: usize = if cfg!(target_arch = "aarch64") { 128 } else { 64 };

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_reserve(tbl: *mut u8, needed: u32) {
    if tbl.is_null() {
        rt_trap_bounds();
    }
    unsafe {
        let (count, capacity, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            if needed <= t.capacity {
                return;
            }
            (t.count, t.capacity, t.num_cols, t.cold)
        };
        let cold = &*cold_ptr;
        let col_ptrs = table_col_ptrs_mut(tbl, num_cols);
        let new_cap = pad_capacity(needed.max(capacity.saturating_mul(2)));
        let mask = TABLE_COL_ALIGN - 1;
        for c in 0..num_cols as usize {
            let esz = cold.col_elem_sizes[c] as usize;
            let Some(raw_bytes) = (new_cap as usize).checked_mul(esz) else {
                eprintln!("neoc runtime abort: Table column byte-size overflow");
                std::process::abort();
            };
            let Some(padded) = raw_bytes.checked_add(mask) else {
                eprintln!("neoc runtime abort: Table column padding overflow");
                std::process::abort();
            };
            let new_bytes = (padded & !mask).max(TABLE_COL_ALIGN);
            let new_ptr = alloc_zeroed_checked(new_bytes, TABLE_COL_ALIGN);
            if !col_ptrs[c].is_null() {
                if count > 0 {
                    std::ptr::copy_nonoverlapping(col_ptrs[c], new_ptr, count as usize * esz);
                }
                let old_bytes = ((capacity as usize * esz) + mask) & !mask;
                let old_layout =
                    Layout::from_size_align_unchecked(old_bytes.max(TABLE_COL_ALIGN), TABLE_COL_ALIGN);
                dealloc(col_ptrs[c], old_layout);
            }
            col_ptrs[c] = new_ptr;
        }
        (*(tbl as *mut NeoTableHeader)).capacity = new_cap;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_clear(tbl: *mut u8) {
    unsafe {
        let t = &mut *(tbl as *mut NeoTableHeader);
        t.count = 0;
        let cold = &mut *t.cold;
        cold.slots.clear();
        cold.dense_to_slot.clear();
        cold.free_head = u32::MAX;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_push_row(
    tbl: *mut u8,
    row_ptr: *const u8,
    field_offsets_ptr: *const u32,
) -> u32 {
    unsafe {
        let (count, capacity) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.count, t.capacity)
        };
        if count == capacity {
            rt_table_reserve(tbl, count + 1);
        }
        let (idx, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.count as usize, t.num_cols, t.cold)
        };
        let cold = &*cold_ptr;
        let col_ptrs = table_col_ptrs(tbl, num_cols);
        let offsets = std::slice::from_raw_parts(field_offsets_ptr, num_cols as usize);
        for c in 0..num_cols as usize {
            let esz = cold.col_elem_sizes[c] as usize;
            let src = row_ptr.add(offsets[c] as usize);
            let dst = col_ptrs[c].add(idx * esz);
            std::ptr::copy_nonoverlapping(src, dst, esz);
        }
        (*(tbl as *mut NeoTableHeader)).count += 1;
        idx as u32
    }
}

/// Returns packed 64-bit `Handle[T]` (`slot_idx as u64 | (gen as u64) << 32`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_table_spawn_row(
    tbl: *mut u8,
    row_ptr: *const u8,
    field_offsets_ptr: *const u32,
) -> u64 {
    let dense_idx = rt_table_push_row(tbl, row_ptr, field_offsets_ptr);
    unsafe {
        let cold = &mut *(*(tbl as *const NeoTableHeader)).cold;
        let (slot_idx, generation) = if cold.free_head != u32::MAX {
            let s = cold.free_head;
            cold.free_head = cold.slots[s as usize].dense_idx;
            cold.slots[s as usize].dense_idx = dense_idx;
            (s, cold.slots[s as usize].generation)
        } else {
            let s = cold.slots.len() as u32;
            cold.slots.push(TableSlot {
                dense_idx,
                generation: 1,
            });
            (s, 1)
        };
        if cold.dense_to_slot.len() <= dense_idx as usize {
            cold.dense_to_slot.resize(dense_idx as usize + 1, u32::MAX);
        }
        cold.dense_to_slot[dense_idx as usize] = slot_idx;
        (slot_idx as u64) | ((generation as u64) << 32)
    }
}

/// Resolves a packed `Handle[T]`. Returns `dense_idx` as `i64` or `-1` if stale/invalid.
#[unsafe(no_mangle)]
pub extern "C" fn rt_table_resolve_handle(tbl: *mut u8, handle: u64) -> i64 {
    unsafe {
        let t = &*(tbl as *const NeoTableHeader);
        let cold = &*t.cold;
        let slot_idx = (handle & 0xFFFF_FFFF) as u32;
        let generation = (handle >> 32) as u32;
        if let Some(slot) = cold.slots.get(slot_idx as usize) {
            if slot.generation == generation && slot.dense_idx < t.count {
                return slot.dense_idx as i64;
            }
        }
        -1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_destroy_handle(tbl: *mut u8, handle: u64) -> u8 {
    unsafe {
        let (count, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.count, t.num_cols, t.cold)
        };
        let cold = &mut *cold_ptr;
        let slot_idx = (handle & 0xFFFF_FFFF) as u32;
        let generation = (handle >> 32) as u32;
        let Some(slot) = cold.slots.get(slot_idx as usize) else {
            return 0;
        };
        if slot.generation != generation || slot.dense_idx >= count {
            return 0;
        }
        let dead_dense = slot.dense_idx as usize;
        let last_dense = (count - 1) as usize;
        let col_ptrs = table_col_ptrs(tbl, num_cols);

        if dead_dense != last_dense {
            // Swap-and-pop every column.
            for c in 0..num_cols as usize {
                let esz = cold.col_elem_sizes[c] as usize;
                let dst = col_ptrs[c].add(dead_dense * esz);
                let src = col_ptrs[c].add(last_dense * esz);
                std::ptr::copy_nonoverlapping(src, dst, esz);
                std::ptr::write_bytes(src, 0, esz);
            }
            let moved_slot = cold.dense_to_slot[last_dense];
            cold.dense_to_slot[dead_dense] = moved_slot;
            if (moved_slot as usize) < cold.slots.len() {
                cold.slots[moved_slot as usize].dense_idx = dead_dense as u32;
            }
        } else {
            for c in 0..num_cols as usize {
                let esz = cold.col_elem_sizes[c] as usize;
                std::ptr::write_bytes(col_ptrs[c].add(last_dense * esz), 0, esz);
            }
        }
        (*(tbl as *mut NeoTableHeader)).count -= 1;
        cold.slots[slot_idx as usize].generation = generation.wrapping_add(1);
        cold.slots[slot_idx as usize].dense_idx = cold.free_head;
        cold.free_head = slot_idx;
        1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_append(dst_tbl: *mut u8, src_tbl: *mut u8) {
    unsafe {
        let (s_count, s_num_cols) = {
            let s = &*(src_tbl as *const NeoTableHeader);
            (s.count, s.num_cols)
        };
        if s_count == 0 {
            return;
        }
        let d_count = (*(dst_tbl as *const NeoTableHeader)).count;
        rt_table_reserve(dst_tbl, d_count + s_count);
        let (d_num_cols, d_cold_ptr) = {
            let d = &*(dst_tbl as *const NeoTableHeader);
            (d.num_cols, d.cold)
        };
        let d_cold = &*d_cold_ptr;
        let d_ptrs = table_col_ptrs(dst_tbl, d_num_cols);
        let s_ptrs = table_col_ptrs(src_tbl, s_num_cols);
        for c in 0..d_num_cols as usize {
            let esz = d_cold.col_elem_sizes[c] as usize;
            let dst = d_ptrs[c].add(d_count as usize * esz);
            std::ptr::copy_nonoverlapping(s_ptrs[c], dst, s_count as usize * esz);
        }
        (*(dst_tbl as *mut NeoTableHeader)).count += s_count;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_drop(tbl: *mut u8) {
    if tbl.is_null() {
        return;
    }
    unsafe {
        let (capacity, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.capacity, t.num_cols, t.cold)
        };
        let cold = Box::from_raw(cold_ptr);
        if capacity > 0 {
            let col_ptrs = table_col_ptrs(tbl, num_cols);
            for c in 0..num_cols as usize {
                if !col_ptrs[c].is_null() {
                    let esz = cold.col_elem_sizes[c] as usize;
                    let mask = TABLE_COL_ALIGN - 1;
                    let bytes = ((capacity as usize * esz) + mask) & !mask;
                    let layout =
                        Layout::from_size_align(bytes.max(TABLE_COL_ALIGN), TABLE_COL_ALIGN)
                            .unwrap();
                    dealloc(col_ptrs[c], layout);
                }
            }
        }
        drop(cold);
        let hdr_layout = table_header_layout(num_cols);
        dealloc(tbl, hdr_layout);
    }
}

// ---------------------------------------------------------------------------
// 5. Typed Channel[T] & Background Task[T] (`spec/08`)
// ---------------------------------------------------------------------------

pub struct NeoChannel<T> {
    state: Arc<(Mutex<VecDeque<T>>, Condvar)>,
}

impl<T> NeoChannel<T> {
    pub fn new() -> Self {
        Self {
            state: Arc::new((Mutex::new(VecDeque::new()), Condvar::new())),
        }
    }

    pub fn send(&self, val: T) {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap();
        q.push_back(val);
        cvar.notify_one();
    }

    pub fn try_recv(&self) -> Option<T> {
        let (lock, _) = &*self.state;
        lock.lock().unwrap().pop_front()
    }
}

impl<T> Default for NeoChannel<T> {
    fn default() -> Self {
        Self::new()
    }
}

struct NeoByteChannel {
    elem_size: usize,
    queue: Mutex<VecDeque<Vec<u8>>>,
    cvar: Condvar,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_channel_new(elem_size: u64) -> *mut u8 {
    let ch = Box::new(NeoByteChannel {
        elem_size: (elem_size as usize).max(1),
        queue: Mutex::new(VecDeque::new()),
        cvar: Condvar::new(),
    });
    Box::into_raw(ch) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_channel_send(ch: *mut u8, val_ptr: *const u8) {
    unsafe {
        let c = &*(ch as *const NeoByteChannel);
        let bytes = std::slice::from_raw_parts(val_ptr, c.elem_size).to_vec();
        let mut q = c.queue.lock().unwrap();
        q.push_back(bytes);
        c.cvar.notify_one();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_channel_recv(ch: *mut u8, out_ptr: *mut u8) {
    unsafe {
        let c = &*(ch as *const NeoByteChannel);
        let mut q = c.queue.lock().unwrap();
        while q.is_empty() {
            q = c.cvar.wait(q).unwrap();
        }
        let item = q.pop_front().unwrap();
        std::ptr::copy_nonoverlapping(item.as_ptr(), out_ptr, c.elem_size);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_channel_try_recv(ch: *mut u8, out_ptr: *mut u8) -> u8 {
    unsafe {
        let c = &*(ch as *const NeoByteChannel);
        let mut q = c.queue.lock().unwrap();
        if let Some(item) = q.pop_front() {
            std::ptr::copy_nonoverlapping(item.as_ptr(), out_ptr, c.elem_size);
            1
        } else {
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_channel_drop(ch: *mut u8) {
    if !ch.is_null() {
        unsafe {
            drop(Box::from_raw(ch as *mut NeoByteChannel));
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Profiling, Clocks, Formatted I/O, Math & Traps (`spec/09`)
// ---------------------------------------------------------------------------

static START_TIME: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

#[unsafe(no_mangle)]
pub extern "C" fn rt_clock_nanos() -> u64 {
    let start = START_TIME.get_or_init(Instant::now);
    start.elapsed().as_nanos() as u64
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_clock_cycles() -> u64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let cnt: u64;
        std::arch::asm!("mrs {}, cntvct_el0", out(reg) cnt);
        cnt
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_clock_frequency() -> u64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let freq: u64;
        std::arch::asm!("mrs {}, cntfrq_el0", out(reg) freq);
        freq
    }
    #[cfg(target_arch = "x86_64")]
    {
        1_000_000_000
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_timer_overhead() -> u64 {
    let a = rt_clock_cycles();
    let b = rt_clock_cycles();
    b.saturating_sub(a)
}

static PROFILE_EVENTS: AtomicU64 = AtomicU64::new(0);

pub fn profile_event_count() -> u64 {
    PROFILE_EVENTS.load(Ordering::Relaxed)
}

pub fn reset_profile_events() {
    PROFILE_EVENTS.store(0, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_profile_enter(_tag_ptr: *const u8, _tag_len: u64) -> u64 {
    PROFILE_EVENTS.fetch_add(1, Ordering::Relaxed);
    rt_clock_cycles()
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_profile_exit(_tag_ptr: *const u8, _tag_len: u64, _start_cycles: u64) {
    PROFILE_EVENTS.fetch_add(1, Ordering::Relaxed);
}

/// Formats an integer with a Neolang `%` specifier (`%x`, `%X`, `%b`, `%05`, `%<10`, `%>10`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_fmt_i64(spec_ptr: *const u8, spec_len: u64, v: i64) {
    let spec = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(spec_ptr, spec_len as usize))
    };
    let s = format_i64_spec(spec, v);
    emit_print_piece(&s);
}

/// Formats a float with a Neolang `%` specifier (`%.2`, etc.).
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_fmt_f64(spec_ptr: *const u8, spec_len: u64, v: f64) {
    let spec = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(spec_ptr, spec_len as usize))
    };
    let s = format_f64_spec(spec, v);
    emit_print_piece(&s);
}

pub fn format_i64_spec(spec: &str, v: i64) -> String {
    match spec {
        "" | "?" => format!("{v}"),
        "x" => format!("{v:x}"),
        "X" => format!("{v:X}"),
        "b" => format!("{v:b}"),
        _ if spec.starts_with('0') => {
            let w: usize = spec[1..].parse().unwrap_or(0);
            format!("{v:0>w$}")
        }
        _ if spec.starts_with('<') => {
            let w: usize = spec[1..].parse().unwrap_or(0);
            format!("{v:<w$}")
        }
        _ if spec.starts_with('>') => {
            let w: usize = spec[1..].parse().unwrap_or(0);
            format!("{v:>w$}")
        }
        _ => format!("{v}"),
    }
}

pub fn format_f64_spec(spec: &str, v: f64) -> String {
    if let Some(prec_s) = spec.strip_prefix('.') {
        let p: usize = prec_s.parse().unwrap_or(2);
        format!("{v:.p$}")
    } else {
        format!("{v}")
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_print_i64(v: i64) {
    emit_print_fmt(format_args!("{v}"));
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_f64(v: f64) {
    emit_print_fmt(format_args!("{v}"));
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_bool(v: u8) {
    emit_print_piece(if v != 0 { "true" } else { "false" });
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_str(ptr: *const u8, len: u64) {
    unsafe {
        let s = std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len as usize));
        emit_print_piece(s);
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_newline() {
    emit_print_piece("\n");
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_space() {
    emit_print_piece(" ");
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_sin(x: f64) -> f64 {
    x.sin()
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_cos(x: f64) -> f64 {
    x.cos()
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_tan(x: f64) -> f64 {
    x.tan()
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_asin(x: f64) -> f64 {
    x.asin()
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_acos(x: f64) -> f64 {
    x.acos()
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_atan(x: f64) -> f64 {
    x.atan()
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_sqrt(x: f64) -> f64 {
    x.sqrt()
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_bounds() -> ! {
    fail_active_test_or_panic("neolang runtime trap: index out of bounds".to_string());
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_div_zero() -> ! {
    fail_active_test_or_panic(
        "neolang runtime trap: integer division or modulo by zero".to_string(),
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_overflow() -> ! {
    fail_active_test_or_panic("neolang runtime trap: integer arithmetic overflow".to_string());
}

// ---------------------------------------------------------------------------
// 6b. Built-In Smart `assert(...)` Diffing & `@test` Recovery (`spec/09`)
// ---------------------------------------------------------------------------

use std::cell::{Cell, RefCell};

thread_local! {
    static ASSERT_MSG_CAPTURING: Cell<bool> = const { Cell::new(false) };
    static ASSERT_MSG_BUF: RefCell<String> = const { RefCell::new(String::new()) };
    static FMT_CAPTURE_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static TEST_JMP_BUF: Cell<*mut u8> = const { Cell::new(std::ptr::null_mut()) };
    static TEST_FAILURE_MSG: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn emit_print_piece(s: &str) {
    let captured = FMT_CAPTURE_STACK.with(|st| {
        let mut st = st.borrow_mut();
        if let Some(top) = st.last_mut() {
            top.push_str(s);
            true
        } else {
            false
        }
    });
    if captured {
        return;
    }
    if ASSERT_MSG_CAPTURING.with(|c| c.get()) {
        ASSERT_MSG_BUF.with(|b| b.borrow_mut().push_str(s));
    } else {
        print!("{s}");
    }
}

fn emit_print_fmt(args: std::fmt::Arguments<'_>) {
    let captured = FMT_CAPTURE_STACK.with(|st| {
        let mut st = st.borrow_mut();
        if let Some(top) = st.last_mut() {
            use std::fmt::Write;
            let _ = top.write_fmt(args);
            true
        } else {
            false
        }
    });
    if captured {
        return;
    }
    if ASSERT_MSG_CAPTURING.with(|c| c.get()) {
        use std::fmt::Write;
        ASSERT_MSG_BUF.with(|b| {
            let _ = b.borrow_mut().write_fmt(args);
        });
    } else {
        print!("{args}");
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_string_push_str(s: *mut NeoVec, ptr: *const u8, len: u64) {
    if len == 0 {
        return;
    }
    if s.is_null() || ptr.is_null() {
        rt_trap_bounds();
    }
    unsafe {
        let cur_len = (*s).len;
        let new_len = cur_len.saturating_add(len);
        if new_len > (*s).cap {
            rt_vec_reserve(s, 1, new_len);
        }
        std::ptr::copy_nonoverlapping(ptr, (*s).ptr.add(cur_len as usize), len as usize);
        (*s).len = new_len;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_string_from_utf8(bytes: *const NeoVec) -> u8 {
    if bytes.is_null() {
        return 0;
    }
    unsafe {
        let b = &*bytes;
        if b.len == 0 {
            return 1;
        }
        let slice = std::slice::from_raw_parts(b.ptr, b.len as usize);
        u8::from(std::str::from_utf8(slice).is_ok())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_begin() {
    FMT_CAPTURE_STACK.with(|st| st.borrow_mut().push(String::new()));
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_end_string(out: *mut NeoVec) {
    let buf = FMT_CAPTURE_STACK
        .with(|st| st.borrow_mut().pop())
        .unwrap_or_default();
    rt_vec_new(out);
    if !buf.is_empty() {
        rt_string_push_str(out, buf.as_ptr(), buf.len() as u64);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_end_push(dst: *mut NeoVec) {
    let buf = FMT_CAPTURE_STACK
        .with(|st| st.borrow_mut().pop())
        .unwrap_or_default();
    if !buf.is_empty() {
        rt_string_push_str(dst, buf.as_ptr(), buf.len() as u64);
    }
}

#[repr(C)]
pub struct NeoStrSlice {
    pub ptr: *const u8,
    pub len: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_end_region(reg: *mut u8, out: *mut NeoStrSlice) {
    let buf = FMT_CAPTURE_STACK
        .with(|st| st.borrow_mut().pop())
        .unwrap_or_default();
    let len = buf.len() as u64;
    let dst_ptr = if len > 0 {
        let p = rt_region_alloc(reg, len, 1);
        unsafe {
            std::ptr::copy_nonoverlapping(buf.as_ptr(), p, buf.len());
        }
        p as *const u8
    } else {
        std::ptr::null()
    };
    unsafe {
        (*out).ptr = dst_ptr;
        (*out).len = len;
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn setjmp(env: *mut u8) -> i32;
    fn longjmp(env: *mut u8, val: i32) -> !;
}

#[cfg(windows)]
unsafe extern "C" {
    fn _setjmp(env: *mut u8, frame: *mut u8) -> i32;
    fn longjmp(env: *mut u8, val: i32) -> !;
}

#[repr(C, align(16))]
struct TestJmpBuf([u64; 64]);

fn fail_active_test_or_panic(msg: String) -> ! {
    ASSERT_MSG_CAPTURING.with(|c| c.set(false));
    #[cfg(any(unix, windows))]
    {
        let jmp = TEST_JMP_BUF.with(|c| c.get());
        if !jmp.is_null() {
            TEST_FAILURE_MSG.with(|f| *f.borrow_mut() = Some(msg));
            unsafe {
                longjmp(jmp, 1);
            }
        }
    }
    eprintln!("{msg}");
    panic!("{msg}");
}

/// Executes a zero-argument JIT `@test` function (`fn()` or `fn() -> Result[void, E]`),
/// catching failed `assert(...)` calls and runtime traps cleanly without crashing the host process.
/// When `result_size` is `Some(sz)`, passes a zeroed `sret` buffer for `Result[void, E]` and
/// checks the tag byte (`0 = Ok`, `1 = Err`).
pub fn run_jit_test_catching(fn_ptr: usize, result_size: Option<usize>) -> Result<(), String> {
    TEST_FAILURE_MSG.with(|f| *f.borrow_mut() = None);
    ASSERT_MSG_CAPTURING.with(|c| c.set(false));
    ASSERT_MSG_BUF.with(|b| b.borrow_mut().clear());

    let mut jmp_buf = TestJmpBuf([0u64; 64]);
    let jmp_ptr = jmp_buf.0.as_mut_ptr() as *mut u8;
    let prev_jmp = TEST_JMP_BUF.with(|c| {
        let p = c.get();
        c.set(jmp_ptr);
        p
    });

    let mut sret_buf = result_size.map(|sz| vec![0u8; sz.max(16)]);
    let mut invoke = || unsafe {
        if let Some(ref mut buf) = sret_buf {
            let f: extern "C" fn(*mut u8) = std::mem::transmute(fn_ptr);
            f(buf.as_mut_ptr());
        } else {
            let f: extern "C" fn() = std::mem::transmute(fn_ptr);
            f();
        }
    };

    #[cfg(unix)]
    unsafe {
        if setjmp(jmp_ptr) == 0 {
            invoke();
        }
    }
    #[cfg(windows)]
    unsafe {
        if _setjmp(jmp_ptr, std::ptr::null_mut()) == 0 {
            invoke();
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        invoke();
    }

    TEST_JMP_BUF.with(|c| c.set(prev_jmp));
    ASSERT_MSG_CAPTURING.with(|c| c.set(false));

    if let Some(msg) = TEST_FAILURE_MSG.with(|f| f.borrow_mut().take()) {
        return Err(msg);
    }
    if let Some(buf) = sret_buf {
        if buf[0] != 0 {
            return Err("test returned `Result.Err(...)`".to_string());
        }
    }
    Ok(())
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_assert_msg_begin() {
    ASSERT_MSG_BUF.with(|b| b.borrow_mut().clear());
    ASSERT_MSG_CAPTURING.with(|c| c.set(true));
}

fn take_assert_msg() -> String {
    ASSERT_MSG_CAPTURING.with(|c| c.set(false));
    ASSERT_MSG_BUF.with(|b| std::mem::take(&mut *b.borrow_mut()))
}

struct MetaReader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> MetaReader<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn read_u8(&mut self) -> u8 {
        if self.pos < self.bytes.len() {
            let v = self.bytes[self.pos];
            self.pos += 1;
            v
        } else {
            0
        }
    }
    fn read_u32(&mut self) -> u32 {
        if self.pos + 4 <= self.bytes.len() {
            let v = u32::from_le_bytes(self.bytes[self.pos..self.pos + 4].try_into().unwrap());
            self.pos += 4;
            v
        } else {
            0
        }
    }
    fn read_i64(&mut self) -> i64 {
        if self.pos + 8 <= self.bytes.len() {
            let v = i64::from_le_bytes(self.bytes[self.pos..self.pos + 8].try_into().unwrap());
            self.pos += 8;
            v
        } else {
            0
        }
    }
    fn read_str(&mut self) -> &'a str {
        let len = self.read_u32() as usize;
        if self.pos + len <= self.bytes.len() {
            let s = std::str::from_utf8(&self.bytes[self.pos..self.pos + len]).unwrap_or("");
            self.pos += len;
            s
        } else {
            ""
        }
    }
}

#[derive(Clone, Debug)]
enum AssertTypeDesc {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
    Bool,
    Str,
    Struct {
        name: String,
        fields: Vec<(String, u32, AssertTypeDesc)>,
    },
    Enum {
        name: String,
        tag_size: u8,
        variants: Vec<(String, i64)>,
    },
    Slice {
        elem_size: u32,
        elem: Box<AssertTypeDesc>,
    },
    Array {
        len: u32,
        elem_size: u32,
        elem: Box<AssertTypeDesc>,
    },
    Unknown {
        size: u32,
    },
}

fn decode_type_desc(r: &mut MetaReader<'_>) -> AssertTypeDesc {
    match r.read_u8() {
        0 => AssertTypeDesc::I8,
        1 => AssertTypeDesc::I16,
        2 => AssertTypeDesc::I32,
        3 => AssertTypeDesc::I64,
        4 => AssertTypeDesc::U8,
        5 => AssertTypeDesc::U16,
        6 => AssertTypeDesc::U32,
        7 => AssertTypeDesc::U64,
        8 => AssertTypeDesc::F32,
        9 => AssertTypeDesc::F64,
        10 => AssertTypeDesc::Bool,
        11 => AssertTypeDesc::Str,
        12 => {
            let name = r.read_str().to_string();
            let n = r.read_u32() as usize;
            let mut fields = Vec::with_capacity(n);
            for _ in 0..n {
                let fname = r.read_str().to_string();
                let off = r.read_u32();
                let fdesc = decode_type_desc(r);
                fields.push((fname, off, fdesc));
            }
            AssertTypeDesc::Struct { name, fields }
        }
        13 => {
            let name = r.read_str().to_string();
            let tag_size = r.read_u8();
            let n = r.read_u32() as usize;
            let mut variants = Vec::with_capacity(n);
            for _ in 0..n {
                let vname = r.read_str().to_string();
                let tag = r.read_i64();
                variants.push((vname, tag));
            }
            AssertTypeDesc::Enum {
                name,
                tag_size,
                variants,
            }
        }
        14 => {
            let elem_size = r.read_u32();
            let elem = Box::new(decode_type_desc(r));
            AssertTypeDesc::Slice { elem_size, elem }
        }
        15 => {
            let len = r.read_u32();
            let elem_size = r.read_u32();
            let elem = Box::new(decode_type_desc(r));
            AssertTypeDesc::Array {
                len,
                elem_size,
                elem,
            }
        }
        _ => {
            let size = r.read_u32();
            AssertTypeDesc::Unknown { size }
        }
    }
}

unsafe fn format_seq_desc(
    elem: &AssertTypeDesc,
    data: *const u8,
    len: usize,
    elem_size: u32,
) -> String {
    let show = len.min(8);
    let mut out = String::from("[");
    for i in 0..show {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&unsafe { format_value_desc(elem, data.add(i * elem_size as usize)) });
    }
    if len > show {
        out.push_str(&format!(", ... ({len} total)"));
    }
    out.push(']');
    out
}

unsafe fn format_value_desc(desc: &AssertTypeDesc, ptr: *const u8) -> String {
    if ptr.is_null() {
        return "<null>".to_string();
    }
    macro_rules! fmt_scalar {
        ($t:ty) => {
            format!("{}", *(ptr as *const $t))
        };
    }
    unsafe {
        match desc {
            AssertTypeDesc::I8 => fmt_scalar!(i8),
            AssertTypeDesc::I16 => fmt_scalar!(i16),
            AssertTypeDesc::I32 => fmt_scalar!(i32),
            AssertTypeDesc::I64 => fmt_scalar!(i64),
            AssertTypeDesc::U8 => fmt_scalar!(u8),
            AssertTypeDesc::U16 => fmt_scalar!(u16),
            AssertTypeDesc::U32 => fmt_scalar!(u32),
            AssertTypeDesc::U64 => fmt_scalar!(u64),
            AssertTypeDesc::F32 => fmt_scalar!(f32),
            AssertTypeDesc::F64 => fmt_scalar!(f64),
            AssertTypeDesc::Bool => format!("{}", *ptr != 0),
            AssertTypeDesc::Str => {
                let data = *(ptr as *const *const u8);
                let len = *(ptr.add(8) as *const u64) as usize;
                let s = if data.is_null() || len == 0 {
                    ""
                } else {
                    std::str::from_utf8(std::slice::from_raw_parts(data, len)).unwrap_or("<utf8>")
                };
                format!("\"{s}\"")
            }
            AssertTypeDesc::Enum {
                name,
                tag_size,
                variants,
            } => {
                let tag: i64 = match tag_size {
                    1 => *(ptr as *const i8) as i64,
                    2 => *(ptr as *const i16) as i64,
                    4 => *(ptr as *const i32) as i64,
                    _ => *(ptr as *const i64),
                };
                if let Some((vname, _)) = variants.iter().find(|(_, t)| *t == tag) {
                    format!("{name}.{vname}")
                } else {
                    format!("{name}({tag})")
                }
            }
            AssertTypeDesc::Struct { name, fields } => {
                let mut out = format!("{name}(");
                for (i, (fname, off, fdesc)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let fv = format_value_desc(fdesc, ptr.add(*off as usize));
                    out.push_str(&format!("{fname}: {fv}"));
                }
                out.push(')');
                out
            }
            AssertTypeDesc::Slice { elem_size, elem } => {
                let data = *(ptr as *const *const u8);
                let len = *(ptr.add(8) as *const u64) as usize;
                format_seq_desc(elem, data, len, *elem_size)
            }
            AssertTypeDesc::Array {
                len,
                elem_size,
                elem,
            } => format_seq_desc(elem, ptr, *len as usize, *elem_size),
            AssertTypeDesc::Unknown { size } => format!("<value ({size} bytes)>"),
        }
    }
}

unsafe fn read_numeric_diff(desc: &AssertTypeDesc, lp: *const u8, rp: *const u8) -> Option<String> {
    macro_rules! diff {
        ($t:ty, $wide:ty) => {{
            let d = (*(lp as *const $t) as $wide) - (*(rp as *const $t) as $wide);
            Some(format!("{d:+}"))
        }};
    }
    unsafe {
        match desc {
            AssertTypeDesc::I8 => diff!(i8, i64),
            AssertTypeDesc::I16 => diff!(i16, i64),
            AssertTypeDesc::I32 => diff!(i32, i64),
            AssertTypeDesc::I64 => diff!(i64, i128),
            AssertTypeDesc::U8 => diff!(u8, i64),
            AssertTypeDesc::U16 => diff!(u16, i64),
            AssertTypeDesc::U32 => diff!(u32, i64),
            AssertTypeDesc::U64 => diff!(u64, i128),
            AssertTypeDesc::F32 => diff!(f32, f64),
            AssertTypeDesc::F64 => diff!(f64, f64),
            _ => None,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_debug_print(meta_ptr: *const u8, meta_len: u64, val_ptr: *const u8) {
    let bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len as usize) };
    let mut r = MetaReader::new(bytes);
    let loc = r.read_str();
    let expr_src = r.read_str();
    let desc = decode_type_desc(&mut r);
    let formatted = unsafe { format_value_desc(&desc, val_ptr) };
    eprintln!("[{loc}] {expr_src} = {formatted}");
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_assert_fail_bool(meta_ptr: *const u8, meta_len: u64) -> ! {
    let custom_msg = take_assert_msg();
    let bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len as usize) };
    let mut r = MetaReader::new(bytes);
    let loc = r.read_str();
    let expr_src = r.read_str();

    let mut out = format!("FAIL [{loc}] assertion failed: {expr_src}");
    if !custom_msg.is_empty() {
        out.push_str(&format!("\n  message: {custom_msg}"));
    }
    fail_active_test_or_panic(out);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_assert_fail_cmp(
    meta_ptr: *const u8,
    meta_len: u64,
    lhs_ptr: *const u8,
    rhs_ptr: *const u8,
) -> ! {
    let custom_msg = take_assert_msg();
    let bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len as usize) };
    let mut r = MetaReader::new(bytes);
    let loc = r.read_str();
    let expr_src = r.read_str();
    let op_str = r.read_str();
    let lhs_src = r.read_str();
    let rhs_src = r.read_str();
    let desc = decode_type_desc(&mut r);

    let mut out = format!("FAIL [{loc}] assertion failed: {expr_src}");
    if !custom_msg.is_empty() {
        out.push_str(&format!("\n  message: {custom_msg}"));
    }

    unsafe {
        match (&desc, op_str) {
            (AssertTypeDesc::Struct { name, fields }, "==") => {
                out.push_str(&format!("\n  {name}:"));
                for (fname, off, fdesc) in fields {
                    let lv = format_value_desc(fdesc, lhs_ptr.add(*off as usize));
                    let rv = format_value_desc(fdesc, rhs_ptr.add(*off as usize));
                    if lv == rv {
                        out.push_str(&format!("\n      {fname}: {lv}"));
                    } else {
                        out.push_str(&format!("\n    - {fname}: {lv}   (left)"));
                        out.push_str(&format!("\n    + {fname}: {rv}   (right)"));
                    }
                }
            }
            (
                AssertTypeDesc::Array {
                    len,
                    elem_size,
                    elem,
                },
                "==",
            ) => {
                let mut found = false;
                for i in 0..(*len as usize) {
                    let lv = format_value_desc(elem, lhs_ptr.add(i * *elem_size as usize));
                    let rv = format_value_desc(elem, rhs_ptr.add(i * *elem_size as usize));
                    if lv != rv {
                        out.push_str(&format!(
                            "\n  array len: {len}, first mismatch at [{i}]:\n    [{i}] - {lv}  (left)\n    [{i}] + {rv}  (right)"
                        ));
                        found = true;
                        break;
                    }
                }
                if !found {
                    let lv = format_value_desc(&desc, lhs_ptr);
                    let rv = format_value_desc(&desc, rhs_ptr);
                    out.push_str(&format!(
                        "\n  left  ({lhs_src}): {lv}\n  right ({rhs_src}): {rv}"
                    ));
                }
            }
            (AssertTypeDesc::Slice { elem_size, elem }, "==") => {
                let ldata = *(lhs_ptr as *const *const u8);
                let llen = *(lhs_ptr.add(8) as *const u64) as usize;
                let rdata = *(rhs_ptr as *const *const u8);
                let rlen = *(rhs_ptr.add(8) as *const u64) as usize;
                let common = llen.min(rlen);
                let mut mismatch = None;
                for i in 0..common {
                    let lv = format_value_desc(elem, ldata.add(i * *elem_size as usize));
                    let rv = format_value_desc(elem, rdata.add(i * *elem_size as usize));
                    if lv != rv {
                        mismatch = Some((i, lv, rv));
                        break;
                    }
                }
                if let Some((i, lv, rv)) = mismatch {
                    out.push_str(&format!(
                        "\n  slice len: {llen} vs {rlen}, first mismatch at [{i}]:\n    [{i}] - {lv}  (left)\n    [{i}] + {rv}  (right)"
                    ));
                } else {
                    out.push_str(&format!("\n  slice len mismatch: {llen} vs {rlen}"));
                }
            }
            _ => {
                let lv = format_value_desc(&desc, lhs_ptr);
                let rv = format_value_desc(&desc, rhs_ptr);
                let pad = lhs_src.len().max(rhs_src.len());
                out.push_str(&format!(
                    "\n  left  ({lhs_src:<pad$}): {lv}\n  right ({rhs_src:<pad$}): {rv}"
                ));
                if op_str != "!=" {
                    if let Some(delta) = read_numeric_diff(&desc, lhs_ptr, rhs_ptr) {
                        out.push_str(&format!("\n  diff: {delta}"));
                    }
                }
            }
        }
    }

    fail_active_test_or_panic(out);
}

// ---------------------------------------------------------------------------
// 7. Work-Stealing ThreadPool & Structured/Background Concurrency (`spec/08`)
// ---------------------------------------------------------------------------

type WorkJob = Box<dyn FnOnce() + Send + 'static>;

/// Lightweight multi-core work-stealing thread pool with per-worker deques,
/// global injection queue, and zero-busy-wait Condvar parking.
pub struct ThreadPool {
    workers: usize,
    queues: Vec<Mutex<VecDeque<WorkJob>>>,
    global: Mutex<VecDeque<WorkJob>>,
    pending: AtomicUsize,
    park_lock: Mutex<()>,
    park_cvar: Condvar,
}

static GLOBAL_POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();

impl ThreadPool {
    pub fn global() -> &'static Arc<ThreadPool> {
        GLOBAL_POOL.get_or_init(|| {
            let n = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(4)
                .clamp(2, 64);
            Self::new(n)
        })
    }

    pub fn new(workers: usize) -> Arc<Self> {
        let mut queues = Vec::with_capacity(workers);
        for _ in 0..workers {
            queues.push(Mutex::new(VecDeque::new()));
        }
        let pool = Arc::new(Self {
            workers,
            queues,
            global: Mutex::new(VecDeque::new()),
            pending: AtomicUsize::new(0),
            park_lock: Mutex::new(()),
            park_cvar: Condvar::new(),
        });
        for wid in 0..workers {
            let p = Arc::clone(&pool);
            let _ = std::thread::Builder::new()
                .name(format!("neort-worker-{wid}"))
                .spawn(move || p.worker_loop(wid));
        }
        pool
    }

    pub fn num_workers(&self) -> usize {
        self.workers
    }

    pub fn submit<F: FnOnce() + Send + 'static>(&self, job: F) {
        self.global.lock().unwrap().push_back(Box::new(job));
        self.pending.fetch_add(1, Ordering::Release);
        let _g = self.park_lock.lock().unwrap();
        self.park_cvar.notify_one();
    }

    pub fn submit_batch(&self, jobs: Vec<WorkJob>) {
        if jobs.is_empty() {
            return;
        }
        let count = jobs.len();
        {
            let mut g = self.global.lock().unwrap();
            for (i, job) in jobs.into_iter().enumerate() {
                if i < self.workers {
                    if let Ok(mut lq) = self.queues[i].try_lock() {
                        lq.push_back(job);
                        continue;
                    }
                }
                g.push_back(job);
            }
        }
        self.pending.fetch_add(count, Ordering::Release);
        let _g = self.park_lock.lock().unwrap();
        self.park_cvar.notify_all();
    }

    fn try_pop_for(&self, wid: usize) -> Option<WorkJob> {
        // 1. Try own local deque (LIFO for cache locality).
        if let Ok(mut q) = self.queues[wid].try_lock() {
            if let Some(job) = q.pop_back() {
                self.pending.fetch_sub(1, Ordering::AcqRel);
                return Some(job);
            }
        }
        // 2. Try global injection queue (FIFO).
        if let Ok(mut g) = self.global.try_lock() {
            if let Some(job) = g.pop_front() {
                self.pending.fetch_sub(1, Ordering::AcqRel);
                return Some(job);
            }
        }
        // 3. Steal from peer worker deques (FIFO from front).
        for step in 1..self.workers {
            let victim = (wid + step) % self.workers;
            if let Ok(mut vq) = self.queues[victim].try_lock() {
                if let Some(job) = vq.pop_front() {
                    self.pending.fetch_sub(1, Ordering::AcqRel);
                    return Some(job);
                }
            }
        }
        None
    }

    /// Attempts to steal and run one available job on the calling thread
    /// (prevents deadlock when fork-join constructs are nested).
    pub fn help_one(&self) -> bool {
        if self.pending.load(Ordering::Acquire) == 0 {
            return false;
        }
        if let Some(job) = self.try_pop_for(0) {
            job();
            true
        } else {
            false
        }
    }

    fn worker_loop(&self, wid: usize) {
        loop {
            if let Some(job) = self.try_pop_for(wid) {
                job();
                continue;
            }
            let guard = self.park_lock.lock().unwrap();
            if self.pending.load(Ordering::Acquire) == 0 {
                drop(self.park_cvar.wait(guard).unwrap());
            }
        }
    }
}

/// Executes `[0, count)` across the work-stealing thread pool in contiguous chunks
/// aligned to `chunk_align`, calling `thunk(chunk_idx, start, end, env_ptr)`.
/// Returns the actual number of chunks executed (`0..=max_chunks.min(64)`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_par_for(
    count: i64,
    chunk_align: i64,
    max_chunks: i64,
    env_ptr: *mut u8,
    thunk: extern "C" fn(i64, i64, i64, *mut u8),
) -> i64 {
    if count <= 0 {
        return 0;
    }
    let align = chunk_align.max(1);
    let max_c = max_chunks.clamp(1, 64);
    let pool = ThreadPool::global();
    let workers = pool.num_workers() as i64;

    // Fast path for tiny iteration counts: avoid synchronization overhead completely.
    let min_grain = (align * 4).max(16);
    if count <= min_grain || max_c <= 1 || workers <= 1 {
        thunk(0, 0, count, env_ptr);
        return 1;
    }

    let desired = (workers * 2).min(max_c).min((count + min_grain - 1) / min_grain).max(1);
    let raw_step = (count + desired - 1) / desired;
    // Round step up to `align` so SIMD chunks start on exact lane boundaries.
    let step = ((raw_step + align - 1) / align) * align;

    let mut ranges: Vec<(i64, i64, i64)> = Vec::with_capacity(desired as usize);
    let mut s = 0i64;
    let mut cidx = 0i64;
    while s < count {
        let e = if cidx + 1 >= max_c {
            count
        } else {
            (s + step).min(count)
        };
        ranges.push((cidx, s, e));
        s = e;
        cidx += 1;
    }

    let num_chunks = ranges.len();
    if num_chunks <= 1 {
        thunk(0, 0, count, env_ptr);
        return 1;
    }

    let env_addr = env_ptr as usize;
    let remaining = Arc::new(AtomicUsize::new(num_chunks - 1));
    let mut jobs: Vec<WorkJob> = Vec::with_capacity(num_chunks - 1);
    for &(ci, start, end) in &ranges[1..] {
        let rem = Arc::clone(&remaining);
        jobs.push(Box::new(move || {
            thunk(ci, start, end, env_addr as *mut u8);
            rem.fetch_sub(1, Ordering::Release);
        }));
    }
    pool.submit_batch(jobs);

    // Calling thread executes chunk 0 immediately, then helps steal remaining work.
    let (c0, s0, e0) = ranges[0];
    thunk(c0, s0, e0, env_ptr);
    while remaining.load(Ordering::Acquire) > 0 {
        if !pool.help_one() {
            std::thread::yield_now();
        }
    }
    num_chunks as i64
}

/// Executes `num_branches` independent thunks `thunks[0..num_branches]` concurrently
/// on the work-stealing pool and joins before returning (`conc.parallel.block`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_parallel_run(
    num_branches: i64,
    env_ptr: *mut u8,
    thunks_ptr: *const extern "C" fn(*mut u8),
) {
    if num_branches <= 0 || thunks_ptr.is_null() {
        return;
    }
    let thunks = unsafe { std::slice::from_raw_parts(thunks_ptr, num_branches as usize) };
    if thunks.len() == 1 {
        thunks[0](env_ptr);
        return;
    }
    let pool = ThreadPool::global();
    let env_addr = env_ptr as usize;
    let remaining = Arc::new(AtomicUsize::new(thunks.len() - 1));
    let mut jobs: Vec<WorkJob> = Vec::with_capacity(thunks.len() - 1);
    for &f in &thunks[1..] {
        let rem = Arc::clone(&remaining);
        jobs.push(Box::new(move || {
            f(env_addr as *mut u8);
            rem.fetch_sub(1, Ordering::Release);
        }));
    }
    pool.submit_batch(jobs);

    thunks[0](env_ptr);
    while remaining.load(Ordering::Acquire) > 0 {
        if !pool.help_one() {
            std::thread::yield_now();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TaskStatus {
    Running,
    Completed,
    Taken,
}

struct NeoTask {
    status: Mutex<TaskStatus>,
    cvar: Condvar,
    cancelled: AtomicBool,
    result: Mutex<Vec<u8>>,
}

/// Spawns `thunk(env_copy, result_buf)` asynchronously on the work-stealing pool
/// and immediately returns an owned `Task[T]` handle (`conc.spawn.owned`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_spawn(
    thunk: extern "C" fn(*mut u8, *mut u8),
    env_ptr: *const u8,
    env_size: u64,
    ret_size: u64,
) -> *mut u8 {
    let mut env_copy = if env_size > 0 && !env_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(env_ptr, env_size as usize).to_vec() }
    } else {
        Vec::new()
    };
    let rsize = (ret_size as usize).max(8);
    let task = Arc::new(NeoTask {
        status: Mutex::new(TaskStatus::Running),
        cvar: Condvar::new(),
        cancelled: AtomicBool::new(false),
        result: Mutex::new(vec![0u8; rsize]),
    });
    let worker_task = Arc::clone(&task);
    ThreadPool::global().submit(move || {
        if !worker_task.cancelled.load(Ordering::Acquire) {
            let mut out = vec![0u8; rsize];
            thunk(env_copy.as_mut_ptr(), out.as_mut_ptr());
            *worker_task.result.lock().unwrap() = out;
        }
        let mut st = worker_task.status.lock().unwrap();
        *st = TaskStatus::Completed;
        worker_task.cvar.notify_all();
    });
    Arc::into_raw(task) as *mut u8
}

/// Blocks until `task` finishes, copies `ret_size` result bytes into `out_ptr`,
/// and consumes the task handle (`conc.task.ops`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_join(task_ptr: *mut u8, out_ptr: *mut u8, ret_size: u64) {
    if task_ptr.is_null() {
        return;
    }
    let task = unsafe { Arc::from_raw(task_ptr as *const NeoTask) };
    let mut st = task.status.lock().unwrap();
    while *st == TaskStatus::Running {
        // Help drain pool while waiting if possible to avoid pool starvation.
        drop(st);
        if !ThreadPool::global().help_one() {
            st = task.status.lock().unwrap();
            if *st == TaskStatus::Running {
                st = task.cvar.wait(st).unwrap();
            }
        } else {
            st = task.status.lock().unwrap();
        }
    }
    if ret_size > 0 && !out_ptr.is_null() && *st != TaskStatus::Taken {
        let res = task.result.lock().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(res.as_ptr(), out_ptr, ret_size as usize);
        }
    }
    *st = TaskStatus::Taken;
}

/// Non-blocking poll of `Task[T]`. Returns `1` and copies `ret_size` bytes into `out_ptr`
/// if completed (consuming the result), or `0` if still running.
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_try_take(task_ptr: *mut u8, out_ptr: *mut u8, ret_size: u64) -> u8 {
    if task_ptr.is_null() {
        return 0;
    }
    let task = unsafe { &*(task_ptr as *const NeoTask) };
    let mut st = task.status.lock().unwrap();
    if *st == TaskStatus::Completed {
        if ret_size > 0 && !out_ptr.is_null() {
            let res = task.result.lock().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(res.as_ptr(), out_ptr, ret_size as usize);
            }
        }
        *st = TaskStatus::Taken;
        1
    } else {
        0
    }
}

/// Requests cancellation of an in-flight `Task[T]`.
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_cancel(task_ptr: *mut u8) {
    if task_ptr.is_null() {
        return;
    }
    let task = unsafe { &*(task_ptr as *const NeoTask) };
    task.cancelled.store(true, Ordering::Release);
}

/// Blocks until every `Task[T]` in `tasks_vec` completes, populates `out_vec` with their
/// results in original order, and consumes/frees `tasks_vec` (`conc.task.ops`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_join_all(tasks_vec: *mut NeoVec, out_vec: *mut NeoVec, elem_size: u64) {
    rt_vec_new(out_vec);
    if tasks_vec.is_null() {
        return;
    }
    let (ptr, len) = unsafe { ((*tasks_vec).ptr, (*tasks_vec).len as usize) };
    if len > 0 {
        if elem_size > 0 {
            rt_vec_reserve(out_vec, elem_size, len as u64);
        }
        let task_ptrs = ptr as *const *mut u8;
        let out_data = unsafe { (*out_vec).ptr };
        for i in 0..len {
            let tptr = unsafe { *task_ptrs.add(i) };
            let dst = if elem_size > 0 && !out_data.is_null() {
                unsafe { out_data.add(i * elem_size as usize) }
            } else {
                std::ptr::null_mut()
            };
            rt_task_join(tptr, dst, elem_size);
        }
        if elem_size > 0 {
            unsafe {
                (*out_vec).len = len as u64;
            }
        }
    }
    rt_vec_drop(tasks_vec, 8);
}

/// Drops an unconsumed `Task[T]` handle (cancelling if still pending and releasing the caller's Arc).
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_drop(task_ptr: *mut u8) {
    if task_ptr.is_null() {
        return;
    }
    let task = unsafe { Arc::from_raw(task_ptr as *const NeoTask) };
    task.cancelled.store(true, Ordering::Release);
    drop(task);
}
