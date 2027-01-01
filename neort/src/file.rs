//! Minimal C-ABI file and env bindings for `std/file.neo` (`--profile=native`).

#![allow(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::Path;
use std::sync::OnceLock;
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::UNIX_EPOCH;

static PROGRAM_ARGS: OnceLock<Vec<String>> = OnceLock::new();

/// Sets the program's CLI arguments (used by `neoc run` before invoking JIT `main`).
/// In standalone AOT binaries this is never called and `std::env::args()` is used directly.
pub fn set_program_args(args: Vec<String>) {
    let _ = PROGRAM_ARGS.set(args);
}

#[inline]
fn program_args() -> &'static [String] {
    PROGRAM_ARGS.get_or_init(|| std::env::args().collect())
}

const ERR_NOT_FOUND: i64 = -1;
const ERR_PERMISSION: i64 = -2;
const ERR_IO: i64 = -4;

struct NeoFileMap {
    ptr: *const u8,
    len: u64,
    refcount: AtomicU32,
}

#[cfg(windows)]
mod mmap_os {
    use super::*;
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::sync::atomic::AtomicUsize;

    const PAGE_READONLY: u32 = 0x02;
    const FILE_MAP_READ: u32 = 0x04;
    const THREAD_PRIORITY_NORMAL: i32 = 0;
    const THREAD_PRIORITY_BELOW_NORMAL: i32 = -1;
    const THREAD_PRIORITY_TIME_CRITICAL: i32 = 15;
    const THREAD_POWER_THROTTLING_CURRENT_VERSION: u32 = 1;
    const THREAD_POWER_THROTTLING_EXECUTION_SPEED: u32 = 1;
    const THREAD_INFO_POWER_THROTTLING: u32 = 4;

    #[repr(C)]
    struct Win32MemoryRangeEntry {
        virtual_address: *mut c_void,
        number_of_bytes: usize,
    }

    #[repr(C)]
    struct ThreadPowerThrottlingState {
        version: u32,
        control_mask: u32,
        state_mask: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateFileMappingW(
            file: *mut c_void,
            attrs: *const c_void,
            protect: u32,
            max_high: u32,
            max_low: u32,
            name: *const u16,
        ) -> *mut c_void;
        fn MapViewOfFile(
            mapping: *mut c_void,
            access: u32,
            off_high: u32,
            off_low: u32,
            bytes: usize,
        ) -> *mut u8;
        fn UnmapViewOfFile(base: *const u8) -> i32;
        fn CloseHandle(handle: *mut c_void) -> i32;
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentThread() -> *mut c_void;
        fn SetThreadPriority(thread: *mut c_void, priority: i32) -> i32;
        fn GetModuleHandleA(name: *const i8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
    }

    static PREFETCH_FN: AtomicUsize = AtomicUsize::new(usize::MAX);
    static SET_THREAD_INFO_FN: AtomicUsize = AtomicUsize::new(usize::MAX);

    pub fn map_readonly(file: &File, len: u64) -> Result<*const u8, i64> {
        if len == 0 {
            return Ok(std::ptr::null());
        }
        let mapping = unsafe {
            CreateFileMappingW(
                file.as_raw_handle(),
                std::ptr::null(),
                PAGE_READONLY,
                0,
                0,
                std::ptr::null(),
            )
        };
        if mapping.is_null() {
            return Err(ERR_IO);
        }
        let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
        unsafe { CloseHandle(mapping) };
        if ptr.is_null() {
            return Err(ERR_IO);
        }
        Ok(ptr as *const u8)
    }

    pub unsafe fn unmap(ptr: *const u8, len: u64) {
        if !ptr.is_null() && len > 0 {
            unsafe { UnmapViewOfFile(ptr) };
        }
    }

    pub unsafe fn prefetch(ptr: *const u8, len: u64) {
        if ptr.is_null() || len == 0 {
            return;
        }
        let mut addr = PREFETCH_FN.load(Ordering::Acquire);
        if addr == usize::MAX {
            let k32 = unsafe { GetModuleHandleA(c"kernel32.dll".as_ptr()) };
            let p = if !k32.is_null() {
                unsafe { GetProcAddress(k32, c"PrefetchVirtualMemory".as_ptr()) as usize }
            } else {
                0
            };
            PREFETCH_FN.store(p, Ordering::Release);
            addr = p;
        }
        if addr != 0 {
            type PrefetchFn = unsafe extern "system" fn(
                *mut c_void,
                usize,
                *const Win32MemoryRangeEntry,
                u32,
            ) -> i32;
            let f: PrefetchFn = unsafe { std::mem::transmute(addr) };
            let entry = Win32MemoryRangeEntry {
                virtual_address: ptr as *mut c_void,
                number_of_bytes: len as usize,
            };
            unsafe {
                let _ = f(GetCurrentProcess(), 1, &entry, 0);
            }
        }
    }

    pub unsafe fn discard(_ptr: *const u8, _len: u64) {}

    pub fn set_thread_qos(level: i32) {
        let prio = match level {
            1 => THREAD_PRIORITY_BELOW_NORMAL,
            2 => THREAD_PRIORITY_TIME_CRITICAL,
            _ => THREAD_PRIORITY_NORMAL,
        };
        unsafe {
            let thr = GetCurrentThread();
            let _ = SetThreadPriority(thr, prio);
            let mut addr = SET_THREAD_INFO_FN.load(Ordering::Acquire);
            if addr == usize::MAX {
                let k32 = GetModuleHandleA(c"kernel32.dll".as_ptr());
                let p = if !k32.is_null() {
                    GetProcAddress(k32, c"SetThreadInformation".as_ptr()) as usize
                } else {
                    0
                };
                SET_THREAD_INFO_FN.store(p, Ordering::Release);
                addr = p;
            }
            if addr != 0 {
                type SetInfoFn =
                    unsafe extern "system" fn(*mut c_void, u32, *const c_void, u32) -> i32;
                let f: SetInfoFn = std::mem::transmute(addr);
                let state = ThreadPowerThrottlingState {
                    version: THREAD_POWER_THROTTLING_CURRENT_VERSION,
                    control_mask: THREAD_POWER_THROTTLING_EXECUTION_SPEED,
                    state_mask: if level == 1 {
                        THREAD_POWER_THROTTLING_EXECUTION_SPEED
                    } else {
                        0
                    },
                };
                let _ = f(
                    thr,
                    THREAD_INFO_POWER_THROTTLING,
                    (&state as *const ThreadPowerThrottlingState).cast(),
                    std::mem::size_of::<ThreadPowerThrottlingState>() as u32,
                );
            }
        }
    }
}

#[cfg(unix)]
mod mmap_os {
    use super::*;
    use std::os::unix::io::AsRawFd;

    const PROT_READ: i32 = 1;
    const MAP_PRIVATE: i32 = 2;
    const MAP_FAILED: *mut u8 = usize::MAX as *mut u8;
    const MADV_WILLNEED: i32 = 3;
    const MADV_DONTNEED: i32 = 4;

    unsafe extern "C" {
        fn mmap(
            addr: *mut u8,
            len: usize,
            prot: i32,
            flags: i32,
            fd: i32,
            offset: i64,
        ) -> *mut u8;
        fn munmap(addr: *mut u8, len: usize) -> i32;
        fn madvise(addr: *mut u8, len: usize, advice: i32) -> i32;
        #[cfg(target_os = "macos")]
        fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
    }

    pub fn map_readonly(file: &File, len: u64) -> Result<*const u8, i64> {
        if len == 0 {
            return Ok(std::ptr::null());
        }
        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len as usize,
                PROT_READ,
                MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr.is_null() || ptr == MAP_FAILED {
            return Err(ERR_IO);
        }
        Ok(ptr as *const u8)
    }

    pub unsafe fn unmap(ptr: *const u8, len: u64) {
        if !ptr.is_null() && len > 0 {
            unsafe { munmap(ptr as *mut u8, len as usize) };
        }
    }

    fn page_align(ptr: *const u8, len: u64) -> (*mut u8, usize) {
        let addr = ptr as usize;
        let aligned = addr & !4095usize;
        let delta = addr - aligned;
        (aligned as *mut u8, (len as usize).saturating_add(delta))
    }

    pub unsafe fn prefetch(ptr: *const u8, len: u64) {
        if !ptr.is_null() && len > 0 {
            let (p, n) = page_align(ptr, len);
            unsafe { madvise(p, n, MADV_WILLNEED) };
        }
    }

    pub unsafe fn discard(ptr: *const u8, len: u64) {
        if !ptr.is_null() && len > 0 {
            let (p, n) = page_align(ptr, len);
            unsafe { madvise(p, n, MADV_DONTNEED) };
        }
    }

    pub fn set_thread_qos(level: i32) {
        #[cfg(target_os = "macos")]
        unsafe {
            let qos: u32 = match level {
                1 => 0x11, // QOS_CLASS_UTILITY
                2 => 0x21, // QOS_CLASS_USER_INTERACTIVE
                _ => 0x15, // QOS_CLASS_DEFAULT
            };
            let _ = pthread_set_qos_class_self_np(qos, 0);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = level;
    }
}

fn io_err(err: std::io::Error) -> i64 {
    match err.kind() {
        ErrorKind::NotFound => ERR_NOT_FOUND,
        ErrorKind::PermissionDenied => ERR_PERMISSION,
        _ => ERR_IO,
    }
}

use crate::walk::{DirEntry, WalkResult, walk_dir};

unsafe fn str_arg<'a>(ptr: *const u8, len: i64) -> Option<&'a str> {
    if ptr.is_null() || len <= 0 {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    std::str::from_utf8(bytes).ok()
}

crate::export_rt! {
    resolve_file_symbol;

    fn neolang_file_open(path_ptr: *const u8, path_len: i64, mode: i32, out_err: *mut i64) -> *mut u8 {
        let Some(path) = (unsafe { str_arg(path_ptr, path_len) }) else {
            if !out_err.is_null() {
                unsafe { out_err.write(ERR_IO) };
            }
            return std::ptr::null_mut();
        };
        let res = match mode {
            0 => OpenOptions::new().read(true).open(path),
            1 => OpenOptions::new().write(true).create(true).truncate(true).open(path),
            2 => OpenOptions::new().write(true).create(true).append(true).open(path),
            _ => {
                if !out_err.is_null() {
                    unsafe { out_err.write(ERR_IO) };
                }
                return std::ptr::null_mut();
            }
        };
        match res {
            Ok(f) => Box::into_raw(Box::new(f)).cast(),
            Err(e) => {
                if !out_err.is_null() {
                    unsafe { out_err.write(io_err(e)) };
                }
                std::ptr::null_mut()
            }
        }
    }

    fn neolang_file_close(handle: *mut u8) {
        if !handle.is_null() {
            unsafe {
                drop(Box::from_raw(handle.cast::<File>()));
            }
        }
    }

    fn neolang_file_size(handle: *mut u8) -> i64 {
        if handle.is_null() {
            return ERR_IO;
        }
        let file = unsafe { &*handle.cast::<File>() };
        match file.metadata() {
            Ok(m) => m.len() as i64,
            Err(e) => io_err(e),
        }
    }

    fn neolang_file_read(handle: *mut u8, dst_ptr: *mut u8, dst_len: u64) -> i64 {
        if handle.is_null() {
            return ERR_IO;
        }
        if dst_len == 0 {
            return 0;
        }
        if dst_ptr.is_null() {
            return ERR_IO;
        }
        let file = unsafe { &mut *handle.cast::<File>() };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, dst_len as usize) };
        match file.read(dst) {
            Ok(n) => n as i64,
            Err(e) => io_err(e),
        }
    }

    fn neolang_file_write(handle: *mut u8, src_ptr: *const u8, src_len: u64) -> i64 {
        if handle.is_null() {
            return ERR_IO;
        }
        if src_len == 0 {
            return 0;
        }
        if src_ptr.is_null() {
            return ERR_IO;
        }
        let file = unsafe { &mut *handle.cast::<File>() };
        let src = unsafe { std::slice::from_raw_parts(src_ptr, src_len as usize) };
        match file.write(src) {
            Ok(n) => n as i64,
            Err(e) => io_err(e),
        }
    }

    fn neolang_file_exists(path_ptr: *const u8, path_len: i64) -> i32 {
        let Some(path) = (unsafe { str_arg(path_ptr, path_len) }) else {
            return 0;
        };
        i32::from(Path::new(path).exists())
    }

    fn neolang_env_get(name_ptr: *const u8, name_len: i64, dst_ptr: *mut u8, dst_cap: u64) -> i64 {
        let Some(name) = (unsafe { str_arg(name_ptr, name_len) }) else {
            return -1;
        };
        let Ok(val) = std::env::var(name) else {
            return -1;
        };
        let bytes = val.as_bytes();
        if !dst_ptr.is_null() && dst_cap > 0 {
            let n = bytes.len().min(dst_cap as usize);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, n);
            }
        }
        bytes.len() as i64
    }

    fn neolang_args_count() -> i64 {
        program_args().len() as i64
    }

    fn neolang_args_get(idx: i64, dst_ptr: *mut u8, dst_cap: u64) -> i64 {
        let args = program_args();
        if idx < 0 || (idx as usize) >= args.len() {
            return -1;
        }
        let bytes = args[idx as usize].as_bytes();
        if !dst_ptr.is_null() && dst_cap > 0 {
            let n = bytes.len().min(dst_cap as usize);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, n);
            }
        }
        bytes.len() as i64
    }

    fn neolang_dir_walk(
        path_ptr: *const u8,
        path_len: i64,
        depth: u64,
        out_entries: *mut *const DirEntry,
        out_len: *mut u64,
    ) -> *mut u8 {
        let Some(path) = (unsafe { str_arg(path_ptr, path_len) }) else {
            if !out_entries.is_null() {
                unsafe { out_entries.write(std::ptr::null()) };
            }
            if !out_len.is_null() {
                unsafe { out_len.write(0) };
            }
            return std::ptr::null_mut();
        };
        let res = Box::new(walk_dir(path, depth as usize));
        let len = res.entries.len() as u64;
        let ptr = if len > 0 {
            res.entries.as_ptr()
        } else {
            std::ptr::null()
        };
        if !out_entries.is_null() {
            unsafe { out_entries.write(ptr) };
        }
        if !out_len.is_null() {
            unsafe { out_len.write(len) };
        }
        Box::into_raw(res).cast()
    }

    fn neolang_dir_destroy(handle: *mut u8) {
        if !handle.is_null() {
            unsafe {
                drop(Box::from_raw(handle.cast::<WalkResult>()));
            }
        }
    }

    fn neolang_write_png(
        path_ptr: *const u8,
        path_len: i64,
        pixels: *const u32,
        width: i32,
        height: i32,
    ) -> i32 {
        let Some(path) = (unsafe { str_arg(path_ptr, path_len) }) else {
            return 0;
        };
        if pixels.is_null() || width <= 0 || height <= 0 {
            return 0;
        }
        let w = width as usize;
        let h = height as usize;
        let src = unsafe { std::slice::from_raw_parts(pixels, w * h) };
        let stride = w * 4 + 1;
        let mut raw = Vec::with_capacity(stride * h);
        for y in 0..h {
            raw.push(0u8); // filter type 0 (None)
            let row = &src[y * w..(y + 1) * w];
            for &argb in row {
                raw.push(((argb >> 16) & 0xFF) as u8); // R
                raw.push(((argb >> 8) & 0xFF) as u8);  // G
                raw.push((argb & 0xFF) as u8);         // B
                raw.push(((argb >> 24) & 0xFF) as u8); // A
            }
        }

        // Wrap raw scanlines in zlib uncompressed stored blocks (zero external deps)
        let mut zlib = Vec::with_capacity(raw.len() + (raw.len() / 65535 + 1) * 5 + 6);
        zlib.push(0x78);
        zlib.push(0x01);
        let mut s1: u32 = 1;
        let mut s2: u32 = 0;
        for &b in &raw {
            s1 = (s1 + b as u32) % 65521;
            s2 = (s2 + s1) % 65521;
        }
        let mut off = 0;
        while off < raw.len() {
            let chunk = (raw.len() - off).min(65535);
            let is_last = off + chunk == raw.len();
            zlib.push(if is_last { 1 } else { 0 });
            let len16 = chunk as u16;
            zlib.extend_from_slice(&len16.to_le_bytes());
            zlib.extend_from_slice(&(!len16).to_le_bytes());
            zlib.extend_from_slice(&raw[off..off + chunk]);
            off += chunk;
        }
        zlib.extend_from_slice(&((s2 << 16) | s1).to_be_bytes());

        fn crc32(bytes: &[u8]) -> u32 {
            let mut c: u32 = 0xFFFF_FFFF;
            for &b in bytes {
                c ^= b as u32;
                for _ in 0..8 {
                    let mask = (c & 1).wrapping_neg();
                    c = (c >> 1) ^ (0xEDB8_8320 & mask);
                }
            }
            !c
        }

        fn push_chunk(out: &mut Vec<u8>, kind: &[u8; 4], data: &[u8]) {
            out.extend_from_slice(&(data.len() as u32).to_be_bytes());
            let start = out.len();
            out.extend_from_slice(kind);
            out.extend_from_slice(data);
            let crc = crc32(&out[start..]);
            out.extend_from_slice(&crc.to_be_bytes());
        }

        let mut png = Vec::with_capacity(zlib.len() + 64);
        png.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        let mut ihdr = [0u8; 13];
        ihdr[0..4].copy_from_slice(&(width as u32).to_be_bytes());
        ihdr[4..8].copy_from_slice(&(height as u32).to_be_bytes());
        ihdr[8] = 8; // 8-bit
        ihdr[9] = 6; // RGBA
        push_chunk(&mut png, b"IHDR", &ihdr);
        push_chunk(&mut png, b"IDAT", &zlib);
        push_chunk(&mut png, b"IEND", &[]);

        i32::from(std::fs::write(path, png).is_ok())
    }

    fn neolang_dir_create_all(path_ptr: *const u8, path_len: i64) -> i64 {
        let Some(path) = (unsafe { str_arg(path_ptr, path_len) }) else {
            return ERR_IO;
        };
        match std::fs::create_dir_all(path) {
            Ok(()) => 0,
            Err(e) => io_err(e),
        }
    }

    fn neolang_mmap_open(
        path_ptr: *const u8,
        path_len: i64,
        out_ptr: *mut u64,
        out_len: *mut u64,
        out_err: *mut i64,
    ) -> *mut u8 {
        let Some(path) = (unsafe { str_arg(path_ptr, path_len) }) else {
            if !out_err.is_null() {
                unsafe { out_err.write(ERR_IO) };
            }
            return std::ptr::null_mut();
        };
        let file = match OpenOptions::new().read(true).open(path) {
            Ok(f) => f,
            Err(e) => {
                if !out_err.is_null() {
                    unsafe { out_err.write(io_err(e)) };
                }
                return std::ptr::null_mut();
            }
        };
        let len = match file.metadata() {
            Ok(m) => m.len(),
            Err(e) => {
                if !out_err.is_null() {
                    unsafe { out_err.write(io_err(e)) };
                }
                return std::ptr::null_mut();
            }
        };
        let ptr = match mmap_os::map_readonly(&file, len) {
            Ok(p) => p,
            Err(code) => {
                if !out_err.is_null() {
                    unsafe { out_err.write(code) };
                }
                return std::ptr::null_mut();
            }
        };
        if !out_ptr.is_null() {
            unsafe { out_ptr.write(ptr as usize as u64) };
        }
        if !out_len.is_null() {
            unsafe { out_len.write(len) };
        }
        let m = Box::new(NeoFileMap {
            ptr,
            len,
            refcount: AtomicU32::new(1),
        });
        Box::into_raw(m).cast()
    }

    fn neolang_mmap_share(handle: *mut u8) -> *mut u8 {
        if handle.is_null() {
            return std::ptr::null_mut();
        }
        unsafe {
            let m = &*(handle as *const NeoFileMap);
            if m.refcount.fetch_add(1, Ordering::Relaxed) >= i32::MAX as u32 {
                eprintln!("neoc runtime abort: FileMap refcount overflow");
                std::process::abort();
            }
        }
        handle
    }

    fn neolang_mmap_drop(handle: *mut u8) {
        if handle.is_null() {
            return;
        }
        unsafe {
            let m = &*(handle as *const NeoFileMap);
            if m.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
                let boxed = Box::from_raw(handle as *mut NeoFileMap);
                mmap_os::unmap(boxed.ptr, boxed.len);
            }
        }
    }

    fn neolang_mmap_prefetch(handle: *mut u8, offset: u64, len: u64) {
        if handle.is_null() || len == 0 {
            return;
        }
        unsafe {
            let m = &*(handle as *const NeoFileMap);
            if m.ptr.is_null() || offset >= m.len {
                return;
            }
            let clamped = len.min(m.len - offset);
            mmap_os::prefetch(m.ptr.add(offset as usize), clamped);
        }
    }

    fn neolang_mmap_discard(handle: *mut u8, offset: u64, len: u64) {
        if handle.is_null() || len == 0 {
            return;
        }
        unsafe {
            let m = &*(handle as *const NeoFileMap);
            if m.ptr.is_null() || offset >= m.len {
                return;
            }
            let clamped = len.min(m.len - offset);
            mmap_os::discard(m.ptr.add(offset as usize), clamped);
        }
    }

    fn neolang_file_stat(
        path_ptr: *const u8,
        path_len: i64,
        out_size: *mut u64,
        out_mtime_ns: *mut u64,
    ) -> i32 {
        let Some(path) = (unsafe { str_arg(path_ptr, path_len) }) else {
            return 0;
        };
        let Ok(meta) = std::fs::metadata(path) else {
            return 0;
        };
        let sz = meta.len();
        let mtime = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0, |d| d.as_nanos() as u64);
        if !out_size.is_null() {
            unsafe { out_size.write(sz) };
        }
        if !out_mtime_ns.is_null() {
            unsafe { out_mtime_ns.write(mtime) };
        }
        1
    }

    fn neolang_file_rename(
        src_ptr: *const u8,
        src_len: i64,
        dst_ptr: *const u8,
        dst_len: i64,
    ) -> i64 {
        let Some(src) = (unsafe { str_arg(src_ptr, src_len) }) else {
            return ERR_IO;
        };
        let Some(dst) = (unsafe { str_arg(dst_ptr, dst_len) }) else {
            return ERR_IO;
        };
        match std::fs::rename(src, dst) {
            Ok(()) => 0,
            Err(e) => io_err(e),
        }
    }

    fn neolang_thread_set_qos(level: i32) {
        mmap_os::set_thread_qos(level);
    }

    fn neolang_thread_detach_pool(qos_level: i32) {
        crate::core::ThreadPool::spawn_replacement_worker();
        mmap_os::set_thread_qos(qos_level);
    }
}
