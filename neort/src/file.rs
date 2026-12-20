//! Minimal C-ABI file and env bindings for `std/file.neo` (`--profile=native`).

#![allow(unsafe_code)]

use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::Path;
use std::sync::OnceLock;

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
}
