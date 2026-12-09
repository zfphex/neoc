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

unsafe fn str_arg<'a>(ptr: *const u8, len: i64) -> Option<&'a str> {
    if ptr.is_null() || len <= 0 {
        return None;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    std::str::from_utf8(bytes).ok()
}

crate::export_rt! {
    resolve_file_symbol;

    fn neolang_file_open(path_ptr: *const u8, path_len: i64, mode: i32) -> i64 {
        let Some(path) = (unsafe { str_arg(path_ptr, path_len) }) else {
            return ERR_IO;
        };
        let res = match mode {
            0 => OpenOptions::new().read(true).open(path),
            1 => OpenOptions::new().write(true).create(true).truncate(true).open(path),
            2 => OpenOptions::new().write(true).create(true).append(true).open(path),
            _ => return ERR_IO,
        };
        match res {
            Ok(f) => Box::into_raw(Box::new(f)) as usize as i64,
            Err(e) => io_err(e),
        }
    }

    fn neolang_file_close(handle: i64) {
        if handle > 0 {
            unsafe {
                drop(Box::from_raw(handle as usize as *mut File));
            }
        }
    }

    fn neolang_file_size(handle: i64) -> i64 {
        if handle <= 0 {
            return ERR_IO;
        }
        let file = unsafe { &*(handle as usize as *const File) };
        match file.metadata() {
            Ok(m) => m.len() as i64,
            Err(e) => io_err(e),
        }
    }

    fn neolang_file_read(handle: i64, dst_ptr: *mut u8, dst_len: u64) -> i64 {
        if handle <= 0 {
            return ERR_IO;
        }
        if dst_len == 0 {
            return 0;
        }
        if dst_ptr.is_null() {
            return ERR_IO;
        }
        let file = unsafe { &mut *(handle as usize as *mut File) };
        let dst = unsafe { std::slice::from_raw_parts_mut(dst_ptr, dst_len as usize) };
        match file.read(dst) {
            Ok(n) => n as i64,
            Err(e) => io_err(e),
        }
    }

    fn neolang_file_write(handle: i64, src_ptr: *const u8, src_len: u64) -> i64 {
        if handle <= 0 {
            return ERR_IO;
        }
        if src_len == 0 {
            return 0;
        }
        if src_ptr.is_null() {
            return ERR_IO;
        }
        let file = unsafe { &mut *(handle as usize as *mut File) };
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
}
