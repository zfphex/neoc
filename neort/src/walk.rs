//! Flat-arena directory walker for Neolang (`neort`).
//!
//! Stores all paths in a single contiguous UTF-8 byte arena (`Vec<u8>`) and all
//! entry metadata in a single `Vec<DirEntry>`. During traversal, `path.ptr` and
//! `name.ptr` hold byte offsets into `arena`; once traversal completes and
//! `arena` will not reallocate, one in-place pass converts them into pointers.

#![allow(unsafe_code)]

use crate::core::NeoStrSlice;

#[repr(C)]
pub struct DirEntry {
    pub path: NeoStrSlice,
    pub name: NeoStrSlice,
    pub size: u64,
    pub is_folder: bool,
}

pub struct WalkResult {
    pub arena: Vec<u8>,
    pub entries: Vec<DirEntry>,
}

/// Recursively walks `root`. `depth == 0` is unlimited, `depth == 1` is immediate children.
pub fn walk_dir(root: &str, depth: usize) -> WalkResult {
    let mut out = WalkResult {
        arena: Vec::new(),
        entries: Vec::new(),
    };
    if root.is_empty() {
        return out;
    }

    #[cfg(target_os = "windows")]
    walk_windows(root, depth, &mut out);

    #[cfg(target_os = "macos")]
    walk_macos(root, depth, &mut out);

    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    walk_fallback(root, depth, &mut out);

    // Arena is now frozen; resolve byte offsets into live pointers.
    let base = out.arena.as_ptr();
    for e in &mut out.entries {
        e.path.ptr = unsafe { base.add(e.path.ptr as usize) };
        e.name.ptr = unsafe { base.add(e.name.ptr as usize) };
    }

    out
}

#[cfg(target_os = "windows")]
fn walk_windows(root: &str, depth: usize, out: &mut WalkResult) {
    use std::ffi::c_void;

    const INVALID_HANDLE_VALUE: *mut c_void = -1_isize as *mut c_void;
    const FIND_EX_INFO_BASIC: u32 = 1;
    const FIND_EX_SEARCH_NAME_MATCH: u32 = 0;
    const FIND_FIRST_EX_LARGE_FETCH: u32 = 2;
    const FILE_ATTRIBUTE_DIRECTORY: u32 = 0x0000_0010;
    const FILE_ATTRIBUTE_REPARSE_POINT: u32 = 0x0000_0400;

    #[repr(C)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    struct FindDataW {
        attributes: u32,
        creation_time: FileTime,
        last_access_time: FileTime,
        last_write_time: FileTime,
        file_size_high: u32,
        file_size_low: u32,
        reserved0: u32,
        reserved1: u32,
        file_name: [u16; 260],
        alternate_file_name: [u16; 14],
    }

    #[link(name = "Kernel32")]
    unsafe extern "system" {
        fn FindFirstFileExW(
            name: *const u16,
            info_level: u32,
            data: *mut FindDataW,
            search_op: u32,
            search_filter: *mut c_void,
            flags: u32,
        ) -> *mut c_void;
        fn FindNextFileW(handle: *mut c_void, data: *mut FindDataW) -> i32;
        fn FindClose(handle: *mut c_void) -> i32;
    }

    // Seed the arena with the root path so the stack loop is uniform.
    let root_off = out.arena.len();
    out.arena.extend_from_slice(root.as_bytes());
    let root_len = out.arena.len() - root_off;

    let mut dir_stack: Vec<(usize, usize, usize)> = Vec::with_capacity(64);
    dir_stack.push((root_off, root_len, depth));
    let mut wide_buf: Vec<u16> = Vec::with_capacity(512);
    let mut data: FindDataW = unsafe { std::mem::zeroed() };

    while let Some((dir_start, dir_len, cur_depth)) = dir_stack.pop() {
        let dir_end = dir_start + dir_len;
        let dir_bytes = &out.arena[dir_start..dir_end];
        let has_sep = matches!(dir_bytes.last(), Some(b'\\' | b'/'));

        wide_buf.clear();
        if let Ok(dir_str) = std::str::from_utf8(dir_bytes) {
            wide_buf.extend(dir_str.encode_utf16());
        } else {
            continue;
        }
        if !has_sep {
            wide_buf.push(b'\\' as u16);
        }
        wide_buf.push(b'*' as u16);
        wide_buf.push(0);

        let handle = unsafe {
            FindFirstFileExW(
                wide_buf.as_ptr(),
                FIND_EX_INFO_BASIC,
                &mut data,
                FIND_EX_SEARCH_NAME_MATCH,
                std::ptr::null_mut(),
                FIND_FIRST_EX_LARGE_FETCH,
            )
        };
        if handle == INVALID_HANDLE_VALUE {
            continue;
        }

        loop {
            let mut name_len = 0usize;
            while name_len < 260 && data.file_name[name_len] != 0 {
                name_len += 1;
            }
            let name_u16 = &data.file_name[..name_len];
            let skip = (name_len == 1 && name_u16[0] == b'.' as u16)
                || (name_len == 2 && name_u16[0] == b'.' as u16 && name_u16[1] == b'.' as u16)
                || (data.attributes & FILE_ATTRIBUTE_REPARSE_POINT != 0);

            if !skip {
                let path_off = out.arena.len();
                out.arena.extend_from_within(dir_start..dir_end);
                if !has_sep {
                    out.arena.push(b'\\');
                }
                let name_off = out.arena.len();
                for ch in std::char::decode_utf16(name_u16.iter().copied()) {
                    let c = match ch {
                        Ok(c) => c,
                        Err(_) => char::REPLACEMENT_CHARACTER,
                    };
                    let mut tmp = [0u8; 4];
                    out.arena.extend_from_slice(c.encode_utf8(&mut tmp).as_bytes());
                }
                let path_end = out.arena.len();
                let path_len = path_end - path_off;
                let name_byte_len = path_end - name_off;
                let is_folder = data.attributes & FILE_ATTRIBUTE_DIRECTORY != 0;
                let size = ((data.file_size_high as u64) << 32) | (data.file_size_low as u64);

                out.entries.push(DirEntry {
                    path: NeoStrSlice {
                        ptr: path_off as *const u8,
                        len: path_len as u64,
                    },
                    name: NeoStrSlice {
                        ptr: name_off as *const u8,
                        len: name_byte_len as u64,
                    },
                    size,
                    is_folder,
                });

                if is_folder && (cur_depth == 0 || cur_depth > 1) {
                    let next_depth = if cur_depth == 0 { 0 } else { cur_depth - 1 };
                    dir_stack.push((path_off, path_len, next_depth));
                }
            }

            if unsafe { FindNextFileW(handle, &mut data) } == 0 {
                break;
            }
        }

        unsafe {
            FindClose(handle);
        }
    }
}

#[cfg(target_os = "macos")]
fn walk_macos(root: &str, depth: usize, out: &mut WalkResult) {
    use std::ffi::{c_char, c_int, c_void};
    use std::mem::size_of;

    const ATTR_BIT_MAP_COUNT: u16 = 5;
    const ATTR_CMN_NAME: u32 = 0x0000_0001;
    const ATTR_CMN_OBJTYPE: u32 = 0x0000_0008;
    const ATTR_CMN_RETURNED_ATTRS: u32 = 0x8000_0000;
    const ATTR_FILE_TOTALSIZE: u32 = 0x0000_0002;
    const ATTR_DIR_DATALENGTH: u32 = 0x0000_0020;
    const FSOPT_PACK_INVAL_ATTRS: u64 = 0x0000_0008;
    const O_DIRECTORY: c_int = 0x0010_0000;
    const VDIR: u32 = 2;
    const VLNK: u32 = 5;
    const BUFFER_SIZE: usize = 64 * 1024;

    #[repr(C)]
    struct AttrList {
        bitmap_count: u16,
        reserved: u16,
        common: u32,
        volume: u32,
        directory: u32,
        file: u32,
        fork: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AttributeSet {
        common: u32,
        volume: u32,
        directory: u32,
        file: u32,
        fork: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct AttrReference {
        offset: i32,
        length: u32,
    }

    unsafe extern "C" {
        fn open(path: *const c_char, flags: c_int, ...) -> c_int;
        fn close(fd: c_int) -> c_int;
        fn getattrlistbulk(
            fd: c_int,
            list: *const AttrList,
            buffer: *mut c_void,
            size: usize,
            options: u64,
        ) -> c_int;
    }

    let list = AttrList {
        bitmap_count: ATTR_BIT_MAP_COUNT,
        reserved: 0,
        common: ATTR_CMN_RETURNED_ATTRS | ATTR_CMN_NAME | ATTR_CMN_OBJTYPE,
        volume: 0,
        directory: ATTR_DIR_DATALENGTH,
        file: ATTR_FILE_TOTALSIZE,
        fork: 0,
    };

    let root_off = out.arena.len();
    out.arena.extend_from_slice(root.as_bytes());
    let root_len = out.arena.len() - root_off;

    let mut dir_stack: Vec<(usize, usize, usize)> = Vec::with_capacity(64);
    dir_stack.push((root_off, root_len, depth));
    let mut c_path: Vec<u8> = Vec::with_capacity(512);
    let mut storage = vec![0_u64; BUFFER_SIZE / size_of::<u64>()];

    while let Some((dir_start, dir_len, cur_depth)) = dir_stack.pop() {
        let dir_end = dir_start + dir_len;
        let dir_bytes = &out.arena[dir_start..dir_end];
        if dir_bytes.contains(&0) {
            continue;
        }
        let has_sep = dir_bytes.last() == Some(&b'/');

        c_path.clear();
        c_path.extend_from_slice(dir_bytes);
        c_path.push(0);

        let fd = unsafe { open(c_path.as_ptr().cast(), O_DIRECTORY) };
        if fd < 0 {
            continue;
        }

        loop {
            let count = unsafe {
                getattrlistbulk(
                    fd,
                    &list,
                    storage.as_mut_ptr().cast(),
                    BUFFER_SIZE,
                    FSOPT_PACK_INVAL_ATTRS,
                )
            };
            if count <= 0 {
                break;
            }
            let buf = unsafe {
                std::slice::from_raw_parts(storage.as_ptr().cast::<u8>(), BUFFER_SIZE)
            };
            let mut start = 0usize;
            for _ in 0..(count as usize) {
                if start + size_of::<u32>() > buf.len() {
                    break;
                }
                let length = unsafe {
                    std::ptr::read_unaligned(buf.as_ptr().add(start).cast::<u32>())
                } as usize;
                let Some(end) = start.checked_add(length) else {
                    break;
                };
                if end > buf.len() || end <= start {
                    break;
                }

                let mut field = start + size_of::<u32>();
                let min_end = field
                    + size_of::<AttributeSet>()
                    + size_of::<AttrReference>()
                    + size_of::<u32>()
                    + size_of::<i64>();
                if min_end > end {
                    start = end;
                    continue;
                }

                let returned: AttributeSet = unsafe {
                    std::ptr::read_unaligned(buf.as_ptr().add(field).cast())
                };
                field += size_of::<AttributeSet>();
                let name_ref_at = field;
                let name_ref: AttrReference = unsafe {
                    std::ptr::read_unaligned(buf.as_ptr().add(field).cast())
                };
                field += size_of::<AttrReference>();
                let object_type: u32 = unsafe {
                    std::ptr::read_unaligned(buf.as_ptr().add(field).cast())
                };
                field += size_of::<u32>();
                let object_size: i64 = unsafe {
                    std::ptr::read_unaligned(buf.as_ptr().add(field).cast())
                };

                if object_type != VLNK && (returned.common & ATTR_CMN_NAME != 0) {
                    let name_start = if name_ref.offset >= 0 {
                        name_ref_at.checked_add(name_ref.offset as usize)
                    } else {
                        name_ref_at.checked_sub(name_ref.offset.unsigned_abs() as usize)
                    };
                    if let Some(ns) = name_start {
                        if let Some(ne) = ns.checked_add(name_ref.length as usize) {
                            if ns >= start && ne <= end {
                                let mut name_bytes = &buf[ns..ne];
                                if name_bytes.last() == Some(&0) {
                                    name_bytes = &name_bytes[..name_bytes.len() - 1];
                                }
                                let path_off = out.arena.len();
                                out.arena.extend_from_within(dir_start..dir_end);
                                if !has_sep {
                                    out.arena.push(b'/');
                                }
                                let name_off = out.arena.len();
                                if std::str::from_utf8(name_bytes).is_ok() {
                                    out.arena.extend_from_slice(name_bytes);
                                } else {
                                    let lossy = String::from_utf8_lossy(name_bytes);
                                    out.arena.extend_from_slice(lossy.as_bytes());
                                }
                                let path_end = out.arena.len();
                                let path_len = path_end - path_off;
                                let name_byte_len = path_end - name_off;
                                let is_folder = object_type == VDIR;
                                let size = if object_size > 0 { object_size as u64 } else { 0 };

                                out.entries.push(DirEntry {
                                    path: NeoStrSlice {
                                        ptr: path_off as *const u8,
                                        len: path_len as u64,
                                    },
                                    name: NeoStrSlice {
                                        ptr: name_off as *const u8,
                                        len: name_byte_len as u64,
                                    },
                                    size,
                                    is_folder,
                                });

                                if is_folder && (cur_depth == 0 || cur_depth > 1) {
                                    let next_depth = if cur_depth == 0 { 0 } else { cur_depth - 1 };
                                    dir_stack.push((path_off, path_len, next_depth));
                                }
                            }
                        }
                    }
                }
                start = end;
            }
        }

        unsafe {
            close(fd);
        }
    }
}

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
fn walk_fallback(root: &str, depth: usize, out: &mut WalkResult) {
    let root_off = out.arena.len();
    out.arena.extend_from_slice(root.as_bytes());
    let root_len = out.arena.len() - root_off;

    let mut dir_stack: Vec<(usize, usize, usize)> = Vec::with_capacity(64);
    dir_stack.push((root_off, root_len, depth));
    let mut path_buf = String::with_capacity(512);

    while let Some((dir_start, dir_len, cur_depth)) = dir_stack.pop() {
        let dir_end = dir_start + dir_len;
        let Ok(dir_str) = std::str::from_utf8(&out.arena[dir_start..dir_end]) else {
            continue;
        };
        let has_sep = dir_str.ends_with('/');
        path_buf.clear();
        path_buf.push_str(dir_str);

        let Ok(rd) = std::fs::read_dir(&path_buf) else {
            continue;
        };
        for item in rd {
            let Ok(entry) = item else { continue };
            let Ok(ft) = entry.file_type() else { continue };
            if ft.is_symlink() {
                continue;
            }
            let is_folder = ft.is_dir();
            let size = match entry.metadata() {
                Ok(m) => m.len(),
                Err(_) => 0,
            };
            let name_os = entry.file_name();
            let name_str = name_os.to_string_lossy();

            let path_off = out.arena.len();
            out.arena.extend_from_within(dir_start..dir_end);
            if !has_sep {
                out.arena.push(b'/');
            }
            let name_off = out.arena.len();
            out.arena.extend_from_slice(name_str.as_bytes());
            let path_end = out.arena.len();
            let path_len = path_end - path_off;
            let name_byte_len = path_end - name_off;

            out.entries.push(DirEntry {
                path: NeoStrSlice {
                    ptr: path_off as *const u8,
                    len: path_len as u64,
                },
                name: NeoStrSlice {
                    ptr: name_off as *const u8,
                    len: name_byte_len as u64,
                },
                size,
                is_folder,
            });

            if is_folder && (cur_depth == 0 || cur_depth > 1) {
                let next_depth = if cur_depth == 0 { 0 } else { cur_depth - 1 };
                dir_stack.push((path_off, path_len, next_depth));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn walk_depth_and_slices() {
        let base = std::env::temp_dir().join(format!("neort_walk_test_{}", std::process::id()));
        let sub = base.join("sub");
        let deep = sub.join("deep");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&deep).unwrap();
        std::fs::write(base.join("a.txt"), b"hello").unwrap();
        std::fs::write(sub.join("b.txt"), b"1234567890").unwrap();
        std::fs::write(deep.join("c.txt"), b"!").unwrap();

        let base_str = base.to_str().unwrap();

        let d1 = walk_dir(base_str, 1);
        assert_eq!(d1.entries.len(), 2);
        let mut saw_a = false;
        let mut saw_sub = false;
        for e in &d1.entries {
            let path = unsafe {
                std::str::from_utf8(std::slice::from_raw_parts(e.path.ptr, e.path.len as usize))
                    .unwrap()
            };
            let name = unsafe {
                std::str::from_utf8(std::slice::from_raw_parts(e.name.ptr, e.name.len as usize))
                    .unwrap()
            };
            assert!(path.ends_with(name));
            if name == "a.txt" {
                saw_a = true;
                assert!(!e.is_folder);
                assert_eq!(e.size, 5);
            } else if name == "sub" {
                saw_sub = true;
                assert!(e.is_folder);
            }
        }
        assert!(saw_a && saw_sub);

        let d0 = walk_dir(base_str, 0);
        assert_eq!(d0.entries.len(), 5);

        let d2 = walk_dir(base_str, 2);
        assert_eq!(d2.entries.len(), 4);

        let sep = std::path::MAIN_SEPARATOR;
        let double_sep = format!("{sep}{sep}");
        let with_sep = format!("{base_str}{sep}");
        let ds = walk_dir(&with_sep, 1);
        assert_eq!(ds.entries.len(), 2);
        for e in &ds.entries {
            let path = unsafe {
                std::str::from_utf8(std::slice::from_raw_parts(e.path.ptr, e.path.len as usize))
                    .unwrap()
            };
            assert!(!path.contains(&double_sep));
        }

        let missing = walk_dir("Z:\\definitely_nonexistent_neort_path_99999", 0);
        assert_eq!(missing.entries.len(), 0);

        let _ = std::fs::remove_dir_all(&base);
    }
}
