//! Minimal standalone host executable for AOT-bundled Neolang programs.
//! Reads the appended Neo machine code + import table from its own executable,
//! resolves runtime symbols directly in-process via `neort`, flips the buffer
//! to RX, and jumps to `main`.

#![allow(unsafe_code)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::process;

const FOOTER_SIZE: usize = 28;
const MAGIC: &[u8; 4] = b"NEO2";

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
    fn VirtualProtect(addr: *mut u8, size: usize, new_protect: u32, old_protect: *mut u32) -> i32;
}

#[cfg(unix)]
unsafe extern "C" {
    fn mmap(
        addr: *mut u8,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: isize,
    ) -> *mut u8;
    fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
}

fn main() {
    let exe_path = std::env::current_exe().unwrap_or_else(|e| {
        eprintln!("neort_stub: failed to locate executable: {e}");
        process::exit(1);
    });
    let mut file = File::open(&exe_path).unwrap_or_else(|e| {
        eprintln!("neort_stub: failed to open `{}`: {e}", exe_path.display());
        process::exit(1);
    });
    let file_len = file
        .metadata()
        .unwrap_or_else(|e| {
            eprintln!("neort_stub: metadata error: {e}");
            process::exit(1);
        })
        .len();
    if file_len < FOOTER_SIZE as u64 {
        eprintln!("neort_stub: no bundled Neo payload found");
        process::exit(1);
    }

    let mut footer = [0u8; FOOTER_SIZE];
    file.seek(SeekFrom::End(-(FOOTER_SIZE as i64)))
        .and_then(|_| file.read_exact(&mut footer))
        .unwrap_or_else(|e| {
            eprintln!("neort_stub: failed to read payload footer: {e}");
            process::exit(1);
        });
    if &footer[24..28] != MAGIC {
        eprintln!("neort_stub: no bundled Neo payload found");
        process::exit(1);
    }

    let payload_off = u64::from_le_bytes(footer[0..8].try_into().unwrap());
    let code_len = u32::from_le_bytes(footer[8..12].try_into().unwrap()) as usize;
    let entry_off = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as usize;
    let import_count = u32::from_le_bytes(footer[16..20].try_into().unwrap()) as usize;
    let lib_count = u32::from_le_bytes(footer[20..24].try_into().unwrap()) as usize;
    let payload_end = file_len - FOOTER_SIZE as u64;
    if payload_off > payload_end || (payload_end - payload_off) < code_len as u64 {
        eprintln!("neort_stub: corrupt payload header");
        process::exit(1);
    }

    let code_aligned = (code_len + 7) & !7;
    let total_exec = (code_aligned + import_count * 8).max(4096);

    #[cfg(windows)]
    let mem = {
        const MEM_COMMIT_RESERVE: u32 = 0x1000 | 0x2000;
        const PAGE_READWRITE: u32 = 0x04;
        let p = unsafe { VirtualAlloc(std::ptr::null_mut(), total_exec, MEM_COMMIT_RESERVE, PAGE_READWRITE) };
        if p.is_null() {
            eprintln!("neort_stub: VirtualAlloc failed");
            process::exit(1);
        }
        p
    };

    #[cfg(unix)]
    let mem = {
        const PROT_RW: i32 = 0x1 | 0x2;
        #[cfg(target_os = "macos")]
        const MAP_FLAGS: i32 = 0x0002 | 0x1000;
        #[cfg(not(target_os = "macos"))]
        const MAP_FLAGS: i32 = 0x0002 | 0x0020;
        let p = unsafe { mmap(std::ptr::null_mut(), total_exec, PROT_RW, MAP_FLAGS, -1, 0) };
        if p as isize == -1 {
            eprintln!("neort_stub: mmap failed");
            process::exit(1);
        }
        p
    };

    file.seek(SeekFrom::Start(payload_off)).unwrap_or_else(|e| {
        eprintln!("neort_stub: seek failed: {e}");
        process::exit(1);
    });

    let code_buf = unsafe { std::slice::from_raw_parts_mut(mem, code_aligned + import_count * 8) };
    file.read_exact(&mut code_buf[..code_len]).unwrap_or_else(|e| {
        eprintln!("neort_stub: failed to read code section: {e}");
        process::exit(1);
    });

    let imp_bytes_len = (payload_end - payload_off) as usize - code_len;
    let mut imp_bytes = vec![0u8; imp_bytes_len];
    file.read_exact(&mut imp_bytes).unwrap_or_else(|e| {
        eprintln!("neort_stub: failed to read import table: {e}");
        process::exit(1);
    });

    let mut pos = 0usize;
    for _ in 0..lib_count {
        if pos + 2 > imp_bytes.len() {
            eprintln!("neort_stub: truncated loaded library table");
            process::exit(1);
        }
        let path_len = u16::from_le_bytes(imp_bytes[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        if pos + path_len > imp_bytes.len() {
            eprintln!("neort_stub: truncated loaded library path");
            process::exit(1);
        }
        let lib_path = std::str::from_utf8(&imp_bytes[pos..pos + path_len]).unwrap_or("");
        pos += path_len;
        if let Err(e) = neort::load_dynamic_library(lib_path) {
            eprintln!("neort_stub: {e}");
            process::exit(1);
        }
    }
    for i in 0..import_count {
        if pos + 6 > imp_bytes.len() {
            eprintln!("neort_stub: truncated import table");
            process::exit(1);
        }
        let raw_off = u32::from_le_bytes(imp_bytes[pos..pos + 4].try_into().unwrap());
        let is_data_got = (raw_off & 0x8000_0000) != 0;
        let stub_off = (raw_off & 0x7FFF_FFFF) as usize;
        let name_len = u16::from_le_bytes(imp_bytes[pos + 4..pos + 6].try_into().unwrap()) as usize;
        pos += 6;
        if pos + name_len > imp_bytes.len() {
            eprintln!("neort_stub: truncated import name");
            process::exit(1);
        }
        let name = std::str::from_utf8(&imp_bytes[pos..pos + name_len]).unwrap_or("");
        pos += name_len;

        let addr = neort::resolve_extern_symbol(name).unwrap_or_else(|| {
            eprintln!("neort_stub: unresolved runtime symbol `{name}`");
            process::exit(1);
        });

        let slot_off = code_aligned + i * 8;
        code_buf[slot_off..slot_off + 8].copy_from_slice(&(addr as u64).to_le_bytes());

        #[cfg(target_arch = "x86_64")]
        {
            if is_data_got {
                let disp = (slot_off as i64 - (stub_off as i64 + 4)) as i32;
                code_buf[stub_off..stub_off + 4].copy_from_slice(&disp.to_le_bytes());
            } else {
                let disp = (slot_off as i64 - (stub_off as i64 + 6)) as i32;
                code_buf[stub_off] = 0xFF;
                code_buf[stub_off + 1] = 0x25;
                code_buf[stub_off + 2..stub_off + 6].copy_from_slice(&disp.to_le_bytes());
            }
        }

        #[cfg(target_arch = "aarch64")]
        {
            let base = mem as usize;
            let pc = base + stub_off;
            let slot_va = base + slot_off;
            let page_delta = ((slot_va & !0xFFF) as i64 - (pc & !0xFFF) as i64) >> 12;
            let immlo = ((page_delta as u32) & 0x3) << 29;
            let immhi = (((page_delta as u32) >> 2) & 0x7FFFF) << 5;
            let page_off = ((slot_va & 0xFFF) as u32) >> 3;
            if is_data_got {
                let old_adrp =
                    u32::from_le_bytes(code_buf[stub_off..stub_off + 4].try_into().unwrap());
                let old_ldr =
                    u32::from_le_bytes(code_buf[stub_off + 4..stub_off + 8].try_into().unwrap());
                let rd = old_adrp & 0x1F;
                let adrp = 0x9000_0000u32 | immlo | immhi | rd;
                let ldr = (old_ldr & !(0xFFF << 10)) | (page_off << 10);
                code_buf[stub_off..stub_off + 4].copy_from_slice(&adrp.to_le_bytes());
                code_buf[stub_off + 4..stub_off + 8].copy_from_slice(&ldr.to_le_bytes());
            } else {
                let adrp = 0x9000_0010u32 | immlo | immhi;
                let ldr = 0xF940_0210u32 | (page_off << 10);
                code_buf[stub_off..stub_off + 4].copy_from_slice(&adrp.to_le_bytes());
                code_buf[stub_off + 4..stub_off + 8].copy_from_slice(&ldr.to_le_bytes());
                code_buf[stub_off + 8..stub_off + 12].copy_from_slice(&0xD61F_0200u32.to_le_bytes());
            }
        }
    }

    #[cfg(windows)]
    {
        const PAGE_EXECUTE_READ: u32 = 0x20;
        let mut old_prot = 0u32;
        if unsafe { VirtualProtect(mem, total_exec, PAGE_EXECUTE_READ, &mut old_prot) } == 0 {
            eprintln!("neort_stub: VirtualProtect RX failed");
            process::exit(1);
        }
    }

    #[cfg(unix)]
    {
        const PROT_RX: i32 = 0x1 | 0x4;
        if unsafe { mprotect(mem, total_exec, PROT_RX) } != 0 {
            eprintln!("neort_stub: mprotect RX failed");
            process::exit(1);
        }
    }

    let entry: extern "C" fn() -> i32 = unsafe { std::mem::transmute(mem.add(entry_off)) };
    let code = entry();
    process::exit(code);
}
