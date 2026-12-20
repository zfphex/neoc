//! Minimal standalone host executable for AOT-bundled Neolang programs.
//! Reads the appended Neo machine code + import table from its own executable,
//! resolves runtime symbols directly in-process via `neort`, flips the buffer
//! to RX, and jumps to `main`.

#![allow(unsafe_code)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::process;
#[cfg(all(windows, target_arch = "x86_64"))]
use std::sync::atomic::{AtomicU8, Ordering};
#[cfg(all(windows, target_arch = "x86_64"))]
use std::sync::OnceLock;

const FOOTER_SIZE: usize = 28;
const MAGIC: &[u8; 4] = b"NEO2";

#[cfg(all(windows, target_arch = "x86_64"))]
struct LazyTable {
    libs: Vec<String>,
    slots: Vec<(String, *mut usize)>,
}

#[cfg(all(windows, target_arch = "x86_64"))]
unsafe impl Send for LazyTable {}
#[cfg(all(windows, target_arch = "x86_64"))]
unsafe impl Sync for LazyTable {}

#[cfg(all(windows, target_arch = "x86_64"))]
static LAZY_TABLE: OnceLock<LazyTable> = OnceLock::new();
#[cfg(all(windows, target_arch = "x86_64"))]
static LAZY_STATE: AtomicU8 = AtomicU8::new(0); // 0=unloaded, 1=loading, 2=loaded

#[cfg(all(windows, target_arch = "x86_64"))]
extern "C" fn lazy_resolve_import(idx: u32) -> usize {
    let table = LAZY_TABLE.get().expect("neort_stub: missing lazy table");
    if LAZY_STATE.load(Ordering::Acquire) != 2 {
        if LAZY_STATE
            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            for lib in &table.libs {
                if let Err(e) = neort::load_dynamic_library(lib) {
                    eprintln!("neort_stub: {e}");
                    process::exit(1);
                }
            }
            for (name, slot_ptr) in &table.slots {
                let addr = neort::resolve_extern_symbol(name).unwrap_or_else(|| {
                    eprintln!("neort_stub: unresolved runtime symbol `{name}`");
                    process::exit(1);
                });
                unsafe { std::ptr::write_volatile(*slot_ptr, addr) };
            }
            LAZY_STATE.store(2, Ordering::Release);
        } else {
            while LAZY_STATE.load(Ordering::Acquire) != 2 {
                std::hint::spin_loop();
            }
        }
    }
    unsafe { std::ptr::read_volatile(table.slots[idx as usize].1) }
}

#[cfg(all(windows, target_arch = "x86_64"))]
const COMMON_RESOLVER: [u8; 110] = [
    0x48, 0x81, 0xEC, 0x88, 0x00, 0x00, 0x00, // sub rsp, 0x88
    0x48, 0x89, 0x4C, 0x24, 0x20,             // mov [rsp+0x20], rcx
    0x48, 0x89, 0x54, 0x24, 0x28,             // mov [rsp+0x28], rdx
    0x4C, 0x89, 0x44, 0x24, 0x30,             // mov [rsp+0x30], r8
    0x4C, 0x89, 0x4C, 0x24, 0x38,             // mov [rsp+0x38], r9
    0x0F, 0x29, 0x44, 0x24, 0x40,             // movaps [rsp+0x40], xmm0
    0x0F, 0x29, 0x4C, 0x24, 0x50,             // movaps [rsp+0x50], xmm1
    0x0F, 0x29, 0x54, 0x24, 0x60,             // movaps [rsp+0x60], xmm2
    0x0F, 0x29, 0x5C, 0x24, 0x70,             // movaps [rsp+0x70], xmm3
    0x89, 0xC1,                               // mov ecx, eax
    0x48, 0xB8, 0, 0, 0, 0, 0, 0, 0, 0,       // mov rax, imm64 (patched at offset 51)
    0xFF, 0xD0,                               // call rax
    0x0F, 0x28, 0x5C, 0x24, 0x70,             // movaps xmm3, [rsp+0x70]
    0x0F, 0x28, 0x54, 0x24, 0x60,             // movaps xmm2, [rsp+0x60]
    0x0F, 0x28, 0x4C, 0x24, 0x50,             // movaps xmm1, [rsp+0x50]
    0x0F, 0x28, 0x44, 0x24, 0x40,             // movaps xmm0, [rsp+0x40]
    0x4C, 0x8B, 0x4C, 0x24, 0x38,             // mov r9, [rsp+0x38]
    0x4C, 0x8B, 0x44, 0x24, 0x30,             // mov r8, [rsp+0x30]
    0x48, 0x8B, 0x54, 0x24, 0x28,             // mov rdx, [rsp+0x28]
    0x48, 0x8B, 0x4C, 0x24, 0x20,             // mov rcx, [rsp+0x20]
    0x48, 0x81, 0xC4, 0x88, 0x00, 0x00, 0x00, // add rsp, 0x88
    0xFF, 0xE0,                               // jmp rax
];

#[cfg(all(windows, target_arch = "x86_64"))]
const COMMON_RESOLVER_IMM_OFF: usize = 51;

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
    // Reserve space for optional lazy-PLT trampolines on Win64 + page-aligned RW GOT.
    #[cfg(all(windows, target_arch = "x86_64"))]
    let (rx_size, got_base_off, total_exec) = if lib_count > 0 {
        let tramp_cap = COMMON_RESOLVER.len() + import_count * 10;
        let rx = ((code_aligned + tramp_cap + 4095) & !4095).max(4096);
        let got_size = ((import_count * 8 + 4095) & !4095).max(4096);
        (rx, rx, rx + got_size)
    } else {
        let tot = (code_aligned + import_count * 8).max(4096);
        (tot, code_aligned, tot)
    };
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let (rx_size, got_base_off, total_exec) = {
        let tot = (code_aligned + import_count * 8).max(4096);
        (tot, code_aligned, tot)
    };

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

    let code_buf = unsafe { std::slice::from_raw_parts_mut(mem, total_exec) };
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
    let mut lib_paths = Vec::with_capacity(lib_count);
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
        lib_paths.push(lib_path.to_string());
    }

    #[cfg(not(all(windows, target_arch = "x86_64")))]
    for lib_path in &lib_paths {
        if let Err(e) = neort::load_dynamic_library(lib_path) {
            eprintln!("neort_stub: {e}");
            process::exit(1);
        }
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    let (mut libs_loaded_eagerly, mut lazy_slots, mut next_tramp_off) = {
        let mut next = code_aligned;
        if lib_count > 0 {
            code_buf[code_aligned..code_aligned + COMMON_RESOLVER.len()]
                .copy_from_slice(&COMMON_RESOLVER);
            let imm_off = code_aligned + COMMON_RESOLVER_IMM_OFF;
            code_buf[imm_off..imm_off + 8]
                .copy_from_slice(&(lazy_resolve_import as *const () as usize as u64).to_le_bytes());
            next = code_aligned + COMMON_RESOLVER.len();
        }
        (false, Vec::<(String, *mut usize)>::new(), next)
    };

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

        let slot_off = got_base_off + i * 8;
        let addr = match neort::resolve_extern_symbol(name) {
            Some(a) => a,
            None => {
                #[cfg(all(windows, target_arch = "x86_64"))]
                {
                    if !is_data_got && lib_count > 0 && !libs_loaded_eagerly {
                        let lazy_idx = lazy_slots.len() as u32;
                        let entry_off = next_tramp_off;
                        code_buf[entry_off] = 0xB8; // mov eax, imm32
                        code_buf[entry_off + 1..entry_off + 5].copy_from_slice(&lazy_idx.to_le_bytes());
                        code_buf[entry_off + 5] = 0xE9; // jmp rel32
                        let rel = (code_aligned as i64 - (entry_off as i64 + 10)) as i32;
                        code_buf[entry_off + 6..entry_off + 10].copy_from_slice(&rel.to_le_bytes());
                        next_tramp_off += 10;
                        let slot_ptr = unsafe { mem.add(slot_off) as *mut usize };
                        lazy_slots.push((name.to_string(), slot_ptr));
                        unsafe { mem.add(entry_off) as usize }
                    } else {
                        if !libs_loaded_eagerly {
                            libs_loaded_eagerly = true;
                            for lib_path in &lib_paths {
                                if let Err(e) = neort::load_dynamic_library(lib_path) {
                                    eprintln!("neort_stub: {e}");
                                    process::exit(1);
                                }
                            }
                            for (lazy_name, lazy_slot) in lazy_slots.drain(..) {
                                let resolved = neort::resolve_extern_symbol(&lazy_name).unwrap_or_else(|| {
                                    eprintln!("neort_stub: unresolved runtime symbol `{lazy_name}`");
                                    process::exit(1);
                                });
                                unsafe { std::ptr::write(lazy_slot, resolved) };
                            }
                        }
                        neort::resolve_extern_symbol(name).unwrap_or_else(|| {
                            eprintln!("neort_stub: unresolved runtime symbol `{name}`");
                            process::exit(1);
                        })
                    }
                }
                #[cfg(not(all(windows, target_arch = "x86_64")))]
                {
                    eprintln!("neort_stub: unresolved runtime symbol `{name}`");
                    process::exit(1);
                }
            }
        };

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

    #[cfg(all(windows, target_arch = "x86_64"))]
    if !lazy_slots.is_empty() {
        let _ = LAZY_TABLE.set(LazyTable { libs: lib_paths, slots: lazy_slots });
    }

    #[cfg(windows)]
    {
        const PAGE_EXECUTE_READ: u32 = 0x20;
        let mut old_prot = 0u32;
        if unsafe { VirtualProtect(mem, rx_size, PAGE_EXECUTE_READ, &mut old_prot) } == 0 {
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
