//! Minimal standalone host executable for AOT-bundled Neolang programs.
//! Reads the appended Neo machine code + import table from its own executable,
//! resolves runtime symbols directly in-process via `neort`, flips the buffer
//! to RX, and jumps to `main`.

#![allow(unsafe_code)]

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::process;
use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
#[cfg(all(windows, target_arch = "x86_64"))]
use std::sync::atomic::AtomicU8;
#[cfg(all(windows, target_arch = "x86_64"))]
use std::sync::OnceLock;

const FOOTER_SIZE: usize = 32;
const MAGIC: &[u8; 4] = b"NEO3";

#[cfg(windows)]
#[repr(C)]
#[derive(Clone, Copy)]
struct SymEntry {
    fn_off: u32,
    line: u32,
    name_off: u32,
    file_off: u32,
    name_len: u16,
    file_len: u16,
}

static CRASH_CODE_BASE: AtomicUsize = AtomicUsize::new(0);
static CRASH_CODE_LEN: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static CRASH_SYMS_PTR: AtomicPtr<u8> = AtomicPtr::new(std::ptr::null_mut());
#[cfg(windows)]
static CRASH_SYMS_LEN: AtomicUsize = AtomicUsize::new(0);
#[cfg(windows)]
static CRASH_STRS_PTR: AtomicPtr<u8> = AtomicPtr::new(std::ptr::null_mut());
#[cfg(windows)]
static CRASH_STRS_LEN: AtomicUsize = AtomicUsize::new(0);
static CRASH_IN_PROGRESS: AtomicBool = AtomicBool::new(false);
#[cfg(windows)]
static CRASH_LOG_W: AtomicPtr<u16> = AtomicPtr::new(std::ptr::null_mut());
#[cfg(windows)]
static CRASH_DMP_W: AtomicPtr<u16> = AtomicPtr::new(std::ptr::null_mut());
#[cfg(unix)]
static CRASH_LOG_U: AtomicPtr<u8> = AtomicPtr::new(std::ptr::null_mut());

#[inline]
fn buf_push(dst: &mut [u8], pos: &mut usize, src: &[u8]) {
    let take = src.len().min(dst.len().saturating_sub(*pos));
    dst[*pos..*pos + take].copy_from_slice(&src[..take]);
    *pos += take;
}

#[cfg(windows)]
fn buf_push_hex(dst: &mut [u8], pos: &mut usize, mut v: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut tmp = [0u8; 16];
    let mut n = 0usize;
    while v != 0 || n == 0 {
        tmp[n] = HEX[(v & 0xF) as usize];
        v >>= 4;
        n += 1;
        if n == 16 {
            break;
        }
    }
    while n > 0 {
        n -= 1;
        if *pos < dst.len() {
            dst[*pos] = tmp[n];
            *pos += 1;
        }
    }
}

#[cfg(windows)]
fn buf_push_dec(dst: &mut [u8], pos: &mut usize, mut v: u32) {
    let mut tmp = [0u8; 10];
    let mut n = 0usize;
    while v != 0 || n == 0 {
        tmp[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        if *pos < dst.len() {
            dst[*pos] = tmp[n];
            *pos += 1;
        }
    }
}

#[cfg(windows)]
unsafe fn lookup_sym(rel_pc: usize) -> Option<SymEntry> {
    let ptr = CRASH_SYMS_PTR.load(Ordering::Acquire);
    let len = CRASH_SYMS_LEN.load(Ordering::Acquire);
    if ptr.is_null() || len == 0 {
        return None;
    }
    let stride = std::mem::size_of::<SymEntry>();
    let target = rel_pc as u32;
    let mut lo = 0usize;
    let mut hi = len;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        let entry = unsafe { std::ptr::read_unaligned(ptr.add(mid * stride) as *const SymEntry) };
        if entry.fn_off <= target {
            lo = mid + 1;
        } else {
            hi = mid;
        }
    }
    if lo == 0 {
        None
    } else {
        Some(unsafe { std::ptr::read_unaligned(ptr.add((lo - 1) * stride) as *const SymEntry) })
    }
}

#[cfg(windows)]
unsafe fn format_sym(dst: &mut [u8], pos: &mut usize, rel_pc: usize) -> bool {
    let Some(s) = (unsafe { lookup_sym(rel_pc) }) else {
        return false;
    };
    let sptr = CRASH_STRS_PTR.load(Ordering::Acquire);
    let slen = CRASH_STRS_LEN.load(Ordering::Acquire);
    if sptr.is_null() {
        return false;
    }
    let strs = unsafe { std::slice::from_raw_parts(sptr, slen) };
    let ns = (s.name_off as usize).min(slen);
    let ne = ns.saturating_add(s.name_len as usize).min(slen);
    buf_push(dst, pos, b"`");
    buf_push(dst, pos, &strs[ns..ne]);
    buf_push(dst, pos, b"` (+0x");
    buf_push_hex(dst, pos, rel_pc.saturating_sub(s.fn_off as usize) as u64);
    buf_push(dst, pos, b")");
    if s.file_len > 0 {
        let fs = (s.file_off as usize).min(slen);
        let fe = fs.saturating_add(s.file_len as usize).min(slen);
        buf_push(dst, pos, b" at ");
        buf_push(dst, pos, &strs[fs..fe]);
        if s.line > 0 {
            buf_push(dst, pos, b":");
            buf_push_dec(dst, pos, s.line);
        }
    }
    true
}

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
                unsafe { AtomicUsize::from_ptr(*slot_ptr).store(addr, Ordering::Release) };
            }
            LAZY_STATE.store(2, Ordering::Release);
        } else {
            while LAZY_STATE.load(Ordering::Acquire) != 2 {
                std::hint::spin_loop();
            }
        }
    }
    unsafe { AtomicUsize::from_ptr(table.slots[idx as usize].1).load(Ordering::Acquire) }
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
#[repr(C)]
struct WinExceptionRecord {
    code: u32,
    flags: u32,
    record: *const WinExceptionRecord,
    address: usize,
    num_params: u32,
    _pad: u32,
    info: [usize; 15],
}

#[cfg(windows)]
#[repr(C)]
struct WinExceptionPointers {
    record: *const WinExceptionRecord,
    context: *const u8,
}

#[cfg(windows)]
#[repr(C)]
struct WinMemBasicInfo {
    base_address: usize,
    allocation_base: usize,
    allocation_protect: u32,
    partition_id: u16,
    _pad: u16,
    region_size: usize,
    state: u32,
    protect: u32,
    mem_type: u32,
}

#[cfg(windows)]
#[repr(C)]
struct MiniDumpExceptionInfo {
    thread_id: u32,
    exception_pointers: *const WinExceptionPointers,
    client_pointers: i32,
}

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
    fn VirtualProtect(addr: *mut u8, size: usize, new_protect: u32, old_protect: *mut u32) -> i32;
    fn VirtualQuery(addr: *const u8, buf: *mut WinMemBasicInfo, len: usize) -> usize;
    fn SetUnhandledExceptionFilter(
        filter: unsafe extern "system" fn(*const WinExceptionPointers) -> i32,
    ) -> usize;
    fn AddVectoredExceptionHandler(
        first: u32,
        handler: unsafe extern "system" fn(*const WinExceptionPointers) -> i32,
    ) -> *mut std::ffi::c_void;
    fn SetThreadStackGuarantee(stack_size_in_bytes: *mut u32) -> i32;
    fn GetStdHandle(n_std_handle: u32) -> *mut std::ffi::c_void;
    fn CreateFileW(
        name: *const u16,
        access: u32,
        share: u32,
        sec: *mut std::ffi::c_void,
        disp: u32,
        flags: u32,
        tmpl: *mut std::ffi::c_void,
    ) -> *mut std::ffi::c_void;
    fn WriteFile(
        handle: *mut std::ffi::c_void,
        buf: *const u8,
        len: u32,
        written: *mut u32,
        overlapped: *mut std::ffi::c_void,
    ) -> i32;
    fn CloseHandle(handle: *mut std::ffi::c_void) -> i32;
    fn GetCurrentProcess() -> *mut std::ffi::c_void;
    fn FlushInstructionCache(
        process: *mut std::ffi::c_void,
        base: *const u8,
        size: usize,
    ) -> i32;
    fn GetCurrentProcessId() -> u32;
    fn GetCurrentThreadId() -> u32;
    fn LoadLibraryA(name: *const u8) -> *mut std::ffi::c_void;
    fn GetProcAddress(module: *mut std::ffi::c_void, proc_name: *const u8) -> *const std::ffi::c_void;
    fn ExitProcess(code: u32) -> !;
}

#[cfg(windows)]
unsafe extern "system" fn stub_veh_handler(ep: *const WinExceptionPointers) -> i32 {
    if ep.is_null() {
        return 0;
    }
    let rec = unsafe { &*(*ep).record };
    let is_fatal = matches!(
        rec.code,
        0xC000_0005 | 0xC000_001D | 0xC000_0094 | 0xC000_0095 | 0xC000_00FD | 0x8000_0003
    );
    if !is_fatal {
        return 0;
    }
    let base = CRASH_CODE_BASE.load(Ordering::Acquire);
    let clen = CRASH_CODE_LEN.load(Ordering::Acquire);
    // Neo RX code has no Windows SEH handlers and no `.pdata` unwind tables, so
    // handle fatal hardware faults inside the Neo image here before RtlDispatchException
    // aborts on missing unwind info. Leave exceptions outside Neo code to normal SEH
    // (and `SetUnhandledExceptionFilter` if truly unhandled).
    if base != 0 && rec.address >= base && rec.address < base.saturating_add(clen) {
        return unsafe { stub_exception_filter(ep) };
    }
    0
}

#[cfg(windows)]
unsafe extern "system" fn stub_exception_filter(ep: *const WinExceptionPointers) -> i32 {
    if ep.is_null() {
        return 0;
    }
    let rec = unsafe { &*(*ep).record };
    if CRASH_IN_PROGRESS.swap(true, Ordering::AcqRel) {
        unsafe { ExitProcess(rec.code) };
    }
    let (reason, is_trap): (&[u8], bool) = match rec.code {
        0xC000_0005 => (b"access violation", false),
        0xC000_001D => (b"illegal instruction / trap", true),
        0xC000_0094 => (b"integer division by zero", false),
        0xC000_0095 => (b"integer overflow", false),
        0xC000_00FD => (b"stack overflow", false),
        0x8000_0003 => (b"breakpoint trap", true),
        _ => (b"unhandled exception", false),
    };
    let base = CRASH_CODE_BASE.load(Ordering::Acquire);
    let clen = CRASH_CODE_LEN.load(Ordering::Acquire);
    let mut buf = [0u8; 4096];
    let mut pos = 0usize;
    buf_push(&mut buf, &mut pos, b"neo runtime crash: ");
    buf_push(&mut buf, &mut pos, reason);
    buf_push(&mut buf, &mut pos, b" (0x");
    buf_push_hex(&mut buf, &mut pos, rec.code as u64);
    buf_push(&mut buf, &mut pos, b")");
    if rec.code == 0xC000_0005 && rec.num_params >= 2 {
        let rw: &[u8] = match rec.info[0] {
            0 => b" [read 0x",
            1 => b" [write 0x",
            8 => b" [exec 0x",
            _ => b" [addr 0x",
        };
        buf_push(&mut buf, &mut pos, rw);
        buf_push_hex(&mut buf, &mut pos, rec.info[1] as u64);
        buf_push(&mut buf, &mut pos, b"]");
    }
    let pc = rec.address;
    if base != 0 && pc >= base && pc < base.saturating_add(clen) {
        buf_push(&mut buf, &mut pos, b" in ");
        if !unsafe { format_sym(&mut buf, &mut pos, pc - base) } {
            buf_push(&mut buf, &mut pos, b"0x");
            buf_push_hex(&mut buf, &mut pos, (pc - base) as u64);
        }
    } else {
        buf_push(&mut buf, &mut pos, b" at 0x");
        buf_push_hex(&mut buf, &mut pos, pc as u64);
        buf_push(&mut buf, &mut pos, b" (outside Neo image)");
    }
    buf_push(&mut buf, &mut pos, b"\n");
    if is_trap {
        buf_push(
            &mut buf,
            &mut pos,
            b"  note: hit trap instruction (overflow, div-by-zero, bounds, or unreachable)\n",
        );
    }

    #[cfg(target_arch = "x86_64")]
    if !unsafe { (*ep).context.is_null() } && base != 0 && clen > 8 {
        // CONTEXT.Rsp is at byte offset 0x98 on Win64 x86_64.
        let rsp = unsafe { *(((*ep).context).add(0x98) as *const usize) };
        let mut mbi = std::mem::MaybeUninit::<WinMemBasicInfo>::zeroed();
        let q = unsafe {
            VirtualQuery(
                rsp as *const u8,
                mbi.as_mut_ptr(),
                std::mem::size_of::<WinMemBasicInfo>(),
            )
        };
        if q != 0 {
            let mbi = unsafe { mbi.assume_init() };
            let readable = mbi.state == 0x1000 && (mbi.protect & 0x66) != 0 && (mbi.protect & 0x100) == 0;
            if readable {
                let region_end = mbi.base_address.saturating_add(mbi.region_size);
                let scan_end = rsp.saturating_add(4096).min(region_end);
                let mut cur = (rsp + 7) & !7;
                let mut frames = 0u32;
                while cur + 8 <= scan_end && frames < 16 {
                    let cand = unsafe { *(cur as *const usize) };
                    cur += 8;
                    if cand >= base + 6 && cand < base + clen {
                        let b5 = unsafe { *((cand - 5) as *const u8) };
                        let b2 = unsafe { *((cand - 2) as *const u8) };
                        let b3 = unsafe { *((cand - 3) as *const u8) };
                        let b6 = unsafe { *((cand - 6) as *const u8) };
                        let looks_call = b5 == 0xE8 || b2 == 0xFF || b3 == 0xFF || b6 == 0xFF;
                        if looks_call {
                            buf_push(&mut buf, &mut pos, b"  #");
                            buf_push_dec(&mut buf, &mut pos, frames);
                            buf_push(&mut buf, &mut pos, b" ");
                            if !unsafe { format_sym(&mut buf, &mut pos, cand - base) } {
                                buf_push(&mut buf, &mut pos, b"0x");
                                buf_push_hex(&mut buf, &mut pos, (cand - base) as u64);
                            }
                            buf_push(&mut buf, &mut pos, b"\n");
                            frames += 1;
                        }
                    }
                }
            }
        }
    }

    unsafe {
        let stderr = GetStdHandle((-12i32) as u32);
        if !stderr.is_null() && stderr as isize != -1 {
            let mut written: u32 = 0;
            WriteFile(stderr, buf.as_ptr(), pos as u32, &mut written, std::ptr::null_mut());
        }
        let log_w = CRASH_LOG_W.load(Ordering::Acquire);
        if !log_w.is_null() {
            const GENERIC_WRITE: u32 = 0x4000_0000;
            const FILE_SHARE_READ: u32 = 1;
            const CREATE_ALWAYS: u32 = 2;
            const FILE_ATTRIBUTE_NORMAL: u32 = 0x80;
            let hf = CreateFileW(
                log_w,
                GENERIC_WRITE,
                FILE_SHARE_READ,
                std::ptr::null_mut(),
                CREATE_ALWAYS,
                FILE_ATTRIBUTE_NORMAL,
                std::ptr::null_mut(),
            );
            if !hf.is_null() && hf as isize != -1 {
                let mut written: u32 = 0;
                WriteFile(hf, buf.as_ptr(), pos as u32, &mut written, std::ptr::null_mut());
                CloseHandle(hf);
            }
        }
        let dmp_w = CRASH_DMP_W.load(Ordering::Acquire);
        if !dmp_w.is_null() {
            let dbg = LoadLibraryA(b"dbghelp.dll\0".as_ptr());
            if !dbg.is_null() {
                let sym = GetProcAddress(dbg, b"MiniDumpWriteDump\0".as_ptr());
                if !sym.is_null() {
                    type WriteDumpFn = unsafe extern "system" fn(
                        *mut std::ffi::c_void,
                        u32,
                        *mut std::ffi::c_void,
                        u32,
                        *const MiniDumpExceptionInfo,
                        *const std::ffi::c_void,
                        *const std::ffi::c_void,
                    ) -> i32;
                    let write_dump: WriteDumpFn = std::mem::transmute(sym);
                    let hf = CreateFileW(
                        dmp_w,
                        0x4000_0000,
                        1,
                        std::ptr::null_mut(),
                        2,
                        0x80,
                        std::ptr::null_mut(),
                    );
                    if !hf.is_null() && hf as isize != -1 {
                        let mei = MiniDumpExceptionInfo {
                            thread_id: GetCurrentThreadId(),
                            exception_pointers: ep,
                            client_pointers: 0,
                        };
                        let _ = write_dump(
                            GetCurrentProcess(),
                            GetCurrentProcessId(),
                            hf,
                            0, // MiniDumpNormal
                            &mei,
                            std::ptr::null(),
                            std::ptr::null(),
                        );
                        CloseHandle(hf);
                    }
                }
            }
        }
        ExitProcess(rec.code);
    }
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
    #[cfg(target_os = "macos")]
    fn sys_icache_invalidate(start: *const u8, len: usize);
    #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
    fn __clear_cache(start: *mut u8, end: *mut u8);
    fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
    fn open(path: *const core::ffi::c_char, flags: i32, ...) -> i32;
    fn close(fd: i32) -> i32;
    fn _exit(status: i32) -> !;
}

#[cfg(unix)]
unsafe extern "C" fn unix_sig_handler(sig: i32) {
    if CRASH_IN_PROGRESS.swap(true, Ordering::AcqRel) {
        unsafe { _exit(128 + sig) };
    }
    let reason: &[u8] = match sig {
        4 => b"SIGILL",
        5 => b"SIGTRAP",
        8 => b"SIGFPE",
        10 => b"SIGBUS",
        11 => b"SIGSEGV",
        _ => b"fatal signal",
    };
    let mut buf = [0u8; 512];
    let mut pos = 0usize;
    buf_push(&mut buf, &mut pos, b"neo runtime crash: ");
    buf_push(&mut buf, &mut pos, reason);
    buf_push(&mut buf, &mut pos, b"\n");
    unsafe {
        let _ = write(2, buf.as_ptr().cast(), pos);
        let p = CRASH_LOG_U.load(Ordering::Acquire);
        if !p.is_null() {
            let fd = open(p as *const core::ffi::c_char, 0x241, 0o644u32 as core::ffi::c_uint);
            if fd >= 0 {
                let _ = write(fd, buf.as_ptr().cast(), pos);
                let _ = close(fd);
            }
        }
        _exit(128 + sig);
    }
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
    if &footer[28..32] != MAGIC {
        eprintln!("neort_stub: no bundled Neo payload found");
        process::exit(1);
    }

    let payload_off = u64::from_le_bytes(footer[0..8].try_into().unwrap());
    let code_len = u32::from_le_bytes(footer[8..12].try_into().unwrap()) as usize;
    let entry_off = u32::from_le_bytes(footer[12..16].try_into().unwrap()) as usize;
    let import_count = u32::from_le_bytes(footer[16..20].try_into().unwrap()) as usize;
    let lib_count = u32::from_le_bytes(footer[20..24].try_into().unwrap()) as usize;
    let sym_count = u32::from_le_bytes(footer[24..28].try_into().unwrap()) as usize;
    let payload_end = file_len - FOOTER_SIZE as u64;
    if payload_off > payload_end
        || (payload_end - payload_off) < code_len as u64
        || entry_off >= code_len
    {
        eprintln!("neort_stub: corrupt payload header");
        process::exit(1);
    }

    let Some(code_aligned) = code_len.checked_add(7).map(|v| v & !7) else {
        eprintln!("neort_stub: payload size overflow");
        process::exit(1);
    };
    let Some(got_bytes) = import_count.checked_mul(8) else {
        eprintln!("neort_stub: import table size overflow");
        process::exit(1);
    };
    // Reserve space for optional lazy-PLT trampolines on Win64 + page-aligned RW GOT.
    #[cfg(all(windows, target_arch = "x86_64"))]
    let (rx_size, got_base_off, total_exec) = if lib_count > 0 {
        let Some(tramp_cap) = import_count
            .checked_mul(10)
            .and_then(|v| v.checked_add(COMMON_RESOLVER.len()))
        else {
            eprintln!("neort_stub: trampoline size overflow");
            process::exit(1);
        };
        let Some(rx) = code_aligned
            .checked_add(tramp_cap)
            .and_then(|v| v.checked_add(4095))
            .map(|v| (v & !4095).max(4096))
        else {
            eprintln!("neort_stub: executable size overflow");
            process::exit(1);
        };
        let Some(got_size) = got_bytes.checked_add(4095).map(|v| (v & !4095).max(4096)) else {
            eprintln!("neort_stub: GOT size overflow");
            process::exit(1);
        };
        let Some(total) = rx.checked_add(got_size) else {
            eprintln!("neort_stub: total allocation size overflow");
            process::exit(1);
        };
        (rx, rx, total)
    } else {
        let Some(tot) = code_aligned.checked_add(got_bytes).map(|v| v.max(4096)) else {
            eprintln!("neort_stub: executable size overflow");
            process::exit(1);
        };
        (tot, code_aligned, tot)
    };
    #[cfg(not(all(windows, target_arch = "x86_64")))]
    let (rx_size, got_base_off, total_exec) = {
        let Some(tot) = code_aligned.checked_add(got_bytes).map(|v| v.max(4096)) else {
            eprintln!("neort_stub: executable size overflow");
            process::exit(1);
        };
        (tot, code_aligned, tot)
    };
    #[cfg(not(windows))]
    let _ = rx_size;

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

    let imp_bytes_len = usize::try_from((payload_end - payload_off) - code_len as u64).unwrap_or_else(|_| {
        eprintln!("neort_stub: import table too large");
        process::exit(1);
    });
    let mut imp_bytes = vec![0u8; imp_bytes_len];
    file.read_exact(&mut imp_bytes).unwrap_or_else(|e| {
        eprintln!("neort_stub: failed to read import table: {e}");
        process::exit(1);
    });

    let mut pos = 0usize;
    let mut lib_paths = Vec::with_capacity(lib_count.min(imp_bytes.len() / 2));
    for _ in 0..lib_count {
        if imp_bytes.len() - pos < 2 {
            eprintln!("neort_stub: truncated loaded library table");
            process::exit(1);
        }
        let path_len = u16::from_le_bytes(imp_bytes[pos..pos + 2].try_into().unwrap()) as usize;
        pos += 2;
        if imp_bytes.len() - pos < path_len {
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
        if imp_bytes.len() - pos < 6 {
            eprintln!("neort_stub: truncated import table");
            process::exit(1);
        }
        let raw_off = u32::from_le_bytes(imp_bytes[pos..pos + 4].try_into().unwrap());
        let is_data_got = (raw_off & 0x8000_0000) != 0;
        let stub_off = (raw_off & 0x7FFF_FFFF) as usize;
        let name_len = u16::from_le_bytes(imp_bytes[pos + 4..pos + 6].try_into().unwrap()) as usize;
        pos += 6;
        if imp_bytes.len() - pos < name_len {
            eprintln!("neort_stub: truncated import name");
            process::exit(1);
        }
        #[cfg(target_arch = "x86_64")]
        let patch_len = if is_data_got { 4usize } else { 6usize };
        #[cfg(target_arch = "aarch64")]
        let patch_len = if is_data_got { 8usize } else { 12usize };
        #[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
        if stub_off.checked_add(patch_len).is_none_or(|end| end > code_len) {
            eprintln!("neort_stub: corrupt import patch offset");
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

    CRASH_CODE_BASE.store(mem as usize, Ordering::Release);
    CRASH_CODE_LEN.store(code_len, Ordering::Release);
    #[cfg(windows)]
    {
        if let Some(sym_bytes) = sym_count.checked_mul(std::mem::size_of::<SymEntry>()) {
            if sym_count > 0 && sym_bytes <= imp_bytes.len() - pos {
                let str_off = pos + sym_bytes;
                let str_len = imp_bytes.len() - str_off;
                let raw = Box::into_raw(imp_bytes.into_boxed_slice()) as *mut u8;
                CRASH_SYMS_PTR.store(unsafe { raw.add(pos) }, Ordering::Release);
                CRASH_SYMS_LEN.store(sym_count, Ordering::Release);
                CRASH_STRS_PTR.store(unsafe { raw.add(str_off) }, Ordering::Release);
                CRASH_STRS_LEN.store(str_len, Ordering::Release);
            }
        }
    }
    #[cfg(not(windows))]
    let _ = sym_count;

    let stem = exe_path
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("neo");
    let log_path = exe_path.with_file_name(format!("{stem}_crash.log"));
    #[cfg(windows)]
    {
        use std::os::windows::ffi::OsStrExt;
        let mut lw: Vec<u16> = log_path.as_os_str().encode_wide().collect();
        lw.push(0);
        CRASH_LOG_W.store(Box::into_raw(lw.into_boxed_slice()) as *mut u16, Ordering::Release);
        if std::env::var("NEO_CRASH_DUMP").is_ok_and(|v| v == "1") {
            let dmp_path = exe_path.with_file_name(format!("{stem}_crash.dmp"));
            let mut dw: Vec<u16> = dmp_path.as_os_str().encode_wide().collect();
            dw.push(0);
            CRASH_DMP_W.store(Box::into_raw(dw.into_boxed_slice()) as *mut u16, Ordering::Release);
        }
        unsafe {
            let mut guarantee: u32 = 16384;
            SetThreadStackGuarantee(&mut guarantee);
            AddVectoredExceptionHandler(0, stub_veh_handler);
            SetUnhandledExceptionFilter(stub_exception_filter);
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        let mut lu = log_path.as_os_str().as_bytes().to_vec();
        lu.push(0);
        CRASH_LOG_U.store(Box::into_raw(lu.into_boxed_slice()) as *mut u8, Ordering::Release);
        unsafe extern "C" {
            fn signal(sig: i32, handler: unsafe extern "C" fn(i32)) -> usize;
        }
        for sig in [4, 5, 8, 10, 11] {
            unsafe { signal(sig, unix_sig_handler) };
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
        unsafe { FlushInstructionCache(GetCurrentProcess(), mem, rx_size) };
    }

    #[cfg(unix)]
    {
        const PROT_RX: i32 = 0x1 | 0x4;
        if unsafe { mprotect(mem, total_exec, PROT_RX) } != 0 {
            eprintln!("neort_stub: mprotect RX failed");
            process::exit(1);
        }
        #[cfg(target_os = "macos")]
        unsafe {
            sys_icache_invalidate(mem, total_exec);
        }
        #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
        unsafe {
            __clear_cache(mem, mem.add(total_exec));
        }
    }

    let entry: extern "C" fn() -> i32 = unsafe { std::mem::transmute(mem.add(entry_off)) };
    let code = entry();
    process::exit(code);
}
