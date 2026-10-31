use std::ffi::c_void;

#[cfg(windows)]
unsafe extern "system" {
    fn VirtualAlloc(
        lpAddress: *mut c_void,
        dwSize: usize,
        flAllocationType: u32,
        flProtect: u32,
    ) -> *mut c_void;

    fn VirtualFree(
        lpAddress: *mut c_void,
        dwSize: usize,
        dwFreeType: u32,
    ) -> i32;
}

#[cfg(windows)]
const MEM_COMMIT: u32 = 0x1000;
#[cfg(windows)]
const MEM_RESERVE: u32 = 0x2000;
#[cfg(windows)]
const MEM_RELEASE: u32 = 0x8000;
#[cfg(windows)]
const PAGE_EXECUTE_READWRITE: u32 = 0x40;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn mmap(
        addr: *mut c_void,
        len: usize,
        prot: i32,
        flags: i32,
        fd: i32,
        offset: i64,
    ) -> *mut c_void;

    fn munmap(addr: *mut c_void, len: usize) -> i32;

    fn pthread_jit_write_protect_np(enabled: i32);

    fn sys_icache_invalidate(start: *mut c_void, len: usize);
}

#[cfg(target_os = "macos")]
const PROT_READ: i32 = 0x01;
#[cfg(target_os = "macos")]
const PROT_WRITE: i32 = 0x02;
#[cfg(target_os = "macos")]
const PROT_EXEC: i32 = 0x04;
#[cfg(target_os = "macos")]
const MAP_PRIVATE: i32 = 0x0002;
#[cfg(target_os = "macos")]
const MAP_ANON: i32 = 0x1000;
#[cfg(target_os = "macos")]
const MAP_JIT: i32 = 0x0800;
#[cfg(target_os = "macos")]
const MAP_FAILED: *mut c_void = !0 as *mut c_void;

pub struct JitEngine {
    pub exec_mem: *mut c_void,
    pub size: usize,
}

impl JitEngine {
    pub fn allocate(min_size: usize) -> Option<Self> {
        if min_size == 0 {
            return None;
        }

        #[cfg(windows)]
        let page_size = 4096;
        #[cfg(target_os = "macos")]
        let page_size = 16384;
        #[cfg(not(any(windows, target_os = "macos")))]
        let page_size = 4096;

        let size = (min_size + page_size - 1) & !(page_size - 1);

        #[cfg(windows)]
        let exec_mem = unsafe {
            VirtualAlloc(
                std::ptr::null_mut(),
                size,
                MEM_COMMIT | MEM_RESERVE,
                PAGE_EXECUTE_READWRITE,
            )
        };

        #[cfg(target_os = "macos")]
        let exec_mem = unsafe {
            let ptr = mmap(
                std::ptr::null_mut(),
                size,
                PROT_READ | PROT_WRITE | PROT_EXEC,
                MAP_PRIVATE | MAP_ANON | MAP_JIT,
                -1,
                0,
            );
            if ptr == MAP_FAILED {
                std::ptr::null_mut()
            } else {
                ptr
            }
        };

        #[cfg(not(any(windows, target_os = "macos")))]
        let exec_mem: *mut c_void = std::ptr::null_mut();

        if exec_mem.is_null() {
            return None;
        }

        Some(Self { exec_mem, size })
    }

    #[inline(always)]
    pub fn write_ptr(&self) -> *mut u8 {
        self.exec_mem as *mut u8
    }

    #[inline(always)]
    pub fn begin_write(&self) {
        #[cfg(target_os = "macos")]
        unsafe {
            pthread_jit_write_protect_np(0);
        }
    }

    #[inline(always)]
    pub fn end_write_and_protect(&self, code_len: usize) {
        #[cfg(target_os = "macos")]
        unsafe {
            pthread_jit_write_protect_np(1);
            sys_icache_invalidate(self.exec_mem, code_len);
        }
        #[cfg(not(target_os = "macos"))]
        let _ = code_len;
    }

    pub fn new(code: &[u8]) -> Option<Self> {
        let jit = Self::allocate(code.len())?;
        jit.begin_write();
        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), jit.write_ptr(), code.len());
        }
        jit.end_write_and_protect(code.len());
        Some(jit)
    }

    pub fn exec_fn(&self) -> i64 {
        unsafe {
            let func: extern "C" fn() -> i64 = std::mem::transmute(self.exec_mem);
            func()
        }
    }

    pub fn exec_at_offset(&self, offset: usize) -> i64 {
        assert!(offset < self.size, "Execution offset {} exceeds JIT memory size {}", offset, self.size);
        unsafe {
            let ptr = (self.exec_mem as *const u8).add(offset);
            let func: extern "C" fn() -> i64 = std::mem::transmute(ptr);
            func()
        }
    }
}

impl Drop for JitEngine {
    fn drop(&mut self) {
        if !self.exec_mem.is_null() {
            unsafe {
                #[cfg(windows)]
                {
                    VirtualFree(self.exec_mem, 0, MEM_RELEASE);
                }
                #[cfg(target_os = "macos")]
                {
                    munmap(self.exec_mem, self.size);
                }
            }
        }
    }
}
