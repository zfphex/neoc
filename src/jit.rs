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

const MEM_COMMIT: u32 = 0x1000;
const MEM_RESERVE: u32 = 0x2000;
const MEM_RELEASE: u32 = 0x8000;
const PAGE_EXECUTE_READWRITE: u32 = 0x40;

pub struct JitEngine {
    pub exec_mem: *mut c_void,
    pub size: usize,
}

impl JitEngine {
    pub fn new(code: &[u8]) -> Option<Self> {
        let size = (code.len() + 4095) & !4095;
        let exec_mem = unsafe {
            #[cfg(windows)]
            {
                VirtualAlloc(
                    std::ptr::null_mut(),
                    size,
                    MEM_COMMIT | MEM_RESERVE,
                    PAGE_EXECUTE_READWRITE,
                )
            }
            #[cfg(not(windows))]
            {
                std::ptr::null_mut()
            }
        };

        if exec_mem.is_null() {
            return None;
        }

        unsafe {
            std::ptr::copy_nonoverlapping(code.as_ptr(), exec_mem as *mut u8, code.len());
        }

        Some(Self { exec_mem, size })
    }

    pub fn exec_fn(&self) -> i64 {
        unsafe {
            let func: extern "C" fn() -> i64 = std::mem::transmute(self.exec_mem);
            func()
        }
    }

    pub fn exec_at_offset(&self, offset: usize) -> i64 {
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
            }
        }
    }
}
