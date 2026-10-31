use std::fs::File;
use std::path::Path;
use std::io;

#[cfg(unix)]
use std::ffi::c_void;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;

#[cfg(unix)]
const PROT_READ: i32 = 0x01;
#[cfg(unix)]
const MAP_SHARED: i32 = 0x0001;
#[cfg(unix)]
const MAP_FAILED: *mut c_void = !0 as *mut c_void;
#[cfg(unix)]
#[allow(dead_code)]
const MADV_SEQUENTIAL: i32 = 2;
#[cfg(unix)]
#[allow(dead_code)]
const MADV_WILLNEED: i32 = 3;

#[cfg(unix)]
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

    fn madvise(addr: *mut c_void, len: usize, advice: i32) -> i32;
}

pub struct MmapFile {
    #[cfg(unix)]
    ptr: *mut c_void,
    #[cfg(unix)]
    len: usize,
    #[cfg(not(unix))]
    data: String,
}

impl MmapFile {
    pub fn open(path: &Path) -> io::Result<Self> {
        let file = File::open(path)?;
        let metadata = file.metadata()?;
        let len = metadata.len() as usize;

        if len == 0 {
            #[cfg(unix)]
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            });
            #[cfg(not(unix))]
            return Ok(Self {
                data: String::new(),
            });
        }

        #[cfg(unix)]
        {
            let ptr = unsafe {
                mmap(
                    std::ptr::null_mut(),
                    len,
                    PROT_READ,
                    MAP_SHARED,
                    file.as_raw_fd(),
                    0,
                )
            };

            if ptr == MAP_FAILED {
                return Err(std::io::Error::last_os_error());
            }

            unsafe {
                madvise(ptr, len, MADV_SEQUENTIAL);
            }

            Ok(Self { ptr, len })
        }

        #[cfg(not(unix))]
        {
            let data = std::fs::read_to_string(path)?;
            Ok(Self { data })
        }
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        #[cfg(unix)]
        {
            if self.len == 0 || self.ptr.is_null() {
                &[]
            } else {
                unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
            }
        }
        #[cfg(not(unix))]
        {
            self.data.as_bytes()
        }
    }

    #[inline(always)]
    pub fn as_str(&self) -> Result<&str, std::str::Utf8Error> {
        std::str::from_utf8(self.as_slice())
    }

    /// Returns the contents as a `&str` without eagerly scanning and validating UTF-8.
    ///
    /// # Safety
    /// The caller assumes responsibility that bytes are valid UTF-8 or that invalid bytes
    /// will be caught by the lexer/scanner.
    #[inline(always)]
    pub unsafe fn as_str_unchecked(&self) -> &str {
        #[cfg(unix)]
        {
            if self.len == 0 || self.ptr.is_null() {
                ""
            } else {
                unsafe { std::str::from_utf8_unchecked(self.as_slice()) }
            }
        }
        #[cfg(not(unix))]
        {
            &self.data
        }
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        #[cfg(unix)]
        {
            self.len
        }
        #[cfg(not(unix))]
        {
            self.data.len()
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

impl Drop for MmapFile {
    fn drop(&mut self) {
        #[cfg(unix)]
        {
            if !self.ptr.is_null() && self.ptr != MAP_FAILED && self.len > 0 {
                unsafe {
                    munmap(self.ptr, self.len);
                }
            }
        }
    }
}
