#[cfg(unix)]
use std::ffi::c_void;
#[cfg(unix)]
use std::fs::File;
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(unix)]
use std::path::Path;
#[cfg(unix)]
use std::time::Instant;

#[cfg(unix)]
const PROT_READ: i32 = 0x01;
#[cfg(unix)]
const MAP_PRIVATE: i32 = 0x0002;
#[cfg(unix)]
const MAP_SHARED: i32 = 0x0001;
#[cfg(unix)]
const MAP_FAILED: *mut c_void = !0 as *mut c_void;

#[cfg(unix)]
const MADV_SEQUENTIAL: i32 = 2;
#[cfg(unix)]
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

#[cfg(unix)]
pub struct MmapSlice {
    ptr: *mut c_void,
    len: usize,
}

#[cfg(unix)]
impl MmapSlice {
    pub fn new(file: &File, flags: i32, advice: Option<i32>) -> Result<Self, String> {
        let meta = file.metadata().map_err(|e| e.to_string())?;
        let len = meta.len() as usize;
        if len == 0 {
            return Err("Empty file".into());
        }

        let ptr = unsafe {
            mmap(
                std::ptr::null_mut(),
                len,
                PROT_READ,
                flags,
                file.as_raw_fd(),
                0,
            )
        };

        if ptr == MAP_FAILED {
            return Err("mmap failed".into());
        }

        if let Some(adv) = advice {
            unsafe {
                madvise(ptr, len, adv);
            }
        }

        Ok(Self { ptr, len })
    }

    #[inline(always)]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    #[inline(always)]
    pub fn as_str(&self) -> Result<&str, std::str::Utf8Error> {
        std::str::from_utf8(self.as_slice())
    }
}

#[cfg(unix)]
impl Drop for MmapSlice {
    fn drop(&mut self) {
        if self.ptr != MAP_FAILED && self.len > 0 {
            unsafe {
                munmap(self.ptr, self.len);
            }
        }
    }
}

#[cfg(unix)]
#[inline(never)]
fn touch_pages(bytes: &[u8]) -> u64 {
    let mut sum = 0u64;
    let page_size = 4096;
    let mut i = 0;
    while i < bytes.len() {
        sum = sum.wrapping_add(std::hint::black_box(bytes[i]) as u64);
        i += page_size;
    }
    std::hint::black_box(sum)
}

#[cfg(unix)]
#[inline(never)]
fn scan_full_buffer(bytes: &[u8]) -> u64 {
    let mut sum = 0u64;
    for &b in bytes {
        sum = sum.wrapping_add(std::hint::black_box(b) as u64);
    }
    std::hint::black_box(sum)
}

#[cfg(unix)]
fn main() {
    let path = Path::new("benchmark_codebase/benchmark_2m.neo");
    if !path.exists() {
        eprintln!("File not found: {}", path.display());
        return;
    }
    let file_size = std::fs::metadata(path).unwrap().len() as f64 / (1024.0 * 1024.0);

    println!("================================================================================");
    println!("I/O BENCHMARK: fs::read_to_string vs mmap vs madvise");
    println!("File: {} ({:.2} MB)", path.display(), file_size);
    println!("OS: Apple Silicon macOS (Unified Page Cache)");
    println!("================================================================================\n");

    let iters = 10;

    let mut t_read_to_string = Vec::new();
    let mut t_read_and_scan = Vec::new();
    for _ in 0..iters {
        let t0 = Instant::now();
        let s = std::fs::read_to_string(path).unwrap();
        let el_read = t0.elapsed();
        t_read_to_string.push(el_read);

        let t1 = Instant::now();
        let _ = scan_full_buffer(s.as_bytes());
        t_read_and_scan.push(t1.elapsed());
    }

    let mut t_mmap_shared = Vec::new();
    let mut t_mmap_shared_touch = Vec::new();
    let mut t_mmap_shared_scan = Vec::new();
    for _ in 0..iters {
        let file = File::open(path).unwrap();
        let t0 = Instant::now();
        let m = MmapSlice::new(&file, MAP_SHARED, None).unwrap();
        let el_map = t0.elapsed();
        t_mmap_shared.push(el_map);

        let t1 = Instant::now();
        let _ = touch_pages(m.as_slice());
        t_mmap_shared_touch.push(t1.elapsed());

        let t2 = Instant::now();
        let _ = scan_full_buffer(m.as_slice());
        t_mmap_shared_scan.push(t2.elapsed());
    }

    let mut t_mmap_willneed = Vec::new();
    let mut t_mmap_willneed_touch = Vec::new();
    let mut t_mmap_willneed_scan = Vec::new();
    for _ in 0..iters {
        let file = File::open(path).unwrap();
        let t0 = Instant::now();
        let m = MmapSlice::new(&file, MAP_SHARED, Some(MADV_WILLNEED)).unwrap();
        let el_map = t0.elapsed();
        t_mmap_willneed.push(el_map);

        let t1 = Instant::now();
        let _ = touch_pages(m.as_slice());
        t_mmap_willneed_touch.push(t1.elapsed());

        let t2 = Instant::now();
        let _ = scan_full_buffer(m.as_slice());
        t_mmap_willneed_scan.push(t2.elapsed());
    }

    let mut t_mmap_seq = Vec::new();
    let mut t_mmap_seq_touch = Vec::new();
    let mut t_mmap_seq_scan = Vec::new();
    for _ in 0..iters {
        let file = File::open(path).unwrap();
        let t0 = Instant::now();
        let m = MmapSlice::new(&file, MAP_SHARED, Some(MADV_SEQUENTIAL)).unwrap();
        let el_map = t0.elapsed();
        t_mmap_seq.push(el_map);

        let t1 = Instant::now();
        let _ = touch_pages(m.as_slice());
        t_mmap_seq_touch.push(t1.elapsed());

        let t2 = Instant::now();
        let _ = scan_full_buffer(m.as_slice());
        t_mmap_seq_scan.push(t2.elapsed());
    }

    let mut t_mmap_priv_willneed = Vec::new();
    let mut t_mmap_priv_scan = Vec::new();
    for _ in 0..iters {
        let file = File::open(path).unwrap();
        let t0 = Instant::now();
        let m = MmapSlice::new(&file, MAP_PRIVATE, Some(MADV_WILLNEED)).unwrap();
        let el_map = t0.elapsed();
        t_mmap_priv_willneed.push(el_map);

        let t1 = Instant::now();
        let _ = scan_full_buffer(m.as_slice());
        t_mmap_priv_scan.push(t1.elapsed());
    }

    fn avg(v: &[std::time::Duration]) -> f64 {
        v.iter().map(|d| d.as_secs_f64() * 1000.0).sum::<f64>() / v.len() as f64
    }
    fn min(v: &[std::time::Duration]) -> f64 {
        v.iter().map(|d| d.as_secs_f64() * 1000.0).fold(f64::INFINITY, f64::min)
    }

    println!("METHOD                                       MAP / READ TIME       FULL SCAN TIME (Read + Lex simulation)");
    println!("---------------------------------------------------------------------------------------------------------");
    println!("1. fs::read_to_string:                       min: {:6.2} ms (avg {:6.2} ms) | scan: {:6.2} ms",
        min(&t_read_to_string), avg(&t_read_to_string), avg(&t_read_and_scan));
    println!("2. mmap (MAP_SHARED, no madvise):            min: {:6.3} ms (avg {:6.3} ms) | scan: {:6.2} ms (page touch: {:.3} ms)",
        min(&t_mmap_shared), avg(&t_mmap_shared), avg(&t_mmap_shared_scan), avg(&t_mmap_shared_touch));
    println!("3. mmap (MAP_SHARED + MADV_WILLNEED):        min: {:6.3} ms (avg {:6.3} ms) | scan: {:6.2} ms (page touch: {:.3} ms)",
        min(&t_mmap_willneed), avg(&t_mmap_willneed), avg(&t_mmap_willneed_scan), avg(&t_mmap_willneed_touch));
    println!("4. mmap (MAP_SHARED + MADV_SEQUENTIAL):      min: {:6.3} ms (avg {:6.3} ms) | scan: {:6.2} ms (page touch: {:.3} ms)",
        min(&t_mmap_seq), avg(&t_mmap_seq), avg(&t_mmap_seq_scan), avg(&t_mmap_seq_touch));
    println!("5. mmap (MAP_PRIVATE + MADV_WILLNEED):       min: {:6.3} ms (avg {:6.3} ms) | scan: {:6.2} ms",
        min(&t_mmap_priv_willneed), avg(&t_mmap_priv_willneed), avg(&t_mmap_priv_scan));
    println!("---------------------------------------------------------------------------------------------------------");
    println!("\nUTF-8 VALIDATION OVERHEAD INVESTIGATION (50.09 MB):");
    println!("---------------------------------------------------------------------------------------------------------");
    let mut t_file_open_mmap = Vec::new();
    let mut t_utf8_valid = Vec::new();
    let mut t_utf8_unchecked = Vec::new();
    for _ in 0..iters {
        let t0 = Instant::now();
        let m = neolang::mmap::MmapFile::open(path).unwrap();
        t_file_open_mmap.push(t0.elapsed());

        let t1 = Instant::now();
        let _ = std::str::from_utf8(m.as_slice()).unwrap();
        t_utf8_valid.push(t1.elapsed());

        let t2 = Instant::now();
        let _ = unsafe { std::str::from_utf8_unchecked(m.as_slice()) };
        t_utf8_unchecked.push(t2.elapsed());
    }
    println!("A. MmapFile::open (File::open + fstat + mmap + madvise): min: {:6.4} ms (avg {:6.4} ms)",
        min(&t_file_open_mmap), avg(&t_file_open_mmap));
    println!("B. std::str::from_utf8 (Scans all 52.5 million bytes):   min: {:6.4} ms (avg {:6.4} ms)",
        min(&t_utf8_valid), avg(&t_utf8_valid));
    println!("C. from_utf8_unchecked (Direct pointer cast, zero scan):  min: {:6.4} ms (avg {:6.4} ms)",
        min(&t_utf8_unchecked), avg(&t_utf8_unchecked));
}

#[cfg(not(unix))]
fn main() {
    println!("I/O benchmark requires unix mmap");
}
