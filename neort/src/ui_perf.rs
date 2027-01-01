//! Opt-in Realtime UI Performance Telemetry (`neort::ui_perf`).
//!
//! Disabled by default (zero startup/per-frame overhead when no `NEO_UI_PERF*` env vars are set).
//! When enabled, measures low-overhead, hardware-backed metrics:
//! - Active frame duration (avg / p50 / p95 / p99 in µs) & FPS
//! - Retired CPU instructions per frame (`ins/f`) & CPU cycles per frame (`cyc/f`)
//! - Process CPU usage % (100% = 1 full core)
//! - GPU utilization % (macOS IOKit `IOAccelerator` device-wide / Windows PDH `GPU Engine` per-PID)
//! - Process power draw in milliwatts (`mW`, macOS `rusage_info_v6` `ri_energy_nj`)
//! - Physical memory footprint (`MB`)
//!
//! Environment variables:
//! - `NEO_UI_PERF=1|stdout|stderr|<path>`: structured JSONL telemetry + end-of-session summary
//! - `NEO_UI_PERF_TITLE=1`: live titlebar HUD (throttled to `NEO_UI_PERF_INTERVAL_MS`, default 500ms)
//! - `NEO_UI_PERF_FRAMES=<N>`: exit after `N` frames
//! - `NEO_UI_PERF_STRESS=1`: disable idle sleep and force full redraws every frame
//! - `NEO_UI_PERF_BACKEND=cpu|gpu`: force CPU or GPU rendering backend

#![allow(unsafe_code)]

use std::fmt::Write as _;
use std::fs::OpenOptions;
use std::io::Write as _;
use std::time::{Duration, Instant};

const MAX_SAMPLES: usize = 16_384;

#[derive(Clone, Copy, Debug, Default)]
struct WindowStats {
    sample_seq: u64,
    window_frames: u32,
    backend: i32, // 0 = IDLE, 1 = CPU, 2 = GPU
    fps: f64,
    frame_us: f64,
    p95_frame_us: f64,
    gpu_submit_us: f64,
    cpu_pct: f64,
    gpu_pct: f64,       // -1.0 if unavailable
    ins_per_frame: f64, // 0.0 if unavailable
    cyc_per_frame: f64, // 0.0 if unavailable
    power_mw: f64,      // -1.0 if unavailable
    mem_mb: f64,
    dirty_tiles_avg: f64,
}

#[derive(Clone, Copy, Debug, Default)]
struct RawSample {
    cpu_ns: u64,
    instructions: u64,
    cycles: u64,
    energy_nj: Option<u64>,
    mem_bytes: u64,
    gpu_pct: Option<f64>,
}

// ============================================================================
// Platform Hardware Telemetry Backends
// ============================================================================

#[cfg(target_os = "macos")]
mod platform {
    use super::RawSample;
    use std::ffi::{c_char, c_int, c_void};
    use std::ptr::null;
    use std::sync::OnceLock;

    const RUSAGE_INFO_V6: c_int = 6;
    const RTLD_LAZY: c_int = 0x1;
    const KCF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;
    const KCF_NUMBER_SINT64_TYPE: isize = 4;

    #[repr(C)]
    #[derive(Clone, Copy)]
    struct MachTimebaseInfo {
        numer: u32,
        denom: u32,
    }

    #[repr(C)]
    struct RusageInfoV6 {
        ri_uuid: [u8; 16],
        ri_user_time: u64,
        ri_system_time: u64,
        ri_pkg_idle_wkups: u64,
        ri_interrupt_wkups: u64,
        ri_pageins: u64,
        ri_wired_size: u64,
        ri_resident_size: u64,
        ri_phys_footprint: u64,
        ri_proc_start_abstime: u64,
        ri_proc_exit_abstime: u64,
        ri_child_user_time: u64,
        ri_child_system_time: u64,
        ri_child_pkg_idle_wkups: u64,
        ri_child_interrupt_wkups: u64,
        ri_child_pageins: u64,
        ri_child_elapsed_abstime: u64,
        ri_diskio_bytesread: u64,
        ri_diskio_byteswritten: u64,
        ri_cpu_time_qos_default: u64,
        ri_cpu_time_qos_maintenance: u64,
        ri_cpu_time_qos_background: u64,
        ri_cpu_time_qos_utility: u64,
        ri_cpu_time_qos_legacy: u64,
        ri_cpu_time_qos_user_initiated: u64,
        ri_cpu_time_qos_user_interactive: u64,
        ri_billed_system_time: u64,
        ri_serviced_system_time: u64,
        ri_logical_writes: u64,
        ri_lifetime_max_phys_footprint: u64,
        ri_instructions: u64,
        ri_cycles: u64,
        ri_billed_energy: u64,
        ri_serviced_energy: u64,
        ri_interval_max_phys_footprint: u64,
        ri_runnable_time: u64,
        ri_flags: u64,
        ri_user_ptime: u64,
        ri_system_ptime: u64,
        ri_pinstructions: u64,
        ri_pcycles: u64,
        ri_energy_nj: u64,
        ri_penergy_nj: u64,
        ri_secure_time_in_system: u64,
        ri_secure_ptime_in_system: u64,
        ri_neural_footprint: u64,
        ri_lifetime_max_neural_footprint: u64,
        ri_interval_max_neural_footprint: u64,
        ri_conclave_footprint: u64,
        ri_page_wait_time_mach: u64,
        ri_page_cache_hits: u64,
        ri_reserved: [u64; 6],
    }

    unsafe extern "C" {
        fn getpid() -> c_int;
        fn proc_pid_rusage(pid: c_int, flavor: c_int, buffer: *mut c_void) -> c_int;
        fn mach_timebase_info(info: *mut MachTimebaseInfo) -> c_int;
        fn dlopen(path: *const c_char, mode: c_int) -> *mut c_void;
        fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
    }

    struct IoKitFns {
        io_service_matching: unsafe extern "C" fn(*const c_char) -> *mut c_void,
        io_service_get_matching_services: unsafe extern "C" fn(u32, *mut c_void, *mut u32) -> i32,
        io_iterator_next: unsafe extern "C" fn(u32) -> u32,
        io_registry_entry_create_cf_property:
            unsafe extern "C" fn(u32, *const c_void, *const c_void, u32) -> *mut c_void,
        io_object_release: unsafe extern "C" fn(u32) -> i32,
        cf_dictionary_get_value: unsafe extern "C" fn(*const c_void, *const c_void) -> *const c_void,
        cf_number_get_value: unsafe extern "C" fn(*const c_void, isize, *mut c_void) -> u8,
        cf_release: unsafe extern "C" fn(*const c_void),
        key_perf_stats: usize,
        key_dev_util: usize,
    }

    static IOKIT: OnceLock<Option<IoKitFns>> = OnceLock::new();
    static TIMEBASE: OnceLock<MachTimebaseInfo> = OnceLock::new();

    fn get_timebase() -> MachTimebaseInfo {
        *TIMEBASE.get_or_init(|| {
            let mut tb = MachTimebaseInfo { numer: 1, denom: 1 };
            unsafe {
                let _ = mach_timebase_info(&mut tb);
            }
            if tb.denom == 0 {
                tb.denom = 1;
            }
            tb
        })
    }

    fn get_iokit() -> Option<&'static IoKitFns> {
        IOKIT
            .get_or_init(|| unsafe {
                let io = dlopen(
                    b"/System/Library/Frameworks/IOKit.framework/IOKit\0".as_ptr() as *const c_char,
                    RTLD_LAZY,
                );
                let cf = dlopen(
                    b"/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation\0".as_ptr()
                        as *const c_char,
                    RTLD_LAZY,
                );
                if io.is_null() || cf.is_null() {
                    return None;
                }
                macro_rules! load_sym {
                    ($lib:expr, $name:literal, $ty:ty) => {{
                        let p = dlsym($lib, concat!($name, "\0").as_ptr() as *const c_char);
                        if p.is_null() {
                            return None;
                        }
                        std::mem::transmute::<*mut c_void, $ty>(p)
                    }};
                }
                let cf_string_create = load_sym!(
                    cf,
                    "CFStringCreateWithCString",
                    unsafe extern "C" fn(*const c_void, *const c_char, u32) -> *const c_void
                );
                let key_perf_stats = cf_string_create(
                    null(),
                    b"PerformanceStatistics\0".as_ptr() as *const c_char,
                    KCF_STRING_ENCODING_UTF8,
                ) as usize;
                let key_dev_util = cf_string_create(
                    null(),
                    b"Device Utilization %\0".as_ptr() as *const c_char,
                    KCF_STRING_ENCODING_UTF8,
                ) as usize;
                if key_perf_stats == 0 || key_dev_util == 0 {
                    return None;
                }
                Some(IoKitFns {
                    io_service_matching: load_sym!(
                        io,
                        "IOServiceMatching",
                        unsafe extern "C" fn(*const c_char) -> *mut c_void
                    ),
                    io_service_get_matching_services: load_sym!(
                        io,
                        "IOServiceGetMatchingServices",
                        unsafe extern "C" fn(u32, *mut c_void, *mut u32) -> i32
                    ),
                    io_iterator_next: load_sym!(
                        io,
                        "IOIteratorNext",
                        unsafe extern "C" fn(u32) -> u32
                    ),
                    io_registry_entry_create_cf_property: load_sym!(
                        io,
                        "IORegistryEntryCreateCFProperty",
                        unsafe extern "C" fn(u32, *const c_void, *const c_void, u32) -> *mut c_void
                    ),
                    io_object_release: load_sym!(
                        io,
                        "IOObjectRelease",
                        unsafe extern "C" fn(u32) -> i32
                    ),
                    cf_dictionary_get_value: load_sym!(
                        cf,
                        "CFDictionaryGetValue",
                        unsafe extern "C" fn(*const c_void, *const c_void) -> *const c_void
                    ),
                    cf_number_get_value: load_sym!(
                        cf,
                        "CFNumberGetValue",
                        unsafe extern "C" fn(*const c_void, isize, *mut c_void) -> u8
                    ),
                    cf_release: load_sym!(cf, "CFRelease", unsafe extern "C" fn(*const c_void)),
                    key_perf_stats,
                    key_dev_util,
                })
            })
            .as_ref()
    }

    fn discover_accelerators() -> Vec<u32> {
        let Some(fns) = get_iokit() else {
            return Vec::new();
        };
        let mut services = Vec::new();
        unsafe {
            let matching = (fns.io_service_matching)(b"IOAccelerator\0".as_ptr() as *const c_char);
            if matching.is_null() {
                return services;
            }
            let mut iter: u32 = 0;
            if (fns.io_service_get_matching_services)(0, matching, &mut iter) != 0 {
                return services;
            }
            loop {
                let svc = (fns.io_iterator_next)(iter);
                if svc == 0 {
                    break;
                }
                services.push(svc);
            }
            (fns.io_object_release)(iter);
        }
        services
    }

    pub struct Collector {
        pid: c_int,
        accel_services: Vec<u32>,
    }

    impl Collector {
        pub fn new() -> Self {
            Self {
                pid: unsafe { getpid() },
                accel_services: discover_accelerators(),
            }
        }

        fn read_gpu_utilization(&self) -> Option<f64> {
            if self.accel_services.is_empty() {
                return None;
            }
            let fns = get_iokit()?;
            let mut best: Option<f64> = None;
            unsafe {
                for &svc in &self.accel_services {
                    let dict = (fns.io_registry_entry_create_cf_property)(
                        svc,
                        fns.key_perf_stats as *const c_void,
                        null(),
                        0,
                    );
                    if !dict.is_null() {
                        let num =
                            (fns.cf_dictionary_get_value)(dict, fns.key_dev_util as *const c_void);
                        if !num.is_null() {
                            let mut val: i64 = 0;
                            if (fns.cf_number_get_value)(
                                num,
                                KCF_NUMBER_SINT64_TYPE,
                                &mut val as *mut i64 as *mut c_void,
                            ) != 0
                            {
                                let pct = (val as f64).clamp(0.0, 100.0);
                                best = Some(best.map_or(pct, |prev| prev.max(pct)));
                            }
                        }
                        (fns.cf_release)(dict);
                    }
                }
            }
            best
        }

        pub fn sample(&mut self) -> RawSample {
            let mut out = RawSample::default();
            unsafe {
                let mut ru: RusageInfoV6 = std::mem::zeroed();
                if proc_pid_rusage(
                    self.pid,
                    RUSAGE_INFO_V6,
                    &mut ru as *mut RusageInfoV6 as *mut c_void,
                ) == 0
                {
                    let tb = get_timebase();
                    let ticks = ru.ri_user_time.saturating_add(ru.ri_system_time);
                    out.cpu_ns = ((ticks as u128 * tb.numer as u128) / tb.denom as u128) as u64;
                    out.instructions = ru.ri_instructions;
                    out.cycles = ru.ri_cycles;
                    let energy =
                        if ru.ri_energy_nj > 0 { ru.ri_energy_nj } else { ru.ri_billed_energy };
                    out.energy_nj = Some(energy);
                    out.mem_bytes = ru.ri_phys_footprint;
                }
            }
            out.gpu_pct = self.read_gpu_utilization();
            out
        }
    }

    impl Drop for Collector {
        fn drop(&mut self) {
            if let Some(fns) = get_iokit() {
                unsafe {
                    for &svc in &self.accel_services {
                        (fns.io_object_release)(svc);
                    }
                }
            }
        }
    }
}

#[cfg(target_os = "windows")]
mod platform {
    use super::RawSample;
    use std::ffi::c_void;
    use std::ptr::{null, null_mut};

    const PDH_FMT_DOUBLE: u32 = 0x0000_0200;
    const PDH_MORE_DATA: u32 = 0x8000_07D2;

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct FileTime {
        low: u32,
        high: u32,
    }

    #[repr(C)]
    #[derive(Clone, Copy, Default)]
    struct ProcessMemoryCounters {
        cb: u32,
        page_fault_count: u32,
        peak_working_set_size: usize,
        working_set_size: usize,
        quota_peak_paged_pool_usage: usize,
        quota_paged_pool_usage: usize,
        quota_peak_non_paged_pool_usage: usize,
        quota_non_paged_pool_usage: usize,
        pagefile_usage: usize,
        peak_pagefile_usage: usize,
    }

    #[repr(C)]
    union PdhFmtCounterValueUnion {
        long_value: i32,
        double_value: f64,
        large_value: i64,
    }

    #[repr(C)]
    struct PdhFmtCounterValue {
        c_status: u32,
        val: PdhFmtCounterValueUnion,
    }

    #[repr(C)]
    struct PdhFmtCounterValueItemW {
        sz_name: *mut u16,
        fmt_value: PdhFmtCounterValue,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn GetCurrentProcess() -> *mut c_void;
        fn GetCurrentProcessId() -> u32;
        fn GetProcessTimes(
            process: *mut c_void,
            creation: *mut FileTime,
            exit: *mut FileTime,
            kernel: *mut FileTime,
            user: *mut FileTime,
        ) -> i32;
        fn QueryProcessCycleTime(process: *mut c_void, cycle_time: *mut u64) -> i32;
        fn K32GetProcessMemoryInfo(
            process: *mut c_void,
            counters: *mut ProcessMemoryCounters,
            cb: u32,
        ) -> i32;
        fn LoadLibraryA(name: *const i8) -> *mut c_void;
        fn GetProcAddress(module: *mut c_void, name: *const i8) -> *mut c_void;
    }

    struct PdhGpu {
        query: *mut c_void,
        counter: *mut c_void,
        collect: unsafe extern "system" fn(*mut c_void) -> u32,
        get_array: unsafe extern "system" fn(
            *mut c_void,
            u32,
            *mut u32,
            *mut u32,
            *mut PdhFmtCounterValueItemW,
        ) -> u32,
        close: unsafe extern "system" fn(*mut c_void) -> u32,
        buf: Vec<u64>,
    }

    impl PdhGpu {
        fn try_new(pid: u32) -> Option<Self> {
            unsafe {
                let lib = LoadLibraryA(b"pdh.dll\0".as_ptr() as *const i8);
                if lib.is_null() {
                    return None;
                }
                macro_rules! sym {
                    ($name:literal, $ty:ty) => {{
                        let p = GetProcAddress(lib, concat!($name, "\0").as_ptr() as *const i8);
                        if p.is_null() {
                            return None;
                        }
                        std::mem::transmute::<*mut c_void, $ty>(p)
                    }};
                }
                let open = sym!(
                    "PdhOpenQueryW",
                    unsafe extern "system" fn(*const u16, usize, *mut *mut c_void) -> u32
                );
                let add = sym!(
                    "PdhAddEnglishCounterW",
                    unsafe extern "system" fn(*mut c_void, *const u16, usize, *mut *mut c_void) -> u32
                );
                let collect =
                    sym!("PdhCollectQueryData", unsafe extern "system" fn(*mut c_void) -> u32);
                let get_array = sym!(
                    "PdhGetFormattedCounterArrayW",
                    unsafe extern "system" fn(
                        *mut c_void,
                        u32,
                        *mut u32,
                        *mut u32,
                        *mut PdhFmtCounterValueItemW,
                    ) -> u32
                );
                let close = sym!("PdhCloseQuery", unsafe extern "system" fn(*mut c_void) -> u32);

                let mut query: *mut c_void = null_mut();
                if open(null(), 0, &mut query) != 0 || query.is_null() {
                    return None;
                }
                let path = format!("\\GPU Engine(pid_{}_*)\\Utilization Percentage\0", pid);
                let wide: Vec<u16> = path.encode_utf16().collect();
                let mut counter: *mut c_void = null_mut();
                if add(query, wide.as_ptr(), 0, &mut counter) != 0 || counter.is_null() {
                    close(query);
                    return None;
                }
                let _ = collect(query);
                Some(Self { query, counter, collect, get_array, close, buf: Vec::new() })
            }
        }

        fn sample(&mut self) -> Option<f64> {
            unsafe {
                if (self.collect)(self.query) != 0 {
                    return None;
                }
                let mut buf_size = u32::try_from(self.buf.len() * 8).ok()?;
                let mut item_count: u32 = 0;
                let ptr = if self.buf.is_empty() {
                    null_mut()
                } else {
                    self.buf.as_mut_ptr() as *mut PdhFmtCounterValueItemW
                };
                let mut status = (self.get_array)(
                    self.counter,
                    PDH_FMT_DOUBLE,
                    &mut buf_size,
                    &mut item_count,
                    ptr,
                );
                if status == PDH_MORE_DATA && buf_size > 0 {
                    self.buf.resize((buf_size as usize).div_ceil(8), 0);
                    buf_size = u32::try_from(self.buf.len() * 8).ok()?;
                    status = (self.get_array)(
                        self.counter,
                        PDH_FMT_DOUBLE,
                        &mut buf_size,
                        &mut item_count,
                        self.buf.as_mut_ptr() as *mut PdhFmtCounterValueItemW,
                    );
                }
                if status != 0 {
                    return if item_count == 0 { Some(0.0) } else { None };
                }
                if item_count == 0 {
                    return Some(0.0);
                }
                let need = (item_count as usize)
                    .checked_mul(std::mem::size_of::<PdhFmtCounterValueItemW>())?;
                if need > self.buf.len() * 8 {
                    return None;
                }
                let items = std::slice::from_raw_parts(
                    self.buf.as_ptr() as *const PdhFmtCounterValueItemW,
                    item_count as usize,
                );
                let mut sum = 0.0f64;
                for item in items {
                    if item.fmt_value.c_status == 0 {
                        let v = item.fmt_value.val.double_value;
                        if v.is_finite() && v > 0.0 {
                            sum += v;
                        }
                    }
                }
                Some(sum.clamp(0.0, 100.0))
            }
        }
    }

    impl Drop for PdhGpu {
        fn drop(&mut self) {
            unsafe {
                if !self.query.is_null() {
                    (self.close)(self.query);
                }
            }
        }
    }

    pub struct Collector {
        proc_handle: *mut c_void,
        pdh_gpu: Option<PdhGpu>,
    }

    impl Collector {
        pub fn new() -> Self {
            unsafe {
                let proc_handle = GetCurrentProcess();
                let pid = GetCurrentProcessId();
                Self { proc_handle, pdh_gpu: PdhGpu::try_new(pid) }
            }
        }

        pub fn sample(&mut self) -> RawSample {
            let mut out = RawSample::default();
            unsafe {
                let (mut c, mut e, mut k, mut u) = (
                    FileTime::default(),
                    FileTime::default(),
                    FileTime::default(),
                    FileTime::default(),
                );
                if GetProcessTimes(self.proc_handle, &mut c, &mut e, &mut k, &mut u) != 0 {
                    let k100 = ((k.high as u64) << 32) | (k.low as u64);
                    let u100 = ((u.high as u64) << 32) | (u.low as u64);
                    out.cpu_ns = k100.saturating_add(u100).saturating_mul(100);
                }
                let mut cyc: u64 = 0;
                if QueryProcessCycleTime(self.proc_handle, &mut cyc) != 0 {
                    out.cycles = cyc;
                }
                let mut mc = ProcessMemoryCounters {
                    cb: std::mem::size_of::<ProcessMemoryCounters>() as u32,
                    ..Default::default()
                };
                if K32GetProcessMemoryInfo(self.proc_handle, &mut mc, mc.cb) != 0 {
                    out.mem_bytes = mc.working_set_size as u64;
                }
            }
            out.gpu_pct = self.pdh_gpu.as_mut().and_then(|g| g.sample());
            out
        }
    }
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
mod platform {
    use super::RawSample;

    pub struct Collector;

    impl Collector {
        pub fn new() -> Self {
            Self
        }

        pub fn sample(&mut self) -> RawSample {
            RawSample::default()
        }
    }
}

// ============================================================================
// Telemetry Session & Agent Output
// ============================================================================

enum OutputMode {
    None,
    Stdout,
    Stderr,
    File(std::fs::File),
}

impl OutputMode {
    fn from_env() -> Self {
        let Ok(val) = std::env::var("NEO_UI_PERF") else {
            return Self::None;
        };
        let v = val.trim();
        if v.is_empty() || v == "0" || v.eq_ignore_ascii_case("false") {
            Self::None
        } else if v == "1" || v.eq_ignore_ascii_case("true") || v.eq_ignore_ascii_case("stdout") {
            Self::Stdout
        } else if v.eq_ignore_ascii_case("stderr") {
            Self::Stderr
        } else {
            match OpenOptions::new().create(true).write(true).truncate(true).open(v) {
                Ok(f) => Self::File(f),
                Err(e) => {
                    eprintln!("[ui_perf] failed to open '{v}': {e}; falling back to stdout");
                    Self::Stdout
                }
            }
        }
    }

    fn is_enabled(&self) -> bool {
        !matches!(self, Self::None)
    }

    fn write_line(&mut self, line: &str) {
        match self {
            Self::None => {}
            Self::Stdout => {
                let _ = writeln!(std::io::stdout(), "{line}");
                let _ = std::io::stdout().flush();
            }
            Self::Stderr => {
                let _ = writeln!(std::io::stderr(), "{line}");
                let _ = std::io::stderr().flush();
            }
            Self::File(f) => {
                let _ = writeln!(f, "{line}");
                let _ = f.flush();
            }
        }
    }
}

struct PerfConfig {
    title_enabled: bool,
    stress_mode: bool,
    forced_backend: i32,
    max_frames: Option<u64>,
    interval: Duration,
    output: OutputMode,
}

impl PerfConfig {
    fn from_env(default_title: bool) -> Self {
        let output = OutputMode::from_env();
        let title_enabled = std::env::var("NEO_UI_PERF_TITLE")
            .map(|v| {
                let t = v.trim();
                !(t.is_empty() || t == "0" || t.eq_ignore_ascii_case("false"))
            })
            .unwrap_or(default_title);
        let stress_mode = std::env::var("NEO_UI_PERF_STRESS")
            .map(|v| {
                let t = v.trim();
                t == "1" || t.eq_ignore_ascii_case("true")
            })
            .unwrap_or(false);
        let forced_backend = std::env::var("NEO_UI_PERF_BACKEND")
            .map(|v| match v.trim().to_ascii_lowercase().as_str() {
                "cpu" => 1,
                "gpu" => 2,
                _ => 0,
            })
            .unwrap_or(0);
        let max_frames = std::env::var("NEO_UI_PERF_FRAMES")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .filter(|&n| n > 0);
        let interval_ms = std::env::var("NEO_UI_PERF_INTERVAL_MS")
            .ok()
            .and_then(|v| v.trim().parse::<u64>().ok())
            .unwrap_or(500)
            .clamp(50, 5000);
        Self {
            title_enabled,
            stress_mode,
            forced_backend,
            max_frames,
            interval: Duration::from_millis(interval_ms),
            output,
        }
    }

    fn is_any_active(&self) -> bool {
        self.title_enabled
            || self.output.is_enabled()
            || self.stress_mode
            || self.forced_backend != 0
            || self.max_frames.is_some()
    }
}

pub struct UiPerfSession {
    base_title: String,
    title_enabled: bool,
    stress_mode: bool,
    forced_backend: i32, // 0 = auto, 1 = cpu, 2 = gpu
    max_frames: Option<u64>,
    interval: Duration,
    output: OutputMode,

    collector: Option<platform::Collector>,
    session_start: Instant,
    session_start_raw: RawSample,
    window_start: Instant,
    window_start_raw: RawSample,

    frame_start: Option<Instant>,
    last_backend: i32,

    // Window accumulators
    win_frames: u32,
    win_frame_us_sum: f64,
    win_gpu_submit_us_sum: f64,
    win_dirty_tiles_sum: u64,
    win_frame_us_samples: Vec<f64>,

    // Session accumulators (populated only when JSONL output is enabled)
    total_frames: u64,
    all_frame_us: Vec<f64>,
    gpu_pct_sum: f64,
    gpu_pct_count: u64,
    idle_title_flushed: bool,

    stats: WindowStats,
    scratch: String,
}

impl UiPerfSession {
    pub fn try_from_env(base_title: &str, default_title: bool) -> Option<Self> {
        let cfg = PerfConfig::from_env(default_title);
        if !cfg.is_any_active() {
            return None;
        }
        Some(Self::from_config(base_title, cfg))
    }

    fn from_config(base_title: &str, cfg: PerfConfig) -> Self {
        let needs_telemetry = cfg.title_enabled || cfg.output.is_enabled();
        let mut collector = needs_telemetry.then(platform::Collector::new);
        let now = Instant::now();
        let start_raw = collector.as_mut().map_or_else(RawSample::default, |c| c.sample());

        Self {
            base_title: base_title.to_string(),
            title_enabled: cfg.title_enabled,
            stress_mode: cfg.stress_mode,
            forced_backend: cfg.forced_backend,
            max_frames: cfg.max_frames,
            interval: cfg.interval,
            output: cfg.output,
            collector,
            session_start: now,
            session_start_raw: start_raw,
            window_start: now,
            window_start_raw: start_raw,
            frame_start: None,
            last_backend: 0,
            win_frames: 0,
            win_frame_us_sum: 0.0,
            win_gpu_submit_us_sum: 0.0,
            win_dirty_tiles_sum: 0,
            win_frame_us_samples: Vec::new(),
            total_frames: 0,
            all_frame_us: Vec::new(),
            gpu_pct_sum: 0.0,
            gpu_pct_count: 0,
            idle_title_flushed: true,
            stats: WindowStats { gpu_pct: -1.0, power_mw: -1.0, ..Default::default() },
            scratch: String::new(),
        }
    }

    #[inline]
    fn needs_telemetry(&self) -> bool {
        self.title_enabled || self.output.is_enabled()
    }

    pub fn frame_begin(&mut self) {
        if self.needs_telemetry() {
            self.frame_start = Some(Instant::now());
            self.idle_title_flushed = false;
        }
    }

    pub fn frame_end(
        &mut self,
        win_handle: *mut u8,
        dirty_tiles: u32,
        backend: i32,
        gpu_submit_us: u32,
    ) -> bool {
        self.total_frames += 1;

        if self.needs_telemetry() {
            let now = Instant::now();
            let frame_us = self
                .frame_start
                .take()
                .map(|t0| now.duration_since(t0).as_secs_f64() * 1e6)
                .unwrap_or(0.0);

            self.win_frames += 1;
            self.win_frame_us_sum += frame_us;
            self.win_gpu_submit_us_sum += gpu_submit_us as f64;
            self.win_dirty_tiles_sum += dirty_tiles as u64;
            if self.win_frame_us_samples.len() < MAX_SAMPLES {
                self.win_frame_us_samples.push(frame_us);
            }
            if self.output.is_enabled() && self.all_frame_us.len() < MAX_SAMPLES {
                self.all_frame_us.push(frame_us);
            }
            self.last_backend = backend;

            if now.duration_since(self.window_start) >= self.interval {
                self.flush_window(now, win_handle, false);
            }
        }

        self.max_frames.is_some_and(|max_f| self.total_frames >= max_f)
    }

    /// Called when the host is quiescent/idle.
    /// Returns `0` when the host can enter true infinite sleep, or the remaining
    /// milliseconds (`> 0`) to sleep until the one-shot idle flush is due.
    pub fn idle_tick(&mut self, win_handle: *mut u8) -> i32 {
        if !self.needs_telemetry() || self.idle_title_flushed {
            return 0;
        }
        let now = Instant::now();
        let elapsed = now.duration_since(self.window_start);
        if elapsed >= self.interval {
            self.flush_window(now, win_handle, true);
            self.idle_title_flushed = true;
            return 0;
        }
        let rem = self.interval - elapsed;
        rem.as_millis().clamp(1, i32::MAX as u128) as i32
    }

    #[inline]
    pub fn stress_mode(&self) -> bool {
        self.stress_mode
    }

    #[inline]
    pub fn forced_backend(&self) -> i32 {
        self.forced_backend
    }

    fn flush_window(&mut self, now: Instant, win_handle: *mut u8, is_idle: bool) {
        let wall_s = now.duration_since(self.window_start).as_secs_f64().max(1e-6);
        let raw = self.collector.as_mut().map_or_else(RawSample::default, |c| c.sample());

        let d_cpu_ns = raw.cpu_ns.saturating_sub(self.window_start_raw.cpu_ns);
        let d_ins = raw.instructions.saturating_sub(self.window_start_raw.instructions);
        let d_cyc = raw.cycles.saturating_sub(self.window_start_raw.cycles);
        let cpu_pct = (d_cpu_ns as f64 / (wall_s * 1e9)) * 100.0;

        let power_mw = match (raw.energy_nj, self.window_start_raw.energy_nj) {
            (Some(cur), Some(prev)) => (cur.saturating_sub(prev) as f64 / 1e6) / wall_s,
            _ => -1.0,
        };

        let gpu_pct = raw.gpu_pct.unwrap_or(-1.0);
        if gpu_pct >= 0.0 {
            self.gpu_pct_sum += gpu_pct;
            self.gpu_pct_count += 1;
        }

        let frames = self.win_frames;
        let (fps, frame_us, p95_us, gpu_submit_us, ins_per_frame, cyc_per_frame, dirty_avg, backend) =
            if frames > 0 && !is_idle {
                let f = frames as f64;
                let p95 = select_percentile(&mut self.win_frame_us_samples, 0.95);
                (
                    f / wall_s,
                    self.win_frame_us_sum / f,
                    p95,
                    self.win_gpu_submit_us_sum / f,
                    d_ins as f64 / f,
                    d_cyc as f64 / f,
                    self.win_dirty_tiles_sum as f64 / f,
                    self.last_backend,
                )
            } else {
                (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0)
            };

        self.stats = WindowStats {
            sample_seq: self.stats.sample_seq + 1,
            window_frames: frames,
            backend,
            fps,
            frame_us,
            p95_frame_us: p95_us,
            gpu_submit_us,
            cpu_pct,
            gpu_pct,
            ins_per_frame,
            cyc_per_frame,
            power_mw,
            mem_mb: raw.mem_bytes as f64 / (1024.0 * 1024.0),
            dirty_tiles_avg: dirty_avg,
        };

        if self.title_enabled && !win_handle.is_null() {
            format_title_into(&mut self.scratch, &self.base_title, &self.stats);
            set_window_title(win_handle, &self.scratch);
        }

        if self.output.is_enabled() {
            format_sample_json_into(&mut self.scratch, &self.stats);
            self.output.write_line(&self.scratch);
        }

        self.window_start = now;
        self.window_start_raw = raw;
        self.win_frames = 0;
        self.win_frame_us_sum = 0.0;
        self.win_gpu_submit_us_sum = 0.0;
        self.win_dirty_tiles_sum = 0;
        self.win_frame_us_samples.clear();
    }

    pub fn emit_summary(&mut self) {
        if !self.output.is_enabled() {
            return;
        }
        let now = Instant::now();
        let elapsed_s = now.duration_since(self.session_start).as_secs_f64().max(1e-6);
        let raw = self.collector.as_mut().map_or_else(RawSample::default, |c| c.sample());

        let d_cpu_ns = raw.cpu_ns.saturating_sub(self.session_start_raw.cpu_ns);
        let d_ins = raw.instructions.saturating_sub(self.session_start_raw.instructions);
        let d_cyc = raw.cycles.saturating_sub(self.session_start_raw.cycles);
        let avg_cpu_pct = (d_cpu_ns as f64 / (elapsed_s * 1e9)) * 100.0;
        let avg_power_mw = match (raw.energy_nj, self.session_start_raw.energy_nj) {
            (Some(cur), Some(prev)) => (cur.saturating_sub(prev) as f64 / 1e6) / elapsed_s,
            _ => -1.0,
        };
        let avg_gpu_pct = if self.gpu_pct_count > 0 {
            self.gpu_pct_sum / self.gpu_pct_count as f64
        } else {
            raw.gpu_pct.unwrap_or(-1.0)
        };

        let frames = self.total_frames;
        let f = frames.max(1) as f64;
        let fps = frames as f64 / elapsed_s;
        let avg_frame_us = if !self.all_frame_us.is_empty() {
            self.all_frame_us.iter().sum::<f64>() / self.all_frame_us.len() as f64
        } else {
            0.0
        };
        self.all_frame_us.sort_unstable_by(f64::total_cmp);
        let p50 = sorted_percentile(&self.all_frame_us, 0.50);
        let p95 = sorted_percentile(&self.all_frame_us, 0.95);
        let p99 = sorted_percentile(&self.all_frame_us, 0.99);
        let ins_per_frame = if frames > 0 { d_ins as f64 / f } else { 0.0 };
        let cyc_per_frame = if frames > 0 { d_cyc as f64 / f } else { 0.0 };
        let mem_mb = raw.mem_bytes as f64 / (1024.0 * 1024.0);
        let backend_str = backend_name(self.last_backend);

        self.scratch.clear();
        let _ = write!(
            self.scratch,
            "{{\"type\":\"ui_perf_summary\",\"backend\":\"{backend_str}\",\"total_frames\":{frames},\"elapsed_s\":{elapsed_s:.3},\"fps\":{fps:.1},\"avg_frame_us\":{avg_frame_us:.1},\"p50_us\":{p50:.1},\"p95_us\":{p95:.1},\"p99_us\":{p99:.1},\"avg_cpu_pct\":{avg_cpu_pct:.2},"
        );
        write_opt_f64(&mut self.scratch, "avg_gpu_pct", avg_gpu_pct);
        let _ = write!(
            self.scratch,
            "\"ins_per_frame\":{ins_per_frame:.0},\"cyc_per_frame\":{cyc_per_frame:.0},"
        );
        write_opt_f64(&mut self.scratch, "avg_power_mw", avg_power_mw);
        let _ = write!(self.scratch, "\"mem_mb\":{mem_mb:.1}}}");
        self.output.write_line(&self.scratch);
    }
}

impl Drop for UiPerfSession {
    fn drop(&mut self) {
        self.emit_summary();
    }
}

fn backend_name(backend: i32) -> &'static str {
    match backend {
        1 => "cpu",
        2 => "gpu",
        _ => "idle",
    }
}

fn select_percentile(samples: &mut [f64], p: f64) -> f64 {
    if samples.is_empty() {
        return 0.0;
    }
    let idx = (((samples.len() - 1) as f64 * p).round() as usize).min(samples.len() - 1);
    *samples.select_nth_unstable_by(idx, f64::total_cmp).1
}

fn sorted_percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    let idx = (((sorted.len() - 1) as f64 * p).round() as usize).min(sorted.len() - 1);
    sorted[idx]
}

fn write_opt_f64(out: &mut String, key: &str, val: f64) {
    if val >= 0.0 {
        let _ = write!(out, "\"{key}\":{val:.1},");
    } else {
        let _ = write!(out, "\"{key}\":null,");
    }
}

fn write_compact_count(out: &mut String, v: f64) {
    if v >= 1e9 {
        let _ = write!(out, "{:.2}G", v / 1e9);
    } else if v >= 1e6 {
        let _ = write!(out, "{:.2}M", v / 1e6);
    } else if v >= 1e3 {
        let _ = write!(out, "{:.1}k", v / 1e3);
    } else {
        let _ = write!(out, "{v:.0}");
    }
}

fn format_title_into(out: &mut String, base: &str, s: &WindowStats) {
    out.clear();
    out.push_str(base);
    out.push_str("  |  ");
    if s.window_frames == 0 || s.backend == 0 {
        out.push_str("IDLE");
    } else {
        let tag = if s.backend == 2 { "GPU" } else { "CPU" };
        let frame_ms = s.frame_us / 1000.0;
        let _ = write!(out, "{tag} {:.0}fps {frame_ms:.2}ms", s.fps);
    }
    let _ = write!(out, "  |  CPU {:.1}%", s.cpu_pct);
    if s.gpu_pct >= 0.0 {
        let _ = write!(out, "  GPU {:.0}%", s.gpu_pct);
    }
    if s.window_frames > 0 {
        if s.ins_per_frame > 0.0 {
            out.push_str("  |  ");
            write_compact_count(out, s.ins_per_frame);
            out.push_str(" ins/f");
        } else if s.cyc_per_frame > 0.0 {
            out.push_str("  |  ");
            write_compact_count(out, s.cyc_per_frame);
            out.push_str(" cyc/f");
        }
    }
    if s.power_mw >= 0.0 {
        if s.power_mw >= 1000.0 {
            let _ = write!(out, "  |  {:.2}W", s.power_mw / 1000.0);
        } else {
            let _ = write!(out, "  |  {:.0}mW", s.power_mw);
        }
    }
}

fn format_sample_json_into(buf: &mut String, s: &WindowStats) {
    buf.clear();
    let _ = write!(
        buf,
        "{{\"type\":\"ui_perf_sample\",\"seq\":{},\"backend\":\"{}\",\"frames\":{},\"fps\":{:.1},\"frame_us\":{:.1},\"p95_us\":{:.1},\"gpu_submit_us\":{:.1},\"cpu_pct\":{:.2},",
        s.sample_seq,
        backend_name(s.backend),
        s.window_frames,
        s.fps,
        s.frame_us,
        s.p95_frame_us,
        s.gpu_submit_us,
        s.cpu_pct
    );
    write_opt_f64(buf, "gpu_pct", s.gpu_pct);
    let _ = write!(
        buf,
        "\"ins_per_frame\":{:.0},\"cyc_per_frame\":{:.0},",
        s.ins_per_frame, s.cyc_per_frame
    );
    write_opt_f64(buf, "power_mw", s.power_mw);
    let _ = write!(buf, "\"mem_mb\":{:.1},\"dirty_tiles\":{:.1}}}", s.mem_mb, s.dirty_tiles_avg);
}

fn set_window_title(win_handle: *mut u8, title: &str) {
    crate::core::host_set_window_title(win_handle, title);
}

#[inline(always)]
fn as_perf<'a>(handle: *mut u8) -> Option<&'a mut UiPerfSession> {
    if handle.is_null() {
        None
    } else {
        Some(unsafe { &mut *handle.cast::<UiPerfSession>() })
    }
}

crate::export_rt! {
    resolve_ui_perf_symbol;

    fn neort_ui_perf_create(title_ptr: *const u8, title_len: i64, default_title: i32) -> *mut u8 {
        let title = if title_ptr.is_null() || title_len <= 0 {
            "Neolang"
        } else {
            unsafe {
                let bytes = std::slice::from_raw_parts(title_ptr, title_len as usize);
                std::str::from_utf8(bytes).unwrap_or("Neolang")
            }
        };
        match UiPerfSession::try_from_env(title, default_title != 0) {
            Some(session) => Box::into_raw(Box::new(session)).cast(),
            None => std::ptr::null_mut(),
        }
    }

    fn neort_ui_perf_destroy(handle: *mut u8) {
        if !handle.is_null() {
            drop(unsafe { Box::from_raw(handle.cast::<UiPerfSession>()) });
        }
    }

    fn neort_ui_perf_frame_begin(handle: *mut u8) {
        if let Some(p) = as_perf(handle) {
            p.frame_begin();
        }
    }

    fn neort_ui_perf_frame_end(
        handle: *mut u8,
        win_handle: *mut u8,
        dirty_tiles: u32,
        backend: i32,
        gpu_submit_us: u32,
    ) -> i32 {
        as_perf(handle)
            .map_or(0, |p| i32::from(p.frame_end(win_handle, dirty_tiles, backend, gpu_submit_us)))
    }

    fn neort_ui_perf_idle_tick(handle: *mut u8, win_handle: *mut u8) -> i32 {
        as_perf(handle).map_or(0, |p| p.idle_tick(win_handle))
    }

    fn neort_ui_perf_stress_mode(handle: *mut u8) -> i32 {
        as_perf(handle).map_or(0, |p| i32::from(p.stress_mode()))
    }

    fn neort_ui_perf_forced_backend(handle: *mut u8) -> i32 {
        as_perf(handle).map_or(0, |p| p.forced_backend())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_by_default_without_env() {
        // When no NEO_UI_PERF* vars are set, try_from_env returns None.
        let cfg = PerfConfig {
            title_enabled: false,
            stress_mode: false,
            forced_backend: 0,
            max_frames: None,
            interval: Duration::from_millis(500),
            output: OutputMode::None,
        };
        assert!(!cfg.is_any_active());
    }

    #[test]
    fn hardware_counters_and_formatting() {
        let cfg = PerfConfig {
            title_enabled: true,
            stress_mode: false,
            forced_backend: 0,
            max_frames: None,
            interval: Duration::from_millis(20),
            output: OutputMode::None,
        };
        let mut session = UiPerfSession::from_config("Test App", cfg);

        for _ in 0..8 {
            session.frame_begin();
            let mut acc: u64 = 0;
            for i in 0..50_000u64 {
                acc = acc.wrapping_add(i.wrapping_mul(i));
            }
            std::hint::black_box(acc);
            std::thread::sleep(Duration::from_millis(4));
            let _ = session.frame_end(std::ptr::null_mut(), 12, 1, 0);
        }

        let snap = session.stats;
        assert!(snap.sample_seq >= 1, "expected at least one flushed window");
        assert_eq!(session.total_frames, 8);
        assert!(snap.frame_us > 0.0);

        #[cfg(target_os = "macos")]
        {
            // Hardware PMU/GPU/energy counters may be unavailable (0.0 or -1.0) inside macOS VMs (e.g. GitHub Actions).
            assert!(snap.ins_per_frame.is_finite() && snap.ins_per_frame >= 0.0, "expected valid instructions/frame on macOS");
            assert!(snap.cyc_per_frame.is_finite() && snap.cyc_per_frame >= 0.0, "expected valid cycles/frame on macOS");
            assert!(snap.power_mw == -1.0 || (snap.power_mw.is_finite() && snap.power_mw >= 0.0), "expected valid power_mw on macOS");
            assert!(snap.gpu_pct == -1.0 || (snap.gpu_pct.is_finite() && snap.gpu_pct >= 0.0), "expected valid gpu_pct on macOS");
            assert!(snap.mem_mb > 0.0, "expected non-zero mem_mb on macOS");
        }

        let mut buf = String::new();
        format_title_into(&mut buf, "Test App", &snap);
        assert!(buf.starts_with("Test App  |  CPU "));
        assert!(buf.contains("CPU "));

        format_sample_json_into(&mut buf, &snap);
        assert!(buf.starts_with("{\"type\":\"ui_perf_sample\""));
        assert!(buf.contains("\"ins_per_frame\":"));
        assert!(buf.contains("\"power_mw\":"));
    }
}
