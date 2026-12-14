//! Power-optimal UI platform governor.
//!
//! - On Apple Silicon (macOS): keeps the AppKit main thread at `QOS_CLASS_USER_INTERACTIVE`
//!   while running the UI layout/render worker thread at `QOS_CLASS_UTILITY` (E-cluster)
//!   by default, dynamically escalating to `QOS_CLASS_USER_INTERACTIVE` only when
//!   `dirty_tiles > 96` or EMA active time > 2.5 ms, and de-escalating after 4 quiet frames.
//! - Returns recommended render path:
//!   - `0` = Quiescent sleep (`dirty_tiles == 0`)
//!   - `1` = CPU SIMD (`dirty_tiles <= 24` on Apple Silicon, `<= 64` on x86-64)
//!   - `2` = GPU `@gpu` compute/raster (`Metal 4` / `Vulkan 1.4`)

use std::sync::atomic::{AtomicU32, Ordering};

#[cfg(target_os = "macos")]
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
#[cfg(target_os = "macos")]
const QOS_CLASS_UTILITY: u32 = 0x11;

#[cfg(target_os = "macos")]
unsafe extern "C" {
    fn pthread_set_qos_class_self_np(qos_class: u32, relative_priority: i32) -> i32;
}

static EMA_ACTIVE_US: AtomicU32 = AtomicU32::new(0);
static QUIET_FRAMES: AtomicU32 = AtomicU32::new(0);
static IS_ESCALATED: AtomicU32 = AtomicU32::new(0);

/// Reports frame damage and active duration (microseconds) from the UI worker thread,
/// adjusts thread QoS on macOS, and returns the recommended execution backend:
/// `0 = Sleep`, `1 = CPU SIMD`, `2 = GPU`.
#[unsafe(no_mangle)]
pub extern "C" fn rt_ui_power_frame_report(dirty_tiles: u32, active_us: u32) -> u8 {
    // 7/8 + 1/8 integer EMA
    let prev = EMA_ACTIVE_US.load(Ordering::Relaxed);
    let ema = (prev * 7 + active_us) / 8;
    EMA_ACTIVE_US.store(ema, Ordering::Relaxed);

    let escalated = IS_ESCALATED.load(Ordering::Relaxed) != 0;
    if dirty_tiles > 96 || ema > 2500 {
        QUIET_FRAMES.store(0, Ordering::Relaxed);
        if !escalated {
            IS_ESCALATED.store(1, Ordering::Relaxed);
            #[cfg(target_os = "macos")]
            unsafe {
                let _ = pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
            }
        }
    } else if escalated && dirty_tiles <= 24 && active_us <= 1200 {
        let q = QUIET_FRAMES.fetch_add(1, Ordering::Relaxed) + 1;
        if q >= 4 {
            IS_ESCALATED.store(0, Ordering::Relaxed);
            QUIET_FRAMES.store(0, Ordering::Relaxed);
            #[cfg(target_os = "macos")]
            unsafe {
                let _ = pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
            }
        }
    } else if !escalated {
        QUIET_FRAMES.store(0, Ordering::Relaxed);
    }

    if dirty_tiles == 0 {
        0
    } else {
        let cpu_cutoff = if cfg!(target_os = "macos") { 24 } else { 64 };
        if dirty_tiles <= cpu_cutoff { 1 } else { 2 }
    }
}
