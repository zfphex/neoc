//! Minimal, zero-dependency windowing crate for Neolang.
//!
//! Thread 0 runs the OS event loop (`run_main`), while user `fn main` executes on a dedicated
//! app thread. Input and window state cross threads via lock-free atomics; OS window creation
//! and teardown hop synchronously to Thread 0.

#![allow(unsafe_code)]

use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, Ordering};

#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
use windows as platform;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as platform;

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
mod fallback;
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
use fallback as platform;

static OFFTHREAD_ACTIVE: AtomicBool = AtomicBool::new(false);

/// Damage rectangle in physical framebuffer pixels.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

/// Per-frame window and pointer snapshot written by `Window::poll`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct FrameState {
    pub open: i32,
    pub width: i32,
    pub height: i32,
    pub scaled_w: i32,
    pub scaled_h: i32,
    pub scale: i32,
    pub mouse_x: i32,
    pub mouse_y: i32,
    pub mouse_down: i32,
    pub mouse_pressed: i32,
    pub scroll_dx: i32,
    pub scroll_dy: i32,
}

/// Lock-free shared state written by Thread 0 and drained by the app thread.
pub(crate) struct SharedState {
    pub open: AtomicBool,
    pub width: AtomicI32,
    pub height: AtomicI32,
    pub scaled_w: AtomicI32,
    pub scaled_h: AtomicI32,
    pub scale: AtomicI32,
    pub mouse_xy: AtomicU64,
    pub mouse_down: AtomicU32,
    pub mouse_pressed: AtomicU32,
    pub scroll_dx: AtomicI32,
    pub scroll_dy: AtomicI32,
    pub key_down: [AtomicU64; 4],
    pub key_pressed: [AtomicU64; 4],
    pub key_released: [AtomicU64; 4],
    pub event_seq: AtomicU32,
}

impl SharedState {
    pub fn new(width: i32, height: i32, scale: i32) -> Self {
        let s = scale.max(1);
        let sw = (width * s).max(1);
        let sh = (height * s).max(1);
        Self {
            open: AtomicBool::new(true),
            width: AtomicI32::new(width.max(1)),
            height: AtomicI32::new(height.max(1)),
            scaled_w: AtomicI32::new(sw),
            scaled_h: AtomicI32::new(sh),
            scale: AtomicI32::new(s),
            mouse_xy: AtomicU64::new(pack_xy(-1, -1)),
            mouse_down: AtomicU32::new(0),
            mouse_pressed: AtomicU32::new(0),
            scroll_dx: AtomicI32::new(0),
            scroll_dy: AtomicI32::new(0),
            key_down: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            key_pressed: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            key_released: [
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
                AtomicU64::new(0),
            ],
            event_seq: AtomicU32::new(0),
        }
    }

    #[inline]
    pub fn set_key(&self, vk: i32, down: bool) {
        if !(0..256).contains(&vk) {
            return;
        }
        let word = (vk >> 6) as usize;
        let bit = 1u64 << (vk & 63);
        if down {
            let prev = self.key_down[word].fetch_or(bit, Ordering::Relaxed);
            if (prev & bit) == 0 {
                self.key_pressed[word].fetch_or(bit, Ordering::Relaxed);
            }
        } else {
            self.key_down[word].fetch_and(!bit, Ordering::Relaxed);
            self.key_released[word].fetch_or(bit, Ordering::Relaxed);
        }
        self.bump_event();
    }

    #[inline]
    pub fn set_mouse_pos(&self, x: i32, y: i32) {
        self.mouse_xy.store(pack_xy(x, y), Ordering::Relaxed);
        self.bump_event();
    }

    #[inline]
    pub fn set_mouse_button(&self, button: u32, down: bool) {
        if button >= 32 {
            return;
        }
        let bit = 1u32 << button;
        if down {
            let prev = self.mouse_down.fetch_or(bit, Ordering::Relaxed);
            if (prev & bit) == 0 {
                self.mouse_pressed.fetch_or(bit, Ordering::Relaxed);
            }
        } else {
            self.mouse_down.fetch_and(!bit, Ordering::Relaxed);
        }
        self.bump_event();
    }

    #[inline]
    pub fn add_scroll(&self, dx: i32, dy: i32) {
        if dx != 0 {
            self.scroll_dx.fetch_add(dx, Ordering::Relaxed);
        }
        if dy != 0 {
            self.scroll_dy.fetch_add(dy, Ordering::Relaxed);
        }
        self.bump_event();
    }

    #[inline]
    pub fn set_size(&self, scaled_w: i32, scaled_h: i32, scale: i32) {
        let s = scale.max(1);
        let sw = scaled_w.max(1);
        let sh = scaled_h.max(1);
        self.scale.store(s, Ordering::Relaxed);
        self.scaled_w.store(sw, Ordering::Relaxed);
        self.scaled_h.store(sh, Ordering::Relaxed);
        self.width.store((sw / s).max(1), Ordering::Relaxed);
        self.height.store((sh / s).max(1), Ordering::Relaxed);
        self.bump_event();
    }

    #[inline]
    pub fn bump_event(&self) {
        self.event_seq.fetch_add(1, Ordering::Release);
        platform::wake_event_waiters(&self.event_seq);
    }
}

#[inline]
pub(crate) fn pack_xy(x: i32, y: i32) -> u64 {
    (x as u32 as u64) | ((y as u32 as u64) << 32)
}

#[inline]
pub(crate) fn unpack_xy(v: u64) -> (i32, i32) {
    (v as u32 as i32, (v >> 32) as u32 as i32)
}

/// Runs the platform OS event loop on Thread 0 and executes `entry` on the app thread.
/// Returns the `i32` exit code produced by `entry`.
pub fn run_main(entry: extern "C" fn() -> i32) -> i32 {
    OFFTHREAD_ACTIVE.store(true, Ordering::Release);
    let rc = platform::run_main(entry);
    OFFTHREAD_ACTIVE.store(false, Ordering::Release);
    rc
}

/// Returns true when running inside an `@offthread` `main` session.
#[inline]
pub fn is_offthread_active() -> bool {
    OFFTHREAD_ACTIVE.load(Ordering::Acquire)
}

/// Executes `f` synchronously on Thread 0.
#[inline]
pub fn dispatch_main_sync(f: extern "C" fn(*mut u8), data: *mut u8) {
    platform::dispatch_main_sync(f, data);
}

/// App-thread handle to a native OS window.
/// `state` is placed at offset 0 (`#[repr(C)]`) so `std/window.neo` can read frame fields
/// directly from the window handle pointer with zero FFI overhead.
#[repr(C)]
pub struct Window {
    pub state: FrameState,
    inner: platform::PlatformWindow,
    key_down: [u64; 4],
    key_pressed: [u64; 4],
    key_released: [u64; 4],
    pressed_list: Vec<i32>,
    last_event_seq: u32,
}

impl Window {
    pub fn create(title: &str, width: i32, height: i32, gpu: bool) -> Self {
        let inner = platform::PlatformWindow::create(title, width.max(1), height.max(1), gpu);
        let shared = inner.shared();
        let w = shared.width.load(Ordering::Relaxed);
        let h = shared.height.load(Ordering::Relaxed);
        let sw = shared.scaled_w.load(Ordering::Relaxed);
        let sh = shared.scaled_h.load(Ordering::Relaxed);
        let scale = shared.scale.load(Ordering::Relaxed);
        Self {
            inner,
            state: FrameState {
                open: 1,
                width: w,
                height: h,
                scaled_w: sw,
                scaled_h: sh,
                scale,
                mouse_x: -1,
                mouse_y: -1,
                mouse_down: 0,
                mouse_pressed: 0,
                scroll_dx: 0,
                scroll_dy: 0,
            },
            key_down: [0; 4],
            key_pressed: [0; 4],
            key_released: [0; 4],
            pressed_list: Vec::new(),
            last_event_seq: 0,
        }
    }

    /// Drains pending input and resize updates from Thread 0 into `self.state`.
    pub fn poll(&mut self) -> FrameState {
        let shared = self.inner.shared();
        self.last_event_seq = shared.event_seq.load(Ordering::Acquire);

        let open = i32::from(shared.open.load(Ordering::Relaxed));
        let width = shared.width.load(Ordering::Relaxed);
        let height = shared.height.load(Ordering::Relaxed);
        let scaled_w = shared.scaled_w.load(Ordering::Relaxed);
        let scaled_h = shared.scaled_h.load(Ordering::Relaxed);
        let scale = shared.scale.load(Ordering::Relaxed);
        let (mouse_x, mouse_y) = unpack_xy(shared.mouse_xy.load(Ordering::Relaxed));
        let mouse_down = shared.mouse_down.load(Ordering::Relaxed) as i32;
        let mouse_pressed = shared.mouse_pressed.swap(0, Ordering::Relaxed) as i32;
        let scroll_dx = shared.scroll_dx.swap(0, Ordering::Relaxed);
        let scroll_dy = shared.scroll_dy.swap(0, Ordering::Relaxed);

        self.pressed_list.clear();
        for i in 0..4 {
            self.key_down[i] = shared.key_down[i].load(Ordering::Relaxed);
            let p = shared.key_pressed[i].swap(0, Ordering::Relaxed);
            self.key_pressed[i] = p;
            self.key_released[i] = shared.key_released[i].swap(0, Ordering::Relaxed);
            let mut bits = p;
            while bits != 0 {
                let tz = bits.trailing_zeros() as i32;
                self.pressed_list.push((i as i32) * 64 + tz);
                bits &= bits - 1;
            }
        }

        self.inner.sync_framebuffer(scaled_w, scaled_h);

        self.state = FrameState {
            open,
            width,
            height,
            scaled_w,
            scaled_h,
            scale,
            mouse_x,
            mouse_y,
            mouse_down,
            mouse_pressed,
            scroll_dx,
            scroll_dy,
        };
        self.state
    }

    #[inline]
    pub fn native_handle(&self) -> usize {
        self.inner.native_handle()
    }

    #[inline]
    pub fn framebuffer_mut(&mut self) -> *mut u32 {
        self.inner.framebuffer_ptr()
    }

    #[inline]
    pub fn present(&mut self, rects: &[Rect]) {
        self.inner.present(rects);
    }

    #[inline]
    pub fn wait_for_vsync(&self) {
        self.inner.wait_for_vsync();
    }

    #[inline]
    pub fn wait_for_event(&mut self, timeout_ms: i32) {
        let shared = self.inner.shared();
        platform::wait_event(&shared.event_seq, self.last_event_seq, timeout_ms);
    }

    #[inline]
    pub fn key_state(&self, vk: i32, kind: i32) -> bool {
        if !(0..256).contains(&vk) {
            return false;
        }
        let word = (vk >> 6) as usize;
        let bit = 1u64 << (vk & 63);
        let table = match kind {
            0 => &self.key_down,
            1 => &self.key_pressed,
            _ => &self.key_released,
        };
        (table[word] & bit) != 0
    }

    #[inline]
    pub fn pressed_keys(&self) -> &[i32] {
        &self.pressed_list
    }

    #[inline]
    pub fn close(&mut self) {
        self.inner.shared().open.store(false, Ordering::Relaxed);
        self.state.open = 0;
        self.inner.close();
    }
}
