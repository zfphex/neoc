//! Minimal, zero-dependency windowing crate for Neolang.
//!
//! Thread 0 runs the OS event loop (`run_main`), while user `fn main` executes on a dedicated
//! app thread. Input and window state cross threads via lock-free atomics; OS window creation
//! and teardown hop synchronously to Thread 0.

#![allow(unsafe_code)]

use std::cell::UnsafeCell;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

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

/// Gesture phase of a scroll event (matches macOS NSEventPhase / Win32 discrete wheel).
#[repr(i32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ScrollPhase {
    #[default]
    None = 0,
    Began = 1,
    Changed = 2,
    Ended = 3,
    MomentumBegan = 4,
    MomentumChanged = 5,
    MomentumEnded = 6,
}

/// Structured scroll event carrying fractional deltas, gesture phase, precision, and OS timestamp.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct ScrollEvent {
    pub delta_x: f32,
    pub delta_y: f32,
    pub phase: ScrollPhase,
    pub precise: i32,
    pub timestamp: f64,
}

/// Flat UTF-8 byte slice matching Neolang's `str` ABI (`{ ptr, len }`).
#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct DropPath {
    pub ptr: *const u8,
    pub len: u64,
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
    pub drop_flags: i32,
    pub drop_x: i32,
    pub drop_y: i32,
}

const SCROLL_RING_CAP: usize = 128;
const SCROLL_RING_MASK: usize = SCROLL_RING_CAP - 1;

/// Lock-free SPSC ring buffer for scroll events (Thread 0 produces, app thread drains).
/// Reserves the final slot for terminal (`Ended`/`MomentumEnded`) events so a gesture end
/// is never dropped even if the app stalls.
pub(crate) struct ScrollRing {
    buf: [UnsafeCell<ScrollEvent>; SCROLL_RING_CAP],
    head: AtomicUsize,
    tail: AtomicUsize,
}

unsafe impl Sync for ScrollRing {}

impl ScrollRing {
    pub fn new() -> Self {
        Self {
            buf: std::array::from_fn(|_| UnsafeCell::new(ScrollEvent::default())),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn push(&self, ev: ScrollEvent) {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        let len = tail.wrapping_sub(head);
        let is_ended = matches!(ev.phase, ScrollPhase::Ended | ScrollPhase::MomentumEnded);
        let limit = if is_ended { SCROLL_RING_CAP } else { SCROLL_RING_CAP - 1 };
        if len >= limit {
            return;
        }
        unsafe {
            *self.buf[tail & SCROLL_RING_MASK].get() = ev;
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
    }

    #[inline]
    pub fn drain(&self, out: &mut Vec<ScrollEvent>) {
        let mut head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        while head != tail {
            let ev = unsafe { *self.buf[head & SCROLL_RING_MASK].get() };
            out.push(ev);
            head = head.wrapping_add(1);
        }
        self.head.store(head, Ordering::Release);
    }
}

const CHAR_RING_CAP: usize = 64;
const CHAR_RING_MASK: usize = CHAR_RING_CAP - 1;

/// Lock-free SPSC ring buffer for typed Unicode codepoints (Thread 0 produces, app thread drains).
pub(crate) struct CharRing {
    buf: [UnsafeCell<u32>; CHAR_RING_CAP],
    head: AtomicUsize,
    tail: AtomicUsize,
}

unsafe impl Sync for CharRing {}

impl CharRing {
    pub fn new() -> Self {
        Self {
            buf: std::array::from_fn(|_| UnsafeCell::new(0)),
            head: AtomicUsize::new(0),
            tail: AtomicUsize::new(0),
        }
    }

    #[inline]
    pub fn push(&self, cp: u32) {
        let tail = self.tail.load(Ordering::Relaxed);
        let head = self.head.load(Ordering::Acquire);
        if tail.wrapping_sub(head) >= CHAR_RING_CAP {
            return;
        }
        unsafe {
            *self.buf[tail & CHAR_RING_MASK].get() = cp;
        }
        self.tail.store(tail.wrapping_add(1), Ordering::Release);
    }

    #[inline]
    pub fn drain(&self, out: &mut Vec<u32>) {
        let mut head = self.head.load(Ordering::Relaxed);
        let tail = self.tail.load(Ordering::Acquire);
        while head != tail {
            let cp = unsafe { *self.buf[head & CHAR_RING_MASK].get() };
            out.push(cp);
            head = head.wrapping_add(1);
        }
        self.head.store(head, Ordering::Release);
    }
}

pub(crate) struct DropQueue {
    lock: AtomicBool,
    pub hover_active: AtomicBool,
    pub hover_xy: AtomicU64,
    pub hover_mods: AtomicU32,
    pub hover_dirty: AtomicBool,
    pub hover_paths: UnsafeCell<Vec<String>>,
    pub drop_pending: AtomicBool,
    pub drop_xy: AtomicU64,
    pub drop_mods: AtomicU32,
    pub drop_paths: UnsafeCell<Vec<String>>,
}

unsafe impl Sync for DropQueue {}

impl DropQueue {
    pub fn new() -> Self {
        Self {
            lock: AtomicBool::new(false),
            hover_active: AtomicBool::new(false),
            hover_xy: AtomicU64::new(pack_xy(-1, -1)),
            hover_mods: AtomicU32::new(0),
            hover_dirty: AtomicBool::new(false),
            hover_paths: UnsafeCell::new(Vec::new()),
            drop_pending: AtomicBool::new(false),
            drop_xy: AtomicU64::new(pack_xy(-1, -1)),
            drop_mods: AtomicU32::new(0),
            drop_paths: UnsafeCell::new(Vec::new()),
        }
    }

    #[inline]
    pub fn lock(&self) {
        while self.lock.swap(true, Ordering::Acquire) {
            while self.lock.load(Ordering::Relaxed) {
                std::hint::spin_loop();
            }
        }
    }

    #[inline]
    pub fn unlock(&self) {
        self.lock.store(false, Ordering::Release);
    }
}

/// Lock-free shared state written by Thread 0 and drained by the app thread.
pub(crate) struct SharedState {
    pub open: AtomicBool,
    pub needs_full_present: AtomicBool,
    pub scaled_wh: AtomicU64,
    pub presented_wh: AtomicU64,
    #[cfg(target_os = "windows")]
    pub present_event: AtomicUsize,
    pub resize_waiting: AtomicBool,
    pub scale: AtomicI32,
    pub mouse_xy: AtomicU64,
    pub mouse_down: AtomicU32,
    pub mouse_pressed: AtomicU32,
    pub scroll_dx: AtomicI32,
    pub scroll_dy: AtomicI32,
    pub scroll_events: ScrollRing,
    pub typed_chars: CharRing,
    pub drop: DropQueue,
    pub key_down: [AtomicU64; 4],
    pub key_pressed: [AtomicU64; 4],
    pub key_released: [AtomicU64; 4],
    #[cfg(target_os = "macos")]
    pub cmd_held_kc: [AtomicU64; 2],
    pub event_seq: AtomicU32,
}

impl SharedState {
    pub fn new(width: i32, height: i32, scale: i32) -> Self {
        let s = scale.max(1);
        let sw = (width * s).max(1);
        let sh = (height * s).max(1);
        Self {
            open: AtomicBool::new(true),
            needs_full_present: AtomicBool::new(false),
            scaled_wh: AtomicU64::new(pack_xy(sw, sh)),
            presented_wh: AtomicU64::new(0),
            #[cfg(target_os = "windows")]
            present_event: AtomicUsize::new(0),
            resize_waiting: AtomicBool::new(false),
            scale: AtomicI32::new(s),
            mouse_xy: AtomicU64::new(pack_xy(-1, -1)),
            mouse_down: AtomicU32::new(0),
            mouse_pressed: AtomicU32::new(0),
            scroll_dx: AtomicI32::new(0),
            scroll_dy: AtomicI32::new(0),
            scroll_events: ScrollRing::new(),
            typed_chars: CharRing::new(),
            drop: DropQueue::new(),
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
            #[cfg(target_os = "macos")]
            cmd_held_kc: [AtomicU64::new(0), AtomicU64::new(0)],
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
            self.key_down[word].fetch_or(bit, Ordering::Relaxed);
            self.key_pressed[word].fetch_or(bit, Ordering::Relaxed);
        } else {
            self.key_down[word].fetch_and(!bit, Ordering::Relaxed);
            self.key_released[word].fetch_or(bit, Ordering::Relaxed);
        }
        self.bump_event();
    }

    #[inline]
    pub fn push_char(&self, cp: u32) {
        self.typed_chars.push(cp);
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
    pub fn push_scroll_event(&self, ev: ScrollEvent) {
        let dx = ev.delta_x.round() as i32;
        let dy = ev.delta_y.round() as i32;
        if dx != 0 {
            self.scroll_dx.fetch_add(dx, Ordering::Relaxed);
        }
        if dy != 0 {
            self.scroll_dy.fetch_add(dy, Ordering::Relaxed);
        }
        self.scroll_events.push(ev);
        self.bump_event();
    }

    #[inline]
    pub fn set_size(&self, scaled_w: i32, scaled_h: i32, scale: i32) {
        let s = scale.max(1);
        let sw = scaled_w.max(1);
        let sh = scaled_h.max(1);
        self.scale.store(s, Ordering::Relaxed);
        self.scaled_wh.store(pack_xy(sw, sh), Ordering::Relaxed);
        self.bump_event();
    }

    #[inline]
    pub fn set_drop_hover(&self, x: i32, y: i32, mods: u32, paths: Vec<String>) {
        self.drop.hover_xy.store(pack_xy(x, y), Ordering::Relaxed);
        self.drop.hover_mods.store(mods, Ordering::Relaxed);
        self.drop.lock();
        unsafe { *self.drop.hover_paths.get() = paths };
        self.drop.hover_active.store(true, Ordering::Release);
        self.drop.hover_dirty.store(true, Ordering::Release);
        self.drop.unlock();
        self.set_mouse_pos(x, y);
    }

    #[inline]
    pub fn update_drop_hover(&self, x: i32, y: i32, mods: u32) {
        self.drop.hover_xy.store(pack_xy(x, y), Ordering::Relaxed);
        self.drop.hover_mods.store(mods, Ordering::Relaxed);
        self.set_mouse_pos(x, y);
    }

    #[inline]
    pub fn clear_drop_hover(&self) {
        self.drop.lock();
        self.drop.hover_active.store(false, Ordering::Release);
        self.drop.hover_mods.store(0, Ordering::Relaxed);
        unsafe { (*self.drop.hover_paths.get()).clear() };
        self.drop.hover_dirty.store(true, Ordering::Release);
        self.drop.unlock();
        self.bump_event();
    }

    #[inline]
    pub fn push_drop(&self, x: i32, y: i32, mods: u32, paths: Vec<String>) {
        self.drop.lock();
        self.drop.hover_active.store(false, Ordering::Release);
        self.drop.hover_mods.store(0, Ordering::Relaxed);
        unsafe {
            (*self.drop.hover_paths.get()).clear();
            *self.drop.drop_paths.get() = paths;
        }
        self.drop.hover_dirty.store(true, Ordering::Release);
        self.drop.drop_xy.store(pack_xy(x, y), Ordering::Relaxed);
        self.drop.drop_mods.store(mods, Ordering::Relaxed);
        self.drop.drop_pending.store(true, Ordering::Release);
        self.drop.unlock();
        self.set_mouse_pos(x, y);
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

pub fn clipboard_get() -> String {
    platform::clipboard_get()
}

pub fn clipboard_set(text: &str) -> bool {
    platform::clipboard_set(text)
}

/// Executes `f` synchronously on Thread 0.
#[inline]
pub fn dispatch_main_sync(f: extern "C" fn(*mut u8), data: *mut u8) {
    platform::dispatch_main_sync(f, data);
}

/// Posts `f` asynchronously to Thread 0.
#[inline]
pub fn dispatch_main_async(f: extern "C" fn(*mut u8), data: *mut u8) {
    #[cfg(target_os = "windows")]
    platform::dispatch_main_async(f, data);
    #[cfg(not(target_os = "windows"))]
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
    key_just_pressed: [u64; 4],
    pressed_list: Vec<i32>,
    typed_chars: Vec<u32>,
    scroll_events: Vec<ScrollEvent>,
    hovered_strings: Vec<String>,
    hovered_files: Vec<DropPath>,
    dropped_strings: Vec<String>,
    dropped_files: Vec<DropPath>,
    last_event_seq: u32,
}

impl Window {
    pub fn create(title: &str, width: i32, height: i32, gpu: bool) -> Self {
        let inner = platform::PlatformWindow::create(title, width.max(1), height.max(1), gpu);
        let shared = inner.shared();
        let (sw, sh) = unpack_xy(shared.scaled_wh.load(Ordering::Relaxed));
        let scale = shared.scale.load(Ordering::Relaxed).max(1);
        let w = (sw / scale).max(1);
        let h = (sh / scale).max(1);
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
                drop_flags: 0,
                drop_x: -1,
                drop_y: -1,
            },
            key_down: [0; 4],
            key_pressed: [0; 4],
            key_released: [0; 4],
            key_just_pressed: [0; 4],
            pressed_list: Vec::new(),
            typed_chars: Vec::new(),
            scroll_events: Vec::new(),
            hovered_strings: Vec::new(),
            hovered_files: Vec::new(),
            dropped_strings: Vec::new(),
            dropped_files: Vec::new(),
            last_event_seq: 0,
        }
    }

    /// Drains pending input and resize updates from Thread 0 into `self.state`.
    pub fn poll(&mut self) -> FrameState {
        let shared = self.inner.shared();
        self.last_event_seq = shared.event_seq.load(Ordering::Acquire);

        let open = i32::from(shared.open.load(Ordering::Relaxed));
        let (scaled_w, scaled_h) = unpack_xy(shared.scaled_wh.load(Ordering::Relaxed));
        let scale = shared.scale.load(Ordering::Relaxed).max(1);
        let width = (scaled_w / scale).max(1);
        let height = (scaled_h / scale).max(1);
        let (mouse_x, mouse_y) = unpack_xy(shared.mouse_xy.load(Ordering::Relaxed));
        let mouse_down = shared.mouse_down.load(Ordering::Relaxed) as i32;
        let mouse_pressed = shared.mouse_pressed.swap(0, Ordering::Relaxed) as i32;
        let scroll_dx = shared.scroll_dx.swap(0, Ordering::Relaxed);
        let scroll_dy = shared.scroll_dy.swap(0, Ordering::Relaxed);
        self.scroll_events.clear();
        shared.scroll_events.drain(&mut self.scroll_events);
        self.typed_chars.clear();
        shared.typed_chars.drain(&mut self.typed_chars);

        let drop_hover = if shared.drop.hover_dirty.swap(false, Ordering::AcqRel) {
            shared.drop.lock();
            let active = shared.drop.hover_active.load(Ordering::Relaxed);
            let hp = unsafe { std::mem::take(&mut *shared.drop.hover_paths.get()) };
            shared.drop.unlock();
            self.hovered_strings = hp;
            self.hovered_files.clear();
            if active {
                self.hovered_files.reserve(self.hovered_strings.len());
                for s in &self.hovered_strings {
                    self.hovered_files.push(DropPath { ptr: s.as_ptr(), len: s.len() as u64 });
                }
            } else {
                self.hovered_strings.clear();
            }
            active
        } else {
            let active = shared.drop.hover_active.load(Ordering::Acquire);
            if !active && !self.hovered_files.is_empty() {
                self.hovered_files.clear();
                self.hovered_strings.clear();
            }
            active
        };

        self.dropped_files.clear();
        self.dropped_strings.clear();
        let mut drop_x = -1;
        let mut drop_y = -1;
        let mut drop_mods = 0u32;
        if shared.drop.drop_pending.swap(false, Ordering::AcqRel) {
            shared.drop.lock();
            let dp = unsafe { std::mem::take(&mut *shared.drop.drop_paths.get()) };
            let xy = shared.drop.drop_xy.load(Ordering::Relaxed);
            drop_mods = shared.drop.drop_mods.load(Ordering::Relaxed);
            shared.drop.unlock();
            self.dropped_strings = dp;
            self.dropped_files.reserve(self.dropped_strings.len());
            for s in &self.dropped_strings {
                self.dropped_files.push(DropPath { ptr: s.as_ptr(), len: s.len() as u64 });
            }
            (drop_x, drop_y) = unpack_xy(xy);
        } else if drop_hover {
            (drop_x, drop_y) = unpack_xy(shared.drop.hover_xy.load(Ordering::Relaxed));
            drop_mods = shared.drop.hover_mods.load(Ordering::Relaxed);
        }
        let drop_flags = i32::from(drop_hover)
            | (i32::from(!self.dropped_files.is_empty()) << 1)
            | (((drop_mods & 0x7) as i32) << 2);

        #[cfg(target_os = "macos")]
        platform::sync_cmd_held_keys(shared);

        self.pressed_list.clear();
        for i in 0..4 {
            let prev_down = self.key_down[i];
            self.key_down[i] = shared.key_down[i].load(Ordering::Relaxed);
            let p = shared.key_pressed[i].swap(0, Ordering::Relaxed);
            let r = shared.key_released[i].swap(0, Ordering::Relaxed);
            self.key_pressed[i] = p;
            self.key_released[i] = r;
            self.key_just_pressed[i] = p & (!prev_down | r);
            let mut bits = p;
            while bits != 0 {
                let tz = bits.trailing_zeros() as i32;
                self.pressed_list.push((i as i32) * 64 + tz);
                bits &= bits - 1;
            }
        }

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
            drop_flags,
            drop_x,
            drop_y,
        };
        if shared.presented_wh.load(Ordering::Acquire) == pack_xy(scaled_w, scaled_h)
            && shared.needs_full_present.swap(false, Ordering::AcqRel)
        {
            self.inner.present(&[]);
        }
        self.state
    }

    #[inline]
    pub fn native_handle(&self) -> usize {
        self.inner.native_handle()
    }

    #[inline]
    pub fn framebuffer_mut(&mut self) -> *mut u32 {
        self.inner.sync_framebuffer(self.state.scaled_w, self.state.scaled_h);
        self.inner.framebuffer_ptr()
    }

    #[inline]
    pub fn present(&mut self, rects: &[Rect]) {
        self.inner.present(rects);
        self.mark_presented(self.state.scaled_w, self.state.scaled_h);
    }

    #[inline]
    pub fn mark_presented(&self, w: i32, h: i32) {
        let shared = self.inner.shared();
        shared.presented_wh.store(pack_xy(w, h), Ordering::SeqCst);
        if shared.resize_waiting.load(Ordering::SeqCst) {
            self.inner.signal_present();
        }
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
    pub fn waker(&self) -> WindowWaker {
        WindowWaker { shared: self.inner.shared_arc() }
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
            2 => &self.key_released,
            _ => &self.key_just_pressed,
        };
        (table[word] & bit) != 0
    }

    #[inline]
    pub fn pressed_keys(&self) -> &[i32] {
        &self.pressed_list
    }

    #[inline]
    pub fn typed_chars(&self) -> &[u32] {
        &self.typed_chars
    }

    #[inline]
    pub fn scroll_events(&self) -> &[ScrollEvent] {
        &self.scroll_events
    }

    #[inline]
    pub fn hovered_files(&self) -> &[DropPath] {
        &self.hovered_files
    }

    #[inline]
    pub fn dropped_files(&self) -> &[DropPath] {
        &self.dropped_files
    }

    #[inline]
    pub fn set_title(&mut self, title: &str) {
        self.inner.set_title(title);
    }

    #[inline]
    pub fn close(&mut self) {
        self.inner.shared().open.store(false, Ordering::Relaxed);
        self.state.open = 0;
        self.inner.close();
    }
}

/// Thread-safe handle that wakes a thread blocked in `Window::wait_for_event`.
#[derive(Clone)]
pub struct WindowWaker {
    shared: Arc<SharedState>,
}

unsafe impl Send for WindowWaker {}
unsafe impl Sync for WindowWaker {}

impl WindowWaker {
    #[inline]
    pub fn wake(&self) {
        self.shared.bump_event();
    }

    #[inline]
    pub fn into_raw(self) -> *mut u8 {
        Arc::into_raw(self.shared) as *mut u8
    }

    #[inline]
    pub unsafe fn clone_raw(ptr: *mut u8) -> *mut u8 {
        if !ptr.is_null() {
            unsafe { Arc::increment_strong_count(ptr as *const SharedState) };
        }
        ptr
    }

    #[inline]
    pub unsafe fn wake_raw(ptr: *mut u8) {
        if !ptr.is_null() {
            unsafe { (&*(ptr as *const SharedState)).bump_event() };
        }
    }

    #[inline]
    pub unsafe fn drop_raw(ptr: *mut u8) {
        if !ptr.is_null() {
            drop(unsafe { Arc::from_raw(ptr as *const SharedState) });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn scroll_ring_wrap_and_reserved_end_slot() {
        let ring = ScrollRing::new();
        let mut out = Vec::new();

        // Fill past capacity with non-terminal events; last slot stays reserved.
        for i in 0..200 {
            ring.push(ScrollEvent {
                delta_x: 0.0,
                delta_y: i as f32,
                phase: ScrollPhase::Changed,
                precise: 1,
                timestamp: i as f64,
            });
        }
        // Terminal event still fits in the reserved 128th slot.
        ring.push(ScrollEvent {
            delta_x: 0.0,
            delta_y: 0.0,
            phase: ScrollPhase::Ended,
            precise: 1,
            timestamp: 999.0,
        });

        ring.drain(&mut out);
        assert_eq!(out.len(), SCROLL_RING_CAP);
        assert_eq!(out[0].delta_y, 0.0);
        assert_eq!(out[SCROLL_RING_CAP - 2].delta_y, (SCROLL_RING_CAP - 2) as f32);
        assert_eq!(out[SCROLL_RING_CAP - 1].phase, ScrollPhase::Ended);

        // Drain again after wrap-around.
        out.clear();
        for i in 0..10 {
            ring.push(ScrollEvent {
                delta_x: 0.0,
                delta_y: (i + 1) as f32,
                phase: ScrollPhase::None,
                precise: 0,
                timestamp: i as f64,
            });
        }
        ring.drain(&mut out);
        assert_eq!(out.len(), 10);
        assert_eq!(out[9].delta_y, 10.0);
    }

    #[test]
    fn drop_queue_hover_and_drop_lifecycle() {
        let shared = SharedState::new(800, 600, 1);
        shared.set_drop_hover(120, 240, 1, vec!["/a/one.wav".into(), "/b/two.txt".into()]);
        assert!(shared.drop.hover_active.load(Ordering::Acquire));
        assert_eq!(unpack_xy(shared.drop.hover_xy.load(Ordering::Relaxed)), (120, 240));
        assert_eq!(shared.drop.hover_mods.load(Ordering::Relaxed), 1);

        assert!(shared.drop.hover_dirty.swap(false, Ordering::AcqRel));
        shared.drop.lock();
        let hp = unsafe { std::mem::take(&mut *shared.drop.hover_paths.get()) };
        shared.drop.unlock();
        let slices: Vec<DropPath> = hp.iter().map(|s| DropPath { ptr: s.as_ptr(), len: s.len() as u64 }).collect();
        assert_eq!(slices.len(), 2);
        let s0 = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(slices[0].ptr, slices[0].len as usize)) };
        let s1 = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(slices[1].ptr, slices[1].len as usize)) };
        assert_eq!(s0, "/a/one.wav");
        assert_eq!(s1, "/b/two.txt");

        shared.update_drop_hover(300, 400, 5);
        assert_eq!(unpack_xy(shared.drop.hover_xy.load(Ordering::Relaxed)), (300, 400));
        assert_eq!(shared.drop.hover_mods.load(Ordering::Relaxed), 5);

        shared.push_drop(310, 410, 1, vec!["/c/dropped.flac".into()]);
        assert!(!shared.drop.hover_active.load(Ordering::Acquire));
        assert!(shared.drop.drop_pending.swap(false, Ordering::AcqRel));
        shared.drop.lock();
        let dp = unsafe { std::mem::take(&mut *shared.drop.drop_paths.get()) };
        let xy = shared.drop.drop_xy.load(Ordering::Relaxed);
        let dm = shared.drop.drop_mods.load(Ordering::Relaxed);
        shared.drop.unlock();
        assert_eq!(unpack_xy(xy), (310, 410));
        assert_eq!(dm, 1);
        let dslices: Vec<DropPath> = dp.iter().map(|s| DropPath { ptr: s.as_ptr(), len: s.len() as u64 }).collect();
        assert_eq!(dslices.len(), 1);
        let d0 = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(dslices[0].ptr, dslices[0].len as usize)) };
        assert_eq!(d0, "/c/dropped.flac");
    }
}
