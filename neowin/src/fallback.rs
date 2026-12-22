//! Stub fallback backend for unsupported targets.

use std::sync::atomic::AtomicU32;
use std::sync::Arc;
use crate::{Rect, SharedState};

pub fn run_main(entry: extern "C" fn() -> i32) -> i32 {
    entry()
}

pub fn dispatch_main_sync(f: extern "C" fn(*mut u8), data: *mut u8) {
    f(data);
}

pub fn wake_event_waiters(_seq: &AtomicU32) {}
pub fn wait_event(_seq: &AtomicU32, _expected: u32, _timeout_ms: i32) {}
pub fn clipboard_get() -> String { String::new() }
pub fn clipboard_set(_text: &str) -> bool { false }

pub(crate) struct PlatformWindow {
    shared: Arc<SharedState>,
}

impl PlatformWindow {
    pub fn create(_title: &str, width: i32, height: i32, _gpu: bool) -> Self {
        Self { shared: Arc::new(SharedState::new(width, height, 1)) }
    }
    pub fn shared(&self) -> &SharedState { &self.shared }
    pub fn shared_arc(&self) -> Arc<SharedState> { Arc::clone(&self.shared) }
    pub fn native_handle(&self) -> usize { 0 }
    pub fn framebuffer_ptr(&self) -> *mut u32 { std::ptr::null_mut() }
    pub fn sync_framebuffer(&mut self, _w: i32, _h: i32) {}
    pub fn present(&mut self, _rects: &[Rect]) {}
    pub fn signal_present(&self) {}
    pub fn wait_for_vsync(&self) {}
    pub fn set_title(&mut self, _title: &str) {}
    pub fn close(&mut self) {}
}
