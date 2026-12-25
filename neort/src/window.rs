//! Minimal C-ABI host bindings to `neowin` for `std/window.neo`.

#![allow(unsafe_code)]

#[cfg(feature = "window")]
mod imp {
    use neowin::{DropPath, FrameState, Rect, ScrollEvent, Window, WindowWaker};
    use std::sync::atomic::{AtomicBool, AtomicPtr, Ordering};

    static WATCH_RELOAD: AtomicBool = AtomicBool::new(false);
    static WATCH_LOCK: AtomicBool = AtomicBool::new(false);
    static ACTIVE_WAKER: AtomicPtr<u8> = AtomicPtr::new(std::ptr::null_mut());
    static ACTIVE_GPU: AtomicBool = AtomicBool::new(false);
    static PARKED_WINDOW: AtomicPtr<u8> = AtomicPtr::new(std::ptr::null_mut());
    static PARKED_GPU: AtomicBool = AtomicBool::new(false);

    #[inline]
    fn watch_lock() {
        while WATCH_LOCK
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
    }

    #[inline]
    fn watch_unlock() {
        WATCH_LOCK.store(false, Ordering::Release);
    }

    /// Signals the running windowed app to exit its frame loop so `neoc watch` can swap JIT code,
    /// waking it if blocked in `wait_for_event`.
    pub fn watch_request_reload() {
        WATCH_RELOAD.store(true, Ordering::Release);
        watch_lock();
        let waker = ACTIVE_WAKER.load(Ordering::Relaxed);
        if !waker.is_null() {
            unsafe { WindowWaker::wake_raw(waker) };
        }
        watch_unlock();
    }

    pub fn watch_clear_reload() {
        WATCH_RELOAD.store(false, Ordering::Release);
    }

    pub fn watch_reload_requested() -> bool {
        WATCH_RELOAD.load(Ordering::Acquire)
    }

    pub fn watch_clear_parked() {
        watch_lock();
        let ptr = PARKED_WINDOW.swap(std::ptr::null_mut(), Ordering::AcqRel);
        watch_unlock();
        if !ptr.is_null() {
            drop(unsafe { Box::from_raw(ptr.cast::<Window>()) });
        }
    }

    #[inline(always)]
    fn as_win<'a>(handle: *mut u8) -> Option<&'a mut Window> {
        if handle.is_null() {
            None
        } else {
            Some(unsafe { &mut *handle.cast::<Window>() })
        }
    }

    crate::export_rt! {
        resolve_window_symbol;

        fn neowin_create(title_ptr: *const u8, title_len: i64, width: i32, height: i32, gpu: i32) -> *mut u8 {
            if !neowin::is_offthread_active() {
                eprintln!("neowin error: window creation requires `@offthread` on `fn main`");
                std::process::exit(1);
            }
            let title = if title_ptr.is_null() || title_len <= 0 {
                "Neolang"
            } else {
                unsafe {
                    let bytes = std::slice::from_raw_parts(title_ptr, title_len as usize);
                    std::str::from_utf8(bytes).unwrap_or("Neolang")
                }
            };
            let want_gpu = gpu != 0;

            watch_lock();
            let parked = PARKED_WINDOW.swap(std::ptr::null_mut(), Ordering::AcqRel);
            let parked_gpu = PARKED_GPU.load(Ordering::Relaxed);
            watch_unlock();

            let handle = if !parked.is_null() && parked_gpu == want_gpu {
                let w = unsafe { &mut *parked.cast::<Window>() };
                w.set_title(title);
                w.state.open = 1;
                let _ = w.poll();
                parked
            } else {
                if !parked.is_null() {
                    drop(unsafe { Box::from_raw(parked.cast::<Window>()) });
                }
                Box::into_raw(Box::new(Window::create(title, width, height, want_gpu))).cast()
            };

            let waker = unsafe { (&*handle.cast::<Window>()).waker().into_raw() };
            watch_lock();
            let old_waker = ACTIVE_WAKER.swap(waker, Ordering::AcqRel);
            ACTIVE_GPU.store(want_gpu, Ordering::Relaxed);
            watch_unlock();
            if !old_waker.is_null() {
                unsafe { WindowWaker::drop_raw(old_waker) };
            }
            handle
        }

        fn neowin_destroy(handle: *mut u8) {
            if handle.is_null() {
                return;
            }
            watch_lock();
            let old_waker = ACTIVE_WAKER.swap(std::ptr::null_mut(), Ordering::AcqRel);
            let was_gpu = ACTIVE_GPU.load(Ordering::Relaxed);
            watch_unlock();
            if !old_waker.is_null() {
                unsafe { WindowWaker::drop_raw(old_waker) };
            }

            if WATCH_RELOAD.load(Ordering::Acquire) {
                let w = unsafe { &mut *handle.cast::<Window>() };
                if w.poll().open != 0 {
                    watch_lock();
                    let prev = PARKED_WINDOW.swap(handle, Ordering::AcqRel);
                    PARKED_GPU.store(was_gpu, Ordering::Relaxed);
                    watch_unlock();
                    if !prev.is_null() {
                        drop(unsafe { Box::from_raw(prev.cast::<Window>()) });
                    }
                    return;
                }
            }
            drop(unsafe { Box::from_raw(handle.cast::<Window>()) });
        }

        fn neowin_close(handle: *mut u8) {
            if let Some(w) = as_win(handle) {
                w.close();
            }
        }

        fn neowin_set_title(handle: *mut u8, title_ptr: *const u8, title_len: i64) {
            if let Some(w) = as_win(handle) {
                if !title_ptr.is_null() && title_len >= 0 {
                    let bytes = unsafe { std::slice::from_raw_parts(title_ptr, title_len as usize) };
                    if let Ok(title) = std::str::from_utf8(bytes) {
                        w.set_title(title);
                    }
                }
            }
        }

        fn neowin_native_handle(handle: *mut u8) -> *mut u8 {
            as_win(handle).map_or(std::ptr::null_mut(), |w| w.native_handle() as usize as *mut u8)
        }

        fn neowin_poll(handle: *mut u8, out: *mut FrameState) {
            if let Some(w) = as_win(handle) {
                let mut st = w.poll();
                if WATCH_RELOAD.load(Ordering::Acquire) {
                    w.state.open = 0;
                    st.open = 0;
                }
                if !out.is_null() {
                    unsafe { out.write(st); }
                }
            }
        }

        fn neowin_key_state(handle: *mut u8, key: i32, kind: i32) -> i32 {
            as_win(handle).map_or(0, |w| i32::from(w.key_state(key, kind)))
        }

        fn neowin_pressed_keys(handle: *mut u8, out_len: *mut i64) -> *const i32 {
            if let Some(w) = as_win(handle) {
                let keys = w.pressed_keys();
                if !out_len.is_null() {
                    unsafe { out_len.write(keys.len() as i64); }
                }
                keys.as_ptr()
            } else {
                if !out_len.is_null() {
                    unsafe { out_len.write(0); }
                }
                std::ptr::null()
            }
        }

        fn neowin_typed_chars(handle: *mut u8, out_len: *mut i64) -> *const u32 {
            if let Some(w) = as_win(handle) {
                let chars = w.typed_chars();
                if !out_len.is_null() {
                    unsafe { out_len.write(chars.len() as i64); }
                }
                chars.as_ptr()
            } else {
                if !out_len.is_null() {
                    unsafe { out_len.write(0); }
                }
                std::ptr::null()
            }
        }

        fn neowin_scroll_events(handle: *mut u8, out_len: *mut i64) -> *const ScrollEvent {
            if let Some(w) = as_win(handle) {
                let evs = w.scroll_events();
                if !out_len.is_null() {
                    unsafe { out_len.write(evs.len() as i64); }
                }
                evs.as_ptr()
            } else {
                if !out_len.is_null() {
                    unsafe { out_len.write(0); }
                }
                std::ptr::null()
            }
        }

        fn neowin_hovered_files(handle: *mut u8, out_len: *mut i64) -> *const DropPath {
            if let Some(w) = as_win(handle) {
                let paths = w.hovered_files();
                if !out_len.is_null() {
                    unsafe { out_len.write(paths.len() as i64); }
                }
                paths.as_ptr()
            } else {
                if !out_len.is_null() {
                    unsafe { out_len.write(0); }
                }
                std::ptr::null()
            }
        }

        fn neowin_dropped_files(handle: *mut u8, out_len: *mut i64) -> *const DropPath {
            if let Some(w) = as_win(handle) {
                let paths = w.dropped_files();
                if !out_len.is_null() {
                    unsafe { out_len.write(paths.len() as i64); }
                }
                paths.as_ptr()
            } else {
                if !out_len.is_null() {
                    unsafe { out_len.write(0); }
                }
                std::ptr::null()
            }
        }

        fn neowin_framebuffer(handle: *mut u8) -> *mut u32 {
            as_win(handle).map_or(std::ptr::null_mut(), |w| w.framebuffer_mut())
        }

        fn neowin_present(handle: *mut u8, rects_ptr: *const Rect, count: i64) {
            if let Some(w) = as_win(handle) {
                if rects_ptr.is_null() || count <= 0 {
                    w.present(&[]);
                } else {
                    let rects = unsafe { std::slice::from_raw_parts(rects_ptr, count as usize) };
                    w.present(rects);
                }
            }
        }

        fn neowin_mark_presented(handle: *mut u8, width: i32, height: i32) {
            if let Some(w) = as_win(handle) {
                w.mark_presented(width, height);
            }
        }

        fn neowin_wait(handle: *mut u8, mode: i32, timeout_ms: i32) {
            if WATCH_RELOAD.load(Ordering::Acquire) {
                return;
            }
            if let Some(w) = as_win(handle) {
                if mode == 1 {
                    w.wait_for_vsync();
                } else {
                    w.wait_for_event(timeout_ms);
                }
            }
        }

        fn neowin_is_reloading() -> i32 {
            i32::from(WATCH_RELOAD.load(Ordering::Acquire))
        }

        fn neowin_waker_create(handle: *mut u8) -> *mut u8 {
            as_win(handle).map_or(std::ptr::null_mut(), |w| w.waker().into_raw())
        }

        fn neowin_waker_clone(waker: *mut u8) -> *mut u8 {
            unsafe { WindowWaker::clone_raw(waker) }
        }

        fn neowin_waker_wake(waker: *mut u8) {
            unsafe { WindowWaker::wake_raw(waker) }
        }

        fn neowin_waker_wake_fn() -> *mut u8 {
            neowin_waker_wake as *const () as *mut u8
        }

        fn neowin_waker_destroy(waker: *mut u8) {
            unsafe { WindowWaker::drop_raw(waker) }
        }

        fn neowin_clock_us() -> i64 {
            static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            START.get_or_init(std::time::Instant::now).elapsed().as_micros() as i64
        }

        fn neowin_dispatch_main_sync(f: extern "C" fn(*mut u8), data: *mut u8) {
            neowin::dispatch_main_sync(f, data);
        }

        fn neowin_dispatch_main_async(f: extern "C" fn(*mut u8), data: *mut u8) {
            neowin::dispatch_main_async(f, data);
        }

        fn neowin_clipboard_get(out_len: *mut i64) -> *const u8 {
            thread_local! {
                static CLIP_BUF: std::cell::UnsafeCell<String> = const { std::cell::UnsafeCell::new(String::new()) };
            }
            let text = neowin::clipboard_get();
            CLIP_BUF.with(|cell| unsafe {
                let s = &mut *cell.get();
                *s = text;
                if !out_len.is_null() {
                    out_len.write(s.len() as i64);
                }
                s.as_ptr()
            })
        }

        fn neowin_clipboard_set(ptr: *const u8, len: i64) -> i32 {
            if ptr.is_null() || len < 0 {
                return i32::from(neowin::clipboard_set(""));
            }
            let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
            match std::str::from_utf8(bytes) {
                Ok(s) => i32::from(neowin::clipboard_set(s)),
                Err(_) => 0,
            }
        }
    }
}

#[cfg(feature = "window")]
pub use imp::*;

#[cfg(not(feature = "window"))]
pub fn resolve_window_symbol(_name: &str) -> Option<usize> {
    None
}

#[cfg(not(feature = "window"))]
pub fn watch_request_reload() {}

#[cfg(not(feature = "window"))]
pub fn watch_clear_reload() {}

#[cfg(not(feature = "window"))]
pub fn watch_reload_requested() -> bool {
    false
}

#[cfg(not(feature = "window"))]
pub fn watch_clear_parked() {}
