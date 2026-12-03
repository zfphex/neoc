//! Thin C-ABI host bindings to `minwin` for `std/window.neo` (`--profile=native`).
//!
//! All raw pointer dereferences are quarantined strictly inside this module.
//! When compiled with `--features window` (enabled by default), these symbols
//! drive real OS windows via `minwin`. When compiled without `window`, safe
//! headless stubs are exported so compilation and linking remain intact.

#![allow(unsafe_code)]

#[cfg(feature = "window")]
mod imp {
    use minwin::{Key, Mouse, PlatformWindow, Rect, Window, WindowStyle, create_window};
    use std::pin::Pin;

    #[inline(always)]
    unsafe fn get_win<'a>(handle: i64) -> &'a mut Pin<Box<Window>> {
        unsafe { &mut *(handle as usize as *mut Pin<Box<Window>>) }
    }

    fn vk_to_key(vk: i32) -> Key {
        match vk {
            0x08 => Key::Backspace,
            0x09 => Key::Tab,
            0x0D => Key::Enter,
            0x10 => Key::Shift,
            0x11 => Key::Control,
            0x12 => Key::Alt,
            0x13 => Key::PauseBreak,
            0x14 => Key::CapsLock,
            0x1B => Key::Escape,
            0x20 => Key::Space,
            0x21 => Key::PageUp,
            0x22 => Key::PageDown,
            0x23 => Key::End,
            0x24 => Key::Home,
            0x25 => Key::ArrowLeft,
            0x26 => Key::ArrowUp,
            0x27 => Key::ArrowRight,
            0x28 => Key::ArrowDown,
            0x2D => Key::Insert,
            0x2E => Key::Delete,
            0x30..=0x39 | 0x41..=0x5A => Key::Char((vk as u8) as char),
            0x5B => Key::Logo,
            0x70..=0x87 => Key::Function((vk - 0x6F) as u8),
            _ => Key::Unknown(vk as u16),
        }
    }

    fn index_to_mouse(btn: i32) -> Mouse {
        match btn {
            0 => Mouse::Left,
            1 => Mouse::Right,
            2 => Mouse::Middle,
            3 => Mouse::Back,
            4 => Mouse::Forward,
            _ => Mouse::Left,
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_create(width: i32, height: i32) -> i64 {
        let w = width.max(1);
        let h = height.max(1);
        let win = create_window("Neolang Window", None, w, h, false, WindowStyle::Standard);
        Box::into_raw(Box::new(win)) as usize as i64
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_create_titled(
        title_ptr: *const u8,
        title_len: i64,
        width: i32,
        height: i32,
    ) -> i64 {
        let title = if title_ptr.is_null() || title_len <= 0 {
            "Neolang Window"
        } else {
            unsafe {
                let bytes = std::slice::from_raw_parts(title_ptr, title_len as usize);
                std::str::from_utf8(bytes).unwrap_or("Neolang Window")
            }
        };
        let w = width.max(1);
        let h = height.max(1);
        let win = create_window(title, None, w, h, false, WindowStyle::Standard);
        Box::into_raw(Box::new(win)) as usize as i64
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_is_open(handle: i64) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        if win.open() { 1 } else { 0 }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_poll_events(handle: i64) {
        if handle == 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        win.draw(|_| {});
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_present(handle: i64) {
        if handle == 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        win.present();
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_present_rect(handle: i64, x: i32, y: i32, w: i32, h: i32) {
        if handle == 0 || w <= 0 || h <= 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        win.present_damage(&[Rect {
            x,
            y,
            width: w,
            height: h,
        }]);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_present_rects(
        handle: i64,
        rects_ptr: *const i32,
        count: i64,
    ) {
        if handle == 0 || rects_ptr.is_null() || count <= 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        let n = count as usize;
        let raw = unsafe { std::slice::from_raw_parts(rects_ptr, n * 4) };
        let mut rects = Vec::with_capacity(n);
        for chunk in raw.chunks_exact(4) {
            if chunk[2] > 0 && chunk[3] > 0 {
                rects.push(Rect {
                    x: chunk[0],
                    y: chunk[1],
                    width: chunk[2],
                    height: chunk[3],
                });
            }
        }
        if !rects.is_empty() {
            win.present_damage(&rects);
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_wait_for_vsync(handle: i64) {
        if handle == 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        win.wait_for_vsync();
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_wait_for_event(handle: i64) {
        if handle == 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        win.wait_for_event();
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_wait_for_event_timeout(handle: i64, timeout_ms: i32) {
        if handle == 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        win.wait_for_event_timeout(timeout_ms.max(0) as u32);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_clock_us() -> i64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let t0 = START.get_or_init(std::time::Instant::now);
        t0.elapsed().as_micros() as i64
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scale_factor(handle: i64) -> i32 {
        if handle == 0 {
            return 1;
        }
        let win = unsafe { get_win(handle) };
        win.scale_factor().round() as i32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_width(handle: i64) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        win.width() as i32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_height(handle: i64) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        win.height() as i32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scaled_width(handle: i64) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        win.scaled_size().0 as i32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scaled_height(handle: i64) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        win.scaled_size().1 as i32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_framebuffer(handle: i64) -> *mut u32 {
        if handle == 0 {
            return std::ptr::null_mut();
        }
        let win = unsafe { get_win(handle) };
        win.framebuffer().as_mut_ptr()
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_clear(handle: i64, color: u32) {
        if handle == 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        win.framebuffer().fill(color);
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_set_pixel(handle: i64, x: i32, y: i32, color: u32) {
        if handle == 0 || x < 0 || y < 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        let (w, h) = win.scaled_size();
        let ux = x as usize;
        let uy = y as usize;
        if ux < w && uy < h {
            let fb = win.framebuffer();
            let idx = uy * w + ux;
            if idx < fb.len() {
                fb[idx] = color;
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_fill_rect(
        handle: i64,
        rx: i32,
        ry: i32,
        rw: i32,
        rh: i32,
        color: u32,
    ) {
        if handle == 0 || rw <= 0 || rh <= 0 {
            return;
        }
        let win = unsafe { get_win(handle) };
        let (w, h) = win.scaled_size();
        let x0 = rx.max(0) as usize;
        let y0 = ry.max(0) as usize;
        let x1 = ((rx.saturating_add(rw)).max(0) as usize).min(w);
        let y1 = ((ry.saturating_add(rh)).max(0) as usize).min(h);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        let fb = win.framebuffer();
        for y in y0..y1 {
            let row_start = y * w + x0;
            let row_end = y * w + x1;
            if row_end <= fb.len() {
                fb[row_start..row_end].fill(color);
            }
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_key_down(handle: i64, vk: i32) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        if win.is_down(vk_to_key(vk)) { 1 } else { 0 }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_key_pressed(handle: i64, vk: i32) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        if win.pressed(vk_to_key(vk)) { 1 } else { 0 }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_key_released(handle: i64, vk: i32) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        if win.released(vk_to_key(vk)) { 1 } else { 0 }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_mouse_down(handle: i64, button: i32) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        if win.mouse_down(index_to_mouse(button)) {
            1
        } else {
            0
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_mouse_pressed(handle: i64, button: i32) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        if win.mouse_pressed(index_to_mouse(button)) {
            1
        } else {
            0
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_mouse_x(handle: i64) -> i32 {
        if handle == 0 {
            return -1;
        }
        let win = unsafe { get_win(handle) };
        win.mouse_pos().map(|(x, _)| x.round() as i32).unwrap_or(-1)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_mouse_y(handle: i64) -> i32 {
        if handle == 0 {
            return -1;
        }
        let win = unsafe { get_win(handle) };
        win.mouse_pos().map(|(_, y)| y.round() as i32).unwrap_or(-1)
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scroll_dx(handle: i64) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        win.scroll_delta().0.round() as i32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scroll_dy(handle: i64) -> i32 {
        if handle == 0 {
            return 0;
        }
        let win = unsafe { get_win(handle) };
        win.scroll_delta().1.round() as i32
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_close(handle: i64) {
        if handle != 0 {
            let win = unsafe { get_win(handle) };
            win.close();
        }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_create_gpu(
        title_ptr: *const u8,
        title_len: i64,
        width: i32,
        height: i32,
    ) -> i64 {
        let title = if title_ptr.is_null() || title_len <= 0 {
            "Neolang GPU"
        } else {
            unsafe {
                let bytes = std::slice::from_raw_parts(title_ptr, title_len as usize);
                std::str::from_utf8(bytes).unwrap_or("Neolang GPU")
            }
        };
        let w = width.max(1);
        let h = height.max(1);
        let win = create_window(title, None, w, h, true, WindowStyle::Standard);
        Box::into_raw(Box::new(win)) as usize as i64
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_native_handle(handle: i64) -> i64 {
        if handle == 0 {
            return 0;
        }
        unsafe { get_win(handle).handle() as i64 }
    }

    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_destroy(handle: i64) {
        if handle != 0 {
            let win = unsafe { Box::from_raw(handle as usize as *mut Pin<Box<Window>>) };
            drop(win);
        }
    }
}

#[cfg(not(feature = "window"))]
mod imp {
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_create(_width: i32, _height: i32) -> i64 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_create_titled(
        _title_ptr: *const u8,
        _title_len: i64,
        _width: i32,
        _height: i32,
    ) -> i64 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_is_open(_handle: i64) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_poll_events(_handle: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_present(_handle: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_present_rect(
        _handle: i64,
        _x: i32,
        _y: i32,
        _w: i32,
        _h: i32,
    ) {
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_present_rects(
        _handle: i64,
        _rects_ptr: *const i32,
        _count: i64,
    ) {
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_wait_for_vsync(_handle: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_wait_for_event(_handle: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_wait_for_event_timeout(_handle: i64, _timeout_ms: i32) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_clock_us() -> i64 {
        static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
        let t0 = START.get_or_init(std::time::Instant::now);
        t0.elapsed().as_micros() as i64
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scale_factor(_handle: i64) -> i32 {
        1
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_width(_handle: i64) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_height(_handle: i64) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scaled_width(_handle: i64) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scaled_height(_handle: i64) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_framebuffer(_handle: i64) -> *mut u32 {
        std::ptr::null_mut()
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_clear(_handle: i64, _color: u32) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_set_pixel(_handle: i64, _x: i32, _y: i32, _color: u32) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_fill_rect(
        _handle: i64,
        _x: i32,
        _y: i32,
        _w: i32,
        _h: i32,
        _color: u32,
    ) {
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_key_down(_handle: i64, _vk: i32) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_key_pressed(_handle: i64, _vk: i32) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_key_released(_handle: i64, _vk: i32) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_mouse_down(_handle: i64, _button: i32) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_mouse_pressed(_handle: i64, _button: i32) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_mouse_x(_handle: i64) -> i32 {
        -1
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_mouse_y(_handle: i64) -> i32 {
        -1
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scroll_dx(_handle: i64) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_scroll_dy(_handle: i64) -> i32 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_close(_handle: i64) {}
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_create_gpu(
        _title_ptr: *const u8,
        _title_len: i64,
        _width: i32,
        _height: i32,
    ) -> i64 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_native_handle(_handle: i64) -> i64 {
        0
    }
    #[unsafe(no_mangle)]
    pub extern "C" fn neolang_window_destroy(_handle: i64) {}
}

pub use imp::*;

/// Resolves any `neolang_window_*` C-ABI symbol address for JIT host FFI binding.
pub fn resolve_window_symbol(name: &str) -> Option<usize> {
    let addr = match name {
        "neolang_window_create" => neolang_window_create as *const () as usize,
        "neolang_window_create_titled" => neolang_window_create_titled as *const () as usize,
        "neolang_window_create_gpu" => neolang_window_create_gpu as *const () as usize,
        "neolang_window_native_handle" => neolang_window_native_handle as *const () as usize,
        "neolang_window_is_open" => neolang_window_is_open as *const () as usize,
        "neolang_window_poll_events" => neolang_window_poll_events as *const () as usize,
        "neolang_window_present" => neolang_window_present as *const () as usize,
        "neolang_window_present_rect" => neolang_window_present_rect as *const () as usize,
        "neolang_window_present_rects" => neolang_window_present_rects as *const () as usize,
        "neolang_window_wait_for_vsync" => neolang_window_wait_for_vsync as *const () as usize,
        "neolang_window_wait_for_event" => neolang_window_wait_for_event as *const () as usize,
        "neolang_window_wait_for_event_timeout" => neolang_window_wait_for_event_timeout as *const () as usize,
        "neolang_window_clock_us" => neolang_window_clock_us as *const () as usize,
        "neolang_window_scale_factor" => neolang_window_scale_factor as *const () as usize,
        "neolang_window_width" => neolang_window_width as *const () as usize,
        "neolang_window_height" => neolang_window_height as *const () as usize,
        "neolang_window_scaled_width" => neolang_window_scaled_width as *const () as usize,
        "neolang_window_scaled_height" => neolang_window_scaled_height as *const () as usize,
        "neolang_window_framebuffer" => neolang_window_framebuffer as *const () as usize,
        "neolang_window_clear" => neolang_window_clear as *const () as usize,
        "neolang_window_set_pixel" => neolang_window_set_pixel as *const () as usize,
        "neolang_window_fill_rect" => neolang_window_fill_rect as *const () as usize,
        "neolang_window_key_down" => neolang_window_key_down as *const () as usize,
        "neolang_window_key_pressed" => neolang_window_key_pressed as *const () as usize,
        "neolang_window_key_released" => neolang_window_key_released as *const () as usize,
        "neolang_window_mouse_down" => neolang_window_mouse_down as *const () as usize,
        "neolang_window_mouse_pressed" => neolang_window_mouse_pressed as *const () as usize,
        "neolang_window_mouse_x" => neolang_window_mouse_x as *const () as usize,
        "neolang_window_mouse_y" => neolang_window_mouse_y as *const () as usize,
        "neolang_window_scroll_dx" => neolang_window_scroll_dx as *const () as usize,
        "neolang_window_scroll_dy" => neolang_window_scroll_dy as *const () as usize,
        "neolang_window_close" => neolang_window_close as *const () as usize,
        "neolang_window_destroy" => neolang_window_destroy as *const () as usize,
        _ => return None,
    };
    Some(addr)
}
