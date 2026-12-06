//! Thin C-ABI host bindings to `minwin` for `std/window.neo` (`--profile=native`).

#![allow(unsafe_code)]

#[cfg(feature = "window")]
mod imp {
    use minwin::{Key, Mouse, PlatformWindow, Rect, Window, WindowStyle, create_window};
    use std::pin::Pin;

    struct WinState {
        win: Pin<Box<Window>>,
        pressed_vk: Vec<i32>,
        damage_buf: Vec<Rect>,
    }

    #[inline(always)]
    fn with_state<T>(handle: i64, default: T, f: impl FnOnce(&mut WinState) -> T) -> T {
        if handle == 0 {
            return default;
        }
        f(unsafe { &mut *(handle as usize as *mut WinState) })
    }

    #[inline(always)]
    fn with_win<T>(handle: i64, default: T, f: impl FnOnce(&mut Pin<Box<Window>>) -> T) -> T {
        with_state(handle, default, |s| f(&mut s.win))
    }

    fn create_win(
        title_ptr: *const u8,
        title_len: i64,
        default_title: &str,
        width: i32,
        height: i32,
        gpu: bool,
    ) -> i64 {
        let title = if title_ptr.is_null() || title_len <= 0 {
            default_title
        } else {
            unsafe {
                let bytes = std::slice::from_raw_parts(title_ptr, title_len as usize);
                std::str::from_utf8(bytes).unwrap_or(default_title)
            }
        };
        let win = create_window(title, None, width.max(1), height.max(1), gpu, WindowStyle::Standard);
        Box::into_raw(Box::new(WinState { win, pressed_vk: Vec::new(), damage_buf: Vec::new() })) as usize as i64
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

    fn key_to_vk(key: Key) -> Option<i32> {
        match key {
            Key::Backspace => Some(0x08),
            Key::Tab => Some(0x09),
            Key::Enter => Some(0x0D),
            Key::Shift => Some(0x10),
            Key::Control => Some(0x11),
            Key::Alt => Some(0x12),
            Key::PauseBreak => Some(0x13),
            Key::CapsLock => Some(0x14),
            Key::Escape => Some(0x1B),
            Key::Space => Some(0x20),
            Key::PageUp => Some(0x21),
            Key::PageDown => Some(0x22),
            Key::End => Some(0x23),
            Key::Home => Some(0x24),
            Key::ArrowLeft => Some(0x25),
            Key::ArrowUp => Some(0x26),
            Key::ArrowRight => Some(0x27),
            Key::ArrowDown => Some(0x28),
            Key::Insert => Some(0x2D),
            Key::Delete => Some(0x2E),
            Key::Char(c) => {
                let u = c.to_ascii_uppercase();
                if matches!(u, '0'..='9' | 'A'..='Z') {
                    Some(u as u8 as i32)
                } else {
                    None
                }
            }
            Key::Logo => Some(0x5B),
            Key::Function(n) if (1..=24).contains(&n) => Some(0x6F + n as i32),
            _ => None,
        }
    }

    fn index_to_mouse(btn: i32) -> Mouse {
        match btn {
            1 => Mouse::Right,
            2 => Mouse::Middle,
            3 => Mouse::Back,
            4 => Mouse::Forward,
            _ => Mouse::Left,
        }
    }

    crate::export_rt! {
        resolve_window_symbol;

        fn neolang_window_create(width: i32, height: i32) -> i64 {
            create_win(std::ptr::null(), 0, "Neolang Window", width, height, false)
        }
        fn neolang_window_create_titled(title_ptr: *const u8, title_len: i64, width: i32, height: i32) -> i64 {
            create_win(title_ptr, title_len, "Neolang Window", width, height, false)
        }
        fn neolang_window_create_gpu(title_ptr: *const u8, title_len: i64, width: i32, height: i32) -> i64 {
            create_win(title_ptr, title_len, "Neolang GPU", width, height, true)
        }
        fn neolang_window_is_open(handle: i64) -> i32 {
            with_win(handle, 0, |w| i32::from(w.open()))
        }
        fn neolang_window_poll_events(handle: i64) {
            with_win(handle, (), |w| w.draw(|_| {}));
        }
        fn neolang_window_poll_frame(handle: i64, out: *mut i32) {
            if out.is_null() {
                return;
            }
            with_state(handle, (), |s| {
                s.win.draw(|_| {});
                let open = i32::from(s.win.open());
                let (sw, sh) = s.win.scaled_size();
                let scale = s.win.scale_factor().round().max(1.0) as i32;
                let w = (sw as i32) / scale;
                let h = (sh as i32) / scale;
                let (mx, my) = s.win.mouse_pos().map(|(x, y)| (x.round() as i32, y.round() as i32)).unwrap_or((-1, -1));
                let md = i32::from(s.win.mouse_down(Mouse::Left))
                    | (i32::from(s.win.mouse_down(Mouse::Right)) << 1)
                    | (i32::from(s.win.mouse_down(Mouse::Middle)) << 2);
                let mp = i32::from(s.win.mouse_pressed(Mouse::Left))
                    | (i32::from(s.win.mouse_pressed(Mouse::Right)) << 1)
                    | (i32::from(s.win.mouse_pressed(Mouse::Middle)) << 2);
                let (sdx, sdy) = s.win.scroll_delta();
                let vals: [i32; 12] = [open, w, h, sw as i32, sh as i32, scale, mx, my, md, mp, sdx.round() as i32, sdy.round() as i32];
                unsafe {
                    std::ptr::copy_nonoverlapping(vals.as_ptr(), out, 12);
                }
            });
        }
        fn neolang_window_present(handle: i64) {
            with_win(handle, (), |w| w.present());
        }
        fn neolang_window_present_rect(handle: i64, x: i32, y: i32, w: i32, h: i32) {
            if w > 0 && h > 0 {
                with_win(handle, (), |win| win.present_damage(&[Rect { x, y, width: w, height: h }]));
            }
        }
        fn neolang_window_present_rects(handle: i64, rects_ptr: *const i32, count: i64) {
            if rects_ptr.is_null() || count <= 0 {
                return;
            }
            with_state(handle, (), |s| {
                let raw = unsafe { std::slice::from_raw_parts(rects_ptr, count as usize * 4) };
                s.damage_buf.clear();
                for c in raw.chunks_exact(4) {
                    if c[2] > 0 && c[3] > 0 {
                        s.damage_buf.push(Rect { x: c[0], y: c[1], width: c[2], height: c[3] });
                    }
                }
                if !s.damage_buf.is_empty() {
                    s.win.present_damage(&s.damage_buf);
                }
            });
        }
        fn neolang_window_wait_for_vsync(handle: i64) {
            with_win(handle, (), |w| w.wait_for_vsync());
        }
        fn neolang_window_wait_for_event(handle: i64) {
            with_win(handle, (), |w| w.wait_for_event());
        }
        fn neolang_window_wait_for_event_timeout(handle: i64, timeout_ms: i32) {
            with_win(handle, (), |w| w.wait_for_event_timeout(timeout_ms.max(0) as u32));
        }
        fn neolang_window_clock_us() -> i64 {
            static START: std::sync::OnceLock<std::time::Instant> = std::sync::OnceLock::new();
            START.get_or_init(std::time::Instant::now).elapsed().as_micros() as i64
        }
        fn neolang_window_scale_factor(handle: i64) -> i32 {
            with_win(handle, 1, |w| w.scale_factor().round() as i32)
        }
        fn neolang_window_width(handle: i64) -> i32 {
            with_win(handle, 0, |w| w.width() as i32)
        }
        fn neolang_window_height(handle: i64) -> i32 {
            with_win(handle, 0, |w| w.height() as i32)
        }
        fn neolang_window_scaled_width(handle: i64) -> i32 {
            with_win(handle, 0, |w| w.scaled_size().0 as i32)
        }
        fn neolang_window_scaled_height(handle: i64) -> i32 {
            with_win(handle, 0, |w| w.scaled_size().1 as i32)
        }
        fn neolang_window_framebuffer(handle: i64) -> *mut u32 {
            with_win(handle, std::ptr::null_mut(), |w| w.framebuffer().as_mut_ptr())
        }
        fn neolang_window_clear(handle: i64, color: u32) {
            with_win(handle, (), |w| w.framebuffer().fill(color));
        }
        fn neolang_window_set_pixel(handle: i64, x: i32, y: i32, color: u32) {
            if x < 0 || y < 0 {
                return;
            }
            with_win(handle, (), |win| {
                let (w, h) = win.scaled_size();
                let (ux, uy) = (x as usize, y as usize);
                if ux < w && uy < h {
                    let fb = win.framebuffer();
                    if let Some(px) = fb.get_mut(uy * w + ux) {
                        *px = color;
                    }
                }
            });
        }
        fn neolang_window_fill_rect(handle: i64, rx: i32, ry: i32, rw: i32, rh: i32, color: u32) {
            if rw <= 0 || rh <= 0 {
                return;
            }
            with_win(handle, (), |win| {
                let (w, h) = win.scaled_size();
                let x0 = rx.max(0) as usize;
                let y0 = ry.max(0) as usize;
                let x1 = (rx.saturating_add(rw).max(0) as usize).min(w);
                let y1 = (ry.saturating_add(rh).max(0) as usize).min(h);
                if x0 < x1 && y0 < y1 {
                    let fb = win.framebuffer();
                    for y in y0..y1 {
                        if let Some(row) = fb.get_mut(y * w + x0..y * w + x1) {
                            row.fill(color);
                        }
                    }
                }
            });
        }
        fn neolang_window_key_down(handle: i64, vk: i32) -> i32 {
            with_win(handle, 0, |w| i32::from(w.is_down(vk_to_key(vk))))
        }
        fn neolang_window_key_pressed(handle: i64, vk: i32) -> i32 {
            with_win(handle, 0, |w| i32::from(w.pressed(vk_to_key(vk))))
        }
        fn neolang_window_key_released(handle: i64, vk: i32) -> i32 {
            with_win(handle, 0, |w| i32::from(w.released(vk_to_key(vk))))
        }
        fn neolang_window_pressed_keys_ptr(handle: i64) -> *const i32 {
            with_state(handle, std::ptr::null(), |s| {
                s.pressed_vk.clear();
                for &k in s.win.pressed_keys() {
                    if let Some(vk) = key_to_vk(k) {
                        s.pressed_vk.push(vk);
                    }
                }
                s.pressed_vk.as_ptr()
            })
        }
        fn neolang_window_pressed_keys_len(handle: i64) -> i64 {
            with_state(handle, 0, |s| s.pressed_vk.len() as i64)
        }
        fn neolang_window_mouse_down(handle: i64, button: i32) -> i32 {
            with_win(handle, 0, |w| i32::from(w.mouse_down(index_to_mouse(button))))
        }
        fn neolang_window_mouse_pressed(handle: i64, button: i32) -> i32 {
            with_win(handle, 0, |w| i32::from(w.mouse_pressed(index_to_mouse(button))))
        }
        fn neolang_window_mouse_x(handle: i64) -> i32 {
            with_win(handle, -1, |w| w.mouse_pos().map(|(x, _)| x.round() as i32).unwrap_or(-1))
        }
        fn neolang_window_mouse_y(handle: i64) -> i32 {
            with_win(handle, -1, |w| w.mouse_pos().map(|(_, y)| y.round() as i32).unwrap_or(-1))
        }
        fn neolang_window_scroll_dx(handle: i64) -> i32 {
            with_win(handle, 0, |w| w.scroll_delta().0.round() as i32)
        }
        fn neolang_window_scroll_dy(handle: i64) -> i32 {
            with_win(handle, 0, |w| w.scroll_delta().1.round() as i32)
        }
        fn neolang_window_close(handle: i64) {
            with_win(handle, (), |w| w.close());
        }
        fn neolang_window_native_handle(handle: i64) -> i64 {
            with_win(handle, 0, |w| w.handle() as i64)
        }
        fn neolang_window_destroy(handle: i64) {
            if handle != 0 {
                drop(unsafe { Box::from_raw(handle as usize as *mut WinState) });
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
