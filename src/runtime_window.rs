//! Thin C-ABI bindings to `minwin` for Neolang.
#![cfg(feature = "window")]

use minwin::{Key, Mouse, PlatformWindow, Rect, Window, WindowStyle, create_window};
use std::cell::Cell;
use std::pin::Pin;

thread_local! {
    static WINDOW_FB_SLICE: Cell<crate::runtime::SliceRepr> = const {
        Cell::new(crate::runtime::SliceRepr { ptr: std::ptr::null_mut(), len: 0 })
    };
}

#[inline(always)]
unsafe fn get_win<'a>(handle: usize) -> &'a mut Pin<Box<Window>> {
    unsafe { &mut *(handle as *mut Pin<Box<Window>>) }
}

fn vk_to_key(vk: usize) -> Key {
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

fn index_to_mouse(btn: usize) -> Mouse {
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
pub extern "C" fn neolang_window_create(title_ptr: *const u8, width: i32, height: i32) -> usize {
    let title = if title_ptr.is_null() {
        "Neolang Window".to_string()
    } else {
        unsafe {
            let mut ptr = title_ptr;
            if *ptr == b'"' {
                ptr = ptr.add(1);
            }
            let mut len = 0;
            while len < 256 && *ptr.add(len) != 0 && *ptr.add(len) != b'"' && *ptr.add(len) != b'\n'
            {
                len += 1;
            }
            let slice = std::slice::from_raw_parts(ptr, len);
            std::str::from_utf8(slice)
                .unwrap_or("Neolang Window")
                .to_string()
        }
    };

    let w = width.max(1);
    let h = height.max(1);
    let win = create_window(&title, None, w, h, false, WindowStyle::Standard);
    Box::into_raw(Box::new(win)) as usize
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_destroy(handle: usize) {
    if handle != 0 {
        let win = unsafe { Box::from_raw(handle as *mut Pin<Box<Window>>) };
        drop(win);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_is_open(handle: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    if win.open() { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_close(handle: usize) {
    if handle != 0 {
        let win = unsafe { get_win(handle) };
        win.close();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_poll_events(handle: usize) {
    if handle == 0 {
        return;
    }
    let win = unsafe { get_win(handle) };
    win.draw(|_| {});
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_present(handle: usize) {
    if handle == 0 {
        return;
    }
    let win = unsafe { get_win(handle) };
    win.present();
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_present_rect(handle: usize, x: i32, y: i32, w: i32, h: i32) {
    if handle == 0 || w <= 0 || h <= 0 {
        return;
    }
    let win = unsafe { get_win(handle) };
    win.present_damage(&[Rect { x, y, width: w, height: h }]);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_wait_for_vsync(handle: usize) {
    if handle == 0 {
        return;
    }
    let win = unsafe { get_win(handle) };
    win.wait_for_vsync();
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_scale_factor(handle: usize) -> i64 {
    if handle == 0 {
        return 1;
    }
    let win = unsafe { get_win(handle) };
    win.scale_factor().round() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_width(handle: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    win.width() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_height(handle: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    win.height() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_framebuffer_ptr(handle: usize) -> usize {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    win.framebuffer().as_mut_ptr() as usize
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_framebuffer_len(handle: usize) -> usize {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    win.framebuffer().len()
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_framebuffer(handle: usize) -> *const crate::runtime::SliceRepr {
    if handle == 0 {
        return WINDOW_FB_SLICE.with(|s| {
            s.set(crate::runtime::SliceRepr { ptr: std::ptr::null_mut(), len: 0 });
            s.as_ptr()
        });
    }
    let win = unsafe { get_win(handle) };
    let fb = win.framebuffer();
    WINDOW_FB_SLICE.with(|s| {
        s.set(crate::runtime::SliceRepr { ptr: fb.as_mut_ptr() as *mut u8, len: fb.len() });
        s.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_scaled_width(handle: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    win.scaled_size().0 as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_scaled_height(handle: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    win.scaled_size().1 as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_clear(handle: usize, color: u32) {
    if handle == 0 {
        return;
    }
    let win = unsafe { get_win(handle) };
    win.framebuffer().fill(color);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_set_pixel(handle: usize, x: i32, y: i32, color: u32) {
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
    handle: usize,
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
    let x1 = ((rx + rw) as usize).min(w);
    let y1 = ((ry + rh) as usize).min(h);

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
pub extern "C" fn neolang_window_key_down(handle: usize, vk: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    if win.is_down(vk_to_key(vk)) { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_key_pressed(handle: usize, vk: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    if win.pressed(vk_to_key(vk)) { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_key_released(handle: usize, vk: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    if win.released(vk_to_key(vk)) { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_mouse_down(handle: usize, button: usize) -> i64 {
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
pub extern "C" fn neolang_window_mouse_pressed(handle: usize, button: usize) -> i64 {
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
pub extern "C" fn neolang_window_mouse_x(handle: usize) -> i64 {
    if handle == 0 {
        return -1;
    }
    let win = unsafe { get_win(handle) };
    win.mouse_pos().map(|(x, _)| x.round() as i64).unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_mouse_y(handle: usize) -> i64 {
    if handle == 0 {
        return -1;
    }
    let win = unsafe { get_win(handle) };
    win.mouse_pos().map(|(_, y)| y.round() as i64).unwrap_or(-1)
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_scroll_dx(handle: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    win.scroll_delta().0.round() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_window_scroll_dy(handle: usize) -> i64 {
    if handle == 0 {
        return 0;
    }
    let win = unsafe { get_win(handle) };
    win.scroll_delta().1.round() as i64
}
