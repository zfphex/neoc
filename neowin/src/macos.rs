//! Minimal macOS Cocoa/AppKit backend for `neowin`. Zero external dependencies.
#![allow(unsafe_op_in_unsafe_fn)]

use std::ffi::{CStr, c_char, c_void};
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, Once};
use std::time::Duration;

use crate::{Rect, ScrollEvent, ScrollPhase, SharedState};

type Id = *mut c_void;
type Sel = *mut c_void;
type Class = *mut c_void;
type Bool = i8;

#[repr(C)]
#[derive(Clone, Copy)]
struct NSPoint {
    x: f64,
    y: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NSSize {
    width: f64,
    height: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct NSRect {
    origin: NSPoint,
    size: NSSize,
}

#[link(name = "objc")]
unsafe extern "C" {
    fn objc_getClass(name: *const c_char) -> Class;
    fn sel_registerName(name: *const c_char) -> Sel;
    fn objc_allocateClassPair(superclass: Class, name: *const c_char, extra_bytes: usize) -> Class;
    fn objc_registerClassPair(cls: Class);
    fn class_addMethod(cls: Class, name: Sel, imp: *const c_void, types: *const c_char) -> Bool;
    fn class_addIvar(cls: Class, name: *const c_char, size: usize, alignment: u8, types: *const c_char) -> Bool;
    fn object_setInstanceVariable(obj: Id, name: *const c_char, value: *mut c_void) -> *mut c_void;
    fn object_getInstanceVariable(obj: Id, name: *const c_char, out_value: *mut *mut c_void) -> *mut c_void;
    fn objc_msgSend();
}

#[link(name = "AppKit", kind = "framework")]
unsafe extern "C" {}

#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFRelease(cf: *const c_void);
    fn CFDictionaryCreateMutable(
        allocator: *const c_void,
        capacity: isize,
        key_callbacks: *const c_void,
        value_callbacks: *const c_void,
    ) -> *mut c_void;
    fn CFDictionarySetValue(dict: *mut c_void, key: *const c_void, value: *const c_void);
    fn CFNumberCreate(allocator: *const c_void, the_type: isize, value_ptr: *const c_void) -> *mut c_void;
    static kCFTypeDictionaryKeyCallBacks: c_void;
    static kCFTypeDictionaryValueCallBacks: c_void;
}

#[link(name = "IOSurface", kind = "framework")]
unsafe extern "C" {
    fn IOSurfaceCreate(properties: *const c_void) -> *mut c_void;
    fn IOSurfaceGetBaseAddress(surface: *mut c_void) -> *mut c_void;
    fn IOSurfaceGetBytesPerRow(surface: *mut c_void) -> usize;
    fn IOSurfaceLock(surface: *mut c_void, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceUnlock(surface: *mut c_void, options: u32, seed: *mut u32) -> i32;
    fn IOSurfaceIsInUse(surface: *mut c_void) -> u8;
    static kIOSurfaceWidth: *const c_void;
    static kIOSurfaceHeight: *const c_void;
    static kIOSurfaceBytesPerElement: *const c_void;
    static kIOSurfaceBytesPerRow: *const c_void;
    static kIOSurfacePixelFormat: *const c_void;
}

#[link(name = "CoreGraphics", kind = "framework")]
unsafe extern "C" {
    fn CGColorSpaceCreateDeviceRGB() -> *mut c_void;
    fn CGColorSpaceRelease(cs: *mut c_void);
    fn CGDataProviderCreateWithData(
        info: *mut c_void,
        data: *const c_void,
        size: usize,
        release_data: *const c_void,
    ) -> *mut c_void;
    fn CGDataProviderRelease(provider: *mut c_void);
    fn CGImageCreate(
        width: usize,
        height: usize,
        bits_per_component: usize,
        bits_per_pixel: usize,
        bytes_per_row: usize,
        space: *mut c_void,
        bitmap_info: u32,
        provider: *mut c_void,
        decode: *const f64,
        should_interpolate: bool,
        intent: i32,
    ) -> *mut c_void;
    fn CGImageRelease(image: *mut c_void);
    fn CGEventSourceKeyState(state_id: i32, key: u16) -> Bool;
}

#[link(name = "CoreVideo", kind = "framework")]
unsafe extern "C" {
    fn CVDisplayLinkCreateWithActiveCGDisplays(out: *mut *mut c_void) -> i32;
    fn CVDisplayLinkSetOutputCallback(
        link: *mut c_void,
        cb: extern "C" fn(*mut c_void, *const c_void, *const c_void, u64, *mut u64, *mut c_void) -> i32,
        user_info: *mut c_void,
    ) -> i32;
    fn CVDisplayLinkStart(link: *mut c_void) -> i32;
    fn CVDisplayLinkStop(link: *mut c_void) -> i32;
    fn CVDisplayLinkRelease(link: *mut c_void);
}

#[allow(dead_code)]
const QOS_CLASS_USER_INTERACTIVE: u32 = 0x21;
const KCG_BITMAP_BYTE_ORDER_32_LITTLE: u32 = 2 << 12;
const KCG_IMAGE_ALPHA_NONE_SKIP_FIRST: u32 = 6;

#[repr(C)]
struct PthreadAttr {
    _opaque: [u8; 64],
}

unsafe extern "C" {
    static _dispatch_main_q: c_void;
    fn dispatch_sync_f(queue: *const c_void, context: *mut c_void, work: extern "C" fn(*mut c_void));
    fn dispatch_async_f(queue: *const c_void, context: *mut c_void, work: extern "C" fn(*mut c_void));
    fn pthread_main_np() -> i32;
    fn pthread_attr_init(attr: *mut PthreadAttr) -> i32;
    fn pthread_attr_destroy(attr: *mut PthreadAttr) -> i32;
    fn pthread_attr_setstacksize(attr: *mut PthreadAttr, size: usize) -> i32;
    fn pthread_attr_set_qos_class_np(attr: *mut PthreadAttr, qos_class: u32, rel_prio: i32) -> i32;
    fn pthread_create(
        thread: *mut usize,
        attr: *const PthreadAttr,
        start: extern "C" fn(*mut c_void) -> *mut c_void,
        arg: *mut c_void,
    ) -> i32;
    fn pthread_join(thread: usize, retval: *mut *mut c_void) -> i32;
}

static APP_ID: AtomicUsize = AtomicUsize::new(0);
static APP_LAUNCHED: Once = Once::new();
static RUN_GEN: AtomicUsize = AtomicUsize::new(0);
static STOP_REQUESTED: AtomicBool = AtomicBool::new(false);
static VSYNC_SEQ: AtomicU32 = AtomicU32::new(0);
static EVENT_WAKE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());
static EVENT_WAITERS: AtomicU32 = AtomicU32::new(0);
static VSYNC_WAKE: (Mutex<()>, Condvar) = (Mutex::new(()), Condvar::new());

#[inline]
unsafe fn sel(name: &[u8]) -> Sel {
    sel_registerName(name.as_ptr() as *const c_char)
}

#[inline]
unsafe fn cls(name: &[u8]) -> Class {
    objc_getClass(name.as_ptr() as *const c_char)
}

#[inline]
unsafe fn msg0(obj: Id, s: Sel) -> Id {
    let f: unsafe extern "C" fn(Id, Sel) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline]
unsafe fn msg1_id(obj: Id, s: Sel, a: Id) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, Id) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a)
}

#[inline]
unsafe fn msg1_isize(obj: Id, s: Sel, a: isize) -> Id {
    let f: unsafe extern "C" fn(Id, Sel, isize) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a)
}

#[inline]
unsafe fn msg1_bool(obj: Id, s: Sel, a: Bool) {
    let f: unsafe extern "C" fn(Id, Sel, Bool) = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s, a);
}

#[inline]
unsafe fn msg0_f64(obj: Id, s: Sel) -> f64 {
    let f: unsafe extern "C" fn(Id, Sel) -> f64 = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline]
unsafe fn msg0_u16(obj: Id, s: Sel) -> u16 {
    let f: unsafe extern "C" fn(Id, Sel) -> u16 = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline]
unsafe fn msg0_usize(obj: Id, s: Sel) -> usize {
    let f: unsafe extern "C" fn(Id, Sel) -> usize = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline]
unsafe fn msg0_bool(obj: Id, s: Sel) -> bool {
    let f: unsafe extern "C" fn(Id, Sel) -> Bool = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s) != 0
}

#[inline]
unsafe fn msg0_rect(obj: Id, s: Sel) -> NSRect {
    let f: unsafe extern "C" fn(Id, Sel) -> NSRect = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

#[inline]
unsafe fn msg0_point(obj: Id, s: Sel) -> NSPoint {
    let f: unsafe extern "C" fn(Id, Sel) -> NSPoint = std::mem::transmute(objc_msgSend as *const c_void);
    f(obj, s)
}

extern "C" fn stop_app_on_main(raw: *mut c_void) {
    unsafe {
        if raw as usize != RUN_GEN.load(Ordering::Acquire) {
            return;
        }
        let app = APP_ID.load(Ordering::Acquire) as Id;
        if !app.is_null() {
            msg1_id(app, sel(b"stop:\0"), null_mut());
            // Post a dummy application-defined event so [NSApp run] wakes up and exits immediately.
            let ev_cls = cls(b"NSEvent\0");
            let make_ev: unsafe extern "C" fn(
                Class, Sel, u64, NSPoint, u64, f64, isize, Id, i16, isize, isize,
            ) -> Id = std::mem::transmute(objc_msgSend as *const c_void);
            let ev = make_ev(
                ev_cls,
                sel(b"otherEventWithType:location:modifierFlags:timestamp:windowNumber:context:subtype:data1:data2:\0"),
                15,
                NSPoint { x: 0.0, y: 0.0 },
                0,
                0.0,
                0,
                null_mut(),
                0,
                0,
                0,
            );
            let post: unsafe extern "C" fn(Id, Sel, Id, Bool) =
                std::mem::transmute(objc_msgSend as *const c_void);
            post(app, sel(b"postEvent:atStart:\0"), ev, 1);
        }
    }
}

struct AppThreadCtx {
    entry: extern "C" fn() -> i32,
    exit_code: i32,
    notify_main: bool,
    run_gen: usize,
}

extern "C" fn app_thread_entry(arg: *mut c_void) -> *mut c_void {
    unsafe {
        let ctx = &mut *(arg as *mut AppThreadCtx);
        ctx.exit_code = (ctx.entry)();
        if ctx.notify_main {
            STOP_REQUESTED.store(true, Ordering::Release);
            dispatch_async_f(&_dispatch_main_q, ctx.run_gen as *mut c_void, stop_app_on_main);
        }
    }
    null_mut()
}

extern "C" fn display_link_cb(
    _link: *mut c_void,
    _now: *const c_void,
    _out: *const c_void,
    _flags_in: u64,
    _flags_out: *mut u64,
    _user: *mut c_void,
) -> i32 {
    VSYNC_SEQ.fetch_add(1, Ordering::Release);
    VSYNC_WAKE.1.notify_all();
    0
}

fn ensure_view_class() -> Class {
    unsafe {
        let existing = cls(b"NeoWinView\0");
        if !existing.is_null() {
            return existing;
        }
        let superclass = cls(b"NSView\0");
        let view_cls = objc_allocateClassPair(superclass, b"NeoWinView\0".as_ptr() as *const c_char, 0);
        class_addIvar(
            view_cls,
            b"_neowin_shared\0".as_ptr() as *const c_char,
            std::mem::size_of::<*mut c_void>(),
            3,
            b"^v\0".as_ptr() as *const c_char,
        );
        class_addMethod(view_cls, sel(b"acceptsFirstResponder\0"), accepts_first_responder as *const c_void, b"c@:\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"performKeyEquivalent:\0"), on_perform_key_equivalent as *const c_void, b"c@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"keyDown:\0"), on_key_down as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"keyUp:\0"), on_key_up as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"flagsChanged:\0"), on_flags_changed as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"mouseMoved:\0"), on_mouse_move as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"mouseDragged:\0"), on_mouse_move as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"rightMouseDragged:\0"), on_mouse_move as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"otherMouseDragged:\0"), on_mouse_move as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"mouseDown:\0"), on_lmb_down as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"mouseUp:\0"), on_lmb_up as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"rightMouseDown:\0"), on_rmb_down as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"rightMouseUp:\0"), on_rmb_up as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"otherMouseDown:\0"), on_mmb_down as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"otherMouseUp:\0"), on_mmb_up as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"scrollWheel:\0"), on_scroll as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"windowShouldClose:\0"), on_window_should_close as *const c_void, b"c@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"windowDidResize:\0"), on_window_resize as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"windowDidChangeBackingProperties:\0"), on_window_resize as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"draggingEntered:\0"), on_drag_entered as *const c_void, b"Q@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"draggingUpdated:\0"), on_drag_updated as *const c_void, b"Q@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"draggingExited:\0"), on_drag_exited as *const c_void, b"v@:@\0".as_ptr() as *const c_char);
        class_addMethod(view_cls, sel(b"performDragOperation:\0"), on_perform_drag as *const c_void, b"c@:@\0".as_ptr() as *const c_char);
        objc_registerClassPair(view_cls);
        view_cls
    }
}

unsafe fn view_shared(this: Id) -> Option<&'static SharedState> {
    let mut ptr: *mut c_void = null_mut();
    object_getInstanceVariable(this, b"_neowin_shared\0".as_ptr() as *const c_char, &mut ptr);
    if ptr.is_null() { None } else { Some(&*(ptr as *const SharedState)) }
}

extern "C" fn accepts_first_responder(_this: Id, _cmd: Sel) -> Bool { 1 }

fn mac_keycode_to_vk(kc: u16) -> i32 {
    match kc {
        0x00 => 0x41, 0x0B => 0x42, 0x08 => 0x43, 0x02 => 0x44, 0x0E => 0x45,
        0x03 => 0x46, 0x05 => 0x47, 0x04 => 0x48, 0x22 => 0x49, 0x26 => 0x4A,
        0x28 => 0x4B, 0x25 => 0x4C, 0x2E => 0x4D, 0x2D => 0x4E, 0x1F => 0x4F,
        0x23 => 0x50, 0x0C => 0x51, 0x0F => 0x52, 0x01 => 0x53, 0x11 => 0x54,
        0x20 => 0x55, 0x09 => 0x56, 0x0D => 0x57, 0x07 => 0x58, 0x10 => 0x59,
        0x06 => 0x5A,
        0x1D => 0x30, 0x12 => 0x31, 0x13 => 0x32, 0x14 => 0x33, 0x15 => 0x34,
        0x17 => 0x35, 0x16 => 0x36, 0x1A => 0x37, 0x1C => 0x38, 0x19 => 0x39,
        0x33 => 0x08, 0x30 => 0x09, 0x24 => 0x0D, 0x35 => 0x1B, 0x31 => 0x20,
        0x7B => 0x25, 0x7E => 0x26, 0x7C => 0x27, 0x7D => 0x28, 0x75 => 0x2E,
        0x73 => 0x24, 0x77 => 0x23, 0x74 => 0x21, 0x79 => 0x22,
        0x7A => 0x70, 0x78 => 0x71, 0x63 => 0x72, 0x76 => 0x73, 0x60 => 0x74,
        0x61 => 0x75, 0x62 => 0x76, 0x64 => 0x77, 0x65 => 0x78, 0x6D => 0x79,
        0x67 => 0x7A, 0x6F => 0x7B,
        // US ANSI OEM punctuation keys
        0x32 => 0xC0, // Grave / Backtick (`)
        0x2B => 0xBC, // Comma (,)
        0x2F => 0xBE, // Period (.)
        0x2C => 0xBF, // Slash (/)
        0x29 => 0xBA, // Semicolon (;)
        0x27 => 0xDE, // Quote (')
        0x1B => 0xBD, // Minus (-)
        0x18 => 0xBB, // Equal (=)
        0x21 => 0xDB, // Left Bracket ([)
        0x1E => 0xDD, // Right Bracket (])
        0x2A => 0xDC, // Backslash (\)
        _ => -1,
    }
}

fn sync_mac_modifiers(s: &SharedState, mods: usize) {
    let shift = (mods & (1 << 17)) != 0;
    let ctrl = (mods & ((1 << 18) | (1 << 20))) != 0;
    let alt = (mods & (1 << 19)) != 0;
    let cur = s.key_down[0].load(Ordering::Relaxed);
    for (vk, down) in [(0x10, shift), (0x11, ctrl), (0x12, alt)] {
        if ((cur & (1u64 << vk)) != 0) != down {
            s.set_key(vk, down);
        }
    }
}

pub(crate) fn sync_cmd_held_keys(s: &SharedState) {
    for w in 0..2 {
        let mut bits = s.cmd_held_kc[w].load(Ordering::Relaxed);
        while bits != 0 {
            let tz = bits.trailing_zeros() as usize;
            let bit = 1u64 << tz;
            let kc = (w * 64 + tz) as u16;
            if unsafe { CGEventSourceKeyState(0, kc) } == 0 {
                s.cmd_held_kc[w].fetch_and(!bit, Ordering::Relaxed);
                let vk = mac_keycode_to_vk(kc);
                if vk >= 0 {
                    s.set_key(vk, false);
                }
            }
            bits &= bits - 1;
        }
    }
}

extern "C" fn on_perform_key_equivalent(this: Id, _cmd: Sel, ev: Id) -> Bool {
    unsafe {
        let mods = msg0_usize(ev, sel(b"modifierFlags\0"));
        if (mods & ((1 << 18) | (1 << 20))) == 0 {
            return 0;
        }
        let kc = msg0_u16(ev, sel(b"keyCode\0"));
        let vk = mac_keycode_to_vk(kc);
        if vk < 0 {
            return 0;
        }
        if let Some(s) = view_shared(this) {
            sync_mac_modifiers(s, mods);
            s.set_key(vk, true);
            // AppKit does not send keyUp: for Command-modified keys; track hardware
            // keycode so sync_cmd_held_keys releases key_down as soon as the key is lifted.
            if (mods & (1 << 20)) != 0 && kc < 128 {
                let word = (kc >> 6) as usize;
                let bit = 1u64 << (kc & 63);
                s.cmd_held_kc[word].fetch_or(bit, Ordering::Relaxed);
            }
            return 1;
        }
        0
    }
}

extern "C" fn on_key_down(this: Id, _cmd: Sel, ev: Id) {
    unsafe {
        if let Some(s) = view_shared(this) {
            let mods = msg0_usize(ev, sel(b"modifierFlags\0"));
            sync_mac_modifiers(s, mods);
            s.set_key(mac_keycode_to_vk(msg0_u16(ev, sel(b"keyCode\0"))), true);
            // Skip Control (1<<18) and Command (1<<20) shortcuts so Cmd+C / Ctrl+A don't emit chars.
            if (mods & ((1 << 18) | (1 << 20))) == 0 {
                let chars = msg0(ev, sel(b"characters\0"));
                if !chars.is_null() {
                    let utf8 = msg0(chars, sel(b"UTF8String\0")) as *const c_char;
                    if !utf8.is_null() {
                        if let Ok(txt) = std::ffi::CStr::from_ptr(utf8).to_str() {
                            for ch in txt.chars() {
                                let cp = ch as u32;
                                if cp >= 0x20 && cp != 0x7F && !(0xF700..=0xF8FF).contains(&cp) {
                                    s.push_char(cp);
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

extern "C" fn on_key_up(this: Id, _cmd: Sel, ev: Id) {
    unsafe {
        if let Some(s) = view_shared(this) {
            s.set_key(mac_keycode_to_vk(msg0_u16(ev, sel(b"keyCode\0"))), false);
        }
    }
}

extern "C" fn on_flags_changed(this: Id, _cmd: Sel, ev: Id) {
    unsafe {
        if let Some(s) = view_shared(this) {
            let mods = msg0_usize(ev, sel(b"modifierFlags\0"));
            sync_mac_modifiers(s, mods);
        }
    }
}

extern "C" fn on_mouse_move(this: Id, _cmd: Sel, ev: Id) {
    unsafe {
        if let Some(s) = view_shared(this) {
            let pt = msg0_point(ev, sel(b"locationInWindow\0"));
            let bounds = msg0_rect(this, sel(b"bounds\0"));
            let x = pt.x.round() as i32;
            let y = (bounds.size.height - pt.y).round() as i32;
            s.set_mouse_pos(x, y);
        }
    }
}

extern "C" fn on_lmb_down(this: Id, _cmd: Sel, ev: Id) {
    on_mouse_move(this, _cmd, ev);
    unsafe { if let Some(s) = view_shared(this) { s.set_mouse_button(0, true); } }
}
extern "C" fn on_lmb_up(this: Id, _cmd: Sel, ev: Id) {
    on_mouse_move(this, _cmd, ev);
    unsafe { if let Some(s) = view_shared(this) { s.set_mouse_button(0, false); } }
}
extern "C" fn on_rmb_down(this: Id, _cmd: Sel, ev: Id) {
    on_mouse_move(this, _cmd, ev);
    unsafe { if let Some(s) = view_shared(this) { s.set_mouse_button(1, true); } }
}
extern "C" fn on_rmb_up(this: Id, _cmd: Sel, ev: Id) {
    on_mouse_move(this, _cmd, ev);
    unsafe { if let Some(s) = view_shared(this) { s.set_mouse_button(1, false); } }
}
extern "C" fn on_mmb_down(this: Id, _cmd: Sel, ev: Id) {
    on_mouse_move(this, _cmd, ev);
    unsafe { if let Some(s) = view_shared(this) { s.set_mouse_button(2, true); } }
}
extern "C" fn on_mmb_up(this: Id, _cmd: Sel, ev: Id) {
    on_mouse_move(this, _cmd, ev);
    unsafe { if let Some(s) = view_shared(this) { s.set_mouse_button(2, false); } }
}

const NS_EVENT_PHASE_BEGAN: usize = 1 << 0;
const NS_EVENT_PHASE_STATIONARY: usize = 1 << 1;
const NS_EVENT_PHASE_CHANGED: usize = 1 << 2;
const NS_EVENT_PHASE_ENDED: usize = 1 << 3;
const NS_EVENT_PHASE_CANCELLED: usize = 1 << 4;
const NS_EVENT_PHASE_MAY_BEGIN: usize = 1 << 5;

extern "C" fn on_scroll(this: Id, _cmd: Sel, ev: Id) {
    on_mouse_move(this, _cmd, ev);
    unsafe {
        if let Some(s) = view_shared(this) {
            let dx = msg0_f64(ev, sel(b"scrollingDeltaX\0")) as f32;
            let dy = msg0_f64(ev, sel(b"scrollingDeltaY\0")) as f32;
            let raw_phase = msg0_usize(ev, sel(b"phase\0"));
            let raw_momentum = msg0_usize(ev, sel(b"momentumPhase\0"));
            let precise = msg0_bool(ev, sel(b"hasPreciseScrollingDeltas\0"));
            let timestamp = msg0_f64(ev, sel(b"timestamp\0"));
            let phase = match (raw_phase, raw_momentum) {
                (_, NS_EVENT_PHASE_BEGAN) => ScrollPhase::MomentumBegan,
                (_, NS_EVENT_PHASE_CHANGED) => ScrollPhase::MomentumChanged,
                (_, NS_EVENT_PHASE_ENDED) | (_, NS_EVENT_PHASE_CANCELLED) => ScrollPhase::MomentumEnded,
                (NS_EVENT_PHASE_BEGAN, _) | (NS_EVENT_PHASE_MAY_BEGIN, _) => ScrollPhase::Began,
                (NS_EVENT_PHASE_CHANGED, _) | (NS_EVENT_PHASE_STATIONARY, _) => ScrollPhase::Changed,
                (NS_EVENT_PHASE_ENDED, _) | (NS_EVENT_PHASE_CANCELLED, _) => ScrollPhase::Ended,
                _ => ScrollPhase::None,
            };
            s.push_scroll_event(ScrollEvent {
                delta_x: dx,
                delta_y: dy,
                phase,
                precise: i32::from(precise),
                timestamp,
            });
        }
    }
}

const NS_DRAG_OPERATION_NONE: usize = 0;
const NS_DRAG_OPERATION_COPY: usize = 1;

unsafe fn extract_drag_paths(sender: Id) -> Vec<String> {
    let mut out = Vec::new();
    let pb = msg0(sender, sel(b"draggingPasteboard\0"));
    if pb.is_null() {
        return out;
    }
    let items = msg0(pb, sel(b"pasteboardItems\0"));
    if items.is_null() {
        return out;
    }
    let ns_str_f: unsafe extern "C" fn(Class, Sel, *const c_char) -> Id =
        std::mem::transmute(objc_msgSend as *const c_void);
    let file_url_type = ns_str_f(
        cls(b"NSString\0"),
        sel(b"stringWithUTF8String:\0"),
        b"public.file-url\0".as_ptr() as *const c_char,
    );
    let url_cls = cls(b"NSURL\0");
    let count = msg0_usize(items, sel(b"count\0"));
    for i in 0..count {
        let item = msg1_isize(items, sel(b"objectAtIndex:\0"), i as isize);
        if item.is_null() {
            continue;
        }
        let url_str = msg1_id(item, sel(b"stringForType:\0"), file_url_type);
        if url_str.is_null() {
            continue;
        }
        let url = msg1_id(url_cls, sel(b"URLWithString:\0"), url_str);
        if url.is_null() {
            continue;
        }
        let resolved = msg0(url, sel(b"filePathURL\0"));
        let target = if resolved.is_null() { url } else { resolved };
        let path_ns = msg0(target, sel(b"path\0"));
        if path_ns.is_null() {
            continue;
        }
        let utf8 = msg0(path_ns, sel(b"UTF8String\0")) as *const c_char;
        if !utf8.is_null() {
            if let Ok(s) = CStr::from_ptr(utf8).to_str() {
                out.push(s.to_string());
            }
        }
    }
    out
}

unsafe fn drag_point(this: Id, sender: Id) -> (i32, i32) {
    let pt = msg0_point(sender, sel(b"draggingLocation\0"));
    let bounds = msg0_rect(this, sel(b"bounds\0"));
    (pt.x.round() as i32, (bounds.size.height - pt.y).round() as i32)
}

extern "C" fn on_drag_entered(this: Id, _cmd: Sel, sender: Id) -> usize {
    unsafe {
        if let Some(s) = view_shared(this) {
            let paths = extract_drag_paths(sender);
            if !paths.is_empty() {
                let (x, y) = drag_point(this, sender);
                s.set_drop_hover(x, y, 0, paths);
                return NS_DRAG_OPERATION_COPY;
            }
        }
    }
    NS_DRAG_OPERATION_NONE
}

extern "C" fn on_drag_updated(this: Id, _cmd: Sel, sender: Id) -> usize {
    unsafe {
        if let Some(s) = view_shared(this) {
            if s.drop.hover_active.load(Ordering::Acquire) {
                let (x, y) = drag_point(this, sender);
                s.update_drop_hover(x, y, 0);
                return NS_DRAG_OPERATION_COPY;
            }
        }
    }
    NS_DRAG_OPERATION_NONE
}

extern "C" fn on_drag_exited(this: Id, _cmd: Sel, _sender: Id) {
    unsafe {
        if let Some(s) = view_shared(this) {
            s.clear_drop_hover();
        }
    }
}

extern "C" fn on_perform_drag(this: Id, _cmd: Sel, sender: Id) -> Bool {
    unsafe {
        if let Some(s) = view_shared(this) {
            let paths = extract_drag_paths(sender);
            if !paths.is_empty() {
                let (x, y) = drag_point(this, sender);
                s.push_drop(x, y, 0, paths);
                return 1;
            }
            s.clear_drop_hover();
        }
    }
    0
}

extern "C" fn on_window_should_close(this: Id, _cmd: Sel, _sender: Id) -> Bool {
    unsafe {
        if let Some(s) = view_shared(this) {
            s.open.store(false, Ordering::Relaxed);
            s.bump_event();
        }
    }
    0
}

extern "C" fn on_window_resize(this: Id, _cmd: Sel, _notif: Id) {
    unsafe {
        if let Some(s) = view_shared(this) {
            let win = msg0(this, sel(b"window\0"));
            let scale = if !win.is_null() {
                msg0_f64(win, sel(b"backingScaleFactor\0")).round().max(1.0) as i32
            } else {
                1
            };
            let bounds = msg0_rect(this, sel(b"bounds\0"));
            let sw = (bounds.size.width * scale as f64).round().max(1.0) as i32;
            let sh = (bounds.size.height * scale as f64).round().max(1.0) as i32;
            s.set_size(sw, sh, scale);
        }
    }
}

unsafe fn spawn_app_thread(ctx: &mut AppThreadCtx) -> usize {
    let mut attr: PthreadAttr = std::mem::zeroed();
    pthread_attr_init(&mut attr);
    pthread_attr_setstacksize(&mut attr, 8 * 1024 * 1024);
    // AppKit main thread stays USER_INTERACTIVE; UI layout/render worker starts on E-cluster
    // (QOS_CLASS_UTILITY = 0x11) and escalates dynamically via `rt_ui_power_frame_report`.
    const QOS_CLASS_UTILITY: u32 = 0x11;
    pthread_attr_set_qos_class_np(&mut attr, QOS_CLASS_UTILITY, 0);
    let mut tid: usize = 0;
    let rc = pthread_create(
        &mut tid,
        &attr,
        app_thread_entry,
        ctx as *mut AppThreadCtx as *mut c_void,
    );
    pthread_attr_destroy(&mut attr);
    assert_eq!(rc, 0, "neowin: failed to spawn macOS app thread");
    tid
}

pub fn run_main(entry: extern "C" fn() -> i32) -> i32 {
    unsafe {
        // AppKit hard-traps (`NSUpdateCycleInitialize() is called off the main thread`) if
        // `-[NSApplication run]` is invoked off OS Thread 0 (e.g. inside `cargo test` worker
        // threads). Run `entry` on the app pthread without initializing NSApplication.
        if pthread_main_np() == 0 {
            let mut ctx = AppThreadCtx {
                entry,
                exit_code: 0,
                notify_main: false,
                run_gen: 0,
            };
            let tid = spawn_app_thread(&mut ctx);
            pthread_join(tid, null_mut());
            return ctx.exit_code;
        }

        let app = msg0(cls(b"NSApplication\0"), sel(b"sharedApplication\0"));
        let run_gen = RUN_GEN.fetch_add(1, Ordering::AcqRel).wrapping_add(1);
        STOP_REQUESTED.store(false, Ordering::Release);
        APP_ID.store(app as usize, Ordering::Release);
        APP_LAUNCHED.call_once(|| {
            msg1_isize(app, sel(b"setActivationPolicy:\0"), 0);
            msg0(app, sel(b"finishLaunching\0"));
        });

        let mut dlink: *mut c_void = null_mut();
        if CVDisplayLinkCreateWithActiveCGDisplays(&mut dlink) == 0 && !dlink.is_null() {
            CVDisplayLinkSetOutputCallback(dlink, display_link_cb, null_mut());
            CVDisplayLinkStart(dlink);
        }

        let mut ctx = AppThreadCtx {
            entry,
            exit_code: 0,
            notify_main: true,
            run_gen,
        };
        let tid = spawn_app_thread(&mut ctx);

        if !STOP_REQUESTED.load(Ordering::Acquire) {
            msg0(app, sel(b"run\0"));
        }
        pthread_join(tid, null_mut());

        if !dlink.is_null() {
            CVDisplayLinkStop(dlink);
            CVDisplayLinkRelease(dlink);
        }
        RUN_GEN.fetch_add(1, Ordering::AcqRel);
        APP_ID.store(0, Ordering::Release);
        ctx.exit_code
    }
}

#[repr(C)]
struct DispatchCtx {
    f: extern "C" fn(*mut u8),
    data: *mut u8,
}

extern "C" fn dispatch_trampoline(raw: *mut c_void) {
    unsafe {
        let ctx = &*(raw as *const DispatchCtx);
        (ctx.f)(ctx.data);
    }
}

pub fn dispatch_main_sync(f: extern "C" fn(*mut u8), data: *mut u8) {
    unsafe {
        if pthread_main_np() != 0 {
            f(data);
            return;
        }
        assert!(
            APP_ID.load(Ordering::Acquire) != 0,
            "neowin: cannot dispatch to the macOS main thread without an active NSApplication event loop (run_main must be called on OS Thread 0)"
        );
        let mut ctx = DispatchCtx { f, data };
        dispatch_sync_f(&_dispatch_main_q, &mut ctx as *mut DispatchCtx as *mut c_void, dispatch_trampoline);
    }
}

pub fn wake_event_waiters(_seq: &AtomicU32) {
    std::sync::atomic::fence(Ordering::SeqCst);
    if EVENT_WAITERS.load(Ordering::Relaxed) == 0 {
        return;
    }
    let _guard = EVENT_WAKE.0.lock().unwrap();
    EVENT_WAKE.1.notify_all();
}

pub fn wait_event(seq: &AtomicU32, expected: u32, timeout_ms: i32) {
    if seq.load(Ordering::Acquire) != expected {
        return;
    }
    let guard = EVENT_WAKE.0.lock().unwrap();
    EVENT_WAITERS.fetch_add(1, Ordering::Relaxed);
    std::sync::atomic::fence(Ordering::SeqCst);
    if seq.load(Ordering::Acquire) == expected {
        if timeout_ms < 0 {
            drop(EVENT_WAKE.1.wait(guard));
        } else {
            drop(EVENT_WAKE.1.wait_timeout(guard, Duration::from_millis(timeout_ms as u64)));
        }
    }
    EVENT_WAITERS.fetch_sub(1, Ordering::Relaxed);
}

const KIO_SURFACE_LOCK_READ_ONLY: u32 = 1;

struct IoSurfaceSlot {
    surface: *mut c_void,
    full_dirty: bool,
    dirty_rects: Vec<Rect>,
}

fn record_dirty_rect(list: &mut Vec<Rect>, full: &mut bool, r: Rect, fb_w: i32, fb_h: i32) {
    if *full {
        return;
    }
    let x0 = r.x.max(0);
    let y0 = r.y.max(0);
    let x1 = (r.x + r.w).clamp(0, fb_w);
    let y1 = (r.y + r.h).clamp(0, fb_h);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let clamped = Rect { x: x0, y: y0, w: x1 - x0, h: y1 - y0 };
    if clamped.w == fb_w && clamped.h == fb_h {
        *full = true;
        list.clear();
        return;
    }
    for existing in list.iter_mut() {
        let ex1 = existing.x + existing.w;
        let ey1 = existing.y + existing.h;
        if x0 >= existing.x && y0 >= existing.y && x1 <= ex1 && y1 <= ey1 {
            return;
        }
        if existing.x >= x0 && existing.y >= y0 && ex1 <= x1 && ey1 <= y1 {
            *existing = clamped;
            return;
        }
    }
    if list.len() >= 32 {
        *full = true;
        list.clear();
    } else {
        list.push(clamped);
    }
}

pub(crate) struct PlatformWindow {
    ns_window: Id,
    ns_view: Id,
    shared: Arc<SharedState>,
    gpu: bool,
    fb: Vec<u32>,
    surfaces: Vec<IoSurfaceSlot>,
    front_surface: Option<usize>,
    back_surface: Option<usize>,
    back_base: *mut u32,
    fb_w: i32,
    fb_h: i32,
}

unsafe fn create_io_surface(w: i32, h: i32) -> *mut c_void {
    const KCF_NUMBER_SINT32_TYPE: isize = 3;
    const BGRA_FOURCC: i32 = 0x4247_5241; // 'BGRA' (little-endian ARGB8888)
    let dict = CFDictionaryCreateMutable(
        null(),
        5,
        &kCFTypeDictionaryKeyCallBacks as *const c_void,
        &kCFTypeDictionaryValueCallBacks as *const c_void,
    );
    if dict.is_null() {
        return null_mut();
    }
    let bpe: i32 = 4;
    let bpr: i32 = w * 4;
    let pairs: [(*const c_void, i32); 5] = [
        (kIOSurfaceWidth, w),
        (kIOSurfaceHeight, h),
        (kIOSurfaceBytesPerElement, bpe),
        (kIOSurfaceBytesPerRow, bpr),
        (kIOSurfacePixelFormat, BGRA_FOURCC),
    ];
    for (k, v) in pairs {
        let num = CFNumberCreate(null(), KCF_NUMBER_SINT32_TYPE, &v as *const i32 as *const c_void);
        if !num.is_null() {
            CFDictionarySetValue(dict, k, num);
            CFRelease(num);
        }
    }
    let surf = IOSurfaceCreate(dict);
    CFRelease(dict);
    if surf.is_null() {
        return null_mut();
    }
    if IOSurfaceGetBytesPerRow(surf) != bpr as usize {
        CFRelease(surf);
        return null_mut();
    }
    surf
}

#[repr(C)]
struct CreateArgs {
    title_ptr: *const u8,
    title_len: usize,
    width: i32,
    height: i32,
    shared: *const SharedState,
    out_win: Id,
    out_view: Id,
    out_scale: i32,
    out_sw: i32,
    out_sh: i32,
}

extern "C" fn create_on_main(raw: *mut u8) {
    unsafe {
        let args = &mut *(raw as *mut CreateArgs);
        let rect = NSRect {
            origin: NSPoint { x: 0.0, y: 0.0 },
            size: NSSize { width: args.width as f64, height: args.height as f64 },
        };
        let win_alloc = msg0(cls(b"NSWindow\0"), sel(b"alloc\0"));
        let init_win: unsafe extern "C" fn(Id, Sel, NSRect, u64, u64, Bool) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        // Titled | Closable | Miniaturizable | Resizable = 15, BackingStoreBuffered = 2
        let win = init_win(
            win_alloc,
            sel(b"initWithContentRect:styleMask:backing:defer:\0"),
            rect,
            15,
            2,
            0,
        );

        let title_bytes = std::slice::from_raw_parts(args.title_ptr, args.title_len);
        let mut cbuf = Vec::with_capacity(title_bytes.len() + 1);
        cbuf.extend_from_slice(title_bytes);
        cbuf.push(0);
        let ns_str_f: unsafe extern "C" fn(Class, Sel, *const c_char) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        let title_ns = ns_str_f(
            cls(b"NSString\0"),
            sel(b"stringWithUTF8String:\0"),
            CStr::from_bytes_with_nul_unchecked(&cbuf).as_ptr(),
        );
        msg1_id(win, sel(b"setTitle:\0"), title_ns);

        let view_cls = ensure_view_class();
        let view_alloc = msg0(view_cls, sel(b"alloc\0"));
        let init_view: unsafe extern "C" fn(Id, Sel, NSRect) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        let view = init_view(view_alloc, sel(b"initWithFrame:\0"), rect);
        object_setInstanceVariable(
            view,
            b"_neowin_shared\0".as_ptr() as *const c_char,
            args.shared as *mut c_void,
        );
        msg1_bool(view, sel(b"setWantsLayer:\0"), 1);
        // NSViewLayerContentsPlacementTopLeft = 11: avoid stretching stale frames during resize
        msg1_isize(view, sel(b"setLayerContentsPlacement:\0"), 11);
        let file_url_type = ns_str_f(
            cls(b"NSString\0"),
            sel(b"stringWithUTF8String:\0"),
            b"public.file-url\0".as_ptr() as *const c_char,
        );
        let drag_types = msg1_id(cls(b"NSArray\0"), sel(b"arrayWithObject:\0"), file_url_type);
        msg1_id(view, sel(b"registerForDraggedTypes:\0"), drag_types);

        msg1_id(win, sel(b"setContentView:\0"), view);
        msg1_id(win, sel(b"setDelegate:\0"), view);
        msg1_bool(win, sel(b"setAcceptsMouseMovedEvents:\0"), 1);
        msg0(win, sel(b"center\0"));
        msg1_id(win, sel(b"makeKeyAndOrderFront:\0"), null_mut());
        msg1_id(win, sel(b"makeFirstResponder:\0"), view);

        let app = APP_ID.load(Ordering::Acquire) as Id;
        if !app.is_null() {
            msg1_bool(app, sel(b"activateIgnoringOtherApps:\0"), 1);
        }

        let scale = msg0_f64(win, sel(b"backingScaleFactor\0")).round().max(1.0) as i32;
        let bounds = msg0_rect(view, sel(b"bounds\0"));
        args.out_win = win;
        args.out_view = view;
        args.out_scale = scale;
        args.out_sw = (bounds.size.width * scale as f64).round().max(1.0) as i32;
        args.out_sh = (bounds.size.height * scale as f64).round().max(1.0) as i32;
    }
}

#[repr(C)]
struct PresentArgs {
    view: Id,
    pixels: *const u32,
    io_surface: *mut c_void,
    w: usize,
    h: usize,
}

extern "C" fn present_on_main(raw: *mut u8) {
    unsafe {
        let args = &*(raw as *const PresentArgs);
        let layer = msg0(args.view, sel(b"layer\0"));
        if layer.is_null() {
            return;
        }
        let win = msg0(args.view, sel(b"window\0"));
        let scale = if !win.is_null() {
            msg0_f64(win, sel(b"backingScaleFactor\0")).round().max(1.0) as i32
        } else {
            1
        };
        let bounds = msg0_rect(args.view, sel(b"bounds\0"));
        let cur_w = (bounds.size.width * scale as f64).round().max(1.0) as usize;
        let cur_h = (bounds.size.height * scale as f64).round().max(1.0) as usize;
        if args.w != cur_w || args.h != cur_h {
            return;
        }
        if !args.io_surface.is_null() {
            // Atomic swap to a distinct backbuffer IOSurface (never cleared to nil, never written while displayed).
            let cat = cls(b"CATransaction\0");
            msg0(cat, sel(b"begin\0"));
            msg1_bool(cat, sel(b"setDisableActions:\0"), 1);
            msg1_id(layer, sel(b"setContents:\0"), args.io_surface);
            msg0(cat, sel(b"commit\0"));
            return;
        }
        let cs = CGColorSpaceCreateDeviceRGB();
        let provider = CGDataProviderCreateWithData(
            null_mut(),
            args.pixels as *const c_void,
            args.w * args.h * 4,
            null(),
        );
        let img = CGImageCreate(
            args.w,
            args.h,
            8,
            32,
            args.w * 4,
            cs,
            KCG_BITMAP_BYTE_ORDER_32_LITTLE | KCG_IMAGE_ALPHA_NONE_SKIP_FIRST,
            provider,
            null(),
            false,
            0,
        );
        let cat = cls(b"CATransaction\0");
        msg0(cat, sel(b"begin\0"));
        msg1_bool(cat, sel(b"setDisableActions:\0"), 1);
        msg1_id(layer, sel(b"setContents:\0"), img);
        msg0(cat, sel(b"commit\0"));
        msg0(cat, sel(b"flush\0"));
        CGImageRelease(img);
        CGDataProviderRelease(provider);
        CGColorSpaceRelease(cs);
    }
}

#[repr(C)]
struct DestroyArgs {
    win: Id,
    view: Id,
}

extern "C" fn destroy_on_main(raw: *mut u8) {
    unsafe {
        let args = &*(raw as *const DestroyArgs);
        if !args.view.is_null() {
            msg0(args.view, sel(b"unregisterDraggedTypes\0"));
            object_setInstanceVariable(args.view, b"_neowin_shared\0".as_ptr() as *const c_char, null_mut());
        }
        if !args.win.is_null() {
            msg1_id(args.win, sel(b"setDelegate:\0"), null_mut());
            msg0(args.win, sel(b"close\0"));
        }
    }
}

struct SetTitleArgs {
    win: Id,
    title: Box<str>,
}

extern "C" fn set_title_on_main(raw: *mut c_void) {
    unsafe {
        let args = Box::from_raw(raw as *mut SetTitleArgs);
        if args.win.is_null() {
            return;
        }
        const NS_UTF8_STRING_ENCODING: usize = 4;
        let alloc = msg0(cls(b"NSString\0"), sel(b"alloc\0"));
        let init_f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
            std::mem::transmute(objc_msgSend as *const c_void);
        let title_ns = init_f(
            alloc,
            sel(b"initWithBytes:length:encoding:\0"),
            args.title.as_ptr() as *const c_void,
            args.title.len(),
            NS_UTF8_STRING_ENCODING,
        );
        if !title_ns.is_null() {
            msg1_id(args.win, sel(b"setTitle:\0"), title_ns);
            msg0(title_ns, sel(b"release\0"));
        }
    }
}

impl PlatformWindow {
    pub fn create(title: &str, width: i32, height: i32, gpu: bool) -> Self {
        let shared = Arc::new(SharedState::new(width, height, 1));
        let mut args = CreateArgs {
            title_ptr: title.as_ptr(),
            title_len: title.len(),
            width,
            height,
            shared: &*shared as *const SharedState,
            out_win: null_mut(),
            out_view: null_mut(),
            out_scale: 1,
            out_sw: 0,
            out_sh: 0,
        };
        dispatch_main_sync(create_on_main, &mut args as *mut CreateArgs as *mut u8);
        let sw = args.out_sw.max(1);
        let sh = args.out_sh.max(1);
        shared.set_size(sw, sh, args.out_scale);

        let mut win = Self {
            ns_window: args.out_win,
            ns_view: args.out_view,
            shared,
            gpu,
            fb: Vec::new(),
            surfaces: Vec::new(),
            front_surface: None,
            back_surface: None,
            back_base: null_mut(),
            fb_w: 0,
            fb_h: 0,
        };
        if !gpu {
            win.sync_framebuffer(sw, sh);
        }
        win
    }

    #[inline]
    pub fn shared(&self) -> &SharedState {
        &self.shared
    }

    #[inline]
    pub fn shared_arc(&self) -> Arc<SharedState> {
        Arc::clone(&self.shared)
    }

    #[inline]
    pub fn native_handle(&self) -> usize {
        self.ns_view as usize
    }

    #[inline]
    pub fn framebuffer_ptr(&mut self) -> *mut u32 {
        if self.surfaces.is_empty() {
            return self.fb.as_mut_ptr();
        }
        if self.back_surface.is_some() {
            return self.back_base;
        }
        self.acquire_backbuffer()
    }

    fn unlock_backbuffer(&mut self) -> Option<usize> {
        let idx = self.back_surface.take()?;
        self.back_base = null_mut();
        unsafe {
            IOSurfaceUnlock(self.surfaces[idx].surface, 0, null_mut());
        }
        Some(idx)
    }

    fn release_surfaces(&mut self) {
        self.unlock_backbuffer();
        for slot in self.surfaces.drain(..) {
            if !slot.surface.is_null() {
                unsafe { CFRelease(slot.surface); }
            }
        }
        self.front_surface = None;
    }

    fn acquire_backbuffer(&mut self) -> *mut u32 {
        let target_idx = (0..self.surfaces.len())
            .find(|&i| {
                Some(i) != self.front_surface
                    && unsafe { IOSurfaceIsInUse(self.surfaces[i].surface) == 0 }
            })
            .or_else(|| {
                // Lazily allocate a 2nd surface on first swap (and a 3rd only if both are in use).
                if self.surfaces.len() < 3 {
                    let surf = unsafe { create_io_surface(self.fb_w, self.fb_h) };
                    if !surf.is_null() {
                        let idx = self.surfaces.len();
                        self.surfaces.push(IoSurfaceSlot {
                            surface: surf,
                            full_dirty: self.front_surface.is_some(),
                            dirty_rects: Vec::new(),
                        });
                        return Some(idx);
                    }
                }
                (0..self.surfaces.len()).find(|&i| Some(i) != self.front_surface)
            })
            .unwrap_or(0);

        let dst_surf = self.surfaces[target_idx].surface;
        unsafe {
            assert_eq!(IOSurfaceLock(dst_surf, 0, null_mut()), 0);
            let dst_base = IOSurfaceGetBaseAddress(dst_surf) as *mut u32;
            if let Some(front_idx) = self.front_surface {
                if front_idx != target_idx
                    && (self.surfaces[target_idx].full_dirty
                        || !self.surfaces[target_idx].dirty_rects.is_empty())
                {
                    let src_surf = self.surfaces[front_idx].surface;
                    if IOSurfaceLock(src_surf, KIO_SURFACE_LOCK_READ_ONLY, null_mut()) == 0 {
                        let src_base = IOSurfaceGetBaseAddress(src_surf) as *const u32;
                        let fb_w = self.fb_w as usize;
                        let total = fb_w * (self.fb_h as usize);
                        let slot = &mut self.surfaces[target_idx];
                        if slot.full_dirty {
                            std::ptr::copy_nonoverlapping(src_base, dst_base, total);
                        } else {
                            for r in &slot.dirty_rects {
                                let x0 = r.x as usize;
                                let y0 = r.y as usize;
                                let rw = r.w as usize;
                                let y1 = y0 + (r.h as usize);
                                for y in y0..y1 {
                                    let off = y * fb_w + x0;
                                    std::ptr::copy_nonoverlapping(
                                        src_base.add(off),
                                        dst_base.add(off),
                                        rw,
                                    );
                                }
                            }
                        }
                        slot.full_dirty = false;
                        slot.dirty_rects.clear();
                        IOSurfaceUnlock(src_surf, KIO_SURFACE_LOCK_READ_ONLY, null_mut());
                    }
                }
            }
            self.back_surface = Some(target_idx);
            self.back_base = dst_base;
            dst_base
        }
    }

    pub fn sync_framebuffer(&mut self, w: i32, h: i32) {
        if self.gpu || w <= 0 || h <= 0 || (w == self.fb_w && h == self.fb_h) {
            return;
        }
        self.release_surfaces();
        let surf = unsafe { create_io_surface(w, h) };
        if !surf.is_null() {
            self.surfaces.push(IoSurfaceSlot {
                surface: surf,
                full_dirty: false,
                dirty_rects: Vec::new(),
            });
            self.fb.clear();
        } else {
            self.fb.resize((w as usize) * (h as usize), 0);
        }
        self.fb_w = w;
        self.fb_h = h;
    }

    pub fn present(&mut self, rects: &[Rect]) {
        if self.gpu || self.ns_view.is_null() || (self.surfaces.is_empty() && self.fb.is_empty()) {
            return;
        }
        let mut present_surface: *mut c_void = null_mut();
        if !self.surfaces.is_empty() {
            let Some(target_idx) = self.unlock_backbuffer() else {
                return;
            };
            let fb_w = self.fb_w;
            let fb_h = self.fb_h;
            for (i, slot) in self.surfaces.iter_mut().enumerate() {
                if i == target_idx {
                    slot.full_dirty = false;
                    slot.dirty_rects.clear();
                } else if rects.is_empty() {
                    slot.full_dirty = true;
                    slot.dirty_rects.clear();
                } else {
                    for &r in rects {
                        record_dirty_rect(&mut slot.dirty_rects, &mut slot.full_dirty, r, fb_w, fb_h);
                    }
                }
            }
            present_surface = self.surfaces[target_idx].surface;
            self.front_surface = Some(target_idx);
        }
        let mut args = PresentArgs {
            view: self.ns_view,
            pixels: self.fb.as_ptr(),
            io_surface: present_surface,
            w: self.fb_w as usize,
            h: self.fb_h as usize,
        };
        dispatch_main_sync(present_on_main, &mut args as *mut PresentArgs as *mut u8);
    }

    pub fn signal_present(&self) {}

    pub fn wait_for_vsync(&self) {
        let cur = VSYNC_SEQ.load(Ordering::Acquire);
        let guard = VSYNC_WAKE.0.lock().unwrap();
        if VSYNC_SEQ.load(Ordering::Acquire) == cur {
            let _ = VSYNC_WAKE.1.wait_timeout(guard, Duration::from_millis(32));
        }
    }

    pub fn set_title(&mut self, title: &str) {
        if self.ns_window.is_null() {
            return;
        }
        let args = Box::into_raw(Box::new(SetTitleArgs {
            win: self.ns_window,
            title: title.into(),
        })) as *mut c_void;
        unsafe {
            if pthread_main_np() != 0 {
                set_title_on_main(args);
            } else {
                dispatch_async_f(&_dispatch_main_q, args, set_title_on_main);
            }
        }
    }

    pub fn close(&mut self) {
        self.shared.open.store(false, Ordering::Relaxed);
        self.shared.bump_event();
    }
}

impl Drop for PlatformWindow {
    fn drop(&mut self) {
        let mut args = DestroyArgs { win: self.ns_window, view: self.ns_view };
        self.ns_window = null_mut();
        self.ns_view = null_mut();
        if !args.win.is_null() {
            dispatch_main_sync(destroy_on_main, &mut args as *mut DestroyArgs as *mut u8);
        }
        self.release_surfaces();
    }
}

pub fn clipboard_get() -> String {
    unsafe {
        let pool = msg0(msg0(cls(b"NSAutoreleasePool\0"), sel(b"alloc\0")), sel(b"init\0"));
        let mut out = String::new();
        let pb = msg0(cls(b"NSPasteboard\0"), sel(b"generalPasteboard\0"));
        if !pb.is_null() {
            let ptype = msg1_id(
                cls(b"NSString\0"),
                sel(b"stringWithUTF8String:\0"),
                b"public.utf8-plain-text\0".as_ptr() as Id,
            );
            let ns = msg1_id(pb, sel(b"stringForType:\0"), ptype);
            if !ns.is_null() {
                let utf8 = msg0(ns, sel(b"UTF8String\0")) as *const c_char;
                if !utf8.is_null() {
                    out = CStr::from_ptr(utf8).to_string_lossy().into_owned();
                }
            }
        }
        if !pool.is_null() {
            msg0(pool, sel(b"drain\0"));
        }
        out
    }
}

pub fn clipboard_set(text: &str) -> bool {
    unsafe {
        const NS_UTF8_STRING_ENCODING: usize = 4;
        let pool = msg0(msg0(cls(b"NSAutoreleasePool\0"), sel(b"alloc\0")), sel(b"init\0"));
        let mut ok = false;
        let pb = msg0(cls(b"NSPasteboard\0"), sel(b"generalPasteboard\0"));
        if !pb.is_null() {
            let _ = msg0(pb, sel(b"clearContents\0"));
            let alloc = msg0(cls(b"NSString\0"), sel(b"alloc\0"));
            let init_f: unsafe extern "C" fn(Id, Sel, *const c_void, usize, usize) -> Id =
                std::mem::transmute(objc_msgSend as *const c_void);
            let ns = init_f(
                alloc,
                sel(b"initWithBytes:length:encoding:\0"),
                text.as_ptr() as *const c_void,
                text.len(),
                NS_UTF8_STRING_ENCODING,
            );
            if !ns.is_null() {
                let ptype = msg1_id(
                    cls(b"NSString\0"),
                    sel(b"stringWithUTF8String:\0"),
                    b"public.utf8-plain-text\0".as_ptr() as Id,
                );
                let set_f: unsafe extern "C" fn(Id, Sel, Id, Id) -> Bool =
                    std::mem::transmute(objc_msgSend as *const c_void);
                ok = set_f(pb, sel(b"setString:forType:\0"), ns, ptype) != 0;
                msg0(ns, sel(b"release\0"));
            }
        }
        if !pool.is_null() {
            msg0(pool, sel(b"drain\0"));
        }
        ok
    }
}
