//! Minimal Win32 backend for `neowin`. Zero external dependencies.

use std::ffi::c_void;
use std::ptr::{null, null_mut};
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicIsize, AtomicU32, Ordering};
use std::sync::Arc;

use crate::{pack_xy, Rect, ScrollEvent, ScrollPhase, SharedState};

type Hwnd = *mut c_void;
type Hdc = *mut c_void;
type Hbitmap = *mut c_void;
type Hinstance = *mut c_void;
type Hcursor = *mut c_void;
type Hbrush = *mut c_void;
type Hmenu = *mut c_void;
type Lresult = isize;
type Wparam = usize;
type Lparam = isize;

const WM_DESTROY: u32 = 0x0002;
const WM_SIZE: u32 = 0x0005;
const WM_KILLFOCUS: u32 = 0x0008;
const WM_PAINT: u32 = 0x000F;
const WM_CLOSE: u32 = 0x0010;
const WM_ERASEBKGND: u32 = 0x0014;
const WM_KEYDOWN: u32 = 0x0100;
const WM_KEYUP: u32 = 0x0101;
const WM_CHAR: u32 = 0x0102;
const WM_SYSKEYDOWN: u32 = 0x0104;
const WM_SYSKEYUP: u32 = 0x0105;
const WM_MOUSEMOVE: u32 = 0x0200;
const WM_LBUTTONDOWN: u32 = 0x0201;
const WM_LBUTTONUP: u32 = 0x0202;
const WM_RBUTTONDOWN: u32 = 0x0204;
const WM_RBUTTONUP: u32 = 0x0205;
const WM_MBUTTONDOWN: u32 = 0x0207;
const WM_MBUTTONUP: u32 = 0x0208;
const WM_MOUSEWHEEL: u32 = 0x020A;
const WM_XBUTTONDOWN: u32 = 0x020B;
const WM_XBUTTONUP: u32 = 0x020C;
const WM_MOUSEHWHEEL: u32 = 0x020E;
const WM_CAPTURECHANGED: u32 = 0x0215;
const WM_DPICHANGED: u32 = 0x02E0;
const WM_APP_CMD: u32 = 0x8001;
const WM_APP_EXIT: u32 = 0x8002;
const WM_APP_CMD_ASYNC: u32 = 0x8003;

const WS_OVERLAPPEDWINDOW: u32 = 0x00CF_0000;
const WS_CLIPCHILDREN: u32 = 0x0200_0000;
const SW_SHOW: i32 = 5;
const SWP_NOMOVE: u32 = 0x0002;
const SWP_NOZORDER: u32 = 0x0004;
const SWP_NOACTIVATE: u32 = 0x0010;
const DWMWA_USE_IMMERSIVE_DARK_MODE: u32 = 20;
const DWMWA_USE_IMMERSIVE_DARK_MODE_OLD: u32 = 19;
const CW_USEDEFAULT: i32 = -0x8000_0000;
const GWLP_USERDATA: i32 = -21;
const IDC_ARROW: *const u16 = 32512 as *const u16;
const HWND_MESSAGE: Hwnd = (-3isize) as Hwnd;
const DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2: *mut c_void = (-4isize) as *mut c_void;
const SRCCOPY: u32 = 0x00CC_0020;
const DIB_RGB_COLORS: u32 = 0;
const BI_RGB: u32 = 0;
const S_OK: i32 = 0;
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;
const CF_HDROP: u16 = 15;
const DVASPECT_CONTENT: u32 = 1;
const TYMED_HGLOBAL: u32 = 1;
const DROPEFFECT_NONE: u32 = 0;
const DROPEFFECT_COPY: u32 = 1;
const INFINITE: u32 = 0xFFFF_FFFF;
const QS_SENDMESSAGE: u32 = 0x0040;
const PM_NOREMOVE: u32 = 0x0000;
const WAIT_OBJECT_0: u32 = 0x0000_0000;

#[repr(C)]
struct WndClassExW {
    cb_size: u32,
    style: u32,
    lpfn_wnd_proc: unsafe extern "system" fn(Hwnd, u32, Wparam, Lparam) -> Lresult,
    cb_cls_extra: i32,
    cb_wnd_extra: i32,
    h_instance: Hinstance,
    h_icon: *mut c_void,
    h_cursor: Hcursor,
    h_br_background: Hbrush,
    lpsz_menu_name: *const u16,
    lpsz_class_name: *const u16,
    h_icon_sm: *mut c_void,
}

#[repr(C)]
struct Point {
    x: i32,
    y: i32,
}

#[repr(C)]
struct WinRect {
    left: i32,
    top: i32,
    right: i32,
    bottom: i32,
}

#[repr(C)]
struct Msg {
    hwnd: Hwnd,
    message: u32,
    w_param: Wparam,
    l_param: Lparam,
    time: u32,
    pt: Point,
}

#[repr(C)]
struct BitmapInfoHeader {
    bi_size: u32,
    bi_width: i32,
    bi_height: i32,
    bi_planes: u16,
    bi_bit_count: u16,
    bi_compression: u32,
    bi_size_image: u32,
    bi_x_pels_per_meter: i32,
    bi_y_pels_per_meter: i32,
    bi_clr_used: u32,
    bi_clr_important: u32,
}

#[repr(C)]
struct BitmapInfo {
    bmi_header: BitmapInfoHeader,
    bmi_colors: [u32; 1],
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetModuleHandleW(name: *const u16) -> Hinstance;
    fn GetCurrentThreadId() -> u32;
    fn CreateEventW(attrs: *mut c_void, manual_reset: i32, initial_state: i32, name: *const u16) -> *mut c_void;
    fn SetEvent(handle: *mut c_void) -> i32;
    fn CloseHandle(handle: *mut c_void) -> i32;
    fn GetTickCount64() -> u64;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn SetProcessDpiAwarenessContext(value: *mut c_void) -> i32;
    fn RegisterClassExW(wc: *const WndClassExW) -> u16;
    fn LoadCursorW(hinstance: Hinstance, name: *const u16) -> Hcursor;
    fn CreateWindowExW(
        ex_style: u32,
        class_name: *const u16,
        window_name: *const u16,
        style: u32,
        x: i32,
        y: i32,
        width: i32,
        height: i32,
        parent: Hwnd,
        menu: Hmenu,
        instance: Hinstance,
        param: *mut c_void,
    ) -> Hwnd;
    fn DestroyWindow(hwnd: Hwnd) -> i32;
    fn ShowWindow(hwnd: Hwnd, cmd_show: i32) -> i32;
    fn DefWindowProcW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult;
    fn GetMessageW(msg: *mut Msg, hwnd: Hwnd, min: u32, max: u32) -> i32;
    fn PeekMessageW(msg: *mut Msg, hwnd: Hwnd, min: u32, max: u32, remove: u32) -> i32;
    fn MsgWaitForMultipleObjectsEx(count: u32, handles: *const *mut c_void, ms: u32, wake_mask: u32, flags: u32) -> u32;
    fn TranslateMessage(msg: *const Msg) -> i32;
    fn DispatchMessageW(msg: *const Msg) -> Lresult;
    fn PostQuitMessage(exit_code: i32);
    fn PostMessageW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> i32;
    fn SendMessageW(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult;
    fn SetWindowLongPtrW(hwnd: Hwnd, index: i32, new_long: isize) -> isize;
    fn GetWindowLongPtrW(hwnd: Hwnd, index: i32) -> isize;
    fn GetClientRect(hwnd: Hwnd, rect: *mut WinRect) -> i32;
    fn AdjustWindowRectEx(rect: *mut WinRect, style: u32, menu: i32, ex_style: u32) -> i32;
    fn AdjustWindowRectExForDpi(rect: *mut WinRect, style: u32, menu: i32, ex_style: u32, dpi: u32) -> i32;
    fn SetWindowPos(hwnd: Hwnd, after: Hwnd, x: i32, y: i32, w: i32, h: i32, flags: u32) -> i32;
    fn GetDpiForWindow(hwnd: Hwnd) -> u32;
    fn GetMessageTime() -> i32;
    fn GetDC(hwnd: Hwnd) -> Hdc;
    fn ReleaseDC(hwnd: Hwnd, hdc: Hdc) -> i32;
    fn ValidateRect(hwnd: Hwnd, rect: *const WinRect) -> i32;
    fn SetCapture(hwnd: Hwnd) -> Hwnd;
    fn ReleaseCapture() -> i32;
    fn SetWindowTextW(hwnd: Hwnd, text: *const u16) -> i32;
    fn ScreenToClient(hwnd: Hwnd, pt: *mut Point) -> i32;
}

#[link(name = "gdi32")]
unsafe extern "system" {
    fn CreateCompatibleDC(hdc: Hdc) -> Hdc;
    fn DeleteDC(hdc: Hdc) -> i32;
    fn CreateDIBSection(
        hdc: Hdc,
        bmi: *const BitmapInfo,
        usage: u32,
        bits: *mut *mut c_void,
        section: *mut c_void,
        offset: u32,
    ) -> Hbitmap;
    fn SelectObject(hdc: Hdc, obj: *mut c_void) -> *mut c_void;
    fn DeleteObject(obj: *mut c_void) -> i32;
    fn BitBlt(
        dst: Hdc,
        x: i32,
        y: i32,
        w: i32,
        h: i32,
        src: Hdc,
        sx: i32,
        sy: i32,
        rop: u32,
    ) -> i32;
}

#[link(name = "dwmapi")]
unsafe extern "system" {
    fn DwmFlush() -> i32;
    fn DwmSetWindowAttribute(hwnd: Hwnd, attr: u32, val: *const c_void, cb: u32) -> i32;
}

#[link(name = "ole32")]
unsafe extern "system" {
    fn OleInitialize(reserved: *mut c_void) -> i32;
    fn OleUninitialize();
    fn RegisterDragDrop(hwnd: Hwnd, drop_target: *mut c_void) -> i32;
    fn RevokeDragDrop(hwnd: Hwnd) -> i32;
    fn ReleaseStgMedium(medium: *mut StgMedium);
}

#[link(name = "shell32")]
unsafe extern "system" {
    fn DragQueryFileW(hdrop: *mut c_void, idx: u32, buf: *mut u16, cch: u32) -> u32;
}

#[link(name = "synchronization")]
unsafe extern "system" {
    fn WaitOnAddress(
        address: *const c_void,
        compare_address: *const c_void,
        address_size: usize,
        dw_milliseconds: u32,
    ) -> i32;
    fn WakeByAddressAll(address: *const c_void);
}

static MAIN_THREAD_ID: AtomicU32 = AtomicU32::new(0);
static COORD_HWND: AtomicIsize = AtomicIsize::new(0);
static EXIT_CODE: AtomicI32 = AtomicI32::new(0);
static OLE_INITIALIZED: AtomicBool = AtomicBool::new(false);

const CLASS_NAME: [u16; 12] = [
    b'N' as u16, b'e' as u16, b'o' as u16, b'W' as u16, b'i' as u16, b'n' as u16,
    b'C' as u16, b'l' as u16, b'a' as u16, b's' as u16, b's' as u16, 0,
];

#[repr(C)]
struct MainCmd {
    f: extern "C" fn(*mut u8),
    data: *mut u8,
}

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Guid {
    d1: u32,
    d2: u16,
    d3: u16,
    d4: [u8; 8],
}

const IID_IUNKNOWN: Guid = Guid { d1: 0, d2: 0, d3: 0, d4: [0xC0, 0, 0, 0, 0, 0, 0, 0x46] };
const IID_IDROPTARGET: Guid = Guid { d1: 0x0122, d2: 0, d3: 0, d4: [0xC0, 0, 0, 0, 0, 0, 0, 0x46] };

#[repr(C)]
struct FormatEtc {
    cf_format: u16,
    ptd: *mut c_void,
    dw_aspect: u32,
    lindex: i32,
    tymed: u32,
}

#[repr(C)]
struct StgMedium {
    tymed: u32,
    hglobal: *mut c_void,
    unk_for_release: *mut c_void,
}

#[repr(C)]
struct IDataObjectVtbl {
    query_interface: usize,
    add_ref: usize,
    release: usize,
    get_data: unsafe extern "system" fn(*mut IDataObject, *const FormatEtc, *mut StgMedium) -> i32,
}

#[repr(C)]
struct IDataObject {
    vtbl: *const IDataObjectVtbl,
}

#[repr(C)]
struct IDropTargetVtbl {
    query_interface: unsafe extern "system" fn(*mut DropTarget, *const Guid, *mut *mut c_void) -> i32,
    add_ref: unsafe extern "system" fn(*mut DropTarget) -> u32,
    release: unsafe extern "system" fn(*mut DropTarget) -> u32,
    drag_enter: unsafe extern "system" fn(*mut DropTarget, *mut IDataObject, u32, Point, *mut u32) -> i32,
    drag_over: unsafe extern "system" fn(*mut DropTarget, u32, Point, *mut u32) -> i32,
    drag_leave: unsafe extern "system" fn(*mut DropTarget) -> i32,
    drop: unsafe extern "system" fn(*mut DropTarget, *mut IDataObject, u32, Point, *mut u32) -> i32,
}

#[repr(C)]
struct DropTarget {
    vtbl: *const IDropTargetVtbl,
    refs: AtomicU32,
    hwnd: Hwnd,
    shared: *const SharedState,
    valid: bool,
}

unsafe fn extract_hdrop_paths(data_obj: *mut IDataObject) -> Vec<String> {
    let mut out = Vec::new();
    if data_obj.is_null() {
        return out;
    }
    let fmt = FormatEtc {
        cf_format: CF_HDROP,
        ptd: null_mut(),
        dw_aspect: DVASPECT_CONTENT,
        lindex: -1,
        tymed: TYMED_HGLOBAL,
    };
    let mut med = StgMedium { tymed: 0, hglobal: null_mut(), unk_for_release: null_mut() };
    let hr = unsafe { ((*(*data_obj).vtbl).get_data)(data_obj, &fmt, &mut med) };
    if hr != S_OK {
        return out;
    }
    if med.tymed == TYMED_HGLOBAL && !med.hglobal.is_null() {
        let count = unsafe { DragQueryFileW(med.hglobal, 0xFFFF_FFFF, null_mut(), 0) };
        let mut buf: Vec<u16> = Vec::new();
        for i in 0..count {
            let len = unsafe { DragQueryFileW(med.hglobal, i, null_mut(), 0) };
            if len == 0 {
                continue;
            }
            buf.resize(len as usize + 1, 0);
            let got = unsafe { DragQueryFileW(med.hglobal, i, buf.as_mut_ptr(), len + 1) };
            if got > 0 {
                out.push(String::from_utf16_lossy(&buf[..got as usize]));
            }
        }
    }
    unsafe { ReleaseStgMedium(&mut med) };
    out
}

unsafe extern "system" fn drop_qi(this: *mut DropTarget, riid: *const Guid, ppv: *mut *mut c_void) -> i32 {
    if riid.is_null() || ppv.is_null() {
        return E_NOINTERFACE;
    }
    let id = unsafe { *riid };
    if id == IID_IUNKNOWN || id == IID_IDROPTARGET {
        unsafe {
            (*this).refs.fetch_add(1, Ordering::Relaxed);
            *ppv = this as *mut c_void;
        }
        return S_OK;
    }
    unsafe { *ppv = null_mut() };
    E_NOINTERFACE
}

unsafe extern "system" fn drop_add_ref(this: *mut DropTarget) -> u32 {
    unsafe { (*this).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn drop_release(this: *mut DropTarget) -> u32 {
    let prev = unsafe { (*this).refs.fetch_sub(1, Ordering::AcqRel) };
    if prev == 1 {
        unsafe { drop(Box::from_raw(this)) };
        return 0;
    }
    prev - 1
}

#[inline]
fn ole_drop_mods(key_state: u32) -> u32 {
    const MK_SHIFT: u32 = 0x0004;
    const MK_CONTROL: u32 = 0x0008;
    const MK_ALT: u32 = 0x0020;
    u32::from((key_state & MK_SHIFT) != 0)
        | (u32::from((key_state & MK_CONTROL) != 0) << 1)
        | (u32::from((key_state & MK_ALT) != 0) << 2)
}

unsafe extern "system" fn drop_drag_enter(
    this: *mut DropTarget,
    data_obj: *mut IDataObject,
    key_state: u32,
    mut pt: Point,
    effect: *mut u32,
) -> i32 {
    let paths = unsafe { extract_hdrop_paths(data_obj) };
    let valid = !paths.is_empty();
    unsafe { (*this).valid = valid };
    if valid {
        let hwnd = unsafe { (*this).hwnd };
        let shared = unsafe { &*(*this).shared };
        unsafe { ScreenToClient(hwnd, &mut pt) };
        let scale = shared.scale.load(Ordering::Relaxed).max(1);
        shared.set_drop_hover(pt.x / scale, pt.y / scale, ole_drop_mods(key_state), paths);
        unsafe { *effect = DROPEFFECT_COPY };
    } else {
        unsafe { *effect = DROPEFFECT_NONE };
    }
    S_OK
}

unsafe extern "system" fn drop_drag_over(
    this: *mut DropTarget,
    key_state: u32,
    mut pt: Point,
    effect: *mut u32,
) -> i32 {
    if unsafe { (*this).valid } {
        let hwnd = unsafe { (*this).hwnd };
        let shared = unsafe { &*(*this).shared };
        unsafe { ScreenToClient(hwnd, &mut pt) };
        let scale = shared.scale.load(Ordering::Relaxed).max(1);
        shared.update_drop_hover(pt.x / scale, pt.y / scale, ole_drop_mods(key_state));
        unsafe { *effect = DROPEFFECT_COPY };
    } else {
        unsafe { *effect = DROPEFFECT_NONE };
    }
    S_OK
}

unsafe extern "system" fn drop_drag_leave(this: *mut DropTarget) -> i32 {
    unsafe { (*this).valid = false };
    let shared = unsafe { &*(*this).shared };
    shared.clear_drop_hover();
    S_OK
}

unsafe extern "system" fn drop_on_drop(
    this: *mut DropTarget,
    data_obj: *mut IDataObject,
    key_state: u32,
    mut pt: Point,
    effect: *mut u32,
) -> i32 {
    let hwnd = unsafe { (*this).hwnd };
    let shared = unsafe { &*(*this).shared };
    unsafe { (*this).valid = false };
    let paths = unsafe { extract_hdrop_paths(data_obj) };
    if paths.is_empty() {
        shared.clear_drop_hover();
        unsafe { *effect = DROPEFFECT_NONE };
        return S_OK;
    }
    unsafe { ScreenToClient(hwnd, &mut pt) };
    let scale = shared.scale.load(Ordering::Relaxed).max(1);
    shared.push_drop(pt.x / scale, pt.y / scale, ole_drop_mods(key_state), paths);
    unsafe { *effect = DROPEFFECT_COPY };
    S_OK
}

static DROP_VTBL: IDropTargetVtbl = IDropTargetVtbl {
    query_interface: drop_qi,
    add_ref: drop_add_ref,
    release: drop_release,
    drag_enter: drop_drag_enter,
    drag_over: drop_drag_over,
    drag_leave: drop_drag_leave,
    drop: drop_on_drop,
};

pub fn run_main(entry: extern "C" fn() -> i32) -> i32 {
    unsafe {
        SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
        MAIN_THREAD_ID.store(GetCurrentThreadId(), Ordering::Release);

        let hinst = GetModuleHandleW(null());
        let wc = WndClassExW {
            cb_size: std::mem::size_of::<WndClassExW>() as u32,
            style: 0,
            lpfn_wnd_proc: wnd_proc,
            cb_cls_extra: 0,
            cb_wnd_extra: 0,
            h_instance: hinst,
            h_icon: null_mut(),
            h_cursor: LoadCursorW(null_mut(), IDC_ARROW),
            h_br_background: null_mut(),
            lpsz_menu_name: null(),
            lpsz_class_name: CLASS_NAME.as_ptr(),
            h_icon_sm: null_mut(),
        };
        RegisterClassExW(&wc);

        let coord = CreateWindowExW(
            0,
            CLASS_NAME.as_ptr(),
            null(),
            0,
            0,
            0,
            0,
            0,
            HWND_MESSAGE,
            null_mut(),
            hinst,
            null_mut(),
        );
        COORD_HWND.store(coord as isize, Ordering::Release);

        let entry_addr = entry as usize;
        let coord_addr = coord as usize;
        let handle = std::thread::Builder::new()
            .name("neolang-main".to_string())
            .stack_size(8 * 1024 * 1024)
            .spawn(move || {
                let f: extern "C" fn() -> i32 = std::mem::transmute(entry_addr);
                let rc = f();
                EXIT_CODE.store(rc, Ordering::Release);
                PostMessageW(coord_addr as Hwnd, WM_APP_EXIT, 0, 0);
            })
            .expect("neowin: failed to spawn app thread");

        let mut msg: Msg = std::mem::zeroed();
        while GetMessageW(&mut msg, null_mut(), 0, 0) > 0 {
            TranslateMessage(&msg);
            DispatchMessageW(&msg);
        }

        let _ = handle.join();
        DestroyWindow(coord);
        COORD_HWND.store(0, Ordering::Release);
        MAIN_THREAD_ID.store(0, Ordering::Release);
        if OLE_INITIALIZED.swap(false, Ordering::AcqRel) {
            OleUninitialize();
        }
        EXIT_CODE.load(Ordering::Acquire)
    }
}

pub fn dispatch_main_sync(f: extern "C" fn(*mut u8), data: *mut u8) {
    unsafe {
        let tid = MAIN_THREAD_ID.load(Ordering::Acquire);
        if tid == 0 || GetCurrentThreadId() == tid {
            f(data);
            return;
        }
        let coord = COORD_HWND.load(Ordering::Acquire) as Hwnd;
        if coord.is_null() {
            f(data);
            return;
        }
        let mut cmd = MainCmd { f, data };
        SendMessageW(coord, WM_APP_CMD, 0, &mut cmd as *mut MainCmd as Lparam);
    }
}

pub fn dispatch_main_async(f: extern "C" fn(*mut u8), data: *mut u8) {
    unsafe {
        let coord = COORD_HWND.load(Ordering::Acquire) as Hwnd;
        if coord.is_null() {
            f(data);
            return;
        }
        let cmd = Box::into_raw(Box::new(MainCmd { f, data }));
        if PostMessageW(coord, WM_APP_CMD_ASYNC, 0, cmd as Lparam) == 0 {
            drop(Box::from_raw(cmd));
        }
    }
}

pub fn wake_event_waiters(seq: &AtomicU32) {
    unsafe {
        WakeByAddressAll(seq as *const AtomicU32 as *const c_void);
    }
}

pub fn wait_event(seq: &AtomicU32, expected: u32, timeout_ms: i32) {
    let ms = if timeout_ms < 0 { INFINITE } else { timeout_ms as u32 };
    let cmp = expected;
    unsafe {
        WaitOnAddress(
            seq as *const AtomicU32 as *const c_void,
            &cmp as *const u32 as *const c_void,
            std::mem::size_of::<u32>(),
            ms,
        );
    }
}

unsafe extern "system" fn wnd_proc(hwnd: Hwnd, msg: u32, wparam: Wparam, lparam: Lparam) -> Lresult {
    match msg {
        WM_APP_CMD => {
            let cmd = unsafe { &*(lparam as *const MainCmd) };
            (cmd.f)(cmd.data);
            return 0;
        }
        WM_APP_CMD_ASYNC => {
            let cmd = unsafe { Box::from_raw(lparam as *mut MainCmd) };
            (cmd.f)(cmd.data);
            return 0;
        }
        WM_APP_EXIT => {
            unsafe { PostQuitMessage(0) };
            return 0;
        }
        _ => {}
    }

    let ptr = unsafe { GetWindowLongPtrW(hwnd, GWLP_USERDATA) } as *const SharedState;
    if ptr.is_null() {
        return unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) };
    }
    let shared = unsafe { &*ptr };

    match msg {
        WM_CLOSE => {
            shared.open.store(false, Ordering::Relaxed);
            shared.bump_event();
            0
        }
        WM_DESTROY => 0,
        WM_PAINT => {
            unsafe { ValidateRect(hwnd, null()) };
            if shared.presented_wh.load(Ordering::Acquire) != 0 {
                shared.needs_full_present.store(true, Ordering::Release);
                shared.bump_event();
            }
            0
        }
        WM_ERASEBKGND => 1,
        WM_SIZE => {
            let sw = (lparam & 0xFFFF) as i32;
            let sh = ((lparam >> 16) & 0xFFFF) as i32;
            if sw > 0 && sh > 0 {
                let scale = shared.scale.load(Ordering::Relaxed);
                shared.set_size(sw, sh, scale);
                let prev_pres = shared.presented_wh.load(Ordering::Acquire);
                let target = pack_xy(sw, sh);
                if prev_pres != 0 && prev_pres != target && shared.open.load(Ordering::Acquire) {
                    let ev = shared.present_event.load(Ordering::Acquire) as *mut c_void;
                    if !ev.is_null() {
                        shared.resize_waiting.store(true, Ordering::SeqCst);
                        let start = unsafe { GetTickCount64() };
                        while shared.presented_wh.load(Ordering::SeqCst) != target
                            && shared.open.load(Ordering::SeqCst)
                        {
                            let elapsed = unsafe { GetTickCount64() }.wrapping_sub(start);
                            if elapsed >= 24 {
                                break;
                            }
                            let rem = (24 - elapsed) as u32;
                            let r = unsafe {
                                MsgWaitForMultipleObjectsEx(1, &ev, rem, QS_SENDMESSAGE, 0)
                            };
                            if r == WAIT_OBJECT_0 + 1 {
                                let mut m: Msg = unsafe { std::mem::zeroed() };
                                unsafe { PeekMessageW(&mut m, null_mut(), 0, 0, PM_NOREMOVE) };
                            } else if r != WAIT_OBJECT_0 {
                                break;
                            }
                        }
                        shared.resize_waiting.store(false, Ordering::Release);
                    }
                }
            }
            0
        }
        WM_DPICHANGED => {
            let dpi = ((wparam >> 16) & 0xFFFF) as i32;
            let scale = ((dpi + 48) / 96).max(1);
            // SetWindowPos can deliver WM_SIZE synchronously on the new display.
            shared.scale.store(scale, Ordering::Relaxed);
            if lparam != 0 {
                let r = unsafe { &*(lparam as *const WinRect) };
                unsafe {
                    SetWindowPos(hwnd, null_mut(), r.left, r.top, r.right - r.left, r.bottom - r.top,
                        SWP_NOZORDER | SWP_NOACTIVATE);
                }
            }
            let mut rc = WinRect { left: 0, top: 0, right: 0, bottom: 0 };
            unsafe { GetClientRect(hwnd, &mut rc) };
            shared.set_size((rc.right - rc.left).max(1), (rc.bottom - rc.top).max(1), scale);
            0
        }
        WM_KEYDOWN | WM_SYSKEYDOWN => {
            shared.set_key((wparam & 0xFF) as i32, true);
            0
        }
        WM_KEYUP | WM_SYSKEYUP => {
            shared.set_key((wparam & 0xFF) as i32, false);
            0
        }
        WM_CHAR => {
            use std::cell::Cell;
            thread_local! {
                static HIGH_SURROGATE: Cell<u16> = const { Cell::new(0) };
            }
            let unit = (wparam & 0xFFFF) as u16;
            if (0xD800..=0xDBFF).contains(&unit) {
                HIGH_SURROGATE.with(|c| c.set(unit));
            } else if (0xDC00..=0xDFFF).contains(&unit) {
                let hi = HIGH_SURROGATE.with(|c| c.replace(0));
                if hi != 0 {
                    let cp = 0x10000 + (((hi as u32 - 0xD800) << 10) | (unit as u32 - 0xDC00));
                    shared.push_char(cp);
                }
            } else {
                HIGH_SURROGATE.with(|c| c.set(0));
                if unit >= 0x20 && unit != 0x7F {
                    shared.push_char(unit as u32);
                }
            }
            0
        }
        WM_MOUSEMOVE => {
            let px = (lparam & 0xFFFF) as i16 as i32;
            let py = ((lparam >> 16) & 0xFFFF) as i16 as i32;
            let scale = shared.scale.load(Ordering::Relaxed).max(1);
            shared.set_mouse_pos(px / scale, py / scale);
            0
        }
        WM_LBUTTONDOWN | WM_RBUTTONDOWN | WM_MBUTTONDOWN | WM_XBUTTONDOWN => {
            let (btn, res) = match msg {
                WM_LBUTTONDOWN => (0, 0),
                WM_RBUTTONDOWN => (1, 0),
                WM_MBUTTONDOWN => (2, 0),
                _ => (if ((wparam >> 16) & 0xFFFF) == 1 { 3 } else { 4 }, 1),
            };
            shared.set_mouse_button(btn, true);
            unsafe { SetCapture(hwnd) };
            res
        }
        WM_LBUTTONUP | WM_RBUTTONUP | WM_MBUTTONUP | WM_XBUTTONUP => {
            let (btn, res) = match msg {
                WM_LBUTTONUP => (0, 0),
                WM_RBUTTONUP => (1, 0),
                WM_MBUTTONUP => (2, 0),
                _ => (if ((wparam >> 16) & 0xFFFF) == 1 { 3 } else { 4 }, 1),
            };
            shared.set_mouse_button(btn, false);
            if shared.mouse_down.load(Ordering::Relaxed) == 0 {
                unsafe { ReleaseCapture() };
            }
            res
        }
        WM_CAPTURECHANGED => {
            if lparam as Hwnd != hwnd && shared.mouse_down.swap(0, Ordering::Relaxed) != 0 {
                shared.bump_event();
            }
            0
        }
        WM_MOUSEWHEEL => {
            let delta = ((wparam >> 16) & 0xFFFF) as i16 as f32 / 120.0;
            let ts = unsafe { GetMessageTime() } as u32 as f64 / 1000.0;
            shared.push_scroll_event(ScrollEvent {
                delta_x: 0.0,
                delta_y: delta,
                phase: ScrollPhase::None,
                precise: 0,
                timestamp: ts,
            });
            0
        }
        WM_MOUSEHWHEEL => {
            let delta = ((wparam >> 16) & 0xFFFF) as i16 as f32 / 120.0;
            let ts = unsafe { GetMessageTime() } as u32 as f64 / 1000.0;
            shared.push_scroll_event(ScrollEvent {
                delta_x: delta,
                delta_y: 0.0,
                phase: ScrollPhase::None,
                precise: 0,
                timestamp: ts,
            });
            0
        }
        WM_KILLFOCUS => {
            for w in &shared.key_down {
                w.store(0, Ordering::Relaxed);
            }
            shared.mouse_down.store(0, Ordering::Relaxed);
            shared.bump_event();
            0
        }
        _ => unsafe { DefWindowProcW(hwnd, msg, wparam, lparam) },
    }
}

pub(crate) struct PlatformWindow {
    hwnd: Hwnd,
    shared: Arc<SharedState>,
    gpu: bool,
    drop_registered: bool,
    mem_dc: Hdc,
    dib: Hbitmap,
    fb_ptr: *mut u32,
    fb_w: i32,
    fb_h: i32,
}

#[repr(C)]
struct CreateArgs {
    title: *const u16,
    width: i32,
    height: i32,
    shared: *const SharedState,
    out_hwnd: Hwnd,
    out_sw: i32,
    out_sh: i32,
    out_scale: i32,
}

extern "C" fn create_on_main(raw: *mut u8) {
    unsafe {
        let args = &mut *(raw as *mut CreateArgs);
        let hinst = GetModuleHandleW(null());
        let style = WS_OVERLAPPEDWINDOW | WS_CLIPCHILDREN;
        let mut rc = WinRect { left: 0, top: 0, right: args.width, bottom: args.height };
        AdjustWindowRectEx(&mut rc, style, 0, 0);
        let hwnd = CreateWindowExW(
            0,
            CLASS_NAME.as_ptr(),
            args.title,
            style,
            CW_USEDEFAULT,
            CW_USEDEFAULT,
            rc.right - rc.left,
            rc.bottom - rc.top,
            null_mut(),
            null_mut(),
            hinst,
            null_mut(),
        );
        let dark: i32 = 1;
        let dp = &dark as *const i32 as *const c_void;
        if DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, dp, 4) != 0 {
            DwmSetWindowAttribute(hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE_OLD, dp, 4);
        }
        let dpi = GetDpiForWindow(hwnd) as i32;
        let scale = if dpi > 0 { ((dpi + 48) / 96).max(1) } else { 1 };
        // window_create takes logical client dimensions. The actual monitor is
        // known once the HWND exists, so size the hidden window before showing it.
        if scale > 1 {
            let mut client = WinRect {
                left: 0, top: 0,
                right: args.width * scale, bottom: args.height * scale,
            };
            if AdjustWindowRectExForDpi(&mut client, style, 0, 0, dpi as u32) != 0 {
                SetWindowPos(hwnd, null_mut(), 0, 0, client.right - client.left, client.bottom - client.top,
                    SWP_NOMOVE | SWP_NOZORDER | SWP_NOACTIVATE);
            }
        }
        SetWindowLongPtrW(hwnd, GWLP_USERDATA, args.shared as isize);
        ShowWindow(hwnd, SW_SHOW);
        let mut crc = WinRect { left: 0, top: 0, right: args.width, bottom: args.height };
        GetClientRect(hwnd, &mut crc);
        args.out_hwnd = hwnd;
        args.out_sw = (crc.right - crc.left).max(1);
        args.out_sh = (crc.bottom - crc.top).max(1);
        args.out_scale = scale;
    }
}

extern "C" fn register_drop_on_main(raw: *mut u8) {
    unsafe {
        let hwnd = raw as Hwnd;
        if hwnd.is_null() {
            return;
        }
        let shared = GetWindowLongPtrW(hwnd, GWLP_USERDATA) as *const SharedState;
        if shared.is_null() {
            return;
        }
        if !OLE_INITIALIZED.swap(true, Ordering::AcqRel) {
            OleInitialize(null_mut());
        }
        let target = Box::into_raw(Box::new(DropTarget {
            vtbl: &DROP_VTBL,
            refs: AtomicU32::new(1),
            hwnd,
            shared,
            valid: false,
        }));
        let _ = RegisterDragDrop(hwnd, target as *mut c_void);
        drop_release(target);
    }
}

extern "C" fn destroy_on_main(raw: *mut u8) {
    unsafe {
        let hwnd = *(raw as *const Hwnd);
        if !hwnd.is_null() {
            if OLE_INITIALIZED.load(Ordering::Acquire) {
                let _ = RevokeDragDrop(hwnd);
            }
            SetWindowLongPtrW(hwnd, GWLP_USERDATA, 0);
            DestroyWindow(hwnd);
        }
    }
}

struct SetTitleArgs {
    hwnd: Hwnd,
    wide: Vec<u16>,
}

extern "C" fn set_title_on_main(raw: *mut u8) {
    unsafe {
        let args = Box::from_raw(raw as *mut SetTitleArgs);
        if !args.hwnd.is_null() {
            SetWindowTextW(args.hwnd, args.wide.as_ptr());
        }
    }
}

impl PlatformWindow {
    pub fn create(title: &str, width: i32, height: i32, gpu: bool) -> Self {
        let shared = Arc::new(SharedState::new(width, height, 1));
        let ev = unsafe { CreateEventW(null_mut(), 0, 0, null()) };
        shared.present_event.store(ev as usize, Ordering::Release);
        let mut title_w: Vec<u16> = title.encode_utf16().collect();
        title_w.push(0);

        let mut args = CreateArgs {
            title: title_w.as_ptr(),
            width,
            height,
            shared: &*shared as *const SharedState,
            out_hwnd: null_mut(),
            out_sw: width,
            out_sh: height,
            out_scale: 1,
        };
        dispatch_main_sync(create_on_main, &mut args as *mut CreateArgs as *mut u8);
        shared.set_size(args.out_sw, args.out_sh, args.out_scale);

        let mut win = Self {
            hwnd: args.out_hwnd,
            shared,
            gpu,
            drop_registered: false,
            mem_dc: null_mut(),
            dib: null_mut(),
            fb_ptr: null_mut(),
            fb_w: 0,
            fb_h: 0,
        };
        if !gpu {
            win.sync_framebuffer(args.out_sw, args.out_sh);
        } else if !win.hwnd.is_null() {
            win.drop_registered = true;
            dispatch_main_async(register_drop_on_main, win.hwnd as *mut u8);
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
        self.hwnd as usize
    }

    #[inline]
    pub fn framebuffer_ptr(&self) -> *mut u32 {
        self.fb_ptr
    }

    pub fn sync_framebuffer(&mut self, w: i32, h: i32) {
        if self.gpu || w <= 0 || h <= 0 || (w == self.fb_w && h == self.fb_h && !self.fb_ptr.is_null()) {
            return;
        }
        unsafe {
            if !self.dib.is_null() {
                DeleteObject(self.dib);
                self.dib = null_mut();
            }
            if self.mem_dc.is_null() {
                let hdc = GetDC(self.hwnd);
                self.mem_dc = CreateCompatibleDC(hdc);
                ReleaseDC(self.hwnd, hdc);
            }
            let bmi = BitmapInfo {
                bmi_header: BitmapInfoHeader {
                    bi_size: std::mem::size_of::<BitmapInfoHeader>() as u32,
                    bi_width: w,
                    bi_height: -h,
                    bi_planes: 1,
                    bi_bit_count: 32,
                    bi_compression: BI_RGB,
                    bi_size_image: 0,
                    bi_x_pels_per_meter: 0,
                    bi_y_pels_per_meter: 0,
                    bi_clr_used: 0,
                    bi_clr_important: 0,
                },
                bmi_colors: [0],
            };
            let mut bits: *mut c_void = null_mut();
            self.dib = CreateDIBSection(self.mem_dc, &bmi, DIB_RGB_COLORS, &mut bits, null_mut(), 0);
            if !self.dib.is_null() {
                SelectObject(self.mem_dc, self.dib);
                self.fb_ptr = bits as *mut u32;
                self.fb_w = w;
                self.fb_h = h;
            }
        }
    }

    pub fn present(&mut self, rects: &[Rect]) {
        if self.gpu || self.fb_ptr.is_null() || self.hwnd.is_null() {
            return;
        }
        let full = self.shared.needs_full_present.swap(false, Ordering::AcqRel) || rects.is_empty();
        unsafe {
            let hdc = GetDC(self.hwnd);
            if full {
                BitBlt(hdc, 0, 0, self.fb_w, self.fb_h, self.mem_dc, 0, 0, SRCCOPY);
            } else {
                for r in rects {
                    if r.w > 0 && r.h > 0 {
                        BitBlt(hdc, r.x, r.y, r.w, r.h, self.mem_dc, r.x, r.y, SRCCOPY);
                    }
                }
            }
            ReleaseDC(self.hwnd, hdc);
        }
        if !self.drop_registered {
            self.drop_registered = true;
            dispatch_main_async(register_drop_on_main, self.hwnd as *mut u8);
        }
    }

    pub fn wait_for_vsync(&self) {
        unsafe {
            DwmFlush();
        }
    }

    #[inline]
    pub fn signal_present(&self) {
        let ev = self.shared.present_event.load(Ordering::Acquire) as *mut c_void;
        if !ev.is_null() {
            unsafe {
                SetEvent(ev);
            }
        }
    }

    pub fn set_title(&mut self, title: &str) {
        if self.hwnd.is_null() {
            return;
        }
        let wide: Vec<u16> = title.encode_utf16().chain(std::iter::once(0)).collect();
        let data = Box::into_raw(Box::new(SetTitleArgs { hwnd: self.hwnd, wide })) as *mut u8;
        unsafe {
            let tid = MAIN_THREAD_ID.load(Ordering::Acquire);
            if tid == 0 || GetCurrentThreadId() == tid {
                set_title_on_main(data);
                return;
            }
            let coord = COORD_HWND.load(Ordering::Acquire) as Hwnd;
            if coord.is_null() {
                set_title_on_main(data);
                return;
            }
            let cmd = Box::into_raw(Box::new(MainCmd { f: set_title_on_main, data }));
            if PostMessageW(coord, WM_APP_CMD_ASYNC, 0, cmd as Lparam) == 0 {
                drop(Box::from_raw(cmd));
                drop(Box::from_raw(data as *mut SetTitleArgs));
            }
        }
    }

    pub fn close(&mut self) {
        self.shared.open.store(false, Ordering::Relaxed);
        self.shared.bump_event();
        self.signal_present();
    }
}

impl Drop for PlatformWindow {
    fn drop(&mut self) {
        self.shared.open.store(false, Ordering::SeqCst);
        self.signal_present();
        while self.shared.resize_waiting.load(Ordering::SeqCst) {
            self.signal_present();
            std::thread::yield_now();
        }
        let mut hwnd = self.hwnd;
        self.hwnd = null_mut();
        if !hwnd.is_null() {
            dispatch_main_sync(destroy_on_main, &mut hwnd as *mut Hwnd as *mut u8);
        }
        unsafe {
            let ev = self.shared.present_event.swap(0, Ordering::AcqRel) as *mut c_void;
            if !ev.is_null() {
                CloseHandle(ev);
            }
            if !self.dib.is_null() {
                DeleteObject(self.dib);
            }
            if !self.mem_dc.is_null() {
                DeleteDC(self.mem_dc);
            }
        }
    }
}

const CF_UNICODETEXT: u32 = 13;
const GMEM_MOVEABLE: u32 = 0x0002;

#[link(name = "user32")]
unsafe extern "system" {
    fn OpenClipboard(h_wnd_new_owner: Hwnd) -> i32;
    fn CloseClipboard() -> i32;
    fn EmptyClipboard() -> i32;
    fn GetClipboardData(u_format: u32) -> *mut c_void;
    fn SetClipboardData(u_format: u32, h_mem: *mut c_void) -> *mut c_void;
}

#[link(name = "kernel32")]
unsafe extern "system" {
    fn GlobalAlloc(u_flags: u32, dw_bytes: usize) -> *mut c_void;
    fn GlobalLock(h_mem: *mut c_void) -> *mut c_void;
    fn GlobalUnlock(h_mem: *mut c_void) -> i32;
    fn GlobalFree(h_mem: *mut c_void) -> *mut c_void;
}

pub fn clipboard_get() -> String {
    unsafe {
        if OpenClipboard(null_mut()) == 0 {
            return String::new();
        }
        let mut out = String::new();
        let h = GetClipboardData(CF_UNICODETEXT);
        if !h.is_null() {
            let p = GlobalLock(h) as *const u16;
            if !p.is_null() {
                let mut len = 0usize;
                while *p.add(len) != 0 {
                    len += 1;
                }
                let slice = std::slice::from_raw_parts(p, len);
                out = String::from_utf16_lossy(slice);
                GlobalUnlock(h);
            }
        }
        CloseClipboard();
        out
    }
}

pub fn clipboard_set(text: &str) -> bool {
    unsafe {
        if OpenClipboard(null_mut()) == 0 {
            return false;
        }
        EmptyClipboard();
        let mut wide: Vec<u16> = text.encode_utf16().collect();
        wide.push(0);
        let bytes = wide.len() * std::mem::size_of::<u16>();
        let h = GlobalAlloc(GMEM_MOVEABLE, bytes);
        if h.is_null() {
            CloseClipboard();
            return false;
        }
        let dst = GlobalLock(h) as *mut u16;
        if dst.is_null() {
            GlobalFree(h);
            CloseClipboard();
            return false;
        }
        std::ptr::copy_nonoverlapping(wide.as_ptr(), dst, wide.len());
        GlobalUnlock(h);
        let ok = !SetClipboardData(CF_UNICODETEXT, h).is_null();
        if !ok {
            GlobalFree(h);
        }
        CloseClipboard();
        ok
    }
}
