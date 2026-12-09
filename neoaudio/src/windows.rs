//! Zero-dependency Windows WASAPI output backend with device enumeration and hot switching.

use crate::{DeviceInfo, RawCallback, SharedAudio};
use std::ffi::{OsString, c_void};
use std::os::windows::ffi::OsStringExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU32, Ordering};
use std::thread::JoinHandle;
use std::time::Duration;

#[repr(C)]
#[derive(Clone, Copy, PartialEq, Eq)]
struct Guid {
    d1: u32,
    d2: u16,
    d3: u16,
    d4: [u8; 8],
}

impl Guid {
    const fn from_u128(v: u128) -> Self {
        Self {
            d1: (v >> 96) as u32,
            d2: ((v >> 80) & 0xffff) as u16,
            d3: ((v >> 64) & 0xffff) as u16,
            d4: (v as u64).to_be_bytes(),
        }
    }
}

const IID_IUNKNOWN: Guid = Guid::from_u128(0x00000000_0000_0000_c000_000000000046);
const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid::from_u128(0xbcde0395_e52f_467c_8e3d_c4579291692e);
const IID_IMM_DEVICE_ENUMERATOR: Guid = Guid::from_u128(0xa95664d2_9614_4f35_a746_de8db63617e6);
const IID_IMM_NOTIFICATION_CLIENT: Guid = Guid::from_u128(0x7991eec9_7e89_4d85_8390_6c703cec60c0);
const IID_IAUDIO_CLIENT: Guid = Guid::from_u128(0x1cb9ad4c_dbfa_4c32_b178_c2f568a703b2);
const IID_IAUDIO_RENDER_CLIENT: Guid = Guid::from_u128(0xf294acfc_3146_4483_a7bf_addca7c260e2);
const E_NOINTERFACE: i32 = 0x8000_4002u32 as i32;

#[repr(C)]
struct PropertyKey {
    fmtid: Guid,
    pid: u32,
}

const PKEY_DEVICE_FRIENDLY_NAME: PropertyKey = PropertyKey {
    fmtid: Guid::from_u128(0xa45c254e_df1c_4efd_8020_67d146a850e0),
    pid: 14,
};

const COINIT_MULTITHREADED: u32 = 0x0;
const CLSCTX_ALL: u32 = 0x17;
const E_RENDER: u32 = 0;
const E_CONSOLE: u32 = 0;
const DEVICE_STATE_ACTIVE: u32 = 1;
const STGM_READ: u32 = 0;
const VT_LPWSTR: u16 = 31;
const WAVE_FORMAT_IEEE_FLOAT: u16 = 3;
const AUDCLNT_SHAREMODE_SHARED: u32 = 0;
const AUDCLNT_STREAMFLAGS_EVENTCALLBACK: u32 = 0x0004_0000;
const AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM: u32 = 0x8000_0000;
const AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY: u32 = 0x0800_0000;

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct WaveFormatEx {
    format_tag: u16,
    channels: u16,
    samples_per_sec: u32,
    avg_bytes_per_sec: u32,
    block_align: u16,
    bits_per_sample: u16,
    cb_size: u16,
}

#[repr(C)]
struct PropVariant {
    vt: u16,
    _r1: u16,
    _r2: u16,
    _r3: u16,
    ptr: *mut u16,
    _pad: usize,
}

#[repr(C)]
struct IUnknownVtbl {
    query_interface: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
    add_ref: unsafe extern "system" fn(*mut c_void) -> u32,
    release: unsafe extern "system" fn(*mut c_void) -> u32,
}

#[repr(C)]
struct IMMDeviceEnumeratorVtbl {
    base: IUnknownVtbl,
    enum_audio_endpoints: unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32,
    get_default_audio_endpoint:
        unsafe extern "system" fn(*mut c_void, u32, u32, *mut *mut c_void) -> i32,
    get_device: unsafe extern "system" fn(*mut c_void, *const u16, *mut *mut c_void) -> i32,
    register_endpoint_notification_callback:
        unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
    unregister_endpoint_notification_callback:
        unsafe extern "system" fn(*mut c_void, *mut c_void) -> i32,
}

#[repr(C)]
struct IMMNotificationClientVtbl {
    base: IUnknownVtbl,
    on_device_state_changed: unsafe extern "system" fn(*mut c_void, *const u16, u32) -> i32,
    on_device_added: unsafe extern "system" fn(*mut c_void, *const u16) -> i32,
    on_device_removed: unsafe extern "system" fn(*mut c_void, *const u16) -> i32,
    on_default_device_changed: unsafe extern "system" fn(*mut c_void, u32, u32, *const u16) -> i32,
    on_property_value_changed:
        unsafe extern "system" fn(*mut c_void, *const u16, PropertyKey) -> i32,
}

#[repr(C)]
struct DefaultDeviceNotifier {
    vtbl: *const IMMNotificationClientVtbl,
    refs: AtomicU32,
    changed: Arc<AtomicBool>,
}

unsafe extern "system" fn notifier_qi(
    this: *mut c_void,
    riid: *const Guid,
    out: *mut *mut c_void,
) -> i32 {
    if out.is_null() || riid.is_null() {
        return E_NOINTERFACE;
    }
    let id = unsafe { *riid };
    if id == IID_IUNKNOWN || id == IID_IMM_NOTIFICATION_CLIENT {
        unsafe {
            (*(this as *const DefaultDeviceNotifier)).refs.fetch_add(1, Ordering::Relaxed);
            *out = this;
        }
        0
    } else {
        unsafe { *out = std::ptr::null_mut() };
        E_NOINTERFACE
    }
}

unsafe extern "system" fn notifier_add_ref(this: *mut c_void) -> u32 {
    unsafe { (*(this as *const DefaultDeviceNotifier)).refs.fetch_add(1, Ordering::Relaxed) + 1 }
}

unsafe extern "system" fn notifier_release(this: *mut c_void) -> u32 {
    let obj = this as *mut DefaultDeviceNotifier;
    let prev = unsafe { (*obj).refs.fetch_sub(1, Ordering::AcqRel) };
    if prev == 1 {
        drop(unsafe { Box::from_raw(obj) });
    }
    prev.saturating_sub(1)
}

unsafe extern "system" fn notifier_noop_u32(_: *mut c_void, _: *const u16, _: u32) -> i32 {
    0
}

unsafe extern "system" fn notifier_noop_str(_: *mut c_void, _: *const u16) -> i32 {
    0
}

unsafe extern "system" fn notifier_on_default_changed(
    this: *mut c_void,
    flow: u32,
    role: u32,
    _dev_id: *const u16,
) -> i32 {
    if flow == E_RENDER && role == E_CONSOLE {
        unsafe {
            (*(this as *const DefaultDeviceNotifier)).changed.store(true, Ordering::Release);
        }
    }
    0
}

unsafe extern "system" fn notifier_noop_prop(
    _: *mut c_void,
    _: *const u16,
    _: PropertyKey,
) -> i32 {
    0
}

static NOTIFIER_VTBL: IMMNotificationClientVtbl = IMMNotificationClientVtbl {
    base: IUnknownVtbl {
        query_interface: notifier_qi,
        add_ref: notifier_add_ref,
        release: notifier_release,
    },
    on_device_state_changed: notifier_noop_u32,
    on_device_added: notifier_noop_str,
    on_device_removed: notifier_noop_str,
    on_default_device_changed: notifier_on_default_changed,
    on_property_value_changed: notifier_noop_prop,
};

#[repr(C)]
struct IMMDeviceCollectionVtbl {
    base: IUnknownVtbl,
    get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
    item: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
}

#[repr(C)]
struct IMMDeviceVtbl {
    base: IUnknownVtbl,
    activate:
        unsafe extern "system" fn(*mut c_void, *const Guid, u32, *mut c_void, *mut *mut c_void) -> i32,
    open_property_store: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32,
    get_id: unsafe extern "system" fn(*mut c_void, *mut *mut u16) -> i32,
    get_state: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
}

#[repr(C)]
struct IPropertyStoreVtbl {
    base: IUnknownVtbl,
    get_count: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
    get_at: unsafe extern "system" fn(*mut c_void, u32, *mut PropertyKey) -> i32,
    get_value: unsafe extern "system" fn(*mut c_void, *const PropertyKey, *mut PropVariant) -> i32,
}

#[repr(C)]
struct IAudioClientVtbl {
    base: IUnknownVtbl,
    initialize: unsafe extern "system" fn(
        *mut c_void,
        u32,
        u32,
        i64,
        i64,
        *const WaveFormatEx,
        *const Guid,
    ) -> i32,
    get_buffer_size: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
    get_stream_latency: unsafe extern "system" fn(*mut c_void, *mut i64) -> i32,
    get_current_padding: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32,
    is_format_supported:
        unsafe extern "system" fn(*mut c_void, u32, *const WaveFormatEx, *mut *mut WaveFormatEx) -> i32,
    get_mix_format: unsafe extern "system" fn(*mut c_void, *mut *mut WaveFormatEx) -> i32,
    get_device_period: unsafe extern "system" fn(*mut c_void, *mut i64, *mut i64) -> i32,
    start: unsafe extern "system" fn(*mut c_void) -> i32,
    stop: unsafe extern "system" fn(*mut c_void) -> i32,
    reset: unsafe extern "system" fn(*mut c_void) -> i32,
    set_event_handle: unsafe extern "system" fn(*mut c_void, isize) -> i32,
    get_service: unsafe extern "system" fn(*mut c_void, *const Guid, *mut *mut c_void) -> i32,
}

#[repr(C)]
struct IAudioRenderClientVtbl {
    base: IUnknownVtbl,
    get_buffer: unsafe extern "system" fn(*mut c_void, u32, *mut *mut u8) -> i32,
    release_buffer: unsafe extern "system" fn(*mut c_void, u32, u32) -> i32,
}

#[link(name = "ole32")]
#[link(name = "kernel32")]
#[link(name = "avrt")]
unsafe extern "system" {
    fn CoInitializeEx(reserved: *mut c_void, co_init: u32) -> i32;
    fn CoCreateInstance(
        clsid: *const Guid,
        outer: *mut c_void,
        cls_ctx: u32,
        iid: *const Guid,
        out: *mut *mut c_void,
    ) -> i32;
    fn CoTaskMemFree(pv: *mut c_void);
    fn PropVariantClear(pvar: *mut PropVariant) -> i32;
    fn CreateEventA(attrs: *mut c_void, manual: i32, initial: i32, name: *const i8) -> *mut c_void;
    fn WaitForSingleObject(handle: *mut c_void, ms: u32) -> u32;
    fn CloseHandle(handle: *mut c_void) -> i32;
    fn AvSetMmThreadCharacteristicsA(task_name: *const i8, task_index: *mut u32) -> *mut c_void;
    fn AvRevertMmThreadCharacteristics(avrt_handle: *mut c_void) -> i32;
}

#[inline]
unsafe fn vtbl<'a, V>(obj: *mut c_void) -> &'a V {
    unsafe { &**(obj as *mut *const V) }
}

#[inline]
unsafe fn com_release(obj: *mut c_void) {
    if !obj.is_null() {
        unsafe {
            let v: &IUnknownVtbl = vtbl(obj);
            (v.release)(obj);
        }
    }
}

fn init_com() {
    thread_local! {
        static INIT: () = {
            unsafe {
                let _ = CoInitializeEx(std::ptr::null_mut(), COINIT_MULTITHREADED);
            }
        };
    }
    INIT.with(|_| ());
}

unsafe fn wide_to_string(ptr: *const u16) -> String {
    if ptr.is_null() {
        return String::new();
    }
    let mut len = 0usize;
    unsafe {
        while *ptr.add(len) != 0 {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(ptr, len);
        OsString::from_wide(slice).to_string_lossy().into_owned()
    }
}

unsafe fn create_enumerator() -> Option<*mut c_void> {
    init_com();
    let mut ptr: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        CoCreateInstance(
            &CLSID_MM_DEVICE_ENUMERATOR,
            std::ptr::null_mut(),
            CLSCTX_ALL,
            &IID_IMM_DEVICE_ENUMERATOR,
            &mut ptr,
        )
    };
    if hr >= 0 && !ptr.is_null() { Some(ptr) } else { None }
}

unsafe fn device_id(dev: *mut c_void) -> String {
    let mut raw: *mut u16 = std::ptr::null_mut();
    let hr = unsafe { (vtbl::<IMMDeviceVtbl>(dev).get_id)(dev, &mut raw) };
    if hr < 0 || raw.is_null() {
        return String::new();
    }
    let s = unsafe { wide_to_string(raw) };
    unsafe { CoTaskMemFree(raw as *mut c_void) };
    s
}

unsafe fn device_friendly_name(dev: *mut c_void) -> String {
    let mut store: *mut c_void = std::ptr::null_mut();
    let hr = unsafe { (vtbl::<IMMDeviceVtbl>(dev).open_property_store)(dev, STGM_READ, &mut store) };
    if hr < 0 || store.is_null() {
        return "Unknown".to_string();
    }
    let mut prop = PropVariant {
        vt: 0,
        _r1: 0,
        _r2: 0,
        _r3: 0,
        ptr: std::ptr::null_mut(),
        _pad: 0,
    };
    let hr = unsafe {
        (vtbl::<IPropertyStoreVtbl>(store).get_value)(store, &PKEY_DEVICE_FRIENDLY_NAME, &mut prop)
    };
    let name = if hr >= 0 && prop.vt == VT_LPWSTR && !prop.ptr.is_null() {
        unsafe { wide_to_string(prop.ptr) }
    } else {
        "Unknown".to_string()
    };
    unsafe {
        let _ = PropVariantClear(&mut prop);
        com_release(store);
    }
    name
}

unsafe fn get_default_endpoint(enumerator: *mut c_void) -> Option<*mut c_void> {
    let mut dev: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (vtbl::<IMMDeviceEnumeratorVtbl>(enumerator).get_default_audio_endpoint)(
            enumerator,
            E_RENDER,
            E_CONSOLE,
            &mut dev,
        )
    };
    if hr >= 0 && !dev.is_null() { Some(dev) } else { None }
}

unsafe fn find_endpoint_by_name(enumerator: *mut c_void, target: &str) -> Option<*mut c_void> {
    let mut coll: *mut c_void = std::ptr::null_mut();
    let hr = unsafe {
        (vtbl::<IMMDeviceEnumeratorVtbl>(enumerator).enum_audio_endpoints)(
            enumerator,
            E_RENDER,
            DEVICE_STATE_ACTIVE,
            &mut coll,
        )
    };
    if hr < 0 || coll.is_null() {
        return None;
    }
    let mut count: u32 = 0;
    let _ = unsafe { (vtbl::<IMMDeviceCollectionVtbl>(coll).get_count)(coll, &mut count) };
    let mut found = None;
    for i in 0..count {
        let mut dev: *mut c_void = std::ptr::null_mut();
        if unsafe { (vtbl::<IMMDeviceCollectionVtbl>(coll).item)(coll, i, &mut dev) } >= 0
            && !dev.is_null()
        {
            if unsafe { device_friendly_name(dev) } == target {
                found = Some(dev);
                break;
            }
            unsafe { com_release(dev) };
        }
    }
    unsafe { com_release(coll) };
    found
}

pub fn default_device() -> Option<DeviceInfo> {
    unsafe {
        let enumerator = create_enumerator()?;
        let dev = get_default_endpoint(enumerator);
        let info = dev.map(|d| {
            let name = device_friendly_name(d);
            com_release(d);
            DeviceInfo {
                name,
                is_default: true,
            }
        });
        com_release(enumerator);
        info
    }
}

pub fn list_devices() -> Vec<DeviceInfo> {
    unsafe {
        let Some(enumerator) = create_enumerator() else {
            return Vec::new();
        };
        let default_id = get_default_endpoint(enumerator)
            .map(|d| {
                let id = device_id(d);
                com_release(d);
                id
            })
            .unwrap_or_default();

        let mut coll: *mut c_void = std::ptr::null_mut();
        let hr = (vtbl::<IMMDeviceEnumeratorVtbl>(enumerator).enum_audio_endpoints)(
            enumerator,
            E_RENDER,
            DEVICE_STATE_ACTIVE,
            &mut coll,
        );
        let mut out = Vec::new();
        if hr >= 0 && !coll.is_null() {
            let mut count: u32 = 0;
            let _ = (vtbl::<IMMDeviceCollectionVtbl>(coll).get_count)(coll, &mut count);
            for i in 0..count {
                let mut dev: *mut c_void = std::ptr::null_mut();
                if (vtbl::<IMMDeviceCollectionVtbl>(coll).item)(coll, i, &mut dev) >= 0
                    && !dev.is_null()
                {
                    let id = device_id(dev);
                    let name = device_friendly_name(dev);
                    out.push(DeviceInfo {
                        name,
                        is_default: !default_id.is_empty() && id == default_id,
                    });
                    com_release(dev);
                }
            }
            com_release(coll);
        }
        com_release(enumerator);
        out
    }
}

struct WasapiStream {
    client: *mut c_void,
    render: *mut c_void,
    event: *mut c_void,
    buffer_frames: u32,
    channels: u32,
    device_id: String,
    device_name: String,
}

impl WasapiStream {
    unsafe fn open(
        enumerator: *mut c_void,
        target_name: Option<&str>,
        sample_rate: u32,
        channels: u32,
    ) -> Option<Self> {
        let dev = match target_name {
            Some(name) if !name.is_empty() => unsafe { find_endpoint_by_name(enumerator, name)? },
            _ => unsafe { get_default_endpoint(enumerator)? },
        };
        let dev_id = unsafe { device_id(dev) };
        let dev_name = unsafe { device_friendly_name(dev) };

        let mut client: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            (vtbl::<IMMDeviceVtbl>(dev).activate)(
                dev,
                &IID_IAUDIO_CLIENT,
                CLSCTX_ALL,
                std::ptr::null_mut(),
                &mut client,
            )
        };
        unsafe { com_release(dev) };
        if hr < 0 || client.is_null() {
            return None;
        }

        let mut default_period: i64 = 0;
        let mut min_period: i64 = 0;
        let _ = unsafe {
            (vtbl::<IAudioClientVtbl>(client).get_device_period)(
                client,
                &mut default_period,
                &mut min_period,
            )
        };

        let block_align = (channels * 4) as u16;
        let wfx = WaveFormatEx {
            format_tag: WAVE_FORMAT_IEEE_FLOAT,
            channels: channels as u16,
            samples_per_sec: sample_rate,
            avg_bytes_per_sec: sample_rate * (block_align as u32),
            block_align,
            bits_per_sample: 32,
            cb_size: 0,
        };

        let flags = AUDCLNT_STREAMFLAGS_EVENTCALLBACK
            | AUDCLNT_STREAMFLAGS_AUTOCONVERTPCM
            | AUDCLNT_STREAMFLAGS_SRC_DEFAULT_QUALITY;
        // Request a 50ms shared-mode buffer (in 100ns units) for jitter headroom.
        let buffer_hns = 500_000i64.max(default_period * 4);
        let mut hr = unsafe {
            (vtbl::<IAudioClientVtbl>(client).initialize)(
                client,
                AUDCLNT_SHAREMODE_SHARED,
                flags,
                buffer_hns,
                0,
                &wfx,
                std::ptr::null(),
            )
        };
        if hr < 0 {
            hr = unsafe {
                (vtbl::<IAudioClientVtbl>(client).initialize)(
                    client,
                    AUDCLNT_SHAREMODE_SHARED,
                    flags,
                    default_period,
                    0,
                    &wfx,
                    std::ptr::null(),
                )
            };
        }
        if hr < 0 {
            unsafe { com_release(client) };
            return None;
        }

        let event = unsafe { CreateEventA(std::ptr::null_mut(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            unsafe { com_release(client) };
            return None;
        }
        if unsafe { (vtbl::<IAudioClientVtbl>(client).set_event_handle)(client, event as isize) } < 0
        {
            unsafe {
                CloseHandle(event);
                com_release(client);
            }
            return None;
        }

        let mut render: *mut c_void = std::ptr::null_mut();
        if unsafe {
            (vtbl::<IAudioClientVtbl>(client).get_service)(
                client,
                &IID_IAUDIO_RENDER_CLIENT,
                &mut render,
            )
        } < 0
            || render.is_null()
        {
            unsafe {
                CloseHandle(event);
                com_release(client);
            }
            return None;
        }

        let mut buffer_frames: u32 = 0;
        if unsafe { (vtbl::<IAudioClientVtbl>(client).get_buffer_size)(client, &mut buffer_frames) }
            < 0
        {
            unsafe {
                com_release(render);
                CloseHandle(event);
                com_release(client);
            }
            return None;
        }

        if unsafe { (vtbl::<IAudioClientVtbl>(client).start)(client) } < 0 {
            unsafe {
                com_release(render);
                CloseHandle(event);
                com_release(client);
            }
            return None;
        }

        Some(Self {
            client,
            render,
            event,
            buffer_frames,
            channels,
            device_id: dev_id,
            device_name: dev_name,
        })
    }

    unsafe fn render_available(&self, callback: RawCallback, user_ctx: *mut c_void) -> bool {
        let mut padding: u32 = 0;
        if unsafe { (vtbl::<IAudioClientVtbl>(self.client).get_current_padding)(self.client, &mut padding) }
            < 0
        {
            return false;
        }
        let frames = self.buffer_frames.saturating_sub(padding);
        if frames == 0 {
            return true;
        }
        let mut ptr: *mut u8 = std::ptr::null_mut();
        if unsafe { (vtbl::<IAudioRenderClientVtbl>(self.render).get_buffer)(self.render, frames, &mut ptr) }
            < 0
            || ptr.is_null()
        {
            return false;
        }
        let total_samples = (frames as usize) * (self.channels as usize);
        callback(user_ctx, ptr as *mut f32, total_samples);
        let hr = unsafe {
            (vtbl::<IAudioRenderClientVtbl>(self.render).release_buffer)(self.render, frames, 0)
        };
        hr >= 0
    }
}

impl Drop for WasapiStream {
    fn drop(&mut self) {
        unsafe {
            let _ = (vtbl::<IAudioClientVtbl>(self.client).stop)(self.client);
            com_release(self.render);
            com_release(self.client);
            if !self.event.is_null() {
                CloseHandle(self.event);
            }
        }
    }
}

pub(crate) struct PlatformStream {
    shared: Arc<SharedAudio>,
    thread: Option<JoinHandle<()>>,
}

impl PlatformStream {
    pub fn start(
        shared: Arc<SharedAudio>,
        initial_device: Option<&str>,
        callback: RawCallback,
        user_ctx: *mut c_void,
    ) -> Option<Self> {
        let init_name = initial_device.map(|s| s.to_string());
        let ready = Arc::new(AtomicI32::new(0));
        let ready_t = Arc::clone(&ready);
        let shared_t = Arc::clone(&shared);
        let ctx_addr = user_ctx as usize;

        let thread = std::thread::Builder::new()
            .name("neoaudio-wasapi".to_string())
            .spawn(move || unsafe {
                let mut task_idx: u32 = 0;
                let avrt = AvSetMmThreadCharacteristicsA(
                    b"Pro Audio\0".as_ptr() as *const i8,
                    &mut task_idx,
                );
                let Some(enumerator) = create_enumerator() else {
                    ready_t.store(-1, Ordering::Release);
                    return;
                };

                let mut pinned_name = init_name;
                let mut stream = WasapiStream::open(
                    enumerator,
                    pinned_name.as_deref(),
                    shared_t.sample_rate,
                    shared_t.channels,
                );
                if let Some(ref s) = stream {
                    shared_t.set_active_device(&s.device_name);
                    ready_t.store(1, Ordering::Release);
                } else {
                    ready_t.store(-1, Ordering::Release);
                    com_release(enumerator);
                    if !avrt.is_null() {
                        AvRevertMmThreadCharacteristics(avrt);
                    }
                    return;
                }

                let default_changed = Arc::new(AtomicBool::new(false));
                let notifier = Box::into_raw(Box::new(DefaultDeviceNotifier {
                    vtbl: &NOTIFIER_VTBL,
                    refs: AtomicU32::new(1),
                    changed: Arc::clone(&default_changed),
                })) as *mut c_void;
                let notifier_registered = (vtbl::<IMMDeviceEnumeratorVtbl>(enumerator)
                    .register_endpoint_notification_callback)(
                    enumerator, notifier
                ) >= 0;

                let mut switch_seq = shared_t.switch_seq.load(Ordering::Acquire);
                let ctx_ptr = ctx_addr as *mut c_void;

                while !shared_t.shutdown.load(Ordering::Relaxed) {
                    if let Some(req) = shared_t.take_device_switch(&mut switch_seq) {
                        pinned_name = if req.is_empty() { None } else { Some(req) };
                        drop(stream.take());
                        if let Some(s) = WasapiStream::open(
                            enumerator,
                            pinned_name.as_deref(),
                            shared_t.sample_rate,
                            shared_t.channels,
                        ) {
                            shared_t.set_active_device(&s.device_name);
                            stream = Some(s);
                        }
                    }

                    // React to OS default-device change notifications without polling COM on the RT thread.
                    if shared_t.follow_default.load(Ordering::Relaxed)
                        && default_changed.swap(false, Ordering::AcqRel)
                    {
                        if let Some(def) = get_default_endpoint(enumerator) {
                            let def_id = device_id(def);
                            com_release(def);
                            let needs_switch = match &stream {
                                Some(s) => !def_id.is_empty() && s.device_id != def_id,
                                None => !def_id.is_empty(),
                            };
                            if needs_switch {
                                drop(stream.take());
                                if let Some(s) = WasapiStream::open(
                                    enumerator,
                                    None,
                                    shared_t.sample_rate,
                                    shared_t.channels,
                                ) {
                                    shared_t.set_active_device(&s.device_name);
                                    stream = Some(s);
                                }
                            }
                        }
                    }

                    if let Some(ref s) = stream {
                        WaitForSingleObject(s.event, 20);
                        if shared_t.shutdown.load(Ordering::Relaxed) {
                            break;
                        }
                        if !s.render_available(callback, ctx_ptr) {
                            // Device invalidated or unplugged; drop and attempt recovery.
                            drop(stream.take());
                            let target = if shared_t.follow_default.load(Ordering::Relaxed) {
                                None
                            } else {
                                pinned_name.as_deref()
                            };
                            if let Some(new_s) = WasapiStream::open(
                                enumerator,
                                target,
                                shared_t.sample_rate,
                                shared_t.channels,
                            ) {
                                shared_t.set_active_device(&new_s.device_name);
                                stream = Some(new_s);
                            }
                        }
                    } else {
                        std::thread::sleep(Duration::from_millis(50));
                        let target = if shared_t.follow_default.load(Ordering::Relaxed) {
                            None
                        } else {
                            pinned_name.as_deref()
                        };
                        if let Some(new_s) = WasapiStream::open(
                            enumerator,
                            target,
                            shared_t.sample_rate,
                            shared_t.channels,
                        ) {
                            shared_t.set_active_device(&new_s.device_name);
                            stream = Some(new_s);
                        }
                    }
                }

                drop(stream);
                if notifier_registered {
                    let _ = (vtbl::<IMMDeviceEnumeratorVtbl>(enumerator)
                        .unregister_endpoint_notification_callback)(
                        enumerator, notifier
                    );
                }
                com_release(notifier);
                com_release(enumerator);
                if !avrt.is_null() {
                    AvRevertMmThreadCharacteristics(avrt);
                }
            })
            .ok()?;

        loop {
            match ready.load(Ordering::Acquire) {
                1 => {
                    return Some(Self {
                        shared,
                        thread: Some(thread),
                    });
                }
                -1 => {
                    let _ = thread.join();
                    return None;
                }
                _ => std::thread::sleep(Duration::from_millis(1)),
            }
        }
    }
}

impl Drop for PlatformStream {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

// ---------------------------------------------------------------------------
// Media Foundation (IMFSourceReader) audio file decoder
// ---------------------------------------------------------------------------

const MF_VERSION: u32 = (0x0002 << 16) | 0x0070;
const MFSTARTUP_LITE: u32 = 0x1;
const MF_SOURCE_READER_ALL_STREAMS: u32 = 0xffff_fffe;
const MF_SOURCE_READER_FIRST_AUDIO_STREAM: u32 = 0xffff_fffd;
const MF_SOURCE_READER_MEDIASOURCE: u32 = 0xffff_ffff;
const MF_SOURCE_READERF_ERROR: u32 = 0x1;
const MF_SOURCE_READERF_ENDOFSTREAM: u32 = 0x2;
const VT_I8: u16 = 20;
const VT_UI8: u16 = 21;

const GUID_NULL: Guid = Guid::from_u128(0);
const MF_MT_MAJOR_TYPE: Guid = Guid::from_u128(0x48eba18e_f8c9_4687_bf11_0a74c9f96a8f);
const MF_MT_SUBTYPE: Guid = Guid::from_u128(0xf7e34c9a_42e8_4714_b74b_cb29d72c35e5);
const MF_MT_AUDIO_NUM_CHANNELS: Guid = Guid::from_u128(0x37e48bf5_645e_4c5b_89de_ada9e29b696a);
const MF_MT_AUDIO_SAMPLES_PER_SECOND: Guid =
    Guid::from_u128(0x5faeeae7_0290_4c31_9e8a_c534f68d9dba);
const MF_MEDIA_TYPE_AUDIO: Guid = Guid::from_u128(0x73647561_0000_0010_8000_00aa00389b71);
const MF_AUDIO_FORMAT_FLOAT: Guid = Guid::from_u128(0x00000003_0000_0010_8000_00aa00389b71);
const MF_PD_DURATION: Guid = Guid::from_u128(0x6c990d33_bb8e_477a_8598_0d5d96fcd88a);

#[repr(C)]
struct MfPropVariant {
    vt: u16,
    _r1: u16,
    _r2: u16,
    _r3: u16,
    val: u64,
    #[cfg(target_pointer_width = "64")]
    _pad: u64,
}

#[link(name = "mfplat")]
#[link(name = "mfreadwrite")]
unsafe extern "system" {
    fn MFStartup(version: u32, flags: u32) -> i32;
    fn MFShutdown() -> i32;
    fn MFCreateMediaType(out_type: *mut *mut c_void) -> i32;
    fn MFCreateSourceReaderFromURL(
        url: *const u16,
        attrs: *mut c_void,
        out_reader: *mut *mut c_void,
    ) -> i32;
}

#[inline]
unsafe fn com_slot(obj: *mut c_void, slot: usize) -> *const c_void {
    unsafe { *(*(obj as *const *const *const c_void)).add(slot) }
}

pub(crate) struct PlatformDecoder {
    reader: *mut c_void,
    path_wide: Vec<u16>,
    is_flac: bool,
    sample_pos: u64,
    sample_rate: u32,
    channels: u32,
    duration_secs: Option<f64>,
    pending: Vec<f32>,
    pending_pos: usize,
    eof: bool,
}

unsafe impl Send for PlatformDecoder {}

impl PlatformDecoder {
    unsafe fn create_reader(wide: &[u16]) -> Result<*mut c_void, String> {
        let mut reader: *mut c_void = std::ptr::null_mut();
        let hr = unsafe {
            MFCreateSourceReaderFromURL(wide.as_ptr(), std::ptr::null_mut(), &mut reader)
        };
        if hr < 0 || reader.is_null() {
            return Err(format!(
                "MFCreateSourceReaderFromURL failed: 0x{:08x}",
                hr as u32
            ));
        }

        let set_sel: unsafe extern "system" fn(*mut c_void, u32, i32) -> i32 =
            unsafe { std::mem::transmute(com_slot(reader, 4)) };
        let _ = unsafe { set_sel(reader, MF_SOURCE_READER_ALL_STREAMS, 0) };
        let hr = unsafe { set_sel(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, 1) };
        if hr < 0 {
            unsafe { com_release(reader) };
            return Err(format!("No audio stream found: 0x{:08x}", hr as u32));
        }

        // Request decoded IEEE float PCM output.
        let mut partial: *mut c_void = std::ptr::null_mut();
        let hr = unsafe { MFCreateMediaType(&mut partial) };
        if hr < 0 || partial.is_null() {
            unsafe { com_release(reader) };
            return Err(format!("MFCreateMediaType failed: 0x{:08x}", hr as u32));
        }
        let set_guid: unsafe extern "system" fn(*mut c_void, *const Guid, *const Guid) -> i32 =
            unsafe { std::mem::transmute(com_slot(partial, 24)) };
        let hr1 = unsafe { set_guid(partial, &MF_MT_MAJOR_TYPE, &MF_MEDIA_TYPE_AUDIO) };
        let hr2 = unsafe { set_guid(partial, &MF_MT_SUBTYPE, &MF_AUDIO_FORMAT_FLOAT) };
        let set_mt: unsafe extern "system" fn(*mut c_void, u32, *mut u32, *mut c_void) -> i32 =
            unsafe { std::mem::transmute(com_slot(reader, 7)) };
        let hr3 = if hr1 >= 0 && hr2 >= 0 {
            unsafe {
                set_mt(
                    reader,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    std::ptr::null_mut(),
                    partial,
                )
            }
        } else {
            hr1.min(hr2)
        };
        unsafe { com_release(partial) };
        if hr3 < 0 {
            unsafe { com_release(reader) };
            return Err(format!("SetCurrentMediaType failed: 0x{:08x}", hr3 as u32));
        }
        Ok(reader)
    }

    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        use std::os::windows::ffi::OsStrExt;
        init_com();

        let wide: Vec<u16> = path.as_os_str().encode_wide().chain(Some(0)).collect();
        let is_flac = path
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| e.eq_ignore_ascii_case("flac"));
        unsafe {
            let hr = MFStartup(MF_VERSION, MFSTARTUP_LITE);
            if hr < 0 {
                return Err(format!("MFStartup failed: 0x{:08x}", hr as u32));
            }

            let reader = match Self::create_reader(&wide) {
                Ok(r) => r,
                Err(e) => {
                    MFShutdown();
                    return Err(e);
                }
            };

            // Read back the actual decoded sample rate and channel count.
            let mut actual: *mut c_void = std::ptr::null_mut();
            let get_mt: unsafe extern "system" fn(*mut c_void, u32, *mut *mut c_void) -> i32 =
                std::mem::transmute(com_slot(reader, 6));
            let hr = get_mt(reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM, &mut actual);
            if hr < 0 || actual.is_null() {
                com_release(reader);
                MFShutdown();
                return Err(format!("GetCurrentMediaType failed: 0x{:08x}", hr as u32));
            }
            let get_u32: unsafe extern "system" fn(*mut c_void, *const Guid, *mut u32) -> i32 =
                std::mem::transmute(com_slot(actual, 7));
            let mut sample_rate = 0u32;
            let mut channels = 0u32;
            let hr_sr = get_u32(actual, &MF_MT_AUDIO_SAMPLES_PER_SECOND, &mut sample_rate);
            let hr_ch = get_u32(actual, &MF_MT_AUDIO_NUM_CHANNELS, &mut channels);
            com_release(actual);
            if hr_sr < 0 || hr_ch < 0 || sample_rate == 0 || channels == 0 {
                com_release(reader);
                MFShutdown();
                return Err("Failed to query decoded audio format".into());
            }

            // Query duration in 100ns units if available.
            let mut pv: MfPropVariant = std::mem::zeroed();
            let get_attr: unsafe extern "system" fn(
                *mut c_void,
                u32,
                *const Guid,
                *mut MfPropVariant,
            ) -> i32 = std::mem::transmute(com_slot(reader, 12));
            let duration_secs = if get_attr(
                reader,
                MF_SOURCE_READER_MEDIASOURCE,
                &MF_PD_DURATION,
                &mut pv,
            ) >= 0
            {
                let d = match pv.vt {
                    VT_UI8 => Some(pv.val as f64 / 10_000_000.0),
                    VT_I8 if (pv.val as i64) >= 0 => Some((pv.val as i64) as f64 / 10_000_000.0),
                    _ => None,
                };
                PropVariantClear(&mut pv as *mut MfPropVariant as *mut PropVariant);
                d
            } else {
                None
            };

            Ok(Self {
                reader,
                path_wide: wide,
                is_flac,
                sample_pos: 0,
                sample_rate,
                channels,
                duration_secs,
                pending: Vec::new(),
                pending_pos: 0,
                eof: false,
            })
        }
    }

    pub fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    pub fn channels(&self) -> u32 {
        self.channels
    }

    pub fn duration_secs(&self) -> Option<f64> {
        self.duration_secs
    }

    pub fn read(&mut self, out: &mut [f32]) -> usize {
        let mut written = 0usize;

        if self.pending_pos < self.pending.len() {
            let avail = self.pending.len() - self.pending_pos;
            let n = avail.min(out.len());
            out[..n].copy_from_slice(&self.pending[self.pending_pos..self.pending_pos + n]);
            self.pending_pos += n;
            written += n;
            if self.pending_pos == self.pending.len() {
                self.pending.clear();
                self.pending_pos = 0;
            }
        }

        if written == out.len() || self.eof {
            self.sample_pos += written as u64;
            return written;
        }

        unsafe {
            let read_sample: unsafe extern "system" fn(
                *mut c_void,
                u32,
                u32,
                *mut u32,
                *mut u32,
                *mut i64,
                *mut *mut c_void,
            ) -> i32 = std::mem::transmute(com_slot(self.reader, 9));

            let mut empty_reads = 0u32;
            while written < out.len() {
                let mut flags = 0u32;
                let mut sample: *mut c_void = std::ptr::null_mut();
                let hr = read_sample(
                    self.reader,
                    MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                    0,
                    std::ptr::null_mut(),
                    &mut flags,
                    std::ptr::null_mut(),
                    &mut sample,
                );
                if hr < 0 {
                    self.eof = true;
                    break;
                }
                if (flags & (MF_SOURCE_READERF_ERROR | MF_SOURCE_READERF_ENDOFSTREAM)) != 0 {
                    if !sample.is_null() {
                        com_release(sample);
                    }
                    self.eof = true;
                    break;
                }
                if sample.is_null() {
                    empty_reads += 1;
                    if empty_reads >= 32 {
                        self.eof = true;
                        break;
                    }
                    continue;
                }

                let mut buf: *mut c_void = std::ptr::null_mut();
                let to_buf: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                    std::mem::transmute(com_slot(sample, 41));
                let hr = to_buf(sample, &mut buf);
                com_release(sample);
                if hr < 0 || buf.is_null() {
                    empty_reads += 1;
                    if empty_reads >= 32 {
                        self.eof = true;
                        break;
                    }
                    continue;
                }

                let lock: unsafe extern "system" fn(
                    *mut c_void,
                    *mut *mut u8,
                    *mut u32,
                    *mut u32,
                ) -> i32 = std::mem::transmute(com_slot(buf, 3));
                let unlock: unsafe extern "system" fn(*mut c_void) -> i32 =
                    std::mem::transmute(com_slot(buf, 4));
                let mut ptr: *mut u8 = std::ptr::null_mut();
                let mut byte_len = 0u32;
                let prev_written = written;
                if lock(buf, &mut ptr, std::ptr::null_mut(), &mut byte_len) >= 0
                    && !ptr.is_null()
                    && byte_len >= 4
                {
                    let count = (byte_len as usize) / 4;
                    let space = out.len() - written;
                    let direct = count.min(space);
                    std::ptr::copy_nonoverlapping(
                        ptr as *const f32,
                        out.as_mut_ptr().add(written),
                        direct,
                    );
                    written += direct;
                    if count > direct {
                        let extra = count - direct;
                        self.pending.clear();
                        self.pending.reserve(extra);
                        std::ptr::copy_nonoverlapping(
                            (ptr as *const f32).add(direct),
                            self.pending.as_mut_ptr(),
                            extra,
                        );
                        self.pending.set_len(extra);
                        self.pending_pos = 0;
                    }
                    let _ = unlock(buf);
                }
                com_release(buf);
                if written == prev_written {
                    empty_reads += 1;
                    if empty_reads >= 32 {
                        self.eof = true;
                        break;
                    }
                } else {
                    empty_reads = 0;
                }
            }
        }

        self.sample_pos += written as u64;
        written
    }

    pub fn seek(&mut self, seconds: f64) -> bool {
        let secs = seconds.max(0.0);
        if self.is_flac {
            // Windows Media Foundation's inbox FLAC source (mfflac.dll) ignores
            // SetCurrentPosition before ReadSample and deadlocks inside ReadSample
            // if SetCurrentPosition is called after reading has started. Seek FLAC
            // reliably by fast-skipping decoded samples (reopening only on backward seek).
            let target_samples =
                ((secs * (self.sample_rate as f64)).round() as u64) * (self.channels as u64);
            let pending_avail = (self.pending.len() - self.pending_pos) as u64;
            if target_samples >= self.sample_pos && target_samples < self.sample_pos + pending_avail
            {
                self.pending_pos += (target_samples - self.sample_pos) as usize;
                self.sample_pos = target_samples;
                self.eof = false;
                return true;
            }
            if target_samples < self.sample_pos {
                let Ok(new_reader) = (unsafe { Self::create_reader(&self.path_wide) }) else {
                    return false;
                };
                unsafe { com_release(self.reader) };
                self.reader = new_reader;
                self.pending.clear();
                self.pending_pos = 0;
                self.sample_pos = 0;
                self.eof = false;
            } else {
                self.sample_pos += pending_avail;
                self.pending.clear();
                self.pending_pos = 0;
            }
            if self.sample_pos >= target_samples {
                return true;
            }
            unsafe {
                let read_sample: unsafe extern "system" fn(
                    *mut c_void,
                    u32,
                    u32,
                    *mut u32,
                    *mut u32,
                    *mut i64,
                    *mut *mut c_void,
                ) -> i32 = std::mem::transmute(com_slot(self.reader, 9));
                let mut empty_reads = 0u32;
                while self.sample_pos < target_samples {
                    let mut flags = 0u32;
                    let mut sample: *mut c_void = std::ptr::null_mut();
                    let hr = read_sample(
                        self.reader,
                        MF_SOURCE_READER_FIRST_AUDIO_STREAM,
                        0,
                        std::ptr::null_mut(),
                        &mut flags,
                        std::ptr::null_mut(),
                        &mut sample,
                    );
                    if hr < 0
                        || (flags & (MF_SOURCE_READERF_ERROR | MF_SOURCE_READERF_ENDOFSTREAM)) != 0
                    {
                        if !sample.is_null() {
                            com_release(sample);
                        }
                        self.eof = true;
                        break;
                    }
                    if sample.is_null() {
                        empty_reads += 1;
                        if empty_reads >= 32 {
                            self.eof = true;
                            break;
                        }
                        continue;
                    }
                    let get_total_len: unsafe extern "system" fn(*mut c_void, *mut u32) -> i32 =
                        std::mem::transmute(com_slot(sample, 45));
                    let mut byte_len = 0u32;
                    if get_total_len(sample, &mut byte_len) < 0 || byte_len < 4 {
                        com_release(sample);
                        empty_reads += 1;
                        if empty_reads >= 32 {
                            self.eof = true;
                            break;
                        }
                        continue;
                    }
                    empty_reads = 0;
                    let count = (byte_len as u64) / 4;
                    if self.sample_pos + count <= target_samples {
                        com_release(sample);
                        self.sample_pos += count;
                    } else {
                        let skip = (target_samples - self.sample_pos) as usize;
                        let mut buf: *mut c_void = std::ptr::null_mut();
                        let to_buf: unsafe extern "system" fn(*mut c_void, *mut *mut c_void) -> i32 =
                            std::mem::transmute(com_slot(sample, 41));
                        let hr = to_buf(sample, &mut buf);
                        com_release(sample);
                        if hr >= 0 && !buf.is_null() {
                            let lock: unsafe extern "system" fn(
                                *mut c_void,
                                *mut *mut u8,
                                *mut u32,
                                *mut u32,
                            ) -> i32 = std::mem::transmute(com_slot(buf, 3));
                            let unlock: unsafe extern "system" fn(*mut c_void) -> i32 =
                                std::mem::transmute(com_slot(buf, 4));
                            let mut ptr: *mut u8 = std::ptr::null_mut();
                            let mut locked_len = 0u32;
                            if lock(buf, &mut ptr, std::ptr::null_mut(), &mut locked_len) >= 0
                                && !ptr.is_null()
                            {
                                let actual = (locked_len as usize) / 4;
                                if skip < actual {
                                    let keep = actual - skip;
                                    self.pending.clear();
                                    self.pending.reserve(keep);
                                    std::ptr::copy_nonoverlapping(
                                        (ptr as *const f32).add(skip),
                                        self.pending.as_mut_ptr(),
                                        keep,
                                    );
                                    self.pending.set_len(keep);
                                    self.pending_pos = 0;
                                }
                                let _ = unlock(buf);
                            }
                            com_release(buf);
                        }
                        self.sample_pos = target_samples;
                        break;
                    }
                }
            }
            return true;
        }

        self.pending.clear();
        self.pending_pos = 0;
        self.eof = false;
        let hns = (secs * 10_000_000.0).round() as i64;
        unsafe {
            let flush: unsafe extern "system" fn(*mut c_void, u32) -> i32 =
                std::mem::transmute(com_slot(self.reader, 10));
            let _ = flush(self.reader, MF_SOURCE_READER_FIRST_AUDIO_STREAM);
            let mut pv: MfPropVariant = std::mem::zeroed();
            pv.vt = VT_I8;
            pv.val = hns as u64;
            let set_pos: unsafe extern "system" fn(
                *mut c_void,
                *const Guid,
                *const MfPropVariant,
            ) -> i32 = std::mem::transmute(com_slot(self.reader, 8));
            set_pos(self.reader, &GUID_NULL, &pv) >= 0
        }
    }
}

impl Drop for PlatformDecoder {
    fn drop(&mut self) {
        unsafe {
            com_release(self.reader);
            MFShutdown();
        }
    }
}
