//! Zero-dependency Windows WASAPI output backend with device enumeration and hot switching.

use crate::{DeviceInfo, RawCallback, SharedAudio};
use std::ffi::{OsString, c_void};
use std::os::windows::ffi::OsStringExt;
use std::sync::Arc;
use std::sync::atomic::{AtomicI32, Ordering};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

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

const CLSID_MM_DEVICE_ENUMERATOR: Guid = Guid::from_u128(0xbcde0395_e52f_467c_8e3d_c4579291692e);
const IID_IMM_DEVICE_ENUMERATOR: Guid = Guid::from_u128(0xa95664d2_9614_4f35_a746_de8db63617e6);
const IID_IAUDIO_CLIENT: Guid = Guid::from_u128(0x1cb9ad4c_dbfa_4c32_b178_c2f568a703b2);
const IID_IAUDIO_RENDER_CLIENT: Guid = Guid::from_u128(0xf294acfc_3146_4483_a7bf_addca7c260e2);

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
}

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
        let hr = unsafe {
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

                let mut switch_seq = shared_t.switch_seq.load(Ordering::Acquire);
                let mut last_default_check = Instant::now();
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

                    // Poll default device changes every 250ms when following system default.
                    if shared_t.follow_default.load(Ordering::Relaxed)
                        && last_default_check.elapsed() >= Duration::from_millis(250)
                    {
                        last_default_check = Instant::now();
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
