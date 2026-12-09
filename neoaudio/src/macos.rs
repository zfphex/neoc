//! Zero-dependency macOS CoreAudio HAL AudioUnit backend with device enumeration and hot switching.

use crate::{DeviceInfo, RawCallback, SharedAudio};
use std::ffi::{CStr, c_char, c_void};
use std::sync::Arc;
use std::sync::atomic::Ordering;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

type OSStatus = i32;
type AudioObjectID = u32;
type AudioComponent = *mut c_void;
type AudioUnit = *mut c_void;
type CFStringRef = *const c_void;

const fn four_cc(s: &[u8; 4]) -> u32 {
    ((s[0] as u32) << 24) | ((s[1] as u32) << 16) | ((s[2] as u32) << 8) | (s[3] as u32)
}

const K_AUDIO_OBJECT_SYSTEM_OBJECT: AudioObjectID = 1;
const K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL: u32 = four_cc(b"glob");
const K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT: u32 = four_cc(b"outp");
const K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN: u32 = 0;
const K_AUDIO_HARDWARE_PROPERTY_DEVICES: u32 = four_cc(b"dev#");
const K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE: u32 = four_cc(b"dOut");
const K_AUDIO_DEVICE_PROPERTY_DEVICE_NAME_CFSTRING: u32 = four_cc(b"lnam");
const K_AUDIO_DEVICE_PROPERTY_STREAM_CONFIGURATION: u32 = four_cc(b"slay");

const K_AUDIO_FORMAT_LINEAR_PCM: u32 = four_cc(b"lpcm");
const K_AUDIO_FORMAT_FLAG_IS_FLOAT: u32 = 1 << 0;
const K_AUDIO_FORMAT_FLAG_IS_PACKED: u32 = 1 << 3;

const K_AUDIO_UNIT_TYPE_OUTPUT: u32 = four_cc(b"auou");
const K_AUDIO_UNIT_SUB_TYPE_HAL_OUTPUT: u32 = four_cc(b"ahal");
const K_AUDIO_UNIT_MANUFACTURER_APPLE: u32 = four_cc(b"appl");
const K_AUDIO_UNIT_SCOPE_GLOBAL: u32 = 0;
const K_AUDIO_UNIT_SCOPE_INPUT: u32 = 1;
const K_AUDIO_UNIT_SCOPE_OUTPUT: u32 = 2;
const K_AUDIO_OUTPUT_UNIT_PROPERTY_CURRENT_DEVICE: u32 = 2000;
const K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO: u32 = 2003;
const K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT: u32 = 8;
const K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK: u32 = 23;
const K_CF_STRING_ENCODING_UTF8: u32 = 0x0800_0100;

#[repr(C)]
struct AudioObjectPropertyAddress {
    selector: u32,
    scope: u32,
    element: u32,
}

#[repr(C)]
struct AudioStreamBasicDescription {
    sample_rate: f64,
    format_id: u32,
    format_flags: u32,
    bytes_per_packet: u32,
    frames_per_packet: u32,
    bytes_per_frame: u32,
    channels_per_frame: u32,
    bits_per_channel: u32,
    reserved: u32,
}

#[repr(C)]
struct AudioBuffer {
    number_channels: u32,
    data_byte_size: u32,
    data: *mut c_void,
}

#[repr(C)]
struct AudioBufferList {
    number_buffers: u32,
    buffers: [AudioBuffer; 1],
}

#[repr(C)]
struct AudioComponentDescription {
    component_type: u32,
    component_sub_type: u32,
    component_manufacturer: u32,
    component_flags: u32,
    component_flags_mask: u32,
}

#[repr(C)]
struct AURenderCallbackStruct {
    input_proc: unsafe extern "C" fn(
        *mut c_void,
        *mut u32,
        *const c_void,
        u32,
        u32,
        *mut AudioBufferList,
    ) -> OSStatus,
    input_proc_ref_con: *mut c_void,
}

#[link(name = "CoreAudio", kind = "framework")]
#[link(name = "AudioUnit", kind = "framework")]
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn AudioObjectGetPropertyDataSize(
        id: AudioObjectID,
        addr: *const AudioObjectPropertyAddress,
        qual_size: u32,
        qual: *const c_void,
        out_size: *mut u32,
    ) -> OSStatus;
    fn AudioObjectGetPropertyData(
        id: AudioObjectID,
        addr: *const AudioObjectPropertyAddress,
        qual_size: u32,
        qual: *const c_void,
        io_size: *mut u32,
        out_data: *mut c_void,
    ) -> OSStatus;
    fn AudioComponentFindNext(
        comp: AudioComponent,
        desc: *const AudioComponentDescription,
    ) -> AudioComponent;
    fn AudioComponentInstanceNew(comp: AudioComponent, out: *mut AudioUnit) -> OSStatus;
    fn AudioComponentInstanceDispose(unit: AudioUnit) -> OSStatus;
    fn AudioUnitSetProperty(
        unit: AudioUnit,
        prop_id: u32,
        scope: u32,
        element: u32,
        data: *const c_void,
        size: u32,
    ) -> OSStatus;
    fn AudioUnitInitialize(unit: AudioUnit) -> OSStatus;
    fn AudioOutputUnitStart(unit: AudioUnit) -> OSStatus;
    fn AudioOutputUnitStop(unit: AudioUnit) -> OSStatus;

    fn CFStringGetCStringPtr(s: CFStringRef, encoding: u32) -> *const c_char;
    fn CFStringGetCString(s: CFStringRef, buf: *mut c_char, buf_size: isize, encoding: u32) -> u8;
    fn CFStringGetLength(s: CFStringRef) -> isize;
    fn CFStringGetMaximumSizeForEncoding(len: isize, encoding: u32) -> isize;
    fn CFRelease(cf: *const c_void);
}

fn cfstring_to_string(cf: CFStringRef) -> Option<String> {
    if cf.is_null() {
        return None;
    }
    unsafe {
        let ptr = CFStringGetCStringPtr(cf, K_CF_STRING_ENCODING_UTF8);
        if !ptr.is_null() {
            return Some(CStr::from_ptr(ptr).to_string_lossy().into_owned());
        }
        let len = CFStringGetLength(cf);
        if len == 0 {
            return Some(String::new());
        }
        let max_size = CFStringGetMaximumSizeForEncoding(len, K_CF_STRING_ENCODING_UTF8);
        if max_size <= 0 {
            return None;
        }
        let mut buf = vec![0u8; (max_size + 1) as usize];
        if CFStringGetCString(
            cf,
            buf.as_mut_ptr() as *mut c_char,
            buf.len() as isize,
            K_CF_STRING_ENCODING_UTF8,
        ) != 0
        {
            Some(
                CStr::from_ptr(buf.as_ptr() as *const c_char)
                    .to_string_lossy()
                    .into_owned(),
            )
        } else {
            None
        }
    }
}

fn default_output_id() -> Option<AudioObjectID> {
    let addr = AudioObjectPropertyAddress {
        selector: K_AUDIO_HARDWARE_PROPERTY_DEFAULT_OUTPUT_DEVICE,
        scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
        element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    };
    let mut id: AudioObjectID = 0;
    let mut size = std::mem::size_of::<AudioObjectID>() as u32;
    let st = unsafe {
        AudioObjectGetPropertyData(
            K_AUDIO_OBJECT_SYSTEM_OBJECT,
            &addr,
            0,
            std::ptr::null(),
            &mut size,
            &mut id as *mut AudioObjectID as *mut c_void,
        )
    };
    if st == 0 && id != 0 { Some(id) } else { None }
}

fn device_name(id: AudioObjectID) -> String {
    let addr = AudioObjectPropertyAddress {
        selector: K_AUDIO_DEVICE_PROPERTY_DEVICE_NAME_CFSTRING,
        scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
        element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    };
    let mut cf: CFStringRef = std::ptr::null();
    let mut size = std::mem::size_of::<CFStringRef>() as u32;
    let st = unsafe {
        AudioObjectGetPropertyData(
            id,
            &addr,
            0,
            std::ptr::null(),
            &mut size,
            &mut cf as *mut CFStringRef as *mut c_void,
        )
    };
    if st != 0 || cf.is_null() {
        return "Unknown".to_string();
    }
    let name = cfstring_to_string(cf).unwrap_or_else(|| "Unknown".to_string());
    unsafe { CFRelease(cf) };
    name
}

fn device_output_channels(id: AudioObjectID) -> u32 {
    let addr = AudioObjectPropertyAddress {
        selector: K_AUDIO_DEVICE_PROPERTY_STREAM_CONFIGURATION,
        scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_OUTPUT,
        element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    };
    let mut size: u32 = 0;
    let st = unsafe { AudioObjectGetPropertyDataSize(id, &addr, 0, std::ptr::null(), &mut size) };
    if st != 0 || size < std::mem::size_of::<AudioBufferList>() as u32 {
        return 0;
    }
    let mut data = vec![0u8; size as usize];
    let st = unsafe {
        AudioObjectGetPropertyData(
            id,
            &addr,
            0,
            std::ptr::null(),
            &mut size,
            data.as_mut_ptr() as *mut c_void,
        )
    };
    if st != 0 {
        return 0;
    }
    let list = unsafe { &*(data.as_ptr() as *const AudioBufferList) };
    let mut total = 0u32;
    let ptr = list.buffers.as_ptr();
    for i in 0..list.number_buffers {
        let buf = unsafe { &*ptr.add(i as usize) };
        total += buf.number_channels;
    }
    total
}

fn all_output_device_ids() -> Vec<AudioObjectID> {
    let addr = AudioObjectPropertyAddress {
        selector: K_AUDIO_HARDWARE_PROPERTY_DEVICES,
        scope: K_AUDIO_OBJECT_PROPERTY_SCOPE_GLOBAL,
        element: K_AUDIO_OBJECT_PROPERTY_ELEMENT_MAIN,
    };
    let mut size: u32 = 0;
    if unsafe {
        AudioObjectGetPropertyDataSize(
            K_AUDIO_OBJECT_SYSTEM_OBJECT,
            &addr,
            0,
            std::ptr::null(),
            &mut size,
        )
    } != 0
        || size == 0
    {
        return Vec::new();
    }
    let count = (size as usize) / std::mem::size_of::<AudioObjectID>();
    let mut ids = vec![0 as AudioObjectID; count];
    if unsafe {
        AudioObjectGetPropertyData(
            K_AUDIO_OBJECT_SYSTEM_OBJECT,
            &addr,
            0,
            std::ptr::null(),
            &mut size,
            ids.as_mut_ptr() as *mut c_void,
        )
    } != 0
    {
        return Vec::new();
    }
    ids.retain(|&id| device_output_channels(id) > 0);
    ids
}

fn find_device_by_name(target: &str) -> Option<AudioObjectID> {
    all_output_device_ids()
        .into_iter()
        .find(|&id| device_name(id) == target)
}

pub fn default_device() -> Option<DeviceInfo> {
    let id = default_output_id()?;
    Some(DeviceInfo {
        name: device_name(id),
        is_default: true,
    })
}

pub fn list_devices() -> Vec<DeviceInfo> {
    let def = default_output_id().unwrap_or(0);
    all_output_device_ids()
        .into_iter()
        .map(|id| DeviceInfo {
            name: device_name(id),
            is_default: id == def,
        })
        .collect()
}

struct TrampolineCtx {
    callback: RawCallback,
    user_ctx: *mut c_void,
}

unsafe extern "C" fn core_audio_trampoline(
    ref_con: *mut c_void,
    _flags: *mut u32,
    _ts: *const c_void,
    _bus: u32,
    num_frames: u32,
    io_data: *mut AudioBufferList,
) -> OSStatus {
    unsafe {
        let ctx = &*(ref_con as *const TrampolineCtx);
        let list = &mut *io_data;
        if list.number_buffers > 0 {
            let buf = &mut list.buffers[0];
            let ptr = buf.data as *mut f32;
            let total_samples = (num_frames as usize) * (buf.number_channels as usize);
            (ctx.callback)(ctx.user_ctx, ptr, total_samples);
        }
    }
    0
}

struct CoreAudioUnit {
    unit: AudioUnit,
    ctx_box: *mut TrampolineCtx,
    device_id: AudioObjectID,
}

unsafe impl Send for CoreAudioUnit {}

impl CoreAudioUnit {
    fn open(
        device_id: AudioObjectID,
        sample_rate: u32,
        channels: u32,
        callback: RawCallback,
        user_ctx: *mut c_void,
    ) -> Option<Self> {
        unsafe {
            let desc = AudioComponentDescription {
                component_type: K_AUDIO_UNIT_TYPE_OUTPUT,
                component_sub_type: K_AUDIO_UNIT_SUB_TYPE_HAL_OUTPUT,
                component_manufacturer: K_AUDIO_UNIT_MANUFACTURER_APPLE,
                component_flags: 0,
                component_flags_mask: 0,
            };
            let comp = AudioComponentFindNext(std::ptr::null_mut(), &desc);
            if comp.is_null() {
                return None;
            }
            let mut unit: AudioUnit = std::ptr::null_mut();
            if AudioComponentInstanceNew(comp, &mut unit) != 0 || unit.is_null() {
                return None;
            }

            let enable: u32 = 1;
            let disable: u32 = 0;
            let ok = AudioUnitSetProperty(
                unit,
                K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                K_AUDIO_UNIT_SCOPE_OUTPUT,
                0,
                &enable as *const u32 as *const c_void,
                4,
            ) == 0;
            let _ = AudioUnitSetProperty(
                unit,
                K_AUDIO_OUTPUT_UNIT_PROPERTY_ENABLE_IO,
                K_AUDIO_UNIT_SCOPE_INPUT,
                1,
                &disable as *const u32 as *const c_void,
                4,
            );
            let ok = ok
                && AudioUnitSetProperty(
                    unit,
                    K_AUDIO_OUTPUT_UNIT_PROPERTY_CURRENT_DEVICE,
                    K_AUDIO_UNIT_SCOPE_GLOBAL,
                    0,
                    &device_id as *const AudioObjectID as *const c_void,
                    std::mem::size_of::<AudioObjectID>() as u32,
                ) == 0;

            let bytes_per_frame = channels * 4;
            let asbd = AudioStreamBasicDescription {
                sample_rate: sample_rate as f64,
                format_id: K_AUDIO_FORMAT_LINEAR_PCM,
                format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
                bytes_per_packet: bytes_per_frame,
                frames_per_packet: 1,
                bytes_per_frame,
                channels_per_frame: channels,
                bits_per_channel: 32,
                reserved: 0,
            };
            let ok = ok
                && AudioUnitSetProperty(
                    unit,
                    K_AUDIO_UNIT_PROPERTY_STREAM_FORMAT,
                    K_AUDIO_UNIT_SCOPE_INPUT,
                    0,
                    &asbd as *const _ as *const c_void,
                    std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                ) == 0;

            if !ok {
                AudioComponentInstanceDispose(unit);
                return None;
            }

            let ctx_box = Box::into_raw(Box::new(TrampolineCtx { callback, user_ctx }));
            let cb_struct = AURenderCallbackStruct {
                input_proc: core_audio_trampoline,
                input_proc_ref_con: ctx_box as *mut c_void,
            };

            if AudioUnitSetProperty(
                unit,
                K_AUDIO_UNIT_PROPERTY_SET_RENDER_CALLBACK,
                K_AUDIO_UNIT_SCOPE_INPUT,
                0,
                &cb_struct as *const _ as *const c_void,
                std::mem::size_of::<AURenderCallbackStruct>() as u32,
            ) != 0
                || AudioUnitInitialize(unit) != 0
                || AudioOutputUnitStart(unit) != 0
            {
                AudioComponentInstanceDispose(unit);
                let _ = Box::from_raw(ctx_box);
                return None;
            }

            Some(Self {
                unit,
                ctx_box,
                device_id,
            })
        }
    }
}

impl Drop for CoreAudioUnit {
    fn drop(&mut self) {
        unsafe {
            AudioOutputUnitStop(self.unit);
            AudioComponentInstanceDispose(self.unit);
            let _ = Box::from_raw(self.ctx_box);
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
        let initial_id = match initial_device {
            Some(name) if !name.is_empty() => find_device_by_name(name)?,
            _ => default_output_id()?,
        };
        let unit = CoreAudioUnit::open(
            initial_id,
            shared.sample_rate,
            shared.channels,
            callback,
            user_ctx,
        )?;
        shared.set_active_device(&device_name(initial_id));

        let shared_t = Arc::clone(&shared);
        let ctx_addr = user_ctx as usize;
        let thread = std::thread::Builder::new()
            .name("neoaudio-coreaudio".to_string())
            .spawn(move || {
                let mut current = Some(unit);
                let mut switch_seq = shared_t.switch_seq.load(Ordering::Acquire);
                let mut last_default_check = Instant::now();
                let ctx_ptr = ctx_addr as *mut c_void;

                while !shared_t.shutdown.load(Ordering::Relaxed) {
                    if let Some(req) = shared_t.take_device_switch(&mut switch_seq) {
                        let target_id = if req.is_empty() {
                            default_output_id()
                        } else {
                            find_device_by_name(&req)
                        };
                        if let Some(id) = target_id {
                            drop(current.take());
                            if let Some(u) = CoreAudioUnit::open(
                                id,
                                shared_t.sample_rate,
                                shared_t.channels,
                                callback,
                                ctx_ptr,
                            ) {
                                shared_t.set_active_device(&device_name(id));
                                current = Some(u);
                            }
                        }
                    }

                    if shared_t.follow_default.load(Ordering::Relaxed)
                        && last_default_check.elapsed() >= Duration::from_millis(250)
                    {
                        last_default_check = Instant::now();
                        if let Some(def_id) = default_output_id() {
                            let needs_switch = match &current {
                                Some(u) => u.device_id != def_id,
                                None => true,
                            };
                            if needs_switch {
                                drop(current.take());
                                if let Some(u) = CoreAudioUnit::open(
                                    def_id,
                                    shared_t.sample_rate,
                                    shared_t.channels,
                                    callback,
                                    ctx_ptr,
                                ) {
                                    shared_t.set_active_device(&device_name(def_id));
                                    current = Some(u);
                                }
                            }
                        }
                    }

                    std::thread::sleep(Duration::from_millis(20));
                }

                drop(current);
            })
            .ok()?;

        Some(Self {
            shared,
            thread: Some(thread),
        })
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
// AudioToolbox (ExtAudioFile) audio file decoder
// ---------------------------------------------------------------------------

const K_EXT_AUDIO_FILE_PROPERTY_FILE_DATA_FORMAT: u32 = four_cc(b"ffmt");
const K_EXT_AUDIO_FILE_PROPERTY_CLIENT_DATA_FORMAT: u32 = four_cc(b"cfmt");
const K_EXT_AUDIO_FILE_PROPERTY_FILE_LENGTH_FRAMES: u32 = four_cc(b"#frm");

#[link(name = "AudioToolbox", kind = "framework")]
#[link(name = "CoreFoundation", kind = "framework")]
unsafe extern "C" {
    fn CFURLCreateFromFileSystemRepresentation(
        allocator: *const c_void,
        buffer: *const u8,
        buf_len: isize,
        is_directory: u8,
    ) -> *const c_void;
    fn ExtAudioFileOpenURL(
        in_file_url: *const c_void,
        out_ext_audio_file: *mut *mut c_void,
    ) -> OSStatus;
    fn ExtAudioFileGetProperty(
        in_ext_audio_file: *mut c_void,
        in_property_id: u32,
        io_property_data_size: *mut u32,
        out_property_data: *mut c_void,
    ) -> OSStatus;
    fn ExtAudioFileSetProperty(
        in_ext_audio_file: *mut c_void,
        in_property_id: u32,
        in_property_data_size: u32,
        in_property_data: *const c_void,
    ) -> OSStatus;
    fn ExtAudioFileRead(
        in_ext_audio_file: *mut c_void,
        io_number_frames: *mut u32,
        io_data: *mut AudioBufferList,
    ) -> OSStatus;
    fn ExtAudioFileSeek(in_ext_audio_file: *mut c_void, in_frame_offset: i64) -> OSStatus;
    fn ExtAudioFileDispose(in_ext_audio_file: *mut c_void) -> OSStatus;
}

pub(crate) struct PlatformDecoder {
    file: *mut c_void,
    sample_rate: u32,
    channels: u32,
    duration_secs: Option<f64>,
}

unsafe impl Send for PlatformDecoder {}

impl PlatformDecoder {
    pub fn open(path: &std::path::Path) -> Result<Self, String> {
        use std::os::unix::ffi::OsStrExt;

        let bytes = path.as_os_str().as_bytes();
        if bytes.is_empty() {
            return Err("Empty path".into());
        }

        unsafe {
            let url = CFURLCreateFromFileSystemRepresentation(
                std::ptr::null(),
                bytes.as_ptr(),
                bytes.len() as isize,
                0,
            );
            if url.is_null() {
                return Err("CFURLCreateFromFileSystemRepresentation failed".into());
            }

            let mut file: *mut c_void = std::ptr::null_mut();
            let status = ExtAudioFileOpenURL(url, &mut file);
            CFRelease(url);
            if status != 0 || file.is_null() {
                return Err(format!("ExtAudioFileOpenURL failed: {}", status));
            }

            let mut file_asbd: AudioStreamBasicDescription = std::mem::zeroed();
            let mut size = std::mem::size_of::<AudioStreamBasicDescription>() as u32;
            let status = ExtAudioFileGetProperty(
                file,
                K_EXT_AUDIO_FILE_PROPERTY_FILE_DATA_FORMAT,
                &mut size,
                &mut file_asbd as *mut _ as *mut c_void,
            );
            if status != 0 || file_asbd.sample_rate <= 0.0 || file_asbd.channels_per_frame == 0 {
                ExtAudioFileDispose(file);
                return Err(format!("ExtAudioFileGetProperty(ffmt) failed: {}", status));
            }

            let sample_rate = file_asbd.sample_rate.round().max(1.0) as u32;
            let channels = file_asbd.channels_per_frame.max(1);

            let mut total_frames: i64 = 0;
            let mut frames_size = std::mem::size_of::<i64>() as u32;
            let duration_secs = if ExtAudioFileGetProperty(
                file,
                K_EXT_AUDIO_FILE_PROPERTY_FILE_LENGTH_FRAMES,
                &mut frames_size,
                &mut total_frames as *mut _ as *mut c_void,
            ) == 0
                && total_frames > 0
            {
                Some(total_frames as f64 / file_asbd.sample_rate)
            } else {
                None
            };

            let bytes_per_frame = channels * 4;
            let client_asbd = AudioStreamBasicDescription {
                sample_rate: sample_rate as f64,
                format_id: K_AUDIO_FORMAT_LINEAR_PCM,
                format_flags: K_AUDIO_FORMAT_FLAG_IS_FLOAT | K_AUDIO_FORMAT_FLAG_IS_PACKED,
                bytes_per_packet: bytes_per_frame,
                frames_per_packet: 1,
                bytes_per_frame,
                channels_per_frame: channels,
                bits_per_channel: 32,
                reserved: 0,
            };
            let status = ExtAudioFileSetProperty(
                file,
                K_EXT_AUDIO_FILE_PROPERTY_CLIENT_DATA_FORMAT,
                std::mem::size_of::<AudioStreamBasicDescription>() as u32,
                &client_asbd as *const _ as *const c_void,
            );
            if status != 0 {
                ExtAudioFileDispose(file);
                return Err(format!("ExtAudioFileSetProperty(cfmt) failed: {}", status));
            }

            Ok(Self {
                file,
                sample_rate,
                channels,
                duration_secs,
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
        let ch = self.channels as usize;
        let max_frames = out.len() / ch;
        if max_frames == 0 {
            return 0;
        }

        let mut total_frames = 0usize;
        unsafe {
            while total_frames < max_frames {
                let rem_frames = max_frames - total_frames;
                let mut io_frames = rem_frames as u32;
                let mut abl = AudioBufferList {
                    number_buffers: 1,
                    buffers: [AudioBuffer {
                        number_channels: self.channels,
                        data_byte_size: (rem_frames * ch * 4) as u32,
                        data: out.as_mut_ptr().add(total_frames * ch) as *mut c_void,
                    }],
                };
                let status = ExtAudioFileRead(self.file, &mut io_frames, &mut abl);
                if status != 0 || io_frames == 0 {
                    break;
                }
                total_frames += io_frames as usize;
            }
        }
        total_frames * ch
    }

    pub fn seek(&mut self, seconds: f64) -> bool {
        let frame = (seconds.max(0.0) * self.sample_rate as f64).round() as i64;
        unsafe { ExtAudioFileSeek(self.file, frame) == 0 }
    }
}

impl Drop for PlatformDecoder {
    fn drop(&mut self) {
        unsafe {
            ExtAudioFileDispose(self.file);
        }
    }
}
