//! Minimal C-ABI host bindings to `neoaudio` for `std/audio.neo`.

#![allow(unsafe_code)]

#[cfg(feature = "audio")]
mod imp {
    use neoaudio::{AudioDecoder, AudioOutput, DeviceInfo};

    #[inline(always)]
    fn as_out<'a>(handle: *mut u8) -> Option<&'a AudioOutput> {
        if handle.is_null() {
            None
        } else {
            Some(unsafe { &*handle.cast::<AudioOutput>() })
        }
    }

    #[inline(always)]
    fn as_dec<'a>(handle: *mut u8) -> Option<&'a AudioDecoder> {
        if handle.is_null() {
            None
        } else {
            Some(unsafe { &*handle.cast::<AudioDecoder>() })
        }
    }

    #[inline(always)]
    fn as_dec_mut<'a>(handle: *mut u8) -> Option<&'a mut AudioDecoder> {
        if handle.is_null() {
            None
        } else {
            Some(unsafe { &mut *handle.cast::<AudioDecoder>() })
        }
    }

    #[inline(always)]
    fn as_list<'a>(handle: *mut u8) -> Option<&'a Vec<DeviceInfo>> {
        if handle.is_null() {
            None
        } else {
            Some(unsafe { &*handle.cast::<Vec<DeviceInfo>>() })
        }
    }

    #[inline]
    unsafe fn opt_str<'a>(ptr: *const u8, len: i64) -> Option<&'a str> {
        if ptr.is_null() || len <= 0 {
            return None;
        }
        let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
        std::str::from_utf8(bytes).ok().filter(|s| !s.is_empty())
    }

    crate::export_rt! {
        resolve_audio_symbol;

        fn neoaudio_device_list_create() -> *mut u8 {
            Box::into_raw(Box::new(neoaudio::list_devices())).cast()
        }

        fn neoaudio_device_list_destroy(handle: *mut u8) {
            if !handle.is_null() {
                drop(unsafe { Box::from_raw(handle.cast::<Vec<DeviceInfo>>()) });
            }
        }

        fn neoaudio_device_list_count(handle: *mut u8) -> i64 {
            as_list(handle).map_or(0, |v| v.len() as i64)
        }

        fn neoaudio_device_list_name(handle: *mut u8, idx: i64, out_len: *mut i64) -> *const u8 {
            if let Some(list) = as_list(handle) {
                if idx >= 0 && (idx as usize) < list.len() {
                    let s = list[idx as usize].name.as_bytes();
                    if !out_len.is_null() {
                        unsafe { out_len.write(s.len() as i64) };
                    }
                    return s.as_ptr();
                }
            }
            if !out_len.is_null() {
                unsafe { out_len.write(0) };
            }
            std::ptr::null()
        }

        fn neoaudio_device_list_is_default(handle: *mut u8, idx: i64) -> i32 {
            if let Some(list) = as_list(handle) {
                if idx >= 0 && (idx as usize) < list.len() {
                    return i32::from(list[idx as usize].is_default);
                }
            }
            0
        }

        fn neoaudio_open(
            dev_ptr: *const u8,
            dev_len: i64,
            sample_rate: u32,
            channels: u32,
            buffer_frames: u32,
        ) -> *mut u8 {
            let dev = unsafe { opt_str(dev_ptr, dev_len) };
            match AudioOutput::open(dev, sample_rate, channels, buffer_frames) {
                Some(out) => Box::into_raw(Box::new(out)).cast(),
                None => std::ptr::null_mut(),
            }
        }

        fn neoaudio_destroy(handle: *mut u8) {
            if !handle.is_null() {
                drop(unsafe { Box::from_raw(handle.cast::<AudioOutput>()) });
            }
        }

        fn neoaudio_write(handle: *mut u8, ptr: *const f32, len: u64) -> u64 {
            let Some(out) = as_out(handle) else {
                return 0;
            };
            if ptr.is_null() || len == 0 {
                return 0;
            }
            let samples = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
            out.write(samples) as u64
        }

        fn neoaudio_writable(handle: *mut u8) -> u64 {
            as_out(handle).map_or(0, |o| o.writable_samples() as u64)
        }

        fn neoaudio_buffered(handle: *mut u8) -> u64 {
            as_out(handle).map_or(0, |o| o.buffered_samples() as u64)
        }

        fn neoaudio_wait_writable(handle: *mut u8, min_samples: u64, timeout_ms: i32) -> i32 {
            as_out(handle).map_or(0, |o| i32::from(o.wait_writable(min_samples as usize, timeout_ms)))
        }

        fn neoaudio_flush(handle: *mut u8) {
            if let Some(out) = as_out(handle) {
                out.flush();
            }
        }

        fn neoaudio_set_paused(handle: *mut u8, paused: i32) {
            if let Some(out) = as_out(handle) {
                out.set_paused(paused != 0);
            }
        }

        fn neoaudio_is_paused(handle: *mut u8) -> i32 {
            as_out(handle).map_or(1, |o| i32::from(o.is_paused()))
        }

        fn neoaudio_set_volume(handle: *mut u8, volume: f32) {
            if let Some(out) = as_out(handle) {
                out.set_volume(volume);
            }
        }

        fn neoaudio_volume(handle: *mut u8) -> f32 {
            as_out(handle).map_or(0.0, |o| o.volume())
        }

        fn neoaudio_select_device(handle: *mut u8, dev_ptr: *const u8, dev_len: i64) {
            if let Some(out) = as_out(handle) {
                let dev = unsafe { opt_str(dev_ptr, dev_len) };
                out.select_device(dev);
            }
        }

        fn neoaudio_device_name(handle: *mut u8, dst_ptr: *mut u8, dst_cap: u64) -> i64 {
            let Some(out) = as_out(handle) else {
                return 0;
            };
            let name = out.device_name();
            let bytes = name.as_bytes();
            if !dst_ptr.is_null() && dst_cap > 0 {
                let n = bytes.len().min(dst_cap as usize);
                unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), dst_ptr, n) };
            }
            bytes.len() as i64
        }

        fn neoaudio_follow_default(handle: *mut u8) -> i32 {
            as_out(handle).map_or(0, |o| i32::from(o.follow_default()))
        }

        fn neoaudio_sample_rate(handle: *mut u8) -> u32 {
            as_out(handle).map_or(0, |o| o.sample_rate())
        }

        fn neoaudio_channels(handle: *mut u8) -> u32 {
            as_out(handle).map_or(0, |o| o.channels())
        }

        fn neoaudio_played_frames(handle: *mut u8) -> u64 {
            as_out(handle).map_or(0, |o| o.played_frames())
        }

        fn neoaudio_reset_played_frames(handle: *mut u8) {
            if let Some(out) = as_out(handle) {
                out.reset_played_frames();
            }
        }

        fn neoaudio_decoder_open(path_ptr: *const u8, path_len: i64) -> *mut u8 {
            let Some(path) = (unsafe { opt_str(path_ptr, path_len) }) else {
                return std::ptr::null_mut();
            };
            match AudioDecoder::open(path) {
                Ok(dec) => Box::into_raw(Box::new(dec)).cast(),
                Err(_) => std::ptr::null_mut(),
            }
        }

        fn neoaudio_decoder_destroy(handle: *mut u8) {
            if !handle.is_null() {
                drop(unsafe { Box::from_raw(handle.cast::<AudioDecoder>()) });
            }
        }

        fn neoaudio_decoder_sample_rate(handle: *mut u8) -> u32 {
            as_dec(handle).map_or(0, |d| d.sample_rate())
        }

        fn neoaudio_decoder_channels(handle: *mut u8) -> u32 {
            as_dec(handle).map_or(0, |d| d.channels())
        }

        fn neoaudio_decoder_duration_secs(handle: *mut u8) -> f64 {
            as_dec(handle).and_then(|d| d.duration_secs()).unwrap_or(-1.0)
        }

        fn neoaudio_decoder_read(handle: *mut u8, ptr: *mut f32, len: u64) -> u64 {
            let Some(dec) = as_dec_mut(handle) else {
                return 0;
            };
            if ptr.is_null() || len == 0 {
                return 0;
            }
            let out = unsafe { std::slice::from_raw_parts_mut(ptr, len as usize) };
            dec.read(out) as u64
        }

        fn neoaudio_decoder_seek(handle: *mut u8, seconds: f64) -> i32 {
            as_dec_mut(handle).map_or(0, |d| i32::from(d.seek(seconds)))
        }
    }
}

#[cfg(feature = "audio")]
pub use imp::*;

#[cfg(not(feature = "audio"))]
pub fn resolve_audio_symbol(_name: &str) -> Option<usize> {
    None
}
