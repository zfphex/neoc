//! Fallback no-op audio backend for targets other than Windows and macOS.

use crate::{DeviceInfo, RawCallback, SharedAudio};
use std::ffi::c_void;
use std::sync::Arc;

pub fn list_devices() -> Vec<DeviceInfo> {
    Vec::new()
}

pub fn default_device() -> Option<DeviceInfo> {
    None
}

pub(crate) struct PlatformStream;

impl PlatformStream {
    pub fn start(
        _shared: Arc<SharedAudio>,
        _initial_device: Option<&str>,
        _callback: RawCallback,
        _user_ctx: *mut c_void,
    ) -> Option<Self> {
        None
    }
}

pub(crate) struct PlatformDecoder;

impl PlatformDecoder {
    pub fn open(_path: &std::path::Path) -> Result<Self, String> {
        Err("OS audio decoding is not supported on this platform".into())
    }

    pub fn sample_rate(&self) -> u32 {
        0
    }

    pub fn channels(&self) -> u32 {
        0
    }

    pub fn duration_secs(&self) -> Option<f64> {
        None
    }

    pub fn read(&mut self, _out: &mut [f32]) -> usize {
        0
    }

    pub fn seek(&mut self, _seconds: f64) -> bool {
        false
    }
}
