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
