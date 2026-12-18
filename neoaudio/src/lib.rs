//! Minimal, zero-dependency audio output crate for Neolang.
//!
//! Uses a lock-free SPSC f32 ring buffer so the OS real-time audio thread never locks,
//! allocates, or calls arbitrary user code. Supports device enumeration, device selection,
//! and automatic default-device hot switching on Windows (WASAPI) and macOS (CoreAudio).

#![allow(unsafe_code)]

use std::cell::UnsafeCell;
use std::ffi::c_void;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

#[cfg(target_os = "windows")]
mod windows;
#[cfg(target_os = "windows")]
use windows as platform;

#[cfg(target_os = "macos")]
mod macos;
#[cfg(target_os = "macos")]
use macos as platform;

#[cfg(not(any(target_os = "windows", target_os = "macos")))]
mod fallback;
#[cfg(not(any(target_os = "windows", target_os = "macos")))]
use fallback as platform;

/// Audio output device descriptor returned by [`list_devices`] and [`default_device`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DeviceInfo {
    pub name: String,
    pub is_default: bool,
}

/// Raw real-time render callback signature used internally by platform backends.
/// `out` points to `total_samples` interleaved `f32` samples.
pub type RawCallback = extern "C" fn(ctx: *mut c_void, out: *mut f32, total_samples: usize);

#[repr(align(128))]
struct CachePadded<T>(T);

/// Lock-free SPSC ring buffer of interleaved `f32` samples with race-free producer flush.
pub(crate) struct SampleRing {
    buf: Box<[UnsafeCell<f32>]>,
    mask: usize,
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    flush_to: AtomicUsize,
    flush_gen: AtomicU32,
    local_flush_gen: UnsafeCell<u32>,
}

unsafe impl Sync for SampleRing {}
unsafe impl Send for SampleRing {}

impl SampleRing {
    pub fn new(min_samples: usize) -> Self {
        let cap = min_samples.max(256).next_power_of_two();
        let mut v = Vec::with_capacity(cap);
        for _ in 0..cap {
            v.push(UnsafeCell::new(0.0));
        }
        Self {
            buf: v.into_boxed_slice(),
            mask: cap - 1,
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            flush_to: AtomicUsize::new(0),
            flush_gen: AtomicU32::new(0),
            local_flush_gen: UnsafeCell::new(0),
        }
    }

    #[inline]
    pub fn capacity(&self) -> usize {
        self.buf.len()
    }

    #[inline]
    pub fn buffered(&self) -> usize {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        tail.wrapping_sub(head)
    }

    #[inline]
    pub fn writable(&self) -> usize {
        self.capacity().saturating_sub(self.buffered())
    }

    /// Producer side: pushes as many interleaved `f32` samples as fit, returning the count written.
    #[inline]
    pub fn write(&self, src: &[f32]) -> usize {
        let tail = self.tail.0.load(Ordering::Relaxed);
        let head = self.head.0.load(Ordering::Acquire);
        let cap = self.capacity();
        let free = cap.saturating_sub(tail.wrapping_sub(head));
        let n = src.len().min(free);
        if n == 0 {
            return 0;
        }
        let start = tail & self.mask;
        let first = n.min(cap - start);
        unsafe {
            let base = self.buf.as_ptr() as *mut f32;
            std::ptr::copy_nonoverlapping(src.as_ptr(), base.add(start), first);
            if n > first {
                std::ptr::copy_nonoverlapping(src.as_ptr().add(first), base, n - first);
            }
        }
        self.tail.0.store(tail.wrapping_add(n), Ordering::Release);
        n
    }

    /// Producer side: marks all samples written before this call for immediate discard by the
    /// audio thread, without discarding samples written after this call.
    #[inline]
    pub fn flush(&self) {
        let t = self.tail.0.load(Ordering::Relaxed);
        self.flush_to.store(t, Ordering::Release);
        self.flush_gen.fetch_add(1, Ordering::Release);
    }

    /// Consumer side (RT audio thread): drains up to `dst.len()` samples, applying `gain`,
    /// and zero-fills any remaining underrun samples. Returns the number of samples read.
    #[inline]
    pub fn read_scaled(&self, dst: &mut [f32], gain: f32) -> usize {
        let mut head = self.head.0.load(Ordering::Relaxed);
        let tail = self.tail.0.load(Ordering::Acquire);

        // Apply any pending producer flush up to `flush_to`.
        let flush_gen = self.flush_gen.load(Ordering::Acquire);
        let local_gen = unsafe { &mut *self.local_flush_gen.get() };
        if flush_gen != *local_gen {
            *local_gen = flush_gen;
            let target = self.flush_to.load(Ordering::Acquire);
            let avail = tail.wrapping_sub(head);
            let skip = target.wrapping_sub(head);
            if skip <= avail {
                head = target;
            }
        }

        let avail = tail.wrapping_sub(head);
        let n = dst.len().min(avail);
        if n > 0 {
            let cap = self.capacity();
            let start = head & self.mask;
            let first = n.min(cap - start);
            unsafe {
                let base = self.buf.as_ptr() as *const f32;
                for i in 0..first {
                    *dst.get_unchecked_mut(i) = *base.add(start + i) * gain;
                }
                for i in 0..(n - first) {
                    *dst.get_unchecked_mut(first + i) = *base.add(i) * gain;
                }
            }
            head = head.wrapping_add(n);
        }
        if n < dst.len() {
            dst[n..].fill(0.0);
        }
        self.head.0.store(head, Ordering::Release);
        n
    }
}

/// Shared lock-free state between the app/decoder thread and the OS audio thread.
pub(crate) struct SharedAudio {
    pub ring: SampleRing,
    pub sample_rate: u32,
    pub channels: u32,
    pub paused: AtomicBool,
    pub volume_bits: AtomicU32,
    pub played_frames: AtomicU64,
    pub shutdown: AtomicBool,
    pub follow_default: AtomicBool,
    /// Incremented by the producer when requesting a device switch.
    pub switch_seq: AtomicU32,
    /// Pending target device name (empty = system default). Protected by `switch_lock`.
    switch_lock: AtomicBool,
    pending_device: UnsafeCell<String>,
    /// Active device name snapshot. Protected by `name_lock`.
    name_lock: AtomicBool,
    active_device: UnsafeCell<String>,
}

unsafe impl Sync for SharedAudio {}
unsafe impl Send for SharedAudio {}

impl SharedAudio {
    pub fn new(sample_rate: u32, channels: u32, buffer_frames: u32, follow_default: bool) -> Self {
        let min_samples = (buffer_frames as usize).saturating_mul(channels as usize);
        Self {
            ring: SampleRing::new(min_samples),
            sample_rate,
            channels,
            paused: AtomicBool::new(false),
            volume_bits: AtomicU32::new(1.0f32.to_bits()),
            played_frames: AtomicU64::new(0),
            shutdown: AtomicBool::new(false),
            follow_default: AtomicBool::new(follow_default),
            switch_seq: AtomicU32::new(0),
            switch_lock: AtomicBool::new(false),
            pending_device: UnsafeCell::new(String::new()),
            name_lock: AtomicBool::new(false),
            active_device: UnsafeCell::new(String::new()),
        }
    }

    #[inline]
    fn spin_lock(flag: &AtomicBool) {
        while flag
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
    }

    pub fn request_device_switch(&self, device_name: Option<&str>) {
        let follow = match device_name {
            None | Some("") => true,
            Some(_) => false,
        };
        self.follow_default.store(follow, Ordering::Release);
        Self::spin_lock(&self.switch_lock);
        unsafe {
            let slot = &mut *self.pending_device.get();
            slot.clear();
            if let Some(name) = device_name {
                slot.push_str(name);
            }
        }
        self.switch_lock.store(false, Ordering::Release);
        self.switch_seq.fetch_add(1, Ordering::Release);
    }

    pub fn take_device_switch(&self, last_seq: &mut u32) -> Option<String> {
        let seq = self.switch_seq.load(Ordering::Acquire);
        if seq == *last_seq {
            return None;
        }
        *last_seq = seq;
        Self::spin_lock(&self.switch_lock);
        let name = unsafe { (&*self.pending_device.get()).clone() };
        self.switch_lock.store(false, Ordering::Release);
        Some(name)
    }

    pub fn set_active_device(&self, name: &str) {
        Self::spin_lock(&self.name_lock);
        unsafe {
            let slot = &mut *self.active_device.get();
            slot.clear();
            slot.push_str(name);
        }
        self.name_lock.store(false, Ordering::Release);
    }

    pub fn active_device(&self) -> String {
        Self::spin_lock(&self.name_lock);
        let name = unsafe { (&*self.active_device.get()).clone() };
        self.name_lock.store(false, Ordering::Release);
        name
    }
}

/// Built-in RT-safe callback draining `SharedAudio::ring` into the OS buffer.
pub(crate) extern "C" fn ring_render_callback(
    ctx: *mut c_void,
    out: *mut f32,
    total_samples: usize,
) {
    if ctx.is_null() || out.is_null() || total_samples == 0 {
        return;
    }
    let shared = unsafe { &*(ctx as *const SharedAudio) };
    let dst = unsafe { std::slice::from_raw_parts_mut(out, total_samples) };

    if shared.shutdown.load(Ordering::Relaxed) || shared.paused.load(Ordering::Relaxed) {
        dst.fill(0.0);
        return;
    }

    let gain = f32::from_bits(shared.volume_bits.load(Ordering::Relaxed));
    let read = shared.ring.read_scaled(dst, gain);
    if read > 0 {
        let ch = shared.channels.max(1) as u64;
        shared
            .played_frames
            .fetch_add((read as u64) / ch, Ordering::Relaxed);
    }
}

/// Enumerates all active audio output devices.
pub fn list_devices() -> Vec<DeviceInfo> {
    platform::list_devices()
}

/// Returns the current system default audio output device, if any.
pub fn default_device() -> Option<DeviceInfo> {
    platform::default_device()
}

/// Handle to a live audio output stream backed by a lock-free SPSC `f32` ring buffer.
pub struct AudioOutput {
    shared: Arc<SharedAudio>,
    _backend: platform::PlatformStream,
}

impl AudioOutput {
    /// Opens an audio output stream.
    ///
    /// - `device_name`: `None` or `Some("")` follows the system default output device and
    ///   automatically hot-switches when the OS default changes. A non-empty name pins
    ///   playback to that device.
    /// - `sample_rate`: desired sample rate in Hz (e.g. `48000` or `44100`). `0` defaults to `48000`.
    /// - `channels`: channel count (e.g. `2`). `0` defaults to `2`.
    /// - `buffer_frames`: minimum ring buffer size in frames. `0` defaults to `8192`.
    pub fn open(
        device_name: Option<&str>,
        sample_rate: u32,
        channels: u32,
        buffer_frames: u32,
    ) -> Option<Self> {
        let sr = if sample_rate == 0 { 48000 } else { sample_rate };
        let ch = if channels == 0 { 2 } else { channels };
        let buf = if buffer_frames == 0 { 8192 } else { buffer_frames };
        let follow = matches!(device_name, None | Some(""));
        let shared = Arc::new(SharedAudio::new(sr, ch, buf, follow));
        let target = device_name.filter(|s| !s.is_empty());
        let backend = platform::PlatformStream::start(
            Arc::clone(&shared),
            target,
            ring_render_callback,
            Arc::as_ptr(&shared) as *mut c_void,
        )?;
        Some(Self {
            shared,
            _backend: backend,
        })
    }

    /// Opens an audio output stream with a direct real-time callback (no ring buffer).
    pub fn open_callback(
        device_name: Option<&str>,
        sample_rate: u32,
        channels: u32,
        callback: RawCallback,
        user_ctx: *mut c_void,
    ) -> Option<Self> {
        let sr = if sample_rate == 0 { 48000 } else { sample_rate };
        let ch = if channels == 0 { 2 } else { channels };
        let follow = matches!(device_name, None | Some(""));
        let shared = Arc::new(SharedAudio::new(sr, ch, 256, follow));
        let target = device_name.filter(|s| !s.is_empty());
        let backend =
            platform::PlatformStream::start(Arc::clone(&shared), target, callback, user_ctx)?;
        Some(Self {
            shared,
            _backend: backend,
        })
    }

    /// Writes interleaved `f32` samples into the ring buffer. Returns the number of samples written.
    #[inline]
    pub fn write(&self, samples: &[f32]) -> usize {
        self.shared.ring.write(samples)
    }

    /// Number of `f32` samples that can currently be written without blocking.
    #[inline]
    pub fn writable_samples(&self) -> usize {
        self.shared.ring.writable()
    }

    /// Number of `f32` samples currently queued in the ring buffer.
    #[inline]
    pub fn buffered_samples(&self) -> usize {
        self.shared.ring.buffered()
    }

    /// Blocks until at least `min_samples` are writable in the ring buffer or `timeout_ms` elapses.
    /// Returns `true` if space is available, `false` on timeout or shutdown.
    ///
    /// Uses a single-shot coalesced sleep computed from the exact sample drain rate rather than
    /// a fixed 2 ms polling loop, allowing deep CPU idle states (CC6 on Zen 3, cluster gating on
    /// Apple Silicon) while keeping the real-time audio callback 100% syscall-free.
    pub fn wait_writable(&self, min_samples: usize, timeout_ms: i32) -> bool {
        let target = min_samples.min(self.shared.ring.capacity());
        if self.shared.ring.writable() >= target {
            return true;
        }
        let deadline = if timeout_ms >= 0 {
            Some(Instant::now() + Duration::from_millis(timeout_ms as u64))
        } else {
            None
        };
        let samples_per_sec =
            (self.shared.sample_rate.max(1) as u64) * (self.shared.channels.max(1) as u64);
        while !self.shared.shutdown.load(Ordering::Relaxed) {
            let writable = self.shared.ring.writable();
            if writable >= target {
                return true;
            }
            let now = Instant::now();
            let remaining = if let Some(dl) = deadline {
                if now >= dl {
                    return false;
                }
                Some(dl.duration_since(now))
            } else {
                None
            };

            let mut sleep_dur = if self.shared.paused.load(Ordering::Relaxed) {
                Duration::from_millis(10)
            } else {
                let needed = (target - writable) as u64;
                // Expected drain duration in microseconds, minus a 1 ms wake-jitter margin.
                let drain_us = needed.saturating_mul(1_000_000) / samples_per_sec;
                let coalesced_us = drain_us.saturating_sub(1_000).clamp(1_000, 50_000);
                Duration::from_micros(coalesced_us)
            };

            if let Some(rem) = remaining {
                if sleep_dur > rem {
                    sleep_dur = rem;
                }
            }
            std::thread::sleep(sleep_dur);
        }
        false
    }

    /// Discards all previously buffered samples on the next audio tick (for seek / track change).
    #[inline]
    pub fn flush(&self) {
        self.shared.ring.flush();
    }

    /// Pauses or resumes audio output.
    #[inline]
    pub fn set_paused(&self, paused: bool) {
        self.shared.paused.store(paused, Ordering::Relaxed);
    }

    #[inline]
    pub fn is_paused(&self) -> bool {
        self.shared.paused.load(Ordering::Relaxed)
    }

    /// Sets linear output gain (clamped to `0.0..=2.0`).
    #[inline]
    pub fn set_volume(&self, volume: f32) {
        let v = volume.clamp(0.0, 2.0);
        self.shared.volume_bits.store(v.to_bits(), Ordering::Relaxed);
    }

    #[inline]
    pub fn volume(&self) -> f32 {
        f32::from_bits(self.shared.volume_bits.load(Ordering::Relaxed))
    }

    /// Hot-switches to a named output device, or back to automatic default-device following
    /// when `device_name` is `None` or `Some("")`.
    pub fn select_device(&self, device_name: Option<&str>) {
        self.shared.request_device_switch(device_name);
    }

    /// Returns the name of the currently active output device.
    pub fn device_name(&self) -> String {
        self.shared.active_device()
    }

    #[inline]
    pub fn follow_default(&self) -> bool {
        self.shared.follow_default.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.shared.sample_rate
    }

    #[inline]
    pub fn channels(&self) -> u32 {
        self.shared.channels
    }

    #[inline]
    pub fn played_frames(&self) -> u64 {
        self.shared.played_frames.load(Ordering::Relaxed)
    }

    #[inline]
    pub fn reset_played_frames(&self) {
        self.shared.played_frames.store(0, Ordering::Relaxed);
    }
}

impl Drop for AudioOutput {
    fn drop(&mut self) {
        self.shared.shutdown.store(true, Ordering::Release);
    }
}

/// Streaming OS-native audio file decoder producing interleaved `f32` PCM samples.
///
/// Uses Windows Media Foundation (`IMFSourceReader`) on Windows and AudioToolbox
/// (`ExtAudioFile`) on macOS. Supports MP3, AAC/M4A, FLAC, and WAV natively on both.
pub struct AudioDecoder {
    inner: platform::PlatformDecoder,
}

impl AudioDecoder {
    /// Opens an audio file for streaming decode to interleaved `f32` samples.
    pub fn open(path: impl AsRef<std::path::Path>) -> Result<Self, String> {
        let inner = platform::PlatformDecoder::open(path.as_ref())?;
        Ok(Self { inner })
    }

    #[inline]
    pub fn sample_rate(&self) -> u32 {
        self.inner.sample_rate()
    }

    #[inline]
    pub fn channels(&self) -> u32 {
        self.inner.channels()
    }

    /// Total duration in seconds, if reported by the container/codec.
    #[inline]
    pub fn duration_secs(&self) -> Option<f64> {
        self.inner.duration_secs()
    }

    /// Decodes interleaved `f32` samples into `out`, returning the number of samples written.
    /// Returns `0` at end of stream.
    #[inline]
    pub fn read(&mut self, out: &mut [f32]) -> usize {
        self.inner.read(out)
    }

    /// Seeks to `seconds` from the start of the stream.
    #[inline]
    pub fn seek(&mut self, seconds: f64) -> bool {
        self.inner.seek(seconds)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ring_write_read_wrap_and_flush() {
        let ring = SampleRing::new(256);
        assert_eq!(ring.capacity(), 256);

        let src: Vec<f32> = (0..200).map(|i| i as f32).collect();
        assert_eq!(ring.write(&src), 200);
        assert_eq!(ring.buffered(), 200);
        assert_eq!(ring.writable(), 56);

        let mut dst = vec![0.0f32; 150];
        assert_eq!(ring.read_scaled(&mut dst, 0.5), 150);
        assert_eq!(dst[0], 0.0);
        assert_eq!(dst[149], 74.5);
        assert_eq!(ring.buffered(), 50);

        // Wrap around the end of the ring buffer.
        let more: Vec<f32> = (0..180).map(|i| (1000 + i) as f32).collect();
        assert_eq!(ring.write(&more), 180);
        assert_eq!(ring.buffered(), 230);

        // Flush discards everything queued so far, but preserves samples written after flush.
        ring.flush();
        let after = [42.0f32, 43.0, 44.0, 45.0];
        assert_eq!(ring.write(&after), 4);

        let mut out = [99.0f32; 8];
        assert_eq!(ring.read_scaled(&mut out, 1.0), 4);
        assert_eq!(&out[..4], &[42.0, 43.0, 44.0, 45.0]);
        assert_eq!(&out[4..], &[0.0, 0.0, 0.0, 0.0]);
    }

    #[cfg(any(target_os = "windows", target_os = "macos"))]
    #[test]
    fn decode_and_seek_wav() {
        let sr = 48_000u32;
        let ch = 2u16;
        let frames = sr / 2; // 0.5s
        let data_bytes = frames * (ch as u32) * 2;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVE");
        wav.extend_from_slice(b"fmt ");
        wav.extend_from_slice(&16u32.to_le_bytes());
        wav.extend_from_slice(&1u16.to_le_bytes()); // PCM
        wav.extend_from_slice(&ch.to_le_bytes());
        wav.extend_from_slice(&sr.to_le_bytes());
        wav.extend_from_slice(&(sr * (ch as u32) * 2).to_le_bytes());
        wav.extend_from_slice(&(ch * 2).to_le_bytes());
        wav.extend_from_slice(&16u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for i in 0..frames {
            let s = ((i as f32 * 440.0 * std::f32::consts::TAU / sr as f32).sin() * 16000.0) as i16;
            wav.extend_from_slice(&s.to_le_bytes());
            wav.extend_from_slice(&s.to_le_bytes());
        }

        let path = std::env::temp_dir().join("neoaudio_decode_test.wav");
        std::fs::write(&path, &wav).expect("write temp wav");

        let mut dec = AudioDecoder::open(&path).expect("open temp wav");
        assert_eq!(dec.sample_rate(), sr);
        assert_eq!(dec.channels(), ch as u32);
        let dur = dec.duration_secs().expect("duration");
        assert!((dur - 0.5).abs() < 0.02, "unexpected duration: {dur}");

        let mut total = 0usize;
        let mut peak = 0.0f32;
        let mut buf = vec![0.0f32; 4096];
        loop {
            let n = dec.read(&mut buf);
            if n == 0 {
                break;
            }
            for &v in &buf[..n] {
                peak = peak.max(v.abs());
            }
            total += n;
        }
        assert_eq!(total, (frames as usize) * (ch as usize));
        assert!(peak > 0.4 && peak < 0.6, "unexpected peak: {peak}");

        assert!(dec.seek(0.25));
        let mut after_seek = 0usize;
        loop {
            let n = dec.read(&mut buf);
            if n == 0 {
                break;
            }
            after_seek += n;
        }
        let expected = (frames as usize / 2) * (ch as usize);
        assert!(
            after_seek.abs_diff(expected) < 2048,
            "unexpected post-seek sample count: {after_seek} vs {expected}"
        );

        drop(dec);
        let _ = std::fs::remove_file(&path);
    }
}
