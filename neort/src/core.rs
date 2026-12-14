//! Runtime support library for Neolang Core v1 (`runtime.rs`).
//!
//! Houses runtime backing operations for `Vec[T]`, `Map[K, V]`, `Region`,
//! 64B-aligned SIMD-padded `Table[T]`, work-stealing `ThreadPool`, `Task[T]`,
//! `Atomic[T]`, `RingBuffer[T]`, `TripleBuffer[T]`, `Profiler`, formatted `print`/`write`/`debug`, and math intrinsics.
//!
//! Safety: all raw memory management is quarantined strictly inside this module.

#![allow(unsafe_code)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Instant;


// ---------------------------------------------------------------------------
// 1. Vec[T] (24-byte header: { ptr: *mut u8, len: u64, cap: u64 })
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct NeoVec {
    pub ptr: *mut u8,
    pub len: u64,
    pub cap: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_new(out: *mut NeoVec) {
    unsafe {
        (*out).ptr = std::ptr::null_mut();
        (*out).len = 0;
        (*out).cap = 0;
    }
}

#[inline]
fn layout_checked(bytes: usize, align: usize) -> Layout {
    match Layout::from_size_align(bytes, align) {
        Ok(l) => l,
        Err(_) => {
            eprintln!("neoc runtime abort: allocation layout overflow ({bytes} bytes, align {align})");
            std::process::abort();
        }
    }
}

#[inline]
unsafe fn alloc_zeroed_checked(bytes: usize, align: usize) -> *mut u8 {
    let layout = layout_checked(bytes, align);
    let ptr = unsafe { alloc_zeroed(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_reserve(v: *mut NeoVec, elem_size: u64, new_cap: u64) {
    if v.is_null() {
        rt_trap_bounds();
    }
    unsafe {
        let v = &mut *v;
        if new_cap <= v.cap {
            return;
        }
        let Some(cap) = new_cap.max(8).checked_next_power_of_two() else {
            eprintln!("neoc runtime abort: Vec capacity overflow");
            std::process::abort();
        };
        let esz = (elem_size as usize).max(1);
        let Some(new_bytes) = (cap as usize).checked_mul(esz) else {
            eprintln!("neoc runtime abort: Vec byte-size overflow");
            std::process::abort();
        };
        let new_ptr = alloc_zeroed_checked(new_bytes, 16);
        if !v.ptr.is_null() {
            if v.len > 0 {
                std::ptr::copy_nonoverlapping(v.ptr, new_ptr, v.len as usize * esz);
            }
            let old_layout = Layout::from_size_align_unchecked(v.cap as usize * esz, 16);
            dealloc(v.ptr, old_layout);
        }
        v.ptr = new_ptr;
        v.cap = cap;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_push(v: *mut NeoVec, elem_size: u64, elem_ptr: *const u8) {
    unsafe {
        let (len, cap) = {
            let rv = &*v;
            (rv.len, rv.cap)
        };
        if len == cap {
            let next = if cap == 0 { 8 } else { cap * 2 };
            rt_vec_reserve(v, elem_size, next);
        }
        let rv = &mut *v;
        let esz = elem_size as usize;
        let dst = rv.ptr.add(rv.len as usize * esz);
        std::ptr::copy_nonoverlapping(elem_ptr, dst, esz);
        rv.len += 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_pop(v: *mut NeoVec, elem_size: u64, out_ptr: *mut u8) -> u8 {
    unsafe {
        let rv = &mut *v;
        if rv.len == 0 {
            return 0;
        }
        rv.len -= 1;
        let esz = elem_size as usize;
        let src = rv.ptr.add(rv.len as usize * esz);
        std::ptr::copy_nonoverlapping(src, out_ptr, esz);
        1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_insert(v: *mut NeoVec, elem_size: u64, idx: u64, elem_ptr: *const u8) {
    unsafe {
        let (len, cap) = {
            let rv = &*v;
            (rv.len, rv.cap)
        };
        if idx > len {
            rt_trap_bounds();
        }
        if len == cap {
            let next = if cap == 0 { 8 } else { cap * 2 };
            rt_vec_reserve(v, elem_size, next);
        }
        let rv = &mut *v;
        let esz = elem_size as usize;
        let pos = idx as usize;
        let cur_len = rv.len as usize;
        let dst = rv.ptr.add(pos * esz);
        if pos < cur_len {
            std::ptr::copy(dst, dst.add(esz), (cur_len - pos) * esz);
        }
        std::ptr::copy_nonoverlapping(elem_ptr, dst, esz);
        rv.len += 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_remove(v: *mut NeoVec, elem_size: u64, idx: u64, out_ptr: *mut u8) {
    unsafe {
        let rv = &mut *v;
        if idx >= rv.len {
            rt_trap_bounds();
        }
        let esz = elem_size as usize;
        let pos = idx as usize;
        let src = rv.ptr.add(pos * esz);
        std::ptr::copy_nonoverlapping(src, out_ptr, esz);
        rv.len -= 1;
        let new_len = rv.len as usize;
        if pos < new_len {
            std::ptr::copy(src.add(esz), src, (new_len - pos) * esz);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_clear(v: *mut NeoVec) {
    unsafe {
        (*v).len = 0;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_resize(v: *mut NeoVec, elem_size: u64, new_len: u64, val_ptr: *const u8) {
    unsafe {
        let old_len = (*v).len;
        if new_len > old_len {
            rt_vec_reserve(v, elem_size, new_len);
            let rv = &mut *v;
            let esz = elem_size as usize;
            let add = (new_len - old_len) as usize;
            if esz == 1 {
                std::ptr::write_bytes(rv.ptr.add(old_len as usize), *val_ptr, add);
            } else if esz > 0 {
                for i in 0..add {
                    let dst = rv.ptr.add((old_len as usize + i) * esz);
                    std::ptr::copy_nonoverlapping(val_ptr, dst, esz);
                }
            }
        }
        (*v).len = new_len;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_append(dst: *mut NeoVec, src: *const NeoVec, elem_size: u64) {
    unsafe {
        let s = &*src;
        if s.len == 0 {
            return;
        }
        let d_len = (*dst).len;
        rt_vec_reserve(dst, elem_size, d_len + s.len);
        let d = &mut *dst;
        let esz = elem_size as usize;
        std::ptr::copy_nonoverlapping(
            s.ptr,
            d.ptr.add(d.len as usize * esz),
            s.len as usize * esz,
        );
        d.len += s.len;
    }
}

#[inline(always)]
unsafe fn cmp_less(a: *const u8, b: *const u8, cmp: *const u8, k: u8) -> bool {
    unsafe {
        use std::mem::transmute as tr;
        match k {
            1 => tr::<_, extern "C" fn(u8, u8) -> u8>(cmp)(*a, *b) != 0,
            2 => tr::<_, extern "C" fn(u16, u16) -> u8>(cmp)(*(a as *const u16), *(b as *const u16)) != 0,
            3 => tr::<_, extern "C" fn(u32, u32) -> u8>(cmp)(*(a as *const u32), *(b as *const u32)) != 0,
            4 => tr::<_, extern "C" fn(u64, u64) -> u8>(cmp)(*(a as *const u64), *(b as *const u64)) != 0,
            5 => tr::<_, extern "C" fn(f32, f32) -> u8>(cmp)(*(a as *const f32), *(b as *const f32)) != 0,
            6 => tr::<_, extern "C" fn(f64, f64) -> u8>(cmp)(*(a as *const f64), *(b as *const f64)) != 0,
            _ => tr::<_, extern "C" fn(*const u8, *const u8) -> u8>(cmp)(a, b) != 0,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_sort_by(v: *mut NeoVec, elem_size: u64, cmp: *const u8, scalar_kind: u8) {
    if v.is_null() || cmp.is_null() { return; }
    unsafe {
        use std::ptr::swap_nonoverlapping as swap;
        let rv = &mut *v;
        let (base, len, esz) = (rv.ptr, rv.len as usize, elem_size as usize);
        if len <= 1 || esz == 0 || base.is_null() { return; }
        let mut stack = [(0usize, 0usize, 0u32); 64];
        let (mut sp, mut lo, mut hi) = (0usize, 0usize, len);
        let mut depth = 2 * (usize::BITS - len.leading_zeros());

        loop {
            let n = hi - lo;
            if n <= 16 {
                for i in (lo + 1)..hi {
                    let mut j = i;
                    while j > lo && cmp_less(base.add(j * esz), base.add((j - 1) * esz), cmp, scalar_kind) {
                        swap(base.add(j * esz), base.add((j - 1) * esz), esz);
                        j -= 1;
                    }
                }
            } else if depth == 0 {
                let p = base.add(lo * esz);
                let (mut start, mut end) = (n / 2, n);
                while end > 1 {
                    if start > 0 {
                        start -= 1;
                    } else {
                        end -= 1;
                        swap(p, p.add(end * esz), esz);
                    }
                    let mut root = start;
                    while root * 2 + 1 < end {
                        let mut c = root * 2 + 1;
                        if c + 1 < end && cmp_less(p.add(c * esz), p.add((c + 1) * esz), cmp, scalar_kind) {
                            c += 1;
                        }
                        if !cmp_less(p.add(root * esz), p.add(c * esz), cmp, scalar_kind) {
                            break;
                        }
                        swap(p.add(root * esz), p.add(c * esz), esz);
                        root = c;
                    }
                }
            } else {
                let (mid, last) = (lo + n / 2, hi - 1);
                let (p_lo, p_mid, pivot) = (base.add(lo * esz), base.add(mid * esz), base.add(last * esz));
                if cmp_less(p_mid, p_lo, cmp, scalar_kind) { swap(p_lo, p_mid, esz); }
                if cmp_less(pivot, p_lo, cmp, scalar_kind) { swap(p_lo, pivot, esz); }
                if cmp_less(p_mid, pivot, cmp, scalar_kind) { swap(p_mid, pivot, esz); }
                let (mut i, mut j) = (lo, last);
                loop {
                    while i < j && cmp_less(base.add(i * esz), pivot, cmp, scalar_kind) { i += 1; }
                    while i < j && cmp_less(pivot, base.add((j - 1) * esz), cmp, scalar_kind) { j -= 1; }
                    if i + 1 >= j { break; }
                    j -= 1;
                    swap(base.add(i * esz), base.add(j * esz), esz);
                    i += 1;
                }
                if i != last { swap(base.add(i * esz), pivot, esz); }
                depth -= 1;
                if i - lo > hi - (i + 1) {
                    if i - lo > 1 { stack[sp] = (lo, i, depth); sp += 1; }
                    lo = i + 1;
                } else {
                    if hi - (i + 1) > 1 { stack[sp] = (i + 1, hi, depth); sp += 1; }
                    hi = i;
                }
                continue;
            }
            if sp == 0 { break; }
            sp -= 1;
            (lo, hi, depth) = stack[sp];
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_drop(v: *mut NeoVec, elem_size: u64) {
    unsafe {
        let rv = &mut *v;
        if !rv.ptr.is_null() && rv.cap > 0 {
            let esz = (elem_size as usize).max(1);
            let layout = Layout::from_size_align(rv.cap as usize * esz, 16).unwrap();
            dealloc(rv.ptr, layout);
        }
        rv.ptr = std::ptr::null_mut();
        rv.len = 0;
        rv.cap = 0;
    }
}

// ---------------------------------------------------------------------------
// 2. Map[K, V] (Byte-keyed open-addressed hash map, supports POD & str keys)
// ---------------------------------------------------------------------------

struct NeoMapImpl {
    key_size: usize,
    val_size: usize,
    entries: rustc_hash::FxHashMap<Vec<u8>, Vec<u8>>,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_new(key_size: u64, val_size: u64) -> *mut u8 {
    let m = Box::new(NeoMapImpl {
        key_size: key_size as usize,
        val_size: val_size as usize,
        entries: rustc_hash::FxHashMap::default(),
    });
    Box::into_raw(m) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_insert(map: *mut u8, key_ptr: *const u8, val_ptr: *const u8) {
    unsafe {
        let m = &mut *(map as *mut NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size).to_vec();
        let v = std::slice::from_raw_parts(val_ptr, m.val_size).to_vec();
        m.entries.insert(k, v);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_get(map: *mut u8, key_ptr: *const u8, out_val: *mut u8) -> u8 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size);
        if let Some(v) = m.entries.get(k) {
            std::ptr::copy_nonoverlapping(v.as_ptr(), out_val, m.val_size);
            1
        } else {
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_contains(map: *mut u8, key_ptr: *const u8) -> u8 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size);
        m.entries.contains_key(k) as u8
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_remove(map: *mut u8, key_ptr: *const u8) -> u8 {
    unsafe {
        let m = &mut *(map as *mut NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size);
        m.entries.remove(k).is_some() as u8
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_len(map: *mut u8) -> u64 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        m.entries.len() as u64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_drop(map: *mut u8) {
    if !map.is_null() {
        unsafe {
            drop(Box::from_raw(map as *mut NeoMapImpl));
        }
    }
}

// ---------------------------------------------------------------------------
// 3. Region (O(1) bump arena with checkpoint/restore)
// ---------------------------------------------------------------------------

struct NeoRegion {
    buf: *mut u8,
    cap: usize,
    offset: usize,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_new(cap_bytes: u64) -> *mut u8 {
    let cap = (cap_bytes as usize).max(4096);
    let buf = unsafe { alloc_zeroed_checked(cap, 64) };
    Box::into_raw(Box::new(NeoRegion {
        buf,
        cap,
        offset: 0,
    })) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_alloc(reg: *mut u8, size: u64, align: u64) -> *mut u8 {
    if reg.is_null() {
        rt_trap_bounds();
    }
    unsafe {
        let r = &mut *(reg as *mut NeoRegion);
        let a = (align as usize).max(1);
        let Some(aligned_sum) = r.offset.checked_add(a - 1) else {
            eprintln!("neoc runtime abort: Region offset overflow");
            std::process::abort();
        };
        let aligned = aligned_sum & !(a - 1);
        let Some(end) = aligned.checked_add(size as usize) else {
            eprintln!("neoc runtime abort: Region allocation size overflow");
            std::process::abort();
        };
        if end > r.cap {
            eprintln!("neoc runtime abort: Region capacity exceeded ({end} > {})", r.cap);
            std::process::abort();
        }
        r.offset = end;
        r.buf.add(aligned)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_checkpoint(reg: *mut u8) -> u64 {
    unsafe { (*(reg as *const NeoRegion)).offset as u64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_restore(reg: *mut u8, checkpoint: u64) {
    unsafe {
        (*(reg as *mut NeoRegion)).offset = checkpoint as usize;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_drop(reg: *mut u8) {
    if !reg.is_null() {
        unsafe {
            let r = Box::from_raw(reg as *mut NeoRegion);
            let layout = Layout::from_size_align(r.cap, 64).unwrap();
            dealloc(r.buf, layout);
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Table[T] (`spec/07`: 64B-aligned, SIMD-padded SoA, lazy generational slots)
// ---------------------------------------------------------------------------

#[repr(C)]
#[derive(Clone, Copy)]
pub struct TableSlot {
    pub dense_idx: u32,
    pub generation: u32,
}

/// Global UI dirty region bitmask (64-bit hash-folded bucket mask).
/// Updated by `@state` write barriers and `Table[T]` structural mutations.
#[unsafe(no_mangle)]
pub static NEO_UI_DIRTY_MASK: AtomicU64 = AtomicU64::new(0);

/// Global monotonic UI tick counter (starts at 1; incremented once per multi-window UI tick
/// with `Ordering::SeqCst` before rendering `render_tick = t_now - 1`).
#[unsafe(no_mangle)]
pub static NEO_UI_TICK: AtomicU64 = AtomicU64::new(1);

/// 24-byte 2-slot ping-pong dirty header appended to every `@state` struct (align >= 8).
#[repr(C, align(8))]
pub struct NeoStateHeader {
    pub slot_tick: [AtomicU32; 2], // Slot 0 owns even ticks, Slot 1 owns odd ticks; u32::MAX = RESETTING
    pub dirty: [AtomicU64; 2],     // 64-bit field mask per slot (bits 0..62 = leaf fields, 63 = overflow)
}

pub const STATE_HDR_SIZE: usize = 24;
pub const STATE_HDR_SLOT_TICK_OFFSET: usize = 0;
pub const STATE_HDR_DIRTY_OFFSET: usize = 8;
const _: () = assert!(std::mem::size_of::<NeoStateHeader>() == STATE_HDR_SIZE);
const _: () = assert!(std::mem::offset_of!(NeoStateHeader, slot_tick) == STATE_HDR_SLOT_TICK_OFFSET);
const _: () = assert!(std::mem::offset_of!(NeoStateHeader, dirty) == STATE_HDR_DIRTY_OFFSET);

#[unsafe(no_mangle)]
pub extern "C" fn rt_ui_tick_load() -> u64 {
    NEO_UI_TICK.load(Ordering::Acquire)
}

/// Advances `NEO_UI_TICK` with `SeqCst` and returns the frozen `render_tick = old_tick`.
#[unsafe(no_mangle)]
pub extern "C" fn rt_ui_tick_advance() -> u64 {
    NEO_UI_TICK.fetch_add(1, Ordering::SeqCst)
}

/// Cold path for 2-slot `@state` write barrier when `hdr.slot_tick[t1 & 1] != t1`.
/// Uses `u32::MAX` (`RESETTING`) sentinel with `old == u32::MAX || old < t1` spin guard
/// so a concurrent writer never exits mid-reset and a stale preempted writer never clobbers a newer tick.
#[unsafe(no_mangle)]
pub extern "C" fn rt_state_roll_slot(hdr: *mut NeoStateHeader, t1: u32, bit: u64) {
    if hdr.is_null() {
        return;
    }
    let h = unsafe { &*hdr };
    let mut cur_t = t1;
    loop {
        let s = (cur_t & 1) as usize;
        loop {
            let old = h.slot_tick[s].load(Ordering::Acquire);
            if old == u32::MAX {
                std::hint::spin_loop();
                continue;
            }
            if old >= cur_t {
                break;
            }
            if h.slot_tick[s]
                .compare_exchange(old, u32::MAX, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                h.dirty[s].store(0, Ordering::Release);
                h.slot_tick[s].store(cur_t, Ordering::Release);
                break;
            }
        }
        h.dirty[s].fetch_or(bit, Ordering::AcqRel);
        let t2 = NEO_UI_TICK.load(Ordering::Acquire) as u32;
        if t2 == cur_t {
            break;
        }
        cur_t = t2;
    }
    ui_dirty_mask_or_fast(1u64);
}

/// Race-free, zero-mutation 2-slot reader for `@state` headers (safe for mixed-rate multi-window
/// rendering and skipped subtrees).
#[unsafe(no_mangle)]
pub extern "C" fn rt_state_read_dirty(
    hdr: *const NeoStateHeader,
    render_tick: u32,
    last_seen_tick: u32,
) -> u64 {
    if hdr.is_null() {
        return !0u64;
    }
    let h = unsafe { &*hdr };
    let gap = render_tick.saturating_sub(last_seen_tick);
    if gap == 0 {
        return 0;
    }
    if gap == 1 {
        let s = (render_tick & 1) as usize;
        let st1 = h.slot_tick[s].load(Ordering::Acquire);
        if st1 == u32::MAX {
            return !0u64;
        }
        if st1 <= last_seen_tick {
            return 0;
        }
        if st1 == render_tick {
            let m = h.dirty[s].load(Ordering::Acquire);
            if h.slot_tick[s].load(Ordering::Acquire) == render_tick {
                return m;
            }
        }
        return !0u64;
    }
    // Lagged window or skipped subtree (`last_seen_tick < render_tick - 1`): must inspect BOTH slots!
    let st0 = h.slot_tick[0].load(Ordering::Acquire);
    let st1 = h.slot_tick[1].load(Ordering::Acquire);
    if st0 == u32::MAX || st1 == u32::MAX {
        return !0u64;
    }
    if st0 <= last_seen_tick && st1 <= last_seen_tick {
        return 0;
    }
    if gap == 2 {
        let mut mask = 0u64;
        for (slot_idx, &st) in [st0, st1].iter().enumerate() {
            if st > last_seen_tick {
                if st <= render_tick {
                    let m = h.dirty[slot_idx].load(Ordering::Acquire);
                    if h.slot_tick[slot_idx].load(Ordering::Acquire) == st {
                        mask |= m;
                    } else {
                        return !0u64;
                    }
                } else {
                    return !0u64;
                }
            }
        }
        return mask;
    }
    !0u64
}

static NEO_UI_DEBUG_DAMAGE: AtomicBool = AtomicBool::new(false);

#[unsafe(no_mangle)]
pub extern "C" fn rt_ui_debug_damage() -> u8 {
    u8::from(NEO_UI_DEBUG_DAMAGE.load(Ordering::Relaxed))
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ui_set_debug_damage(on: u8) {
    NEO_UI_DEBUG_DAMAGE.store(on != 0, Ordering::Relaxed);
}

#[inline(always)]
fn ui_dirty_mask_or_fast(bits: u64) {
    if (NEO_UI_DIRTY_MASK.load(Ordering::Relaxed) & bits) != bits {
        NEO_UI_DIRTY_MASK.fetch_or(bits, Ordering::Relaxed);
    }
}

#[inline(always)]
fn ui_dirty_mask_take_fast() -> u64 {
    if NEO_UI_DIRTY_MASK.load(Ordering::Relaxed) != 0 {
        NEO_UI_DIRTY_MASK.swap(0, Ordering::Relaxed)
    } else {
        0
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ui_dirty_mask_take() -> u64 {
    ui_dirty_mask_take_fast()
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ui_dirty_mask_or(bits: u64) {
    ui_dirty_mask_or_fast(bits);
}

/// Atomically snapshots and clears `NEO_UI_DIRTY_MASK` for the upcoming UI frame.
#[unsafe(no_mangle)]
pub extern "C" fn rt_ui_frame_begin() -> u64 {
    ui_dirty_mask_take_fast()
}

/// Byte offsets of UI dirty-tracking fields inside `NeoTableHeader`.
pub const TABLE_DIRTY_COLS_OFFSET: usize = 24;
pub const TABLE_STRUCT_EPOCH_OFFSET: usize = 32;
pub const TABLE_REGION_MASK_OFFSET: usize = 40;
/// Byte offset of the inline trailing `[*mut u8; num_cols]` column-pointer array inside `NeoTableHeader`.
pub const TABLE_COL_PTRS_OFFSET: usize = 48;

#[repr(C)]
pub struct NeoTableHeader {
    pub count: u32,              // offset 0 (matches View count)
    pub capacity: u32,           // offset 4
    pub num_cols: u32,           // offset 8
    pub _pad: u32,               // offset 12
    pub cold: *mut NeoTableCold, // offset 16
    pub dirty_cols: u64,         // offset 24
    pub struct_epoch: u64,       // offset 32
    pub region_mask: AtomicU64,  // offset 40
    // offset 48: inline trailing `[*mut u8; num_cols]`
}

const _: () = assert!(std::mem::size_of::<NeoTableHeader>() == TABLE_COL_PTRS_OFFSET);
const _: () = assert!(std::mem::offset_of!(NeoTableHeader, dirty_cols) == TABLE_DIRTY_COLS_OFFSET);
const _: () = assert!(std::mem::offset_of!(NeoTableHeader, struct_epoch) == TABLE_STRUCT_EPOCH_OFFSET);
const _: () = assert!(std::mem::offset_of!(NeoTableHeader, region_mask) == TABLE_REGION_MASK_OFFSET);

/// Fixed ABI offsets inside `#[repr(C)] NeoTableCold` (offsets 0..48).
pub const TABLE_COLD_DIRTY_ROWS_OFFSET: usize = 0;
pub const TABLE_COLD_DIRTY_ROWS_L0_OFFSET: usize = 16;
pub const TABLE_COLD_DIRTY_ROWS_TICK_OFFSET: usize = 32;
pub const TABLE_COLD_DIRTY_ROWS_WORDS_OFFSET: usize = 40;
pub const TABLE_COLD_UI_FLAGS_OFFSET: usize = 44;

pub const TABLE_UI_FLAG_TRACK_SLOTS: u32 = 1 << 0;
pub const TABLE_UI_FLAG_HAS_DIRTY_ROWS: u32 = 1 << 1;

#[repr(C)]
pub struct NeoTableCold {
    // Fixed ABI prefix (offsets 0..48), safely loadable by lowered IR:
    pub dirty_rows: [*mut AtomicU64; 2],   // off 0, 8  (BOTH NULL for non-UI tables!)
    pub dirty_rows_l0: [AtomicU64; 2],     // off 16, 24 (64-bit word summary per ping-pong slot)
    pub dirty_rows_tick: [AtomicU32; 2],   // off 32, 36 (2-slot tick protocol)
    pub dirty_rows_words: u32,             // off 40
    pub ui_flags: AtomicU32,               // off 44 (Bit 0: TRACK_SLOTS | Bit 1: HAS_DIRTY_ROWS)
    // Rust-owned fields (touched ONLY inside neort):
    pub free_head: u32,
    pub slots: Vec<TableSlot>,
    pub dense_to_slot: Vec<u32>,
    pub col_elem_sizes: Vec<u32>,
}

const _: () = assert!(std::mem::offset_of!(NeoTableCold, dirty_rows) == TABLE_COLD_DIRTY_ROWS_OFFSET);
const _: () = assert!(std::mem::offset_of!(NeoTableCold, dirty_rows_l0) == TABLE_COLD_DIRTY_ROWS_L0_OFFSET);
const _: () = assert!(std::mem::offset_of!(NeoTableCold, dirty_rows_tick) == TABLE_COLD_DIRTY_ROWS_TICK_OFFSET);
const _: () = assert!(std::mem::offset_of!(NeoTableCold, dirty_rows_words) == TABLE_COLD_DIRTY_ROWS_WORDS_OFFSET);
const _: () = assert!(std::mem::offset_of!(NeoTableCold, ui_flags) == TABLE_COLD_UI_FLAGS_OFFSET);

unsafe fn alloc_dirty_rows_buf(words: u32) -> *mut AtomicU64 {
    let w = (words as usize).max(1);
    let layout = Layout::from_size_align(w * 8, 8).unwrap();
    unsafe { alloc_zeroed_checked(layout.size(), layout.align()) as *mut AtomicU64 }
}

unsafe fn dealloc_dirty_rows_buf(ptr: *mut AtomicU64, words: u32) {
    if !ptr.is_null() {
        let w = (words as usize).max(1);
        let layout = Layout::from_size_align(w * 8, 8).unwrap();
        unsafe { dealloc(ptr as *mut u8, layout) };
    }
}

unsafe fn table_clear_dirty_rows(cold: &NeoTableCold) {
    if cold.dirty_rows[0].is_null() {
        return;
    }
    let words = cold.dirty_rows_words as usize;
    for s in 0..2 {
        cold.dirty_rows_l0[s].store(0, Ordering::Release);
        let p = cold.dirty_rows[s];
        if !p.is_null() && words > 0 {
            unsafe { std::ptr::write_bytes(p, 0, words) };
        }
    }
}

unsafe fn table_alloc_slot_for_dense(cold: &mut NeoTableCold, dense_idx: u32) -> (u32, u32) {
    let (slot_idx, generation) = if cold.free_head != u32::MAX {
        let s = cold.free_head;
        cold.free_head = cold.slots[s as usize].dense_idx;
        cold.slots[s as usize].dense_idx = dense_idx;
        (s, cold.slots[s as usize].generation)
    } else {
        let s = cold.slots.len() as u32;
        cold.slots.push(TableSlot {
            dense_idx,
            generation: 1,
        });
        (s, 1)
    };
    if cold.dense_to_slot.len() <= dense_idx as usize {
        cold.dense_to_slot.resize(dense_idx as usize + 1, u32::MAX);
    }
    cold.dense_to_slot[dense_idx as usize] = slot_idx;
    (slot_idx, generation)
}

fn table_header_layout(num_cols: u32) -> Layout {
    let col_bytes = (num_cols as usize)
        .checked_mul(std::mem::size_of::<*mut u8>())
        .expect("table col_ptrs size overflow");
    let total = TABLE_COL_PTRS_OFFSET
        .checked_add(col_bytes)
        .expect("table header size overflow");
    Layout::from_size_align(total, std::mem::align_of::<NeoTableHeader>()).unwrap()
}

#[inline]
unsafe fn table_col_ptrs<'a>(tbl: *const u8, num_cols: u32) -> &'a [*mut u8] {
    unsafe {
        let base = tbl.add(TABLE_COL_PTRS_OFFSET) as *const *mut u8;
        std::slice::from_raw_parts(base, num_cols as usize)
    }
}

#[inline]
unsafe fn table_col_ptrs_mut<'a>(tbl: *mut u8, num_cols: u32) -> &'a mut [*mut u8] {
    unsafe {
        let base = tbl.add(TABLE_COL_PTRS_OFFSET) as *mut *mut u8;
        std::slice::from_raw_parts_mut(base, num_cols as usize)
    }
}

const SIMD_PAD_ROWS: u32 = 16; // Pads up to 16-row multiples (64 bytes for 32-bit lanes)

fn pad_capacity(cap: u32) -> u32 {
    let min_cap = cap.max(SIMD_PAD_ROWS);
    (min_cap + SIMD_PAD_ROWS - 1) & !(SIMD_PAD_ROWS - 1)
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_new(
    num_cols: u32,
    elem_sizes_ptr: *const u32,
    initial_cap: u32,
) -> *mut u8 {
    let elem_sizes = unsafe { std::slice::from_raw_parts(elem_sizes_ptr, num_cols as usize) };
    let cold = Box::into_raw(Box::new(NeoTableCold {
        dirty_rows: [std::ptr::null_mut(), std::ptr::null_mut()],
        dirty_rows_l0: [AtomicU64::new(0), AtomicU64::new(0)],
        dirty_rows_tick: [AtomicU32::new(0), AtomicU32::new(0)],
        dirty_rows_words: 0,
        ui_flags: AtomicU32::new(0),
        free_head: u32::MAX,
        slots: Vec::new(),
        dense_to_slot: Vec::new(),
        col_elem_sizes: elem_sizes.to_vec(),
    }));
    let layout = table_header_layout(num_cols);
    let raw = unsafe {
        let raw = alloc_zeroed_checked(layout.size(), layout.align());
        std::ptr::write(
            raw as *mut NeoTableHeader,
            NeoTableHeader {
                count: 0,
                capacity: 0,
                num_cols,
                _pad: 0,
                cold,
                dirty_cols: !0u64,
                struct_epoch: 1,
                region_mask: AtomicU64::new(0),
            },
        );
        raw
    };
    if initial_cap > 0 {
        rt_table_reserve(raw, initial_cap);
    }
    raw
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_clone_empty(src_tbl: *const u8) -> *mut u8 {
    unsafe {
        let s = &*(src_tbl as *const NeoTableHeader);
        let cold = &*s.cold;
        rt_table_new(s.num_cols, cold.col_elem_sizes.as_ptr(), 0)
    }
}

/// Cache-line alignment for `Table[T]` SoA column buffers:
/// 128 bytes on AArch64 (Apple M-series cache line) and 64 bytes on x86-64.
const TABLE_COL_ALIGN: usize = if cfg!(target_arch = "aarch64") { 128 } else { 64 };

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_reserve(tbl: *mut u8, needed: u32) {
    if tbl.is_null() {
        rt_trap_bounds();
    }
    unsafe {
        let (count, capacity, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            if needed <= t.capacity {
                return;
            }
            (t.count, t.capacity, t.num_cols, t.cold)
        };
        let cold = &*cold_ptr;
        let col_ptrs = table_col_ptrs_mut(tbl, num_cols);
        let new_cap = pad_capacity(needed.max(capacity.saturating_mul(2)));
        let mask = TABLE_COL_ALIGN - 1;
        for c in 0..num_cols as usize {
            let esz = cold.col_elem_sizes[c] as usize;
            let Some(raw_bytes) = (new_cap as usize).checked_mul(esz) else {
                eprintln!("neoc runtime abort: Table column byte-size overflow");
                std::process::abort();
            };
            let Some(padded) = raw_bytes.checked_add(mask) else {
                eprintln!("neoc runtime abort: Table column padding overflow");
                std::process::abort();
            };
            let new_bytes = (padded & !mask).max(TABLE_COL_ALIGN);
            let new_ptr = alloc_zeroed_checked(new_bytes, TABLE_COL_ALIGN);
            if !col_ptrs[c].is_null() {
                if count > 0 {
                    std::ptr::copy_nonoverlapping(col_ptrs[c], new_ptr, count as usize * esz);
                }
                let old_bytes = ((capacity as usize * esz) + mask) & !mask;
                let old_layout =
                    Layout::from_size_align_unchecked(old_bytes.max(TABLE_COL_ALIGN), TABLE_COL_ALIGN);
                dealloc(col_ptrs[c], old_layout);
            }
            col_ptrs[c] = new_ptr;
        }
        let cold_mut = &mut *cold_ptr;
        if !cold_mut.dirty_rows[0].is_null() {
            let new_words = ((new_cap + 63) / 64).max(1);
            if new_words > cold_mut.dirty_rows_words {
                let old_words = cold_mut.dirty_rows_words;
                for s in 0..2 {
                    let nb = alloc_dirty_rows_buf(new_words);
                    if !cold_mut.dirty_rows[s].is_null() && old_words > 0 {
                        std::ptr::copy_nonoverlapping(
                            cold_mut.dirty_rows[s] as *const u8,
                            nb as *mut u8,
                            old_words as usize * 8,
                        );
                        dealloc_dirty_rows_buf(cold_mut.dirty_rows[s], old_words);
                    }
                    cold_mut.dirty_rows[s] = nb;
                }
                cold_mut.dirty_rows_words = new_words;
            }
        }
        (*(tbl as *mut NeoTableHeader)).capacity = new_cap;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_clear(tbl: *mut u8) {
    unsafe {
        let t = &mut *(tbl as *mut NeoTableHeader);
        t.count = 0;
        t.dirty_cols = !0u64;
        t.struct_epoch = t.struct_epoch.wrapping_add(1);
        let rmask = t.region_mask.load(Ordering::Relaxed);
        ui_dirty_mask_or_fast(rmask);
        let cold = &mut *t.cold;
        table_clear_dirty_rows(cold);
        cold.slots.clear();
        cold.dense_to_slot.clear();
        cold.free_head = u32::MAX;
    }
}

unsafe fn table_push_row_inner(
    tbl: *mut u8,
    row_ptr: *const u8,
    field_offsets_ptr: *const u32,
    force_alloc_slot: bool,
) -> (u32, u32, u32) {
    unsafe {
        let (count, capacity) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.count, t.capacity)
        };
        if count == capacity {
            rt_table_reserve(tbl, count + 1);
        }
        let (idx, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.count as usize, t.num_cols, t.cold)
        };
        let cold = &mut *cold_ptr;
        let col_ptrs = table_col_ptrs(tbl, num_cols);
        let offsets = std::slice::from_raw_parts(field_offsets_ptr, num_cols as usize);
        for c in 0..num_cols as usize {
            let esz = cold.col_elem_sizes[c] as usize;
            let src = row_ptr.add(offsets[c] as usize);
            let dst = col_ptrs[c].add(idx * esz);
            std::ptr::copy_nonoverlapping(src, dst, esz);
        }
        let hdr = &mut *(tbl as *mut NeoTableHeader);
        hdr.count += 1;
        hdr.dirty_cols = !0u64;
        hdr.struct_epoch = hdr.struct_epoch.wrapping_add(1);
        table_clear_dirty_rows(cold);
        let rmask = hdr.region_mask.load(Ordering::Relaxed);
        ui_dirty_mask_or_fast(rmask);
        let track = (cold.ui_flags.load(Ordering::Acquire) & TABLE_UI_FLAG_TRACK_SLOTS) != 0;
        let (slot_idx, generation) = if force_alloc_slot || track {
            table_alloc_slot_for_dense(cold, idx as u32)
        } else {
            (u32::MAX, 0)
        };
        (idx as u32, slot_idx, generation)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_push_row(
    tbl: *mut u8,
    row_ptr: *const u8,
    field_offsets_ptr: *const u32,
) -> u32 {
    unsafe { table_push_row_inner(tbl, row_ptr, field_offsets_ptr, false).0 }
}

/// Returns packed 64-bit `Handle[T]` (`slot_idx as u64 | (gen as u64) << 32`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_table_spawn_row(
    tbl: *mut u8,
    row_ptr: *const u8,
    field_offsets_ptr: *const u32,
) -> u64 {
    unsafe {
        let (_, slot_idx, generation) = table_push_row_inner(tbl, row_ptr, field_offsets_ptr, true);
        (slot_idx as u64) | ((generation as u64) << 32)
    }
}

/// Resolves a packed `Handle[T]`. Returns `dense_idx` as `i64` or `-1` if stale/invalid.
#[unsafe(no_mangle)]
pub extern "C" fn rt_table_resolve_handle(tbl: *mut u8, handle: u64) -> i64 {
    unsafe {
        let t = &*(tbl as *const NeoTableHeader);
        let cold = &*t.cold;
        let slot_idx = (handle & 0xFFFF_FFFF) as u32;
        let generation = (handle >> 32) as u32;
        if let Some(slot) = cold.slots.get(slot_idx as usize) {
            if slot.generation == generation && slot.dense_idx < t.count {
                return slot.dense_idx as i64;
            }
        }
        -1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_destroy_handle(tbl: *mut u8, handle: u64) -> u8 {
    unsafe {
        let (count, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.count, t.num_cols, t.cold)
        };
        let cold = &mut *cold_ptr;
        let slot_idx = (handle & 0xFFFF_FFFF) as u32;
        let generation = (handle >> 32) as u32;
        let Some(slot) = cold.slots.get(slot_idx as usize) else {
            return 0;
        };
        if slot.generation != generation || slot.dense_idx >= count {
            return 0;
        }
        let dead_dense = slot.dense_idx as usize;
        let last_dense = (count - 1) as usize;
        let col_ptrs = table_col_ptrs(tbl, num_cols);

        if dead_dense != last_dense {
            // Swap-and-pop every column.
            for c in 0..num_cols as usize {
                let esz = cold.col_elem_sizes[c] as usize;
                let dst = col_ptrs[c].add(dead_dense * esz);
                let src = col_ptrs[c].add(last_dense * esz);
                std::ptr::copy_nonoverlapping(src, dst, esz);
                std::ptr::write_bytes(src, 0, esz);
            }
            let moved_slot = cold.dense_to_slot[last_dense];
            cold.dense_to_slot[dead_dense] = moved_slot;
            if (moved_slot as usize) < cold.slots.len() {
                cold.slots[moved_slot as usize].dense_idx = dead_dense as u32;
            }
        } else {
            for c in 0..num_cols as usize {
                let esz = cold.col_elem_sizes[c] as usize;
                std::ptr::write_bytes(col_ptrs[c].add(last_dense * esz), 0, esz);
            }
        }
        let hdr = &mut *(tbl as *mut NeoTableHeader);
        hdr.count -= 1;
        hdr.dirty_cols = !0u64;
        hdr.struct_epoch = hdr.struct_epoch.wrapping_add(1);
        table_clear_dirty_rows(cold);
        let rmask = hdr.region_mask.load(Ordering::Relaxed);
        ui_dirty_mask_or_fast(rmask);
        cold.slots[slot_idx as usize].generation = generation.wrapping_add(1);
        cold.slots[slot_idx as usize].dense_idx = cold.free_head;
        cold.free_head = slot_idx;
        1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_append(dst_tbl: *mut u8, src_tbl: *mut u8) {
    unsafe {
        let (s_count, s_num_cols) = {
            let s = &*(src_tbl as *const NeoTableHeader);
            (s.count, s.num_cols)
        };
        if s_count == 0 {
            return;
        }
        let d_count = (*(dst_tbl as *const NeoTableHeader)).count;
        rt_table_reserve(dst_tbl, d_count + s_count);
        let (d_num_cols, d_cold_ptr) = {
            let d = &*(dst_tbl as *const NeoTableHeader);
            (d.num_cols, d.cold)
        };
        let d_cold = &*d_cold_ptr;
        let d_ptrs = table_col_ptrs(dst_tbl, d_num_cols);
        let s_ptrs = table_col_ptrs(src_tbl, s_num_cols);
        for c in 0..d_num_cols as usize {
            let esz = d_cold.col_elem_sizes[c] as usize;
            let dst = d_ptrs[c].add(d_count as usize * esz);
            std::ptr::copy_nonoverlapping(s_ptrs[c], dst, s_count as usize * esz);
        }
        let hdr = &mut *(dst_tbl as *mut NeoTableHeader);
        hdr.count += s_count;
        hdr.dirty_cols = !0u64;
        hdr.struct_epoch = hdr.struct_epoch.wrapping_add(1);
        let d_cold_mut = &mut *d_cold_ptr;
        table_clear_dirty_rows(d_cold_mut);
        if (d_cold_mut.ui_flags.load(Ordering::Acquire) & TABLE_UI_FLAG_TRACK_SLOTS) != 0 {
            for k in 0..s_count {
                table_alloc_slot_for_dense(d_cold_mut, d_count + k);
            }
        }
        let rmask = hdr.region_mask.load(Ordering::Relaxed);
        ui_dirty_mask_or_fast(rmask);
    }
}

/// Enables 2-slot per-row dirty tracking and generational slot identity on a `Table[T]`.
#[unsafe(no_mangle)]
pub extern "C" fn rt_table_enable_ui_tracking(tbl: *mut u8) {
    if tbl.is_null() {
        return;
    }
    unsafe {
        let hdr = &*(tbl as *const NeoTableHeader);
        let cold = &mut *hdr.cold;
        let prev = cold
            .ui_flags
            .fetch_or(TABLE_UI_FLAG_TRACK_SLOTS | TABLE_UI_FLAG_HAS_DIRTY_ROWS, Ordering::AcqRel);
        if (prev & TABLE_UI_FLAG_TRACK_SLOTS) == 0 {
            // Lazily seed `slots`/`dense_to_slot` for any existing dense rows `0..count`.
            if cold.dense_to_slot.len() < hdr.count as usize {
                cold.dense_to_slot.resize(hdr.count as usize, u32::MAX);
            }
            for i in 0..hdr.count {
                if cold.dense_to_slot[i as usize] == u32::MAX {
                    table_alloc_slot_for_dense(cold, i);
                }
            }
        }
        if cold.dirty_rows[0].is_null() {
            let words = ((hdr.capacity.max(hdr.count) + 63) / 64).max(1);
            cold.dirty_rows[0] = alloc_dirty_rows_buf(words);
            cold.dirty_rows[1] = alloc_dirty_rows_buf(words);
            cold.dirty_rows_words = words;
        }
    }
}

/// Marks a single dense row `row_idx` dirty in the current 2-slot tick buffer (thread-safe).
#[unsafe(no_mangle)]
pub extern "C" fn rt_table_mark_row_dirty(tbl: *mut u8, row_idx: u32) {
    if tbl.is_null() {
        return;
    }
    unsafe {
        let hdr = &*(tbl as *const NeoTableHeader);
        let cold = &*hdr.cold;
        if cold.dirty_rows[0].is_null() {
            return;
        }
        let word = (row_idx >> 6) as usize;
        if word >= cold.dirty_rows_words as usize {
            return;
        }
        let bit = 1u64 << (row_idx & 63);
        let l0_bit = 1u64 << (word.min(63));
        let mut cur_t = NEO_UI_TICK.load(Ordering::Acquire) as u32;
        loop {
            let s = (cur_t & 1) as usize;
            loop {
                let old = cold.dirty_rows_tick[s].load(Ordering::Acquire);
                if old == u32::MAX {
                    std::hint::spin_loop();
                    continue;
                }
                if old >= cur_t {
                    break;
                }
                if cold.dirty_rows_tick[s]
                    .compare_exchange(old, u32::MAX, Ordering::AcqRel, Ordering::Acquire)
                    .is_ok()
                {
                    let words = cold.dirty_rows_words as usize;
                    cold.dirty_rows_l0[s].store(0, Ordering::Release);
                    std::ptr::write_bytes(cold.dirty_rows[s], 0, words);
                    cold.dirty_rows_tick[s].store(cur_t, Ordering::Release);
                    break;
                }
            }
            (*cold.dirty_rows[s].add(word)).fetch_or(bit, Ordering::AcqRel);
            cold.dirty_rows_l0[s].fetch_or(l0_bit, Ordering::AcqRel);
            let t2 = NEO_UI_TICK.load(Ordering::Acquire) as u32;
            if t2 == cur_t {
                break;
            }
            cur_t = t2;
        }
        ui_dirty_mask_or_fast(1u64);
    }
}

/// Marks dense rows `[start..end)` dirty in a single hoisted call (used after `simd loop` writes).
#[unsafe(no_mangle)]
pub extern "C" fn rt_table_mark_rows_range_dirty(tbl: *mut u8, start: u32, end: u32) {
    if tbl.is_null() || start >= end {
        return;
    }
    unsafe {
        let hdr = &*(tbl as *const NeoTableHeader);
        let cold = &*hdr.cold;
        if cold.dirty_rows[0].is_null() {
            return;
        }
        let max_rows = (cold.dirty_rows_words * 64).min(hdr.count);
        let hi = end.min(max_rows);
        for r in start..hi {
            rt_table_mark_row_dirty(tbl, r);
        }
    }
}

/// Returns the stable slot index for dense row `dense_idx`, or `u32::MAX` if untracked/out-of-bounds.
#[unsafe(no_mangle)]
pub extern "C" fn rt_table_row_slot(tbl: *const u8, dense_idx: u32) -> u32 {
    if tbl.is_null() {
        return u32::MAX;
    }
    unsafe {
        let hdr = &*(tbl as *const NeoTableHeader);
        let cold = &*hdr.cold;
        cold.dense_to_slot
            .get(dense_idx as usize)
            .copied()
            .unwrap_or(u32::MAX)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_drop(tbl: *mut u8) {
    if tbl.is_null() {
        return;
    }
    unsafe {
        let (capacity, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.capacity, t.num_cols, t.cold)
        };
        let cold = Box::from_raw(cold_ptr);
        if capacity > 0 {
            let col_ptrs = table_col_ptrs(tbl, num_cols);
            for c in 0..num_cols as usize {
                if !col_ptrs[c].is_null() {
                    let esz = cold.col_elem_sizes[c] as usize;
                    let mask = TABLE_COL_ALIGN - 1;
                    let bytes = ((capacity as usize * esz) + mask) & !mask;
                    let layout =
                        Layout::from_size_align(bytes.max(TABLE_COL_ALIGN), TABLE_COL_ALIGN)
                            .unwrap();
                    dealloc(col_ptrs[c], layout);
                }
            }
        }
        if !cold.dirty_rows[0].is_null() {
            dealloc_dirty_rows_buf(cold.dirty_rows[0], cold.dirty_rows_words);
            dealloc_dirty_rows_buf(cold.dirty_rows[1], cold.dirty_rows_words);
        }
        drop(cold);
        let hdr_layout = table_header_layout(num_cols);
        dealloc(tbl, hdr_layout);
    }
}

// ---------------------------------------------------------------------------
// 5. Concurrency Primitives: Atomic[T], RingBuffer[T], TripleBuffer[T] (`spec/08`)
// ---------------------------------------------------------------------------

#[inline]
fn decode_ordering(ord: u8) -> Ordering {
    match ord {
        0 => Ordering::Relaxed,
        1 => Ordering::Acquire,
        2 => Ordering::Release,
        3 => Ordering::AcqRel,
        _ => Ordering::SeqCst,
    }
}

#[inline]
fn decode_load_ordering(ord: u8) -> Ordering {
    match ord {
        0 => Ordering::Relaxed,
        1 => Ordering::Acquire,
        _ => Ordering::SeqCst,
    }
}

#[inline]
fn decode_store_ordering(ord: u8) -> Ordering {
    match ord {
        0 => Ordering::Relaxed,
        2 => Ordering::Release,
        _ => Ordering::SeqCst,
    }
}

struct NeoAtomic32 {
    val: AtomicU32,
    refcount: AtomicU32,
    waiters: AtomicU32,
    wait_lock: Mutex<()>,
    wait_cvar: Condvar,
}

struct NeoAtomic64 {
    val: AtomicU64,
    refcount: AtomicU32,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_new_32(init: u32) -> *mut u8 {
    let cell = Box::new(NeoAtomic32 {
        val: AtomicU32::new(init),
        refcount: AtomicU32::new(1),
        waiters: AtomicU32::new(0),
        wait_lock: Mutex::new(()),
        wait_cvar: Condvar::new(),
    });
    Box::into_raw(cell) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_new_64(init: u64) -> *mut u8 {
    let cell = Box::new(NeoAtomic64 {
        val: AtomicU64::new(init),
        refcount: AtomicU32::new(1),
    });
    Box::into_raw(cell) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_share_32(ptr: *mut u8) -> *mut u8 {
    if !ptr.is_null() {
        unsafe {
            (*(ptr as *const NeoAtomic32))
                .refcount
                .fetch_add(1, Ordering::Relaxed);
        }
    }
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_share_64(ptr: *mut u8) -> *mut u8 {
    if !ptr.is_null() {
        unsafe {
            (*(ptr as *const NeoAtomic64))
                .refcount
                .fetch_add(1, Ordering::Relaxed);
        }
    }
    ptr
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_drop_32(ptr: *mut u8) {
    if !ptr.is_null() {
        unsafe {
            let cell = &*(ptr as *const NeoAtomic32);
            if cell.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
                drop(Box::from_raw(ptr as *mut NeoAtomic32));
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_drop_64(ptr: *mut u8) {
    if !ptr.is_null() {
        unsafe {
            let cell = &*(ptr as *const NeoAtomic64);
            if cell.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
                drop(Box::from_raw(ptr as *mut NeoAtomic64));
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_load_32(ptr: *mut u8, ord: u8) -> u32 {
    unsafe { (*(ptr as *const NeoAtomic32)).val.load(decode_load_ordering(ord)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_load_64(ptr: *mut u8, ord: u8) -> u64 {
    unsafe { (*(ptr as *const NeoAtomic64)).val.load(decode_load_ordering(ord)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_store_32(ptr: *mut u8, val: u32, ord: u8) {
    unsafe {
        (*(ptr as *const NeoAtomic32))
            .val
            .store(val, decode_store_ordering(ord));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_store_64(ptr: *mut u8, val: u64, ord: u8) {
    unsafe {
        (*(ptr as *const NeoAtomic64))
            .val
            .store(val, decode_store_ordering(ord));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_swap_32(ptr: *mut u8, val: u32, ord: u8) -> u32 {
    unsafe { (*(ptr as *const NeoAtomic32)).val.swap(val, decode_ordering(ord)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_swap_64(ptr: *mut u8, val: u64, ord: u8) -> u64 {
    unsafe { (*(ptr as *const NeoAtomic64)).val.swap(val, decode_ordering(ord)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_add_32(ptr: *mut u8, delta: u32, ord: u8) -> u32 {
    unsafe {
        (*(ptr as *const NeoAtomic32))
            .val
            .fetch_add(delta, decode_ordering(ord))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_add_64(ptr: *mut u8, delta: u64, ord: u8) -> u64 {
    unsafe {
        (*(ptr as *const NeoAtomic64))
            .val
            .fetch_add(delta, decode_ordering(ord))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_sub_32(ptr: *mut u8, delta: u32, ord: u8) -> u32 {
    unsafe {
        (*(ptr as *const NeoAtomic32))
            .val
            .fetch_sub(delta, decode_ordering(ord))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_sub_64(ptr: *mut u8, delta: u64, ord: u8) -> u64 {
    unsafe {
        (*(ptr as *const NeoAtomic64))
            .val
            .fetch_sub(delta, decode_ordering(ord))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_add_f32(ptr: *mut u8, delta_bits: u32, ord: u8) -> u32 {
    let delta = f32::from_bits(delta_bits);
    let o = decode_ordering(ord);
    let fail = decode_load_ordering(ord);
    unsafe {
        let cell = &(*(ptr as *const NeoAtomic32)).val;
        let mut cur = cell.load(Ordering::Relaxed);
        loop {
            let next = (f32::from_bits(cur) + delta).to_bits();
            match cell.compare_exchange_weak(cur, next, o, fail) {
                Ok(prev) => return prev,
                Err(actual) => cur = actual,
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_sub_f32(ptr: *mut u8, delta_bits: u32, ord: u8) -> u32 {
    let delta = f32::from_bits(delta_bits);
    let o = decode_ordering(ord);
    let fail = decode_load_ordering(ord);
    unsafe {
        let cell = &(*(ptr as *const NeoAtomic32)).val;
        let mut cur = cell.load(Ordering::Relaxed);
        loop {
            let next = (f32::from_bits(cur) - delta).to_bits();
            match cell.compare_exchange_weak(cur, next, o, fail) {
                Ok(prev) => return prev,
                Err(actual) => cur = actual,
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_add_f64(ptr: *mut u8, delta_bits: u64, ord: u8) -> u64 {
    let delta = f64::from_bits(delta_bits);
    let o = decode_ordering(ord);
    let fail = decode_load_ordering(ord);
    unsafe {
        let cell = &(*(ptr as *const NeoAtomic64)).val;
        let mut cur = cell.load(Ordering::Relaxed);
        loop {
            let next = (f64::from_bits(cur) + delta).to_bits();
            match cell.compare_exchange_weak(cur, next, o, fail) {
                Ok(prev) => return prev,
                Err(actual) => cur = actual,
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_sub_f64(ptr: *mut u8, delta_bits: u64, ord: u8) -> u64 {
    let delta = f64::from_bits(delta_bits);
    let o = decode_ordering(ord);
    let fail = decode_load_ordering(ord);
    unsafe {
        let cell = &(*(ptr as *const NeoAtomic64)).val;
        let mut cur = cell.load(Ordering::Relaxed);
        loop {
            let next = (f64::from_bits(cur) - delta).to_bits();
            match cell.compare_exchange_weak(cur, next, o, fail) {
                Ok(prev) => return prev,
                Err(actual) => cur = actual,
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_cas_32(
    ptr: *mut u8,
    expected: u32,
    new_val: u32,
    succ: u8,
    fail: u8,
) -> u8 {
    unsafe {
        let cell = &(*(ptr as *const NeoAtomic32)).val;
        cell.compare_exchange(
            expected,
            new_val,
            decode_ordering(succ),
            decode_load_ordering(fail),
        )
        .is_ok() as u8
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_cas_64(
    ptr: *mut u8,
    expected: u64,
    new_val: u64,
    succ: u8,
    fail: u8,
) -> u8 {
    unsafe {
        let cell = &(*(ptr as *const NeoAtomic64)).val;
        cell.compare_exchange(
            expected,
            new_val,
            decode_ordering(succ),
            decode_load_ordering(fail),
        )
        .is_ok() as u8
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_wait_32(ptr: *mut u8, expected: u32) {
    unsafe {
        let cell = &*(ptr as *const NeoAtomic32);
        if cell.val.load(Ordering::Acquire) != expected {
            return;
        }
        let mut g = cell.wait_lock.lock().unwrap();
        cell.waiters.fetch_add(1, Ordering::SeqCst);
        while cell.val.load(Ordering::Acquire) == expected {
            g = cell.wait_cvar.wait(g).unwrap();
        }
        cell.waiters.fetch_sub(1, Ordering::Relaxed);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_notify_one_32(ptr: *mut u8) {
    unsafe {
        let cell = &*(ptr as *const NeoAtomic32);
        if cell.waiters.load(Ordering::SeqCst) == 0 {
            return;
        }
        let _g = cell.wait_lock.lock().unwrap();
        cell.wait_cvar.notify_one();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_notify_all_32(ptr: *mut u8) {
    unsafe {
        let cell = &*(ptr as *const NeoAtomic32);
        if cell.waiters.load(Ordering::SeqCst) == 0 {
            return;
        }
        let _g = cell.wait_lock.lock().unwrap();
        cell.wait_cvar.notify_all();
    }
}

// --- Bounded Cache-Line-Padded SPSC RingBuffer[T] ---

#[repr(align(128))]
struct CachePadded<T>(T);

struct NeoRingBuffer {
    buf: *mut u8,
    layout: Layout,
    cap: usize,
    mask: usize,
    elem_size: usize,
    refcount: AtomicU32,
    // Producer-owned cache line
    tail: CachePadded<AtomicUsize>,
    cached_head: Cell<usize>,
    pending_write: Cell<usize>,
    // Consumer-owned cache line
    head: CachePadded<AtomicUsize>,
    cached_tail: Cell<usize>,
    pending_read: Cell<usize>,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_new(elem_size: u64, elem_align: u64, cap: u64) -> *mut u8 {
    let cap = (cap as usize).max(2).next_power_of_two();
    let elem_size = (elem_size as usize).max(1);
    let align = (elem_align as usize).max(64).next_power_of_two();
    let total_bytes = cap.checked_mul(elem_size).expect("RingBuffer byte size overflow");
    let layout = Layout::from_size_align(total_bytes, align).expect("RingBuffer layout");
    let buf = unsafe { alloc_zeroed(layout) };
    assert!(!buf.is_null(), "RingBuffer allocation failed");
    let rb = Box::new(NeoRingBuffer {
        buf,
        layout,
        cap,
        mask: cap - 1,
        elem_size,
        refcount: AtomicU32::new(2), // 1 for RingTx, 1 for RingRx
        tail: CachePadded(AtomicUsize::new(0)),
        cached_head: Cell::new(0),
        pending_write: Cell::new(0),
        head: CachePadded(AtomicUsize::new(0)),
        cached_tail: Cell::new(0),
        pending_read: Cell::new(0),
    });
    Box::into_raw(rb) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_drop(ptr: *mut u8) {
    if !ptr.is_null() {
        unsafe {
            let rb = &*(ptr as *const NeoRingBuffer);
            if rb.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
                let boxed = Box::from_raw(ptr as *mut NeoRingBuffer);
                if !boxed.buf.is_null() {
                    dealloc(boxed.buf, boxed.layout);
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_capacity(ptr: *mut u8) -> u64 {
    unsafe { (*(ptr as *const NeoRingBuffer)).cap as u64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_available_write(ptr: *mut u8) -> u64 {
    unsafe {
        let rb = &*(ptr as *const NeoRingBuffer);
        let tail = rb.tail.0.load(Ordering::Relaxed);
        let head = rb.head.0.load(Ordering::Acquire);
        rb.cached_head.set(head);
        rb.cap.saturating_sub(tail.wrapping_sub(head)) as u64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_available_read(ptr: *mut u8) -> u64 {
    unsafe {
        let rb = &*(ptr as *const NeoRingBuffer);
        let head = rb.head.0.load(Ordering::Relaxed);
        let tail = rb.tail.0.load(Ordering::Acquire);
        rb.cached_tail.set(tail);
        tail.wrapping_sub(head) as u64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_write_begin(ptr: *mut u8, max_elems: u64, out_slice_ptr: *mut u8) {
    unsafe {
        let rb = &*(ptr as *const NeoRingBuffer);
        let max_n = max_elems as usize;
        let tail = rb.tail.0.load(Ordering::Relaxed);
        let mut head = rb.cached_head.get();
        let mut free = rb.cap.saturating_sub(tail.wrapping_sub(head));
        if free < max_n {
            head = rb.head.0.load(Ordering::Acquire);
            rb.cached_head.set(head);
            free = rb.cap.saturating_sub(tail.wrapping_sub(head));
        }
        let idx = tail & rb.mask;
        let to_end = rb.cap - idx;
        let count = max_n.min(free).min(to_end);
        let data_ptr = rb.buf.add(idx * rb.elem_size);
        rb.pending_write.set(count);
        // Write 16-byte Slice[T] = { ptr: *mut u8, len: u64 }
        *(out_slice_ptr as *mut *mut u8) = data_ptr;
        *(out_slice_ptr.add(8) as *mut u64) = count as u64;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_write_commit_set(ptr: *mut u8, count: u64) {
    unsafe {
        let rb = &*(ptr as *const NeoRingBuffer);
        let cur = rb.pending_write.get();
        rb.pending_write.set((count as usize).min(cur));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_write_end(ptr: *mut u8) {
    unsafe {
        let rb = &*(ptr as *const NeoRingBuffer);
        let n = rb.pending_write.replace(0);
        if n > 0 {
            let tail = rb.tail.0.load(Ordering::Relaxed);
            rb.tail.0.store(tail.wrapping_add(n), Ordering::Release);
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_read_begin(ptr: *mut u8, max_elems: u64, out_slice_ptr: *mut u8) {
    unsafe {
        let rb = &*(ptr as *const NeoRingBuffer);
        let max_n = max_elems as usize;
        let head = rb.head.0.load(Ordering::Relaxed);
        let mut tail = rb.cached_tail.get();
        let mut avail = tail.wrapping_sub(head);
        if avail < max_n {
            tail = rb.tail.0.load(Ordering::Acquire);
            rb.cached_tail.set(tail);
            avail = tail.wrapping_sub(head);
        }
        let idx = head & rb.mask;
        let to_end = rb.cap - idx;
        let count = max_n.min(avail).min(to_end);
        let data_ptr = rb.buf.add(idx * rb.elem_size);
        rb.pending_read.set(count);
        *(out_slice_ptr as *mut *mut u8) = data_ptr;
        *(out_slice_ptr.add(8) as *mut u64) = count as u64;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_read_consume_set(ptr: *mut u8, count: u64) {
    unsafe {
        let rb = &*(ptr as *const NeoRingBuffer);
        let cur = rb.pending_read.get();
        rb.pending_read.set((count as usize).min(cur));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ring_read_end(ptr: *mut u8) {
    unsafe {
        let rb = &*(ptr as *const NeoRingBuffer);
        let n = rb.pending_read.replace(0);
        if n > 0 {
            let head = rb.head.0.load(Ordering::Relaxed);
            rb.head.0.store(head.wrapping_add(n), Ordering::Release);
        }
    }
}

// --- Wait-Free TripleBuffer[Vec[T]] / TripleBuffer[Table[T]] ---

struct NeoTripleBuffer {
    is_table: bool,
    elem_size: u64,
    slots: [NeoVec; 3],
    refcount: AtomicU32,
    back_idx: CachePadded<Cell<u8>>,
    staging: CachePadded<AtomicU8>, // bits 0..2 = slot index (0..3), bit 2 (0x4) = dirty
    front_idx: CachePadded<Cell<u8>>,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_new_vec(elem_size: u64) -> *mut u8 {
    let empty = NeoVec {
        ptr: std::ptr::null_mut(),
        len: 0,
        cap: 0,
    };
    let tb = Box::new(NeoTripleBuffer {
        is_table: false,
        elem_size,
        slots: [
            NeoVec { ..empty },
            NeoVec { ..empty },
            NeoVec { ..empty },
        ],
        refcount: AtomicU32::new(2), // 1 for TripleWriter, 1 for TripleReader
        back_idx: CachePadded(Cell::new(0)),
        staging: CachePadded(AtomicU8::new(1)),
        front_idx: CachePadded(Cell::new(2)),
    });
    Box::into_raw(tb) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_new_table(t0: *mut u8, t1: *mut u8, t2: *mut u8) -> *mut u8 {
    let tb = Box::new(NeoTripleBuffer {
        is_table: true,
        elem_size: 0,
        slots: [
            NeoVec { ptr: t0, len: 0, cap: 0 },
            NeoVec { ptr: t1, len: 0, cap: 0 },
            NeoVec { ptr: t2, len: 0, cap: 0 },
        ],
        refcount: AtomicU32::new(2),
        back_idx: CachePadded(Cell::new(0)),
        staging: CachePadded(AtomicU8::new(1)),
        front_idx: CachePadded(Cell::new(2)),
    });
    Box::into_raw(tb) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_drop(ptr: *mut u8) {
    if !ptr.is_null() {
        unsafe {
            let tb = &*(ptr as *const NeoTripleBuffer);
            if tb.refcount.fetch_sub(1, Ordering::AcqRel) == 1 {
                let mut boxed = Box::from_raw(ptr as *mut NeoTripleBuffer);
                if boxed.is_table {
                    for slot in &mut boxed.slots {
                        if !slot.ptr.is_null() {
                            rt_table_drop(slot.ptr);
                            slot.ptr = std::ptr::null_mut();
                        }
                    }
                } else {
                    let esz = boxed.elem_size;
                    for slot in &mut boxed.slots {
                        rt_vec_drop(slot as *mut NeoVec, esz);
                    }
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_back_ptr(ptr: *mut u8) -> *mut u8 {
    unsafe {
        let tb = &mut *(ptr as *mut NeoTripleBuffer);
        let idx = tb.back_idx.0.get() as usize;
        if tb.is_table {
            tb.slots[idx].ptr
        } else {
            &mut tb.slots[idx] as *mut NeoVec as *mut u8
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_front_ptr(ptr: *mut u8) -> *mut u8 {
    unsafe {
        let tb = &*(ptr as *const NeoTripleBuffer);
        let idx = tb.front_idx.0.get() as usize;
        if tb.is_table {
            tb.slots[idx].ptr
        } else {
            &tb.slots[idx] as *const NeoVec as *mut u8
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_publish(ptr: *mut u8) {
    unsafe {
        let tb = &*(ptr as *const NeoTripleBuffer);
        let cur_back = tb.back_idx.0.get();
        let prev = tb.staging.0.swap(cur_back | 0x4, Ordering::AcqRel);
        tb.back_idx.0.set(prev & 0x3);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_swap(ptr: *mut u8) -> u8 {
    unsafe {
        let tb = &*(ptr as *const NeoTripleBuffer);
        if (tb.staging.0.load(Ordering::Relaxed) & 0x4) == 0 {
            return 0;
        }
        let cur_front = tb.front_idx.0.get();
        let prev = tb.staging.0.swap(cur_front, Ordering::AcqRel);
        let new_front = prev & 0x3;
        tb.front_idx.0.set(new_front);
        if tb.is_table {
            let old_tbl = tb.slots[cur_front as usize].ptr;
            let new_tbl = tb.slots[new_front as usize].ptr;
            if !new_tbl.is_null() {
                let nh = &mut *(new_tbl as *mut NeoTableHeader);
                let mut rmask = nh.region_mask.load(Ordering::Relaxed);
                if !old_tbl.is_null() {
                    let oh = &*(old_tbl as *const NeoTableHeader);
                    let omask = oh.region_mask.load(Ordering::Relaxed);
                    if omask != 0 {
                        rmask |= omask;
                        nh.region_mask.fetch_or(omask, Ordering::Relaxed);
                    }
                }
                nh.dirty_cols = !0u64;
                nh.struct_epoch = nh.struct_epoch.wrapping_add(1);
                table_clear_dirty_rows(&*nh.cold);
                ui_dirty_mask_or_fast(rmask);
            }
        }
        1
    }
}

// ---------------------------------------------------------------------------
// 6. Profiling, Clocks, Formatted I/O, Math & Traps (`spec/09`)
// ---------------------------------------------------------------------------

static START_TIME: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

#[unsafe(no_mangle)]
pub extern "C" fn rt_clock_nanos() -> u64 {
    let start = START_TIME.get_or_init(Instant::now);
    start.elapsed().as_nanos() as u64
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_clock_seconds() -> f64 {
    rt_clock_nanos() as f64 * 1e-9
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_clock_cycles() -> u64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let cnt: u64;
        std::arch::asm!("mrs {}, cntvct_el0", out(reg) cnt);
        cnt
    }
    #[cfg(target_arch = "x86_64")]
    unsafe {
        std::arch::x86_64::_rdtsc()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_clock_frequency() -> u64 {
    #[cfg(target_arch = "aarch64")]
    unsafe {
        let freq: u64;
        std::arch::asm!("mrs {}, cntfrq_el0", out(reg) freq);
        freq
    }
    #[cfg(target_arch = "x86_64")]
    {
        1_000_000_000
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_timer_overhead() -> u64 {
    let a = rt_clock_cycles();
    let b = rt_clock_cycles();
    b.saturating_sub(a)
}

static PROFILE_EVENTS: AtomicU64 = AtomicU64::new(0);

pub fn profile_event_count() -> u64 {
    PROFILE_EVENTS.load(Ordering::Relaxed)
}

pub fn reset_profile_events() {
    PROFILE_EVENTS.store(0, Ordering::Relaxed);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_profile_enter(_tag_ptr: *const u8, _tag_len: u64) -> u64 {
    PROFILE_EVENTS.fetch_add(1, Ordering::Relaxed);
    rt_clock_cycles()
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_profile_exit(_tag_ptr: *const u8, _tag_len: u64, _start_cycles: u64) {
    PROFILE_EVENTS.fetch_add(1, Ordering::Relaxed);
}

/// Formats an integer with a Neolang `%` specifier (`%x`, `%X`, `%b`, `%05`, `%<10`, `%>10`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_fmt_i64(spec_ptr: *const u8, spec_len: u64, v: i64) {
    let spec = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(spec_ptr, spec_len as usize))
    };
    let s = format_i64_spec(spec, v);
    emit_print(format_args!("{s}"));
}

/// Formats a float with a Neolang `%` specifier (`%.2`, etc.).
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_fmt_f64(spec_ptr: *const u8, spec_len: u64, v: f64) {
    let spec = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(spec_ptr, spec_len as usize))
    };
    let s = format_f64_spec(spec, v);
    emit_print(format_args!("{s}"));
}

pub fn format_i64_spec(spec: &str, v: i64) -> String {
    match spec {
        "" | "?" => format!("{v}"),
        "x" => format!("{v:x}"),
        "X" => format!("{v:X}"),
        "b" => format!("{v:b}"),
        _ if spec.starts_with('0') => {
            let w: usize = spec[1..].parse().unwrap_or(0);
            format!("{v:0>w$}")
        }
        _ if spec.starts_with('<') => {
            let w: usize = spec[1..].parse().unwrap_or(0);
            format!("{v:<w$}")
        }
        _ if spec.starts_with('>') => {
            let w: usize = spec[1..].parse().unwrap_or(0);
            format!("{v:>w$}")
        }
        _ => format!("{v}"),
    }
}

pub fn format_f64_spec(spec: &str, v: f64) -> String {
    if let Some(prec_s) = spec.strip_prefix('.') {
        let p: usize = prec_s.parse().unwrap_or(2);
        format!("{v:.p$}")
    } else {
        format!("{v}")
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_print_i64(v: i64) {
    emit_print(format_args!("{v}"));
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_f64(v: f64) {
    emit_print(format_args!("{v}"));
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_bool(v: u8) {
    emit_print(format_args!("{}", if v != 0 { "true" } else { "false" }));
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_str(ptr: *const u8, len: u64) {
    unsafe {
        let s = std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len as usize));
        emit_print(format_args!("{s}"));
    }
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_newline() {
    emit_print(format_args!("\n"));
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_space() {
    emit_print(format_args!(" "));
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_bounds() -> ! {
    fail_active_test_or_panic("neolang runtime trap: index out of bounds".to_string());
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_div_zero() -> ! {
    fail_active_test_or_panic(
        "neolang runtime trap: integer division or modulo by zero".to_string(),
    );
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_overflow() -> ! {
    fail_active_test_or_panic("neolang runtime trap: integer arithmetic overflow".to_string());
}

// ---------------------------------------------------------------------------
// 6b. Built-In Smart `assert(...)` Diffing & `@test` Recovery (`spec/09`)
// ---------------------------------------------------------------------------

use std::cell::{Cell, RefCell};

thread_local! {
    static FMT_CAPTURE_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static TEST_JMP_BUF: Cell<*mut u8> = const { Cell::new(std::ptr::null_mut()) };
    static TEST_FAILURE_MSG: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn emit_print(args: std::fmt::Arguments<'_>) {
    let captured = FMT_CAPTURE_STACK.with(|st| {
        let mut st = st.borrow_mut();
        if let Some(top) = st.last_mut() {
            use std::fmt::Write;
            let _ = top.write_fmt(args);
            true
        } else {
            false
        }
    });
    if !captured {
        print!("{args}");
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_string_push_str(s: *mut NeoVec, ptr: *const u8, len: u64) {
    if len == 0 {
        return;
    }
    if s.is_null() || ptr.is_null() {
        rt_trap_bounds();
    }
    unsafe {
        let cur_len = (*s).len;
        let new_len = cur_len.saturating_add(len);
        if new_len > (*s).cap {
            rt_vec_reserve(s, 1, new_len);
        }
        std::ptr::copy_nonoverlapping(ptr, (*s).ptr.add(cur_len as usize), len as usize);
        (*s).len = new_len;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_str_cmp(a_ptr: *const u8, a_len: u64, b_ptr: *const u8, b_len: u64) -> i32 {
    let a = if a_len == 0 || a_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(a_ptr, a_len as usize) }
    };
    let b = if b_len == 0 || b_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(b_ptr, b_len as usize) }
    };
    match a.cmp(b) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_str_cmp_ci(a_ptr: *const u8, a_len: u64, b_ptr: *const u8, b_len: u64) -> i32 {
    let a = if a_len == 0 || a_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(a_ptr, a_len as usize) }
    };
    let b = if b_len == 0 || b_ptr.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(b_ptr, b_len as usize) }
    };
    let n = a.len().min(b.len());
    for i in 0..n {
        let ca = a[i].to_ascii_lowercase();
        let cb = b[i].to_ascii_lowercase();
        if ca != cb {
            return if ca < cb { -1 } else { 1 };
        }
    }
    match a.len().cmp(&b.len()) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_str_hash(ptr: *const u8, len: u64) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut h: u64 = len.wrapping_mul(K);
    if len == 0 || ptr.is_null() {
        return h;
    }
    let mut p = ptr;
    let mut rem = len as usize;
    unsafe {
        while rem >= 8 {
            let w = (p as *const u64).read_unaligned();
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            p = p.add(8);
            rem -= 8;
        }
        if rem >= 4 {
            let w = (p as *const u32).read_unaligned() as u64;
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            p = p.add(4);
            rem -= 4;
        }
        if rem >= 2 {
            let w = (p as *const u16).read_unaligned() as u64;
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
            p = p.add(2);
            rem -= 2;
        }
        if rem >= 1 {
            let w = *p as u64;
            h = (h.rotate_left(5) ^ w).wrapping_mul(K);
        }
    }
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_str_next_char(
    data: *const u8,
    len: u64,
    pos: u64,
    out_cp: *mut u32,
) -> u64 {
    let total = len as usize;
    let start = (pos as usize).min(total);
    if start >= total || data.is_null() {
        if !out_cp.is_null() {
            unsafe { *out_cp = 0 };
        }
        return total as u64;
    }
    let slice = unsafe { std::slice::from_raw_parts(data.add(start), total - start) };
    let b0 = slice[0];
    if b0 < 0x80 {
        unsafe { *out_cp = b0 as u32 };
        return (start + 1) as u64;
    }
    let (cp, step) = if (b0 & 0xE0) == 0xC0 && slice.len() >= 2 && (slice[1] & 0xC0) == 0x80 {
        let cp = (((b0 & 0x1F) as u32) << 6) | ((slice[1] & 0x3F) as u32);
        if cp >= 0x80 { (cp, 2) } else { (0xFFFD, 1) }
    } else if (b0 & 0xF0) == 0xE0
        && slice.len() >= 3
        && (slice[1] & 0xC0) == 0x80
        && (slice[2] & 0xC0) == 0x80
    {
        let cp = (((b0 & 0x0F) as u32) << 12)
            | (((slice[1] & 0x3F) as u32) << 6)
            | ((slice[2] & 0x3F) as u32);
        if cp >= 0x800 && !(0xD800..=0xDFFF).contains(&cp) {
            (cp, 3)
        } else {
            (0xFFFD, 1)
        }
    } else if (b0 & 0xF8) == 0xF0
        && slice.len() >= 4
        && (slice[1] & 0xC0) == 0x80
        && (slice[2] & 0xC0) == 0x80
        && (slice[3] & 0xC0) == 0x80
    {
        let cp = (((b0 & 0x07) as u32) << 18)
            | (((slice[1] & 0x3F) as u32) << 12)
            | (((slice[2] & 0x3F) as u32) << 6)
            | ((slice[3] & 0x3F) as u32);
        if (0x10000..=0x10FFFF).contains(&cp) {
            (cp, 4)
        } else {
            (0xFFFD, 1)
        }
    } else {
        (0xFFFD, 1)
    };
    unsafe { *out_cp = cp };
    (start + step) as u64
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_str_next_line(
    data: *const u8,
    len: u64,
    pos: u64,
    out_str: *mut u64,
) -> u64 {
    let total = len as usize;
    let start = (pos as usize).min(total);
    let slice = if total == 0 || data.is_null() {
        &[][..]
    } else {
        unsafe { std::slice::from_raw_parts(data, total) }
    };
    let mut end = start;
    while end < total && slice[end] != b'\n' {
        end += 1;
    }
    let trim = if end > start && slice[end - 1] == b'\r' {
        end - 1
    } else {
        end
    };
    unsafe {
        let line_ptr = if data.is_null() {
            std::ptr::null()
        } else {
            data.add(start)
        };
        *out_str = line_ptr as usize as u64;
        *out_str.add(1) = (trim - start) as u64;
    }
    if end < total { (end + 1) as u64 } else { total as u64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_string_from_utf8(bytes: *const NeoVec) -> u8 {
    if bytes.is_null() {
        return 0;
    }
    unsafe {
        let b = &*bytes;
        if b.len == 0 {
            return 1;
        }
        let slice = std::slice::from_raw_parts(b.ptr, b.len as usize);
        u8::from(std::str::from_utf8(slice).is_ok())
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_begin() {
    FMT_CAPTURE_STACK.with(|st| st.borrow_mut().push(String::new()));
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_end_string(out: *mut NeoVec) {
    let buf = FMT_CAPTURE_STACK
        .with(|st| st.borrow_mut().pop())
        .unwrap_or_default();
    rt_vec_new(out);
    if !buf.is_empty() {
        rt_string_push_str(out, buf.as_ptr(), buf.len() as u64);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_end_push(dst: *mut NeoVec) {
    let buf = FMT_CAPTURE_STACK
        .with(|st| st.borrow_mut().pop())
        .unwrap_or_default();
    if !buf.is_empty() {
        rt_string_push_str(dst, buf.as_ptr(), buf.len() as u64);
    }
}

#[repr(C)]
pub struct NeoStrSlice {
    pub ptr: *const u8,
    pub len: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_end_region(reg: *mut u8, out: *mut NeoStrSlice) {
    let buf = FMT_CAPTURE_STACK
        .with(|st| st.borrow_mut().pop())
        .unwrap_or_default();
    let len = buf.len() as u64;
    let dst_ptr = if len > 0 {
        let p = rt_region_alloc(reg, len, 1);
        unsafe {
            std::ptr::copy_nonoverlapping(buf.as_ptr(), p, buf.len());
        }
        p as *const u8
    } else {
        std::ptr::null()
    };
    unsafe {
        (*out).ptr = dst_ptr;
        (*out).len = len;
    }
}

#[cfg(unix)]
unsafe extern "C" {
    fn setjmp(env: *mut u8) -> i32;
    fn longjmp(env: *mut u8, val: i32) -> !;
}

#[cfg(windows)]
unsafe extern "C" {
    fn _setjmp(env: *mut u8, frame: *mut u8) -> i32;
    fn longjmp(env: *mut u8, val: i32) -> !;
}

#[repr(C, align(16))]
struct TestJmpBuf([u64; 64]);

fn fail_active_test_or_panic(msg: String) -> ! {
    FMT_CAPTURE_STACK.with(|st| st.borrow_mut().clear());
    #[cfg(any(unix, windows))]
    {
        let jmp = TEST_JMP_BUF.with(|c| c.get());
        if !jmp.is_null() {
            TEST_FAILURE_MSG.with(|f| *f.borrow_mut() = Some(msg));
            unsafe {
                longjmp(jmp, 1);
            }
        }
    }
    eprintln!("{msg}");
    panic!("{msg}");
}

/// Executes a zero-argument JIT `@test` function (`fn()` or `fn() -> Result[void, E]`),
/// catching failed `assert(...)` calls and runtime traps cleanly without crashing the host process.
/// When `result_size` is `Some(sz)`, passes a zeroed `sret` buffer for `Result[void, E]` and
/// checks the tag byte (`0 = Ok`, `1 = Err`).
pub fn run_jit_test_catching(fn_ptr: usize, result_size: Option<usize>) -> Result<(), String> {
    TEST_FAILURE_MSG.with(|f| *f.borrow_mut() = None);
    FMT_CAPTURE_STACK.with(|st| st.borrow_mut().clear());

    let mut jmp_buf = TestJmpBuf([0u64; 64]);
    let jmp_ptr = jmp_buf.0.as_mut_ptr() as *mut u8;
    let prev_jmp = TEST_JMP_BUF.with(|c| {
        let p = c.get();
        c.set(jmp_ptr);
        p
    });

    let mut sret_buf = result_size.map(|sz| vec![0u8; sz.max(16)]);
    let mut invoke = || unsafe {
        if let Some(ref mut buf) = sret_buf {
            let f: extern "C" fn(*mut u8) = std::mem::transmute(fn_ptr);
            f(buf.as_mut_ptr());
        } else {
            let f: extern "C" fn() = std::mem::transmute(fn_ptr);
            f();
        }
    };

    #[cfg(unix)]
    unsafe {
        if setjmp(jmp_ptr) == 0 {
            invoke();
        }
    }
    #[cfg(windows)]
    unsafe {
        if _setjmp(jmp_ptr, std::ptr::null_mut()) == 0 {
            invoke();
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        invoke();
    }

    TEST_JMP_BUF.with(|c| c.set(prev_jmp));
    FMT_CAPTURE_STACK.with(|st| st.borrow_mut().clear());

    if let Some(msg) = TEST_FAILURE_MSG.with(|f| f.borrow_mut().take()) {
        return Err(msg);
    }
    if let Some(buf) = sret_buf {
        if buf[0] != 0 {
            return Err("test returned `Result.Err(...)`".to_string());
        }
    }
    Ok(())
}

fn take_assert_msg() -> String {
    FMT_CAPTURE_STACK.with(|st| st.borrow_mut().pop()).unwrap_or_default()
}

struct MetaReader<'a>(&'a [u8]);

impl<'a> MetaReader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, tail) = self.0.split_at_checked(n)?;
        self.0 = tail;
        Some(head)
    }
    fn read_u8(&mut self) -> u8 {
        self.take(1).map_or(0, |b| b[0])
    }
    fn read_u32(&mut self) -> u32 {
        self.take(4).map_or(0, |b| u32::from_le_bytes(b.try_into().unwrap()))
    }
    fn read_i64(&mut self) -> i64 {
        self.take(8).map_or(0, |b| i64::from_le_bytes(b.try_into().unwrap()))
    }
    fn read_str(&mut self) -> &'a str {
        let len = self.read_u32() as usize;
        self.take(len).and_then(|b| std::str::from_utf8(b).ok()).unwrap_or("")
    }
}

#[derive(Clone, Debug)]
enum AssertTypeDesc {
    I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, Bool, Str,
    Struct { name: String, fields: Vec<(String, u32, AssertTypeDesc)> },
    Enum { name: String, tag_size: u8, variants: Vec<(String, i64)> },
    Slice { elem_size: u32, elem: Box<AssertTypeDesc> },
    Array { len: u32, elem_size: u32, elem: Box<AssertTypeDesc> },
    Unknown { size: u32 },
}

fn decode_type_desc(r: &mut MetaReader<'_>) -> AssertTypeDesc {
    match r.read_u8() {
        0 => AssertTypeDesc::I8,
        1 => AssertTypeDesc::I16,
        2 => AssertTypeDesc::I32,
        3 => AssertTypeDesc::I64,
        4 => AssertTypeDesc::U8,
        5 => AssertTypeDesc::U16,
        6 => AssertTypeDesc::U32,
        7 => AssertTypeDesc::U64,
        8 => AssertTypeDesc::F32,
        9 => AssertTypeDesc::F64,
        10 => AssertTypeDesc::Bool,
        11 => AssertTypeDesc::Str,
        12 => AssertTypeDesc::Struct {
            name: r.read_str().to_string(),
            fields: (0..r.read_u32())
                .map(|_| (r.read_str().to_string(), r.read_u32(), decode_type_desc(r)))
                .collect(),
        },
        13 => AssertTypeDesc::Enum {
            name: r.read_str().to_string(),
            tag_size: r.read_u8(),
            variants: (0..r.read_u32())
                .map(|_| (r.read_str().to_string(), r.read_i64()))
                .collect(),
        },
        14 => AssertTypeDesc::Slice {
            elem_size: r.read_u32(),
            elem: Box::new(decode_type_desc(r)),
        },
        15 => AssertTypeDesc::Array {
            len: r.read_u32(),
            elem_size: r.read_u32(),
            elem: Box::new(decode_type_desc(r)),
        },
        _ => AssertTypeDesc::Unknown { size: r.read_u32() },
    }
}

unsafe fn format_seq_desc(
    elem: &AssertTypeDesc,
    data: *const u8,
    len: usize,
    elem_size: u32,
) -> String {
    let show = len.min(8);
    let mut out = String::from("[");
    for i in 0..show {
        if i > 0 {
            out.push_str(", ");
        }
        out.push_str(&unsafe { format_value_desc(elem, data.add(i * elem_size as usize)) });
    }
    if len > show {
        out.push_str(&format!(", ... ({len} total)"));
    }
    out.push(']');
    out
}

unsafe fn format_value_desc(desc: &AssertTypeDesc, ptr: *const u8) -> String {
    if ptr.is_null() {
        return "<null>".to_string();
    }
    macro_rules! fmt_scalar {
        ($t:ty) => {
            format!("{}", *(ptr as *const $t))
        };
    }
    unsafe {
        match desc {
            AssertTypeDesc::I8 => fmt_scalar!(i8),
            AssertTypeDesc::I16 => fmt_scalar!(i16),
            AssertTypeDesc::I32 => fmt_scalar!(i32),
            AssertTypeDesc::I64 => fmt_scalar!(i64),
            AssertTypeDesc::U8 => fmt_scalar!(u8),
            AssertTypeDesc::U16 => fmt_scalar!(u16),
            AssertTypeDesc::U32 => fmt_scalar!(u32),
            AssertTypeDesc::U64 => fmt_scalar!(u64),
            AssertTypeDesc::F32 => fmt_scalar!(f32),
            AssertTypeDesc::F64 => fmt_scalar!(f64),
            AssertTypeDesc::Bool => format!("{}", *ptr != 0),
            AssertTypeDesc::Str => {
                let data = *(ptr as *const *const u8);
                let len = *(ptr.add(8) as *const u64) as usize;
                let s = if data.is_null() || len == 0 {
                    ""
                } else {
                    std::str::from_utf8(std::slice::from_raw_parts(data, len)).unwrap_or("<utf8>")
                };
                format!("\"{s}\"")
            }
            AssertTypeDesc::Enum {
                name,
                tag_size,
                variants,
            } => {
                let tag: i64 = match tag_size {
                    1 => *(ptr as *const i8) as i64,
                    2 => *(ptr as *const i16) as i64,
                    4 => *(ptr as *const i32) as i64,
                    _ => *(ptr as *const i64),
                };
                if let Some((vname, _)) = variants.iter().find(|(_, t)| *t == tag) {
                    format!("{name}.{vname}")
                } else {
                    format!("{name}({tag})")
                }
            }
            AssertTypeDesc::Struct { name, fields } => {
                let mut out = format!("{name}(");
                for (i, (fname, off, fdesc)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    let fv = format_value_desc(fdesc, ptr.add(*off as usize));
                    out.push_str(&format!("{fname}: {fv}"));
                }
                out.push(')');
                out
            }
            AssertTypeDesc::Slice { elem_size, elem } => {
                let data = *(ptr as *const *const u8);
                let len = *(ptr.add(8) as *const u64) as usize;
                format_seq_desc(elem, data, len, *elem_size)
            }
            AssertTypeDesc::Array {
                len,
                elem_size,
                elem,
            } => format_seq_desc(elem, ptr, *len as usize, *elem_size),
            AssertTypeDesc::Unknown { size } => format!("<value ({size} bytes)>"),
        }
    }
}

unsafe fn read_numeric_diff(desc: &AssertTypeDesc, lp: *const u8, rp: *const u8) -> Option<String> {
    macro_rules! diff {
        ($t:ty, $wide:ty) => {{
            let d = (*(lp as *const $t) as $wide) - (*(rp as *const $t) as $wide);
            Some(format!("{d:+}"))
        }};
    }
    unsafe {
        match desc {
            AssertTypeDesc::I8 => diff!(i8, i64),
            AssertTypeDesc::I16 => diff!(i16, i64),
            AssertTypeDesc::I32 => diff!(i32, i64),
            AssertTypeDesc::I64 => diff!(i64, i128),
            AssertTypeDesc::U8 => diff!(u8, i64),
            AssertTypeDesc::U16 => diff!(u16, i64),
            AssertTypeDesc::U32 => diff!(u32, i64),
            AssertTypeDesc::U64 => diff!(u64, i128),
            AssertTypeDesc::F32 => diff!(f32, f64),
            AssertTypeDesc::F64 => diff!(f64, f64),
            _ => None,
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_debug_print(meta_ptr: *const u8, meta_len: u64, val_ptr: *const u8) {
    let bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len as usize) };
    let mut r = MetaReader(bytes);
    let loc = r.read_str();
    let expr_src = r.read_str();
    let desc = decode_type_desc(&mut r);
    let formatted = unsafe { format_value_desc(&desc, val_ptr) };
    eprintln!("[{loc}] {expr_src} = {formatted}");
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_assert_fail_bool(meta_ptr: *const u8, meta_len: u64) -> ! {
    let custom_msg = take_assert_msg();
    let bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len as usize) };
    let mut r = MetaReader(bytes);
    let loc = r.read_str();
    let expr_src = r.read_str();

    let mut out = format!("FAIL [{loc}] assertion failed: {expr_src}");
    if !custom_msg.is_empty() {
        out.push_str(&format!("\n  message: {custom_msg}"));
    }
    fail_active_test_or_panic(out);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_assert_fail_cmp(
    meta_ptr: *const u8,
    meta_len: u64,
    lhs_ptr: *const u8,
    rhs_ptr: *const u8,
) -> ! {
    let custom_msg = take_assert_msg();
    let bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len as usize) };
    let mut r = MetaReader(bytes);
    let loc = r.read_str();
    let expr_src = r.read_str();
    let op_str = r.read_str();
    let lhs_src = r.read_str();
    let rhs_src = r.read_str();
    let desc = decode_type_desc(&mut r);

    let mut out = format!("FAIL [{loc}] assertion failed: {expr_src}");
    if !custom_msg.is_empty() {
        out.push_str(&format!("\n  message: {custom_msg}"));
    }

    unsafe {
        match (&desc, op_str) {
            (AssertTypeDesc::Struct { name, fields }, "==") => {
                out.push_str(&format!("\n  {name}:"));
                for (fname, off, fdesc) in fields {
                    let lv = format_value_desc(fdesc, lhs_ptr.add(*off as usize));
                    let rv = format_value_desc(fdesc, rhs_ptr.add(*off as usize));
                    if lv == rv {
                        out.push_str(&format!("\n      {fname}: {lv}"));
                    } else {
                        out.push_str(&format!("\n    - {fname}: {lv}   (left)"));
                        out.push_str(&format!("\n    + {fname}: {rv}   (right)"));
                    }
                }
            }
            (
                AssertTypeDesc::Array {
                    len,
                    elem_size,
                    elem,
                },
                "==",
            ) => {
                let mut found = false;
                for i in 0..(*len as usize) {
                    let lv = format_value_desc(elem, lhs_ptr.add(i * *elem_size as usize));
                    let rv = format_value_desc(elem, rhs_ptr.add(i * *elem_size as usize));
                    if lv != rv {
                        out.push_str(&format!(
                            "\n  array len: {len}, first mismatch at [{i}]:\n    [{i}] - {lv}  (left)\n    [{i}] + {rv}  (right)"
                        ));
                        found = true;
                        break;
                    }
                }
                if !found {
                    let lv = format_value_desc(&desc, lhs_ptr);
                    let rv = format_value_desc(&desc, rhs_ptr);
                    out.push_str(&format!(
                        "\n  left  ({lhs_src}): {lv}\n  right ({rhs_src}): {rv}"
                    ));
                }
            }
            (AssertTypeDesc::Slice { elem_size, elem }, "==") => {
                let ldata = *(lhs_ptr as *const *const u8);
                let llen = *(lhs_ptr.add(8) as *const u64) as usize;
                let rdata = *(rhs_ptr as *const *const u8);
                let rlen = *(rhs_ptr.add(8) as *const u64) as usize;
                let common = llen.min(rlen);
                let mut mismatch = None;
                for i in 0..common {
                    let lv = format_value_desc(elem, ldata.add(i * *elem_size as usize));
                    let rv = format_value_desc(elem, rdata.add(i * *elem_size as usize));
                    if lv != rv {
                        mismatch = Some((i, lv, rv));
                        break;
                    }
                }
                if let Some((i, lv, rv)) = mismatch {
                    out.push_str(&format!(
                        "\n  slice len: {llen} vs {rlen}, first mismatch at [{i}]:\n    [{i}] - {lv}  (left)\n    [{i}] + {rv}  (right)"
                    ));
                } else {
                    out.push_str(&format!("\n  slice len mismatch: {llen} vs {rlen}"));
                }
            }
            _ => {
                let lv = format_value_desc(&desc, lhs_ptr);
                let rv = format_value_desc(&desc, rhs_ptr);
                let pad = lhs_src.len().max(rhs_src.len());
                out.push_str(&format!(
                    "\n  left  ({lhs_src:<pad$}): {lv}\n  right ({rhs_src:<pad$}): {rv}"
                ));
                if op_str != "!=" {
                    if let Some(delta) = read_numeric_diff(&desc, lhs_ptr, rhs_ptr) {
                        out.push_str(&format!("\n  diff: {delta}"));
                    }
                }
            }
        }
    }

    fail_active_test_or_panic(out);
}

// ---------------------------------------------------------------------------
// 7. Work-Stealing ThreadPool & Structured/Background Concurrency (`spec/08`)
// ---------------------------------------------------------------------------

type WorkJob = Box<dyn FnOnce() + Send + 'static>;

/// Lightweight multi-core work-stealing thread pool with per-worker deques,
/// global injection queue, and zero-busy-wait Condvar parking.
pub struct ThreadPool {
    workers: usize,
    queues: Vec<Mutex<VecDeque<WorkJob>>>,
    global: Mutex<VecDeque<WorkJob>>,
    pending: AtomicUsize,
    park_lock: Mutex<()>,
    park_cvar: Condvar,
}

static GLOBAL_POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();

impl ThreadPool {
    pub fn global() -> &'static Arc<ThreadPool> {
        GLOBAL_POOL.get_or_init(|| {
            let n = std::thread::available_parallelism()
                .map(|v| v.get())
                .unwrap_or(4)
                .clamp(2, 64);
            Self::new(n)
        })
    }

    pub fn new(workers: usize) -> Arc<Self> {
        let mut queues = Vec::with_capacity(workers);
        for _ in 0..workers {
            queues.push(Mutex::new(VecDeque::new()));
        }
        let pool = Arc::new(Self {
            workers,
            queues,
            global: Mutex::new(VecDeque::new()),
            pending: AtomicUsize::new(0),
            park_lock: Mutex::new(()),
            park_cvar: Condvar::new(),
        });
        for wid in 0..workers {
            let p = Arc::clone(&pool);
            let _ = std::thread::Builder::new()
                .name(format!("neort-worker-{wid}"))
                .spawn(move || p.worker_loop(wid));
        }
        pool
    }

    pub fn num_workers(&self) -> usize {
        self.workers
    }

    pub fn submit<F: FnOnce() + Send + 'static>(&self, job: F) {
        self.global.lock().unwrap().push_back(Box::new(job));
        self.pending.fetch_add(1, Ordering::Release);
        let _g = self.park_lock.lock().unwrap();
        self.park_cvar.notify_one();
    }

    pub fn submit_batch(&self, jobs: Vec<WorkJob>) {
        if jobs.is_empty() {
            return;
        }
        let count = jobs.len();
        {
            let mut g = self.global.lock().unwrap();
            for (i, job) in jobs.into_iter().enumerate() {
                if i < self.workers {
                    if let Ok(mut lq) = self.queues[i].try_lock() {
                        lq.push_back(job);
                        continue;
                    }
                }
                g.push_back(job);
            }
        }
        self.pending.fetch_add(count, Ordering::Release);
        let _g = self.park_lock.lock().unwrap();
        self.park_cvar.notify_all();
    }

    fn try_pop_for(&self, wid: usize) -> Option<WorkJob> {
        // 1. Try own local deque (LIFO for cache locality).
        if let Ok(mut q) = self.queues[wid].try_lock() {
            if let Some(job) = q.pop_back() {
                self.pending.fetch_sub(1, Ordering::AcqRel);
                return Some(job);
            }
        }
        // 2. Try global injection queue (FIFO).
        if let Ok(mut g) = self.global.try_lock() {
            if let Some(job) = g.pop_front() {
                self.pending.fetch_sub(1, Ordering::AcqRel);
                return Some(job);
            }
        }
        // 3. Steal from peer worker deques (FIFO from front).
        for step in 1..self.workers {
            let victim = (wid + step) % self.workers;
            if let Ok(mut vq) = self.queues[victim].try_lock() {
                if let Some(job) = vq.pop_front() {
                    self.pending.fetch_sub(1, Ordering::AcqRel);
                    return Some(job);
                }
            }
        }
        None
    }

    /// Attempts to steal and run one available job on the calling thread
    /// (prevents deadlock when fork-join constructs are nested).
    pub fn help_one(&self) -> bool {
        if self.pending.load(Ordering::Acquire) == 0 {
            return false;
        }
        if let Some(job) = self.try_pop_for(0) {
            job();
            true
        } else {
            false
        }
    }

    fn worker_loop(&self, wid: usize) {
        loop {
            if let Some(job) = self.try_pop_for(wid) {
                job();
                continue;
            }
            let guard = self.park_lock.lock().unwrap();
            if self.pending.load(Ordering::Acquire) == 0 {
                drop(self.park_cvar.wait(guard).unwrap());
            }
        }
    }
}

/// Executes `[0, count)` across the work-stealing thread pool in contiguous chunks
/// aligned to `chunk_align`, calling `thunk(chunk_idx, start, end, env_ptr)`.
/// Returns the actual number of chunks executed (`0..=max_chunks.min(64)`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_par_for(
    count: i64,
    chunk_align: i64,
    max_chunks: i64,
    env_ptr: *mut u8,
    thunk: extern "C" fn(i64, i64, i64, *mut u8),
) -> i64 {
    if count <= 0 {
        return 0;
    }
    let align = chunk_align.max(1);
    let max_c = max_chunks.clamp(1, 64);
    let pool = ThreadPool::global();
    let workers = pool.num_workers() as i64;

    // Fast path for tiny iteration counts: avoid synchronization overhead completely.
    let min_grain = (align * 4).max(16);
    if count <= min_grain || max_c <= 1 || workers <= 1 {
        thunk(0, 0, count, env_ptr);
        return 1;
    }

    let desired = (workers * 2).min(max_c).min((count + min_grain - 1) / min_grain).max(1);
    let raw_step = (count + desired - 1) / desired;
    // Round step up to `align` so SIMD chunks start on exact lane boundaries.
    let step = ((raw_step + align - 1) / align) * align;

    let mut ranges: Vec<(i64, i64, i64)> = Vec::with_capacity(desired as usize);
    let mut s = 0i64;
    let mut cidx = 0i64;
    while s < count {
        let e = if cidx + 1 >= max_c {
            count
        } else {
            (s + step).min(count)
        };
        ranges.push((cidx, s, e));
        s = e;
        cidx += 1;
    }

    let num_chunks = ranges.len();
    if num_chunks <= 1 {
        thunk(0, 0, count, env_ptr);
        return 1;
    }

    let env_addr = env_ptr as usize;
    let remaining = Arc::new(AtomicUsize::new(num_chunks - 1));
    let mut jobs: Vec<WorkJob> = Vec::with_capacity(num_chunks - 1);
    for &(ci, start, end) in &ranges[1..] {
        let rem = Arc::clone(&remaining);
        jobs.push(Box::new(move || {
            thunk(ci, start, end, env_addr as *mut u8);
            rem.fetch_sub(1, Ordering::Release);
        }));
    }
    pool.submit_batch(jobs);

    // Calling thread executes chunk 0 immediately, then helps steal remaining work.
    let (c0, s0, e0) = ranges[0];
    thunk(c0, s0, e0, env_ptr);
    while remaining.load(Ordering::Acquire) > 0 {
        if !pool.help_one() {
            std::thread::yield_now();
        }
    }
    num_chunks as i64
}

/// Executes `num_branches` independent thunks `thunks[0..num_branches]` concurrently
/// on the work-stealing pool and joins before returning (`conc.parallel.block`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_parallel_run(
    num_branches: i64,
    env_ptr: *mut u8,
    thunks_ptr: *const extern "C" fn(*mut u8),
) {
    if num_branches <= 0 || thunks_ptr.is_null() {
        return;
    }
    let thunks = unsafe { std::slice::from_raw_parts(thunks_ptr, num_branches as usize) };
    if thunks.len() == 1 {
        thunks[0](env_ptr);
        return;
    }
    let pool = ThreadPool::global();
    let env_addr = env_ptr as usize;
    let remaining = Arc::new(AtomicUsize::new(thunks.len() - 1));
    let mut jobs: Vec<WorkJob> = Vec::with_capacity(thunks.len() - 1);
    for &f in &thunks[1..] {
        let rem = Arc::clone(&remaining);
        jobs.push(Box::new(move || {
            f(env_addr as *mut u8);
            rem.fetch_sub(1, Ordering::Release);
        }));
    }
    pool.submit_batch(jobs);

    thunks[0](env_ptr);
    while remaining.load(Ordering::Acquire) > 0 {
        if !pool.help_one() {
            std::thread::yield_now();
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TaskStatus {
    Running,
    Completed,
    Taken,
}

struct NeoTask {
    status: Mutex<TaskStatus>,
    cvar: Condvar,
    cancelled: AtomicBool,
    result: Mutex<Vec<u8>>,
}

thread_local! {
    static CURRENT_TASK_CANCEL: Cell<*const AtomicBool> = const { Cell::new(std::ptr::null()) };
}

/// Spawns `thunk(env_copy, result_buf)` asynchronously on the work-stealing pool
/// and immediately returns an owned `Task[T]` handle (`conc.spawn.owned`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_spawn(
    thunk: extern "C" fn(*mut u8, *mut u8),
    env_ptr: *const u8,
    env_size: u64,
    ret_size: u64,
) -> *mut u8 {
    let mut env_copy = if env_size > 0 && !env_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(env_ptr, env_size as usize).to_vec() }
    } else {
        Vec::new()
    };
    let rsize = (ret_size as usize).max(8);
    let task = Arc::new(NeoTask {
        status: Mutex::new(TaskStatus::Running),
        cvar: Condvar::new(),
        cancelled: AtomicBool::new(false),
        result: Mutex::new(vec![0u8; rsize]),
    });
    let worker_task = Arc::clone(&task);
    ThreadPool::global().submit(move || {
        if !worker_task.cancelled.load(Ordering::Acquire) {
            let mut out = vec![0u8; rsize];
            let prev = CURRENT_TASK_CANCEL.replace(&worker_task.cancelled as *const AtomicBool);
            thunk(env_copy.as_mut_ptr(), out.as_mut_ptr());
            CURRENT_TASK_CANCEL.set(prev);
            *worker_task.result.lock().unwrap() = out;
        }
        let mut st = worker_task.status.lock().unwrap();
        *st = TaskStatus::Completed;
        worker_task.cvar.notify_all();
    });
    Arc::into_raw(task) as *mut u8
}

/// Blocks until `task` finishes, copies `ret_size` result bytes into `out_ptr`,
/// and consumes the task handle (`conc.task.ops`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_join(task_ptr: *mut u8, out_ptr: *mut u8, ret_size: u64) {
    if task_ptr.is_null() {
        return;
    }
    let task = unsafe { Arc::from_raw(task_ptr as *const NeoTask) };
    let mut st = task.status.lock().unwrap();
    while *st == TaskStatus::Running {
        // Help drain pool while waiting if possible to avoid pool starvation.
        drop(st);
        if !ThreadPool::global().help_one() {
            st = task.status.lock().unwrap();
            if *st == TaskStatus::Running {
                st = task.cvar.wait(st).unwrap();
            }
        } else {
            st = task.status.lock().unwrap();
        }
    }
    if ret_size > 0 && !out_ptr.is_null() && *st != TaskStatus::Taken {
        let res = task.result.lock().unwrap();
        unsafe {
            std::ptr::copy_nonoverlapping(res.as_ptr(), out_ptr, ret_size as usize);
        }
    }
    *st = TaskStatus::Taken;
}

/// Non-blocking poll of `Task[T]`. Returns `1` and copies `ret_size` bytes into `out_ptr`
/// if completed (consuming the result), or `0` if still running.
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_try_take(task_ptr: *mut u8, out_ptr: *mut u8, ret_size: u64) -> u8 {
    if task_ptr.is_null() {
        return 0;
    }
    let task = unsafe { &*(task_ptr as *const NeoTask) };
    let mut st = task.status.lock().unwrap();
    if *st == TaskStatus::Completed {
        if ret_size > 0 && !out_ptr.is_null() {
            let res = task.result.lock().unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(res.as_ptr(), out_ptr, ret_size as usize);
            }
        }
        *st = TaskStatus::Taken;
        1
    } else {
        0
    }
}

/// Requests cancellation of an in-flight `Task[T]`.
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_cancel(task_ptr: *mut u8) {
    if task_ptr.is_null() {
        return;
    }
    let task = unsafe { &*(task_ptr as *const NeoTask) };
    task.cancelled.store(true, Ordering::Release);
}

/// Returns `1` if the currently executing background `Task` has been cancelled, else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_is_cancelled() -> u8 {
    let ptr = CURRENT_TASK_CANCEL.get();
    if ptr.is_null() {
        0
    } else {
        unsafe { (*ptr).load(Ordering::Relaxed) as u8 }
    }
}

/// Blocks until every `Task[T]` in `tasks_vec` completes, populates `out_vec` (when non-null
/// and `elem_size > 0`) with their results in original order, and consumes/frees `tasks_vec`
/// (`conc.task.ops`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_join_all(tasks_vec: *mut NeoVec, out_vec: *mut NeoVec, elem_size: u64) {
    if !out_vec.is_null() {
        rt_vec_new(out_vec);
    }
    if tasks_vec.is_null() {
        return;
    }
    let (ptr, len) = unsafe { ((*tasks_vec).ptr, (*tasks_vec).len as usize) };
    if len > 0 {
        let has_out = elem_size > 0 && !out_vec.is_null();
        if has_out {
            rt_vec_reserve(out_vec, elem_size, len as u64);
        }
        let task_ptrs = ptr as *const *mut u8;
        let out_data = if has_out {
            unsafe { (*out_vec).ptr }
        } else {
            std::ptr::null_mut()
        };
        for i in 0..len {
            let tptr = unsafe { *task_ptrs.add(i) };
            let dst = if has_out {
                unsafe { out_data.add(i * elem_size as usize) }
            } else {
                std::ptr::null_mut()
            };
            rt_task_join(tptr, dst, elem_size);
        }
        if has_out {
            unsafe {
                (*out_vec).len = len as u64;
            }
        }
    }
    rt_vec_drop(tasks_vec, 8);
}

/// Drops an unconsumed `Task[T]` handle (cancelling if still pending and releasing the caller's Arc).
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_drop(task_ptr: *mut u8) {
    if task_ptr.is_null() {
        return;
    }
    let task = unsafe { Arc::from_raw(task_ptr as *const NeoTask) };
    task.cancelled.store(true, Ordering::Release);
    drop(task);
}
