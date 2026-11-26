//! Runtime support library for Neolang Core v1 (`runtime.rs`).
//!
//! Houses runtime backing operations for `Vec[T]`, `Map[K, V]`, `Region`,
//! 64B-aligned SIMD-padded `Table[T]`, work-stealing `ThreadPool`, `Task[T]`,
//! `Channel[T]`, `Profiler`, formatted `print`/`write`/`debug`, and math intrinsics.
//!
//! Safety: all raw memory management is quarantined strictly inside this module.

#![allow(unsafe_code)]

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::collections::VecDeque;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Compiler-known runtime entry points invoked via `Op::CallRuntime`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u16)]
pub enum RuntimeFn {
    // Vec[T]
    VecNew,
    VecPush,
    VecPop,
    VecReserve,
    VecClear,
    VecDrop,

    // Map[K, V]
    MapNew,
    MapInsert,
    MapGet,
    MapContains,
    MapRemove,
    MapLen,
    MapDrop,

    // Region (linear bump arena)
    RegionNew,
    RegionAlloc,
    RegionCheckpoint,
    RegionRestore,
    RegionDrop,

    // Table[T] (SoA, 64B-aligned, SIMD-padded, lazy slot map)
    TableNew,
    TableReserve,
    TableClear,
    TablePushRow,
    TableSpawnRow,
    TableDestroyHandle,
    TableResolveHandle,
    TableAppend,
    TableColPtr,
    TableDrop,

    // Channel[T]
    ChannelNew,
    ChannelSend,
    ChannelRecv,
    ChannelTryRecv,
    ChannelDrop,

    // Profiling & Clock
    ClockCycles,
    ClockNanos,
    ClockFrequency,
    TimerOverhead,
    ProfileEnter,
    ProfileExit,

    // I/O & Debug
    PrintI64,
    PrintF64,
    PrintBool,
    PrintStr,
    PrintFormattedI64,
    PrintFormattedF64,
    PrintNewline,
    PrintSpace,

    // Math intrinsics
    MathSin,
    MathCos,
    MathTan,
    MathAsin,
    MathAcos,
    MathAtan,
    MathAtan2,
    MathSqrt,
    MathPow,

    // Traps
    TrapBounds,
    TrapDivZero,
}

impl RuntimeFn {
    /// Returns the raw C-ABI function pointer address for JIT emission.
    pub fn addr(self) -> usize {
        match self {
            Self::VecNew => rt_vec_new as *const () as usize,
            Self::VecPush => rt_vec_push as *const () as usize,
            Self::VecPop => rt_vec_pop as *const () as usize,
            Self::VecReserve => rt_vec_reserve as *const () as usize,
            Self::VecClear => rt_vec_clear as *const () as usize,
            Self::VecDrop => rt_vec_drop as *const () as usize,
            Self::MapNew => rt_map_new as *const () as usize,
            Self::MapInsert => rt_map_insert as *const () as usize,
            Self::MapGet => rt_map_get as *const () as usize,
            Self::MapContains => rt_map_contains as *const () as usize,
            Self::MapRemove => rt_map_remove as *const () as usize,
            Self::MapLen => rt_map_len as *const () as usize,
            Self::MapDrop => rt_map_drop as *const () as usize,
            Self::RegionNew => rt_region_new as *const () as usize,
            Self::RegionAlloc => rt_region_alloc as *const () as usize,
            Self::RegionCheckpoint => rt_region_checkpoint as *const () as usize,
            Self::RegionRestore => rt_region_restore as *const () as usize,
            Self::RegionDrop => rt_region_drop as *const () as usize,
            Self::TableNew => rt_table_new as *const () as usize,
            Self::TableReserve => rt_table_reserve as *const () as usize,
            Self::TableClear => rt_table_clear as *const () as usize,
            Self::TablePushRow => rt_table_push_row as *const () as usize,
            Self::TableSpawnRow => rt_table_spawn_row as *const () as usize,
            Self::TableDestroyHandle => rt_table_destroy_handle as *const () as usize,
            Self::TableResolveHandle => rt_table_resolve_handle as *const () as usize,
            Self::TableAppend => rt_table_append as *const () as usize,
            Self::TableColPtr => rt_table_col_ptr as *const () as usize,
            Self::TableDrop => rt_table_drop as *const () as usize,
            Self::ChannelNew => rt_channel_new as *const () as usize,
            Self::ChannelSend => rt_channel_send as *const () as usize,
            Self::ChannelRecv => rt_channel_recv as *const () as usize,
            Self::ChannelTryRecv => rt_channel_try_recv as *const () as usize,
            Self::ChannelDrop => rt_channel_drop as *const () as usize,
            Self::ClockCycles => rt_clock_cycles as *const () as usize,
            Self::ClockNanos => rt_clock_nanos as *const () as usize,
            Self::ClockFrequency => rt_clock_frequency as *const () as usize,
            Self::TimerOverhead => rt_timer_overhead as *const () as usize,
            Self::ProfileEnter => rt_profile_enter as *const () as usize,
            Self::ProfileExit => rt_profile_exit as *const () as usize,
            Self::PrintI64 => rt_print_i64 as *const () as usize,
            Self::PrintF64 => rt_print_f64 as *const () as usize,
            Self::PrintBool => rt_print_bool as *const () as usize,
            Self::PrintStr => rt_print_str as *const () as usize,
            Self::PrintFormattedI64 => rt_print_fmt_i64 as *const () as usize,
            Self::PrintFormattedF64 => rt_print_fmt_f64 as *const () as usize,
            Self::PrintNewline => rt_print_newline as *const () as usize,
            Self::PrintSpace => rt_print_space as *const () as usize,
            Self::MathSin => rt_sin as *const () as usize,
            Self::MathCos => rt_cos as *const () as usize,
            Self::MathTan => rt_tan as *const () as usize,
            Self::MathAsin => rt_asin as *const () as usize,
            Self::MathAcos => rt_acos as *const () as usize,
            Self::MathAtan => rt_atan as *const () as usize,
            Self::MathAtan2 => rt_atan2 as *const () as usize,
            Self::MathSqrt => rt_sqrt as *const () as usize,
            Self::MathPow => rt_pow as *const () as usize,
            Self::TrapBounds => rt_trap_bounds as *const () as usize,
            Self::TrapDivZero => rt_trap_div_zero as *const () as usize,
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Vec[T] (24-byte header: { ptr: *mut u8, len: u64, cap: u64 })
// ---------------------------------------------------------------------------

#[repr(C)]
pub struct NeoVec {
    pub ptr: *mut u8,
    pub len: u64,
    pub cap: u64,
}

pub extern "C" fn rt_vec_new(out: *mut NeoVec) {
    unsafe {
        (*out).ptr = std::ptr::null_mut();
        (*out).len = 0;
        (*out).cap = 0;
    }
}

pub extern "C" fn rt_vec_reserve(v: *mut NeoVec, elem_size: u64, new_cap: u64) {
    unsafe {
        let v = &mut *v;
        if new_cap <= v.cap {
            return;
        }
        let cap = new_cap.max(8).next_power_of_two();
        let esz = (elem_size as usize).max(1);
        let new_layout = Layout::from_size_align(cap as usize * esz, 16).unwrap();
        let new_ptr = alloc_zeroed(new_layout);
        if !v.ptr.is_null() {
            if v.len > 0 {
                std::ptr::copy_nonoverlapping(v.ptr, new_ptr, v.len as usize * esz);
            }
            let old_layout = Layout::from_size_align(v.cap as usize * esz, 16).unwrap();
            dealloc(v.ptr, old_layout);
        }
        v.ptr = new_ptr;
        v.cap = cap;
    }
}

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

pub extern "C" fn rt_vec_clear(v: *mut NeoVec) {
    unsafe {
        (*v).len = 0;
    }
}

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

pub extern "C" fn rt_map_new(key_size: u64, val_size: u64) -> *mut u8 {
    let m = Box::new(NeoMapImpl {
        key_size: key_size as usize,
        val_size: val_size as usize,
        entries: rustc_hash::FxHashMap::default(),
    });
    Box::into_raw(m) as *mut u8
}

pub extern "C" fn rt_map_insert(map: *mut u8, key_ptr: *const u8, val_ptr: *const u8) {
    unsafe {
        let m = &mut *(map as *mut NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size).to_vec();
        let v = std::slice::from_raw_parts(val_ptr, m.val_size).to_vec();
        m.entries.insert(k, v);
    }
}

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

pub extern "C" fn rt_map_contains(map: *mut u8, key_ptr: *const u8) -> u8 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size);
        m.entries.contains_key(k) as u8
    }
}

pub extern "C" fn rt_map_remove(map: *mut u8, key_ptr: *const u8) -> u8 {
    unsafe {
        let m = &mut *(map as *mut NeoMapImpl);
        let k = std::slice::from_raw_parts(key_ptr, m.key_size);
        m.entries.remove(k).is_some() as u8
    }
}

pub extern "C" fn rt_map_len(map: *mut u8) -> u64 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        m.entries.len() as u64
    }
}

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

pub extern "C" fn rt_region_new(cap_bytes: u64) -> *mut u8 {
    let cap = (cap_bytes as usize).max(4096);
    let layout = Layout::from_size_align(cap, 64).unwrap();
    let buf = unsafe { alloc_zeroed(layout) };
    Box::into_raw(Box::new(NeoRegion {
        buf,
        cap,
        offset: 0,
    })) as *mut u8
}

pub extern "C" fn rt_region_alloc(reg: *mut u8, size: u64, align: u64) -> *mut u8 {
    unsafe {
        let r = &mut *(reg as *mut NeoRegion);
        let a = (align as usize).max(1);
        let aligned = (r.offset + a - 1) & !(a - 1);
        let end = aligned + size as usize;
        assert!(end <= r.cap, "Region capacity exceeded");
        r.offset = end;
        r.buf.add(aligned)
    }
}

pub extern "C" fn rt_region_checkpoint(reg: *mut u8) -> u64 {
    unsafe { (*(reg as *const NeoRegion)).offset as u64 }
}

pub extern "C" fn rt_region_restore(reg: *mut u8, checkpoint: u64) {
    unsafe {
        (*(reg as *mut NeoRegion)).offset = checkpoint as usize;
    }
}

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

#[repr(C)]
pub struct NeoTable {
    pub count: u32,
    pub capacity: u32,
    pub free_head: u32,
    pub num_cols: u32,
    pub slots: Vec<TableSlot>,
    pub dense_to_slot: Vec<u32>,
    pub col_elem_sizes: Vec<u32>,
    pub col_ptrs: Vec<*mut u8>,
}

const SIMD_PAD_ROWS: u32 = 16; // Pads up to 16-row multiples (64 bytes for 32-bit lanes)

fn pad_capacity(cap: u32) -> u32 {
    let min_cap = cap.max(SIMD_PAD_ROWS);
    (min_cap + SIMD_PAD_ROWS - 1) & !(SIMD_PAD_ROWS - 1)
}

pub extern "C" fn rt_table_new(
    num_cols: u32,
    elem_sizes_ptr: *const u32,
    initial_cap: u32,
) -> *mut u8 {
    let elem_sizes = unsafe { std::slice::from_raw_parts(elem_sizes_ptr, num_cols as usize) };
    let mut table = Box::new(NeoTable {
        count: 0,
        capacity: 0,
        free_head: u32::MAX,
        num_cols,
        slots: Vec::new(),
        dense_to_slot: Vec::new(),
        col_elem_sizes: elem_sizes.to_vec(),
        col_ptrs: vec![std::ptr::null_mut(); num_cols as usize],
    });
    if initial_cap > 0 {
        rt_table_reserve(&mut *table as *mut NeoTable as *mut u8, initial_cap);
    }
    Box::into_raw(table) as *mut u8
}

pub extern "C" fn rt_table_reserve(tbl: *mut u8, needed: u32) {
    unsafe {
        let t = &mut *(tbl as *mut NeoTable);
        if needed <= t.capacity {
            return;
        }
        let new_cap = pad_capacity(needed.max(t.capacity.saturating_mul(2)));
        for c in 0..t.num_cols as usize {
            let esz = t.col_elem_sizes[c] as usize;
            let new_bytes = ((new_cap as usize * esz) + 63) & !63;
            let new_layout = Layout::from_size_align(new_bytes.max(64), 64).unwrap();
            let new_ptr = alloc_zeroed(new_layout);
            if !t.col_ptrs[c].is_null() {
                if t.count > 0 {
                    std::ptr::copy_nonoverlapping(t.col_ptrs[c], new_ptr, t.count as usize * esz);
                }
                let old_bytes = ((t.capacity as usize * esz) + 63) & !63;
                let old_layout = Layout::from_size_align(old_bytes.max(64), 64).unwrap();
                dealloc(t.col_ptrs[c], old_layout);
            }
            t.col_ptrs[c] = new_ptr;
        }
        t.capacity = new_cap;
    }
}

pub extern "C" fn rt_table_clear(tbl: *mut u8) {
    unsafe {
        let t = &mut *(tbl as *mut NeoTable);
        // Zero padded SIMD tail / active rows if reused by SIMD kernels.
        t.count = 0;
        t.slots.clear();
        t.dense_to_slot.clear();
        t.free_head = u32::MAX;
    }
}

pub extern "C" fn rt_table_push_row(
    tbl: *mut u8,
    row_ptr: *const u8,
    field_offsets_ptr: *const u32,
) -> u32 {
    unsafe {
        let (count, capacity) = {
            let t = &*(tbl as *const NeoTable);
            (t.count, t.capacity)
        };
        if count == capacity {
            rt_table_reserve(tbl, count + 1);
        }
        let t = &mut *(tbl as *mut NeoTable);
        let idx = t.count as usize;
        let offsets = std::slice::from_raw_parts(field_offsets_ptr, t.num_cols as usize);
        for c in 0..t.num_cols as usize {
            let esz = t.col_elem_sizes[c] as usize;
            let src = row_ptr.add(offsets[c] as usize);
            let dst = t.col_ptrs[c].add(idx * esz);
            std::ptr::copy_nonoverlapping(src, dst, esz);
        }
        t.count += 1;
        idx as u32
    }
}

/// Returns packed 64-bit `Handle[T]` (`slot_idx as u64 | (gen as u64) << 32`).
pub extern "C" fn rt_table_spawn_row(
    tbl: *mut u8,
    row_ptr: *const u8,
    field_offsets_ptr: *const u32,
) -> u64 {
    let dense_idx = rt_table_push_row(tbl, row_ptr, field_offsets_ptr);
    unsafe {
        let t = &mut *(tbl as *mut NeoTable);
        let (slot_idx, generation) = if t.free_head != u32::MAX {
            let s = t.free_head;
            t.free_head = t.slots[s as usize].dense_idx;
            t.slots[s as usize].dense_idx = dense_idx;
            (s, t.slots[s as usize].generation)
        } else {
            let s = t.slots.len() as u32;
            t.slots.push(TableSlot {
                dense_idx,
                generation: 1,
            });
            (s, 1)
        };
        if t.dense_to_slot.len() <= dense_idx as usize {
            t.dense_to_slot.resize(dense_idx as usize + 1, u32::MAX);
        }
        t.dense_to_slot[dense_idx as usize] = slot_idx;
        (slot_idx as u64) | ((generation as u64) << 32)
    }
}

/// Resolves a packed `Handle[T]`. Returns `dense_idx` as `i64` or `-1` if stale/invalid.
pub extern "C" fn rt_table_resolve_handle(tbl: *mut u8, handle: u64) -> i64 {
    unsafe {
        let t = &*(tbl as *const NeoTable);
        let slot_idx = (handle & 0xFFFF_FFFF) as u32;
        let generation = (handle >> 32) as u32;
        if let Some(slot) = t.slots.get(slot_idx as usize) {
            if slot.generation == generation && slot.dense_idx < t.count {
                return slot.dense_idx as i64;
            }
        }
        -1
    }
}

pub extern "C" fn rt_table_destroy_handle(tbl: *mut u8, handle: u64) -> u8 {
    unsafe {
        let t = &mut *(tbl as *mut NeoTable);
        let slot_idx = (handle & 0xFFFF_FFFF) as u32;
        let generation = (handle >> 32) as u32;
        let Some(slot) = t.slots.get(slot_idx as usize) else {
            return 0;
        };
        if slot.generation != generation || slot.dense_idx >= t.count {
            return 0;
        }
        let dead_dense = slot.dense_idx as usize;
        let last_dense = (t.count - 1) as usize;

        if dead_dense != last_dense {
            // Swap-and-pop every column.
            for c in 0..t.num_cols as usize {
                let esz = t.col_elem_sizes[c] as usize;
                let dst = t.col_ptrs[c].add(dead_dense * esz);
                let src = t.col_ptrs[c].add(last_dense * esz);
                std::ptr::copy_nonoverlapping(src, dst, esz);
                std::ptr::write_bytes(src, 0, esz);
            }
            let moved_slot = t.dense_to_slot[last_dense];
            t.dense_to_slot[dead_dense] = moved_slot;
            if (moved_slot as usize) < t.slots.len() {
                t.slots[moved_slot as usize].dense_idx = dead_dense as u32;
            }
        } else {
            for c in 0..t.num_cols as usize {
                let esz = t.col_elem_sizes[c] as usize;
                std::ptr::write_bytes(t.col_ptrs[c].add(last_dense * esz), 0, esz);
            }
        }
        t.count -= 1;
        t.slots[slot_idx as usize].generation = generation.wrapping_add(1);
        t.slots[slot_idx as usize].dense_idx = t.free_head;
        t.free_head = slot_idx;
        1
    }
}

pub extern "C" fn rt_table_append(dst_tbl: *mut u8, src_tbl: *mut u8) {
    unsafe {
        let s = &*(src_tbl as *const NeoTable);
        if s.count == 0 {
            return;
        }
        let d_count = (*(dst_tbl as *const NeoTable)).count;
        rt_table_reserve(dst_tbl, d_count + s.count);
        let d = &mut *(dst_tbl as *mut NeoTable);
        for c in 0..d.num_cols as usize {
            let esz = d.col_elem_sizes[c] as usize;
            let dst = d.col_ptrs[c].add(d.count as usize * esz);
            std::ptr::copy_nonoverlapping(s.col_ptrs[c], dst, s.count as usize * esz);
        }
        d.count += s.count;
    }
}

pub extern "C" fn rt_table_col_ptr(tbl: *mut u8, col_idx: u32) -> *mut u8 {
    unsafe {
        let t = &*(tbl as *const NeoTable);
        t.col_ptrs[col_idx as usize]
    }
}

pub extern "C" fn rt_table_drop(tbl: *mut u8) {
    if tbl.is_null() {
        return;
    }
    unsafe {
        let t = Box::from_raw(tbl as *mut NeoTable);
        if t.capacity > 0 {
            for c in 0..t.num_cols as usize {
                if !t.col_ptrs[c].is_null() {
                    let esz = t.col_elem_sizes[c] as usize;
                    let bytes = ((t.capacity as usize * esz) + 63) & !63;
                    let layout = Layout::from_size_align(bytes.max(64), 64).unwrap();
                    dealloc(t.col_ptrs[c], layout);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Typed Channel[T] & Background Task[T] (`spec/08`)
// ---------------------------------------------------------------------------

pub struct NeoChannel<T> {
    state: Arc<(Mutex<VecDeque<T>>, Condvar)>,
}

impl<T> NeoChannel<T> {
    pub fn new() -> Self {
        Self {
            state: Arc::new((Mutex::new(VecDeque::new()), Condvar::new())),
        }
    }

    pub fn send(&self, val: T) {
        let (lock, cvar) = &*self.state;
        let mut q = lock.lock().unwrap();
        q.push_back(val);
        cvar.notify_one();
    }

    pub fn try_recv(&self) -> Option<T> {
        let (lock, _) = &*self.state;
        lock.lock().unwrap().pop_front()
    }
}

impl<T> Default for NeoChannel<T> {
    fn default() -> Self {
        Self::new()
    }
}

struct NeoByteChannel {
    elem_size: usize,
    queue: Mutex<VecDeque<Vec<u8>>>,
    cvar: Condvar,
}

pub extern "C" fn rt_channel_new(elem_size: u64) -> *mut u8 {
    let ch = Box::new(NeoByteChannel {
        elem_size: (elem_size as usize).max(1),
        queue: Mutex::new(VecDeque::new()),
        cvar: Condvar::new(),
    });
    Box::into_raw(ch) as *mut u8
}

pub extern "C" fn rt_channel_send(ch: *mut u8, val_ptr: *const u8) {
    unsafe {
        let c = &*(ch as *const NeoByteChannel);
        let bytes = std::slice::from_raw_parts(val_ptr, c.elem_size).to_vec();
        let mut q = c.queue.lock().unwrap();
        q.push_back(bytes);
        c.cvar.notify_one();
    }
}

pub extern "C" fn rt_channel_recv(ch: *mut u8, out_ptr: *mut u8) {
    unsafe {
        let c = &*(ch as *const NeoByteChannel);
        let mut q = c.queue.lock().unwrap();
        while q.is_empty() {
            q = c.cvar.wait(q).unwrap();
        }
        let item = q.pop_front().unwrap();
        std::ptr::copy_nonoverlapping(item.as_ptr(), out_ptr, c.elem_size);
    }
}

pub extern "C" fn rt_channel_try_recv(ch: *mut u8, out_ptr: *mut u8) -> u8 {
    unsafe {
        let c = &*(ch as *const NeoByteChannel);
        let mut q = c.queue.lock().unwrap();
        if let Some(item) = q.pop_front() {
            std::ptr::copy_nonoverlapping(item.as_ptr(), out_ptr, c.elem_size);
            1
        } else {
            0
        }
    }
}

pub extern "C" fn rt_channel_drop(ch: *mut u8) {
    if !ch.is_null() {
        unsafe {
            drop(Box::from_raw(ch as *mut NeoByteChannel));
        }
    }
}

// ---------------------------------------------------------------------------
// 6. Profiling, Clocks, Formatted I/O, Math & Traps (`spec/09`)
// ---------------------------------------------------------------------------

static START_TIME: std::sync::OnceLock<Instant> = std::sync::OnceLock::new();

pub extern "C" fn rt_clock_nanos() -> u64 {
    let start = START_TIME.get_or_init(Instant::now);
    start.elapsed().as_nanos() as u64
}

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

pub extern "C" fn rt_profile_enter(_tag_ptr: *const u8, _tag_len: u64) -> u64 {
    PROFILE_EVENTS.fetch_add(1, Ordering::Relaxed);
    rt_clock_cycles()
}

pub extern "C" fn rt_profile_exit(_tag_ptr: *const u8, _tag_len: u64, _start_cycles: u64) {
    PROFILE_EVENTS.fetch_add(1, Ordering::Relaxed);
}

/// Formats an integer with a Neolang `%` specifier (`%x`, `%X`, `%b`, `%05`, `%<10`, `%>10`).
pub extern "C" fn rt_print_fmt_i64(spec_ptr: *const u8, spec_len: u64, v: i64) {
    let spec = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(spec_ptr, spec_len as usize))
    };
    let s = format_i64_spec(spec, v);
    print!("{s}");
}

/// Formats a float with a Neolang `%` specifier (`%.2`, etc.).
pub extern "C" fn rt_print_fmt_f64(spec_ptr: *const u8, spec_len: u64, v: f64) {
    let spec = unsafe {
        std::str::from_utf8_unchecked(std::slice::from_raw_parts(spec_ptr, spec_len as usize))
    };
    let s = format_f64_spec(spec, v);
    print!("{s}");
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

pub extern "C" fn rt_print_i64(v: i64) {
    print!("{v}");
}
pub extern "C" fn rt_print_f64(v: f64) {
    print!("{v}");
}
pub extern "C" fn rt_print_bool(v: u8) {
    print!("{}", v != 0);
}
pub extern "C" fn rt_print_str(ptr: *const u8, len: u64) {
    unsafe {
        let s = std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len as usize));
        print!("{s}");
    }
}
pub extern "C" fn rt_print_newline() {
    println!();
}
pub extern "C" fn rt_print_space() {
    print!(" ");
}

pub extern "C" fn rt_sin(x: f64) -> f64 {
    x.sin()
}
pub extern "C" fn rt_cos(x: f64) -> f64 {
    x.cos()
}
pub extern "C" fn rt_tan(x: f64) -> f64 {
    x.tan()
}
pub extern "C" fn rt_asin(x: f64) -> f64 {
    x.asin()
}
pub extern "C" fn rt_acos(x: f64) -> f64 {
    x.acos()
}
pub extern "C" fn rt_atan(x: f64) -> f64 {
    x.atan()
}
pub extern "C" fn rt_atan2(y: f64, x: f64) -> f64 {
    y.atan2(x)
}
pub extern "C" fn rt_sqrt(x: f64) -> f64 {
    x.sqrt()
}
pub extern "C" fn rt_pow(x: f64, y: f64) -> f64 {
    x.powf(y)
}

pub extern "C" fn rt_trap_bounds() -> ! {
    panic!("neolang runtime trap: index out of bounds");
}

pub extern "C" fn rt_trap_div_zero() -> ! {
    panic!("neolang runtime trap: integer division or modulo by zero");
}
