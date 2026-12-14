//! PTDI (Provenance-Typed Data-Flow UI) Runtime + Generational `Slab[T]` with Typed Mutation Ring.
//!
//! Zero widget IDs, zero hash tables, zero closures, zero Mutex/RefCell.
//! - `Slab[T]`: generational slot allocator with a fixed-capacity power-of-2 packed 4B
//!   typed mutation ring (`2-bit op | 30-bit slot`) and automatic overflow sweep fallback.
//! - `PtdiUi`: flat cache-line-aligned SoA layout engine (64B on x86_64, 128B on aarch64),
//!   2-pass layout (bottom-up intrinsic sizing with fixed-width column text wrapping +
//!   top-down rect placement), 2-level 64-bit dirty bitmask (`trailing_zeros` / `BLSR`),
//!   data-provenance shadow slabs for ID-free loops, hierarchical AABB pruning with O(1)
//!   slab-list hit-testing, persistent 32B draw-command ring, and closed-form animations.

use std::alloc::{Layout, alloc_zeroed, dealloc};
use std::ptr;

#[cfg(target_arch = "aarch64")]
pub const CACHE_LINE: usize = 128;
#[cfg(not(target_arch = "aarch64"))]
pub const CACHE_LINE: usize = 64;

pub const AXIS_COL: u8 = 0; // vertical flow (down)
pub const AXIS_ROW: u8 = 1; // horizontal flow (right)
pub const FLAG_WRAP_TEXT: u8 = 1 << 2;
pub const FLAG_LIVE: u8 = 1 << 3;
pub const FLAG_SLAB_BOUND: u8 = 1 << 4;

pub const NO_NODE: u32 = u32::MAX;

/// Fixed power-of-2 typed mutation ring capacity (4096 * 4B = 16 KB, fits in L1D/L2).
pub const MUT_RING_CAP: u32 = 4096;
pub const MUT_RING_MASK: u32 = MUT_RING_CAP - 1;

/// Packed 32-bit mutation op: top 2 bits = tag, bottom 30 bits = slot index (up to 1B slots).
pub const MUT_OP_INSERT: u32 = 0 << 30;
pub const MUT_OP_REMOVE: u32 = 1 << 30;
pub const MUT_OP_UPDATE: u32 = 2 << 30;
pub const MUT_OP_MASK: u32 = 3 << 30;
pub const MUT_SLOT_MASK: u32 = (1 << 30) - 1;

#[inline(always)]
fn aligned_alloc_zeroed<T>(count: usize) -> *mut T {
    if count == 0 {
        return ptr::null_mut();
    }
    let bytes = count.checked_mul(std::mem::size_of::<T>()).unwrap();
    let align = CACHE_LINE.max(std::mem::align_of::<T>());
    let padded = (bytes + align - 1) & !(align - 1);
    let layout = Layout::from_size_align(padded, align).unwrap();
    let p = unsafe { alloc_zeroed(layout) as *mut T };
    if p.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    p
}

#[inline(always)]
unsafe fn aligned_dealloc<T>(ptr: *mut T, count: usize) {
    if ptr.is_null() || count == 0 {
        return;
    }
    let bytes = count * std::mem::size_of::<T>();
    let align = CACHE_LINE.max(std::mem::align_of::<T>());
    let padded = (bytes + align - 1) & !(align - 1);
    let layout = Layout::from_size_align(padded, align).unwrap();
    unsafe { dealloc(ptr as *mut u8, layout) };
}

#[inline(always)]
unsafe fn aligned_grow<T>(old_ptr: *mut T, old_cap: usize, new_cap: usize) -> *mut T {
    let new_ptr = aligned_alloc_zeroed::<T>(new_cap);
    if !old_ptr.is_null() && old_cap > 0 {
        unsafe {
            ptr::copy_nonoverlapping(old_ptr, new_ptr, old_cap);
            aligned_dealloc(old_ptr, old_cap);
        }
    }
    new_ptr
}

// ============================================================================
// 1. Generational Slab[T] with Packed 4-Byte Typed Mutation Ring Buffer
// ============================================================================

/// Header layout is ABI-stable so JIT code can load `len` (offset 0), `cap` (offset 4),
/// and `delta_len` (offset 12) directly without a C-ABI call.
#[repr(C)]
pub struct NeoSlab {
    pub len: u32,
    pub cap: u32,
    pub elem_size: u32,
    pub delta_len: u32,
    pub ring_head: u32,
    pub ring_tail: u32,
    pub ring_overflow: u32,
    pub free_head: u32,
    pub high_water: u32,
    pub _pad: u32,
    pub data: *mut u8,
    pub alive: *mut u8,
    pub free_next: *mut u32,
    pub mut_ring: *mut u32,
}

impl NeoSlab {
    #[inline(always)]
    unsafe fn ensure_cap(&mut self, needed: u32) {
        if needed <= self.cap {
            return;
        }
        let old_cap = self.cap as usize;
        let new_cap = (old_cap * 2).max(64).max(needed as usize);
        let es = self.elem_size as usize;

        let new_data = aligned_alloc_zeroed::<u8>(new_cap * es);
        if !self.data.is_null() && old_cap > 0 {
            unsafe {
                ptr::copy_nonoverlapping(self.data, new_data, old_cap * es);
                aligned_dealloc(self.data, old_cap * es);
            }
        }
        self.data = new_data;
        self.alive = unsafe { aligned_grow(self.alive, old_cap, new_cap) };
        self.free_next = unsafe { aligned_grow(self.free_next, old_cap, new_cap) };
        self.cap = new_cap as u32;
    }

    #[inline(always)]
    unsafe fn push_mut(&mut self, op_tag: u32, slot: u32) {
        if self.ring_overflow != 0 {
            self.delta_len += 1;
            return;
        }
        if self.delta_len >= MUT_RING_CAP {
            self.ring_overflow = 1;
            self.delta_len += 1;
            return;
        }
        if self.mut_ring.is_null() {
            self.mut_ring = aligned_alloc_zeroed::<u32>(MUT_RING_CAP as usize);
        }
        let idx = (self.ring_tail & MUT_RING_MASK) as usize;
        unsafe {
            *self.mut_ring.add(idx) = op_tag | (slot & MUT_SLOT_MASK);
        }
        self.ring_tail = self.ring_tail.wrapping_add(1);
        self.delta_len += 1;
    }

    #[inline(always)]
    fn clear_deltas_inner(&mut self) {
        self.delta_len = 0;
        self.ring_head = self.ring_tail;
        self.ring_overflow = 0;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_new(elem_size: u64) -> *mut NeoSlab {
    let es = (elem_size as u32).max(1);
    let slab = Box::new(NeoSlab {
        len: 0,
        cap: 0,
        elem_size: es,
        delta_len: 0,
        ring_head: 0,
        ring_tail: 0,
        ring_overflow: 0,
        free_head: NO_NODE,
        high_water: 0,
        _pad: 0,
        data: ptr::null_mut(),
        alive: ptr::null_mut(),
        free_next: ptr::null_mut(),
        mut_ring: ptr::null_mut(),
    });
    Box::into_raw(slab)
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_insert(slab: *mut NeoSlab, elem_ptr: *const u8) -> u32 {
    let s = unsafe { &mut *slab };
    let slot = if s.free_head != NO_NODE {
        let idx = s.free_head;
        s.free_head = unsafe { *s.free_next.add(idx as usize) };
        idx
    } else {
        let idx = s.high_water;
        unsafe { s.ensure_cap(idx + 1) };
        s.high_water += 1;
        idx
    };
    let es = s.elem_size as usize;
    unsafe {
        ptr::copy_nonoverlapping(elem_ptr, s.data.add(slot as usize * es), es);
        *s.alive.add(slot as usize) = 1;
        s.push_mut(MUT_OP_INSERT, slot);
    }
    s.len += 1;
    slot
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_remove(slab: *mut NeoSlab, slot: u32) -> u8 {
    let s = unsafe { &mut *slab };
    if slot >= s.high_water {
        return 0;
    }
    unsafe {
        let flag = s.alive.add(slot as usize);
        if *flag == 0 {
            return 0;
        }
        *flag = 0;
        *s.free_next.add(slot as usize) = s.free_head;
        s.free_head = slot;
        s.len -= 1;
        s.push_mut(MUT_OP_REMOVE, slot);
    }
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_get(slab: *const NeoSlab, slot: u32, out_ptr: *mut u8) -> u8 {
    let s = unsafe { &*slab };
    if slot >= s.high_water || unsafe { *s.alive.add(slot as usize) } == 0 {
        return 0;
    }
    let es = s.elem_size as usize;
    unsafe {
        ptr::copy_nonoverlapping(s.data.add(slot as usize * es), out_ptr, es);
    }
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_set(slab: *mut NeoSlab, slot: u32, elem_ptr: *const u8) -> u8 {
    let s = unsafe { &mut *slab };
    if slot >= s.high_water || unsafe { *s.alive.add(slot as usize) } == 0 {
        return 0;
    }
    let es = s.elem_size as usize;
    unsafe {
        ptr::copy_nonoverlapping(elem_ptr, s.data.add(slot as usize * es), es);
        s.push_mut(MUT_OP_UPDATE, slot);
    }
    1
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_is_alive(slab: *const NeoSlab, slot: u32) -> u8 {
    let s = unsafe { &*slab };
    if slot >= s.high_water {
        return 0;
    }
    unsafe { *s.alive.add(slot as usize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_len(slab: *const NeoSlab) -> u32 {
    unsafe { (*slab).len }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_cap(slab: *const NeoSlab) -> u32 {
    unsafe { (*slab).cap }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_dirty_count(slab: *const NeoSlab) -> u32 {
    unsafe { (*slab).delta_len }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_clear_deltas(slab: *mut NeoSlab) {
    unsafe { (*slab).clear_deltas_inner() };
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_clear(slab: *mut NeoSlab) {
    let s = unsafe { &mut *slab };
    for i in 0..s.high_water {
        if unsafe { *s.alive.add(i as usize) } != 0 {
            unsafe {
                *s.alive.add(i as usize) = 0;
                s.push_mut(MUT_OP_REMOVE, i);
            }
        }
    }
    s.len = 0;
    s.free_head = NO_NODE;
    s.high_water = 0;
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_slab_drop(slab: *mut NeoSlab) {
    if slab.is_null() {
        return;
    }
    let s = unsafe { Box::from_raw(slab) };
    let cap = s.cap as usize;
    unsafe {
        aligned_dealloc(s.data, cap * s.elem_size as usize);
        aligned_dealloc(s.alive, cap);
        aligned_dealloc(s.free_next, cap);
        if !s.mut_ring.is_null() {
            aligned_dealloc(s.mut_ring, MUT_RING_CAP as usize);
        }
    }
}

// ============================================================================
// 2. PTDI Flat SoA UI Engine
// ============================================================================

/// Persistent 32-byte GPU draw descriptor patched in place for dirty nodes only.
#[repr(C, align(32))]
#[derive(Clone, Copy, Default)]
pub struct PtdiDrawCmd {
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub color: u32,
    pub radius: f32,
    pub flags: u32,
    pub _pad: u32,
}

/// Closed-form analytical animation tuple (16 bytes) for zero-CPU-wakeup animations.
#[repr(C, align(16))]
#[derive(Clone, Copy, Default)]
pub struct PtdiAnimParam {
    pub start: f32,
    pub target: f32,
    pub t_start: f32,
    pub inv_duration: f32,
}

/// Provenance binding between a `Slab[T]` and a parent container node in `PtdiUi`.
/// - `shadow_map[slab_slot] -> ui_node`: O(1) direct array index (no hash map, no widget ID).
/// - `order[visual_pos] -> ui_node`: dense ordered array enabling O(1) slab-list hit-testing.
#[repr(C)]
pub struct SlabBinding {
    pub parent_node: u32,
    pub item_w: f32,
    pub item_h: f32,
    pub item_axis: u8,
    pub shadow_map: *mut u32,
    pub shadow_cap: u32,
    pub order: *mut u32,
    pub order_len: u32,
    pub order_cap: u32,
}

impl SlabBinding {
    #[inline(always)]
    unsafe fn push_order(&mut self, node: u32, order_pos: *mut u32) {
        if self.order_len == self.order_cap {
            let old = self.order_cap as usize;
            let new = (old * 2).max(64);
            self.order = unsafe { aligned_grow(self.order, old, new) };
            self.order_cap = new as u32;
        }
        let pos = self.order_len;
        unsafe {
            *self.order.add(pos as usize) = node;
            *order_pos.add(node as usize) = pos;
        }
        self.order_len += 1;
    }

    #[inline(always)]
    unsafe fn remove_order(&mut self, node: u32, order_pos: *mut u32) {
        let pos = unsafe { *order_pos.add(node as usize) } as usize;
        let len = self.order_len as usize;
        if pos >= len {
            return;
        }
        let tail = len - pos - 1;
        if tail > 0 {
            unsafe {
                ptr::copy(self.order.add(pos + 1), self.order.add(pos), tail);
                for i in pos..(len - 1) {
                    let moved = *self.order.add(i) as usize;
                    *order_pos.add(moved) = i as u32;
                }
            }
        }
        unsafe { *order_pos.add(node as usize) = NO_NODE };
        self.order_len -= 1;
    }
}

/// Cache-line-aligned flat SoA UI graph.
/// Header fields `node_count` (offset 0), `dirty_draws` (offset 4), and `focused_node` (offset 12)
/// are ABI-stable for direct JIT inline loads/stores.
#[repr(C)]
pub struct NeoPtdiUi {
    pub node_count: u32,
    pub dirty_draws: u32,
    pub cap: u32,
    pub focused_node: u32,
    pub hovered_node: u32,
    pub root_node: u32,
    pub l0_words: u32,
    pub l1_words: u32,

    // 2-level 64-bit hierarchical dirty bitmask (stays in L1D)
    pub l0_mask: *mut u64,
    pub l1_mask: *mut u64,

    // SoA layout columns (all 64B-aligned on x86_64, 128B-aligned on aarch64)
    pub x: *mut f32,
    pub y: *mut f32,
    pub w: *mut f32,
    pub h: *mut f32,
    pub pref_w: *mut f32,
    pub pref_h: *mut f32,
    pub pad: *mut f32,
    pub gap: *mut f32,

    // Fixed-width wrapping text columns (Pass 1 deterministic height: no 3rd pass)
    pub text_chars: *mut u32,
    pub text_char_w: *mut f32,
    pub text_line_h: *mut f32,

    // Flat topology (indices, zero pointers)
    pub parent: *mut u32,
    pub first_child: *mut u32,
    pub last_child: *mut u32,
    pub next_sibling: *mut u32,
    pub prev_sibling: *mut u32,
    pub flags: *mut u8,
    pub depth: *mut u8,
    pub binding_of: *mut u32,
    pub order_pos: *mut u32,
    pub dirty_scratch: *mut u32,
    pub sorted_scratch: *mut u32,

    // Persistent GPU command ring & analytical animation tuples
    pub draw_ring: *mut PtdiDrawCmd,
    pub anims: *mut PtdiAnimParam,

    // Free list for recycled tombstoned nodes
    pub free_head: u32,
    pub free_next: *mut u32,

    // Provenance slab bindings
    pub bindings: *mut SlabBinding,
    pub binding_len: u32,
    pub binding_cap: u32,
}

impl NeoPtdiUi {
    #[inline(always)]
    unsafe fn ensure_cap(&mut self, needed: u32) {
        if needed <= self.cap {
            return;
        }
        let old = self.cap as usize;
        let new = (old * 2).max(128).max(needed as usize);

        unsafe {
            self.x = aligned_grow(self.x, old, new);
            self.y = aligned_grow(self.y, old, new);
            self.w = aligned_grow(self.w, old, new);
            self.h = aligned_grow(self.h, old, new);
            self.pref_w = aligned_grow(self.pref_w, old, new);
            self.pref_h = aligned_grow(self.pref_h, old, new);
            self.pad = aligned_grow(self.pad, old, new);
            self.gap = aligned_grow(self.gap, old, new);

            self.text_chars = aligned_grow(self.text_chars, old, new);
            self.text_char_w = aligned_grow(self.text_char_w, old, new);
            self.text_line_h = aligned_grow(self.text_line_h, old, new);

            self.parent = aligned_grow(self.parent, old, new);
            self.first_child = aligned_grow(self.first_child, old, new);
            self.last_child = aligned_grow(self.last_child, old, new);
            self.next_sibling = aligned_grow(self.next_sibling, old, new);
            self.prev_sibling = aligned_grow(self.prev_sibling, old, new);
            self.flags = aligned_grow(self.flags, old, new);
            self.depth = aligned_grow(self.depth, old, new);
            self.binding_of = aligned_grow(self.binding_of, old, new);
            self.order_pos = aligned_grow(self.order_pos, old, new);
            self.dirty_scratch = aligned_grow(self.dirty_scratch, old, new);
            self.sorted_scratch = aligned_grow(self.sorted_scratch, old, new);

            for i in old..new {
                *self.binding_of.add(i) = NO_NODE;
                *self.order_pos.add(i) = NO_NODE;
            }

            self.draw_ring = aligned_grow(self.draw_ring, old, new);
            self.anims = aligned_grow(self.anims, old, new);
            self.free_next = aligned_grow(self.free_next, old, new);

            let old_l1 = self.l1_words as usize;
            let new_l1 = (new + 63) / 64;
            if new_l1 > old_l1 {
                self.l1_mask = aligned_grow(self.l1_mask, old_l1, new_l1);
                self.l1_words = new_l1 as u32;
            }
            let old_l0 = self.l0_words as usize;
            let new_l0 = (new_l1 + 63) / 64;
            if new_l0 > old_l0 {
                self.l0_mask = aligned_grow(self.l0_mask, old_l0, new_l0);
                self.l0_words = new_l0 as u32;
            }
        }
        self.cap = new as u32;
    }

    #[inline(always)]
    unsafe fn mark_dirty_self(&mut self, node: u32) {
        let w1 = (node >> 6) as usize;
        let b1 = node & 63;
        let w0 = w1 >> 6;
        let b0 = w1 & 63;
        unsafe {
            *self.l1_mask.add(w1) |= 1u64 << b1;
            *self.l0_mask.add(w0) |= 1u64 << b0;
        }
    }

    #[inline(always)]
    unsafe fn mark_dirty_up(&mut self, mut node: u32) {
        while node != NO_NODE {
            let w1 = (node >> 6) as usize;
            let b1 = node & 63;
            let bit = 1u64 << b1;
            let slot = unsafe { self.l1_mask.add(w1) };
            if (unsafe { *slot } & bit) != 0 {
                break;
            }
            unsafe {
                *slot |= bit;
                let w0 = w1 >> 6;
                *self.l0_mask.add(w0) |= 1u64 << (w1 & 63);
                node = *self.parent.add(node as usize);
            }
        }
    }

    #[inline(always)]
    unsafe fn alloc_node(&mut self, parent: u32, w: f32, h: f32, axis: u8, pad: f32, gap: f32) -> u32 {
        let idx = if self.free_head != NO_NODE {
            let i = self.free_head;
            self.free_head = unsafe { *self.free_next.add(i as usize) };
            i
        } else {
            let i = self.node_count;
            unsafe { self.ensure_cap(i + 1) };
            self.node_count += 1;
            i
        };
        let u = idx as usize;
        unsafe {
            *self.x.add(u) = 0.0;
            *self.y.add(u) = 0.0;
            *self.w.add(u) = w;
            *self.h.add(u) = h;
            *self.pref_w.add(u) = w;
            *self.pref_h.add(u) = h;
            *self.pad.add(u) = pad;
            *self.gap.add(u) = gap;
            *self.text_chars.add(u) = 0;
            *self.text_char_w.add(u) = 0.0;
            *self.text_line_h.add(u) = 0.0;
            *self.parent.add(u) = parent;
            *self.first_child.add(u) = NO_NODE;
            *self.last_child.add(u) = NO_NODE;
            *self.next_sibling.add(u) = NO_NODE;
            *self.prev_sibling.add(u) = NO_NODE;
            *self.flags.add(u) = (axis & 1) | FLAG_LIVE;
            *self.binding_of.add(u) = NO_NODE;
            *self.order_pos.add(u) = NO_NODE;
            *self.depth.add(u) = if parent == NO_NODE {
                0
            } else {
                (*self.depth.add(parent as usize)).saturating_add(1).min(63)
            };
            *self.draw_ring.add(u) = PtdiDrawCmd::default();

            if parent != NO_NODE {
                let pu = parent as usize;
                let tail = *self.last_child.add(pu);
                if tail == NO_NODE {
                    *self.first_child.add(pu) = idx;
                    *self.last_child.add(pu) = idx;
                } else {
                    *self.next_sibling.add(tail as usize) = idx;
                    *self.prev_sibling.add(u) = tail;
                    *self.last_child.add(pu) = idx;
                }
            }
            self.mark_dirty_up(idx);
        }
        idx
    }

    #[inline(always)]
    unsafe fn detach_and_free(&mut self, idx: u32) {
        let u = idx as usize;
        unsafe {
            if (*self.flags.add(u) & FLAG_LIVE) == 0 {
                return;
            }
            let p = *self.parent.add(u);
            let prev = *self.prev_sibling.add(u);
            let next = *self.next_sibling.add(u);
            if p != NO_NODE {
                let pu = p as usize;
                if prev != NO_NODE {
                    *self.next_sibling.add(prev as usize) = next;
                } else {
                    *self.first_child.add(pu) = next;
                }
                if next != NO_NODE {
                    *self.prev_sibling.add(next as usize) = prev;
                } else {
                    *self.last_child.add(pu) = prev;
                }
                self.mark_dirty_up(p);
            }
            *self.flags.add(u) = 0;
            *self.binding_of.add(u) = NO_NODE;
            *self.order_pos.add(u) = NO_NODE;
            *self.draw_ring.add(u) = PtdiDrawCmd::default();
            if self.focused_node == idx {
                self.focused_node = NO_NODE;
            }
            if self.hovered_node == idx {
                self.hovered_node = NO_NODE;
            }
            *self.free_next.add(u) = self.free_head;
            self.free_head = idx;
        }
    }

    #[inline(always)]
    unsafe fn compute_wrapped_height(&self, u: usize) -> f32 {
        let fw = unsafe { *self.pref_w.add(u) };
        let chars = unsafe { *self.text_chars.add(u) };
        let cw = unsafe { *self.text_char_w.add(u) };
        let lh = unsafe { *self.text_line_h.add(u) };
        if chars == 0 || fw <= 0.0 || cw <= 0.0 {
            return lh;
        }
        let cpl = (fw / cw).floor().max(1.0) as u32;
        let lines = (chars + cpl - 1) / cpl;
        (lines as f32) * lh
    }

    #[inline(always)]
    unsafe fn pass1_size_node(&mut self, idx: u32) {
        let u = idx as usize;
        let fl = unsafe { *self.flags.add(u) };
        if (fl & FLAG_LIVE) == 0 {
            return;
        }
        if (fl & FLAG_WRAP_TEXT) != 0 {
            unsafe {
                *self.w.add(u) = *self.pref_w.add(u);
                *self.h.add(u) = self.compute_wrapped_height(u);
            }
            return;
        }
        let pw = unsafe { *self.pref_w.add(u) };
        let ph = unsafe { *self.pref_h.add(u) };
        let fc = unsafe { *self.first_child.add(u) };
        if fc == NO_NODE {
            unsafe {
                *self.w.add(u) = pw;
                *self.h.add(u) = ph;
            }
            return;
        }

        let axis = fl & 1;
        let pad2 = unsafe { *self.pad.add(u) } * 2.0;
        let gap = unsafe { *self.gap.add(u) };
        let mut main_sum = 0.0f32;
        let mut cross_max = 0.0f32;
        let mut count = 0u32;
        let mut c = fc;
        while c != NO_NODE {
            let cu = c as usize;
            let cw = unsafe { *self.w.add(cu) };
            let ch = unsafe { *self.h.add(cu) };
            if axis == AXIS_COL {
                main_sum += ch;
                if cw > cross_max {
                    cross_max = cw;
                }
            } else {
                main_sum += cw;
                if ch > cross_max {
                    cross_max = ch;
                }
            }
            count += 1;
            c = unsafe { *self.next_sibling.add(cu) };
        }
        if count > 1 {
            main_sum += gap * ((count - 1) as f32);
        }
        let (auto_w, auto_h) = if axis == AXIS_COL {
            (cross_max + pad2, main_sum + pad2)
        } else {
            (main_sum + pad2, cross_max + pad2)
        };
        unsafe {
            *self.w.add(u) = if pw > 0.0 { pw } else { auto_w };
            *self.h.add(u) = if ph > 0.0 { ph } else { auto_h };
        }
    }

    #[inline(always)]
    unsafe fn pass2_place_children(&mut self, idx: u32) {
        let u = idx as usize;
        let fl = unsafe { *self.flags.add(u) };
        if (fl & FLAG_LIVE) == 0 {
            return;
        }
        unsafe {
            let cmd = &mut *self.draw_ring.add(u);
            cmd.x = *self.x.add(u);
            cmd.y = *self.y.add(u);
            cmd.w = *self.w.add(u);
            cmd.h = *self.h.add(u);
            cmd.flags = fl as u32;
        }
        self.dirty_draws += 1;

        let fc = unsafe { *self.first_child.add(u) };
        if fc == NO_NODE {
            return;
        }
        let axis = fl & 1;
        let pad = unsafe { *self.pad.add(u) };
        let gap = unsafe { *self.gap.add(u) };
        let mut cx = unsafe { *self.x.add(u) } + pad;
        let mut cy = unsafe { *self.y.add(u) } + pad;
        let mut c = fc;
        while c != NO_NODE {
            let cu = c as usize;
            unsafe {
                *self.x.add(cu) = cx;
                *self.y.add(cu) = cy;
                let cw = *self.w.add(cu);
                let ch = *self.h.add(cu);
                let cmd = &mut *self.draw_ring.add(cu);
                cmd.x = cx;
                cmd.y = cy;
                cmd.w = cw;
                cmd.h = ch;
                cmd.flags = *self.flags.add(cu) as u32;
                self.dirty_draws += 1;
                if axis == AXIS_COL {
                    cy += ch + gap;
                } else {
                    cx += cw + gap;
                }
                c = *self.next_sibling.add(cu);
            }
        }
    }

    #[inline(always)]
    unsafe fn contains_point(&self, idx: u32, px: f32, py: f32) -> bool {
        let u = idx as usize;
        unsafe {
            let x0 = *self.x.add(u);
            let y0 = *self.y.add(u);
            px >= x0 && px < x0 + *self.w.add(u) && py >= y0 && py < y0 + *self.h.add(u)
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_new() -> *mut NeoPtdiUi {
    let ui = Box::new(NeoPtdiUi {
        node_count: 0,
        dirty_draws: 0,
        cap: 0,
        focused_node: NO_NODE,
        hovered_node: NO_NODE,
        root_node: NO_NODE,
        l0_words: 0,
        l1_words: 0,
        l0_mask: ptr::null_mut(),
        l1_mask: ptr::null_mut(),
        x: ptr::null_mut(),
        y: ptr::null_mut(),
        w: ptr::null_mut(),
        h: ptr::null_mut(),
        pref_w: ptr::null_mut(),
        pref_h: ptr::null_mut(),
        pad: ptr::null_mut(),
        gap: ptr::null_mut(),
        text_chars: ptr::null_mut(),
        text_char_w: ptr::null_mut(),
        text_line_h: ptr::null_mut(),
        parent: ptr::null_mut(),
        first_child: ptr::null_mut(),
        last_child: ptr::null_mut(),
        next_sibling: ptr::null_mut(),
        prev_sibling: ptr::null_mut(),
        flags: ptr::null_mut(),
        depth: ptr::null_mut(),
        binding_of: ptr::null_mut(),
        order_pos: ptr::null_mut(),
        dirty_scratch: ptr::null_mut(),
        sorted_scratch: ptr::null_mut(),
        draw_ring: ptr::null_mut(),
        anims: ptr::null_mut(),
        free_head: NO_NODE,
        free_next: ptr::null_mut(),
        bindings: ptr::null_mut(),
        binding_len: 0,
        binding_cap: 0,
    });
    Box::into_raw(ui)
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_root(
    ui: *mut NeoPtdiUi,
    w: f32,
    h: f32,
    axis: i32,
    pad: f32,
    gap: f32,
) -> u32 {
    let u = unsafe { &mut *ui };
    let idx = unsafe { u.alloc_node(NO_NODE, w, h, axis as u8, pad, gap) };
    u.root_node = idx;
    idx
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_box(
    ui: *mut NeoPtdiUi,
    parent: u32,
    w: f32,
    h: f32,
    axis: i32,
    pad: f32,
    gap: f32,
) -> u32 {
    let u = unsafe { &mut *ui };
    unsafe { u.alloc_node(parent, w, h, axis as u8, pad, gap) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_fixed_text(
    ui: *mut NeoPtdiUi,
    parent: u32,
    fixed_w: f32,
    line_h: f32,
    chars: u32,
    char_w: f32,
) -> u32 {
    let u = unsafe { &mut *ui };
    let idx = unsafe { u.alloc_node(parent, fixed_w, line_h, AXIS_COL, 0.0, 0.0) };
    let i = idx as usize;
    unsafe {
        *u.flags.add(i) |= FLAG_WRAP_TEXT;
        *u.text_chars.add(i) = chars;
        *u.text_char_w.add(i) = char_w;
        *u.text_line_h.add(i) = line_h;
        *u.h.add(i) = u.compute_wrapped_height(i);
    }
    idx
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_set_size(ui: *mut NeoPtdiUi, node: u32, w: f32, h: f32) {
    let u = unsafe { &mut *ui };
    if node >= u.node_count {
        return;
    }
    let i = node as usize;
    unsafe {
        if *u.pref_w.add(i) == w && *u.pref_h.add(i) == h {
            return;
        }
        *u.pref_w.add(i) = w;
        *u.pref_h.add(i) = h;
        u.mark_dirty_up(node);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_set_text_len(ui: *mut NeoPtdiUi, node: u32, chars: u32) {
    let u = unsafe { &mut *ui };
    if node >= u.node_count {
        return;
    }
    let i = node as usize;
    unsafe {
        if *u.text_chars.add(i) == chars {
            return;
        }
        *u.text_chars.add(i) = chars;
        u.mark_dirty_up(node);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_bind_slab(
    ui: *mut NeoPtdiUi,
    parent_node: u32,
    slab: *const NeoSlab,
    axis: i32,
    item_w: f32,
    item_h: f32,
) -> u32 {
    let u = unsafe { &mut *ui };
    if u.binding_len == u.binding_cap {
        let old = u.binding_cap as usize;
        let new = (old * 2).max(16);
        u.bindings = unsafe { aligned_grow(u.bindings, old, new) };
        u.binding_cap = new as u32;
    }
    let init_cap = unsafe { (*slab).cap.max(64) };
    let shadow_map = aligned_alloc_zeroed::<u32>(init_cap as usize);
    for i in 0..init_cap as usize {
        unsafe { *shadow_map.add(i) = NO_NODE };
    }
    let bid = u.binding_len;
    unsafe {
        *u.bindings.add(bid as usize) = SlabBinding {
            parent_node,
            item_w,
            item_h,
            item_axis: (axis & 1) as u8,
            shadow_map,
            shadow_cap: init_cap,
            order: ptr::null_mut(),
            order_len: 0,
            order_cap: 0,
        };
        if parent_node < u.node_count {
            *u.binding_of.add(parent_node as usize) = bid;
        }
    }
    u.binding_len += 1;
    bid
}

/// Drains the packed 4-byte typed mutation ring buffer from `slab` in O(|deltas|).
/// If a burst exceeded `MUT_RING_CAP`, falls back to a single linear `alive` sweep.
#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_sync_slab(
    ui: *mut NeoPtdiUi,
    binding_id: u32,
    slab: *mut NeoSlab,
) -> u32 {
    let u = unsafe { &mut *ui };
    let s = unsafe { &mut *slab };
    if binding_id >= u.binding_len {
        return 0;
    }
    let dlen = s.delta_len;
    if dlen == 0 {
        return 0;
    }

    // Grow shadow_map if slab grew
    let b_ptr = unsafe { u.bindings.add(binding_id as usize) };
    unsafe {
        if s.high_water > (*b_ptr).shadow_cap {
            let old = (*b_ptr).shadow_cap as usize;
            let new = (old * 2).max(s.high_water as usize);
            (*b_ptr).shadow_map = aligned_grow((*b_ptr).shadow_map, old, new);
            for i in old..new {
                *(*b_ptr).shadow_map.add(i) = NO_NODE;
            }
            (*b_ptr).shadow_cap = new as u32;
        }
    }

    let parent_node = unsafe { (*b_ptr).parent_node };
    let item_w = unsafe { (*b_ptr).item_w };
    let item_h = unsafe { (*b_ptr).item_h };
    let item_axis = unsafe { (*b_ptr).item_axis };

    if s.ring_overflow != 0 {
        // Burst fallback: single linear reconciliation pass over 0..high_water
        for slot in 0..s.high_water as usize {
            let alive = unsafe { *s.alive.add(slot) } != 0;
            let existing = unsafe { *(*b_ptr).shadow_map.add(slot) };
            if alive && existing == NO_NODE {
                let node = unsafe { u.alloc_node(parent_node, item_w, item_h, item_axis, 0.0, 0.0) };
                unsafe {
                    *u.flags.add(node as usize) |= FLAG_SLAB_BOUND;
                    *(*b_ptr).shadow_map.add(slot) = node;
                    (*b_ptr).push_order(node, u.order_pos);
                }
            } else if !alive && existing != NO_NODE {
                unsafe {
                    *(*b_ptr).shadow_map.add(slot) = NO_NODE;
                    (*b_ptr).remove_order(existing, u.order_pos);
                    u.detach_and_free(existing);
                }
            } else if alive && existing != NO_NODE {
                unsafe { u.mark_dirty_self(existing) };
            }
        }
    } else {
        // Fast path: drain packed 4-byte typed mutation ring
        let mut head = s.ring_head;
        let tail = s.ring_tail;
        while head != tail {
            let entry = unsafe { *s.mut_ring.add((head & MUT_RING_MASK) as usize) };
            head = head.wrapping_add(1);
            let op = entry & MUT_OP_MASK;
            let slot = (entry & MUT_SLOT_MASK) as usize;
            let existing = unsafe { *(*b_ptr).shadow_map.add(slot) };
            if op == MUT_OP_INSERT {
                if existing == NO_NODE {
                    let node = unsafe { u.alloc_node(parent_node, item_w, item_h, item_axis, 0.0, 0.0) };
                    unsafe {
                        *u.flags.add(node as usize) |= FLAG_SLAB_BOUND;
                        *(*b_ptr).shadow_map.add(slot) = node;
                        (*b_ptr).push_order(node, u.order_pos);
                    }
                } else {
                    unsafe { u.mark_dirty_up(existing) };
                }
            } else if op == MUT_OP_REMOVE {
                if existing != NO_NODE {
                    unsafe {
                        *(*b_ptr).shadow_map.add(slot) = NO_NODE;
                        (*b_ptr).remove_order(existing, u.order_pos);
                        u.detach_and_free(existing);
                    }
                }
            } else {
                // MUT_OP_UPDATE: geometry unchanged, preserve focus/hover, mark only this node
                if existing != NO_NODE {
                    unsafe { u.mark_dirty_self(existing) };
                }
            }
        }
    }

    s.clear_deltas_inner();
    dlen
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_slot_node(ui: *const NeoPtdiUi, binding_id: u32, slot: u32) -> u32 {
    let u = unsafe { &*ui };
    if binding_id >= u.binding_len {
        return NO_NODE;
    }
    let b = unsafe { &*u.bindings.add(binding_id as usize) };
    if slot >= b.shadow_cap {
        return NO_NODE;
    }
    unsafe { *b.shadow_map.add(slot as usize) }
}

/// Runs the 2-pass flat SoA layout strictly over dirty nodes identified by the
/// 2-level 64-bit hierarchical bitmask. Returns 0 on idle frames.
#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_layout(ui: *mut NeoPtdiUi) -> u32 {
    let u = unsafe { &mut *ui };
    u.dirty_draws = 0;
    if u.l0_words == 0 {
        return 0;
    }

    let mut any_dirty = false;
    for w0 in 0..u.l0_words as usize {
        if unsafe { *u.l0_mask.add(w0) } != 0 {
            any_dirty = true;
            break;
        }
    }
    if !any_dirty {
        return 0;
    }

    let mut dirty_n = 0usize;
    let mut counts = [0u32; 64];
    let mut max_d = 0usize;
    for w0 in 0..u.l0_words as usize {
        let mut m0 = unsafe { *u.l0_mask.add(w0) };
        if m0 == 0 {
            continue;
        }
        unsafe { *u.l0_mask.add(w0) = 0 };
        while m0 != 0 {
            let b0 = m0.trailing_zeros() as usize;
            let w1 = (w0 << 6) | b0;
            let mut m1 = unsafe { *u.l1_mask.add(w1) };
            unsafe { *u.l1_mask.add(w1) = 0 };
            while m1 != 0 {
                let b1 = m1.trailing_zeros() as usize;
                let node = ((w1 << 6) | b1) as u32;
                let d = unsafe { *u.depth.add(node as usize) } as usize;
                if d > max_d {
                    max_d = d;
                }
                counts[d] += 1;
                unsafe { *u.dirty_scratch.add(dirty_n) = node };
                dirty_n += 1;
                m1 &= m1 - 1;
            }
            m0 &= m0 - 1;
        }
    }

    if dirty_n == 0 {
        return 0;
    }

    let mut offsets = [0usize; 64];
    let mut acc = 0usize;
    for d in 0..=max_d {
        offsets[d] = acc;
        acc += counts[d] as usize;
    }
    for i in 0..dirty_n {
        let node = unsafe { *u.dirty_scratch.add(i) };
        let d = unsafe { *u.depth.add(node as usize) } as usize;
        let pos = offsets[d];
        offsets[d] = pos + 1;
        unsafe { *u.sorted_scratch.add(pos) = node };
    }

    // Pass 1 (Bottom-up)
    for i in (0..dirty_n).rev() {
        let node = unsafe { *u.sorted_scratch.add(i) };
        unsafe { u.pass1_size_node(node) };
    }

    // Pass 2 (Top-down)
    for i in 0..dirty_n {
        let node = unsafe { *u.sorted_scratch.add(i) };
        unsafe { u.pass2_place_children(node) };
    }

    dirty_n as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_rect_x(ui: *const NeoPtdiUi, node: u32) -> f32 {
    let u = unsafe { &*ui };
    if node >= u.node_count {
        return 0.0;
    }
    unsafe { *u.x.add(node as usize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_rect_y(ui: *const NeoPtdiUi, node: u32) -> f32 {
    let u = unsafe { &*ui };
    if node >= u.node_count {
        return 0.0;
    }
    unsafe { *u.y.add(node as usize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_rect_w(ui: *const NeoPtdiUi, node: u32) -> f32 {
    let u = unsafe { &*ui };
    if node >= u.node_count {
        return 0.0;
    }
    unsafe { *u.w.add(node as usize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_rect_h(ui: *const NeoPtdiUi, node: u32) -> f32 {
    let u = unsafe { &*ui };
    if node >= u.node_count {
        return 0.0;
    }
    unsafe { *u.h.add(node as usize) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_set_focus(ui: *mut NeoPtdiUi, node: u32) {
    let u = unsafe { &mut *ui };
    u.focused_node = node;
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_focused(ui: *const NeoPtdiUi) -> u32 {
    unsafe { (*ui).focused_node }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_dirty_draws(ui: *const NeoPtdiUi) -> u32 {
    unsafe { (*ui).dirty_draws }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_node_count(ui: *const NeoPtdiUi) -> u32 {
    unsafe { (*ui).node_count }
}

/// Hierarchical AABB pruning hit-test with O(1) direct indexing inside slab-bound lists.
/// Zero spatial grid memory, zero rebuild cost, zero recursion.
#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_hit_test(ui: *const NeoPtdiUi, px: f32, py: f32) -> u32 {
    let u = unsafe { &*ui };
    let root = u.root_node;
    if root == NO_NODE || root >= u.node_count {
        return NO_NODE;
    }
    if unsafe { (*u.flags.add(root as usize) & FLAG_LIVE) == 0 || !u.contains_point(root, px, py) } {
        return NO_NODE;
    }

    let mut cur = root;
    loop {
        let cu = cur as usize;
        // Fast path: O(1) direct division inside uniform slab-bound list containers
        let bid = unsafe { *u.binding_of.add(cu) };
        if bid != NO_NODE && bid < u.binding_len {
            let b = unsafe { &*u.bindings.add(bid as usize) };
            let axis = unsafe { *u.flags.add(cu) } & 1;
            let pad = unsafe { *u.pad.add(cu) };
            let gap = unsafe { *u.gap.add(cu) };
            let (local, stride) = if axis == AXIS_COL {
                (py - (unsafe { *u.y.add(cu) } + pad), b.item_h + gap)
            } else {
                (px - (unsafe { *u.x.add(cu) } + pad), b.item_w + gap)
            };
            if local >= 0.0 && stride > 0.0 {
                let idx = (local / stride) as u32;
                if idx < b.order_len {
                    let child = unsafe { *b.order.add(idx as usize) };
                    if unsafe { u.contains_point(child, px, py) } {
                        cur = child;
                        continue;
                    }
                }
            }
            return cur;
        }

        // General container: hierarchical AABB pruning across direct children
        let mut c = unsafe { *u.last_child.add(cu) };
        let mut next_hit = NO_NODE;
        while c != NO_NODE {
            if unsafe { (*u.flags.add(c as usize) & FLAG_LIVE) != 0 && u.contains_point(c, px, py) } {
                next_hit = c;
                break;
            }
            c = unsafe { *u.prev_sibling.add(c as usize) };
        }
        if next_hit == NO_NODE {
            return cur;
        }
        cur = next_hit;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_animate(
    ui: *mut NeoPtdiUi,
    node: u32,
    start: f32,
    target: f32,
    t_start: f32,
    duration: f32,
) {
    let u = unsafe { &mut *ui };
    if node >= u.node_count {
        return;
    }
    let inv = if duration > 0.0 { 1.0 / duration } else { 0.0 };
    unsafe {
        *u.anims.add(node as usize) = PtdiAnimParam {
            start,
            target,
            t_start,
            inv_duration: inv,
        };
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_eval_anim(ui: *const NeoPtdiUi, node: u32, now: f32) -> f32 {
    let u = unsafe { &*ui };
    if node >= u.node_count {
        return 0.0;
    }
    let a = unsafe { *u.anims.add(node as usize) };
    if a.inv_duration == 0.0 {
        return a.target;
    }
    let t = ((now - a.t_start) * a.inv_duration).clamp(0.0, 1.0);
    let inv_t = 1.0 - t;
    let eased = 1.0 - inv_t * inv_t * inv_t;
    a.start + (a.target - a.start) * eased
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_ptdi_drop(ui: *mut NeoPtdiUi) {
    if ui.is_null() {
        return;
    }
    let u = unsafe { Box::from_raw(ui) };
    let cap = u.cap as usize;
    unsafe {
        for i in 0..u.binding_len as usize {
            let b = &*u.bindings.add(i);
            aligned_dealloc(b.shadow_map, b.shadow_cap as usize);
            aligned_dealloc(b.order, b.order_cap as usize);
        }
        aligned_dealloc(u.bindings, u.binding_cap as usize);
        aligned_dealloc(u.l0_mask, u.l0_words as usize);
        aligned_dealloc(u.l1_mask, u.l1_words as usize);
        aligned_dealloc(u.x, cap);
        aligned_dealloc(u.y, cap);
        aligned_dealloc(u.w, cap);
        aligned_dealloc(u.h, cap);
        aligned_dealloc(u.pref_w, cap);
        aligned_dealloc(u.pref_h, cap);
        aligned_dealloc(u.pad, cap);
        aligned_dealloc(u.gap, cap);
        aligned_dealloc(u.text_chars, cap);
        aligned_dealloc(u.text_char_w, cap);
        aligned_dealloc(u.text_line_h, cap);
        aligned_dealloc(u.parent, cap);
        aligned_dealloc(u.first_child, cap);
        aligned_dealloc(u.last_child, cap);
        aligned_dealloc(u.next_sibling, cap);
        aligned_dealloc(u.prev_sibling, cap);
        aligned_dealloc(u.flags, cap);
        aligned_dealloc(u.depth, cap);
        aligned_dealloc(u.binding_of, cap);
        aligned_dealloc(u.order_pos, cap);
        aligned_dealloc(u.dirty_scratch, cap);
        aligned_dealloc(u.sorted_scratch, cap);
        aligned_dealloc(u.draw_ring, cap);
        aligned_dealloc(u.anims, cap);
        aligned_dealloc(u.free_next, cap);
    }
}
