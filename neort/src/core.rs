//! Runtime support library for Neolang Core v1 (`runtime.rs`).
//!
//! Houses runtime backing operations for `Vec[T]`, `Map[K, V]`, `Region`,
//! 64B-aligned SIMD-padded `Table[T]`, work-stealing `ThreadPool`, `Task[T]`,
//! `Atomic[T]`, `RingBuffer[T]`, `TripleBuffer[T]`, `Profiler`, formatted `print`/`write`/`debug`, and math intrinsics.
//!
//! Safety: all raw memory management is quarantined strictly inside this module.

#![allow(unsafe_code)]

use std::alloc::{Layout, alloc, alloc_zeroed, dealloc};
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

const DANGLING_VEC_PTR: *mut u8 = 16 as *mut u8;

#[inline(always)]
fn vec_elem_layout(elem_meta: u64) -> (usize, usize) {
    let shift = (elem_meta >> 56) as u32;
    let align = if shift == 0 { 16usize } else { (1usize << shift).max(16) };
    let esz = (elem_meta & 0x00FF_FFFF_FFFF_FFFF) as usize;
    (esz, align)
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_new(out: *mut NeoVec) {
    unsafe {
        (*out).ptr = DANGLING_VEC_PTR;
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
unsafe fn alloc_checked(bytes: usize, align: usize) -> *mut u8 {
    let layout = layout_checked(bytes, align);
    let ptr = unsafe { alloc(layout) };
    if ptr.is_null() {
        std::alloc::handle_alloc_error(layout);
    }
    ptr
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
        let (raw_esz, align) = vec_elem_layout(elem_size);
        let esz = raw_esz.max(1);
        let Some(new_bytes) = (cap as usize).checked_mul(esz) else {
            eprintln!("neoc runtime abort: Vec byte-size overflow");
            std::process::abort();
        };
        let new_layout = layout_checked(new_bytes, align);
        let new_ptr = if v.cap > 0 {
            let old_layout = Layout::from_size_align_unchecked(v.cap as usize * esz, align);
            let p = std::alloc::realloc(v.ptr, old_layout, new_layout.size());
            if p.is_null() {
                std::alloc::handle_alloc_error(new_layout);
            }
            p
        } else {
            let p = alloc(new_layout);
            if p.is_null() {
                std::alloc::handle_alloc_error(new_layout);
            }
            p
        };
        v.ptr = new_ptr;
        v.cap = cap;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_push(v: *mut NeoVec, elem_size: u64, elem_ptr: *const u8) {
    unsafe {
        let (esz, _) = vec_elem_layout(elem_size);
        let (len, cap, old_ptr) = {
            let rv = &*v;
            (rv.len, rv.cap, rv.ptr as usize)
        };
        let src_addr = elem_ptr as usize;
        let alias_off = if cap > 0
            && src_addr >= old_ptr
            && src_addr < old_ptr.saturating_add((cap as usize).saturating_mul(esz))
        {
            Some(src_addr - old_ptr)
        } else {
            None
        };
        if len == cap {
            let Some(next) = (if cap == 0 { Some(8) } else { cap.checked_mul(2) }) else {
                eprintln!("neoc runtime abort: Vec capacity overflow");
                std::process::abort();
            };
            rt_vec_reserve(v, elem_size, next);
        }
        let rv = &mut *v;
        if esz > 0 {
            let dst = rv.ptr.add(rv.len as usize * esz);
            if let Some(off) = alias_off {
                std::ptr::copy(rv.ptr.add(off), dst, esz);
            } else {
                std::ptr::copy_nonoverlapping(elem_ptr, dst, esz);
            }
        }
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
        let (esz, _) = vec_elem_layout(elem_size);
        let src = rv.ptr.add(rv.len as usize * esz);
        std::ptr::copy_nonoverlapping(src, out_ptr, esz);
        1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_insert(v: *mut NeoVec, elem_size: u64, idx: u64, elem_ptr: *const u8) {
    unsafe {
        let (esz, _) = vec_elem_layout(elem_size);
        let (len, cap, old_ptr) = {
            let rv = &*v;
            (rv.len, rv.cap, rv.ptr as usize)
        };
        if idx > len {
            rt_trap_bounds();
        }
        let src_addr = elem_ptr as usize;
        let alias_off = if cap > 0
            && src_addr >= old_ptr
            && src_addr < old_ptr.saturating_add((cap as usize).saturating_mul(esz))
        {
            Some(src_addr - old_ptr)
        } else {
            None
        };
        if len == cap {
            let Some(next) = (if cap == 0 { Some(8) } else { cap.checked_mul(2) }) else {
                eprintln!("neoc runtime abort: Vec capacity overflow");
                std::process::abort();
            };
            rt_vec_reserve(v, elem_size, next);
        }
        let rv = &mut *v;
        if esz > 0 {
            let pos = idx as usize;
            let cur_len = rv.len as usize;
            let dst = rv.ptr.add(pos * esz);
            if pos < cur_len {
                std::ptr::copy(dst, dst.add(esz), (cur_len - pos) * esz);
            }
            if let Some(off) = alias_off {
                let src_off = if pos < cur_len && off >= pos * esz && off < cur_len * esz {
                    off + esz
                } else {
                    off
                };
                std::ptr::copy(rv.ptr.add(src_off), dst, esz);
            } else {
                std::ptr::copy_nonoverlapping(elem_ptr, dst, esz);
            }
        }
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
        let (esz, _) = vec_elem_layout(elem_size);
        let pos = idx as usize;
        let src = rv.ptr.add(pos * esz);
        if !out_ptr.is_null() {
            std::ptr::copy_nonoverlapping(src, out_ptr, esz);
        }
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
        let (esz, _) = vec_elem_layout(elem_size);
        let (old_len, old_cap, old_ptr) = {
            let rv = &*v;
            (rv.len, rv.cap, rv.ptr as usize)
        };
        if new_len > old_len {
            let src_addr = val_ptr as usize;
            let alias_off = if old_cap > 0
                && src_addr >= old_ptr
                && src_addr < old_ptr.saturating_add((old_cap as usize).saturating_mul(esz))
            {
                Some(src_addr - old_ptr)
            } else {
                None
            };
            rt_vec_reserve(v, elem_size, new_len);
            let rv = &mut *v;
            let add = (new_len - old_len) as usize;
            if esz == 1 {
                let b = match alias_off {
                    Some(off) => *rv.ptr.add(off),
                    None => *val_ptr,
                };
                std::ptr::write_bytes(rv.ptr.add(old_len as usize), b, add);
            } else if esz > 0 {
                let src = match alias_off {
                    Some(off) => rv.ptr.add(off) as *const u8,
                    None => val_ptr,
                };
                for i in 0..add {
                    let dst = rv.ptr.add((old_len as usize + i) * esz);
                    if alias_off.is_some() {
                        std::ptr::copy(src, dst, esz);
                    } else {
                        std::ptr::copy_nonoverlapping(src, dst, esz);
                    }
                }
            }
        }
        (*v).len = new_len;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_extend(v: *mut NeoVec, elem_size: u64, src_ptr: *const u8, src_len: u64) {
    unsafe {
        if src_len == 0 {
            return;
        }
        let (esz, _) = vec_elem_layout(elem_size);
        let old_len = (*v).len;
        let Some(new_len) = old_len.checked_add(src_len) else {
            eprintln!("neoc runtime abort: Vec length overflow");
            std::process::abort();
        };
        let old_ptr = (*v).ptr as usize;
        let old_cap_bytes = ((*v).cap as usize).saturating_mul(esz);
        let src_addr = src_ptr as usize;
        let alias_off = if (*v).cap > 0
            && src_addr >= old_ptr
            && src_addr < old_ptr.saturating_add(old_cap_bytes)
        {
            Some(src_addr - old_ptr)
        } else {
            None
        };
        rt_vec_reserve(v, elem_size, new_len);
        let rv = &mut *v;
        if esz > 0 {
            let dst = rv.ptr.add(old_len as usize * esz);
            let bytes = src_len as usize * esz;
            if let Some(off) = alias_off {
                std::ptr::copy(rv.ptr.add(off), dst, bytes);
            } else {
                std::ptr::copy_nonoverlapping(src_ptr, dst, bytes);
            }
        }
        rv.len = new_len;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_clone_copy(dst: *mut NeoVec, src: *const NeoVec, elem_size: u64) {
    unsafe {
        let (raw_esz, align) = vec_elem_layout(elem_size);
        let s = &*src;
        let d = &mut *dst;
        if s.len == 0 {
            d.ptr = align as *mut u8;
            d.len = 0;
            d.cap = 0;
            return;
        }
        let Some(cap) = s.len.max(8).checked_next_power_of_two() else {
            eprintln!("neoc runtime abort: Vec capacity overflow");
            std::process::abort();
        };
        let esz = raw_esz.max(1);
        let Some(alloc_bytes) = (cap as usize).checked_mul(esz) else {
            eprintln!("neoc runtime abort: Vec byte-size overflow");
            std::process::abort();
        };
        let ptr = alloc_checked(alloc_bytes, align);
        std::ptr::copy_nonoverlapping(s.ptr, ptr, s.len as usize * esz);
        d.ptr = ptr;
        d.len = s.len;
        d.cap = cap;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_append(dst: *mut NeoVec, src: *const NeoVec, elem_size: u64) {
    unsafe {
        let s_len = (*src).len;
        if s_len == 0 {
            return;
        }
        let d_len = (*dst).len;
        let Some(new_len) = d_len.checked_add(s_len) else {
            eprintln!("neoc runtime abort: Vec length overflow");
            std::process::abort();
        };
        let (esz, _) = vec_elem_layout(elem_size);
        let same = dst as *const NeoVec == src;
        let (s_ptr_before, d_ptr_before, d_cap_before) = ((*src).ptr as usize, (*dst).ptr as usize, (*dst).cap);
        let alias_off = if !same
            && d_cap_before > 0
            && s_ptr_before >= d_ptr_before
            && s_ptr_before < d_ptr_before.saturating_add((d_cap_before as usize).saturating_mul(esz))
        {
            Some(s_ptr_before - d_ptr_before)
        } else {
            None
        };
        rt_vec_reserve(dst, elem_size, new_len);
        let d_ptr = (*dst).ptr;
        if esz > 0 {
            let bytes = s_len as usize * esz;
            let dst_write = d_ptr.add(d_len as usize * esz);
            if same {
                std::ptr::copy(d_ptr, dst_write, bytes);
            } else if let Some(off) = alias_off {
                std::ptr::copy(d_ptr.add(off), dst_write, bytes);
            } else {
                std::ptr::copy_nonoverlapping((*src).ptr, dst_write, bytes);
            }
        }
        (*dst).len = new_len;
    }
}

#[inline(always)]
unsafe fn cmp_less<const KIND: u8>(a: *const u8, b: *const u8, cmp: *const u8) -> bool {
    unsafe {
        use std::mem::transmute as tr;
        match KIND {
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

unsafe fn introsort_by<const KIND: u8>(base: *mut u8, len: usize, esz: usize, cmp: *const u8) {
    unsafe {
        use std::ptr::swap_nonoverlapping as swap;
        let mut stack = [(0usize, 0usize, 0u32); 64];
        let (mut sp, mut lo, mut hi) = (0usize, 0usize, len);
        let mut depth = 2 * (usize::BITS - len.leading_zeros());

        loop {
            let n = hi - lo;
            if n <= 16 {
                for i in (lo + 1)..hi {
                    let mut j = i;
                    while j > lo && cmp_less::<KIND>(base.add(j * esz), base.add((j - 1) * esz), cmp) {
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
                        if c + 1 < end && cmp_less::<KIND>(p.add(c * esz), p.add((c + 1) * esz), cmp) {
                            c += 1;
                        }
                        if !cmp_less::<KIND>(p.add(root * esz), p.add(c * esz), cmp) {
                            break;
                        }
                        swap(p.add(root * esz), p.add(c * esz), esz);
                        root = c;
                    }
                }
            } else {
                let (mid, last) = (lo + n / 2, hi - 1);
                let (p_lo, p_mid, pivot) = (base.add(lo * esz), base.add(mid * esz), base.add(last * esz));
                if cmp_less::<KIND>(p_mid, p_lo, cmp) { swap(p_lo, p_mid, esz); }
                if cmp_less::<KIND>(pivot, p_lo, cmp) { swap(p_lo, pivot, esz); }
                if cmp_less::<KIND>(p_mid, pivot, cmp) { swap(p_mid, pivot, esz); }
                let (mut i, mut j) = (lo, last);
                loop {
                    while i < j && cmp_less::<KIND>(base.add(i * esz), pivot, cmp) { i += 1; }
                    while i < j && cmp_less::<KIND>(pivot, base.add((j - 1) * esz), cmp) { j -= 1; }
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
pub extern "C" fn rt_vec_sort_by(v: *mut NeoVec, elem_size: u64, cmp: *const u8, scalar_kind: u8) {
    if v.is_null() || cmp.is_null() { return; }
    unsafe {
        let rv = &mut *v;
        let (base, len, esz) = (rv.ptr, rv.len as usize, elem_size as usize);
        if len <= 1 || esz == 0 || base.is_null() { return; }
        match scalar_kind {
            1 => introsort_by::<1>(base, len, esz, cmp),
            2 => introsort_by::<2>(base, len, esz, cmp),
            3 => introsort_by::<3>(base, len, esz, cmp),
            4 => introsort_by::<4>(base, len, esz, cmp),
            5 => introsort_by::<5>(base, len, esz, cmp),
            6 => introsort_by::<6>(base, len, esz, cmp),
            _ => introsort_by::<0>(base, len, esz, cmp),
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_sort(v: *mut NeoVec, _elem_size: u64, prim_kind: u8) {
    if v.is_null() { return; }
    unsafe {
        let rv = &mut *v;
        let len = rv.len as usize;
        if len <= 1 || rv.ptr.is_null() { return; }
        match prim_kind {
            1 => std::slice::from_raw_parts_mut(rv.ptr as *mut i8, len).sort_unstable(),
            2 => std::slice::from_raw_parts_mut(rv.ptr as *mut i16, len).sort_unstable(),
            3 => std::slice::from_raw_parts_mut(rv.ptr as *mut i32, len).sort_unstable(),
            4 => std::slice::from_raw_parts_mut(rv.ptr as *mut i64, len).sort_unstable(),
            5 => std::slice::from_raw_parts_mut(rv.ptr, len).sort_unstable(),
            6 => std::slice::from_raw_parts_mut(rv.ptr as *mut u16, len).sort_unstable(),
            7 => std::slice::from_raw_parts_mut(rv.ptr as *mut u32, len).sort_unstable(),
            8 => std::slice::from_raw_parts_mut(rv.ptr as *mut u64, len).sort_unstable(),
            9 => std::slice::from_raw_parts_mut(rv.ptr as *mut f32, len)
                .sort_unstable_by(f32::total_cmp),
            10 => std::slice::from_raw_parts_mut(rv.ptr as *mut f64, len)
                .sort_unstable_by(f64::total_cmp),
            _ => {}
        }
    }
}

unsafe fn permute_in_place<K>(base: *mut u8, esz: usize, pairs: &mut [(K, usize)]) {
    unsafe {
        use std::ptr::copy_nonoverlapping as copy;
        let mut stack_tmp = [0u8; 128];
        let mut heap_tmp = Vec::new();
        let tmp = if esz <= stack_tmp.len() {
            stack_tmp.as_mut_ptr()
        } else {
            heap_tmp.resize(esz, 0);
            heap_tmp.as_mut_ptr()
        };
        for i in 0..pairs.len() {
            if pairs[i].1 == i || pairs[i].1 == usize::MAX {
                continue;
            }
            copy(base.add(i * esz), tmp, esz);
            let mut cur = i;
            loop {
                let next = pairs[cur].1;
                pairs[cur].1 = usize::MAX;
                if next == i {
                    copy(tmp, base.add(cur * esz), esz);
                    break;
                }
                copy(base.add(next * esz), base.add(cur * esz), esz);
                cur = next;
            }
        }
    }
}

unsafe fn collect_keys<K>(
    base: *const u8,
    len: usize,
    esz: usize,
    key_fn: *const u8,
    elem_sk: u8,
) -> Vec<(K, usize)> {
    unsafe {
        use std::mem::transmute as tr;
        let mut out = Vec::with_capacity(len);
        match elem_sk {
            1 => {
                let f = tr::<_, extern "C" fn(u8) -> K>(key_fn);
                for i in 0..len { out.push((f(*base.add(i * esz)), i)); }
            }
            2 => {
                let f = tr::<_, extern "C" fn(u16) -> K>(key_fn);
                for i in 0..len { out.push((f(*(base.add(i * esz) as *const u16)), i)); }
            }
            3 => {
                let f = tr::<_, extern "C" fn(u32) -> K>(key_fn);
                for i in 0..len { out.push((f(*(base.add(i * esz) as *const u32)), i)); }
            }
            4 => {
                let f = tr::<_, extern "C" fn(u64) -> K>(key_fn);
                for i in 0..len { out.push((f(*(base.add(i * esz) as *const u64)), i)); }
            }
            5 => {
                let f = tr::<_, extern "C" fn(f32) -> K>(key_fn);
                for i in 0..len { out.push((f(*(base.add(i * esz) as *const f32)), i)); }
            }
            6 => {
                let f = tr::<_, extern "C" fn(f64) -> K>(key_fn);
                for i in 0..len { out.push((f(*(base.add(i * esz) as *const f64)), i)); }
            }
            _ => {
                let f = tr::<_, extern "C" fn(*const u8) -> K>(key_fn);
                for i in 0..len { out.push((f(base.add(i * esz)), i)); }
            }
        }
        out
    }
}

unsafe fn sort_by_ord_key<K: Ord>(
    base: *mut u8,
    len: usize,
    esz: usize,
    key_fn: *const u8,
    elem_sk: u8,
) {
    unsafe {
        let mut pairs: Vec<(K, usize)> = collect_keys(base, len, esz, key_fn, elem_sk);
        pairs.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        permute_in_place(base, esz, &mut pairs);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_sort_by_key(
    v: *mut NeoVec,
    elem_size: u64,
    key_fn: *const u8,
    elem_sk: u8,
    key_pk: u8,
) {
    if v.is_null() || key_fn.is_null() { return; }
    unsafe {
        let rv = &mut *v;
        let (base, len, esz) = (rv.ptr, rv.len as usize, elem_size as usize);
        if len <= 1 || esz == 0 || base.is_null() { return; }
        match key_pk {
            1 => sort_by_ord_key::<i8>(base, len, esz, key_fn, elem_sk),
            2 => sort_by_ord_key::<i16>(base, len, esz, key_fn, elem_sk),
            3 => sort_by_ord_key::<i32>(base, len, esz, key_fn, elem_sk),
            4 => sort_by_ord_key::<i64>(base, len, esz, key_fn, elem_sk),
            5 => sort_by_ord_key::<u8>(base, len, esz, key_fn, elem_sk),
            6 => sort_by_ord_key::<u16>(base, len, esz, key_fn, elem_sk),
            7 => sort_by_ord_key::<u32>(base, len, esz, key_fn, elem_sk),
            8 => sort_by_ord_key::<u64>(base, len, esz, key_fn, elem_sk),
            9 => {
                let mut pairs: Vec<(f32, usize)> = collect_keys(base, len, esz, key_fn, elem_sk);
                pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                permute_in_place(base, esz, &mut pairs);
            }
            10 => {
                let mut pairs: Vec<(f64, usize)> = collect_keys(base, len, esz, key_fn, elem_sk);
                pairs.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
                permute_in_place(base, esz, &mut pairs);
            }
            _ => {}
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_vec_drop(v: *mut NeoVec, elem_size: u64) {
    unsafe {
        let (raw_esz, align) = vec_elem_layout(elem_size);
        let rv = &mut *v;
        if rv.cap > 0 && !rv.ptr.is_null() {
            let esz = raw_esz.max(1);
            let layout = Layout::from_size_align(rv.cap as usize * esz, align).unwrap();
            dealloc(rv.ptr, layout);
        }
        rv.ptr = align as *mut u8;
        rv.len = 0;
        rv.cap = 0;
    }
}

// ---------------------------------------------------------------------------
// 2. Map[K, V] (Compact-Index + Dense SoA hash map; supports POD & String keys/values)
// ---------------------------------------------------------------------------

const MAP_FLAG_KEY_STRING: u64 = 1;
const MAP_FLAG_VAL_STRING: u64 = 2;

const CTRL_EMPTY: u8 = 0x00;
const CTRL_DELETED: u8 = 0x01;

#[inline]
fn map_hash_bytes(bytes: &[u8]) -> u64 {
    const K: u64 = 0x517c_c1b7_2722_0a95;
    let mut rem = bytes.len();
    let mut h: u64 = (rem as u64).wrapping_mul(K);
    if rem == 0 {
        return h;
    }
    let mut p = bytes.as_ptr();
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

#[inline]
fn map_h2(hash: u64) -> u8 {
    0x80 | ((hash >> 57) as u8 & 0x7F)
}

#[inline]
unsafe fn map_key_slice<'a>(key_ptr: *const u8, key_size: usize, key_is_string: bool) -> &'a [u8] {
    unsafe {
        if key_is_string {
            // Both `str` ({ ptr, len }) and `String`/`NeoVec` ({ ptr, len, cap }) have ptr@0, len@8.
            let p = std::ptr::read_unaligned(key_ptr as *const *const u8);
            let len = std::ptr::read_unaligned(key_ptr.add(8) as *const u64) as usize;
            if len == 0 || p.is_null() {
                &[]
            } else {
                std::slice::from_raw_parts(p, len)
            }
        } else {
            std::slice::from_raw_parts(key_ptr, key_size)
        }
    }
}

struct NeoMapImpl {
    key_size: usize,
    val_size: usize,
    key_is_string: bool,
    val_is_string: bool,
    // Open-addressed hash index (power-of-two capacity when non-empty):
    ctrl: Vec<u8>,
    slots: Vec<u32>,
    tombstones: usize,
    len: usize,
    // Dense SoA key storage:
    keys: Vec<u8>,               // used when !key_is_string (len * key_size)
    str_arena: Vec<u8>,          // used when key_is_string
    str_spans: Vec<(u32, u32)>,  // used when key_is_string (offset, len) per dense entry
    str_dead_bytes: usize,       // dead bytes in str_arena from removed string keys
    // Dense SoA value storage (len * val_size):
    vals: Vec<u8>,
}

impl NeoMapImpl {
    #[inline]
    fn dense_key_bytes(&self, dense_idx: usize) -> &[u8] {
        if self.key_is_string {
            let (off, len) = self.str_spans[dense_idx];
            &self.str_arena[off as usize..(off as usize + len as usize)]
        } else {
            let start = dense_idx * self.key_size;
            &self.keys[start..start + self.key_size]
        }
    }

    fn find_bucket(&self, key: &[u8], hash: u64) -> Option<usize> {
        let cap = self.ctrl.len();
        if cap == 0 {
            return None;
        }
        let mask = cap - 1;
        let tag = map_h2(hash);
        let mut idx = (hash as usize) & mask;
        let mut step = 1usize;
        loop {
            let c = self.ctrl[idx];
            if c == CTRL_EMPTY {
                return None;
            }
            if c == tag {
                let dense = self.slots[idx] as usize;
                if self.dense_key_bytes(dense) == key {
                    return Some(idx);
                }
            }
            idx = (idx + step) & mask;
            step += 1;
        }
    }

    fn rehash(&mut self, new_cap: usize) {
        let new_cap = new_cap.max(16).next_power_of_two();
        let mask = new_cap - 1;
        let mut new_ctrl = vec![CTRL_EMPTY; new_cap];
        let mut new_slots = vec![0u32; new_cap];
        for dense in 0..self.len {
            let kb = self.dense_key_bytes(dense);
            let h = map_hash_bytes(kb);
            let tag = map_h2(h);
            let mut idx = (h as usize) & mask;
            let mut step = 1usize;
            while new_ctrl[idx] != CTRL_EMPTY {
                idx = (idx + step) & mask;
                step += 1;
            }
            new_ctrl[idx] = tag;
            new_slots[idx] = dense as u32;
        }
        self.ctrl = new_ctrl;
        self.slots = new_slots;
        self.tombstones = 0;
    }

    fn compact_str_arena(&mut self) {
        let live_bytes = self.str_arena.len().saturating_sub(self.str_dead_bytes);
        let mut new_arena = Vec::with_capacity(live_bytes);
        for span in &mut self.str_spans {
            let (off, len) = *span;
            let Ok(new_off) = u32::try_from(new_arena.len()) else {
                eprintln!("neoc runtime abort: Map string arena overflow");
                std::process::abort();
            };
            new_arena.extend_from_slice(&self.str_arena[off as usize..off as usize + len as usize]);
            *span = (new_off, len);
        }
        self.str_arena = new_arena;
        self.str_dead_bytes = 0;
    }
}

impl Drop for NeoMapImpl {
    fn drop(&mut self) {
        if self.val_is_string {
            for dense in 0..self.len {
                let off = dense * self.val_size;
                unsafe {
                    let mut nv =
                        std::ptr::read_unaligned(self.vals.as_ptr().add(off) as *const NeoVec);
                    rt_vec_drop(&mut nv, 1);
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_new(key_size: u64, val_size: u64, flags: u64) -> *mut u8 {
    let m = Box::new(NeoMapImpl {
        key_size: (key_size as usize).max(1),
        val_size: (val_size as usize).max(1),
        key_is_string: (flags & MAP_FLAG_KEY_STRING) != 0,
        val_is_string: (flags & MAP_FLAG_VAL_STRING) != 0,
        ctrl: Vec::new(),
        slots: Vec::new(),
        tombstones: 0,
        len: 0,
        keys: Vec::new(),
        str_arena: Vec::new(),
        str_spans: Vec::new(),
        str_dead_bytes: 0,
        vals: Vec::new(),
    });
    Box::into_raw(m) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_insert(map: *mut u8, key_ptr: *const u8, val_ptr: *const u8) {
    unsafe {
        let m = &mut *(map as *mut NeoMapImpl);
        let key = map_key_slice(key_ptr, m.key_size, m.key_is_string);
        let hash = map_hash_bytes(key);
        let tag = map_h2(hash);
        if m.ctrl.is_empty() {
            m.rehash(16);
        }
        let cap = m.ctrl.len();
        let mask = cap - 1;
        let mut idx = (hash as usize) & mask;
        let mut step = 1usize;
        let mut insert_idx = usize::MAX;
        loop {
            let c = m.ctrl[idx];
            if c == CTRL_EMPTY {
                if insert_idx == usize::MAX {
                    insert_idx = idx;
                }
                break;
            }
            if c == CTRL_DELETED {
                if insert_idx == usize::MAX {
                    insert_idx = idx;
                }
            } else if c == tag {
                let dense = m.slots[idx] as usize;
                if m.dense_key_bytes(dense) == key {
                    let voff = dense * m.val_size;
                    if m.val_is_string {
                        let mut nv =
                            std::ptr::read_unaligned(m.vals.as_ptr().add(voff) as *const NeoVec);
                        rt_vec_drop(&mut nv, 1);
                    }
                    std::ptr::copy_nonoverlapping(val_ptr, m.vals.as_mut_ptr().add(voff), m.val_size);
                    return;
                }
            }
            idx = (idx + step) & mask;
            step += 1;
        }

        if m.ctrl[insert_idx] == CTRL_EMPTY && (m.len + m.tombstones + 1) * 8 >= cap * 7 {
            let target = if (m.len + 1) * 2 > cap { cap * 2 } else { cap };
            m.rehash(target);
            let new_mask = m.ctrl.len() - 1;
            let mut nidx = (hash as usize) & new_mask;
            let mut nstep = 1usize;
            while m.ctrl[nidx] != CTRL_EMPTY {
                nidx = (nidx + nstep) & new_mask;
                nstep += 1;
            }
            insert_idx = nidx;
        } else if m.ctrl[insert_idx] == CTRL_DELETED {
            m.tombstones -= 1;
        }

        let Ok(dense_u32) = u32::try_from(m.len) else {
            eprintln!("neoc runtime abort: Map entry count overflow");
            std::process::abort();
        };
        if m.key_is_string {
            let Ok(off) = u32::try_from(m.str_arena.len()) else {
                eprintln!("neoc runtime abort: Map string arena overflow");
                std::process::abort();
            };
            let Ok(klen) = u32::try_from(key.len()) else {
                eprintln!("neoc runtime abort: Map string key length overflow");
                std::process::abort();
            };
            if off.checked_add(klen).is_none() {
                eprintln!("neoc runtime abort: Map string arena overflow");
                std::process::abort();
            }
            m.str_arena.extend_from_slice(key);
            m.str_spans.push((off, klen));
        } else {
            m.keys.extend_from_slice(key);
        }
        let vbytes = std::slice::from_raw_parts(val_ptr, m.val_size);
        m.vals.extend_from_slice(vbytes);
        m.ctrl[insert_idx] = tag;
        m.slots[insert_idx] = dense_u32;
        m.len += 1;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_get(map: *mut u8, key_ptr: *const u8, out_val: *mut u8) -> u8 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        let key = map_key_slice(key_ptr, m.key_size, m.key_is_string);
        let hash = map_hash_bytes(key);
        if let Some(bucket) = m.find_bucket(key, hash) {
            let dense = m.slots[bucket] as usize;
            let voff = dense * m.val_size;
            if m.val_is_string {
                // Return borrowed `str` ({ ptr, len }, 16 bytes) pointing into the owned NeoVec.
                let nv = std::ptr::read_unaligned(m.vals.as_ptr().add(voff) as *const NeoVec);
                std::ptr::write_unaligned(out_val as *mut *const u8, nv.ptr as *const u8);
                std::ptr::write_unaligned(out_val.add(8) as *mut u64, nv.len);
            } else {
                std::ptr::copy_nonoverlapping(m.vals.as_ptr().add(voff), out_val, m.val_size);
            }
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
        let key = map_key_slice(key_ptr, m.key_size, m.key_is_string);
        let hash = map_hash_bytes(key);
        m.find_bucket(key, hash).is_some() as u8
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_remove(map: *mut u8, key_ptr: *const u8) -> u8 {
    unsafe {
        let m = &mut *(map as *mut NeoMapImpl);
        let key = map_key_slice(key_ptr, m.key_size, m.key_is_string);
        let hash = map_hash_bytes(key);
        let Some(bucket) = m.find_bucket(key, hash) else {
            return 0;
        };
        let dense = m.slots[bucket] as usize;
        let last = m.len - 1;
        let removed_str_len = if m.key_is_string {
            m.str_spans[dense].1 as usize
        } else {
            0
        };
        m.ctrl[bucket] = CTRL_DELETED;
        m.tombstones += 1;

        if m.val_is_string {
            let mut nv = std::ptr::read_unaligned(
                m.vals.as_ptr().add(dense * m.val_size) as *const NeoVec,
            );
            rt_vec_drop(&mut nv, 1);
        }

        if dense != last {
            // Update hash index bucket for the moved `last` dense entry.
            let last_hash = map_hash_bytes(m.dense_key_bytes(last));
            if let Some(last_bucket) = m.find_bucket(m.dense_key_bytes(last), last_hash) {
                m.slots[last_bucket] = dense as u32;
            }
            if m.key_is_string {
                m.str_spans[dense] = m.str_spans[last];
            } else {
                let dst = dense * m.key_size;
                let src = last * m.key_size;
                std::ptr::copy_nonoverlapping(
                    m.keys.as_ptr().add(src),
                    m.keys.as_mut_ptr().add(dst),
                    m.key_size,
                );
            }
            let vdst = dense * m.val_size;
            let vsrc = last * m.val_size;
            std::ptr::copy_nonoverlapping(
                m.vals.as_ptr().add(vsrc),
                m.vals.as_mut_ptr().add(vdst),
                m.val_size,
            );
        }

        m.len -= 1;
        if m.key_is_string {
            m.str_spans.pop();
            if m.len == 0 {
                m.str_arena.clear();
                m.str_dead_bytes = 0;
            } else {
                m.str_dead_bytes += removed_str_len;
                if m.str_dead_bytes > m.str_arena.len() / 2 && m.str_arena.len() > 4096 {
                    m.compact_str_arena();
                }
            }
        } else {
            m.keys.truncate(m.len * m.key_size);
        }
        m.vals.truncate(m.len * m.val_size);
        1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_len(map: *mut u8) -> u64 {
    unsafe {
        let m = &*(map as *const NeoMapImpl);
        m.len as u64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_map_clone(map: *const u8) -> *mut u8 {
    if map.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        let src = &*(map as *const NeoMapImpl);
        let vals = if src.val_is_string {
            let mut v: Vec<u8> = vec![0u8; src.vals.len()];
            for dense in 0..src.len {
                let off = dense * src.val_size;
                let s_nv = std::ptr::read_unaligned(src.vals.as_ptr().add(off) as *const NeoVec);
                let mut d_nv = NeoVec {
                    ptr: DANGLING_VEC_PTR,
                    len: 0,
                    cap: 0,
                };
                rt_vec_clone_copy(&mut d_nv, &s_nv, 1);
                std::ptr::write_unaligned(v.as_mut_ptr().add(off) as *mut NeoVec, d_nv);
            }
            v
        } else {
            src.vals.clone()
        };
        let cloned = Box::new(NeoMapImpl {
            key_size: src.key_size,
            val_size: src.val_size,
            key_is_string: src.key_is_string,
            val_is_string: src.val_is_string,
            ctrl: src.ctrl.clone(),
            slots: src.slots.clone(),
            tombstones: src.tombstones,
            len: src.len,
            keys: src.keys.clone(),
            str_arena: src.str_arena.clone(),
            str_spans: src.str_spans.clone(),
            str_dead_bytes: src.str_dead_bytes,
            vals,
        });
        Box::into_raw(cloned) as *mut u8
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

#[repr(C)]
struct NeoRegion {
    buf: *mut u8,
    cap: usize,
    offset: usize,
    spill: *mut NeoRegion,
    current: *mut NeoRegion,
    chunk_idx: u32,
    next_chunk_idx: u32,
    is_stack: bool,
}

const _: () = assert!(std::mem::size_of::<NeoRegion>() <= 64);

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_new(cap_bytes: u64) -> *mut u8 {
    let cap = (cap_bytes as usize).max(4096);
    let buf = unsafe { alloc_checked(cap, 64) };
    let raw = Box::into_raw(Box::new(NeoRegion {
        buf,
        cap,
        offset: 0,
        spill: std::ptr::null_mut(),
        current: std::ptr::null_mut(),
        chunk_idx: 0,
        next_chunk_idx: 1,
        is_stack: false,
    }));
    unsafe { (*raw).current = raw };
    raw as *mut u8
}

/// Initializes a stack-backed `Region` inside `slot_ptr` (total size >= 64 + `cap_bytes`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_region_stack_init(slot_ptr: *mut u8, cap_bytes: u64) -> *mut u8 {
    unsafe {
        let hdr_sz = 64usize;
        let r = slot_ptr as *mut NeoRegion;
        r.write(NeoRegion {
            buf: slot_ptr.add(hdr_sz),
            cap: cap_bytes as usize,
            offset: 0,
            spill: std::ptr::null_mut(),
            current: r,
            chunk_idx: 0,
            next_chunk_idx: 1,
            is_stack: true,
        });
        slot_ptr
    }
}

unsafe fn region_alloc_raw(reg: *mut u8, size: u64, align: u64) -> *mut u8 {
    if reg.is_null() {
        rt_trap_bounds();
    }
    unsafe {
        let root = reg as *mut NeoRegion;
        let a = (align as usize).max(1);
        let sz = size as usize;
        let mut cur = (*root).current;
        loop {
            // Align the actual pointer address `(cur.buf + cur.offset)`, not just `cur.offset`,
            // so `Region.stack` satisfies arbitrary alignment > stack-slot alignment.
            let base_addr = (*cur).buf as usize;
            let cur_addr = base_addr.saturating_add((*cur).offset);
            let aligned_addr = cur_addr
                .checked_add(a - 1)
                .map(|v| v & !(a - 1))
                .unwrap_or(usize::MAX);
            let aligned_off = aligned_addr.saturating_sub(base_addr);
            if let Some(end) = aligned_off.checked_add(sz)
                && end <= (*cur).cap
            {
                (*cur).offset = end;
                return (*cur).buf.add(aligned_off);
            }
            if !(*cur).spill.is_null() {
                let next = (*cur).spill;
                if (*next).offset == 0 && sz <= (*next).cap {
                    (*root).current = next;
                    cur = next;
                    continue;
                }
            }
            let spill_cap = (*cur)
                .cap
                .saturating_mul(2)
                .max(sz.saturating_add(a))
                .max(4096);
            let next_idx = (*root).next_chunk_idx;
            if next_idx >= (1u32 << 24) {
                eprintln!("neoc runtime abort: Region spill chunk index overflow");
                std::process::abort();
            }
            (*root).next_chunk_idx = next_idx + 1;
            let next = rt_region_new(spill_cap as u64) as *mut NeoRegion;
            (*next).chunk_idx = next_idx;
            (*next).spill = (*cur).spill;
            (*cur).spill = next;
            (*root).current = next;
            cur = next;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_cstr(reg: *mut u8, ptr: *const u8, len: u64) -> *const u8 {
    unsafe {
        let n = len as usize;
        let dst = region_alloc_raw(reg, (n + 1) as u64, 1);
        if n > 0 && !ptr.is_null() {
            std::ptr::copy_nonoverlapping(ptr, dst, n);
        }
        *dst.add(n) = 0;
        dst
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_wstr(reg: *mut u8, ptr: *const u8, len: u64) -> *const u16 {
    unsafe {
        let s = if len == 0 || ptr.is_null() {
            ""
        } else {
            let bytes = std::slice::from_raw_parts(ptr, len as usize);
            std::str::from_utf8(bytes).unwrap_or("")
        };
        let max_units = s.len();
        let dst = region_alloc_raw(reg, ((max_units + 1) * 2) as u64, 2) as *mut u16;
        let mut n = 0usize;
        for u in s.encode_utf16() {
            *dst.add(n) = u.to_le();
            n += 1;
        }
        *dst.add(n) = 0;
        if n < max_units {
            let cur = &mut *(*(reg as *mut NeoRegion)).current;
            cur.offset -= (max_units - n) * 2;
        }
        dst
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_alloc(reg: *mut u8, size: u64, align: u64) -> *mut u8 {
    unsafe {
        let ptr = region_alloc_raw(reg, size, align);
        if size > 0 {
            std::ptr::write_bytes(ptr, 0, size as usize);
        }
        ptr
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_checkpoint(reg: *mut u8) -> u64 {
    unsafe {
        let cur = &*(*(reg as *const NeoRegion)).current;
        ((cur.chunk_idx as u64) << 40) | ((cur.offset as u64) & ((1u64 << 40) - 1))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_restore(reg: *mut u8, checkpoint: u64) {
    unsafe {
        let root = reg as *mut NeoRegion;
        let target_idx = (checkpoint >> 40) as u32;
        let target_off = (checkpoint & ((1u64 << 40) - 1)) as usize;
        let mut p = root;
        let mut found = false;
        while !p.is_null() {
            if found {
                (*p).offset = 0;
            } else if (*p).chunk_idx == target_idx {
                (*p).offset = target_off.min((*p).cap);
                (*root).current = p;
                found = true;
            }
            p = (*p).spill;
        }
        if !found {
            (*root).offset = target_off.min((*root).cap);
            (*root).current = root;
            let mut sp = (*root).spill;
            while !sp.is_null() {
                (*sp).offset = 0;
                sp = (*sp).spill;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_region_drop(reg: *mut u8) {
    if reg.is_null() {
        return;
    }
    unsafe {
        // Free spill chain iteratively to avoid stack overflow on long chains.
        let root = reg as *mut NeoRegion;
        let mut sp = (*root).spill;
        (*root).spill = std::ptr::null_mut();
        while !sp.is_null() {
            let next = (*sp).spill;
            let r = Box::from_raw(sp);
            let layout = Layout::from_size_align(r.cap, 64).unwrap();
            dealloc(r.buf, layout);
            sp = next;
        }
        if !(*root).is_stack {
            let r = Box::from_raw(root);
            let layout = Layout::from_size_align(r.cap, 64).unwrap();
            dealloc(r.buf, layout);
        }
    }
}

// ---------------------------------------------------------------------------
// 3b. Chapter 12 Native Interop Runtime Helpers (`spec/12`)
// ---------------------------------------------------------------------------

#[inline]
unsafe fn volatile_copy_chunks<T: Copy>(dst: *mut u8, src: *const u8, n: usize, i: &mut usize) {
    let w = core::mem::size_of::<T>();
    while *i + w <= n {
        unsafe {
            let v = std::ptr::read_volatile(src.add(*i) as *const T);
            std::ptr::write_volatile(dst.add(*i) as *mut T, v);
        }
        *i += w;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_volatile_copy(dst: *mut u8, src: *const u8, byte_len: u64, elem_align: u64) {
    let n = byte_len as usize;
    let mut i = 0usize;
    let align_bits = (dst as usize) | (src as usize);
    let max_width = elem_align.clamp(1, 8) as usize;
    unsafe {
        if max_width >= 8 && (align_bits & 7) == 0 {
            volatile_copy_chunks::<u64>(dst, src, n, &mut i);
        } else if max_width >= 4 && (align_bits & 3) == 0 {
            volatile_copy_chunks::<u32>(dst, src, n, &mut i);
        } else if max_width >= 2 && (align_bits & 1) == 0 {
            volatile_copy_chunks::<u16>(dst, src, n, &mut i);
        }
        volatile_copy_chunks::<u8>(dst, src, n, &mut i);
    }
}

// Lock-free, allocation-free static trampoline pool (`ffi.extern.trampoline`).
// Callback hot-path (`rt_trampoline_get_fn` / `rt_trampoline_get_ctx`) performs an O(1)
// hash-indexed atomic load — zero locks, zero HashMaps, zero heap allocations, RT-safe.
const MAX_TRAMPOLINE_POOLS: usize = 64;
const MAX_TRAMPOLINE_SLOTS: usize = 512;

#[repr(C)]
struct TrampolineSlotEntry {
    in_use: AtomicBool,
    stub_fn: AtomicUsize,
    target_fn: AtomicUsize,
    ctx_ptr: AtomicUsize,
}

impl TrampolineSlotEntry {
    const fn new() -> Self {
        Self {
            in_use: AtomicBool::new(false),
            stub_fn: AtomicUsize::new(0),
            target_fn: AtomicUsize::new(0),
            ctx_ptr: AtomicUsize::new(0),
        }
    }
}

struct TrampolinePoolHeader {
    /// `0` = empty, `1` = initializing, `key | (1 << 63)` = published.
    key: AtomicU64,
    base: AtomicUsize,
    cap: AtomicUsize,
}

impl TrampolinePoolHeader {
    const fn new() -> Self {
        Self {
            key: AtomicU64::new(0),
            base: AtomicUsize::new(0),
            cap: AtomicUsize::new(0),
        }
    }
}

static TRAMPOLINE_POOLS: [TrampolinePoolHeader; MAX_TRAMPOLINE_POOLS] =
    [const { TrampolinePoolHeader::new() }; MAX_TRAMPOLINE_POOLS];
static TRAMPOLINE_NEXT_SLOT: AtomicUsize = AtomicUsize::new(0);
static TRAMPOLINE_SLOTS: [TrampolineSlotEntry; MAX_TRAMPOLINE_SLOTS] =
    [const { TrampolineSlotEntry::new() }; MAX_TRAMPOLINE_SLOTS];

#[inline]
fn trampoline_pool_start(pool_key: u64) -> usize {
    (pool_key.wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 58) as usize
}

#[inline]
fn load_settled_pool_key(hdr: &TrampolinePoolHeader) -> u64 {
    let mut k = hdr.key.load(Ordering::Acquire);
    while k == 1 {
        core::hint::spin_loop();
        k = hdr.key.load(Ordering::Acquire);
    }
    k
}

#[inline]
fn find_or_init_trampoline_pool(pool_key: u64, cap: usize) -> Option<&'static [TrampolineSlotEntry]> {
    let tagged = pool_key | (1u64 << 63);
    let n = cap.max(1);
    let start = trampoline_pool_start(pool_key);
    for probe in 0..MAX_TRAMPOLINE_POOLS {
        let hdr = &TRAMPOLINE_POOLS[(start + probe) & (MAX_TRAMPOLINE_POOLS - 1)];
        loop {
            let k = load_settled_pool_key(hdr);
            if k == tagged {
                let base = hdr.base.load(Ordering::Acquire);
                let c = hdr.cap.load(Ordering::Acquire);
                return TRAMPOLINE_SLOTS.get(base..base.checked_add(c)?);
            }
            if k != 0 {
                break;
            }
            if hdr
                .key
                .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                let mut base = TRAMPOLINE_NEXT_SLOT.load(Ordering::Acquire);
                let end = loop {
                    let Some(e) = base.checked_add(n) else {
                        hdr.key.store(0, Ordering::Release);
                        return None;
                    };
                    if e > MAX_TRAMPOLINE_SLOTS {
                        hdr.key.store(0, Ordering::Release);
                        return None;
                    }
                    match TRAMPOLINE_NEXT_SLOT.compare_exchange_weak(
                        base,
                        e,
                        Ordering::AcqRel,
                        Ordering::Acquire,
                    ) {
                        Ok(_) => break e,
                        Err(cur) => base = cur,
                    }
                };
                hdr.base.store(base, Ordering::Release);
                hdr.cap.store(n, Ordering::Release);
                hdr.key.store(tagged, Ordering::Release);
                return TRAMPOLINE_SLOTS.get(base..end);
            }
        }
    }
    None
}

#[inline]
fn lookup_trampoline_slot_lockfree(pool_key: u64, slot_idx: usize) -> Option<&'static TrampolineSlotEntry> {
    let tagged = pool_key | (1u64 << 63);
    let start = trampoline_pool_start(pool_key);
    for probe in 0..MAX_TRAMPOLINE_POOLS {
        let hdr = &TRAMPOLINE_POOLS[(start + probe) & (MAX_TRAMPOLINE_POOLS - 1)];
        let k = hdr.key.load(Ordering::Acquire);
        if k == tagged {
            let base = hdr.base.load(Ordering::Acquire);
            let cap = hdr.cap.load(Ordering::Acquire);
            return (slot_idx < cap).then(|| &TRAMPOLINE_SLOTS[base + slot_idx]);
        }
        if k == 0 {
            return None;
        }
    }
    None
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trampoline_acquire(
    pool_key: u64,
    cap: u64,
    stubs_ptr: *const u64,
    target_fn: *mut u8,
    ctx_ptr: *mut u8,
) -> *mut u8 {
    let n = (cap as usize).max(1);
    let Some(pool) = find_or_init_trampoline_pool(pool_key, n) else {
        return std::ptr::null_mut();
    };
    let stubs = if !stubs_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(stubs_ptr, n.min(pool.len())) }
    } else {
        &[]
    };
    for (i, entry) in pool.iter().enumerate() {
        if entry
            .in_use
            .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
        {
            if let Some(&sf) = stubs.get(i) {
                entry.stub_fn.store(sf as usize, Ordering::Release);
            }
            entry.target_fn.store(target_fn as usize, Ordering::Release);
            entry.ctx_ptr.store(ctx_ptr as usize, Ordering::Release);
            return entry as *const TrampolineSlotEntry as *mut u8;
        }
    }
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trampoline_get_fn(pool_key: u64, slot_idx: u64) -> *mut u8 {
    lookup_trampoline_slot_lockfree(pool_key, slot_idx as usize)
        .map(|e| e.target_fn.load(Ordering::Acquire) as *mut u8)
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trampoline_get_ctx(pool_key: u64, slot_idx: u64) -> *mut u8 {
    lookup_trampoline_slot_lockfree(pool_key, slot_idx as usize)
        .map(|e| e.ctx_ptr.load(Ordering::Acquire) as *mut u8)
        .unwrap_or(std::ptr::null_mut())
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trampoline_fn_ptr(slot_handle: *mut u8) -> *mut u8 {
    if slot_handle.is_null() {
        return std::ptr::null_mut();
    }
    unsafe {
        (*(slot_handle as *const TrampolineSlotEntry))
            .stub_fn
            .load(Ordering::Acquire) as *mut u8
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trampoline_release(slot_handle: *mut u8) {
    if slot_handle.is_null() {
        return;
    }
    unsafe {
        let entry = &*(slot_handle as *const TrampolineSlotEntry);
        entry.target_fn.store(0, Ordering::Release);
        entry.ctx_ptr.store(0, Ordering::Release);
        entry.in_use.store(false, Ordering::Release);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_com_vtbl_get_or_init(
    _key: u64,
    slot_count: u64,
    slots_ptr: *const u64,
) -> *mut u8 {
    static VTBL_CACHE: OnceLock<Mutex<std::collections::HashMap<Vec<u64>, usize>>> = OnceLock::new();
    let n = slot_count as usize;
    let slice = if n > 0 && !slots_ptr.is_null() {
        unsafe { std::slice::from_raw_parts(slots_ptr, n) }
    } else {
        &[]
    };
    let cache = VTBL_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
    let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(&addr) = map.get(slice) {
        return addr as *mut u8;
    }
    let vec = slice.to_vec();
    let leaked: &'static [u64] = Box::leak(vec.clone().into_boxed_slice());
    let addr = leaked.as_ptr() as usize;
    map.insert(vec, addr);
    addr as *mut u8
}

#[repr(C)]
struct NeoComTypeDesc {
    refs_offset: i32,
    no_interface: i32,
    iid_count: u32,
    _pad: u32,
}

#[repr(C)]
struct NeoComIidEntry {
    iid: [u8; 16],
    target_offset: u32,
    _pad: u32,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_com_query_interface(
    this: *mut u8,
    field_off: u64,
    desc_ptr: *const u8,
    req_iid: *const u8,
    out: *mut *mut u8,
) -> i32 {
    if this.is_null() || desc_ptr.is_null() || req_iid.is_null() || out.is_null() {
        return -1;
    }
    unsafe {
        let desc = &*(desc_ptr as *const NeoComTypeDesc);
        let base_obj = this.sub(field_off as usize);
        let req = std::slice::from_raw_parts(req_iid, 16);
        let entries = std::slice::from_raw_parts(
            desc_ptr.add(core::mem::size_of::<NeoComTypeDesc>()) as *const NeoComIidEntry,
            desc.iid_count as usize,
        );
        for e in entries {
            if e.iid == req {
                *out = base_obj.add(e.target_offset as usize);
                if desc.refs_offset >= 0 {
                    let rptr = base_obj.add(desc.refs_offset as usize) as *const AtomicU32;
                    if (*rptr).fetch_add(1, Ordering::Relaxed) >= i32::MAX as u32 {
                        eprintln!("neoc runtime abort: COM refcount overflow");
                        std::process::abort();
                    }
                }
                return 0;
            }
        }
        *out = std::ptr::null_mut();
        desc.no_interface
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_com_add_ref(this: *mut u8, field_off: u64, desc_ptr: *const u8) -> u32 {
    if this.is_null() || desc_ptr.is_null() {
        return 1;
    }
    unsafe {
        let desc = &*(desc_ptr as *const NeoComTypeDesc);
        if desc.refs_offset < 0 {
            return 1;
        }
        let base_obj = this.sub(field_off as usize);
        let rptr = base_obj.add(desc.refs_offset as usize) as *const AtomicU32;
        let prev = (*rptr).fetch_add(1, Ordering::Relaxed);
        if prev >= i32::MAX as u32 {
            eprintln!("neoc runtime abort: COM refcount overflow");
            std::process::abort();
        }
        prev + 1
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_com_release(this: *mut u8, field_off: u64, desc_ptr: *const u8) -> u32 {
    if this.is_null() || desc_ptr.is_null() {
        return 1;
    }
    unsafe {
        let desc = &*(desc_ptr as *const NeoComTypeDesc);
        if desc.refs_offset < 0 {
            return 1;
        }
        let base_obj = this.sub(field_off as usize);
        let rptr = base_obj.add(desc.refs_offset as usize) as *const AtomicU32;
        (*rptr).fetch_sub(1, Ordering::AcqRel).wrapping_sub(1)
    }
}

#[repr(C)]
pub struct NeoForeignFault {
    pub kind: u32,
    pub _pad: u32,
    pub addr: u64,
}

// Portable canonical fault kind constants matching `std/fault.neo`.
const FAULT_KIND_ACCESS: u32 = 1;
const FAULT_KIND_BUS: u32 = 2;
const FAULT_KIND_ARITH: u32 = 3;
const FAULT_KIND_ILLEGAL: u32 = 4;

// Hardware fault recovery via `core::arch::global_asm!` (no `setjmp`/`sigsetjmp`
// `returns_twice` UB, no C compiler needed, async-signal-safe lock-free thread table).
#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
mod fault_asm {
    use super::{FAULT_KIND_ACCESS, FAULT_KIND_ARITH, FAULT_KIND_BUS, FAULT_KIND_ILLEGAL, NeoForeignFault};
    use std::sync::atomic::{AtomicU32, AtomicU64, AtomicUsize, Ordering};

    // 256 bytes covers callee-saved GPRs + FP/SIMD regs + SP + return addr on all 64-bit targets.
    #[repr(C, align(16))]
    pub struct FaultJmpBuf([u64; 32]);

    impl FaultJmpBuf {
        #[inline]
        pub const fn zeroed() -> Self {
            Self([0u64; 32])
        }
    }

    // --- AArch64 (macOS / Linux / Windows) ---
    #[cfg(target_arch = "aarch64")]
    macro_rules! def_fault_asm_aarch64 {
        ($pfx:literal) => {
            core::arch::global_asm!(
                concat!(".globl ", $pfx, "neort_fault_trampoline"),
                ".p2align 2",
                concat!($pfx, "neort_fault_trampoline:"),
                "stp x19, x20, [x2, #0]",
                "stp x21, x22, [x2, #16]",
                "stp x23, x24, [x2, #32]",
                "stp x25, x26, [x2, #48]",
                "stp x27, x28, [x2, #64]",
                "stp x29, x30, [x2, #80]",
                "mov x9, sp",
                "str x9, [x2, #96]",
                "stp d8, d9, [x2, #104]",
                "stp d10, d11, [x2, #120]",
                "stp d12, d13, [x2, #136]",
                "stp d14, d15, [x2, #152]",
                "cbz x3, 1f",
                "stlr x2, [x3]",
                "1:",
                "stp x29, x30, [sp, #-16]!",
                "mov x29, sp",
                "mov x9, x0",
                "mov x0, x1",
                "blr x9",
                "ldp x29, x30, [sp], #16",
                "mov w0, #1",
                "ret",
                concat!(".globl ", $pfx, "neort_fault_restore"),
                ".p2align 2",
                concat!($pfx, "neort_fault_restore:"),
                "ldp x19, x20, [x0, #0]",
                "ldp x21, x22, [x0, #16]",
                "ldp x23, x24, [x0, #32]",
                "ldp x25, x26, [x0, #48]",
                "ldp x27, x28, [x0, #64]",
                "ldp x29, x30, [x0, #80]",
                "ldr x9, [x0, #96]",
                "mov sp, x9",
                "ldp d8, d9, [x0, #104]",
                "ldp d10, d11, [x0, #120]",
                "ldp d12, d13, [x0, #136]",
                "ldp d14, d15, [x0, #152]",
                "mov w0, #0",
                "ret",
            );
        };
    }

    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    def_fault_asm_aarch64!("_");
    #[cfg(all(target_arch = "aarch64", not(target_os = "macos")))]
    def_fault_asm_aarch64!("");

    // --- x86_64 SysV (macOS / Linux / Unix) ---
    #[cfg(all(target_arch = "x86_64", unix))]
    macro_rules! def_fault_asm_x64_sysv {
        ($pfx:literal) => {
            core::arch::global_asm!(
                concat!(".globl ", $pfx, "neort_fault_trampoline"),
                ".p2align 4",
                concat!($pfx, "neort_fault_trampoline:"),
                "mov [rdx + 0], rbx",
                "mov [rdx + 8], rbp",
                "mov [rdx + 16], r12",
                "mov [rdx + 24], r13",
                "mov [rdx + 32], r14",
                "mov [rdx + 40], r15",
                "lea rax, [rsp + 8]",
                "mov [rdx + 48], rax",
                "mov rax, [rsp]",
                "mov [rdx + 56], rax",
                "test rcx, rcx",
                "jz 2f",
                "mov [rcx], rdx",
                "2:",
                "sub rsp, 8",
                "mov rax, rdi",
                "mov rdi, rsi",
                "call rax",
                "add rsp, 8",
                "mov eax, 1",
                "ret",
                concat!(".globl ", $pfx, "neort_fault_restore"),
                ".p2align 4",
                concat!($pfx, "neort_fault_restore:"),
                "mov rbx, [rdi + 0]",
                "mov rbp, [rdi + 8]",
                "mov r12, [rdi + 16]",
                "mov r13, [rdi + 24]",
                "mov r14, [rdi + 32]",
                "mov r15, [rdi + 40]",
                "mov rsp, [rdi + 48]",
                "mov rdx, [rdi + 56]",
                "xor eax, eax",
                "jmp rdx",
            );
        };
    }

    #[cfg(all(target_arch = "x86_64", target_os = "macos"))]
    def_fault_asm_x64_sysv!("_");
    #[cfg(all(target_arch = "x86_64", unix, not(target_os = "macos")))]
    def_fault_asm_x64_sysv!("");

    // --- x86_64 Win64 ---
    #[cfg(all(target_arch = "x86_64", windows))]
    core::arch::global_asm!(
        ".globl neort_fault_trampoline",
        ".p2align 4",
        "neort_fault_trampoline:",
        "mov [r8 + 0], rbx",
        "mov [r8 + 8], rbp",
        "mov [r8 + 16], rdi",
        "mov [r8 + 24], rsi",
        "mov [r8 + 32], r12",
        "mov [r8 + 40], r13",
        "mov [r8 + 48], r14",
        "mov [r8 + 56], r15",
        "lea rax, [rsp + 8]",
        "mov [r8 + 64], rax",
        "mov rax, [rsp]",
        "mov [r8 + 72], rax",
        "movdqu [r8 + 80], xmm6",
        "movdqu [r8 + 96], xmm7",
        "movdqu [r8 + 112], xmm8",
        "movdqu [r8 + 128], xmm9",
        "movdqu [r8 + 144], xmm10",
        "movdqu [r8 + 160], xmm11",
        "movdqu [r8 + 176], xmm12",
        "movdqu [r8 + 192], xmm13",
        "movdqu [r8 + 208], xmm14",
        "movdqu [r8 + 224], xmm15",
        "test r9, r9",
        "jz 2f",
        "mov [r9], r8",
        "2:",
        "sub rsp, 40",
        "mov rax, rcx",
        "mov rcx, rdx",
        "call rax",
        "add rsp, 40",
        "mov eax, 1",
        "ret",
        ".globl neort_fault_restore",
        ".p2align 4",
        "neort_fault_restore:",
        "mov rbx, [rcx + 0]",
        "mov rbp, [rcx + 8]",
        "mov rdi, [rcx + 16]",
        "mov rsi, [rcx + 24]",
        "mov r12, [rcx + 32]",
        "mov r13, [rcx + 40]",
        "mov r14, [rcx + 48]",
        "mov r15, [rcx + 56]",
        "movdqu xmm6, [rcx + 80]",
        "movdqu xmm7, [rcx + 96]",
        "movdqu xmm8, [rcx + 112]",
        "movdqu xmm9, [rcx + 128]",
        "movdqu xmm10, [rcx + 144]",
        "movdqu xmm11, [rcx + 160]",
        "movdqu xmm12, [rcx + 176]",
        "movdqu xmm13, [rcx + 192]",
        "movdqu xmm14, [rcx + 208]",
        "movdqu xmm15, [rcx + 224]",
        "mov rsp, [rcx + 64]",
        "mov rdx, [rcx + 72]",
        "xor eax, eax",
        "jmp rdx",
    );

    unsafe extern "C" {
        pub(super) fn neort_fault_trampoline(
            f: extern "C" fn(*mut u8),
            ctx: *mut u8,
            jmp_buf: *mut FaultJmpBuf,
            arm_slot: *mut usize,
        ) -> u8;
        pub(super) fn neort_fault_restore(jmp_buf: *mut FaultJmpBuf) -> !;
    }

    // Async-signal-safe per-thread slot table (zero Rust `thread_local!`, zero locks).
    const MAX_FAULT_THREADS: usize = 64;

    struct FaultThreadSlot {
        tid: AtomicUsize,
        jmp_buf: AtomicUsize,
        fault_kind: AtomicU32,
        fault_addr: AtomicU64,
    }

    impl FaultThreadSlot {
        const fn new() -> Self {
            Self {
                tid: AtomicUsize::new(0),
                jmp_buf: AtomicUsize::new(0),
                fault_kind: AtomicU32::new(0),
                fault_addr: AtomicU64::new(0),
            }
        }
    }

    static FAULT_SLOTS: [FaultThreadSlot; MAX_FAULT_THREADS] =
        [const { FaultThreadSlot::new() }; MAX_FAULT_THREADS];

    #[inline]
    fn current_tid() -> usize {
        #[cfg(unix)]
        {
            unsafe extern "C" {
                fn pthread_self() -> *mut core::ffi::c_void;
            }
            let id = unsafe { pthread_self() as usize };
            if id == 0 { 1 } else { id }
        }
        #[cfg(windows)]
        {
            unsafe extern "system" {
                fn GetCurrentThreadId() -> u32;
            }
            let id = unsafe { GetCurrentThreadId() as usize };
            if id == 0 { 1 } else { id }
        }
    }

    #[inline]
    fn find_thread_slot(tid: usize) -> Option<&'static FaultThreadSlot> {
        for slot in &FAULT_SLOTS {
            if slot.tid.load(Ordering::Acquire) == tid {
                return Some(slot);
            }
        }
        None
    }

    #[inline]
    fn acquire_thread_slot(tid: usize) -> Option<&'static FaultThreadSlot> {
        if let Some(s) = find_thread_slot(tid) {
            return Some(s);
        }
        for slot in &FAULT_SLOTS {
            if slot
                .tid
                .compare_exchange(0, tid, Ordering::AcqRel, Ordering::Acquire)
                .is_ok()
            {
                return Some(slot);
            }
        }
        None
    }

    #[cfg(unix)]
    mod platform {
        use super::*;
        use std::sync::Once;

        #[cfg(target_os = "macos")]
        #[derive(Clone, Copy)]
        #[repr(C)]
        struct SigAction {
            sa_sigaction: usize,
            sa_mask: u32,
            sa_flags: i32,
        }

        #[cfg(not(target_os = "macos"))]
        #[derive(Clone, Copy)]
        #[repr(C)]
        struct SigAction {
            sa_sigaction: usize,
            sa_mask: [u64; 16],
            sa_flags: i32,
            _pad: i32,
            sa_restorer: usize,
        }

        unsafe extern "C" {
            fn sigaction(sig: i32, act: *const SigAction, oldact: *mut SigAction) -> i32;
            fn raise(sig: i32) -> i32;
        }

        #[cfg(target_os = "macos")]
        const FAULT_SIGS: [i32; 4] = [11, 10, 8, 4]; // SIGSEGV, SIGBUS, SIGFPE, SIGILL
        #[cfg(not(target_os = "macos"))]
        const FAULT_SIGS: [i32; 4] = [11, 7, 8, 4]; // SIGSEGV, SIGBUS, SIGFPE, SIGILL

        static mut OLD_ACTIONS: [core::mem::MaybeUninit<SigAction>; 4] =
            [core::mem::MaybeUninit::uninit(); 4];

        #[inline]
        fn sig_to_fault_kind(sig: i32) -> u32 {
            if sig == FAULT_SIGS[0] {
                FAULT_KIND_ACCESS
            } else if sig == FAULT_SIGS[1] {
                FAULT_KIND_BUS
            } else if sig == FAULT_SIGS[2] {
                FAULT_KIND_ARITH
            } else {
                FAULT_KIND_ILLEGAL
            }
        }

        unsafe extern "C" fn fault_signal_handler(sig: i32, info: *const u8, uctx: *mut u8) {
            let tid = current_tid();
            if let Some(slot) = find_thread_slot(tid) {
                let jmp = slot.jmp_buf.swap(0, Ordering::AcqRel);
                if jmp != 0 && !uctx.is_null() {
                    let fault_addr = if !info.is_null() {
                        #[cfg(target_os = "macos")]
                        const SI_ADDR_OFF: usize = 24;
                        #[cfg(not(target_os = "macos"))]
                        const SI_ADDR_OFF: usize = 16;
                        unsafe { *(info.add(SI_ADDR_OFF) as *const u64) }
                    } else {
                        0
                    };
                    slot.fault_kind.store(sig_to_fault_kind(sig), Ordering::Release);
                    slot.fault_addr.store(fault_addr, Ordering::Release);

                    // Rewrite saved ucontext_t registers to resume at `neort_fault_restore(jmp)`.
                    // Returning from the signal handler lets the kernel cleanly unmask the signal.
                    let restore_pc = neort_fault_restore as *const () as usize as u64;
                    #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
                    unsafe {
                        let mctx = *(uctx.add(48) as *const *mut u8);
                        if !mctx.is_null() {
                            *(mctx.add(16) as *mut u64) = jmp as u64; // __ss.__x[0]
                            *(mctx.add(272) as *mut u64) = restore_pc; // __ss.__pc
                            return;
                        }
                    }
                    #[cfg(all(target_os = "macos", target_arch = "x86_64"))]
                    unsafe {
                        let mctx = *(uctx.add(48) as *const *mut u8);
                        if !mctx.is_null() {
                            *(mctx.add(48) as *mut u64) = jmp as u64; // __ss.__rdi
                            *(mctx.add(144) as *mut u64) = restore_pc; // __ss.__rip
                            return;
                        }
                    }
                    #[cfg(all(not(target_os = "macos"), target_arch = "aarch64"))]
                    unsafe {
                        *(uctx.add(184) as *mut u64) = jmp as u64; // uc_mcontext.regs[0]
                        *(uctx.add(440) as *mut u64) = restore_pc; // uc_mcontext.pc
                        return;
                    }
                    #[cfg(all(not(target_os = "macos"), target_arch = "x86_64"))]
                    unsafe {
                        *(uctx.add(104) as *mut u64) = jmp as u64; // uc_mcontext.gregs[REG_RDI]
                        *(uctx.add(168) as *mut u64) = restore_pc; // uc_mcontext.gregs[REG_RIP]
                        return;
                    }
                }
            }
            // Outside `try_fault`: restore previous signal handler and re-raise (don't clobber host).
            for (i, &s) in FAULT_SIGS.iter().enumerate() {
                if s == sig {
                    unsafe {
                        let old = OLD_ACTIONS[i].assume_init();
                        sigaction(sig, &old, std::ptr::null_mut());
                        raise(sig);
                    }
                    return;
                }
            }
            unsafe { raise(sig) };
        }

        static INSTALL_ONCE: Once = Once::new();

        pub fn ensure_handler() {
            INSTALL_ONCE.call_once(|| {
                #[cfg(target_os = "macos")]
                let sa = SigAction {
                    sa_sigaction: fault_signal_handler as *const () as usize,
                    sa_mask: 0,
                    sa_flags: 0x0040 | 0x0010, // SA_SIGINFO | SA_NODEFER
                };
                #[cfg(not(target_os = "macos"))]
                let sa = SigAction {
                    sa_sigaction: fault_signal_handler as *const () as usize,
                    sa_mask: [0; 16],
                    sa_flags: 0x0004 | 0x4000_0000, // SA_SIGINFO | SA_NODEFER
                    _pad: 0,
                    sa_restorer: 0,
                };
                for (i, &s) in FAULT_SIGS.iter().enumerate() {
                    unsafe {
                        sigaction(s, &sa, OLD_ACTIONS[i].as_mut_ptr());
                    }
                }
            });
        }
    }

    #[cfg(windows)]
    mod platform {
        use super::*;
        use std::sync::Once;

        #[repr(C)]
        struct ExceptionRecord {
            exception_code: u32,
            exception_flags: u32,
            exception_record: *mut ExceptionRecord,
            exception_address: *mut core::ffi::c_void,
            number_parameters: u32,
            exception_information: [usize; 15],
        }

        #[repr(C)]
        struct ExceptionPointers {
            exception_record: *mut ExceptionRecord,
            context_record: *mut u8,
        }

        unsafe extern "system" {
            fn AddVectoredExceptionHandler(
                first: u32,
                handler: unsafe extern "system" fn(*mut ExceptionPointers) -> i32,
            ) -> *mut core::ffi::c_void;
        }

        unsafe extern "system" fn vectored_handler(ep: *mut ExceptionPointers) -> i32 {
            const EXCEPTION_CONTINUE_SEARCH: i32 = 0;
            const EXCEPTION_CONTINUE_EXECUTION: i32 = -1;
            if ep.is_null() {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let tid = current_tid();
            let Some(slot) = find_thread_slot(tid) else {
                return EXCEPTION_CONTINUE_SEARCH;
            };
            let rec = unsafe { (*ep).exception_record };
            let ctx = unsafe { (*ep).context_record };
            if rec.is_null() || ctx.is_null() {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let code = unsafe { (*rec).exception_code };
            let kind = match code {
                0xC0000005 => FAULT_KIND_ACCESS,
                0xC0000006 | 0x80000002 => FAULT_KIND_BUS,
                0xC0000094 => FAULT_KIND_ARITH,
                0xC000001D => FAULT_KIND_ILLEGAL,
                _ => return EXCEPTION_CONTINUE_SEARCH,
            };
            let jmp = slot.jmp_buf.swap(0, Ordering::AcqRel);
            if jmp == 0 {
                return EXCEPTION_CONTINUE_SEARCH;
            }
            let addr = unsafe {
                if code == 0xC0000005 && (*rec).number_parameters >= 2 {
                    (*rec).exception_information[1] as u64
                } else {
                    (*rec).exception_address as u64
                }
            };
            slot.fault_kind.store(kind, Ordering::Release);
            slot.fault_addr.store(addr, Ordering::Release);

            // Rewrite Windows CONTEXT to resume at `neort_fault_restore(jmp)` — avoids
            // calling `longjmp` out of VEH (which crashes under Win64 unwinding).
            let restore_pc = neort_fault_restore as *const () as usize as u64;
            #[cfg(target_arch = "x86_64")]
            unsafe {
                *(ctx.add(0x80) as *mut u64) = jmp as u64; // CONTEXT.Rcx
                *(ctx.add(0xF8) as *mut u64) = restore_pc; // CONTEXT.Rip
            }
            #[cfg(target_arch = "aarch64")]
            unsafe {
                *(ctx.add(0x08) as *mut u64) = jmp as u64; // CONTEXT.X[0]
                *(ctx.add(0x108) as *mut u64) = restore_pc; // CONTEXT.Pc
            }
            EXCEPTION_CONTINUE_EXECUTION
        }

        static INSTALL_ONCE: Once = Once::new();

        pub fn ensure_handler() {
            INSTALL_ONCE.call_once(|| unsafe {
                AddVectoredExceptionHandler(1, vectored_handler);
            });
        }
    }

    pub unsafe fn try_fault_impl(
        f: extern "C" fn(*mut u8),
        ctx: *mut u8,
        out_fault: *mut NeoForeignFault,
    ) -> u8 {
        platform::ensure_handler();
        let tid = current_tid();
        let Some(slot) = acquire_thread_slot(tid) else {
            f(ctx);
            return 1;
        };
        let mut buf = FaultJmpBuf::zeroed();
        let prev = slot.jmp_buf.load(Ordering::Acquire);
        let ok = unsafe { neort_fault_trampoline(f, ctx, &mut buf, slot.jmp_buf.as_ptr()) };
        slot.jmp_buf.store(prev, Ordering::Release);
        if ok == 0 && !out_fault.is_null() {
            unsafe {
                (*out_fault).kind = slot.fault_kind.load(Ordering::Acquire);
                (*out_fault)._pad = 0;
                (*out_fault).addr = slot.fault_addr.load(Ordering::Acquire);
            }
        }
        if prev == 0 {
            slot.tid.store(0, Ordering::Release);
        }
        ok
    }
}

/// Hardware fault recovery trampoline (`ffi.fault`): returns `1` on normal return, `0` on fault.
#[unsafe(no_mangle)]
pub extern "C" fn rt_try_fault(
    f: extern "C" fn(*mut u8),
    ctx: *mut u8,
    out_fault: *mut u8,
) -> u8 {
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    unsafe {
        fault_asm::try_fault_impl(f, ctx, out_fault as *mut NeoForeignFault)
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    {
        let _ = out_fault;
        f(ctx);
        1
    }
}

#[cfg(target_vendor = "apple")]
mod objc_ffi {
    #[link(name = "objc")]
    unsafe extern "C" {
        pub fn objc_release(obj: *mut u8);
        pub fn sel_registerName(name: *const i8) -> *mut u8;
        pub fn objc_getClass(name: *const i8) -> *mut u8;
        pub fn object_getClass(obj: *mut u8) -> *mut u8;
        pub fn objc_allocateClassPair(super_cls: *mut u8, name: *const i8, extra_bytes: usize) -> *mut u8;
        pub fn class_addIvar(cls: *mut u8, name: *const i8, size: usize, alignment: u8, types: *const i8) -> u8;
        pub fn class_addMethod(cls: *mut u8, sel: *mut u8, imp: *mut u8, types: *const i8) -> u8;
        pub fn objc_registerClassPair(cls: *mut u8);
        pub fn class_getInstanceVariable(cls: *mut u8, name: *const i8) -> *mut u8;
        pub fn ivar_getOffset(ivar: *mut u8) -> isize;
        pub fn class_getMethodImplementation(cls: *mut u8, sel: *mut u8) -> *mut u8;
        pub fn objc_msgSend();
        pub fn objc_msgSendSuper();
        #[cfg(target_arch = "x86_64")]
        pub fn objc_msgSend_fpret();
        #[cfg(target_arch = "x86_64")]
        pub fn objc_msgSend_stret();
        #[cfg(target_arch = "x86_64")]
        pub fn objc_msgSendSuper_stret();
    }
}

#[inline]
pub fn objc_msg_send_addr() -> usize {
    #[cfg(target_vendor = "apple")]
    {
        objc_ffi::objc_msgSend as *const () as usize
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        0
    }
}

#[inline]
pub fn objc_msg_send_super_addr() -> usize {
    #[cfg(target_vendor = "apple")]
    {
        objc_ffi::objc_msgSendSuper as *const () as usize
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        0
    }
}

#[inline]
pub fn objc_msg_send_fpret_addr() -> usize {
    #[cfg(all(target_vendor = "apple", target_arch = "x86_64"))]
    {
        objc_ffi::objc_msgSend_fpret as *const () as usize
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "x86_64")))]
    {
        objc_msg_send_addr()
    }
}

#[inline]
pub fn objc_msg_send_stret_addr() -> usize {
    #[cfg(all(target_vendor = "apple", target_arch = "x86_64"))]
    {
        objc_ffi::objc_msgSend_stret as *const () as usize
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "x86_64")))]
    {
        objc_msg_send_addr()
    }
}

#[inline]
pub fn objc_msg_send_super_stret_addr() -> usize {
    #[cfg(all(target_vendor = "apple", target_arch = "x86_64"))]
    {
        objc_ffi::objc_msgSendSuper_stret as *const () as usize
    }
    #[cfg(not(all(target_vendor = "apple", target_arch = "x86_64")))]
    {
        objc_msg_send_super_addr()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_objc_release(obj: *mut u8) {
    #[cfg(target_vendor = "apple")]
    if !obj.is_null() {
        unsafe { objc_ffi::objc_release(obj) };
    }
    #[cfg(not(target_vendor = "apple"))]
    let _ = obj;
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_objc_sel(name: *const i8) -> *mut u8 {
    #[cfg(target_vendor = "apple")]
    unsafe {
        objc_ffi::sel_registerName(name)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = name;
        std::ptr::null_mut()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_objc_class(name: *const i8) -> *mut u8 {
    #[cfg(target_vendor = "apple")]
    unsafe {
        objc_ffi::objc_getClass(name)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = name;
        std::ptr::null_mut()
    }
}

#[repr(C)]
pub struct NeoObjcMethodDesc {
    pub sel_name: *const i8,
    pub imp_fn: *mut u8,
    pub types: *const i8,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_objc_register_subclass(
    name: *const i8,
    super_name: *const i8,
    ivar_size: u64,
    ivar_align: u64,
    methods_ptr: *const NeoObjcMethodDesc,
    method_count: u64,
) -> *mut u8 {
    #[cfg(target_vendor = "apple")]
    {
        if name.is_null() {
            return std::ptr::null_mut();
        }
        static SUBCLASS_CACHE: OnceLock<Mutex<std::collections::HashMap<String, usize>>> = OnceLock::new();
        let cache = SUBCLASS_CACHE.get_or_init(|| Mutex::new(std::collections::HashMap::new()));
        let cname = unsafe { std::ffi::CStr::from_ptr(name) }.to_string_lossy().into_owned();
        let mut map = cache.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(&cls) = map.get(&cname) {
            return cls as *mut u8;
        }
        unsafe {
            let existing = objc_ffi::objc_getClass(name);
            if !existing.is_null() {
                map.insert(cname, existing as usize);
                return existing;
            }
            let mut sup = if !super_name.is_null() {
                objc_ffi::objc_getClass(super_name)
            } else {
                std::ptr::null_mut()
            };
            if sup.is_null() {
                sup = objc_ffi::objc_getClass(c"NSObject".as_ptr());
            }
            let cls = objc_ffi::objc_allocateClassPair(sup, name, 0);
            if cls.is_null() {
                return std::ptr::null_mut();
            }
            if ivar_size > 0 {
                // Qualify ivar name by class name so nested Neolang subclasses never shadow each other.
                let ivar_cname = format!("_neo_ivar_{cname}\0");
                let align_log2 = (ivar_align.max(1).next_power_of_two().trailing_zeros()) as u8;
                objc_ffi::class_addIvar(
                    cls,
                    ivar_cname.as_ptr() as *const i8,
                    ivar_size as usize,
                    align_log2,
                    c"?".as_ptr(),
                );
            }
            if !methods_ptr.is_null() && method_count > 0 {
                let descs = std::slice::from_raw_parts(methods_ptr, method_count as usize);
                for d in descs {
                    if !d.sel_name.is_null() && !d.imp_fn.is_null() {
                        let sel = objc_ffi::sel_registerName(d.sel_name);
                        let types = if d.types.is_null() { c"v@:".as_ptr() } else { d.types };
                        objc_ffi::class_addMethod(cls, sel, d.imp_fn, types);
                    }
                }
            }
            objc_ffi::objc_registerClassPair(cls);
            if ivar_size > 0 {
                let ivar_cname = format!("_neo_ivar_{cname}\0");
                let iv = objc_ffi::class_getInstanceVariable(cls, ivar_cname.as_ptr() as *const i8);
                if !iv.is_null() {
                    let off = objc_ffi::ivar_getOffset(iv);
                    let h = fnv1a_cstr(name);
                    if h != 0 && h != 1 {
                        let slot = &OBJC_IVAR_DIRECT[(h as usize) & 255];
                        if slot
                            .name_hash
                            .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                            .is_ok()
                        {
                            slot.offset.store(off, Ordering::Relaxed);
                            slot.name_hash.store(h, Ordering::Release);
                        }
                    }
                }
            }
            map.insert(cname, cls as usize);
            cls
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (name, super_name, ivar_size, ivar_align, methods_ptr, method_count);
        std::ptr::null_mut()
    }
}

#[cfg(target_vendor = "apple")]
struct ObjcIvarDirectSlot {
    name_hash: AtomicU64,
    offset: std::sync::atomic::AtomicIsize,
}

#[cfg(target_vendor = "apple")]
impl ObjcIvarDirectSlot {
    const fn new() -> Self {
        Self {
            name_hash: AtomicU64::new(0),
            offset: std::sync::atomic::AtomicIsize::new(0),
        }
    }
}

#[cfg(target_vendor = "apple")]
static OBJC_IVAR_DIRECT: [ObjcIvarDirectSlot; 256] =
    [const { ObjcIvarDirectSlot::new() }; 256];

#[cfg(target_vendor = "apple")]
#[inline]
unsafe fn fnv1a_cstr(mut p: *const i8) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    if !p.is_null() {
        unsafe {
            while *p != 0 {
                h ^= (*p as u8) as u64;
                h = h.wrapping_mul(0x0100_0000_01b3);
                p = p.add(1);
            }
        }
    }
    h
}

/// O(1) fast ivar pointer lookup using compile-time FNV-1a class name hash (B6).
#[unsafe(no_mangle)]
pub extern "C" fn rt_objc_ivar_ptr_fast(obj: *mut u8, name_hash: u64, cls_name: *const i8) -> *mut u8 {
    #[cfg(target_vendor = "apple")]
    {
        if obj.is_null() {
            return std::ptr::null_mut();
        }
        if name_hash != 0 && name_hash != 1 {
            let slot = &OBJC_IVAR_DIRECT[(name_hash as usize) & 255];
            if slot.name_hash.load(Ordering::Acquire) == name_hash {
                let off = slot.offset.load(Ordering::Relaxed);
                if off > 0 {
                    return unsafe { obj.offset(off) };
                }
            }
        }
        rt_objc_ivar_ptr(obj, cls_name)
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (obj, name_hash, cls_name);
        std::ptr::null_mut()
    }
}

#[cfg(target_vendor = "apple")]
struct ObjcIvarOffsetSlot {
    cls_ptr: AtomicUsize,
    name_hash: AtomicU64,
    offset: std::sync::atomic::AtomicIsize,
}

#[cfg(target_vendor = "apple")]
impl ObjcIvarOffsetSlot {
    const fn new() -> Self {
        Self {
            cls_ptr: AtomicUsize::new(0),
            name_hash: AtomicU64::new(0),
            offset: std::sync::atomic::AtomicIsize::new(0),
        }
    }
}

#[cfg(target_vendor = "apple")]
static OBJC_IVAR_CACHE: [ObjcIvarOffsetSlot; 64] =
    [const { ObjcIvarOffsetSlot::new() }; 64];

#[unsafe(no_mangle)]
pub extern "C" fn rt_objc_ivar_ptr(obj: *mut u8, cls_name: *const i8) -> *mut u8 {
    #[cfg(target_vendor = "apple")]
    {
        if obj.is_null() {
            return std::ptr::null_mut();
        }
        unsafe {
            let cls = objc_ffi::object_getClass(obj);
            if cls.is_null() {
                return std::ptr::null_mut();
            }
            let mut h: u64 = 0xcbf2_9ce4_8422_2325;
            if !cls_name.is_null() {
                let mut p = cls_name as *const u8;
                while *p != 0 {
                    h ^= *p as u64;
                    h = h.wrapping_mul(0x0100_0000_01b3);
                    p = p.add(1);
                }
            }
            let cls_u = cls as usize;
            // Lock-free fast-path cache lookup for cached ivar offset.
            for slot in &OBJC_IVAR_CACHE {
                let c = slot.cls_ptr.load(Ordering::Acquire);
                if c == cls_u && slot.name_hash.load(Ordering::Acquire) == h {
                    let off = slot.offset.load(Ordering::Acquire);
                    return if off > 0 { obj.offset(off) } else { std::ptr::null_mut() };
                }
                if c == 0 {
                    break;
                }
            }
            let ivar = if !cls_name.is_null() {
                let cname = std::ffi::CStr::from_ptr(cls_name).to_string_lossy();
                let qname = format!("_neo_ivar_{cname}\0");
                let iv = objc_ffi::class_getInstanceVariable(cls, qname.as_ptr() as *const i8);
                if !iv.is_null() {
                    iv
                } else {
                    objc_ffi::class_getInstanceVariable(cls, c"_neo_ivar".as_ptr())
                }
            } else {
                objc_ffi::class_getInstanceVariable(cls, c"_neo_ivar".as_ptr())
            };
            if ivar.is_null() {
                return std::ptr::null_mut();
            }
            let off = objc_ffi::ivar_getOffset(ivar);
            for slot in &OBJC_IVAR_CACHE {
                if slot.cls_ptr.load(Ordering::Acquire) == 0
                    && slot
                        .cls_ptr
                        .compare_exchange(0, 1, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                {
                    slot.name_hash.store(h, Ordering::Release);
                    slot.offset.store(off, Ordering::Release);
                    slot.cls_ptr.store(cls_u, Ordering::Release);
                    break;
                }
            }
            obj.offset(off)
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (obj, cls_name);
        std::ptr::null_mut()
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_objc_imp(obj: *mut u8, sel_name: *const i8) -> *mut u8 {
    #[cfg(target_vendor = "apple")]
    {
        if obj.is_null() {
            return std::ptr::null_mut();
        }
        unsafe {
            let cls = objc_ffi::object_getClass(obj);
            let sel = objc_ffi::sel_registerName(sel_name);
            objc_ffi::class_getMethodImplementation(cls, sel)
        }
    }
    #[cfg(not(target_vendor = "apple"))]
    {
        let _ = (obj, sel_name);
        std::ptr::null_mut()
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

/// Byte offset of the inline trailing `[*mut u8; num_cols]` column-pointer array inside `NeoTableHeader`.
pub const TABLE_COL_PTRS_OFFSET: usize = 24;

#[repr(C)]
pub struct NeoTableHeader {
    pub count: u32,              // offset 0 (matches View count)
    pub capacity: u32,           // offset 4
    pub num_cols: u32,           // offset 8
    pub _pad: u32,               // offset 12
    pub cold: *mut NeoTableCold, // offset 16
    // offset 24: inline trailing `[*mut u8; num_cols]`
}

const _: () = assert!(std::mem::size_of::<NeoTableHeader>() == TABLE_COL_PTRS_OFFSET);

pub struct NeoTableCold {
    pub free_head: u32,
    pub dirty_end: u32,
    pub slab_ptr: *mut u8,
    pub slab_bytes: usize,
    pub slots: Vec<TableSlot>,
    pub dense_to_slot: Vec<u32>,
    pub col_elem_sizes: Vec<u32>,
}

unsafe fn table_alloc_slot_for_dense(cold: &mut NeoTableCold, dense_idx: u32) -> (u32, u32) {
    let (slot_idx, generation) = if cold.free_head != u32::MAX {
        let s = cold.free_head;
        cold.free_head = cold.slots[s as usize].dense_idx;
        cold.slots[s as usize].dense_idx = dense_idx;
        (s, cold.slots[s as usize].generation)
    } else {
        let Ok(s) = u32::try_from(cold.slots.len()) else {
            eprintln!("neoc runtime abort: Table handle slot overflow");
            std::process::abort();
        };
        if s == u32::MAX {
            eprintln!("neoc runtime abort: Table handle slot overflow");
            std::process::abort();
        }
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
    let Some(sum) = min_cap.checked_add(SIMD_PAD_ROWS - 1) else {
        eprintln!("neoc runtime abort: Table capacity overflow");
        std::process::abort();
    };
    sum & !(SIMD_PAD_ROWS - 1)
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_new(
    num_cols: u32,
    elem_sizes_ptr: *const u32,
    initial_cap: u32,
) -> *mut u8 {
    let elem_sizes = unsafe { std::slice::from_raw_parts(elem_sizes_ptr, num_cols as usize) };
    let cold = Box::into_raw(Box::new(NeoTableCold {
        free_head: u32::MAX,
        dirty_end: 0,
        slab_ptr: std::ptr::null_mut(),
        slab_bytes: 0,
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
pub extern "C" fn rt_table_clone(src_tbl: *const u8) -> *mut u8 {
    unsafe {
        let s = &*(src_tbl as *const NeoTableHeader);
        let cold = &*s.cold;
        let dst = rt_table_new(s.num_cols, cold.col_elem_sizes.as_ptr(), s.count);
        if s.count > 0 {
            let d_ptrs = table_col_ptrs(dst, s.num_cols);
            let s_ptrs = table_col_ptrs(src_tbl, s.num_cols);
            for c in 0..s.num_cols as usize {
                let esz = cold.col_elem_sizes[c] as usize;
                std::ptr::copy_nonoverlapping(s_ptrs[c], d_ptrs[c], s.count as usize * esz);
            }
            let d_hdr = &mut *(dst as *mut NeoTableHeader);
            d_hdr.count = s.count;
        }
        dst
    }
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
        let cold = &mut *cold_ptr;
        let col_ptrs = table_col_ptrs_mut(tbl, num_cols);
        let grow = capacity.saturating_mul(2).min(u32::MAX & !(SIMD_PAD_ROWS - 1));
        let new_cap = pad_capacity(needed.max(grow));
        let mask = TABLE_COL_ALIGN - 1;
        let ncols = num_cols as usize;

        if ncols > 0 {
            let mut total_bytes: usize = 0;
            for c in 0..ncols {
                let esz = cold.col_elem_sizes[c] as usize;
                let Some(raw_bytes) = (new_cap as usize).checked_mul(esz) else {
                    eprintln!("neoc runtime abort: Table column byte-size overflow");
                    std::process::abort();
                };
                let Some(padded) = raw_bytes.checked_add(mask) else {
                    eprintln!("neoc runtime abort: Table column padding overflow");
                    std::process::abort();
                };
                let raw_col = (padded & !mask).max(TABLE_COL_ALIGN);
                // Add 1 cache line of stagger on 1 KB+ multiples to avoid L1d set & 4 KB aliasing across columns.
                let Some(col_bytes) = (if (raw_col & 1023) == 0 {
                    raw_col.checked_add(TABLE_COL_ALIGN)
                } else {
                    Some(raw_col)
                }) else {
                    eprintln!("neoc runtime abort: Table column stagger overflow");
                    std::process::abort();
                };
                let Some(next_total) = total_bytes.checked_add(col_bytes) else {
                    eprintln!("neoc runtime abort: Table slab byte-size overflow");
                    std::process::abort();
                };
                total_bytes = next_total;
            }

            let new_slab = if count == 0 {
                alloc_zeroed_checked(total_bytes, TABLE_COL_ALIGN)
            } else {
                alloc_checked(total_bytes, TABLE_COL_ALIGN)
            };
            let tail_rows = (new_cap - count) as usize;
            let mut offset: usize = 0;
            for c in 0..ncols {
                let esz = cold.col_elem_sizes[c] as usize;
                let raw_col = (((new_cap as usize * esz) + mask) & !mask).max(TABLE_COL_ALIGN);
                let col_bytes = if (raw_col & 1023) == 0 {
                    raw_col + TABLE_COL_ALIGN
                } else {
                    raw_col
                };
                let new_ptr = new_slab.add(offset);
                if count > 0 {
                    if !col_ptrs[c].is_null() {
                        std::ptr::copy_nonoverlapping(col_ptrs[c], new_ptr, count as usize * esz);
                    }
                    if tail_rows > 0 {
                        std::ptr::write_bytes(
                            new_ptr.add(count as usize * esz),
                            0,
                            tail_rows * esz,
                        );
                    }
                }
                col_ptrs[c] = new_ptr;
                offset += col_bytes;
            }
            if !cold.slab_ptr.is_null() && cold.slab_bytes > 0 {
                let old_layout = Layout::from_size_align_unchecked(cold.slab_bytes, TABLE_COL_ALIGN);
                dealloc(cold.slab_ptr, old_layout);
            }
            cold.slab_ptr = new_slab;
            cold.slab_bytes = total_bytes;
        }

        (*(tbl as *mut NeoTableHeader)).capacity = new_cap;
        cold.dirty_end = 0;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_clear(tbl: *mut u8) {
    unsafe {
        let t = &mut *(tbl as *mut NeoTableHeader);
        let cold = &mut *t.cold;
        cold.dirty_end = cold.dirty_end.max(t.count);
        t.count = 0;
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
        let Some(next_count) = count.checked_add(1) else {
            eprintln!("neoc runtime abort: Table row count overflow");
            std::process::abort();
        };
        if count == capacity {
            rt_table_reserve(tbl, next_count);
        }
        let (idx, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.count as usize, t.num_cols, t.cold)
        };
        let cold = &mut *cold_ptr;
        let col_ptrs = table_col_ptrs(tbl, num_cols);
        // Lazily zero the SIMD padding chunk on first entry into previously cleared rows.
        if (idx as u32) < cold.dirty_end && (idx as u32) % SIMD_PAD_ROWS == 0 {
            let zero_end = (idx as u32 + SIMD_PAD_ROWS).min(cold.dirty_end) as usize;
            let zero_rows = zero_end.saturating_sub(idx + 1);
            if zero_rows > 0 {
                for c in 0..num_cols as usize {
                    let esz = cold.col_elem_sizes[c] as usize;
                    std::ptr::write_bytes(col_ptrs[c].add((idx + 1) * esz), 0, zero_rows * esz);
                }
            }
            if zero_end as u32 >= cold.dirty_end {
                cold.dirty_end = 0;
            }
        }
        let offsets = std::slice::from_raw_parts(field_offsets_ptr, num_cols as usize);
        for c in 0..num_cols as usize {
            let esz = cold.col_elem_sizes[c] as usize;
            let src = row_ptr.add(offsets[c] as usize);
            let dst = col_ptrs[c].add(idx * esz);
            std::ptr::copy_nonoverlapping(src, dst, esz);
        }
        let hdr = &mut *(tbl as *mut NeoTableHeader);
        hdr.count = next_count;
        let (slot_idx, generation) = if force_alloc_slot {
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
        if generation == 0 {
            return -1;
        }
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
    let dense = rt_table_resolve_handle(tbl, handle);
    if dense < 0 {
        return 0;
    }
    rt_table_swap_remove(tbl, dense as u64)
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_swap_remove(tbl: *mut u8, dense_idx: u64) -> u8 {
    unsafe {
        let (count, num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.count, t.num_cols, t.cold)
        };
        if dense_idx >= count as u64 {
            return 0;
        }
        let cold = &mut *cold_ptr;
        let dead_dense = dense_idx as usize;
        let last_dense = (count - 1) as usize;
        let col_ptrs = table_col_ptrs(tbl, num_cols);
        let dead_slot = cold.dense_to_slot.get(dead_dense).copied();

        if dead_dense != last_dense {
            for c in 0..num_cols as usize {
                let esz = cold.col_elem_sizes[c] as usize;
                let dst = col_ptrs[c].add(dead_dense * esz);
                let src = col_ptrs[c].add(last_dense * esz);
                std::ptr::copy_nonoverlapping(src, dst, esz);
                std::ptr::write_bytes(src, 0, esz);
            }
            let moved_slot = cold.dense_to_slot.get(last_dense).copied().unwrap_or(u32::MAX);
            if dead_dense < cold.dense_to_slot.len() {
                cold.dense_to_slot[dead_dense] = moved_slot;
            }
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
        if cold.dense_to_slot.len() > hdr.count as usize {
            cold.dense_to_slot.truncate(hdr.count as usize);
        }
        if let Some(slot_idx) = dead_slot {
            if slot_idx != u32::MAX && (slot_idx as usize) < cold.slots.len() {
                let next_g = cold.slots[slot_idx as usize].generation.wrapping_add(1);
                if next_g == 0 {
                    cold.slots[slot_idx as usize].generation = 0;
                    cold.slots[slot_idx as usize].dense_idx = u32::MAX;
                } else {
                    cold.slots[slot_idx as usize].generation = next_g;
                    cold.slots[slot_idx as usize].dense_idx = cold.free_head;
                    cold.free_head = slot_idx;
                }
            }
        }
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
        let Some(new_count) = d_count.checked_add(s_count) else {
            eprintln!("neoc runtime abort: Table row count overflow");
            std::process::abort();
        };
        rt_table_reserve(dst_tbl, new_count);
        let (d_num_cols, d_cold_ptr) = {
            let d = &*(dst_tbl as *const NeoTableHeader);
            (d.num_cols, d.cold)
        };
        let d_cold = &mut *d_cold_ptr;
        let d_ptrs = table_col_ptrs(dst_tbl, d_num_cols);
        let same = dst_tbl == src_tbl;
        if same {
            for c in 0..d_num_cols as usize {
                let esz = d_cold.col_elem_sizes[c] as usize;
                let dst = d_ptrs[c].add(d_count as usize * esz);
                std::ptr::copy(d_ptrs[c], dst, s_count as usize * esz);
            }
        } else {
            let s_ptrs = table_col_ptrs(src_tbl, s_num_cols);
            for c in 0..d_num_cols as usize {
                let esz = d_cold.col_elem_sizes[c] as usize;
                let dst = d_ptrs[c].add(d_count as usize * esz);
                std::ptr::copy_nonoverlapping(s_ptrs[c], dst, s_count as usize * esz);
            }
        }
        if new_count < d_cold.dirty_end {
            let tail_end = new_count.next_multiple_of(SIMD_PAD_ROWS).min(d_cold.dirty_end);
            let zero_rows = (tail_end - new_count) as usize;
            if zero_rows > 0 {
                for c in 0..d_num_cols as usize {
                    let esz = d_cold.col_elem_sizes[c] as usize;
                    std::ptr::write_bytes(
                        d_ptrs[c].add(new_count as usize * esz),
                        0,
                        zero_rows * esz,
                    );
                }
            }
            if tail_end >= d_cold.dirty_end {
                d_cold.dirty_end = 0;
            }
        } else {
            d_cold.dirty_end = 0;
        }
        let hdr = &mut *(dst_tbl as *mut NeoTableHeader);
        hdr.count = new_count;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_table_drop(tbl: *mut u8) {
    if tbl.is_null() {
        return;
    }
    unsafe {
        let (num_cols, cold_ptr) = {
            let t = &*(tbl as *const NeoTableHeader);
            (t.num_cols, t.cold)
        };
        let cold = Box::from_raw(cold_ptr);
        if !cold.slab_ptr.is_null() && cold.slab_bytes > 0 {
            let layout = Layout::from_size_align_unchecked(cold.slab_bytes, TABLE_COL_ALIGN);
            dealloc(cold.slab_ptr, layout);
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

const ATOMIC_PARK_BUCKETS: usize = 64;

struct ParkWaiter {
    key: usize,
    thread: std::thread::Thread,
    notified: *const AtomicBool,
}
// SAFETY: `notified` points to a stack-local `AtomicBool` in `rt_atomic_wait_32`, which
// only returns after either observing `notified == true` (set under `slot.queue` lock after
// removal) or acquiring `slot.queue` and removing its own entry.
unsafe impl Send for ParkWaiter {}

#[repr(align(64))]
struct AtomicParkSlot {
    waiters: AtomicU32,
    queue: Mutex<Vec<ParkWaiter>>,
}

static ATOMIC_PARK_TABLE: [AtomicParkSlot; ATOMIC_PARK_BUCKETS] = [const {
    AtomicParkSlot {
        waiters: AtomicU32::new(0),
        queue: Mutex::new(Vec::new()),
    }
}; ATOMIC_PARK_BUCKETS];

#[inline]
fn atomic_park_slot(ptr: *const u8) -> &'static AtomicParkSlot {
    let h = (ptr as usize >> 2).wrapping_mul(0x9E37_79B9_7F4A_7C15u64 as usize);
    &ATOMIC_PARK_TABLE[(h >> (usize::BITS - 6)) & (ATOMIC_PARK_BUCKETS - 1)]
}

macro_rules! def_atomic_basic {
    ($ty:ty, $atom:ty, $load:ident, $store:ident, $swap:ident, $cas:ident) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $load(ptr: *mut u8, ord: u8) -> $ty {
            unsafe { (*(ptr as *const $atom)).load(decode_load_ordering(ord)) }
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $store(ptr: *mut u8, val: $ty, ord: u8) {
            unsafe { (*(ptr as *const $atom)).store(val, decode_store_ordering(ord)) }
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $swap(ptr: *mut u8, val: $ty, ord: u8) -> $ty {
            unsafe { (*(ptr as *const $atom)).swap(val, decode_ordering(ord)) }
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $cas(
            ptr: *mut u8,
            expected: $ty,
            new_val: $ty,
            succ: u8,
            fail: u8,
        ) -> u8 {
            unsafe {
                (*(ptr as *const $atom))
                    .compare_exchange(
                        expected,
                        new_val,
                        decode_ordering(succ),
                        decode_load_ordering(fail),
                    )
                    .is_ok() as u8
            }
        }
    };
}

macro_rules! def_atomic_arith {
    ($ty:ty, $atom:ty, $fadd:ident, $fsub:ident, $fty:ty, $ffadd:ident, $ffsub:ident) => {
        #[unsafe(no_mangle)]
        pub extern "C" fn $fadd(ptr: *mut u8, delta: $ty, ord: u8) -> $ty {
            unsafe { (*(ptr as *const $atom)).fetch_add(delta, decode_ordering(ord)) }
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $fsub(ptr: *mut u8, delta: $ty, ord: u8) -> $ty {
            unsafe { (*(ptr as *const $atom)).fetch_sub(delta, decode_ordering(ord)) }
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $ffadd(ptr: *mut u8, delta_bits: $ty, ord: u8) -> $ty {
            let delta = <$fty>::from_bits(delta_bits);
            let (o, fail) = (decode_ordering(ord), decode_load_ordering(ord));
            unsafe {
                let cell = &*(ptr as *const $atom);
                let mut cur = cell.load(Ordering::Relaxed);
                loop {
                    let next = (<$fty>::from_bits(cur) + delta).to_bits();
                    match cell.compare_exchange_weak(cur, next, o, fail) {
                        Ok(prev) => return prev,
                        Err(actual) => cur = actual,
                    }
                }
            }
        }
        #[unsafe(no_mangle)]
        pub extern "C" fn $ffsub(ptr: *mut u8, delta_bits: $ty, ord: u8) -> $ty {
            let delta = <$fty>::from_bits(delta_bits);
            let (o, fail) = (decode_ordering(ord), decode_load_ordering(ord));
            unsafe {
                let cell = &*(ptr as *const $atom);
                let mut cur = cell.load(Ordering::Relaxed);
                loop {
                    let next = (<$fty>::from_bits(cur) - delta).to_bits();
                    match cell.compare_exchange_weak(cur, next, o, fail) {
                        Ok(prev) => return prev,
                        Err(actual) => cur = actual,
                    }
                }
            }
        }
    };
}

def_atomic_basic!(
    u8,
    AtomicU8,
    rt_atomic_load_8,
    rt_atomic_store_8,
    rt_atomic_swap_8,
    rt_atomic_cas_8
);
def_atomic_basic!(
    u32,
    AtomicU32,
    rt_atomic_load_32,
    rt_atomic_store_32,
    rt_atomic_swap_32,
    rt_atomic_cas_32
);
def_atomic_basic!(
    u64,
    AtomicU64,
    rt_atomic_load_64,
    rt_atomic_store_64,
    rt_atomic_swap_64,
    rt_atomic_cas_64
);
def_atomic_arith!(
    u32,
    AtomicU32,
    rt_atomic_fetch_add_32,
    rt_atomic_fetch_sub_32,
    f32,
    rt_atomic_fetch_add_f32,
    rt_atomic_fetch_sub_f32
);
def_atomic_arith!(
    u64,
    AtomicU64,
    rt_atomic_fetch_add_64,
    rt_atomic_fetch_sub_64,
    f64,
    rt_atomic_fetch_add_f64,
    rt_atomic_fetch_sub_f64
);

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_or_32(ptr: *mut u8, val: u32, ord: u8) -> u32 {
    unsafe { (*(ptr as *const AtomicU32)).fetch_or(val, decode_ordering(ord)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_and_32(ptr: *mut u8, val: u32, ord: u8) -> u32 {
    unsafe { (*(ptr as *const AtomicU32)).fetch_and(val, decode_ordering(ord)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_or_64(ptr: *mut u8, val: u64, ord: u8) -> u64 {
    unsafe { (*(ptr as *const AtomicU64)).fetch_or(val, decode_ordering(ord)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fetch_and_64(ptr: *mut u8, val: u64, ord: u8) -> u64 {
    unsafe { (*(ptr as *const AtomicU64)).fetch_and(val, decode_ordering(ord)) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_fence(ord: u8) {
    std::sync::atomic::fence(decode_ordering(ord));
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_heap_alloc(size: u64, align: u64) -> *mut u8 {
    let sz = (size as usize).max(1);
    let al = (align as usize).max(1);
    unsafe { alloc_checked(sz, al) }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_heap_free(ptr: *mut u8, size: u64, align: u64) {
    if ptr.is_null() {
        return;
    }
    let sz = (size as usize).max(1);
    let al = (align as usize).max(1);
    let layout = Layout::from_size_align(sz, al).expect("invalid heap_free layout");
    unsafe { dealloc(ptr, layout) };
}

// --- OS-Agnostic Native Host Event-Loop & Watch Coordination Hooks (M5) ---

static HOST_CTX: AtomicUsize = AtomicUsize::new(0);
static HOST_OFFTHREAD_ACTIVE: AtomicBool = AtomicBool::new(false);
static HOST_APP_LAUNCHED: AtomicBool = AtomicBool::new(false);
static HOST_DISPATCH_SYNC: AtomicUsize = AtomicUsize::new(0);
static HOST_DISPATCH_ASYNC: AtomicUsize = AtomicUsize::new(0);
static HOST_WATCH_RELOAD: AtomicBool = AtomicBool::new(false);
static HOST_WATCH_LOCK: AtomicBool = AtomicBool::new(false);
static HOST_WATCH_WAKER_PTR: AtomicUsize = AtomicUsize::new(0);
static HOST_WATCH_WAKER_FN: AtomicUsize = AtomicUsize::new(0);
static HOST_WATCH_WAKER_DROP: AtomicUsize = AtomicUsize::new(0);
static HOST_WATCH_ACTIVE_GPU: AtomicBool = AtomicBool::new(false);
static HOST_WATCH_PARKED_PTR: AtomicUsize = AtomicUsize::new(0);

#[inline]
fn host_watch_lock() {
    while HOST_WATCH_LOCK
        .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
        .is_err()
    {
        std::hint::spin_loop();
    }
}

#[inline]
fn host_watch_unlock() {
    HOST_WATCH_LOCK.store(false, Ordering::Release);
}

static HOST_TITLE_FN: AtomicUsize = AtomicUsize::new(0);

#[unsafe(no_mangle)]
pub extern "C" fn rt_host_register_title_fn(cb: *mut u8) {
    HOST_TITLE_FN.store(cb as usize, Ordering::Release);
}

pub fn host_set_window_title(win_handle: *mut u8, title: &str) {
    let p = HOST_TITLE_FN.load(Ordering::Acquire);
    if p != 0 && !win_handle.is_null() {
        let cb: extern "C" fn(*mut u8, *const u8, i64) = unsafe { std::mem::transmute(p) };
        cb(win_handle, title.as_ptr(), title.len() as i64);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_host_set_ctx(ctx: *mut u8) {
    HOST_CTX.store(ctx as usize, Ordering::Release);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_host_get_ctx() -> *mut u8 {
    HOST_CTX.load(Ordering::Acquire) as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_host_register_dispatch(
    sync_fn: *mut u8,
    async_fn: *mut u8,
    active: i32,
) {
    HOST_DISPATCH_SYNC.store(sync_fn as usize, Ordering::Release);
    HOST_DISPATCH_ASYNC.store(async_fn as usize, Ordering::Release);
    HOST_OFFTHREAD_ACTIVE.store(active != 0, Ordering::Release);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_host_is_offthread_active() -> i32 {
    i32::from(HOST_OFFTHREAD_ACTIVE.load(Ordering::Acquire))
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_host_dispatch_main_sync(f: extern "C" fn(*mut u8), data: *mut u8) {
    let p = HOST_DISPATCH_SYNC.load(Ordering::Acquire);
    if p != 0 {
        let df: extern "C" fn(extern "C" fn(*mut u8), *mut u8) = unsafe { std::mem::transmute(p) };
        df(f, data);
    } else {
        f(data);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_host_dispatch_main_async(f: extern "C" fn(*mut u8), data: *mut u8) {
    let p = HOST_DISPATCH_ASYNC.load(Ordering::Acquire);
    if p != 0 {
        let df: extern "C" fn(extern "C" fn(*mut u8), *mut u8) = unsafe { std::mem::transmute(p) };
        df(f, data);
    } else {
        rt_host_dispatch_main_sync(f, data);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_host_claim_app_launched() -> i32 {
    i32::from(!HOST_APP_LAUNCHED.swap(true, Ordering::AcqRel))
}

pub fn host_watch_request_reload() {
    HOST_WATCH_RELOAD.store(true, Ordering::Release);
    host_watch_lock();
    let wp = HOST_WATCH_WAKER_PTR.load(Ordering::Relaxed);
    let wf = HOST_WATCH_WAKER_FN.load(Ordering::Relaxed);
    if wp != 0 && wf != 0 {
        let f: extern "C" fn(*mut u8) = unsafe { std::mem::transmute(wf) };
        f(wp as *mut u8);
    }
    host_watch_unlock();
}

pub fn host_watch_clear_reload() {
    HOST_WATCH_RELOAD.store(false, Ordering::Release);
}

pub fn host_watch_reload_requested() -> bool {
    HOST_WATCH_RELOAD.load(Ordering::Acquire)
}

pub fn host_watch_clear_waker() {
    rt_watch_set_active_waker(std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), 0);
}

pub fn host_watch_clear_parked() {
    host_watch_lock();
    HOST_WATCH_PARKED_PTR.store(0, Ordering::Release);
    host_watch_unlock();
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_watch_is_reloading() -> i32 {
    i32::from(HOST_WATCH_RELOAD.load(Ordering::Acquire))
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_watch_set_active_waker(
    waker_ptr: *mut u8,
    wake_fn: *mut u8,
    drop_fn: *mut u8,
    is_gpu: i32,
) {
    host_watch_lock();
    let old_ptr = HOST_WATCH_WAKER_PTR.swap(waker_ptr as usize, Ordering::AcqRel);
    let old_drop = HOST_WATCH_WAKER_DROP.swap(drop_fn as usize, Ordering::AcqRel);
    HOST_WATCH_WAKER_FN.store(wake_fn as usize, Ordering::Release);
    HOST_WATCH_ACTIVE_GPU.store(is_gpu != 0, Ordering::Relaxed);
    host_watch_unlock();
    if old_ptr != 0 && old_drop != 0 {
        let f: extern "C" fn(*mut u8) = unsafe { std::mem::transmute(old_drop) };
        f(old_ptr as *mut u8);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_watch_take_parked() -> *mut u8 {
    host_watch_lock();
    let ptr = HOST_WATCH_PARKED_PTR.swap(0, Ordering::AcqRel);
    host_watch_unlock();
    ptr as *mut u8
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_watch_park_window(handle: *mut u8) -> i32 {
    host_watch_lock();
    let parked = HOST_WATCH_PARKED_PTR
        .compare_exchange(0, handle as usize, Ordering::AcqRel, Ordering::Relaxed)
        .is_ok();
    host_watch_unlock();
    i32::from(parked)
}

/// Allocates a `Shared[T]` block: `[refcount: AtomicUsize, pad..., payload: T]`.
/// Returns a pointer directly to `payload` (at `base + header_size`, where `header_size = align.max(8)`).
#[unsafe(no_mangle)]
pub extern "C" fn rt_shared_new(size: u64, align: u64) -> *mut u8 {
    let a = (align as usize).max(8);
    let total = a + (size as usize).max(1);
    let base = unsafe { alloc_checked(total, a) };
    unsafe {
        (*(base as *mut AtomicUsize)).store(1, Ordering::Relaxed);
        base.add(a)
    }
}

/// Increments the atomic reference count of a `Shared[T]` handle and returns the same payload pointer.
#[unsafe(no_mangle)]
pub extern "C" fn rt_shared_clone(ptr: *mut u8, header_size: u64) -> *mut u8 {
    if !ptr.is_null() {
        unsafe {
            let base = ptr.sub(header_size as usize);
            if (*(base as *const AtomicUsize)).fetch_add(1, Ordering::Relaxed)
                > isize::MAX as usize
            {
                eprintln!("neoc runtime abort: Shared refcount overflow");
                std::process::abort();
            }
        }
    }
    ptr
}

/// Decrements the atomic reference count of a `Shared[T]` handle.
/// Returns `1` if the count reached `0` (caller must drop `T` and call `rt_shared_free`), else `0`.
#[unsafe(no_mangle)]
pub extern "C" fn rt_shared_dec(ptr: *mut u8, header_size: u64) -> u8 {
    if ptr.is_null() {
        return 0;
    }
    unsafe {
        let base = ptr.sub(header_size as usize);
        if (*(base as *const AtomicUsize)).fetch_sub(1, Ordering::Release) == 1 {
            std::sync::atomic::fence(Ordering::Acquire);
            1
        } else {
            0
        }
    }
}

/// Frees the backing allocation of a `Shared[T]` handle after `T` has been dropped.
#[unsafe(no_mangle)]
pub extern "C" fn rt_shared_free(ptr: *mut u8, size: u64, align: u64) {
    if ptr.is_null() {
        return;
    }
    let a = (align as usize).max(8);
    let total = a + (size as usize).max(1);
    let layout = Layout::from_size_align(total, a).expect("invalid Shared[T] layout");
    unsafe {
        let base = ptr.sub(a);
        dealloc(base, layout);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_wait_32(ptr: *mut u8, expected: u32) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        let cell = &*(ptr as *const AtomicU32);
        if cell.load(Ordering::Acquire) != expected {
            return;
        }
        let slot = atomic_park_slot(ptr);
        let key = ptr as usize;
        let cur = std::thread::current();
        loop {
            let notified = AtomicBool::new(false);
            let flag_ptr: *const AtomicBool = &notified;
            {
                let mut q = slot.queue.lock().unwrap();
                slot.waiters.fetch_add(1, Ordering::Relaxed);
                std::sync::atomic::fence(Ordering::SeqCst);
                if cell.load(Ordering::Acquire) != expected {
                    slot.waiters.fetch_sub(1, Ordering::Relaxed);
                    return;
                }
                q.push(ParkWaiter {
                    key,
                    thread: cur.clone(),
                    notified: flag_ptr,
                });
            }
            std::thread::park();
            if !notified.load(Ordering::Acquire) {
                let mut q = slot.queue.lock().unwrap();
                if !notified.load(Ordering::Acquire) {
                    let mut i = 0;
                    while i < q.len() {
                        if q[i].notified == flag_ptr {
                            q.swap_remove(i);
                            slot.waiters.fetch_sub(1, Ordering::Relaxed);
                            break;
                        }
                        i += 1;
                    }
                }
            }
            if cell.load(Ordering::Acquire) != expected {
                return;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_wait_timeout_32(ptr: *mut u8, expected: u32, timeout_ms: i32) -> u8 {
    if ptr.is_null() {
        return 0;
    }
    if timeout_ms < 0 {
        rt_atomic_wait_32(ptr, expected);
        return 1;
    }
    unsafe {
        let cell = &*(ptr as *const AtomicU32);
        if cell.load(Ordering::Acquire) != expected {
            return 1;
        }
        if timeout_ms == 0 {
            return 0;
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_millis(timeout_ms as u64);
        let slot = atomic_park_slot(ptr);
        let key = ptr as usize;
        let cur = std::thread::current();
        loop {
            let now = std::time::Instant::now();
            if now >= deadline {
                return u8::from(cell.load(Ordering::Acquire) != expected);
            }
            let rem = deadline.saturating_duration_since(now);
            let notified = AtomicBool::new(false);
            let flag_ptr: *const AtomicBool = &notified;
            {
                let mut q = slot.queue.lock().unwrap();
                slot.waiters.fetch_add(1, Ordering::Relaxed);
                std::sync::atomic::fence(Ordering::SeqCst);
                if cell.load(Ordering::Acquire) != expected {
                    slot.waiters.fetch_sub(1, Ordering::Relaxed);
                    return 1;
                }
                q.push(ParkWaiter {
                    key,
                    thread: cur.clone(),
                    notified: flag_ptr,
                });
            }
            std::thread::park_timeout(rem);
            if !notified.load(Ordering::Acquire) {
                let mut q = slot.queue.lock().unwrap();
                if !notified.load(Ordering::Acquire) {
                    let mut i = 0;
                    while i < q.len() {
                        if q[i].notified == flag_ptr {
                            q.swap_remove(i);
                            slot.waiters.fetch_sub(1, Ordering::Relaxed);
                            break;
                        }
                        i += 1;
                    }
                }
            }
            if cell.load(Ordering::Acquire) != expected {
                return 1;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_notify_one_32(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    std::sync::atomic::fence(Ordering::SeqCst);
    let slot = atomic_park_slot(ptr);
    if slot.waiters.load(Ordering::Relaxed) == 0 {
        return;
    }
    let key = ptr as usize;
    let mut wake: Option<std::thread::Thread> = None;
    {
        let mut q = slot.queue.lock().unwrap();
        let mut i = 0;
        while i < q.len() {
            if q[i].key == key {
                let w = q.remove(i);
                slot.waiters.fetch_sub(1, Ordering::Relaxed);
                unsafe { (*w.notified).store(true, Ordering::Release) };
                wake = Some(w.thread);
                break;
            }
            i += 1;
        }
    }
    if let Some(t) = wake {
        t.unpark();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_notify_all_32(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    std::sync::atomic::fence(Ordering::SeqCst);
    let slot = atomic_park_slot(ptr);
    if slot.waiters.load(Ordering::Relaxed) == 0 {
        return;
    }
    let key = ptr as usize;
    let mut batch: [Option<std::thread::Thread>; 8] = [const { None }; 8];
    let mut n = 0usize;
    let mut overflow: Vec<std::thread::Thread> = Vec::new();
    {
        let mut q = slot.queue.lock().unwrap();
        let mut i = 0;
        while i < q.len() {
            if q[i].key == key {
                let w = q.swap_remove(i);
                slot.waiters.fetch_sub(1, Ordering::Relaxed);
                unsafe { (*w.notified).store(true, Ordering::Release) };
                if n < batch.len() {
                    batch[n] = Some(w.thread);
                    n += 1;
                } else {
                    overflow.push(w.thread);
                }
            } else {
                i += 1;
            }
        }
    }
    for slot_t in &mut batch[..n] {
        if let Some(t) = slot_t.take() {
            t.unpark();
        }
    }
    for t in overflow {
        t.unpark();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_wake_32(ptr: *mut u8) {
    if ptr.is_null() {
        return;
    }
    unsafe {
        (*(ptr as *const AtomicU32)).fetch_add(1, Ordering::SeqCst);
    }
    rt_atomic_notify_one_32(ptr);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_atomic_wake_32_fn() -> *mut u8 {
    rt_atomic_wake_32 as *const () as *mut u8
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
    slots: [std::cell::UnsafeCell<NeoVec>; 3],
    refcount: AtomicU32,
    back_idx: CachePadded<Cell<u8>>,
    staging: CachePadded<AtomicU8>, // bits 0..2 = slot index (0..3), bit 2 (0x4) = dirty
    front_idx: CachePadded<Cell<u8>>,
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_new_vec(elem_size: u64) -> *mut u8 {
    let (_, align) = vec_elem_layout(elem_size);
    let empty_ptr = align as *mut u8;
    let tb = Box::new(NeoTripleBuffer {
        is_table: false,
        elem_size,
        slots: [
            std::cell::UnsafeCell::new(NeoVec { ptr: empty_ptr, len: 0, cap: 0 }),
            std::cell::UnsafeCell::new(NeoVec { ptr: empty_ptr, len: 0, cap: 0 }),
            std::cell::UnsafeCell::new(NeoVec { ptr: empty_ptr, len: 0, cap: 0 }),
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
            std::cell::UnsafeCell::new(NeoVec { ptr: t0, len: 0, cap: 0 }),
            std::cell::UnsafeCell::new(NeoVec { ptr: t1, len: 0, cap: 0 }),
            std::cell::UnsafeCell::new(NeoVec { ptr: t2, len: 0, cap: 0 }),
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
                        let s = slot.get_mut();
                        if !s.ptr.is_null() {
                            rt_table_drop(s.ptr);
                            s.ptr = std::ptr::null_mut();
                        }
                    }
                } else {
                    let esz = boxed.elem_size;
                    for slot in &mut boxed.slots {
                        rt_vec_drop(slot.get_mut() as *mut NeoVec, esz);
                    }
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_back_ptr(ptr: *mut u8) -> *mut u8 {
    unsafe {
        let tb = &*(ptr as *const NeoTripleBuffer);
        let idx = tb.back_idx.0.get() as usize;
        let slot = tb.slots[idx].get();
        if tb.is_table {
            (*slot).ptr
        } else {
            slot as *mut u8
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_triple_front_ptr(ptr: *mut u8) -> *mut u8 {
    unsafe {
        let tb = &*(ptr as *const NeoTripleBuffer);
        let idx = tb.front_idx.0.get() as usize;
        let slot = tb.slots[idx].get();
        if tb.is_table {
            (*slot).ptr
        } else {
            slot as *mut u8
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
pub extern "C" fn rt_clock_unix_seconds() -> i64 {
    match std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        Ok(d) => d.as_secs() as i64,
        Err(e) => -(e.duration().as_secs() as i64),
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_clock_utc_offset() -> i64 {
    #[cfg(windows)]
    {
        #[repr(C)]
        struct SystemTimeWin {
            year: u16,
            month: u16,
            dow: u16,
            day: u16,
            hour: u16,
            minute: u16,
            second: u16,
            ms: u16,
        }
        #[repr(C)]
        struct TimeZoneInfoWin {
            bias: i32,
            standard_name: [u16; 32],
            standard_date: SystemTimeWin,
            standard_bias: i32,
            daylight_name: [u16; 32],
            daylight_date: SystemTimeWin,
            daylight_bias: i32,
        }
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetTimeZoneInformation(lpTimeZoneInformation: *mut TimeZoneInfoWin) -> u32;
        }
        let mut tzi = std::mem::MaybeUninit::<TimeZoneInfoWin>::zeroed();
        let id = unsafe { GetTimeZoneInformation(tzi.as_mut_ptr()) };
        if id == 0xFFFF_FFFF {
            return 0;
        }
        let tzi = unsafe { tzi.assume_init() };
        let extra = match id {
            1 => tzi.standard_bias,
            2 => tzi.daylight_bias,
            _ => 0,
        };
        -((tzi.bias as i64) + (extra as i64)) * 60
    }
    #[cfg(unix)]
    {
        #[repr(C)]
        struct Tm {
            tm_sec: i32,
            tm_min: i32,
            tm_hour: i32,
            tm_mday: i32,
            tm_mon: i32,
            tm_year: i32,
            tm_wday: i32,
            tm_yday: i32,
            tm_isdst: i32,
            tm_gmtoff: isize,
            tm_zone: *const i8,
        }
        unsafe extern "C" {
            fn time(tloc: *mut i64) -> i64;
            fn localtime_r(timep: *const i64, result: *mut Tm) -> *mut Tm;
        }
        let now = unsafe { time(std::ptr::null_mut()) };
        let mut tm = std::mem::MaybeUninit::<Tm>::zeroed();
        let res = unsafe { localtime_r(&now, tm.as_mut_ptr()) };
        if res.is_null() {
            return 0;
        }
        unsafe { tm.assume_init().tm_gmtoff as i64 }
    }
    #[cfg(not(any(windows, unix)))]
    {
        0
    }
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
    let spec = if spec_len == 0 || spec_ptr.is_null() {
        ""
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(spec_ptr, spec_len as usize) };
        std::str::from_utf8(bytes).unwrap_or("")
    };
    let s = format_i64_spec(spec, v);
    emit_print(format_args!("{s}"));
}

/// Formats a float with a Neolang `%` specifier (`%.2`, etc.).
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_fmt_f64(spec_ptr: *const u8, spec_len: u64, v: f64) {
    let spec = if spec_len == 0 || spec_ptr.is_null() {
        ""
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(spec_ptr, spec_len as usize) };
        std::str::from_utf8(bytes).unwrap_or("")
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
pub extern "C" fn rt_print_u64(v: u64) {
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
pub extern "C" fn rt_print_char(cp: u32) {
    let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
    emit_print(format_args!("{ch}"));
}
#[unsafe(no_mangle)]
pub extern "C" fn rt_print_str(ptr: *const u8, len: u64) {
    if len == 0 || ptr.is_null() {
        return;
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    match std::str::from_utf8(bytes) {
        Ok(s) => emit_print(format_args!("{s}")),
        Err(_) => {
            let lossy = String::from_utf8_lossy(bytes);
            emit_print(format_args!("{lossy}"));
        }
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

fn trap_runtime(code: &str, loc: &str, detail: &str) -> ! {
    use std::io::IsTerminal;
    let plain = if loc.is_empty() {
        format!("error[{code}]: {detail}")
    } else {
        format!("error[{code}]: {detail}\n  --> {loc}")
    };
    let jmp = TEST_JMP_BUF.with(|c| c.get());
    if !jmp.is_null() {
        fail_active_test_or_panic(plain);
    }
    let use_color = std::io::stderr().is_terminal() && std::env::var_os("NO_COLOR").is_none();
    if use_color {
        if loc.is_empty() {
            eprintln!("\x1b[1;31merror[{code}]\x1b[0m\x1b[1m: {detail}\x1b[0m");
        } else {
            eprintln!(
                "\x1b[1;31merror[{code}]\x1b[0m\x1b[1m: {detail}\x1b[0m\n  \x1b[1;34m-->\x1b[0m {loc}"
            );
        }
    } else {
        eprintln!("{plain}");
    }
    std::process::exit(1);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_bounds() -> ! {
    trap_runtime("runtime.bounds", "", "index out of bounds");
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_bounds_at(
    loc_ptr: *const u8,
    loc_len: u64,
    idx: i64,
    len: i64,
) -> ! {
    let loc = if !loc_ptr.is_null() && loc_len > 0 {
        let bytes = unsafe { std::slice::from_raw_parts(loc_ptr, loc_len as usize) };
        std::str::from_utf8(bytes).unwrap_or("")
    } else {
        ""
    };
    let detail = if len >= 0 {
        format!("index out of bounds: the len is {len} but the index is {idx}")
    } else {
        "index out of bounds".to_string()
    };
    trap_runtime("runtime.bounds", loc, &detail);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_bounds_loc(
    file_cstr: *const u8,
    packed_line_col: u64,
    idx: i64,
    len: i64,
) -> ! {
    let file = if !file_cstr.is_null() {
        let mut n = 0usize;
        unsafe {
            while *file_cstr.add(n) != 0 {
                n += 1;
            }
            std::str::from_utf8(std::slice::from_raw_parts(file_cstr, n)).unwrap_or("")
        }
    } else {
        ""
    };
    let line = packed_line_col >> 12;
    let col = packed_line_col & 0xFFF;
    let loc = if line == 0 {
        String::new()
    } else if !file.is_empty() {
        format!("{file}:{line}:{col}")
    } else {
        format!("line {line}:{col}")
    };
    let detail = if len >= 0 {
        format!("index out of bounds: the len is {len} but the index is {idx}")
    } else {
        "index out of bounds".to_string()
    };
    trap_runtime("runtime.bounds", &loc, &detail);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_contract_loc(
    file_cstr: *const u8,
    packed_line_col: u64,
    msg_cstr: *const u8,
) -> ! {
    let file = if !file_cstr.is_null() {
        let mut n = 0usize;
        unsafe {
            while *file_cstr.add(n) != 0 {
                n += 1;
            }
            std::str::from_utf8(std::slice::from_raw_parts(file_cstr, n)).unwrap_or("")
        }
    } else {
        ""
    };
    let msg = if !msg_cstr.is_null() {
        let mut n = 0usize;
        unsafe {
            while *msg_cstr.add(n) != 0 {
                n += 1;
            }
            std::str::from_utf8(std::slice::from_raw_parts(msg_cstr, n))
                .unwrap_or("contract violation")
        }
    } else {
        "contract violation"
    };
    let line = packed_line_col >> 12;
    let col = packed_line_col & 0xFFF;
    let loc = if line == 0 {
        String::new()
    } else if !file.is_empty() {
        format!("{file}:{line}:{col}")
    } else {
        format!("line {line}:{col}")
    };
    trap_runtime("runtime.contract", &loc, msg);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_div_zero() -> ! {
    trap_runtime("runtime.div_zero", "", "integer division or modulo by zero");
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_overflow() -> ! {
    trap_runtime("runtime.overflow", "", "integer arithmetic overflow");
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_utf8() -> ! {
    trap_runtime("runtime.utf8", "", "byte index is not a UTF-8 char boundary");
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_trap_utf8_loc(
    file_cstr: *const u8,
    packed_line_col: u64,
    idx: i64,
    len: i64,
) -> ! {
    let file = if !file_cstr.is_null() {
        let mut n = 0usize;
        unsafe {
            while *file_cstr.add(n) != 0 {
                n += 1;
            }
            std::str::from_utf8(std::slice::from_raw_parts(file_cstr, n)).unwrap_or("")
        }
    } else {
        ""
    };
    let line = packed_line_col >> 12;
    let col = packed_line_col & 0xFFF;
    let loc = if line == 0 {
        String::new()
    } else if !file.is_empty() {
        format!("{file}:{line}:{col}")
    } else {
        format!("line {line}:{col}")
    };
    let detail = if len >= 0 {
        format!("byte index {idx} is not a UTF-8 char boundary (len is {len})")
    } else {
        "byte index is not a UTF-8 char boundary".to_string()
    };
    trap_runtime("runtime.utf8", &loc, &detail);
}

// ---------------------------------------------------------------------------
// 6b. Built-In Smart `assert(...)` Diffing & `@test` Recovery (`spec/09`)
// ---------------------------------------------------------------------------

use std::cell::{Cell, RefCell};

thread_local! {
    static FMT_CAPTURE_DEPTH: Cell<u32> = const { Cell::new(0) };
    static FMT_CAPTURE_STACK: RefCell<Vec<String>> = const { RefCell::new(Vec::new()) };
    static TEST_JMP_BUF: Cell<*mut u8> = const { Cell::new(std::ptr::null_mut()) };
    static TEST_FAILURE_MSG: RefCell<Option<String>> = const { RefCell::new(None) };
}

fn emit_print(args: std::fmt::Arguments<'_>) {
    if FMT_CAPTURE_DEPTH.get() == 0 {
        print!("{args}");
        return;
    }
    FMT_CAPTURE_STACK.with(|st| {
        if let Some(top) = st.borrow_mut().last_mut() {
            use std::fmt::Write;
            let _ = top.write_fmt(args);
        } else {
            print!("{args}");
        }
    });
}

fn fmt_capture_pop() -> String {
    let d = FMT_CAPTURE_DEPTH.get();
    if d == 0 {
        return String::new();
    }
    FMT_CAPTURE_DEPTH.set(d - 1);
    FMT_CAPTURE_STACK
        .with(|st| st.borrow_mut().pop())
        .unwrap_or_default()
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
        let Some(new_len) = cur_len.checked_add(len) else {
            eprintln!("neoc runtime abort: String length overflow");
            std::process::abort();
        };
        let old_ptr = (*s).ptr as usize;
        let old_cap = (*s).cap as usize;
        let src_addr = ptr as usize;
        let alias_off = if old_cap > 0
            && src_addr >= old_ptr
            && src_addr < old_ptr.saturating_add(old_cap)
        {
            Some(src_addr - old_ptr)
        } else {
            None
        };
        if new_len > (*s).cap {
            rt_vec_reserve(s, 1, new_len);
        }
        let dst = (*s).ptr.add(cur_len as usize);
        if let Some(off) = alias_off {
            std::ptr::copy((*s).ptr.add(off), dst, len as usize);
        } else {
            std::ptr::copy_nonoverlapping(ptr, dst, len as usize);
        }
        (*s).len = new_len;
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_string_push_char(s: *mut NeoVec, cp: u32) {
    let Some(ch) = char::from_u32(cp) else {
        return;
    };
    let mut buf = [0u8; 4];
    let enc = ch.encode_utf8(&mut buf);
    rt_string_push_str(s, enc.as_ptr(), enc.len() as u64);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_string_pop_char(s: *mut NeoVec, out_cp: *mut u32) -> u8 {
    if s.is_null() {
        return 0;
    }
    unsafe {
        let len = (*s).len as usize;
        if len == 0 {
            return 0;
        }
        let data = (*s).ptr;
        let mut start = len - 1;
        while start > 0 && (*data.add(start) & 0xC0) == 0x80 {
            start -= 1;
        }
        let mut cp: u32 = 0;
        rt_str_next_char(data, len as u64, start as u64, &mut cp);
        (*s).len = start as u64;
        if !out_cp.is_null() {
            *out_cp = cp;
        }
        1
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
    if len == 0 || ptr.is_null() {
        return len.wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    let bytes = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    map_hash_bytes(bytes)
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
            1 as *const u8
        } else {
            data.add(start)
        };
        *out_str = line_ptr as usize as u64;
        *out_str.add(1) = (trim - start) as u64;
    }
    if end < total { (end + 1) as u64 } else { total as u64 }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_str_from_utf8(ptr: *const u8, len: u64) -> u8 {
    if len == 0 {
        return 1;
    }
    if ptr.is_null() {
        return 0;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len as usize) };
    u8::from(std::str::from_utf8(slice).is_ok())
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_string_from_utf8(bytes: *const NeoVec) -> u8 {
    if bytes.is_null() {
        return 0;
    }
    unsafe {
        let b = &*bytes;
        rt_str_from_utf8(b.ptr, b.len)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_begin() {
    FMT_CAPTURE_STACK.with(|st| st.borrow_mut().push(String::new()));
    FMT_CAPTURE_DEPTH.set(FMT_CAPTURE_DEPTH.get() + 1);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_end_string(out: *mut NeoVec) {
    let buf = fmt_capture_pop();
    rt_vec_new(out);
    if !buf.is_empty() {
        rt_string_push_str(out, buf.as_ptr(), buf.len() as u64);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fmt_end_push(dst: *mut NeoVec) {
    let buf = fmt_capture_pop();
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
    let buf = fmt_capture_pop();
    let len = buf.len() as u64;
    let dst_ptr = if len > 0 {
        unsafe {
            let p = region_alloc_raw(reg, len, 1);
            std::ptr::copy_nonoverlapping(buf.as_ptr(), p, buf.len());
            p as *const u8
        }
    } else {
        1 as *const u8
    };
    unsafe {
        (*out).ptr = dst_ptr;
        (*out).len = len;
    }
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
struct JitTestCtx {
    fn_ptr: usize,
    sret_ptr: *mut u8,
}

#[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
extern "C" fn jit_test_entry(ctx: *mut u8) {
    unsafe {
        let c = &*(ctx as *const JitTestCtx);
        if !c.sret_ptr.is_null() {
            let f: extern "C" fn(*mut u8) = std::mem::transmute(c.fn_ptr);
            f(c.sret_ptr);
        } else {
            let f: extern "C" fn() = std::mem::transmute(c.fn_ptr);
            f();
        }
    }
}

fn fail_active_test_or_panic(msg: String) -> ! {
    FMT_CAPTURE_DEPTH.set(0);
    FMT_CAPTURE_STACK.with(|st| st.borrow_mut().clear());
    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        let jmp = TEST_JMP_BUF.with(|c| c.get());
        if !jmp.is_null() {
            TEST_FAILURE_MSG.with(|f| *f.borrow_mut() = Some(msg));
            unsafe {
                fault_asm::neort_fault_restore(jmp as *mut fault_asm::FaultJmpBuf);
            }
        }
    }
    eprintln!("{msg}");
    std::process::exit(1);
}

/// Executes a zero-argument JIT `@test` function (`fn()` or `fn() -> Result[void, E]`),
/// catching failed `assert(...)` calls and runtime traps cleanly without crashing the host process.
/// When `result_size` is `Some(sz)`, passes a zeroed `sret` buffer for `Result[void, E]` and
/// checks the tag byte (`0 = Ok`, `1 = Err`).
pub fn run_jit_test_catching(fn_ptr: usize, result_size: Option<usize>) -> Result<(), String> {
    TEST_FAILURE_MSG.with(|f| *f.borrow_mut() = None);
    FMT_CAPTURE_DEPTH.set(0);
    FMT_CAPTURE_STACK.with(|st| st.borrow_mut().clear());

    let mut sret_buf = result_size.map(|sz| vec![0u8; sz.max(16)]);

    #[cfg(any(target_arch = "aarch64", target_arch = "x86_64"))]
    {
        let mut jmp_buf = fault_asm::FaultJmpBuf::zeroed();
        let jmp_ptr = &mut jmp_buf as *mut fault_asm::FaultJmpBuf as *mut u8;
        let prev_jmp = TEST_JMP_BUF.with(|c| c.replace(jmp_ptr));
        let mut ctx = JitTestCtx {
            fn_ptr,
            sret_ptr: sret_buf
                .as_mut()
                .map_or(std::ptr::null_mut(), |b| b.as_mut_ptr()),
        };
        let _ok = unsafe {
            fault_asm::neort_fault_trampoline(
                jit_test_entry,
                &mut ctx as *mut JitTestCtx as *mut u8,
                &mut jmp_buf,
                std::ptr::null_mut(),
            )
        };
        TEST_JMP_BUF.with(|c| c.set(prev_jmp));
    }
    #[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
    unsafe {
        if let Some(ref mut buf) = sret_buf {
            let f: extern "C" fn(*mut u8) = std::mem::transmute(fn_ptr);
            f(buf.as_mut_ptr());
        } else {
            let f: extern "C" fn() = std::mem::transmute(fn_ptr);
            f();
        }
    }

    FMT_CAPTURE_DEPTH.set(0);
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
    fmt_capture_pop()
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
    I8, I16, I32, I64, U8, U16, U32, U64, F32, F64, Bool, Str, Char,
    Struct { name: String, fields: Vec<(String, u32, AssertTypeDesc)> },
    Enum { name: String, tag_size: u8, variants: Vec<(String, i64)> },
    Slice { elem_size: u32, elem: Box<AssertTypeDesc> },
    Array { len: u32, elem_size: u32, elem: Box<AssertTypeDesc> },
    Tuple(Vec<(u32, AssertTypeDesc)>),
    Ptr,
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
        17 => AssertTypeDesc::Tuple(
            (0..r.read_u32())
                .map(|_| (r.read_u32(), decode_type_desc(r)))
                .collect(),
        ),
        18 => AssertTypeDesc::Ptr,
        19 => AssertTypeDesc::Char,
        _ => AssertTypeDesc::Unknown { size: r.read_u32() },
    }
}

unsafe fn fmt_seq_into(
    elem: &AssertTypeDesc,
    data: *const u8,
    len: usize,
    elem_size: u32,
    out: &mut String,
) {
    use std::fmt::Write;
    let show = len.min(8);
    out.push('[');
    for i in 0..show {
        if i > 0 {
            out.push_str(", ");
        }
        unsafe { fmt_value_into(elem, data.add(i * elem_size as usize), out) };
    }
    if len > show {
        let _ = write!(out, ", ... ({len} total)");
    }
    out.push(']');
}

unsafe fn fmt_value_into(desc: &AssertTypeDesc, ptr: *const u8, out: &mut String) {
    use std::fmt::Write;
    if ptr.is_null() {
        out.push_str("<null>");
        return;
    }
    macro_rules! fmt_scalar {
        ($t:ty) => {{
            let _ = write!(out, "{}", std::ptr::read_unaligned(ptr as *const $t));
        }};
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
            AssertTypeDesc::Bool => out.push_str(if *ptr != 0 { "true" } else { "false" }),
            AssertTypeDesc::Char => {
                let cp = std::ptr::read_unaligned(ptr as *const u32);
                let ch = char::from_u32(cp).unwrap_or('\u{FFFD}');
                let _ = write!(out, "'{ch}'");
            }
            AssertTypeDesc::Str => {
                let data = std::ptr::read_unaligned(ptr as *const *const u8);
                let len = std::ptr::read_unaligned(ptr.add(8) as *const u64) as usize;
                let s = if data.is_null() || len == 0 {
                    ""
                } else {
                    std::str::from_utf8(std::slice::from_raw_parts(data, len)).unwrap_or("<utf8>")
                };
                out.push('"');
                out.push_str(s);
                out.push('"');
            }
            AssertTypeDesc::Enum {
                name,
                tag_size,
                variants,
            } => {
                let tag: i64 = match tag_size {
                    1 => std::ptr::read_unaligned(ptr as *const i8) as i64,
                    2 => std::ptr::read_unaligned(ptr as *const i16) as i64,
                    4 => std::ptr::read_unaligned(ptr as *const i32) as i64,
                    _ => std::ptr::read_unaligned(ptr as *const i64),
                };
                if let Some((vname, _)) = variants.iter().find(|(_, t)| *t == tag) {
                    let _ = write!(out, "{name}.{vname}");
                } else {
                    let _ = write!(out, "{name}({tag})");
                }
            }
            AssertTypeDesc::Struct { name, fields } => {
                out.push_str(name);
                out.push('(');
                for (i, (fname, off, fdesc)) in fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    out.push_str(fname);
                    out.push_str(": ");
                    fmt_value_into(fdesc, ptr.add(*off as usize), out);
                }
                out.push(')');
            }
            AssertTypeDesc::Slice { elem_size, elem } => {
                let data = std::ptr::read_unaligned(ptr as *const *const u8);
                let len = std::ptr::read_unaligned(ptr.add(8) as *const u64) as usize;
                fmt_seq_into(elem, data, len, *elem_size, out);
            }
            AssertTypeDesc::Array {
                len,
                elem_size,
                elem,
            } => fmt_seq_into(elem, ptr, *len as usize, *elem_size, out),
            AssertTypeDesc::Tuple(elems) => {
                out.push('(');
                for (i, (off, edesc)) in elems.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    fmt_value_into(edesc, ptr.add(*off as usize), out);
                }
                if elems.len() == 1 {
                    out.push(',');
                }
                out.push(')');
            }
            AssertTypeDesc::Ptr => {
                let addr = std::ptr::read_unaligned(ptr as *const u64);
                let _ = write!(out, "0x{addr:x}");
            }
            AssertTypeDesc::Unknown { size } => {
                let _ = write!(out, "<value ({size} bytes)>");
            }
        }
    }
}

unsafe fn format_value_desc(desc: &AssertTypeDesc, ptr: *const u8) -> String {
    let mut out = String::new();
    unsafe { fmt_value_into(desc, ptr, &mut out) };
    out
}

unsafe fn read_numeric_diff(desc: &AssertTypeDesc, lp: *const u8, rp: *const u8) -> Option<String> {
    macro_rules! diff {
        ($t:ty, $wide:ty) => {{
            let d = (std::ptr::read_unaligned(lp as *const $t) as $wide)
                - (std::ptr::read_unaligned(rp as *const $t) as $wide);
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
pub extern "C" fn rt_print_debug_val(meta_ptr: *const u8, meta_len: u64, val_ptr: *const u8) {
    let bytes = unsafe { std::slice::from_raw_parts(meta_ptr, meta_len as usize) };
    let mut r = MetaReader(bytes);
    let desc = decode_type_desc(&mut r);
    let formatted = unsafe { format_value_desc(&desc, val_ptr) };
    emit_print(format_args!("{formatted}"));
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
                let ldata = std::ptr::read_unaligned(lhs_ptr as *const *const u8);
                let llen = std::ptr::read_unaligned(lhs_ptr.add(8) as *const u64) as usize;
                let rdata = std::ptr::read_unaligned(rhs_ptr as *const *const u8);
                let rlen = std::ptr::read_unaligned(rhs_ptr.add(8) as *const u64) as usize;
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

#[derive(Clone, Copy)]
pub struct WorkItem {
    pub func: fn(*mut u8, usize),
    pub ctx: *mut u8,
    pub arg: usize,
}

unsafe impl Send for WorkItem {}

const WORK_RING_CAP: usize = 256;
const WORK_RING_MASK: usize = WORK_RING_CAP - 1;

struct RingSlot {
    seq: AtomicUsize,
    val: std::cell::UnsafeCell<std::mem::MaybeUninit<WorkItem>>,
}

/// Bounded lock-free MPMC ring buffer (Vyukov sequence-numbered slots).
struct WorkRing {
    head: CachePadded<AtomicUsize>,
    tail: CachePadded<AtomicUsize>,
    slots: Box<[RingSlot; WORK_RING_CAP]>,
}

unsafe impl Sync for WorkRing {}
unsafe impl Send for WorkRing {}

impl WorkRing {
    fn new() -> Self {
        let slots: Box<[RingSlot; WORK_RING_CAP]> = Box::new(std::array::from_fn(|i| RingSlot {
            seq: AtomicUsize::new(i),
            val: std::cell::UnsafeCell::new(std::mem::MaybeUninit::uninit()),
        }));
        Self {
            head: CachePadded(AtomicUsize::new(0)),
            tail: CachePadded(AtomicUsize::new(0)),
            slots,
        }
    }

    #[inline]
    fn try_push(&self, item: WorkItem) -> bool {
        let mut pos = self.tail.0.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & WORK_RING_MASK];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq.wrapping_sub(pos) as isize;
            if diff == 0 {
                match self.tail.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        unsafe {
                            (*slot.val.get()).write(item);
                        }
                        slot.seq.store(pos.wrapping_add(1), Ordering::Release);
                        return true;
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return false;
            } else {
                pos = self.tail.0.load(Ordering::Relaxed);
            }
        }
    }

    #[inline]
    fn try_pop(&self) -> Option<WorkItem> {
        let mut pos = self.head.0.load(Ordering::Relaxed);
        loop {
            let slot = &self.slots[pos & WORK_RING_MASK];
            let seq = slot.seq.load(Ordering::Acquire);
            let diff = seq.wrapping_sub(pos.wrapping_add(1)) as isize;
            if diff == 0 {
                match self.head.0.compare_exchange_weak(
                    pos,
                    pos.wrapping_add(1),
                    Ordering::Relaxed,
                    Ordering::Relaxed,
                ) {
                    Ok(_) => {
                        let item = unsafe { (*slot.val.get()).assume_init_read() };
                        slot.seq.store(pos.wrapping_add(WORK_RING_CAP), Ordering::Release);
                        return Some(item);
                    }
                    Err(actual) => pos = actual,
                }
            } else if diff < 0 {
                return None;
            } else {
                pos = self.head.0.load(Ordering::Relaxed);
            }
        }
    }
}

/// Lightweight multi-core work-stealing thread pool with lock-free per-worker rings,
/// overflow global queue, cache-line padded atomics, and zero-busy-wait Condvar parking.
pub struct ThreadPool {
    workers: usize,
    queues: Vec<WorkRing>,
    global: Mutex<VecDeque<WorkItem>>,
    pending: CachePadded<AtomicUsize>,
    parked: CachePadded<AtomicUsize>,
    help_cursor: CachePadded<AtomicUsize>,
    park_lock: Mutex<()>,
    park_cvar: Condvar,
}

static GLOBAL_POOL: OnceLock<Arc<ThreadPool>> = OnceLock::new();
static EXTRA_POOL_WORKERS: AtomicUsize = AtomicUsize::new(0);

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

    pub fn spawn_replacement_worker() {
        let mut cur = EXTRA_POOL_WORKERS.load(Ordering::Relaxed);
        loop {
            if cur >= 8 {
                return;
            }
            match EXTRA_POOL_WORKERS.compare_exchange_weak(
                cur,
                cur + 1,
                Ordering::AcqRel,
                Ordering::Relaxed,
            ) {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        let pool = Arc::clone(Self::global());
        let wid = cur % pool.workers;
        let _ = std::thread::Builder::new()
            .name(format!("neort-worker-ext-{cur}"))
            .spawn(move || pool.worker_loop(wid));
    }

    pub fn new(workers: usize) -> Arc<Self> {
        let mut queues = Vec::with_capacity(workers);
        for _ in 0..workers {
            queues.push(WorkRing::new());
        }
        let pool = Arc::new(Self {
            workers,
            queues,
            global: Mutex::new(VecDeque::new()),
            pending: CachePadded(AtomicUsize::new(0)),
            parked: CachePadded(AtomicUsize::new(0)),
            help_cursor: CachePadded(AtomicUsize::new(0)),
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

    pub fn submit(&self, item: WorkItem) {
        self.pending.0.fetch_add(1, Ordering::SeqCst);
        let wid = self.help_cursor.0.fetch_add(1, Ordering::Relaxed) % self.workers;
        if !self.queues[wid].try_push(item) {
            self.global.lock().unwrap().push_back(item);
        }
        if self.parked.0.load(Ordering::SeqCst) > 0 {
            let _g = self.park_lock.lock().unwrap();
            self.park_cvar.notify_one();
        }
    }

    pub fn submit_batch(&self, items: &[WorkItem]) {
        if items.is_empty() {
            return;
        }
        let count = items.len();
        self.pending.0.fetch_add(count, Ordering::SeqCst);
        let start = self.help_cursor.0.fetch_add(1, Ordering::Relaxed);
        let mut spill_start = usize::MAX;
        let mut spill_mask: u64 = 0;
        if count <= 64 {
            for (i, &item) in items.iter().enumerate() {
                let wid = (start + i) % self.workers;
                if !self.queues[wid].try_push(item) {
                    spill_mask |= 1u64 << i;
                }
            }
            if spill_mask != 0 {
                let mut g = self.global.lock().unwrap();
                for (i, &item) in items.iter().enumerate() {
                    if (spill_mask & (1u64 << i)) != 0 {
                        g.push_back(item);
                    }
                }
            }
        } else {
            for (i, &item) in items.iter().enumerate() {
                let wid = (start + i) % self.workers;
                if !self.queues[wid].try_push(item) {
                    spill_start = i;
                    break;
                }
            }
            if spill_start != usize::MAX {
                let mut g = self.global.lock().unwrap();
                for &item in &items[spill_start..] {
                    g.push_back(item);
                }
            }
        }
        if self.parked.0.load(Ordering::SeqCst) > 0 {
            let _g = self.park_lock.lock().unwrap();
            if count == 1 {
                self.park_cvar.notify_one();
            } else {
                self.park_cvar.notify_all();
            }
        }
    }

    fn try_pop_for(&self, wid: usize) -> Option<WorkItem> {
        // 1. Try own lock-free ring first.
        if let Some(job) = self.queues[wid].try_pop() {
            self.pending.0.fetch_sub(1, Ordering::AcqRel);
            return Some(job);
        }
        // 2. Steal from peer lock-free rings.
        for step in 1..self.workers {
            let victim = (wid + step) % self.workers;
            if let Some(job) = self.queues[victim].try_pop() {
                self.pending.0.fetch_sub(1, Ordering::AcqRel);
                return Some(job);
            }
        }
        // 3. Fallback: overflow global queue.
        if let Ok(mut g) = self.global.try_lock() {
            if let Some(job) = g.pop_front() {
                self.pending.0.fetch_sub(1, Ordering::AcqRel);
                return Some(job);
            }
        }
        None
    }

    /// Attempts to steal and run one available job on the calling thread
    /// (prevents deadlock when fork-join constructs are nested).
    pub fn help_one(&self) -> bool {
        if self.pending.0.load(Ordering::Acquire) == 0 {
            return false;
        }
        let start = self.help_cursor.0.fetch_add(1, Ordering::Relaxed) % self.workers;
        if let Some(job) = self.try_pop_for(start) {
            let prev = TEST_JMP_BUF.with(|c| c.replace(std::ptr::null_mut()));
            (job.func)(job.ctx, job.arg);
            TEST_JMP_BUF.with(|c| c.set(prev));
            true
        } else {
            false
        }
    }

    fn worker_loop(&self, wid: usize) {
        let tname = format!("worker-{wid}");
        let _prof_thread = register_profile_thread(&tname);
        loop {
            if let Some(job) = self.try_pop_for(wid) {
                (job.func)(job.ctx, job.arg);
                continue;
            }
            // Brief spin before parking avoids kernel wakeups on back-to-back `par loop`s.
            let mut found = None;
            for _ in 0..256 {
                std::hint::spin_loop();
                if self.pending.0.load(Ordering::Acquire) > 0 {
                    if let Some(job) = self.try_pop_for(wid) {
                        found = Some(job);
                        break;
                    }
                }
            }
            if let Some(job) = found {
                (job.func)(job.ctx, job.arg);
                continue;
            }
            let guard = self.park_lock.lock().unwrap();
            self.parked.0.fetch_add(1, Ordering::SeqCst);
            if self.pending.0.load(Ordering::SeqCst) == 0 {
                let _g = self.park_cvar.wait(guard).unwrap();
            }
            self.parked.0.fetch_sub(1, Ordering::Relaxed);
        }
    }
}

struct ParForState {
    thunk: extern "C" fn(i64, i64, i64, *mut u8),
    env_ptr: *mut u8,
    count: i64,
    step: i64,
    max_c: i64,
    done: AtomicUsize,
}

fn par_for_worker(ctx: *mut u8, chunk_idx: usize) {
    let st = unsafe { &*(ctx as *const ParForState) };
    let ci = chunk_idx as i64;
    let start = ci * st.step;
    let end = if ci + 1 >= st.max_c {
        st.count
    } else {
        (start + st.step).min(st.count)
    };
    (st.thunk)(ci, start, end, st.env_ptr);
    st.done.fetch_add(1, Ordering::Release);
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

    // Only enforce a SIMD grain cutoff for `par simd loop` (align > 1); honor `par loop` for count >= 2.
    let min_grain = if align > 1 { align * 4 } else { 1 };
    if count <= min_grain || max_c <= 1 || workers <= 1 {
        thunk(0, 0, count, env_ptr);
        return 1;
    }

    let desired = (workers * 2)
        .min(max_c)
        .min((count - 1) / min_grain + 1)
        .max(1);
    let raw_step = (count - 1) / desired + 1;
    // Round step up to `align` so SIMD chunks start on exact lane boundaries.
    let step = ((raw_step - 1) / align + 1) * align;

    let num_chunks = (((count - 1) / step + 1).min(max_c)) as usize;
    if num_chunks <= 1 {
        thunk(0, 0, count, env_ptr);
        return 1;
    }

    let prev_jmp = TEST_JMP_BUF.with(|c| c.replace(std::ptr::null_mut()));
    let state = ParForState {
        thunk,
        env_ptr,
        count,
        step,
        max_c,
        done: AtomicUsize::new(0),
    };
    let remote = num_chunks - 1;
    let ctx = &state as *const ParForState as *mut u8;
    let mut items = [WorkItem {
        func: par_for_worker,
        ctx,
        arg: 0,
    }; 64];
    for i in 0..remote {
        items[i].arg = i + 1;
    }
    pool.submit_batch(&items[..remote]);

    // Calling thread executes chunk 0 immediately, then helps steal remaining work.
    let e0 = if 1 >= max_c { count } else { step.min(count) };
    thunk(0, 0, e0, env_ptr);
    let mut spins = 0u32;
    while state.done.load(Ordering::Acquire) < remote {
        if pool.help_one() {
            spins = 0;
        } else if spins < 128 {
            spins += 1;
            std::hint::spin_loop();
        } else {
            spins = 0;
            std::thread::yield_now();
        }
    }
    TEST_JMP_BUF.with(|c| c.set(prev_jmp));
    num_chunks as i64
}

struct ParallelRunState {
    env_ptr: *mut u8,
    thunks_ptr: *const extern "C" fn(*mut u8),
    done: AtomicUsize,
}

fn parallel_run_worker(ctx: *mut u8, branch_idx: usize) {
    let st = unsafe { &*(ctx as *const ParallelRunState) };
    let f = unsafe { *st.thunks_ptr.add(branch_idx) };
    f(st.env_ptr);
    st.done.fetch_add(1, Ordering::Release);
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
    let n = num_branches as usize;
    if n == 1 {
        let f = unsafe { *thunks_ptr };
        f(env_ptr);
        return;
    }
    let pool = ThreadPool::global();
    let prev_jmp = TEST_JMP_BUF.with(|c| c.replace(std::ptr::null_mut()));
    let state = ParallelRunState {
        env_ptr,
        thunks_ptr,
        done: AtomicUsize::new(0),
    };
    let remote = n - 1;
    let ctx = &state as *const ParallelRunState as *mut u8;
    if remote <= 64 {
        let mut items = [WorkItem {
            func: parallel_run_worker,
            ctx,
            arg: 0,
        }; 64];
        for i in 0..remote {
            items[i].arg = i + 1;
        }
        pool.submit_batch(&items[..remote]);
    } else {
        let mut items = Vec::with_capacity(remote);
        for i in 0..remote {
            items.push(WorkItem {
                func: parallel_run_worker,
                ctx,
                arg: i + 1,
            });
        }
        pool.submit_batch(&items);
    }

    let f0 = unsafe { *thunks_ptr };
    f0(env_ptr);
    while state.done.load(Ordering::Acquire) < remote {
        if !pool.help_one() {
            std::thread::yield_now();
        }
    }
    TEST_JMP_BUF.with(|c| c.set(prev_jmp));
}

const TASK_RUNNING: u8 = 0;
const TASK_COMPLETED: u8 = 1;
const TASK_TAKEN: u8 = 2;
const TASK_CANCELLED: u8 = 3;

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Aligned64([u8; 64]);

struct NeoTask {
    status: AtomicU8,
    cancelled: AtomicBool,
    wait_lock: Mutex<()>,
    cvar: Condvar,
    result: std::cell::UnsafeCell<Vec<Aligned64>>,
}

unsafe impl Sync for NeoTask {}

struct TaskWork {
    task: Arc<NeoTask>,
    thunk: extern "C" fn(*mut u8, *mut u8),
    env_copy: Vec<Aligned64>,
}

fn task_worker(ctx: *mut u8, _arg: usize) {
    let mut work = unsafe { Box::from_raw(ctx as *mut TaskWork) };
    let status = if work.task.cancelled.load(Ordering::Acquire) && Arc::strong_count(&work.task) == 1
    {
        TASK_CANCELLED
    } else {
        let out_ptr = unsafe { (*work.task.result.get()).as_mut_ptr() as *mut u8 };
        let prev = CURRENT_TASK_CANCEL.replace(&work.task.cancelled as *const AtomicBool);
        (work.thunk)(work.env_copy.as_mut_ptr() as *mut u8, out_ptr);
        CURRENT_TASK_CANCEL.set(prev);
        TASK_COMPLETED
    };
    work.task.status.store(status, Ordering::Release);
    let _g = work.task.wait_lock.lock().unwrap();
    work.task.cvar.notify_all();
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
    let env_copy = if env_size > 0 && !env_ptr.is_null() {
        let chunks = (env_size as usize).div_ceil(64);
        let mut buf = vec![Aligned64([0u8; 64]); chunks];
        unsafe {
            std::ptr::copy_nonoverlapping(env_ptr, buf.as_mut_ptr() as *mut u8, env_size as usize);
        }
        buf
    } else {
        Vec::new()
    };
    let rchunks = (ret_size as usize).max(8).div_ceil(64);
    let task = Arc::new(NeoTask {
        status: AtomicU8::new(TASK_RUNNING),
        cancelled: AtomicBool::new(false),
        wait_lock: Mutex::new(()),
        cvar: Condvar::new(),
        result: std::cell::UnsafeCell::new(vec![Aligned64([0u8; 64]); rchunks]),
    });
    let work = Box::into_raw(Box::new(TaskWork {
        task: Arc::clone(&task),
        thunk,
        env_copy,
    }));
    ThreadPool::global().submit(WorkItem {
        func: task_worker,
        ctx: work as *mut u8,
        arg: 0,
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
    while task.status.load(Ordering::Acquire) == TASK_RUNNING {
        if !ThreadPool::global().help_one() {
            let guard = task.wait_lock.lock().unwrap();
            if task.status.load(Ordering::Acquire) == TASK_RUNNING {
                drop(task.cvar.wait(guard).unwrap());
            }
        }
    }
    if task
        .status
        .compare_exchange(TASK_COMPLETED, TASK_TAKEN, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        if ret_size > 0 && !out_ptr.is_null() {
            unsafe {
                let res = &*task.result.get();
                let n = (ret_size as usize).min(res.len() * 64);
                std::ptr::copy_nonoverlapping(res.as_ptr() as *const u8, out_ptr, n);
            }
        }
    } else if ret_size > 0 {
        drop(task);
        trap_runtime(
            "runtime.task",
            "",
            "Task.join() called after result was already taken or cancelled",
        );
    }
}

/// Non-blocking poll of `Task[T]`. Returns `1` and copies `ret_size` bytes into `out_ptr`
/// if completed (consuming the result), or `0` if still running.
#[unsafe(no_mangle)]
pub extern "C" fn rt_task_try_take(task_ptr: *mut u8, out_ptr: *mut u8, ret_size: u64) -> u8 {
    if task_ptr.is_null() {
        return 0;
    }
    let task = unsafe { &*(task_ptr as *const NeoTask) };
    if task
        .status
        .compare_exchange(TASK_COMPLETED, TASK_TAKEN, Ordering::AcqRel, Ordering::Acquire)
        .is_ok()
    {
        if ret_size > 0 && !out_ptr.is_null() {
            unsafe {
                let res = &*task.result.get();
                let n = (ret_size as usize).min(res.len() * 64);
                std::ptr::copy_nonoverlapping(res.as_ptr() as *const u8, out_ptr, n);
            }
        }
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
    let (esz, _) = vec_elem_layout(elem_size);
    let (ptr, len) = unsafe { ((*tasks_vec).ptr, (*tasks_vec).len as usize) };
    if len > 0 {
        let has_out = esz > 0 && !out_vec.is_null();
        if has_out {
            rt_vec_reserve(out_vec, elem_size, len as u64);
        }
        let task_ptrs = ptr as *const *mut u8;
        let out_data = if has_out {
            let p = unsafe { (*out_vec).ptr };
            unsafe { std::ptr::write_bytes(p, 0, len * esz) };
            p
        } else {
            std::ptr::null_mut()
        };
        for i in 0..len {
            let tptr = unsafe { *task_ptrs.add(i) };
            let dst = if has_out {
                unsafe { out_data.add(i * esz) }
            } else {
                std::ptr::null_mut()
            };
            rt_task_join(tptr, dst, esz as u64);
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

// ---------------------------------------------------------------------------
// Lock-Free Active Thread Registry for In-Process Profiler Sampling
// ---------------------------------------------------------------------------

const PROFILE_THREAD_CAP: usize = 256;
const PTS_ACTIVE: u32 = 1 << 31;
const PTS_LOCKED: u32 = 1 << 30;
const PTS_READERS_MASK: u32 = 0x3FFF_FFFF;

#[derive(Clone, Copy)]
pub struct ProfileThreadInfo {
    pub os_handle: usize,
    pub tid: u64,
    pub stack_low: usize,
    pub stack_high: usize,
    pub name: [u8; 24],
    pub name_len: u8,
}

impl ProfileThreadInfo {
    #[inline]
    pub fn name_str(&self) -> &str {
        let len = (self.name_len as usize).min(self.name.len());
        std::str::from_utf8(&self.name[..len]).unwrap_or("thread")
    }
}

struct ProfileThreadSlot {
    state: AtomicU32,
    os_handle: std::cell::UnsafeCell<usize>,
    tid: std::cell::UnsafeCell<u64>,
    stack_low: std::cell::UnsafeCell<usize>,
    stack_high: std::cell::UnsafeCell<usize>,
    name: std::cell::UnsafeCell<[u8; 24]>,
    name_len: std::cell::UnsafeCell<u8>,
}

// SAFETY: Payload cells are written only under `PTS_LOCKED` before `PTS_ACTIVE` is published,
// and read only while holding a reader count under `PTS_ACTIVE`.
unsafe impl Sync for ProfileThreadSlot {}

impl ProfileThreadSlot {
    const fn new() -> Self {
        Self {
            state: AtomicU32::new(0),
            os_handle: std::cell::UnsafeCell::new(0),
            tid: std::cell::UnsafeCell::new(0),
            stack_low: std::cell::UnsafeCell::new(0),
            stack_high: std::cell::UnsafeCell::new(0),
            name: std::cell::UnsafeCell::new([0; 24]),
            name_len: std::cell::UnsafeCell::new(0),
        }
    }
}

static PROFILE_THREAD_SLOTS: [ProfileThreadSlot; PROFILE_THREAD_CAP] =
    [const { ProfileThreadSlot::new() }; PROFILE_THREAD_CAP];

#[cfg(windows)]
#[link(name = "kernel32")]
unsafe extern "system" {
    fn GetCurrentThreadId() -> u32;
    fn OpenThread(desired_access: u32, inherit: i32, thread_id: u32) -> *mut core::ffi::c_void;
    fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
    fn GetCurrentThreadStackLimits(low_limit: *mut usize, high_limit: *mut usize);
}

#[cfg(target_os = "macos")]
unsafe extern "C" {
    static mach_task_self_: u32;
    fn mach_thread_self() -> u32;
    fn mach_port_deallocate(task: u32, name: u32) -> i32;
    fn pthread_self() -> *mut core::ffi::c_void;
    fn pthread_get_stackaddr_np(thread: *mut core::ffi::c_void) -> *mut core::ffi::c_void;
    fn pthread_get_stacksize_np(thread: *mut core::ffi::c_void) -> usize;
    fn pthread_threadid_np(thread: *mut core::ffi::c_void, thread_id: *mut u64) -> i32;
}

/// RAII handle keeping the current OS thread visible to the in-process profiler.
pub struct ProfileThreadGuard {
    slot: usize,
}

pub fn register_profile_thread(name: &str) -> ProfileThreadGuard {
    #[cfg(windows)]
    let (os_handle, tid, stack_low, stack_high) = unsafe {
        const ACCESS: u32 = 0x0002 | 0x0008 | 0x0040; // SUSPEND_RESUME | GET_CONTEXT | QUERY_INFO
        let tid = GetCurrentThreadId();
        let h = OpenThread(ACCESS, 0, tid);
        if h.is_null() {
            return ProfileThreadGuard { slot: usize::MAX };
        }
        let mut low = 0usize;
        let mut high = 0usize;
        GetCurrentThreadStackLimits(&mut low, &mut high);
        (h as usize, tid as u64, low, high)
    };

    #[cfg(target_os = "macos")]
    let (os_handle, tid, stack_low, stack_high) = unsafe {
        let port = mach_thread_self();
        if port == 0 {
            return ProfileThreadGuard { slot: usize::MAX };
        }
        let mut tid = 0u64;
        pthread_threadid_np(std::ptr::null_mut(), &mut tid);
        let pt = pthread_self();
        let top = pthread_get_stackaddr_np(pt) as usize;
        let sz = pthread_get_stacksize_np(pt);
        (port as usize, tid, top.saturating_sub(sz), top)
    };

    #[cfg(not(any(windows, target_os = "macos")))]
    let (os_handle, tid, stack_low, stack_high) = {
        let _ = name;
        return ProfileThreadGuard { slot: usize::MAX };
    };

    let mut name_buf = [0u8; 24];
    let nb = name.as_bytes();
    let nlen = nb.len().min(name_buf.len());
    name_buf[..nlen].copy_from_slice(&nb[..nlen]);

    // Reserve slot 0 for `"main"` so 64+ worker threads can never crowd out the main thread.
    let start_idx = if name == "main" { 0 } else { 1 };
    for idx in start_idx..PROFILE_THREAD_CAP {
        let slot = &PROFILE_THREAD_SLOTS[idx];
        if slot
            .state
            .compare_exchange(0, PTS_LOCKED, Ordering::AcqRel, Ordering::Relaxed)
            .is_ok()
        {
            unsafe {
                *slot.os_handle.get() = os_handle;
                *slot.tid.get() = tid;
                *slot.stack_low.get() = stack_low;
                *slot.stack_high.get() = stack_high;
                *slot.name.get() = name_buf;
                *slot.name_len.get() = nlen as u8;
            }
            slot.state.store(PTS_ACTIVE, Ordering::Release);
            return ProfileThreadGuard { slot: idx };
        }
    }

    // Table full: release handle cleanly so we never leak OS handles.
    #[cfg(windows)]
    unsafe {
        CloseHandle(os_handle as *mut core::ffi::c_void);
    }
    #[cfg(target_os = "macos")]
    unsafe {
        mach_port_deallocate(mach_task_self_, os_handle as u32);
    }
    ProfileThreadGuard { slot: usize::MAX }
}

impl Drop for ProfileThreadGuard {
    fn drop(&mut self) {
        if self.slot >= PROFILE_THREAD_CAP {
            return;
        }
        let slot = &PROFILE_THREAD_SLOTS[self.slot];
        // Clear ACTIVE and set LOCKED so no new readers acquire this slot.
        let mut cur = slot.state.load(Ordering::Acquire);
        loop {
            let next = (cur & !PTS_ACTIVE) | PTS_LOCKED;
            match slot
                .state
                .compare_exchange_weak(cur, next, Ordering::AcqRel, Ordering::Acquire)
            {
                Ok(_) => break,
                Err(actual) => cur = actual,
            }
        }
        // Wait for any active sampler pass on this slot to finish (~microseconds).
        while (slot.state.load(Ordering::Acquire) & PTS_READERS_MASK) != 0 {
            std::hint::spin_loop();
        }
        let handle = unsafe { *slot.os_handle.get() };
        #[cfg(windows)]
        if handle != 0 {
            unsafe {
                CloseHandle(handle as *mut core::ffi::c_void);
            }
        }
        #[cfg(target_os = "macos")]
        if handle != 0 {
            unsafe {
                mach_port_deallocate(mach_task_self_, handle as u32);
            }
        }
        slot.state.store(0, Ordering::Release);
    }
}

/// Acquires a reader ref on slot `idx` if active. Caller MUST pair with `release_profile_thread_slot(idx)`.
pub fn acquire_profile_thread_slot(idx: usize) -> Option<ProfileThreadInfo> {
    let slot = PROFILE_THREAD_SLOTS.get(idx)?;
    let mut cur = slot.state.load(Ordering::Acquire);
    loop {
        if (cur & PTS_ACTIVE) == 0 || (cur & PTS_LOCKED) != 0 {
            return None;
        }
        if (cur & PTS_READERS_MASK) >= PTS_READERS_MASK - 1 {
            return None;
        }
        match slot
            .state
            .compare_exchange_weak(cur, cur + 1, Ordering::AcqRel, Ordering::Acquire)
        {
            Ok(_) => break,
            Err(actual) => cur = actual,
        }
    }
    Some(unsafe {
        ProfileThreadInfo {
            os_handle: *slot.os_handle.get(),
            tid: *slot.tid.get(),
            stack_low: *slot.stack_low.get(),
            stack_high: *slot.stack_high.get(),
            name: *slot.name.get(),
            name_len: *slot.name_len.get(),
        }
    })
}

pub fn release_profile_thread_slot(idx: usize) {
    if let Some(slot) = PROFILE_THREAD_SLOTS.get(idx) {
        slot.state.fetch_sub(1, Ordering::Release);
    }
}

pub const fn profile_thread_cap() -> usize {
    PROFILE_THREAD_CAP
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_profile_thread_enter(name_ptr: *const u8, name_len: u64) -> usize {
    let name = if name_ptr.is_null() || name_len == 0 {
        "thread"
    } else {
        let bytes = unsafe { std::slice::from_raw_parts(name_ptr, name_len as usize) };
        std::str::from_utf8(bytes).unwrap_or("thread")
    };
    let guard = register_profile_thread(name);
    let slot = guard.slot;
    std::mem::forget(guard);
    slot
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_profile_thread_exit(slot: usize) {
    drop(ProfileThreadGuard { slot });
}

static FAST_EXIT_HOOK_FN: AtomicUsize = AtomicUsize::new(0);
static FAST_EXIT_HOOK_CTX: AtomicUsize = AtomicUsize::new(0);

pub fn set_fast_exit_hook(hook: Option<(extern "C" fn(*mut u8), *mut u8)>) {
    match hook {
        Some((f, ctx)) => {
            FAST_EXIT_HOOK_CTX.store(ctx as usize, Ordering::Relaxed);
            FAST_EXIT_HOOK_FN.store(f as usize, Ordering::Release);
        }
        None => {
            FAST_EXIT_HOOK_FN.store(0, Ordering::Release);
            FAST_EXIT_HOOK_CTX.store(0, Ordering::Relaxed);
        }
    }
}

/// Claims the flush slot (`hook_ptr -> 1`). Returns `true` if the caller should flush,
/// or `false` if `rt_fast_exit` already claimed it.
pub fn claim_fast_exit_flush() -> bool {
    FAST_EXIT_HOOK_FN.swap(1, Ordering::AcqRel) > 1
}

pub fn finish_fast_exit_flush() {
    FAST_EXIT_HOOK_FN.store(0, Ordering::Release);
}

#[unsafe(no_mangle)]
pub extern "C" fn rt_fast_exit(code: i32) -> ! {
    let hook = FAST_EXIT_HOOK_FN.swap(1, Ordering::AcqRel);
    if hook > 1 {
        let ctx = FAST_EXIT_HOOK_CTX.load(Ordering::Acquire) as *mut u8;
        let f: extern "C" fn(*mut u8) = unsafe { std::mem::transmute(hook) };
        f(ctx);
    } else if hook == 1 {
        while FAST_EXIT_HOOK_FN.load(Ordering::Acquire) == 1 {
            std::thread::sleep(std::time::Duration::from_millis(1));
        }
    }
    #[cfg(windows)]
    {
        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcess() -> *mut core::ffi::c_void;
            fn TerminateProcess(process: *mut core::ffi::c_void, exit_code: u32) -> i32;
        }
        unsafe { TerminateProcess(GetCurrentProcess(), code as u32) };
        std::process::exit(code);
    }
    #[cfg(not(windows))]
    {
        unsafe extern "C" {
            fn _exit(status: i32) -> !;
        }
        unsafe { _exit(code) }
    }
}
