use rustc_hash::FxHashMap;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use crate::threadpool::{global_thread_pool, TaskSync};
use crate::reflection::{NeoReflView, TypeDescriptor};

static RUNTIME_METADATA_DATA: std::sync::atomic::AtomicPtr<u8> = std::sync::atomic::AtomicPtr::new(std::ptr::null_mut());
static RUNTIME_METADATA_LEN: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(0);

#[unsafe(no_mangle)]
pub extern "C" fn neolang_set_reflection_data(ptr: *const u8, len: usize) {
    RUNTIME_METADATA_DATA.store(ptr as *mut u8, Ordering::Release);
    RUNTIME_METADATA_LEN.store(len, Ordering::Release);
}

pub fn get_runtime_refl_view<'a>() -> Option<NeoReflView<'a>> {
    let ptr = RUNTIME_METADATA_DATA.load(Ordering::Acquire);
    let len = RUNTIME_METADATA_LEN.load(Ordering::Acquire);
    if ptr.is_null() || len == 0 {
        return None;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    NeoReflView::from_bytes(slice).ok()
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_reflect_get_type(type_id: u32) -> *const TypeDescriptor {
    if let Some(view) = get_runtime_refl_view() {
        if let Some(t) = view.get_type(type_id) {
            return t as *const TypeDescriptor;
        }
    }
    std::ptr::null()
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_reflect_field_ptr(base: *mut u8, type_id: u32, field_idx: u32) -> *mut u8 {
    if base.is_null() {
        return std::ptr::null_mut();
    }
    if let Some(view) = get_runtime_refl_view() {
        if let Some(t) = view.get_type(type_id) {
            if let Some(f) = view.get_field(t, field_idx) {
                return unsafe { base.add(f.offset as usize) };
            }
        }
    }
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_reflect_field_by_name(base: *mut u8, type_id: u32, name_ptr: *const u8, name_len: usize) -> *mut u8 {
    if base.is_null() || name_ptr.is_null() {
        return std::ptr::null_mut();
    }
    let name = unsafe {
        let slice = std::slice::from_raw_parts(name_ptr, name_len);
        std::str::from_utf8(slice).unwrap_or("")
    };
    if let Some(view) = get_runtime_refl_view() {
        if let Some(t) = view.get_type(type_id) {
            if let Some(f) = view.get_field_by_name(t, name) {
                return unsafe { base.add(f.offset as usize) };
            }
        }
    }
    std::ptr::null_mut()
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_reflect_get_field_i64(base: *const u8, type_id: u32, field_idx: u32) -> i64 {
    if base.is_null() {
        return 0;
    }
    if let Some(view) = get_runtime_refl_view() {
        if let Some(t) = view.get_type(type_id) {
            if let Some(f) = view.get_field(t, field_idx) {
                let ptr = unsafe { base.add(f.offset as usize) };
                return unsafe {
                    match f.size {
                        1 => *ptr as i64,
                        2 => *(ptr as *const i16) as i64,
                        4 => *(ptr as *const i32) as i64,
                        8 => *(ptr as *const i64),
                        _ => 0,
                    }
                };
            }
        }
    }
    0
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_reflect_set_field_i64(base: *mut u8, type_id: u32, field_idx: u32, val: i64) {
    if base.is_null() {
        return;
    }
    if let Some(view) = get_runtime_refl_view() {
        if let Some(t) = view.get_type(type_id) {
            if let Some(f) = view.get_field(t, field_idx) {
                let ptr = unsafe { base.add(f.offset as usize) };
                unsafe {
                    match f.size {
                        1 => *ptr = val as u8,
                        2 => *(ptr as *mut i16) = val as i16,
                        4 => *(ptr as *mut i32) = val as i32,
                        8 => *(ptr as *mut i64) = val,
                        _ => {}
                    }
                }
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_reflected(base: *const u8, type_id: u32) {
    if base.is_null() {
        println!("<null>");
        return;
    }
    if let Some(view) = get_runtime_refl_view() {
        if let Some(t) = view.get_type(type_id) {
            let tname = view.get_string(t.name_str_off, t.name_str_len).unwrap_or("struct");
            print!("{} {{ ", tname);
            for i in 0..t.child_count {
                if let Some(f) = view.get_field(t, i) {
                    let fname = view.get_string(f.name_str_off, f.name_str_len).unwrap_or("field");
                    let ptr = unsafe { base.add(f.offset as usize) };
                    let val_str = match f.size {
                        1 => format!("{}", unsafe { *ptr }),
                        2 => format!("{}", unsafe { *(ptr as *const i16) }),
                        4 => format!("{}", unsafe { *(ptr as *const i32) }),
                        8 => format!("{}", unsafe { *(ptr as *const i64) }),
                        _ => format!("<{} bytes>", f.size),
                    };
                    if i > 0 {
                        print!(", ");
                    }
                    print!("{}: {}", fname, val_str);
                }
            }
            println!(" }}");
            return;
        }
    }
    println!("<unreflected type_id {}>", type_id);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_clock_cycles() -> i64 {
    crate::profiler::read_hardware_counter() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_clock_nanos() -> i64 {
    let ticks = crate::profiler::read_hardware_counter();
    crate::profiler::ticks_to_nanos(ticks) as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_clock_frequency() -> i64 {
    crate::profiler::read_hardware_frequency() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_timer_overhead() -> i64 {
    crate::profiler::calibrate_timer_overhead() as i64
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_profile_enter(span_id: u32) {
    crate::profiler::enter_span(span_id);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_profile_exit(span_id: u32) {
    crate::profiler::exit_span(span_id);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_profile_start() {
    crate::profiler::start_session("profile_session");
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_profile_stop() {
    let report = crate::profiler::stop_session();
    print!("{}", report.render_summary_table());
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_profile_dump_summary() {
    let report = crate::profiler::stop_session();
    print!("{}", report.render_summary_table());
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_profile_dump_chrome_trace(path_ptr: *const u8, path_len: usize) {
    let report = crate::profiler::stop_session();
    let json = report.render_chrome_trace_json();
    let path = if !path_ptr.is_null() && path_len > 0 {
        let slice = unsafe { std::slice::from_raw_parts(path_ptr, path_len) };
        std::str::from_utf8(slice).unwrap_or("trace.json")
    } else {
        "trace.json"
    };
    let _ = std::fs::write(path, json);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_profile_dump_flamegraph(path_ptr: *const u8, path_len: usize) {
    let report = crate::profiler::stop_session();
    let svg = report.render_flamegraph_svg();
    let path = if !path_ptr.is_null() && path_len > 0 {
        let slice = unsafe { std::slice::from_raw_parts(path_ptr, path_len) };
        std::str::from_utf8(slice).unwrap_or("flamegraph.svg")
    } else {
        "flamegraph.svg"
    };
    let _ = std::fs::write(path, svg);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_profile_is_active() -> i32 {
    if crate::profiler::is_active() { 1 } else { 0 }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_newline() {
    println!();
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_i64(val: i64) {
    println!("{}", val);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_part_i64(val: i64, sep: i64) {
    if sep != 0 {
        print!(" ");
    }
    print!("{}", val);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_part_f64(bits: u64, sep: i64) {
    if sep != 0 {
        print!(" ");
    }
    print!("{}", f64::from_bits(bits));
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_part_f32(bits: u64, sep: i64) {
    if sep != 0 {
        print!(" ");
    }
    print!("{}", f32::from_bits(bits as u32));
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_part_str(ptr: *const u8, sep: i64) {
    if sep != 0 {
        print!(" ");
    }
    if ptr.is_null() {
        return;
    }
    unsafe {
        let p = if *ptr == b'"' { ptr.add(1) } else { ptr };
        let mut len = 0usize;
        while *p.add(len) != 0 && *p.add(len) != b'"' {
            len += 1;
        }
        print!("{}", String::from_utf8_lossy(std::slice::from_raw_parts(p, len)));
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_f64(val: f64) {
    println!("{}", val);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_f32(val: f32) {
    println!("{}", val);
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct SliceRepr {
    pub ptr: *mut u8,
    pub len: usize,
}

thread_local! {
    pub(crate) static RUNTIME_REGION: std::cell::RefCell<crate::region::Region> = std::cell::RefCell::new(crate::region::Region::new());
    static RUNTIME_SLICE: std::cell::Cell<SliceRepr> = std::cell::Cell::new(SliceRepr { ptr: std::ptr::null_mut(), len: 0 });
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_alloc_slice(count: usize, elem_size: usize, align: usize) -> *const SliceRepr {
    let total_bytes = count.saturating_mul(elem_size.max(1));
    let align = align.max(1);
    let ptr = RUNTIME_REGION.with(|r| r.borrow_mut().alloc(total_bytes, align));
    if !ptr.is_null() && total_bytes > 0 {
        unsafe { std::ptr::write_bytes(ptr, 0, total_bytes); }
        crate::profiler::record_alloc(total_bytes);
    }
    RUNTIME_SLICE.with(|s| {
        s.set(SliceRepr { ptr, len: count });
        s.as_ptr()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_alloc_bytes(size: usize) -> *const SliceRepr {
    neolang_alloc_slice(size, 1, 1)
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_alloc(size: usize, align: usize) -> *const SliceRepr {
    let align = if align == 0 { 8 } else { align };
    neolang_alloc_slice(size, 1, align)
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_region_checkpoint() -> usize {
    RUNTIME_REGION.with(|r| r.borrow().checkpoint())
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_region_restore(mark: usize) {
    RUNTIME_REGION.with(|r| r.borrow_mut().restore_watermark(mark));
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_str(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        println!();
        return;
    }
    let p = unsafe { if *ptr == b'"' { ptr.add(1) } else { ptr } };
    let slice = unsafe { std::slice::from_raw_parts(p, len) };
    let s = String::from_utf8_lossy(slice);
    println!("{}", s);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_str_auto(ptr: *const u8) {
    if ptr.is_null() {
        println!();
        return;
    }
    unsafe {
        let p = if *ptr == b'"' { ptr.add(1) } else { ptr };
        let mut len = 0usize;
        while *p.add(len) != 0 && *p.add(len) != b'"' {
            len += 1;
        }
        let slice = std::slice::from_raw_parts(p, len);
        let s = String::from_utf8_lossy(slice);
        println!("{}", s);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_str_len(ptr: *const u8) -> i64 {
    if ptr.is_null() {
        return 0;
    }
    unsafe {
        // If string was passed as raw pointer pointing to '"...', skip leading quote
        let p = if *ptr == b'"' { ptr.add(1) } else { ptr };
        let mut len = 0usize;
        while *p.add(len) != 0 && *p.add(len) != b'"' {
            len += 1;
        }
        len as i64
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_str_byte(ptr: *const u8, index: usize) -> i64 {
    if ptr.is_null() {
        return 0;
    }
    unsafe {
        let p = if *ptr == b'"' { ptr.add(1) } else { ptr };
        let mut len = 0usize;
        while *p.add(len) != 0 && *p.add(len) != b'"' {
            len += 1;
        }
        if index < len {
            *p.add(index) as i64
        } else {
            0
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_assert_eq_i64(a: i64, b: i64) {
    assert_eq!(a, b, "Assertion failed: {} != {}", a, b);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_spawn_task(
    fn_ptr: usize,
    arg0: usize,
    arg1: usize,
    arg2: usize,
    arg3: usize,
) -> usize {
    if fn_ptr == 0 {
        return 0;
    }
    let pool = global_thread_pool();
    let sync = Arc::new(TaskSync::new());
    let sync_clone = Arc::clone(&sync);

    pool.submit(move || {
        let f: extern "C" fn(usize, usize, usize, usize) = unsafe { std::mem::transmute(fn_ptr) };
        f(arg0, arg1, arg2, arg3);
        sync_clone.mark_done();
    });

    Box::into_raw(Box::new(sync)) as usize
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_par_for(
    start: i64,
    end: i64,
    ctx: *mut u8,
    worker_fn: extern "C" fn(start: i64, end: i64, ctx: *mut u8),
) {
    let total_items = end - start;
    if total_items <= 0 {
        return;
    }
    if total_items < 256 {
        worker_fn(start, end, ctx);
        return;
    }

    let pool = global_thread_pool();
    let num_threads = pool.num_threads().min(total_items as usize).max(1);

    if num_threads <= 1 {
        worker_fn(start, end, ctx);
        return;
    }

    let chunk_size = (total_items + num_threads as i64 - 1) / num_threads as i64;
    let ctx_addr = ctx as usize;
    let worker_addr = worker_fn as usize;

    let mut chunks = Vec::with_capacity(num_threads);
    for t in 0..num_threads {
        let chunk_start = start + (t as i64 * chunk_size);
        let chunk_end = (chunk_start + chunk_size).min(end);
        if chunk_start < chunk_end {
            chunks.push((chunk_start, chunk_end));
        }
    }

    if chunks.is_empty() {
        return;
    }
    if chunks.len() == 1 {
        worker_fn(chunks[0].0, chunks[0].1, ctx);
        return;
    }

    struct ParForSync {
        remaining: AtomicUsize,
        lock: std::sync::Mutex<()>,
        cond: std::sync::Condvar,
    }

    let worker_chunk_count = chunks.len() - 1;
    let sync = Arc::new(ParForSync {
        remaining: AtomicUsize::new(worker_chunk_count),
        lock: std::sync::Mutex::new(()),
        cond: std::sync::Condvar::new(),
    });

    for &chunk in &chunks[1..] {
        let sync_clone = Arc::clone(&sync);
        let (c_start, c_end) = chunk;
        pool.submit(move || {
            let f: extern "C" fn(i64, i64, *mut u8) = unsafe { std::mem::transmute(worker_addr) };
            f(c_start, c_end, ctx_addr as *mut u8);
            if sync_clone.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
                let _guard = sync_clone.lock.lock().unwrap();
                sync_clone.cond.notify_all();
            }
        });
    }

    // Calling thread executes the first chunk directly
    let (first_start, first_end) = chunks[0];
    worker_fn(first_start, first_end, ctx);

    // Wait for remaining chunks, helping drain the pool work while waiting
    while sync.remaining.load(Ordering::Acquire) > 0 {
        if !pool.try_run_one() {
            let mut guard = sync.lock.lock().unwrap();
            while sync.remaining.load(Ordering::Acquire) > 0 {
                guard = sync.cond.wait(guard).unwrap();
            }
            break;
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_join_task(handle_ptr: usize) {
    if handle_ptr != 0 {
        let sync = unsafe { Box::from_raw(handle_ptr as *mut Arc<TaskSync>) };
        let pool = global_thread_pool();
        while !sync.is_done() {
            if !pool.try_run_one() {
                sync.wait_done();
                break;
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_table_create(
    initial_cap: u64,
    num_cols: u64,
    col_sizes: *const u64,
) -> *mut crate::table::TableHeader {
    let cap = if initial_cap == 0 { 64 } else { initial_cap as u32 };
    let slice = if num_cols > 0 && !col_sizes.is_null() {
        unsafe { std::slice::from_raw_parts(col_sizes, num_cols as usize) }
    } else {
        &[]
    };
    let elem_sizes: Vec<usize> = slice.iter().map(|&s| s as usize).collect();
    RUNTIME_REGION.with(|r| {
        let mut region = r.borrow_mut();
        crate::table::TableStorage::new_in_region(&mut region, &elem_sizes, cap)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_table_spawn(header: *mut crate::table::TableHeader) -> u64 {
    if header.is_null() {
        return 0;
    }
    unsafe {
        let storage = &mut *(header as *mut crate::table::TableStorage);
        let h = storage.spawn();
        ((h.generation as u64) << 32) | (h.slot_idx as u64)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_table_push(header: *mut crate::table::TableHeader) -> u32 {
    if header.is_null() {
        return 0;
    }
    unsafe {
        let storage = &mut *(header as *mut crate::table::TableStorage);
        let h = storage.spawn();
        storage.get_row(h).unwrap_or(storage.header.count.saturating_sub(1))
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_table_destroy(header: *mut crate::table::TableHeader, handle: u64) -> bool {
    if header.is_null() {
        return false;
    }
    let slot_idx = handle as u32;
    let generation = (handle >> 32) as u32;
    unsafe {
        let storage = &mut *(header as *mut crate::table::TableStorage);
        storage.destroy(crate::table::Handle { slot_idx, generation })
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_table_free(header: *mut crate::table::TableHeader) {
    if !header.is_null() {
        unsafe {
            let storage = &mut *(header as *mut crate::table::TableStorage);
            if !storage.is_region {
                let _ = Box::from_raw(storage);
            }
        }
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_table_append_all(
    dst: *mut crate::table::TableHeader,
    src: *mut crate::table::TableHeader,
) {
    if dst.is_null() || src.is_null() {
        return;
    }
    unsafe {
        let dst_storage = &mut *(dst as *mut crate::table::TableStorage);
        let src_storage = &*(src as *const crate::table::TableStorage);
        dst_storage.append_all(src_storage);
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_parallel_dispatch(f1: usize, a1: usize, f2: usize, a2: usize) {
    let pool = global_thread_pool();
    let sync = Arc::new(TaskSync::new());
    let sync_clone = Arc::clone(&sync);

    pool.submit(move || {
        let f: extern "C" fn(usize) = unsafe { std::mem::transmute(f1) };
        f(a1);
        sync_clone.mark_done();
    });

    let f: extern "C" fn(usize) = unsafe { std::mem::transmute(f2) };
    f(a2);

    while !sync.is_done() {
        if !pool.try_run_one() {
            sync.wait_done();
            break;
        }
    }
}

#[inline(always)]
pub fn lookup_runtime_symbol(name: &str) -> Option<usize> {
    match name {
        "neolang_print_newline" => Some(neolang_print_newline as *const () as usize),
        "print" | "print_i64" => Some(neolang_print_i64 as *const () as usize),
        "print_f64" => Some(neolang_print_f64 as *const () as usize),
        "print_f32" => Some(neolang_print_f32 as *const () as usize),
        "print_str" => Some(neolang_print_str as *const () as usize),
        "neolang_print_str_auto" => Some(neolang_print_str_auto as *const () as usize),
        "neolang_print_part_i64" => Some(neolang_print_part_i64 as *const () as usize),
        "neolang_print_part_f64" => Some(neolang_print_part_f64 as *const () as usize),
        "neolang_print_part_f32" => Some(neolang_print_part_f32 as *const () as usize),
        "neolang_print_part_str" => Some(neolang_print_part_str as *const () as usize),
        "neolang_str_len" | "str_len" => Some(neolang_str_len as *const () as usize),
        "neolang_str_byte" | "str_byte" => Some(neolang_str_byte as *const () as usize),
        "assert_eq" => Some(neolang_assert_eq_i64 as *const () as usize),
        "neolang_spawn_task" => Some(neolang_spawn_task as *const () as usize),
        "neolang_join_task" => Some(neolang_join_task as *const () as usize),
        "neolang_par_for" => Some(neolang_par_for as *const () as usize),
        "neolang_parallel_dispatch" => Some(neolang_parallel_dispatch as *const () as usize),
        "neolang_alloc" => Some(neolang_alloc as *const () as usize),
        "neolang_alloc_bytes" | "alloc_bytes" => Some(neolang_alloc_bytes as *const () as usize),
        "neolang_alloc_slice" | "alloc_slice" => Some(neolang_alloc_slice as *const () as usize),
        "neolang_region_checkpoint" => Some(neolang_region_checkpoint as *const () as usize),
        "neolang_region_restore" => Some(neolang_region_restore as *const () as usize),
        "neolang_table_create" => Some(neolang_table_create as *const () as usize),
        "neolang_table_spawn" => Some(neolang_table_spawn as *const () as usize),
        "neolang_table_push" => Some(neolang_table_push as *const () as usize),
        "neolang_table_destroy" => Some(neolang_table_destroy as *const () as usize),
        "neolang_table_free" => Some(neolang_table_free as *const () as usize),
        "neolang_table_append_all" => Some(neolang_table_append_all as *const () as usize),
        "neolang_set_reflection_data" => Some(neolang_set_reflection_data as *const () as usize),
        "neolang_reflect_get_type" => Some(neolang_reflect_get_type as *const () as usize),
        "neolang_reflect_field_ptr" | "reflect_field_ptr" => Some(neolang_reflect_field_ptr as *const () as usize),
        "neolang_reflect_field_by_name" => Some(neolang_reflect_field_by_name as *const () as usize),
        "neolang_reflect_get_field_i64" | "reflect_get" => Some(neolang_reflect_get_field_i64 as *const () as usize),
        "neolang_reflect_set_field_i64" | "reflect_set" => Some(neolang_reflect_set_field_i64 as *const () as usize),
        "neolang_print_reflected" | "reflect_print" => Some(neolang_print_reflected as *const () as usize),
        "neolang_clock_cycles" | "clock_cycles" => Some(neolang_clock_cycles as *const () as usize),
        "neolang_clock_nanos" | "clock_nanos" => Some(neolang_clock_nanos as *const () as usize),
        "neolang_clock_frequency" | "clock_frequency" => Some(neolang_clock_frequency as *const () as usize),
        "neolang_timer_overhead" | "timer_overhead" => Some(neolang_timer_overhead as *const () as usize),
        "neolang_profile_enter" | "profile_enter" => Some(neolang_profile_enter as *const () as usize),
        "neolang_profile_exit" | "profile_exit" => Some(neolang_profile_exit as *const () as usize),
        "neolang_profile_start" | "profile_start" => Some(neolang_profile_start as *const () as usize),
        "neolang_profile_stop" | "profile_stop" => Some(neolang_profile_stop as *const () as usize),
        "neolang_profile_dump_summary" | "profile_dump_summary" => Some(neolang_profile_dump_summary as *const () as usize),
        "neolang_profile_dump_chrome_trace" | "profile_dump_chrome_trace" => Some(neolang_profile_dump_chrome_trace as *const () as usize),
        "neolang_profile_dump_flamegraph" | "profile_dump_flamegraph" => Some(neolang_profile_dump_flamegraph as *const () as usize),
        "neolang_profile_is_active" | "profile_is_active" => Some(neolang_profile_is_active as *const () as usize),

        #[cfg(feature = "window")]
        "neolang_window_create" => Some(crate::runtime_window::neolang_window_create as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_destroy" => Some(crate::runtime_window::neolang_window_destroy as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_is_open" => Some(crate::runtime_window::neolang_window_is_open as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_close" => Some(crate::runtime_window::neolang_window_close as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_poll_events" => Some(crate::runtime_window::neolang_window_poll_events as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_present" => Some(crate::runtime_window::neolang_window_present as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_wait_for_vsync" => Some(crate::runtime_window::neolang_window_wait_for_vsync as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_scale_factor" => Some(crate::runtime_window::neolang_window_scale_factor as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_width" => Some(crate::runtime_window::neolang_window_width as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_height" => Some(crate::runtime_window::neolang_window_height as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_framebuffer_ptr" => Some(crate::runtime_window::neolang_window_framebuffer_ptr as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_framebuffer_len" => Some(crate::runtime_window::neolang_window_framebuffer_len as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_clear" => Some(crate::runtime_window::neolang_window_clear as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_set_pixel" => Some(crate::runtime_window::neolang_window_set_pixel as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_fill_rect" => Some(crate::runtime_window::neolang_window_fill_rect as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_key_down" => Some(crate::runtime_window::neolang_window_key_down as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_key_pressed" => Some(crate::runtime_window::neolang_window_key_pressed as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_key_released" => Some(crate::runtime_window::neolang_window_key_released as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_mouse_down" => Some(crate::runtime_window::neolang_window_mouse_down as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_mouse_pressed" => Some(crate::runtime_window::neolang_window_mouse_pressed as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_mouse_x" => Some(crate::runtime_window::neolang_window_mouse_x as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_mouse_y" => Some(crate::runtime_window::neolang_window_mouse_y as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_scroll_dx" => Some(crate::runtime_window::neolang_window_scroll_dx as *const () as usize),
        #[cfg(feature = "window")]
        "neolang_window_scroll_dy" => Some(crate::runtime_window::neolang_window_scroll_dy as *const () as usize),

        _ => None,
    }
}

pub fn get_runtime_symbols() -> FxHashMap<String, usize> {
    let mut map = FxHashMap::default();
    map.insert("neolang_print_newline".to_string(), neolang_print_newline as *const () as usize);
    map.insert("print".to_string(), neolang_print_i64 as *const () as usize);
    map.insert("print_i64".to_string(), neolang_print_i64 as *const () as usize);
    map.insert("print_f64".to_string(), neolang_print_f64 as *const () as usize);
    map.insert("print_f32".to_string(), neolang_print_f32 as *const () as usize);
    map.insert("print_str".to_string(), neolang_print_str as *const () as usize);
    map.insert("neolang_print_str_auto".to_string(), neolang_print_str_auto as *const () as usize);
    map.insert("neolang_print_part_i64".to_string(), neolang_print_part_i64 as *const () as usize);
    map.insert("neolang_print_part_f64".to_string(), neolang_print_part_f64 as *const () as usize);
    map.insert("neolang_print_part_f32".to_string(), neolang_print_part_f32 as *const () as usize);
    map.insert("neolang_print_part_str".to_string(), neolang_print_part_str as *const () as usize);
    map.insert("neolang_str_len".to_string(), neolang_str_len as *const () as usize);
    map.insert("str_len".to_string(), neolang_str_len as *const () as usize);
    map.insert("neolang_str_byte".to_string(), neolang_str_byte as *const () as usize);
    map.insert("str_byte".to_string(), neolang_str_byte as *const () as usize);
    map.insert("assert_eq".to_string(), neolang_assert_eq_i64 as *const () as usize);
    map.insert("neolang_spawn_task".to_string(), neolang_spawn_task as *const () as usize);
    map.insert("neolang_join_task".to_string(), neolang_join_task as *const () as usize);
    map.insert("neolang_par_for".to_string(), neolang_par_for as *const () as usize);
    map.insert("neolang_parallel_dispatch".to_string(), neolang_parallel_dispatch as *const () as usize);
    map.insert("neolang_alloc".to_string(), neolang_alloc as *const () as usize);
    map.insert("neolang_alloc_bytes".to_string(), neolang_alloc_bytes as *const () as usize);
    map.insert("alloc_bytes".to_string(), neolang_alloc_bytes as *const () as usize);
    map.insert("neolang_alloc_slice".to_string(), neolang_alloc_slice as *const () as usize);
    map.insert("alloc_slice".to_string(), neolang_alloc_slice as *const () as usize);
    map.insert("neolang_region_checkpoint".to_string(), neolang_region_checkpoint as *const () as usize);
    map.insert("neolang_region_restore".to_string(), neolang_region_restore as *const () as usize);
    map.insert("neolang_table_create".to_string(), neolang_table_create as *const () as usize);
    map.insert("neolang_table_spawn".to_string(), neolang_table_spawn as *const () as usize);
    map.insert("neolang_table_push".to_string(), neolang_table_push as *const () as usize);
    map.insert("neolang_table_destroy".to_string(), neolang_table_destroy as *const () as usize);
    map.insert("neolang_table_free".to_string(), neolang_table_free as *const () as usize);
    map.insert("neolang_table_append_all".to_string(), neolang_table_append_all as *const () as usize);
    map.insert("neolang_set_reflection_data".to_string(), neolang_set_reflection_data as *const () as usize);
    map.insert("neolang_reflect_get_type".to_string(), neolang_reflect_get_type as *const () as usize);
    map.insert("neolang_reflect_field_ptr".to_string(), neolang_reflect_field_ptr as *const () as usize);
    map.insert("reflect_field_ptr".to_string(), neolang_reflect_field_ptr as *const () as usize);
    map.insert("neolang_reflect_field_by_name".to_string(), neolang_reflect_field_by_name as *const () as usize);
    map.insert("neolang_reflect_get_field_i64".to_string(), neolang_reflect_get_field_i64 as *const () as usize);
    map.insert("reflect_get".to_string(), neolang_reflect_get_field_i64 as *const () as usize);
    map.insert("neolang_reflect_set_field_i64".to_string(), neolang_reflect_set_field_i64 as *const () as usize);
    map.insert("reflect_set".to_string(), neolang_reflect_set_field_i64 as *const () as usize);
    map.insert("neolang_print_reflected".to_string(), neolang_print_reflected as *const () as usize);
    map.insert("reflect_print".to_string(), neolang_print_reflected as *const () as usize);
    map.insert("neolang_clock_cycles".to_string(), neolang_clock_cycles as *const () as usize);
    map.insert("clock_cycles".to_string(), neolang_clock_cycles as *const () as usize);
    map.insert("neolang_clock_nanos".to_string(), neolang_clock_nanos as *const () as usize);
    map.insert("clock_nanos".to_string(), neolang_clock_nanos as *const () as usize);
    map.insert("neolang_clock_frequency".to_string(), neolang_clock_frequency as *const () as usize);
    map.insert("clock_frequency".to_string(), neolang_clock_frequency as *const () as usize);
    map.insert("neolang_timer_overhead".to_string(), neolang_timer_overhead as *const () as usize);
    map.insert("timer_overhead".to_string(), neolang_timer_overhead as *const () as usize);
    map.insert("neolang_profile_enter".to_string(), neolang_profile_enter as *const () as usize);
    map.insert("profile_enter".to_string(), neolang_profile_enter as *const () as usize);
    map.insert("neolang_profile_exit".to_string(), neolang_profile_exit as *const () as usize);
    map.insert("profile_exit".to_string(), neolang_profile_exit as *const () as usize);
    map.insert("neolang_profile_start".to_string(), neolang_profile_start as *const () as usize);
    map.insert("profile_start".to_string(), neolang_profile_start as *const () as usize);
    map.insert("neolang_profile_stop".to_string(), neolang_profile_stop as *const () as usize);
    map.insert("profile_stop".to_string(), neolang_profile_stop as *const () as usize);
    map.insert("neolang_profile_dump_summary".to_string(), neolang_profile_dump_summary as *const () as usize);
    map.insert("profile_dump_summary".to_string(), neolang_profile_dump_summary as *const () as usize);
    map.insert("neolang_profile_dump_chrome_trace".to_string(), neolang_profile_dump_chrome_trace as *const () as usize);
    map.insert("profile_dump_chrome_trace".to_string(), neolang_profile_dump_chrome_trace as *const () as usize);
    map.insert("neolang_profile_dump_flamegraph".to_string(), neolang_profile_dump_flamegraph as *const () as usize);
    map.insert("profile_dump_flamegraph".to_string(), neolang_profile_dump_flamegraph as *const () as usize);
    map.insert("neolang_profile_is_active".to_string(), neolang_profile_is_active as *const () as usize);
    map.insert("profile_is_active".to_string(), neolang_profile_is_active as *const () as usize);

    #[cfg(feature = "window")]
    {
        map.insert("neolang_window_create".to_string(), crate::runtime_window::neolang_window_create as *const () as usize);
        map.insert("neolang_window_destroy".to_string(), crate::runtime_window::neolang_window_destroy as *const () as usize);
        map.insert("neolang_window_is_open".to_string(), crate::runtime_window::neolang_window_is_open as *const () as usize);
        map.insert("neolang_window_close".to_string(), crate::runtime_window::neolang_window_close as *const () as usize);
        map.insert("neolang_window_poll_events".to_string(), crate::runtime_window::neolang_window_poll_events as *const () as usize);
        map.insert("neolang_window_present".to_string(), crate::runtime_window::neolang_window_present as *const () as usize);
        map.insert("neolang_window_wait_for_vsync".to_string(), crate::runtime_window::neolang_window_wait_for_vsync as *const () as usize);
        map.insert("neolang_window_scale_factor".to_string(), crate::runtime_window::neolang_window_scale_factor as *const () as usize);
        map.insert("neolang_window_width".to_string(), crate::runtime_window::neolang_window_width as *const () as usize);
        map.insert("neolang_window_height".to_string(), crate::runtime_window::neolang_window_height as *const () as usize);
        map.insert("neolang_window_framebuffer_ptr".to_string(), crate::runtime_window::neolang_window_framebuffer_ptr as *const () as usize);
        map.insert("neolang_window_framebuffer_len".to_string(), crate::runtime_window::neolang_window_framebuffer_len as *const () as usize);
        map.insert("neolang_window_clear".to_string(), crate::runtime_window::neolang_window_clear as *const () as usize);
        map.insert("neolang_window_set_pixel".to_string(), crate::runtime_window::neolang_window_set_pixel as *const () as usize);
        map.insert("neolang_window_fill_rect".to_string(), crate::runtime_window::neolang_window_fill_rect as *const () as usize);
        map.insert("neolang_window_key_down".to_string(), crate::runtime_window::neolang_window_key_down as *const () as usize);
        map.insert("neolang_window_key_pressed".to_string(), crate::runtime_window::neolang_window_key_pressed as *const () as usize);
        map.insert("neolang_window_key_released".to_string(), crate::runtime_window::neolang_window_key_released as *const () as usize);
        map.insert("neolang_window_mouse_down".to_string(), crate::runtime_window::neolang_window_mouse_down as *const () as usize);
        map.insert("neolang_window_mouse_pressed".to_string(), crate::runtime_window::neolang_window_mouse_pressed as *const () as usize);
        map.insert("neolang_window_mouse_x".to_string(), crate::runtime_window::neolang_window_mouse_x as *const () as usize);
        map.insert("neolang_window_mouse_y".to_string(), crate::runtime_window::neolang_window_mouse_y as *const () as usize);
        map.insert("neolang_window_scroll_dx".to_string(), crate::runtime_window::neolang_window_scroll_dx as *const () as usize);
        map.insert("neolang_window_scroll_dy".to_string(), crate::runtime_window::neolang_window_scroll_dy as *const () as usize);
    }

    map
}
