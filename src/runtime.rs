use rustc_hash::FxHashMap;

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_i64(val: i64) {
    println!("{}", val);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_f64(val: f64) {
    println!("{}", val);
}

thread_local! {
    static RUNTIME_REGION: std::cell::RefCell<crate::region::Region> = std::cell::RefCell::new(crate::region::Region::new());
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_alloc(size: usize, align: usize) -> *mut u8 {
    RUNTIME_REGION.with(|r| r.borrow_mut().alloc(size, align))
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_str(ptr: *const u8, len: usize) {
    if ptr.is_null() || len == 0 {
        println!();
        return;
    }
    let slice = unsafe { std::slice::from_raw_parts(ptr, len) };
    let s = String::from_utf8_lossy(slice);
    println!("{}", s);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_assert_eq_i64(a: i64, b: i64) {
    assert_eq!(a, b, "Assertion failed: {} != {}", a, b);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_spawn_task(fn_ptr: usize, arg0: usize, arg1: usize) -> usize {
    if fn_ptr == 0 {
        return 0;
    }
    let handle = std::thread::spawn(move || {
        let f: extern "C" fn(usize, usize) = unsafe { std::mem::transmute(fn_ptr) };
        f(arg0, arg1);
    });
    Box::into_raw(Box::new(handle)) as usize
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_join_task(handle_ptr: usize) {
    if handle_ptr != 0 {
        let handle = unsafe { Box::from_raw(handle_ptr as *mut std::thread::JoinHandle<()>) };
        let _ = handle.join();
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_parallel_dispatch(f1: usize, a1: usize, f2: usize, a2: usize) {
    let h1 = std::thread::spawn(move || {
        let f: extern "C" fn(usize) = unsafe { std::mem::transmute(f1) };
        f(a1);
    });
    let h2 = std::thread::spawn(move || {
        let f: extern "C" fn(usize) = unsafe { std::mem::transmute(f2) };
        f(a2);
    });
    let _ = h1.join();
    let _ = h2.join();
}

#[inline(always)]
pub fn lookup_runtime_symbol(name: &str) -> Option<usize> {
    match name {
        "print" | "print_i64" => Some(neolang_print_i64 as *const () as usize),
        "print_f64" => Some(neolang_print_f64 as *const () as usize),
        "print_str" => Some(neolang_print_str as *const () as usize),
        "assert_eq" => Some(neolang_assert_eq_i64 as *const () as usize),
        "neolang_spawn_task" => Some(neolang_spawn_task as *const () as usize),
        "neolang_join_task" => Some(neolang_join_task as *const () as usize),
        "neolang_parallel_dispatch" => Some(neolang_parallel_dispatch as *const () as usize),
        "neolang_alloc" => Some(neolang_alloc as *const () as usize),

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

        _ => None,
    }
}

pub fn get_runtime_symbols() -> FxHashMap<String, usize> {
    let mut map = FxHashMap::default();
    map.insert("print".to_string(), neolang_print_i64 as *const () as usize);
    map.insert("print_i64".to_string(), neolang_print_i64 as *const () as usize);
    map.insert("print_f64".to_string(), neolang_print_f64 as *const () as usize);
    map.insert("print_str".to_string(), neolang_print_str as *const () as usize);
    map.insert("assert_eq".to_string(), neolang_assert_eq_i64 as *const () as usize);
    map.insert("neolang_spawn_task".to_string(), neolang_spawn_task as *const () as usize);
    map.insert("neolang_join_task".to_string(), neolang_join_task as *const () as usize);
    map.insert("neolang_parallel_dispatch".to_string(), neolang_parallel_dispatch as *const () as usize);
    map.insert("neolang_alloc".to_string(), neolang_alloc as *const () as usize);

    #[cfg(feature = "window")]
    {
        map.insert("neolang_window_create".to_string(), crate::runtime_window::neolang_window_create as *const () as usize);
        map.insert("neolang_window_destroy".to_string(), crate::runtime_window::neolang_window_destroy as *const () as usize);
        map.insert("neolang_window_is_open".to_string(), crate::runtime_window::neolang_window_is_open as *const () as usize);
        map.insert("neolang_window_close".to_string(), crate::runtime_window::neolang_window_close as *const () as usize);
        map.insert("neolang_window_poll_events".to_string(), crate::runtime_window::neolang_window_poll_events as *const () as usize);
        map.insert("neolang_window_present".to_string(), crate::runtime_window::neolang_window_present as *const () as usize);
        map.insert("neolang_window_wait_for_vsync".to_string(), crate::runtime_window::neolang_window_wait_for_vsync as *const () as usize);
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
    }

    map
}
