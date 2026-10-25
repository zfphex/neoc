use rustc_hash::FxHashMap;

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_i64(val: i64) {
    println!("{}", val);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_f64(val: f64) {
    println!("{}", val);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_print_str(ptr: *const u8, len: usize) {
    let s = unsafe { std::str::from_utf8_unchecked(std::slice::from_raw_parts(ptr, len)) };
    println!("{}", s);
}

#[unsafe(no_mangle)]
pub extern "C" fn neolang_assert_eq_i64(a: i64, b: i64) {
    assert_eq!(a, b, "Assertion failed: {} != {}", a, b);
}

pub fn get_runtime_symbols() -> FxHashMap<String, usize> {
    let mut map = FxHashMap::default();
    map.insert("print".to_string(), neolang_print_i64 as *const () as usize);
    map.insert("print_i64".to_string(), neolang_print_i64 as *const () as usize);
    map.insert("print_f64".to_string(), neolang_print_f64 as *const () as usize);
    map.insert("print_str".to_string(), neolang_print_str as *const () as usize);
    map.insert("assert_eq".to_string(), neolang_assert_eq_i64 as *const () as usize);
    map
}
