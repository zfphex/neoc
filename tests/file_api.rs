//! Integration tests for `std/file.neo` and `Vec.resize`.

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;
use std::fs;
use std::path::Path;

fn native_opts() -> CompileOptions {
    CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    }
}

#[test]
fn std_file_roundtrip_and_errors() {
    let tmp_dir = std::env::temp_dir().join("neolang_file_api_test");
    let _ = fs::create_dir_all(&tmp_dir);
    let neo_path = tmp_dir.join("test_file_api.neo");
    let data_path = tmp_dir.join("sample.txt");
    let missing_path = tmp_dir.join("definitely_missing_12345.txt");
    let _ = fs::remove_file(&data_path);
    let _ = fs::remove_file(&missing_path);

    let data_str = data_path.to_string_lossy().replace('\\', "/");
    let missing_str = missing_path.to_string_lossy().replace('\\', "/");

    let src = format!(
        r#"use file

fn main() -> i32:
    path = "{data_str}"
    missing = "{missing_str}"

    assert(!file_exists(missing))
    not_found_ok = match read_string(missing):
        Result.Ok(_): false
        Result.Err(e): e == FileError.NotFound
    assert(not_found_ok)

    # write_string + read_string roundtrip
    payload = "Now You Know\tXen\tArca\t1\t1\tpath\t0.4\t2014\t238.3\n"
    written = match write_string(path, payload):
        Result.Ok(n): n
        Result.Err(_): 0
    assert(written == payload.len)
    assert(file_exists(path))

    loaded = match read_string(path):
        Result.Ok(s): s
        Result.Err(_): String.from("")
    assert(loaded == payload)

    # read_bytes + Vec.resize check
    bytes = match read_bytes(path):
        Result.Ok(b): b
        Result.Err(_): Vec[u8]()
    assert(bytes.len == payload.len)
    assert(bytes[0] == 78)  # 'N'

    # Handle-based FileMode.Append + @drop auto-close
    mut f_ok = false
    match file_open(path, FileMode.Append):
        Result.Ok(fh):
            mut f = fh
            extra: [u8, 3] = [97, 98, 99]
            match f.file_write(extra.as_slice()):
                Result.Ok(n): f_ok = n == 3
                Result.Err(_): f_ok = false
        Result.Err(_):
            f_ok = false
    assert(f_ok)

    after = match read_bytes(path):
        Result.Ok(b): b
        Result.Err(_): Vec[u8]()
    assert(after.len == payload.len + 3)
    assert(after[payload.len] == 97)

    # env_var check (PATH exists on Windows and Unix)
    has_path = match env_var("PATH"):
        Option.Some(v): v.len() > 0
        Option.None: false
    assert(has_path)
    missing_env = match env_var("NEOLANG_NONEXISTENT_ENV_98765"):
        Option.Some(_): true
        Option.None: false
    assert(!missing_env)

    return 0
"#
    );

    fs::write(&neo_path, src).expect("write temp .neo test");

    let prog = compile_file(&neo_path, native_opts()).unwrap_or_else(|err| {
        panic!("file_api test failed to compile:\n{}", err.render());
    });
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_code(&prog.linked.code).expect("JIT load");
    let code = jit.call_i32(entry);
    assert_eq!(code, 0, "file_api test returned non-zero exit code {code}");

    let _ = fs::remove_file(&neo_path);
    let _ = fs::remove_file(&data_path);
    let _ = fs::remove_dir(&tmp_dir);
}

#[test]
fn mu_db_real_file_parses_cleanly() {
    let appdata = std::env::var("APPDATA").ok();
    let Some(dir) = appdata else { return };
    let db_path = Path::new(&dir).join("mu").join("mu.db");
    if !db_path.exists() {
        return;
    }

    // Verify reading the real mu.db via std/file.neo succeeds and returns non-empty valid UTF-8.
    let tmp_dir = std::env::temp_dir().join("neolang_mu_db_test");
    let _ = fs::create_dir_all(&tmp_dir);
    let neo_path = tmp_dir.join("test_mu_db.neo");

    let src = r#"use file

fn main() -> i32:
    mut p = match env_var("APPDATA"):
        Option.Some(d): d
        Option.None: return 1
    p.push_str("/mu/mu.db")
    text = match read_string(p):
        Result.Ok(s): s
        Result.Err(_): return 2
    if text.len() == 0:
        return 3
    # Count non-empty lines
    mut lines: i32 = 0
    mut pos: u64 = 0
    s = text.as_str()
    loop pos < s.len:
        mut end = pos
        loop end < s.len && s[end] != 10:
            end += 1
        if end > pos:
            lines += 1
        pos = if end < s.len: end + 1 else: s.len
    if lines < 1:
        return 4
    return 0
"#;
    fs::write(&neo_path, src).expect("write temp mu_db test");
    let prog = compile_file(&neo_path, native_opts()).unwrap_or_else(|err| {
        panic!("mu_db test failed to compile:\n{}", err.render());
    });
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_code(&prog.linked.code).expect("JIT load");
    let code = jit.call_i32(entry);
    assert_eq!(code, 0, "mu_db test returned {code}");

    let _ = fs::remove_file(&neo_path);
    let _ = fs::remove_dir(&tmp_dir);
}
