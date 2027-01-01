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
    assert(written == payload.len())
    assert(file_exists(path))

    loaded = match read_string(path):
        Result.Ok(s): s
        Result.Err(_): String.from("")
    assert(loaded == payload)

    # read_bytes + Vec.resize check
    bytes = match read_bytes(path):
        Result.Ok(b): b
        Result.Err(_): Vec[u8]()
    assert(bytes.len() == payload.len())
    assert(bytes[0] == 78)  # 'N'

    # Handle-based FileMode.Append + @drop auto-close
    mut f_ok = false
    match file_open(path, FileMode.Append):
        Result.Ok(fh):
            mut f = fh
            extra: [u8, 3] = [97, 98, 99]
            match f.file_write(extra):
                Result.Ok(n): f_ok = n == 3
                Result.Err(_): f_ok = false
        Result.Err(_):
            f_ok = false
    assert(f_ok)

    after = match read_bytes(path):
        Result.Ok(b): b
        Result.Err(_): Vec[u8]()
    assert(after.len() == payload.len() + 3)
    assert(after[payload.len()] == 97)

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

    // Verify reading and parsing the real mu.db via std/file.neo + std/str.neo + str.lines() + Vec.sort_by.
    let tmp_dir = std::env::temp_dir().join("neolang_mu_db_test");
    let _ = fs::create_dir_all(&tmp_dir);
    let neo_path = tmp_dir.join("test_mu_db.neo");

    let src = r#"use file
use str

struct RawSong:
    title: str = ""
    album: str = ""
    artist: str = ""
    disc: i32 = 1
    track: i32 = 1

fn song_less(a: RawSong, b: RawSong) -> bool:
    if a.artist != b.artist:
        return a.artist < b.artist
    if a.album != b.album:
        return a.album < b.album
    if a.disc != b.disc:
        return a.disc < b.disc
    return a.track < b.track

fn main() -> i32:
    db_path = match env_var("APPDATA"):
        Some(d): format("%/mu/mu.db", d)
        None: return 1
    text = read_string(db_path) or return 2
    if text.len() == 0:
        return 3
    mut raw = Vec[RawSong]()
    loop line in text.lines():
        if line.len() == 0:
            continue
        title, r1 = line.split_once("\t") or continue
        album, r2 = r1.split_once("\t") or continue
        artist, r3 = r2.split_once("\t") or continue
        disc, r4 = r3.split_once("\t") or continue
        track, _ = r4.split_once("\t") or continue
        raw.push(RawSong(
            title: title, album: album, artist: artist,
            disc: disc.parse_i32() or 0, track: track.parse_i32() or 0,
        ))
    if raw.len() < 1:
        return 4
    raw.sort_by(song_less)
    # Verify sorted order
    loop i in 1..(raw.len() as i32):
        if song_less(raw[i], raw[i - 1]):
            return 5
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

#[test]
fn str_ops_sort_by_and_compiler_fixes() {
    let tmp_dir = std::env::temp_dir().join("neolang_str_sort_test");
    let _ = fs::create_dir_all(&tmp_dir);
    let neo_path = tmp_dir.join("test_str_sort.neo");

    let src = r##"use str

struct Pair:
    a: i32
    b: i32

fn i32_less(a: i32, b: i32) -> bool:
    return a < b

fn pair_less(x: Pair, y: Pair) -> bool:
    if x.a != y.a:
        return x.a < y.a
    return x.b < y.b

fn main() -> i32:
    # str lexicographical ordering
    assert("abc" < "abd")
    assert("abc" <= "abc")
    assert("abd" > "abc")
    assert("abd" >= "abd")
    assert(!("abc" < "abc"))
    assert(String.from("a") < String.from("b"))

    # byte literals (`b'A'` -> u8) and char literals (`'A'` -> char)
    b = b'A'
    assert(b == 65)
    assert(b'\n' == 10 && b'\t' == 9 && b'\'' == 39 && b'\\' == 92 && b'\0' == 0)
    is_digit = match b'5':
        b'0'..b'9': true
        _: false
    assert(is_digit)
    is_char_digit = match '5':
        '0'..'9': true
        _: false
    assert(is_char_digit)

    # std/str.neo helpers
    assert(("-42".parse_i32() or 0) == -42)
    assert(("+17".parse_i32() or 0) == 17)
    assert(("-2147483648".parse_i32() or 0) == -2147483647 - 1)
    assert("".parse_i32() is Err(ParseError.Empty))
    assert("238.5".parse_i32() is Err(ParseError.Invalid))
    assert("9999999999".parse_i32() is Err(ParseError.Overflow))
    f = "1.5".parse_f32() or 0.0
    assert(f > 1.4 && f < 1.6)
    assert(".".parse_f32() is Err(ParseError.Invalid))
    h, t = "a=b=c".split_once("=") or ("", "")
    assert(h == "a" && t == "b=c")
    assert("abc".split_once("=") is None)

    # Vec.sort_by on scalars and structs
    mut nums = Vec[i32]()
    nums.push(4)
    nums.push(1)
    nums.push(3)
    nums.push(2)
    nums.sort_by(i32_less)
    assert(nums[0] == 1 && nums[1] == 2 && nums[2] == 3 && nums[3] == 4)

    mut pairs = Vec[Pair]()
    pairs.push(Pair(a: 2, b: 1))
    pairs.push(Pair(a: 1, b: 3))
    pairs.push(Pair(a: 1, b: 2))
    pairs.sort_by(pair_less)
    assert(pairs[0].a == 1 && pairs[0].b == 2)
    assert(pairs[1].a == 1 && pairs[1].b == 3)
    assert(pairs[2].a == 2 && pairs[2].b == 1)

    # Copy-aggregate value semantics on Vec indexing
    cur = pairs[0]
    pairs[0] = pairs[2]
    assert(cur.a == 1 && cur.b == 2)

    # Match-arm tail move of owned String
    opt: Option[String] = Option.Some(String.from("hello"))
    s = match opt:
        Option.Some(v):
            mut t = v
            t.push_str("_world")
            t
        Option.None:
            String.from("")
    assert(s == "hello_world")
    return 0
"##;
    fs::write(&neo_path, src).expect("write temp str_sort test");
    let prog = compile_file(&neo_path, native_opts()).unwrap_or_else(|err| {
        panic!("str_sort test failed to compile:\n{}", err.render());
    });
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_code(&prog.linked.code).expect("JIT load");
    let code = jit.call_i32(entry);
    assert_eq!(code, 0, "str_sort test returned {code}");

    let _ = fs::remove_file(&neo_path);
    let _ = fs::remove_dir(&tmp_dir);
}

#[test]
fn std_file_mmap_stat_rename_and_qos() {
    let tmp_dir = std::env::temp_dir().join("neolang_file_mmap_test");
    let _ = fs::create_dir_all(&tmp_dir);
    let neo_path = tmp_dir.join("test_mmap.neo");
    let data_path = tmp_dir.join("mapped.bin");
    let renamed_path = tmp_dir.join("mapped_renamed.bin");
    let empty_path = tmp_dir.join("empty.bin");
    let _ = fs::remove_file(&data_path);
    let _ = fs::remove_file(&renamed_path);
    let _ = fs::remove_file(&empty_path);

    let data_str = data_path.to_string_lossy().replace('\\', "/");
    let renamed_str = renamed_path.to_string_lossy().replace('\\', "/");
    let empty_str = empty_path.to_string_lossy().replace('\\', "/");

    let src = format!(
        r#"use file

fn bg_read_sum(own m: FileMap) -> u64:
    thread_set_qos(QOS_ECO)
    sl = m.as_slice()
    mut s: u64 = 0
    mut i: u64 = 0
    loop i < sl.len():
        s += sl[i] as u64
        i += 1
    m.discard(0, sl.len())
    return s

fn main() -> i32:
    p = "{data_str}"
    p2 = "{renamed_str}"
    pe = "{empty_str}"

    payload = "DAWn mmap test payload 0123456789"
    _ = write_string(p, payload) or return 1
    _ = write_string(pe, "") or return 2

    # file_stat check
    (sz, mtime) = match file_stat(p):
        Option.Some(v): v
        Option.None: return 3
    assert(sz == payload.len())
    assert(mtime > 0)

    # Empty file mmap
    em = FileMap.open(pe) or return 4
    assert(em.len == 0)
    assert(em.as_slice().len() == 0)

    # Non-empty mmap + prefetch + share across spawn + drop
    mut expected: u64 = 0
    mut m1 = FileMap.open(p) or return 5
    assert(m1.len == payload.len())
    m1.prefetch(0, m1.len)
    if true:
        sl = m1.as_slice()
        assert(sl.len() == payload.len())
        assert(sl[0] == 68) # 'D'
        mut i: u64 = 0
        loop i < sl.len():
            expected += sl[i] as u64
            i += 1
    m2 = m1.share()
    t = spawn bg_read_sum(m2)
    got = t.join()
    assert(got == expected)
    file_map_drop(m1)

    # Atomic rename after dropping mappings
    _ = file_rename(p, p2) or return 6
    assert(!file_exists(p))
    assert(file_exists(p2))
    return 0
"#
    );

    fs::write(&neo_path, src).expect("write temp mmap test");
    let prog = compile_file(&neo_path, native_opts()).unwrap_or_else(|err| {
        panic!("mmap test failed to compile:\n{}", err.render());
    });
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_code(&prog.linked.code).expect("JIT load");
    let code = jit.call_i32(entry);
    assert_eq!(code, 0, "mmap test returned {code}");

    let _ = fs::remove_file(&neo_path);
    let _ = fs::remove_file(&data_path);
    let _ = fs::remove_file(&renamed_path);
    let _ = fs::remove_file(&empty_path);
    let _ = fs::remove_dir(&tmp_dir);
}
