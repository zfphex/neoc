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
    if a.artist != b.artist: return a.artist < b.artist
    if a.album != b.album: return a.album < b.album
    if a.disc != b.disc: return a.disc < b.disc
    return a.track < b.track

fn main() -> i32:
    db_path = match env_var("APPDATA"):
        Option.Some(d): format("%/mu/mu.db", d)
        Option.None: return 1
    text = match read_string(db_path):
        Result.Ok(s): s
        Result.Err(_): return 2
    if text.len() == 0:
        return 3
    mut raw = Vec[RawSong]()
    loop line in text.lines():
        if line.len == 0: continue
        title, r1 = line.split_once("\t") or_else: continue
        album, r2 = r1.split_once("\t") or_else: continue
        artist, r3 = r2.split_once("\t") or_else: continue
        disc, r4 = r3.split_once("\t") or_else: continue
        track, _ = r4.split_once("\t") or_else: continue
        raw.push(RawSong(
            title: title, album: album, artist: artist,
            disc: parse_i32(disc) or_else 0, track: parse_i32(track) or_else 0,
        ))
    if raw.len < 1:
        return 4
    raw.sort_by(song_less)
    # Verify sorted order
    loop i in 1..(raw.len as i32):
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
    if x.a != y.a: return x.a < y.a
    return x.b < y.b

fn main() -> i32:
    # str lexicographical ordering
    assert("abc" < "abd")
    assert("abc" <= "abc")
    assert("abd" > "abc")
    assert("abd" >= "abd")
    assert(!("abc" < "abc"))
    assert(String.from("a") < String.from("b"))

    # byte literals (`'A'` -> u8)
    b = 'A'
    assert(b == 65)
    assert('\n' == 10 && '\t' == 9 && '\'' == 39 && '\\' == 92 && '\0' == 0)
    is_digit = match '5':
        '0'..'9': true
        _: false
    assert(is_digit)

    # std/str.neo helpers
    assert((parse_i32("-42") or_else 0) == -42)
    assert((parse_i32("+17") or_else 0) == 17)
    assert((parse_i32("-2147483648") or_else 0) == -2147483647 - 1)
    e1 = match parse_i32(""):
        Result.Err(ParseError.Empty): true
        _: false
    assert(e1)
    e2 = match parse_i32("238.5"):
        Result.Err(ParseError.Invalid): true
        _: false
    assert(e2)
    e3 = match parse_i32("9999999999"):
        Result.Err(ParseError.Overflow): true
        _: false
    assert(e3)
    f = parse_f32("1.5") or_else 0.0
    assert(f > 1.4 && f < 1.6)
    e4 = match parse_f32("."):
        Result.Err(ParseError.Invalid): true
        _: false
    assert(e4)
    h, t = "a=b=c".split_once("=") or_else ("", "")
    assert(h == "a" && t == "b=c")
    e5 = match "abc".split_once("="):
        Option.None: true
        _: false
    assert(e5)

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
