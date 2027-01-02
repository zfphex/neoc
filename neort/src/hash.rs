//! Zero-dependency pure-Rust scalar BLAKE3 implementation for `std/hash.neo`.
//! Follows the official BLAKE3 specification (hash, keyed_hash, derive_key).

#![allow(unsafe_code)]

const BLOCK_LEN: usize = 64;
const CHUNK_LEN: usize = 1024;

const CHUNK_START: u32 = 1 << 0;
const CHUNK_END: u32 = 1 << 1;
const PARENT: u32 = 1 << 2;
const ROOT: u32 = 1 << 3;
const KEYED_HASH: u32 = 1 << 4;
const DERIVE_KEY_CONTEXT: u32 = 1 << 5;
const DERIVE_KEY_MATERIAL: u32 = 1 << 6;

const IV: [u32; 8] = [
    0x6A09_E667, 0xBB67_AE85, 0x3C6E_F372, 0xA54F_F53A,
    0x510E_527F, 0x9B05_688C, 0x1F83_D9AB, 0x5BE0_CD19,
];

const MSG_PERM: [usize; 16] = [2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8];

#[inline(always)]
fn g(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize, mx: u32, my: u32) {
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(mx);
    s[d] = (s[d] ^ s[a]).rotate_right(16);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(12);
    s[a] = s[a].wrapping_add(s[b]).wrapping_add(my);
    s[d] = (s[d] ^ s[a]).rotate_right(8);
    s[c] = s[c].wrapping_add(s[d]);
    s[b] = (s[b] ^ s[c]).rotate_right(7);
}

#[inline(always)]
fn compress(cv: &[u32; 8], block_words: &[u32; 16], counter: u64, block_len: u32, flags: u32) -> [u32; 16] {
    let mut s = [
        cv[0], cv[1], cv[2], cv[3], cv[4], cv[5], cv[6], cv[7],
        IV[0], IV[1], IV[2], IV[3], counter as u32, (counter >> 32) as u32, block_len, flags,
    ];
    let mut m = *block_words;
    let mut r = 0;
    while r < 7 {
        g(&mut s, 0, 4, 8, 12, m[0], m[1]);
        g(&mut s, 1, 5, 9, 13, m[2], m[3]);
        g(&mut s, 2, 6, 10, 14, m[4], m[5]);
        g(&mut s, 3, 7, 11, 15, m[6], m[7]);
        g(&mut s, 0, 5, 10, 15, m[8], m[9]);
        g(&mut s, 1, 6, 11, 12, m[10], m[11]);
        g(&mut s, 2, 7, 8, 13, m[12], m[13]);
        g(&mut s, 3, 4, 9, 14, m[14], m[15]);
        if r < 6 {
            let mut next = [0u32; 16];
            let mut i = 0;
            while i < 16 {
                next[i] = m[MSG_PERM[i]];
                i += 1;
            }
            m = next;
        }
        r += 1;
    }
    let mut i = 0;
    while i < 8 {
        s[i] ^= s[i + 8];
        s[i + 8] ^= cv[i];
        i += 1;
    }
    s
}

#[inline(always)]
fn first_8(s: [u32; 16]) -> [u32; 8] {
    [s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]
}

#[inline(always)]
fn words_from_le_bytes(src: &[u8], out: &mut [u32]) {
    let mut i = 0;
    while i < out.len() {
        let o = i * 4;
        out[i] = u32::from_le_bytes([src[o], src[o + 1], src[o + 2], src[o + 3]]);
        i += 1;
    }
}

struct Output {
    cv: [u32; 8],
    block_words: [u32; 16],
    counter: u64,
    block_len: u32,
    flags: u32,
}

impl Output {
    #[inline]
    fn chaining_value(&self) -> [u32; 8] {
        first_8(compress(&self.cv, &self.block_words, self.counter, self.block_len, self.flags))
    }

    #[inline]
    fn root_32(&self) -> [u8; 32] {
        let words = compress(&self.cv, &self.block_words, 0, self.block_len, self.flags | ROOT);
        let mut out = [0u8; 32];
        let mut i = 0;
        while i < 8 {
            out[i * 4..i * 4 + 4].copy_from_slice(&words[i].to_le_bytes());
            i += 1;
        }
        out
    }
}

struct ChunkState {
    cv: [u32; 8],
    counter: u64,
    buf: [u8; BLOCK_LEN],
    buf_len: u8,
    blocks_compressed: u8,
    flags: u32,
}

impl ChunkState {
    fn new(key_words: [u32; 8], counter: u64, flags: u32) -> Self {
        Self { cv: key_words, counter, buf: [0; BLOCK_LEN], buf_len: 0, blocks_compressed: 0, flags }
    }

    #[inline]
    fn len(&self) -> usize {
        BLOCK_LEN * (self.blocks_compressed as usize) + (self.buf_len as usize)
    }

    #[inline]
    fn start_flag(&self) -> u32 {
        if self.blocks_compressed == 0 { CHUNK_START } else { 0 }
    }

    fn update(&mut self, mut input: &[u8]) {
        while !input.is_empty() {
            if self.buf_len as usize == BLOCK_LEN {
                let mut words = [0u32; 16];
                words_from_le_bytes(&self.buf, &mut words);
                self.cv = first_8(compress(
                    &self.cv,
                    &words,
                    self.counter,
                    BLOCK_LEN as u32,
                    self.flags | self.start_flag(),
                ));
                self.blocks_compressed += 1;
                self.buf_len = 0;
            }
            if self.buf_len == 0 {
                while input.len() > BLOCK_LEN {
                    let mut words = [0u32; 16];
                    words_from_le_bytes(&input[..BLOCK_LEN], &mut words);
                    self.cv = first_8(compress(
                        &self.cv,
                        &words,
                        self.counter,
                        BLOCK_LEN as u32,
                        self.flags | self.start_flag(),
                    ));
                    self.blocks_compressed += 1;
                    input = &input[BLOCK_LEN..];
                }
            }
            let take = (BLOCK_LEN - self.buf_len as usize).min(input.len());
            self.buf[self.buf_len as usize..self.buf_len as usize + take].copy_from_slice(&input[..take]);
            self.buf_len += take as u8;
            input = &input[take..];
        }
    }

    fn output(&self) -> Output {
        let mut block = [0u8; BLOCK_LEN];
        block[..self.buf_len as usize].copy_from_slice(&self.buf[..self.buf_len as usize]);
        let mut words = [0u32; 16];
        words_from_le_bytes(&block, &mut words);
        Output {
            cv: self.cv,
            block_words: words,
            counter: self.counter,
            block_len: self.buf_len as u32,
            flags: self.flags | self.start_flag() | CHUNK_END,
        }
    }
}

fn parent_output(left: [u32; 8], right: [u32; 8], key_words: [u32; 8], flags: u32) -> Output {
    let mut block_words = [0u32; 16];
    block_words[..8].copy_from_slice(&left);
    block_words[8..].copy_from_slice(&right);
    Output { cv: key_words, block_words, counter: 0, block_len: BLOCK_LEN as u32, flags: flags | PARENT }
}

fn hash_internal(key_words: [u32; 8], flags: u32, mut input: &[u8]) -> [u8; 32] {
    let mut chunk = ChunkState::new(key_words, 0, flags);
    let mut cv_stack = [[0u32; 8]; 54];
    let mut cv_stack_len: usize = 0;

    while !input.is_empty() {
        if chunk.len() == CHUNK_LEN {
            let mut new_cv = chunk.output().chaining_value();
            let mut total_chunks = chunk.counter + 1;
            while (total_chunks & 1) == 0 {
                cv_stack_len -= 1;
                new_cv = parent_output(cv_stack[cv_stack_len], new_cv, key_words, flags).chaining_value();
                total_chunks >>= 1;
            }
            cv_stack[cv_stack_len] = new_cv;
            cv_stack_len += 1;
            chunk = ChunkState::new(key_words, chunk.counter + 1, flags);
        }
        let take = (CHUNK_LEN - chunk.len()).min(input.len());
        chunk.update(&input[..take]);
        input = &input[take..];
    }

    let mut out = chunk.output();
    while cv_stack_len > 0 {
        cv_stack_len -= 1;
        out = parent_output(cv_stack[cv_stack_len], out.chaining_value(), key_words, flags);
    }
    out.root_32()
}

pub fn blake3_hash(input: &[u8]) -> [u8; 32] {
    hash_internal(IV, 0, input)
}

pub fn blake3_keyed_hash(key: &[u8; 32], input: &[u8]) -> [u8; 32] {
    let mut kw = [0u32; 8];
    words_from_le_bytes(key, &mut kw);
    hash_internal(kw, KEYED_HASH, input)
}

pub fn blake3_derive_key(context: &str, material: &[u8]) -> [u8; 32] {
    let ctx_key = hash_internal(IV, DERIVE_KEY_CONTEXT, context.as_bytes());
    let mut kw = [0u32; 8];
    words_from_le_bytes(&ctx_key, &mut kw);
    hash_internal(kw, DERIVE_KEY_MATERIAL, material)
}

fn encode_hex_32(digest: &[u8; 32], out64: &mut [u8; 64]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut i = 0;
    while i < 32 {
        let b = digest[i];
        out64[i * 2] = HEX[(b >> 4) as usize];
        out64[i * 2 + 1] = HEX[(b & 0x0F) as usize];
        i += 1;
    }
}

crate::export_rt! {
    resolve_hash_symbol;

    fn neolang_blake3_hash(data_ptr: *const u8, data_len: u64, out32: *mut u8) {
        if out32.is_null() {
            return;
        }
        let bytes = if data_ptr.is_null() || data_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(data_ptr, data_len as usize) }
        };
        let digest = blake3_hash(bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(digest.as_ptr(), out32, 32);
        }
    }

    fn neolang_blake3_hex(data_ptr: *const u8, data_len: u64, out64: *mut u8) {
        if out64.is_null() {
            return;
        }
        let bytes = if data_ptr.is_null() || data_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(data_ptr, data_len as usize) }
        };
        let digest = blake3_hash(bytes);
        let mut hex = [0u8; 64];
        encode_hex_32(&digest, &mut hex);
        unsafe {
            std::ptr::copy_nonoverlapping(hex.as_ptr(), out64, 64);
        }
    }

    fn neolang_blake3_keyed(key32: *const u8, data_ptr: *const u8, data_len: u64, out32: *mut u8) {
        if key32.is_null() || out32.is_null() {
            return;
        }
        let mut key = [0u8; 32];
        unsafe {
            std::ptr::copy_nonoverlapping(key32, key.as_mut_ptr(), 32);
        }
        let bytes = if data_ptr.is_null() || data_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(data_ptr, data_len as usize) }
        };
        let digest = blake3_keyed_hash(&key, bytes);
        unsafe {
            std::ptr::copy_nonoverlapping(digest.as_ptr(), out32, 32);
        }
    }

    fn neolang_blake3_derive_key(
        ctx_ptr: *const u8,
        ctx_len: u64,
        mat_ptr: *const u8,
        mat_len: u64,
        out32: *mut u8,
    ) {
        if out32.is_null() {
            return;
        }
        let ctx_bytes = if ctx_ptr.is_null() || ctx_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(ctx_ptr, ctx_len as usize) }
        };
        let ctx = std::str::from_utf8(ctx_bytes).unwrap_or("");
        let mat = if mat_ptr.is_null() || mat_len == 0 {
            &[][..]
        } else {
            unsafe { std::slice::from_raw_parts(mat_ptr, mat_len as usize) }
        };
        let derived = blake3_derive_key(ctx, mat);
        unsafe {
            std::ptr::copy_nonoverlapping(derived.as_ptr(), out32, 32);
        }
    }
}

/// Hardware-accelerated SHA-256 via macOS CommonCrypto (`CC_SHA256` in `libSystem`),
/// used by `neoc` for fast Mach-O ad-hoc `LC_CODE_SIGNATURE` page hashing.
#[cfg(target_os = "macos")]
pub fn sha256_hw(data: &[u8]) -> Option<[u8; 32]> {
    let len = u32::try_from(data.len()).ok()?;
    unsafe extern "C" {
        fn CC_SHA256(data: *const u8, len: u32, md: *mut u8) -> *mut u8;
    }
    let mut out = [0u8; 32];
    unsafe {
        CC_SHA256(data.as_ptr(), len, out.as_mut_ptr());
    }
    Some(out)
}

#[cfg(not(target_os = "macos"))]
pub fn sha256_hw(_data: &[u8]) -> Option<[u8; 32]> {
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn to_hex(d: [u8; 32]) -> String {
        let mut buf = [0u8; 64];
        encode_hex_32(&d, &mut buf);
        std::str::from_utf8(&buf).unwrap().to_string()
    }

    fn official_input(len: usize) -> Vec<u8> {
        (0..len).map(|i| (i % 251) as u8).collect()
    }

    #[test]
    fn official_blake3_test_vectors() {
        // Empty input
        assert_eq!(
            to_hex(blake3_hash(b"")),
            "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
        );
        // 1 byte
        assert_eq!(
            to_hex(blake3_hash(&official_input(1))),
            "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213"
        );
        // Exact 1-chunk boundary (1024 bytes)
        assert_eq!(
            to_hex(blake3_hash(&official_input(1024))),
            "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7"
        );
        // Multi-chunk (1025 bytes)
        assert_eq!(
            to_hex(blake3_hash(&official_input(1025))),
            "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444"
        );
        // Multi-level tree (102400 bytes = 100 chunks)
        assert_eq!(
            to_hex(blake3_hash(&official_input(102400))),
            "bc3e3d41a1146b069abffad3c0d44860cf664390afce4d9661f7902e7943e085"
        );

        // Official keyed_hash vector (key = "whats the Elvish word for friend", input_len = 0 and 1025)
        let key: [u8; 32] = *b"whats the Elvish word for friend";
        assert_eq!(
            to_hex(blake3_keyed_hash(&key, b"")),
            "92b2b75604ed3c761f9d6f62392c8a9227ad0ea3f09573e783f1498a4ed60d26"
        );
        assert_eq!(
            to_hex(blake3_keyed_hash(&key, &official_input(1025))),
            "357dc55de0c7e382c900fd6e320acc04146be01db6a8ce7210b7189bd664ea69"
        );

        // Official derive_key vector (context = "BLAKE3 2019-12-27 16:29:52 test vectors context", input_len = 0)
        let ctx = "BLAKE3 2019-12-27 16:29:52 test vectors context";
        assert_eq!(
            to_hex(blake3_derive_key(ctx, b"")),
            "2cc39783c223154fea8dfb7c1b1660f2ac2dcbd1c1de8277b0b0dd39b7e50d7d"
        );
    }
}
