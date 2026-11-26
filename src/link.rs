//! Binary code buffer (`CodeBuf`), local branch label patching, relocations,
//! linear linking, JIT memory mapping (Phase 1), and AOT emitters (Phase 6).

/// Function-local branch target label.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Label(pub u32);

/// External symbol relocation emitted by a function for the linear linker.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RelocKind {
    /// x86-64 32-bit PC-relative call/jmp displacement (relative to offset + 4).
    X86Rel32,
    /// AArch64 26-bit PC-relative `b` / `bl` instruction at `offset`.
    Arm64Branch26,
    /// AArch64 PC-relative `adr` / `adrp+add` to static rodata entry `target_fn` (as `DataId`).
    Arm64DataAdr,
    /// x86-64 RIP-relative `lea reg, [rip + disp32]` to static rodata entry `target_fn` (as `DataId`).
    X86DataRipRel32,
    /// Absolute 64-bit address patched into a movabs/data slot.
    Abs64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Reloc {
    pub offset: u32,
    pub target_fn: u32,
    pub kind: RelocKind,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FixupKind {
    /// x86-64 rel32 immediate at `offset` (PC = offset + 4).
    X86Rel32,
    /// AArch64 `b` / `bl` imm26 at `offset` (bits 25:0, scaled by 4).
    Arm64B26,
    /// AArch64 `b.cond` / `cbz` / `cbnz` imm19 at `offset` (bits 23:5, scaled by 4).
    Arm64B19,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fixup {
    offset: u32,
    label: Label,
    kind: FixupKind,
}

/// Reusable machine-code emission buffer (lives inside `WorkerScratch`).
#[derive(Debug, Default)]
pub struct CodeBuf {
    bytes: Vec<u8>,
    labels: Vec<Option<u32>>,
    fixups: Vec<Fixup>,
    relocs: Vec<Reloc>,
}

impl CodeBuf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.bytes.clear();
        self.labels.clear();
        self.fixups.clear();
        self.relocs.clear();
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.bytes.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.bytes.is_empty()
    }

    #[inline]
    pub fn bytes(&self) -> &[u8] {
        &self.bytes
    }

    #[inline]
    pub fn relocs(&self) -> &[Reloc] {
        &self.relocs
    }

    #[inline]
    pub fn emit_u8(&mut self, b: u8) {
        self.bytes.push(b);
    }

    #[inline]
    pub fn emit_u16(&mut self, v: u16) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn emit_u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn emit_u64(&mut self, v: u64) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    pub fn emit_bytes(&mut self, data: &[u8]) {
        self.bytes.extend_from_slice(data);
    }

    pub fn new_label(&mut self) -> Label {
        let id = Label(self.labels.len() as u32);
        self.labels.push(None);
        id
    }

    pub fn bind_label(&mut self, label: Label) {
        let slot = &mut self.labels[label.0 as usize];
        assert!(slot.is_none(), "label {:?} bound more than once", label);
        *slot = Some(self.bytes.len() as u32);
    }

    pub fn add_fixup(&mut self, offset: u32, label: Label, kind: FixupKind) {
        self.fixups.push(Fixup {
            offset,
            label,
            kind,
        });
    }

    pub fn add_reloc(&mut self, offset: u32, target_fn: u32, kind: RelocKind) {
        self.relocs.push(Reloc {
            offset,
            target_fn,
            kind,
        });
    }

    /// Resolves all function-local branch fixups with strict bounds & alignment checks.
    pub fn finish_labels(&mut self) -> Result<(), String> {
        for &fix in &self.fixups {
            let target = self.labels[fix.label.0 as usize]
                .ok_or_else(|| format!("unbound local label {:?}", fix.label))?;
            let off = fix.offset as usize;
            match fix.kind {
                FixupKind::X86Rel32 => {
                    let delta = (target as i64) - (fix.offset as i64 + 4);
                    let disp = i32::try_from(delta)
                        .map_err(|_| format!("x86_64 rel32 overflow: {delta}"))?;
                    self.bytes[off..off + 4].copy_from_slice(&disp.to_le_bytes());
                }
                FixupKind::Arm64B26 => {
                    let delta = (target as i64) - (fix.offset as i64);
                    if delta & 3 != 0 {
                        return Err(format!("aarch64 B26 unaligned delta: {delta}"));
                    }
                    let imm26 = delta >> 2;
                    if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                        return Err(format!("aarch64 B26 branch out of range: {delta}"));
                    }
                    let mut inst = u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap());
                    inst = (inst & !0x03FF_FFFF) | ((imm26 as u32) & 0x03FF_FFFF);
                    self.bytes[off..off + 4].copy_from_slice(&inst.to_le_bytes());
                }
                FixupKind::Arm64B19 => {
                    let delta = (target as i64) - (fix.offset as i64);
                    if delta & 3 != 0 {
                        return Err(format!("aarch64 B19 unaligned delta: {delta}"));
                    }
                    let imm19 = delta >> 2;
                    if !(-(1 << 18)..(1 << 18)).contains(&imm19) {
                        return Err(format!("aarch64 B19 branch out of range: {delta}"));
                    }
                    let mut inst = u32::from_le_bytes(self.bytes[off..off + 4].try_into().unwrap());
                    inst = (inst & !(0x7_FFFF << 5)) | (((imm19 as u32) & 0x7_FFFF) << 5);
                    self.bytes[off..off + 4].copy_from_slice(&inst.to_le_bytes());
                }
            }
        }
        Ok(())
    }
}

// ---------------------------------------------------------------------------
// Linear Linker: Concatenate Function CodeBufs & Patch Relocations
// ---------------------------------------------------------------------------

use crate::config::TargetArch;

#[derive(Debug)]
pub struct LinkedProgram {
    pub arch: TargetArch,
    pub code: Vec<u8>,
    pub fn_offsets: Vec<usize>,
    pub entry_offset: Option<usize>,
}

/// Concatenates per-function compiled machine code buffers + static read-only data
/// blobs into one flat executable image and patches all relocations in O(N).
pub fn link_functions(
    arch: TargetArch,
    fn_bufs: &[CodeBuf],
    entry_fn: Option<usize>,
) -> Result<LinkedProgram, String> {
    link_functions_with_rodata(arch, fn_bufs, &[], entry_fn)
}

pub fn link_functions_with_rodata(
    arch: TargetArch,
    fn_bufs: &[CodeBuf],
    rodata: &[Vec<u8>],
    entry_fn: Option<usize>,
) -> Result<LinkedProgram, String> {
    let code_est: usize = fn_bufs.iter().map(|b| (b.len() + 15) & !15).sum();
    let data_est: usize = rodata.iter().map(|d| (d.len() + 7) & !7).sum();
    let mut code = Vec::with_capacity(code_est + data_est + 32);
    let mut fn_offsets = Vec::with_capacity(fn_bufs.len());

    for buf in fn_bufs {
        while code.len() & 15 != 0 {
            match arch {
                TargetArch::X86_64 => code.push(0x90),
                TargetArch::AArch64 => code.extend_from_slice(&0xD503_201Fu32.to_le_bytes()),
            }
        }
        fn_offsets.push(code.len());
        code.extend_from_slice(buf.bytes());
    }

    // Append read-only data immediately after code so PC-relative addressing works in JIT & AOT!
    let mut data_offsets = Vec::with_capacity(rodata.len());
    for blob in rodata {
        while code.len() & 7 != 0 {
            code.push(0);
        }
        data_offsets.push(code.len());
        code.extend_from_slice(blob);
    }

    for (fi, buf) in fn_bufs.iter().enumerate() {
        let base = fn_offsets[fi];
        for &rel in buf.relocs() {
            let site = base + rel.offset as usize;
            match rel.kind {
                RelocKind::X86Rel32 => {
                    let target = *fn_offsets
                        .get(rel.target_fn as usize)
                        .ok_or_else(|| format!("relocation to invalid fn #{}", rel.target_fn))?;
                    let delta = (target as i64) - (site as i64 + 4);
                    let disp = i32::try_from(delta)
                        .map_err(|_| format!("x86_64 reloc overflow: {delta}"))?;
                    code[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
                RelocKind::Arm64Branch26 => {
                    let target = *fn_offsets
                        .get(rel.target_fn as usize)
                        .ok_or_else(|| format!("relocation to invalid fn #{}", rel.target_fn))?;
                    let delta = (target as i64) - (site as i64);
                    if delta & 3 != 0 {
                        return Err(format!("aarch64 branch reloc unaligned: {delta}"));
                    }
                    let imm26 = delta >> 2;
                    if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                        return Err(format!("aarch64 branch reloc out of range: {delta}"));
                    }
                    let mut inst = u32::from_le_bytes(code[site..site + 4].try_into().unwrap());
                    inst = (inst & !0x03FF_FFFF) | ((imm26 as u32) & 0x03FF_FFFF);
                    code[site..site + 4].copy_from_slice(&inst.to_le_bytes());
                }
                RelocKind::Arm64DataAdr => {
                    // Patch `adr rd, #delta` (21-bit signed byte offset, +-1MB).
                    // For offsets beyond +-1MB, we'll use adrp+add; check range cleanly.
                    let target = *data_offsets
                        .get(rel.target_fn as usize)
                        .ok_or_else(|| format!("relocation to invalid data #{}", rel.target_fn))?;
                    let delta = (target as i64) - (site as i64);
                    if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                        return Err(format!(
                            "aarch64 adr data delta out of +-1MB range: {delta}"
                        ));
                    }
                    let u = delta as u32;
                    let immlo = u & 0x3;
                    let immhi = (u >> 2) & 0x7_FFFF;
                    let mut inst = u32::from_le_bytes(code[site..site + 4].try_into().unwrap());
                    inst = (inst & !(0x3 << 29) & !(0x7_FFFF << 5)) | (immlo << 29) | (immhi << 5);
                    code[site..site + 4].copy_from_slice(&inst.to_le_bytes());
                }
                RelocKind::X86DataRipRel32 => {
                    let target = *data_offsets
                        .get(rel.target_fn as usize)
                        .ok_or_else(|| format!("relocation to invalid data #{}", rel.target_fn))?;
                    let delta = (target as i64) - (site as i64 + 4);
                    let disp = i32::try_from(delta)
                        .map_err(|_| format!("x86_64 data rip-rel overflow: {delta}"))?;
                    code[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
                RelocKind::Abs64 => {
                    return Err("Abs64 relocation requires runtime base address".into());
                }
            }
        }
    }

    let entry_offset = entry_fn.and_then(|i| fn_offsets.get(i).copied());
    Ok(LinkedProgram {
        arch,
        code,
        fn_offsets,
        entry_offset,
    })
}

// ---------------------------------------------------------------------------
// Quarantined JIT Executable Memory Mapping (`#[allow(unsafe_code)]`)
// ---------------------------------------------------------------------------

#[allow(unsafe_code)]
pub mod jit {
    use std::ptr;

    #[cfg(unix)]
    unsafe extern "C" {
        fn mmap(addr: *mut u8, len: usize, prot: i32, flags: i32, fd: i32, offset: i64) -> *mut u8;
        fn munmap(addr: *mut u8, len: usize) -> i32;
        #[cfg(target_os = "macos")]
        fn pthread_jit_write_protect_np(enabled: i32);
        #[cfg(target_os = "macos")]
        fn sys_icache_invalidate(start: *const u8, len: usize);
        #[cfg(not(target_os = "macos"))]
        fn mprotect(addr: *mut u8, len: usize, prot: i32) -> i32;
    }

    #[cfg(windows)]
    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn VirtualAlloc(addr: *mut u8, size: usize, alloc_type: u32, protect: u32) -> *mut u8;
        fn VirtualProtect(
            addr: *mut u8,
            size: usize,
            new_protect: u32,
            old_protect: *mut u32,
        ) -> i32;
        fn VirtualFree(addr: *mut u8, size: usize, free_type: u32) -> i32;
        fn GetCurrentProcess() -> *mut core::ffi::c_void;
        fn FlushInstructionCache(
            process: *mut core::ffi::c_void,
            base: *const u8,
            size: usize,
        ) -> i32;
        fn CreateFileMappingW(
            file: *mut core::ffi::c_void,
            attrs: *const core::ffi::c_void,
            protect: u32,
            max_high: u32,
            max_low: u32,
            name: *const u16,
        ) -> *mut core::ffi::c_void;
        fn MapViewOfFile(
            mapping: *mut core::ffi::c_void,
            access: u32,
            off_high: u32,
            off_low: u32,
            bytes: usize,
        ) -> *const u8;
        fn UnmapViewOfFile(base: *const u8) -> i32;
        fn CloseHandle(handle: *mut core::ffi::c_void) -> i32;
    }

    #[cfg(unix)]
    const PROT_READ: i32 = 0x1;
    #[cfg(unix)]
    const PROT_WRITE: i32 = 0x2;
    #[cfg(unix)]
    const PROT_EXEC: i32 = 0x4;
    #[cfg(unix)]
    const MAP_PRIVATE: i32 = 0x0002;
    #[cfg(target_os = "macos")]
    const MAP_ANON: i32 = 0x1000;
    #[cfg(all(unix, not(target_os = "macos")))]
    const MAP_ANON: i32 = 0x0020;
    #[cfg(target_os = "macos")]
    const MAP_JIT: i32 = 0x0800;
    #[cfg(unix)]
    const MAP_FAILED: *mut u8 = usize::MAX as *mut u8;

    #[cfg(windows)]
    const MEM_COMMIT_RESERVE: u32 = 0x3000;
    #[cfg(windows)]
    const MEM_RELEASE: u32 = 0x8000;
    #[cfg(windows)]
    const PAGE_READONLY: u32 = 0x02;
    #[cfg(windows)]
    const PAGE_READWRITE: u32 = 0x04;
    #[cfg(windows)]
    const PAGE_EXECUTE_READ: u32 = 0x20;
    #[cfg(windows)]
    const FILE_MAP_READ: u32 = 0x0004;

    /// Owns an executable JIT memory region and unmaps it cleanly on drop.
    pub struct JitMemory {
        ptr: *mut u8,
        #[allow(dead_code)]
        cap: usize,
        pub code_len: usize,
    }

    // SAFETY: JitMemory is immutable RX code once constructed.
    unsafe impl Send for JitMemory {}
    unsafe impl Sync for JitMemory {}

    impl JitMemory {
        pub fn from_code(code: &[u8]) -> Result<Self, String> {
            let page = 16384usize;
            let cap = code.len().max(1).div_ceil(page) * page;

            #[cfg(target_os = "macos")]
            let ptr = unsafe {
                mmap(
                    ptr::null_mut(),
                    cap,
                    PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANON | MAP_JIT,
                    -1,
                    0,
                )
            };

            #[cfg(all(unix, not(target_os = "macos")))]
            let ptr = unsafe {
                mmap(
                    ptr::null_mut(),
                    cap,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANON,
                    -1,
                    0,
                )
            };

            #[cfg(windows)]
            let ptr =
                unsafe { VirtualAlloc(ptr::null_mut(), cap, MEM_COMMIT_RESERVE, PAGE_READWRITE) };

            #[cfg(unix)]
            if ptr.is_null() || ptr == MAP_FAILED {
                return Err("mmap failed for JIT memory".into());
            }
            #[cfg(windows)]
            if ptr.is_null() {
                return Err("VirtualAlloc failed for JIT memory".into());
            }

            unsafe {
                #[cfg(target_os = "macos")]
                pthread_jit_write_protect_np(0);

                ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());

                #[cfg(target_os = "macos")]
                {
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(ptr, code.len());
                }

                #[cfg(all(unix, not(target_os = "macos")))]
                {
                    if mprotect(ptr, cap, PROT_READ | PROT_EXEC) != 0 {
                        munmap(ptr, cap);
                        return Err("mprotect RX failed for JIT memory".into());
                    }
                }

                #[cfg(windows)]
                {
                    let mut old_prot = 0u32;
                    if VirtualProtect(ptr, cap, PAGE_EXECUTE_READ, &mut old_prot) == 0 {
                        VirtualFree(ptr, 0, MEM_RELEASE);
                        return Err("VirtualProtect RX failed for JIT memory".into());
                    }
                    FlushInstructionCache(GetCurrentProcess(), ptr, code.len());
                }
            }

            Ok(Self {
                ptr,
                cap,
                code_len: code.len(),
            })
        }

        /// Links worker code chunks DIRECTLY into executable JIT memory in a single
        /// pass (eliminating the intermediate 21+ MB `Vec<u8>` allocation and double-copy!).
        pub fn link_worker_chunks(
            arch: crate::config::TargetArch,
            chunks: &[super::WorkerCodeChunk],
            num_fns: usize,
            entry_fn: Option<usize>,
        ) -> Result<(Self, Option<usize>), String> {
            use super::RelocKind;
            use crate::config::TargetArch;

            // Compute exact layout & offsets first.
            let mut chunk_bases = Vec::with_capacity(chunks.len());
            let mut fn_offsets = vec![0usize; num_fns];
            let mut cursor = 0usize;
            for c in chunks {
                cursor = (cursor + 15) & !15;
                chunk_bases.push(cursor);
                for &(fid, loff) in &c.fn_offsets {
                    fn_offsets[fid] = cursor + loff;
                }
                cursor += c.code.len();
            }
            let mut data_offsets = Vec::new();
            for c in chunks {
                for blob in &c.rodata {
                    cursor = (cursor + 7) & !7;
                    data_offsets.push(cursor);
                    cursor += blob.len();
                }
            }
            let total_len = cursor;
            let page = 16384usize;
            let cap = total_len.max(1).div_ceil(page) * page;

            #[cfg(target_os = "macos")]
            let ptr = unsafe {
                mmap(
                    ptr::null_mut(),
                    cap,
                    PROT_READ | PROT_WRITE | PROT_EXEC,
                    MAP_PRIVATE | MAP_ANON | MAP_JIT,
                    -1,
                    0,
                )
            };
            #[cfg(all(unix, not(target_os = "macos")))]
            let ptr = unsafe {
                mmap(
                    ptr::null_mut(),
                    cap,
                    PROT_READ | PROT_WRITE,
                    MAP_PRIVATE | MAP_ANON,
                    -1,
                    0,
                )
            };
            #[cfg(windows)]
            let ptr =
                unsafe { VirtualAlloc(ptr::null_mut(), cap, MEM_COMMIT_RESERVE, PAGE_READWRITE) };

            #[cfg(unix)]
            if ptr.is_null() || ptr == MAP_FAILED {
                return Err("mmap failed for JIT memory".into());
            }
            #[cfg(windows)]
            if ptr.is_null() {
                return Err("VirtualAlloc failed for JIT memory".into());
            }

            let patch_result: Result<(), String> = unsafe {
                #[cfg(target_os = "macos")]
                pthread_jit_write_protect_np(0);

                let out = std::slice::from_raw_parts_mut(ptr, total_len);
                let mut cur = 0usize;
                for (ci, c) in chunks.iter().enumerate() {
                    let base = chunk_bases[ci];
                    while cur < base {
                        match arch {
                            TargetArch::X86_64 => {
                                out[cur] = 0x90;
                                cur += 1;
                            }
                            TargetArch::AArch64 => {
                                if cur + 4 <= base {
                                    out[cur..cur + 4]
                                        .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                                    cur += 4;
                                } else {
                                    out[cur] = 0;
                                    cur += 1;
                                }
                            }
                        }
                    }
                    out[base..base + c.code.len()].copy_from_slice(&c.code);
                    cur = base + c.code.len();
                }

                let mut di = 0usize;
                for c in chunks {
                    for blob in &c.rodata {
                        let off = data_offsets[di];
                        out[off..off + blob.len()].copy_from_slice(blob);
                        di += 1;
                    }
                }

                let mut data_base_idx = 0u32;
                let mut err: Option<String> = None;
                'outer: for (ci, c) in chunks.iter().enumerate() {
                    let base = chunk_bases[ci];
                    for &(site_local, target_id, kind) in &c.relocs {
                        let site = base + site_local;
                        match kind {
                            RelocKind::X86Rel32 => {
                                let target = fn_offsets[target_id as usize];
                                let delta = (target as i64) - (site as i64 + 4);
                                let Ok(disp) = i32::try_from(delta) else {
                                    err = Some(format!("x86 rel32 overflow: {delta}"));
                                    break 'outer;
                                };
                                out[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                            }
                            RelocKind::Arm64Branch26 => {
                                let target = fn_offsets[target_id as usize];
                                let delta = (target as i64) - (site as i64);
                                let imm26 = delta >> 2;
                                if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                                    err = Some(format!("arm64 branch reloc out of range: {delta}"));
                                    break 'outer;
                                }
                                let mut inst =
                                    u32::from_le_bytes(out[site..site + 4].try_into().unwrap());
                                inst = (inst & !0x03FF_FFFF) | ((imm26 as u32) & 0x03FF_FFFF);
                                out[site..site + 4].copy_from_slice(&inst.to_le_bytes());
                            }
                            RelocKind::Arm64DataAdr => {
                                let target = data_offsets[(data_base_idx + target_id) as usize];
                                let delta = (target as i64) - (site as i64);
                                if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                                    err = Some(format!("arm64 adr data overflow: {delta}"));
                                    break 'outer;
                                }
                                let u = delta as u32;
                                let immlo = u & 0x3;
                                let immhi = (u >> 2) & 0x7_FFFF;
                                let mut inst =
                                    u32::from_le_bytes(out[site..site + 4].try_into().unwrap());
                                inst = (inst & !(0x3 << 29) & !(0x7_FFFF << 5))
                                    | (immlo << 29)
                                    | (immhi << 5);
                                out[site..site + 4].copy_from_slice(&inst.to_le_bytes());
                            }
                            RelocKind::X86DataRipRel32 => {
                                let target = data_offsets[(data_base_idx + target_id) as usize];
                                let delta = (target as i64) - (site as i64 + 4);
                                let Ok(disp) = i32::try_from(delta) else {
                                    err = Some(format!("x86 rip-rel overflow: {delta}"));
                                    break 'outer;
                                };
                                out[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                            }
                            RelocKind::Abs64 => {}
                        }
                    }
                    data_base_idx += c.rodata.len() as u32;
                }

                #[cfg(target_os = "macos")]
                {
                    pthread_jit_write_protect_np(1);
                    sys_icache_invalidate(ptr, total_len);
                }
                #[cfg(all(unix, not(target_os = "macos")))]
                {
                    if mprotect(ptr, cap, PROT_READ | PROT_EXEC) != 0 {
                        err = Some("mprotect RX failed for JIT memory".into());
                    }
                }
                #[cfg(windows)]
                {
                    let mut old_prot = 0u32;
                    if VirtualProtect(ptr, cap, PAGE_EXECUTE_READ, &mut old_prot) == 0 {
                        err = Some("VirtualProtect RX failed for JIT memory".into());
                    } else {
                        FlushInstructionCache(GetCurrentProcess(), ptr, total_len);
                    }
                }

                match err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            };

            if let Err(e) = patch_result {
                #[cfg(unix)]
                unsafe {
                    munmap(ptr, cap);
                }
                #[cfg(windows)]
                unsafe {
                    VirtualFree(ptr, 0, MEM_RELEASE);
                }
                return Err(e);
            }

            let entry_offset = entry_fn.and_then(|id| fn_offsets.get(id).copied());
            Ok((
                Self {
                    ptr,
                    cap,
                    code_len: total_len,
                },
                entry_offset,
            ))
        }

        /// Executes a `fn() -> i64` entry point at `offset`.
        pub fn call_i64(&self, offset: usize) -> i64 {
            assert!(offset < self.code_len, "JIT entry offset out of bounds");
            unsafe {
                let func: extern "C" fn() -> i64 = std::mem::transmute(self.ptr.add(offset));
                func()
            }
        }

        /// Executes a `fn() -> i32` entry point at `offset`.
        pub fn call_i32(&self, offset: usize) -> i32 {
            assert!(offset < self.code_len, "JIT entry offset out of bounds");
            unsafe {
                let func: extern "C" fn() -> i32 = std::mem::transmute(self.ptr.add(offset));
                func()
            }
        }
    }

    impl Drop for JitMemory {
        fn drop(&mut self) {
            #[cfg(unix)]
            unsafe {
                munmap(self.ptr, self.cap);
            }
            #[cfg(windows)]
            unsafe {
                VirtualFree(self.ptr, 0, MEM_RELEASE);
            }
        }
    }

    /// Zero-copy read-only memory-mapped source file (`mmap` / `MapViewOfFile`).
    pub struct MmapFile {
        ptr: *const u8,
        len: usize,
    }

    unsafe impl Send for MmapFile {}
    unsafe impl Sync for MmapFile {}

    impl MmapFile {
        pub fn open(path: &std::path::Path) -> std::io::Result<Self> {
            let file = std::fs::File::open(path)?;
            let len = file.metadata()?.len() as usize;
            if len == 0 {
                return Ok(Self {
                    ptr: ptr::null(),
                    len: 0,
                });
            }
            #[cfg(unix)]
            {
                use std::os::unix::io::AsRawFd;
                let ptr = unsafe {
                    mmap(
                        ptr::null_mut(),
                        len,
                        PROT_READ,
                        MAP_PRIVATE,
                        file.as_raw_fd(),
                        0,
                    )
                };
                if ptr.is_null() || ptr == MAP_FAILED {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(Self { ptr, len })
            }
            #[cfg(windows)]
            {
                use std::os::windows::io::AsRawHandle;
                let mapping = unsafe {
                    CreateFileMappingW(
                        file.as_raw_handle(),
                        ptr::null(),
                        PAGE_READONLY,
                        0,
                        0,
                        ptr::null(),
                    )
                };
                if mapping.is_null() {
                    return Err(std::io::Error::last_os_error());
                }
                let ptr = unsafe { MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0) };
                unsafe {
                    CloseHandle(mapping);
                }
                if ptr.is_null() {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(Self { ptr, len })
            }
        }

        pub fn as_str(&self) -> Result<&str, std::str::Utf8Error> {
            if self.len == 0 {
                return Ok("");
            }
            let bytes = unsafe { std::slice::from_raw_parts(self.ptr, self.len) };
            std::str::from_utf8(bytes)
        }

        /// Validates UTF-8 in parallel across available CPU cores on UTF-8 char
        /// boundaries, returning `&str` with zero copies.
        pub fn as_str_parallel(&self) -> Result<&str, std::str::Utf8Error> {
            if self.len == 0 {
                return Ok("");
            }
            let bytes = unsafe { std::slice::from_raw_parts(self.ptr, self.len) };
            if bytes.len() < 256 * 1024 {
                return std::str::from_utf8(bytes);
            }
            let threads = std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(4);
            let chunk = bytes.len() / threads;
            let mut bounds = Vec::with_capacity(threads + 1);
            bounds.push(0usize);
            for k in 1..threads {
                let mut p = k * chunk;
                // Advance to next UTF-8 leading byte (not a continuation byte 10xxxxxx).
                while p < bytes.len() && (bytes[p] & 0xC0) == 0x80 {
                    p += 1;
                }
                if p > *bounds.last().unwrap() && p < bytes.len() {
                    bounds.push(p);
                }
            }
            bounds.push(bytes.len());

            let res: Result<(), std::str::Utf8Error> = std::thread::scope(|s| {
                let handles: Vec<_> = bounds
                    .windows(2)
                    .map(|w| {
                        let slice = &bytes[w[0]..w[1]];
                        s.spawn(move || std::str::from_utf8(slice).map(|_| ()))
                    })
                    .collect();
                for h in handles {
                    h.join().unwrap()?;
                }
                Ok(())
            });
            res?;
            // SAFETY: Every contiguous non-overlapping subslice covering `0..bytes.len()`
            // was split on a UTF-8 boundary and passed `std::str::from_utf8`.
            Ok(unsafe { std::str::from_utf8_unchecked(bytes) })
        }
    }

    impl Drop for MmapFile {
        fn drop(&mut self) {
            if !self.ptr.is_null() && self.len > 0 {
                #[cfg(unix)]
                unsafe {
                    munmap(self.ptr as *mut u8, self.len);
                }
                #[cfg(windows)]
                unsafe {
                    UnmapViewOfFile(self.ptr);
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Chunked Parallel Linker (1 allocation per worker instead of 1 per function!)
// ---------------------------------------------------------------------------

/// Output of one Pass 1.5 worker thread (contiguous code buffer + relocs).
#[derive(Debug, Default)]
pub struct WorkerCodeChunk {
    pub code: Vec<u8>,
    /// `(fn_id, local_offset_in_chunk)`
    pub fn_offsets: Vec<(usize, usize)>,
    /// `(site_offset_in_chunk, target_fn_or_data, kind)`
    pub relocs: Vec<(usize, u32, RelocKind)>,
    pub rodata: Vec<Vec<u8>>,
    pub total_spills: usize,
}

/// Links worker code chunks into one flat executable image in O(chunks + relocs).
pub fn link_worker_chunks(
    arch: TargetArch,
    chunks: &[WorkerCodeChunk],
    num_fns: usize,
    entry_fn: Option<usize>,
) -> Result<LinkedProgram, String> {
    let code_est: usize = chunks.iter().map(|c| (c.code.len() + 15) & !15).sum();
    let data_est: usize = chunks
        .iter()
        .flat_map(|c| c.rodata.iter())
        .map(|d| (d.len() + 7) & !7)
        .sum();
    let mut code = Vec::with_capacity(code_est + data_est + 32);
    let mut chunk_bases = Vec::with_capacity(chunks.len());
    let mut fn_offsets = vec![0usize; num_fns];

    for c in chunks {
        while code.len() & 15 != 0 {
            match arch {
                TargetArch::X86_64 => code.push(0x90),
                TargetArch::AArch64 => code.extend_from_slice(&0xD503_201Fu32.to_le_bytes()),
            }
        }
        let base = code.len();
        chunk_bases.push(base);
        code.extend_from_slice(&c.code);
        for &(fid, loff) in &c.fn_offsets {
            fn_offsets[fid] = base + loff;
        }
    }

    let mut data_offsets = Vec::new();
    for c in chunks {
        for blob in &c.rodata {
            while code.len() & 7 != 0 {
                code.push(0);
            }
            data_offsets.push(code.len());
            code.extend_from_slice(blob);
        }
    }

    let mut data_base_idx = 0u32;
    for (ci, c) in chunks.iter().enumerate() {
        let base = chunk_bases[ci];
        for &(site_local, target_id, kind) in &c.relocs {
            let site = base + site_local;
            match kind {
                RelocKind::X86Rel32 => {
                    let target = fn_offsets[target_id as usize];
                    let delta = (target as i64) - (site as i64 + 4);
                    let disp =
                        i32::try_from(delta).map_err(|_| format!("x86 rel32 overflow: {delta}"))?;
                    code[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
                RelocKind::Arm64Branch26 => {
                    let target = fn_offsets[target_id as usize];
                    let delta = (target as i64) - (site as i64);
                    let imm26 = delta >> 2;
                    if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                        return Err(format!("arm64 branch reloc out of range: {delta}"));
                    }
                    let mut inst = u32::from_le_bytes(code[site..site + 4].try_into().unwrap());
                    inst = (inst & !0x03FF_FFFF) | ((imm26 as u32) & 0x03FF_FFFF);
                    code[site..site + 4].copy_from_slice(&inst.to_le_bytes());
                }
                RelocKind::Arm64DataAdr => {
                    let target = data_offsets[(data_base_idx + target_id) as usize];
                    let delta = (target as i64) - (site as i64);
                    if !(-(1 << 20)..(1 << 20)).contains(&delta) {
                        return Err(format!("arm64 adr data overflow: {delta}"));
                    }
                    let u = delta as u32;
                    let immlo = u & 0x3;
                    let immhi = (u >> 2) & 0x7_FFFF;
                    let mut inst = u32::from_le_bytes(code[site..site + 4].try_into().unwrap());
                    inst = (inst & !(0x3 << 29) & !(0x7_FFFF << 5)) | (immlo << 29) | (immhi << 5);
                    code[site..site + 4].copy_from_slice(&inst.to_le_bytes());
                }
                RelocKind::X86DataRipRel32 => {
                    let target = data_offsets[(data_base_idx + target_id) as usize];
                    let delta = (target as i64) - (site as i64 + 4);
                    let disp = i32::try_from(delta)
                        .map_err(|_| format!("x86 rip-rel overflow: {delta}"))?;
                    code[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
                RelocKind::Abs64 => {}
            }
        }
        data_base_idx += c.rodata.len() as u32;
    }

    let entry_offset = entry_fn.and_then(|i| fn_offsets.get(i).copied());
    Ok(LinkedProgram {
        arch,
        code,
        fn_offsets,
        entry_offset,
    })
}

// ---------------------------------------------------------------------------
// Phase 6: Demand-Driven `NEOREFL2` Reflection Table & AOT Mach-O / PE Emitters
// ---------------------------------------------------------------------------

use crate::sema::{ProgramIndex, TypeId, TypeKind};

/// Emits a compact binary `NEOREFL2` reflection descriptor table (`spec/09`)
/// for the requested set of `TypeId`s (demand-driven: zero unused metadata).
pub fn emit_neorefl2(index: &ProgramIndex, requested_types: &[TypeId]) -> Vec<u8> {
    let mut out = Vec::new();
    out.extend_from_slice(b"NEOREFL2");
    out.extend_from_slice(&(requested_types.len() as u32).to_le_bytes());
    for &tid in requested_types {
        let meta = index.type_meta(tid);
        let name = if meta.name != crate::span::SymId::INVALID {
            index.interner.resolve(meta.name)
        } else {
            "<anon>"
        };
        out.extend_from_slice(&tid.0.to_le_bytes());
        out.extend_from_slice(&meta.size.to_le_bytes());
        out.extend_from_slice(&meta.align.to_le_bytes());
        out.extend_from_slice(&(name.len() as u32).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        match &meta.kind {
            TypeKind::Struct(sm) => {
                out.push(1); // kind = struct
                out.extend_from_slice(&(sm.fields.len() as u32).to_le_bytes());
                for f in &sm.fields {
                    let fname = index.interner.resolve(f.name);
                    out.extend_from_slice(&(fname.len() as u32).to_le_bytes());
                    out.extend_from_slice(fname.as_bytes());
                    out.extend_from_slice(&f.ty.0.to_le_bytes());
                    out.extend_from_slice(&f.offset.to_le_bytes());
                }
            }
            TypeKind::Enum(em) => {
                out.push(2); // kind = enum
                out.extend_from_slice(&(em.variants.len() as u32).to_le_bytes());
                for v in &em.variants {
                    let vname = index.interner.resolve(v.name);
                    out.extend_from_slice(&(vname.len() as u32).to_le_bytes());
                    out.extend_from_slice(vname.as_bytes());
                    out.extend_from_slice(&v.tag.to_le_bytes());
                }
            }
            TypeKind::Flags(fm) => {
                out.push(3); // kind = flags
                out.extend_from_slice(&(fm.variants.len() as u32).to_le_bytes());
                for &(vsym, val) in &fm.variants {
                    let vname = index.interner.resolve(vsym);
                    out.extend_from_slice(&(vname.len() as u32).to_le_bytes());
                    out.extend_from_slice(vname.as_bytes());
                    out.extend_from_slice(&val.to_le_bytes());
                }
            }
            _ => {
                out.push(0); // primitive / builtin
                out.extend_from_slice(&0u32.to_le_bytes());
            }
        }
    }
    out
}

/// Emits a minimal 64-bit Mach-O object/image header wrapping `prog.code` (AArch64/x86-64).
pub fn emit_macho_64(prog: &LinkedProgram) -> Vec<u8> {
    let mut out = Vec::with_capacity(4096 + prog.code.len());
    let (cputype, cpusubtype): (u32, u32) = match prog.arch {
        TargetArch::AArch64 => (0x0100_000C, 0), // CPU_TYPE_ARM64
        TargetArch::X86_64 => (0x0100_0007, 3),  // CPU_TYPE_X86_64
    };
    let text_off: u32 = 4096;
    let text_size = prog.code.len() as u64;
    let seg_filesize = (text_off as u64 + text_size + 16383) & !16383;

    // mach_header_64 (32 bytes)
    out.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
    out.extend_from_slice(&cputype.to_le_bytes());
    out.extend_from_slice(&cpusubtype.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
    out.extend_from_slice(&2u32.to_le_bytes()); // ncmds = 2 (LC_SEGMENT_64 __TEXT + LC_MAIN)
    let cmds_size: u32 = (72 + 80) + 24;
    out.extend_from_slice(&cmds_size.to_le_bytes());
    out.extend_from_slice(&0x0020_0001u32.to_le_bytes()); // MH_NOUNDEFS | MH_PIE
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved

    // LC_SEGMENT_64 __TEXT (72 bytes + 1 section_64 = 152 bytes)
    out.extend_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
    out.extend_from_slice(&152u32.to_le_bytes());
    let mut segname = [0u8; 16];
    segname[..6].copy_from_slice(b"__TEXT");
    out.extend_from_slice(&segname);
    out.extend_from_slice(&0x1_0000_0000u64.to_le_bytes()); // vmaddr
    out.extend_from_slice(&seg_filesize.to_le_bytes()); // vmsize
    out.extend_from_slice(&0u64.to_le_bytes()); // fileoff
    out.extend_from_slice(&seg_filesize.to_le_bytes()); // filesize
    out.extend_from_slice(&5u32.to_le_bytes()); // maxprot = RX
    out.extend_from_slice(&5u32.to_le_bytes()); // initprot = RX
    out.extend_from_slice(&1u32.to_le_bytes()); // nsects = 1
    out.extend_from_slice(&0u32.to_le_bytes()); // flags

    // section_64 __text (80 bytes)
    let mut sectname = [0u8; 16];
    sectname[..6].copy_from_slice(b"__text");
    out.extend_from_slice(&sectname);
    out.extend_from_slice(&segname);
    out.extend_from_slice(&(0x1_0000_0000u64 + text_off as u64).to_le_bytes()); // addr
    out.extend_from_slice(&text_size.to_le_bytes()); // size
    out.extend_from_slice(&text_off.to_le_bytes()); // offset
    out.extend_from_slice(&4u32.to_le_bytes()); // align = 2^4 = 16
    out.extend_from_slice(&0u32.to_le_bytes()); // reloff
    out.extend_from_slice(&0u32.to_le_bytes()); // nreloc
    out.extend_from_slice(&0x8000_0400u32.to_le_bytes()); // S_ATTR_PURE_INSTRUCTIONS | SOME_INSTRUCTIONS
    out.extend_from_slice(&[0u8; 12]); // reserved1..3

    // LC_MAIN (24 bytes)
    let entry_off = text_off as u64 + prog.entry_offset.unwrap_or(0) as u64;
    out.extend_from_slice(&0x8000_0028u32.to_le_bytes()); // LC_MAIN
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&entry_off.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // stacksize

    out.resize(text_off as usize, 0);
    out.extend_from_slice(&prog.code);
    out.resize(seg_filesize as usize, 0);
    out
}

/// Emits a minimal 64-bit Windows PE32+ executable image wrapping `prog.code`.
pub fn emit_pe_64(prog: &LinkedProgram) -> Vec<u8> {
    let mut out = vec![0u8; 512];
    // DOS header ("MZ") + e_lfanew = 0x80
    out[0] = b'M';
    out[1] = b'Z';
    out[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());

    let mut pos = 0x80usize;
    let write_slice = |buf: &mut [u8], p: &mut usize, data: &[u8]| {
        buf[*p..*p + data.len()].copy_from_slice(data);
        *p += data.len();
    };

    // PE signature + COFF File Header (24 bytes)
    write_slice(&mut out, &mut pos, b"PE\0\0");
    let machine: u16 = match prog.arch {
        TargetArch::X86_64 => 0x8664,
        TargetArch::AArch64 => 0xAA64,
    };
    write_slice(&mut out, &mut pos, &machine.to_le_bytes());
    write_slice(&mut out, &mut pos, &1u16.to_le_bytes()); // NumberOfSections = 1
    write_slice(&mut out, &mut pos, &[0u8; 12]); // TimeDateStamp, PtrToSym, NumSyms
    write_slice(&mut out, &mut pos, &240u16.to_le_bytes()); // SizeOfOptionalHeader
    write_slice(&mut out, &mut pos, &0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // PE32+ Optional Header (240 bytes)
    let opt_start = pos;
    let entry_rva = 0x1000u32 + prog.entry_offset.unwrap_or(0) as u32;
    let raw_size = ((prog.code.len() as u32) + 511) & !511;
    let img_size = 0x1000u32 + ((prog.code.len() as u32 + 4095) & !4095).max(0x1000);
    write_slice(&mut out, &mut pos, &0x020Bu16.to_le_bytes()); // PE32+ Magic
    pos = opt_start + 16;
    write_slice(&mut out, &mut pos, &entry_rva.to_le_bytes()); // AddressOfEntryPoint
    pos = opt_start + 24;
    write_slice(&mut out, &mut pos, &0x0001_4000_0000u64.to_le_bytes()); // ImageBase
    write_slice(&mut out, &mut pos, &0x1000u32.to_le_bytes()); // SectionAlignment
    write_slice(&mut out, &mut pos, &0x200u32.to_le_bytes()); // FileAlignment
    pos = opt_start + 56;
    write_slice(&mut out, &mut pos, &img_size.to_le_bytes()); // SizeOfImage
    write_slice(&mut out, &mut pos, &0x200u32.to_le_bytes()); // SizeOfHeaders
    pos = opt_start + 68;
    write_slice(&mut out, &mut pos, &3u16.to_le_bytes()); // IMAGE_SUBSYSTEM_WINDOWS_CUI
    pos = opt_start + 240;

    // Section Header `.text` (40 bytes)
    write_slice(&mut out, &mut pos, b".text\0\0\0");
    write_slice(&mut out, &mut pos, &(prog.code.len() as u32).to_le_bytes()); // VirtualSize
    write_slice(&mut out, &mut pos, &0x1000u32.to_le_bytes()); // VirtualAddress
    write_slice(&mut out, &mut pos, &raw_size.to_le_bytes()); // SizeOfRawData
    write_slice(&mut out, &mut pos, &0x200u32.to_le_bytes()); // PointerToRawData
    pos += 12;
    write_slice(&mut out, &mut pos, &0x6000_0020u32.to_le_bytes()); // CODE | EXECUTE | READ

    out.extend_from_slice(&prog.code);
    out.resize(0x200 + raw_size as usize, 0);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn codebuf_detects_unbound_label() {
        let mut buf = CodeBuf::new();
        let l = buf.new_label();
        buf.emit_u32(0x1400_0000);
        buf.add_fixup(0, l, FixupKind::Arm64B26);
        assert!(buf.finish_labels().is_err());
    }
}
