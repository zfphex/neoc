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
    /// AArch64 PC-relative `adr` to compiled function `target_fn` (for concurrency thunks).
    Arm64FnAdr,
    /// x86-64 RIP-relative `lea reg, [rip + disp32]` to compiled function `target_fn`.
    X86FnRipRel32,
    /// AArch64 26-bit PC-relative `bl` to a runtime entry point (`target_fn` = `RuntimeFn as u32`).
    Arm64RuntimeBranch26,
    /// x86-64 32-bit PC-relative `call` to a runtime entry point (`target_fn` = `RuntimeFn as u32`).
    X86RuntimeRel32,
    /// AArch64 GOT load pair (`adrp rd, #0; ldr rd, [rd, #0]`) for a runtime data symbol (`target_fn` = `RuntimeData as u32`).
    Arm64RuntimeDataGot,
    /// x86-64 RIP-relative GOT/IAT load (`mov rd, [rip + disp32]`) for a runtime data symbol (`target_fn` = `RuntimeData as u32`).
    X86RuntimeDataGot,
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

use crate::span::Span;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum OriginTag {
    #[default]
    UserWork,
    SpillStore,
    SpillReload,
    BoundsCheck,
    OverflowTrap,
    SetMarshal,
    PrologueEpilogue,
    DropCleanup,
    DropFlag,
    SimdTail,
}

impl OriginTag {
    pub const COUNT: usize = 10;

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum IsaClass {
    #[default]
    ScalarAlu,
    Branch,
    Mem,
    Sse,
    Avx2,
    Avx512,
    NeonVec,
    Call,
    Fence,
    Label,
}

impl IsaClass {
    pub const COUNT: usize = 9;

    #[inline]
    pub const fn idx(self) -> usize {
        self as usize
    }
}

#[derive(Clone, Debug)]
pub struct AsmInsn {
    pub byte_off: u32,
    pub byte_len: u16,
    pub isa_class: IsaClass,
    pub origin: OriginTag,
    pub span: Span,
    pub ir_inst: u32,
    pub spill_slot: u16,
    pub text: String,
}

#[derive(Debug, Default)]
struct InspectBuf {
    insns: Vec<AsmInsn>,
    cur_origin: OriginTag,
    cur_span: Span,
    cur_ir_inst: u32,
    cur_spill_slot: u16,
    last_byte_off: u32,
}

fn classify_asm_insn(text: &str) -> IsaClass {
    let trimmed = text.trim_start();
    let end = trimmed
        .bytes()
        .position(|b| b == b' ' || b == b'\t')
        .unwrap_or(trimmed.len());
    let mn = &trimmed[..end];
    let rest = &trimmed[end..];
    if mn == "call" || mn == "bl" || mn == "blr" {
        return IsaClass::Call;
    }
    if mn == "dmb" || mn == "dsb" || mn == "isb" || mn == "mfence" || mn == "sfence" || mn == "lfence" || mn.starts_with("lock") {
        return IsaClass::Fence;
    }
    if mn == "b" || mn == "br" || mn == "ret" || mn == "cbz" || mn == "cbnz" || mn == "tbz" || mn == "tbnz"
        || mn.starts_with("b.") || mn.starts_with('j')
    {
        return IsaClass::Branch;
    }
    if mn.starts_with('v') && !matches!(mn, "v") {
        if rest.contains("zmm") {
            return IsaClass::Avx512;
        }
        return IsaClass::Avx2;
    }
    if rest.contains("xmm") {
        return IsaClass::Sse;
    }
    if rest.contains(".16b") || rest.contains(".8h") || rest.contains(".4s") || rest.contains(".2d")
        || rest.contains(".4h") || rest.contains(".8b") || rest.contains(".2s")
        || mn.starts_with("ld1") || mn.starts_with("st1")
    {
        return IsaClass::NeonVec;
    }
    if mn == "ldr" || mn == "str" || mn == "ldp" || mn == "stp" || mn == "ldur" || mn == "stur"
        || mn == "ldrb" || mn == "strb" || mn == "ldrh" || mn == "strh" || mn == "ldrsw"
        || mn == "push" || mn == "pop" || rest.contains('[')
    {
        return IsaClass::Mem;
    }
    IsaClass::ScalarAlu
}

/// Reusable machine-code emission buffer (lives inside `WorkerScratch`).
#[derive(Debug, Default)]
pub struct CodeBuf {
    bytes: Vec<u8>,
    labels: Vec<Option<u32>>,
    fixups: Vec<Fixup>,
    relocs: Vec<Reloc>,
    asm: Option<String>,
    inspect: Option<Box<InspectBuf>>,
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
        if let Some(s) = &mut self.asm {
            s.clear();
        }
        if let Some(ins) = &mut self.inspect {
            ins.insns.clear();
            ins.cur_origin = OriginTag::UserWork;
            ins.cur_span = Span::DUMMY;
            ins.cur_ir_inst = u32::MAX;
            ins.cur_spill_slot = u16::MAX;
            ins.last_byte_off = 0;
        }
    }

    /// Enables assembly text recording on this buffer (retained across `clear()`).
    pub fn enable_asm(&mut self) {
        if self.asm.is_none() {
            self.asm = Some(String::with_capacity(512));
        }
    }

    pub fn enable_inspect(&mut self) {
        if self.inspect.is_none() {
            self.inspect = Some(Box::new(InspectBuf {
                insns: Vec::with_capacity(128),
                cur_origin: OriginTag::UserWork,
                cur_span: Span::DUMMY,
                cur_ir_inst: u32::MAX,
                cur_spill_slot: u16::MAX,
                last_byte_off: 0,
            }));
        }
    }

    #[inline(always)]
    pub fn asm_enabled(&self) -> bool {
        self.asm.is_some() || self.inspect.is_some()
    }

    #[inline(always)]
    pub fn inspect_enabled(&self) -> bool {
        self.inspect.is_some()
    }

    #[inline]
    pub fn set_inspect_ctx(&mut self, ir_inst: u32, span: Span, origin: OriginTag) {
        if let Some(ins) = &mut self.inspect {
            ins.cur_ir_inst = ir_inst;
            ins.cur_span = span;
            ins.cur_origin = origin;
            ins.cur_spill_slot = u16::MAX;
        }
    }

    #[inline]
    pub fn push_origin(&mut self, origin: OriginTag, spill_slot: u16) -> (OriginTag, u16) {
        if let Some(ins) = &mut self.inspect {
            let prev = (ins.cur_origin, ins.cur_spill_slot);
            ins.cur_origin = origin;
            ins.cur_spill_slot = spill_slot;
            prev
        } else {
            (OriginTag::UserWork, u16::MAX)
        }
    }

    #[inline]
    pub fn pop_origin(&mut self, prev: (OriginTag, u16)) {
        if let Some(ins) = &mut self.inspect {
            ins.cur_origin = prev.0;
            ins.cur_spill_slot = prev.1;
        }
    }

    pub fn take_inspect_insns(&mut self) -> Vec<AsmInsn> {
        if let Some(ins) = &mut self.inspect {
            std::mem::take(&mut ins.insns)
        } else {
            Vec::new()
        }
    }

    #[inline]
    pub fn asm(&self) -> Option<&str> {
        self.asm.as_deref()
    }

    #[cold]
    #[inline(never)]
    pub fn push_asm(&mut self, args: std::fmt::Arguments<'_>) {
        use std::fmt::Write;
        if let Some(ins) = &mut self.inspect {
            let mut text = String::new();
            let _ = text.write_fmt(args);
            let cur_off = self.bytes.len() as u32;
            let byte_off = ins.last_byte_off;
            let byte_len = cur_off.saturating_sub(byte_off) as u16;
            ins.last_byte_off = cur_off;
            let isa_class = classify_asm_insn(&text);
            if let Some(s) = &mut self.asm {
                s.push_str("    ");
                s.push_str(&text);
                s.push('\n');
            }
            ins.insns.push(AsmInsn {
                byte_off,
                byte_len,
                isa_class,
                origin: ins.cur_origin,
                span: ins.cur_span,
                ir_inst: ins.cur_ir_inst,
                spill_slot: ins.cur_spill_slot,
                text,
            });
        } else if let Some(s) = &mut self.asm {
            let _ = s.write_str("    ");
            let _ = s.write_fmt(args);
            s.push('\n');
        }
    }

    #[cold]
    #[inline(never)]
    pub fn push_asm_label(&mut self, label: Label) {
        use std::fmt::Write;
        if let Some(s) = &mut self.asm {
            let _ = writeln!(s, ".L{}:", label.0);
        }
        if let Some(ins) = &mut self.inspect {
            let cur_off = self.bytes.len() as u32;
            ins.last_byte_off = cur_off;
            ins.insns.push(AsmInsn {
                byte_off: cur_off,
                byte_len: 0,
                isa_class: IsaClass::Label,
                origin: OriginTag::UserWork,
                span: Span::DUMMY,
                ir_inst: u32::MAX,
                spill_slot: u16::MAX,
                text: format!(".L{}:", label.0),
            });
        }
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
    pub fn relocs_mut(&mut self) -> &mut [Reloc] {
        &mut self.relocs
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
        if self.asm_enabled() {
            self.push_asm_label(label);
        }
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

/// Target dynamic library class for an AOT imported symbol.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ImportLib {
    /// OS system library (`/usr/lib/libSystem.B.dylib` on macOS, `KERNEL32.dll` on Windows).
    System,
    /// Neolang runtime & `minwin` host library (`libneoc.dylib` on macOS, `neoc.dll` on Windows).
    Runtime,
}

/// One external symbol imported via GOT/IAT stub or direct GOT data load in an AOT linked image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportEntry {
    pub name: String,
    pub lib: ImportLib,
    /// Offset of the generated GOT/IAT jump stub inside `LinkedProgram::code` (unused when `is_data` is true).
    pub stub_offset: usize,
    /// True for imported data symbols loaded via `data_got_relocs`.
    pub is_data: bool,
}

/// One inline GOT/IAT data-load site inside `LinkedProgram::code` referencing `imports[import_idx]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DataGotReloc {
    pub site_offset: usize,
    pub import_idx: usize,
}

/// Source-line mapping entry for DWARF v4 `.debug_line` emission.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineEntry {
    pub pc_offset: usize,
    pub line: u32,
    pub col: u32,
    pub file_idx: u32,
}

#[derive(Debug)]
pub struct LinkedProgram {
    pub arch: TargetArch,
    pub code: Vec<u8>,
    pub fn_offsets: Vec<usize>,
    pub entry_offset: Option<usize>,
    pub imports: Vec<ImportEntry>,
    pub data_got_relocs: Vec<DataGotReloc>,
    pub fn_symbols: Vec<(String, usize)>,
    pub line_entries: Vec<LineEntry>,
    pub source_files: Vec<String>,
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
    link_functions_full(arch, fn_bufs, rodata, entry_fn, &[], false)
}

/// Full linker supporting both JIT images and AOT executables with GOT/IAT stubs
/// for `RuntimeFn` and `extern:` C-ABI calls (zero system linker required).
pub fn link_functions_full(
    arch: TargetArch,
    fn_bufs: &[CodeBuf],
    rodata: &[Vec<u8>],
    entry_fn: Option<usize>,
    extern_fn_names: &[Option<String>],
    aot: bool,
) -> Result<LinkedProgram, String> {
    use rustc_hash::FxHashMap;

    let code_est: usize = fn_bufs.iter().map(|b| (b.len() + 15) & !15).sum();
    let data_est: usize = rodata.iter().map(|d| (d.len() + 7) & !7).sum();
    let mut code = Vec::with_capacity(code_est + data_est + 256);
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

    // Append read-only data immediately after code so PC-relative addressing works in JIT & AOT.
    let mut data_offsets = Vec::with_capacity(rodata.len());
    for blob in rodata {
        while code.len() & 7 != 0 {
            code.push(0);
        }
        data_offsets.push(code.len());
        code.extend_from_slice(blob);
    }

    // For AOT linking, append GOT/IAT jump stubs for every referenced runtime or extern symbol.
    let mut imports: Vec<ImportEntry> = Vec::new();
    let mut data_got_relocs: Vec<DataGotReloc> = Vec::new();
    let mut import_map: FxHashMap<String, usize> = FxHashMap::default();
    let mut ensure_import = |name: &str, lib: ImportLib, is_data: bool, code: &mut Vec<u8>| -> usize {
        if let Some(&idx) = import_map.get(name) {
            return imports[idx].stub_offset;
        }
        let stub_offset = if is_data {
            0
        } else {
            while code.len() & 3 != 0 {
                code.push(0);
            }
            while code.len() & 15 != 0 {
                match arch {
                    TargetArch::X86_64 => code.push(0x90),
                    TargetArch::AArch64 => code.extend_from_slice(&0xD503_201Fu32.to_le_bytes()),
                }
            }
            let off = code.len();
            match arch {
                TargetArch::AArch64 => {
                    // 12-byte GOT stub: `adrp x16, #0; ldr x16, [x16, #0]; br x16` (patched by emit_macho_64)
                    code.extend_from_slice(&0x9000_0010u32.to_le_bytes()); // adrp x16, #0
                    code.extend_from_slice(&0xF940_0210u32.to_le_bytes()); // ldr x16, [x16, #0]
                    code.extend_from_slice(&0xD61F_0200u32.to_le_bytes()); // br x16
                }
                TargetArch::X86_64 => {
                    // 6-byte RIP-relative indirect jump: `jmp qword ptr [rip + disp32]` + 2 nop padding
                    code.extend_from_slice(&[0xFF, 0x25, 0x00, 0x00, 0x00, 0x00, 0x90, 0x90]);
                }
            }
            off
        };
        let idx = imports.len();
        imports.push(ImportEntry {
            name: name.to_string(),
            lib,
            stub_offset,
            is_data,
        });
        import_map.insert(name.to_string(), idx);
        stub_offset
    };

    if aot {
        // Pre-allocate stubs for any referenced extern functions, runtime functions, and runtime data symbols.
        for buf in fn_bufs {
            for &rel in buf.relocs() {
                match rel.kind {
                    RelocKind::Arm64RuntimeBranch26 | RelocKind::X86RuntimeRel32 => {
                        let rt = crate::runtime::RuntimeFn::from_u16(rel.target_fn as u16)
                            .ok_or_else(|| format!("invalid runtime fn id #{}", rel.target_fn))?;
                        ensure_import(rt.symbol_name(), ImportLib::Runtime, false, &mut code);
                    }
                    RelocKind::Arm64RuntimeDataGot | RelocKind::X86RuntimeDataGot => {
                        let rd = crate::runtime::RuntimeData::from_u16(rel.target_fn as u16)
                            .ok_or_else(|| format!("invalid runtime data id #{}", rel.target_fn))?;
                        ensure_import(rd.symbol_name(), ImportLib::Runtime, true, &mut code);
                    }
                    RelocKind::Arm64Branch26
                    | RelocKind::X86Rel32
                    | RelocKind::Arm64FnAdr
                    | RelocKind::X86FnRipRel32 => {
                        if let Some(Some(ext_name)) = extern_fn_names.get(rel.target_fn as usize) {
                            let lib = classify_import_lib(ext_name);
                            let stub_off = ensure_import(ext_name, lib, false, &mut code);
                            fn_offsets[rel.target_fn as usize] = stub_off;
                        }
                    }
                    _ => {}
                }
            }
        }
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
                RelocKind::X86RuntimeRel32 => {
                    let rt = crate::runtime::RuntimeFn::from_u16(rel.target_fn as u16)
                        .ok_or_else(|| format!("invalid runtime fn id #{}", rel.target_fn))?;
                    let target = imports[import_map[rt.symbol_name()]].stub_offset;
                    let delta = (target as i64) - (site as i64 + 4);
                    let disp = i32::try_from(delta)
                        .map_err(|_| format!("x86_64 runtime reloc overflow: {delta}"))?;
                    code[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
                RelocKind::Arm64Branch26 => {
                    let target = *fn_offsets
                        .get(rel.target_fn as usize)
                        .ok_or_else(|| format!("relocation to invalid fn #{}", rel.target_fn))?;
                    patch_arm64_b26(&mut code, site, target)?;
                }
                RelocKind::Arm64RuntimeBranch26 => {
                    let rt = crate::runtime::RuntimeFn::from_u16(rel.target_fn as u16)
                        .ok_or_else(|| format!("invalid runtime fn id #{}", rel.target_fn))?;
                    let target = imports[import_map[rt.symbol_name()]].stub_offset;
                    patch_arm64_b26(&mut code, site, target)?;
                }
                RelocKind::Arm64DataAdr => {
                    let target = *data_offsets
                        .get(rel.target_fn as usize)
                        .ok_or_else(|| format!("relocation to invalid data #{}", rel.target_fn))?;
                    patch_arm64_adrp_add(&mut code[site..site + 8], site, target)?;
                }
                RelocKind::Arm64FnAdr => {
                    let target = *fn_offsets
                        .get(rel.target_fn as usize)
                        .ok_or_else(|| format!("relocation to invalid fn #{}", rel.target_fn))?;
                    patch_arm64_adrp_add(&mut code[site..site + 8], site, target)?;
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
                RelocKind::X86FnRipRel32 => {
                    let target = *fn_offsets
                        .get(rel.target_fn as usize)
                        .ok_or_else(|| format!("relocation to invalid fn #{}", rel.target_fn))?;
                    let delta = (target as i64) - (site as i64 + 4);
                    let disp = i32::try_from(delta)
                        .map_err(|_| format!("x86_64 fn rip-rel overflow: {delta}"))?;
                    code[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
                RelocKind::Arm64RuntimeDataGot | RelocKind::X86RuntimeDataGot => {
                    let rd = crate::runtime::RuntimeData::from_u16(rel.target_fn as u16)
                        .ok_or_else(|| format!("invalid runtime data id #{}", rel.target_fn))?;
                    let import_idx = import_map[rd.symbol_name()];
                    data_got_relocs.push(DataGotReloc {
                        site_offset: site,
                        import_idx,
                    });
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
        imports,
        data_got_relocs,
        fn_symbols: Vec::new(),
        line_entries: Vec::new(),
        source_files: Vec::new(),
    })
}

fn classify_import_lib(sym: &str) -> ImportLib {
    if sym.starts_with("neolang_window_")
        || sym.starts_with("rt_")
        || crate::runtime::RuntimeFn::from_symbol_name(sym).is_some()
    {
        ImportLib::Runtime
    } else {
        ImportLib::System
    }
}

fn patch_arm64_b26(code: &mut [u8], site: usize, target: usize) -> Result<(), String> {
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
    Ok(())
}

/// Patch an 8-byte AArch64 `adrp rd, #0; add rd, rd, #0` pair at `site`
/// (relative to a 4 KiB-aligned code base) to materialize `target` (±4 GiB).
fn patch_arm64_adrp_add(pair: &mut [u8], site: usize, target: usize) -> Result<(), String> {
    let page_delta = ((target >> 12) as i64) - ((site >> 12) as i64);
    if !(-(1 << 20)..(1 << 20)).contains(&page_delta) {
        return Err(format!(
            "aarch64 adrp page delta out of +-4GB range: {page_delta} pages"
        ));
    }
    let u = page_delta as u32;
    let immlo = u & 0x3;
    let immhi = (u >> 2) & 0x7_FFFF;
    let mut adrp = u32::from_le_bytes(pair[0..4].try_into().unwrap());
    adrp = (adrp & !(0x3 << 29) & !(0x7_FFFF << 5)) | (immlo << 29) | (immhi << 5);
    pair[0..4].copy_from_slice(&adrp.to_le_bytes());

    let page_off = (target & 0xFFF) as u32;
    let mut add = u32::from_le_bytes(pair[4..8].try_into().unwrap());
    add = (add & !(0xFFF << 10)) | (page_off << 10);
    pair[4..8].copy_from_slice(&add.to_le_bytes());
    Ok(())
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
        fn AddVectoredExceptionHandler(
            first: u32,
            handler: unsafe extern "system" fn(*const ExceptionPointers) -> i32,
        ) -> *mut core::ffi::c_void;
        fn GetStdHandle(std_handle: u32) -> *mut core::ffi::c_void;
        fn WriteFile(
            file: *mut core::ffi::c_void,
            buf: *const u8,
            len: u32,
            written: *mut u32,
            overlapped: *mut core::ffi::c_void,
        ) -> i32;
        fn ExitProcess(code: u32) -> !;
        fn GetModuleHandleExA(
            flags: u32,
            module_name: *const u8,
            module: *mut *mut core::ffi::c_void,
        ) -> i32;
        fn GetModuleFileNameA(
            module: *mut core::ffi::c_void,
            buf: *mut u8,
            size: u32,
        ) -> u32;
        fn LoadLibraryA(name: *const u8) -> *mut core::ffi::c_void;
        fn GetProcAddress(
            module: *mut core::ffi::c_void,
            name: *const u8,
        ) -> *const core::ffi::c_void;
        fn RtlCaptureStackBackTrace(
            frames_to_skip: u32,
            frames_to_capture: u32,
            back_trace: *mut *mut core::ffi::c_void,
            back_trace_hash: *mut u32,
        ) -> u16;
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
            let mut data_base_indices = Vec::with_capacity(chunks.len());
            let mut fn_offsets = vec![0usize; num_fns];
            let mut cursor = 0usize;
            let mut data_cursor = 0u32;
            for c in chunks {
                cursor = (cursor + 15) & !15;
                chunk_bases.push(cursor);
                data_base_indices.push(data_cursor);
                data_cursor += c.rodata.len() as u32;
                for &(fid, loff) in &c.fn_offsets {
                    fn_offsets[fid] = cursor + loff;
                }
                cursor += c.code.len();
            }
            let code_end = cursor;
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

            let copy_and_patch_chunk = |chunk_slice: &mut [u8],
                                        base: usize,
                                        data_base_idx: u32,
                                        c: &super::WorkerCodeChunk,
                                        fn_offsets: &[usize],
                                        data_offsets: &[usize]|
             -> Result<(), String> {
                chunk_slice[..c.code.len()].copy_from_slice(&c.code);
                let mut cur = c.code.len();
                let slice_len = chunk_slice.len();
                while cur < slice_len {
                    match arch {
                        TargetArch::X86_64 => {
                            chunk_slice[cur] = 0x90;
                            cur += 1;
                        }
                        TargetArch::AArch64 => {
                            if cur + 4 <= slice_len {
                                chunk_slice[cur..cur + 4]
                                    .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                                cur += 4;
                            } else {
                                chunk_slice[cur] = 0;
                                cur += 1;
                            }
                        }
                    }
                }
                let resolve_fn = |target_id: u32| -> usize {
                    if (target_id & super::WORKER_THUNK_TAG) != 0 {
                        base + c.thunk_offsets[(target_id & !super::WORKER_THUNK_TAG) as usize]
                    } else {
                        fn_offsets[target_id as usize]
                    }
                };
                for &(site_local, target_id, kind) in &c.relocs {
                    let site = base + site_local;
                    match kind {
                        RelocKind::X86Rel32 => {
                            let target = resolve_fn(target_id);
                            let delta = (target as i64) - (site as i64 + 4);
                            let Ok(disp) = i32::try_from(delta) else {
                                return Err(format!("x86 rel32 overflow: {delta}"));
                            };
                            chunk_slice[site_local..site_local + 4]
                                .copy_from_slice(&disp.to_le_bytes());
                        }
                        RelocKind::Arm64Branch26 => {
                            let target = resolve_fn(target_id);
                            let delta = (target as i64) - (site as i64);
                            let imm26 = delta >> 2;
                            if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                                return Err(format!("arm64 branch reloc out of range: {delta}"));
                            }
                            let mut inst = u32::from_le_bytes(
                                chunk_slice[site_local..site_local + 4].try_into().unwrap(),
                            );
                            inst = (inst & !0x03FF_FFFF) | ((imm26 as u32) & 0x03FF_FFFF);
                            chunk_slice[site_local..site_local + 4]
                                .copy_from_slice(&inst.to_le_bytes());
                        }
                        RelocKind::Arm64DataAdr => {
                            let target = data_offsets[(data_base_idx + target_id) as usize];
                            super::patch_arm64_adrp_add(
                                &mut chunk_slice[site_local..site_local + 8],
                                site,
                                target,
                            )?;
                        }
                        RelocKind::X86DataRipRel32 => {
                            let target = data_offsets[(data_base_idx + target_id) as usize];
                            let delta = (target as i64) - (site as i64 + 4);
                            let Ok(disp) = i32::try_from(delta) else {
                                return Err(format!("x86 rip-rel overflow: {delta}"));
                            };
                            chunk_slice[site_local..site_local + 4]
                                .copy_from_slice(&disp.to_le_bytes());
                        }
                        RelocKind::Arm64FnAdr => {
                            let target = resolve_fn(target_id);
                            super::patch_arm64_adrp_add(
                                &mut chunk_slice[site_local..site_local + 8],
                                site,
                                target,
                            )?;
                        }
                        RelocKind::X86FnRipRel32 => {
                            let target = resolve_fn(target_id);
                            let delta = (target as i64) - (site as i64 + 4);
                            let Ok(disp) = i32::try_from(delta) else {
                                return Err(format!("x86 fn rip-rel overflow: {delta}"));
                            };
                            chunk_slice[site_local..site_local + 4]
                                .copy_from_slice(&disp.to_le_bytes());
                        }
                        RelocKind::Arm64RuntimeBranch26
                        | RelocKind::X86RuntimeRel32
                        | RelocKind::Arm64RuntimeDataGot
                        | RelocKind::X86RuntimeDataGot
                        | RelocKind::Abs64 => {}
                    }
                }
                Ok(())
            };

            let patch_result: Result<(), String> = unsafe {
                let out = std::slice::from_raw_parts_mut(ptr, total_len);
                let (code_out, data_out) = out.split_at_mut(code_end);
                let mut err: Option<String> = None;

                if chunks.len() > 1 && total_len >= 256 * 1024 {
                    // Split `code_out` into disjoint per-chunk slices and copy + patch + flush in parallel.
                    let mut slices: Vec<&mut [u8]> = Vec::with_capacity(chunks.len());
                    let mut rem = code_out;
                    for ci in 0..chunks.len() {
                        let base = chunk_bases[ci];
                        let next_base = if ci + 1 < chunks.len() {
                            chunk_bases[ci + 1]
                        } else {
                            code_end
                        };
                        let (s, rest) = rem.split_at_mut(next_base - base);
                        slices.push(s);
                        rem = rest;
                    }
                    let fn_offs_ref = &fn_offsets;
                    let data_offs_ref = &data_offsets;
                    let patch_fn = &copy_and_patch_chunk;
                    let results: Vec<Result<(), String>> = std::thread::scope(|s| {
                        let handles: Vec<_> = slices
                            .into_iter()
                            .enumerate()
                            .map(|(ci, chunk_slice)| {
                                let base = chunk_bases[ci];
                                let data_base_idx = data_base_indices[ci];
                                let c = &chunks[ci];
                                s.spawn(move || {
                                    #[cfg(target_os = "macos")]
                                    pthread_jit_write_protect_np(0);
                                    let r = patch_fn(
                                        chunk_slice,
                                        base,
                                        data_base_idx,
                                        c,
                                        fn_offs_ref,
                                        data_offs_ref,
                                    );
                                    #[cfg(target_os = "macos")]
                                    {
                                        pthread_jit_write_protect_np(1);
                                        sys_icache_invalidate(
                                            chunk_slice.as_mut_ptr(),
                                            chunk_slice.len(),
                                        );
                                    }
                                    r
                                })
                            })
                            .collect();
                        handles.into_iter().map(|h| h.join().unwrap()).collect()
                    });
                    for r in results {
                        if let Err(e) = r {
                            err = Some(e);
                            break;
                        }
                    }
                    if !data_offsets.is_empty() {
                        #[cfg(target_os = "macos")]
                        pthread_jit_write_protect_np(0);
                        let mut di = 0usize;
                        for c in chunks {
                            for blob in &c.rodata {
                                let off = data_offsets[di] - code_end;
                                data_out[off..off + blob.len()].copy_from_slice(blob);
                                di += 1;
                            }
                        }
                        #[cfg(target_os = "macos")]
                        pthread_jit_write_protect_np(1);
                    }
                } else {
                    #[cfg(target_os = "macos")]
                    pthread_jit_write_protect_np(0);
                    let mut rem = code_out;
                    for (ci, c) in chunks.iter().enumerate() {
                        let base = chunk_bases[ci];
                        let next_base = if ci + 1 < chunks.len() {
                            chunk_bases[ci + 1]
                        } else {
                            code_end
                        };
                        let (chunk_slice, rest) = rem.split_at_mut(next_base - base);
                        rem = rest;
                        if let Err(e) = copy_and_patch_chunk(
                            chunk_slice,
                            base,
                            data_base_indices[ci],
                            c,
                            &fn_offsets,
                            &data_offsets,
                        ) {
                            err = Some(e);
                            break;
                        }
                    }
                    let mut di = 0usize;
                    for c in chunks {
                        for blob in &c.rodata {
                            let off = data_offsets[di] - code_end;
                            data_out[off..off + blob.len()].copy_from_slice(blob);
                            di += 1;
                        }
                    }
                    #[cfg(target_os = "macos")]
                    {
                        pthread_jit_write_protect_np(1);
                        sys_icache_invalidate(ptr, total_len);
                    }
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

        /// Returns the raw callable function address at `offset`.
        pub fn fn_ptr(&self, offset: usize) -> usize {
            assert!(offset < self.code_len, "JIT function offset out of bounds");
            unsafe { self.ptr.add(offset) as usize }
        }

        #[inline]
        pub fn base_addr(&self) -> usize {
            self.ptr as usize
        }

        #[inline]
        pub fn code_len(&self) -> usize {
            self.code_len
        }
    }

    #[derive(Clone, Copy)]
    pub struct CrashSym<'a> {
        pub name: &'a str,
        pub file: &'a str,
        pub line: u32,
        pub fn_offset: usize,
    }

    #[derive(Clone, Copy)]
    struct RawCrashSym {
        name_ptr: *const u8,
        name_len: usize,
        file_ptr: *const u8,
        file_len: usize,
        line: u32,
        fn_offset: usize,
    }

    #[derive(Clone, Copy)]
    struct CrashCtx {
        base: usize,
        len: usize,
        ctx: *const (),
        lookup_fn: *const (),
        trampoline: Option<unsafe fn(*const (), *const (), usize) -> Option<RawCrashSym>>,
    }

    impl CrashCtx {
        const EMPTY: Self = Self {
            base: 0,
            len: 0,
            ctx: ptr::null(),
            lookup_fn: ptr::null(),
            trampoline: None,
        };
    }

    thread_local! {
        static ACTIVE_CRASH_CTX: core::cell::Cell<CrashCtx> = const {
            core::cell::Cell::new(CrashCtx::EMPTY)
        };
    }
    static GLOBAL_CRASH_CTX: std::sync::atomic::AtomicPtr<CrashCtx> =
        std::sync::atomic::AtomicPtr::new(core::ptr::null_mut());
    static CRASH_HANDLER_INSTALLED: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    #[inline]
    fn load_active_crash_ctx() -> CrashCtx {
        let local = ACTIVE_CRASH_CTX.with(|cell| cell.get());
        if local.trampoline.is_some() {
            return local;
        }
        let ptr = GLOBAL_CRASH_CTX.load(std::sync::atomic::Ordering::Acquire);
        if ptr.is_null() {
            return CrashCtx::EMPTY;
        }
        unsafe { *ptr }
    }

    /// RAII guard that registers a JIT image with the OS crash handler on the current
    /// thread (plus process-global fallback for `@offthread` and `spawn` worker threads)
    /// and restores the previous context on drop.
    pub struct CrashGuard<'a> {
        prev: CrashCtx,
        prev_global: *mut CrashCtx,
        boxed: *mut CrashCtx,
        _borrow: core::marker::PhantomData<&'a ()>,
    }

    impl<'a> CrashGuard<'a> {
        /// Installs the platform crash handler (once) and activates lazy symbol lookup
        /// for the JIT image `[base, base + code_len)`.
        pub fn install<T>(
            base: usize,
            code_len: usize,
            ctx: &'a T,
            lookup: fn(&T, usize) -> Option<CrashSym<'_>>,
        ) -> Self {
            unsafe fn trampoline<T>(
                ctx: *const (),
                lookup_fn: *const (),
                rel_pc: usize,
            ) -> Option<RawCrashSym> {
                let f: fn(&T, usize) -> Option<CrashSym<'_>> =
                    unsafe { core::mem::transmute(lookup_fn) };
                let sym = f(unsafe { &*(ctx as *const T) }, rel_pc)?;
                Some(RawCrashSym {
                    name_ptr: sym.name.as_ptr(),
                    name_len: sym.name.len(),
                    file_ptr: sym.file.as_ptr(),
                    file_len: sym.file.len(),
                    line: sym.line,
                    fn_offset: sym.fn_offset,
                })
            }
            install_os_crash_handler();
            let cur = CrashCtx {
                base,
                len: code_len,
                ctx: ctx as *const T as *const (),
                lookup_fn: lookup as *const (),
                trampoline: Some(trampoline::<T>),
            };
            let prev = ACTIVE_CRASH_CTX.with(|c| c.replace(cur));
            let boxed = Box::into_raw(Box::new(cur));
            let prev_global = GLOBAL_CRASH_CTX.swap(boxed, std::sync::atomic::Ordering::AcqRel);
            Self {
                prev,
                prev_global,
                boxed,
                _borrow: core::marker::PhantomData,
            }
        }
    }

    impl Drop for CrashGuard<'_> {
        fn drop(&mut self) {
            ACTIVE_CRASH_CTX.with(|c| c.set(self.prev));
            GLOBAL_CRASH_CTX.store(self.prev_global, std::sync::atomic::Ordering::Release);
            unsafe { drop(Box::from_raw(self.boxed)) };
        }
    }

    #[inline]
    fn push_bytes(dst: &mut [u8], p: &mut usize, src: &[u8]) {
        let take = src.len().min(dst.len().saturating_sub(*p));
        dst[*p..*p + take].copy_from_slice(&src[..take]);
        *p += take;
    }

    fn push_hex(dst: &mut [u8], p: &mut usize, mut v: u64) {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut tmp = [0u8; 16];
        let mut n = 0usize;
        while v != 0 || n == 0 {
            tmp[n] = HEX[(v & 0xF) as usize];
            v >>= 4;
            n += 1;
            if n == 16 {
                break;
            }
        }
        while n > 0 {
            n -= 1;
            if *p < dst.len() {
                dst[*p] = tmp[n];
                *p += 1;
            }
        }
    }

    fn push_dec(dst: &mut [u8], p: &mut usize, mut v: u32) {
        let mut tmp = [0u8; 10];
        let mut n = 0usize;
        while v != 0 || n == 0 {
            tmp[n] = b'0' + (v % 10) as u8;
            v /= 10;
            n += 1;
        }
        while n > 0 {
            n -= 1;
            if *p < dst.len() {
                dst[*p] = tmp[n];
                *p += 1;
            }
        }
    }

    /// Formats a crash report into a fixed stack buffer (zero heap allocations, signal-safe).
    unsafe fn format_crash_msg(
        buf: &mut [u8],
        reason: &[u8],
        code: u32,
        pc: usize,
        is_trap: bool,
        c: CrashCtx,
    ) -> usize {
        let mut pos = 0usize;
        push_bytes(buf, &mut pos, b"neo runtime crash: ");
        push_bytes(buf, &mut pos, reason);
        push_bytes(buf, &mut pos, b" (0x");
        push_hex(buf, &mut pos, code as u64);
        push_bytes(buf, &mut pos, b")");

        let mut matched = false;
        if let Some(trampoline) = c.trampoline
            && pc >= c.base
            && pc < c.base.saturating_add(c.len)
            && let Some(sym) = unsafe { trampoline(c.ctx, c.lookup_fn, pc - c.base) }
        {
            matched = true;
            push_bytes(buf, &mut pos, b" in `");
            push_bytes(buf, &mut pos, unsafe {
                core::slice::from_raw_parts(sym.name_ptr, sym.name_len)
            });
            push_bytes(buf, &mut pos, b"` (+0x");
            push_hex(buf, &mut pos, (pc - c.base - sym.fn_offset) as u64);
            push_bytes(buf, &mut pos, b")");
            if sym.file_len > 0 {
                push_bytes(buf, &mut pos, b" at ");
                push_bytes(buf, &mut pos, unsafe {
                    core::slice::from_raw_parts(sym.file_ptr, sym.file_len)
                });
                if sym.line > 0 {
                    push_bytes(buf, &mut pos, b":");
                    push_dec(buf, &mut pos, sym.line);
                }
            }
        }
        if !matched {
            push_bytes(buf, &mut pos, b" at 0x");
            push_hex(buf, &mut pos, pc as u64);
            push_bytes(buf, &mut pos, b" (outside JIT image)");
        }
        push_bytes(buf, &mut pos, b"\n");
        if is_trap {
            push_bytes(
                buf,
                &mut pos,
                b"  note: hit trap instruction (integer overflow, division by zero, or unreachable)\n",
            );
        }
        pos
    }

    #[cfg(windows)]
    #[repr(C)]
    struct ExceptionRecord {
        code: u32,
        flags: u32,
        record: *const ExceptionRecord,
        address: usize,
        num_params: u32,
        info: [usize; 15],
    }

    #[cfg(windows)]
    #[repr(C)]
    struct ExceptionPointers {
        record: *const ExceptionRecord,
        context: *const u8,
    }

    #[cfg(windows)]
    #[repr(C)]
    struct DbgSymbolInfo {
        size_of_struct: u32,
        type_index: u32,
        reserved: [u64; 2],
        index: u32,
        size: u32,
        mod_base: u64,
        flags: u32,
        value: u64,
        address: u64,
        register: u32,
        scope: u32,
        tag: u32,
        name_len: u32,
        max_name_len: u32,
        name: [u8; 256],
    }

    #[cfg(windows)]
    #[repr(C)]
    struct DbgLine64 {
        size_of_struct: u32,
        key: *mut core::ffi::c_void,
        line_number: u32,
        file_name: *const u8,
        address: u64,
    }

    #[cfg(windows)]
    static IN_CRASH_HANDLER: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    #[cfg(windows)]
    unsafe extern "system" fn windows_veh_handler(ep: *const ExceptionPointers) -> i32 {
        let c = load_active_crash_ctx();
        if c.trampoline.is_none() || ep.is_null() {
            return 0; // EXCEPTION_CONTINUE_SEARCH
        }
        let rec = unsafe { &*(*ep).record };
        let (reason, is_trap): (&[u8], bool) = match rec.code {
            0xC000_001D => (b"illegal instruction / trap", true),
            0xC000_0005 => (b"access violation (segfault)", false),
            0xC000_0094 => (b"integer division by zero", false),
            0xC000_0095 => (b"integer overflow", false),
            0xC000_00FD => (b"stack overflow", false),
            0x8000_0003 => (b"breakpoint trap", true),
            _ => return 0, // Let Rust/C++/debugger SEH handle non-fatal exceptions
        };
        if IN_CRASH_HANDLER.swap(true, std::sync::atomic::Ordering::AcqRel) {
            unsafe { ExitProcess(rec.code) };
        }

        let stderr = unsafe { GetStdHandle((-12i32) as u32) };
        let mut buf = [0u8; 4096];
        let mut pos = unsafe { format_crash_msg(&mut buf, reason, rec.code, rec.address, is_trap, c) };

        if rec.code == 0xC000_0005 && rec.num_params >= 2 {
            push_bytes(&mut buf, &mut pos, b"  access: ");
            let op: &[u8] = match rec.info[0] {
                0 => b"read",
                1 => b"write",
                8 => b"execute",
                _ => b"unknown",
            };
            push_bytes(&mut buf, &mut pos, op);
            push_bytes(&mut buf, &mut pos, b" at 0x");
            push_hex(&mut buf, &mut pos, rec.info[1] as u64);
            push_bytes(&mut buf, &mut pos, b"\n");
        }

        // Flush header immediately in case symbol/stack walking faults on a corrupt stack.
        unsafe {
            let mut written: u32 = 0;
            WriteFile(stderr, buf.as_ptr(), pos as u32, &mut written, ptr::null_mut());
        }
        pos = 0;

        // Dynamically load dbghelp.dll only on crash so normal runs pay zero cost.
        let proc_h = unsafe { GetCurrentProcess() };
        let dbghelp = unsafe { LoadLibraryA(b"dbghelp.dll\0".as_ptr()) };
        let mut sym_from_addr: Option<
            unsafe extern "system" fn(*mut core::ffi::c_void, u64, *mut u64, *mut DbgSymbolInfo) -> i32,
        > = None;
        let mut sym_get_line: Option<
            unsafe extern "system" fn(*mut core::ffi::c_void, u64, *mut u32, *mut DbgLine64) -> i32,
        > = None;
        if !dbghelp.is_null() {
            unsafe {
                let set_opts = GetProcAddress(dbghelp, b"SymSetOptions\0".as_ptr());
                let init_p = GetProcAddress(dbghelp, b"SymInitialize\0".as_ptr());
                let from_p = GetProcAddress(dbghelp, b"SymFromAddr\0".as_ptr());
                let line_p = GetProcAddress(dbghelp, b"SymGetLineFromAddr64\0".as_ptr());
                if !set_opts.is_null() {
                    let f: unsafe extern "system" fn(u32) -> u32 = core::mem::transmute(set_opts);
                    f(0x12); // SYMOPT_UNDNAME | SYMOPT_LOAD_LINES
                }
                if !init_p.is_null() {
                    let f: unsafe extern "system" fn(*mut core::ffi::c_void, *const u8, i32) -> i32 =
                        core::mem::transmute(init_p);
                    let mut exe_dir = [0u8; 260];
                    let elen = GetModuleFileNameA(ptr::null_mut(), exe_dir.as_mut_ptr(), 259) as usize;
                    let mut search_ptr: *const u8 = ptr::null();
                    if elen > 0 {
                        let mut slash = 0usize;
                        let mut k = 0usize;
                        while k < elen {
                            if exe_dir[k] == b'\\' || exe_dir[k] == b'/' {
                                slash = k;
                            }
                            k += 1;
                        }
                        if slash > 0 {
                            exe_dir[slash] = 0;
                            search_ptr = exe_dir.as_ptr();
                        }
                    }
                    if f(proc_h, search_ptr, 1) != 0 {
                        if !from_p.is_null() {
                            sym_from_addr = Some(core::mem::transmute(from_p));
                        }
                        if !line_p.is_null() {
                            sym_get_line = Some(core::mem::transmute(line_p));
                        }
                    }
                }
            }
        }

        // Capture stack frames and resolve both JIT and native (module+RVA / PDB) frames.
        let mut frames = [ptr::null_mut::<core::ffi::c_void>(); 32];
        let captured = unsafe { RtlCaptureStackBackTrace(0, frames.len() as u32, frames.as_mut_ptr(), ptr::null_mut()) } as usize;

        // Build final address list: faulting PC first, then stack callers after it.
        let mut addrs = [0usize; 33];
        let mut n_addrs = 0usize;
        addrs[n_addrs] = rec.address;
        n_addrs += 1;
        let mut start_idx = 0usize;
        let mut found_fault = false;
        let mut i = 0usize;
        while i < captured {
            let a = frames[i] as usize;
            if a == rec.address || a.abs_diff(rec.address) < 16 {
                start_idx = i + 1;
                found_fault = true;
                break;
            }
            i += 1;
        }
        if !found_fault {
            start_idx = captured.min(2);
        }
        i = start_idx;
        while i < captured && n_addrs < addrs.len() {
            let a = frames[i] as usize;
            if a != 0 {
                addrs[n_addrs] = a.saturating_sub(1);
                n_addrs += 1;
            }
            i += 1;
        }

        push_bytes(&mut buf, &mut pos, b"  backtrace:\n");
        let mut fi = 0usize;
        while fi < n_addrs {
            let addr = addrs[fi];
            push_bytes(&mut buf, &mut pos, b"    #");
            push_dec(&mut buf, &mut pos, fi as u32);
            push_bytes(&mut buf, &mut pos, b" ");

            let mut resolved = false;
            if let Some(trampoline) = c.trampoline
                && addr >= c.base
                && addr < c.base.saturating_add(c.len)
                && let Some(sym) = unsafe { trampoline(c.ctx, c.lookup_fn, addr - c.base) }
            {
                resolved = true;
                push_bytes(&mut buf, &mut pos, b"[JIT] `");
                push_bytes(&mut buf, &mut pos, unsafe {
                    core::slice::from_raw_parts(sym.name_ptr, sym.name_len)
                });
                push_bytes(&mut buf, &mut pos, b"` (+0x");
                push_hex(&mut buf, &mut pos, (addr - c.base - sym.fn_offset) as u64);
                push_bytes(&mut buf, &mut pos, b")");
                if sym.file_len > 0 {
                    push_bytes(&mut buf, &mut pos, b" at ");
                    push_bytes(&mut buf, &mut pos, unsafe {
                        core::slice::from_raw_parts(sym.file_ptr, sym.file_len)
                    });
                    if sym.line > 0 {
                        push_bytes(&mut buf, &mut pos, b":");
                        push_dec(&mut buf, &mut pos, sym.line);
                    }
                }
            }

            if !resolved {
                let mut hmod: *mut core::ffi::c_void = ptr::null_mut();
                let mut mod_path = [0u8; 260];
                let got_mod = unsafe {
                    GetModuleHandleExA(0x06, addr as *const u8, &mut hmod) != 0 && !hmod.is_null()
                };
                if got_mod {
                    let n = unsafe { GetModuleFileNameA(hmod, mod_path.as_mut_ptr(), mod_path.len() as u32) } as usize;
                    let slice = &mod_path[..n.min(mod_path.len())];
                    let mut base_start = 0usize;
                    let mut k = 0usize;
                    while k < slice.len() {
                        if slice[k] == b'\\' || slice[k] == b'/' {
                            base_start = k + 1;
                        }
                        k += 1;
                    }
                    push_bytes(&mut buf, &mut pos, &slice[base_start..]);
                    push_bytes(&mut buf, &mut pos, b"+0x");
                    push_hex(&mut buf, &mut pos, (addr.saturating_sub(hmod as usize)) as u64);
                } else {
                    push_bytes(&mut buf, &mut pos, b"0x");
                    push_hex(&mut buf, &mut pos, addr as u64);
                }

                if let Some(sfa) = sym_from_addr {
                    let mut sinfo: DbgSymbolInfo = unsafe { core::mem::zeroed() };
                    sinfo.size_of_struct = 88; // sizeof(SYMBOL_INFO) on x64
                    sinfo.max_name_len = 255;
                    let mut disp: u64 = 0;
                    if unsafe { sfa(proc_h, addr as u64, &mut disp, &mut sinfo) } != 0 && sinfo.name_len > 0 {
                        let nlen = (sinfo.name_len as usize).min(sinfo.name.len());
                        push_bytes(&mut buf, &mut pos, b" `");
                        push_bytes(&mut buf, &mut pos, &sinfo.name[..nlen]);
                        push_bytes(&mut buf, &mut pos, b"` (+0x");
                        push_hex(&mut buf, &mut pos, disp);
                        push_bytes(&mut buf, &mut pos, b")");
                    }
                }
                if let Some(sgl) = sym_get_line {
                    let mut linfo: DbgLine64 = unsafe { core::mem::zeroed() };
                    linfo.size_of_struct = core::mem::size_of::<DbgLine64>() as u32;
                    let mut ldisp: u32 = 0;
                    if unsafe { sgl(proc_h, addr as u64, &mut ldisp, &mut linfo) } != 0 && !linfo.file_name.is_null() {
                        let mut flen = 0usize;
                        while flen < 260 && unsafe { *linfo.file_name.add(flen) } != 0 {
                            flen += 1;
                        }
                        push_bytes(&mut buf, &mut pos, b" at ");
                        push_bytes(&mut buf, &mut pos, unsafe {
                            core::slice::from_raw_parts(linfo.file_name, flen)
                        });
                        push_bytes(&mut buf, &mut pos, b":");
                        push_dec(&mut buf, &mut pos, linfo.line_number);
                    }
                }
            }

            push_bytes(&mut buf, &mut pos, b"\n");
            if pos > buf.len() - 512 {
                unsafe {
                    let mut written: u32 = 0;
                    WriteFile(stderr, buf.as_ptr(), pos as u32, &mut written, ptr::null_mut());
                }
                pos = 0;
            }
            fi += 1;
        }

        if pos > 0 {
            unsafe {
                let mut written: u32 = 0;
                WriteFile(stderr, buf.as_ptr(), pos as u32, &mut written, ptr::null_mut());
            }
        }
        unsafe { ExitProcess(rec.code) };
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct SigAction {
        sa_sigaction: usize,
        sa_mask: u32,
        sa_flags: i32,
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    struct StackT {
        ss_sp: *mut u8,
        ss_size: usize,
        ss_flags: i32,
    }

    #[cfg(target_os = "macos")]
    unsafe extern "C" {
        fn sigaction(sig: i32, act: *const SigAction, old: *mut SigAction) -> i32;
        fn sigaltstack(ss: *const StackT, oss: *mut StackT) -> i32;
        fn write(fd: i32, buf: *const core::ffi::c_void, count: usize) -> isize;
        fn _exit(status: i32) -> !;
    }

    #[cfg(target_os = "macos")]
    static mut ALT_STACK: [u8; 65536] = [0u8; 65536];

    #[cfg(target_os = "macos")]
    unsafe extern "C" fn macos_sig_handler(sig: i32, _info: *const u8, uctx: *const u8) {
        let c = load_active_crash_ctx();
        let mut pc: usize = 0;
        if !uctx.is_null() {
            // 64-bit Darwin ucontext_t: uc_mcontext pointer is at byte offset 48.
            let mctx = unsafe { *(uctx.add(48) as *const *const u8) };
            if !mctx.is_null() {
                #[cfg(target_arch = "aarch64")]
                {
                    // __darwin_mcontext64: __es (16B) + __ss (x[29], fp, lr, sp = 256B) -> pc at 272.
                    pc = unsafe { *(mctx.add(272) as *const usize) };
                }
                #[cfg(target_arch = "x86_64")]
                {
                    // __darwin_mcontext64: __es (16B) + __ss (16 GPRs = 128B) -> rip at 144.
                    pc = unsafe { *(mctx.add(144) as *const usize) };
                }
            }
        }
        let (reason, is_trap): (&[u8], bool) = match sig {
            4 => (b"SIGILL (illegal instruction / trap)", true),
            5 => (b"SIGTRAP (trap)", true),
            8 => (b"SIGFPE (arithmetic exception)", false),
            10 => (b"SIGBUS (bus error)", false),
            11 => (b"SIGSEGV (segmentation fault)", false),
            _ => (b"fatal signal", false),
        };
        let mut buf = [0u8; 512];
        let len = unsafe { format_crash_msg(&mut buf, reason, sig as u32, pc, is_trap, c) };
        unsafe {
            let _ = write(2, buf.as_ptr().cast(), len);
            _exit(128 + sig);
        }
    }

    fn install_os_crash_handler() {
        if CRASH_HANDLER_INSTALLED.swap(true, std::sync::atomic::Ordering::AcqRel) {
            return;
        }
        #[cfg(windows)]
        unsafe {
            AddVectoredExceptionHandler(1, windows_veh_handler);
        }
        #[cfg(target_os = "macos")]
        unsafe {
            let ss = StackT {
                ss_sp: core::ptr::addr_of_mut!(ALT_STACK) as *mut u8,
                ss_size: 65536,
                ss_flags: 0,
            };
            let _ = sigaltstack(&ss, ptr::null_mut());
            // SA_ONSTACK (0x0001) | SA_SIGINFO (0x0040)
            let act = SigAction {
                sa_sigaction: macos_sig_handler as *const () as usize,
                sa_mask: 0,
                sa_flags: 0x0041,
            };
            for sig in [4, 5, 8, 10, 11] {
                let _ = sigaction(sig, &act, ptr::null_mut());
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
/// High-bit tag identifying a worker-local outlined concurrency thunk in `WorkerCodeChunk::relocs`.
pub const WORKER_THUNK_TAG: u32 = 0x8000_0000;

#[derive(Debug, Default)]
pub struct WorkerCodeChunk {
    pub code: Vec<u8>,
    /// `(fn_id, local_offset_in_chunk)`
    pub fn_offsets: Vec<(usize, usize)>,
    /// Local byte offset of each worker-local outlined thunk (`WORKER_THUNK_TAG | idx`).
    pub thunk_offsets: Vec<usize>,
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
        let resolve_fn = |target_id: u32| -> usize {
            if (target_id & WORKER_THUNK_TAG) != 0 {
                base + c.thunk_offsets[(target_id & !WORKER_THUNK_TAG) as usize]
            } else {
                fn_offsets[target_id as usize]
            }
        };
        for &(site_local, target_id, kind) in &c.relocs {
            let site = base + site_local;
            match kind {
                RelocKind::X86Rel32 => {
                    let target = resolve_fn(target_id);
                    let delta = (target as i64) - (site as i64 + 4);
                    let disp =
                        i32::try_from(delta).map_err(|_| format!("x86 rel32 overflow: {delta}"))?;
                    code[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
                RelocKind::Arm64Branch26 => {
                    let target = resolve_fn(target_id);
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
                    patch_arm64_adrp_add(&mut code[site..site + 8], site, target)?;
                }
                RelocKind::X86DataRipRel32 => {
                    let target = data_offsets[(data_base_idx + target_id) as usize];
                    let delta = (target as i64) - (site as i64 + 4);
                    let disp = i32::try_from(delta)
                        .map_err(|_| format!("x86 rip-rel overflow: {delta}"))?;
                    code[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
                RelocKind::Arm64FnAdr => {
                    let target = resolve_fn(target_id);
                    patch_arm64_adrp_add(&mut code[site..site + 8], site, target)?;
                }
                RelocKind::X86FnRipRel32 => {
                    let target = resolve_fn(target_id);
                    let delta = (target as i64) - (site as i64 + 4);
                    let disp = i32::try_from(delta)
                        .map_err(|_| format!("x86 fn rip-rel overflow: {delta}"))?;
                    code[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
                RelocKind::Arm64RuntimeBranch26
                | RelocKind::X86RuntimeRel32
                | RelocKind::Arm64RuntimeDataGot
                | RelocKind::X86RuntimeDataGot
                | RelocKind::Abs64 => {}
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
        imports: Vec::new(),
        data_got_relocs: Vec::new(),
        fn_symbols: Vec::new(),
        line_entries: Vec::new(),
        source_files: Vec::new(),
    })
}

// ---------------------------------------------------------------------------
// Phase 6: AOT Mach-O / PE Emitters
// ---------------------------------------------------------------------------

/// Minimal pure-Rust SHA-256 (FIPS 180-4) used for self-contained Mach-O ad-hoc
/// `LC_CODE_SIGNATURE` generation (zero external `codesign` or `cc`/`ld` required).
fn sha256(data: &[u8]) -> [u8; 32] {
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2,
    ];
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab,
        0x5be0cd19,
    ];

    let bit_len = (data.len() as u64) * 8;
    let total_len = ((data.len() + 9 + 63) / 64) * 64;
    let mut padded = Vec::with_capacity(total_len);
    padded.extend_from_slice(data);
    padded.push(0x80);
    padded.resize(total_len - 8, 0);
    padded.extend_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in padded.chunks_exact(64) {
        for i in 0..16 {
            w[i] = u32::from_be_bytes(chunk[i * 4..i * 4 + 4].try_into().unwrap());
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = hh
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        h[0] = h[0].wrapping_add(a);
        h[1] = h[1].wrapping_add(b);
        h[2] = h[2].wrapping_add(c);
        h[3] = h[3].wrapping_add(d);
        h[4] = h[4].wrapping_add(e);
        h[5] = h[5].wrapping_add(f);
        h[6] = h[6].wrapping_add(g);
        h[7] = h[7].wrapping_add(hh);
    }

    let mut out = [0u8; 32];
    for (i, word) in h.iter().enumerate() {
        out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
    }
    out
}

#[inline]
fn align_up_u64(v: u64, align: u64) -> u64 {
    (v + align - 1) & !(align - 1)
}

#[inline]
fn align_up_usize(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

fn push_uleb128(out: &mut Vec<u8>, mut val: u64) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

fn push_sleb128(out: &mut Vec<u8>, mut val: i64) {
    loop {
        let byte = (val & 0x7F) as u8;
        val >>= 7;
        let done = (val == 0 && (byte & 0x40) == 0) || (val == -1 && (byte & 0x40) != 0);
        if done {
            out.push(byte);
            break;
        }
        out.push(byte | 0x80);
    }
}

/// Emits a standards-compliant DWARF v4 `.debug_line` section for `prog`
/// mapping function PC offsets to `(file, line, col)` entries.
pub fn emit_dwarf_line_table(prog: &LinkedProgram, text_base_vmaddr: u64) -> Vec<u8> {
    let mut header = Vec::new();
    header.push(match prog.arch {
        TargetArch::AArch64 => 4, // minimum_instruction_length
        TargetArch::X86_64 => 1,
    });
    header.push(1); // maximum_operations_per_instruction
    header.push(1); // default_is_stmt
    header.push((-5i8) as u8); // line_base
    header.push(14); // line_range
    header.push(13); // opcode_base
    // standard_opcode_lengths (opcodes 1..=12)
    header.extend_from_slice(&[0, 1, 1, 1, 1, 0, 0, 0, 1, 0, 0, 1]);
    // include_directories (empty, null-terminated)
    header.push(0);
    // file_names table
    if prog.source_files.is_empty() {
        header.extend_from_slice(b"main.neo\0");
        header.extend_from_slice(&[0, 0, 0]); // dir, mtime, size
    } else {
        for f in &prog.source_files {
            header.extend_from_slice(f.as_bytes());
            header.push(0);
            header.extend_from_slice(&[0, 0, 0]);
        }
    }
    header.push(0); // end of file_names

    let mut body = Vec::new();
    let mut sorted = prog.line_entries.clone();
    sorted.sort_by_key(|e| e.pc_offset);

    if !sorted.is_empty() {
        // DW_LNE_set_address (extended opcode 2, 8-byte address)
        let first_pc = text_base_vmaddr + sorted[0].pc_offset as u64;
        body.push(0);
        body.push(9);
        body.push(2);
        body.extend_from_slice(&first_pc.to_le_bytes());

        let mut cur_pc = sorted[0].pc_offset as u64;
        let mut cur_line: i64 = 1;
        let mut cur_file: u32 = 1;

        for e in &sorted {
            let target_file = e.file_idx + 1;
            if target_file != cur_file {
                body.push(4); // DW_LNS_set_file
                push_uleb128(&mut body, target_file as u64);
                cur_file = target_file;
            }
            let pc_delta = (e.pc_offset as u64).saturating_sub(cur_pc);
            if pc_delta > 0 {
                let min_len = match prog.arch {
                    TargetArch::AArch64 => 4,
                    TargetArch::X86_64 => 1,
                };
                body.push(2); // DW_LNS_advance_pc
                push_uleb128(&mut body, pc_delta / min_len);
                cur_pc = e.pc_offset as u64;
            }
            let line_delta = (e.line.max(1) as i64) - cur_line;
            if line_delta != 0 {
                body.push(3); // DW_LNS_advance_line
                push_sleb128(&mut body, line_delta);
                cur_line = e.line.max(1) as i64;
            }
            if e.col > 0 {
                body.push(5); // DW_LNS_set_column
                push_uleb128(&mut body, e.col as u64);
            }
            body.push(1); // DW_LNS_copy
        }
        // Advance PC to end of code & emit DW_LNE_end_sequence
        let end_delta = (prog.code.len() as u64).saturating_sub(cur_pc);
        if end_delta > 0 {
            let min_len = match prog.arch {
                TargetArch::AArch64 => 4,
                TargetArch::X86_64 => 1,
            };
            body.push(2);
            push_uleb128(&mut body, end_delta / min_len);
        }
        body.extend_from_slice(&[0, 1, 1]); // DW_LNE_end_sequence
    }

    let unit_len = (2 + 4 + header.len() + body.len()) as u32;
    let mut out = Vec::with_capacity(4 + unit_len as usize);
    out.extend_from_slice(&unit_len.to_le_bytes());
    out.extend_from_slice(&4u16.to_le_bytes()); // DWARF v4
    out.extend_from_slice(&(header.len() as u32).to_le_bytes());
    out.extend_from_slice(&header);
    out.extend_from_slice(&body);
    out
}

/// Emits a self-contained, directly runnable 64-bit Mach-O executable (`MH_EXECUTE`)
/// for macOS ARM64 or x86-64 with ZERO external linker (`cc`/`ld`) or `codesign` tool.
pub fn emit_macho_64(prog: &LinkedProgram) -> Vec<u8> {
    emit_macho_64_with_runtime(prog, None)
}

/// Emits a directly runnable 64-bit Mach-O executable, binding any `ImportLib::Runtime`
/// imports to `rt_dylib_path` (defaulting to `@executable_path/libneoc.dylib`).
pub fn emit_macho_64_with_runtime(prog: &LinkedProgram, rt_dylib_path: Option<&str>) -> Vec<u8> {
    const PAGE_SIZE: u64 = 0x4000;
    const TEXT_VMADDR: u64 = 0x1_0000_0000;
    const TEXT_OFF: u64 = 0x4000;

    let (cputype, cpusubtype): (u32, u32) = match prog.arch {
        TargetArch::AArch64 => (0x0100_000C, 0), // CPU_TYPE_ARM64
        TargetArch::X86_64 => (0x0100_0007, 3),  // CPU_TYPE_X86_64
    };

    let has_imports = !prog.imports.is_empty();
    let needs_runtime_dylib = prog.imports.iter().any(|i| i.lib == ImportLib::Runtime);
    let rt_path = rt_dylib_path.unwrap_or("@executable_path/libneoc.dylib");

    let mut text_code = prog.code.clone();
    let text_size = text_code.len() as u64;
    let text_seg_size = align_up_u64(TEXT_OFF + text_size, PAGE_SIZE);

    let data_vmaddr = TEXT_VMADDR + text_seg_size;
    let data_fileoff = text_seg_size;
    let got_size = (prog.imports.len() as u64) * 8;
    let data_seg_size = if has_imports {
        align_up_u64(got_size.max(8), PAGE_SIZE)
    } else {
        0
    };

    // Patch GOT jump stubs and inline GOT data loads inside `__text` now that `data_vmaddr` is known.
    if has_imports {
        for (idx, imp) in prog.imports.iter().enumerate() {
            if imp.is_data {
                continue;
            }
            let stub_off = imp.stub_offset;
            let stub_vmaddr = TEXT_VMADDR + TEXT_OFF + stub_off as u64;
            let got_vmaddr = data_vmaddr + (idx as u64) * 8;
            match prog.arch {
                TargetArch::AArch64 => {
                    // `adrp x16, page_delta` (4KB page granularity per ARMv8 ISA)
                    let page_delta = ((got_vmaddr >> 12) as i64) - ((stub_vmaddr >> 12) as i64);
                    let u = page_delta as u32;
                    let immlo = u & 0x3;
                    let immhi = (u >> 2) & 0x7_FFFF;
                    let adrp = 0x9000_0010u32 | (immlo << 29) | (immhi << 5);
                    // `ldr x16, [x16, #page_off]` (8-byte scaled unsigned offset)
                    let imm12 = ((got_vmaddr & 0xFFF) >> 3) as u32;
                    let ldr = 0xF940_0210u32 | (imm12 << 10);
                    let br = 0xD61F_0200u32;
                    text_code[stub_off..stub_off + 4].copy_from_slice(&adrp.to_le_bytes());
                    text_code[stub_off + 4..stub_off + 8].copy_from_slice(&ldr.to_le_bytes());
                    text_code[stub_off + 8..stub_off + 12].copy_from_slice(&br.to_le_bytes());
                }
                TargetArch::X86_64 => {
                    // `jmp qword ptr [rip + disp32]` -> `FF 25 <disp32>`
                    let disp = (got_vmaddr as i64 - (stub_vmaddr as i64 + 6)) as i32;
                    text_code[stub_off] = 0xFF;
                    text_code[stub_off + 1] = 0x25;
                    text_code[stub_off + 2..stub_off + 6].copy_from_slice(&disp.to_le_bytes());
                }
            }
        }
        for rel in &prog.data_got_relocs {
            let site_off = rel.site_offset;
            let site_vmaddr = TEXT_VMADDR + TEXT_OFF + site_off as u64;
            let got_vmaddr = data_vmaddr + (rel.import_idx as u64) * 8;
            match prog.arch {
                TargetArch::AArch64 => {
                    let old_adrp =
                        u32::from_le_bytes(text_code[site_off..site_off + 4].try_into().unwrap());
                    let old_ldr = u32::from_le_bytes(
                        text_code[site_off + 4..site_off + 8].try_into().unwrap(),
                    );
                    let rd = old_adrp & 0x1F;
                    let page_delta = ((got_vmaddr >> 12) as i64) - ((site_vmaddr >> 12) as i64);
                    let u = page_delta as u32;
                    let immlo = u & 0x3;
                    let immhi = (u >> 2) & 0x7_FFFF;
                    let adrp = 0x9000_0000u32 | (immlo << 29) | (immhi << 5) | rd;
                    let imm12 = ((got_vmaddr & 0xFFF) >> 3) as u32;
                    let ldr = (old_ldr & !(0xFFF << 10)) | (imm12 << 10);
                    text_code[site_off..site_off + 4].copy_from_slice(&adrp.to_le_bytes());
                    text_code[site_off + 4..site_off + 8].copy_from_slice(&ldr.to_le_bytes());
                }
                TargetArch::X86_64 => {
                    let disp = (got_vmaddr as i64 - (site_vmaddr as i64 + 4)) as i32;
                    text_code[site_off..site_off + 4].copy_from_slice(&disp.to_le_bytes());
                }
            }
        }
    }

    // Build `__DATA_CONST.__got` with `dyld_chained_ptr_64_bind` entries.
    let mut got_bytes = Vec::new();
    let got_pages = if has_imports {
        ((got_size + PAGE_SIZE - 1) / PAGE_SIZE) as usize
    } else {
        0
    };
    if has_imports {
        let entries_per_page = (PAGE_SIZE / 8) as usize;
        got_bytes.reserve(prog.imports.len() * 8);
        for i in 0..prog.imports.len() {
            let has_next_in_page =
                (i + 1 < prog.imports.len()) && ((i + 1) % entries_per_page != 0);
            let next: u64 = if has_next_in_page { 2 } else { 0 }; // 4-byte stride -> 8 bytes = 2
            let word: u64 = (i as u64 & 0xFF_FFFF) | ((next & 0xFFF) << 51) | (1u64 << 63);
            got_bytes.extend_from_slice(&word.to_le_bytes());
        }
    }

    // Build `LC_DYLD_CHAINED_FIXUPS` payload (when imports exist).
    let mut chained_fixups = Vec::new();
    if has_imports {
        let mut sym_strings: Vec<u8> = vec![0]; // offset 0 = empty string
        let mut import_entries: Vec<u32> = Vec::with_capacity(prog.imports.len());
        for imp in &prog.imports {
            let name_off = sym_strings.len() as u32;
            sym_strings.push(b'_'); // Mach-O C symbol prefix
            sym_strings.extend_from_slice(imp.name.as_bytes());
            sym_strings.push(0);
            let lib_ord: u32 = match imp.lib {
                ImportLib::System => 1,
                ImportLib::Runtime => 2,
            };
            import_entries.push((lib_ord & 0xFF) | ((name_off & 0x7F_FFFF) << 9));
        }

        // `dyld_chained_starts_in_image` (4 segments: __PAGEZERO, __TEXT, __DATA_CONST, __LINKEDIT)
        let mut starts_in_seg = Vec::new();
        let seg_starts_size = align_up_usize(22 + got_pages * 2, 4) as u32;
        starts_in_seg.extend_from_slice(&seg_starts_size.to_le_bytes());
        starts_in_seg.extend_from_slice(&(PAGE_SIZE as u16).to_le_bytes());
        starts_in_seg.extend_from_slice(&6u16.to_le_bytes()); // DYLD_CHAINED_PTR_64_OFFSET
        starts_in_seg.extend_from_slice(&(data_vmaddr - TEXT_VMADDR).to_le_bytes());
        starts_in_seg.extend_from_slice(&0u32.to_le_bytes()); // max_valid_pointer
        starts_in_seg.extend_from_slice(&(got_pages as u16).to_le_bytes());
        for _ in 0..got_pages {
            starts_in_seg.extend_from_slice(&0u16.to_le_bytes()); // first fixup at offset 0 of page
        }
        while starts_in_seg.len() < seg_starts_size as usize {
            starts_in_seg.push(0);
        }

        let mut starts_in_img = Vec::new();
        starts_in_img.extend_from_slice(&4u32.to_le_bytes()); // seg_count = 4
        starts_in_img.extend_from_slice(&0u32.to_le_bytes()); // seg 0 (__PAGEZERO)
        starts_in_img.extend_from_slice(&0u32.to_le_bytes()); // seg 1 (__TEXT)
        starts_in_img.extend_from_slice(&20u32.to_le_bytes()); // seg 2 (__DATA_CONST)
        starts_in_img.extend_from_slice(&0u32.to_le_bytes()); // seg 3 (__LINKEDIT)
        starts_in_img.extend_from_slice(&starts_in_seg);
        while starts_in_img.len() & 3 != 0 {
            starts_in_img.push(0);
        }

        let starts_offset = 32u32;
        let imports_offset = starts_offset + starts_in_img.len() as u32;
        let symbols_offset = imports_offset + (import_entries.len() * 4) as u32;

        chained_fixups.extend_from_slice(&0u32.to_le_bytes()); // fixups_version
        chained_fixups.extend_from_slice(&starts_offset.to_le_bytes());
        chained_fixups.extend_from_slice(&imports_offset.to_le_bytes());
        chained_fixups.extend_from_slice(&symbols_offset.to_le_bytes());
        chained_fixups.extend_from_slice(&(import_entries.len() as u32).to_le_bytes());
        chained_fixups.extend_from_slice(&1u32.to_le_bytes()); // DYLD_CHAINED_IMPORT
        chained_fixups.extend_from_slice(&0u32.to_le_bytes()); // symbols_format = 0
        chained_fixups.resize(starts_offset as usize, 0);
        chained_fixups.extend_from_slice(&starts_in_img);
        for imp_u32 in &import_entries {
            chained_fixups.extend_from_slice(&imp_u32.to_le_bytes());
        }
        chained_fixups.extend_from_slice(&sym_strings);
        while chained_fixups.len() & 7 != 0 {
            chained_fixups.push(0);
        }
    }

    // Minimal valid empty exports trie (8 bytes).
    let exports_trie = [0u8; 8];

    // Build `LC_SYMTAB` symbol table + string table (`_main` + compiled functions).
    let mut nlist_bytes = Vec::new();
    let mut strtab_bytes: Vec<u8> = vec![0];
    let mut sym_count = 0u32;
    let mut add_sym = |name: &str, pc_off: usize| {
        let strx = strtab_bytes.len() as u32;
        strtab_bytes.push(b'_');
        strtab_bytes.extend_from_slice(name.as_bytes());
        strtab_bytes.push(0);
        nlist_bytes.extend_from_slice(&strx.to_le_bytes()); // n_strx
        nlist_bytes.push(0x0F); // N_SECT | N_EXT
        nlist_bytes.push(1); // n_sect = 1 (__TEXT,__text)
        nlist_bytes.extend_from_slice(&0u16.to_le_bytes()); // n_desc
        nlist_bytes.extend_from_slice(&(TEXT_VMADDR + TEXT_OFF + pc_off as u64).to_le_bytes());
        sym_count += 1;
    };
    if prog.fn_symbols.is_empty() {
        if let Some(entry_off) = prog.entry_offset {
            add_sym("main", entry_off);
        }
    } else {
        for (name, off) in &prog.fn_symbols {
            add_sym(name, *off);
        }
    }
    while strtab_bytes.len() & 7 != 0 {
        strtab_bytes.push(0);
    }

    // Compute exact `__LINKEDIT` offsets.
    let linkedit_vmaddr = data_vmaddr + data_seg_size;
    let linkedit_fileoff = data_fileoff + data_seg_size;
    let mut le_cur = linkedit_fileoff;

    let fixups_off = le_cur;
    let fixups_size = chained_fixups.len() as u32;
    le_cur += fixups_size as u64;

    let exports_off = le_cur;
    let exports_size = exports_trie.len() as u32;
    le_cur += exports_size as u64;

    let symoff = le_cur as u32;
    le_cur += nlist_bytes.len() as u64;

    let stroff = le_cur as u32;
    let strsize = strtab_bytes.len() as u32;
    le_cur += strsize as u64;

    let cs_off = align_up_u64(le_cur, 16);
    let cs_ident: &[u8] = b"neoc_out\0";
    let n_code_slots = ((cs_off + 4095) / 4096) as u32;
    let cd_len = 88u32 + cs_ident.len() as u32 + n_code_slots * 32;
    let cs_raw_len = 20u32 + cd_len;
    let cs_size = align_up_usize(cs_raw_len as usize, 16) as u32;

    let linkedit_filesize = (cs_off + cs_size as u64) - linkedit_fileoff;
    let linkedit_vmsize = align_up_u64(linkedit_filesize, PAGE_SIZE);

    // Build all load commands.
    let mut cmds: Vec<u8> = Vec::new();
    let mut ncmds = 0u32;

    let push_seg = |cmds: &mut Vec<u8>,
                    ncmds: &mut u32,
                    name: &str,
                    vmaddr: u64,
                    vmsize: u64,
                    fileoff: u64,
                    filesize: u64,
                    maxprot: u32,
                    initprot: u32,
                    nsects: u32,
                    flags: u32| {
        let cmdsize = 72 + nsects * 80;
        cmds.extend_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
        cmds.extend_from_slice(&cmdsize.to_le_bytes());
        let mut sn = [0u8; 16];
        let b = name.as_bytes();
        sn[..b.len().min(16)].copy_from_slice(&b[..b.len().min(16)]);
        cmds.extend_from_slice(&sn);
        cmds.extend_from_slice(&vmaddr.to_le_bytes());
        cmds.extend_from_slice(&vmsize.to_le_bytes());
        cmds.extend_from_slice(&fileoff.to_le_bytes());
        cmds.extend_from_slice(&filesize.to_le_bytes());
        cmds.extend_from_slice(&maxprot.to_le_bytes());
        cmds.extend_from_slice(&initprot.to_le_bytes());
        cmds.extend_from_slice(&nsects.to_le_bytes());
        cmds.extend_from_slice(&flags.to_le_bytes());
        *ncmds += 1;
    };

    let push_sect = |cmds: &mut Vec<u8>,
                     sect: &str,
                     seg: &str,
                     addr: u64,
                     size: u64,
                     offset: u32,
                     align: u32,
                     flags: u32| {
        let mut sname = [0u8; 16];
        sname[..sect.len().min(16)].copy_from_slice(&sect.as_bytes()[..sect.len().min(16)]);
        let mut gname = [0u8; 16];
        gname[..seg.len().min(16)].copy_from_slice(&seg.as_bytes()[..seg.len().min(16)]);
        cmds.extend_from_slice(&sname);
        cmds.extend_from_slice(&gname);
        cmds.extend_from_slice(&addr.to_le_bytes());
        cmds.extend_from_slice(&size.to_le_bytes());
        cmds.extend_from_slice(&offset.to_le_bytes());
        cmds.extend_from_slice(&align.to_le_bytes());
        cmds.extend_from_slice(&0u32.to_le_bytes()); // reloff
        cmds.extend_from_slice(&0u32.to_le_bytes()); // nreloc
        cmds.extend_from_slice(&flags.to_le_bytes());
        cmds.extend_from_slice(&[0u8; 12]); // reserved1..3
    };

    // 1. __PAGEZERO
    push_seg(
        &mut cmds,
        &mut ncmds,
        "__PAGEZERO",
        0,
        TEXT_VMADDR,
        0,
        0,
        0,
        0,
        0,
        0,
    );

    // 2. __TEXT + __text
    push_seg(
        &mut cmds,
        &mut ncmds,
        "__TEXT",
        TEXT_VMADDR,
        text_seg_size,
        0,
        text_seg_size,
        5,
        5,
        1,
        0,
    );
    push_sect(
        &mut cmds,
        "__text",
        "__TEXT",
        TEXT_VMADDR + TEXT_OFF,
        text_size,
        TEXT_OFF as u32,
        4,
        0x8000_0400, // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    );

    // 3. __DATA_CONST + __got (if imports exist)
    if has_imports {
        push_seg(
            &mut cmds,
            &mut ncmds,
            "__DATA_CONST",
            data_vmaddr,
            data_seg_size,
            data_fileoff,
            data_seg_size,
            3,
            3,
            1,
            0,
        );
        push_sect(
            &mut cmds,
            "__got",
            "__DATA_CONST",
            data_vmaddr,
            got_size,
            data_fileoff as u32,
            3,
            0x6, // S_NON_LAZY_SYMBOL_POINTERS
        );
    }

    // 4. __LINKEDIT
    push_seg(
        &mut cmds,
        &mut ncmds,
        "__LINKEDIT",
        linkedit_vmaddr,
        linkedit_vmsize,
        linkedit_fileoff,
        linkedit_filesize,
        1,
        1,
        0,
        0,
    );

    // 5. LC_DYLD_CHAINED_FIXUPS (0x8000_0034)
    if has_imports {
        cmds.extend_from_slice(&0x8000_0034u32.to_le_bytes());
        cmds.extend_from_slice(&16u32.to_le_bytes());
        cmds.extend_from_slice(&(fixups_off as u32).to_le_bytes());
        cmds.extend_from_slice(&fixups_size.to_le_bytes());
        ncmds += 1;
    }

    // 6. LC_DYLD_EXPORTS_TRIE (0x8000_0033)
    cmds.extend_from_slice(&0x8000_0033u32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(exports_off as u32).to_le_bytes());
    cmds.extend_from_slice(&exports_size.to_le_bytes());
    ncmds += 1;

    // 7. LC_SYMTAB (0x02)
    cmds.extend_from_slice(&0x02u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&symoff.to_le_bytes());
    cmds.extend_from_slice(&sym_count.to_le_bytes());
    cmds.extend_from_slice(&stroff.to_le_bytes());
    cmds.extend_from_slice(&strsize.to_le_bytes());
    ncmds += 1;

    // 8. LC_DYSYMTAB (0x0B)
    cmds.extend_from_slice(&0x0Bu32.to_le_bytes());
    cmds.extend_from_slice(&80u32.to_le_bytes());
    cmds.extend_from_slice(&0u32.to_le_bytes()); // ilocalsym
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nlocalsym
    cmds.extend_from_slice(&0u32.to_le_bytes()); // iextdefsym
    cmds.extend_from_slice(&sym_count.to_le_bytes()); // nextdefsym
    cmds.extend_from_slice(&sym_count.to_le_bytes()); // iundefsym
    cmds.extend_from_slice(&0u32.to_le_bytes()); // nundefsym
    cmds.extend_from_slice(&[0u8; 48]); // remaining tables = 0
    ncmds += 1;

    // 9. LC_LOAD_DYLINKER (0x0E) -> "/usr/lib/dyld"
    {
        let dyld = b"/usr/lib/dyld\0";
        let cmdsize = align_up_usize(12 + dyld.len(), 8) as u32;
        cmds.extend_from_slice(&0x0Eu32.to_le_bytes());
        cmds.extend_from_slice(&cmdsize.to_le_bytes());
        cmds.extend_from_slice(&12u32.to_le_bytes()); // name.offset
        cmds.extend_from_slice(dyld);
        while (cmds.len() & 7) != 0 {
            cmds.push(0);
        }
        ncmds += 1;
    }

    // 10. LC_UUID (0x1B)
    {
        let digest = sha256(&text_code);
        cmds.extend_from_slice(&0x1Bu32.to_le_bytes());
        cmds.extend_from_slice(&24u32.to_le_bytes());
        cmds.extend_from_slice(&digest[..16]);
        ncmds += 1;
    }

    // 11. LC_BUILD_VERSION (0x32): macOS 13.0 / SDK 14.0
    cmds.extend_from_slice(&0x32u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&1u32.to_le_bytes()); // PLATFORM_MACOS
    cmds.extend_from_slice(&0x000D_0000u32.to_le_bytes()); // minos 13.0.0
    cmds.extend_from_slice(&0x000E_0000u32.to_le_bytes()); // sdk 14.0.0
    cmds.extend_from_slice(&0u32.to_le_bytes()); // ntools
    ncmds += 1;

    // 12. LC_SOURCE_VERSION (0x2A)
    cmds.extend_from_slice(&0x2Au32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes());
    ncmds += 1;

    // 13. LC_MAIN (0x8000_0028)
    let entry_off = TEXT_OFF + prog.entry_offset.unwrap_or(0) as u64;
    cmds.extend_from_slice(&0x8000_0028u32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    cmds.extend_from_slice(&entry_off.to_le_bytes());
    cmds.extend_from_slice(&0u64.to_le_bytes()); // stacksize
    ncmds += 1;

    // 14. LC_LOAD_DYLIB (0x0C) helper
    let push_dylib = |cmds: &mut Vec<u8>, ncmds: &mut u32, path: &str, compat: u32, cur: u32| {
        let mut p = path.as_bytes().to_vec();
        p.push(0);
        let cmdsize = align_up_usize(24 + p.len(), 8) as u32;
        cmds.extend_from_slice(&0x0Cu32.to_le_bytes());
        cmds.extend_from_slice(&cmdsize.to_le_bytes());
        cmds.extend_from_slice(&24u32.to_le_bytes()); // name.offset
        cmds.extend_from_slice(&2u32.to_le_bytes()); // timestamp
        cmds.extend_from_slice(&cur.to_le_bytes());
        cmds.extend_from_slice(&compat.to_le_bytes());
        cmds.extend_from_slice(&p);
        while cmds.len() & 7 != 0 {
            cmds.push(0);
        }
        *ncmds += 1;
    };
    push_dylib(
        &mut cmds,
        &mut ncmds,
        "/usr/lib/libSystem.B.dylib",
        0x0001_0000,
        0x0527_0000,
    );
    if needs_runtime_dylib {
        push_dylib(&mut cmds, &mut ncmds, rt_path, 0x0001_0000, 0x0001_0000);
    }

    // 15. LC_CODE_SIGNATURE (0x1D)
    cmds.extend_from_slice(&0x1Du32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(cs_off as u32).to_le_bytes());
    cmds.extend_from_slice(&cs_size.to_le_bytes());
    ncmds += 1;

    // Assemble the binary up to `cs_off`.
    let total_file_len = (cs_off + cs_size as u64) as usize;
    let mut out = Vec::with_capacity(total_file_len);
    // mach_header_64 (32 bytes)
    out.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
    out.extend_from_slice(&cputype.to_le_bytes());
    out.extend_from_slice(&cpusubtype.to_le_bytes());
    out.extend_from_slice(&2u32.to_le_bytes()); // MH_EXECUTE
    out.extend_from_slice(&ncmds.to_le_bytes());
    out.extend_from_slice(&(cmds.len() as u32).to_le_bytes());
    out.extend_from_slice(&0x0020_0085u32.to_le_bytes()); // MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&cmds);

    // __TEXT.__text
    assert!(out.len() <= TEXT_OFF as usize);
    out.resize(TEXT_OFF as usize, 0);
    out.extend_from_slice(&text_code);
    out.resize(text_seg_size as usize, 0);

    // __DATA_CONST.__got
    if has_imports {
        out.extend_from_slice(&got_bytes);
        out.resize((data_fileoff + data_seg_size) as usize, 0);
    }

    // __LINKEDIT pre-signature contents
    if has_imports {
        out.extend_from_slice(&chained_fixups);
    }
    out.extend_from_slice(&exports_trie);
    out.extend_from_slice(&nlist_bytes);
    out.extend_from_slice(&strtab_bytes);
    out.resize(cs_off as usize, 0);

    // Compute SHA-256 page hashes over `out[0..cs_off]` and emit ad-hoc `LC_CODE_SIGNATURE`.
    let mut sig = Vec::with_capacity(cs_size as usize);
    // CS_SuperBlob (big-endian)
    sig.extend_from_slice(&0xFADE_0CC0u32.to_be_bytes());
    sig.extend_from_slice(&cs_raw_len.to_be_bytes());
    sig.extend_from_slice(&1u32.to_be_bytes()); // count = 1
    // CS_BlobIndex (CSSLOT_CODEDIRECTORY = 0, offset = 20)
    sig.extend_from_slice(&0u32.to_be_bytes());
    sig.extend_from_slice(&20u32.to_be_bytes());
    // CS_CodeDirectory (version 0x00020400, 88-byte header)
    let hash_offset = 88u32 + cs_ident.len() as u32;
    sig.extend_from_slice(&0xFADE_0C02u32.to_be_bytes()); // magic
    sig.extend_from_slice(&cd_len.to_be_bytes()); // length
    sig.extend_from_slice(&0x0002_0400u32.to_be_bytes()); // version
    sig.extend_from_slice(&0x0002_0002u32.to_be_bytes()); // CS_ADHOC | CS_LINKER_SIGNED
    sig.extend_from_slice(&hash_offset.to_be_bytes());
    sig.extend_from_slice(&88u32.to_be_bytes()); // identOffset
    sig.extend_from_slice(&0u32.to_be_bytes()); // nSpecialSlots
    sig.extend_from_slice(&n_code_slots.to_be_bytes()); // nCodeSlots
    sig.extend_from_slice(&(cs_off as u32).to_be_bytes()); // codeLimit
    sig.push(32); // hashSize = 32 (SHA-256)
    sig.push(2); // hashType = CS_HASHTYPE_SHA256
    sig.push(0); // platform
    sig.push(12); // pageSize = log2(4096)
    sig.extend_from_slice(&0u32.to_be_bytes()); // spare2
    sig.extend_from_slice(&0u32.to_be_bytes()); // scatterOffset
    sig.extend_from_slice(&0u32.to_be_bytes()); // teamOffset
    sig.extend_from_slice(&0u32.to_be_bytes()); // spare3
    sig.extend_from_slice(&0u64.to_be_bytes()); // codeLimit64
    sig.extend_from_slice(&0u64.to_be_bytes()); // execSegBase
    sig.extend_from_slice(&text_seg_size.to_be_bytes()); // execSegLimit
    sig.extend_from_slice(&1u64.to_be_bytes()); // CS_EXECSEG_MAIN_BINARY
    sig.extend_from_slice(cs_ident);
    for page_idx in 0..n_code_slots as usize {
        let start = page_idx * 4096;
        let end = (start + 4096).min(cs_off as usize);
        let digest = sha256(&out[start..end]);
        sig.extend_from_slice(&digest);
    }
    sig.resize(cs_size as usize, 0);

    out.extend_from_slice(&sig);
    out
}

/// Emits a relocatable 64-bit Mach-O object file (`MH_OBJECT`, `.o`) for macOS
/// ARM64 or x86-64 so the system linker (`cc`/`ld`) can statically link the
/// compiled Neo program against `libneort.a` with `-Wl,-dead_strip`.
pub fn emit_macho_object(prog: &LinkedProgram) -> Vec<u8> {
    let (cputype, cpusubtype): (u32, u32) = match prog.arch {
        TargetArch::AArch64 => (0x0100_000C, 0), // CPU_TYPE_ARM64
        TargetArch::X86_64 => (0x0100_0007, 3),  // CPU_TYPE_X86_64
    };

    let mut text_code = prog.code.clone();
    let text_size = text_code.len() as u64;

    // Build `LC_SYMTAB` symbol table:
    // 1. Local defined symbols (non-`main` functions for stack traces / debugger)
    // 2. External defined `_main` at `entry_offset`
    // 3. Undefined external symbols `_<imp.name>` for every import
    let mut nlist_bytes = Vec::new();
    let mut strtab_bytes: Vec<u8> = vec![0]; // offset 0 = empty string
    let mut sym_count = 0u32;

    let mut push_sym = |name: &str, n_type: u8, n_sect: u8, n_value: u64| -> u32 {
        let idx = sym_count;
        let strx = strtab_bytes.len() as u32;
        strtab_bytes.push(b'_');
        strtab_bytes.extend_from_slice(name.as_bytes());
        strtab_bytes.push(0);
        nlist_bytes.extend_from_slice(&strx.to_le_bytes()); // n_strx
        nlist_bytes.push(n_type);
        nlist_bytes.push(n_sect);
        nlist_bytes.extend_from_slice(&0u16.to_le_bytes()); // n_desc
        nlist_bytes.extend_from_slice(&n_value.to_le_bytes());
        sym_count += 1;
        idx
    };

    // 1. Local defined function symbols
    for (name, off) in &prog.fn_symbols {
        if name == "main" {
            continue;
        }
        push_sym(name, 0x0E, 1, *off as u64); // N_SECT (local)
    }

    // 2. External defined `_main`
    if let Some(entry_off) = prog.entry_offset {
        push_sym("main", 0x0F, 1, entry_off as u64); // N_SECT | N_EXT
    }

    // 3. Undefined external symbols + branch stubs + relocations
    let mut reloc_bytes = Vec::with_capacity((prog.imports.len() + prog.data_got_relocs.len() * 2) * 8);
    let mut sym_indices = Vec::with_capacity(prog.imports.len());
    for imp in &prog.imports {
        let sym_idx = push_sym(&imp.name, 0x01, 0, 0); // N_UNDF | N_EXT
        sym_indices.push(sym_idx);
        if imp.is_data {
            continue;
        }
        let stub_off = imp.stub_offset;
        match prog.arch {
            TargetArch::AArch64 => {
                // Replace 12-byte GOT stub with `b _sym; nop; nop`
                text_code[stub_off..stub_off + 4].copy_from_slice(&0x1400_0000u32.to_le_bytes());
                text_code[stub_off + 4..stub_off + 8]
                    .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                text_code[stub_off + 8..stub_off + 12]
                    .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                // ARM64_RELOC_BRANCH26 (r_type = 2), r_extern = 1, r_length = 2 (4B), r_pcrel = 1
                let r_info: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (2 << 28);
                reloc_bytes.extend_from_slice(&(stub_off as i32).to_le_bytes());
                reloc_bytes.extend_from_slice(&r_info.to_le_bytes());
            }
            TargetArch::X86_64 => {
                // Replace 6-byte GOT stub with `jmp rel32; nop`
                text_code[stub_off..stub_off + 6].copy_from_slice(&[0xE9, 0, 0, 0, 0, 0x90]);
                // X86_64_RELOC_BRANCH (r_type = 2), r_extern = 1, r_length = 2 (4B), r_pcrel = 1
                let r_info: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (2 << 28);
                reloc_bytes.extend_from_slice(&((stub_off + 1) as i32).to_le_bytes());
                reloc_bytes.extend_from_slice(&r_info.to_le_bytes());
            }
        }
    }
    for rel in &prog.data_got_relocs {
        let sym_idx = sym_indices[rel.import_idx];
        match prog.arch {
            TargetArch::AArch64 => {
                // ARM64_RELOC_GOT_LOAD_PAGE21 (r_type = 5), r_extern = 1, r_length = 2 (4B), r_pcrel = 1
                let r_page: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (5 << 28);
                reloc_bytes.extend_from_slice(&(rel.site_offset as i32).to_le_bytes());
                reloc_bytes.extend_from_slice(&r_page.to_le_bytes());
                // ARM64_RELOC_GOT_LOAD_PAGEOFF12 (r_type = 6), r_extern = 1, r_length = 2 (4B), r_pcrel = 0
                let r_off: u32 = (sym_idx & 0x00FF_FFFF) | (2 << 25) | (1 << 27) | (6 << 28);
                reloc_bytes.extend_from_slice(&((rel.site_offset + 4) as i32).to_le_bytes());
                reloc_bytes.extend_from_slice(&r_off.to_le_bytes());
            }
            TargetArch::X86_64 => {
                // X86_64_RELOC_GOT_LOAD (r_type = 3), r_extern = 1, r_length = 2 (4B), r_pcrel = 1
                let r_info: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (3 << 28);
                reloc_bytes.extend_from_slice(&(rel.site_offset as i32).to_le_bytes());
                reloc_bytes.extend_from_slice(&r_info.to_le_bytes());
            }
        }
    }
    let nreloc = (reloc_bytes.len() / 8) as u32;

    while strtab_bytes.len() & 7 != 0 {
        strtab_bytes.push(0);
    }

    // Layout:
    //   [0..32)             mach_header_64
    //   [32..232)           load commands (LC_SEGMENT_64=152, LC_BUILD_VERSION=24, LC_SYMTAB=24)
    //   [text_fileoff..)    __TEXT,__text
    //   [reloc_fileoff..)   relocation_info array
    //   [sym_fileoff..)     nlist_64 array
    //   [str_fileoff..)     string table
    const HEADER_SIZE: u32 = 32;
    const CMDS_SIZE: u32 = 152 + 24 + 24;
    let text_fileoff = align_up_usize((HEADER_SIZE + CMDS_SIZE) as usize, 16) as u32;
    let reloc_fileoff = align_up_usize(text_fileoff as usize + text_code.len(), 8) as u32;
    let sym_fileoff = align_up_usize(reloc_fileoff as usize + reloc_bytes.len(), 8) as u32;
    let str_fileoff = sym_fileoff + nlist_bytes.len() as u32;

    let mut out = Vec::with_capacity(str_fileoff as usize + strtab_bytes.len());

    // mach_header_64 (flags = 0: keep `__text` intact as one unit so internal offsets stay fixed)
    out.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
    out.extend_from_slice(&cputype.to_le_bytes());
    out.extend_from_slice(&cpusubtype.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // MH_OBJECT
    out.extend_from_slice(&3u32.to_le_bytes()); // ncmds
    out.extend_from_slice(&CMDS_SIZE.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved

    // LC_SEGMENT_64 (unnamed segment containing `__TEXT,__text`)
    out.extend_from_slice(&0x19u32.to_le_bytes());
    out.extend_from_slice(&152u32.to_le_bytes());
    out.extend_from_slice(&[0u8; 16]); // segname = ""
    out.extend_from_slice(&0u64.to_le_bytes()); // vmaddr
    out.extend_from_slice(&text_size.to_le_bytes()); // vmsize
    out.extend_from_slice(&(text_fileoff as u64).to_le_bytes()); // fileoff
    out.extend_from_slice(&text_size.to_le_bytes()); // filesize
    out.extend_from_slice(&7u32.to_le_bytes()); // maxprot
    out.extend_from_slice(&7u32.to_le_bytes()); // initprot
    out.extend_from_slice(&1u32.to_le_bytes()); // nsects
    out.extend_from_slice(&0u32.to_le_bytes()); // flags

    // section_64: `__TEXT,__text`
    let mut sect_name = [0u8; 16];
    sect_name[..6].copy_from_slice(b"__text");
    let mut seg_name = [0u8; 16];
    seg_name[..6].copy_from_slice(b"__TEXT");
    out.extend_from_slice(&sect_name);
    out.extend_from_slice(&seg_name);
    out.extend_from_slice(&0u64.to_le_bytes()); // addr
    out.extend_from_slice(&text_size.to_le_bytes()); // size
    out.extend_from_slice(&text_fileoff.to_le_bytes()); // offset
    // Align AArch64 `__text` to 4 KiB (2^12) so pre-patched internal `adrp + add`
    // pairs retain exact page-relative offsets after the system linker places `__text`.
    let text_align_pow2: u32 = match prog.arch {
        TargetArch::AArch64 => 12,
        TargetArch::X86_64 => 4,
    };
    out.extend_from_slice(&text_align_pow2.to_le_bytes()); // align
    out.extend_from_slice(&if nreloc == 0 { 0u32 } else { reloc_fileoff }.to_le_bytes());
    out.extend_from_slice(&nreloc.to_le_bytes()); // nreloc
    out.extend_from_slice(&0x8000_0400u32.to_le_bytes()); // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved1
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved2
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved3

    // LC_BUILD_VERSION (macOS 14.0)
    out.extend_from_slice(&0x32u32.to_le_bytes());
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // PLATFORM_MACOS
    out.extend_from_slice(&0x000E_0000u32.to_le_bytes()); // minos 14.0.0
    out.extend_from_slice(&0x000E_0000u32.to_le_bytes()); // sdk 14.0.0
    out.extend_from_slice(&0u32.to_le_bytes()); // ntools

    // LC_SYMTAB
    out.extend_from_slice(&0x02u32.to_le_bytes());
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&sym_fileoff.to_le_bytes());
    out.extend_from_slice(&sym_count.to_le_bytes());
    out.extend_from_slice(&str_fileoff.to_le_bytes());
    out.extend_from_slice(&(strtab_bytes.len() as u32).to_le_bytes());

    // Payloads
    out.resize(text_fileoff as usize, 0);
    out.extend_from_slice(&text_code);
    out.resize(reloc_fileoff as usize, 0);
    out.extend_from_slice(&reloc_bytes);
    out.resize(sym_fileoff as usize, 0);
    out.extend_from_slice(&nlist_bytes);
    out.extend_from_slice(&strtab_bytes);
    out
}

/// Statically links a compiled `LinkedProgram` against `libneort.a` into a
/// standalone macOS Mach-O executable via the system linker (`cc -Wl,-dead_strip`).
pub fn link_macho_static(
    prog: &LinkedProgram,
    rt_staticlib: &std::path::Path,
    out_path: &std::path::Path,
    extra_libs: &[String],
) -> Result<(), String> {
    use std::sync::atomic::{AtomicU64, Ordering};
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let obj_bytes = emit_macho_object(prog);
    let unique = COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_obj = std::env::temp_dir().join(format!(
        "neoc_obj_{}_{}.o",
        std::process::id(),
        unique
    ));
    std::fs::write(&tmp_obj, &obj_bytes)
        .map_err(|e| format!("failed to write temporary object `{}`: {e}", tmp_obj.display()))?;

    let needs_window = prog
        .imports
        .iter()
        .any(|i| i.name.starts_with("neolang_window_") || i.name.starts_with("neowin_"));
    let needs_audio = prog
        .imports
        .iter()
        .any(|i| i.name.starts_with("neoaudio_"));
    let needs_gpu = prog
        .imports
        .iter()
        .any(|i| i.name.starts_with("neolang_gpu_"));

    let cc_bin = std::env::var("CC").unwrap_or_else(|_| "cc".to_string());
    let run_cc = |extra_sysroot: Option<&str>| -> Result<std::process::Output, String> {
        let mut cmd = std::process::Command::new(&cc_bin);
        if let Some(sdk) = extra_sysroot {
            cmd.args(["-isysroot", sdk]);
        }
        cmd.arg(&tmp_obj)
            .arg(rt_staticlib)
            .arg("-Wl,-dead_strip");
        for lib in extra_libs {
            cmd.arg(lib);
        }

        if needs_window || needs_gpu {
            cmd.arg("-lobjc")
                .args(["-framework", "Foundation"])
                .args(["-framework", "QuartzCore"]);
        }
        if needs_window {
            cmd.args(["-framework", "AppKit"])
                .args(["-framework", "CoreGraphics"])
                .args(["-framework", "CoreVideo"])
                .args(["-framework", "IOSurface"])
                .args(["-framework", "CoreFoundation"]);
        }
        if needs_audio {
            cmd.args(["-framework", "CoreAudio"])
                .args(["-framework", "AudioUnit"])
                .args(["-framework", "AudioToolbox"])
                .args(["-framework", "CoreFoundation"]);
        }
        if needs_gpu {
            cmd.args(["-framework", "Metal"]);
        }

        cmd.arg("-o").arg(out_path);
        cmd.output()
            .map_err(|e| format!("failed to invoke system linker `{cc_bin}`: {e}"))
    };

    let mut output = run_cc(None);
    if let Ok(ref out) = output {
        if !out.status.success() {
            let stderr = String::from_utf8_lossy(&out.stderr);
            const XCODE_SDK: &str =
                "/Applications/Xcode.app/Contents/Developer/Platforms/MacOSX.platform/Developer/SDKs/MacOSX.sdk";
            if stderr.contains("tapi error") && std::path::Path::new(XCODE_SDK).is_dir() {
                output = run_cc(Some(XCODE_SDK));
            }
        }
    }
    let _ = std::fs::remove_file(&tmp_obj);

    let output = output?;
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        return Err(format!("static link failed:\n{stderr}"));
    }
    Ok(())
}

/// Emits a self-contained 64-bit Windows PE32+ executable image (`.exe`) with
/// `.text` (including `_start` -> `main` -> `ExitProcess` + IAT jump stubs) and
/// `.rdata` (Import Directory Table + ILT + IAT for `KERNEL32.dll` and `neoc.dll`).
/// Requires ZERO external `link.exe` / `lld`.
pub fn emit_pe_64(prog: &LinkedProgram) -> Vec<u8> {
    const TEXT_RVA: u32 = 0x1000;
    const FILE_ALIGN: u32 = 0x200;
    const SECT_ALIGN: u32 = 0x1000;

    let mut text = prog.code.clone();
    while text.len() & 15 != 0 {
        text.push(0x90);
    }

    // Append Windows `_start` entry wrapper calling `main` then `KERNEL32.dll!ExitProcess`.
    let start_off = text.len();
    let main_off = prog.entry_offset.unwrap_or(0);
    // sub rsp, 40 (32B shadow space + 8B stack alignment)
    text.extend_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    // call main (rel32)
    text.push(0xE8);
    let call_disp_off = text.len();
    text.extend_from_slice(&0i32.to_le_bytes());
    let main_disp = (main_off as i64 - (call_disp_off as i64 + 4)) as i32;
    text[call_disp_off..call_disp_off + 4].copy_from_slice(&main_disp.to_le_bytes());
    // mov ecx, eax
    text.extend_from_slice(&[0x89, 0xC1]);
    // call qword ptr [rip + exit_process_iat_disp32]
    text.extend_from_slice(&[0xFF, 0x15]);
    let exit_disp_off = text.len();
    text.extend_from_slice(&0i32.to_le_bytes());
    // ud2
    text.extend_from_slice(&[0x0F, 0x0B]);

    let text_vsize = text.len() as u32;
    let text_raw_size = align_up_usize(text.len(), FILE_ALIGN as usize) as u32;
    let rdata_rva = TEXT_RVA + align_up_usize(text.len().max(1), SECT_ALIGN as usize) as u32;

    // Partition imports into DLL buckets: KERNEL32.dll (always includes ExitProcess) + neoc.dll.
    let mut k32_syms: Vec<String> = vec!["ExitProcess".to_string()];
    let mut rt_syms: Vec<String> = Vec::new();
    let mut imp_slot_loc: Vec<(usize, usize)> = Vec::with_capacity(prog.imports.len());
    for imp in &prog.imports {
        match imp.lib {
            ImportLib::System => {
                if let Some(pos) = k32_syms.iter().position(|s| s == &imp.name) {
                    imp_slot_loc.push((0, pos));
                } else {
                    let pos = k32_syms.len();
                    k32_syms.push(imp.name.clone());
                    imp_slot_loc.push((0, pos));
                }
            }
            ImportLib::Runtime => {
                let pos = rt_syms.len();
                rt_syms.push(imp.name.clone());
                imp_slot_loc.push((1, pos));
            }
        }
    }

    let mut dlls: Vec<(&str, Vec<String>)> = vec![("KERNEL32.dll", k32_syms)];
    if !rt_syms.is_empty() {
        dlls.push(("neoc.dll", rt_syms));
    }

    // Build `.rdata`: [IATs] [Import Directory Table] [ILTs] [DLL names + Hint/Name entries]
    let mut rdata = Vec::new();

    // 1. Reserve IAT slots (each DLL has (syms.len() + 1) * 8 bytes).
    let iat_rva = rdata_rva;
    let mut iat_offsets = Vec::with_capacity(dlls.len());
    for (_, syms) in &dlls {
        iat_offsets.push(rdata.len());
        rdata.resize(rdata.len() + (syms.len() + 1) * 8, 0);
    }
    let iat_size = rdata.len() as u32;

    // 2. Reserve Import Directory Table ((dlls.len() + 1) * 20 bytes).
    let idt_off = rdata.len();
    let idt_rva = rdata_rva + idt_off as u32;
    let idt_size = ((dlls.len() + 1) * 20) as u32;
    rdata.resize(rdata.len() + idt_size as usize, 0);
    while rdata.len() & 7 != 0 {
        rdata.push(0);
    }

    // 3. Reserve ILT slots.
    let mut ilt_offsets = Vec::with_capacity(dlls.len());
    for (_, syms) in &dlls {
        ilt_offsets.push(rdata.len());
        rdata.resize(rdata.len() + (syms.len() + 1) * 8, 0);
    }

    // 4. Emit DLL names + Hint/Name entries and fill IDT, ILT, and IAT.
    for (di, (dll_name, syms)) in dlls.iter().enumerate() {
        let name_rva = rdata_rva + rdata.len() as u32;
        rdata.extend_from_slice(dll_name.as_bytes());
        rdata.push(0);
        if rdata.len() & 1 != 0 {
            rdata.push(0);
        }

        let idt_entry = idt_off + di * 20;
        let ilt_rva = rdata_rva + ilt_offsets[di] as u32;
        let dll_iat_rva = rdata_rva + iat_offsets[di] as u32;
        rdata[idt_entry..idt_entry + 4].copy_from_slice(&ilt_rva.to_le_bytes()); // OriginalFirstThunk
        rdata[idt_entry + 12..idt_entry + 16].copy_from_slice(&name_rva.to_le_bytes()); // Name
        rdata[idt_entry + 16..idt_entry + 20].copy_from_slice(&dll_iat_rva.to_le_bytes()); // FirstThunk

        for (si, sym) in syms.iter().enumerate() {
            let hn_rva = (rdata_rva + rdata.len() as u32) as u64;
            rdata.extend_from_slice(&0u16.to_le_bytes()); // Hint = 0
            rdata.extend_from_slice(sym.as_bytes());
            rdata.push(0);
            if rdata.len() & 1 != 0 {
                rdata.push(0);
            }
            let ilt_pos = ilt_offsets[di] + si * 8;
            let iat_pos = iat_offsets[di] + si * 8;
            rdata[ilt_pos..ilt_pos + 8].copy_from_slice(&hn_rva.to_le_bytes());
            rdata[iat_pos..iat_pos + 8].copy_from_slice(&hn_rva.to_le_bytes());
        }
    }

    // Patch ExitProcess RIP-relative call in `_start` and all import stubs in `.text`.
    let exit_iat_rva = rdata_rva + iat_offsets[0] as u32;
    let exit_rip = TEXT_RVA + (exit_disp_off as u32) + 4;
    let exit_disp = (exit_iat_rva as i64 - exit_rip as i64) as i32;
    text[exit_disp_off..exit_disp_off + 4].copy_from_slice(&exit_disp.to_le_bytes());

    for (idx, imp) in prog.imports.iter().enumerate() {
        if imp.is_data {
            continue;
        }
        let (di, si) = imp_slot_loc[idx];
        let slot_rva = rdata_rva + (iat_offsets[di] + si * 8) as u32;
        let stub_rip = TEXT_RVA + (imp.stub_offset as u32) + 6;
        let disp = (slot_rva as i64 - stub_rip as i64) as i32;
        text[imp.stub_offset] = 0xFF;
        text[imp.stub_offset + 1] = 0x25;
        text[imp.stub_offset + 2..imp.stub_offset + 6].copy_from_slice(&disp.to_le_bytes());
    }
    for rel in &prog.data_got_relocs {
        let (di, si) = imp_slot_loc[rel.import_idx];
        let slot_rva = rdata_rva + (iat_offsets[di] + si * 8) as u32;
        let site_rip = TEXT_RVA + (rel.site_offset as u32) + 4;
        let disp = (slot_rva as i64 - site_rip as i64) as i32;
        text[rel.site_offset..rel.site_offset + 4].copy_from_slice(&disp.to_le_bytes());
    }

    let rdata_vsize = rdata.len() as u32;
    let rdata_raw_size = align_up_usize(rdata.len().max(1), FILE_ALIGN as usize) as u32;
    let text_raw_ptr = FILE_ALIGN;
    let rdata_raw_ptr = text_raw_ptr + text_raw_size;
    let img_size = rdata_rva + align_up_usize(rdata.len().max(1), SECT_ALIGN as usize) as u32;

    let mut out = vec![0u8; FILE_ALIGN as usize];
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
    write_slice(&mut out, &mut pos, &2u16.to_le_bytes()); // NumberOfSections = 2 (.text, .rdata)
    write_slice(&mut out, &mut pos, &[0u8; 12]);
    write_slice(&mut out, &mut pos, &240u16.to_le_bytes()); // SizeOfOptionalHeader
    write_slice(&mut out, &mut pos, &0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    // PE32+ Optional Header (240 bytes)
    let opt_start = pos;
    let entry_rva = TEXT_RVA + start_off as u32;
    write_slice(&mut out, &mut pos, &0x020Bu16.to_le_bytes()); // PE32+ Magic
    pos = opt_start + 16;
    write_slice(&mut out, &mut pos, &entry_rva.to_le_bytes()); // AddressOfEntryPoint
    pos = opt_start + 24;
    write_slice(&mut out, &mut pos, &0x0001_4000_0000u64.to_le_bytes()); // ImageBase
    write_slice(&mut out, &mut pos, &SECT_ALIGN.to_le_bytes()); // SectionAlignment
    write_slice(&mut out, &mut pos, &FILE_ALIGN.to_le_bytes()); // FileAlignment
    pos = opt_start + 40;
    write_slice(&mut out, &mut pos, &6u16.to_le_bytes()); // MajorOSVersion
    pos = opt_start + 48;
    write_slice(&mut out, &mut pos, &6u16.to_le_bytes()); // MajorSubsystemVersion
    pos = opt_start + 56;
    write_slice(&mut out, &mut pos, &img_size.to_le_bytes()); // SizeOfImage
    write_slice(&mut out, &mut pos, &FILE_ALIGN.to_le_bytes()); // SizeOfHeaders
    pos = opt_start + 68;
    write_slice(&mut out, &mut pos, &3u16.to_le_bytes()); // IMAGE_SUBSYSTEM_WINDOWS_CUI
    pos = opt_start + 108;
    write_slice(&mut out, &mut pos, &16u32.to_le_bytes()); // NumberOfRvaAndSizes = 16
    // DataDirectory[1]: Import Directory Table
    pos = opt_start + 112 + 8;
    write_slice(&mut out, &mut pos, &idt_rva.to_le_bytes());
    write_slice(&mut out, &mut pos, &idt_size.to_le_bytes());
    // DataDirectory[12]: Import Address Table
    pos = opt_start + 112 + 12 * 8;
    write_slice(&mut out, &mut pos, &iat_rva.to_le_bytes());
    write_slice(&mut out, &mut pos, &iat_size.to_le_bytes());
    pos = opt_start + 240;

    // Section Header 1: `.text` (40 bytes)
    write_slice(&mut out, &mut pos, b".text\0\0\0");
    write_slice(&mut out, &mut pos, &text_vsize.to_le_bytes());
    write_slice(&mut out, &mut pos, &TEXT_RVA.to_le_bytes());
    write_slice(&mut out, &mut pos, &text_raw_size.to_le_bytes());
    write_slice(&mut out, &mut pos, &text_raw_ptr.to_le_bytes());
    pos += 12;
    write_slice(&mut out, &mut pos, &0x6000_0020u32.to_le_bytes()); // CODE | EXECUTE | READ

    // Section Header 2: `.rdata` (40 bytes)
    write_slice(&mut out, &mut pos, b".rdata\0\0");
    write_slice(&mut out, &mut pos, &rdata_vsize.to_le_bytes());
    write_slice(&mut out, &mut pos, &rdata_rva.to_le_bytes());
    write_slice(&mut out, &mut pos, &rdata_raw_size.to_le_bytes());
    write_slice(&mut out, &mut pos, &rdata_raw_ptr.to_le_bytes());
    pos += 12;
    write_slice(&mut out, &mut pos, &0xC000_0040u32.to_le_bytes()); // INITIALIZED_DATA | READ | WRITE (IAT patched by loader)

    // Write `.text` and `.rdata` payloads.
    out.extend_from_slice(&text);
    out.resize((text_raw_ptr + text_raw_size) as usize, 0);
    out.extend_from_slice(&rdata);
    out.resize((rdata_raw_ptr + rdata_raw_size) as usize, 0);
    out
}

pub const PE_SUBSYSTEM_WINDOWS: u16 = 2;
pub const PE_SUBSYSTEM_CONSOLE: u16 = 3;

/// Patches the PE32+ Optional Header `Subsystem` field (`2` = GUI, `3` = Console).
pub fn patch_pe_subsystem(pe: &mut [u8], subsystem: u16) {
    if pe.len() >= 0x40 && &pe[0..2] == b"MZ" {
        let pe_off = u32::from_le_bytes([pe[0x3C], pe[0x3D], pe[0x3E], pe[0x3F]]) as usize;
        let subsys_off = pe_off + 24 + 68;
        if subsys_off + 2 <= pe.len() && &pe[pe_off..pe_off + 4] == b"PE\0\0" {
            pe[subsys_off..subsys_off + 2].copy_from_slice(&subsystem.to_le_bytes());
        }
    }
}

/// Compact function symbol entry embedded in `neort_stub` bundles for crash reporting.
pub struct StubSym<'a> {
    pub fn_off: u32,
    pub line: u32,
    pub name: &'a str,
    pub file: &'a str,
}

/// Bundles a compiled `LinkedProgram` onto a pre-built `neort_stub` executable
/// with zero external linker invocation.
pub fn emit_stub_bundle(
    prog: &LinkedProgram,
    stub_path: &std::path::Path,
    out_path: &std::path::Path,
    subsystem: u16,
    load_libs: &[String],
    syms: &[StubSym<'_>],
) -> Result<usize, String> {
    let mut out = std::fs::read(stub_path)
        .map_err(|e| format!("failed to read runtime stub `{}`: {e}", stub_path.display()))?;
    patch_pe_subsystem(&mut out, subsystem);
    let payload_off = out.len() as u64;
    let code_len = u32::try_from(prog.code.len())
        .map_err(|_| "compiled code exceeds 4 GiB".to_string())?;
    let entry_off = u32::try_from(prog.entry_offset.unwrap_or(0))
        .map_err(|_| "entry offset exceeds 4 GiB".to_string())?;
    let fn_import_count = prog.imports.iter().filter(|i| !i.is_data).count();
    let import_count = u32::try_from(fn_import_count + prog.data_got_relocs.len())
        .map_err(|_| "import count exceeds u32".to_string())?;
    let lib_count = u32::try_from(load_libs.len())
        .map_err(|_| "loaded library count exceeds u32".to_string())?;
    let sym_count = u32::try_from(syms.len())
        .map_err(|_| "symbol count exceeds u32".to_string())?;

    let mut extra_cap = prog.code.len() + 32 + syms.len() * 20;
    for lib in load_libs {
        extra_cap += 2 + lib.len();
    }
    for imp in &prog.imports {
        if !imp.is_data {
            extra_cap += 6 + imp.name.len();
        }
    }
    for rel in &prog.data_got_relocs {
        extra_cap += 6 + prog.imports[rel.import_idx].name.len();
    }
    for s in syms {
        extra_cap += s.name.len().min(u16::MAX as usize) + s.file.len().min(u16::MAX as usize);
    }
    out.reserve(extra_cap);

    out.extend_from_slice(&prog.code);
    for lib in load_libs {
        let path_bytes = lib.as_bytes();
        let path_len = u16::try_from(path_bytes.len())
            .map_err(|_| format!("loaded library path too long: `{lib}`"))?;
        out.extend_from_slice(&path_len.to_le_bytes());
        out.extend_from_slice(path_bytes);
    }
    for imp in &prog.imports {
        if imp.is_data {
            continue;
        }
        let stub_off = u32::try_from(imp.stub_offset)
            .map_err(|_| "import stub offset exceeds 4 GiB".to_string())?;
        let name_bytes = imp.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("import symbol name too long: `{}`", imp.name))?;
        out.extend_from_slice(&stub_off.to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }
    for rel in &prog.data_got_relocs {
        let site_off = u32::try_from(rel.site_offset)
            .map_err(|_| "data got reloc offset exceeds 2 GiB".to_string())?;
        if (site_off & 0x8000_0000) != 0 {
            return Err("data got reloc offset exceeds 2 GiB".to_string());
        }
        let imp = &prog.imports[rel.import_idx];
        let name_bytes = imp.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("import symbol name too long: `{}`", imp.name))?;
        out.extend_from_slice(&(site_off | 0x8000_0000).to_le_bytes());
        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);
    }
    let mut str_off = 0u32;
    for s in syms {
        let nlen = s.name.len().min(u16::MAX as usize) as u16;
        let flen = s.file.len().min(u16::MAX as usize) as u16;
        let name_off = str_off;
        str_off = str_off.wrapping_add(nlen as u32);
        let file_off = str_off;
        str_off = str_off.wrapping_add(flen as u32);
        out.extend_from_slice(&s.fn_off.to_le_bytes());
        out.extend_from_slice(&s.line.to_le_bytes());
        out.extend_from_slice(&name_off.to_le_bytes());
        out.extend_from_slice(&file_off.to_le_bytes());
        out.extend_from_slice(&nlen.to_le_bytes());
        out.extend_from_slice(&flen.to_le_bytes());
    }
    for s in syms {
        let nb = s.name.as_bytes();
        let fb = s.file.as_bytes();
        out.extend_from_slice(&nb[..nb.len().min(u16::MAX as usize)]);
        out.extend_from_slice(&fb[..fb.len().min(u16::MAX as usize)]);
    }

    out.extend_from_slice(&payload_off.to_le_bytes());
    out.extend_from_slice(&code_len.to_le_bytes());
    out.extend_from_slice(&entry_off.to_le_bytes());
    out.extend_from_slice(&import_count.to_le_bytes());
    out.extend_from_slice(&lib_count.to_le_bytes());
    out.extend_from_slice(&sym_count.to_le_bytes());
    out.extend_from_slice(b"NEO3");

    std::fs::write(out_path, &out)
        .map_err(|e| format!("error writing `{}`: {e}", out_path.display()))?;
    Ok(out.len())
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
