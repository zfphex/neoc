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
    /// AArch64 PC-relative `adrp+ldr` loading an Objective-C `SEL` pointer (`target_fn` = `DataId` of selector CStr).
    Arm64ObjcSelRef,
    /// x86-64 RIP-relative `mov reg, [rip + disp32]` loading an Objective-C `SEL` pointer.
    X86ObjcSelRef,
    /// AArch64 PC-relative `adrp+ldr` loading an Objective-C foreign `Class` pointer (`target_fn` = `DataId` of class CStr).
    Arm64ObjcClassRef,
    /// x86-64 RIP-relative `mov reg, [rip + disp32]` loading an Objective-C foreign `Class` pointer.
    X86ObjcClassRef,
    /// AArch64 PC-relative `adrp+ldr` loading an external C data symbol address from GOT (AOT) or JIT slot.
    Arm64ExternDataGot,
    /// x86-64 RIP-relative `mov reg, [rip + disp32]` loading an external C data symbol address from GOT (AOT) or JIT slot.
    X86ExternDataGot,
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
    win64_prolog_start: u32,
    win64_prolog_size: u8,
    win64_unwind_codes: Vec<u16>,
    record_lines: bool,
    line_spans: Vec<(u32, Span)>,
}

impl CodeBuf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn disable_inspect(&mut self) {
        self.inspect = None;
    }

    pub fn enable_lines(&mut self) {
        self.record_lines = true;
    }

    pub fn disable_lines(&mut self) {
        self.record_lines = false;
    }

    #[inline]
    pub fn set_win64_unwind(&mut self, prolog_start: u32, prolog_size: u8, codes: &[u16]) {
        self.win64_prolog_start = prolog_start;
        self.win64_prolog_size = prolog_size;
        self.win64_unwind_codes.clear();
        self.win64_unwind_codes.extend_from_slice(codes);
    }

    #[inline]
    pub fn win64_unwind(&self) -> (u32, u8, &[u16]) {
        (
            self.win64_prolog_start,
            self.win64_prolog_size,
            &self.win64_unwind_codes,
        )
    }

    #[inline]
    pub fn line_spans(&self) -> &[(u32, Span)] {
        &self.line_spans
    }

    pub fn clear(&mut self) {
        self.bytes.clear();
        self.labels.clear();
        self.fixups.clear();
        self.relocs.clear();
        self.win64_prolog_start = 0;
        self.win64_prolog_size = 0;
        self.win64_unwind_codes.clear();
        self.line_spans.clear();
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

    #[inline]
    pub fn reserve_bytes(&mut self, cap: usize) {
        if self.bytes.capacity() < cap {
            self.bytes.reserve(cap - self.bytes.len());
        }
    }

    /// Takes emitted bytes, relocs, and optional asm text while keeping
    /// `labels`, `fixups`, and `inspect` capacities warm on `self`.
    pub fn take_emitted(&mut self) -> CodeBuf {
        self.labels.clear();
        self.fixups.clear();
        if let Some(ins) = &mut self.inspect {
            ins.insns.clear();
            ins.cur_origin = OriginTag::UserWork;
            ins.cur_span = Span::DUMMY;
            ins.cur_ir_inst = u32::MAX;
            ins.cur_spill_slot = u16::MAX;
            ins.last_byte_off = 0;
        }
        let ps = self.win64_prolog_start;
        let psz = self.win64_prolog_size;
        self.win64_prolog_start = 0;
        self.win64_prolog_size = 0;
        CodeBuf {
            bytes: std::mem::take(&mut self.bytes),
            labels: Vec::new(),
            fixups: Vec::new(),
            relocs: std::mem::take(&mut self.relocs),
            asm: self.asm.as_mut().map(std::mem::take),
            inspect: None,
            win64_prolog_start: ps,
            win64_prolog_size: psz,
            win64_unwind_codes: std::mem::take(&mut self.win64_unwind_codes),
            record_lines: self.record_lines,
            line_spans: std::mem::take(&mut self.line_spans),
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
        self.inspect.is_some() || self.record_lines
    }

    #[inline]
    pub fn set_inspect_ctx(&mut self, ir_inst: u32, span: Span, origin: OriginTag) {
        if let Some(ins) = &mut self.inspect {
            ins.cur_ir_inst = ir_inst;
            ins.cur_span = span;
            ins.cur_origin = origin;
            ins.cur_spill_slot = u16::MAX;
        }
        if self.record_lines && span != Span::DUMMY {
            let off = self.bytes.len() as u32;
            let record = match self.line_spans.last() {
                Some(&(last_off, last_sp)) => {
                    last_sp.file != span.file || last_sp.start != span.start || last_off == off
                }
                None => true,
            };
            if record {
                if let Some(last) = self.line_spans.last_mut() {
                    if last.0 == off {
                        last.1 = span;
                        return;
                    }
                }
                self.line_spans.push((off, span));
            }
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

use rustc_hash::FxHashMap;
use crate::config::TargetArch;

/// Target dynamic library class for an AOT imported symbol.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub enum ImportLib {
    /// OS system library (`/usr/lib/libSystem.B.dylib` on macOS, `KERNEL32.dll` on Windows, `libc.so.6` on Linux).
    System,
    /// Neolang runtime & `minwin` host library (`libneoc.dylib` on macOS, `neoc.dll` on Windows, `libneoc.so` on Linux).
    Runtime,
    /// Explicit `@link("target")` library/framework/DLL.
    Named(String),
}

/// One external symbol imported via GOT/IAT stub in an AOT linked image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ImportEntry {
    pub name: String,
    pub lib: ImportLib,
    /// Offset of the generated GOT/IAT jump stub inside `LinkedProgram::code`.
    pub stub_offset: usize,
}

/// Source-line mapping entry for DWARF v4 `.debug_line` emission and profiler line attribution.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LineEntry {
    pub pc_offset: usize,
    pub line: u32,
    pub col: u32,
    pub file_idx: u32,
}

/// Compact Win64 x64 `.pdata` / `UNWIND_INFO` descriptor for one linked function or thunk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Win64FnUnwind {
    pub begin_off: u32,
    pub end_off: u32,
    pub prolog_size: u8,
    pub codes_start: u32,
    pub codes_len: u16,
}

#[derive(Debug)]
pub struct LinkedProgram {
    pub arch: TargetArch,
    pub code: Vec<u8>,
    pub fn_offsets: Vec<usize>,
    pub fn_sizes: Vec<u32>,
    pub entry_offset: Option<usize>,
    pub imports: Vec<ImportEntry>,
    pub fn_symbols: Vec<(String, usize)>,
    pub line_entries: Vec<LineEntry>,
    pub raw_line_spans: Vec<(usize, Span)>,
    pub win64_unwinds: Vec<Win64FnUnwind>,
    pub win64_unwind_codes: Vec<u16>,
    pub source_files: Vec<String>,
    /// Foreign libraries/frameworks requested via `@link("target"[, weak])` (`ffi.link`).
    pub link_libs: Vec<(String, bool)>,
    /// Objective-C selector strings (`@sel("...")`) for Mach-O `__TEXT,__objc_methname` & `__DATA,__objc_selrefs`.
    pub objc_selectors: Vec<String>,
    /// Objective-C foreign classes `(name, optional @link target)` for Mach-O `__DATA,__objc_classrefs`.
    pub objc_classes: Vec<(String, Option<String>)>,
    /// AOT code patch sites `(site_offset, selector_name)` loading from `__DATA,__objc_selrefs`.
    pub objc_selref_patches: Vec<(usize, String)>,
    /// AOT code patch sites `(site_offset, class_name)` loading from `__DATA,__objc_classrefs`.
    pub objc_classref_patches: Vec<(usize, String)>,
    /// AOT code patch sites `(site_offset, c_symbol_name)` loading external C data symbol addresses from GOT/IAT.
    pub extern_data_patches: Vec<(usize, String)>,
}

/// Pre-resolved JIT Objective-C selector, foreign class, and external C data pointer slots.
struct JitObjcSlots {
    sel: rustc_hash::FxHashMap<String, usize>,
    cls: rustc_hash::FxHashMap<String, usize>,
    ext_data: rustc_hash::FxHashMap<String, usize>,
    writes: Vec<(usize, u64)>,
}

impl JitObjcSlots {
    fn new() -> Self {
        Self {
            sel: rustc_hash::FxHashMap::default(),
            cls: rustc_hash::FxHashMap::default(),
            ext_data: rustc_hash::FxHashMap::default(),
            writes: Vec::new(),
        }
    }

    fn record_reloc(
        &mut self,
        kind: RelocKind,
        target_id: u32,
        inline_rodata: &[Vec<u8>],
        chunk_rodata: &[Vec<u8>],
        cursor: &mut usize,
    ) {
        let mode: u8 = match kind {
            RelocKind::Arm64ObjcSelRef | RelocKind::X86ObjcSelRef => 0,
            RelocKind::Arm64ObjcClassRef | RelocKind::X86ObjcClassRef => 1,
            RelocKind::Arm64ExternDataGot | RelocKind::X86ExternDataGot => 2,
            _ => return,
        };
        let inline_len = inline_rodata.len() as u32;
        let blob = if target_id < inline_len {
            inline_rodata.get(target_id as usize)
        } else {
            chunk_rodata.get((target_id - inline_len) as usize)
        };
        if let Some(blob) = blob {
            let s = cstr_bytes_as_str(blob);
            let map = match mode {
                0 => &mut self.sel,
                1 => &mut self.cls,
                _ => &mut self.ext_data,
            };
            if !map.contains_key(s.as_ref()) {
                *cursor = (*cursor + 7) & !7;
                let off = *cursor;
                let val = match mode {
                    0 => resolve_jit_objc_ref(&s, false) as u64,
                    1 => resolve_jit_objc_ref(&s, true) as u64,
                    _ => crate::runtime::resolve_extern_symbol(&s).unwrap_or(0) as u64,
                };
                *cursor += 8;
                self.writes.push((off, val));
                map.insert(s.into_owned(), off);
            }
        }
    }

    fn append_to_vec(&self, code: &mut Vec<u8>) {
        for &(off, val) in &self.writes {
            if code.len() < off {
                code.resize(off, 0);
            }
            code.extend_from_slice(&val.to_le_bytes());
        }
    }

    fn lookup(&self, name: &str, is_cls: bool) -> usize {
        if is_cls { self.cls[name] } else { self.sel[name] }
    }

    fn lookup_ext_data(&self, name: &str) -> usize {
        self.ext_data[name]
    }
}

fn emit_aot_stub(arch: TargetArch, code: &mut Vec<u8>) -> usize {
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
}

#[inline]
fn cstr_bytes_as_str(blob: &[u8]) -> std::borrow::Cow<'_, str> {
    let end = blob.iter().position(|&b| b == 0).unwrap_or(blob.len());
    String::from_utf8_lossy(&blob[..end])
}

fn resolve_jit_objc_ref(name: &str, is_class: bool) -> usize {
    let mut buf = Vec::with_capacity(name.len() + 1);
    buf.extend_from_slice(name.as_bytes());
    buf.push(0);
    if is_class {
        neort::rt_objc_class(buf.as_ptr() as *const i8) as usize
    } else {
        neort::rt_objc_sel(buf.as_ptr() as *const i8) as usize
    }
}

#[inline]
fn is_neort_symbol_prefix(sym: &str) -> bool {
    sym.starts_with("rt_")
        || sym.starts_with("neolang_")
        || sym.starts_with("neoaudio_")
        || sym.starts_with("neort_")
}

fn classify_import_lib(sym: &str) -> ImportLib {
    if is_neort_symbol_prefix(sym) {
        ImportLib::Runtime
    } else if sym.starts_with("objc_") {
        ImportLib::Named("libobjc.A.dylib".to_string())
    } else {
        ImportLib::System
    }
}

fn patch_reloc(
    buf: &mut [u8],
    buf_off: usize,
    site_addr: usize,
    target_addr: usize,
    kind: RelocKind,
) -> Result<(), String> {
    match kind {
        RelocKind::X86Rel32
        | RelocKind::X86RuntimeRel32
        | RelocKind::X86DataRipRel32
        | RelocKind::X86FnRipRel32
        | RelocKind::X86ObjcSelRef
        | RelocKind::X86ObjcClassRef
        | RelocKind::X86ExternDataGot => {
            let delta = (target_addr as i64) - (site_addr as i64 + 4);
            let disp = i32::try_from(delta)
                .map_err(|_| format!("x86_64 rel32 overflow: {delta}"))?;
            buf[buf_off..buf_off + 4].copy_from_slice(&disp.to_le_bytes());
            Ok(())
        }
        RelocKind::Arm64Branch26 | RelocKind::Arm64RuntimeBranch26 => {
            let delta = (target_addr as i64) - (site_addr as i64);
            if delta & 3 != 0 {
                return Err(format!("aarch64 branch reloc unaligned: {delta}"));
            }
            let imm26 = delta >> 2;
            if !(-(1 << 25)..(1 << 25)).contains(&imm26) {
                return Err(format!("aarch64 branch reloc out of range: {delta}"));
            }
            let mut inst = u32::from_le_bytes(buf[buf_off..buf_off + 4].try_into().unwrap());
            inst = (inst & !0x03FF_FFFF) | ((imm26 as u32) & 0x03FF_FFFF);
            buf[buf_off..buf_off + 4].copy_from_slice(&inst.to_le_bytes());
            Ok(())
        }
        RelocKind::Arm64DataAdr | RelocKind::Arm64FnAdr => {
            patch_arm64_adrp_pair(&mut buf[buf_off..buf_off + 8], site_addr, target_addr, 0)
        }
        RelocKind::Arm64ObjcSelRef
        | RelocKind::Arm64ObjcClassRef
        | RelocKind::Arm64ExternDataGot => {
            patch_arm64_adrp_pair(&mut buf[buf_off..buf_off + 8], site_addr, target_addr, 3)
        }
    }
}

/// Patch an 8-byte AArch64 `adrp rd, #0; (add|ldr) rd, [rd, #0]` pair at `site` (±4 GiB).
/// `imm_shift` is `0` for byte-granular `add` and `3` for 8-byte-aligned `ldr`.
fn patch_arm64_adrp_pair(
    pair: &mut [u8],
    site: usize,
    target: usize,
    imm_shift: u32,
) -> Result<(), String> {
    if imm_shift > 0 && (target & ((1usize << imm_shift) - 1)) != 0 {
        return Err(format!("aarch64 adrp+ldr target not aligned: {target:#x}"));
    }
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

    let imm12 = ((target & 0xFFF) >> imm_shift) as u32;
    let mut op2 = u32::from_le_bytes(pair[4..8].try_into().unwrap());
    op2 = (op2 & !(0xFFF << 10)) | (imm12 << 10);
    pair[4..8].copy_from_slice(&op2.to_le_bytes());
    Ok(())
}

/// Patches AOT GOT jump stubs in `.text` (Mach-O and ELF) to jump through `got_vaddr_base + idx * 8`.
fn patch_got_jump_stubs(
    arch: TargetArch,
    text_slice: &mut [u8],
    text_vaddr: u64,
    got_vaddr_base: u64,
    imports: &[ImportEntry],
) {
    for (idx, imp) in imports.iter().enumerate() {
        let stub_off = imp.stub_offset;
        if stub_off == usize::MAX {
            continue;
        }
        let stub_vaddr = text_vaddr + stub_off as u64;
        let got_vaddr = got_vaddr_base + (idx as u64) * 8;
        match arch {
            TargetArch::AArch64 => {
                let page_delta = ((got_vaddr >> 12) as i64) - ((stub_vaddr >> 12) as i64);
                let u = page_delta as u32;
                let immlo = u & 0x3;
                let immhi = (u >> 2) & 0x7_FFFF;
                let adrp = 0x9000_0010u32 | (immlo << 29) | (immhi << 5);
                let imm12 = ((got_vaddr & 0xFFF) >> 3) as u32;
                let ldr = 0xF940_0210u32 | (imm12 << 10);
                let br = 0xD61F_0200u32;
                text_slice[stub_off..stub_off + 4].copy_from_slice(&adrp.to_le_bytes());
                text_slice[stub_off + 4..stub_off + 8].copy_from_slice(&ldr.to_le_bytes());
                text_slice[stub_off + 8..stub_off + 12].copy_from_slice(&br.to_le_bytes());
            }
            TargetArch::X86_64 => {
                let disp = (got_vaddr as i64 - (stub_vaddr as i64 + 6)) as i32;
                text_slice[stub_off] = 0xFF;
                text_slice[stub_off + 1] = 0x25;
                text_slice[stub_off + 2..stub_off + 6].copy_from_slice(&disp.to_le_bytes());
            }
        }
    }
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
        fn LoadLibraryExA(
            name: *const u8,
            file: *mut core::ffi::c_void,
            flags: u32,
        ) -> *mut core::ffi::c_void;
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
        fn RtlAddFunctionTable(
            function_table: *mut RuntimeFunction,
            entry_count: u32,
            base_address: u64,
        ) -> u8;
        fn RtlDeleteFunctionTable(function_table: *mut RuntimeFunction) -> u8;
        #[cfg(target_arch = "x86_64")]
        fn RtlLookupFunctionEntry(
            control_pc: u64,
            image_base: *mut u64,
            history_table: *mut core::ffi::c_void,
        ) -> *const RuntimeFunction;
        #[cfg(target_arch = "x86_64")]
        fn RtlVirtualUnwind(
            handler_type: u32,
            image_base: u64,
            control_pc: u64,
            function_entry: *const RuntimeFunction,
            context_record: *mut Win64Context,
            handler_data: *mut *mut core::ffi::c_void,
            establisher_frame: *mut u64,
            context_pointers: *mut core::ffi::c_void,
        ) -> *mut core::ffi::c_void;
    }

    #[cfg(windows)]
    #[repr(C)]
    #[derive(Clone, Copy)]
    pub(super) struct RuntimeFunction {
        begin_address: u32,
        end_address: u32,
        unwind_data: u32,
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    #[repr(C, align(16))]
    #[derive(Clone, Copy)]
    struct Win64Context {
        p_home: [u64; 6],
        context_flags: u32,
        mx_csr: u32,
        seg_cs: u16,
        seg_ds: u16,
        seg_es: u16,
        seg_fs: u16,
        seg_gs: u16,
        seg_ss: u16,
        eflags: u32,
        dr: [u64; 6],
        rax: u64,
        rcx: u64,
        rdx: u64,
        rbx: u64,
        rsp: u64,
        rbp: u64,
        rsi: u64,
        rdi: u64,
        r8: u64,
        r9: u64,
        r10: u64,
        r11: u64,
        r12: u64,
        r13: u64,
        r14: u64,
        r15: u64,
        rip: u64,
        flt_save: [u8; 512],
        vector_register: [u8; 416],
        vector_control: u64,
        debug_control: u64,
        last_branch_to_rip: u64,
        last_branch_from_rip: u64,
        last_exception_to_rip: u64,
        last_exception_from_rip: u64,
    }

    #[cfg(all(windows, target_arch = "x86_64"))]
    const _: () = assert!(core::mem::size_of::<Win64Context>() == 1232);
    #[cfg(all(windows, target_arch = "x86_64"))]
    const _: () = assert!(core::mem::offset_of!(Win64Context, rsp) == 0x98);
    #[cfg(all(windows, target_arch = "x86_64"))]
    const _: () = assert!(core::mem::offset_of!(Win64Context, rbp) == 0xA0);
    #[cfg(all(windows, target_arch = "x86_64"))]
    const _: () = assert!(core::mem::offset_of!(Win64Context, rip) == 0xF8);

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

    unsafe fn alloc_jit_mem(cap: usize) -> Result<*mut u8, String> {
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
        Ok(ptr)
    }

    unsafe fn protect_jit_mem(
        ptr: *mut u8,
        cap: usize,
        code_len: usize,
        #[allow(unused_variables)] flush_macos: bool,
    ) -> Result<(), String> {
        #[cfg(target_os = "macos")]
        if flush_macos {
            unsafe {
                pthread_jit_write_protect_np(1);
                sys_icache_invalidate(ptr, code_len);
            }
        }
        #[cfg(all(unix, not(target_os = "macos")))]
        {
            if unsafe { mprotect(ptr, cap, PROT_READ | PROT_EXEC) } != 0 {
                return Err("mprotect RX failed for JIT memory".into());
            }
            #[cfg(target_arch = "aarch64")]
            unsafe {
                unsafe extern "C" {
                    fn __clear_cache(start: *mut u8, end: *mut u8);
                }
                __clear_cache(ptr, ptr.add(code_len));
            }
        }
        #[cfg(windows)]
        unsafe {
            let mut old_prot = 0u32;
            if VirtualProtect(ptr, cap, PAGE_EXECUTE_READ, &mut old_prot) == 0 {
                return Err("VirtualProtect RX failed for JIT memory".into());
            }
            FlushInstructionCache(GetCurrentProcess(), ptr, code_len);
        }
        let _ = (ptr, cap, code_len);
        Ok(())
    }

    unsafe fn free_jit_mem(ptr: *mut u8, cap: usize) {
        #[cfg(unix)]
        unsafe {
            munmap(ptr, cap);
        }
        #[cfg(windows)]
        unsafe {
            let _ = cap;
            VirtualFree(ptr, 0, MEM_RELEASE);
        }
    }

    /// Owns an executable JIT memory region and unmaps it cleanly on drop.
    pub struct JitMemory {
        ptr: *mut u8,
        #[allow(dead_code)]
        cap: usize,
        pub code_len: usize,
        #[cfg(windows)]
        unwind_table: *mut RuntimeFunction,
    }

    // SAFETY: JitMemory is immutable RX code once constructed.
    unsafe impl Send for JitMemory {}
    unsafe impl Sync for JitMemory {}

    impl JitMemory {
        pub fn from_code(code: &[u8]) -> Result<Self, String> {
            Self::from_code_and_unwinds(code, &[], &[])
        }

        pub fn from_linked(prog: &super::LinkedProgram) -> Result<Self, String> {
            Self::from_code_and_unwinds(&prog.code, &prog.win64_unwinds, &prog.win64_unwind_codes)
        }

        fn from_code_and_unwinds(
            code: &[u8],
            win64_unwinds: &[super::Win64FnUnwind],
            win64_codes: &[u16],
        ) -> Result<Self, String> {
            let page = 16384usize;
            #[cfg(all(windows, target_arch = "x86_64"))]
            let (total_bytes, rt_off, uw_count) = if !win64_unwinds.is_empty() {
                let table_off = (code.len() + 15) & !15;
                let rt_bytes = win64_unwinds.len() * core::mem::size_of::<RuntimeFunction>();
                let mut info_bytes = 0usize;
                for u in win64_unwinds {
                    let padded_codes = ((u.codes_len as usize) + 1) & !1;
                    info_bytes += 4 + padded_codes * 2;
                }
                (table_off + rt_bytes + info_bytes, table_off, win64_unwinds.len())
            } else {
                (code.len(), 0, 0)
            };
            #[cfg(not(all(windows, target_arch = "x86_64")))]
            let (total_bytes, _rt_off, _uw_count) = {
                let _ = (win64_unwinds, win64_codes);
                (code.len(), 0usize, 0usize)
            };
            let cap = total_bytes
                .max(1)
                .checked_next_multiple_of(page)
                .ok_or_else(|| "JIT code size overflow".to_string())?;
            let ptr = unsafe { alloc_jit_mem(cap)? };
            #[cfg(windows)]
            let mut unwind_table: *mut RuntimeFunction = ptr::null_mut();
            unsafe {
                #[cfg(target_os = "macos")]
                pthread_jit_write_protect_np(0);
                ptr::copy_nonoverlapping(code.as_ptr(), ptr, code.len());
                #[cfg(all(windows, target_arch = "x86_64"))]
                if uw_count > 0 {
                    // Win64 `RtlAddFunctionTable` requires entries sorted by `begin_address`.
                    let already_sorted = win64_unwinds
                        .windows(2)
                        .all(|w| w[0].begin_off <= w[1].begin_off);
                    let sorted_owned: Vec<super::Win64FnUnwind>;
                    let entries: &[super::Win64FnUnwind] = if already_sorted {
                        win64_unwinds
                    } else {
                        sorted_owned = {
                            let mut v = win64_unwinds.to_vec();
                            v.sort_unstable_by_key(|u| u.begin_off);
                            v
                        };
                        &sorted_owned
                    };
                    let rt_ptr = ptr.add(rt_off) as *mut RuntimeFunction;
                    let mut info_cur = rt_off + uw_count * core::mem::size_of::<RuntimeFunction>();
                    for (idx, u) in entries.iter().enumerate() {
                        let rf = RuntimeFunction {
                            begin_address: u.begin_off,
                            end_address: u.end_off,
                            unwind_data: info_cur as u32,
                        };
                        ptr::write(rt_ptr.add(idx), rf);
                        let dst = ptr.add(info_cur);
                        *dst = 1; // Version = 1, Flags = 0
                        *dst.add(1) = u.prolog_size;
                        *dst.add(2) = u.codes_len as u8;
                        *dst.add(3) = 0; // FrameRegister = 0, FrameOffset = 0
                        let cs = u.codes_start as usize;
                        let cl = u.codes_len as usize;
                        for (ci, &w) in win64_codes[cs..cs + cl].iter().enumerate() {
                            let bytes = w.to_le_bytes();
                            *dst.add(4 + ci * 2) = bytes[0];
                            *dst.add(4 + ci * 2 + 1) = bytes[1];
                        }
                        if (cl & 1) != 0 {
                            *dst.add(4 + cl * 2) = 0;
                            *dst.add(4 + cl * 2 + 1) = 0;
                        }
                        let padded_codes = (cl + 1) & !1;
                        info_cur += 4 + padded_codes * 2;
                    }
                    unwind_table = rt_ptr;
                }
                if let Err(e) = protect_jit_mem(ptr, cap, code.len(), true) {
                    free_jit_mem(ptr, cap);
                    return Err(e);
                }
                #[cfg(all(windows, target_arch = "x86_64"))]
                if !unwind_table.is_null() {
                    if RtlAddFunctionTable(unwind_table, uw_count as u32, ptr as u64) == 0 {
                        unwind_table = ptr::null_mut();
                    }
                }
            }
            Ok(Self {
                ptr,
                cap,
                code_len: code.len(),
                #[cfg(windows)]
                unwind_table,
            })
        }

        /// Links worker code chunks DIRECTLY into executable JIT memory in a single
        /// pass (eliminating the intermediate 21+ MB `Vec<u8>` allocation and double-copy!).
        pub fn link_worker_chunks(
            arch: crate::config::TargetArch,
            chunks: &[super::WorkerCodeChunk],
            inline_rodata: &[Vec<u8>],
            num_fns: usize,
            entry_fn: Option<usize>,
        ) -> Result<(Self, Option<usize>), String> {
            let inline_ro_len = inline_rodata.len() as u32;
            let mut chunk_bases = Vec::with_capacity(chunks.len());
            let mut data_base_indices = Vec::with_capacity(chunks.len());
            let mut fn_offsets = vec![0usize; num_fns];
            let mut cursor = 0usize;
            let mut data_cursor = inline_ro_len;
            for c in chunks {
                cursor = (cursor + 15) & !15;
                chunk_bases.push(cursor);
                data_base_indices.push(data_cursor);
                data_cursor += c.rodata.len() as u32;
                for e in &c.fn_entries {
                    fn_offsets[e.fn_id] = cursor + e.code_start as usize;
                }
                cursor += c.code.len();
            }
            let code_end = cursor;
            let mut data_offsets = Vec::new();
            for blob in inline_rodata {
                cursor = (cursor + 7) & !7;
                data_offsets.push(cursor);
                cursor += blob.len();
            }
            for c in chunks {
                for blob in &c.rodata {
                    cursor = (cursor + 7) & !7;
                    data_offsets.push(cursor);
                    cursor += blob.len();
                }
            }
            // Pre-allocate link-time-resolved Objective-C selector & class pointer slots.
            let mut jit_objc = super::JitObjcSlots::new();
            for c in chunks {
                for &(_, target_id, kind) in &c.relocs {
                    jit_objc.record_reloc(kind, target_id, inline_rodata, &c.rodata, &mut cursor);
                }
            }
            let objc_slot_writes = jit_objc.writes.as_slice();
            let total_len = cursor;
            let page = 16384usize;
            let cap = total_len.max(1).div_ceil(page) * page;
            let ptr = unsafe { alloc_jit_mem(cap)? };

            let copy_and_patch_chunk = |chunk_slice: &mut [u8],
                                        base: usize,
                                        data_base_idx: u32,
                                        c: &super::WorkerCodeChunk,
                                        fn_offsets: &[usize],
                                        data_offsets: &[usize]|
             -> Result<(), String> {
                chunk_slice[..c.code.len()].copy_from_slice(&c.code);
                super::fill_nop_padding(arch, &mut chunk_slice[c.code.len()..]);
                for &(site_local, target_id, kind) in &c.relocs {
                    let Some(target) = super::resolve_jit_reloc_target(
                        kind,
                        target_id,
                        inline_ro_len,
                        data_base_idx,
                        inline_rodata,
                        c,
                        fn_offsets,
                        data_offsets,
                        &jit_objc,
                        |ti| base + c.thunk_entries[ti].code_start as usize,
                    )?
                    else {
                        continue;
                    };
                    super::patch_reloc(chunk_slice, site_local, base + site_local, target, kind)?;
                }
                Ok(())
            };

            let patch_result: Result<(), String> = unsafe {
                let out = std::slice::from_raw_parts_mut(ptr, total_len);
                let (code_out, data_out) = out.split_at_mut(code_end);
                let mut err: Option<String> = None;
                let parallel = chunks.len() > 1 && total_len >= 256 * 1024;

                if parallel {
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
                    if !data_offsets.is_empty() || !objc_slot_writes.is_empty() {
                        #[cfg(target_os = "macos")]
                        pthread_jit_write_protect_np(0);
                        let mut di = 0usize;
                        for blob in inline_rodata {
                            let off = data_offsets[di] - code_end;
                            data_out[off..off + blob.len()].copy_from_slice(blob);
                            di += 1;
                        }
                        for c in chunks {
                            for blob in &c.rodata {
                                let off = data_offsets[di] - code_end;
                                data_out[off..off + blob.len()].copy_from_slice(blob);
                                di += 1;
                            }
                        }
                        for &(slot_off, val) in objc_slot_writes {
                            let off = slot_off - code_end;
                            data_out[off..off + 8].copy_from_slice(&val.to_le_bytes());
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
                    for blob in inline_rodata {
                        let off = data_offsets[di] - code_end;
                        data_out[off..off + blob.len()].copy_from_slice(blob);
                        di += 1;
                    }
                    for c in chunks {
                        for blob in &c.rodata {
                            let off = data_offsets[di] - code_end;
                            data_out[off..off + blob.len()].copy_from_slice(blob);
                            di += 1;
                        }
                    }
                    for &(slot_off, val) in objc_slot_writes {
                        let off = slot_off - code_end;
                        data_out[off..off + 8].copy_from_slice(&val.to_le_bytes());
                    }
                }
                if err.is_none() {
                    if let Err(e) = protect_jit_mem(ptr, cap, total_len, !parallel) {
                        err = Some(e);
                    }
                } else if !parallel {
                    #[cfg(target_os = "macos")]
                    pthread_jit_write_protect_np(1);
                }
                match err {
                    Some(e) => Err(e),
                    None => Ok(()),
                }
            };

            if let Err(e) = patch_result {
                unsafe { free_jit_mem(ptr, cap) };
                return Err(e);
            }

            let entry_offset = entry_fn.and_then(|id| fn_offsets.get(id).copied());
            Ok((
                Self {
                    ptr,
                    cap,
                    code_len: total_len,
                    #[cfg(windows)]
                    unwind_table: ptr::null_mut(),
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
    const CRASH_SLOTS: usize = 16;
    // Bit 0 (1): owned/init/draining; bit 1 (2): live; bits 2..31: active reader count (step 4).
    const SLOT_FREE: u32 = 0;
    const SLOT_OWNED: u32 = 1;
    const SLOT_LIVE: u32 = 2;
    const SLOT_READER: u32 = 4;

    struct CrashSlot {
        state: std::sync::atomic::AtomicU32,
        ctx: core::cell::UnsafeCell<CrashCtx>,
    }

    // SAFETY: `ctx` is only written while `state == SLOT_OWNED` (exclusively owned, 0 readers)
    // and only read while a crash-handler reader holds a reader count (`state >= SLOT_READER`).
    unsafe impl Sync for CrashSlot {}

    impl CrashSlot {
        const fn new() -> Self {
            Self {
                state: std::sync::atomic::AtomicU32::new(SLOT_FREE),
                ctx: core::cell::UnsafeCell::new(CrashCtx::EMPTY),
            }
        }
    }

    static GLOBAL_CRASH_SLOTS: [CrashSlot; CRASH_SLOTS] = [const { CrashSlot::new() }; CRASH_SLOTS];
    static GLOBAL_CRASH_SLOT: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(usize::MAX);
    static CRASH_HANDLER_INSTALLED: std::sync::atomic::AtomicBool =
        std::sync::atomic::AtomicBool::new(false);

    const FREED_JIT_SLOTS: usize = 16;

    struct FreedJitSlot {
        base: std::sync::atomic::AtomicUsize,
        len: std::sync::atomic::AtomicUsize,
        epoch: std::sync::atomic::AtomicU32,
    }

    impl FreedJitSlot {
        const fn new() -> Self {
            Self {
                base: std::sync::atomic::AtomicUsize::new(0),
                len: std::sync::atomic::AtomicUsize::new(0),
                epoch: std::sync::atomic::AtomicU32::new(0),
            }
        }
    }

    static FREED_JIT_SLOTS_BUF: [FreedJitSlot; FREED_JIT_SLOTS] =
        [const { FreedJitSlot::new() }; FREED_JIT_SLOTS];
    static FREED_JIT_NEXT: std::sync::atomic::AtomicUsize =
        std::sync::atomic::AtomicUsize::new(0);

    fn record_freed_jit(base: usize, len: usize) {
        if base == 0 || len == 0 {
            return;
        }
        let idx = FREED_JIT_NEXT.fetch_add(1, std::sync::atomic::Ordering::AcqRel);
        let slot = &FREED_JIT_SLOTS_BUF[idx % FREED_JIT_SLOTS];
        slot.len.store(0, std::sync::atomic::Ordering::Release);
        slot.base.store(base, std::sync::atomic::Ordering::Relaxed);
        slot.epoch
            .store((idx + 1) as u32, std::sync::atomic::Ordering::Relaxed);
        slot.len.store(len, std::sync::atomic::Ordering::Release);
    }

    fn lookup_freed_jit(addr: usize) -> Option<(u32, usize)> {
        let mut best: Option<(u32, usize)> = None;
        let mut i = 0;
        while i < FREED_JIT_SLOTS {
            let slot = &FREED_JIT_SLOTS_BUF[i];
            let len = slot.len.load(std::sync::atomic::Ordering::Acquire);
            if len > 0 {
                let base = slot.base.load(std::sync::atomic::Ordering::Relaxed);
                let epoch = slot.epoch.load(std::sync::atomic::Ordering::Relaxed);
                if addr >= base && addr < base.saturating_add(len) {
                    if best.is_none_or(|(be, _)| epoch > be) {
                        best = Some((epoch, addr - base));
                    }
                }
            }
            i += 1;
        }
        best
    }

    #[allow(dead_code)]
    struct ActiveCrashCtx {
        ctx: CrashCtx,
        slot: usize,
    }

    impl Drop for ActiveCrashCtx {
        fn drop(&mut self) {
            if self.slot < CRASH_SLOTS {
                GLOBAL_CRASH_SLOTS[self.slot]
                    .state
                    .fetch_sub(SLOT_READER, std::sync::atomic::Ordering::Release);
            }
        }
    }

    #[allow(dead_code)]
    #[inline]
    fn acquire_active_crash_ctx() -> ActiveCrashCtx {
        let local = ACTIVE_CRASH_CTX.with(|cell| cell.get());
        if local.trampoline.is_some() {
            return ActiveCrashCtx {
                ctx: local,
                slot: usize::MAX,
            };
        }
        let hint = GLOBAL_CRASH_SLOT.load(std::sync::atomic::Ordering::Acquire);
        let mut attempt = 0usize;
        while attempt <= CRASH_SLOTS {
            let idx = if attempt == 0 {
                if hint < CRASH_SLOTS {
                    hint
                } else {
                    attempt += 1;
                    continue;
                }
            } else {
                let i = attempt - 1;
                if i == hint {
                    attempt += 1;
                    continue;
                }
                i
            };
            let slot = &GLOBAL_CRASH_SLOTS[idx];
            let mut st = slot.state.load(std::sync::atomic::Ordering::Acquire);
            while (st & SLOT_LIVE) != 0 && st < u32::MAX - SLOT_READER {
                match slot.state.compare_exchange_weak(
                    st,
                    st + SLOT_READER,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                ) {
                    Ok(_) => {
                        let ctx = unsafe { *slot.ctx.get() };
                        return ActiveCrashCtx { ctx, slot: idx };
                    }
                    Err(next) => st = next,
                }
            }
            attempt += 1;
        }
        ActiveCrashCtx {
            ctx: CrashCtx::EMPTY,
            slot: usize::MAX,
        }
    }

    /// RAII guard that registers a JIT image with the OS crash handler on the current
    /// thread (plus process-global fallback for `@offthread` and `spawn` worker threads)
    /// and restores the previous context on drop.
    pub struct CrashGuard<'a> {
        prev: CrashCtx,
        slot: usize,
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
            let mut slot = usize::MAX;
            let mut i = 0;
            while i < CRASH_SLOTS {
                if GLOBAL_CRASH_SLOTS[i]
                    .state
                    .compare_exchange(
                        SLOT_FREE,
                        SLOT_OWNED,
                        std::sync::atomic::Ordering::AcqRel,
                        std::sync::atomic::Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    unsafe { *GLOBAL_CRASH_SLOTS[i].ctx.get() = cur };
                    GLOBAL_CRASH_SLOTS[i]
                        .state
                        .store(SLOT_LIVE, std::sync::atomic::Ordering::Release);
                    slot = i;
                    break;
                }
                i += 1;
            }
            if slot < CRASH_SLOTS {
                GLOBAL_CRASH_SLOT.store(slot, std::sync::atomic::Ordering::Release);
            }
            Self {
                prev,
                slot,
                _borrow: core::marker::PhantomData,
            }
        }
    }

    impl Drop for CrashGuard<'_> {
        fn drop(&mut self) {
            ACTIVE_CRASH_CTX.with(|c| c.set(self.prev));
            if self.slot < CRASH_SLOTS {
                let slot = &GLOBAL_CRASH_SLOTS[self.slot];
                // Atomically transition LIVE -> OWNED/DRAINING (bit 1 -> bit 0) while preserving
                // active reader count in upper bits; blocks new readers and slot reclamation.
                slot.state
                    .fetch_xor(SLOT_LIVE | SLOT_OWNED, std::sync::atomic::Ordering::AcqRel);
                if GLOBAL_CRASH_SLOT
                    .compare_exchange(
                        self.slot,
                        usize::MAX,
                        std::sync::atomic::Ordering::AcqRel,
                        std::sync::atomic::Ordering::Relaxed,
                    )
                    .is_ok()
                {
                    let mut i = 0;
                    while i < CRASH_SLOTS {
                        if i != self.slot
                            && (GLOBAL_CRASH_SLOTS[i]
                                .state
                                .load(std::sync::atomic::Ordering::Acquire)
                                & SLOT_LIVE)
                                != 0
                        {
                            let _ = GLOBAL_CRASH_SLOT.compare_exchange(
                                usize::MAX,
                                i,
                                std::sync::atomic::Ordering::AcqRel,
                                std::sync::atomic::Ordering::Relaxed,
                            );
                            break;
                        }
                        i += 1;
                    }
                }
                // Wait until all active crash-handler readers finish reading `ctx`
                // before returning (ending `'a`) and freeing the slot.
                while slot.state.load(std::sync::atomic::Ordering::Acquire) != SLOT_OWNED {
                    core::hint::spin_loop();
                }
                slot.state
                    .store(SLOT_FREE, std::sync::atomic::Ordering::Release);
            }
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
            if let Some((epoch, off)) = lookup_freed_jit(pc) {
                push_bytes(buf, &mut pos, b" (freed JIT image #");
                push_dec(buf, &mut pos, epoch);
                push_bytes(buf, &mut pos, b" +0x");
                push_hex(buf, &mut pos, off as u64);
                push_bytes(buf, &mut pos, b")");
            } else {
                push_bytes(buf, &mut pos, b" (outside JIT image)");
            }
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
        let active = acquire_active_crash_ctx();
        let c = active.ctx;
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

        // Dynamically load dbghelp.dll from System32 only on crash so normal runs pay zero cost.
        let proc_h = unsafe { GetCurrentProcess() };
        const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
        let dbghelp = unsafe {
            LoadLibraryExA(
                b"dbghelp.dll\0".as_ptr(),
                ptr::null_mut(),
                LOAD_LIBRARY_SEARCH_SYSTEM32,
            )
        };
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

        // Build final address list: faulting PC first, then stack callers after it.
        // On Win64 x86_64, unwind directly from the exception CONTEXT so execute AVs
        // (e.g. jumping to a freed JIT callback) still recover the caller chain via [RSP].
        let mut addrs = [0usize; 33];
        let mut n_addrs = 0usize;
        addrs[n_addrs] = rec.address;
        n_addrs += 1;

        #[cfg(target_arch = "x86_64")]
        let ctx_unwound = if !unsafe { (*ep).context }.is_null() {
            let mut ctx: Win64Context = unsafe { ptr::read_unaligned((*ep).context as *const Win64Context) };
            let mut step = 0usize;
            while step < 32 && n_addrs < addrs.len() {
                let rip = ctx.rip;
                let rsp = ctx.rsp;
                if rip == 0 || rsp < 0x10000 {
                    break;
                }
                let lookup_pc = if step == 0 { rip } else { rip.saturating_sub(1) };
                let mut img_base: u64 = 0;
                let fn_entry = unsafe {
                    RtlLookupFunctionEntry(lookup_pc, &mut img_base, ptr::null_mut())
                };
                if !fn_entry.is_null() {
                    let mut handler_data: *mut core::ffi::c_void = ptr::null_mut();
                    let mut establisher: u64 = 0;
                    unsafe {
                        RtlVirtualUnwind(
                            0,
                            img_base,
                            lookup_pc,
                            fn_entry,
                            &mut ctx,
                            &mut handler_data,
                            &mut establisher,
                            ptr::null_mut(),
                        );
                    }
                } else if step == 0 && rec.code != 0xC000_00FD && (rsp & 7) == 0 {
                    // Leaf frame or execute AV on an unmapped/freed address: caller return address is at [RSP].
                    ctx.rip = unsafe { *(rsp as *const u64) };
                    ctx.rsp = rsp.saturating_add(8);
                } else {
                    break;
                }
                let next_rip = ctx.rip;
                let next_rsp = ctx.rsp;
                if next_rip == 0 || (next_rip == rip && next_rsp == rsp) || next_rsp < rsp {
                    break;
                }
                addrs[n_addrs] = (next_rip as usize).saturating_sub(1);
                n_addrs += 1;
                step += 1;
            }
            n_addrs > 1
        } else {
            false
        };
        #[cfg(not(target_arch = "x86_64"))]
        let ctx_unwound = false;

        if !ctx_unwound {
            let mut frames = [ptr::null_mut::<core::ffi::c_void>(); 32];
            let captured = unsafe {
                RtlCaptureStackBackTrace(0, frames.len() as u32, frames.as_mut_ptr(), ptr::null_mut())
            } as usize;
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

            if !resolved && let Some((epoch, off)) = lookup_freed_jit(addr) {
                resolved = true;
                push_bytes(&mut buf, &mut pos, b"[freed JIT #");
                push_dec(&mut buf, &mut pos, epoch);
                push_bytes(&mut buf, &mut pos, b" +0x");
                push_hex(&mut buf, &mut pos, off as u64);
                push_bytes(&mut buf, &mut pos, b"] 0x");
                push_hex(&mut buf, &mut pos, addr as u64);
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
        drop(active);
        unsafe { ExitProcess(rec.code) };
    }

    #[cfg(target_os = "macos")]
    #[repr(C)]
    #[derive(Clone, Copy)]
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
        let active = acquire_active_crash_ctx();
        let c = active.ctx;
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
        drop(active);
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
            record_freed_jit(self.ptr as usize, self.code_len);
            #[cfg(windows)]
            if !self.unwind_table.is_null() {
                unsafe { RtlDeleteFunctionTable(self.unwind_table) };
            }
            unsafe { free_jit_mem(self.ptr, self.cap) };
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

    // -----------------------------------------------------------------------
    // In-Process Statistical Profiler Samplers (Windows ETW/Unwind & macOS Mach)
    // -----------------------------------------------------------------------

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub enum SamplerMode {
        Auto,
        WinUnwind,
        WinEtw,
    }

    pub struct RawProfile {
        pub backend: &'static str,
        pub wall_ns: u64,
        pub sample_count: u64,
        /// Packed records: `[thread_idx, weight, depth, pc_0, pc_1, ..., pc_{depth-1}]`.
        pub records: Vec<usize>,
        pub thread_names: Vec<String>,
    }

    const MAX_STACK_DEPTH: usize = 64;

    static CTRLC_STOP: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

    #[inline]
    pub fn ctrlc_requested() -> bool {
        CTRLC_STOP.load(std::sync::atomic::Ordering::Acquire)
    }

    #[inline]
    pub fn reset_ctrlc() {
        CTRLC_STOP.store(false, std::sync::atomic::Ordering::Release);
    }

    /// Installs a Ctrl+C handler that sets `ctrlc_requested()` instead of immediately killing
    /// the process. Only use when the caller actively polls `ctrlc_requested()` (e.g. `--bench`
    /// or `--duration` loops). Restored automatically on drop.
    pub struct CtrlcGuard {
        active: bool,
        #[cfg(target_os = "macos")]
        prev: SigAction,
    }

    impl CtrlcGuard {
        pub fn install() -> Self {
            reset_ctrlc();
            #[cfg(windows)]
            {
                win_prof::install_ctrlc();
                Self { active: true }
            }
            #[cfg(target_os = "macos")]
            {
                let prev = mac_prof::install_ctrlc();
                Self { active: true, prev }
            }
            #[cfg(not(any(windows, target_os = "macos")))]
            {
                Self { active: false }
            }
        }
    }

    impl Drop for CtrlcGuard {
        fn drop(&mut self) {
            if !self.active {
                return;
            }
            #[cfg(windows)]
            win_prof::remove_ctrlc();
            #[cfg(target_os = "macos")]
            mac_prof::remove_ctrlc(self.prev);
        }
    }

    #[cfg(windows)]
    mod win_prof {
        use super::*;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::Instant;

        const CONTEXT_UNWIND: u32 = 0x0010_000B; // CONTEXT_AMD64 | CONTROL | INTEGER | FLOATING_POINT
        const CREATE_WAITABLE_TIMER_HIGH_RESOLUTION: u32 = 0x0000_0002;
        const TIMER_ALL_ACCESS: u32 = 0x001F_0003;

        #[link(name = "kernel32")]
        unsafe extern "system" {
            fn GetCurrentProcessId() -> u32;
            fn SuspendThread(h: *mut core::ffi::c_void) -> u32;
            fn ResumeThread(h: *mut core::ffi::c_void) -> u32;
            fn GetThreadContext(h: *mut core::ffi::c_void, ctx: *mut Win64Context) -> i32;
            fn QueryThreadCycleTime(h: *mut core::ffi::c_void, cycles: *mut u64) -> i32;
            fn CreateWaitableTimerExW(
                attrs: *mut core::ffi::c_void,
                name: *const u16,
                flags: u32,
                desired_access: u32,
            ) -> *mut core::ffi::c_void;
            fn SetWaitableTimer(
                timer: *mut core::ffi::c_void,
                due_time: *const i64,
                period_ms: i32,
                completion: *const core::ffi::c_void,
                arg: *mut core::ffi::c_void,
                resume: i32,
            ) -> i32;
            fn WaitForSingleObject(h: *mut core::ffi::c_void, ms: u32) -> u32;
            fn SetConsoleCtrlHandler(
                handler: Option<unsafe extern "system" fn(u32) -> i32>,
                add: i32,
            ) -> i32;
        }

        // --- Windows Kernel ETW structures & imports ---

        #[repr(C)]
        #[derive(Clone, Copy, PartialEq, Eq)]
        struct Guid {
            d1: u32,
            d2: u16,
            d3: u16,
            d4: [u8; 8],
        }

        const PERF_INFO_GUID: Guid = Guid {
            d1: 0xce1d_bfb4,
            d2: 0x137e,
            d3: 0x4da6,
            d4: [0x87, 0xb0, 0x3f, 0x59, 0xaa, 0x10, 0x2c, 0xbc],
        };
        const STACK_WALK_GUID: Guid = Guid {
            d1: 0xdef2_fe46,
            d2: 0x7bd6,
            d3: 0x4b80,
            d4: [0xbd, 0x94, 0xf5, 0x7f, 0xe2, 0x0d, 0x0c, 0xe3],
        };

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct WnodeHeader {
            buffer_size: u32,
            provider_id: u32,
            historical_context: u64,
            timestamp: i64,
            guid: Guid,
            client_context: u32,
            flags: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct EventTraceProperties {
            wnode: WnodeHeader,
            buffer_size: u32,
            minimum_buffers: u32,
            maximum_buffers: u32,
            maximum_file_size: u32,
            log_file_mode: u32,
            flush_timer: u32,
            enable_flags: u32,
            age_limit: i32,
            number_of_buffers: u32,
            free_buffers: u32,
            events_lost: u32,
            buffers_written: u32,
            log_buffers_lost: u32,
            real_time_buffers_lost: u32,
            logger_thread_id: usize,
            log_file_name_offset: u32,
            logger_name_offset: u32,
        }
        const _: () = assert!(core::mem::size_of::<EventTraceProperties>() == 120);

        #[repr(C)]
        struct EventTracePropertiesWithName {
            props: EventTraceProperties,
            name: [u16; 128],
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ClassicEventId {
            event_guid: Guid,
            event_type: u8,
            reserved: [u8; 7],
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct TraceProfileInterval {
            source: u32,
            interval: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct EventDescriptor {
            id: u16,
            version: u8,
            channel: u8,
            level: u8,
            opcode: u8,
            task: u16,
            keyword: u64,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct EventHeader {
            size: u16,
            header_type: u16,
            flags: u16,
            event_property: u16,
            thread_id: u32,
            process_id: u32,
            timestamp: i64,
            provider_id: Guid,
            event_descriptor: EventDescriptor,
            kernel_time: u32,
            user_time: u32,
            activity_id: Guid,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct EventHeaderExtendedDataItem {
            reserved1: u16,
            ext_type: u16,
            linkage: u16,
            data_size: u16,
            data_ptr: u64,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct EventRecord {
            event_header: EventHeader,
            processor_number: u8,
            alignment: u8,
            logger_id: u16,
            extended_data_count: u16,
            user_data_length: u16,
            extended_data: *const EventHeaderExtendedDataItem,
            user_data: *const u8,
            user_context: *mut core::ffi::c_void,
        }
        const _: () = assert!(core::mem::size_of::<EventRecord>() == 112);

        #[repr(C)]
        struct EventTraceLogfileW {
            log_file_name: *mut u16,
            logger_name: *mut u16,
            current_time: i64,
            buffers_read: u32,
            process_trace_mode: u32,
            current_event: [u8; 88],
            logfile_header: [u8; 280],
            buffer_callback: Option<unsafe extern "system" fn(*mut core::ffi::c_void) -> u32>,
            buffer_size: u32,
            filled: u32,
            events_lost: u32,
            _pad0: u32,
            event_record_callback: Option<unsafe extern "system" fn(*const EventRecord)>,
            is_kernel_trace: u32,
            _pad1: u32,
            context: *mut core::ffi::c_void,
        }
        const _: () = assert!(core::mem::size_of::<EventTraceLogfileW>() == 448);
        const _: () = assert!(core::mem::offset_of!(EventTraceLogfileW, event_record_callback) == 424);
        const _: () = assert!(core::mem::offset_of!(EventTraceLogfileW, context) == 440);

        #[link(name = "advapi32")]
        unsafe extern "system" {
            fn StartTraceW(
                session_handle: *mut u64,
                instance_name: *const u16,
                properties: *mut EventTraceProperties,
            ) -> u32;
            fn ControlTraceW(
                session_handle: u64,
                instance_name: *const u16,
                properties: *mut EventTraceProperties,
                control_code: u32,
            ) -> u32;
            fn TraceSetInformation(
                session_handle: u64,
                info_class: u32,
                info: *const core::ffi::c_void,
                info_len: u32,
            ) -> u32;
            fn OpenTraceW(logfile: *mut EventTraceLogfileW) -> u64;
            fn ProcessTrace(
                handle_array: *const u64,
                handle_count: u32,
                start_time: *const i64,
                end_time: *const i64,
            ) -> u32;
            fn CloseTrace(trace_handle: u64) -> u32;
        }

        const WNODE_FLAG_TRACED_GUID: u32 = 0x0002_0000;
        const EVENT_TRACE_REAL_TIME_MODE: u32 = 0x0000_0100;
        const EVENT_TRACE_SYSTEM_LOGGER_MODE: u32 = 0x0200_0000;
        const EVENT_TRACE_FLAG_PROFILE: u32 = 0x0100_0000;
        const EVENT_TRACE_CONTROL_STOP: u32 = 1;
        const TRACE_STACK_TRACING_INFO: u32 = 3;
        const TRACE_SAMPLED_PROFILE_INTERVAL_INFO: u32 = 5;
        const PROCESS_TRACE_MODE_REAL_TIME: u32 = 0x0000_0100;
        const PROCESS_TRACE_MODE_EVENT_RECORD: u32 = 0x1000_0000;
        const INVALID_PROCESSTRACE_HANDLE: u64 = u64::MAX;
        const EVENT_HEADER_EXT_TYPE_STACK_TRACE64: u16 = 6;

        pub(super) struct EtwCollector {
            target_pid: u32,
            tids: Vec<u32>,
            thread_names: Vec<String>,
            records: Vec<usize>,
            sample_count: u64,
        }

        impl EtwCollector {
            #[inline]
            fn thread_index(&mut self, tid: u32) -> usize {
                for (idx, &t) in self.tids.iter().enumerate() {
                    if t == tid {
                        return idx;
                    }
                }
                let mut label = String::new();
                for slot in 0..crate::runtime::profile_thread_cap() {
                    if let Some(info) = crate::runtime::acquire_profile_thread_slot(slot) {
                        let matched = info.tid as u32 == tid;
                        if matched {
                            label.push_str(info.name_str());
                        }
                        crate::runtime::release_profile_thread_slot(slot);
                        if matched {
                            break;
                        }
                    }
                }
                if label.is_empty() {
                    label = format!("tid-{tid}");
                }
                let idx = self.tids.len();
                self.tids.push(tid);
                self.thread_names.push(label);
                idx
            }
        }

        unsafe extern "system" fn etw_event_callback(rec: *const EventRecord) {
            if rec.is_null() {
                return;
            }
            let r = unsafe { &*rec };
            if r.user_context.is_null() {
                return;
            }
            let col = unsafe { &mut *(r.user_context as *mut EtwCollector) };

            // Classic kernel StackWalk event (Opcode 32): `[EventTimeStamp: u64, StackProcess: u32, StackThread: u32, PCs: u64...]`.
            if r.event_header.provider_id == STACK_WALK_GUID && r.event_header.event_descriptor.opcode == 32 {
                if r.user_data.is_null() || (r.user_data_length as usize) < 24 {
                    return;
                }
                let data = unsafe { core::slice::from_raw_parts(r.user_data, r.user_data_length as usize) };
                let stack_pid = u32::from_le_bytes([data[8], data[9], data[10], data[11]]);
                if stack_pid != col.target_pid {
                    return;
                }
                let stack_tid = u32::from_le_bytes([data[12], data[13], data[14], data[15]]);
                let pc_bytes = &data[16..];
                let raw_n = (pc_bytes.len() / 8).min(MAX_STACK_DEPTH);
                if raw_n == 0 {
                    return;
                }
                let mut pcs = [0usize; MAX_STACK_DEPTH];
                let mut n = 0usize;
                for i in 0..raw_n {
                    let off = i * 8;
                    let pc = u64::from_le_bytes([
                        pc_bytes[off],
                        pc_bytes[off + 1],
                        pc_bytes[off + 2],
                        pc_bytes[off + 3],
                        pc_bytes[off + 4],
                        pc_bytes[off + 5],
                        pc_bytes[off + 6],
                        pc_bytes[off + 7],
                    ]);
                    if pc == 0 {
                        break;
                    }
                    // Skip kernel-space addresses (top bit set on x64) so user stacks stay crisp.
                    if (pc >> 48) != 0 {
                        continue;
                    }
                    pcs[n] = if n == 0 { pc as usize } else { (pc as usize).saturating_sub(1) };
                    n += 1;
                }
                if n > 0 {
                    let tidx = col.thread_index(stack_tid);
                    col.records.push(tidx);
                    col.records.push(1);
                    col.records.push(n);
                    col.records.extend_from_slice(&pcs[..n]);
                    col.sample_count += 1;
                }
                return;
            }

            // Newer Windows builds may attach extended `EVENT_HEADER_EXT_TYPE_STACK_TRACE64` directly to SampledProfile.
            if r.event_header.provider_id == PERF_INFO_GUID
                && r.event_header.event_descriptor.opcode == 46
                && r.event_header.process_id == col.target_pid
                && r.extended_data_count > 0
                && !r.extended_data.is_null()
            {
                let items = unsafe {
                    core::slice::from_raw_parts(r.extended_data, r.extended_data_count as usize)
                };
                for item in items {
                    if item.ext_type == EVENT_HEADER_EXT_TYPE_STACK_TRACE64 && item.data_size >= 16 {
                        let ptr = item.data_ptr as *const u8;
                        let bytes = unsafe { core::slice::from_raw_parts(ptr, item.data_size as usize) };
                        // Layout: `MatchId: u64`, then `Address[]: u64`.
                        let pc_bytes = &bytes[8..];
                        let raw_n = (pc_bytes.len() / 8).min(MAX_STACK_DEPTH);
                        let mut pcs = [0usize; MAX_STACK_DEPTH];
                        let mut n = 0usize;
                        for i in 0..raw_n {
                            let off = i * 8;
                            let pc = u64::from_le_bytes([
                                pc_bytes[off],
                                pc_bytes[off + 1],
                                pc_bytes[off + 2],
                                pc_bytes[off + 3],
                                pc_bytes[off + 4],
                                pc_bytes[off + 5],
                                pc_bytes[off + 6],
                                pc_bytes[off + 7],
                            ]);
                            if pc == 0 || (pc >> 48) != 0 {
                                continue;
                            }
                            pcs[n] = if n == 0 { pc as usize } else { (pc as usize).saturating_sub(1) };
                            n += 1;
                        }
                        if n > 0 {
                            let tidx = col.thread_index(r.event_header.thread_id);
                            col.records.push(tidx);
                            col.records.push(1);
                            col.records.push(n);
                            col.records.extend_from_slice(&pcs[..n]);
                            col.sample_count += 1;
                        }
                    }
                }
            }
        }

        pub enum WinSampler {
            Unwind {
                stop: Arc<AtomicBool>,
                handle: Option<std::thread::JoinHandle<RawProfile>>,
                _main_thread: crate::runtime::ProfileThreadGuard,
            },
            Etw {
                session_handle: u64,
                trace_handle: u64,
                session_name: Vec<u16>,
                consumer: Option<std::thread::JoinHandle<Box<EtwCollector>>>,
                started: Instant,
                _main_thread: crate::runtime::ProfileThreadGuard,
            },
        }

        fn try_start_etw(
            hz: u32,
            main_thread: crate::runtime::ProfileThreadGuard,
        ) -> Result<WinSampler, (u32, crate::runtime::ProfileThreadGuard)> {
            let pid = unsafe { GetCurrentProcessId() };
            let mut sname: Vec<u16> = format!("neoc-etw-{pid}\0").encode_utf16().collect();
            let mut props_box = Box::new(EventTracePropertiesWithName {
                props: unsafe { core::mem::zeroed() },
                name: [0u16; 128],
            });
            props_box.props.wnode.buffer_size =
                core::mem::size_of::<EventTracePropertiesWithName>() as u32;
            props_box.props.wnode.client_context = 1; // QPC
            props_box.props.wnode.flags = WNODE_FLAG_TRACED_GUID;
            props_box.props.buffer_size = 64;
            props_box.props.minimum_buffers = 8;
            props_box.props.maximum_buffers = 64;
            props_box.props.log_file_mode =
                EVENT_TRACE_REAL_TIME_MODE | EVENT_TRACE_SYSTEM_LOGGER_MODE;
            props_box.props.flush_timer = 1;
            props_box.props.enable_flags = EVENT_TRACE_FLAG_PROFILE;
            props_box.props.logger_name_offset =
                core::mem::size_of::<EventTraceProperties>() as u32;

            let mut session_handle: u64 = 0;
            let st = unsafe {
                StartTraceW(&mut session_handle, sname.as_ptr(), &mut props_box.props)
            };
            if st != 0 {
                return Err((st, main_thread));
            }

            // Configure SampledProfile stack walking and requested interval.
            let classic = ClassicEventId {
                event_guid: PERF_INFO_GUID,
                event_type: 46,
                reserved: [0; 7],
            };
            let stack_st = unsafe {
                TraceSetInformation(
                    session_handle,
                    TRACE_STACK_TRACING_INFO,
                    &classic as *const ClassicEventId as *const core::ffi::c_void,
                    core::mem::size_of::<ClassicEventId>() as u32,
                )
            };
            if stack_st != 0 {
                unsafe {
                    ControlTraceW(
                        session_handle,
                        sname.as_ptr(),
                        &mut props_box.props,
                        EVENT_TRACE_CONTROL_STOP,
                    );
                }
                return Err((stack_st, main_thread));
            }
            let interval_100ns = (10_000_000u32 / hz.clamp(100, 8000)).clamp(1221, 100_000);
            let prof_iv = TraceProfileInterval {
                source: 0,
                interval: interval_100ns,
            };
            let _ = unsafe {
                TraceSetInformation(
                    0,
                    TRACE_SAMPLED_PROFILE_INTERVAL_INFO,
                    &prof_iv as *const TraceProfileInterval as *const core::ffi::c_void,
                    core::mem::size_of::<TraceProfileInterval>() as u32,
                )
            };

            let mut collector = Box::new(EtwCollector {
                target_pid: pid,
                tids: Vec::with_capacity(16),
                thread_names: Vec::with_capacity(16),
                records: Vec::with_capacity(64 * 1024),
                sample_count: 0,
            });
            let col_ptr: *mut EtwCollector = &mut *collector;

            let mut logfile: EventTraceLogfileW = unsafe { core::mem::zeroed() };
            logfile.logger_name = sname.as_mut_ptr();
            logfile.process_trace_mode =
                PROCESS_TRACE_MODE_REAL_TIME | PROCESS_TRACE_MODE_EVENT_RECORD;
            logfile.event_record_callback = Some(etw_event_callback);
            logfile.context = col_ptr as *mut core::ffi::c_void;

            let trace_handle = unsafe { OpenTraceW(&mut logfile) };
            if trace_handle == INVALID_PROCESSTRACE_HANDLE {
                unsafe {
                    ControlTraceW(
                        session_handle,
                        sname.as_ptr(),
                        &mut props_box.props,
                        EVENT_TRACE_CONTROL_STOP,
                    );
                }
                return Err((1, main_thread));
            }

            let started = Instant::now();
            let consumer = match std::thread::Builder::new()
                .name("neoc-etw-consumer".to_string())
                .spawn(move || {
                    let h = trace_handle;
                    unsafe {
                        ProcessTrace(&h, 1, ptr::null(), ptr::null());
                    }
                    collector
                }) {
                Ok(h) => Some(h),
                Err(_) => {
                    unsafe {
                        ControlTraceW(
                            session_handle,
                            sname.as_ptr(),
                            &mut props_box.props,
                            EVENT_TRACE_CONTROL_STOP,
                        );
                        CloseTrace(trace_handle);
                    }
                    return Err((1, main_thread));
                }
            };

            Ok(WinSampler::Etw {
                session_handle,
                trace_handle,
                session_name: sname,
                consumer,
                started,
                _main_thread: main_thread,
            })
        }

        pub fn start(hz: u32, mode: SamplerMode) -> Result<WinSampler, String> {
            let main_thread = crate::runtime::register_profile_thread("main");
            if matches!(mode, SamplerMode::Auto | SamplerMode::WinEtw) {
                match try_start_etw(hz, main_thread) {
                    Ok(s) => return Ok(s),
                    Err((code, mt)) => {
                        if mode == SamplerMode::WinEtw {
                            return Err(format!(
                                "Windows ETW profiling failed (Win32 error {code}); run from an Administrator terminal for `--etw`, or omit `--etw` for unprivileged Win64 unwinding"
                            ));
                        }
                        return start_unwind(hz, mt);
                    }
                }
            }
            start_unwind(hz, main_thread)
        }

        fn start_unwind(
            hz: u32,
            main_thread: crate::runtime::ProfileThreadGuard,
        ) -> Result<WinSampler, String> {
            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop);
            let hz_clamped = hz.clamp(100, 4000);
            let interval_100ns = -(10_000_000i64 / hz_clamped as i64);

            let handle = std::thread::Builder::new()
                .name("neoc-win-sampler".to_string())
                .spawn(move || {
                    let started = Instant::now();
                    let mut timer = unsafe {
                        CreateWaitableTimerExW(
                            ptr::null_mut(),
                            ptr::null(),
                            CREATE_WAITABLE_TIMER_HIGH_RESOLUTION,
                            TIMER_ALL_ACCESS,
                        )
                    };
                    if timer.is_null() {
                        timer = unsafe {
                            CreateWaitableTimerExW(
                                ptr::null_mut(),
                                ptr::null(),
                                0,
                                TIMER_ALL_ACCESS,
                            )
                        };
                    }

                    let cap = crate::runtime::profile_thread_cap();
                    let mut prev_cycles = vec![0u64; cap];
                    let mut slot_tids = vec![0u64; cap];
                    let mut tid_map: Vec<(u64, usize)> = Vec::with_capacity(16);
                    let mut thread_names: Vec<String> = Vec::with_capacity(16);
                    let mut records: Vec<usize> = Vec::with_capacity(128 * 1024);
                    let mut sample_count = 0u64;
                    let mut pcs = [0usize; MAX_STACK_DEPTH];

                    while !stop_c.load(Ordering::Acquire) {
                        if !timer.is_null() {
                            unsafe {
                                SetWaitableTimer(
                                    timer,
                                    &interval_100ns,
                                    0,
                                    ptr::null(),
                                    ptr::null_mut(),
                                    0,
                                );
                                WaitForSingleObject(timer, 20);
                            }
                        } else {
                            std::thread::sleep(std::time::Duration::from_micros(
                                (1_000_000 / hz_clamped) as u64,
                            ));
                        }
                        if stop_c.load(Ordering::Acquire) {
                            break;
                        }

                        // Ensure capacity BEFORE suspending any thread (zero heap calls while paused).
                        if records.capacity() - records.len() < (MAX_STACK_DEPTH + 4) * 32 {
                            records.reserve(64 * 1024);
                        }

                        for slot in 0..cap {
                            let Some(info) = crate::runtime::acquire_profile_thread_slot(slot) else {
                                slot_tids[slot] = 0;
                                prev_cycles[slot] = 0;
                                continue;
                            };
                            let h = info.os_handle as *mut core::ffi::c_void;
                            let mut cur_cycles = 0u64;
                            let got_cyc = unsafe { QueryThreadCycleTime(h, &mut cur_cycles) } != 0;
                            if slot_tids[slot] != info.tid {
                                slot_tids[slot] = info.tid;
                                prev_cycles[slot] = cur_cycles;
                                crate::runtime::release_profile_thread_slot(slot);
                                continue;
                            }
                            let delta = if got_cyc {
                                cur_cycles.saturating_sub(prev_cycles[slot])
                            } else {
                                1
                            };
                            if got_cyc {
                                prev_cycles[slot] = cur_cycles;
                            }
                            // Skip parked/sleeping threads burning zero CPU cycles.
                            if delta == 0 {
                                crate::runtime::release_profile_thread_slot(slot);
                                continue;
                            }

                            let mut depth = 0usize;
                            let prev_susp = unsafe { SuspendThread(h) };
                            if prev_susp != u32::MAX {
                                let mut ctx: Win64Context = unsafe { core::mem::zeroed() };
                                ctx.context_flags = CONTEXT_UNWIND;
                                if unsafe { GetThreadContext(h, &mut ctx) } != 0 {
                                    let low = info.stack_low;
                                    let high = info.stack_high;
                                    let min_rsp = ctx.rsp as usize;
                                    let stack_valid = low != 0
                                        && high != 0
                                        && min_rsp >= low
                                        && min_rsp + 8 <= high
                                        && (min_rsp & 7) == 0;
                                    while depth < MAX_STACK_DEPTH && ctx.rip != 0 {
                                        let control_pc = if depth == 0 {
                                            ctx.rip
                                        } else {
                                            ctx.rip.saturating_sub(1)
                                        };
                                        pcs[depth] = control_pc as usize;
                                        depth += 1;

                                        if !stack_valid {
                                            break;
                                        }
                                        let rsp = ctx.rsp as usize;
                                        if rsp < min_rsp || rsp + 8 > high || (rsp & 7) != 0 {
                                            break;
                                        }
                                        let prev_rsp = ctx.rsp;
                                        let mut image_base = 0u64;
                                        let rf = unsafe {
                                            RtlLookupFunctionEntry(
                                                control_pc,
                                                &mut image_base,
                                                ptr::null_mut(),
                                            )
                                        };
                                        if !rf.is_null() {
                                            // Pre-validate UNWIND_INFO (and chained links) so
                                            // RtlVirtualUnwind never dereferences an invalid
                                            // FrameRegister or reads outside [min_rsp, high).
                                            let mut unwind_ok = image_base != 0;
                                            let mut sim_rsp = rsp;
                                            let mut cur_rf = rf;
                                            let mut cur_pc = control_pc;
                                            let mut has_machframe = false;
                                            let mut chain_hops = 0u8;
                                            while unwind_ok {
                                                let rf_val = unsafe { *cur_rf };
                                                if rf_val.unwind_data == 0 {
                                                    unwind_ok = false;
                                                    break;
                                                }
                                                if (rf_val.unwind_data & 1) != 0 {
                                                    if chain_hops >= 8 {
                                                        unwind_ok = false;
                                                        break;
                                                    }
                                                    chain_hops += 1;
                                                    cur_rf = (image_base
                                                        + (rf_val.unwind_data & !1) as u64)
                                                        as *const RuntimeFunction;
                                                    continue;
                                                }
                                                let uw = (image_base + rf_val.unwind_data as u64)
                                                    as *const u8;
                                                let ver_flags = unsafe { *uw };
                                                let ver = ver_flags & 0x07;
                                                if ver != 1 && ver != 2 {
                                                    unwind_ok = false;
                                                    break;
                                                }
                                                let prolog_size = unsafe { *uw.add(1) } as u64;
                                                let code_count = unsafe { *uw.add(2) } as usize;
                                                let frame_reg_off = unsafe { *uw.add(3) };
                                                let frame_reg = (frame_reg_off & 0x0F) as usize;
                                                let frame_off =
                                                    ((frame_reg_off >> 4) as usize) * 16;

                                                let fn_begin = image_base
                                                    .wrapping_add(rf_val.begin_address as u64);
                                                let pc_off = cur_pc.saturating_sub(fn_begin);
                                                let in_prolog =
                                                    chain_hops == 0 && pc_off < prolog_size;

                                                let codes = unsafe { uw.add(4) as *const u16 };
                                                let mut ci = 0usize;
                                                while ci < code_count {
                                                    let w0 = unsafe { *codes.add(ci) };
                                                    let code_off = (w0 & 0xFF) as u64;
                                                    let op = ((w0 >> 8) & 0x0F) as u8;
                                                    let info_nib = ((w0 >> 12) & 0x0F) as usize;
                                                    let slots = match op {
                                                        1 => if info_nib == 0 { 2 } else { 3 },
                                                        4 | 8 => 2,
                                                        5 | 7 | 9 => 3,
                                                        6 => if ver == 2 { 1 } else { 2 },
                                                        _ => 1,
                                                    };
                                                    if ci + slots > code_count {
                                                        unwind_ok = false;
                                                        break;
                                                    }
                                                    if !in_prolog || code_off <= pc_off {
                                                        match op {
                                                            0 => {
                                                                if sim_rsp < min_rsp
                                                                    || sim_rsp + 8 > high
                                                                {
                                                                    unwind_ok = false;
                                                                    break;
                                                                }
                                                                sim_rsp += 8;
                                                            }
                                                            1 => {
                                                                let sz = if info_nib == 0 {
                                                                    (unsafe { *codes.add(ci + 1) }
                                                                        as usize)
                                                                        * 8
                                                                } else {
                                                                    (unsafe { *codes.add(ci + 1) }
                                                                        as usize)
                                                                        | ((unsafe {
                                                                            *codes.add(ci + 2)
                                                                        }
                                                                            as usize)
                                                                            << 16)
                                                                };
                                                                match sim_rsp.checked_add(sz) {
                                                                    Some(next) if next <= high => {
                                                                        sim_rsp = next
                                                                    }
                                                                    _ => {
                                                                        unwind_ok = false;
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            2 => {
                                                                let sz = info_nib * 8 + 8;
                                                                match sim_rsp.checked_add(sz) {
                                                                    Some(next) if next <= high => {
                                                                        sim_rsp = next
                                                                    }
                                                                    _ => {
                                                                        unwind_ok = false;
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            3 => {
                                                                if frame_reg == 0 {
                                                                    unwind_ok = false;
                                                                    break;
                                                                }
                                                                let fp = unsafe {
                                                                    *(&ctx.rax as *const u64)
                                                                        .add(frame_reg)
                                                                }
                                                                    as usize;
                                                                match fp.checked_sub(frame_off) {
                                                                    Some(base)
                                                                        if base >= min_rsp
                                                                            && base + 8 <= high
                                                                            && (base & 7) == 0 =>
                                                                    {
                                                                        sim_rsp = base;
                                                                    }
                                                                    _ => {
                                                                        unwind_ok = false;
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            4 | 5 => {
                                                                let off = if op == 4 {
                                                                    (unsafe { *codes.add(ci + 1) }
                                                                        as usize)
                                                                        * 8
                                                                } else {
                                                                    (unsafe { *codes.add(ci + 1) }
                                                                        as usize)
                                                                        | ((unsafe {
                                                                            *codes.add(ci + 2)
                                                                        }
                                                                            as usize)
                                                                            << 16)
                                                                };
                                                                match sim_rsp
                                                                    .checked_add(off)
                                                                    .and_then(|a| a.checked_add(8))
                                                                {
                                                                    Some(end)
                                                                        if sim_rsp >= min_rsp
                                                                            && end <= high => {}
                                                                    _ => {
                                                                        unwind_ok = false;
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            8 | 9 => {
                                                                let off = if op == 8 {
                                                                    (unsafe { *codes.add(ci + 1) }
                                                                        as usize)
                                                                        * 16
                                                                } else {
                                                                    (unsafe { *codes.add(ci + 1) }
                                                                        as usize)
                                                                        | ((unsafe {
                                                                            *codes.add(ci + 2)
                                                                        }
                                                                            as usize)
                                                                            << 16)
                                                                };
                                                                match sim_rsp
                                                                    .checked_add(off)
                                                                    .and_then(|a| a.checked_add(16))
                                                                {
                                                                    Some(end)
                                                                        if sim_rsp >= min_rsp
                                                                            && end <= high => {}
                                                                    _ => {
                                                                        unwind_ok = false;
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            10 => {
                                                                let need = if info_nib != 0 {
                                                                    48
                                                                } else {
                                                                    40
                                                                };
                                                                match sim_rsp.checked_add(need) {
                                                                    Some(end)
                                                                        if sim_rsp >= min_rsp
                                                                            && end <= high =>
                                                                    {
                                                                        has_machframe = true;
                                                                    }
                                                                    _ => {
                                                                        unwind_ok = false;
                                                                        break;
                                                                    }
                                                                }
                                                            }
                                                            6 | 7 => {}
                                                            _ => {
                                                                unwind_ok = false;
                                                                break;
                                                            }
                                                        }
                                                    }
                                                    ci += slots;
                                                }
                                                if !unwind_ok {
                                                    break;
                                                }
                                                if (ver_flags & 0x20) != 0 {
                                                    if chain_hops >= 8 {
                                                        unwind_ok = false;
                                                        break;
                                                    }
                                                    chain_hops += 1;
                                                    let padded = (code_count + 1) & !1;
                                                    cur_rf = unsafe {
                                                        codes.add(padded) as *const RuntimeFunction
                                                    };
                                                    cur_pc = u64::MAX;
                                                } else {
                                                    break;
                                                }
                                            }
                                            if !unwind_ok
                                                || (!has_machframe
                                                    && (sim_rsp < min_rsp
                                                        || sim_rsp + 8 > high
                                                        || (sim_rsp & 7) != 0))
                                            {
                                                break;
                                            }
                                            let mut hdata = ptr::null_mut();
                                            let mut estab = 0u64;
                                            unsafe {
                                                RtlVirtualUnwind(
                                                    0,
                                                    image_base,
                                                    control_pc,
                                                    rf,
                                                    &mut ctx,
                                                    &mut hdata,
                                                    &mut estab,
                                                    ptr::null_mut(),
                                                );
                                            }
                                            if ctx.rsp <= prev_rsp {
                                                break;
                                            }
                                        } else if depth == 1 {
                                            // Frameless leaf function (only valid at innermost
                                            // frame): return address sits at `[rsp]`.
                                            let ret_pc = unsafe { *(rsp as *const u64) };
                                            ctx.rip = ret_pc;
                                            ctx.rsp = prev_rsp.wrapping_add(8);
                                        } else {
                                            break;
                                        }
                                    }
                                }
                                unsafe { ResumeThread(h) };
                            }

                            let mut tidx = usize::MAX;
                            for &(t, idx) in &tid_map {
                                if t == info.tid {
                                    tidx = idx;
                                    break;
                                }
                            }
                            if tidx == usize::MAX {
                                tidx = thread_names.len();
                                tid_map.push((info.tid, tidx));
                                thread_names.push(info.name_str().to_string());
                            }
                            crate::runtime::release_profile_thread_slot(slot);

                            if depth > 0 {
                                let w = delta.max(1) as usize;
                                records.push(tidx);
                                records.push(w);
                                records.push(depth);
                                records.extend_from_slice(&pcs[..depth]);
                                sample_count += 1;
                            }
                        }
                    }

                    if !timer.is_null() {
                        unsafe { CloseHandle(timer) };
                    }
                    RawProfile {
                        backend: "windows-unwind",
                        wall_ns: started.elapsed().as_nanos() as u64,
                        sample_count,
                        records,
                        thread_names,
                    }
                })
                .map_err(|e| format!("failed to spawn Windows profiler thread: {e}"))?;

            Ok(WinSampler::Unwind {
                stop,
                handle: Some(handle),
                _main_thread: main_thread,
            })
        }

        impl WinSampler {
            fn stop_and_collect(&mut self) -> RawProfile {
                match self {
                    WinSampler::Unwind {
                        stop,
                        handle,
                        ..
                    } => {
                        stop.store(true, Ordering::Release);
                        if let Some(h) = handle.take() {
                            if let Ok(prof) = h.join() {
                                return prof;
                            }
                        }
                        RawProfile {
                            backend: "windows-unwind",
                            wall_ns: 0,
                            sample_count: 0,
                            records: Vec::new(),
                            thread_names: Vec::new(),
                        }
                    }
                    WinSampler::Etw {
                        session_handle,
                        trace_handle,
                        session_name,
                        consumer,
                        started,
                        ..
                    } => {
                        let wall_ns = started.elapsed().as_nanos() as u64;
                        if *session_handle != 0 {
                            let mut stop_props = EventTracePropertiesWithName {
                                props: unsafe { core::mem::zeroed() },
                                name: [0u16; 128],
                            };
                            stop_props.props.wnode.buffer_size =
                                core::mem::size_of::<EventTracePropertiesWithName>() as u32;
                            stop_props.props.logger_name_offset =
                                core::mem::size_of::<EventTraceProperties>() as u32;
                            unsafe {
                                // Stop the kernel session first so ProcessTrace drains final buffers cleanly.
                                ControlTraceW(
                                    *session_handle,
                                    session_name.as_ptr(),
                                    &mut stop_props.props,
                                    EVENT_TRACE_CONTROL_STOP,
                                );
                            }
                            *session_handle = 0;
                        }
                        let col = consumer.take().and_then(|h| h.join().ok());
                        if *trace_handle != INVALID_PROCESSTRACE_HANDLE {
                            unsafe { CloseTrace(*trace_handle) };
                            *trace_handle = INVALID_PROCESSTRACE_HANDLE;
                        }
                        if let Some(col) = col {
                            return RawProfile {
                                backend: "windows-etw",
                                wall_ns,
                                sample_count: col.sample_count,
                                records: col.records,
                                thread_names: col.thread_names,
                            };
                        }
                        RawProfile {
                            backend: "windows-etw",
                            wall_ns,
                            sample_count: 0,
                            records: Vec::new(),
                            thread_names: Vec::new(),
                        }
                    }
                }
            }

            pub fn finish(mut self) -> RawProfile {
                self.stop_and_collect()
            }
        }

        impl Drop for WinSampler {
            fn drop(&mut self) {
                let _ = self.stop_and_collect();
            }
        }

        unsafe extern "system" fn win_ctrlc_handler(ctrl_type: u32) -> i32 {
            if ctrl_type == 0 || ctrl_type == 1 {
                CTRLC_STOP.store(true, Ordering::Release);
                return 1;
            }
            0
        }

        pub fn install_ctrlc() {
            unsafe {
                SetConsoleCtrlHandler(Some(win_ctrlc_handler), 1);
            }
        }

        pub fn remove_ctrlc() {
            unsafe {
                SetConsoleCtrlHandler(Some(win_ctrlc_handler), 0);
            }
        }
    }

    #[cfg(target_os = "macos")]
    mod mac_prof {
        use super::*;
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Arc;
        use std::time::Instant;

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MachTimebaseInfo {
            numer: u32,
            denom: u32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct MachTimeValue {
            seconds: i32,
            microseconds: i32,
        }

        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ThreadBasicInfo {
            user_time: MachTimeValue,
            system_time: MachTimeValue,
            cpu_usage: i32,
            policy: i32,
            run_state: i32,
            flags: i32,
            suspend_count: i32,
            sleep_time: i32,
        }

        const THREAD_BASIC_INFO: u32 = 3;
        const THREAD_BASIC_INFO_COUNT: u32 =
            (core::mem::size_of::<ThreadBasicInfo>() / core::mem::size_of::<u32>()) as u32;
        const TH_STATE_RUNNING: i32 = 1;

        #[cfg(target_arch = "aarch64")]
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct ArmThreadState64 {
            x: [u64; 29],
            fp: u64,
            lr: u64,
            sp: u64,
            pc: u64,
            cpsr: u32,
            pad: u32,
        }
        #[cfg(target_arch = "aarch64")]
        const ARM_THREAD_STATE64: u32 = 6;
        #[cfg(target_arch = "aarch64")]
        const ARM_THREAD_STATE64_COUNT: u32 =
            (core::mem::size_of::<ArmThreadState64>() / core::mem::size_of::<u32>()) as u32;

        #[cfg(target_arch = "x86_64")]
        #[repr(C)]
        #[derive(Clone, Copy)]
        struct X86ThreadState64 {
            rax: u64,
            rbx: u64,
            rcx: u64,
            rdx: u64,
            rdi: u64,
            rsi: u64,
            rbp: u64,
            rsp: u64,
            r8: u64,
            r9: u64,
            r10: u64,
            r11: u64,
            r12: u64,
            r13: u64,
            r14: u64,
            r15: u64,
            rip: u64,
            rflags: u64,
            cs: u64,
            fs: u64,
            gs: u64,
        }
        #[cfg(target_arch = "x86_64")]
        const X86_THREAD_STATE64: u32 = 4;
        #[cfg(target_arch = "x86_64")]
        const X86_THREAD_STATE64_COUNT: u32 =
            (core::mem::size_of::<X86ThreadState64>() / core::mem::size_of::<u32>()) as u32;

        unsafe extern "C" {
            fn mach_timebase_info(info: *mut MachTimebaseInfo) -> i32;
            fn mach_absolute_time() -> u64;
            fn mach_wait_until(deadline: u64) -> i32;
            fn thread_suspend(target_act: u32) -> i32;
            fn thread_resume(target_act: u32) -> i32;
            fn thread_info(
                target_act: u32,
                flavor: u32,
                info_out: *mut i32,
                info_cnt: *mut u32,
            ) -> i32;
            fn thread_get_state(
                target_act: u32,
                flavor: u32,
                old_state: *mut u32,
                old_state_cnt: *mut u32,
            ) -> i32;
        }

        pub struct MacSampler {
            stop: Arc<AtomicBool>,
            handle: Option<std::thread::JoinHandle<RawProfile>>,
            _main_thread: crate::runtime::ProfileThreadGuard,
        }

        #[inline]
        fn strip_pac(addr: u64) -> usize {
            (addr & 0x0000_7FFF_FFFF_FFFF) as usize
        }

        pub fn start(hz: u32) -> Result<MacSampler, String> {
            let main_thread = crate::runtime::register_profile_thread("main");
            let stop = Arc::new(AtomicBool::new(false));
            let stop_c = Arc::clone(&stop);
            let hz_clamped = hz.clamp(100, 4000);

            let handle = std::thread::Builder::new()
                .name("neoc-mac-sampler".to_string())
                .spawn(move || {
                    let started = Instant::now();
                    let mut tb = MachTimebaseInfo { numer: 1, denom: 1 };
                    unsafe { mach_timebase_info(&mut tb) };
                    let period_ns = 1_000_000_000u64 / hz_clamped as u64;
                    let period_ticks = (period_ns as u128 * tb.denom as u128
                        / (tb.numer.max(1) as u128)) as u64;
                    let mut next_deadline = unsafe { mach_absolute_time() }.wrapping_add(period_ticks);

                    let cap = crate::runtime::profile_thread_cap();
                    let mut prev_us = vec![0u64; cap];
                    let mut slot_tids = vec![0u64; cap];
                    let mut tid_map: Vec<(u64, usize)> = Vec::with_capacity(16);
                    let mut thread_names: Vec<String> = Vec::with_capacity(16);
                    let mut records: Vec<usize> = Vec::with_capacity(128 * 1024);
                    let mut sample_count = 0u64;
                    let mut pcs = [0usize; MAX_STACK_DEPTH];

                    while !stop_c.load(Ordering::Acquire) {
                        unsafe { mach_wait_until(next_deadline) };
                        let now = unsafe { mach_absolute_time() };
                        next_deadline = now.wrapping_add(period_ticks);
                        if stop_c.load(Ordering::Acquire) {
                            break;
                        }

                        if records.capacity() - records.len() < (MAX_STACK_DEPTH + 4) * 32 {
                            records.reserve(64 * 1024);
                        }

                        for slot in 0..cap {
                            let Some(info) = crate::runtime::acquire_profile_thread_slot(slot) else {
                                slot_tids[slot] = 0;
                                prev_us[slot] = 0;
                                continue;
                            };
                            let port = info.os_handle as u32;
                            let mut binfo: ThreadBasicInfo = unsafe { core::mem::zeroed() };
                            let mut cnt = THREAD_BASIC_INFO_COUNT;
                            let kr = unsafe {
                                thread_info(
                                    port,
                                    THREAD_BASIC_INFO,
                                    &mut binfo as *mut ThreadBasicInfo as *mut i32,
                                    &mut cnt,
                                )
                            };
                            if kr != 0 {
                                crate::runtime::release_profile_thread_slot(slot);
                                continue;
                            }
                            let cur_us = (binfo.user_time.seconds.max(0) as u64) * 1_000_000
                                + (binfo.user_time.microseconds.max(0) as u64)
                                + (binfo.system_time.seconds.max(0) as u64) * 1_000_000
                                + (binfo.system_time.microseconds.max(0) as u64);
                            if slot_tids[slot] != info.tid {
                                slot_tids[slot] = info.tid;
                                prev_us[slot] = cur_us;
                                crate::runtime::release_profile_thread_slot(slot);
                                continue;
                            }
                            let delta_us = cur_us.saturating_sub(prev_us[slot]);
                            prev_us[slot] = cur_us;
                            if binfo.run_state != TH_STATE_RUNNING && delta_us == 0 {
                                crate::runtime::release_profile_thread_slot(slot);
                                continue;
                            }

                            let mut depth = 0usize;
                            if unsafe { thread_suspend(port) } == 0 {
                                let low = info.stack_low;
                                let high = info.stack_high;
                                #[cfg(target_arch = "aarch64")]
                                {
                                    let mut st: ArmThreadState64 = unsafe { core::mem::zeroed() };
                                    let mut scnt = ARM_THREAD_STATE64_COUNT;
                                    if unsafe {
                                        thread_get_state(
                                            port,
                                            ARM_THREAD_STATE64,
                                            &mut st as *mut ArmThreadState64 as *mut u32,
                                            &mut scnt,
                                        )
                                    } == 0
                                    {
                                        let pc = strip_pac(st.pc);
                                        if pc != 0 {
                                            pcs[depth] = pc;
                                            depth += 1;
                                        }
                                        let min_fp = (st.sp as usize).max(low);
                                        let mut fp = strip_pac(st.fp);
                                        if (fp == 0 || (fp & 7) != 0 || fp < min_fp || fp + 16 > high)
                                            && depth < MAX_STACK_DEPTH
                                        {
                                            let lr = strip_pac(st.lr);
                                            if lr != 0 {
                                                pcs[depth] = lr.saturating_sub(4);
                                                depth += 1;
                                            }
                                        }
                                        while depth < MAX_STACK_DEPTH
                                            && fp != 0
                                            && (fp & 7) == 0
                                            && fp >= min_fp
                                            && fp + 16 <= high
                                        {
                                            let next_fp = strip_pac(unsafe { *(fp as *const u64) });
                                            let ret_lr = strip_pac(unsafe { *((fp + 8) as *const u64) });
                                            if ret_lr == 0 {
                                                break;
                                            }
                                            pcs[depth] = ret_lr.saturating_sub(4);
                                            depth += 1;
                                            if next_fp <= fp {
                                                break;
                                            }
                                            fp = next_fp;
                                        }
                                    }
                                }
                                #[cfg(target_arch = "x86_64")]
                                {
                                    let mut st: X86ThreadState64 = unsafe { core::mem::zeroed() };
                                    let mut scnt = X86_THREAD_STATE64_COUNT;
                                    if unsafe {
                                        thread_get_state(
                                            port,
                                            X86_THREAD_STATE64,
                                            &mut st as *mut X86ThreadState64 as *mut u32,
                                            &mut scnt,
                                        )
                                    } == 0
                                    {
                                        if st.rip != 0 {
                                            pcs[depth] = st.rip as usize;
                                            depth += 1;
                                        }
                                        let min_fp = (st.rsp as usize).max(low);
                                        let mut rbp = st.rbp as usize;
                                        while depth < MAX_STACK_DEPTH
                                            && rbp != 0
                                            && (rbp & 7) == 0
                                            && rbp >= min_fp
                                            && rbp + 16 <= high
                                        {
                                            let next_rbp = unsafe { *(rbp as *const usize) };
                                            let ret_ip = unsafe { *((rbp + 8) as *const usize) };
                                            if ret_ip == 0 {
                                                break;
                                            }
                                            pcs[depth] = ret_ip.saturating_sub(1);
                                            depth += 1;
                                            if next_rbp <= rbp {
                                                break;
                                            }
                                            rbp = next_rbp;
                                        }
                                    }
                                }
                                unsafe { thread_resume(port) };
                            }

                            let mut tidx = usize::MAX;
                            for &(t, idx) in &tid_map {
                                if t == info.tid {
                                    tidx = idx;
                                    break;
                                }
                            }
                            if tidx == usize::MAX {
                                tidx = thread_names.len();
                                tid_map.push((info.tid, tidx));
                                thread_names.push(info.name_str().to_string());
                            }
                            crate::runtime::release_profile_thread_slot(slot);

                            if depth > 0 {
                                // Weight uniformly by 1 sample so coarse 10ms Mach CPU-time ticks never skew hits.
                                records.push(tidx);
                                records.push(1);
                                records.push(depth);
                                records.extend_from_slice(&pcs[..depth]);
                                sample_count += 1;
                            }
                        }
                    }

                    RawProfile {
                        backend: "macos-mach",
                        wall_ns: started.elapsed().as_nanos() as u64,
                        sample_count,
                        records,
                        thread_names,
                    }
                })
                .map_err(|e| format!("failed to spawn macOS profiler thread: {e}"))?;

            Ok(MacSampler {
                stop,
                handle: Some(handle),
                _main_thread: main_thread,
            })
        }

        impl MacSampler {
            fn stop_and_collect(&mut self) -> RawProfile {
                self.stop.store(true, Ordering::Release);
                if let Some(h) = self.handle.take() {
                    if let Ok(prof) = h.join() {
                        return prof;
                    }
                }
                RawProfile {
                    backend: "macos-mach",
                    wall_ns: 0,
                    sample_count: 0,
                    records: Vec::new(),
                    thread_names: Vec::new(),
                }
            }

            pub fn finish(mut self) -> RawProfile {
                self.stop_and_collect()
            }
        }

        impl Drop for MacSampler {
            fn drop(&mut self) {
                let _ = self.stop_and_collect();
            }
        }

        unsafe extern "C" fn mac_sigint_handler(_sig: i32) {
            CTRLC_STOP.store(true, Ordering::Release);
        }

        pub fn install_ctrlc() -> SigAction {
            let mut prev = SigAction {
                sa_sigaction: 0,
                sa_mask: 0,
                sa_flags: 0,
            };
            unsafe {
                let act = SigAction {
                    sa_sigaction: mac_sigint_handler as *const () as usize,
                    sa_mask: 0,
                    sa_flags: 0,
                };
                let _ = sigaction(2 /* SIGINT */, &act, &mut prev);
            }
            prev
        }

        pub fn remove_ctrlc(prev: SigAction) {
            unsafe {
                let _ = sigaction(2 /* SIGINT */, &prev, ptr::null_mut());
            }
        }
    }

    pub struct SamplerGuard {
        #[cfg(windows)]
        inner: win_prof::WinSampler,
        #[cfg(target_os = "macos")]
        inner: mac_prof::MacSampler,
    }

    impl SamplerGuard {
        pub fn start(hz: u32, mode: SamplerMode) -> Result<Self, String> {
            #[cfg(windows)]
            {
                Ok(Self {
                    inner: win_prof::start(hz, mode)?,
                })
            }
            #[cfg(target_os = "macos")]
            {
                if mode == SamplerMode::WinEtw || mode == SamplerMode::WinUnwind {
                    return Err("Windows sampler mode is not available on macOS".to_string());
                }
                Ok(Self {
                    inner: mac_prof::start(hz)?,
                })
            }
            #[cfg(not(any(windows, target_os = "macos")))]
            {
                let _ = (hz, mode);
                Err("`neoc flamegraph` supports Windows and macOS only".to_string())
            }
        }

        pub fn finish(self) -> RawProfile {
            #[cfg(any(windows, target_os = "macos"))]
            {
                self.inner.finish()
            }
            #[cfg(not(any(windows, target_os = "macos")))]
            {
                RawProfile {
                    backend: "unsupported",
                    wall_ns: 0,
                    sample_count: 0,
                    records: Vec::new(),
                    thread_names: Vec::new(),
                }
            }
        }
    }

    #[cfg(windows)]
    struct SharedDbgHelp {
        proc_h: usize,
        sym_from_addr: Option<
            unsafe extern "system" fn(
                *mut core::ffi::c_void,
                u64,
                *mut u64,
                *mut DbgSymbolInfo,
            ) -> i32,
        >,
    }

    #[cfg(windows)]
    static DBGHELP_STATE: std::sync::OnceLock<std::sync::Mutex<SharedDbgHelp>> =
        std::sync::OnceLock::new();

    /// Post-run native symbol resolver (lazily initialized once per process, thread-safe).
    pub struct NativeSymbolizer;

    impl NativeSymbolizer {
        pub fn new() -> Self {
            Self
        }

        /// Resolves a native PC to `(symbol_name, module_name)`.
        pub fn resolve(&self, addr: usize) -> (String, String) {
            #[cfg(windows)]
            {
                let mut mod_name = String::new();
                let mut hmod: *mut core::ffi::c_void = ptr::null_mut();
                let mut mod_path = [0u8; 260];
                let got_mod = unsafe {
                    GetModuleHandleExA(0x06, addr as *const u8, &mut hmod) != 0 && !hmod.is_null()
                };
                if got_mod {
                    let n = unsafe {
                        GetModuleFileNameA(hmod, mod_path.as_mut_ptr(), mod_path.len() as u32)
                    } as usize;
                    let slice = &mod_path[..n.min(mod_path.len())];
                    let mut start = 0usize;
                    for (k, &b) in slice.iter().enumerate() {
                        if b == b'\\' || b == b'/' {
                            start = k + 1;
                        }
                    }
                    mod_name = String::from_utf8_lossy(&slice[start..]).into_owned();
                }

                let mtx = DBGHELP_STATE.get_or_init(|| {
                    const LOAD_LIBRARY_SEARCH_SYSTEM32: u32 = 0x0000_0800;
                    let proc_h = unsafe { GetCurrentProcess() };
                    let dbghelp = unsafe {
                        LoadLibraryExA(
                            b"dbghelp.dll\0".as_ptr(),
                            ptr::null_mut(),
                            LOAD_LIBRARY_SEARCH_SYSTEM32,
                        )
                    };
                    let mut sym_from_addr = None;
                    if !dbghelp.is_null() {
                        unsafe {
                            let set_opts = GetProcAddress(dbghelp, b"SymSetOptions\0".as_ptr());
                            let init_p = GetProcAddress(dbghelp, b"SymInitialize\0".as_ptr());
                            let from_p = GetProcAddress(dbghelp, b"SymFromAddr\0".as_ptr());
                            if !set_opts.is_null() {
                                let f: unsafe extern "system" fn(u32) -> u32 =
                                    core::mem::transmute(set_opts);
                                f(0x02); // SYMOPT_UNDNAME
                            }
                            if !init_p.is_null() {
                                let f: unsafe extern "system" fn(
                                    *mut core::ffi::c_void,
                                    *const u8,
                                    i32,
                                ) -> i32 = core::mem::transmute(init_p);
                                let mut exe_dir = [0u8; 260];
                                let elen = GetModuleFileNameA(
                                    ptr::null_mut(),
                                    exe_dir.as_mut_ptr(),
                                    259,
                                ) as usize;
                                let mut search_ptr: *const u8 = ptr::null();
                                if elen > 0 {
                                    let mut slash = 0usize;
                                    for (k, &b) in exe_dir[..elen].iter().enumerate() {
                                        if b == b'\\' || b == b'/' {
                                            slash = k;
                                        }
                                    }
                                    if slash > 0 {
                                        exe_dir[slash] = 0;
                                        search_ptr = exe_dir.as_ptr();
                                    }
                                }
                                if f(proc_h, search_ptr, 1) != 0 && !from_p.is_null() {
                                    sym_from_addr = Some(core::mem::transmute(from_p));
                                }
                            }
                        }
                    }
                    std::sync::Mutex::new(SharedDbgHelp {
                        proc_h: proc_h as usize,
                        sym_from_addr,
                    })
                });

                if let Ok(guard) = mtx.lock() {
                    if let Some(sfa) = guard.sym_from_addr {
                        let mut sinfo: DbgSymbolInfo = unsafe { core::mem::zeroed() };
                        sinfo.size_of_struct = 88;
                        sinfo.max_name_len = 255;
                        let mut disp: u64 = 0;
                        if unsafe {
                            sfa(
                                guard.proc_h as *mut core::ffi::c_void,
                                addr as u64,
                                &mut disp,
                                &mut sinfo,
                            )
                        } != 0
                            && sinfo.name_len > 0
                        {
                            let nlen = (sinfo.name_len as usize).min(sinfo.name.len());
                            let name = String::from_utf8_lossy(&sinfo.name[..nlen]).into_owned();
                            return (name, mod_name);
                        }
                    }
                }
                if !mod_name.is_empty() {
                    let rva = addr.saturating_sub(hmod as usize);
                    return (format!("{mod_name}+0x{rva:x}"), mod_name);
                }
                (format!("0x{addr:x}"), String::new())
            }
            #[cfg(target_os = "macos")]
            {
                #[repr(C)]
                struct DlInfo {
                    dli_fname: *const i8,
                    dli_fbase: *mut core::ffi::c_void,
                    dli_sname: *const i8,
                    dli_saddr: *mut core::ffi::c_void,
                }
                unsafe extern "C" {
                    fn dladdr(addr: *const core::ffi::c_void, info: *mut DlInfo) -> i32;
                }
                let mut info = DlInfo {
                    dli_fname: ptr::null(),
                    dli_fbase: ptr::null_mut(),
                    dli_sname: ptr::null(),
                    dli_saddr: ptr::null_mut(),
                };
                if unsafe { dladdr(addr as *const core::ffi::c_void, &mut info) } != 0 {
                    let mod_name = if !info.dli_fname.is_null() {
                        let cstr = unsafe { std::ffi::CStr::from_ptr(info.dli_fname) };
                        let s = cstr.to_string_lossy();
                        s.rsplit('/').next().unwrap_or(&s).to_string()
                    } else {
                        String::new()
                    };
                    if !info.dli_sname.is_null() {
                        let sname = unsafe { std::ffi::CStr::from_ptr(info.dli_sname) }
                            .to_string_lossy()
                            .into_owned();
                        return (sname, mod_name);
                    }
                    if !mod_name.is_empty() {
                        let rva = addr.saturating_sub(info.dli_fbase as usize);
                        return (format!("{mod_name}+0x{rva:x}"), mod_name);
                    }
                }
                (format!("0x{addr:x}"), String::new())
            }
            #[cfg(not(any(windows, target_os = "macos")))]
            {
                (format!("0x{addr:x}"), String::new())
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

#[derive(Clone, Copy, Debug)]
pub struct ChunkFnEntry {
    pub fn_id: usize,
    pub code_start: u32,
    pub code_len: u32,
    pub reloc_start: u32,
    pub reloc_len: u32,
    pub prolog_start: u32,
    pub prolog_size: u8,
    pub unwind_start: u32,
    pub unwind_len: u16,
    pub line_start: u32,
    pub line_len: u32,
    pub stack_bytes: u32,
    pub has_unknown_call: bool,
    pub fn_align: u16,
}

#[derive(Clone, Copy, Debug)]
pub struct ChunkThunkEntry {
    pub code_start: u32,
    pub code_len: u32,
    pub reloc_start: u32,
    pub reloc_len: u32,
    pub prolog_start: u32,
    pub prolog_size: u8,
    pub unwind_start: u32,
    pub unwind_len: u16,
    pub line_start: u32,
    pub line_len: u32,
}

#[derive(Debug, Default)]
pub struct WorkerCodeChunk {
    pub code: Vec<u8>,
    pub fn_entries: Vec<ChunkFnEntry>,
    pub thunk_entries: Vec<ChunkThunkEntry>,
    /// `(site_offset_in_chunk, target_fn_or_data, kind)`
    pub relocs: Vec<(usize, u32, RelocKind)>,
    pub rodata: Vec<Vec<u8>>,
    pub unwind_codes: Vec<u16>,
    pub line_spans: Vec<(u32, Span)>,
    pub total_spills: usize,
}

impl WorkerCodeChunk {
    pub fn clear(&mut self) {
        self.code.clear();
        self.fn_entries.clear();
        self.thunk_entries.clear();
        self.relocs.clear();
        self.rodata.clear();
        self.unwind_codes.clear();
        self.line_spans.clear();
        self.total_spills = 0;
    }
}

/// Computes reachability of user functions and worker-local thunks from `roots`
/// directly over `WorkerCodeChunk` relocations without allocating per-function `CodeBuf`s.
pub fn compute_live_in_chunks(
    chunks: &[WorkerCodeChunk],
    num_fns: usize,
    roots: &[usize],
) -> (Vec<bool>, Vec<Vec<bool>>) {
    let mut fn_loc: Vec<(u16, u32)> = vec![(u16::MAX, 0); num_fns];
    for (ci, c) in chunks.iter().enumerate() {
        for (ei, e) in c.fn_entries.iter().enumerate() {
            if e.fn_id < num_fns {
                fn_loc[e.fn_id] = (ci as u16, ei as u32);
            }
        }
    }
    let mut live_fns = vec![false; num_fns];
    let mut live_thunks: Vec<Vec<bool>> = chunks
        .iter()
        .map(|c| vec![false; c.thunk_entries.len()])
        .collect();

    // Queue entries: `(is_thunk, chunk_or_0, idx)`
    let mut q: Vec<(bool, u16, u32)> = Vec::with_capacity(roots.len() * 4 + 32);
    for &r in roots {
        if r < num_fns && !live_fns[r] {
            live_fns[r] = true;
            q.push((false, 0, r as u32));
        }
    }
    let mut qi = 0usize;
    while qi < q.len() {
        let (is_thunk, ci_u16, idx) = q[qi];
        qi += 1;
        let (ci, r_start, r_end) = if is_thunk {
            let ci = ci_u16 as usize;
            let te = chunks[ci].thunk_entries[idx as usize];
            (ci, te.reloc_start as usize, (te.reloc_start + te.reloc_len) as usize)
        } else {
            let (loc_ci, loc_ei) = fn_loc[idx as usize];
            if loc_ci == u16::MAX {
                continue;
            }
            let ci = loc_ci as usize;
            let fe = chunks[ci].fn_entries[loc_ei as usize];
            (ci, fe.reloc_start as usize, (fe.reloc_start + fe.reloc_len) as usize)
        };
        for &(_, target_id, kind) in &chunks[ci].relocs[r_start..r_end] {
            if !matches!(
                kind,
                RelocKind::X86Rel32
                    | RelocKind::Arm64Branch26
                    | RelocKind::Arm64FnAdr
                    | RelocKind::X86FnRipRel32
            ) {
                continue;
            }
            if (target_id & WORKER_THUNK_TAG) != 0 {
                let ti = (target_id & !WORKER_THUNK_TAG) as usize;
                if ti < live_thunks[ci].len() && !live_thunks[ci][ti] {
                    live_thunks[ci][ti] = true;
                    q.push((true, ci as u16, ti as u32));
                }
            } else {
                let fi = target_id as usize;
                if fi < num_fns && !live_fns[fi] {
                    live_fns[fi] = true;
                    q.push((false, 0, fi as u32));
                }
            }
        }
    }
    (live_fns, live_thunks)
}

/// Fills inter-chunk alignment padding with architecture-appropriate NOPs.
fn fill_nop_padding(arch: TargetArch, slice: &mut [u8]) {
    match arch {
        TargetArch::X86_64 => slice.fill(0x90),
        TargetArch::AArch64 => {
            let mut cur = 0usize;
            while cur + 4 <= slice.len() {
                slice[cur..cur + 4].copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                cur += 4;
            }
            if cur < slice.len() {
                slice[cur..].fill(0);
            }
        }
    }
}

/// Resolves the absolute byte target for one JIT chunk relocation (shared by direct-JIT and full linkers).
#[allow(clippy::too_many_arguments)]
fn resolve_jit_reloc_target(
    kind: RelocKind,
    target_id: u32,
    inline_ro_len: u32,
    data_base_idx: u32,
    inline_rodata: &[Vec<u8>],
    c: &WorkerCodeChunk,
    fn_offsets: &[usize],
    data_offsets: &[usize],
    jit_objc: &JitObjcSlots,
    thunk_offset: impl FnOnce(usize) -> usize,
) -> Result<Option<usize>, String> {
    let ro_blob = |tid: u32| -> &[u8] {
        if tid < inline_ro_len {
            &inline_rodata[tid as usize]
        } else {
            &c.rodata[(tid - inline_ro_len) as usize]
        }
    };
    let target = match kind {
        RelocKind::X86Rel32
        | RelocKind::Arm64Branch26
        | RelocKind::Arm64FnAdr
        | RelocKind::X86FnRipRel32 => {
            if (target_id & WORKER_THUNK_TAG) != 0 {
                thunk_offset((target_id & !WORKER_THUNK_TAG) as usize)
            } else {
                *fn_offsets
                    .get(target_id as usize)
                    .ok_or_else(|| format!("relocation to invalid fn #{target_id}"))?
            }
        }
        RelocKind::Arm64DataAdr | RelocKind::X86DataRipRel32 => {
            if target_id < inline_ro_len {
                data_offsets[target_id as usize]
            } else {
                data_offsets[(data_base_idx + (target_id - inline_ro_len)) as usize]
            }
        }
        RelocKind::Arm64ObjcSelRef | RelocKind::X86ObjcSelRef => {
            let s = cstr_bytes_as_str(ro_blob(target_id));
            jit_objc.lookup(&s, false)
        }
        RelocKind::Arm64ObjcClassRef | RelocKind::X86ObjcClassRef => {
            let s = cstr_bytes_as_str(ro_blob(target_id));
            jit_objc.lookup(&s, true)
        }
        RelocKind::Arm64ExternDataGot | RelocKind::X86ExternDataGot => {
            let s = cstr_bytes_as_str(ro_blob(target_id));
            jit_objc.lookup_ext_data(&s)
        }
        RelocKind::Arm64RuntimeBranch26 | RelocKind::X86RuntimeRel32 => return Ok(None),
    };
    Ok(Some(target))
}

/// Unified chunk linker supporting JIT, AOT, shared `@inline` rodata, and optional DCE.
pub fn link_worker_chunks_full(
    arch: TargetArch,
    chunks: &[WorkerCodeChunk],
    inline_rodata: &[Vec<u8>],
    num_fns: usize,
    entry_fn: Option<usize>,
    extern_fn_names: &[Option<&str>],
    aot: bool,
    live: Option<(&[bool], &[Vec<bool>])>,
) -> Result<LinkedProgram, String> {
    use rustc_hash::FxHashMap;
    use std::borrow::Cow;

    let inline_ro_len = inline_rodata.len() as u32;
    let code_est: usize = if let Some((live_fns, live_thunks)) = live {
        let mut total = 0usize;
        for (ci, c) in chunks.iter().enumerate() {
            for e in &c.fn_entries {
                if live_fns[e.fn_id] {
                    let align = (e.fn_align as usize).max(16);
                    total = (total + align - 1) & !(align - 1);
                    total += e.code_len as usize;
                }
            }
            for (ti, te) in c.thunk_entries.iter().enumerate() {
                if live_thunks[ci][ti] {
                    total = (total + 15) & !15;
                    total += te.code_len as usize;
                }
            }
        }
        total
    } else {
        let mut total = 0usize;
        for c in chunks {
            let max_align = c
                .fn_entries
                .iter()
                .map(|e| (e.fn_align as usize).max(16))
                .max()
                .unwrap_or(16);
            total = (total + max_align - 1) & !(max_align - 1);
            total += c.code.len();
        }
        total
    };
    let data_est: usize = inline_rodata
        .iter()
        .chain(chunks.iter().flat_map(|c| c.rodata.iter()))
        .map(|d| (d.len() + 7) & !7)
        .sum();
    let mut code = Vec::with_capacity(code_est + data_est + 256);
    let mut fn_offsets = vec![0usize; num_fns];
    let mut fn_sizes = vec![0u32; num_fns];
    let mut win64_unwinds: Vec<Win64FnUnwind> = Vec::new();
    let mut win64_unwind_codes: Vec<u16> = Vec::new();
    let mut raw_line_spans: Vec<(usize, Span)> = Vec::new();
    let mut thunk_abs_offsets: Vec<Vec<usize>> = Vec::with_capacity(chunks.len());
    // Flat L1-hot list of live reloc ranges: `(chunk_idx, abs_base, local_start, reloc_start, reloc_end)`.
    let mut live_spans: Vec<(u16, usize, usize, u32, u32)> = Vec::with_capacity(num_fns);

    if let Some((live_fns, live_thunks)) = live {
        for (ci, c) in chunks.iter().enumerate() {
            for e in &c.fn_entries {
                if !live_fns[e.fn_id] {
                    continue;
                }
                let align_mask = (e.fn_align as usize).max(16) - 1;
                let target_len = (code.len() + align_mask) & !align_mask;
                if target_len > code.len() {
                    match arch {
                        TargetArch::X86_64 => code.resize(target_len, 0x90),
                        TargetArch::AArch64 => {
                            let nops = (target_len - code.len()) / 4;
                            code.reserve(target_len - code.len());
                            for _ in 0..nops {
                                code.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
                            }
                        }
                    }
                }
                let abs_base = code.len();
                fn_offsets[e.fn_id] = abs_base;
                fn_sizes[e.fn_id] = e.code_len;
                let s = e.code_start as usize;
                code.extend_from_slice(&c.code[s..s + e.code_len as usize]);
                if e.unwind_len > 0 {
                    let cs = win64_unwind_codes.len() as u32;
                    let us = e.unwind_start as usize;
                    win64_unwind_codes
                        .extend_from_slice(&c.unwind_codes[us..us + e.unwind_len as usize]);
                    win64_unwinds.push(Win64FnUnwind {
                        begin_off: abs_base as u32 + e.prolog_start,
                        end_off: abs_base as u32 + e.code_len,
                        prolog_size: e.prolog_size,
                        codes_start: cs,
                        codes_len: e.unwind_len,
                    });
                }
                if e.line_len > 0 {
                    let ls = e.line_start as usize;
                    for &(lo, sp) in &c.line_spans[ls..ls + e.line_len as usize] {
                        raw_line_spans.push((abs_base + lo as usize, sp));
                    }
                }
                if e.reloc_len != 0 {
                    live_spans.push((
                        ci as u16,
                        abs_base,
                        s,
                        e.reloc_start,
                        e.reloc_start + e.reloc_len,
                    ));
                }
            }
            let mut t_offs = vec![0usize; c.thunk_entries.len()];
            for (ti, te) in c.thunk_entries.iter().enumerate() {
                if !live_thunks[ci][ti] {
                    continue;
                }
                while code.len() & 15 != 0 {
                    match arch {
                        TargetArch::X86_64 => code.push(0x90),
                        TargetArch::AArch64 => {
                            code.extend_from_slice(&0xD503_201Fu32.to_le_bytes())
                        }
                    }
                }
                let abs_base = code.len();
                t_offs[ti] = abs_base;
                let s = te.code_start as usize;
                code.extend_from_slice(&c.code[s..s + te.code_len as usize]);
                if te.unwind_len > 0 {
                    let cs = win64_unwind_codes.len() as u32;
                    let us = te.unwind_start as usize;
                    win64_unwind_codes
                        .extend_from_slice(&c.unwind_codes[us..us + te.unwind_len as usize]);
                    win64_unwinds.push(Win64FnUnwind {
                        begin_off: abs_base as u32 + te.prolog_start,
                        end_off: abs_base as u32 + te.code_len,
                        prolog_size: te.prolog_size,
                        codes_start: cs,
                        codes_len: te.unwind_len,
                    });
                }
                if te.line_len > 0 {
                    let ls = te.line_start as usize;
                    for &(lo, sp) in &c.line_spans[ls..ls + te.line_len as usize] {
                        raw_line_spans.push((abs_base + lo as usize, sp));
                    }
                }
                if te.reloc_len != 0 {
                    live_spans.push((
                        ci as u16,
                        abs_base,
                        s,
                        te.reloc_start,
                        te.reloc_start + te.reloc_len,
                    ));
                }
            }
            thunk_abs_offsets.push(t_offs);
        }
    } else {
        for (ci, c) in chunks.iter().enumerate() {
            let max_align = c
                .fn_entries
                .iter()
                .map(|e| (e.fn_align as usize).max(16))
                .max()
                .unwrap_or(16);
            let align_mask = max_align - 1;
            let target_len = (code.len() + align_mask) & !align_mask;
            if target_len > code.len() {
                match arch {
                    TargetArch::X86_64 => code.resize(target_len, 0x90),
                    TargetArch::AArch64 => {
                        let nops = (target_len - code.len()) / 4;
                        code.reserve(target_len - code.len());
                        for _ in 0..nops {
                            code.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
                        }
                    }
                }
            }
            let base = code.len();
            code.extend_from_slice(&c.code);
            let uw_code_base = win64_unwind_codes.len() as u32;
            win64_unwind_codes.extend_from_slice(&c.unwind_codes);
            for e in &c.fn_entries {
                let abs_base = base + e.code_start as usize;
                fn_offsets[e.fn_id] = abs_base;
                fn_sizes[e.fn_id] = e.code_len;
                if e.unwind_len > 0 {
                    win64_unwinds.push(Win64FnUnwind {
                        begin_off: abs_base as u32 + e.prolog_start,
                        end_off: abs_base as u32 + e.code_len,
                        prolog_size: e.prolog_size,
                        codes_start: uw_code_base + e.unwind_start,
                        codes_len: e.unwind_len,
                    });
                }
                if e.line_len > 0 {
                    let ls = e.line_start as usize;
                    for &(lo, sp) in &c.line_spans[ls..ls + e.line_len as usize] {
                        raw_line_spans.push((abs_base + lo as usize, sp));
                    }
                }
            }
            let mut t_offs = Vec::with_capacity(c.thunk_entries.len());
            for te in &c.thunk_entries {
                let abs_base = base + te.code_start as usize;
                t_offs.push(abs_base);
                if te.unwind_len > 0 {
                    win64_unwinds.push(Win64FnUnwind {
                        begin_off: abs_base as u32 + te.prolog_start,
                        end_off: abs_base as u32 + te.code_len,
                        prolog_size: te.prolog_size,
                        codes_start: uw_code_base + te.unwind_start,
                        codes_len: te.unwind_len,
                    });
                }
                if te.line_len > 0 {
                    let ls = te.line_start as usize;
                    for &(lo, sp) in &c.line_spans[ls..ls + te.line_len as usize] {
                        raw_line_spans.push((abs_base + lo as usize, sp));
                    }
                }
            }
            thunk_abs_offsets.push(t_offs);
            if !c.relocs.is_empty() {
                live_spans.push((ci as u16, base, 0, 0, c.relocs.len() as u32));
            }
        }
    }

    let mut data_offsets = Vec::with_capacity(
        inline_rodata.len() + chunks.iter().map(|c| c.rodata.len()).sum::<usize>(),
    );
    for blob in inline_rodata {
        while code.len() & 7 != 0 {
            code.push(0);
        }
        data_offsets.push(code.len());
        code.extend_from_slice(blob);
    }
    let mut data_base_indices = Vec::with_capacity(chunks.len());
    for c in chunks {
        data_base_indices.push(data_offsets.len() as u32);
        for blob in &c.rodata {
            while code.len() & 7 != 0 {
                code.push(0);
            }
            data_offsets.push(code.len());
            code.extend_from_slice(blob);
        }
    }

    let mut jit_objc = JitObjcSlots::new();
    let mut objc_selref_patches: Vec<(usize, String)> = Vec::new();
    let mut objc_classref_patches: Vec<(usize, String)> = Vec::new();
    let mut extern_data_patches: Vec<(usize, String)> = Vec::new();
    let mut imports: Vec<ImportEntry> = Vec::new();
    let mut rt_stubs = [usize::MAX; crate::runtime::RuntimeFn::ALL.len()];
    let mut ext_stubs: FxHashMap<Cow<'_, str>, usize> = FxHashMap::default();

    if !aot {
        let mut cursor = code.len();
        for &(ci_u16, _, _, rs, re) in &live_spans {
            let c = &chunks[ci_u16 as usize];
            for &(_, target_id, kind) in &c.relocs[rs as usize..re as usize] {
                jit_objc.record_reloc(kind, target_id, inline_rodata, &c.rodata, &mut cursor);
            }
        }
        jit_objc.append_to_vec(&mut code);
    } else {
        for &(ci_u16, _, _, rs, re) in &live_spans {
            let c = &chunks[ci_u16 as usize];
            for &(_, target_id, kind) in &c.relocs[rs as usize..re as usize] {
                match kind {
                    RelocKind::Arm64RuntimeBranch26 | RelocKind::X86RuntimeRel32 => {
                        let rt = u16::try_from(target_id)
                            .ok()
                            .and_then(crate::runtime::RuntimeFn::from_u16)
                            .ok_or_else(|| format!("invalid runtime fn id #{target_id}"))?;
                        let slot = &mut rt_stubs[target_id as usize];
                        if *slot == usize::MAX {
                            let sym = rt.symbol_name();
                            let off = if let Some(&existing) = ext_stubs.get(sym) {
                                existing
                            } else {
                                let stub_off = emit_aot_stub(arch, &mut code);
                                let lib = classify_import_lib(sym);
                                imports.push(ImportEntry {
                                    name: sym.to_string(),
                                    lib,
                                    stub_offset: stub_off,
                                });
                                ext_stubs.insert(Cow::Borrowed(sym), stub_off);
                                stub_off
                            };
                            *slot = off;
                        }
                    }
                    RelocKind::Arm64Branch26
                    | RelocKind::X86Rel32
                    | RelocKind::Arm64FnAdr
                    | RelocKind::X86FnRipRel32
                        if (target_id & WORKER_THUNK_TAG) == 0 =>
                    {
                        if let Some(Some(ext_name)) = extern_fn_names.get(target_id as usize) {
                            let sym = *ext_name;
                            let stub_off = if let Some(&existing) = ext_stubs.get(sym) {
                                existing
                            } else {
                                let off = emit_aot_stub(arch, &mut code);
                                imports.push(ImportEntry {
                                    name: sym.to_string(),
                                    lib: classify_import_lib(sym),
                                    stub_offset: off,
                                });
                                ext_stubs.insert(Cow::Borrowed(sym), off);
                                off
                            };
                            fn_offsets[target_id as usize] = stub_off;
                        }
                    }
                    _ => {}
                }
            }
        }
    }

    for &(ci_u16, abs_base, local_start, rs, re) in &live_spans {
        let ci = ci_u16 as usize;
        let c = &chunks[ci];
        let data_base_idx = data_base_indices[ci];
        for &(site_local, target_id, kind) in &c.relocs[rs as usize..re as usize] {
            let site = abs_base + (site_local - local_start);
            if !aot {
                let Some(target) = resolve_jit_reloc_target(
                    kind,
                    target_id,
                    inline_ro_len,
                    data_base_idx,
                    inline_rodata,
                    c,
                    &fn_offsets,
                    &data_offsets,
                    &jit_objc,
                    |ti| thunk_abs_offsets[ci][ti],
                )?
                else {
                    continue;
                };
                patch_reloc(&mut code, site, site, target, kind)?;
                continue;
            }
            let target = match kind {
                RelocKind::X86Rel32
                | RelocKind::Arm64Branch26
                | RelocKind::Arm64FnAdr
                | RelocKind::X86FnRipRel32 => {
                    if (target_id & WORKER_THUNK_TAG) != 0 {
                        thunk_abs_offsets[ci][(target_id & !WORKER_THUNK_TAG) as usize]
                    } else {
                        *fn_offsets
                            .get(target_id as usize)
                            .ok_or_else(|| format!("relocation to invalid fn #{target_id}"))?
                    }
                }
                RelocKind::X86RuntimeRel32 | RelocKind::Arm64RuntimeBranch26 => *rt_stubs
                    .get(target_id as usize)
                    .filter(|&&v| v != usize::MAX)
                    .ok_or_else(|| format!("invalid runtime fn id #{target_id}"))?,
                RelocKind::Arm64DataAdr | RelocKind::X86DataRipRel32 => {
                    if target_id < inline_ro_len {
                        data_offsets[target_id as usize]
                    } else {
                        data_offsets[(data_base_idx + (target_id - inline_ro_len)) as usize]
                    }
                }
                RelocKind::Arm64ObjcSelRef | RelocKind::X86ObjcSelRef => {
                    let blob = if target_id < inline_ro_len {
                        &inline_rodata[target_id as usize]
                    } else {
                        &c.rodata[(target_id - inline_ro_len) as usize]
                    };
                    objc_selref_patches.push((site, cstr_bytes_as_str(blob).into_owned()));
                    continue;
                }
                RelocKind::Arm64ObjcClassRef | RelocKind::X86ObjcClassRef => {
                    let blob = if target_id < inline_ro_len {
                        &inline_rodata[target_id as usize]
                    } else {
                        &c.rodata[(target_id - inline_ro_len) as usize]
                    };
                    objc_classref_patches.push((site, cstr_bytes_as_str(blob).into_owned()));
                    continue;
                }
                RelocKind::Arm64ExternDataGot | RelocKind::X86ExternDataGot => {
                    let blob = if target_id < inline_ro_len {
                        &inline_rodata[target_id as usize]
                    } else {
                        &c.rodata[(target_id - inline_ro_len) as usize]
                    };
                    let name = cstr_bytes_as_str(blob);
                    if !ext_stubs.contains_key(name.as_ref()) {
                        imports.push(ImportEntry {
                            name: name.as_ref().to_string(),
                            lib: classify_import_lib(&name),
                            stub_offset: usize::MAX,
                        });
                        ext_stubs.insert(name.clone(), usize::MAX);
                    }
                    extern_data_patches.push((site, name.into_owned()));
                    continue;
                }
            };
            patch_reloc(&mut code, site, site, target, kind)?;
        }
    }

    let entry_offset = entry_fn.and_then(|i| fn_offsets.get(i).copied());
    Ok(LinkedProgram {
        arch,
        code,
        fn_offsets,
        fn_sizes,
        entry_offset,
        imports,
        fn_symbols: Vec::new(),
        line_entries: Vec::new(),
        raw_line_spans,
        win64_unwinds,
        win64_unwind_codes,
        source_files: Vec::new(),
        link_libs: Vec::new(),
        objc_selectors: Vec::new(),
        objc_classes: Vec::new(),
        objc_selref_patches,
        objc_classref_patches,
        extern_data_patches,
    })
}

// ---------------------------------------------------------------------------
// Phase 6: AOT Mach-O / PE Emitters
// ---------------------------------------------------------------------------

/// Minimal pure-Rust SHA-256 (FIPS 180-4) used for self-contained Mach-O ad-hoc
/// `LC_CODE_SIGNATURE` generation (zero external `codesign` or `cc`/`ld` required).
fn sha256(data: &[u8]) -> [u8; 32] {
    if let Some(digest) = crate::runtime::hash::sha256_hw(data) {
        return digest;
    }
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

    let chunks = data.chunks_exact(64);
    let rem = chunks.remainder();
    let mut tail = [0u8; 128];
    tail[..rem.len()].copy_from_slice(rem);
    tail[rem.len()] = 0x80;
    let tail_len = if rem.len() < 56 { 64 } else { 128 };
    let bit_len = (data.len() as u64) * 8;
    tail[tail_len - 8..tail_len].copy_from_slice(&bit_len.to_be_bytes());

    let mut w = [0u32; 64];
    for chunk in chunks.chain(tail[..tail_len].chunks_exact(64)) {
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

fn push_macho_header(
    out: &mut Vec<u8>,
    arch: TargetArch,
    filetype: u32,
    ncmds: u32,
    sizeofcmds: u32,
    flags: u32,
) {
    let (cputype, cpusubtype): (u32, u32) = match arch {
        TargetArch::AArch64 => (0x0100_000C, 0), // CPU_TYPE_ARM64
        TargetArch::X86_64 => (0x0100_0007, 3),  // CPU_TYPE_X86_64
    };
    out.extend_from_slice(&0xFEED_FACFu32.to_le_bytes()); // MH_MAGIC_64
    out.extend_from_slice(&cputype.to_le_bytes());
    out.extend_from_slice(&cpusubtype.to_le_bytes());
    out.extend_from_slice(&filetype.to_le_bytes());
    out.extend_from_slice(&ncmds.to_le_bytes());
    out.extend_from_slice(&sizeofcmds.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes());
}

#[allow(clippy::too_many_arguments)]
fn push_macho_segment(
    out: &mut Vec<u8>,
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    nsects: u32,
) {
    let cmdsize = 72 + nsects * 80;
    out.extend_from_slice(&0x19u32.to_le_bytes()); // LC_SEGMENT_64
    out.extend_from_slice(&cmdsize.to_le_bytes());
    let mut sn = [0u8; 16];
    let b = name.as_bytes();
    sn[..b.len().min(16)].copy_from_slice(&b[..b.len().min(16)]);
    out.extend_from_slice(&sn);
    out.extend_from_slice(&vmaddr.to_le_bytes());
    out.extend_from_slice(&vmsize.to_le_bytes());
    out.extend_from_slice(&fileoff.to_le_bytes());
    out.extend_from_slice(&filesize.to_le_bytes());
    out.extend_from_slice(&maxprot.to_le_bytes());
    out.extend_from_slice(&initprot.to_le_bytes());
    out.extend_from_slice(&nsects.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
}

#[allow(clippy::too_many_arguments)]
fn push_macho_section(
    out: &mut Vec<u8>,
    sect: &str,
    seg: &str,
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    reloff: u32,
    nreloc: u32,
    flags: u32,
) {
    let mut sname = [0u8; 16];
    sname[..sect.len().min(16)].copy_from_slice(&sect.as_bytes()[..sect.len().min(16)]);
    let mut gname = [0u8; 16];
    gname[..seg.len().min(16)].copy_from_slice(&seg.as_bytes()[..seg.len().min(16)]);
    out.extend_from_slice(&sname);
    out.extend_from_slice(&gname);
    out.extend_from_slice(&addr.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&align.to_le_bytes());
    out.extend_from_slice(&reloff.to_le_bytes());
    out.extend_from_slice(&nreloc.to_le_bytes());
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&[0u8; 12]); // reserved1..3
}

fn push_macho_sym(
    nlist: &mut Vec<u8>,
    strtab: &mut Vec<u8>,
    sym_count: &mut u32,
    name: &str,
    n_type: u8,
    n_sect: u8,
    n_value: u64,
) -> u32 {
    let idx = *sym_count;
    let strx = strtab.len() as u32;
    strtab.push(b'_');
    strtab.extend_from_slice(name.as_bytes());
    strtab.push(0);
    nlist.extend_from_slice(&strx.to_le_bytes()); // n_strx
    nlist.push(n_type);
    nlist.push(n_sect);
    nlist.extend_from_slice(&0u16.to_le_bytes()); // n_desc
    nlist.extend_from_slice(&n_value.to_le_bytes());
    *sym_count += 1;
    idx
}

fn push_macho_build_version(out: &mut Vec<u8>, minos: u32, sdk: u32) {
    out.extend_from_slice(&0x32u32.to_le_bytes()); // LC_BUILD_VERSION
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // PLATFORM_MACOS
    out.extend_from_slice(&minos.to_le_bytes());
    out.extend_from_slice(&sdk.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // ntools
}

fn push_macho_symtab(out: &mut Vec<u8>, symoff: u32, nsyms: u32, stroff: u32, strsize: u32) {
    out.extend_from_slice(&0x02u32.to_le_bytes()); // LC_SYMTAB
    out.extend_from_slice(&24u32.to_le_bytes());
    out.extend_from_slice(&symoff.to_le_bytes());
    out.extend_from_slice(&nsyms.to_le_bytes());
    out.extend_from_slice(&stroff.to_le_bytes());
    out.extend_from_slice(&strsize.to_le_bytes());
}

fn push_macho_dylib(out: &mut Vec<u8>, path: &str, compat: u32, cur: u32) {
    push_macho_dylib_cmd(out, path, false, compat, cur);
}

fn push_macho_dylib_cmd(out: &mut Vec<u8>, path: &str, weak: bool, compat: u32, cur: u32) {
    let cmdsize = align_up_usize(24 + path.len() + 1, 8) as u32;
    let cmd: u32 = if weak { 0x8000_0018 } else { 0x0C }; // LC_LOAD_WEAK_DYLIB / LC_LOAD_DYLIB
    out.extend_from_slice(&cmd.to_le_bytes());
    out.extend_from_slice(&cmdsize.to_le_bytes());
    out.extend_from_slice(&24u32.to_le_bytes()); // name.offset
    out.extend_from_slice(&2u32.to_le_bytes()); // timestamp
    out.extend_from_slice(&cur.to_le_bytes());
    out.extend_from_slice(&compat.to_le_bytes());
    out.extend_from_slice(path.as_bytes());
    out.push(0);
    while out.len() & 7 != 0 {
        out.push(0);
    }
}

fn push_macho_rpath(out: &mut Vec<u8>, path: &str) {
    let cmdsize = align_up_usize(12 + path.len() + 1, 8) as u32;
    out.extend_from_slice(&0x8000_001Cu32.to_le_bytes()); // LC_RPATH
    out.extend_from_slice(&cmdsize.to_le_bytes());
    out.extend_from_slice(&12u32.to_le_bytes()); // path.offset
    out.extend_from_slice(path.as_bytes());
    out.push(0);
    while out.len() & 7 != 0 {
        out.push(0);
    }
}

pub(crate) fn resolve_macho_link_path(target: &str) -> String {
    if target.starts_with('/') || target.starts_with("@rpath/") || target.starts_with("@loader_path/") || target.starts_with("@executable_path/") {
        return target.to_string();
    }
    if let Some(stem) = target.strip_suffix(".framework") {
        return format!("/System/Library/Frameworks/{stem}.framework/{stem}");
    }
    if target == "objc" {
        return "/usr/lib/libobjc.A.dylib".to_string();
    }
    if target.ends_with(".dylib") {
        return format!("/usr/lib/{target}");
    }
    format!("/usr/lib/lib{target}.dylib")
}

/// Emits a self-contained, directly runnable 64-bit Mach-O executable (`MH_EXECUTE`)
/// for macOS ARM64 or x86-64 with ZERO external linker (`cc`/`ld`) or `codesign` tool.
pub fn emit_macho_64(prog: &LinkedProgram) -> Vec<u8> {
    emit_macho_64_with_runtime(prog, None)
}

/// Emits a directly runnable 64-bit Mach-O executable, binding any `ImportLib::Runtime`
/// imports to `rt_dylib_path` (defaulting to `@executable_path/libneoc.dylib`).
pub fn emit_macho_64_with_runtime(prog: &LinkedProgram, rt_dylib_path: Option<&str>) -> Vec<u8> {
    emit_macho_64_with_runtime_and_rpaths(prog, rt_dylib_path, &[], &[])
}

/// Emits a directly runnable 64-bit Mach-O executable with zero external linker (`cc`/`ld`)
/// or `codesign`, binding `ImportLib::Runtime` imports to `rt_dylib_path`, embedding
/// `LC_RPATH` entries, and adding any extra `--load` libraries.
pub fn emit_macho_64_with_runtime_and_rpaths(
    prog: &LinkedProgram,
    rt_dylib_path: Option<&str>,
    rpaths: &[&str],
    extra_libs: &[String],
) -> Vec<u8> {
    const PAGE_SIZE: u64 = 0x4000;
    const TEXT_VMADDR: u64 = 0x1_0000_0000;
    const TEXT_OFF: u64 = 0x4000;

    let has_imports = !prog.imports.is_empty();
    let needs_runtime_dylib = prog.imports.iter().any(|i| i.lib == ImportLib::Runtime);
    let rt_path = rt_dylib_path.unwrap_or("@executable_path/libneort.dylib");

    // Collect deduplicated selector and foreign class tables strictly from live AOT patch sites
    // (avoiding dead/protocol-only declarations like `NSDraggingInfo` that have no `_OBJC_CLASS_$_` symbol),
    // preserving each class's `@link` framework metadata from `prog.objc_classes`.
    let mut objc_sels: Vec<String> = Vec::new();
    let mut objc_sel_idx: FxHashMap<&str, usize> = FxHashMap::default();
    for (_, sel) in &prog.objc_selref_patches {
        if !objc_sel_idx.contains_key(sel.as_str()) {
            let idx = objc_sels.len();
            objc_sel_idx.insert(sel.as_str(), idx);
            objc_sels.push(sel.clone());
        }
    }
    let mut cls_lib_map: FxHashMap<&str, Option<&str>> = FxHashMap::default();
    for (c, lib) in &prog.objc_classes {
        cls_lib_map.insert(c.as_str(), lib.as_deref());
    }
    let mut objc_clss: Vec<(String, Option<String>)> = Vec::new();
    let mut objc_cls_idx: FxHashMap<&str, usize> = FxHashMap::default();
    for (_, cls) in &prog.objc_classref_patches {
        if !objc_cls_idx.contains_key(cls.as_str()) {
            let idx = objc_clss.len();
            objc_cls_idx.insert(cls.as_str(), idx);
            let lib = cls_lib_map
                .get(cls.as_str())
                .and_then(|o| *o)
                .map(str::to_string);
            objc_clss.push((cls.clone(), lib));
        }
    }

    // Build ordered `LC_LOAD_DYLIB` table so chained fixup ordinals match load commands 1:1.
    // Ordinal 1 = libSystem.B.dylib, ordinal 2 (if needed) = runtime dylib, followed by `@link` libs.
    let mut extra_dylibs: Vec<(String, String, bool)> = Vec::new(); // (raw_target, resolved_path, weak)
    for (target, weak) in &prog.link_libs {
        let resolved = resolve_macho_link_path(target);
        if !extra_dylibs.iter().any(|(_, r, _)| r == &resolved) {
            extra_dylibs.push((target.clone(), resolved, *weak));
        }
    }
    for target in extra_libs {
        let resolved = resolve_macho_link_path(target);
        if !extra_dylibs.iter().any(|(_, r, _)| r == &resolved) {
            extra_dylibs.push((target.clone(), resolved, false));
        }
    }
    for imp in &prog.imports {
        if let ImportLib::Named(ref target) = imp.lib {
            let resolved = resolve_macho_link_path(target);
            if !extra_dylibs.iter().any(|(_, r, _)| r == &resolved) {
                extra_dylibs.push((target.clone(), resolved, false));
            }
        }
    }
    if (!objc_sels.is_empty() || !objc_clss.is_empty())
        && !extra_dylibs.iter().any(|(_, r, _)| r == "/usr/lib/libobjc.A.dylib")
    {
        extra_dylibs.push((
            "libobjc.A.dylib".to_string(),
            "/usr/lib/libobjc.A.dylib".to_string(),
            false,
        ));
    }
    let extra_ord_base: u32 = if needs_runtime_dylib { 3 } else { 2 };
    let resolve_named_ord = |target: &str| -> u32 {
        let resolved = resolve_macho_link_path(target);
        extra_dylibs
            .iter()
            .position(|(raw, r, _)| raw == target || r == &resolved)
            .map(|i| extra_ord_base + i as u32)
            .unwrap_or(1)
    };
    let libobjc_ord: u32 = resolve_named_ord("libobjc.A.dylib");

    let has_objc = !objc_sels.is_empty() || !objc_clss.is_empty();
    let mut objc_methname_bytes: Vec<u8> = Vec::new();
    let mut objc_methname_offs: Vec<u64> = Vec::with_capacity(objc_sels.len());
    if has_objc {
        for sel in &objc_sels {
            objc_methname_offs.push(objc_methname_bytes.len() as u64);
            objc_methname_bytes.extend_from_slice(sel.as_bytes());
            objc_methname_bytes.push(0);
        }
        if objc_methname_bytes.is_empty() {
            objc_methname_bytes.push(0);
        }
    }

    let text_size = prog.code.len() as u64;
    let methname_fileoff = align_up_u64(TEXT_OFF + text_size, 8);
    let text_end_off = if has_objc {
        methname_fileoff + objc_methname_bytes.len() as u64
    } else {
        TEXT_OFF + text_size
    };
    let text_seg_size = align_up_u64(text_end_off, PAGE_SIZE);

    let data_vmaddr = TEXT_VMADDR + text_seg_size;
    let data_fileoff = text_seg_size;
    let got_size = (prog.imports.len() as u64) * 8;
    let data_seg_size = if has_imports {
        align_up_u64(got_size.max(8), PAGE_SIZE)
    } else {
        0
    };

    // Build `__DATA` ObjC sections (`__objc_selrefs`, `__objc_classrefs`, `__objc_imageinfo`)
    // with real `dyld_chained_ptr_64_offset` rebases (`__objc_selrefs`) and binds (`__objc_classrefs`).
    let objc_data_vmaddr = data_vmaddr + data_seg_size;
    let objc_data_fileoff = data_fileoff + data_seg_size;
    let mut objc_data_bytes: Vec<u8> = Vec::new();
    let selrefs_off = 0u64;
    let selrefs_size = (objc_sels.len() as u64) * 8;
    let classrefs_off = selrefs_size;
    let classrefs_size = (objc_clss.len() as u64) * 8;
    let imageinfo_off = classrefs_off + classrefs_size;
    let imageinfo_size = 8u64;
    let objc_ptr_count = objc_sels.len() + objc_clss.len();
    let objc_fixup_pages = if objc_ptr_count > 0 {
        (((objc_ptr_count as u64) * 8 + PAGE_SIZE - 1) / PAGE_SIZE) as usize
    } else {
        0
    };
    let has_chained_fixups = has_imports || objc_ptr_count > 0;
    let entries_per_page = (PAGE_SIZE / 8) as usize;
    let objc_class_imp_base = prog.imports.len();
    if has_objc {
        for i in 0..objc_ptr_count {
            let has_next_in_page =
                (i + 1 < objc_ptr_count) && ((i + 1) % entries_per_page != 0);
            let next: u64 = if has_next_in_page { 2 } else { 0 }; // 4-byte stride -> 8 bytes = 2
            let word: u64 = if i < objc_sels.len() {
                // `dyld_chained_ptr_64_rebase` (offset from image base `TEXT_VMADDR`, bind = 0)
                let target = methname_fileoff + objc_methname_offs[i];
                (target & 0xF_FFFF_FFFF) | ((next & 0xFFF) << 51)
            } else {
                // `dyld_chained_ptr_64_bind` to `_OBJC_CLASS_$_<Name>` (bind = 1)
                let imp_idx = objc_class_imp_base + (i - objc_sels.len());
                (imp_idx as u64 & 0xFF_FFFF) | ((next & 0xFFF) << 51) | (1u64 << 63)
            };
            objc_data_bytes.extend_from_slice(&word.to_le_bytes());
        }
        // `__objc_imageinfo`: version = 0, flags = 0x40 (ObjC ABI v2)
        objc_data_bytes.extend_from_slice(&0u32.to_le_bytes());
        objc_data_bytes.extend_from_slice(&0x40u32.to_le_bytes());
    }
    let objc_data_seg_size = if has_objc {
        align_up_u64(objc_data_bytes.len().max(8) as u64, PAGE_SIZE)
    } else {
        0
    };

    // Build `__DATA_CONST.__got` with `dyld_chained_ptr_64_bind` entries.
    let mut got_bytes = Vec::new();
    let got_pages = if has_imports {
        ((got_size + PAGE_SIZE - 1) / PAGE_SIZE) as usize
    } else {
        0
    };
    if has_imports {
        got_bytes.reserve(prog.imports.len() * 8);
        for i in 0..prog.imports.len() {
            let has_next_in_page =
                (i + 1 < prog.imports.len()) && ((i + 1) % entries_per_page != 0);
            let next: u64 = if has_next_in_page { 2 } else { 0 };
            let word: u64 = (i as u64 & 0xFF_FFFF) | ((next & 0xFFF) << 51) | (1u64 << 63);
            got_bytes.extend_from_slice(&word.to_le_bytes());
        }
    }

    // Build `LC_DYLD_CHAINED_FIXUPS` payload for both `__DATA_CONST.__got` and `__DATA.__objc_*`.
    let mut chained_fixups = Vec::new();
    if has_chained_fixups {
        let mut sym_strings: Vec<u8> = vec![0]; // offset 0 = empty string
        let mut import_entries: Vec<u32> = Vec::with_capacity(prog.imports.len() + objc_clss.len());
        for imp in &prog.imports {
            let name_off = sym_strings.len() as u32;
            sym_strings.push(b'_'); // Mach-O C symbol prefix
            sym_strings.extend_from_slice(imp.name.as_bytes());
            sym_strings.push(0);
            let lib_ord: u32 = match &imp.lib {
                ImportLib::System => 1,
                ImportLib::Runtime => 2,
                ImportLib::Named(target) => resolve_named_ord(target),
            };
            import_entries.push((lib_ord & 0xFF) | ((name_off & 0x7F_FFFF) << 9));
        }
        for (cls_name, cls_lib) in &objc_clss {
            let name_off = sym_strings.len() as u32;
            sym_strings.extend_from_slice(b"_OBJC_CLASS_$_");
            sym_strings.extend_from_slice(cls_name.as_bytes());
            sym_strings.push(0);
            let lib_ord = match cls_lib.as_deref() {
                Some(t) => resolve_named_ord(t),
                None => libobjc_ord,
            };
            import_entries.push((lib_ord & 0xFF) | ((name_off & 0x7F_FFFF) << 9));
        }

        let build_seg_starts = |seg_vm_off: u64, pages: usize| -> Vec<u8> {
            let mut s = Vec::new();
            let seg_starts_size = align_up_usize(22 + pages * 2, 4) as u32;
            s.extend_from_slice(&seg_starts_size.to_le_bytes());
            s.extend_from_slice(&(PAGE_SIZE as u16).to_le_bytes());
            s.extend_from_slice(&6u16.to_le_bytes()); // DYLD_CHAINED_PTR_64_OFFSET
            s.extend_from_slice(&seg_vm_off.to_le_bytes());
            s.extend_from_slice(&0u32.to_le_bytes()); // max_valid_pointer
            s.extend_from_slice(&(pages as u16).to_le_bytes());
            for _ in 0..pages {
                s.extend_from_slice(&0u16.to_le_bytes());
            }
            while s.len() < seg_starts_size as usize {
                s.push(0);
            }
            s
        };

        let got_starts = if has_imports {
            build_seg_starts(data_vmaddr - TEXT_VMADDR, got_pages)
        } else {
            Vec::new()
        };
        let objc_starts = if objc_fixup_pages > 0 {
            build_seg_starts(objc_data_vmaddr - TEXT_VMADDR, objc_fixup_pages)
        } else {
            Vec::new()
        };

        // Segments in order: __PAGEZERO, __TEXT, [__DATA_CONST], [__DATA], __LINKEDIT.
        let seg_count: u32 = 3 + u32::from(has_imports) + u32::from(has_objc);
        let header_size = 4 + seg_count * 4;
        let got_starts_off = if has_imports { header_size } else { 0 };
        let objc_starts_off = if objc_fixup_pages > 0 {
            header_size + got_starts.len() as u32
        } else {
            0
        };
        let mut starts_in_img = Vec::new();
        starts_in_img.extend_from_slice(&seg_count.to_le_bytes());
        starts_in_img.extend_from_slice(&0u32.to_le_bytes()); // __PAGEZERO
        starts_in_img.extend_from_slice(&0u32.to_le_bytes()); // __TEXT
        if has_imports {
            starts_in_img.extend_from_slice(&got_starts_off.to_le_bytes()); // __DATA_CONST
        }
        if has_objc {
            starts_in_img.extend_from_slice(&objc_starts_off.to_le_bytes()); // __DATA
        }
        starts_in_img.extend_from_slice(&0u32.to_le_bytes()); // __LINKEDIT
        starts_in_img.extend_from_slice(&got_starts);
        starts_in_img.extend_from_slice(&objc_starts);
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
    if prog.fn_symbols.is_empty() {
        if let Some(entry_off) = prog.entry_offset {
            push_macho_sym(
                &mut nlist_bytes,
                &mut strtab_bytes,
                &mut sym_count,
                "main",
                0x0F,
                1,
                TEXT_VMADDR + TEXT_OFF + entry_off as u64,
            );
        }
    } else {
        for (name, off) in &prog.fn_symbols {
            push_macho_sym(
                &mut nlist_bytes,
                &mut strtab_bytes,
                &mut sym_count,
                name,
                0x0F,
                1,
                TEXT_VMADDR + TEXT_OFF + *off as u64,
            );
        }
    }
    while strtab_bytes.len() & 7 != 0 {
        strtab_bytes.push(0);
    }

    // Compute exact `__LINKEDIT` offsets.
    let linkedit_vmaddr = objc_data_vmaddr + objc_data_seg_size;
    let linkedit_fileoff = objc_data_fileoff + objc_data_seg_size;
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
    let mut cmds: Vec<u8> = Vec::with_capacity(1024);
    let mut ncmds = 0u32;

    // 1. __PAGEZERO
    push_macho_segment(&mut cmds, "__PAGEZERO", 0, TEXT_VMADDR, 0, 0, 0, 0, 0);
    ncmds += 1;

    // 2. __TEXT + __text (+ __objc_methname when ObjC is present)
    push_macho_segment(
        &mut cmds,
        "__TEXT",
        TEXT_VMADDR,
        text_seg_size,
        0,
        text_seg_size,
        5,
        5,
        if has_objc { 2 } else { 1 },
    );
    push_macho_section(
        &mut cmds,
        "__text",
        "__TEXT",
        TEXT_VMADDR + TEXT_OFF,
        text_size,
        TEXT_OFF as u32,
        4,
        0,
        0,
        0x8000_0400, // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    );
    if has_objc {
        push_macho_section(
            &mut cmds,
            "__objc_methname",
            "__TEXT",
            TEXT_VMADDR + methname_fileoff,
            objc_methname_bytes.len() as u64,
            methname_fileoff as u32,
            0,
            0,
            0,
            0x2, // S_CSTRING_LITERALS
        );
    }
    ncmds += 1;

    // 3. __DATA_CONST + __got (if imports exist)
    if has_imports {
        push_macho_segment(
            &mut cmds,
            "__DATA_CONST",
            data_vmaddr,
            data_seg_size,
            data_fileoff,
            data_seg_size,
            3,
            3,
            1,
        );
        // Set SG_READ_ONLY (0x10) on __DATA_CONST so dyld makes the GOT read-only after bind.
        let seg_flags_off = cmds.len() - 4;
        cmds[seg_flags_off..seg_flags_off + 4].copy_from_slice(&0x10u32.to_le_bytes());
        push_macho_section(
            &mut cmds,
            "__got",
            "__DATA_CONST",
            data_vmaddr,
            got_size,
            data_fileoff as u32,
            3,
            0,
            0,
            0x6, // S_NON_LAZY_SYMBOL_POINTERS
        );
        ncmds += 1;
    }

    // 3b. __DATA + ObjC metadata sections (`__objc_selrefs`, `__objc_classrefs`, `__objc_imageinfo`)
    if has_objc {
        let mut n_objc_sects = 1u32; // always __objc_imageinfo
        if selrefs_size > 0 {
            n_objc_sects += 1;
        }
        if classrefs_size > 0 {
            n_objc_sects += 1;
        }
        push_macho_segment(
            &mut cmds,
            "__DATA",
            objc_data_vmaddr,
            objc_data_seg_size,
            objc_data_fileoff,
            objc_data_seg_size,
            3,
            3,
            n_objc_sects,
        );
        if selrefs_size > 0 {
            push_macho_section(
                &mut cmds,
                "__objc_selrefs",
                "__DATA",
                objc_data_vmaddr + selrefs_off,
                selrefs_size,
                (objc_data_fileoff + selrefs_off) as u32,
                3,
                0,
                0,
                0x1000_0005, // S_LITERAL_POINTERS | S_ATTR_NO_DEAD_STRIP
            );
        }
        if classrefs_size > 0 {
            push_macho_section(
                &mut cmds,
                "__objc_classrefs",
                "__DATA",
                objc_data_vmaddr + classrefs_off,
                classrefs_size,
                (objc_data_fileoff + classrefs_off) as u32,
                3,
                0,
                0,
                0x1000_0000, // S_ATTR_NO_DEAD_STRIP
            );
        }
        push_macho_section(
            &mut cmds,
            "__objc_imageinfo",
            "__DATA",
            objc_data_vmaddr + imageinfo_off,
            imageinfo_size,
            (objc_data_fileoff + imageinfo_off) as u32,
            2,
            0,
            0,
            0x0,
        );
        ncmds += 1;
    }

    // 4. __LINKEDIT
    push_macho_segment(
        &mut cmds,
        "__LINKEDIT",
        linkedit_vmaddr,
        linkedit_vmsize,
        linkedit_fileoff,
        linkedit_filesize,
        1,
        1,
        0,
    );
    ncmds += 1;

    // 5. LC_DYLD_CHAINED_FIXUPS (0x8000_0034)
    if has_chained_fixups {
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
    push_macho_symtab(&mut cmds, symoff, sym_count, stroff, strsize);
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

    // 10. LC_UUID (0x1B) — placeholder filled in-place after patching __text stubs
    cmds.extend_from_slice(&0x1Bu32.to_le_bytes());
    cmds.extend_from_slice(&24u32.to_le_bytes());
    let uuid_file_off = 32 + cmds.len();
    cmds.extend_from_slice(&[0u8; 16]);
    ncmds += 1;

    // 11. LC_BUILD_VERSION (0x32): macOS 13.0 / SDK 14.0
    push_macho_build_version(&mut cmds, 0x000D_0000, 0x000E_0000);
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

    // 14. LC_LOAD_DYLIB (0x0C) / LC_LOAD_WEAK_DYLIB (0x80000018)
    push_macho_dylib(&mut cmds, "/usr/lib/libSystem.B.dylib", 0x0001_0000, 0x0527_0000);
    ncmds += 1;
    if needs_runtime_dylib {
        push_macho_dylib(&mut cmds, rt_path, 0x0001_0000, 0x0001_0000);
        ncmds += 1;
    }
    for (_, resolved, weak) in &extra_dylibs {
        push_macho_dylib_cmd(&mut cmds, resolved, *weak, 0x0001_0000, 0x0001_0000);
        ncmds += 1;
    }
    for rp in rpaths {
        if !rp.is_empty() {
            push_macho_rpath(&mut cmds, rp);
            ncmds += 1;
        }
    }

    // 15. LC_CODE_SIGNATURE (0x1D)
    cmds.extend_from_slice(&0x1Du32.to_le_bytes());
    cmds.extend_from_slice(&16u32.to_le_bytes());
    cmds.extend_from_slice(&(cs_off as u32).to_le_bytes());
    cmds.extend_from_slice(&cs_size.to_le_bytes());
    ncmds += 1;

    // Assemble the binary in a single pre-sized buffer with zero `prog.code` clone.
    let total_file_len = (cs_off + cs_size as u64) as usize;
    let mut out = Vec::with_capacity(total_file_len);
    push_macho_header(
        &mut out,
        prog.arch,
        2, // MH_EXECUTE
        ncmds,
        cmds.len() as u32,
        0x0120_0085, // MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE | MH_NO_HEAP_EXECUTION
    );
    out.extend_from_slice(&cmds);

    // __TEXT.__text (copied once, patched in place)
    assert!(out.len() <= TEXT_OFF as usize);
    out.resize(TEXT_OFF as usize, 0);
    let text_start = out.len();
    out.extend_from_slice(&prog.code);
    let text_end = out.len();

    if has_imports {
        patch_got_jump_stubs(
            prog.arch,
            &mut out[text_start..text_end],
            TEXT_VMADDR + TEXT_OFF,
            data_vmaddr,
            &prog.imports,
        );
    }
    // Patch AOT `__DATA,__objc_selrefs`, `__DATA,__objc_classrefs`, and `extern: static` GOT loads in `__text`.
    if !prog.objc_selref_patches.is_empty()
        || !prog.objc_classref_patches.is_empty()
        || !prog.extern_data_patches.is_empty()
    {
        let text_slice = &mut out[text_start..text_end];
        let patch_objc_load = |slice: &mut [u8], site: usize, target_vmaddr: u64| {
            let site_vmaddr = TEXT_VMADDR + TEXT_OFF + site as u64;
            match prog.arch {
                TargetArch::AArch64 => {
                    let _ = patch_arm64_adrp_pair(
                        &mut slice[site..site + 8],
                        site_vmaddr as usize,
                        target_vmaddr as usize,
                        3,
                    );
                }
                TargetArch::X86_64 => {
                    let disp = (target_vmaddr as i64 - (site_vmaddr as i64 + 4)) as i32;
                    slice[site..site + 4].copy_from_slice(&disp.to_le_bytes());
                }
            }
        };
        for (site, sel) in &prog.objc_selref_patches {
            if let Some(idx) = objc_sels.iter().position(|s| s == sel) {
                let va = objc_data_vmaddr + selrefs_off + (idx as u64) * 8;
                patch_objc_load(text_slice, *site, va);
            }
        }
        for (site, cls) in &prog.objc_classref_patches {
            if let Some(idx) = objc_clss.iter().position(|(c, _)| c == cls) {
                let va = objc_data_vmaddr + classrefs_off + (idx as u64) * 8;
                patch_objc_load(text_slice, *site, va);
            }
        }
        for (site, sym) in &prog.extern_data_patches {
            if let Some(idx) = prog.imports.iter().position(|i| i.name == *sym) {
                let va = data_vmaddr + (idx as u64) * 8;
                patch_objc_load(text_slice, *site, va);
            }
        }
    }
    // `LC_UUID` is filled below from the CodeDirectory page hashes (avoids hashing `__text` twice).

    if has_objc {
        out.resize(methname_fileoff as usize, 0);
        out.extend_from_slice(&objc_methname_bytes);
    }
    out.resize(text_seg_size as usize, 0);

    // __DATA_CONST.__got
    if has_imports {
        out.extend_from_slice(&got_bytes);
        out.resize((data_fileoff + data_seg_size) as usize, 0);
    }

    // __DATA ObjC sections
    if has_objc {
        out.extend_from_slice(&objc_data_bytes);
        out.resize((objc_data_fileoff + objc_data_seg_size) as usize, 0);
    }

    // __LINKEDIT pre-signature contents
    if has_chained_fixups {
        out.extend_from_slice(&chained_fixups);
    }
    out.extend_from_slice(&exports_trie);
    out.extend_from_slice(&nlist_bytes);
    out.extend_from_slice(&strtab_bytes);
    out.resize(total_file_len, 0);

    // Compute SHA-256 page hashes over `out[0..cs_off]` and write ad-hoc `LC_CODE_SIGNATURE` in place.
    let (signed_bytes, sig) = out.split_at_mut(cs_off as usize);
    let hash_offset = 88u32 + cs_ident.len() as u32;
    // CS_SuperBlob + CS_BlobIndex (20 bytes, big-endian)
    sig[0..4].copy_from_slice(&0xFADE_0CC0u32.to_be_bytes());
    sig[4..8].copy_from_slice(&cs_raw_len.to_be_bytes());
    sig[8..12].copy_from_slice(&1u32.to_be_bytes()); // count = 1
    sig[12..16].copy_from_slice(&0u32.to_be_bytes()); // CSSLOT_CODEDIRECTORY = 0
    sig[16..20].copy_from_slice(&20u32.to_be_bytes()); // offset = 20
    // CS_CodeDirectory (version 0x00020400, 88-byte header)
    sig[20..24].copy_from_slice(&0xFADE_0C02u32.to_be_bytes()); // magic
    sig[24..28].copy_from_slice(&cd_len.to_be_bytes()); // length
    sig[28..32].copy_from_slice(&0x0002_0400u32.to_be_bytes()); // version
    sig[32..36].copy_from_slice(&0x0002_0002u32.to_be_bytes()); // CS_ADHOC | CS_LINKER_SIGNED
    sig[36..40].copy_from_slice(&hash_offset.to_be_bytes());
    sig[40..44].copy_from_slice(&88u32.to_be_bytes()); // identOffset
    sig[48..52].copy_from_slice(&n_code_slots.to_be_bytes()); // nCodeSlots
    sig[52..56].copy_from_slice(&(cs_off as u32).to_be_bytes()); // codeLimit
    sig[56] = 32; // hashSize = 32 (SHA-256)
    sig[57] = 2; // hashType = CS_HASHTYPE_SHA256
    sig[58] = 0; // platform
    sig[59] = 12; // pageSize = log2(4096)
    sig[92..100].copy_from_slice(&text_seg_size.to_be_bytes()); // execSegLimit
    sig[100..108].copy_from_slice(&1u64.to_be_bytes()); // CS_EXECSEG_MAIN_BINARY
    sig[108..108 + cs_ident.len()].copy_from_slice(cs_ident);
    let hash_base = 108 + cs_ident.len();
    // Hash pages 1..n_code_slots first, derive deterministic `LC_UUID` (in page 0) from those
    // page hashes + file length, then hash page 0 so the full binary is hashed only once.
    for page_idx in 1..n_code_slots as usize {
        let start = page_idx * 4096;
        let end = (start + 4096).min(cs_off as usize);
        let digest = sha256(&signed_bytes[start..end]);
        let pos = hash_base + page_idx * 32;
        sig[pos..pos + 32].copy_from_slice(&digest);
    }
    let uuid_digest = if n_code_slots > 1 {
        sha256(&sig[hash_base + 32..hash_base + (n_code_slots as usize) * 32])
    } else {
        sha256(&signed_bytes[0..cs_off as usize])
    };
    signed_bytes[uuid_file_off..uuid_file_off + 16].copy_from_slice(&uuid_digest[..16]);
    if n_code_slots > 0 {
        let end0 = 4096.min(cs_off as usize);
        let digest0 = sha256(&signed_bytes[0..end0]);
        sig[hash_base..hash_base + 32].copy_from_slice(&digest0);
    }

    out
}

/// Emits a relocatable 64-bit Mach-O object file (`MH_OBJECT`, `.o`) for macOS
/// ARM64 or x86-64 so the system linker (`cc`/`ld`) can statically link the
/// compiled Neo program against `libneort.a` with `-Wl,-dead_strip`.
pub fn emit_macho_object(prog: &LinkedProgram) -> Vec<u8> {
    let text_size = prog.code.len() as u64;
    let has_objc = !prog.objc_selref_patches.is_empty() || !prog.objc_classref_patches.is_empty();

    // Collect deduplicated Objective-C selectors & classes if needed.
    let mut objc_sels: Vec<&str> = Vec::new();
    let mut objc_sel_idx: FxHashMap<&str, usize> = FxHashMap::default();
    for (_, sel) in &prog.objc_selref_patches {
        if !objc_sel_idx.contains_key(sel.as_str()) {
            let idx = objc_sels.len();
            objc_sel_idx.insert(sel.as_str(), idx);
            objc_sels.push(sel.as_str());
        }
    }
    let mut objc_clss: Vec<&str> = Vec::new();
    let mut objc_cls_idx: FxHashMap<&str, usize> = FxHashMap::default();
    for (_, cls) in &prog.objc_classref_patches {
        if !objc_cls_idx.contains_key(cls.as_str()) {
            let idx = objc_clss.len();
            objc_cls_idx.insert(cls.as_str(), idx);
            objc_clss.push(cls.as_str());
        }
    }

    // Build `__TEXT,__objc_methname` string pool.
    let mut methname_bytes: Vec<u8> = Vec::new();
    let mut sel_str_offs: Vec<u64> = Vec::with_capacity(objc_sels.len());
    if has_objc {
        for sel in &objc_sels {
            sel_str_offs.push(methname_bytes.len() as u64);
            methname_bytes.extend_from_slice(sel.as_bytes());
            methname_bytes.push(0);
        }
        if methname_bytes.is_empty() {
            methname_bytes.push(0);
        }
    }

    // Section virtual addresses (relative to segment base 0 in `MH_OBJECT`).
    let methname_addr = align_up_u64(text_size, 1);
    let methname_size = methname_bytes.len() as u64;
    let selrefs_addr = align_up_u64(methname_addr + methname_size, 8);
    let selrefs_size = (objc_sels.len() as u64) * 8;
    let classrefs_addr = align_up_u64(selrefs_addr + selrefs_size, 8);
    let classrefs_size = (objc_clss.len() as u64) * 8;
    let imageinfo_addr = align_up_u64(classrefs_addr + classrefs_size, 4);
    let imageinfo_size: u64 = if has_objc { 8 } else { 0 };
    let seg_size = if has_objc {
        imageinfo_addr + imageinfo_size
    } else {
        text_size
    };

    // Build `LC_SYMTAB` symbol table:
    // 1. Local defined symbols (non-`main` functions + ObjC local labels)
    // 2. External defined `_main` at `entry_offset`
    // 3. Deduplicated undefined external symbols (`_<imp.name>`, `_<extern_data>`, `_OBJC_CLASS_$_<cls>`)
    let mut nlist_bytes = Vec::new();
    let mut strtab_bytes: Vec<u8> = vec![0]; // offset 0 = empty string
    let mut sym_count = 0u32;

    for (name, off) in &prog.fn_symbols {
        if name == "main" {
            continue;
        }
        push_macho_sym(
            &mut nlist_bytes,
            &mut strtab_bytes,
            &mut sym_count,
            name,
            0x0E, // N_SECT (local)
            1,
            *off as u64,
        );
    }

    let mut selstr_syms: Vec<u32> = Vec::with_capacity(objc_sels.len());
    let mut selref_syms: Vec<u32> = Vec::with_capacity(objc_sels.len());
    let mut clsref_syms: Vec<u32> = Vec::with_capacity(objc_clss.len());
    if has_objc {
        for (i, &off) in sel_str_offs.iter().enumerate() {
            let lbl = format!("l_neo_selstr_{i}");
            selstr_syms.push(push_macho_sym(
                &mut nlist_bytes,
                &mut strtab_bytes,
                &mut sym_count,
                &lbl,
                0x0E,
                2,
                methname_addr + off,
            ));
        }
        for i in 0..objc_sels.len() {
            let lbl = format!("l_neo_selref_{i}");
            selref_syms.push(push_macho_sym(
                &mut nlist_bytes,
                &mut strtab_bytes,
                &mut sym_count,
                &lbl,
                0x0E,
                3,
                selrefs_addr + (i as u64) * 8,
            ));
        }
        for i in 0..objc_clss.len() {
            let lbl = format!("l_neo_clsref_{i}");
            clsref_syms.push(push_macho_sym(
                &mut nlist_bytes,
                &mut strtab_bytes,
                &mut sym_count,
                &lbl,
                0x0E,
                4,
                classrefs_addr + (i as u64) * 8,
            ));
        }
    }

    if let Some(entry_off) = prog.entry_offset {
        push_macho_sym(
            &mut nlist_bytes,
            &mut strtab_bytes,
            &mut sym_count,
            "main",
            0x0F, // N_SECT | N_EXT
            1,
            entry_off as u64,
        );
    }

    let mut undef_syms: FxHashMap<String, u32> = FxHashMap::default();
    let mut get_undef_sym = |name: &str,
                             nlist: &mut Vec<u8>,
                             strtab: &mut Vec<u8>,
                             sc: &mut u32|
     -> u32 {
        if let Some(&idx) = undef_syms.get(name) {
            return idx;
        }
        let idx = push_macho_sym(nlist, strtab, sc, name, 0x01 /* N_UNDF | N_EXT */, 0, 0);
        undef_syms.insert(name.to_string(), idx);
        idx
    };

    let mut text_relocs: Vec<u8> = Vec::with_capacity(
        (prog.imports.len()
            + prog.extern_data_patches.len() * 2
            + prog.objc_selref_patches.len() * 2
            + prog.objc_classref_patches.len() * 2)
            * 8,
    );
    for imp in &prog.imports {
        if imp.stub_offset == usize::MAX {
            continue;
        }
        let sym_idx = get_undef_sym(&imp.name, &mut nlist_bytes, &mut strtab_bytes, &mut sym_count);
        // ARM64_RELOC_BRANCH26 / X86_64_RELOC_BRANCH (r_type = 2), r_extern = 1, r_length = 2 (4B), r_pcrel = 1
        let r_info: u32 =
            (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (2 << 28);
        let r_addr = match prog.arch {
            TargetArch::AArch64 => imp.stub_offset as i32,
            TargetArch::X86_64 => (imp.stub_offset + 1) as i32,
        };
        text_relocs.extend_from_slice(&r_addr.to_le_bytes());
        text_relocs.extend_from_slice(&r_info.to_le_bytes());
    }

    // `extern: static` GOT-load relocations in `__text`.
    for (site, sym) in &prog.extern_data_patches {
        let sym_idx = get_undef_sym(sym, &mut nlist_bytes, &mut strtab_bytes, &mut sym_count);
        match prog.arch {
            TargetArch::AArch64 => {
                // ARM64_RELOC_GOT_LOAD_PAGE21 (5, pcrel=1) + PAGEOFF12 (6, pcrel=0)
                let r1: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (5 << 28);
                let r2: u32 =
                    (sym_idx & 0x00FF_FFFF) | (0 << 24) | (2 << 25) | (1 << 27) | (6 << 28);
                text_relocs.extend_from_slice(&(*site as i32).to_le_bytes());
                text_relocs.extend_from_slice(&r1.to_le_bytes());
                text_relocs.extend_from_slice(&((*site + 4) as i32).to_le_bytes());
                text_relocs.extend_from_slice(&r2.to_le_bytes());
            }
            TargetArch::X86_64 => {
                // X86_64_RELOC_GOT_LOAD (3, pcrel=1)
                let r: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (3 << 28);
                text_relocs.extend_from_slice(&(*site as i32).to_le_bytes());
                text_relocs.extend_from_slice(&r.to_le_bytes());
            }
        }
    }

    // Objective-C `__objc_selrefs` and `__objc_classrefs` relocations in `__text`.
    for (site, sel) in &prog.objc_selref_patches {
        let sym_idx = selref_syms[objc_sel_idx[sel.as_str()]];
        match prog.arch {
            TargetArch::AArch64 => {
                // ARM64_RELOC_PAGE21 (3, pcrel=1) + ARM64_RELOC_PAGEOFF12 (4, pcrel=0)
                let r1: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (3 << 28);
                let r2: u32 =
                    (sym_idx & 0x00FF_FFFF) | (0 << 24) | (2 << 25) | (1 << 27) | (4 << 28);
                text_relocs.extend_from_slice(&(*site as i32).to_le_bytes());
                text_relocs.extend_from_slice(&r1.to_le_bytes());
                text_relocs.extend_from_slice(&((*site + 4) as i32).to_le_bytes());
                text_relocs.extend_from_slice(&r2.to_le_bytes());
            }
            TargetArch::X86_64 => {
                // X86_64_RELOC_SIGNED (1, pcrel=1)
                let r: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (1 << 28);
                text_relocs.extend_from_slice(&(*site as i32).to_le_bytes());
                text_relocs.extend_from_slice(&r.to_le_bytes());
            }
        }
    }
    for (site, cls) in &prog.objc_classref_patches {
        let sym_idx = clsref_syms[objc_cls_idx[cls.as_str()]];
        match prog.arch {
            TargetArch::AArch64 => {
                let r1: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (3 << 28);
                let r2: u32 =
                    (sym_idx & 0x00FF_FFFF) | (0 << 24) | (2 << 25) | (1 << 27) | (4 << 28);
                text_relocs.extend_from_slice(&(*site as i32).to_le_bytes());
                text_relocs.extend_from_slice(&r1.to_le_bytes());
                text_relocs.extend_from_slice(&((*site + 4) as i32).to_le_bytes());
                text_relocs.extend_from_slice(&r2.to_le_bytes());
            }
            TargetArch::X86_64 => {
                let r: u32 =
                    (sym_idx & 0x00FF_FFFF) | (1 << 24) | (2 << 25) | (1 << 27) | (1 << 28);
                text_relocs.extend_from_slice(&(*site as i32).to_le_bytes());
                text_relocs.extend_from_slice(&r.to_le_bytes());
            }
        }
    }

    // Relocations for `__objc_selrefs` (pointers to `__objc_methname` strings)
    // and `__objc_classrefs` (pointers to `_OBJC_CLASS_$_<Class>`).
    let mut selref_relocs: Vec<u8> = Vec::with_capacity(objc_sels.len() * 8);
    let mut clsref_relocs: Vec<u8> = Vec::with_capacity(objc_clss.len() * 8);
    if has_objc {
        for (i, &str_sym) in selstr_syms.iter().enumerate() {
            // ARM64_RELOC_UNSIGNED / X86_64_RELOC_UNSIGNED (r_type=0, pcrel=0, length=3 (8B), extern=1)
            let r_info: u32 = (str_sym & 0x00FF_FFFF) | (0 << 24) | (3 << 25) | (1 << 27) | (0 << 28);
            selref_relocs.extend_from_slice(&((i * 8) as i32).to_le_bytes());
            selref_relocs.extend_from_slice(&r_info.to_le_bytes());
        }
        for (i, cls) in objc_clss.iter().enumerate() {
            let ext_name = format!("OBJC_CLASS_$_{cls}");
            let cls_sym = get_undef_sym(&ext_name, &mut nlist_bytes, &mut strtab_bytes, &mut sym_count);
            let r_info: u32 = (cls_sym & 0x00FF_FFFF) | (0 << 24) | (3 << 25) | (1 << 27) | (0 << 28);
            clsref_relocs.extend_from_slice(&((i * 8) as i32).to_le_bytes());
            clsref_relocs.extend_from_slice(&r_info.to_le_bytes());
        }
    }

    let nreloc_text = (text_relocs.len() / 8) as u32;
    let nreloc_selref = (selref_relocs.len() / 8) as u32;
    let nreloc_clsref = (clsref_relocs.len() / 8) as u32;

    while strtab_bytes.len() & 7 != 0 {
        strtab_bytes.push(0);
    }

    const HEADER_SIZE: u32 = 32;
    let nsects: u32 = if has_objc { 5 } else { 1 };
    let seg_cmd_size: u32 = 72 + nsects * 80;
    let cmds_size: u32 = seg_cmd_size + 24 + 24;
    let text_fileoff = align_up_usize((HEADER_SIZE + cmds_size) as usize, 16) as u32;
    let text_reloc_fileoff = align_up_usize(text_fileoff as usize + seg_size as usize, 8) as u32;
    let selref_reloc_fileoff = text_reloc_fileoff + text_relocs.len() as u32;
    let clsref_reloc_fileoff = selref_reloc_fileoff + selref_relocs.len() as u32;
    let sym_fileoff = align_up_usize(
        clsref_reloc_fileoff as usize + clsref_relocs.len(),
        8,
    ) as u32;
    let str_fileoff = sym_fileoff + nlist_bytes.len() as u32;

    let mut out = Vec::with_capacity(str_fileoff as usize + strtab_bytes.len());

    push_macho_header(&mut out, prog.arch, 1 /* MH_OBJECT */, 3, cmds_size, 0);
    push_macho_segment(
        &mut out,
        "",
        0,
        seg_size,
        text_fileoff as u64,
        seg_size,
        7,
        7,
        nsects,
    );
    // Align AArch64 `__text` to 4 KiB (2^12) so pre-patched internal `adrp + add`
    // pairs retain exact page-relative offsets after the system linker places `__text`.
    let text_align_pow2: u32 = match prog.arch {
        TargetArch::AArch64 => 12,
        TargetArch::X86_64 => 4,
    };
    push_macho_section(
        &mut out,
        "__text",
        "__TEXT",
        0,
        text_size,
        text_fileoff,
        text_align_pow2,
        if nreloc_text == 0 { 0 } else { text_reloc_fileoff },
        nreloc_text,
        0x8000_0400, // S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS
    );
    if has_objc {
        push_macho_section(
            &mut out,
            "__objc_methname",
            "__TEXT",
            methname_addr,
            methname_size,
            text_fileoff + methname_addr as u32,
            0,
            0,
            0,
            0x2, // S_CSTRING_LITERALS
        );
        push_macho_section(
            &mut out,
            "__objc_selrefs",
            "__DATA",
            selrefs_addr,
            selrefs_size,
            text_fileoff + selrefs_addr as u32,
            3,
            if nreloc_selref == 0 { 0 } else { selref_reloc_fileoff },
            nreloc_selref,
            0x1000_0005, // S_LITERAL_POINTERS | S_ATTR_NO_DEAD_STRIP
        );
        push_macho_section(
            &mut out,
            "__objc_classrefs",
            "__DATA",
            classrefs_addr,
            classrefs_size,
            text_fileoff + classrefs_addr as u32,
            3,
            if nreloc_clsref == 0 { 0 } else { clsref_reloc_fileoff },
            nreloc_clsref,
            0x1000_0000, // S_REGULAR | S_ATTR_NO_DEAD_STRIP
        );
        push_macho_section(
            &mut out,
            "__objc_imageinfo",
            "__DATA",
            imageinfo_addr,
            imageinfo_size,
            text_fileoff + imageinfo_addr as u32,
            2,
            0,
            0,
            0x0, // S_REGULAR
        );
    }
    push_macho_build_version(&mut out, 0x000E_0000, 0x000E_0000);
    push_macho_symtab(
        &mut out,
        sym_fileoff,
        sym_count,
        str_fileoff,
        strtab_bytes.len() as u32,
    );

    // Payloads: copy `prog.code` once and patch branch stubs in place.
    out.resize(text_fileoff as usize, 0);
    let text_start = out.len();
    out.extend_from_slice(&prog.code);
    let text_slice = &mut out[text_start..text_start + prog.code.len()];
    for imp in &prog.imports {
        if imp.stub_offset == usize::MAX {
            continue;
        }
        let stub_off = imp.stub_offset;
        match prog.arch {
            TargetArch::AArch64 => {
                // Replace 12-byte GOT stub with `b _sym; nop; nop`
                text_slice[stub_off..stub_off + 4].copy_from_slice(&0x1400_0000u32.to_le_bytes());
                text_slice[stub_off + 4..stub_off + 8]
                    .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                text_slice[stub_off + 8..stub_off + 12]
                    .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
            }
            TargetArch::X86_64 => {
                // Replace 6-byte GOT stub with `jmp rel32; nop`
                text_slice[stub_off..stub_off + 6].copy_from_slice(&[0xE9, 0, 0, 0, 0, 0x90]);
            }
        }
    }
    if has_objc {
        out.resize(text_fileoff as usize + methname_addr as usize, 0);
        out.extend_from_slice(&methname_bytes);
        out.resize(text_fileoff as usize + imageinfo_addr as usize, 0);
        out.extend_from_slice(&[0, 0, 0, 0, 0x40, 0, 0, 0]);
    }
    out.resize(text_reloc_fileoff as usize, 0);
    out.extend_from_slice(&text_relocs);
    out.extend_from_slice(&selref_relocs);
    out.extend_from_slice(&clsref_relocs);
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
    if rt_staticlib.to_string_lossy().starts_with('-') {
        return Err(format!(
            "refusing runtime staticlib path starting with `-`: `{}`",
            rt_staticlib.display()
        ));
    }
    let tmp_obj = std::env::temp_dir().join(format!(
        "neoc_obj_{}_{}.o",
        std::process::id(),
        unique
    ));
    {
        use std::io::Write;
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_obj)
            .map_err(|e| format!("failed to create temporary object `{}`: {e}", tmp_obj.display()))?;
        f.write_all(&obj_bytes)
            .map_err(|e| format!("failed to write temporary object `{}`: {e}", tmp_obj.display()))?;
    }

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

        // Forward all `@link(...)` frameworks and dylibs declared by the program.
        // `libneort.a` always embeds `neort::core`'s Objective-C runtime helpers on macOS.
        let mut seen_fw: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
        let mut seen_lib: rustc_hash::FxHashSet<String> = rustc_hash::FxHashSet::default();
        seen_lib.insert("objc".to_string());
        cmd.arg("-lobjc");
        for (target, weak) in &prog.link_libs {
            if let Some(fw) = target.strip_suffix(".framework") {
                if seen_fw.insert(fw.to_string()) {
                    cmd.args([if *weak { "-weak_framework" } else { "-framework" }, fw]);
                }
            } else if target == "libobjc.A.dylib" || target == "libobjc.dylib" {
                if seen_lib.insert("objc".to_string()) {
                    cmd.arg("-lobjc");
                }
            } else if target.starts_with('/') {
                if seen_lib.insert(target.clone()) {
                    cmd.arg(target);
                }
            } else if let Some(stem) = target.strip_prefix("lib").and_then(|s| s.strip_suffix(".dylib")) {
                if seen_lib.insert(stem.to_string()) {
                    cmd.arg(format!("-l{stem}"));
                }
            } else if !target.is_empty() && seen_lib.insert(target.clone()) {
                cmd.arg(format!("-l{target}"));
            }
        }

        if needs_gpu {
            for fw in ["Foundation", "QuartzCore"] {
                if seen_fw.insert(fw.to_string()) {
                    cmd.args(["-framework", fw]);
                }
            }
        }
        if needs_audio {
            for fw in ["CoreAudio", "AudioUnit", "AudioToolbox", "CoreFoundation"] {
                if seen_fw.insert(fw.to_string()) {
                    cmd.args(["-framework", fw]);
                }
            }
        }
        if needs_gpu && seen_fw.insert("Metal".to_string()) {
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

/// Emits a dynamically linked 64-bit Linux ELF executable (`ET_EXEC`) with `PT_INTERP`,
/// `PT_LOAD` (`.interp` + `.text`), `PT_LOAD` (`.dynsym` + `.dynstr` + `.hash` + `.rela.dyn`
/// + `.dynamic` + `.got`), and `PT_DYNAMIC` with `DT_NEEDED` for `@link(...)` libraries
/// and GOT/RELA bindings for every AOT import (`ffi.link`).
pub fn emit_elf_64(prog: &LinkedProgram) -> Vec<u8> {
    const BASE_VADDR: u64 = 0x40_0000;
    const PAGE_SIZE: u64 = 0x1000;
    let (e_machine, interp_bytes, rela_glob_dat): (u16, &[u8], u32) = match prog.arch {
        TargetArch::X86_64 => (62, b"/lib64/ld-linux-x86-64.so.2\0", 6),     // EM_X86_64, R_X86_64_GLOB_DAT
        TargetArch::AArch64 => (183, b"/lib/ld-linux-aarch64.so.1\0", 1025), // EM_AARCH64, R_AARCH64_GLOB_DAT
    };

    let needs_runtime = prog.imports.iter().any(|i| i.lib == ImportLib::Runtime);
    let mut needed_libs: Vec<String> = Vec::new();
    let mut push_needed = |lib: &str| {
        if !needed_libs.iter().any(|l| l == lib) {
            needed_libs.push(lib.to_string());
        }
    };
    if !prog.imports.is_empty() || !prog.link_libs.is_empty() {
        push_needed("libc.so.6");
    }
    if needs_runtime {
        push_needed("libneoc.so");
    }
    for (target, _weak) in &prog.link_libs {
        push_needed(target);
    }
    for imp in &prog.imports {
        if let ImportLib::Named(ref target) = imp.lib {
            push_needed(target);
        }
    }

    let is_dynamic = !needed_libs.is_empty() || !prog.imports.is_empty();
    let phnum: u16 = if is_dynamic { 4 } else { 1 }; // PT_INTERP, PT_LOAD(RX), PT_LOAD(RW), PT_DYNAMIC
    let interp_fileoff = 64 + (phnum as u64) * 56;
    let interp_vaddr = BASE_VADDR + interp_fileoff;
    let interp_len = interp_bytes.len() as u64;

    let text_fileoff = PAGE_SIZE;
    let text_vaddr = BASE_VADDR + text_fileoff;
    // Append a Linux `_start` trampoline for standard `main` executables, while keeping
    // direct `e_entry` for custom freestanding `@entry` kernels.
    let emit_start = prog.entry_offset.is_some_and(|main_off| {
        !prog
            .fn_symbols
            .iter()
            .any(|(name, off)| *off == main_off && name != "main")
    });
    let start_off = align_up_usize(prog.code.len(), 16);
    let start_stub_len = match prog.arch {
        TargetArch::X86_64 => 18,
        TargetArch::AArch64 => 16,
    };
    let text_size = if emit_start {
        (start_off + start_stub_len) as u64
    } else {
        prog.code.len() as u64
    };
    let entry_vaddr = text_vaddr
        + if emit_start {
            start_off as u64
        } else {
            prog.entry_offset.unwrap_or(0) as u64
        };

    // Build dynamic tables: `.dynstr`, `.dynsym`, SysV `.hash`, `.rela.dyn`, `.got`, `.dynamic`.
    let mut dynstr: Vec<u8> = vec![0];
    let mut needed_offs: Vec<u64> = Vec::with_capacity(needed_libs.len());
    for lib in &needed_libs {
        needed_offs.push(dynstr.len() as u64);
        dynstr.extend_from_slice(lib.as_bytes());
        dynstr.push(0);
    }
    let mut dynsym: Vec<u8> = Vec::with_capacity((prog.imports.len() + 1) * 24);
    dynsym.extend_from_slice(&[0u8; 24]); // STN_UNDEF
    for imp in &prog.imports {
        let st_name = dynstr.len() as u32;
        dynstr.extend_from_slice(imp.name.as_bytes());
        dynstr.push(0);
        dynsym.extend_from_slice(&st_name.to_le_bytes());
        dynsym.push((1 << 4) | 2); // STB_GLOBAL | STT_FUNC
        dynsym.push(0);            // STV_DEFAULT
        dynsym.extend_from_slice(&0u16.to_le_bytes()); // SHN_UNDEF
        dynsym.extend_from_slice(&0u64.to_le_bytes()); // st_value
        dynsym.extend_from_slice(&0u64.to_le_bytes()); // st_size
    }
    // Minimal valid SysV DT_HASH (nbucket = 1, nchain = nsyms).
    let nsyms = (prog.imports.len() + 1) as u32;
    let mut hash_bytes: Vec<u8> = Vec::with_capacity((2 + 1 + nsyms as usize) * 4);
    hash_bytes.extend_from_slice(&1u32.to_le_bytes()); // nbucket
    hash_bytes.extend_from_slice(&nsyms.to_le_bytes()); // nchain
    hash_bytes.extend_from_slice(&(if nsyms > 1 { 1u32 } else { 0u32 }).to_le_bytes()); // bucket[0]
    for i in 0..nsyms {
        let next = if i >= 1 && i + 1 < nsyms { i + 1 } else { 0 };
        hash_bytes.extend_from_slice(&next.to_le_bytes());
    }

    let dyn_fileoff = align_up_u64(text_fileoff + text_size.max(1), PAGE_SIZE);
    let dyn_vaddr = BASE_VADDR + dyn_fileoff;

    let mut cur_off = 0u64;
    let dynsym_off = cur_off;
    cur_off = align_up_u64(cur_off + dynsym.len() as u64, 8);
    let dynstr_off = cur_off;
    cur_off = align_up_u64(cur_off + dynstr.len() as u64, 8);
    let hash_off = cur_off;
    cur_off = align_up_u64(cur_off + hash_bytes.len() as u64, 8);
    let rela_off = cur_off;
    let rela_size = (prog.imports.len() as u64) * 24;
    cur_off = align_up_u64(cur_off + rela_size, 8);
    let got_off = cur_off;
    let got_size = (prog.imports.len() as u64) * 8;
    cur_off = align_up_u64(cur_off + got_size, 8);
    let dynamic_off = cur_off;

    let mut rela_bytes: Vec<u8> = Vec::with_capacity(rela_size as usize);
    for idx in 0..prog.imports.len() {
        let r_offset = dyn_vaddr + got_off + (idx as u64) * 8;
        let sym_idx = (idx + 1) as u64;
        let r_info = (sym_idx << 32) | (rela_glob_dat as u64);
        rela_bytes.extend_from_slice(&r_offset.to_le_bytes());
        rela_bytes.extend_from_slice(&r_info.to_le_bytes());
        rela_bytes.extend_from_slice(&0i64.to_le_bytes()); // r_addend
    }

    let mut dynamic_bytes: Vec<u8> = Vec::new();
    if is_dynamic {
        for off in &needed_offs {
            dynamic_bytes.extend_from_slice(&1u64.to_le_bytes()); // DT_NEEDED
            dynamic_bytes.extend_from_slice(&off.to_le_bytes());
        }
        dynamic_bytes.extend_from_slice(&4u64.to_le_bytes()); // DT_HASH
        dynamic_bytes.extend_from_slice(&(dyn_vaddr + hash_off).to_le_bytes());
        dynamic_bytes.extend_from_slice(&5u64.to_le_bytes()); // DT_STRTAB
        dynamic_bytes.extend_from_slice(&(dyn_vaddr + dynstr_off).to_le_bytes());
        dynamic_bytes.extend_from_slice(&6u64.to_le_bytes()); // DT_SYMTAB
        dynamic_bytes.extend_from_slice(&(dyn_vaddr + dynsym_off).to_le_bytes());
        dynamic_bytes.extend_from_slice(&10u64.to_le_bytes()); // DT_STRSZ
        dynamic_bytes.extend_from_slice(&(dynstr.len() as u64).to_le_bytes());
        dynamic_bytes.extend_from_slice(&11u64.to_le_bytes()); // DT_SYMENT
        dynamic_bytes.extend_from_slice(&24u64.to_le_bytes());
        if rela_size > 0 {
            dynamic_bytes.extend_from_slice(&7u64.to_le_bytes()); // DT_RELA
            dynamic_bytes.extend_from_slice(&(dyn_vaddr + rela_off).to_le_bytes());
            dynamic_bytes.extend_from_slice(&8u64.to_le_bytes()); // DT_RELASZ
            dynamic_bytes.extend_from_slice(&rela_size.to_le_bytes());
            dynamic_bytes.extend_from_slice(&9u64.to_le_bytes()); // DT_RELAENT
            dynamic_bytes.extend_from_slice(&24u64.to_le_bytes());
        }
        dynamic_bytes.extend_from_slice(&0u64.to_le_bytes()); // DT_NULL
        dynamic_bytes.extend_from_slice(&0u64.to_le_bytes());
    }
    let dyn_seg_size = dynamic_off + dynamic_bytes.len() as u64;

    let mut out = Vec::with_capacity((dyn_fileoff + dyn_seg_size) as usize);
    // ELF64 Header (64 bytes)
    out.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0]);
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    out.extend_from_slice(&e_machine.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
    out.extend_from_slice(&entry_vaddr.to_le_bytes());
    out.extend_from_slice(&64u64.to_le_bytes()); // e_phoff
    out.extend_from_slice(&0u64.to_le_bytes()); // e_shoff
    out.extend_from_slice(&0u32.to_le_bytes()); // e_flags
    out.extend_from_slice(&64u16.to_le_bytes()); // e_ehsize
    out.extend_from_slice(&56u16.to_le_bytes()); // e_phentsize
    out.extend_from_slice(&phnum.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shnum
    out.extend_from_slice(&0u16.to_le_bytes()); // e_shstrndx

    let push_phdr = |buf: &mut Vec<u8>, p_type: u32, p_flags: u32, off: u64, vaddr: u64, filesz: u64, memsz: u64, align: u64| {
        buf.extend_from_slice(&p_type.to_le_bytes());
        buf.extend_from_slice(&p_flags.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
        buf.extend_from_slice(&vaddr.to_le_bytes());
        buf.extend_from_slice(&vaddr.to_le_bytes()); // p_paddr
        buf.extend_from_slice(&filesz.to_le_bytes());
        buf.extend_from_slice(&memsz.to_le_bytes());
        buf.extend_from_slice(&align.to_le_bytes());
    };

    if is_dynamic {
        // PT_INTERP
        push_phdr(&mut out, 3, 4, interp_fileoff, interp_vaddr, interp_len, interp_len, 1);
    }
    // PT_LOAD (headers + .interp + .text, RX)
    let rx_filesz = text_fileoff + text_size;
    push_phdr(&mut out, 1, 5, 0, BASE_VADDR, rx_filesz, rx_filesz, PAGE_SIZE);
    if is_dynamic {
        // PT_LOAD (.dynsym + .dynstr + .hash + .rela.dyn + .got + .dynamic, RW)
        push_phdr(&mut out, 1, 6, dyn_fileoff, dyn_vaddr, dyn_seg_size, dyn_seg_size, PAGE_SIZE);
        // PT_DYNAMIC
        push_phdr(
            &mut out,
            2,
            6,
            dyn_fileoff + dynamic_off,
            dyn_vaddr + dynamic_off,
            dynamic_bytes.len() as u64,
            dynamic_bytes.len() as u64,
            8,
        );
    }

    if is_dynamic {
        out.resize(interp_fileoff as usize, 0);
        out.extend_from_slice(interp_bytes);
    }
    out.resize(text_fileoff as usize, 0);
    let text_start = out.len();
    out.extend_from_slice(&prog.code);
    if emit_start {
        let main_off = prog.entry_offset.unwrap();
        match prog.arch {
            TargetArch::X86_64 => {
                out.resize(text_start + start_off, 0x90);
                let disp = (main_off as i64 - (start_off as i64 + 7)) as i32;
                let mut stub = [
                    0x31, 0xED, // xor ebp, ebp
                    0xE8, 0, 0, 0, 0, // call rel32(main)
                    0x89, 0xC7, // mov edi, eax
                    0xB8, 0xE7, 0x00, 0x00, 0x00, // mov eax, 231 (SYS_exit_group)
                    0x0F, 0x05, // syscall
                    0x0F, 0x0B, // ud2
                ];
                stub[3..7].copy_from_slice(&disp.to_le_bytes());
                out.extend_from_slice(&stub);
            }
            TargetArch::AArch64 => {
                while out.len() - text_start < start_off {
                    if start_off - (out.len() - text_start) >= 4 {
                        out.extend_from_slice(&0xD503_201Fu32.to_le_bytes());
                    } else {
                        out.push(0);
                    }
                }
                let imm26 =
                    (((main_off as isize - start_off as isize) >> 2) as u32) & 0x03FF_FFFF;
                let bl = 0x9400_0000u32 | imm26;
                out.extend_from_slice(&bl.to_le_bytes());
                out.extend_from_slice(&0xD280_0BC8u32.to_le_bytes()); // mov x8, #94 (SYS_exit_group)
                out.extend_from_slice(&0xD400_0001u32.to_le_bytes()); // svc #0
                out.extend_from_slice(&0xD420_0000u32.to_le_bytes()); // brk #0
            }
        }
    }
    let text_end = out.len();

    // Patch GOT jump stubs in `.text` to point to `.got[idx]`.
    if !prog.imports.is_empty() {
        patch_got_jump_stubs(
            prog.arch,
            &mut out[text_start..text_end],
            text_vaddr,
            dyn_vaddr + got_off,
            &prog.imports,
        );
        for (site, sym) in &prog.extern_data_patches {
            if let Some(idx) = prog.imports.iter().position(|i| i.name == *sym) {
                let got_va = dyn_vaddr + got_off + (idx as u64) * 8;
                let site_va = text_vaddr + (*site as u64);
                let text_slice = &mut out[text_start..text_end];
                match prog.arch {
                    TargetArch::AArch64 => {
                        let _ = patch_arm64_adrp_pair(
                            &mut text_slice[*site..*site + 8],
                            site_va as usize,
                            got_va as usize,
                            3,
                        );
                    }
                    TargetArch::X86_64 => {
                        let disp = (got_va as i64 - (site_va as i64 + 4)) as i32;
                        text_slice[*site..*site + 4].copy_from_slice(&disp.to_le_bytes());
                    }
                }
            }
        }
    }

    if is_dynamic {
        out.resize((dyn_fileoff + dynsym_off) as usize, 0);
        out.extend_from_slice(&dynsym);
        out.resize((dyn_fileoff + dynstr_off) as usize, 0);
        out.extend_from_slice(&dynstr);
        out.resize((dyn_fileoff + hash_off) as usize, 0);
        out.extend_from_slice(&hash_bytes);
        out.resize((dyn_fileoff + rela_off) as usize, 0);
        out.extend_from_slice(&rela_bytes);
        out.resize((dyn_fileoff + got_off) as usize, 0);
        out.resize((dyn_fileoff + dynamic_off) as usize, 0);
        out.extend_from_slice(&dynamic_bytes);
    }
    out
}

/// Emits a self-contained 64-bit Windows PE32+ executable image (`.exe`) with
/// `.text` (including `_start` -> `main` -> `ExitProcess` + IAT jump stubs) and
/// `.rdata` (Import Directory Table + ILT + IAT for `KERNEL32.dll` and `neoc.dll`).
/// Requires ZERO external `link.exe` / `lld`.
pub fn emit_pe_64(prog: &LinkedProgram) -> Vec<u8> {
    assert_eq!(
        prog.arch,
        TargetArch::X86_64,
        "emit_pe_64 only supports x86-64"
    );
    const TEXT_RVA: u32 = 0x1000;
    const FILE_ALIGN: u32 = 0x200;
    const SECT_ALIGN: u32 = 0x1000;

    // `_start` entry wrapper (19 bytes) follows 16-byte aligned `prog.code`.
    let start_off = align_up_usize(prog.code.len(), 16);
    let text_len = start_off + 19;
    let text_vsize = text_len as u32;
    let text_raw_size = align_up_usize(text_len, FILE_ALIGN as usize) as u32;
    let rdata_rva = TEXT_RVA + align_up_usize(text_len.max(1), SECT_ALIGN as usize) as u32;

    // Partition imports into real DLL buckets (`KERNEL32.dll`, `neoc.dll`, and `@link` DLLs).
    // Only DLLs with at least one imported symbol receive an Import Directory Table entry.
    let mut dlls: Vec<(String, Vec<&str>)> = vec![("KERNEL32.dll".to_string(), vec!["ExitProcess"])];
    let mut rt_dll_idx: Option<usize> = None;
    let mut imp_slot_loc: Vec<(usize, usize)> = Vec::with_capacity(prog.imports.len());
    for imp in &prog.imports {
        let name = imp.name.as_str();
        let di = match &imp.lib {
            ImportLib::System => 0,
            ImportLib::Runtime => *rt_dll_idx.get_or_insert_with(|| {
                let idx = dlls.len();
                dlls.push(("neoc.dll".to_string(), Vec::new()));
                idx
            }),
            ImportLib::Named(target) => {
                let dll_name = if target.ends_with(".dll") || target.ends_with(".DLL") {
                    target.clone()
                } else {
                    format!("{target}.dll")
                };
                if let Some(pos) = dlls.iter().position(|(n, _)| n.eq_ignore_ascii_case(&dll_name)) {
                    pos
                } else {
                    let idx = dlls.len();
                    dlls.push((dll_name, Vec::new()));
                    idx
                }
            }
        };
        let syms = &mut dlls[di].1;
        if let Some(pos) = syms.iter().position(|&s| s == name) {
            imp_slot_loc.push((di, pos));
        } else {
            let pos = syms.len();
            syms.push(name);
            imp_slot_loc.push((di, pos));
        }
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

    let rdata_vsize = rdata.len() as u32;
    let rdata_raw_size = align_up_usize(rdata.len().max(1), FILE_ALIGN as usize) as u32;
    let text_raw_ptr = FILE_ALIGN;
    let rdata_raw_ptr = text_raw_ptr + text_raw_size;
    let img_size = rdata_rva + align_up_usize(rdata.len().max(1), SECT_ALIGN as usize) as u32;

    // Pre-size final PE buffer once: copy `prog.code` directly and patch in place.
    let mut out = vec![0u8; (rdata_raw_ptr + rdata_raw_size) as usize];
    write_pe32plus_headers(
        &mut out,
        prog.arch,
        TEXT_RVA + start_off as u32,
        img_size,
        6,
        PE_SUBSYSTEM_CONSOLE,
        0x0560, // HIGH_ENTROPY_VA | DYNAMIC_BASE | NX_COMPAT | NO_SEH
        &[(1, idt_rva, idt_size), (12, iat_rva, iat_size)],
        &[
            (*b".text\0\0\0", text_vsize, TEXT_RVA, text_raw_size, text_raw_ptr, 0x6000_0020),
            (*b".rdata\0\0", rdata_vsize, rdata_rva, rdata_raw_size, rdata_raw_ptr, 0x4000_0040),
        ],
    );

    // Write `.text` directly into `out`, append `_start`, and patch IAT stubs in place.
    let text_slice = &mut out[text_raw_ptr as usize..text_raw_ptr as usize + text_len];
    text_slice[..prog.code.len()].copy_from_slice(&prog.code);
    text_slice[prog.code.len()..start_off].fill(0x90);

    let main_off = prog.entry_offset.unwrap_or(0);
    let call_disp_off = start_off + 5;
    let main_disp = (main_off as i64 - (call_disp_off as i64 + 4)) as i32;
    let exit_disp_off = start_off + 13;
    let exit_iat_rva = rdata_rva + iat_offsets[0] as u32;
    let exit_rip = TEXT_RVA + (exit_disp_off as u32) + 4;
    let exit_disp = (exit_iat_rva as i64 - exit_rip as i64) as i32;

    // sub rsp, 40; call main; mov ecx, eax; call [rip + ExitProcess]; ud2
    text_slice[start_off..start_off + 4].copy_from_slice(&[0x48, 0x83, 0xEC, 0x28]);
    text_slice[start_off + 4] = 0xE8;
    text_slice[call_disp_off..call_disp_off + 4].copy_from_slice(&main_disp.to_le_bytes());
    text_slice[start_off + 9..start_off + 11].copy_from_slice(&[0x89, 0xC1]);
    text_slice[start_off + 11..start_off + 13].copy_from_slice(&[0xFF, 0x15]);
    text_slice[exit_disp_off..exit_disp_off + 4].copy_from_slice(&exit_disp.to_le_bytes());
    text_slice[start_off + 17..start_off + 19].copy_from_slice(&[0x0F, 0x0B]);

    for (idx, imp) in prog.imports.iter().enumerate() {
        if imp.stub_offset == usize::MAX {
            continue;
        }
        let (di, si) = imp_slot_loc[idx];
        let slot_rva = rdata_rva + (iat_offsets[di] + si * 8) as u32;
        let stub_rip = TEXT_RVA + (imp.stub_offset as u32) + 6;
        let disp = (slot_rva as i64 - stub_rip as i64) as i32;
        text_slice[imp.stub_offset] = 0xFF;
        text_slice[imp.stub_offset + 1] = 0x25;
        text_slice[imp.stub_offset + 2..imp.stub_offset + 6].copy_from_slice(&disp.to_le_bytes());
    }
    for (site, sym) in &prog.extern_data_patches {
        if let Some(idx) = prog.imports.iter().position(|i| i.name == *sym) {
            let (di, si) = imp_slot_loc[idx];
            let slot_rva = rdata_rva + (iat_offsets[di] + si * 8) as u32;
            let site_rip = TEXT_RVA + (*site as u32) + 4;
            let disp = (slot_rva as i64 - site_rip as i64) as i32;
            text_slice[*site..*site + 4].copy_from_slice(&disp.to_le_bytes());
        }
    }

    // Write `.rdata` payload.
    out[rdata_raw_ptr as usize..rdata_raw_ptr as usize + rdata.len()].copy_from_slice(&rdata);
    out
}

pub const PE_SUBSYSTEM_WINDOWS: u16 = 2;
pub const PE_SUBSYSTEM_CONSOLE: u16 = 3;
pub const PE_SUBSYSTEM_EFI_APP: u16 = 10;

/// Shared PE32+ DOS/COFF/Optional Header and section table writer for `emit_pe_64` and `emit_uefi_pe`.
#[allow(clippy::too_many_arguments)]
fn write_pe32plus_headers(
    out: &mut [u8],
    arch: TargetArch,
    entry_rva: u32,
    img_size: u32,
    os_ver: u16,
    subsystem: u16,
    dll_chars: u16,
    data_dirs: &[(usize, u32, u32)],
    sections: &[([u8; 8], u32, u32, u32, u32, u32)],
) {
    const FILE_ALIGN: u32 = 0x200;
    const SECT_ALIGN: u32 = 0x1000;
    out[0] = b'M';
    out[1] = b'Z';
    out[0x3C..0x40].copy_from_slice(&0x80u32.to_le_bytes());
    let mut pos = 0x80usize;
    let put = |buf: &mut [u8], p: &mut usize, data: &[u8]| {
        buf[*p..*p + data.len()].copy_from_slice(data);
        *p += data.len();
    };
    let machine: u16 = match arch {
        TargetArch::X86_64 => 0x8664,
        TargetArch::AArch64 => 0xAA64,
    };
    put(out, &mut pos, b"PE\0\0");
    put(out, &mut pos, &machine.to_le_bytes());
    put(out, &mut pos, &(sections.len() as u16).to_le_bytes());
    put(out, &mut pos, &[0u8; 12]);
    put(out, &mut pos, &240u16.to_le_bytes()); // SizeOfOptionalHeader
    put(out, &mut pos, &0x0022u16.to_le_bytes()); // EXECUTABLE_IMAGE | LARGE_ADDRESS_AWARE

    let opt = pos;
    put(out, &mut pos, &0x020Bu16.to_le_bytes()); // PE32+ Magic
    pos = opt + 16;
    put(out, &mut pos, &entry_rva.to_le_bytes());
    pos = opt + 24;
    put(out, &mut pos, &0x0001_4000_0000u64.to_le_bytes()); // ImageBase
    put(out, &mut pos, &SECT_ALIGN.to_le_bytes());
    put(out, &mut pos, &FILE_ALIGN.to_le_bytes());
    if os_ver != 0 {
        pos = opt + 40;
        put(out, &mut pos, &os_ver.to_le_bytes());
        pos = opt + 48;
        put(out, &mut pos, &os_ver.to_le_bytes());
    }
    pos = opt + 56;
    put(out, &mut pos, &img_size.to_le_bytes());
    put(out, &mut pos, &FILE_ALIGN.to_le_bytes()); // SizeOfHeaders
    pos = opt + 68;
    put(out, &mut pos, &subsystem.to_le_bytes());
    put(out, &mut pos, &dll_chars.to_le_bytes());
    pos = opt + 108;
    put(out, &mut pos, &16u32.to_le_bytes()); // NumberOfRvaAndSizes
    for &(dir_idx, rva, sz) in data_dirs {
        pos = opt + 112 + dir_idx * 8;
        put(out, &mut pos, &rva.to_le_bytes());
        put(out, &mut pos, &sz.to_le_bytes());
    }
    pos = opt + 240;
    for &(name, vsize, rva, raw_sz, raw_ptr, chars) in sections {
        put(out, &mut pos, &name);
        put(out, &mut pos, &vsize.to_le_bytes());
        put(out, &mut pos, &rva.to_le_bytes());
        put(out, &mut pos, &raw_sz.to_le_bytes());
        put(out, &mut pos, &raw_ptr.to_le_bytes());
        pos += 12;
        put(out, &mut pos, &chars.to_le_bytes());
    }
}

/// Emits a self-contained freestanding UEFI PE32+ application image (`BOOTX64.EFI` / `BOOTAA64.EFI`)
/// with zero imports, direct `AddressOfEntryPoint` to `@entry`, `Subsystem = 10` (`EFI_APPLICATION`),
/// and a minimal `.reloc` section. Requires ZERO external linker.
pub fn emit_uefi_pe(prog: &LinkedProgram) -> Vec<u8> {
    const TEXT_RVA: u32 = 0x1000;
    const FILE_ALIGN: u32 = 0x200;
    const SECT_ALIGN: u32 = 0x1000;

    let text_len = prog.code.len().max(1);
    let text_vsize = text_len as u32;
    let text_raw_size = align_up_usize(text_len, FILE_ALIGN as usize) as u32;
    let reloc_rva = TEXT_RVA + align_up_usize(text_len, SECT_ALIGN as usize) as u32;
    let reloc_vsize: u32 = 8; // Single empty IMAGE_BASE_RELOCATION block (all internal refs are PC-relative)
    let reloc_raw_size: u32 = FILE_ALIGN;
    let text_raw_ptr: u32 = FILE_ALIGN;
    let reloc_raw_ptr: u32 = text_raw_ptr + text_raw_size;
    let img_size: u32 = reloc_rva + SECT_ALIGN;

    let mut out = vec![0u8; (reloc_raw_ptr + reloc_raw_size) as usize];
    write_pe32plus_headers(
        &mut out,
        prog.arch,
        TEXT_RVA + prog.entry_offset.unwrap_or(0) as u32,
        img_size,
        0,
        PE_SUBSYSTEM_EFI_APP,
        0x0140, // DYNAMIC_BASE | NX_COMPAT
        &[(5, reloc_rva, reloc_vsize)],
        &[
            (*b".text\0\0\0", text_vsize, TEXT_RVA, text_raw_size, text_raw_ptr, 0x6000_0020),
            (*b".reloc\0\0", reloc_vsize, reloc_rva, reloc_raw_size, reloc_raw_ptr, 0x4200_0040),
        ],
    );

    out[text_raw_ptr as usize..text_raw_ptr as usize + prog.code.len()]
        .copy_from_slice(&prog.code);
    // Minimal valid empty base relocation block: VirtualAddress = 0, SizeOfBlock = 8
    let rp = reloc_raw_ptr as usize;
    out[rp..rp + 4].copy_from_slice(&0u32.to_le_bytes());
    out[rp + 4..rp + 8].copy_from_slice(&8u32.to_le_bytes());
    out
}

/// Formats a flat `0xOFFSET SIZE NAME` symbol map for kernel debugging.
pub fn emit_symbol_map(prog: &LinkedProgram) -> String {
    let mut syms: Vec<(usize, &str)> = prog
        .fn_symbols
        .iter()
        .map(|(n, o)| (*o, n.as_str()))
        .collect();
    syms.sort_unstable_by_key(|&(o, _)| o);
    let mut out = String::with_capacity(syms.len() * 40);
    for (i, &(off, name)) in syms.iter().enumerate() {
        let next = syms
            .get(i + 1)
            .map(|&(no, _)| no)
            .unwrap_or(prog.code.len());
        let sz = next.saturating_sub(off);
        use std::fmt::Write;
        let _ = writeln!(out, "0x{off:08x} {sz:6} {name}");
    }
    out
}

/// Emits an ELF64 file with `.text`, `.symtab`, `.strtab`, `.debug_line`, and `.shstrtab`.
/// When `is_reloc` is `true`, emits `ET_REL` (`.o`) for linking; otherwise emits `ET_EXEC`
/// companion debug symbols (`add-symbol-file kernel.sym.elf <text_vaddr>` in GDB).
pub fn emit_elf_with_symbols(prog: &LinkedProgram, text_vaddr: u64, is_reloc: bool) -> Vec<u8> {
    let e_machine: u16 = match prog.arch {
        TargetArch::X86_64 => 62,
        TargetArch::AArch64 => 183,
    };
    let text_align: u64 = if prog.arch == TargetArch::AArch64 { 4096 } else { 16 };
    let debug_line = emit_dwarf_line_table(prog, text_vaddr);
    let mut strtab: Vec<u8> = Vec::with_capacity(1 + prog.fn_symbols.len() * 24);
    strtab.push(0);
    let mut symtab: Vec<u8> = Vec::with_capacity((prog.fn_symbols.len() + 2) * 24);
    symtab.extend_from_slice(&[0u8; 24]); // STN_UNDEF
    // Local section symbol for `.text` (index 1)
    symtab.extend_from_slice(&0u32.to_le_bytes());
    symtab.push(3); // STB_LOCAL | STT_SECTION
    symtab.push(0);
    symtab.extend_from_slice(&1u16.to_le_bytes()); // shndx = 1 (.text)
    symtab.extend_from_slice(&text_vaddr.to_le_bytes());
    symtab.extend_from_slice(&0u64.to_le_bytes());

    let mut syms: Vec<(usize, &str)> = prog
        .fn_symbols
        .iter()
        .map(|(n, o)| (*o, n.as_str()))
        .collect();
    syms.sort_unstable_by_key(|&(o, _)| o);
    for (i, &(off, name)) in syms.iter().enumerate() {
        let st_name = strtab.len() as u32;
        strtab.extend_from_slice(name.as_bytes());
        strtab.push(0);
        let sz = syms
            .get(i + 1)
            .map(|&(no, _)| no)
            .unwrap_or(prog.code.len())
            .saturating_sub(off) as u64;
        symtab.extend_from_slice(&st_name.to_le_bytes());
        symtab.push((1 << 4) | 2); // STB_GLOBAL | STT_FUNC
        symtab.push(0);
        symtab.extend_from_slice(&1u16.to_le_bytes()); // shndx = 1 (.text)
        symtab.extend_from_slice(&(text_vaddr + off as u64).to_le_bytes());
        symtab.extend_from_slice(&sz.to_le_bytes());
    }

    let has_patches = is_reloc
        && (prog.imports.iter().any(|i| i.stub_offset != usize::MAX)
            || !prog.extern_data_patches.is_empty());
    let mut patched_code: Vec<u8> = if has_patches {
        prog.code.clone()
    } else {
        Vec::new()
    };
    let mut rela_text: Vec<u8> = Vec::new();
    if has_patches {
        let mut sym_count: u32 = 2 + syms.len() as u32;
        let mut undef_syms: FxHashMap<&str, u32> = FxHashMap::default();
        for imp in &prog.imports {
            if imp.stub_offset == usize::MAX {
                continue;
            }
            let sym_idx = if let Some(&idx) = undef_syms.get(imp.name.as_str()) {
                idx
            } else {
                let st_name = strtab.len() as u32;
                strtab.extend_from_slice(imp.name.as_bytes());
                strtab.push(0);
                symtab.extend_from_slice(&st_name.to_le_bytes());
                symtab.push(1 << 4); // STB_GLOBAL | STT_NOTYPE
                symtab.push(0);
                symtab.extend_from_slice(&0u16.to_le_bytes()); // SHN_UNDEF
                symtab.extend_from_slice(&0u64.to_le_bytes());
                symtab.extend_from_slice(&0u64.to_le_bytes());
                let idx = sym_count;
                sym_count += 1;
                undef_syms.insert(imp.name.as_str(), idx);
                idx
            };
            match prog.arch {
                TargetArch::X86_64 => {
                    patched_code[imp.stub_offset..imp.stub_offset + 6]
                        .copy_from_slice(&[0xE9, 0, 0, 0, 0, 0x90]);
                    let r_info = ((sym_idx as u64) << 32) | 4; // R_X86_64_PLT32
                    rela_text.extend_from_slice(&((imp.stub_offset + 1) as u64).to_le_bytes());
                    rela_text.extend_from_slice(&r_info.to_le_bytes());
                    rela_text.extend_from_slice(&(-4i64).to_le_bytes());
                }
                TargetArch::AArch64 => {
                    patched_code[imp.stub_offset..imp.stub_offset + 4]
                        .copy_from_slice(&0x1400_0000u32.to_le_bytes());
                    patched_code[imp.stub_offset + 4..imp.stub_offset + 8]
                        .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                    patched_code[imp.stub_offset + 8..imp.stub_offset + 12]
                        .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                    let r_info = ((sym_idx as u64) << 32) | 282; // R_AARCH64_JUMP26
                    rela_text.extend_from_slice(&(imp.stub_offset as u64).to_le_bytes());
                    rela_text.extend_from_slice(&r_info.to_le_bytes());
                    rela_text.extend_from_slice(&0i64.to_le_bytes());
                }
            }
        }
        for (site, sym) in &prog.extern_data_patches {
            let sym_idx = if let Some(&idx) = undef_syms.get(sym.as_str()) {
                idx
            } else {
                let st_name = strtab.len() as u32;
                strtab.extend_from_slice(sym.as_bytes());
                strtab.push(0);
                symtab.extend_from_slice(&st_name.to_le_bytes());
                symtab.push(1 << 4); // STB_GLOBAL | STT_NOTYPE
                symtab.push(0);
                symtab.extend_from_slice(&0u16.to_le_bytes()); // SHN_UNDEF
                symtab.extend_from_slice(&0u64.to_le_bytes());
                symtab.extend_from_slice(&0u64.to_le_bytes());
                let idx = sym_count;
                sym_count += 1;
                undef_syms.insert(sym.as_str(), idx);
                idx
            };
            match prog.arch {
                TargetArch::X86_64 => {
                    let r_info = ((sym_idx as u64) << 32) | 9; // R_X86_64_GOTPCREL
                    rela_text.extend_from_slice(&(*site as u64).to_le_bytes());
                    rela_text.extend_from_slice(&r_info.to_le_bytes());
                    rela_text.extend_from_slice(&(-4i64).to_le_bytes());
                }
                TargetArch::AArch64 => {
                    let r1 = ((sym_idx as u64) << 32) | 311; // R_AARCH64_ADR_GOT_PAGE
                    let r2 = ((sym_idx as u64) << 32) | 312; // R_AARCH64_LD64_GOT_LO12_NC
                    rela_text.extend_from_slice(&(*site as u64).to_le_bytes());
                    rela_text.extend_from_slice(&r1.to_le_bytes());
                    rela_text.extend_from_slice(&0i64.to_le_bytes());
                    rela_text.extend_from_slice(&((*site + 4) as u64).to_le_bytes());
                    rela_text.extend_from_slice(&r2.to_le_bytes());
                    rela_text.extend_from_slice(&0i64.to_le_bytes());
                }
            }
        }
    }

    let has_rela = !rela_text.is_empty();
    // Offsets into shstrtab: .text=1, .symtab=7, .strtab=15, .debug_line=23, .shstrtab=35, .rela.text=45
    let shstrtab: &[u8] = if has_rela {
        b"\0.text\0.symtab\0.strtab\0.debug_line\0.shstrtab\0.rela.text\0"
    } else {
        b"\0.text\0.symtab\0.strtab\0.debug_line\0.shstrtab\0"
    };
    let shnum: u16 = if has_rela { 7 } else { 6 };

    let code_slice: &[u8] = if has_patches { &patched_code } else { &prog.code };
    let text_off = 64u64;
    let symtab_off = align_up_u64(text_off + code_slice.len() as u64, 8);
    let strtab_off = align_up_u64(symtab_off + symtab.len() as u64, 8);
    let dline_off = align_up_u64(strtab_off + strtab.len() as u64, 8);
    let shstr_off = align_up_u64(dline_off + debug_line.len() as u64, 8);
    let rela_off = align_up_u64(shstr_off + shstrtab.len() as u64, 8);
    let shoff = if has_rela {
        align_up_u64(rela_off + rela_text.len() as u64, 8)
    } else {
        rela_off
    };

    let mut out = Vec::with_capacity(shoff as usize + (shnum as usize) * 64);
    out.extend_from_slice(&[0x7F, b'E', b'L', b'F', 2, 1, 1, 0]);
    out.extend_from_slice(&[0u8; 8]);
    out.extend_from_slice(&(if is_reloc { 1u16 } else { 2u16 }).to_le_bytes()); // ET_REL or ET_EXEC
    out.extend_from_slice(&e_machine.to_le_bytes());
    out.extend_from_slice(&1u32.to_le_bytes());
    let entry = if is_reloc {
        0u64
    } else {
        text_vaddr + prog.entry_offset.unwrap_or(0) as u64
    };
    out.extend_from_slice(&entry.to_le_bytes());
    out.extend_from_slice(&0u64.to_le_bytes()); // e_phoff
    out.extend_from_slice(&shoff.to_le_bytes()); // e_shoff
    out.extend_from_slice(&0u32.to_le_bytes());
    out.extend_from_slice(&64u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    out.extend_from_slice(&64u16.to_le_bytes()); // e_shentsize
    out.extend_from_slice(&shnum.to_le_bytes()); // e_shnum
    out.extend_from_slice(&5u16.to_le_bytes());  // e_shstrndx = 5

    out.extend_from_slice(code_slice);
    out.resize(symtab_off as usize, 0);
    out.extend_from_slice(&symtab);
    out.resize(strtab_off as usize, 0);
    out.extend_from_slice(&strtab);
    out.resize(dline_off as usize, 0);
    out.extend_from_slice(&debug_line);
    out.resize(shstr_off as usize, 0);
    out.extend_from_slice(shstrtab);
    if has_rela {
        out.resize(rela_off as usize, 0);
        out.extend_from_slice(&rela_text);
    }
    out.resize(shoff as usize, 0);

    let push_shdr = |buf: &mut Vec<u8>, name: u32, kind: u32, flags: u64, addr: u64, off: u64, sz: u64, link: u32, info: u32, align: u64, entsz: u64| {
        buf.extend_from_slice(&name.to_le_bytes());
        buf.extend_from_slice(&kind.to_le_bytes());
        buf.extend_from_slice(&flags.to_le_bytes());
        buf.extend_from_slice(&addr.to_le_bytes());
        buf.extend_from_slice(&off.to_le_bytes());
        buf.extend_from_slice(&sz.to_le_bytes());
        buf.extend_from_slice(&link.to_le_bytes());
        buf.extend_from_slice(&info.to_le_bytes());
        buf.extend_from_slice(&align.to_le_bytes());
        buf.extend_from_slice(&entsz.to_le_bytes());
    };
    push_shdr(&mut out, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0); // 0: SHT_NULL
    push_shdr(&mut out, 1, 1, 6, text_vaddr, text_off, code_slice.len() as u64, 0, 0, text_align, 0); // 1: .text (ALLOC|EXECINSTR)
    push_shdr(&mut out, 7, 2, 0, 0, symtab_off, symtab.len() as u64, 3, 2, 8, 24); // 2: .symtab (link=.strtab, info=first global=2)
    push_shdr(&mut out, 15, 3, 0, 0, strtab_off, strtab.len() as u64, 0, 0, 1, 0); // 3: .strtab
    push_shdr(&mut out, 23, 1, 0, 0, dline_off, debug_line.len() as u64, 0, 0, 1, 0); // 4: .debug_line
    push_shdr(&mut out, 35, 3, 0, 0, shstr_off, shstrtab.len() as u64, 0, 0, 1, 0); // 5: .shstrtab
    if has_rela {
        push_shdr(&mut out, 45, 4, 0x40, 0, rela_off, rela_text.len() as u64, 2, 1, 8, 24); // 6: .rela.text
    }
    out
}

pub fn emit_elf_object(prog: &LinkedProgram) -> Vec<u8> {
    emit_elf_with_symbols(prog, 0, true)
}

/// Emits a 64-bit COFF relocatable object file (`.obj`) with `.text`, relocations, and COFF symbol table.
pub fn emit_coff_object(prog: &LinkedProgram) -> Vec<u8> {
    let machine: u16 = match prog.arch {
        TargetArch::X86_64 => 0x8664,
        TargetArch::AArch64 => 0xAA64,
    };
    let text_off = 20u32 + 40u32; // COFF header + 1 section header
    let text_len = prog.code.len() as u32;

    let mut syms_bytes: Vec<u8> = Vec::with_capacity(prog.fn_symbols.len() * 18);
    let mut strtab: Vec<u8> = Vec::with_capacity(4 + prog.fn_symbols.len() * 20);
    strtab.extend_from_slice(&[0, 0, 0, 0]); // 4-byte total size header
    for (name, off) in &prog.fn_symbols {
        let nb = name.as_bytes();
        if nb.len() <= 8 {
            let mut slot = [0u8; 8];
            slot[..nb.len()].copy_from_slice(nb);
            syms_bytes.extend_from_slice(&slot);
        } else {
            let str_off = strtab.len() as u32;
            strtab.extend_from_slice(nb);
            strtab.push(0);
            syms_bytes.extend_from_slice(&0u32.to_le_bytes());
            syms_bytes.extend_from_slice(&str_off.to_le_bytes());
        }
        syms_bytes.extend_from_slice(&(*off as u32).to_le_bytes());
        syms_bytes.extend_from_slice(&1i16.to_le_bytes()); // SectionNumber = 1 (.text)
        syms_bytes.extend_from_slice(&0x0020u16.to_le_bytes()); // Type = function
        syms_bytes.push(2); // IMAGE_SYM_CLASS_EXTERNAL
        syms_bytes.push(0); // NumberOfAuxSymbols
    }

    let mut nsyms = prog.fn_symbols.len() as u32;
    let has_patches = prog.imports.iter().any(|i| i.stub_offset != usize::MAX)
        || !prog.extern_data_patches.is_empty();
    let mut patched_code: Vec<u8> = if has_patches {
        prog.code.clone()
    } else {
        Vec::new()
    };
    let mut relocs_bytes: Vec<u8> = Vec::new();
    if has_patches {
        let mut undef_syms: FxHashMap<&str, u32> = FxHashMap::default();
        for imp in &prog.imports {
            if imp.stub_offset == usize::MAX {
                continue;
            }
            let sym_idx = if let Some(&idx) = undef_syms.get(imp.name.as_str()) {
                idx
            } else {
                let nb = imp.name.as_bytes();
                if nb.len() <= 8 {
                    let mut slot = [0u8; 8];
                    slot[..nb.len()].copy_from_slice(nb);
                    syms_bytes.extend_from_slice(&slot);
                } else {
                    let str_off = strtab.len() as u32;
                    strtab.extend_from_slice(nb);
                    strtab.push(0);
                    syms_bytes.extend_from_slice(&0u32.to_le_bytes());
                    syms_bytes.extend_from_slice(&str_off.to_le_bytes());
                }
                syms_bytes.extend_from_slice(&0u32.to_le_bytes());
                syms_bytes.extend_from_slice(&0i16.to_le_bytes()); // IMAGE_SYM_UNDEFINED
                syms_bytes.extend_from_slice(&0x0020u16.to_le_bytes()); // Type = function
                syms_bytes.push(2); // IMAGE_SYM_CLASS_EXTERNAL
                syms_bytes.push(0);
                let idx = nsyms;
                nsyms += 1;
                undef_syms.insert(imp.name.as_str(), idx);
                idx
            };
            match prog.arch {
                TargetArch::X86_64 => {
                    patched_code[imp.stub_offset..imp.stub_offset + 6]
                        .copy_from_slice(&[0xE9, 0, 0, 0, 0, 0x90]);
                    relocs_bytes.extend_from_slice(&((imp.stub_offset + 1) as u32).to_le_bytes());
                    relocs_bytes.extend_from_slice(&sym_idx.to_le_bytes());
                    relocs_bytes.extend_from_slice(&0x0004u16.to_le_bytes()); // IMAGE_REL_AMD64_REL32
                }
                TargetArch::AArch64 => {
                    patched_code[imp.stub_offset..imp.stub_offset + 4]
                        .copy_from_slice(&0x1400_0000u32.to_le_bytes());
                    patched_code[imp.stub_offset + 4..imp.stub_offset + 8]
                        .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                    patched_code[imp.stub_offset + 8..imp.stub_offset + 12]
                        .copy_from_slice(&0xD503_201Fu32.to_le_bytes());
                    relocs_bytes.extend_from_slice(&(imp.stub_offset as u32).to_le_bytes());
                    relocs_bytes.extend_from_slice(&sym_idx.to_le_bytes());
                    relocs_bytes.extend_from_slice(&0x0003u16.to_le_bytes()); // IMAGE_REL_ARM64_BRANCH26
                }
            }
        }
        for (site, sym) in &prog.extern_data_patches {
            let sym_idx = if let Some(&idx) = undef_syms.get(sym.as_str()) {
                idx
            } else {
                let nb = sym.as_bytes();
                if nb.len() <= 8 {
                    let mut slot = [0u8; 8];
                    slot[..nb.len()].copy_from_slice(nb);
                    syms_bytes.extend_from_slice(&slot);
                } else {
                    let str_off = strtab.len() as u32;
                    strtab.extend_from_slice(nb);
                    strtab.push(0);
                    syms_bytes.extend_from_slice(&0u32.to_le_bytes());
                    syms_bytes.extend_from_slice(&str_off.to_le_bytes());
                }
                syms_bytes.extend_from_slice(&0u32.to_le_bytes());
                syms_bytes.extend_from_slice(&0i16.to_le_bytes()); // IMAGE_SYM_UNDEFINED
                syms_bytes.extend_from_slice(&0u16.to_le_bytes()); // Type = data
                syms_bytes.push(2); // IMAGE_SYM_CLASS_EXTERNAL
                syms_bytes.push(0);
                let idx = nsyms;
                nsyms += 1;
                undef_syms.insert(sym.as_str(), idx);
                idx
            };
            match prog.arch {
                TargetArch::X86_64 => {
                    if *site >= 2 && patched_code[*site - 2] == 0x8B {
                        patched_code[*site - 2] = 0x8D; // mov -> lea for direct COFF symbol address
                    }
                    relocs_bytes.extend_from_slice(&(*site as u32).to_le_bytes());
                    relocs_bytes.extend_from_slice(&sym_idx.to_le_bytes());
                    relocs_bytes.extend_from_slice(&0x0004u16.to_le_bytes()); // IMAGE_REL_AMD64_REL32
                }
                TargetArch::AArch64 => {
                    if *site + 8 <= patched_code.len() {
                        let w1 = u32::from_le_bytes(
                            patched_code[*site + 4..*site + 8].try_into().unwrap(),
                        );
                        let rd = w1 & 0x1F;
                        // Rewrite `ldr rd, [rd, #0]` to `add rd, rd, #0` for direct COFF address
                        patched_code[*site + 4..*site + 8]
                            .copy_from_slice(&(0x9100_0000u32 | (rd << 5) | rd).to_le_bytes());
                    }
                    relocs_bytes.extend_from_slice(&(*site as u32).to_le_bytes());
                    relocs_bytes.extend_from_slice(&sym_idx.to_le_bytes());
                    relocs_bytes.extend_from_slice(&0x0004u16.to_le_bytes()); // IMAGE_REL_ARM64_PAGEBASE_REL21
                    relocs_bytes.extend_from_slice(&((*site + 4) as u32).to_le_bytes());
                    relocs_bytes.extend_from_slice(&sym_idx.to_le_bytes());
                    relocs_bytes.extend_from_slice(&0x0005u16.to_le_bytes()); // IMAGE_REL_ARM64_PAGEOFFSET_12A
                }
            }
        }
    }

    let strtab_sz = strtab.len() as u32;
    strtab[0..4].copy_from_slice(&strtab_sz.to_le_bytes());

    let nrelocs = relocs_bytes.len() / 10;
    let reloc_ovfl = nrelocs > 0xFFFF;
    let total_reloc_bytes = relocs_bytes.len() + if reloc_ovfl { 10 } else { 0 };
    let relocs_off = if nrelocs > 0 {
        align_up_usize((text_off + text_len) as usize, 4) as u32
    } else {
        0
    };
    let symtab_off = align_up_usize(
        if nrelocs > 0 {
            relocs_off as usize + total_reloc_bytes
        } else {
            (text_off + text_len) as usize
        },
        4,
    ) as u32;
    let mut text_chars: u32 = match prog.arch {
        TargetArch::X86_64 => 0x6050_0020,  // CNT_CODE | ALIGN_16BYTES | MEM_EXECUTE | MEM_READ
        TargetArch::AArch64 => 0x60D0_0020, // CNT_CODE | ALIGN_4096BYTES | MEM_EXECUTE | MEM_READ
    };
    if reloc_ovfl {
        text_chars |= 0x0100_0000; // IMAGE_SCN_LNK_NRELOC_OVFL
    }
    let hdr_nrelocs: u16 = if reloc_ovfl { 0xFFFF } else { nrelocs as u16 };
    let code_slice: &[u8] = if has_patches { &patched_code } else { &prog.code };

    let mut out = Vec::with_capacity(symtab_off as usize + syms_bytes.len() + strtab.len());
    // COFF File Header (20 bytes)
    out.extend_from_slice(&machine.to_le_bytes());
    out.extend_from_slice(&1u16.to_le_bytes()); // NumberOfSections
    out.extend_from_slice(&0u32.to_le_bytes()); // TimeDateStamp
    out.extend_from_slice(&symtab_off.to_le_bytes());
    out.extend_from_slice(&nsyms.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // SizeOfOptionalHeader
    out.extend_from_slice(&0u16.to_le_bytes()); // Characteristics
    // Section Header 1: `.text` (40 bytes)
    out.extend_from_slice(b".text\0\0\0");
    out.extend_from_slice(&0u32.to_le_bytes()); // VirtualSize
    out.extend_from_slice(&0u32.to_le_bytes()); // VirtualAddress
    out.extend_from_slice(&text_len.to_le_bytes());
    out.extend_from_slice(&text_off.to_le_bytes());
    out.extend_from_slice(&relocs_off.to_le_bytes()); // PointerToRelocations
    out.extend_from_slice(&0u32.to_le_bytes()); // PointerToLinenumbers
    out.extend_from_slice(&hdr_nrelocs.to_le_bytes()); // NumberOfRelocations
    out.extend_from_slice(&0u16.to_le_bytes()); // NumberOfLinenumbers
    out.extend_from_slice(&text_chars.to_le_bytes());
    out.extend_from_slice(code_slice);
    if nrelocs > 0 {
        out.resize(relocs_off as usize, 0);
        if reloc_ovfl {
            out.extend_from_slice(&((nrelocs + 1) as u32).to_le_bytes());
            out.extend_from_slice(&0u32.to_le_bytes());
            out.extend_from_slice(&0u16.to_le_bytes());
        }
        out.extend_from_slice(&relocs_bytes);
    }
    out.resize(symtab_off as usize, 0);
    out.extend_from_slice(&syms_bytes);
    out.extend_from_slice(&strtab);
    out
}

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
    let import_count = u32::try_from(prog.imports.len())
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
        extra_cap += 6 + imp.name.len();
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
        let stub_off = u32::try_from(imp.stub_offset)
            .map_err(|_| "import stub offset exceeds 4 GiB".to_string())?;
        let name_bytes = imp.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| format!("import symbol name too long: `{}`", imp.name))?;
        out.extend_from_slice(&stub_off.to_le_bytes());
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
