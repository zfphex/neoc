use crate::compiler::{CompiledModule, SymbolInfo};
use crate::sema::Sema;
use crate::token::SourceMap;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum TargetArch {
    AArch64,
    X86_64,
}

impl TargetArch {
    pub fn host() -> Self {
        #[cfg(target_arch = "aarch64")]
        {
            TargetArch::AArch64
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            TargetArch::X86_64
        }
    }
}

#[derive(Clone, Debug)]
pub struct DisasmOptions {
    pub show_bytes: bool,
    pub show_source: bool,
    pub no_comments: bool,
    pub filter_fn: Option<String>,
    pub target: TargetArch,
}

impl Default for DisasmOptions {
    fn default() -> Self {
        Self {
            show_bytes: false,
            show_source: true,
            no_comments: false,
            filter_fn: None,
            target: TargetArch::host(),
        }
    }
}

#[derive(Clone, Debug, Default)]
pub struct AsmStats {
    pub total_instructions: usize,
    pub total_bytes: usize,
    pub function_count: usize,
    pub jump_count: usize,
    pub call_count: usize,
}

#[derive(Clone, Debug, Default)]
pub struct DecodedInst {
    pub offset: usize,
    pub len: usize,
    pub bytes: Vec<u8>,
    pub mnemonic: String,
    pub operands: String,
    pub comment: Option<String>,
}

pub type AsmEntry = DecodedInst;

/// Disassemble a compiled module using sidecar assembler instruction records.
pub fn disassemble_module(
    module: &CompiledModule,
    _sema: Option<&Sema>,
    _source_map: Option<&SourceMap>,
    _src: Option<&str>,
    options: &DisasmOptions,
) -> String {
    let mut out = String::with_capacity(module.asm.code.len() * 4);
    let code = &module.asm.code;
    let symbols = &module.symbols;
    let entries = &module.asm.asm_entries;

    if code.is_empty() {
        return "; Empty module (0 bytes of code)\n".to_string();
    }

    if symbols.is_empty() {
        disassemble_range(code, entries, 0, code.len(), "code", symbols, options, &mut out);
        return out;
    }

    for (i, sym) in symbols.iter().enumerate() {
        if let Some(ref filter) = options.filter_fn {
            if !sym.name.contains(filter) {
                continue;
            }
        }

        let start = sym.offset;
        let end = if i + 1 < symbols.len() {
            symbols[i + 1].offset.min(code.len())
        } else {
            code.len()
        };

        if start >= code.len() || start >= end {
            continue;
        }

        disassemble_range(code, entries, start, end, &sym.name, symbols, options, &mut out);
    }

    out
}

fn disassemble_range(
    code: &[u8],
    entries: &[AsmEntry],
    start: usize,
    end: usize,
    name: &str,
    _symbols: &[SymbolInfo],
    options: &DisasmOptions,
    out: &mut String,
) {
    if !options.no_comments {
        out.push_str(&format!("\n; === {} (offset: 0x{:x}, size: {} bytes) ===\n", name, start, end - start));
    }
    out.push_str(&format!("{}:\n", name));

    let matching: Vec<&AsmEntry> = entries
        .iter()
        .filter(|e| e.offset >= start && e.offset < end)
        .collect();

    if matching.is_empty() {
        for &b in &code[start..end] {
            out.push_str(&format!("    .byte    0x{:02x}\n", b));
        }
        return;
    }

    for inst in matching {
        let inst_len = inst.len.max(1);
        if options.show_bytes {
            let mut byte_str = String::new();
            let slice_end = (inst.offset + inst_len).min(code.len());
            if inst.offset < slice_end {
                for b in &code[inst.offset..slice_end] {
                    byte_str.push_str(&format!("{:02x} ", b));
                }
            }
            out.push_str(&format!("  {:08x}:  {:<20} {:<8} {}", inst.offset, byte_str, inst.mnemonic, inst.operands));
        } else {
            out.push_str(&format!("    {:<8} {}", inst.mnemonic, inst.operands));
        }

        if !options.no_comments {
            if let Some(ref c) = inst.comment {
                out.push_str(&format!("  ; {}", c));
            }
        }
        out.push('\n');
    }
}

pub fn decode_arm64(word: u32, offset: usize, _symbols: &[SymbolInfo]) -> DecodedInst {
    DecodedInst {
        offset,
        len: 4,
        bytes: word.to_le_bytes().to_vec(),
        mnemonic: "inst".to_string(),
        operands: format!("0x{:08x}", word),
        comment: None,
    }
}

pub fn decode_x86_64(slice: &[u8], offset: usize, _symbols: &[SymbolInfo]) -> DecodedInst {
    let len = slice.len().min(4);
    DecodedInst {
        offset,
        len,
        bytes: slice[..len].to_vec(),
        mnemonic: "inst".to_string(),
        operands: String::new(),
        comment: None,
    }
}
