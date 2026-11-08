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

#[derive(Clone, Debug)]
pub struct DecodedInst {
    pub offset: usize,
    pub len: usize,
    pub bytes: Vec<u8>,
    pub mnemonic: String,
    pub operands: String,
    pub comment: Option<String>,
}

#[derive(Clone, Debug, Default)]
pub struct AsmStats {
    pub total_instructions: usize,
    pub total_bytes: usize,
    pub function_count: usize,
    pub jump_count: usize,
    pub call_count: usize,
}

/// Disassemble a compiled module with full symbol and source mapping.
pub fn disassemble_module(
    module: &CompiledModule,
    _sema: Option<&Sema>,
    source_map: Option<&SourceMap>,
    src: Option<&str>,
    options: &DisasmOptions,
) -> String {
    let mut out = String::with_capacity(module.asm.code.len() * 4);
    let code = &module.asm.code;
    let symbols = &module.symbols;

    if code.is_empty() {
        return "; Empty module (0 bytes of code)\n".to_string();
    }

    if symbols.is_empty() {
        // Disassemble entire code block as a single unnamed section
        disassemble_range(code, 0, code.len(), "code", symbols, source_map, src, options, &mut out);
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

        disassemble_range(code, start, end, &sym.name, symbols, source_map, src, options, &mut out);
    }

    out
}

fn disassemble_range(
    code: &[u8],
    start: usize,
    end: usize,
    name: &str,
    symbols: &[SymbolInfo],
    _source_map: Option<&SourceMap>,
    _src: Option<&str>,
    options: &DisasmOptions,
    out: &mut String,
) {
    if !options.no_comments {
        out.push_str(&format!("\n; === {} (offset: 0x{:x}, size: {} bytes) ===\n", name, start, end - start));
    }
    out.push_str(&format!("{}:\n", name));

    let mut pc = start;
    while pc < end {
        let inst = match options.target {
            TargetArch::AArch64 => {
                if pc + 4 <= code.len() {
                    let word = u32::from_le_bytes([code[pc], code[pc + 1], code[pc + 2], code[pc + 3]]);
                    decode_arm64(word, pc, symbols)
                } else {
                    DecodedInst {
                        offset: pc,
                        len: 1,
                        bytes: vec![code[pc]],
                        mnemonic: ".byte".to_string(),
                        operands: format!("0x{:02x}", code[pc]),
                        comment: None,
                    }
                }
            }
            TargetArch::X86_64 => decode_x86_64(&code[pc..end.min(code.len())], pc, symbols),
        };

        let inst_len = inst.len.max(1);

        if options.show_bytes {
            let mut byte_str = String::new();
            for b in &inst.bytes {
                byte_str.push_str(&format!("{:02x} ", b));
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

        pc += inst_len;
    }
}

pub fn decode_arm64(word: u32, offset: usize, symbols: &[SymbolInfo]) -> DecodedInst {
    let bytes = word.to_le_bytes().to_vec();

    // Helper to format register names
    let reg_x = |r: u32| -> &'static str {
        match r {
            0 => "x0", 1 => "x1", 2 => "x2", 3 => "x3", 4 => "x4", 5 => "x5", 6 => "x6", 7 => "x7",
            8 => "x8", 9 => "x9", 10 => "x10", 11 => "x11", 12 => "x12", 13 => "x13", 14 => "x14", 15 => "x15",
            16 => "x16", 17 => "x17", 18 => "x18", 19 => "x19", 20 => "x20", 21 => "x21", 22 => "x22", 23 => "x23",
            24 => "x24", 25 => "x25", 26 => "x26", 27 => "x27", 28 => "x28", 29 => "fp", 30 => "lr", 31 => "sp",
            _ => "xzr",
        }
    };

    let reg_w = |r: u32| -> &'static str {
        match r {
            0 => "w0", 1 => "w1", 2 => "w2", 3 => "w3", 4 => "w4", 5 => "w5", 6 => "w6", 7 => "w7",
            8 => "w8", 9 => "w9", 10 => "w10", 11 => "w11", 12 => "w12", 13 => "w13", 14 => "w14", 15 => "w15",
            16 => "w16", 17 => "w17", 18 => "w18", 19 => "w19", 20 => "w20", 21 => "w21", 22 => "w22", 23 => "w23",
            24 => "w24", 25 => "w25", 26 => "w26", 27 => "w27", 28 => "w28", 29 => "w29", 30 => "w30", 31 => "wsp",
            _ => "wzr",
        }
    };

    let cond_str = |c: u32| -> &'static str {
        match c {
            0 => "eq", 1 => "ne", 2 => "hs", 3 => "lo", 4 => "mi", 5 => "pl", 6 => "vs", 7 => "vc",
            8 => "hi", 9 => "ls", 10 => "ge", 11 => "lt", 12 => "gt", 13 => "le", 14 => "al", _ => "nv",
        }
    };

    let resolve_symbol = |target: usize| -> Option<String> {
        for s in symbols {
            if s.offset == target {
                return Some(s.name.clone());
            }
        }
        None
    };

    // 1. Return
    if word == 0xD65F03C0 {
        return DecodedInst { offset, len: 4, bytes, mnemonic: "ret".into(), operands: String::new(), comment: None };
    }
    if (word & 0xFFFFFC1F) == 0xD65F0000 {
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "ret".into(), operands: reg_x(rn).into(), comment: None };
    }

    // 2. Branch register (br Xn, blr Xn)
    if (word & 0xFFFFFC1F) == 0xD61F0000 {
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "br".into(), operands: reg_x(rn).into(), comment: None };
    }
    if (word & 0xFFFFFC1F) == 0xD63F0000 {
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "blr".into(), operands: reg_x(rn).into(), comment: None };
    }

    // 2.5. ADR (PC-relative address)
    if (word & 0x9F000000) == 0x10000000 {
        let rd = word & 0x1F;
        let immlo = (word >> 29) & 3;
        let immhi = (word >> 5) & 0x7FFFF;
        let imm21 = (immhi << 2) | immlo;
        let signed_diff = ((imm21 as i32) << 11) >> 11;
        let target = (offset as isize + signed_diff as isize) as usize;
        let sym_name = resolve_symbol(target);
        let operands = if let Some(ref sym) = sym_name {
            format!("{}, {}", reg_x(rd), sym)
        } else {
            format!("{}, 0x{:x}", reg_x(rd), target)
        };
        let comment = if sym_name.is_some() {
            Some(format!("target: 0x{:x}", target))
        } else {
            None
        };
        return DecodedInst { offset, len: 4, bytes, mnemonic: "adr".into(), operands, comment };
    }
    if (word & 0x7C000000) == 0x14000000 {
        let is_bl = (word >> 31) & 1 == 1;
        let imm26 = (word & 0x03FFFFFF) as i32;
        let signed = (imm26 << 6) >> 4; // Sign extend and shift << 2
        let target = (offset as isize + signed as isize) as usize;
        let mnemonic = if is_bl { "bl" } else { "b" };
        let sym_name = resolve_symbol(target);
        let operands = if let Some(ref sym) = sym_name {
            sym.clone()
        } else {
            format!("0x{:x}", target)
        };
        let comment = if sym_name.is_none() {
            Some(format!("target: 0x{:x}", target))
        } else {
            None
        };
        return DecodedInst { offset, len: 4, bytes, mnemonic: mnemonic.into(), operands, comment };
    }

    // 4. Conditional branch (b.cond)
    if (word & 0xFF000010) == 0x54000000 {
        let cond = word & 0xF;
        let imm19 = ((word >> 5) & 0x7FFFF) as i32;
        let signed = (imm19 << 13) >> 11;
        let target = (offset as isize + signed as isize) as usize;
        let mnemonic = format!("b.{}", cond_str(cond));
        let sym_name = resolve_symbol(target);
        let operands = if let Some(ref sym) = sym_name {
            sym.clone()
        } else {
            format!("0x{:x}", target)
        };
        return DecodedInst { offset, len: 4, bytes, mnemonic, operands, comment: Some(format!("target: 0x{:x}", target)) };
    }

    // 5. Compare and branch (cbz / cbnz)
    if (word & 0x7E000000) == 0x34000000 {
        let is_64 = (word >> 31) & 1 == 1;
        let is_cbnz = (word >> 24) & 1 == 1;
        let rt = word & 0x1F;
        let imm19 = ((word >> 5) & 0x7FFFF) as i32;
        let signed = (imm19 << 13) >> 11;
        let target = (offset as isize + signed as isize) as usize;
        let mnemonic = if is_cbnz { "cbnz" } else { "cbz" };
        let reg = if is_64 { reg_x(rt) } else { reg_w(rt) };
        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: mnemonic.into(),
            operands: format!("{}, 0x{:x}", reg, target),
            comment: Some(format!("target: 0x{:x}", target)),
        };
    }

    // 6. Load/Store Pair (stp / ldp)
    if (word & 0x3E000000) == 0x28000000 {
        let is_64 = (word >> 31) & 1 == 1;
        let is_load = (word >> 22) & 1 == 1;
        let mode = (word >> 23) & 3; // 0b01: post-index, 0b10: signed offset, 0b11: pre-index
        let imm7 = ((word >> 15) & 0x7F) as i32;
        let signed_imm = ((imm7 << 25) >> 25) * if is_64 { 8 } else { 4 };
        let rt2 = (word >> 10) & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rt1 = word & 0x1F;

        let mnemonic = if is_load { "ldp" } else { "stp" };
        let r1 = if is_64 { reg_x(rt1) } else { reg_w(rt1) };
        let r2 = if is_64 { reg_x(rt2) } else { reg_w(rt2) };
        let r_base = reg_x(rn);

        let operands = match mode {
            1 => format!("{}, {}, [{}], #{}", r1, r2, r_base, signed_imm),
            3 => format!("{}, {}, [{}, #{} ]!", r1, r2, r_base, signed_imm),
            _ => {
                if signed_imm == 0 {
                    format!("{}, {}, [{}]", r1, r2, r_base)
                } else {
                    format!("{}, {}, [{}, #{}]", r1, r2, r_base, signed_imm)
                }
            }
        };
        return DecodedInst { offset, len: 4, bytes, mnemonic: mnemonic.into(), operands, comment: None };
    }

    // 7. Load/Store Register (str / ldr unscaled / pre / post)
    if (word & 0x3F000000) == 0x38000000 {
        let size = (word >> 30) & 3;
        let is_load = (word >> 22) & 1 == 1;
        let rt = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let imm9 = ((word >> 12) & 0x1FF) as i32;
        let signed_imm = (imm9 << 23) >> 23;
        let mode = (word >> 10) & 3; // 0b01: post-index, 0b11: pre-index, 0b00: unscaled

        let mnemonic = match (is_load, size) {
            (true, 3) => "ldr",
            (true, 2) => "ldr",
            (true, 1) => "ldrh",
            (true, 0) => "ldrb",
            (false, 3) => "str",
            (false, 2) => "str",
            (false, 1) => "strh",
            (false, 0) => "strb",
            _ => "ldr",
        };
        let reg = if size == 3 { reg_x(rt) } else { reg_w(rt) };
        let r_base = reg_x(rn);

        let operands = match mode {
            1 => format!("{}, [{}], #{}", reg, r_base, signed_imm),
            3 => format!("{}, [{}, #{}]!", reg, r_base, signed_imm),
            _ => {
                if signed_imm == 0 {
                    format!("{}, [{}]", reg, r_base)
                } else {
                    format!("{}, [{}, #{}]", reg, r_base, signed_imm)
                }
            }
        };
        return DecodedInst { offset, len: 4, bytes, mnemonic: mnemonic.into(), operands, comment: None };
    }

    // 8. Load/Store Unsigned Immediate (ldr / str unsigned offset)
    if (word & 0x3F000000) == 0x39000000 {
        let size = (word >> 30) & 3;
        let is_load = (word >> 22) & 1 == 1;
        let imm12 = ((word >> 10) & 0xFFF) as usize;
        let scale = size as usize;
        let offset_bytes = imm12 << scale;
        let rn = (word >> 5) & 0x1F;
        let rt = word & 0x1F;

        let mnemonic = match (is_load, size) {
            (true, 3) => "ldr",
            (true, 2) => "ldr",
            (true, 1) => "ldrh",
            (true, 0) => "ldrb",
            (false, 3) => "str",
            (false, 2) => "str",
            (false, 1) => "strh",
            (false, 0) => "strb",
            _ => "ldr",
        };
        let reg = if size == 3 { reg_x(rt) } else { reg_w(rt) };
        let r_base = reg_x(rn);

        let operands = if offset_bytes == 0 {
            format!("{}, [{}]", reg, r_base)
        } else {
            format!("{}, [{}, #{}]", reg, r_base, offset_bytes)
        };
        return DecodedInst { offset, len: 4, bytes, mnemonic: mnemonic.into(), operands, comment: None };
    }

    // 9. Move wide immediate (movz, movk)
    if (word & 0x1F800000) == 0x12800000 {
        let is_64 = (word >> 31) & 1 == 1;
        let opc = (word >> 29) & 3;
        let hw = (word >> 21) & 3;
        let imm16 = (word >> 5) & 0xFFFF;
        let rd = word & 0x1F;
        let mnemonic = match opc {
            2 => "movz",
            3 => "movk",
            _ => "movn",
        };
        let reg = if is_64 { reg_x(rd) } else { reg_w(rd) };
        let shift = hw * 16;
        let operands = if shift == 0 {
            format!("{}, #{}", reg, imm16)
        } else {
            format!("{}, #{}, lsl #{}", reg, imm16, shift)
        };
        return DecodedInst { offset, len: 4, bytes, mnemonic: mnemonic.into(), operands, comment: None };
    }

    // 10. Add/Subtract Immediate (add, sub, cmp, cmn)
    if (word & 0x1F000000) == 0x11000000 {
        let is_64 = (word >> 31) & 1 == 1;
        let is_sub = (word >> 30) & 1 == 1;
        let set_flags = (word >> 29) & 1 == 1;
        let shift = (word >> 22) & 1 == 1;
        let imm12 = ((word >> 10) & 0xFFF) * if shift { 4096 } else { 1 };
        let rn = (word >> 5) & 0x1F;
        let rd = word & 0x1F;

        if set_flags && rd == 31 {
            let mnemonic = if is_sub { "cmp" } else { "cmn" };
            let reg_n = if is_64 { reg_x(rn) } else { reg_w(rn) };
            return DecodedInst {
                offset,
                len: 4,
                bytes,
                mnemonic: mnemonic.into(),
                operands: format!("{}, #{}", reg_n, imm12),
                comment: None,
            };
        }

        let mnemonic = if is_sub { "sub" } else { "add" };
        let reg_d = if is_64 { reg_x(rd) } else { reg_w(rd) };
        let reg_n = if is_64 { reg_x(rn) } else { reg_w(rn) };

        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: mnemonic.into(),
            operands: format!("{}, {}, #{}", reg_d, reg_n, imm12),
            comment: None,
        };
    }

    // 11. Add/Subtract Shifted Register (add, sub, cmp, neg)
    if (word & 0x1F000000) == 0x0B000000 {
        let is_64 = (word >> 31) & 1 == 1;
        let is_sub = (word >> 30) & 1 == 1;
        let set_flags = (word >> 29) & 1 == 1;
        let rm = (word >> 16) & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rd = word & 0x1F;

        if set_flags && rd == 31 {
            let mnemonic = if is_sub { "cmp" } else { "cmn" };
            let r_n = if is_64 { reg_x(rn) } else { reg_w(rn) };
            let r_m = if is_64 { reg_x(rm) } else { reg_w(rm) };
            return DecodedInst {
                offset,
                len: 4,
                bytes,
                mnemonic: mnemonic.into(),
                operands: format!("{}, {}", r_n, r_m),
                comment: None,
            };
        }

        if is_sub && rn == 31 {
            let r_d = if is_64 { reg_x(rd) } else { reg_w(rd) };
            let r_m = if is_64 { reg_x(rm) } else { reg_w(rm) };
            return DecodedInst {
                offset,
                len: 4,
                bytes,
                mnemonic: "neg".into(),
                operands: format!("{}, {}", r_d, r_m),
                comment: None,
            };
        }

        let mnemonic = if is_sub { "sub" } else { "add" };
        let r_d = if is_64 { reg_x(rd) } else { reg_w(rd) };
        let r_n = if is_64 { reg_x(rn) } else { reg_w(rn) };
        let r_m = if is_64 { reg_x(rm) } else { reg_w(rm) };

        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: mnemonic.into(),
            operands: format!("{}, {}, {}", r_d, r_n, r_m),
            comment: None,
        };
    }

    // 12. Logical Shifted Register (and, orr, eor, tst, mov, mvn)
    if (word & 0x1F000000) == 0x0A000000 {
        let is_64 = (word >> 31) & 1 == 1;
        let opc = (word >> 29) & 3;
        let n = (word >> 21) & 1 == 1;
        let rm = (word >> 16) & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rd = word & 0x1F;

        let r_d = if is_64 { reg_x(rd) } else { reg_w(rd) };
        let r_n = if is_64 { reg_x(rn) } else { reg_w(rn) };
        let r_m = if is_64 { reg_x(rm) } else { reg_w(rm) };

        // mov Xd, Xm (orr Xd, xzr, Xm)
        if opc == 1 && !n && rn == 31 {
            return DecodedInst {
                offset,
                len: 4,
                bytes,
                mnemonic: "mov".into(),
                operands: format!("{}, {}", r_d, r_m),
                comment: None,
            };
        }

        // mvn Xd, Xm (orn Xd, xzr, Xm)
        if opc == 1 && n && rn == 31 {
            return DecodedInst {
                offset,
                len: 4,
                bytes,
                mnemonic: "mvn".into(),
                operands: format!("{}, {}", r_d, r_m),
                comment: None,
            };
        }

        // tst Xn, Xm (ands xzr, Xn, Xm)
        if opc == 3 && !n && rd == 31 {
            return DecodedInst {
                offset,
                len: 4,
                bytes,
                mnemonic: "tst".into(),
                operands: format!("{}, {}", r_n, r_m),
                comment: None,
            };
        }

        let mnemonic = match (opc, n) {
            (0, false) => "and",
            (0, true) => "bic",
            (1, false) => "orr",
            (1, true) => "orn",
            (2, false) => "eor",
            (2, true) => "eon",
            (3, false) => "ands",
            (3, true) => "bics",
            _ => "and",
        };

        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: mnemonic.into(),
            operands: format!("{}, {}, {}", r_d, r_n, r_m),
            comment: None,
        };
    }

    // 13. Data Processing 3 source (mul, msub, madd)
    if (word & 0x1F000000) == 0x1B000000 {
        let is_64 = (word >> 31) & 1 == 1;
        let op31 = (word >> 15) & 1 == 1;
        let rm = (word >> 16) & 0x1F;
        let ra = (word >> 10) & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rd = word & 0x1F;

        let r_d = if is_64 { reg_x(rd) } else { reg_w(rd) };
        let r_n = if is_64 { reg_x(rn) } else { reg_w(rn) };
        let r_m = if is_64 { reg_x(rm) } else { reg_w(rm) };

        if !op31 && ra == 31 {
            return DecodedInst {
                offset,
                len: 4,
                bytes,
                mnemonic: "mul".into(),
                operands: format!("{}, {}, {}", r_d, r_n, r_m),
                comment: None,
            };
        }

        let r_a = if is_64 { reg_x(ra) } else { reg_w(ra) };
        let mnemonic = if op31 { "msub" } else { "madd" };
        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: mnemonic.into(),
            operands: format!("{}, {}, {}, {}", r_d, r_n, r_m, r_a),
            comment: None,
        };
    }

    // 14. Data Processing 2 source (sdiv, udiv, lslv, lsrv, asrv)
    if (word & 0x1FE00000) == 0x1AC00000 {
        let is_64 = (word >> 31) & 1 == 1;
        let opcode = (word >> 10) & 0x3F;
        let rm = (word >> 16) & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rd = word & 0x1F;

        let r_d = if is_64 { reg_x(rd) } else { reg_w(rd) };
        let r_n = if is_64 { reg_x(rn) } else { reg_w(rn) };
        let r_m = if is_64 { reg_x(rm) } else { reg_w(rm) };

        let mnemonic = match opcode {
            2 => "udiv",
            3 => "sdiv",
            8 => "lsl",
            9 => "lsr",
            10 => "asr",
            _ => "dp2",
        };

        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: mnemonic.into(),
            operands: format!("{}, {}, {}", r_d, r_n, r_m),
            comment: None,
        };
    }

    // 15. Conditional select (csel, cset)
    if (word & 0x1FE00000) == 0x1A800000 {
        let is_64 = (word >> 31) & 1 == 1;
        let rm = (word >> 16) & 0x1F;
        let cond = (word >> 12) & 0xF;
        let rn = (word >> 5) & 0x1F;
        let rd = word & 0x1F;

        let r_d = if is_64 { reg_x(rd) } else { reg_w(rd) };
        let r_n = if is_64 { reg_x(rn) } else { reg_w(rn) };
        let r_m = if is_64 { reg_x(rm) } else { reg_w(rm) };

        // cset Xd, cond (alias for csel Xd, xzr, xzr, inv_cond)
        if rn == 31 && rm == 31 {
            let inv_cond = cond ^ 1;
            return DecodedInst {
                offset,
                len: 4,
                bytes,
                mnemonic: "cset".into(),
                operands: format!("{}, {}", r_d, cond_str(inv_cond)),
                comment: None,
            };
        }

        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: "csel".into(),
            operands: format!("{}, {}, {}, {}", r_d, r_n, r_m, cond_str(cond)),
            comment: None,
        };
    }

    // 16. System instructions (isb, mrs, brk)
    if word == 0xD5033FDF {
        return DecodedInst { offset, len: 4, bytes, mnemonic: "isb".into(), operands: String::new(), comment: None };
    }
    if word == 0xD503201F {
        return DecodedInst { offset, len: 4, bytes, mnemonic: "nop".into(), operands: String::new(), comment: None };
    }
    if (word & 0xFFFFF000) == 0xD53BE000 {
        let rt = word & 0x1F;
        let sys_reg = if (word & 0x40) != 0 { "cntvct_el0" } else { "cntfrq_el0" };
        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: "mrs".into(),
            operands: format!("{}, {}", reg_x(rt), sys_reg),
            comment: None,
        };
    }
    if (word & 0xFFE0001F) == 0xD4200000 {
        let imm16 = (word >> 5) & 0xFFFF;
        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: "brk".into(),
            operands: format!("#{}", imm16),
            comment: None,
        };
    }
    if (word & 0xFFE0001F) == 0xD4000001 {
        let imm16 = (word >> 5) & 0xFFFF;
        return DecodedInst {
            offset,
            len: 4,
            bytes,
            mnemonic: "svc".into(),
            operands: format!("#0x{:x}", imm16),
            comment: None,
        };
    }

    // 17. Sign-extension / Bitfield (sxtw, sxth, sxtb, uxtw)
    if (word & 0xFFFFFC00) == 0x93407C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "sxtw".into(), operands: format!("{}, {}", reg_x(rd), reg_w(rn)), comment: None };
    }
    if (word & 0xFFFFFC00) == 0x93403C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "sxth".into(), operands: format!("{}, {}", reg_x(rd), reg_w(rn)), comment: None };
    }
    if (word & 0xFFFFFC00) == 0x93401C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "sxtb".into(), operands: format!("{}, {}", reg_x(rd), reg_w(rn)), comment: None };
    }
    if (word & 0xFFFFFC00) == 0xD3407C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "uxtw".into(), operands: format!("{}, {}", reg_x(rd), reg_w(rn)), comment: None };
    }

    // 18. NEON Vector and FP instructions
    if (word & 0xFFFFFC00) == 0x4E040C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "dup".into(), operands: format!("v{}.4s, {}", rd, reg_w(rn)), comment: None };
    }
    if (word & 0xFFFFFC00) == 0x0E043C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "umov".into(), operands: format!("{}, v{}.s[0]", reg_w(rd), rn), comment: None };
    }
    if (word & 0xFFFFFC00) == 0x4EB1B800 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "addv".into(), operands: format!("s{}, v{}.4s", rd, rn), comment: None };
    }
    if (word & 0xFFFFFC00) == 0x4EB1A800 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "sminv".into(), operands: format!("s{}, v{}.4s", rd, rn), comment: None };
    }
    if (word & 0xFFFFFC00) == 0x4EB0A800 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "smaxv".into(), operands: format!("s{}, v{}.4s", rd, rn), comment: None };
    }
    if (word & 0xFFE0FC00) == 0x4EA08400 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "add".into(), operands: format!("v{}.4s, v{}.4s, v{}.4s", rd, rn, rm), comment: None };
    }
    if (word & 0xFFE0FC00) == 0x4EA06C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "smin".into(), operands: format!("v{}.4s, v{}.4s, v{}.4s", rd, rn, rm), comment: None };
    }
    if (word & 0xFFE0FC00) == 0x4EA06400 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "smax".into(), operands: format!("v{}.4s, v{}.4s, v{}.4s", rd, rn, rm), comment: None };
    }
    if (word & 0xFF20FC00) == 0x4E20D400 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fadd".into(), operands: format!("v{}.4s, v{}.4s, v{}.4s", rd, rn, rm), comment: None };
    }
    if (word & 0xFF20FC00) == 0x4EA0D400 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fsub".into(), operands: format!("v{}.4s, v{}.4s, v{}.4s", rd, rn, rm), comment: None };
    }
    if (word & 0xFF20FC00) == 0x4E20DC00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fmul".into(), operands: format!("v{}.4s, v{}.4s, v{}.4s", rd, rn, rm), comment: None };
    }
    if (word & 0xFF20FC00) == 0x4E20FC00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fdiv".into(), operands: format!("v{}.4s, v{}.4s, v{}.4s", rd, rn, rm), comment: None };
    }
    if (word & 0xFF20FC00) == 0x4E20E400 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fcmeq".into(), operands: format!("v{}.4s, v{}.4s, v{}.4s", rd, rn, rm), comment: None };
    }
    if (word & 0xFF20FC00) == 0x6EA0E400 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fcmgt".into(), operands: format!("v{}.4s, v{}.4s, v{}.4s", rd, rn, rm), comment: None };
    }
    if (word & 0xFF20FC00) == 0x4EA01C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        let (mnem, ops) = if rn == rm {
            ("mov", format!("v{}.16b, v{}.16b", rd, rn))
        } else {
            ("orr", format!("v{}.16b, v{}.16b, v{}.16b", rd, rn, rm))
        };
        return DecodedInst { offset, len: 4, bytes, mnemonic: mnem.into(), operands: ops, comment: None };
    }
    if (word & 0xFF20FC00) == 0x6E601C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "bsl".into(), operands: format!("v{}.16b, v{}.16b, v{}.16b", rd, rn, rm), comment: None };
    }
    if (word & 0xFF20FC00) == 0x6E201C00 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "eor".into(), operands: format!("v{}.16b, v{}.16b, v{}.16b", rd, rn, rm), comment: None };
    }
    if (word & 0xFFE0FC00) == 0x3CE06800 {
        let rt = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "ldr".into(), operands: format!("q{}, [{}, {}]", rt, reg_x(rn), reg_x(rm)), comment: None };
    }
    if (word & 0xFFE0FC00) == 0x3CA06800 {
        let rt = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let rm = (word >> 16) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "str".into(), operands: format!("q{}, [{}, {}]", rt, reg_x(rn), reg_x(rm)), comment: None };
    }
    if (word & 0xFFC00000) == 0x3DC00000 {
        let rt = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let pimm = ((word >> 10) & 0xFFF) * 16;
        let ops = if pimm == 0 { format!("q{}, [{}]", rt, reg_x(rn)) } else { format!("q{}, [{}, #{}]", rt, reg_x(rn), pimm) };
        return DecodedInst { offset, len: 4, bytes, mnemonic: "ldr".into(), operands: ops, comment: None };
    }
    if (word & 0xFFC00000) == 0x3D800000 {
        let rt = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        let pimm = ((word >> 10) & 0xFFF) * 16;
        let ops = if pimm == 0 { format!("q{}, [{}]", rt, reg_x(rn)) } else { format!("q{}, [{}, #{}]", rt, reg_x(rn), pimm) };
        return DecodedInst { offset, len: 4, bytes, mnemonic: "str".into(), operands: ops, comment: None };
    }
    if (word & 0xFFFFFC00) == 0x1E260000 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fmov".into(), operands: format!("{}, s{}", reg_w(rd), rn), comment: None };
    }
    if (word & 0xFFFFFC00) == 0x1E270000 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fmov".into(), operands: format!("s{}, {}", rd, reg_w(rn)), comment: None };
    }
    if (word & 0xFFFFFC00) == 0x9E660000 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fmov".into(), operands: format!("{}, d{}", reg_x(rd), rn), comment: None };
    }
    if (word & 0xFFFFFC00) == 0x9E670000 {
        let rd = word & 0x1F;
        let rn = (word >> 5) & 0x1F;
        return DecodedInst { offset, len: 4, bytes, mnemonic: "fmov".into(), operands: format!("d{}, {}", rd, reg_x(rn)), comment: None };
    }

    // Fallback: raw instruction word
    DecodedInst {
        offset,
        len: 4,
        bytes,
        mnemonic: ".inst".into(),
        operands: format!("0x{:08x}", word),
        comment: None,
    }
}

struct ModRmResult {
    reg: u8,
    is_reg: bool,
    rm: u8,
    mem_str: String,
    consumed: usize,
    rip_target: Option<usize>,
}

fn parse_modrm(
    slice: &[u8],
    rex_r: bool,
    rex_x: bool,
    rex_b: bool,
    inst_offset: usize,
    prefix_len: usize,
    extra_imm_len: usize,
) -> Option<ModRmResult> {
    if slice.is_empty() {
        return None;
    }
    let modrm = slice[0];
    let mode = (modrm >> 6) & 3;
    let reg = ((modrm >> 3) & 7) | if rex_r { 8 } else { 0 };
    let rm_raw = modrm & 7;
    let mut idx = 1;

    let reg_name64 = |r: u8| -> &'static str {
        match r & 15 {
            0 => "rax", 1 => "rcx", 2 => "rdx", 3 => "rbx", 4 => "rsp", 5 => "rbp", 6 => "rsi", 7 => "rdi",
            8 => "r8", 9 => "r9", 10 => "r10", 11 => "r11", 12 => "r12", 13 => "r13", 14 => "r14", 15 => "r15",
            _ => "rax",
        }
    };

    if mode == 3 {
        let rm = rm_raw | if rex_b { 8 } else { 0 };
        return Some(ModRmResult {
            reg,
            is_reg: true,
            rm,
            mem_str: String::new(),
            consumed: idx,
            rip_target: None,
        });
    }

    // Memory addressing
    if rm_raw == 4 {
        // SIB byte follows
        if idx >= slice.len() {
            return None;
        }
        let sib = slice[idx];
        idx += 1;
        let scale = (sib >> 6) & 3;
        let index_raw = (sib >> 3) & 7;
        let base_raw = sib & 7;
        let has_index = !(index_raw == 4 && !rex_x);
        let index_reg = index_raw | if rex_x { 8 } else { 0 };

        if mode == 0 && base_raw == 5 {
            // No base, disp32 follows
            if idx + 4 > slice.len() {
                return None;
            }
            let disp = i32::from_le_bytes(slice[idx..idx + 4].try_into().unwrap());
            idx += 4;
            let mem_str = if has_index {
                let scale_factor = 1 << scale;
                if scale_factor > 1 {
                    format!("[{}*{} + {}]", reg_name64(index_reg), scale_factor, disp)
                } else {
                    format!("[{} + {}]", reg_name64(index_reg), disp)
                }
            } else {
                format!("[{}]", disp)
            };
            return Some(ModRmResult {
                reg,
                is_reg: false,
                rm: 0,
                mem_str,
                consumed: idx,
                rip_target: None,
            });
        }

        let base_reg = base_raw | if rex_b { 8 } else { 0 };
        let base_name = reg_name64(base_reg);
        let disp: i32 = if mode == 0 {
            0
        } else if mode == 1 {
            if idx >= slice.len() {
                return None;
            }
            let d = slice[idx] as i8 as i32;
            idx += 1;
            d
        } else {
            if idx + 4 > slice.len() {
                return None;
            }
            let d = i32::from_le_bytes(slice[idx..idx + 4].try_into().unwrap());
            idx += 4;
            d
        };

        let mut s = String::from("[");
        s.push_str(base_name);
        if has_index {
            let scale_factor = 1 << scale;
            let idx_name = reg_name64(index_reg);
            if scale_factor > 1 {
                s.push_str(&format!(" + {}*{}", idx_name, scale_factor));
            } else {
                s.push_str(&format!(" + {}", idx_name));
            }
        }
        if disp > 0 {
            s.push_str(&format!(" + {}", disp));
        } else if disp < 0 {
            s.push_str(&format!(" - {}", -disp));
        }
        s.push(']');

        return Some(ModRmResult {
            reg,
            is_reg: false,
            rm: 0,
            mem_str: s,
            consumed: idx,
            rip_target: None,
        });
    }

    if mode == 0 && rm_raw == 5 {
        // RIP-relative addressing [rip + disp32]
        if idx + 4 > slice.len() {
            return None;
        }
        let disp = i32::from_le_bytes(slice[idx..idx + 4].try_into().unwrap());
        idx += 4;
        let next_ip = inst_offset + prefix_len + idx + extra_imm_len;
        let target = (next_ip as isize + disp as isize) as usize;
        let mem_str = if disp >= 0 {
            format!("[rip + 0x{:x}]", disp)
        } else {
            format!("[rip - 0x{:x}]", -disp)
        };
        return Some(ModRmResult {
            reg,
            is_reg: false,
            rm: 0,
            mem_str,
            consumed: idx,
            rip_target: Some(target),
        });
    }

    // Standard [base + disp]
    let base_reg = rm_raw | if rex_b { 8 } else { 0 };
    let base_name = reg_name64(base_reg);
    let disp: i32 = if mode == 0 {
        0
    } else if mode == 1 {
        if idx >= slice.len() {
            return None;
        }
        let d = slice[idx] as i8 as i32;
        idx += 1;
        d
    } else {
        if idx + 4 > slice.len() {
            return None;
        }
        let d = i32::from_le_bytes(slice[idx..idx + 4].try_into().unwrap());
        idx += 4;
        d
    };

    let mem_str = if disp == 0 {
        format!("[{}]", base_name)
    } else if disp > 0 {
        format!("[{} + {}]", base_name, disp)
    } else {
        format!("[{} - {}]", base_name, -disp)
    };

    Some(ModRmResult {
        reg,
        is_reg: false,
        rm: 0,
        mem_str,
        consumed: idx,
        rip_target: None,
    })
}

pub fn decode_x86_64(slice: &[u8], offset: usize, symbols: &[SymbolInfo]) -> DecodedInst {
    if slice.is_empty() {
        return DecodedInst {
            offset,
            len: 0,
            bytes: Vec::new(),
            mnemonic: String::new(),
            operands: String::new(),
            comment: None,
        };
    }

    let reg_name64 = |r: u8| -> &'static str {
        match r & 15 {
            0 => "rax", 1 => "rcx", 2 => "rdx", 3 => "rbx", 4 => "rsp", 5 => "rbp", 6 => "rsi", 7 => "rdi",
            8 => "r8", 9 => "r9", 10 => "r10", 11 => "r11", 12 => "r12", 13 => "r13", 14 => "r14", 15 => "r15",
            _ => "rax",
        }
    };

    let reg_name32 = |r: u8| -> &'static str {
        match r & 15 {
            0 => "eax", 1 => "ecx", 2 => "edx", 3 => "ebx", 4 => "esp", 5 => "ebp", 6 => "esi", 7 => "edi",
            8 => "r8d", 9 => "r9d", 10 => "r10d", 11 => "r11d", 12 => "r12d", 13 => "r13d", 14 => "r14d", 15 => "r15d",
            _ => "eax",
        }
    };

    let reg_name8 = |r: u8| -> &'static str {
        match r & 15 {
            0 => "al", 1 => "cl", 2 => "dl", 3 => "bl", 4 => "spl", 5 => "bpl", 6 => "sil", 7 => "dil",
            8 => "r8b", 9 => "r9b", 10 => "r10b", 11 => "r11b", 12 => "r12b", 13 => "r13b", 14 => "r14b", 15 => "r15b",
            _ => "al",
        }
    };

    let cond_str = |c: u8| -> &'static str {
        match c & 0xF {
            0 => "o", 1 => "no", 2 => "b", 3 => "ae", 4 => "e", 5 => "ne", 6 => "be", 7 => "a",
            8 => "s", 9 => "ns", 10 => "p", 11 => "np", 12 => "l", 13 => "ge", 14 => "le", 15 => "g",
            _ => "",
        }
    };

    let resolve_symbol = |target: usize| -> Option<String> {
        for s in symbols {
            if s.offset == target {
                return Some(s.name.clone());
            }
        }
        None
    };

    // 1. Check for VEX prefix (0xC4 or 0xC5)
    if slice[0] == 0xC4 || slice[0] == 0xC5 {
        let is_3byte = slice[0] == 0xC4;
        if (is_3byte && slice.len() >= 4) || (!is_3byte && slice.len() >= 3) {
            let (rex_r, rex_x, rex_b, m_mmmm, _rex_w, vvvv, l_bit, pp, opcode, prefix_len) = if is_3byte {
                let b1 = slice[1];
                let b2 = slice[2];
                let opcode = slice[3];
                let r = (b1 & 0x80) == 0;
                let x = (b1 & 0x40) == 0;
                let b = (b1 & 0x20) == 0;
                let m = b1 & 0x1F;
                let w = (b2 & 0x80) != 0;
                let v = ((!b2) >> 3) & 0x0F;
                let l = (b2 & 4) != 0;
                let p = b2 & 3;
                (r, x, b, m, w, v, l, p, opcode, 4)
            } else {
                let b1 = slice[1];
                let opcode = slice[2];
                let r = (b1 & 0x80) == 0;
                let x = false;
                let b = false;
                let m = 1; // 0x0F
                let w = false;
                let v = ((!b1) >> 3) & 0x0F;
                let l = (b1 & 4) != 0;
                let p = b1 & 3;
                (r, x, b, m, w, v, l, p, opcode, 3)
            };

            let vreg_name = |r: u8| -> String {
                let pfx = if l_bit { "ymm" } else { "xmm" };
                format!("{}{}", pfx, r)
            };

            let extra_imm_len = if (m_mmmm == 1 && opcode == 0xC2) || (m_mmmm == 3 && opcode == 0x4A) {
                1
            } else {
                0
            };

            if let Some(mem) = parse_modrm(&slice[prefix_len..], rex_r, rex_x, rex_b, offset, prefix_len, extra_imm_len) {
                let rm_repr = if mem.is_reg {
                    vreg_name(mem.rm)
                } else {
                    mem.mem_str.clone()
                };
                let mut consumed = prefix_len + mem.consumed;
                let mut mnemonic = String::new();
                let mut operands = String::new();
                let mut handled = true;

                match (m_mmmm, pp, opcode) {
                    (1, 0, 0x58) => {
                        mnemonic = "vaddps".into();
                        operands = format!("{}, {}, {}", vreg_name(mem.reg), vreg_name(vvvv), rm_repr);
                    }
                    (1, 0, 0x59) => {
                        mnemonic = "vmulps".into();
                        operands = format!("{}, {}, {}", vreg_name(mem.reg), vreg_name(vvvv), rm_repr);
                    }
                    (1, 0, 0x5C) => {
                        mnemonic = "vsubps".into();
                        operands = format!("{}, {}, {}", vreg_name(mem.reg), vreg_name(vvvv), rm_repr);
                    }
                    (1, 0, 0x5E) => {
                        mnemonic = "vdivps".into();
                        operands = format!("{}, {}, {}", vreg_name(mem.reg), vreg_name(vvvv), rm_repr);
                    }
                    (1, 0, 0x57) => {
                        mnemonic = "vxorps".into();
                        operands = format!("{}, {}, {}", vreg_name(mem.reg), vreg_name(vvvv), rm_repr);
                    }
                    (1, 0, 0xC2) => {
                        mnemonic = "vcmpps".into();
                        if consumed < slice.len() {
                            let imm = slice[consumed];
                            consumed += 1;
                            let pred = match imm & 7 {
                                0 => "eq", 1 => "lt", 2 => "le", 3 => "unord",
                                4 => "neq", 5 => "nlt", 6 => "nle", 7 => "ord",
                                _ => "",
                            };
                            operands = format!("{}, {}, {}, {}", vreg_name(mem.reg), vreg_name(vvvv), rm_repr, pred);
                        }
                    }
                    (1, 0, 0x10) => {
                        mnemonic = "vmovups".into();
                        operands = format!("{}, {}", vreg_name(mem.reg), rm_repr);
                    }
                    (1, 0, 0x11) => {
                        mnemonic = "vmovups".into();
                        operands = format!("{}, {}", rm_repr, vreg_name(mem.reg));
                    }
                    (2, 1, 0x18) => {
                        mnemonic = "vbroadcastss".into();
                        operands = format!("{}, {}", vreg_name(mem.reg), rm_repr);
                    }
                    (3, 1, 0x4A) => {
                        mnemonic = "vblendvps".into();
                        if consumed < slice.len() {
                            let imm = slice[consumed];
                            consumed += 1;
                            let mask = (imm >> 4) & 0x0F;
                            operands = format!("{}, {}, {}, {}", vreg_name(mem.reg), vreg_name(vvvv), rm_repr, vreg_name(mask));
                        }
                    }
                    _ => {
                        handled = false;
                    }
                }

                if handled {
                    let comment = mem.rip_target.and_then(|t| resolve_symbol(t).map(|s| format!("target: {} (0x{:x})", s, t)));
                    return DecodedInst {
                        offset,
                        len: consumed,
                        bytes: slice[..consumed].to_vec(),
                        mnemonic,
                        operands,
                        comment,
                    };
                }
            }
        }
    }

    let mut idx = 0;
    let mut prefix = None;
    let mut rex = 0u8;

    // Optional legacy prefix (0x66, 0xF2, 0xF3)
    if idx < slice.len() && (slice[idx] == 0x66 || slice[idx] == 0xF2 || slice[idx] == 0xF3) {
        prefix = Some(slice[idx]);
        idx += 1;
    }

    // Optional REX prefix (0x40..=0x4F)
    if idx < slice.len() && (slice[idx] >= 0x40 && slice[idx] <= 0x4F) {
        rex = slice[idx];
        idx += 1;
    }

    let rex_w = (rex & 8) != 0;
    let rex_r = (rex & 4) != 0;
    let rex_x = (rex & 2) != 0;
    let rex_b = (rex & 1) != 0;

    if idx >= slice.len() {
        return DecodedInst {
            offset,
            len: 1,
            bytes: vec![slice[0]],
            mnemonic: ".byte".into(),
            operands: format!("0x{:02x}", slice[0]),
            comment: None,
        };
    }

    let b0 = slice[idx];
    idx += 1;

    // 2. Push reg / Pop reg
    if prefix.is_none() && (0x50..=0x57).contains(&b0) {
        let r = (b0 - 0x50) | if rex_b { 8 } else { 0 };
        return DecodedInst {
            offset,
            len: idx,
            bytes: slice[..idx].to_vec(),
            mnemonic: "push".into(),
            operands: reg_name64(r).into(),
            comment: None,
        };
    }
    if prefix.is_none() && (0x58..=0x5F).contains(&b0) {
        let r = (b0 - 0x58) | if rex_b { 8 } else { 0 };
        return DecodedInst {
            offset,
            len: idx,
            bytes: slice[..idx].to_vec(),
            mnemonic: "pop".into(),
            operands: reg_name64(r).into(),
            comment: None,
        };
    }

    // 3. Simple single-byte instructions
    if prefix.is_none() {
        match b0 {
            0xC3 => {
                return DecodedInst {
                    offset,
                    len: idx,
                    bytes: slice[..idx].to_vec(),
                    mnemonic: "ret".into(),
                    operands: String::new(),
                    comment: None,
                };
            }
            0xC9 => {
                return DecodedInst {
                    offset,
                    len: idx,
                    bytes: slice[..idx].to_vec(),
                    mnemonic: "leave".into(),
                    operands: String::new(),
                    comment: None,
                };
            }
            0x90 => {
                return DecodedInst {
                    offset,
                    len: idx,
                    bytes: slice[..idx].to_vec(),
                    mnemonic: "nop".into(),
                    operands: String::new(),
                    comment: None,
                };
            }
            0x99 => {
                let mnem = if rex_w { "cqo" } else { "cdq" };
                return DecodedInst {
                    offset,
                    len: idx,
                    bytes: slice[..idx].to_vec(),
                    mnemonic: mnem.into(),
                    operands: String::new(),
                    comment: None,
                };
            }
            _ => {}
        }
    }

    // 4. Short conditional jumps: jcc rel8 (0x70..=0x7F)
    if prefix.is_none() && (0x70..=0x7F).contains(&b0) && idx < slice.len() {
        let rel = slice[idx] as i8;
        idx += 1;
        let target = ((offset + idx) as isize + rel as isize) as usize;
        let mnemonic = format!("j{}", cond_str(b0 & 0xF));
        let sym_name = resolve_symbol(target);
        let operands = if let Some(ref sym) = sym_name {
            sym.clone()
        } else {
            format!("0x{:x}", target)
        };
        return DecodedInst {
            offset,
            len: idx,
            bytes: slice[..idx].to_vec(),
            mnemonic,
            operands,
            comment: Some(format!("target: 0x{:x}", target)),
        };
    }

    // 5. Short unconditional jump: jmp rel8 (0xEB)
    if prefix.is_none() && b0 == 0xEB && idx < slice.len() {
        let rel = slice[idx] as i8;
        idx += 1;
        let target = ((offset + idx) as isize + rel as isize) as usize;
        let sym_name = resolve_symbol(target);
        let operands = if let Some(ref sym) = sym_name {
            sym.clone()
        } else {
            format!("0x{:x}", target)
        };
        return DecodedInst {
            offset,
            len: idx,
            bytes: slice[..idx].to_vec(),
            mnemonic: "jmp".into(),
            operands,
            comment: Some(format!("target: 0x{:x}", target)),
        };
    }

    // 6. Call rel32 (0xE8) and Jmp rel32 (0xE9)
    if prefix.is_none() && (b0 == 0xE8 || b0 == 0xE9) && idx + 4 <= slice.len() {
        let rel = i32::from_le_bytes([slice[idx], slice[idx + 1], slice[idx + 2], slice[idx + 3]]);
        idx += 4;
        let target = ((offset + idx) as isize + rel as isize) as usize;
        let mnemonic = if b0 == 0xE8 { "call" } else { "jmp" };
        let sym_name = resolve_symbol(target);
        let operands = if let Some(ref sym) = sym_name {
            sym.clone()
        } else {
            format!("0x{:x}", target)
        };
        return DecodedInst {
            offset,
            len: idx,
            bytes: slice[..idx].to_vec(),
            mnemonic: mnemonic.into(),
            operands,
            comment: Some(format!("target: 0x{:x}", target)),
        };
    }

    // 7. Mov reg, imm (0xB8..=0xBF)
    if prefix.is_none() && (0xB8..=0xBF).contains(&b0) {
        let r = (b0 - 0xB8) | if rex_b { 8 } else { 0 };
        if rex_w && idx + 8 <= slice.len() {
            let imm = u64::from_le_bytes(slice[idx..idx + 8].try_into().unwrap());
            idx += 8;
            return DecodedInst {
                offset,
                len: idx,
                bytes: slice[..idx].to_vec(),
                mnemonic: "mov".into(),
                operands: format!("{}, 0x{:x}", reg_name64(r), imm),
                comment: None,
            };
        } else if idx + 4 <= slice.len() {
            let imm = u32::from_le_bytes(slice[idx..idx + 4].try_into().unwrap());
            idx += 4;
            return DecodedInst {
                offset,
                len: idx,
                bytes: slice[..idx].to_vec(),
                mnemonic: "mov".into(),
                operands: format!("{}, 0x{:x}", reg_name32(r), imm),
                comment: None,
            };
        }
    }

    // 8. Two-byte escape (0x0F ...) with or without prefix
    if b0 == 0x0F && idx < slice.len() {
        let b1 = slice[idx];
        idx += 1;

        match b1 {
            0x0B => {
                return DecodedInst { offset, len: idx, bytes: slice[..idx].to_vec(), mnemonic: "ud2".into(), operands: String::new(), comment: None };
            }
            0x05 => {
                return DecodedInst { offset, len: idx, bytes: slice[..idx].to_vec(), mnemonic: "syscall".into(), operands: String::new(), comment: None };
            }
            0x31 => {
                return DecodedInst { offset, len: idx, bytes: slice[..idx].to_vec(), mnemonic: "rdtsc".into(), operands: String::new(), comment: None };
            }
            0xAE if idx < slice.len() && slice[idx] == 0xE8 => {
                idx += 1;
                return DecodedInst { offset, len: idx, bytes: slice[..idx].to_vec(), mnemonic: "lfence".into(), operands: String::new(), comment: None };
            }
            0x01 if idx < slice.len() && slice[idx] == 0xF9 => {
                idx += 1;
                return DecodedInst { offset, len: idx, bytes: slice[..idx].to_vec(), mnemonic: "rdtscp".into(), operands: String::new(), comment: None };
            }
            // Conditional jumps: jcc rel32 (0x0F 0x80..=0x8F)
            0x80..=0x8F => {
                if idx + 4 <= slice.len() {
                    let rel = i32::from_le_bytes([slice[idx], slice[idx + 1], slice[idx + 2], slice[idx + 3]]);
                    idx += 4;
                    let target = ((offset + idx) as isize + rel as isize) as usize;
                    let mnemonic = format!("j{}", cond_str(b1));
                    let sym_name = resolve_symbol(target);
                    let operands = if let Some(ref sym) = sym_name {
                        sym.clone()
                    } else {
                        format!("0x{:x}", target)
                    };
                    return DecodedInst {
                        offset,
                        len: idx,
                        bytes: slice[..idx].to_vec(),
                        mnemonic,
                        operands,
                        comment: Some(format!("target: 0x{:x}", target)),
                    };
                }
            }
            _ => {}
        }

        // ModR/M operations under 0x0F
        let prefix_len = idx;
        if let Some(mem) = parse_modrm(&slice[prefix_len..], rex_r, rex_x, rex_b, offset, prefix_len, 0) {
            let consumed = prefix_len + mem.consumed;
            let reg64 = reg_name64(mem.reg);
            let reg32 = reg_name32(mem.reg);
            let xmm_reg = format!("xmm{}", mem.reg);

            let (rm64, rm32, rm_xmm) = if mem.is_reg {
                (reg_name64(mem.rm).to_string(), reg_name32(mem.rm).to_string(), format!("xmm{}", mem.rm))
            } else {
                (mem.mem_str.clone(), mem.mem_str.clone(), mem.mem_str.clone())
            };

            let comment = mem.rip_target.and_then(|t| resolve_symbol(t).map(|s| format!("target: {} (0x{:x})", s, t)));

            // Conditional set: setcc r/m8 (0x0F 0x90..=0x9F)
            if (0x90..=0x9F).contains(&b1) {
                let r8 = if mem.is_reg { reg_name8(mem.rm).to_string() } else { mem.mem_str.clone() };
                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: format!("set{}", cond_str(b1)),
                    operands: r8,
                    comment,
                };
            }

            // Cmovcc (0x0F 0x40..=0x4F)
            if (0x40..=0x4F).contains(&b1) {
                let r_dst = if rex_w { reg64 } else { reg32 };
                let r_src = if rex_w { rm64 } else { rm32 };
                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: format!("cmov{}", cond_str(b1)),
                    operands: format!("{}, {}", r_dst, r_src),
                    comment,
                };
            }

            // movzx r64/r32, r/m8 (0x0F 0xB6)
            if b1 == 0xB6 {
                let r_dst = if rex_w { reg64 } else { reg32 };
                let r_src = if mem.is_reg { reg_name8(mem.rm).to_string() } else { mem.mem_str };
                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: "movzx".into(),
                    operands: format!("{}, {}", r_dst, r_src),
                    comment,
                };
            }

            // movsbq (0x0F 0xBE)
            if b1 == 0xBE {
                let r_dst = if rex_w { reg64 } else { reg32 };
                let r_src = if mem.is_reg { reg_name8(mem.rm).to_string() } else { mem.mem_str };
                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: "movsbq".into(),
                    operands: format!("{}, {}", r_dst, r_src),
                    comment,
                };
            }

            // movswq (0x0F 0xBF)
            if b1 == 0xBF {
                let r_dst = if rex_w { reg64 } else { reg32 };
                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: "movswq".into(),
                    operands: format!("{}, {}", r_dst, rm32),
                    comment,
                };
            }

            // imul r64/r32, r/m64/r/m32 (0x0F 0xAF)
            if b1 == 0xAF {
                let r_dst = if rex_w { reg64 } else { reg32 };
                let r_src = if rex_w { rm64 } else { rm32 };
                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: "imul".into(),
                    operands: format!("{}, {}", r_dst, r_src),
                    comment,
                };
            }

            // SSE FP operations
            let sse_mnem = match (prefix, b1) {
                (Some(0xF3), 0x58) => Some("addss"),
                (Some(0xF2), 0x58) => Some("addsd"),
                (None, 0x58) => Some("addps"),
                (Some(0xF3), 0x5C) => Some("subss"),
                (Some(0xF2), 0x5C) => Some("subsd"),
                (None, 0x5C) => Some("subps"),
                (Some(0xF3), 0x59) => Some("mulss"),
                (Some(0xF2), 0x59) => Some("mulsd"),
                (None, 0x59) => Some("mulps"),
                (Some(0xF3), 0x5E) => Some("divss"),
                (Some(0xF2), 0x5E) => Some("divsd"),
                (None, 0x5E) => Some("divps"),
                (Some(0xF3), 0x51) => Some("sqrtss"),
                (Some(0xF2), 0x51) => Some("sqrtsd"),
                (Some(0xF3), 0x5D) => Some("minss"),
                (Some(0xF2), 0x5D) => Some("minsd"),
                (Some(0xF3), 0x5F) => Some("maxss"),
                (Some(0xF2), 0x5F) => Some("maxsd"),
                (Some(0x66), 0x57) => Some("xorpd"),
                (None, 0x57) => Some("xorps"),
                (Some(0x66), 0x2E) => Some("ucomisd"),
                (None, 0x2E) => Some("ucomiss"),
                (Some(0xF3), 0x2A) => Some("cvtsi2ss"),
                (Some(0xF2), 0x2A) => Some("cvtsi2sd"),
                (Some(0xF3), 0x2C) => Some("cvttss2si"),
                (Some(0xF2), 0x2C) => Some("cvttsd2si"),
                (Some(0xF3), 0x5A) => Some("cvtss2sd"),
                (Some(0xF2), 0x5A) => Some("cvtsd2ss"),
                (Some(0x66), 0x6E) => Some(if rex_w { "movq" } else { "movd" }),
                (Some(0x66), 0x7E) => Some(if rex_w { "movq" } else { "movd" }),
                (Some(0xF3), 0x10) => Some("movss"),
                (Some(0xF2), 0x10) => Some("movsd"),
                (Some(0xF3), 0x11) => Some("movss"),
                (Some(0xF2), 0x11) => Some("movsd"),
                (None, 0x28) => Some("movaps"),
                (None, 0x29) => Some("movaps"),
                _ => None,
            };

            if let Some(mnem) = sse_mnem {
                let operands = match b1 {
                    0x2A => {
                        // cvtsi2s* xmm, gpr
                        let src = if rex_w { rm64 } else { rm32 };
                        format!("{}, {}", xmm_reg, src)
                    }
                    0x2C => {
                        // cvtts*2si gpr, xmm
                        let dst = if rex_w { reg64 } else { reg32 };
                        format!("{}, {}", dst, rm_xmm)
                    }
                    0x6E => {
                        // movd/movq xmm, gpr
                        let src = if rex_w { rm64 } else { rm32 };
                        format!("{}, {}", xmm_reg, src)
                    }
                    0x7E => {
                        // movd/movq gpr, xmm
                        let dst = if rex_w { rm64 } else { rm32 };
                        format!("{}, {}", dst, xmm_reg)
                    }
                    0x11 | 0x29 => {
                        // store xmm to mem
                        format!("{}, {}", rm_xmm, xmm_reg)
                    }
                    _ => {
                        format!("{}, {}", xmm_reg, rm_xmm)
                    }
                };

                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: mnem.into(),
                    operands,
                    comment,
                };
            }
        }
    }

    // 9. Immediate ALU operations: 0x81 (imm32) and 0x83 (imm8)
    if prefix.is_none() && (b0 == 0x81 || b0 == 0x83) {
        let prefix_len = idx;
        let imm_len = if b0 == 0x81 { 4 } else { 1 };
        if let Some(mem) = parse_modrm(&slice[prefix_len..], rex_r, rex_x, rex_b, offset, prefix_len, imm_len) {
            let mut consumed = prefix_len + mem.consumed;
            let op = mem.reg & 7;
            let mnemonic = match op {
                0 => "add", 1 => "or", 2 => "adc", 3 => "sbb",
                4 => "and", 5 => "sub", 6 => "xor", 7 => "cmp",
                _ => "alu",
            };
            let target_str = if mem.is_reg {
                if rex_w { reg_name64(mem.rm).to_string() } else { reg_name32(mem.rm).to_string() }
            } else {
                mem.mem_str
            };

            if b0 == 0x81 && consumed + 4 <= slice.len() {
                let imm = i32::from_le_bytes(slice[consumed..consumed + 4].try_into().unwrap());
                consumed += 4;
                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: mnemonic.into(),
                    operands: format!("{}, {}", target_str, imm),
                    comment: None,
                };
            } else if b0 == 0x83 && consumed < slice.len() {
                let imm = slice[consumed] as i8;
                consumed += 1;
                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: mnemonic.into(),
                    operands: format!("{}, {}", target_str, imm),
                    comment: None,
                };
            }
        }
    }

    // 10. Group 5 instructions: 0xFF /0 inc, /1 dec, /2 call, /4 jmp, /6 push
    if prefix.is_none() && b0 == 0xFF {
        let prefix_len = idx;
        if let Some(mem) = parse_modrm(&slice[prefix_len..], rex_r, rex_x, rex_b, offset, prefix_len, 0) {
            let consumed = prefix_len + mem.consumed;
            let op = mem.reg & 7;
            let mnemonic = match op {
                0 => "inc", 1 => "dec", 2 => "call", 4 => "jmp", 6 => "push", _ => "op",
            };
            let target_str = if mem.is_reg {
                reg_name64(mem.rm).to_string()
            } else {
                mem.mem_str
            };
            let comment = mem.rip_target.and_then(|t| resolve_symbol(t).map(|s| format!("target: {} (0x{:x})", s, t)));
            return DecodedInst {
                offset,
                len: consumed,
                bytes: slice[..consumed].to_vec(),
                mnemonic: mnemonic.into(),
                operands: target_str,
                comment,
            };
        }
    }

    // 11. Common ModR/M instructions: mov, add, sub, cmp, test, xor, lea, movsxd
    if prefix.is_none() {
        let prefix_len = idx;
        if let Some(mem) = parse_modrm(&slice[prefix_len..], rex_r, rex_x, rex_b, offset, prefix_len, 0) {
            let consumed = prefix_len + mem.consumed;
            let r_reg = if rex_w { reg_name64(mem.reg) } else { reg_name32(mem.reg) };
            let r_rm = if mem.is_reg {
                if rex_w { reg_name64(mem.rm).to_string() } else { reg_name32(mem.rm).to_string() }
            } else {
                mem.mem_str.clone()
            };

            let comment = mem.rip_target.and_then(|t| resolve_symbol(t).map(|s| format!("target: {} (0x{:x})", s, t)));

            let (mnemonic, operands) = match b0 {
                0x89 => ("mov", format!("{}, {}", r_rm, r_reg)),
                0x8B => ("mov", format!("{}, {}", r_reg, r_rm)),
                0x8D => ("lea", format!("{}, {}", r_reg, r_rm)),
                0x63 => {
                    let r64 = reg_name64(mem.reg);
                    let rm32 = if mem.is_reg { reg_name32(mem.rm).to_string() } else { mem.mem_str.clone() };
                    ("movsxd", format!("{}, {}", r64, rm32))
                }
                0x01 => ("add", format!("{}, {}", r_rm, r_reg)),
                0x03 => ("add", format!("{}, {}", r_reg, r_rm)),
                0x29 => ("sub", format!("{}, {}", r_rm, r_reg)),
                0x2B => ("sub", format!("{}, {}", r_reg, r_rm)),
                0x31 => ("xor", format!("{}, {}", r_rm, r_reg)),
                0x33 => ("xor", format!("{}, {}", r_reg, r_rm)),
                0x39 => ("cmp", format!("{}, {}", r_rm, r_reg)),
                0x3B => ("cmp", format!("{}, {}", r_reg, r_rm)),
                0x85 => ("test", format!("{}, {}", r_rm, r_reg)),
                _ => ("op", format!("{}, {}", r_reg, r_rm)),
            };

            if mnemonic != "op" {
                return DecodedInst {
                    offset,
                    len: consumed,
                    bytes: slice[..consumed].to_vec(),
                    mnemonic: mnemonic.into(),
                    operands,
                    comment,
                };
            }
        }
    }

    // Default byte fallback
    DecodedInst {
        offset,
        len: 1,
        bytes: vec![slice[0]],
        mnemonic: ".byte".into(),
        operands: format!("0x{:02x}", slice[0]),
        comment: None,
    }
}
