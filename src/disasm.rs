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

    // 3. Unconditional branch / branch with link (b / bl)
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
    if (word & 0x3B000000) == 0x39000000 {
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

    let mut idx = 0;
    let mut rex = 0u8;

    // Optional REX prefix (0x40..=0x4F)
    if idx < slice.len() && (slice[idx] >= 0x40 && slice[idx] <= 0x4F) {
        rex = slice[idx];
        idx += 1;
    }

    let rex_w = (rex & 8) != 0;
    let rex_r = (rex & 4) != 0;
    let rex_b = (rex & 1) != 0;

    let reg_name64 = |r: u8, b: bool| -> &'static str {
        let num = (r & 7) + if b { 8 } else { 0 };
        match num {
            0 => "rax", 1 => "rcx", 2 => "rdx", 3 => "rbx", 4 => "rsp", 5 => "rbp", 6 => "rsi", 7 => "rdi",
            8 => "r8", 9 => "r9", 10 => "r10", 11 => "r11", 12 => "r12", 13 => "r13", 14 => "r14", 15 => "r15",
            _ => "rax",
        }
    };

    let reg_name32 = |r: u8, b: bool| -> &'static str {
        let num = (r & 7) + if b { 8 } else { 0 };
        match num {
            0 => "eax", 1 => "ecx", 2 => "edx", 3 => "ebx", 4 => "esp", 5 => "ebp", 6 => "esi", 7 => "edi",
            8 => "r8d", 9 => "r9d", 10 => "r10d", 11 => "r11d", 12 => "r12d", 13 => "r13d", 14 => "r14d", 15 => "r15d",
            _ => "eax",
        }
    };

    let reg_name8 = |r: u8, b: bool| -> &'static str {
        let num = (r & 7) + if b { 8 } else { 0 };
        match num {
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

    // 1. push reg / pop reg
    if (0x50..=0x57).contains(&b0) {
        let r = b0 - 0x50;
        let name = reg_name64(r, rex_b);
        return DecodedInst {
            offset,
            len: idx,
            bytes: slice[..idx].to_vec(),
            mnemonic: "push".into(),
            operands: name.into(),
            comment: None,
        };
    }
    if (0x58..=0x5F).contains(&b0) {
        let r = b0 - 0x58;
        let name = reg_name64(r, rex_b);
        return DecodedInst {
            offset,
            len: idx,
            bytes: slice[..idx].to_vec(),
            mnemonic: "pop".into(),
            operands: name.into(),
            comment: None,
        };
    }

    // 2. Simple single-byte instructions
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

    // 3. Two-byte escape (0x0F ...)
    if b0 == 0x0F && idx < slice.len() {
        let b1 = slice[idx];
        idx += 1;

        match b1 {
            0x0B => {
                return DecodedInst {
                    offset,
                    len: idx,
                    bytes: slice[..idx].to_vec(),
                    mnemonic: "ud2".into(),
                    operands: String::new(),
                    comment: None,
                };
            }
            0x05 => {
                return DecodedInst {
                    offset,
                    len: idx,
                    bytes: slice[..idx].to_vec(),
                    mnemonic: "syscall".into(),
                    operands: String::new(),
                    comment: None,
                };
            }
            0x31 => {
                return DecodedInst {
                    offset,
                    len: idx,
                    bytes: slice[..idx].to_vec(),
                    mnemonic: "rdtsc".into(),
                    operands: String::new(),
                    comment: None,
                };
            }
            // Conditional jumps: jcc rel32 (0x0F 0x80..=0x8F)
            0x80..=0x8F => {
                if idx + 4 <= slice.len() {
                    let rel = i32::from_le_bytes([slice[idx], slice[idx + 1], slice[idx + 2], slice[idx + 3]]);
                    idx += 4;
                    let target = (offset + idx) as isize + rel as isize;
                    let mnemonic = format!("j{}", cond_str(b1));
                    let sym_name = resolve_symbol(target as usize);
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
            // Conditional set: setcc r/m8 (0x0F 0x90..=0x9F)
            0x90..=0x9F => {
                if idx < slice.len() {
                    let modrm = slice[idx];
                    idx += 1;
                    let rm = modrm & 7;
                    let reg = reg_name8(rm, rex_b);
                    let mnemonic = format!("set{}", cond_str(b1));
                    return DecodedInst {
                        offset,
                        len: idx,
                        bytes: slice[..idx].to_vec(),
                        mnemonic,
                        operands: reg.into(),
                        comment: None,
                    };
                }
            }
            // movzx r64, r/m8 (0x0F 0xB6)
            0xB6 => {
                if idx < slice.len() {
                    let modrm = slice[idx];
                    idx += 1;
                    let reg = (modrm >> 3) & 7;
                    let rm = modrm & 7;
                    let r_dst = reg_name64(reg, rex_r);
                    let r_src = reg_name8(rm, rex_b);
                    return DecodedInst {
                        offset,
                        len: idx,
                        bytes: slice[..idx].to_vec(),
                        mnemonic: "movzx".into(),
                        operands: format!("{}, {}", r_dst, r_src),
                        comment: None,
                    };
                }
            }
            // imul r64, r/m64 (0x0F 0xAF)
            0xAF => {
                if idx < slice.len() {
                    let modrm = slice[idx];
                    idx += 1;
                    let mode = (modrm >> 6) & 3;
                    let reg = (modrm >> 3) & 7;
                    let rm = modrm & 7;
                    let r_dst = if rex_w { reg_name64(reg, rex_r) } else { reg_name32(reg, rex_r) };
                    let r_src = if rex_w { reg_name64(rm, rex_b) } else { reg_name32(rm, rex_b) };
                    let operands = if mode == 3 {
                        format!("{}, {}", r_dst, r_src)
                    } else if mode == 1 && idx < slice.len() {
                        let disp = slice[idx] as i8 as i32;
                        idx += 1;
                        if disp == 0 { format!("{}, [{}]", r_dst, r_src) } else { format!("{}, [{} + {}]", r_dst, r_src, disp) }
                    } else if mode == 2 && idx + 4 <= slice.len() {
                        let disp = i32::from_le_bytes(slice[idx..idx + 4].try_into().unwrap());
                        idx += 4;
                        format!("{}, [{} + {}]", r_dst, r_src, disp)
                    } else {
                        format!("{}, [{}]", r_dst, r_src)
                    };
                    return DecodedInst {
                        offset,
                        len: idx,
                        bytes: slice[..idx].to_vec(),
                        mnemonic: "imul".into(),
                        operands,
                        comment: None,
                    };
                }
            }
            _ => {}
        }
    }

    // 4. Call rel32 (0xE8) and Jmp rel32 (0xE9)
    if (b0 == 0xE8 || b0 == 0xE9) && idx + 4 <= slice.len() {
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

    // 5. Mov reg, imm (0xB8..=0xBF)
    if (0xB8..=0xBF).contains(&b0) {
        let r = b0 - 0xB8;
        if rex_w && idx + 8 <= slice.len() {
            let imm = u64::from_le_bytes(slice[idx..idx + 8].try_into().unwrap());
            idx += 8;
            return DecodedInst {
                offset,
                len: idx,
                bytes: slice[..idx].to_vec(),
                mnemonic: "mov".into(),
                operands: format!("{}, 0x{:x}", reg_name64(r, rex_b), imm),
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
                operands: format!("{}, 0x{:x}", reg_name32(r, rex_b), imm),
                comment: None,
            };
        }
    }

    // 5.5 Immediate ALU operations: 0x81 (imm32) and 0x83 (imm8)
    if (b0 == 0x81 || b0 == 0x83) && idx < slice.len() {
        let modrm = slice[idx];
        let op = (modrm >> 3) & 7;
        let _mode = (modrm >> 6) & 3;
        let rm = modrm & 7;
        idx += 1;

        let mnemonic = match op {
            0 => "add",
            1 => "or",
            2 => "adc",
            3 => "sbb",
            4 => "and",
            5 => "sub",
            6 => "xor",
            7 => "cmp",
            _ => "alu",
        };

        let target_reg = if rex_w { reg_name64(rm, rex_b) } else { reg_name32(rm, rex_b) };
        if b0 == 0x81 && idx + 4 <= slice.len() {
            let imm = i32::from_le_bytes([slice[idx], slice[idx + 1], slice[idx + 2], slice[idx + 3]]);
            idx += 4;
            return DecodedInst {
                offset,
                len: idx,
                bytes: slice[..idx].to_vec(),
                mnemonic: mnemonic.into(),
                operands: format!("{}, {}", target_reg, imm),
                comment: None,
            };
        } else if b0 == 0x83 && idx < slice.len() {
            let imm = slice[idx] as i8;
            idx += 1;
            return DecodedInst {
                offset,
                len: idx,
                bytes: slice[..idx].to_vec(),
                mnemonic: mnemonic.into(),
                operands: format!("{}, {}", target_reg, imm),
                comment: None,
            };
        }
    }

    // 5.6 Group 5 instructions: 0xFF /0 inc, /1 dec, /2 call, /4 jmp, /6 push
    if b0 == 0xFF && idx < slice.len() {
        let modrm = slice[idx];
        let mode = (modrm >> 6) & 3;
        let op = (modrm >> 3) & 7;
        let rm = modrm & 7;
        idx += 1;

        let r_target = reg_name64(rm, rex_b);
        let operands = if mode == 3 {
            r_target.to_string()
        } else if mode == 1 && idx < slice.len() {
            let disp = slice[idx] as i8 as i32;
            idx += 1;
            if disp == 0 { format!("[{}]", r_target) } else { format!("[{} + {}]", r_target, disp) }
        } else if mode == 2 && idx + 4 <= slice.len() {
            let disp = i32::from_le_bytes(slice[idx..idx + 4].try_into().unwrap());
            idx += 4;
            format!("[{} + {}]", r_target, disp)
        } else {
            format!("[{}]", r_target)
        };

        let mnemonic = match op {
            0 => "inc",
            1 => "dec",
            2 => "call",
            4 => "jmp",
            6 => "push",
            _ => "op",
        };

        return DecodedInst {
            offset,
            len: idx,
            bytes: slice[..idx].to_vec(),
            mnemonic: mnemonic.into(),
            operands,
            comment: None,
        };
    }

    // 6. Common ModR/M instructions: mov, add, sub, cmp, test, lea
    if idx < slice.len() {
        let modrm = slice[idx];
        let mode = (modrm >> 6) & 3;
        let reg = (modrm >> 3) & 7;
        let rm = modrm & 7;
        idx += 1;

        let r_dst = if rex_w { reg_name64(reg, rex_r) } else { reg_name32(reg, rex_r) };
        let r_src = if rex_w { reg_name64(rm, rex_b) } else { reg_name32(rm, rex_b) };

        // Register-to-register (mode == 3)
        if mode == 3 {
            let (mnemonic, operands) = match b0 {
                0x89 => ("mov", format!("{}, {}", r_src, r_dst)),
                0x8B => ("mov", format!("{}, {}", r_dst, r_src)),
                0x01 => ("add", format!("{}, {}", r_src, r_dst)),
                0x03 => ("add", format!("{}, {}", r_dst, r_src)),
                0x29 => ("sub", format!("{}, {}", r_src, r_dst)),
                0x2B => ("sub", format!("{}, {}", r_dst, r_src)),
                0x39 => ("cmp", format!("{}, {}", r_src, r_dst)),
                0x3B => ("cmp", format!("{}, {}", r_dst, r_src)),
                0x85 => ("test", format!("{}, {}", r_src, r_dst)),
                _ => ("op", format!("{}, {}", r_dst, r_src)),
            };

            return DecodedInst {
                offset,
                len: idx,
                bytes: slice[..idx].to_vec(),
                mnemonic: mnemonic.into(),
                operands,
                comment: None,
            };
        }

        // Memory addressing [base + disp]
        if mode == 1 && idx < slice.len() {
            let disp = slice[idx] as i8 as i32;
            idx += 1;
            let mem = if disp == 0 { format!("[{}]", r_src) } else { format!("[{} + {}]", r_src, disp) };
            let (mnemonic, operands) = match b0 {
                0x89 => ("mov", format!("{}, {}", mem, r_dst)),
                0x8B => ("mov", format!("{}, {}", r_dst, mem)),
                0x8D => ("lea", format!("{}, {}", r_dst, mem)),
                _ => ("op", format!("{}, {}", r_dst, mem)),
            };
            return DecodedInst {
                offset,
                len: idx,
                bytes: slice[..idx].to_vec(),
                mnemonic: mnemonic.into(),
                operands,
                comment: None,
            };
        }

        if mode == 2 && idx + 4 <= slice.len() {
            let disp = i32::from_le_bytes(slice[idx..idx + 4].try_into().unwrap());
            idx += 4;
            let mem = format!("[{} + {}]", r_src, disp);
            let (mnemonic, operands) = match b0 {
                0x89 => ("mov", format!("{}, {}", mem, r_dst)),
                0x8B => ("mov", format!("{}, {}", r_dst, mem)),
                0x8D => ("lea", format!("{}, {}", r_dst, mem)),
                _ => ("op", format!("{}, {}", r_dst, mem)),
            };
            return DecodedInst {
                offset,
                len: idx,
                bytes: slice[..idx].to_vec(),
                mnemonic: mnemonic.into(),
                operands,
                comment: None,
            };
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
