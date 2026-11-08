use std::fs::File;
use std::io::Write;
use std::path::Path;
#[cfg(target_os = "macos")]
use std::process::Command;

pub struct MachOEmitter {
    pub code: Vec<u8>,
    pub entry_offset: u32,
    pub reflection_data: Vec<u8>,
    pub symbols: Vec<crate::compiler::SymbolInfo>,
}

impl MachOEmitter {
    pub fn new(code: &[u8], entry_offset: u32) -> Self {
        Self {
            code: code.to_vec(),
            entry_offset,
            reflection_data: Vec::new(),
            symbols: Vec::new(),
        }
    }

    pub fn with_reflection(code: &[u8], entry_offset: u32, reflection_data: &[u8]) -> Self {
        Self {
            code: code.to_vec(),
            entry_offset,
            reflection_data: reflection_data.to_vec(),
            symbols: Vec::new(),
        }
    }

    pub fn with_symbols(mut self, symbols: &[crate::compiler::SymbolInfo]) -> Self {
        self.symbols = symbols.to_vec();
        self
    }

    pub fn write_exe(&self, path: &Path) -> std::io::Result<()> {
        let page_size = 0x4000usize; // 16KB for Apple Silicon
        let code_len = self.code.len();

        let has_data = !self.reflection_data.is_empty();
        let data_len = self.reflection_data.len();

        let has_symbols = !self.symbols.is_empty();

        let mut ncmds = 7u32; // __PAGEZERO, __TEXT, __LINKEDIT, LC_LOAD_DYLINKER, LC_MAIN, LC_LOAD_DYLIB, LC_BUILD_VERSION
        let mut sizeofcmds = 72u32 + 152u32 + 72u32 + 32u32 + 24u32 + 56u32 + 24u32;
        if has_data {
            ncmds += 1;
            sizeofcmds += 152;
        }
        if has_symbols {
            ncmds += 1;
            sizeofcmds += 24; // LC_SYMTAB is 24 bytes
        }

        let header_len = 32 + sizeofcmds as usize;
        let code_off = ((header_len + 511) & !511).max(512); // code starts after headers (aligned to 512 bytes)

        let total_text_file_size = (code_off + code_len + page_size - 1) & !(page_size - 1);
        let text_vmsize = total_text_file_size;

        let data_off = total_text_file_size;
        let data_file_size = if has_data {
            (data_len + page_size - 1) & !(page_size - 1)
        } else {
            0
        };
        let data_vmsize = data_file_size;

        let linkedit_off = total_text_file_size + data_file_size;

        let mut str_table = Vec::new();
        let mut nlist_bytes = Vec::new();
        if has_symbols {
            str_table.push(0); // Mach-O string table must start with null byte
            let text_sec_addr = 0x100000000u64 + code_off as u64;
            for sym in &self.symbols {
                let strx = str_table.len() as u32;
                str_table.push(b'_');
                str_table.extend_from_slice(sym.name.as_bytes());
                str_table.push(0);

                let sym_val = text_sec_addr + sym.offset as u64;
                nlist_bytes.extend_from_slice(&strx.to_le_bytes());
                nlist_bytes.push(0x0F); // N_SECT | N_EXT
                nlist_bytes.push(1);    // 1-based index of __text section
                nlist_bytes.extend_from_slice(&(0u16).to_le_bytes());
                nlist_bytes.extend_from_slice(&sym_val.to_le_bytes());
            }
        }

        let linkedit_needed = nlist_bytes.len() + str_table.len();
        let linkedit_file_size = ((linkedit_needed + page_size - 1) & !(page_size - 1)).max(page_size);
        let linkedit_vmsize = linkedit_file_size;

        let mut buf = Vec::with_capacity(total_text_file_size + data_file_size);

        // 1. mach_header_64 (32 bytes)
        buf.extend_from_slice(&(0xFEEDFACFu32).to_le_bytes()); // magic MH_MAGIC_64
        buf.extend_from_slice(&(0x0100000Cu32).to_le_bytes()); // cputype CPU_TYPE_ARM64
        buf.extend_from_slice(&(0x00000000u32).to_le_bytes()); // cpusubtype CPU_SUBTYPE_ARM64_ALL
        buf.extend_from_slice(&(0x00000002u32).to_le_bytes()); // filetype MH_EXECUTE
        buf.extend_from_slice(&ncmds.to_le_bytes());           // ncmds
        buf.extend_from_slice(&sizeofcmds.to_le_bytes());      // sizeofcmds
        buf.extend_from_slice(&(0x00200085u32).to_le_bytes()); // flags: MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE
        buf.extend_from_slice(&(0u32).to_le_bytes());           // reserved

        // 2. LC_SEGMENT_64: __PAGEZERO (72 bytes)
        buf.extend_from_slice(&(0x19u32).to_le_bytes()); // LC_SEGMENT_64
        buf.extend_from_slice(&(72u32).to_le_bytes());   // cmdsize
        let mut seg_pz = [0u8; 16];
        seg_pz[..10].copy_from_slice(b"__PAGEZERO");
        buf.extend_from_slice(&seg_pz);
        buf.extend_from_slice(&(0u64).to_le_bytes());           // vmaddr = 0
        buf.extend_from_slice(&(0x100000000u64).to_le_bytes()); // vmsize = 4GB
        buf.extend_from_slice(&(0u64).to_le_bytes());           // fileoff = 0
        buf.extend_from_slice(&(0u64).to_le_bytes());           // filesize = 0
        buf.extend_from_slice(&(0u32).to_le_bytes());           // maxprot = 0
        buf.extend_from_slice(&(0u32).to_le_bytes());           // initprot = 0
        buf.extend_from_slice(&(0u32).to_le_bytes());           // nsects = 0
        buf.extend_from_slice(&(0u32).to_le_bytes());           // flags = 0

        // 3. LC_SEGMENT_64: __TEXT (152 bytes)
        buf.extend_from_slice(&(0x19u32).to_le_bytes());  // LC_SEGMENT_64
        buf.extend_from_slice(&(152u32).to_le_bytes());   // cmdsize (72 + 80)
        let mut seg_text = [0u8; 16];
        seg_text[..6].copy_from_slice(b"__TEXT");
        buf.extend_from_slice(&seg_text);
        buf.extend_from_slice(&(0x100000000u64).to_le_bytes()); // vmaddr = 0x100000000
        buf.extend_from_slice(&(text_vmsize as u64).to_le_bytes()); // vmsize
        buf.extend_from_slice(&(0u64).to_le_bytes());           // fileoff = 0
        buf.extend_from_slice(&(total_text_file_size as u64).to_le_bytes()); // filesize
        buf.extend_from_slice(&(7u32).to_le_bytes());           // maxprot = rwx
        buf.extend_from_slice(&(5u32).to_le_bytes());           // initprot = r-x
        buf.extend_from_slice(&(1u32).to_le_bytes());           // nsects = 1
        buf.extend_from_slice(&(0u32).to_le_bytes());           // flags = 0

        // Section: __text (80 bytes)
        let mut sec_text = [0u8; 16];
        sec_text[..6].copy_from_slice(b"__text");
        buf.extend_from_slice(&sec_text);
        buf.extend_from_slice(&seg_text);
        let text_sec_addr = 0x100000000u64 + code_off as u64;
        buf.extend_from_slice(&text_sec_addr.to_le_bytes());
        buf.extend_from_slice(&(code_len as u64).to_le_bytes());
        buf.extend_from_slice(&(code_off as u32).to_le_bytes());
        buf.extend_from_slice(&(2u32).to_le_bytes());           // align = 2^2 = 4 bytes
        buf.extend_from_slice(&(0u32).to_le_bytes());           // reloff
        buf.extend_from_slice(&(0u32).to_le_bytes());           // nreloc
        buf.extend_from_slice(&(0x80000400u32).to_le_bytes());   // flags: S_ATTR_SOME_INSTRUCTIONS | S_ATTR_PURE_INSTRUCTIONS
        buf.extend_from_slice(&(0u32).to_le_bytes());           // reserved1
        buf.extend_from_slice(&(0u32).to_le_bytes());           // reserved2
        buf.extend_from_slice(&(0u32).to_le_bytes());           // reserved3

        // 4. Optional LC_SEGMENT_64: __DATA
        if has_data {
            buf.extend_from_slice(&(0x19u32).to_le_bytes()); // LC_SEGMENT_64
            buf.extend_from_slice(&(152u32).to_le_bytes());
            let mut seg_data = [0u8; 16];
            seg_data[..6].copy_from_slice(b"__DATA");
            buf.extend_from_slice(&seg_data);
            let data_vmaddr = 0x100000000u64 + text_vmsize as u64;
            buf.extend_from_slice(&data_vmaddr.to_le_bytes());
            buf.extend_from_slice(&(data_vmsize as u64).to_le_bytes());
            buf.extend_from_slice(&(data_off as u64).to_le_bytes());
            buf.extend_from_slice(&(data_file_size as u64).to_le_bytes());
            buf.extend_from_slice(&(7u32).to_le_bytes()); // maxprot = rwx
            buf.extend_from_slice(&(3u32).to_le_bytes()); // initprot = rw-
            buf.extend_from_slice(&(1u32).to_le_bytes()); // nsects = 1
            buf.extend_from_slice(&(0u32).to_le_bytes());

            // Section: __const
            let mut sec_const = [0u8; 16];
            sec_const[..7].copy_from_slice(b"__const");
            buf.extend_from_slice(&sec_const);
            buf.extend_from_slice(&seg_data);
            buf.extend_from_slice(&data_vmaddr.to_le_bytes());
            buf.extend_from_slice(&(data_len as u64).to_le_bytes());
            buf.extend_from_slice(&(data_off as u32).to_le_bytes());
            buf.extend_from_slice(&(3u32).to_le_bytes()); // align = 2^3 = 8 bytes
            buf.extend_from_slice(&(0u32).to_le_bytes());
            buf.extend_from_slice(&(0u32).to_le_bytes());
            buf.extend_from_slice(&(0u32).to_le_bytes()); // flags
            buf.extend_from_slice(&(0u32).to_le_bytes());
            buf.extend_from_slice(&(0u32).to_le_bytes());
            buf.extend_from_slice(&(0u32).to_le_bytes());
        }

        // 4.5. LC_SEGMENT_64: __LINKEDIT (72 bytes)
        buf.extend_from_slice(&(0x19u32).to_le_bytes()); // LC_SEGMENT_64
        buf.extend_from_slice(&(72u32).to_le_bytes());
        let mut seg_linkedit = [0u8; 16];
        seg_linkedit[..10].copy_from_slice(b"__LINKEDIT");
        buf.extend_from_slice(&seg_linkedit);
        let linkedit_vmaddr = 0x100000000u64 + text_vmsize as u64 + data_vmsize as u64;
        buf.extend_from_slice(&linkedit_vmaddr.to_le_bytes());
        buf.extend_from_slice(&(linkedit_vmsize as u64).to_le_bytes());
        buf.extend_from_slice(&(linkedit_off as u64).to_le_bytes());
        buf.extend_from_slice(&(linkedit_file_size as u64).to_le_bytes());
        buf.extend_from_slice(&(1u32).to_le_bytes()); // maxprot = r--
        buf.extend_from_slice(&(1u32).to_le_bytes()); // initprot = r--
        buf.extend_from_slice(&(0u32).to_le_bytes()); // nsects = 0
        buf.extend_from_slice(&(0u32).to_le_bytes()); // flags = 0

        // 5. LC_LOAD_DYLINKER (32 bytes)
        buf.extend_from_slice(&(0x0Eu32).to_le_bytes());
        buf.extend_from_slice(&(32u32).to_le_bytes());
        buf.extend_from_slice(&(12u32).to_le_bytes()); // offset to string
        let mut dylinker_str = [0u8; 20];
        dylinker_str[..13].copy_from_slice(b"/usr/lib/dyld");
        buf.extend_from_slice(&dylinker_str);

        // 6. LC_MAIN (24 bytes)
        let main_entry_off = (code_off as u64) + (self.entry_offset as u64);
        buf.extend_from_slice(&(0x80000028u32).to_le_bytes());
        buf.extend_from_slice(&(24u32).to_le_bytes());
        buf.extend_from_slice(&main_entry_off.to_le_bytes());
        buf.extend_from_slice(&(0u64).to_le_bytes()); // stacksize = 0

        // 7. LC_LOAD_DYLIB (56 bytes)
        buf.extend_from_slice(&(0x0Cu32).to_le_bytes());
        buf.extend_from_slice(&(56u32).to_le_bytes());
        buf.extend_from_slice(&(24u32).to_le_bytes()); // offset to string
        buf.extend_from_slice(&(2u32).to_le_bytes());  // timestamp
        buf.extend_from_slice(&(0x010000u32).to_le_bytes()); // current_version
        buf.extend_from_slice(&(0x010000u32).to_le_bytes()); // compatibility_version
        let mut dylib_str = [0u8; 32];
        dylib_str[..26].copy_from_slice(b"/usr/lib/libSystem.B.dylib");
        buf.extend_from_slice(&dylib_str);

        // 8. LC_BUILD_VERSION (24 bytes)
        buf.extend_from_slice(&(0x32u32).to_le_bytes());
        buf.extend_from_slice(&(24u32).to_le_bytes());
        buf.extend_from_slice(&(1u32).to_le_bytes()); // platform PLATFORM_MACOS = 1
        buf.extend_from_slice(&(0x000B0000u32).to_le_bytes()); // minos = 11.0.0
        buf.extend_from_slice(&(0x000B0000u32).to_le_bytes()); // sdk = 11.0.0
        buf.extend_from_slice(&(0u32).to_le_bytes()); // ntools = 0

        // 9. Optional LC_SYMTAB (24 bytes)
        if has_symbols {
            let symoff = linkedit_off as u32;
            let nsyms = self.symbols.len() as u32;
            let stroff = symoff + (nsyms * 16);
            let strsize = str_table.len() as u32;

            buf.extend_from_slice(&(0x02u32).to_le_bytes()); // LC_SYMTAB
            buf.extend_from_slice(&(24u32).to_le_bytes());   // cmdsize
            buf.extend_from_slice(&symoff.to_le_bytes());
            buf.extend_from_slice(&nsyms.to_le_bytes());
            buf.extend_from_slice(&stroff.to_le_bytes());
            buf.extend_from_slice(&strsize.to_le_bytes());
        }

        // Pad headers up to code_off
        buf.resize(code_off, 0);

        // Append code
        buf.extend_from_slice(&self.code);

        // Pad code section up to total_text_file_size
        buf.resize(total_text_file_size, 0);

        // Append data if present
        if has_data {
            buf.extend_from_slice(&self.reflection_data);
            buf.resize(total_text_file_size + data_file_size, 0);
        }

        // Fill __LINKEDIT with symbol table and string table
        buf.resize(linkedit_off, 0);
        if has_symbols {
            buf.extend_from_slice(&nlist_bytes);
            buf.extend_from_slice(&str_table);
        }

        // Pad for __LINKEDIT
        buf.resize(linkedit_off + linkedit_file_size, 0);

        let mut file = File::create(path)?;
        file.write_all(&buf)?;
        file.sync_all()?;
        drop(file);

        // Ensure file is executable (0o755)
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = std::fs::metadata(path)?.permissions();
            perms.set_mode(0o755);
            std::fs::set_permissions(path, perms)?;
        }

        // Apply ad-hoc signature via macOS built-in codesign utility
        #[cfg(target_os = "macos")]
        {
            let cs_output = Command::new("codesign")
                .arg("-f")
                .arg("-s")
                .arg("-")
                .arg(path)
                .output()?;
            if !cs_output.status.success() {
                eprintln!(
                    "codesign failed: {}",
                    String::from_utf8_lossy(&cs_output.stderr)
                );
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::aarch64::{AReg, Arm64Assembler};

    #[test]
    fn test_macho_emitter_executable() {
        let mut asm = Arm64Assembler::new();
        // int main() { return 42; }
        asm.prologue(0);
        asm.mov_reg_imm64(AReg::X0, 42);
        asm.epilogue(0);

        let emitter = MachOEmitter::new(&asm.code, 0);
        let out_path = std::path::PathBuf::from("target/test_macho_bin");
        // let _ = std::fs::remove_file(&out_path);

        assert!(emitter.write_exe(&out_path).is_ok());
        assert!(out_path.exists());

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let output = Command::new(&out_path)
                .output()
                .expect("Failed to execute generated Mach-O binary");
            let code = output.status.code().unwrap_or(-1);
            assert_eq!(code, 42, "Mach-O executable exited with: {:?}", output.status);
        }

        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn test_macho_emitter_with_reflection_data() {
        let mut asm = Arm64Assembler::new();
        // int main() { return 42; }
        asm.prologue(0);
        asm.mov_reg_imm64(AReg::X0, 42);
        asm.epilogue(0);

        let reflection_bytes = b"NEOREFL2_TEST_DATA";
        let emitter = MachOEmitter::with_reflection(&asm.code, 0, reflection_bytes);
        let out_path = std::path::PathBuf::from("target/test_macho_refl_bin");

        assert!(emitter.write_exe(&out_path).is_ok());
        assert!(out_path.exists());

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let output = Command::new(&out_path)
                .output()
                .expect("Failed to execute generated Mach-O binary with reflection");
            let code = output.status.code().unwrap_or(-1);
            assert_eq!(code, 42, "Mach-O executable exited with: {:?}", output.status);
        }

        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn test_macho_emitter_with_symbols() {
        let mut asm = Arm64Assembler::new();
        let main_off = 0;
        asm.prologue(0);
        asm.mov_reg_imm64(AReg::X0, 42);
        asm.epilogue(0);

        let sub_off = asm.code.len();
        asm.prologue(0);
        asm.mov_reg_imm64(AReg::X0, 100);
        asm.epilogue(0);

        let symbols = vec![
            crate::compiler::SymbolInfo {
                name: "main".into(),
                offset: main_off,
                size: sub_off,
                is_sys: false,
            },
            crate::compiler::SymbolInfo {
                name: "helper_func".into(),
                offset: sub_off,
                size: asm.code.len() - sub_off,
                is_sys: false,
            },
        ];

        let emitter = MachOEmitter::new(&asm.code, 0).with_symbols(&symbols);
        let out_path = std::path::PathBuf::from("target/test_macho_symbols_bin");
        assert!(emitter.write_exe(&out_path).is_ok());

        #[cfg(target_os = "macos")]
        {
            let output = Command::new("objdump")
                .arg("-t")
                .arg(&out_path)
                .output()
                .expect("Failed to execute objdump");
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert!(stdout.contains("_main"), "objdump -t should contain _main: {}", stdout);
            assert!(stdout.contains("_helper_func"), "objdump -t should contain _helper_func: {}", stdout);
        }

        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn test_macho_stdout_write() {
        let mut asm = Arm64Assembler::new();
        asm.prologue(32);
        // "Hello\n" = 0x0a6f6c6c6548
        asm.mov_reg_imm64(AReg::X10, 0x0a6f6c6c6548);
        asm.mov_mem_reg(AReg::Sp, 0, AReg::X10);

        asm.mov_reg_imm64(AReg::X0, 1); // stdout
        asm.lea_reg_mem(AReg::X1, AReg::Sp, 0); // buffer
        asm.mov_reg_imm64(AReg::X2, 6); // len

        // macOS SYS_write = 0x2000004
        asm.emit_u32(0xD2800090); // movz x16, #4
        asm.emit_u32(0xF2A04010); // movk x16, #0x200, lsl #16
        asm.emit_u32(0xD4001001); // svc #0x80

        asm.mov_reg_imm64(AReg::X0, 0);
        asm.epilogue(32);

        let emitter = MachOEmitter::new(&asm.code, 0);
        let out_path = std::path::PathBuf::from("target/test_macho_stdout");
        assert!(emitter.write_exe(&out_path).is_ok());

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let output = Command::new(&out_path)
                .output()
                .expect("Failed to execute test_macho_stdout");
            assert_eq!(output.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&output.stdout), "Hello\n");
        }

        let _ = std::fs::remove_file(&out_path);
    }

    #[test]
    fn test_macho_print_i64_standalone() {
        let mut asm = Arm64Assembler::new();
        // Offset 0: main
        let main_start = asm.code.len();
        asm.prologue(16);
        asm.mov_reg_imm64(AReg::X0, 12345);
        // bl to print_i64 (which will be at rt_start)
        let call_idx = asm.code.len();
        asm.emit_u32(0x94000000); // placeholder bl

        asm.mov_reg_imm64(AReg::X0, 0);
        asm.epilogue(16);

        // rt_print_i64 implementation
        let rt_start = asm.code.len();
        asm.patch_bl(call_idx, rt_start);

        asm.emit_rt_print_i64();

        let emitter = MachOEmitter::new(&asm.code, main_start as u32);
        let out_path = std::path::PathBuf::from("target/test_macho_print_i64");
        assert!(emitter.write_exe(&out_path).is_ok());

        #[cfg(all(target_os = "macos", target_arch = "aarch64"))]
        {
            let output = Command::new(&out_path)
                .output()
                .expect("Failed to execute test_macho_print_i64");
            assert_eq!(output.status.code(), Some(0));
            assert_eq!(String::from_utf8_lossy(&output.stdout), "12345\n");
        }

        let _ = std::fs::remove_file(&out_path);
    }
}
