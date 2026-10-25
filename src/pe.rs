use std::fs::File;
use std::io::Write;
use std::path::Path;

pub struct PeEmitter {
    pub code: Vec<u8>,
    pub entry_offset: u32,
    pub reflection_data: Vec<u8>,
}

impl PeEmitter {
    pub fn new(code: &[u8], entry_offset: u32) -> Self {
        Self {
            code: code.to_vec(),
            entry_offset,
            reflection_data: Vec::new(),
        }
    }

    pub fn with_reflection(code: &[u8], entry_offset: u32, reflection_data: &[u8]) -> Self {
        Self {
            code: code.to_vec(),
            entry_offset,
            reflection_data: reflection_data.to_vec(),
        }
    }

    pub fn write_exe(&self, path: &Path) -> std::io::Result<()> {
        let file_align = 512usize;
        let sect_align = 4096usize;

        let code_len = self.code.len();
        let raw_code_len = (code_len + file_align - 1) & !(file_align - 1);
        let virt_code_len = (code_len + sect_align - 1) & !(sect_align - 1);

        let rdata_rva = (0x1000 + virt_code_len) as u32;

        let mut rdata = Vec::with_capacity(1024);

        let ilt_off = 40usize;
        let iat_off = 72usize;
        let hint_exit = 104usize;
        let hint_getstd = 120usize;
        let hint_write = 138usize;
        let dll_name_off = 152usize;
        let refl_off = 176usize;

        rdata.extend_from_slice(&(rdata_rva + ilt_off as u32).to_le_bytes());
        rdata.extend_from_slice(&(0u32).to_le_bytes());
        rdata.extend_from_slice(&(0u32).to_le_bytes());
        rdata.extend_from_slice(&(rdata_rva + dll_name_off as u32).to_le_bytes());
        rdata.extend_from_slice(&(rdata_rva + iat_off as u32).to_le_bytes());

        rdata.resize(40, 0);

        rdata.extend_from_slice(&(rdata_rva as u64 + hint_exit as u64).to_le_bytes());
        rdata.extend_from_slice(&(rdata_rva as u64 + hint_getstd as u64).to_le_bytes());
        rdata.extend_from_slice(&(rdata_rva as u64 + hint_write as u64).to_le_bytes());
        rdata.extend_from_slice(&(0u64).to_le_bytes());

        rdata.extend_from_slice(&(rdata_rva as u64 + hint_exit as u64).to_le_bytes());
        rdata.extend_from_slice(&(rdata_rva as u64 + hint_getstd as u64).to_le_bytes());
        rdata.extend_from_slice(&(rdata_rva as u64 + hint_write as u64).to_le_bytes());
        rdata.extend_from_slice(&(0u64).to_le_bytes());

        rdata.extend_from_slice(&(0u16).to_le_bytes());
        rdata.extend_from_slice(b"ExitProcess\0");
        rdata.resize(hint_getstd, 0);

        rdata.extend_from_slice(&(0u16).to_le_bytes());
        rdata.extend_from_slice(b"GetStdHandle\0");
        rdata.resize(hint_write, 0);

        rdata.extend_from_slice(&(0u16).to_le_bytes());
        rdata.extend_from_slice(b"WriteFile\0");
        rdata.resize(dll_name_off, 0);

        rdata.extend_from_slice(b"kernel32.dll\0");
        rdata.resize(refl_off, 0);

        rdata.extend_from_slice(&self.reflection_data);

        let rdata_len = rdata.len();
        let raw_rdata_len = (rdata_len + file_align - 1) & !(file_align - 1);
        let virt_rdata_len = (rdata_len + sect_align - 1) & !(sect_align - 1);

        let header_raw_size = file_align;
        let image_size = 0x1000 + virt_code_len + virt_rdata_len;

        let mut buf = Vec::with_capacity(header_raw_size + raw_code_len + raw_rdata_len);

        buf.extend_from_slice(b"MZ");
        buf.resize(60, 0);
        buf.extend_from_slice(&(0x80u32).to_le_bytes());
        buf.resize(0x80, 0);

        buf.extend_from_slice(b"PE\0\0");

        buf.extend_from_slice(&(0x8664u16).to_le_bytes());
        buf.extend_from_slice(&(2u16).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(240u16).to_le_bytes());
        buf.extend_from_slice(&(0x0022u16).to_le_bytes());

        buf.extend_from_slice(&(0x020Bu16).to_le_bytes());
        buf.push(1);
        buf.push(0);
        buf.extend_from_slice(&(raw_code_len as u32).to_le_bytes());
        buf.extend_from_slice(&(raw_rdata_len as u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        let entry_rva = 0x1000 + self.entry_offset;
        buf.extend_from_slice(&entry_rva.to_le_bytes());
        buf.extend_from_slice(&(0x1000u32).to_le_bytes());
        buf.extend_from_slice(&(0x140000000u64).to_le_bytes());
        buf.extend_from_slice(&(sect_align as u32).to_le_bytes());
        buf.extend_from_slice(&(file_align as u32).to_le_bytes());
        buf.extend_from_slice(&(6u16).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(6u16).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(image_size as u32).to_le_bytes());
        buf.extend_from_slice(&(header_raw_size as u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(3u16).to_le_bytes());
        buf.extend_from_slice(&(0x8160u16).to_le_bytes());
        buf.extend_from_slice(&(0x100000u64).to_le_bytes());
        buf.extend_from_slice(&(0x10000u64).to_le_bytes());
        buf.extend_from_slice(&(0x100000u64).to_le_bytes());
        buf.extend_from_slice(&(0x1000u64).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(16u32).to_le_bytes());

        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());

        buf.extend_from_slice(&rdata_rva.to_le_bytes());
        buf.extend_from_slice(&(40u32).to_le_bytes());

        for _ in 2..12 {
            buf.extend_from_slice(&(0u32).to_le_bytes());
            buf.extend_from_slice(&(0u32).to_le_bytes());
        }

        let iat_rva = rdata_rva + iat_off as u32;
        buf.extend_from_slice(&iat_rva.to_le_bytes());
        buf.extend_from_slice(&(32u32).to_le_bytes());

        for _ in 13..16 {
            buf.extend_from_slice(&(0u32).to_le_bytes());
            buf.extend_from_slice(&(0u32).to_le_bytes());
        }

        let raw_code_ptr = header_raw_size as u32;
        let raw_rdata_ptr = raw_code_ptr + raw_code_len as u32;

        buf.extend_from_slice(b".text\0\0\0");
        buf.extend_from_slice(&(code_len as u32).to_le_bytes());
        buf.extend_from_slice(&(0x1000u32).to_le_bytes());
        buf.extend_from_slice(&(raw_code_len as u32).to_le_bytes());
        buf.extend_from_slice(&raw_code_ptr.to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(0x60000020u32).to_le_bytes());

        buf.extend_from_slice(b".rdata\0\0");
        buf.extend_from_slice(&(rdata_len as u32).to_le_bytes());
        buf.extend_from_slice(&rdata_rva.to_le_bytes());
        buf.extend_from_slice(&(raw_rdata_len as u32).to_le_bytes());
        buf.extend_from_slice(&raw_rdata_ptr.to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(0x40000040u32).to_le_bytes());

        buf.resize(header_raw_size, 0);

        buf.extend_from_slice(&self.code);
        buf.resize(header_raw_size + raw_code_len, 0);

        buf.extend_from_slice(&rdata);
        buf.resize(header_raw_size + raw_code_len + raw_rdata_len, 0);

        let mut file = File::create(path)?;
        file.write_all(&buf)?;
        Ok(())
    }
}
