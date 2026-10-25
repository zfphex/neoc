use std::fs::File;
use std::io::Write;
use std::path::Path;

pub struct PeEmitter {
    pub code: Vec<u8>,
    pub entry_offset: u32,
}

impl PeEmitter {
    pub fn new(code: &[u8], entry_offset: u32) -> Self {
        Self {
            code: code.to_vec(),
            entry_offset,
        }
    }

    pub fn write_exe(&self, path: &Path) -> std::io::Result<()> {
        let file_align = 512usize;
        let sect_align = 4096usize;

        let code_len = self.code.len();
        let raw_code_len = (code_len + file_align - 1) & !(file_align - 1);
        let virt_code_len = (code_len + sect_align - 1) & !(sect_align - 1);

        let header_raw_size = file_align;
        let image_size = sect_align + virt_code_len;

        let mut buf = Vec::with_capacity(header_raw_size + raw_code_len);

        buf.extend_from_slice(b"MZ");
        buf.resize(60, 0);
        buf.extend_from_slice(&(0x80u32).to_le_bytes());

        buf.resize(0x80, 0);

        buf.extend_from_slice(b"PE\0\0");

        buf.extend_from_slice(&(0x8664u16).to_le_bytes());
        buf.extend_from_slice(&(1u16).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(240u16).to_le_bytes());
        buf.extend_from_slice(&(0x0022u16).to_le_bytes());

        buf.extend_from_slice(&(0x020Bu16).to_le_bytes());
        buf.push(1);
        buf.push(0);
        buf.extend_from_slice(&(raw_code_len as u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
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

        for _ in 0..16 {
            buf.extend_from_slice(&(0u32).to_le_bytes());
            buf.extend_from_slice(&(0u32).to_le_bytes());
        }

        buf.extend_from_slice(b".text\0\0\0");
        buf.extend_from_slice(&(code_len as u32).to_le_bytes());
        buf.extend_from_slice(&(0x1000u32).to_le_bytes());
        buf.extend_from_slice(&(raw_code_len as u32).to_le_bytes());
        buf.extend_from_slice(&(header_raw_size as u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u32).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(0u16).to_le_bytes());
        buf.extend_from_slice(&(0x60000020u32).to_le_bytes());

        buf.resize(header_raw_size, 0);

        buf.extend_from_slice(&self.code);
        buf.resize(header_raw_size + raw_code_len, 0);

        let mut file = File::create(path)?;
        file.write_all(&buf)?;
        Ok(())
    }
}
