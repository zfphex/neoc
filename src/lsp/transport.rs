use std::io::{self, BufRead, Read, Write};

pub struct Transport {
    reader: io::BufReader<io::Stdin>,
    writer: io::Stdout,
}

impl Transport {
    pub fn new() -> Self {
        Self {
            reader: io::BufReader::new(io::stdin()),
            writer: io::stdout(),
        }
    }

    pub fn read_message(&mut self) -> io::Result<Option<String>> {
        let mut content_length = None;
        let mut line = String::new();

        loop {
            line.clear();
            let bytes_read = self.reader.read_line(&mut line)?;
            if bytes_read == 0 {
                return Ok(None); // EOF
            }

            let trimmed = line.trim();
            if trimmed.is_empty() {
                // Header-body separator reached
                break;
            }

            if let Some(val) = trimmed.strip_prefix("Content-Length:") {
                content_length = val.trim().parse::<usize>().ok();
            } else if let Some(val) = trimmed.strip_prefix("content-length:") {
                content_length = val.trim().parse::<usize>().ok();
            }
        }

        if let Some(len) = content_length {
            let mut body = vec![0u8; len];
            self.reader.read_exact(&mut body)?;
            let text = String::from_utf8(body).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))?;
            Ok(Some(text))
        } else {
            Ok(None)
        }
    }

    pub fn send(&mut self, payload: &str) -> io::Result<()> {
        let header = format!("Content-Length: {}\r\n\r\n", payload.len());
        self.writer.write_all(header.as_bytes())?;
        self.writer.write_all(payload.as_bytes())?;
        self.writer.flush()
    }
}
