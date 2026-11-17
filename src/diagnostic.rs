use crate::token::{SourceMap, TokenKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticLevel {
    Error,
    Warning,
    Note,
    Help,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub level: DiagnosticLevel,
    pub message: String,
    pub span: (u32, u32),
    pub label: Option<String>,
    pub notes: Vec<(DiagnosticLevel, String)>,
}

impl Diagnostic {
    #[inline(always)]
    pub fn error(message: impl Into<String>, span: (u32, u32)) -> Self {
        Self {
            level: DiagnosticLevel::Error,
            message: message.into(),
            span,
            label: None,
            notes: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn warning(message: impl Into<String>, span: (u32, u32)) -> Self {
        Self {
            level: DiagnosticLevel::Warning,
            message: message.into(),
            span,
            label: None,
            notes: Vec::new(),
        }
    }

    pub fn with_label(mut self, label: impl Into<String>) -> Self {
        self.label = Some(label.into());
        self
    }

    pub fn with_note(mut self, note: impl Into<String>) -> Self {
        self.notes.push((DiagnosticLevel::Note, note.into()));
        self
    }

    pub fn with_help(mut self, help: impl Into<String>) -> Self {
        self.notes.push((DiagnosticLevel::Help, help.into()));
        self
    }

    pub fn format(&self, src: &str, source_map: &SourceMap, file_name: Option<&str>) -> String {
        let loc = source_map.lookup(src, self.span.0);
        let resolved_file = source_map
            .lookup_file(self.span.0)
            .or(file_name)
            .unwrap_or("<unknown>");

        let (level_str, level_color) = match self.level {
            DiagnosticLevel::Error => ("error", "\x1b[1;31m"),
            DiagnosticLevel::Warning => ("warning", "\x1b[1;33m"),
            DiagnosticLevel::Note => ("note", "\x1b[1;36m"),
            DiagnosticLevel::Help => ("help", "\x1b[1;32m"),
        };

        let line_num_str = loc.line.to_string();
        let gutter_w = line_num_str.len().max(2);

        let mut out = String::with_capacity(512);

        // Header: error: <message>
        out.push_str(level_color);
        out.push_str(level_str);
        out.push_str("\x1b[0m\x1b[1m: ");
        out.push_str(&self.message);
        out.push_str("\x1b[0m\n");

        // Location:   --> <file>:<line>:<col>
        for _ in 0..gutter_w.saturating_sub(1) {
            out.push(' ');
        }
        out.push_str("\x1b[1;34m--> \x1b[0m");
        out.push_str(resolved_file);
        out.push(':');
        out.push_str(&line_num_str);
        out.push(':');
        out.push_str(&loc.col.to_string());
        out.push('\n');

        // Empty gutter:    |
        for _ in 0..gutter_w + 1 {
            out.push(' ');
        }
        out.push_str("\x1b[1;34m|\x1b[0m\n");

        // Code line: {:gutter_w} | <line_text>
        for _ in 0..gutter_w.saturating_sub(line_num_str.len()) {
            out.push(' ');
        }
        out.push_str(&line_num_str);
        out.push_str(" \x1b[1;34m|\x1b[0m ");
        out.push_str(loc.line_text);
        out.push('\n');

        // Caret line:    |      ^~~~~ [label]
        for _ in 0..gutter_w + 1 {
            out.push(' ');
        }
        out.push_str("\x1b[1;34m|\x1b[0m ");

        let col_idx = loc.col.saturating_sub(1);
        let prefix_slice = if col_idx <= loc.line_text.len() {
            &loc.line_text[..col_idx]
        } else {
            loc.line_text
        };
        for ch in prefix_slice.chars() {
            if ch == '\t' {
                out.push_str("    ");
            } else {
                out.push(' ');
            }
        }

        out.push_str(level_color);
        let len = (self.span.1 as usize).max(1);
        out.push('^');
        for _ in 1..len {
            out.push('~');
        }
        if let Some(ref lbl) = self.label {
            out.push(' ');
            out.push_str(lbl);
        }
        out.push_str("\x1b[0m");

        // Optional footer notes
        if !self.notes.is_empty() {
            out.push('\n');
            for _ in 0..gutter_w + 1 {
                out.push(' ');
            }
            out.push_str("\x1b[1;34m|\x1b[0m\n");

            for (note_level, note_msg) in &self.notes {
                for _ in 0..gutter_w + 1 {
                    out.push(' ');
                }
                out.push_str("\x1b[1;34m=\x1b[0m ");
                match note_level {
                    DiagnosticLevel::Help => out.push_str("\x1b[1;32mhelp\x1b[0m\x1b[1m: "),
                    DiagnosticLevel::Note => out.push_str("\x1b[1;36mnote\x1b[0m\x1b[1m: "),
                    DiagnosticLevel::Warning => out.push_str("\x1b[1;33mwarning\x1b[0m\x1b[1m: "),
                    DiagnosticLevel::Error => out.push_str("\x1b[1;31merror\x1b[0m\x1b[1m: "),
                }
                out.push_str(note_msg);
                out.push_str("\x1b[0m\n");
            }
            if out.ends_with('\n') {
                out.pop();
            }
        }

        out
    }
}

#[derive(Debug, Clone, Default)]
pub struct DiagnosticSink {
    pub diagnostics: Vec<Diagnostic>,
}

impl DiagnosticSink {
    #[inline(always)]
    pub fn new() -> Self {
        Self {
            diagnostics: Vec::new(),
        }
    }

    #[inline(always)]
    pub fn has_errors(&self) -> bool {
        self.diagnostics.iter().any(|d| d.level == DiagnosticLevel::Error)
    }

    #[inline(always)]
    pub fn push(&mut self, diag: Diagnostic) {
        if self.diagnostics.len() < 100 {
            self.diagnostics.push(diag);
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.diagnostics.is_empty()
    }

    #[inline(always)]
    pub fn len(&self) -> usize {
        self.diagnostics.len()
    }

    #[inline(always)]
    pub fn clear(&mut self) {
        self.diagnostics.clear();
    }
}

// Token Synchronization Bitmasks for Apple Silicon M3 registers
pub const fn make_token_mask(kinds: &[TokenKind]) -> u128 {
    let mut mask = 0u128;
    let mut i = 0;
    while i < kinds.len() {
        mask |= 1u128 << (kinds[i] as u8);
        i += 1;
    }
    mask
}

pub const SYNC_DECL: u128 = make_token_mask(&[
    TokenKind::Fn,
    TokenKind::Const,
    TokenKind::Struct,
    TokenKind::Enum,
    TokenKind::Table,
    TokenKind::Sys,
    TokenKind::View,
    TokenKind::Proto,
    TokenKind::Bind,
    TokenKind::Use,
    TokenKind::Pipeline,
    TokenKind::Eof,
]);

pub const SYNC_STMT: u128 = make_token_mask(&[
    TokenKind::Return,
    TokenKind::If,
    TokenKind::Loop,
    TokenKind::Match,
    TokenKind::Mut,
    TokenKind::Ref,
    TokenKind::Borrow,
    TokenKind::Own,
    TokenKind::Const,
    TokenKind::Scope,
    TokenKind::Parallel,
    TokenKind::Par,
    TokenKind::Gpu,
    TokenKind::With,
    TokenKind::Defer,
    TokenKind::Break,
    TokenKind::Continue,
    TokenKind::Dedent,
    TokenKind::Newline,
    TokenKind::Eof,
]);

#[inline(always)]
pub fn in_sync_set(mask: u128, kind: TokenKind) -> bool {
    (mask & (1u128 << (kind as u8))) != 0
}
