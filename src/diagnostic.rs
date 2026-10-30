use crate::token::{SourceMap, TokenKind};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DiagnosticLevel {
    Error,
    Warning,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Diagnostic {
    pub level: DiagnosticLevel,
    pub message: String,
    pub span: (u32, u32),
}

impl Diagnostic {
    #[inline(always)]
    pub fn error(message: impl Into<String>, span: (u32, u32)) -> Self {
        Self {
            level: DiagnosticLevel::Error,
            message: message.into(),
            span,
        }
    }

    #[inline(always)]
    pub fn warning(message: impl Into<String>, span: (u32, u32)) -> Self {
        Self {
            level: DiagnosticLevel::Warning,
            message: message.into(),
            span,
        }
    }

    pub fn format(&self, src: &str, source_map: &SourceMap, file_name: Option<&str>) -> String {
        let loc = source_map.lookup(src, self.span.0);
        let prefix = match self.level {
            DiagnosticLevel::Error => "error",
            DiagnosticLevel::Warning => "warning",
        };
        let file = file_name.unwrap_or("<unknown>");
        let mut out = format!(
            "{}: {}\n  --> {}:{}:{}\n   |\n{:4} | {}\n   | ",
            prefix, self.message, file, loc.line, loc.col, loc.line, loc.line_text
        );
        let col = loc.col.saturating_sub(1);
        for _ in 0..col {
            out.push(' ');
        }
        let len = (self.span.1 as usize).max(1);
        out.push('^');
        for _ in 1..len {
            out.push('~');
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
    TokenKind::Struct,
    TokenKind::Enum,
    TokenKind::Table,
    TokenKind::Sys,
    TokenKind::View,
    TokenKind::Proto,
    TokenKind::Bind,
    TokenKind::Use,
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
    TokenKind::Scope,
    TokenKind::Parallel,
    TokenKind::Gpu,
    TokenKind::With,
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
