//! Rust-style compiler diagnostic renderer with ANSI colors, exact source
//! underlining, multi-span / multi-file labels, and fuzzy "did you mean?"
//! name matching.

use crate::span::{
    DiagBag, Diagnostic, FileId, LabelStyle, Severity, SourceFile, SourceMap, Span,
};
use std::borrow::Cow;
use std::fmt::Write as _;

const BOLD: &str = "\x1b[1m";
const BOLD_RED: &str = "\x1b[1;31m";
const BOLD_YELLOW: &str = "\x1b[1;33m";
const BOLD_BLUE: &str = "\x1b[1;34m";
const BOLD_CYAN: &str = "\x1b[1;36m";
const BOLD_GREEN: &str = "\x1b[1;32m";
const RESET: &str = "\x1b[0m";

const fn severity_color(sev: Severity) -> &'static str {
    match sev {
        Severity::Error => BOLD_RED,
        Severity::Warning => BOLD_YELLOW,
    }
}

/// Format a standalone CLI error line (no source span) with Rust-style colors.
pub fn format_cli_error(msg: &str) -> String {
    format!("{BOLD_RED}error{RESET}: {BOLD}{msg}{RESET}")
}

/// Render a full `DiagBag` with sorting, deduplication, and a Rust-style summary footer.
pub fn render_diagnostics(diags: &DiagBag, sources: &SourceMap) -> String {
    let items = diags.items();
    let mut order: Vec<usize> = (0..items.len()).collect();
    order.sort_by(|&ai, &bi| {
        let a = &items[ai];
        let b = &items[bi];
        (
            a.span.file.0,
            a.span.start,
            a.span.end,
            a.severity,
            a.rule.unwrap_or(""),
        )
            .cmp(&(
                b.span.file.0,
                b.span.start,
                b.span.end,
                b.severity,
                b.rule.unwrap_or(""),
            ))
    });
    order.dedup_by(|&mut a, &mut b| items[a] == items[b]);

    let mut out = String::new();
    let mut errors = 0usize;
    let mut warnings = 0usize;
    for (idx, &di) in order.iter().enumerate() {
        let d = &items[di];
        match d.severity {
            Severity::Error => errors += 1,
            Severity::Warning => warnings += 1,
        }
        if idx > 0 {
            out.push('\n');
        }
        out.push_str(&render_diagnostic(d, sources));
        out.push('\n');
    }

    if (errors > 0 || warnings > 0) && !out.is_empty() {
        out.push('\n');
    }
    if errors > 0 {
        let err_word = if errors == 1 { "error" } else { "errors" };
        if warnings > 0 {
            let warn_word = if warnings == 1 { "warning" } else { "warnings" };
            let _ = writeln!(
                out,
                "{BOLD_RED}error{RESET}: {BOLD}aborting due to {errors} previous {err_word}; {warnings} {warn_word} emitted{RESET}",
            );
        } else {
            let _ = writeln!(
                out,
                "{BOLD_RED}error{RESET}: {BOLD}aborting due to {errors} previous {err_word}{RESET}",
            );
        }
    } else if warnings > 0 {
        let warn_word = if warnings == 1 { "warning" } else { "warnings" };
        let _ = writeln!(
            out,
            "{BOLD_YELLOW}warning{RESET}: {BOLD}{warnings} {warn_word} emitted{RESET}",
        );
    }

    out
}

/// Resolved, display-column-adjusted label within a single `SourceFile`.
#[derive(Clone, Debug)]
struct ResolvedLabel<'a> {
    start_line: u32,
    end_line: u32,
    /// 0-based visual column on `start_line` (after tab expansion).
    start_col: usize,
    /// 0-based exclusive visual column on `end_line` (after tab expansion).
    end_col: usize,
    style: LabelStyle,
    message: Option<&'a str>,
}

/// Expand tabs to 4-space tab stops and return the visual string.
fn expand_tabs(s: &str) -> Cow<'_, str> {
    if !s.contains('\t') {
        return Cow::Borrowed(s);
    }
    let mut out = String::with_capacity(s.len() + 8);
    let mut col = 0usize;
    for ch in s.chars() {
        if ch == '\t' {
            let spaces = 4 - (col % 4);
            for _ in 0..spaces {
                out.push(' ');
            }
            col += spaces;
        } else {
            out.push(ch);
            col += 1;
        }
    }
    Cow::Owned(out)
}

/// Convert a byte offset inside `file` to a 0-based visual column on its line
/// (accounting for UTF-8 chars and 4-space tab stops).
fn visual_col(file: &SourceFile, line_1based: u32, byte_offset: u32) -> usize {
    let (line_start, line_end) = file.line_range(line_1based);
    let mut clamped = byte_offset.clamp(line_start, line_end) as usize;
    while clamped > line_start as usize && !file.text.is_char_boundary(clamped) {
        clamped -= 1;
    }
    let prefix = &file.text[line_start as usize..clamped];
    let mut col = 0usize;
    for ch in prefix.chars() {
        if ch == '\t' {
            col += 4 - (col % 4);
        } else {
            col += 1;
        }
    }
    col
}

fn resolve_label<'a>(
    file: &SourceFile,
    span: Span,
    style: LabelStyle,
    message: Option<&'a str>,
) -> ResolvedLabel<'a> {
    let len = file.text.len() as u32;
    let start = span.start.min(len);
    let end = span.end.max(start).min(len);

    let start_lc = file.line_col(start);
    let mut end_lc = if end > start {
        // Point to the last byte inside the span so a span ending right after `\n`
        // stays on the previous line rather than bleeding onto the next line.
        let last = end - 1;
        let lc = file.line_col(last);
        if lc.line > start_lc.line && file.text.as_bytes().get(last as usize) == Some(&b'\n') {
            file.line_col(last.saturating_sub(1))
        } else {
            lc
        }
    } else {
        start_lc
    };
    if end_lc.line < start_lc.line {
        end_lc = start_lc;
    }

    let start_col = visual_col(file, start_lc.line, start);
    let end_col = if end > start {
        if end_lc.line == start_lc.line {
            visual_col(file, start_lc.line, end).max(start_col + 1)
        } else {
            visual_col(file, end_lc.line, end).max(1)
        }
    } else {
        start_col + 1
    };

    ResolvedLabel {
        start_line: start_lc.line,
        end_line: end_lc.line,
        start_col,
        end_col,
        style,
        message,
    }
}

/// Render a single `Diagnostic` in `rustc` format.
pub fn render_diagnostic(diag: &Diagnostic, sources: &SourceMap) -> String {
    let sev_color = severity_color(diag.severity);
    let sev_word = match diag.severity {
        Severity::Error => "error",
        Severity::Warning => "warning",
    };

    let mut out = String::new();

    // Header: `error[rule.id]: message`
    out.push_str(sev_color);
    out.push_str(sev_word);
    if let Some(rule) = diag.rule {
        let _ = write!(out, "[{rule}]");
    }
    let _ = write!(out, "{RESET}{BOLD}: {}{RESET}", diag.message);

    // Collect and resolve all valid labels once, grouped by file in encounter order (primary first).
    let mut file_groups: Vec<(FileId, Span, Vec<ResolvedLabel<'_>>)> = Vec::new();
    let mut max_line: u32 = 1;
    let raw_labels = std::iter::once((diag.span, LabelStyle::Primary, diag.primary_label.as_deref()))
        .chain(diag.labels.iter().map(|l| (l.span, l.style, l.message.as_deref())));
    for (span, style, msg) in raw_labels {
        if span == Span::DUMMY {
            continue;
        }
        let Some(file) = sources.get_opt(span.file) else {
            continue;
        };
        let rl = resolve_label(file, span, style, msg);
        max_line = max_line.max(rl.end_line);
        if let Some(group) = file_groups.iter_mut().find(|(fid, _, _)| *fid == span.file) {
            if style == LabelStyle::Primary && group.2.iter().all(|r| r.style != LabelStyle::Primary)
            {
                group.1 = span;
            }
            group.2.push(rl);
        } else {
            file_groups.push((span.file, span, vec![rl]));
        }
    }

    if file_groups.is_empty() {
        // No valid source span (e.g., Span::DUMMY or empty SourceMap).
        for note in &diag.notes {
            let _ = write!(out, "\n  {BOLD_CYAN}note{RESET}: {note}");
        }
        for help in &diag.helps {
            let _ = write!(out, "\n  {BOLD_GREEN}help{RESET}: {help}");
        }
        return out;
    }

    let mut gutter_w = 1usize;
    let mut n = max_line;
    while n >= 10 {
        n /= 10;
        gutter_w += 1;
    }
    const SPACES: &str = "                ";
    let pad_owned;
    let pad: &str = if gutter_w <= SPACES.len() {
        &SPACES[..gutter_w]
    } else {
        pad_owned = " ".repeat(gutter_w);
        &pad_owned
    };

    for (f_idx, (fid, anchor_span, mut resolved)) in file_groups.into_iter().enumerate() {
        let file = sources.get(fid);
        let anchor_lc = file.line_col(anchor_span.start);
        let arrow = if f_idx == 0 { "-->" } else { ":::" };
        let _ = write!(
            out,
            "\n{pad}{BOLD_BLUE}{arrow}{RESET} {}:{}:{}",
            file.name, anchor_lc.line, anchor_lc.col
        );
        let _ = write!(out, "\n{pad} {BOLD_BLUE}|{RESET}");

        // Sort resolved labels by (start_line, start_col, primary-first).
        resolved.sort_by_key(|r| {
            (
                r.start_line,
                r.start_col,
                match r.style {
                    LabelStyle::Primary => 0u8,
                    LabelStyle::Secondary => 1u8,
                },
            )
        });

        let has_multiline = resolved.iter().any(|r| r.end_line > r.start_line);

        if has_multiline {
            render_multiline_block(&mut out, file, &resolved, pad, sev_color);
        } else {
            render_singleline_block(&mut out, file, &resolved, pad, sev_color);
        }
    }

    // Blank gutter separator before notes/helps if any exist.
    if !diag.notes.is_empty() || !diag.helps.is_empty() {
        let _ = write!(out, "\n{pad} {BOLD_BLUE}|{RESET}");
    }

    for note in &diag.notes {
        let _ = write!(out, "\n{pad} {BOLD_BLUE}={RESET} {BOLD_CYAN}note{RESET}: {note}");
    }
    for help in &diag.helps {
        let _ = write!(out, "\n{pad} {BOLD_BLUE}={RESET} {BOLD_GREEN}help{RESET}: {help}");
    }

    out
}

fn write_underline_run(out: &mut String, l: &ResolvedLabel<'_>, sev_color: &str) -> usize {
    let width = l.end_col.saturating_sub(l.start_col).max(1);
    let (ch, col) = match l.style {
        LabelStyle::Primary => ('^', sev_color),
        LabelStyle::Secondary => ('-', BOLD_BLUE),
    };
    out.push_str(col);
    for _ in 0..width {
        out.push(ch);
    }
    if let Some(msg) = l.message {
        out.push(' ');
        out.push_str(msg);
    }
    out.push_str(RESET);
    width
}

fn render_singleline_block(
    out: &mut String,
    file: &SourceFile,
    labels: &[ResolvedLabel<'_>],
    pad: &str,
    sev_color: &str,
) {
    let gutter_w = pad.len();
    // Collect unique sorted line numbers.
    let mut lines: Vec<u32> = labels.iter().map(|l| l.start_line).collect();
    lines.sort_unstable();
    lines.dedup();

    let mut prev_line: Option<u32> = None;
    for line_no in lines {
        if let Some(prev) = prev_line {
            if line_no == prev + 2 {
                // Single intervening line: display it for continuity.
                let mid = prev + 1;
                let mid_src = expand_tabs(file.line_str(mid));
                let _ = write!(out, "\n{BOLD_BLUE}{mid:>gutter_w$} |{RESET} {mid_src}");
            } else if line_no > prev + 2 {
                let _ = write!(out, "\n{BOLD_BLUE}...{RESET}");
            }
        }
        prev_line = Some(line_no);

        let src_line = expand_tabs(file.line_str(line_no));
        let _ = write!(out, "\n{BOLD_BLUE}{line_no:>gutter_w$} |{RESET} {src_line}");

        let line_labels: Vec<&ResolvedLabel<'_>> =
            labels.iter().filter(|l| l.start_line == line_no).collect();

        // Check if multiple labels on this line overlap or both carry messages.
        let can_share_row = line_labels.len() == 1
            || (line_labels
                .windows(2)
                .all(|w| w[0].end_col < w[1].start_col)
                && line_labels
                    .iter()
                    .take(line_labels.len().saturating_sub(1))
                    .all(|l| l.message.is_none()));

        if can_share_row {
            let _ = write!(out, "\n{pad} {BOLD_BLUE}|{RESET} ");
            let mut cursor = 0usize;
            for l in &line_labels {
                for _ in cursor..l.start_col {
                    out.push(' ');
                }
                let width = write_underline_run(out, l, sev_color);
                cursor = l.start_col + width;
            }
        } else {
            // Render each label on its own clean underline row (primary first).
            for l in &line_labels {
                let _ = write!(out, "\n{pad} {BOLD_BLUE}|{RESET} ");
                for _ in 0..l.start_col {
                    out.push(' ');
                }
                write_underline_run(out, l, sev_color);
            }
        }
    }
}

fn render_multiline_block(
    out: &mut String,
    file: &SourceFile,
    labels: &[ResolvedLabel<'_>],
    pad: &str,
    sev_color: &str,
) {
    let gutter_w = pad.len();
    // Render each label cleanly; multi-line labels get the `rustc` left rail.
    for (idx, l) in labels.iter().enumerate() {
        if idx > 0 {
            let _ = write!(out, "\n{BOLD_BLUE}...{RESET}");
        }
        let (ch, col) = match l.style {
            LabelStyle::Primary => ('^', sev_color),
            LabelStyle::Secondary => ('-', BOLD_BLUE),
        };

        if l.end_line == l.start_line {
            let src_line = expand_tabs(file.line_str(l.start_line));
            let _ = write!(out, "\n{BOLD_BLUE}{:>gutter_w$} |{RESET}   {src_line}", l.start_line);
            let _ = write!(out, "\n{pad} {BOLD_BLUE}|{RESET}   ");
            for _ in 0..l.start_col {
                out.push(' ');
            }
            write_underline_run(out, l, sev_color);
            continue;
        }

        // First line with ` /`
        let first_src = expand_tabs(file.line_str(l.start_line));
        let _ = write!(
            out,
            "\n{BOLD_BLUE}{:>gutter_w$} |{RESET} {col}/{RESET} {first_src}",
            l.start_line
        );

        let span_lines = l.end_line - l.start_line;
        if span_lines <= 5 {
            for ln in (l.start_line + 1)..l.end_line {
                let s = expand_tabs(file.line_str(ln));
                let _ = write!(out, "\n{BOLD_BLUE}{ln:>gutter_w$} |{RESET} {col}|{RESET} {s}");
            }
        } else {
            let s1 = expand_tabs(file.line_str(l.start_line + 1));
            let _ = write!(
                out,
                "\n{BOLD_BLUE}{:>gutter_w$} |{RESET} {col}|{RESET} {s1}",
                l.start_line + 1
            );
            let _ = write!(out, "\n{BOLD_BLUE}...{RESET} {col}|{RESET}");
        }

        // Last line + closing `|_^ label`
        let last_src = expand_tabs(file.line_str(l.end_line));
        let _ = write!(
            out,
            "\n{BOLD_BLUE}{:>gutter_w$} |{RESET} {col}|{RESET} {last_src}",
            l.end_line
        );
        let _ = write!(out, "\n{pad} {BOLD_BLUE}|{RESET} {col}|");
        let under_len = l.end_col.max(1);
        for _ in 0..under_len {
            out.push('_');
        }
        out.push(ch);
        if let Some(msg) = l.message {
            out.push(' ');
            out.push_str(msg);
        }
        out.push_str(RESET);
    }
}

// ---------------------------------------------------------------------------
// Fuzzy Name Suggestion (Damerau-Levenshtein)
// ---------------------------------------------------------------------------

/// Computes optimal string alignment (restricted Damerau-Levenshtein) distance.
/// Only called on the error path, so zero cost on valid compilations.
pub fn edit_distance(a: &str, b: &str) -> usize {
    if a.len() > 64 || b.len() > 64 {
        return usize::MAX;
    }
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let m = a.len();
    let n = b.len();
    if m == 0 {
        return n;
    }
    if n == 0 {
        return m;
    }
    let mut prev2 = vec![0usize; n + 1];
    let mut prev1: Vec<usize> = (0..=n).collect();
    let mut curr = vec![0usize; n + 1];

    for i in 1..=m {
        curr[0] = i;
        for j in 1..=n {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            let mut val = (prev1[j] + 1)
                .min(curr[j - 1] + 1)
                .min(prev1[j - 1] + cost);
            if i > 1 && j > 1 && a[i - 1] == b[j - 2] && a[i - 2] == b[j - 1] {
                val = val.min(prev2[j - 2] + 1);
            }
            curr[j] = val;
        }
        std::mem::swap(&mut prev2, &mut prev1);
        std::mem::swap(&mut prev1, &mut curr);
    }
    prev1[n]
}

/// Returns the closest candidate name within a tight edit-distance threshold, if any.
pub fn find_best_match<'a>(
    needle: &str,
    candidates: impl IntoIterator<Item = &'a str>,
) -> Option<&'a str> {
    let nlen = if needle.is_ascii() {
        needle.len()
    } else {
        needle.chars().count()
    };
    if nlen < 2 {
        return None;
    }
    let max_dist = if nlen <= 4 { 1 } else { 2 };
    let mut best: Option<(&'a str, usize)> = None;
    for cand in candidates {
        if cand == needle || cand.is_empty() {
            continue;
        }
        let clen = if cand.is_ascii() {
            cand.len()
        } else {
            cand.chars().count()
        };
        if nlen.abs_diff(clen) > max_dist {
            continue;
        }
        let d = edit_distance(needle, cand);
        if d <= max_dist && best.is_none_or(|(_, bd)| d < bd) {
            best = Some((cand, d));
        }
    }
    best.map(|(s, _)| s)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn strip_ansi(s: &str) -> String {
        let mut out = String::with_capacity(s.len());
        let mut chars = s.chars();
        while let Some(c) = chars.next() {
            if c == '\x1b' {
                for esc in chars.by_ref() {
                    if esc == 'm' {
                        break;
                    }
                }
            } else {
                out.push(c);
            }
        }
        out
    }

    #[test]
    fn renders_single_line_with_secondary_label_and_help() {
        let src = "fn main():\n    x = 1\n    y = x + \"hi\"\n";
        let mut sm = SourceMap::new();
        let fid = sm.add_file("test.neo", src);
        let x_start = src.find("x = 1").unwrap() as u32;
        let x_def = Span::new(fid, x_start, x_start + 1);
        let rhs_start = src.find("\"hi\"").unwrap() as u32;
        let rhs_span = Span::new(fid, rhs_start, rhs_start + 4);
        let d = Diagnostic::error(rhs_span, "cannot apply `+` to `i64` and `str`")
            .with_rule("types.prim.widening")
            .with_primary_label("expected `i64`, found `str`")
            .with_label(x_def, "`x` has type `i64` here")
            .with_help("convert the string or use `format(...)`");

        let rendered = strip_ansi(&render_diagnostic(&d, &sm));
        assert!(rendered.contains("error[types.prim.widening]: cannot apply `+` to `i64` and `str`"));
        assert!(rendered.contains("--> test.neo:3:13"));
        assert!(rendered.contains("2 |     x = 1"));
        assert!(rendered.contains("- `x` has type `i64` here"));
        assert!(rendered.contains("3 |     y = x + \"hi\""));
        assert!(rendered.contains("^^^^ expected `i64`, found `str`"));
        assert!(rendered.contains("= help: convert the string or use `format(...)`"));
    }

    #[test]
    fn renders_ansi_colors() {
        let mut sm = SourceMap::new();
        let fid = sm.add_file("a.neo", "fn main():\n    foo()\n");
        let d = Diagnostic::error(Span::new(fid, 15, 18), "unknown function `foo`")
            .with_rule("sema.resolve");
        let colored = render_diagnostic(&d, &sm);
        assert!(colored.contains("\x1b[1;31merror[sema.resolve]\x1b[0m"));
        assert!(colored.contains("\x1b[1;34m-->\x1b[0m a.neo:2:5"));
    }

    #[test]
    fn renders_tab_alignment_accurately() {
        let mut sm = SourceMap::new();
        let fid = sm.add_file("tab.neo", "\tfoo = bar\n");
        let bar_span = Span::new(fid, 7, 10);
        let d = Diagnostic::error(bar_span, "unknown identifier `bar`")
            .with_primary_label("not found");
        let rendered = strip_ansi(&render_diagnostic(&d, &sm));
        // `\t` expands to 4 spaces, then `foo = ` is 6 chars -> caret starts at col 10.
        assert!(rendered.contains("1 |     foo = bar"));
        assert!(rendered.contains("  |           ^^^ not found"));
    }

    #[test]
    fn renders_multiline_span() {
        let src = "fn main():\n    x = (\n        1 +\n        2\n    )\n";
        let mut sm = SourceMap::new();
        let fid = sm.add_file("ml.neo", src);
        let open = src.find("(\n").unwrap() as u32;
        let close = src.rfind(')').unwrap() as u32 + 1;
        let d = Diagnostic::error(Span::new(fid, open, close), "bad expression")
            .with_primary_label("spans multiple lines");
        let rendered = strip_ansi(&render_diagnostic(&d, &sm));
        assert!(rendered.contains("2 | /     x = ("));
        assert!(rendered.contains("5 | |     )"));
        assert!(rendered.contains("|_____^ spans multiple lines"));
    }

    #[test]
    fn renders_cross_file_secondary_label() {
        let mut sm = SourceMap::new();
        let f0 = sm.add_file("main.neo", "fn main():\n    add(1)\n");
        let f1 = sm.add_file("math.neo", "fn add(a: i32, b: i32) -> i32:\n    return a + b\n");
        let d = Diagnostic::error(Span::new(f0, 15, 21), "expected 2 arguments, found 1")
            .with_rule("items.fn")
            .with_label(Span::new(f1, 0, 30), "`add` defined here");
        let rendered = strip_ansi(&render_diagnostic(&d, &sm));
        assert!(rendered.contains("--> main.neo:2:5"));
        assert!(rendered.contains("::: math.neo:1:1"));
        assert!(rendered.contains("`add` defined here"));
    }

    #[test]
    fn handles_dummy_span_gracefully() {
        let sm = SourceMap::new();
        let d = Diagnostic::error(Span::DUMMY, "cannot read `missing.neo`")
            .with_rule("items.use.package")
            .with_note("check that the file exists");
        let rendered = strip_ansi(&render_diagnostic(&d, &sm));
        assert!(!rendered.contains("-->"));
        assert!(rendered.contains("error[items.use.package]: cannot read `missing.neo`"));
        assert!(rendered.contains("note: check that the file exists"));
    }

    #[test]
    fn fuzzy_match_finds_typos() {
        let cands = ["position", "velocity", "health", "id"];
        assert_eq!(find_best_match("positoin", cands), Some("position"));
        assert_eq!(find_best_match("velocty", cands), Some("velocity"));
        assert_eq!(find_best_match("zzzzzz", cands), None);
        assert_eq!(find_best_match("x", cands), None);
    }
}
