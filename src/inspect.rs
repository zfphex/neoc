use crate::aarch64::{Arm64EmitScratch, emit_arm64_with_mode};
use crate::ast::{AstArena, ParsedBody};
use crate::config::{CompileOptions, CompileProfile, TargetArch};
use crate::ir::{IrFunc, Op};
use crate::lexer::Tokens;
use crate::link::{AsmInsn, CodeBuf, IsaClass, OriginTag};
use crate::lower::{LowerScratch, lower_fn_with_outlining};
use crate::opt::{OptScratch, pass_inline_with, run_ir_opts};
use crate::parser::{ParserScratch, parse_body_with_scratch};
use crate::regalloc::{
    FramePlan, Loc, RegAllocScratch, RegAllocation, RegClass, TargetDesc,
    allocate_regs_with_loops, plan_frame_into,
};
use crate::sema::{
    FnId, FnSig, ProgramIndex, ResolvedCall, SemaScratch, StructMeta, TypeId, TypeKind, TypedBody,
    ViewMeta, check_body_with_scratch,
};
use crate::span::{DiagBag, LocalInterner, SourceMap, Span, SymInterner};
use crate::x86_64::{X64EmitScratch, emit_x64_with_mode};
use std::borrow::Cow;
use std::fmt::Write as _;

#[derive(Clone, Debug)]
pub struct ReportInsn {
    pub byte_off: u32,
    pub byte_len: u16,
    pub isa_class: IsaClass,
    pub origin: OriginTag,
    pub span: Span,
    pub live_gp: u32,
    pub live_fp: u32,
    pub spill_slot: u16,
    pub text: String,
}

#[derive(Clone, Debug, Default)]
pub struct ElisionSummary {
    /// Number of `RowId[T]` bounds-check-free table/view column accesses.
    pub rowid_elisions: u32,
    /// Number of `NonZero` / narrowed div-by-zero check elisions.
    pub nonzero_elisions: u32,
    /// Number of local `< len` narrowed bounds-check elisions.
    pub lt_len_elisions: u32,
}

impl ElisionSummary {
    pub fn total(&self) -> u32 {
        self.rowid_elisions + self.nonzero_elisions + self.lt_len_elisions
    }

    pub fn is_empty(&self) -> bool {
        self.total() == 0
    }
}

pub fn is_rowid_table_index(
    index: &ProgramIndex,
    typed: &TypedBody,
    expr: &crate::ast::Expr,
) -> bool {
    if let crate::ast::ExprKind::Index(base, idx) = expr.kind
        && matches!(
            typed.field_targets.get(base.0 as usize),
            Some(
                crate::sema::ResolvedField::TableCol { .. }
                    | crate::sema::ResolvedField::ViewCol { .. }
                    | crate::sema::ResolvedField::TableColGroup { .. }
            )
        )
        && let Some(&ity) = typed.expr_types.get(idx.0 as usize)
    {
        matches!(typed.type_meta(index, ity).kind, crate::sema::TypeKind::RowId(_))
    } else {
        false
    }
}

pub fn collect_elision_summary(
    index: &ProgramIndex,
    ast: &crate::ast::AstArena,
    typed: &TypedBody,
) -> ElisionSummary {
    let mut sum = ElisionSummary::default();
    for &b in &typed.expr_nonzero {
        if b {
            sum.nonzero_elisions += 1;
        }
    }
    for expr in &ast.exprs {
        if is_rowid_table_index(index, typed, expr) {
            sum.rowid_elisions += 1;
        }
    }
    sum
}

#[derive(Clone, Debug)]
pub struct FnLoweringReport {
    pub name: String,
    pub fn_id: u32,
    pub span: Span,
    pub code_bytes: u32,
    pub stack_bytes: u32,
    pub num_spills: u16,
    pub has_calls: bool,
    pub peak_gp: u8,
    pub avail_gp: u8,
    pub peak_fp: u8,
    pub avail_fp: u8,
    pub callee_saved_gp: Vec<u8>,
    pub callee_saved_fp: Vec<u8>,
    pub spilled_vars: Vec<(u16, String)>,
    pub isa_counts: [u32; IsaClass::COUNT],
    pub origin_counts: [u32; OriginTag::COUNT],
    pub elisions: ElisionSummary,
    pub insns: Vec<ReportInsn>,
}

impl FnLoweringReport {
    pub fn total_insns(&self) -> u32 {
        let mut n = 0u32;
        for c in self.isa_counts {
            n += c;
        }
        n
    }

    pub fn simd_insns(&self) -> u32 {
        self.isa_counts[IsaClass::Sse.idx()]
            + self.isa_counts[IsaClass::Avx2.idx()]
            + self.isa_counts[IsaClass::Avx512.idx()]
            + self.isa_counts[IsaClass::NeonVec.idx()]
    }

    pub fn spill_insns(&self) -> u32 {
        self.origin_counts[OriginTag::SpillStore.idx()]
            + self.origin_counts[OriginTag::SpillReload.idx()]
    }

    pub fn check_insns(&self) -> u32 {
        self.origin_counts[OriginTag::BoundsCheck.idx()]
            + self.origin_counts[OriginTag::OverflowTrap.idx()]
    }

    pub fn set_insns(&self) -> u32 {
        self.origin_counts[OriginTag::SetMarshal.idx()]
    }
}

pub fn build_fn_report(
    name: String,
    fn_id: u32,
    span: Span,
    func: &IrFunc,
    target: &TargetDesc,
    alloc: &RegAllocation,
    frame: &FramePlan,
    buf: &mut CodeBuf,
) -> FnLoweringReport {
    let raw_insns = buf.take_inspect_insns();
    let code_bytes = buf.len() as u32;

    let mut inst_pos = vec![0u32; func.insts.len()];
    let mut pos = 0u32;
    for b in &func.blocks {
        pos += 2;
        for ii in b.insts_range() {
            if func.insts[ii].is_nop() {
                inst_pos[ii] = pos;
                continue;
            }
            inst_pos[ii] = pos;
            pos += 2;
        }
        pos += 2;
    }
    let max_pos = pos as usize + 2;

    let mut pos_live_gp = vec![0u32; max_pos];
    let mut pos_live_fp = vec![0u32; max_pos];
    let mut spill_names: Vec<Option<String>> = vec![None; alloc.num_spills as usize];

    for iv in &alloc.intervals {
        match alloc.loc(iv.val) {
            Loc::Reg(preg) => {
                let bit = 1u32 << (preg.0 & 31);
                let s = (iv.start as usize).min(max_pos.saturating_sub(1));
                let e = (iv.end as usize).min(max_pos.saturating_sub(1));
                let dst = match iv.cls {
                    RegClass::Gp => &mut pos_live_gp,
                    RegClass::Fp => &mut pos_live_fp,
                };
                for m in &mut dst[s..=e] {
                    *m |= bit;
                }
            }
            Loc::Spill(slot) => {
                let si = slot as usize;
                if si < spill_names.len() && spill_names[si].is_none() {
                    spill_names[si] = Some(match func.val_name(iv.val) {
                        Some(s) => s.to_string(),
                        None => format!("v{}", iv.val.0),
                    });
                }
            }
            Loc::None | Loc::Remat(_) => {}
        }
    }
    let mut spilled_vars: Vec<(u16, String)> = Vec::with_capacity(alloc.num_spills as usize);
    for (si, name) in spill_names.into_iter().enumerate() {
        if let Some(n) = name {
            spilled_vars.push((si as u16, n));
        }
    }

    let mut peak_gp = 0u8;
    for &m in &pos_live_gp {
        let c = m.count_ones() as u8;
        if c > peak_gp {
            peak_gp = c;
        }
    }
    let mut peak_fp = 0u8;
    for &m in &pos_live_fp {
        let c = m.count_ones() as u8;
        if c > peak_fp {
            peak_fp = c;
        }
    }

    let mut isa_counts = [0u32; IsaClass::COUNT];
    let mut origin_counts = [0u32; OriginTag::COUNT];
    let mut insns = Vec::with_capacity(raw_insns.len());
    for AsmInsn {
        byte_off,
        byte_len,
        isa_class,
        origin,
        span: ispan,
        ir_inst,
        spill_slot,
        text,
    } in raw_insns
    {
        if isa_class != IsaClass::Label {
            isa_counts[isa_class.idx()] += 1;
            origin_counts[origin.idx()] += 1;
        }
        let (live_gp, live_fp) = if (ir_inst as usize) < inst_pos.len() {
            let p = inst_pos[ir_inst as usize] as usize;
            if p < max_pos {
                (pos_live_gp[p], pos_live_fp[p])
            } else {
                (0, 0)
            }
        } else {
            (0, 0)
        };
        insns.push(ReportInsn {
            byte_off,
            byte_len,
            isa_class,
            origin,
            span: ispan,
            live_gp,
            live_fp,
            spill_slot,
            text,
        });
    }

    let mut callee_saved_gp = Vec::with_capacity(frame.saved_gp.len());
    for &r in &frame.saved_gp {
        callee_saved_gp.push(r.0);
    }
    let mut callee_saved_fp = Vec::with_capacity(frame.saved_fp.len());
    for &r in &frame.saved_fp {
        callee_saved_fp.push(r.0);
    }

    FnLoweringReport {
        name,
        fn_id,
        span,
        code_bytes,
        stack_bytes: frame.stack_size,
        num_spills: alloc.num_spills,
        has_calls: has_calls(func),
        peak_gp,
        avail_gp: (target.gp_caller.len() + target.gp_callee.len()) as u8,
        peak_fp,
        avail_fp: (target.fp_caller.len() + target.fp_callee.len()) as u8,
        callee_saved_gp,
        callee_saved_fp,
        spilled_vars,
        isa_counts,
        origin_counts,
        elisions: ElisionSummary::default(),
        insns,
    }
}

pub fn resolve_report_fn_refs(reports: &mut [FnLoweringReport], index: &ProgramIndex) {
    for r in reports.iter_mut() {
        for insn in &mut r.insns {
            if !insn.text.contains("@fn#") {
                continue;
            }
            let mut out = String::with_capacity(insn.text.len());
            let mut rest = insn.text.as_str();
            while let Some(pos) = rest.find("@fn#") {
                out.push_str(&rest[..pos]);
                let after = &rest[pos + 4..];
                let mut dlen = 0usize;
                for b in after.bytes() {
                    if b.is_ascii_digit() {
                        dlen += 1;
                    } else {
                        break;
                    }
                }
                if dlen > 0 {
                    if let Ok(id) = after[..dlen].parse::<usize>() {
                        if let Some(sig) = index.fns.get(id) {
                            out.push_str(index.interner.resolve(sig.name));
                        } else {
                            let _ = write!(out, "__thunk_{}", id.saturating_sub(index.fns.len()));
                        }
                        rest = &after[dlen..];
                        continue;
                    }
                }
                out.push_str("@fn#");
                rest = after;
            }
            out.push_str(rest);
            insn.text = out;
        }
    }
}

pub(crate) fn target_label(target: TargetArch, simd_bytes: u32) -> &'static str {
    match target {
        TargetArch::AArch64 => "aarch64 neon",
        TargetArch::X86_64 => {
            if simd_bytes >= 64 {
                "x86-64 avx512"
            } else if simd_bytes >= 32 {
                "x86-64 avx2"
            } else {
                "x86-64 sse"
            }
        }
    }
}

pub(crate) fn origin_badge(
    origin: OriginTag,
    spill_slot: u16,
    spilled_vars: &[(u16, String)],
) -> Cow<'static, str> {
    match origin {
        OriginTag::UserWork => Cow::Borrowed(""),
        OriginTag::SpillStore => {
            if let Ok(idx) = spilled_vars.binary_search_by_key(&spill_slot, |(s, _)| *s) {
                Cow::Owned(format!("SPILL {}", spilled_vars[idx].1))
            } else {
                Cow::Owned(format!("SPILL slot#{spill_slot}"))
            }
        }
        OriginTag::SpillReload => {
            if let Ok(idx) = spilled_vars.binary_search_by_key(&spill_slot, |(s, _)| *s) {
                Cow::Owned(format!("RELOAD {}", spilled_vars[idx].1))
            } else {
                Cow::Owned(format!("RELOAD slot#{spill_slot}"))
            }
        }
        OriginTag::BoundsCheck => Cow::Borrowed("BOUNDS"),
        OriginTag::OverflowTrap => Cow::Borrowed("OVERFLOW"),
        OriginTag::SetMarshal => Cow::Borrowed("SET"),
        OriginTag::PrologueEpilogue => Cow::Borrowed("FRAME"),
        OriginTag::DropCleanup => Cow::Borrowed("DROP"),
        OriginTag::DropFlag => Cow::Borrowed("DROP_FLAG"),
        OriginTag::SimdTail => Cow::Borrowed("SIMD_TAIL"),
    }
}

fn write_isa_counts(out: &mut String, r: &FnLoweringReport, include_fence: bool) {
    let isa_parts = [
        ("AVX512", r.isa_counts[IsaClass::Avx512.idx()]),
        ("AVX2", r.isa_counts[IsaClass::Avx2.idx()]),
        ("SSE", r.isa_counts[IsaClass::Sse.idx()]),
        ("NEON", r.isa_counts[IsaClass::NeonVec.idx()]),
        ("mem", r.isa_counts[IsaClass::Mem.idx()]),
        ("ALU", r.isa_counts[IsaClass::ScalarAlu.idx()]),
        ("br", r.isa_counts[IsaClass::Branch.idx()]),
        ("call", r.isa_counts[IsaClass::Call.idx()]),
        (
            "fence",
            if include_fence {
                r.isa_counts[IsaClass::Fence.idx()]
            } else {
                0
            },
        ),
    ];
    let mut first = true;
    for (lbl, cnt) in isa_parts {
        if cnt == 0 {
            continue;
        }
        if !first {
            out.push_str(", ");
        }
        let _ = write!(out, "{cnt} {lbl}");
        first = false;
    }
}

fn write_spills_summary(out: &mut String, r: &FnLoweringReport, label: &str, max_names: usize) {
    if r.num_spills == 0 {
        let _ = write!(out, "  |  {label}: 0");
        return;
    }
    let _ = write!(out, "  |  {label}: {} ({} ops", r.num_spills, r.spill_insns());
    for (i, (_, vname)) in r.spilled_vars.iter().take(max_names).enumerate() {
        out.push_str(if i == 0 { ": " } else { ", " });
        out.push_str(vname);
    }
    if r.spilled_vars.len() > max_names {
        let _ = write!(out, ", +{}", r.spilled_vars.len() - max_names);
    }
    out.push(')');
}

pub(crate) fn struct_padding_bytes(index: &ProgramIndex, sm: &StructMeta, size: u32) -> u32 {
    let mut sorted: Vec<usize> = (0..sm.fields.len()).collect();
    sorted.sort_unstable_by_key(|&i| sm.fields[i].offset);
    let mut cursor = 0u32;
    let mut total_pad = 0u32;
    for &fi in &sorted {
        let f = &sm.fields[fi];
        if f.offset > cursor {
            total_pad += f.offset - cursor;
        }
        cursor = f.offset + index.type_meta(f.ty).size;
    }
    if size > cursor {
        total_pad += size - cursor;
    }
    total_pad
}

pub(crate) fn view_rw_masks(vm: &ViewMeta) -> (u64, u64) {
    let mut read_mask = 0u64;
    let mut write_mask = 0u64;
    for (ci, col) in vm.columns.iter().enumerate() {
        if ci < 64 {
            if col.is_mut {
                write_mask |= 1u64 << ci;
            } else {
                read_mask |= 1u64 << ci;
            }
        }
    }
    (read_mask, write_mask)
}

fn parse_vec_reg_num(tok: &str) -> Option<usize> {
    let b = tok.as_bytes();
    let rest = if b.len() >= 4
        && (b[0] == b'x' || b[0] == b'y' || b[0] == b'z')
        && b[1] == b'm'
        && b[2] == b'm'
    {
        &tok[3..]
    } else if b.len() >= 2 && matches!(b[0], b'v' | b's' | b'd' | b'q') {
        &tok[1..]
    } else {
        return None;
    };
    let digits_end = rest
        .bytes()
        .position(|c| !c.is_ascii_digit())
        .unwrap_or(rest.len());
    if digits_end == 0 {
        return None;
    }
    rest[..digits_end].parse::<usize>().ok()
}

fn parse_vec_reg_operands(text: &str) -> (Option<usize>, Option<usize>) {
    let t = text.trim();
    let Some(sp) = t.find(char::is_whitespace) else {
        return (None, None);
    };
    let mnem = &t[..sp];
    let ops = t[sp..].trim_start();
    let is_store = mnem.starts_with("st") || ops.starts_with('[');
    let mut first_reg = None;
    let mut any_reg = None;
    for (idx, part) in ops.split(',').enumerate() {
        for word in part.split(|c: char| !c.is_ascii_alphanumeric()) {
            if let Some(r) = parse_vec_reg_num(word) {
                if idx == 0 && first_reg.is_none() {
                    first_reg = Some(r);
                }
                if any_reg.is_none() {
                    any_reg = Some(r);
                }
                break;
            }
        }
    }
    (if is_store { None } else { first_reg }, any_reg)
}

pub fn format_fn_inspect(
    r: &FnLoweringReport,
    target: TargetArch,
    simd_bytes: u32,
    show_regs: bool,
    sources: &SourceMap,
) -> String {
    let mut out = String::new();
    let total = r.total_insns();
    let cache_lines = (r.code_bytes as f64) / 64.0;
    let _ = writeln!(out, "fn {} ({})", r.name, target_label(target, simd_bytes));
    let _ = write!(
        out,
        "  code:   {} B ({:.1} cache lines)  |  {} insns (",
        r.code_bytes, cache_lines, total
    );
    write_isa_counts(&mut out, r, true);
    out.push_str(")\n");

    let _ = write!(
        out,
        "  regs:   GPR {}/{}  |  VEC {}/{}  |  stack: {} B",
        r.peak_gp, r.avail_gp, r.peak_fp, r.avail_fp, r.stack_bytes
    );
    write_spills_summary(&mut out, r, "spills", usize::MAX);
    out.push('\n');

    let _ = writeln!(
        out,
        "  tags:   bounds {}  |  overflow {}  |  set {}  |  drop {}  |  drop_flag {}  |  simd_tail {}  |  frame {}",
        r.origin_counts[OriginTag::BoundsCheck.idx()],
        r.origin_counts[OriginTag::OverflowTrap.idx()],
        r.origin_counts[OriginTag::SetMarshal.idx()],
        r.origin_counts[OriginTag::DropCleanup.idx()],
        r.origin_counts[OriginTag::DropFlag.idx()],
        r.origin_counts[OriginTag::SimdTail.idx()],
        r.origin_counts[OriginTag::PrologueEpilogue.idx()],
    );
    if !r.elisions.is_empty() {
        let _ = writeln!(
            out,
            "  elide:  RowId {}  |  NonZero {}  |  <len {}",
            r.elisions.rowid_elisions,
            r.elisions.nonzero_elisions,
            r.elisions.lt_len_elisions,
        );
    }

    let vec_w = match target {
        TargetArch::AArch64 => 32usize,
        TargetArch::X86_64 => 16usize,
    };
    if show_regs {
        if vec_w == 16 {
            let _ = writeln!(out, "\n  off   vec(0123456789ABCDEF)  insn");
        } else {
            let _ = writeln!(
                out,
                "\n  off   vec(0123456789ABCDEF0123456789ABCDEF)  insn"
            );
        }
    } else {
        out.push('\n');
    }

    let mut last_line = 0u32;
    let mut roll = String::with_capacity(vec_w);
    for insn in &r.insns {
        if insn.isa_class == IsaClass::Label {
            if show_regs {
                let _ = writeln!(out, "  {:04x}  {:width$}  {}", insn.byte_off, "", insn.text, width = vec_w);
            } else {
                let _ = writeln!(out, "  {:04x}  {}", insn.byte_off, insn.text);
            }
            continue;
        }
        let badge = origin_badge(insn.origin, insn.spill_slot, &r.spilled_vars);
        let new_line = if insn.span != Span::DUMMY {
            sources.line_col(insn.span).and_then(|(_, lc)| {
                if lc.line != last_line {
                    last_line = lc.line;
                    Some(lc.line)
                } else {
                    None
                }
            })
        } else {
            None
        };
        let _ = write!(out, "  {:04x}  ", insn.byte_off);
        if show_regs {
            let is_spill = matches!(insn.origin, OriginTag::SpillStore | OriginTag::SpillReload);
            let (def_reg, any_reg) = parse_vec_reg_operands(&insn.text);
            let spill_reg = if is_spill { any_reg } else { None };
            roll.clear();
            for bit in 0..vec_w {
                let ch = if spill_reg == Some(bit) {
                    '!'
                } else if def_reg == Some(bit) {
                    '*'
                } else if (insn.live_fp & (1u32 << bit)) != 0 {
                    '|'
                } else {
                    '.'
                };
                roll.push(ch);
            }
            out.push_str(&roll);
            if is_spill && spill_reg.is_none() {
                out.push_str("!   ");
            } else {
                out.push_str("    ");
            }
        } else {
            out.push_str("  ");
        }
        if !badge.is_empty() || new_line.is_some() {
            let pad_w = if show_regs { 38 } else { 40 };
            let _ = write!(out, "{:<pad_w$} ;", insn.text);
            if !badge.is_empty() {
                let _ = write!(out, " [{badge}]");
            }
            if let Some(ln) = new_line {
                let _ = write!(out, " L{ln}");
            }
            out.push('\n');
        } else {
            let _ = writeln!(out, "{}", insn.text);
        }
    }
    out
}

pub fn format_audit(
    reports: &[FnLoweringReport],
    target: TargetArch,
    simd_bytes: u32,
    sort_by: &str,
    top_n: Option<usize>,
) -> String {
    let mut order: Vec<usize> = (0..reports.len()).collect();
    order.sort_by(|&a, &b| {
        let ra = &reports[a];
        let rb = &reports[b];
        let ord = match sort_by {
            "size" | "bytes" => rb.code_bytes.cmp(&ra.code_bytes),
            "stack" => rb.stack_bytes.cmp(&ra.stack_bytes),
            "checks" => rb.check_insns().cmp(&ra.check_insns()),
            "elided" => rb.elisions.total().cmp(&ra.elisions.total()),
            "insns" => rb.total_insns().cmp(&ra.total_insns()),
            "set" => rb.set_insns().cmp(&ra.set_insns()),
            "simd" => rb.simd_insns().cmp(&ra.simd_insns()),
            _ => rb
                .num_spills
                .cmp(&ra.num_spills)
                .then_with(|| rb.spill_insns().cmp(&ra.spill_insns()))
                .then_with(|| rb.code_bytes.cmp(&ra.code_bytes)),
        };
        ord.then_with(|| ra.name.cmp(&rb.name))
    });
    if let Some(n) = top_n {
        if order.len() > n {
            order.truncate(n);
        }
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "audit ({}, sorted by {sort_by}, {} fns)\n",
        target_label(target, simd_bytes),
        reports.len()
    );
    let _ = writeln!(
        out,
        "{:<34} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>6} {:>6} {:>5}",
        "function", "bytes", "insns", "simd", "spills", "stack", "checks", "elided", "set", "vec"
    );
    let _ = writeln!(out, "{}", "-".repeat(99));

    let mut tot_bytes = 0u64;
    let mut tot_insns = 0u64;
    let mut tot_simd = 0u64;
    let mut tot_spills = 0u64;
    let mut tot_checks = 0u64;
    let mut tot_elided = 0u64;
    let mut tot_rowid = 0u64;
    let mut tot_nonzero = 0u64;
    let mut tot_lt_len = 0u64;
    let mut tot_set = 0u64;

    for &idx in &order {
        let r = &reports[idx];
        let insns = r.total_insns();
        let simd = r.simd_insns();
        let checks = r.check_insns();
        let elided = r.elisions.total();
        let set_ops = r.set_insns();
        tot_bytes += r.code_bytes as u64;
        tot_insns += insns as u64;
        tot_simd += simd as u64;
        tot_spills += r.num_spills as u64;
        tot_checks += checks as u64;
        tot_elided += elided as u64;
        tot_rowid += r.elisions.rowid_elisions as u64;
        tot_nonzero += r.elisions.nonzero_elisions as u64;
        tot_lt_len += r.elisions.lt_len_elisions as u64;
        tot_set += set_ops as u64;

        let name = if r.name.len() > 34 {
            &r.name[..34]
        } else {
            &r.name
        };
        let _ = writeln!(
            out,
            "{:<34} {:>6} {:>6} {:>6} {:>3}/{:<3} {:>6} {:>6} {:>6} {:>6} {:>2}/{:<2}",
            name,
            r.code_bytes,
            insns,
            simd,
            r.num_spills,
            r.spill_insns(),
            r.stack_bytes,
            checks,
            elided,
            set_ops,
            r.peak_fp,
            r.avail_fp,
        );
    }
    let _ = writeln!(out, "{}", "-".repeat(99));
    let _ = writeln!(
        out,
        "{:<34} {:>6} {:>6} {:>6} {:>7} {:>6} {:>6} {:>6} {:>6}",
        "total (shown)", tot_bytes, tot_insns, tot_simd, tot_spills, "", tot_checks, tot_elided, tot_set
    );
    if tot_elided > 0 {
        let _ = writeln!(
            out,
            "elided: {tot_elided} (RowId {tot_rowid}, NonZero {tot_nonzero}, <len {tot_lt_len})"
        );
    }
    out
}

pub fn format_layout_inspect(index: &ProgramIndex, query: &str) -> Result<String, String> {
    let mut found: Option<TypeId> = None;
    if let Some(sym) = index.interner.lookup(query) {
        if let Some(&tid) = index.type_by_name.get(&sym) {
            found = Some(tid);
        }
    }
    if found.is_none() {
        for idx in 0..index.types.len() {
            let tid = TypeId(idx as u32);
            if index.format_type(None, tid) == query {
                found = Some(tid);
                break;
            }
        }
    }
    let tid = found.ok_or_else(|| format!("unknown type `{query}`"))?;
    let meta = index.type_meta(tid);
    let mut out = String::new();
    let copy_str = if meta.is_copy { "Copy" } else { "Affine" };
    let cache_lines = (meta.size as f64) / 64.0;
    let _ = writeln!(
        out,
        "layout {} ({copy_str}, size {} B, align {} B, {:.2} cache lines)",
        index.format_type(None, tid),
        meta.size,
        meta.align,
        cache_lines
    );

    match &meta.kind {
        TypeKind::Struct(sm) => {
            if sm.is_simd {
                let sse = (meta.size + 15) / 16;
                let avx2 = (meta.size + 31) / 32;
                let avx512 = (meta.size + 63) / 64;
                let _ = writeln!(
                    out,
                    "  @simd: {} lanes  |  regs: SSE/NEON {sse}, AVX2 {avx2}, AVX-512 {avx512}",
                    sm.simd_lanes
                );
            }
            let mut sorted: Vec<usize> = (0..sm.fields.len()).collect();
            sorted.sort_unstable_by_key(|&i| sm.fields[i].offset);
            let mut cursor = 0u32;
            let mut total_pad = 0u32;
            for &fi in &sorted {
                let f = &sm.fields[fi];
                let fmeta = index.type_meta(f.ty);
                if f.offset > cursor {
                    let pad = f.offset - cursor;
                    total_pad += pad;
                    let _ = writeln!(out, "  +{:<4}  ({pad} B padding)", cursor);
                }
                let fname = index.interner.resolve(f.name);
                let fty = index.format_type(None, f.ty);
                let packed = if f.is_packed { " @packed" } else { "" };
                let _ = writeln!(
                    out,
                    "  +{:<4}  {:<24} {:<20} ({} B, align {}){packed}",
                    f.offset, fname, fty, fmeta.size, fmeta.align
                );
                cursor = f.offset + fmeta.size;
            }
            if meta.size > cursor {
                let pad = meta.size - cursor;
                total_pad += pad;
                let _ = writeln!(out, "  +{:<4}  ({pad} B tail padding)", cursor);
            }
            let _ = writeln!(out, "  total padding: {total_pad} B");
        }
        TypeKind::Table(tm) => {
            let mut bytes_per_row = 0u32;
            for c in &tm.cols {
                bytes_per_row += c.elem_size;
            }
            let _ = writeln!(
                out,
                "  row: {}  |  columns: {}/64 bits  |  {} B/row  |  64 B SIMD-padded",
                index.format_type(None, tm.row_ty),
                tm.cols.len(),
                bytes_per_row
            );
            for (ci, col) in tm.cols.iter().enumerate() {
                let mut path_str = String::new();
                for (pi, &sym) in col.path.iter().enumerate() {
                    if pi > 0 {
                        path_str.push('.');
                    }
                    path_str.push_str(index.interner.resolve(sym));
                }
                let _ = writeln!(
                    out,
                    "  bit {:<2}  {:<28} {:<16} ({} B, row +{})",
                    ci,
                    path_str,
                    index.format_type(None, col.ty),
                    col.elem_size,
                    col.struct_offset
                );
            }
        }
        TypeKind::View(vm) => {
            let (read_mask, write_mask) = view_rw_masks(vm);
            let abi_bytes = 8 + vm.columns.len() * 8;
            let _ = writeln!(
                out,
                "  ABI: {{ count: u32, ptrs: [*void; {}] }} ({abi_bytes} B)  |  read=0x{read_mask:016x}  write=0x{write_mask:016x}",
                vm.columns.len()
            );
            for (ci, col) in vm.columns.iter().enumerate() {
                let mut path_str = String::new();
                for (pi, &sym) in col.path.iter().enumerate() {
                    if pi > 0 {
                        path_str.push('.');
                    }
                    path_str.push_str(index.interner.resolve(sym));
                }
                let mode = if col.is_mut { "mut" } else { "ref" };
                let _ = writeln!(
                    out,
                    "  col {:<2}  {mode} {:<24} {}",
                    ci,
                    path_str,
                    index.format_type(None, col.ty)
                );
            }
        }
        TypeKind::Enum(em) => {
            let _ = writeln!(
                out,
                "  repr: {}  |  variants: {}  |  payload_offset: {}",
                index.format_type(None, em.repr_ty),
                em.variants.len(),
                em.payload_offset
            );
            for v in &em.variants {
                let _ = writeln!(
                    out,
                    "  tag {:<4} {}",
                    v.tag,
                    index.interner.resolve(v.name)
                );
            }
        }
        TypeKind::Flags(fm) => {
            let _ = writeln!(
                out,
                "  repr: {}  |  bits: {}",
                index.format_type(None, fm.repr_ty),
                fm.variants.len()
            );
            for &(sym, val) in &fm.variants {
                let _ = writeln!(out, "  0x{val:<8x} {}", index.interner.resolve(sym));
            }
        }
        _ => {}
    }
    Ok(out)
}

pub struct InspectScratch {
    toks: Tokens,
    parser: ParserScratch,
    sema: SemaScratch,
    ast: AstArena,
    typed: TypedBody,
    lower: LowerScratch,
    opt: OptScratch,
    ra: RegAllocScratch,
    alloc: RegAllocation,
    frame: FramePlan,
    arm_emit: Arm64EmitScratch,
    x64_emit: X64EmitScratch,
    code: CodeBuf,
    ir: IrFunc,
    rodata: Vec<Vec<u8>>,
    extra_funcs: Vec<IrFunc>,
}

impl Default for InspectScratch {
    fn default() -> Self {
        Self {
            toks: Tokens::new(),
            parser: ParserScratch::default(),
            sema: SemaScratch::default(),
            ast: AstArena::new(),
            typed: TypedBody::new(),
            lower: LowerScratch::new(),
            opt: OptScratch::default(),
            ra: RegAllocScratch::default(),
            alloc: RegAllocation::default(),
            frame: FramePlan::default(),
            arm_emit: Arm64EmitScratch::default(),
            x64_emit: X64EmitScratch::default(),
            code: CodeBuf::new(),
            ir: IrFunc::new(),
            rodata: Vec::new(),
            extra_funcs: Vec::new(),
        }
    }
}

fn ensure_inline_callees(
    combined_src: &str,
    index: &ProgramIndex,
    fi: usize,
    call_targets: &[ResolvedCall],
    opts: CompileOptions,
    inline_irs: &mut Vec<Option<IrFunc>>,
    sc: &mut InspectScratch,
) {
    if !opts.opt.inline {
        return;
    }
    if inline_irs.len() < index.fns.len() {
        inline_irs.resize_with(index.fns.len(), || None);
    }
    let mut c_interner: Option<LocalInterner<'_>> = None;
    let mut c_diags = DiagBag::new();
    for rc in call_targets {
        let cfid = match *rc {
            ResolvedCall::DirectFn(f) | ResolvedCall::UfcsFn { fid: f, .. } => f,
            _ => continue,
        };
        let cfi = cfid.0 as usize;
        if cfi == fi || inline_irs[cfi].is_some() {
            continue;
        }
        let csig = match index.fns.get(cfi) {
            Some(s) if s.is_inline_always && !s.is_extern && s.gpu_stage.is_none() => s,
            _ => continue,
        };
        sc.ast.clear();
        sc.typed.clear();
        let ci = match &mut c_interner {
            Some(ci) => {
                ci.clear();
                ci
            }
            None => c_interner.insert(LocalInterner::new(&index.interner)),
        };
        c_diags.clear();
        let c_parsed = parse_body_with_scratch(
            combined_src,
            csig.body_span,
            &mut sc.toks,
            &mut sc.ast,
            &mut sc.parser,
            ci,
            &mut c_diags,
        );
        if c_diags.has_errors() {
            continue;
        }
        check_body_with_scratch(
            combined_src,
            index,
            &*ci,
            cfid,
            &sc.ast,
            c_parsed,
            &mut sc.sema,
            &mut sc.typed,
            &mut c_diags,
        );
        if c_diags.has_errors() {
            continue;
        }
        let mut c_ir = IrFunc::new();
        c_ir.record_meta = true;
        sc.lower.enable_avx2 = opts.use_avx2();
        sc.rodata.clear();
        sc.extra_funcs.clear();
        lower_fn_with_outlining(
            combined_src,
            index,
            &*ci,
            cfid,
            &sc.ast,
            c_parsed,
            &mut sc.typed,
            &mut sc.lower,
            opts.enable_profiling,
            opts.overflow_checks_enabled(),
            &mut sc.rodata,
            index.fns.len() as u32,
            &mut sc.extra_funcs,
            false,
            &mut c_ir,
        );
        run_ir_opts(&mut c_ir, &opts.opt, &mut sc.opt);
        inline_irs[cfi] = Some(c_ir);
    }
}

fn lower_and_alloc_typed_fn<I: SymInterner>(
    combined_src: &str,
    index: &ProgramIndex,
    interner: &I,
    fid: FnId,
    ast: &AstArena,
    parsed: ParsedBody,
    typed: &mut TypedBody,
    opts: CompileOptions,
    record_meta: bool,
    inline_irs: &mut Vec<Option<IrFunc>>,
    sc: &mut InspectScratch,
    diags: Option<&mut DiagBag>,
) -> TargetDesc {
    ensure_inline_callees(
        combined_src,
        index,
        fid.0 as usize,
        &typed.call_targets,
        opts,
        inline_irs,
        sc,
    );

    sc.ir.clear();
    sc.ir.record_meta = record_meta;
    sc.lower.enable_avx2 = opts.use_avx2();
    sc.rodata.clear();
    sc.extra_funcs.clear();
    lower_fn_with_outlining(
        combined_src,
        index,
        interner,
        fid,
        ast,
        parsed,
        typed,
        &mut sc.lower,
        opts.enable_profiling,
        opts.overflow_checks_enabled(),
        &mut sc.rodata,
        index.fns.len() as u32,
        &mut sc.extra_funcs,
        true,
        &mut sc.ir,
    );

    if opts.opt.inline {
        if let Some(d) = diags {
            crate::driver::inline_required(&mut sc.ir, inline_irs, index, &mut sc.opt, d);
        } else {
            pass_inline_with(&mut sc.ir, inline_irs, &mut sc.opt);
        }
    }
    run_ir_opts(&mut sc.ir, &opts.opt, &mut sc.opt);

    let target = TargetDesc::for_opts(opts);
    allocate_regs_with_loops(
        &sc.ir,
        &target,
        &opts.opt,
        sc.opt.loop_forest(),
        sc.opt.acyclic_rpo(),
        &mut sc.ra,
        &mut sc.alloc,
    );
    plan_frame_into(
        &sc.ir,
        &target,
        &sc.alloc,
        &opts.opt,
        sc.opt.loop_forest(),
        &mut sc.ra,
        &mut sc.frame,
    );
    target
}

fn emit_fn_code(
    target: &TargetDesc,
    opts: CompileOptions,
    enable_inspect: bool,
    sc: &mut InspectScratch,
) -> bool {
    sc.code.clear();
    if enable_inspect {
        sc.code.enable_inspect();
    } else {
        sc.code.disable_inspect();
    }
    let res = match opts.target {
        TargetArch::AArch64 => emit_arm64_with_mode(
            &sc.ir,
            target,
            &sc.alloc,
            &sc.frame,
            &opts.opt,
            true,
            sc.opt.use_counts(),
            &mut sc.arm_emit,
            &mut sc.code,
        ),
        TargetArch::X86_64 => emit_x64_with_mode(
            &sc.ir,
            target,
            &sc.alloc,
            &sc.frame,
            &opts.opt,
            true,
            sc.opt.use_counts(),
            &mut sc.x64_emit,
            &mut sc.code,
        ),
    };
    res.is_ok()
}

/// Qualifies `asm <target>.<name>` and `Owner.method` function names so
/// `kernel foo` and `asm arm64.foo` (or same-named methods on different types)
/// never collide in LSP assembly inspection or CodeLens lookups.
pub fn qualified_fn_name(index: &ProgramIndex, sig: &FnSig) -> String {
    let base = index.interner.resolve(sig.name);
    if let crate::ast::FnKind::Asm(target) = sig.kind {
        format!("{}.{}", target.as_str(), base)
    } else if let Some(owner) = sig.owner_type {
        if let Some(meta) = index.types.get(owner.0 as usize) {
            let owner_name = index.interner.resolve(meta.name);
            if !owner_name.is_empty() {
                return format!("{owner_name}.{base}");
            }
        }
        base.to_string()
    } else {
        base.to_string()
    }
}

/// For `asm <target>.<name>` functions, compiles/inspects using the function's
/// declared ISA target instead of the editor's active generic inspect target.
pub fn inspect_opts_for_kind(
    mut opts: CompileOptions,
    kind: crate::ast::FnKind,
) -> CompileOptions {
    match kind {
        crate::ast::FnKind::Normal | crate::ast::FnKind::Kernel => opts,
        crate::ast::FnKind::Asm(crate::ast::AsmTarget::Arm64) => {
            opts.target = TargetArch::AArch64;
            opts.target_simd_bytes = 16;
            opts
        }
        crate::ast::FnKind::Asm(crate::ast::AsmTarget::X64) => {
            opts.target = TargetArch::X86_64;
            opts.target_simd_bytes = 16;
            opts
        }
        crate::ast::FnKind::Asm(crate::ast::AsmTarget::Avx2) => {
            opts.target = TargetArch::X86_64;
            opts.target_simd_bytes = 32;
            opts
        }
    }
}

pub fn inspect_typed_fn<I: SymInterner>(
    combined_src: &str,
    index: &ProgramIndex,
    interner: &I,
    fid: FnId,
    ast: &AstArena,
    parsed: ParsedBody,
    typed: &mut TypedBody,
    opts: CompileOptions,
    inline_irs: &mut Vec<Option<IrFunc>>,
    sc: &mut InspectScratch,
) -> Option<FnLoweringReport> {
    let sig = index.fns.get(fid.0 as usize)?;
    if sig.is_extern || sig.gpu_stage.is_some() || sig.body_span.start == sig.body_span.end {
        return None;
    }

    let opts = inspect_opts_for_kind(opts, sig.kind);
    let target = lower_and_alloc_typed_fn(
        combined_src,
        index,
        interner,
        fid,
        ast,
        parsed,
        typed,
        opts,
        true,
        inline_irs,
        sc,
        None,
    );
    if !emit_fn_code(&target, opts, true, sc) {
        return None;
    }

    let fname = qualified_fn_name(index, sig);
    let mut rep = build_fn_report(
        fname,
        fid.0,
        sig.header_span,
        &sc.ir,
        &target,
        &sc.alloc,
        &sc.frame,
        &mut sc.code,
    );
    rep.elisions = collect_elision_summary(index, ast, typed);
    resolve_report_fn_refs(std::slice::from_mut(&mut rep), index);
    Some(rep)
}

pub fn check_typed_fn_contracts<I: SymInterner>(
    combined_src: &str,
    index: &ProgramIndex,
    interner: &I,
    fid: FnId,
    ast: &AstArena,
    parsed: ParsedBody,
    typed: &mut TypedBody,
    opts: CompileOptions,
    inline_irs: &mut Vec<Option<IrFunc>>,
    sc: &mut InspectScratch,
    diags: &mut DiagBag,
) {
    let Some(sig) = index.fns.get(fid.0 as usize) else {
        return;
    };
    let check_loops = !ast.loop_requirements.is_empty();
    if (!sig.contracts.needs_inspect() && !check_loops)
        || sig.is_extern
        || sig.gpu_stage.is_some()
        || sig.body_span.start == sig.body_span.end
    {
        return;
    }

    let opts = inspect_opts_for_kind(opts, sig.kind);
    let target = lower_and_alloc_typed_fn(
        combined_src,
        index,
        interner,
        fid,
        ast,
        parsed,
        typed,
        opts,
        sig.contracts.needs_meta() || check_loops,
        inline_irs,
        sc,
        Some(diags),
    );

    if check_loops {
        check_loop_contracts(ast, &sc.ir, &sc.alloc, diags);
    }

    let code_bytes = if sig.contracts.max_bytes.is_some() {
        if !emit_fn_code(&target, opts, false, sc) {
            return;
        }
        sc.code.len() as u32
    } else {
        0
    };

    check_codegen_contracts_fast(
        sig,
        index.interner.resolve(sig.name),
        &sc.ir,
        &sc.alloc,
        code_bytes,
        diags,
    );
    check_kernel_ir_contracts(sig, index.interner.resolve(sig.name), &sc.ir, diags);
}

pub(crate) fn profile_label(opts: CompileOptions) -> &'static str {
    match (opts.profile, opts.overflow_checks_enabled()) {
        (CompileProfile::Sandbox, _) => "sandbox",
        (CompileProfile::Native, true) => "native debug",
        (CompileProfile::Native, false) => "native release",
    }
}

pub fn format_hover_fn_budget(r: &FnLoweringReport, opts: CompileOptions) -> String {
    let mut out = String::new();
    let total = r.total_insns();
    let cache_lines = (r.code_bytes as f64) / 64.0;
    let _ = writeln!(
        out,
        "\n---\n**Codegen** (`{}`, `{}`)\n```text",
        target_label(opts.target, opts.target_simd_bytes),
        profile_label(opts)
    );
    let _ = write!(
        out,
        "Code:   {} B ({:.1} cache lines)  |  {} insns (",
        r.code_bytes, cache_lines, total
    );
    write_isa_counts(&mut out, r, false);
    out.push_str(")\n");
    let _ = write!(
        out,
        "Regs:   GPR {}/{}  |  VEC {}/{}  |  Stack: {} B",
        r.peak_gp, r.avail_gp, r.peak_fp, r.avail_fp, r.stack_bytes
    );
    write_spills_summary(&mut out, r, "Spills", 6);
    out.push('\n');
    let _ = writeln!(
        out,
        "Safety: {} bounds  |  {} overflow  |  {} set  |  {} drop  |  {} tail",
        r.origin_counts[OriginTag::BoundsCheck.idx()],
        r.origin_counts[OriginTag::OverflowTrap.idx()],
        r.origin_counts[OriginTag::SetMarshal.idx()],
        r.origin_counts[OriginTag::DropCleanup.idx()]
            + r.origin_counts[OriginTag::DropFlag.idx()],
        r.origin_counts[OriginTag::SimdTail.idx()],
    );
    out.push_str("```");
    out
}

pub fn format_hover_simd_loop(
    r: &FnLoweringReport,
    loop_span: Span,
    is_par: bool,
    is_stream: bool,
    simd_width: u8,
    simd_unroll: u8,
    opts: CompileOptions,
) -> String {
    let mut isa_counts = [0u32; IsaClass::COUNT];
    let mut origin_counts = [0u32; OriginTag::COUNT];
    let mut peak_gp = 0u8;
    let mut peak_fp = 0u8;
    let mut total_bytes = 0u32;
    let mut matched: Vec<&ReportInsn> = Vec::new();
    for insn in &r.insns {
        if insn.span.file == loop_span.file
            && insn.span.start >= loop_span.start
            && insn.span.end <= loop_span.end
        {
            matched.push(insn);
            if insn.isa_class != IsaClass::Label {
                isa_counts[insn.isa_class.idx()] += 1;
                origin_counts[insn.origin.idx()] += 1;
                total_bytes += insn.byte_len as u32;
                let gp = insn.live_gp.count_ones() as u8;
                let fp = insn.live_fp.count_ones() as u8;
                if gp > peak_gp {
                    peak_gp = gp;
                }
                if fp > peak_fp {
                    peak_fp = fp;
                }
            }
        }
    }
    let total_insns: u32 = isa_counts.iter().sum();
    let vec_insns = isa_counts[IsaClass::Sse.idx()]
        + isa_counts[IsaClass::Avx2.idx()]
        + isa_counts[IsaClass::Avx512.idx()]
        + isa_counts[IsaClass::NeonVec.idx()];
    let spills = origin_counts[OriginTag::SpillStore.idx()]
        + origin_counts[OriginTag::SpillReload.idx()];
    let bounds = origin_counts[OriginTag::BoundsCheck.idx()];
    let overflow = origin_counts[OriginTag::OverflowTrap.idx()];
    let tail = origin_counts[OriginTag::SimdTail.idx()];

    let kind = if is_par { "par simd loop" } else { "simd loop" };
    let unroll = if simd_unroll > 0 { simd_unroll } else { 1 };
    let lanes = if simd_width > 0 {
        format!("@lanes({simd_width})")
    } else {
        format!("{} B vec", opts.target_simd_bytes)
    };
    let stores = if is_stream { "non-temporal (@stream)" } else { "cached" };

    let mut out = String::new();
    let _ = writeln!(
        out,
        "**`{kind}`** (`{}`, `{}`)\n```text",
        target_label(opts.target, opts.target_simd_bytes),
        profile_label(opts)
    );
    let _ = writeln!(
        out,
        "Shape:   {lanes}  |  @unroll({unroll})  |  {total_insns} insns ({vec_insns} vec, {total_bytes} B)"
    );
    let _ = writeln!(
        out,
        "Regs:    VEC {peak_fp}/{} peak  |  GPR {peak_gp}/{}  |  Spills: {spills} ops",
        r.avail_fp, r.avail_gp
    );
    let _ = writeln!(
        out,
        "Checks:  {bounds} bounds  |  {overflow} overflow  |  Tail: {tail} insns  |  Stores: {stores}"
    );
    out.push_str("```");

    if !matched.is_empty() {
        out.push_str("\n```asm\n");
        let mut shown = 0usize;
        for insn in &matched {
            if insn.isa_class == IsaClass::Label {
                continue;
            }
            let badge = origin_badge(insn.origin, insn.spill_slot, &r.spilled_vars);
            if badge.is_empty() {
                let _ = writeln!(out, "{:04x}  {}", insn.byte_off, insn.text);
            } else {
                let _ = writeln!(out, "{:04x}  {:<36} ; [{badge}]", insn.byte_off, insn.text);
            }
            shown += 1;
            if shown >= 14 {
                if total_insns as usize > shown {
                    let _ = writeln!(out, "... ({} more insns)", total_insns as usize - shown);
                }
                break;
            }
        }
        out.push_str("```");
    }
    out
}

pub fn format_hover_call_site(
    r: &FnLoweringReport,
    call_span: Span,
    callee_sig: &FnSig,
) -> Option<String> {
    let mut total = 0u32;
    let mut vec = 0u32;
    let mut spills = 0u32;
    let mut set_ops = 0u32;
    let mut call_live_gp = 0u8;
    let mut call_live_fp = 0u8;
    let mut saw_call = false;
    for insn in &r.insns {
        if insn.isa_class == IsaClass::Label {
            continue;
        }
        if insn.span.file == call_span.file
            && insn.span.start >= call_span.start
            && insn.span.end <= call_span.end
        {
            total += 1;
            if matches!(
                insn.isa_class,
                IsaClass::Sse | IsaClass::Avx2 | IsaClass::Avx512 | IsaClass::NeonVec
            ) {
                vec += 1;
            }
            if matches!(insn.origin, OriginTag::SpillStore | OriginTag::SpillReload) {
                spills += 1;
            }
            if insn.origin == OriginTag::SetMarshal {
                set_ops += 1;
            }
            if insn.isa_class == IsaClass::Call {
                saw_call = true;
                call_live_gp = insn.live_gp.count_ones() as u8;
                call_live_fp = insn.live_fp.count_ones() as u8;
            }
        }
    }
    if total == 0 && !callee_sig.is_inline_always && callee_sig.set_fields.is_empty() {
        return None;
    }
    let mut out = String::from("\n---\n**Call site**");
    if callee_sig.is_inline_always {
        let _ = write!(
            out,
            " · Mandatory `@inline` (+{total} insns, {vec} vec, {spills} spill ops)"
        );
    } else if !callee_sig.set_fields.is_empty() {
        let _ = write!(
            out,
            " · `set` builder ({} fields, {set_ops} marshal insns, {total} total insns)",
            callee_sig.set_fields.len()
        );
    } else if saw_call {
        let _ = write!(
            out,
            " · Direct `call` (live at site: {call_live_gp} GPR, {call_live_fp} VEC, {spills} spill ops)"
        );
    } else {
        let _ = write!(out, " · {total} insns ({vec} vec, {spills} spill ops)");
    }
    Some(out)
}

pub fn format_hover_local_reg(r: &FnLoweringReport, local_name: &str) -> Option<String> {
    let mut slot_found: Option<u16> = None;
    for (slot, vname) in &r.spilled_vars {
        if vname == local_name {
            slot_found = Some(*slot);
            break;
        }
    }
    let slot = slot_found?;
    let mut ops = 0u32;
    for insn in &r.insns {
        if matches!(insn.origin, OriginTag::SpillStore | OriginTag::SpillReload)
            && insn.spill_slot == slot
        {
            ops += 1;
        }
    }
    Some(format!(
        "\n*Spilled: stack slot #{slot} ({ops} spill/reload ops)*"
    ))
}

pub fn format_hover_expr_insns(r: &FnLoweringReport, expr_span: Span) -> Option<String> {
    let mut matched: Vec<&ReportInsn> = Vec::new();
    for insn in &r.insns {
        if insn.isa_class == IsaClass::Label {
            continue;
        }
        if insn.span.file == expr_span.file
            && insn.span.start >= expr_span.start
            && insn.span.end <= expr_span.end
        {
            matched.push(insn);
        }
    }
    if matched.is_empty() || matched.len() > 10 {
        return None;
    }
    let mut out = String::from("\n```asm\n");
    for insn in matched {
        let badge = origin_badge(insn.origin, insn.spill_slot, &r.spilled_vars);
        if badge.is_empty() {
            let _ = writeln!(out, "{:04x}  {}", insn.byte_off, insn.text);
        } else {
            let _ = writeln!(out, "{:04x}  {:<36} ; [{badge}]", insn.byte_off, insn.text);
        }
    }
    out.push_str("```");
    Some(out)
}

/// Check `@requires(...)` contracts on loops directly against live IR and register allocation.
pub fn check_loop_contracts(
    ast: &AstArena,
    func: &IrFunc,
    alloc: &RegAllocation,
    diags: &mut DiagBag,
) {
    use crate::ast::{LOOP_REQ_NO_CALLS, LOOP_REQ_NO_CHECKS, LOOP_REQ_NO_SPILLS};
    if ast.loop_requirements.is_empty() || func.inst_meta.is_empty() {
        return;
    }
    let mut reported = vec![0u8; ast.loop_requirements.len()];
    for b in &func.blocks {
        for ii in b.insts_range() {
            let inst = func.insts[ii];
            if inst.is_nop() {
                continue;
            }
            let Some(&(span, orig)) = func.inst_meta.get(ii) else {
                continue;
            };
            let is_call = matches!(
                inst.op,
                Op::Call { .. } | Op::CallRuntime { .. } | Op::CallIndirect { .. }
            );
            let is_check = matches!(orig, OriginTag::BoundsCheck | OriginTag::OverflowTrap);
            let mut has_spill = inst.dst != crate::ir::ValueId::NONE
                && matches!(alloc.loc(inst.dst), Loc::Spill(_));
            if !has_spill && alloc.num_spills > 0 {
                func.for_each_inst_use(inst, |u| {
                    if matches!(alloc.loc(u), Loc::Spill(_)) {
                        has_spill = true;
                    }
                });
            }
            if !is_call && !is_check && !has_spill {
                continue;
            }
            for (ri, &(sid, req_mask)) in ast.loop_requirements.iter().enumerate() {
                let pending = req_mask & !reported[ri];
                if pending == 0 {
                    continue;
                }
                let lspan = ast.stmt(sid).span;
                if span.file != lspan.file || span.start < lspan.start || span.start >= lspan.end {
                    continue;
                }
                if (pending & LOOP_REQ_NO_CALLS) != 0 && is_call {
                    reported[ri] |= LOOP_REQ_NO_CALLS;
                    diags.error(
                        span,
                        "codegen.contract",
                        "loop `@requires(no_calls)` violated: call survived lowering",
                    );
                }
                if (pending & LOOP_REQ_NO_CHECKS) != 0 && is_check {
                    reported[ri] |= LOOP_REQ_NO_CHECKS;
                    diags.error(
                        span,
                        "codegen.contract",
                        "loop `@requires(no_checks)` violated: runtime check survived lowering",
                    );
                }
                if (pending & LOOP_REQ_NO_SPILLS) != 0 && has_spill {
                    reported[ri] |= LOOP_REQ_NO_SPILLS;
                    diags.error(
                        span,
                        "codegen.contract",
                        "loop `@requires(no_spills)` violated: register spill in loop",
                    );
                }
            }
        }
    }
}

fn has_calls(func: &IrFunc) -> bool {
    func.blocks.iter().any(|b| {
        matches!(b.term, crate::ir::Term::TailCall { .. })
            || func.insts[b.insts_range()].iter().any(|i| {
                matches!(
                    i.op,
                    crate::ir::Op::Call { .. }
                        | crate::ir::Op::CallRuntime { .. }
                        | crate::ir::Op::CallIndirect { .. }
                )
            })
    })
}

struct ContractCheckInput<'a> {
    has_calls: bool,
    num_spills: u16,
    spill_insns: Option<u32>,
    spill_names: &'a str,
    bounds_checks: u32,
    overflow_traps: u32,
    simd_tail: u32,
    code_bytes: u32,
    peak_gp: u32,
    peak_fp: u32,
    unit: &'static str,
}

fn peak_live_regs(alloc: &RegAllocation) -> (u32, u32) {
    // Pack each event as (pos << 1 | is_end, (is_fp << 5) | reg_idx) so starts
    // at `pos` sort before ends at `pos`, matching inclusive [start, end] liveness.
    let mut events: Vec<(u64, u8)> = Vec::new();
    for iv in &alloc.intervals {
        if let Loc::Reg(preg) = alloc.loc(iv.val) {
            if iv.start <= iv.end {
                let tag = (u8::from(matches!(iv.cls, RegClass::Fp)) << 5) | (preg.0 & 31);
                events.push(((iv.start as u64) << 1, tag));
                events.push((((iv.end as u64) << 1) | 1, tag));
            }
        }
    }
    if events.is_empty() {
        return (0, 0);
    }
    events.sort_unstable_by_key(|&(k, _)| k);
    let mut gp_cnt = [0u32; 32];
    let mut fp_cnt = [0u32; 32];
    let (mut live_gp, mut peak_gp) = (0u32, 0u32);
    let (mut live_fp, mut peak_fp) = (0u32, 0u32);
    for (k, tag) in events {
        let is_end = (k & 1) != 0;
        let is_fp = (tag >> 5) != 0;
        let r = (tag & 31) as usize;
        if is_fp {
            if !is_end {
                if fp_cnt[r] == 0 {
                    live_fp += 1;
                    if live_fp > peak_fp {
                        peak_fp = live_fp;
                    }
                }
                fp_cnt[r] += 1;
            } else {
                fp_cnt[r] -= 1;
                if fp_cnt[r] == 0 {
                    live_fp -= 1;
                }
            }
        } else if !is_end {
            if gp_cnt[r] == 0 {
                live_gp += 1;
                if live_gp > peak_gp {
                    peak_gp = live_gp;
                }
            }
            gp_cnt[r] += 1;
        } else {
            gp_cnt[r] -= 1;
            if gp_cnt[r] == 0 {
                live_gp -= 1;
            }
        }
    }
    (peak_gp, peak_fp)
}

fn check_codegen_contracts_common(
    sig: &FnSig,
    fn_name: &str,
    m: &ContractCheckInput<'_>,
    diags: &mut DiagBag,
) {
    let c = sig.contracts;
    if c.assert_no_calls && m.has_calls {
        diags.error(
            sig.header_span,
            "codegen.contract",
            format!("`@requires(no_calls)` violated in `{fn_name}`: call survived lowering"),
        );
    }
    if c.assert_no_spills && m.num_spills > 0 {
        let plural = if m.num_spills == 1 { "" } else { "s" };
        let detail = if let Some(ops) = m.spill_insns {
            format!("{ops} ops: {}", m.spill_names)
        } else {
            m.spill_names.to_string()
        };
        diags.error(
            sig.header_span,
            "codegen.contract",
            format!(
                "`@requires(no_spills)` violated in `{fn_name}`: {} register spill slot{plural} ({detail})",
                m.num_spills,
            ),
        );
    }
    if c.assert_no_checks && (m.bounds_checks > 0 || m.overflow_traps > 0) {
        diags.error(
            sig.header_span,
            "codegen.contract",
            format!(
                "`@requires(no_checks)` violated in `{fn_name}`: {} bounds check {}, {} overflow trap {} survived",
                m.bounds_checks, m.unit, m.overflow_traps, m.unit
            ),
        );
    }
    if c.assert_no_tail && m.simd_tail > 0 {
        diags.error(
            sig.header_span,
            "codegen.contract",
            format!(
                "`@requires(no_tail)` violated in `{fn_name}`: scalar SIMD tail emitted ({} {})",
                m.simd_tail, m.unit
            ),
        );
    }
    if let Some(limit) = c.max_bytes {
        if m.code_bytes > limit {
            diags.error(
                sig.header_span,
                "codegen.contract",
                format!(
                    "`@requires(max_bytes({limit}))` violated in `{fn_name}`: emitted {} bytes",
                    m.code_bytes
                ),
            );
        }
    }
    if let Some(limit) = c.max_live_gp {
        if m.peak_gp > limit {
            diags.error(
                sig.header_span,
                "codegen.contract",
                format!(
                    "`@requires(max_live_gp({limit}))` violated in `{fn_name}`: peak {} live GP registers",
                    m.peak_gp
                ),
            );
        }
    }
    if let Some(limit) = c.max_live_vec {
        if m.peak_fp > limit {
            diags.error(
                sig.header_span,
                "codegen.contract",
                format!(
                    "`@requires(max_live_vec({limit}))` violated in `{fn_name}`: peak {} live vector/FP registers",
                    m.peak_fp
                ),
            );
        }
    }
}

pub fn check_codegen_contracts_fast(
    sig: &FnSig,
    fn_name: &str,
    func: &IrFunc,
    alloc: &RegAllocation,
    code_bytes: u32,
    diags: &mut DiagBag,
) {
    let c = sig.contracts;
    let mut spill_names = String::new();
    if c.assert_no_spills && alloc.num_spills > 0 {
        let mut seen = vec![false; alloc.num_spills as usize];
        let mut count = 0usize;
        for iv in &alloc.intervals {
            if let Loc::Spill(slot) = alloc.loc(iv.val) {
                let si = slot as usize;
                if si < seen.len() && !seen[si] {
                    seen[si] = true;
                    if count < 6 {
                        if count > 0 {
                            spill_names.push_str(", ");
                        }
                        match func.val_name(iv.val) {
                            Some(s) => spill_names.push_str(s),
                            None => {
                                let _ = write!(spill_names, "v{}", iv.val.0);
                            }
                        }
                    }
                    count += 1;
                }
            }
        }
    }
    let mut bounds_checks = 0u32;
    let mut overflow_traps = 0u32;
    let mut simd_tail = 0u32;
    if (c.assert_no_checks || c.assert_no_tail) && !func.inst_meta.is_empty() {
        for (ii, inst) in func.insts.iter().enumerate() {
            if inst.is_nop() {
                continue;
            }
            if let Some(&(_, orig)) = func.inst_meta.get(ii) {
                match orig {
                    OriginTag::BoundsCheck => bounds_checks += 1,
                    OriginTag::OverflowTrap => overflow_traps += 1,
                    OriginTag::SimdTail => simd_tail += 1,
                    _ => {}
                }
            }
        }
    }
    let (peak_gp, peak_fp) = if c.max_live_gp.is_some() || c.max_live_vec.is_some() {
        peak_live_regs(alloc)
    } else {
        (0, 0)
    };
    let input = ContractCheckInput {
        has_calls: c.assert_no_calls && has_calls(func),
        num_spills: alloc.num_spills,
        spill_insns: None,
        spill_names: &spill_names,
        bounds_checks,
        overflow_traps,
        simd_tail,
        code_bytes,
        peak_gp,
        peak_fp,
        unit: "ops",
    };
    check_codegen_contracts_common(sig, fn_name, &input, diags);
}

pub fn check_codegen_contracts(sig: &FnSig, r: &FnLoweringReport, diags: &mut DiagBag) {
    let mut spill_names = String::new();
    if sig.contracts.assert_no_spills && r.num_spills > 0 {
        for (i, (_, vname)) in r.spilled_vars.iter().take(6).enumerate() {
            if i > 0 {
                spill_names.push_str(", ");
            }
            spill_names.push_str(vname);
        }
    }
    let input = ContractCheckInput {
        has_calls: r.has_calls,
        num_spills: r.num_spills,
        spill_insns: Some(r.spill_insns()),
        spill_names: &spill_names,
        bounds_checks: r.origin_counts[OriginTag::BoundsCheck.idx()],
        overflow_traps: r.origin_counts[OriginTag::OverflowTrap.idx()],
        simd_tail: r.origin_counts[OriginTag::SimdTail.idx()],
        code_bytes: r.code_bytes,
        peak_gp: r.peak_gp as u32,
        peak_fp: r.peak_fp as u32,
        unit: "insns",
    };
    check_codegen_contracts_common(sig, &r.name, &input, diags);
}

/// Checks OS/kernel IR contracts (`@requires(no_traps)`, `no_float`, and `no_simd`).
pub fn check_kernel_ir_contracts(
    sig: &FnSig,
    fn_name: &str,
    func: &IrFunc,
    diags: &mut DiagBag,
) {
    let check_traps = sig.contracts.assert_no_traps;
    let check_no_float = (sig.forbids & crate::config::CAP_NO_FLOAT) != 0;
    let check_no_simd = (sig.forbids & crate::config::CAP_NO_SIMD) != 0;
    if !check_traps && !check_no_float && !check_no_simd {
        return;
    }
    let mut trap_count = 0u32;
    let mut float_count = 0u32;
    let mut simd_count = 0u32;
    for b in &func.blocks {
        for &inst in &func.insts[b.insts_range()] {
            if inst.is_nop() {
                continue;
            }
            if check_traps {
                let is_trap = matches!(
                    inst.op,
                    Op::Trap
                        | Op::TrapBounds { .. }
                        | Op::SAddTrap(..)
                        | Op::UAddTrap(..)
                        | Op::SSubTrap(..)
                        | Op::USubTrap(..)
                        | Op::SMulTrap(..)
                        | Op::UMulTrap(..)
                        | Op::SDiv(..)
                        | Op::UDiv(..)
                        | Op::SRem(..)
                        | Op::URem(..)
                ) || matches!(
                    inst.op,
                    Op::CallRuntime {
                        func: crate::runtime::RuntimeFn::TrapBounds
                            | crate::runtime::RuntimeFn::TrapBoundsAt
                            | crate::runtime::RuntimeFn::TrapBoundsLoc
                            | crate::runtime::RuntimeFn::TrapContractLoc
                            | crate::runtime::RuntimeFn::TrapOverflow
                            | crate::runtime::RuntimeFn::TrapDivZero
                            | crate::runtime::RuntimeFn::TrapUtf8
                            | crate::runtime::RuntimeFn::TrapUtf8Loc
                            | crate::runtime::RuntimeFn::AssertFailBool
                            | crate::runtime::RuntimeFn::AssertFailCmp,
                        ..
                    }
                );
                if is_trap {
                    trap_count += 1;
                }
            }
            if check_no_float {
                let is_float = inst.ty.is_float()
                    || matches!(
                        inst.op,
                        Op::ConstFloat(_)
                            | Op::FAdd(..)
                            | Op::FSub(..)
                            | Op::FMul(..)
                            | Op::FDiv(..)
                            | Op::FNeg(_)
                            | Op::FAbs(_)
                            | Op::FMin(..)
                            | Op::FMax(..)
                            | Op::FSqrt(_)
                            | Op::FFloor(_)
                            | Op::FCeil(_)
                            | Op::FRound(_)
                            | Op::FTrunc(_)
                            | Op::FFma(..)
                            | Op::FCmp(..)
                            | Op::IntToFloat { .. }
                            | Op::FloatToInt { .. }
                            | Op::FloatCast(_)
                    )
                    || matches!(inst.op, Op::AsmOp { op, .. } if {
                        use crate::asm_verify::AsmTy as AT;
                        let m = op.meta();
                        matches!(m.ret, AT::F32 | AT::F64 | AT::F32x4 | AT::F64x2 | AT::F32x8 | AT::F64x4)
                            || m.params.iter().any(|&(_, pt)| {
                                matches!(pt, AT::F32 | AT::F64 | AT::F32x4 | AT::F64x2 | AT::F32x8 | AT::F64x4)
                            })
                    });
                if is_float {
                    float_count += 1;
                }
            }
            if check_no_simd {
                let is_simd = matches!(inst.ty, crate::ir::IrType::V128(_) | crate::ir::IrType::V256(_))
                    || matches!(
                        inst.op,
                        Op::VLoad { .. }
                            | Op::VStore { .. }
                            | Op::VStreamStore { .. }
                            | Op::VLoadExtend { .. }
                            | Op::VTruncStore { .. }
                            | Op::VMoveMask(_)
                            | Op::VPermuteU8 { .. }
                            | Op::VSplat(_)
                            | Op::VAdd(..)
                            | Op::VSub(..)
                            | Op::VMul(..)
                            | Op::VDiv(..)
                            | Op::VSelect { .. }
                            | Op::VCmp(..)
                            | Op::VFma(..)
                            | Op::VReduce { .. }
                    )
                    || matches!(
                        inst.op,
                        Op::AsmOp { op, .. } if matches!(op.meta().ns, "sse" | "avx2" | "neon")
                    );
                if is_simd {
                    simd_count += 1;
                }
            }
        }
    }
    if trap_count > 0 {
        diags.error(
            sig.header_span,
            "codegen.contract",
            format!(
                "`@requires(no_traps)` violated in `{fn_name}`: {trap_count} trapping op(s) survived optimization"
            ),
        );
    }
    if float_count > 0 {
        diags.error(
            sig.header_span,
            "ffi.cap.mask",
            format!(
                "`no_float` violated in `{fn_name}`: {float_count} floating-point op(s) emitted"
            ),
        );
    }
    if simd_count > 0 {
        diags.error(
            sig.header_span,
            "ffi.cap.mask",
            format!(
                "`no_simd` violated in `{fn_name}`: {simd_count} SIMD/vector op(s) emitted"
            ),
        );
    }
}

#[derive(Clone, Debug)]
pub struct BenchBaselineRow {
    pub name: String,
    pub ns_per_iter: f64,
    pub cyc_per_iter: f64,
    pub num_spills: u16,
    pub code_bytes: u32,
}

pub fn serialize_bench_baseline(rows: &[BenchBaselineRow]) -> String {
    let mut out = String::from("# name\tns_per_iter\tcyc_per_iter\tnum_spills\tcode_bytes\n");
    for r in rows {
        let _ = writeln!(
            out,
            "{}\t{:.3}\t{:.3}\t{}\t{}",
            r.name, r.ns_per_iter, r.cyc_per_iter, r.num_spills, r.code_bytes
        );
    }
    out
}

pub fn parse_bench_baseline(text: &str) -> Result<Vec<BenchBaselineRow>, String> {
    let mut rows = Vec::new();
    for (ln, line) in text.lines().enumerate() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = trimmed.split('\t').collect();
        if parts.len() != 5 {
            return Err(format!("baseline line {}: expected 5 tab-separated columns", ln + 1));
        }
        let ns_per_iter = parts[1]
            .parse::<f64>()
            .map_err(|_| format!("baseline line {}: invalid ns_per_iter", ln + 1))?;
        let cyc_per_iter = parts[2]
            .parse::<f64>()
            .map_err(|_| format!("baseline line {}: invalid cyc_per_iter", ln + 1))?;
        let num_spills = parts[3]
            .parse::<u16>()
            .map_err(|_| format!("baseline line {}: invalid num_spills", ln + 1))?;
        let code_bytes = parts[4]
            .parse::<u32>()
            .map_err(|_| format!("baseline line {}: invalid code_bytes", ln + 1))?;
        rows.push(BenchBaselineRow {
            name: parts[0].to_string(),
            ns_per_iter,
            cyc_per_iter,
            num_spills,
            code_bytes,
        });
    }
    Ok(rows)
}

/// Formats a side-by-side comparison of current benchmark rows against `baseline`.
/// Returns `(formatted_table, has_regression)` where `has_regression` is true if any
/// benchmark regressed in `ns_per_iter` by more than `threshold_pct`% or increased spills.
pub fn format_bench_compare(
    current: &[BenchBaselineRow],
    baseline: &[BenchBaselineRow],
    threshold_pct: f64,
) -> (String, bool) {
    let mut out = String::new();
    let mut has_reg = false;
    let _ = writeln!(
        out,
        "\n  comparison vs baseline (regression threshold: +{threshold_pct:.1}%):"
    );
    for cur in current {
        if let Some(base) = baseline.iter().find(|b| b.name == cur.name) {
            let pct = if base.ns_per_iter > 0.0 {
                ((cur.ns_per_iter - base.ns_per_iter) / base.ns_per_iter) * 100.0
            } else {
                0.0
            };
            let spill_reg = cur.num_spills > base.num_spills;
            let time_reg = pct > threshold_pct;
            if spill_reg || time_reg {
                has_reg = true;
            }
            let status = if spill_reg {
                "REGRESSION (spills)"
            } else if time_reg {
                "REGRESSION"
            } else if pct < -threshold_pct {
                "faster"
            } else {
                "same"
            };
            let byte_delta = (cur.code_bytes as i64) - (base.code_bytes as i64);
            let _ = writeln!(
                out,
                "  {:<30} {:>8.1} -> {:>8.1} ns ({:>+6.1}%)  |  spills {}->{}  |  bytes {:+}  [{}]",
                cur.name,
                base.ns_per_iter,
                cur.ns_per_iter,
                pct,
                base.num_spills,
                cur.num_spills,
                byte_delta,
                status
            );
        } else {
            let _ = writeln!(
                out,
                "  {:<30} (new) {:>8.1} ns  |  spills {}  |  {} B",
                cur.name, cur.ns_per_iter, cur.num_spills, cur.code_bytes
            );
        }
    }
    (out, has_reg)
}
