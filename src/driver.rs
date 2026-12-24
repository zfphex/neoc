//! Driver: parallel byte-range Pass 1 + lock-free multi-threaded Pass 1.5
//! with L1-hot reusable `WorkerScratch` arenas and `LocalInterner` overlays.

use crate::aarch64::{Arm64EmitScratch, Arm64Enc, Gpr as ArmGpr, emit_arm64_with_mode};
use crate::ast::{AstArena, TopItem, remap_top_item};
use crate::config::{CompileOptions, TargetArch};
use crate::diag::render_diagnostics;
use crate::ir::{IrFunc, VerifyScratch, verify_ir_with};
use crate::lexer::{Tokens, split_top_level_chunks};
use crate::link::{
    CodeBuf, LineEntry, LinkedProgram, RelocKind, WORKER_THUNK_TAG, WorkerCodeChunk,
    jit::JitMemory, link_functions_full, link_worker_chunks,
};
use crate::lower::lower_fn_with_outlining;
use crate::lower::LowerScratch;
use crate::opt::{OptScratch, pass_inline, run_ir_opts};
use crate::parser::{ParserScratch, parse_body_with_scratch, scan_top_level};
use crate::regalloc::{
    FramePlan, RegAllocScratch, RegAllocation, TargetDesc, allocate_regs, plan_frame_into,
};
use crate::sema::{
    FnId, ProgramIndex, SemaScratch, TypedBody, check_body_with_scratch, collect_used_fns,
    collect_used_fns_atomic, emit_unused_fn_warnings,
};
use crate::span::{DiagBag, FileId, Interner, LocalInterner, SourceMap, Span};
use crate::x86_64::{Gpr as X64Gpr, X64Enc, emit_x64_with_mode};
use std::time::{Duration, Instant};

#[inline]
fn asm_target_matches_opts(kind: crate::ast::FnKind, opts: CompileOptions) -> bool {
    match kind {
        crate::ast::FnKind::Normal | crate::ast::FnKind::Kernel => true,
        crate::ast::FnKind::Asm(crate::ast::AsmTarget::Arm64) => opts.target == TargetArch::AArch64,
        crate::ast::FnKind::Asm(crate::ast::AsmTarget::X64) => opts.target == TargetArch::X86_64,
        crate::ast::FnKind::Asm(crate::ast::AsmTarget::Avx2) => {
            opts.target == TargetArch::X86_64 && opts.use_avx2()
        }
    }
}

pub(crate) fn inline_required(
    ir: &mut IrFunc,
    callees: &[Option<IrFunc>],
    index: &ProgramIndex,
    diags: &mut DiagBag,
) {
    if callees.is_empty() {
        return;
    }
    pass_inline(ir, callees);
    for block in &ir.blocks {
        for i in block.insts_range() {
            let crate::ir::Op::Call { target_fn, .. } = ir.insts[i].op else {
                continue;
            };
            let Some(sig) = index.fns.get(target_fn as usize) else {
                continue;
            };
            if sig.is_inline_always {
                let span = ir.inst_meta.get(i).map_or(sig.header_span, |m| m.0);
                diags.error(
                    span,
                    "codegen.inline",
                    format!(
                        "cannot satisfy mandatory `@inline` for `{}`",
                        index.interner.resolve(sig.name)
                    ),
                );
                return;
            }
        }
    }
}

/// Precompiles `@inline` functions to optimized IR for mandatory inlining.
fn precompile_inline_irs(
    index: &ProgramIndex,
    file_srcs: &[&str],
    opts: CompileOptions,
    rodata: &mut Vec<Vec<u8>>,
    allow_rodata: bool,
) -> Vec<Option<IrFunc>> {
    if !opts.opt.inline {
        return Vec::new();
    }
    let inline_fns: Vec<usize> = (0..index.fns.len())
        .filter(|&fi| {
            let sig = &index.fns[fi];
            sig.is_inline_always
                && !sig.is_extern
                && sig.gpu_stage.is_none()
                && !(sig.test_name.is_some() && !opts.test_mode)
                && !(sig.bench_name.is_some() && !opts.bench_mode)
        })
        .collect();
    if inline_fns.is_empty() {
        return Vec::new();
    }

    let mut inline_opt = opts.opt;
    inline_opt.tail_call = false;

    fn run_inline_chunk(
        chunk: &[usize],
        index: &ProgramIndex,
        file_srcs: &[&str],
        opts: CompileOptions,
        inline_opt: crate::config::OptConfig,
        allow_rodata: bool,
    ) -> (Vec<(usize, IrFunc)>, Vec<Vec<u8>>) {
        let mut scratch = WorkerScratch::new();
        let mut local_interner = LocalInterner::new(&index.interner);
        let mut extra_thunks: Vec<IrFunc> = Vec::new();
        let mut w_rodata: Vec<Vec<u8>> = Vec::new();
        let mut w_out: Vec<(usize, IrFunc)> = Vec::with_capacity(chunk.len());

        for &fi in chunk {
            let sig = &index.fns[fi];
            let fsrc = file_srcs
                .get(sig.header_span.file.0 as usize)
                .copied()
                .unwrap_or("");
            scratch.clear();
            local_interner.clear();
            extra_thunks.clear();
            let parsed = parse_body_with_scratch(
                fsrc,
                sig.body_span,
                &mut scratch.tokens,
                &mut scratch.ast,
                &mut scratch.parser,
                &mut local_interner,
                &mut scratch.diags,
            );
            if scratch.diags.has_errors() {
                continue;
            }
            let fid = FnId(fi as u32);
            check_body_with_scratch(
                fsrc,
                index,
                &local_interner,
                fid,
                &scratch.ast,
                parsed,
                &mut scratch.sema,
                &mut scratch.typed,
                &mut scratch.diags,
            );
            if scratch.diags.has_errors() {
                continue;
            }
            if !asm_target_matches_opts(index.fns[fi].kind, opts) {
                continue;
            }
            let ro_before = w_rodata.len();
            scratch.lower.enable_avx2 = opts.use_avx2();
            scratch.lower.target_arch = Some(opts.target);
            lower_fn_with_outlining(
                fsrc,
                index,
                &local_interner,
                fid,
                &scratch.ast,
                parsed,
                &mut scratch.typed,
                &mut scratch.lower,
                opts.enable_profiling,
                opts.overflow_checks_enabled(),
                &mut w_rodata,
                index.fns.len() as u32,
                &mut extra_thunks,
                true,
                &mut scratch.ir,
            );
            if !extra_thunks.is_empty() {
                w_rodata.truncate(ro_before);
                continue;
            }
            if !allow_rodata
                && (w_rodata.len() != ro_before
                    || scratch
                        .ir
                        .insts
                        .iter()
                        .any(|i| matches!(i.op, crate::ir::Op::DataAddr(_))))
            {
                w_rodata.truncate(ro_before);
                continue;
            }
            let entry_is_target = scratch.ir.blocks.iter().any(|b| match b.term {
                crate::ir::Term::Br { target, .. } => target.0 == 0,
                crate::ir::Term::BrIf {
                    then_bb, else_bb, ..
                } => then_bb.0 == 0 || else_bb.0 == 0,
                _ => false,
            });
            if entry_is_target {
                w_rodata.truncate(ro_before);
                continue;
            }
            run_ir_opts(&mut scratch.ir, &inline_opt, &mut scratch.opt);
            if scratch
                .ir
                .blocks
                .iter()
                .any(|b| matches!(b.term, crate::ir::Term::TailCall { .. }))
            {
                w_rodata.truncate(ro_before);
                continue;
            }
            w_out.push((fi, scratch.ir.clone()));
        }
        (w_out, w_rodata)
    }

    let workers = if inline_fns.len() < 8 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(inline_fns.len().div_ceil(4))
            .max(1)
    };

    let worker_results: Vec<(Vec<(usize, IrFunc)>, Vec<Vec<u8>>)> = if workers == 1 {
        vec![run_inline_chunk(
            &inline_fns,
            index,
            file_srcs,
            opts,
            inline_opt,
            allow_rodata,
        )]
    } else {
        let chunk_size = inline_fns.len().div_ceil(workers);
        std::thread::scope(|s| {
            let mut chunks = inline_fns.chunks(chunk_size);
            let first_chunk = chunks.next().unwrap_or(&[]);
            let handles: Vec<_> = chunks
                .map(|ch| {
                    s.spawn(move || {
                        run_inline_chunk(ch, index, file_srcs, opts, inline_opt, allow_rodata)
                    })
                })
                .collect();
            let mut res = Vec::with_capacity(workers);
            res.push(run_inline_chunk(
                first_chunk,
                index,
                file_srcs,
                opts,
                inline_opt,
                allow_rodata,
            ));
            for h in handles {
                res.push(h.join().unwrap());
            }
            res
        })
    };

    let mut out: Vec<Option<IrFunc>> = vec![None; index.fns.len()];
    for (w_out, w_rodata) in worker_results {
        let ro_base = rodata.len() as u32;
        if ro_base != 0 && !w_rodata.is_empty() {
            for (fi, mut ir) in w_out {
                for inst in &mut ir.insts {
                    if let crate::ir::Op::DataAddr(crate::ir::DataId(ref mut d)) = inst.op {
                        *d += ro_base;
                    }
                }
                out[fi] = Some(ir);
            }
        } else {
            for (fi, ir) in w_out {
                out[fi] = Some(ir);
            }
        }
        rodata.extend(w_rodata);
    }

    // Flatten nested `@inline` calls (e.g., rect_state -> rect_state_inner -> point_in_clipped).
    let mut opt_scratch = OptScratch::new();
    for _ in 0..3 {
        let needs_flatten = inline_fns.iter().any(|&fi| {
            out[fi].as_ref().is_some_and(|ir| {
                ir.insts.iter().any(|inst| {
                    matches!(
                        inst.op,
                        crate::ir::Op::Call { target_fn, .. }
                            if out.get(target_fn as usize).is_some_and(|s| s.is_some())
                    )
                })
            })
        });
        if !needs_flatten {
            break;
        }
        let snap = out.clone();
        let mut any = false;
        for &fi in &inline_fns {
            if let Some(ir) = out[fi].as_mut() {
                let before = ir.blocks.len() + ir.insts.len();
                pass_inline(ir, &snap);
                if ir.blocks.len() + ir.insts.len() != before {
                    run_ir_opts(ir, &inline_opt, &mut opt_scratch);
                    any = true;
                }
            }
        }
        if !any {
            break;
        }
    }
    out
}

/// Emits a zero-frame tail-branch trampoline stub for an `extern:` function in JIT mode.
/// Returns `true` if `sym_name` resolved, `false` if unresolved.
fn emit_jit_extern_trampoline(arch: TargetArch, sym_name: &str, buf: &mut CodeBuf) -> bool {
    buf.clear();
    if let Some(addr) = crate::runtime::resolve_extern_symbol(sym_name) {
        match arch {
            TargetArch::AArch64 => {
                let mut e = Arm64Enc::new(buf);
                e.mov_imm64(ArmGpr::X16, addr as u64);
                e.br(ArmGpr::X16);
            }
            TargetArch::X86_64 => {
                let mut e = X64Enc::new(buf);
                e.mov_imm64(X64Gpr::R11, addr as u64);
                e.jmp_reg(X64Gpr::R11);
            }
        }
        true
    } else {
        match arch {
            TargetArch::AArch64 => Arm64Enc::new(buf).brk(0xFFF0),
            TargetArch::X86_64 => X64Enc::new(buf).ud2(),
        }
        false
    }
}

/// L1-hot reusable arenas owned by each Pass 1.5 worker thread.
#[derive(Debug, Default)]
pub struct WorkerScratch {
    pub tokens: Tokens,
    pub ast: AstArena,
    pub parser: ParserScratch,
    pub sema: SemaScratch,
    pub typed: TypedBody,
    pub lower: LowerScratch,
    pub ir: IrFunc,
    pub verify: VerifyScratch,
    pub opt: OptScratch,
    pub ra_scratch: RegAllocScratch,
    pub alloc: RegAllocation,
    pub frame: FramePlan,
    pub arm_emit: Arm64EmitScratch,
    pub diags: DiagBag,
    pub code: CodeBuf,
}

impl WorkerScratch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn clear(&mut self) {
        self.tokens.clear();
        self.ast.clear();
        self.parser.clear();
        self.sema.clear();
        self.typed.clear();
        self.lower.clear();
        self.ir.clear();
        self.opt.clear();
        self.ra_scratch.clear();
        self.alloc.clear();
        self.diags.clear();
        self.code.clear();
    }
}

/// Phase-by-phase compile telemetry.
#[derive(Clone, Copy, Debug, Default)]
pub struct CompileTimings {
    pub pass1_scan: Duration,
    pub pass1_sema: Duration,
    pub pass15_codegen: Duration,
    pub link: Duration,
    /// Worker-0 sub-phase breakdown: [parse, sema, lower, opt, regalloc, emit].
    pub p15_sub: [Duration; 6],
}

/// Compilation output including linked machine code and telemetry.
pub struct CompiledProgram {
    pub sources: SourceMap,
    pub index: ProgramIndex,
    pub linked: LinkedProgram,
    pub rodata: Vec<Vec<u8>>,
    /// Per-function assembly listings `(fn_name, asm_text)` populated when `CompileOptions::emit_asm` is `true`.
    pub asm_funcs: Vec<(String, String)>,
    pub inspect_reports: Vec<crate::inspect::FnLoweringReport>,
    pub fn_stats: Vec<(u32, u16)>,
    pub total_spills: usize,
    pub timings: CompileTimings,
    pub diags: DiagBag,
}

impl CompiledProgram {
    /// Registers this compiled JIT image with the OS crash handler (Windows VEH / macOS signals).
    pub fn install_crash_guard(&self, jit: &JitMemory) -> crate::link::jit::CrashGuard<'_> {
        fn lookup(prog: &CompiledProgram, rel_pc: usize) -> Option<crate::link::jit::CrashSym<'_>> {
            let mut best_fi: Option<usize> = None;
            let mut best_off: usize = 0;
            for (fi, &off) in prog.linked.fn_offsets.iter().enumerate() {
                if off <= rel_pc && (best_fi.is_none() || off >= best_off) {
                    best_fi = Some(fi);
                    best_off = off;
                }
            }
            let fi = best_fi?;
            if let Some(sig) = prog.index.fns.get(fi) {
                let name = prog.index.interner.resolve(sig.name);
                let (file, line) = match prog.sources.line_col(sig.header_span) {
                    Some((sf, lc)) => (sf, lc.line),
                    None => ("", 0),
                };
                Some(crate::link::jit::CrashSym {
                    name,
                    file,
                    line,
                    fn_offset: best_off,
                })
            } else {
                Some(crate::link::jit::CrashSym {
                    name: "__thunk",
                    file: "",
                    line: 0,
                    fn_offset: best_off,
                })
            }
        }
        crate::link::jit::CrashGuard::install(jit.base_addr(), jit.code_len(), self, lookup)
    }
}

/// Resolves `@fn#<id>` placeholders emitted by `Arm64Enc` / `X64Enc` into function names.
fn resolve_asm_fn_refs(raw: &str, index: &ProgramIndex) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut rest = raw;
    while let Some(pos) = rest.find("@fn#") {
        out.push_str(&rest[..pos]);
        let after = &rest[pos + 4..];
        let digits_len = after.bytes().take_while(|b| b.is_ascii_digit()).count();
        if digits_len > 0 {
            if let Ok(id) = after[..digits_len].parse::<usize>() {
                if let Some(sig) = index.fns.get(id) {
                    out.push_str(index.interner.resolve(sig.name));
                } else {
                    use std::fmt::Write;
                    let _ = write!(out, "__thunk_{}", id.saturating_sub(index.fns.len()));
                }
                rest = &after[digits_len..];
                continue;
            }
        }
        out.push_str("@fn#");
        rest = after;
    }
    out.push_str(rest);
    out
}

fn strip_unreachable_fns(
    index: &ProgramIndex,
    fn_bufs: &mut [CodeBuf],
    test_mode: bool,
    bench_mode: bool,
) {
    let mut roots: Vec<usize> = Vec::new();
    if let Some(entry) = index.entry_fn {
        roots.push(entry.0 as usize);
    }
    if test_mode {
        for &(fid, _) in &index.test_fns {
            roots.push(fid.0 as usize);
        }
    }
    if bench_mode {
        for &(fid, _) in &index.bench_fns {
            roots.push(fid.0 as usize);
        }
    }
    if roots.is_empty() {
        return;
    }
    let n = fn_bufs.len();
    let mut live = vec![false; n];
    let mut q: Vec<usize> = Vec::with_capacity(n);
    for r in roots {
        if r < n && !live[r] {
            live[r] = true;
            q.push(r);
        }
    }
    let mut qi = 0usize;
    while qi < q.len() {
        let u = q[qi];
        qi += 1;
        for reloc in fn_bufs[u].relocs() {
            if matches!(
                reloc.kind,
                RelocKind::X86Rel32
                    | RelocKind::Arm64Branch26
                    | RelocKind::Arm64FnAdr
                    | RelocKind::X86FnRipRel32
                    | RelocKind::Abs64
            ) {
                let v = reloc.target_fn as usize;
                if v < n && !live[v] {
                    live[v] = true;
                    q.push(v);
                }
            }
        }
    }
    for i in 0..n {
        if !live[i] {
            fn_bufs[i] = CodeBuf::new();
        }
    }
}

fn collect_asm_funcs(index: &ProgramIndex, fn_bufs: &[CodeBuf]) -> Vec<(String, String)> {
    let mut out = Vec::with_capacity(fn_bufs.len());
    for (fi, buf) in fn_bufs.iter().enumerate() {
        let Some(raw) = buf.asm() else {
            continue;
        };
        if raw.is_empty() {
            continue;
        }
        let name = if let Some(sig) = index.fns.get(fi) {
            if sig.is_extern {
                continue;
            }
            index.interner.resolve(sig.name).to_string()
        } else {
            format!("__thunk_{}", fi - index.fns.len())
        };
        out.push((name, resolve_asm_fn_refs(raw, index)));
    }
    out
}

/// Compilation failure bundling diagnostics together with the `SourceMap`
/// needed to render exact file/line/column snippets and underlines.
#[derive(Debug)]
pub struct CompileError {
    pub sources: SourceMap,
    pub diags: DiagBag,
}

impl CompileError {
    pub fn new(sources: SourceMap, diags: DiagBag) -> Self {
        Self { sources, diags }
    }

    pub fn from_source(name: &str, src: &str, diags: DiagBag) -> Self {
        let mut sources = SourceMap::new();
        sources.add_file(name, src);
        Self { sources, diags }
    }

    pub fn items(&self) -> &[crate::span::Diagnostic] {
        self.diags.items()
    }

    pub fn has_errors(&self) -> bool {
        self.diags.has_errors()
    }

    pub fn has_rule(&self, rule: &str) -> bool {
        self.diags.has_rule(rule)
    }

    pub fn error_count(&self) -> usize {
        self.diags.error_count()
    }

    pub fn warning_count(&self) -> usize {
        self.diags.warning_count()
    }

    pub fn render(&self) -> String {
        render_diagnostics(&self.diags, &self.sources)
    }
}

impl std::fmt::Display for CompileError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.render())
    }
}

impl std::error::Error for CompileError {}

/// Compiles a Neolang source string. Automatically engages parallel Pass 1 &
/// Pass 1.5 when the input is large enough to benefit from multi-threading.
pub fn compile_source(
    name: &str,
    src: &str,
    opts: CompileOptions,
) -> Result<CompiledProgram, CompileError> {
    if !opts.aot && !opts.emit_asm && !opts.inspect && !opts.bench_mode && src.len() >= 128 * 1024 {
        compile_source_parallel(name, src, opts)
    } else {
        let (prog, _) = compile_source_single(name, src, opts, false)?;
        Ok(prog)
    }
}

/// Compiles a source string and returns both native code and optimized IR
/// (used by Firewall #3 differential interpreter tests).
pub fn compile_source_with_ir(
    name: &str,
    src: &str,
    opts: CompileOptions,
) -> Result<(CompiledProgram, Vec<IrFunc>), CompileError> {
    compile_source_single(name, src, opts, true)
}

/// Compilation output with code linked directly into executable `JitMemory`
/// (zero intermediate code buffer copy).
pub struct CompiledJitProgram {
    pub index: ProgramIndex,
    pub jit: JitMemory,
    pub entry_offset: Option<usize>,
    pub total_spills: usize,
    pub timings: CompileTimings,
    pub diags: DiagBag,
}

/// Multi-threaded parallel 1.5-pass compiler linking directly into `JitMemory`
/// (zero intermediate code buffer copy; ideal for `neoc run` & JIT benchmarks).
pub fn compile_source_parallel_jit(
    src: &str,
    opts: CompileOptions,
) -> Result<CompiledJitProgram, CompileError> {
    let (index, chunks, total_spills, pass1_scan, pass1_sema, pass15_codegen, p15_sub, mut diags) =
        compile_parallel_chunks("<input>", src, opts)
            .map_err(|d| CompileError::from_source("<input>", src, d))?;
    let t_link = Instant::now();
    let num_fns = index.fns.len();
    let entry_idx = index.entry_fn.map(|f| f.0 as usize);
    let (jit, entry_offset) =
        JitMemory::link_worker_chunks(opts.target, &chunks, num_fns, entry_idx).map_err(|e| {
            diags.error(Span::DUMMY, "link", e);
            CompileError::from_source("<input>", src, diags.clone())
        })?;
    drop(chunks);
    let link = t_link.elapsed();
    Ok(CompiledJitProgram {
        index,
        jit,
        entry_offset,
        total_spills,
        timings: CompileTimings {
            pass1_scan,
            pass1_sema,
            pass15_codegen,
            link,
            p15_sub,
        },
        diags,
    })
}

/// Multi-threaded parallel 1.5-pass compiler designed for millisecond-scale builds
/// on multi-million-line codebases (zero global token array, zero global AST).
pub fn compile_source_parallel(
    name: &str,
    src: &str,
    opts: CompileOptions,
) -> Result<CompiledProgram, CompileError> {
    let (index, chunks, total_spills, pass1_scan, pass1_sema, pass15_codegen, p15_sub, mut diags) =
        compile_parallel_chunks(name, src, opts).map_err(|d| CompileError::from_source(name, src, d))?;

    // --- Linear Link ---
    let t_link = Instant::now();
    let num_fns = index.fns.len();
    let entry_idx = index.entry_fn.map(|f| f.0 as usize);
    let linked = link_worker_chunks(opts.target, &chunks, num_fns, entry_idx).map_err(|e| {
        diags.error(Span::DUMMY, "link", e);
        CompileError::from_source(name, src, diags.clone())
    })?;
    let link = t_link.elapsed();

    let mut sources = SourceMap::new();
    if diags.items().is_empty() {
        sources.add_file(name, String::new()); // Don't duplicate 50 MB source string on clean builds!
    } else {
        sources.add_file(name, src);
    }

    Ok(CompiledProgram {
        sources,
        index,
        linked,
        rodata: Vec::new(),
        asm_funcs: Vec::new(),
        inspect_reports: Vec::new(),
        fn_stats: Vec::new(),
        total_spills,
        timings: CompileTimings {
            pass1_scan,
            pass1_sema,
            pass15_codegen,
            link,
            p15_sub,
        },
        diags,
    })
}

#[allow(clippy::type_complexity)]
fn compile_parallel_chunks(
    name: &str,
    src: &str,
    opts: CompileOptions,
) -> Result<
    (
        ProgramIndex,
        Vec<WorkerCodeChunk>,
        usize,
        Duration,
        Duration,
        Duration,
        [Duration; 6],
        DiagBag,
    ),
    DiagBag,
> {
    let num_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4);
    let file_id = FileId(0);
    let mut diags = DiagBag::new();

    // --- Pass 1: Parallel Column-0 Byte-Range Scan (skips all function bodies!) ---
    let t_p1 = Instant::now();
    let byte_chunks = split_top_level_chunks(src.as_bytes(), num_threads);
    let mut chunk_results: Vec<(Vec<TopItem>, Interner, DiagBag)> = std::thread::scope(|s| {
        let handles: Vec<_> = byte_chunks
            .iter()
            .map(|&(start, end)| {
                s.spawn(move || {
                    let mut local_interner = Interner::with_capacity(1024);
                    let mut local_diags = DiagBag::new();
                    let items = scan_top_level(
                        src,
                        start,
                        end,
                        file_id,
                        &mut local_interner,
                        &mut local_diags,
                    );
                    (items, local_interner, local_diags)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let total_items: usize = chunk_results.iter().map(|(it, _, _)| it.len()).sum();
    let mut master_interner = Interner::with_capacity(total_items + 256);
    let mut all_items = Vec::with_capacity(total_items);
    for (mut items, local_int, local_diags) in chunk_results.drain(..) {
        diags.extend(local_diags);
        let remap = master_interner.merge_from(&local_int);
        for item in &mut items {
            remap_top_item(item, &remap);
        }
        all_items.extend(items);
    }
    let pass1_scan = t_p1.elapsed();
    if diags.has_errors() {
        return Err(diags);
    }

    // --- Pass 1 Sema: Immutable ProgramIndex (TypeMeta + FnSigs) ---
    let t_sema = Instant::now();
    let mut index = ProgramIndex::new(master_interner, opts.profile, opts.target_simd_bytes);
    index.file_names.push(name.to_string());
    index.register_items(src, &all_items, &mut diags);
    drop(all_items); // Release Pass 1 header AST immediately to keep Peak RSS low!
    if !diags.has_errors() && index.has_gpu_fns {
        crate::gpu_msl::compile_all_gpu_shaders(&mut index, src, &mut diags);
    }
    let pass1_sema = t_sema.elapsed();
    if diags.has_errors() {
        return Err(diags);
    }

    // --- Pass 1.5: Parallel Per-Function Compilation in L1-Hot WorkerScratch ---
    // Uses a lock-free `AtomicUsize` work-stealing batch counter so fast P-cores
    // automatically absorb more work than slower E-cores on heterogeneous CPUs!
    let t_cg = Instant::now();
    let num_fns = index.fns.len();
    let workers = num_threads.min(num_fns.max(1));
    let next_fn = std::sync::atomic::AtomicUsize::new(0);
    // Small work-stealing batch (16) keeps P-cores busy without stalling on slower E-core tails!
    let batch_size = 16usize;
    let mut dummy_rodata = Vec::new();
    let inline_irs = precompile_inline_irs(&index, &[src], opts, &mut dummy_rodata, false);
    let index_ref = &index;
    let next_ref = &next_fn;
    let inline_irs_ref = &inline_irs;
    let used_fns: Vec<std::sync::atomic::AtomicBool> = (0..num_fns)
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    let used_ref = &used_fns;

    let worker_outputs: Vec<(WorkerCodeChunk, DiagBag, [Duration; 6], Vec<usize>)> =
        std::thread::scope(|s| {
        let handles: Vec<_> = (0..workers)
            .map(|w| {
                s.spawn(move || {
                    let target = TargetDesc::for_arch(opts.target);
                    let mut scratch = WorkerScratch::new();
                    let mut local_interner = LocalInterner::new(&index_ref.interner);
                    let est_fns = num_fns.div_ceil(workers);
                    let mut chunk = WorkerCodeChunk {
                        code: Vec::with_capacity(est_fns * 1664),
                        fn_offsets: Vec::with_capacity(est_fns),
                        thunk_offsets: Vec::new(),
                        relocs: Vec::with_capacity(est_fns),
                        rodata: Vec::new(),
                        total_spills: 0,
                    };
                    let mut worker_thunks: Vec<IrFunc> = Vec::new();
                    let mut w_diags = DiagBag::new();
                    let mut unresolved_externs: Vec<usize> = Vec::new();
                    let mut sub = [Duration::ZERO; 6];
                    let sample_worker = w == 0;

                    loop {
                        let rem = num_fns
                            .saturating_sub(next_ref.load(std::sync::atomic::Ordering::Relaxed));
                        let bs = if rem > workers * 64 {
                            batch_size
                        } else if rem > workers * 16 {
                            4
                        } else {
                            1
                        };
                        let b_start =
                            next_ref.fetch_add(bs, std::sync::atomic::Ordering::Relaxed);
                        if b_start >= num_fns {
                            break;
                        }
                        let b_end = (b_start + bs).min(num_fns);
                        for fi in b_start..b_end {
                            let fid = FnId(fi as u32);
                            let sig = &index_ref.fns[fi];
                            if (sig.test_name.is_some() && !opts.test_mode)
                                || (sig.bench_name.is_some() && !opts.bench_mode)
                                || sig.gpu_stage.is_some()
                            {
                                continue;
                            }
                            if sig.is_extern {
                                while chunk.code.len() & 15 != 0 {
                                    match opts.target {
                                        TargetArch::X86_64 => chunk.code.push(0x90),
                                        TargetArch::AArch64 => chunk
                                            .code
                                            .extend_from_slice(&0xD503_201Fu32.to_le_bytes()),
                                    }
                                }
                                chunk.fn_offsets.push((fi, chunk.code.len()));
                                if !opts.aot {
                                    let sym_name = index_ref.interner.resolve(sig.name);
                                    if !emit_jit_extern_trampoline(
                                        opts.target,
                                        sym_name,
                                        &mut scratch.code,
                                    ) && opts.require_externs
                                    {
                                        unresolved_externs.push(fi);
                                    }
                                    chunk.code.extend_from_slice(scratch.code.bytes());
                                }
                                continue;
                            }
                            scratch.clear();
                            local_interner.clear();
                            let sample = sample_worker && (fi & 15) == 0;

                            let t0 = if sample { Some(Instant::now()) } else { None };
                            let parsed = parse_body_with_scratch(
                                src,
                                sig.body_span,
                                &mut scratch.tokens,
                                &mut scratch.ast,
                                &mut scratch.parser,
                                &mut local_interner,
                                &mut scratch.diags,
                            );
                            if let Some(t) = t0 {
                                sub[0] += t.elapsed() * 16;
                            }
                            if scratch.diags.has_errors() {
                                w_diags.extend(std::mem::take(&mut scratch.diags));
                                continue;
                            }
                            if !scratch.diags.items().is_empty() {
                                w_diags.extend(std::mem::take(&mut scratch.diags));
                            }

                            let t1 = if sample { Some(Instant::now()) } else { None };
                            check_body_with_scratch(
                                src,
                                index_ref,
                                &local_interner,
                                fid,
                                &scratch.ast,
                                parsed,
                                &mut scratch.sema,
                                &mut scratch.typed,
                                &mut scratch.diags,
                            );
                            collect_used_fns_atomic(&scratch.typed, used_ref);
                            if let Some(t) = t1 {
                                sub[1] += t.elapsed() * 16;
                            }
                            if scratch.diags.has_errors() {
                                w_diags.extend(std::mem::take(&mut scratch.diags));
                                continue;
                            }
                            if !scratch.diags.items().is_empty() {
                                w_diags.extend(std::mem::take(&mut scratch.diags));
                            }

                            let t2 = if sample { Some(Instant::now()) } else { None };
                            if !asm_target_matches_opts(sig.kind, opts) {
                                continue;
                            }
                            worker_thunks.clear();
                            let thunk_base_id =
                                WORKER_THUNK_TAG | (chunk.thunk_offsets.len() as u32);
                            scratch.lower.enable_avx2 = opts.use_avx2();
                            scratch.lower.target_arch = Some(opts.target);
                            scratch.ir.record_meta = sig.contracts.needs_meta() || !scratch.ast.loop_requirements.is_empty();
                            lower_fn_with_outlining(
                                src,
                                index_ref,
                                &local_interner,
                                fid,
                                &scratch.ast,
                                parsed,
                                &mut scratch.typed,
                                &mut scratch.lower,
                                opts.enable_profiling,
                                opts.overflow_checks_enabled(),
                                &mut chunk.rodata,
                                thunk_base_id,
                                &mut worker_thunks,
                                true,
                                &mut scratch.ir,
                            );
                            if let Some(t) = t2 {
                                sub[2] += t.elapsed() * 16;
                            }

                            if let Err(e) = verify_ir_with(&scratch.ir, &mut scratch.verify) {
                                panic!("IR verifier failed fn #{fi}: {e}\n{}", scratch.ir.dump());
                            }

                            let t3 = if sample { Some(Instant::now()) } else { None };
                            if opts.opt.inline {
                                inline_required(&mut scratch.ir, inline_irs_ref, index_ref, &mut w_diags);
                            }
                            run_ir_opts(&mut scratch.ir, &opts.opt, &mut scratch.opt);
                            if let Some(t) = t3 {
                                sub[3] += t.elapsed() * 16;
                            }

                            let t4 = if sample { Some(Instant::now()) } else { None };
                            allocate_regs(
                                &scratch.ir,
                                &target,
                                &opts.opt,
                                &mut scratch.ra_scratch,
                                &mut scratch.alloc,
                            );
                            chunk.total_spills += scratch.alloc.num_spills as usize;

                            plan_frame_into(
                                &scratch.ir,
                                &target,
                                &scratch.alloc,
                                &opts.opt,
                                &mut scratch.ra_scratch,
                                &mut scratch.frame,
                            );
                            if let Some(t) = t4 {
                                sub[4] += t.elapsed() * 16;
                            }

                            let t5 = if sample { Some(Instant::now()) } else { None };
                            let emit_res = match opts.target {
                                TargetArch::AArch64 => emit_arm64_with_mode(
                                    &scratch.ir,
                                    &target,
                                    &scratch.alloc,
                                    &scratch.frame,
                                    &opts.opt,
                                    opts.aot,
                                    &mut scratch.arm_emit,
                                    &mut scratch.code,
                                ),
                                TargetArch::X86_64 => emit_x64_with_mode(
                                    &scratch.ir,
                                    &target,
                                    &scratch.alloc,
                                    &scratch.frame,
                                    &opts.opt,
                                    opts.aot,
                                    &mut scratch.code,
                                ),
                            };
                            if let Some(t) = t5 {
                                sub[5] += t.elapsed() * 16;
                            }
                            if let Err(e) = emit_res {
                                w_diags.error(sig.header_span, "codegen.emit", e);
                                continue;
                            }
                            crate::inspect::check_loop_contracts(
                                &scratch.ast,
                                &scratch.ir,
                                &scratch.alloc,
                                &mut w_diags,
                            );
                            if sig.contracts.needs_inspect() {
                                crate::inspect::check_codegen_contracts_fast(
                                    sig,
                                    index_ref.interner.resolve(sig.name),
                                    &scratch.ir,
                                    &scratch.alloc,
                                    scratch.code.len() as u32,
                                    &mut w_diags,
                                );
                            }

                            // Append function bytes into worker's single contiguous code chunk (16B aligned).
                            while chunk.code.len() & 15 != 0 {
                                match opts.target {
                                    TargetArch::X86_64 => chunk.code.push(0x90),
                                    TargetArch::AArch64 => {
                                        chunk.code.extend_from_slice(&0xD503_201Fu32.to_le_bytes())
                                    }
                                }
                            }
                            let fn_base = chunk.code.len();
                            chunk.fn_offsets.push((fi, fn_base));
                            chunk.code.extend_from_slice(scratch.code.bytes());
                            for &rel in scratch.code.relocs() {
                                chunk.relocs.push((
                                    fn_base + rel.offset as usize,
                                    rel.target_fn,
                                    rel.kind,
                                ));
                            }

                            // Immediately compile any worker-local outlined concurrency thunks
                            // (`spawn`, `parallel:`, `par loop`) right after the
                            // parent function so PC-relative relocs stay local and Pass 1.5
                            // remains 100% lock-free and parallel!
                            for mut thunk_ir in worker_thunks.drain(..) {
                                if let Err(e) = verify_ir_with(&thunk_ir, &mut scratch.verify) {
                                    panic!(
                                        "IR verifier failed on worker thunk for fn #{fi}: {e}\n{}",
                                        thunk_ir.dump()
                                    );
                                }
                                if opts.opt.inline {
                                    inline_required(&mut thunk_ir, inline_irs_ref, index_ref, &mut w_diags);
                                }
                                run_ir_opts(&mut thunk_ir, &opts.opt, &mut scratch.opt);
                                allocate_regs(
                                    &thunk_ir,
                                    &target,
                                    &opts.opt,
                                    &mut scratch.ra_scratch,
                                    &mut scratch.alloc,
                                );
                                chunk.total_spills += scratch.alloc.num_spills as usize;
                                plan_frame_into(
                                    &thunk_ir,
                                    &target,
                                    &scratch.alloc,
                                    &opts.opt,
                                    &mut scratch.ra_scratch,
                                    &mut scratch.frame,
                                );
                                scratch.code.clear();
                                let t_emit = match opts.target {
                                    TargetArch::AArch64 => emit_arm64_with_mode(
                                        &thunk_ir,
                                        &target,
                                        &scratch.alloc,
                                        &scratch.frame,
                                        &opts.opt,
                                        opts.aot,
                                        &mut scratch.arm_emit,
                                        &mut scratch.code,
                                    ),
                                    TargetArch::X86_64 => emit_x64_with_mode(
                                        &thunk_ir,
                                        &target,
                                        &scratch.alloc,
                                        &scratch.frame,
                                        &opts.opt,
                                        opts.aot,
                                        &mut scratch.code,
                                    ),
                                };
                                if let Err(e) = t_emit {
                                    w_diags.error(sig.header_span, "codegen.emit", e);
                                    chunk.thunk_offsets.push(0);
                                    continue;
                                }
                                while chunk.code.len() & 15 != 0 {
                                    match opts.target {
                                        TargetArch::X86_64 => chunk.code.push(0x90),
                                        TargetArch::AArch64 => chunk
                                            .code
                                            .extend_from_slice(&0xD503_201Fu32.to_le_bytes()),
                                    }
                                }
                                let t_base = chunk.code.len();
                                chunk.thunk_offsets.push(t_base);
                                chunk.code.extend_from_slice(scratch.code.bytes());
                                for &rel in scratch.code.relocs() {
                                    chunk.relocs.push((
                                        t_base + rel.offset as usize,
                                        rel.target_fn,
                                        rel.kind,
                                    ));
                                }
                            }
                        }
                    }

                    (chunk, w_diags, sub, unresolved_externs)
                })
            })
            .collect();
        handles.into_iter().map(|h| h.join().unwrap()).collect()
    });

    let mut chunks = Vec::with_capacity(worker_outputs.len());
    let mut total_spills = 0usize;
    let mut unresolved_externs: Vec<usize> = Vec::new();
    let p15_sub = worker_outputs.first().map(|x| x.2).unwrap_or_default();
    for (c, wd, _, uext) in worker_outputs {
        diags.extend(wd);
        total_spills += c.total_spills;
        unresolved_externs.extend(uext);
        chunks.push(c);
    }
    if !unresolved_externs.is_empty() {
        for fi in unresolved_externs {
            let fid = fi as u32;
            let reachable = index.entry_fn.map(|e| e.0) == Some(fid)
                || chunks.iter().any(|c| c.relocs.iter().any(|r| r.1 == fid));
            if reachable {
                let sig = &index.fns[fi];
                let sym_name = index.interner.resolve(sig.name);
                diags.error(
                    sig.header_span,
                    "link",
                    format!(
                        "unresolved extern symbol `{sym_name}` (pass `--load=<lib>` or check the exported name)"
                    ),
                );
            }
        }
    }
    let pass15_codegen = t_cg.elapsed();
    if diags.has_errors() {
        return Err(diags);
    }
    emit_unused_fn_warnings(
        &index,
        |i| used_fns[i].load(std::sync::atomic::Ordering::Relaxed),
        None,
        &mut diags,
    );

    Ok((
        index,
        chunks,
        total_spills,
        pass1_scan,
        pass1_sema,
        pass15_codegen,
        p15_sub,
        diags,
    ))
}

fn compile_source_single(
    name: &str,
    src: &str,
    opts: CompileOptions,
    keep_ir: bool,
) -> Result<(CompiledProgram, Vec<IrFunc>), CompileError> {
    let mut sources = SourceMap::new();
    let file_id = sources.add_file(name, src);
    let mut diags = DiagBag::new();
    let mut interner = Interner::with_capacity(256);

    let t_p1 = Instant::now();
    let items = scan_top_level(src, 0, src.len(), file_id, &mut interner, &mut diags);
    let pass1_scan = t_p1.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }

    let t_sema = Instant::now();
    let mut index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    index.file_names.push(name.to_string());
    index.register_items(src, &items, &mut diags);
    if !diags.has_errors() && index.has_gpu_fns {
        crate::gpu_msl::compile_all_gpu_shaders(&mut index, src, &mut diags);
    }
    let pass1_sema = t_sema.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }

    let t_cg = Instant::now();
    let target = TargetDesc::for_arch(opts.target);
    let mut scratch = WorkerScratch::new();
    let mut local_interner = LocalInterner::new(&index.interner);
    let mut fn_bufs = Vec::with_capacity(index.fns.len());
    let mut inspect_reports = Vec::new();
    let mut fn_stats = vec![(0u32, 0u16); index.fns.len()];
    let mut rodata: Vec<Vec<u8>> = Vec::new();
    let mut ir_funcs = if keep_ir {
        Vec::with_capacity(index.fns.len())
    } else {
        Vec::new()
    };
    let mut total_spills = 0usize;
    let num_user_fns = index.fns.len() as u32;
    let mut extra_funcs: Vec<IrFunc> = Vec::new();
    let mut unresolved_externs: Vec<usize> = Vec::new();
    let inline_irs = precompile_inline_irs(&index, &[src], opts, &mut rodata, true);

    let mut used_fns = vec![false; index.fns.len()];
    for fi in 0..index.fns.len() {
        let fid = FnId(fi as u32);
        let body_span = index.fns[fi].body_span;
        if (index.fns[fi].test_name.is_some() && !opts.test_mode)
            || (index.fns[fi].bench_name.is_some() && !opts.bench_mode)
            || index.fns[fi].gpu_stage.is_some()
        {
            fn_bufs.push(CodeBuf::new());
            if keep_ir {
                ir_funcs.push(IrFunc::new());
            }
            continue;
        }
        if index.fns[fi].is_extern {
            let mut ext_buf = CodeBuf::new();
            if !opts.aot {
                let sym_name = index.interner.resolve(index.fns[fi].name);
                if !emit_jit_extern_trampoline(opts.target, sym_name, &mut ext_buf)
                    && opts.require_externs
                {
                    unresolved_externs.push(fi);
                }
            }
            fn_bufs.push(ext_buf);
            if keep_ir {
                ir_funcs.push(IrFunc::new());
            }
            continue;
        }

        scratch.clear();
        local_interner.clear();
        let parsed = parse_body_with_scratch(
            src,
            body_span,
            &mut scratch.tokens,
            &mut scratch.ast,
            &mut scratch.parser,
            &mut local_interner,
            &mut scratch.diags,
        );
        if scratch.diags.has_errors() {
            diags.extend(std::mem::take(&mut scratch.diags));
            continue;
        }
        if !scratch.diags.items().is_empty() {
            diags.extend(std::mem::take(&mut scratch.diags));
        }

        check_body_with_scratch(
            src,
            &index,
            &local_interner,
            fid,
            &scratch.ast,
            parsed,
            &mut scratch.sema,
            &mut scratch.typed,
            &mut scratch.diags,
        );
        collect_used_fns(&scratch.typed, &mut used_fns);
        if scratch.diags.has_errors() {
            diags.extend(std::mem::take(&mut scratch.diags));
            continue;
        }
        if !scratch.diags.items().is_empty() {
            diags.extend(std::mem::take(&mut scratch.diags));
        }

        if !asm_target_matches_opts(index.fns[fi].kind, opts) {
            fn_bufs.push(CodeBuf::new());
            if keep_ir {
                ir_funcs.push(IrFunc::new());
            }
            continue;
        }
        let contracts = index.fns[fi].contracts;
        scratch.lower.enable_avx2 = opts.use_avx2();
        scratch.lower.target_arch = Some(opts.target);
        scratch.ir.record_meta = opts.inspect || contracts.needs_meta() || !scratch.ast.loop_requirements.is_empty();
        lower_fn_with_outlining(
            src,
            &index,
            &local_interner,
            fid,
            &scratch.ast,
            parsed,
            &mut scratch.typed,
            &mut scratch.lower,
            opts.enable_profiling,
            opts.overflow_checks_enabled(),
            &mut rodata,
            num_user_fns,
            &mut extra_funcs,
            true,
            &mut scratch.ir,
        );

        if let Err(e) = verify_ir_with(&scratch.ir, &mut scratch.verify) {
            panic!(
                "IR verifier failed after lowering fn #{fi}: {e}\n{}",
                scratch.ir.dump()
            );
        }

        if opts.opt.inline {
            inline_required(&mut scratch.ir, &inline_irs, &index, &mut diags);
        }
        run_ir_opts(&mut scratch.ir, &opts.opt, &mut scratch.opt);

        if keep_ir {
            ir_funcs.push(scratch.ir.clone());
        }

        allocate_regs(
            &scratch.ir,
            &target,
            &opts.opt,
            &mut scratch.ra_scratch,
            &mut scratch.alloc,
        );
        total_spills += scratch.alloc.num_spills as usize;

        plan_frame_into(
            &scratch.ir,
            &target,
            &scratch.alloc,
            &opts.opt,
            &mut scratch.ra_scratch,
            &mut scratch.frame,
        );
        if opts.emit_asm {
            scratch.code.enable_asm();
        }
        if opts.inspect {
            scratch.code.enable_inspect();
        }
        let emit_res = match opts.target {
            TargetArch::AArch64 => emit_arm64_with_mode(
                &scratch.ir,
                &target,
                &scratch.alloc,
                &scratch.frame,
                &opts.opt,
                opts.aot,
                &mut scratch.arm_emit,
                &mut scratch.code,
            ),
            TargetArch::X86_64 => emit_x64_with_mode(
                &scratch.ir,
                &target,
                &scratch.alloc,
                &scratch.frame,
                &opts.opt,
                opts.aot,
                &mut scratch.code,
            ),
        };
        if let Err(e) = emit_res {
            diags.error(index.fns[fi].header_span, "codegen.emit", e);
            continue;
        }
        fn_stats[fi] = (scratch.code.len() as u32, scratch.alloc.num_spills);
        crate::inspect::check_loop_contracts(&scratch.ast, &scratch.ir, &scratch.alloc, &mut diags);
        if opts.inspect {
            let fname = index.interner.resolve(index.fns[fi].name).to_string();
            let mut rep = crate::inspect::build_fn_report(
                fname,
                fi as u32,
                index.fns[fi].header_span,
                &scratch.ir,
                &target,
                &scratch.alloc,
                &scratch.frame,
                &mut scratch.code,
            );
            rep.elisions = crate::inspect::collect_elision_summary(&index, &scratch.ast, &scratch.typed);
            crate::inspect::check_codegen_contracts(&index.fns[fi], &rep, &mut diags);
            inspect_reports.push(rep);
        } else if contracts.needs_inspect() {
            crate::inspect::check_codegen_contracts_fast(
                &index.fns[fi],
                index.interner.resolve(index.fns[fi].name),
                &scratch.ir,
                &scratch.alloc,
                scratch.code.len() as u32,
                &mut diags,
            );
        }
        fn_bufs.push(std::mem::take(&mut scratch.code));
    }

    // Compile any outlined concurrency thunks (`spawn`, `parallel:`, `par loop`) appended to `extra_funcs`.
    for (_ei, mut thunk_ir) in extra_funcs.into_iter().enumerate() {
        if let Err(e) = verify_ir_with(&thunk_ir, &mut scratch.verify) {
            panic!(
                "IR verifier failed after outlining thunk #{_ei}: {e}\n{}",
                thunk_ir.dump()
            );
        }
        if opts.opt.inline {
            inline_required(&mut thunk_ir, &inline_irs, &index, &mut diags);
        }
        run_ir_opts(&mut thunk_ir, &opts.opt, &mut scratch.opt);
        if keep_ir {
            ir_funcs.push(thunk_ir.clone());
        }
        allocate_regs(
            &thunk_ir,
            &target,
            &opts.opt,
            &mut scratch.ra_scratch,
            &mut scratch.alloc,
        );
        total_spills += scratch.alloc.num_spills as usize;
        plan_frame_into(
            &thunk_ir,
            &target,
            &scratch.alloc,
            &opts.opt,
            &mut scratch.ra_scratch,
            &mut scratch.frame,
        );
        if opts.emit_asm {
            scratch.code.enable_asm();
        }
        let emit_res = match opts.target {
            TargetArch::AArch64 => emit_arm64_with_mode(
                &thunk_ir,
                &target,
                &scratch.alloc,
                &scratch.frame,
                &opts.opt,
                opts.aot,
                &mut scratch.arm_emit,
                &mut scratch.code,
            ),
            TargetArch::X86_64 => emit_x64_with_mode(
                &thunk_ir,
                &target,
                &scratch.alloc,
                &scratch.frame,
                &opts.opt,
                opts.aot,
                &mut scratch.code,
            ),
        };
        if let Err(e) = emit_res {
            diags.error(Span::DUMMY, "codegen.emit", e);
            continue;
        }
        fn_bufs.push(std::mem::take(&mut scratch.code));
    }
    let pass15_codegen = t_cg.elapsed();

    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }
    emit_unused_fn_warnings(&index, |i| used_fns[i], None, &mut diags);

    let t_link = Instant::now();
    strip_unreachable_fns(&index, &mut fn_bufs, opts.test_mode, opts.bench_mode);
    if !unresolved_externs.is_empty() {
        for fi in unresolved_externs {
            if !fn_bufs[fi].bytes().is_empty() {
                let sig = &index.fns[fi];
                let sym_name = index.interner.resolve(sig.name);
                diags.error(
                    sig.header_span,
                    "link",
                    format!(
                        "unresolved extern symbol `{sym_name}` (pass `--load=<lib>` or check the exported name)"
                    ),
                );
            }
        }
        if diags.has_errors() {
            return Err(CompileError::new(sources, diags));
        }
    }
    let entry_idx = index.entry_fn.map(|f| f.0 as usize);
    let extern_fn_names: Vec<Option<String>> = index
        .fns
        .iter()
        .map(|f| {
            if f.is_extern {
                Some(index.interner.resolve(f.name).to_string())
            } else {
                None
            }
        })
        .collect();
    let mut linked = match link_functions_full(
        opts.target,
        &fn_bufs,
        &rodata,
        entry_idx,
        &extern_fn_names,
        opts.aot,
    ) {
        Ok(l) => l,
        Err(e) => {
            diags.error(Span::DUMMY, "link", e);
            return Err(CompileError::new(sources, diags));
        }
    };
    linked.source_files.push(name.to_string());
    for (fi, sig) in index.fns.iter().enumerate() {
        if sig.is_extern {
            continue;
        }
        if let Some(&pc_off) = linked.fn_offsets.get(fi) {
            let fname = index.interner.resolve(sig.name).to_string();
            linked.fn_symbols.push((fname, pc_off));
            if let Some((_, lc)) = sources.line_col(sig.header_span) {
                linked.line_entries.push(LineEntry {
                    pc_offset: pc_off,
                    line: lc.line,
                    col: lc.col,
                    file_idx: 0,
                });
            }
        }
    }
    let asm_funcs = if opts.emit_asm {
        collect_asm_funcs(&index, &fn_bufs)
    } else {
        Vec::new()
    };
    if opts.inspect {
        crate::inspect::resolve_report_fn_refs(&mut inspect_reports, &index);
    }
    let link = t_link.elapsed();

    Ok((
        CompiledProgram {
            sources,
            index,
            linked,
            rodata,
            asm_funcs,
            inspect_reports,
            fn_stats,
            total_spills,
            timings: CompileTimings {
                pass1_scan,
                pass1_sema,
                pass15_codegen,
                link,
                p15_sub: [Duration::ZERO; 6],
            },
            diags,
        },
        ir_funcs,
    ))
}

/// Compiles and executes `fn main() -> i32` via JIT on the host architecture.
pub fn run_jit_i32(src: &str, opts: CompileOptions) -> Result<i32, String> {
    let compiled = compile_source("<jit>", src, opts).map_err(|e| e.to_string())?;
    let entry = compiled
        .linked
        .entry_offset
        .ok_or_else(|| "no `main` function found".to_string())?;
    let jit = JitMemory::from_code(&compiled.linked.code)?;
    let _guard = compiled.install_crash_guard(&jit);
    Ok(jit.call_i32(entry))
}

/// Compiles and executes `fn main() -> i64` via JIT on the host architecture.
pub fn run_jit_i64(src: &str, opts: CompileOptions) -> Result<i64, String> {
    let compiled = compile_source("<jit>", src, opts).map_err(|e| e.to_string())?;
    let entry = compiled
        .linked
        .entry_offset
        .ok_or_else(|| "no `main` function found".to_string())?;
    let jit = JitMemory::from_code(&compiled.linked.code)?;
    let _guard = compiled.install_crash_guard(&jit);
    Ok(jit.call_i64(entry))
}

/// Result of executing a single `@test` function via the JIT.
#[derive(Clone, Debug)]
pub struct TestRunResult {
    pub name: String,
    pub passed: bool,
    pub error: Option<String>,
    pub elapsed: Duration,
}

/// Summary of a `@test` suite execution (`neoc test`).
#[derive(Clone, Debug)]
pub struct TestSuiteReport {
    pub compile_time: Duration,
    pub results: Vec<TestRunResult>,
}

impl TestSuiteReport {
    pub fn passed_count(&self) -> usize {
        self.results.iter().filter(|r| r.passed).count()
    }
    pub fn failed_count(&self) -> usize {
        self.results.iter().filter(|r| !r.passed).count()
    }
    pub fn all_passed(&self) -> bool {
        self.results.iter().all(|r| r.passed)
    }
}

pub fn run_compiled_tests(prog: &CompiledProgram) -> Result<TestSuiteReport, String> {
    run_compiled_tests_filtered(prog, None)
}

pub fn run_compiled_tests_filtered(
    prog: &CompiledProgram,
    fn_filter: Option<&str>,
) -> Result<TestSuiteReport, String> {
    let compile_time = prog.timings.pass1_scan
        + prog.timings.pass1_sema
        + prog.timings.pass15_codegen
        + prog.timings.link;
    if prog.index.test_fns.is_empty() {
        return Ok(TestSuiteReport {
            compile_time,
            results: Vec::new(),
        });
    }
    let jit = JitMemory::from_code(&prog.linked.code)?;
    let _guard = prog.install_crash_guard(&jit);
    let mut results = Vec::with_capacity(prog.index.test_fns.len());
    for (fid, tname) in &prog.index.test_fns {
        if let Some(f) = fn_filter {
            let fn_name = prog.index.interner.resolve(prog.index.fns[fid.0 as usize].name);
            if f != tname && f != fn_name {
                continue;
            }
        }
        let off = prog
            .linked
            .fn_offsets
            .get(fid.0 as usize)
            .copied()
            .ok_or_else(|| format!("missing linked code offset for `@test` `{tname}`"))?;
        let fn_ptr = jit.fn_ptr(off);
        let ret_ty = prog.index.fns[fid.0 as usize].ret_ty;
        let result_size = if ret_ty != crate::sema::TypeId::VOID {
            Some(prog.index.type_meta(ret_ty).size as usize)
        } else {
            None
        };
        let t0 = Instant::now();
        let outcome = crate::runtime::run_jit_test_catching(fn_ptr, result_size);
        let elapsed = t0.elapsed();
        match outcome {
            Ok(()) => results.push(TestRunResult {
                name: tname.clone(),
                passed: true,
                error: None,
                elapsed,
            }),
            Err(msg) => results.push(TestRunResult {
                name: tname.clone(),
                passed: false,
                error: Some(msg),
                elapsed,
            }),
        }
    }
    Ok(TestSuiteReport {
        compile_time,
        results,
    })
}

pub fn run_jit_tests(src: &str, mut opts: CompileOptions) -> Result<TestSuiteReport, String> {
    opts.test_mode = true;
    let compiled = compile_source("<test>", src, opts).map_err(|e| e.to_string())?;
    run_compiled_tests(&compiled)
}

pub fn run_jit_tests_filtered(
    src: &str,
    mut opts: CompileOptions,
    fn_filter: Option<&str>,
) -> Result<TestSuiteReport, String> {
    opts.test_mode = true;
    let compiled = compile_source("<test>", src, opts).map_err(|e| e.to_string())?;
    run_compiled_tests_filtered(&compiled, fn_filter)
}

#[derive(Clone, Debug)]
pub struct BenchRunResult {
    pub name: String,
    pub fn_name: String,
    pub iters: u64,
    pub ns_per_iter: f64,
    pub cyc_per_iter: f64,
    pub code_bytes: u32,
    pub num_spills: u16,
    pub error: Option<String>,
}

#[derive(Clone, Debug)]
pub struct BenchSuiteReport {
    pub compile_time: Duration,
    pub results: Vec<BenchRunResult>,
}

/// Executes all `@bench` functions in an already-compiled program via the JIT,
/// measuring wall time and calibrated hardware `clock_cycles()`.
pub fn run_compiled_benches(
    prog: &CompiledProgram,
    fn_filter: Option<&str>,
) -> Result<BenchSuiteReport, String> {
    let compile_time = prog.timings.pass1_scan
        + prog.timings.pass1_sema
        + prog.timings.pass15_codegen
        + prog.timings.link;
    if prog.index.bench_fns.is_empty() {
        return Ok(BenchSuiteReport {
            compile_time,
            results: Vec::new(),
        });
    }
    let jit = JitMemory::from_code(&prog.linked.code)?;
    let _guard = prog.install_crash_guard(&jit);
    let mut results = Vec::with_capacity(prog.index.bench_fns.len());
    for (fid, bname) in &prog.index.bench_fns {
        let fn_name = prog
            .index
            .interner
            .resolve(prog.index.fns[fid.0 as usize].name)
            .to_string();
        if let Some(f) = fn_filter {
            if f != bname && f != fn_name {
                continue;
            }
        }
        let off = prog
            .linked
            .fn_offsets
            .get(fid.0 as usize)
            .copied()
            .ok_or_else(|| format!("missing linked code offset for `@bench` `{bname}`"))?;
        let (code_bytes, num_spills) = prog.fn_stats.get(fid.0 as usize).copied().unwrap_or((0, 0));

        let fn_ptr = jit.fn_ptr(off);
        if let Err(msg) = crate::runtime::run_jit_test_catching(fn_ptr, None) {
            results.push(BenchRunResult {
                name: bname.clone(),
                fn_name,
                iters: 0,
                ns_per_iter: 0.0,
                cyc_per_iter: 0.0,
                code_bytes,
                num_spills,
                error: Some(msg),
            });
            continue;
        }

        let iters = if let Some(n) = prog.index.fns[fid.0 as usize].bench_iters {
            n
        } else {
            // Warmup + calibration to span ~15ms.
            let cal_t0 = Instant::now();
            let _ = jit.call_i64(off);
            let _ = jit.call_i64(off);
            let _ = jit.call_i64(off);
            let cal_ns = cal_t0.elapsed().as_nanos().max(1) as u64;
            let single_ns = (cal_ns / 3).max(1);
            (15_000_000u64 / single_ns).clamp(10, 500_000)
        };

        let c0 = crate::runtime::core::rt_clock_cycles();
        let t0 = Instant::now();
        let mut sink = 0i64;
        for _ in 0..iters {
            sink = sink.wrapping_add(jit.call_i64(off));
        }
        let elapsed = t0.elapsed();
        let c1 = crate::runtime::core::rt_clock_cycles();
        std::hint::black_box(sink);

        let ns_per_iter = (elapsed.as_nanos() as f64) / (iters as f64);
        let cyc_per_iter = (c1.saturating_sub(c0) as f64) / (iters as f64);
        results.push(BenchRunResult {
            name: bname.clone(),
            fn_name,
            iters,
            ns_per_iter,
            cyc_per_iter,
            code_bytes,
            num_spills,
            error: None,
        });
    }
    Ok(BenchSuiteReport {
        compile_time,
        results,
    })
}

pub fn run_jit_benches(
    src: &str,
    mut opts: CompileOptions,
    fn_filter: Option<&str>,
) -> Result<BenchSuiteReport, String> {
    opts.bench_mode = true;
    let compiled = compile_source("<bench>", src, opts).map_err(|e| e.to_string())?;
    run_compiled_benches(&compiled, fn_filter)
}

/// Directory-as-package compiler with Go-style imports (`items.use.package`, `items.use.forms`):
/// Loads all `.neo` files in `pkg_dir` (package 0) and any imported packages (`use a.b` or
/// `use a.b as alias`) into separate `FileId`s and `PackageId`s with per-file import tables.
pub fn compile_package(
    pkg_dir: &std::path::Path,
    opts: CompileOptions,
) -> Result<CompiledProgram, CompileError> {
    use crate::ast::UseForm;
    use crate::sema::PackageId;
    use rustc_hash::FxHashMap;
    use std::path::{Path, PathBuf};

    let mut sources = SourceMap::new();
    let mut diags = DiagBag::new();
    let mut interner = Interner::with_capacity(512);
    let mut pkg_map: FxHashMap<PathBuf, PackageId> = FxHashMap::default();
    let mut file_pkgs: Vec<PackageId> = Vec::new();
    let mut file_imports: Vec<Vec<(crate::span::SymId, PackageId)>> = Vec::new();
    let mut file_srcs_owned: Vec<String> = Vec::new();
    let mut all_items: Vec<TopItem> = Vec::new();

    fn resolve_pkg_target(root: &Path, segs: &[String]) -> Option<PathBuf> {
        let mut rel = PathBuf::new();
        for s in segs {
            rel.push(s);
        }
        let candidates = [
            root.join(&rel),
            root.join(&rel).with_extension("neo"),
            PathBuf::from("std").join(&rel),
            PathBuf::from("std").join(&rel).with_extension("neo"),
        ];
        candidates
            .into_iter()
            .find(|c| c.is_dir() || c.is_file())
    }

    #[allow(clippy::too_many_arguments)]
    fn load_pkg(
        root: &Path,
        target: &Path,
        pkg_map: &mut FxHashMap<PathBuf, PackageId>,
        sources: &mut SourceMap,
        file_pkgs: &mut Vec<PackageId>,
        file_imports: &mut Vec<Vec<(crate::span::SymId, PackageId)>>,
        file_srcs_owned: &mut Vec<String>,
        all_items: &mut Vec<TopItem>,
        interner: &mut Interner,
        diags: &mut DiagBag,
    ) -> PackageId {
        let canon = target.canonicalize().unwrap_or_else(|_| target.to_path_buf());
        if let Some(&pid) = pkg_map.get(&canon) {
            return pid;
        }
        let pid = PackageId(pkg_map.len() as u32);
        pkg_map.insert(canon, pid);

        let files: Vec<PathBuf> = if target.is_file() {
            vec![target.to_path_buf()]
        } else {
            let Ok(entries) = std::fs::read_dir(target) else {
                diags.error(
                    Span::DUMMY,
                    "items.use.package",
                    format!("cannot read package directory `{}`", target.display()),
                );
                return pid;
            };
            let mut fs: Vec<PathBuf> = entries
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("neo"))
                .collect();
            fs.sort();
            fs
        };

        let mut pending_uses: Vec<(FileId, Vec<String>, crate::span::SymId, Span)> = Vec::new();
        for fpath in files {
            let Ok(text) = std::fs::read_to_string(&fpath) else {
                continue;
            };
            let fid = sources.add_file(fpath.display().to_string(), &text);
            file_pkgs.push(pid);
            file_imports.push(Vec::new());
            let items = scan_top_level(&text, 0, text.len(), fid, interner, diags);
            for item in &items {
                if let TopItem::Use(u) = item {
                    if matches!(u.form, UseForm::Glob) {
                        continue;
                    }
                    let segs: Vec<String> = u
                        .path
                        .iter()
                        .map(|&s| interner.resolve(s).to_string())
                        .collect();
                    let alias = match u.form {
                        UseForm::Alias(a) => a,
                        UseForm::Default => *u.path.last().unwrap(),
                        UseForm::Glob => continue,
                    };
                    pending_uses.push((fid, segs, alias, u.span));
                }
            }
            all_items.extend(items);
            file_srcs_owned.push(text);
        }

        for (fid, segs, alias, sp) in pending_uses {
            if let Some(sub_target) = resolve_pkg_target(root, &segs) {
                let sub_pid = load_pkg(
                    root,
                    &sub_target,
                    pkg_map,
                    sources,
                    file_pkgs,
                    file_imports,
                    file_srcs_owned,
                    all_items,
                    interner,
                    diags,
                );
                let imports = &mut file_imports[fid.0 as usize];
                if let Some(entry) = imports.iter_mut().find(|(a, _)| *a == alias) {
                    entry.1 = sub_pid;
                } else {
                    imports.push((alias, sub_pid));
                }
            } else {
                diags.error(
                    sp,
                    "items.use.package",
                    format!("cannot find package `{}`", segs.join(".")),
                );
            }
        }
        pid
    }

    let t_p1 = Instant::now();
    load_pkg(
        pkg_dir,
        pkg_dir,
        &mut pkg_map,
        &mut sources,
        &mut file_pkgs,
        &mut file_imports,
        &mut file_srcs_owned,
        &mut all_items,
        &mut interner,
        &mut diags,
    );
    let pass1_scan = t_p1.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }

    let mut index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    index.configure_packages(file_pkgs, &file_imports);
    compile_multi_files(
        sources,
        index,
        &all_items,
        opts,
        pass1_scan,
        diags,
    )
}

/// Optimizes, allocates registers for, and emits machine code for `scratch.ir`.
fn emit_scratch_ir(
    target: &TargetDesc,
    opts: &CompileOptions,
    scratch: &mut WorkerScratch,
) -> Result<(CodeBuf, usize), String> {
    run_ir_opts(&mut scratch.ir, &opts.opt, &mut scratch.opt);
    allocate_regs(
        &scratch.ir,
        target,
        &opts.opt,
        &mut scratch.ra_scratch,
        &mut scratch.alloc,
    );
    let spills = scratch.alloc.num_spills as usize;
    plan_frame_into(
        &scratch.ir,
        target,
        &scratch.alloc,
        &opts.opt,
        &mut scratch.ra_scratch,
        &mut scratch.frame,
    );
    scratch.code.clear();
    if opts.emit_asm {
        scratch.code.enable_asm();
    }
    if opts.inspect {
        scratch.code.enable_inspect();
    }
    let emit_res = match opts.target {
        TargetArch::AArch64 => emit_arm64_with_mode(
            &scratch.ir,
            target,
            &scratch.alloc,
            &scratch.frame,
            &opts.opt,
            opts.aot,
            &mut scratch.arm_emit,
            &mut scratch.code,
        ),
        TargetArch::X86_64 => emit_x64_with_mode(
            &scratch.ir,
            target,
            &scratch.alloc,
            &scratch.frame,
            &opts.opt,
            opts.aot,
            &mut scratch.code,
        ),
    };
    emit_res.map(|()| (std::mem::take(&mut scratch.code), spills))
}

/// Shared Pass 1.5 + codegen + link pipeline for multi-file compilations
/// (`compile_package` and `compile_file`).
fn compile_multi_files(
    sources: SourceMap,
    mut index: ProgramIndex,
    all_items: &[TopItem],
    opts: CompileOptions,
    pass1_scan: Duration,
    mut diags: DiagBag,
) -> Result<CompiledProgram, CompileError> {
    let file_srcs: Vec<&str> = sources.files().iter().map(|f| f.text.as_str()).collect();
    index.file_names = sources.files().iter().map(|f| f.name.clone()).collect();
    index.file_line_starts = sources
        .files()
        .iter()
        .map(|f| f.line_starts().to_vec())
        .collect();
    index.std_files = sources
        .files()
        .iter()
        .map(|f| {
            let name = f.name.as_str();
            name.starts_with("std/")
                || name.starts_with("std\\")
                || name.contains("/std/")
                || name.contains("\\std\\")
        })
        .collect();
    let t_sema = Instant::now();
    index.register_items_multi(&file_srcs, all_items, &mut diags);
    if !diags.has_errors() && index.has_gpu_fns {
        crate::gpu_msl::compile_all_gpu_shaders_multi(&mut index, &file_srcs, &mut diags);
    }
    let pass1_sema = t_sema.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }

    let t_cg = Instant::now();
    let num_fns = index.fns.len();
    let num_user_fns = num_fns as u32;
    let mut rodata: Vec<Vec<u8>> = Vec::new();
    let inline_irs = precompile_inline_irs(&index, &file_srcs, opts, &mut rodata, true);
    let inline_ro_len = rodata.len() as u32;

    let workers = if num_fns < 16 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(num_fns)
    };
    let mut fn_order: Vec<usize> = (0..num_fns).collect();
    if workers > 1 {
        fn_order.sort_unstable_by(|&a, &b| {
            let la = index.fns[a].body_span.end.saturating_sub(index.fns[a].body_span.start);
            let lb = index.fns[b].body_span.end.saturating_sub(index.fns[b].body_span.start);
            lb.cmp(&la)
        });
    }
    let fn_order_ref = &fn_order;
    let next_fn = std::sync::atomic::AtomicUsize::new(0);
    let index_ref = &index;
    let file_srcs_ref = &file_srcs;
    let inline_irs_ref = &inline_irs;
    let next_ref = &next_fn;
    let used_fns: Vec<std::sync::atomic::AtomicBool> = (0..num_fns)
        .map(|_| std::sync::atomic::AtomicBool::new(false))
        .collect();
    let used_ref = &used_fns;

    #[allow(clippy::too_many_arguments, clippy::type_complexity)]
    fn run_multi_worker(
        w: usize,
        workers: usize,
        num_fns: usize,
        inline_ro_len: u32,
        opts: CompileOptions,
        index_ref: &ProgramIndex,
        file_srcs_ref: &[&str],
        inline_irs_ref: &[Option<IrFunc>],
        fn_order_ref: &[usize],
        next_ref: &std::sync::atomic::AtomicUsize,
        used_ref: &[std::sync::atomic::AtomicBool],
    ) -> (
        Vec<(usize, CodeBuf, (u32, u16))>,
        Vec<CodeBuf>,
        Vec<Vec<u8>>,
        DiagBag,
        Vec<crate::inspect::FnLoweringReport>,
        Vec<usize>,
        usize,
        [Duration; 6],
    ) {
        let target = TargetDesc::for_arch(opts.target);
        let mut scratch = WorkerScratch::new();
        let mut local_interner = LocalInterner::new(&index_ref.interner);
        let est_fns = num_fns.div_ceil(workers);
        let mut w_fns: Vec<(usize, CodeBuf, (u32, u16))> = Vec::with_capacity(est_fns);
        let mut w_thunk_bufs: Vec<CodeBuf> = Vec::new();
        let mut w_thunks: Vec<IrFunc> = Vec::new();
        let mut w_rodata: Vec<Vec<u8>> = vec![Vec::new(); inline_ro_len as usize];
        let mut w_diags = DiagBag::new();
        let mut w_inspect = Vec::new();
        let mut w_unresolved: Vec<usize> = Vec::new();
        let mut w_spills = 0usize;
        let mut sub = [Duration::ZERO; 6];
        let sample_worker = w == 0;

        loop {
            let idx = next_ref.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            if idx >= num_fns {
                break;
            }
            let fi = fn_order_ref[idx];
                            let fid = FnId(fi as u32);
                            let sig = &index_ref.fns[fi];
                            let fsrc = file_srcs_ref
                                .get(sig.header_span.file.0 as usize)
                                .copied()
                                .unwrap_or("");
                            if (sig.test_name.is_some() && !opts.test_mode)
                                || (sig.bench_name.is_some() && !opts.bench_mode)
                                || sig.gpu_stage.is_some()
                            {
                                continue;
                            }
                            if sig.is_extern {
                                let mut ext_buf = CodeBuf::new();
                                if !opts.aot {
                                    let sym_name = index_ref.interner.resolve(sig.name);
                                    if !emit_jit_extern_trampoline(
                                        opts.target,
                                        sym_name,
                                        &mut ext_buf,
                                    ) && opts.require_externs
                                    {
                                        w_unresolved.push(fi);
                                    }
                                }
                                w_fns.push((fi, ext_buf, (0, 0)));
                                continue;
                            }

                            scratch.clear();
                            local_interner.clear();
                            let t0 = if sample_worker { Some(Instant::now()) } else { None };
                            let parsed = parse_body_with_scratch(
                                fsrc,
                                sig.body_span,
                                &mut scratch.tokens,
                                &mut scratch.ast,
                                &mut scratch.parser,
                                &mut local_interner,
                                &mut scratch.diags,
                            );
                            if let Some(t) = t0 {
                                sub[0] += t.elapsed();
                            }
                            let parse_err = scratch.diags.has_errors();
                            if !scratch.diags.items().is_empty() {
                                w_diags.extend(std::mem::take(&mut scratch.diags));
                            }
                            if parse_err {
                                continue;
                            }

                            let t1 = if sample_worker { Some(Instant::now()) } else { None };
                            check_body_with_scratch(
                                fsrc,
                                index_ref,
                                &local_interner,
                                fid,
                                &scratch.ast,
                                parsed,
                                &mut scratch.sema,
                                &mut scratch.typed,
                                &mut scratch.diags,
                            );
                            collect_used_fns_atomic(&scratch.typed, used_ref);
                            if let Some(t) = t1 {
                                sub[1] += t.elapsed();
                            }
                            let sema_err = scratch.diags.has_errors();
                            if !scratch.diags.items().is_empty() {
                                w_diags.extend(std::mem::take(&mut scratch.diags));
                            }
                            if sema_err {
                                continue;
                            }
                            if !asm_target_matches_opts(sig.kind, opts) {
                                continue;
                            }

                            let contracts = sig.contracts;
                            w_thunks.clear();
                            let thunk_base_id = WORKER_THUNK_TAG | (w_thunk_bufs.len() as u32);
                            scratch.lower.enable_avx2 = opts.use_avx2();
                            scratch.lower.target_arch = Some(opts.target);
                            scratch.ir.record_meta = opts.inspect
                                || contracts.needs_meta()
                                || !scratch.ast.loop_requirements.is_empty();
                            let t2 = if sample_worker { Some(Instant::now()) } else { None };
                            lower_fn_with_outlining(
                                fsrc,
                                index_ref,
                                &local_interner,
                                fid,
                                &scratch.ast,
                                parsed,
                                &mut scratch.typed,
                                &mut scratch.lower,
                                opts.enable_profiling,
                                opts.overflow_checks_enabled(),
                                &mut w_rodata,
                                thunk_base_id,
                                &mut w_thunks,
                                true,
                                &mut scratch.ir,
                            );
                            if let Some(t) = t2 {
                                sub[2] += t.elapsed();
                            }

                            let t3 = if sample_worker { Some(Instant::now()) } else { None };
                            if opts.opt.inline {
                                inline_required(
                                    &mut scratch.ir,
                                    inline_irs_ref,
                                    index_ref,
                                    &mut w_diags,
                                );
                            }
                            if let Err(e) = verify_ir_with(&scratch.ir, &mut scratch.verify) {
                                panic!(
                                    "IR verifier failed fn #{fi}: {e}\n{}",
                                    scratch.ir.dump()
                                );
                            }
                            run_ir_opts(&mut scratch.ir, &opts.opt, &mut scratch.opt);
                            if let Some(t) = t3 {
                                sub[3] += t.elapsed();
                            }

                            let t4 = if sample_worker { Some(Instant::now()) } else { None };
                            allocate_regs(
                                &scratch.ir,
                                &target,
                                &opts.opt,
                                &mut scratch.ra_scratch,
                                &mut scratch.alloc,
                            );
                            let spills = scratch.alloc.num_spills as usize;
                            plan_frame_into(
                                &scratch.ir,
                                &target,
                                &scratch.alloc,
                                &opts.opt,
                                &mut scratch.ra_scratch,
                                &mut scratch.frame,
                            );
                            if let Some(t) = t4 {
                                sub[4] += t.elapsed();
                            }

                            let t5 = if sample_worker { Some(Instant::now()) } else { None };
                            let mut buf = CodeBuf::new();
                            if opts.emit_asm {
                                buf.enable_asm();
                            }
                            if opts.inspect {
                                buf.enable_inspect();
                            }
                            let emit_res = match opts.target {
                                TargetArch::AArch64 => emit_arm64_with_mode(
                                    &scratch.ir,
                                    &target,
                                    &scratch.alloc,
                                    &scratch.frame,
                                    &opts.opt,
                                    opts.aot,
                                    &mut scratch.arm_emit,
                                    &mut buf,
                                ),
                                TargetArch::X86_64 => emit_x64_with_mode(
                                    &scratch.ir,
                                    &target,
                                    &scratch.alloc,
                                    &scratch.frame,
                                    &opts.opt,
                                    opts.aot,
                                    &mut buf,
                                ),
                            };
                            if let Some(t) = t5 {
                                sub[5] += t.elapsed();
                            }
                            match emit_res {
                                Ok(()) => {
                                    w_spills += spills;
                                    let stat = (buf.len() as u32, scratch.alloc.num_spills);
                                    crate::inspect::check_loop_contracts(
                                        &scratch.ast,
                                        &scratch.ir,
                                        &scratch.alloc,
                                        &mut w_diags,
                                    );
                                    if opts.inspect {
                                        let fname =
                                            index_ref.interner.resolve(sig.name).to_string();
                                        let mut rep = crate::inspect::build_fn_report(
                                            fname,
                                            fi as u32,
                                            sig.header_span,
                                            &scratch.ir,
                                            &target,
                                            &scratch.alloc,
                                            &scratch.frame,
                                            &mut buf,
                                        );
                                        rep.elisions = crate::inspect::collect_elision_summary(
                                            index_ref,
                                            &scratch.ast,
                                            &scratch.typed,
                                        );
                                        crate::inspect::check_codegen_contracts(
                                            sig,
                                            &rep,
                                            &mut w_diags,
                                        );
                                        w_inspect.push(rep);
                                    } else if contracts.needs_inspect() {
                                        crate::inspect::check_codegen_contracts_fast(
                                            sig,
                                            index_ref.interner.resolve(sig.name),
                                            &scratch.ir,
                                            &scratch.alloc,
                                            buf.len() as u32,
                                            &mut w_diags,
                                        );
                                    }
                                    w_fns.push((fi, buf, stat));
                                }
                                Err(e) => w_diags.error(sig.header_span, "codegen.emit", e),
                            }

                            for mut thunk_ir in w_thunks.drain(..) {
                                std::mem::swap(&mut scratch.ir, &mut thunk_ir);
                                if opts.opt.inline {
                                    inline_required(
                                        &mut scratch.ir,
                                        inline_irs_ref,
                                        index_ref,
                                        &mut w_diags,
                                    );
                                }
                                match emit_scratch_ir(&target, &opts, &mut scratch) {
                                    Ok((tbuf, tspills)) => {
                                        w_spills += tspills;
                                        w_thunk_bufs.push(tbuf);
                                    }
                                    Err(e) => {
                                        w_diags.error(Span::DUMMY, "codegen.emit", e);
                                        w_thunk_bufs.push(CodeBuf::new());
                                    }
                                }
                            }
        }

        (
            w_fns,
            w_thunk_bufs,
            w_rodata,
            w_diags,
            w_inspect,
            w_unresolved,
            w_spills,
            sub,
        )
    }

    let worker_outputs = if workers == 1 {
        vec![run_multi_worker(
            0,
            1,
            num_fns,
            inline_ro_len,
            opts,
            index_ref,
            file_srcs_ref,
            inline_irs_ref,
            fn_order_ref,
            next_ref,
            used_ref,
        )]
    } else {
        std::thread::scope(|s| {
            let handles: Vec<_> = (1..workers)
                .map(|w| {
                    s.spawn(move || {
                        run_multi_worker(
                            w,
                            workers,
                            num_fns,
                            inline_ro_len,
                            opts,
                            index_ref,
                            file_srcs_ref,
                            inline_irs_ref,
                            fn_order_ref,
                            next_ref,
                            used_ref,
                        )
                    })
                })
                .collect();
            let first = run_multi_worker(
                0,
                workers,
                num_fns,
                inline_ro_len,
                opts,
                index_ref,
                file_srcs_ref,
                inline_irs_ref,
                fn_order_ref,
                next_ref,
                used_ref,
            );
            let mut out = Vec::with_capacity(workers);
            out.push(first);
            for h in handles {
                out.push(h.join().unwrap());
            }
            out
        })
    };

    let mut fn_bufs: Vec<CodeBuf> = (0..num_fns).map(|_| CodeBuf::new()).collect();
    let mut all_thunk_bufs: Vec<CodeBuf> = Vec::new();
    let mut inspect_reports = Vec::new();
    let mut fn_stats = vec![(0u32, 0u16); num_fns];
    let mut total_spills = 0usize;
    let mut unresolved_externs: Vec<usize> = Vec::new();
    let p15_sub = worker_outputs.first().map(|x| x.7).unwrap_or_default();

    for (w_fns, mut w_thunk_bufs, w_rodata, w_diags, w_inspect, w_unresolved, w_spills, _) in
        worker_outputs
    {
        let ro_base = rodata.len() as u32;
        let thunk_base = num_user_fns + all_thunk_bufs.len() as u32;
        for (fi, mut buf, stat) in w_fns {
            for r in buf.relocs_mut() {
                if matches!(r.kind, RelocKind::Arm64DataAdr | RelocKind::X86DataRipRel32) {
                    if r.target_fn >= inline_ro_len {
                        r.target_fn = ro_base + (r.target_fn - inline_ro_len);
                    }
                } else if matches!(
                    r.kind,
                    RelocKind::X86Rel32
                        | RelocKind::Arm64Branch26
                        | RelocKind::Arm64FnAdr
                        | RelocKind::X86FnRipRel32
                        | RelocKind::Abs64
                ) && (r.target_fn & WORKER_THUNK_TAG) != 0
                {
                    r.target_fn = thunk_base + (r.target_fn & !WORKER_THUNK_TAG);
                }
            }
            fn_bufs[fi] = buf;
            fn_stats[fi] = stat;
        }
        for buf in &mut w_thunk_bufs {
            for r in buf.relocs_mut() {
                if matches!(r.kind, RelocKind::Arm64DataAdr | RelocKind::X86DataRipRel32) {
                    if r.target_fn >= inline_ro_len {
                        r.target_fn = ro_base + (r.target_fn - inline_ro_len);
                    }
                } else if matches!(
                    r.kind,
                    RelocKind::X86Rel32
                        | RelocKind::Arm64Branch26
                        | RelocKind::Arm64FnAdr
                        | RelocKind::X86FnRipRel32
                        | RelocKind::Abs64
                ) && (r.target_fn & WORKER_THUNK_TAG) != 0
                {
                    r.target_fn = thunk_base + (r.target_fn & !WORKER_THUNK_TAG);
                }
            }
        }
        rodata.extend(w_rodata.into_iter().skip(inline_ro_len as usize));
        all_thunk_bufs.extend(w_thunk_bufs);
        diags.extend(w_diags);
        inspect_reports.extend(w_inspect);
        unresolved_externs.extend(w_unresolved);
        total_spills += w_spills;
    }
    fn_bufs.extend(all_thunk_bufs);
    if opts.inspect {
        inspect_reports.sort_by_key(|r| r.fn_id);
    }
    let pass15_codegen = t_cg.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }
    emit_unused_fn_warnings(
        &index,
        |i| used_fns[i].load(std::sync::atomic::Ordering::Relaxed),
        None,
        &mut diags,
    );

    let t_link = Instant::now();
    strip_unreachable_fns(&index, &mut fn_bufs, opts.test_mode, opts.bench_mode);
    if !unresolved_externs.is_empty() {
        for fi in unresolved_externs {
            if !fn_bufs[fi].bytes().is_empty() {
                let sig = &index.fns[fi];
                let sym_name = index.interner.resolve(sig.name);
                diags.error(
                    sig.header_span,
                    "link",
                    format!(
                        "unresolved extern symbol `{sym_name}` (pass `--load=<lib>` or check the exported name)"
                    ),
                );
            }
        }
        if diags.has_errors() {
            return Err(CompileError::new(sources, diags));
        }
    }
    let entry_idx = index.entry_fn.map(|f| f.0 as usize);
    let extern_fn_names: Vec<Option<String>> = index
        .fns
        .iter()
        .map(|f| {
            if f.is_extern {
                Some(index.interner.resolve(f.name).to_string())
            } else {
                None
            }
        })
        .collect();
    let mut linked = match link_functions_full(
        opts.target,
        &fn_bufs,
        &rodata,
        entry_idx,
        &extern_fn_names,
        opts.aot,
    ) {
        Ok(l) => l,
        Err(e) => {
            diags.error(Span::DUMMY, "link", e);
            return Err(CompileError::new(sources, diags));
        }
    };
    for sf in sources.files() {
        linked.source_files.push(sf.name.clone());
    }
    for (fi, sig) in index.fns.iter().enumerate() {
        if sig.is_extern {
            continue;
        }
        if let Some(&pc_off) = linked.fn_offsets.get(fi) {
            let fname = index.interner.resolve(sig.name).to_string();
            linked.fn_symbols.push((fname, pc_off));
            if let Some((_, lc)) = sources.line_col(sig.header_span) {
                linked.line_entries.push(LineEntry {
                    pc_offset: pc_off,
                    line: lc.line,
                    col: lc.col,
                    file_idx: sig.header_span.file.0,
                });
            }
        }
    }
    let asm_funcs = if opts.emit_asm {
        collect_asm_funcs(&index, &fn_bufs)
    } else {
        Vec::new()
    };
    if opts.inspect {
        crate::inspect::resolve_report_fn_refs(&mut inspect_reports, &index);
    }
    let link = t_link.elapsed();

    Ok(CompiledProgram {
        sources,
        index,
        linked,
        rodata,
        asm_funcs,
        inspect_reports,
        fn_stats,
        total_spills,
        timings: CompileTimings {
            pass1_scan,
            pass1_sema,
            pass15_codegen,
            link,
            p15_sub,
        },
        diags,
    })
}

/// Compiles a single `.neo` entry file while automatically resolving `use <mod>`
/// imports against the file's parent directory, `./std/`, and `../std/`.
/// Each loaded file receives its own `FileId` in `SourceMap` so all diagnostics
/// report exact filenames and 1-based line numbers.
pub fn compile_file(
    entry_path: &std::path::Path,
    opts: CompileOptions,
) -> Result<CompiledProgram, CompileError> {
    use rustc_hash::{FxHashMap, FxHashSet};
    use std::ffi::OsString;
    use std::path::{Path, PathBuf};

    let mut diags = DiagBag::new();
    let entry_text = match std::fs::read_to_string(entry_path) {
        Ok(t) => t,
        Err(_) => {
            diags.error(
                Span::DUMMY,
                "items.use.package",
                format!("cannot read `{}`", entry_path.display()),
            );
            return Err(CompileError::new(SourceMap::new(), diags));
        }
    };

    let base_dir = entry_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
        .to_path_buf();

    let mut visited: FxHashSet<PathBuf> = FxHashSet::default();
    visited.insert(entry_path.to_path_buf());
    let mut seen_imports: FxHashSet<(PathBuf, String)> = FxHashSet::default();
    let mut dir_cache: FxHashMap<PathBuf, Option<FxHashMap<OsString, bool>>> = FxHashMap::default();
    let mut std_dirs: Option<Vec<PathBuf>> = None;

    fn lookup_dir_entry(
        dir_cache: &mut FxHashMap<PathBuf, Option<FxHashMap<OsString, bool>>>,
        dir: &Path,
        name: &std::ffi::OsStr,
    ) -> Option<bool> {
        let entry = dir_cache.entry(dir.to_path_buf()).or_insert_with(|| {
            let rd = std::fs::read_dir(dir).ok()?;
            let mut map = FxHashMap::default();
            for e in rd.flatten() {
                if let Ok(ft) = e.file_type() {
                    map.insert(e.file_name(), ft.is_dir());
                }
            }
            Some(map)
        });
        entry.as_ref().and_then(|m| m.get(name).copied())
    }

    fn collect_imports(
        fpath: &Path,
        text: &str,
        base_dir: &Path,
        std_dirs: &mut Option<Vec<PathBuf>>,
        dir_cache: &mut FxHashMap<PathBuf, Option<FxHashMap<OsString, bool>>>,
        visited: &mut FxHashSet<PathBuf>,
        seen_imports: &mut FxHashSet<(PathBuf, String)>,
        next_wave: &mut Vec<PathBuf>,
    ) {
        let cur_dir = fpath
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or(base_dir);
        for line in text.lines() {
            let trimmed = line.trim();
            let Some(rest) = trimmed.strip_prefix("use ") else {
                continue;
            };
            let path_part = rest
                .trim()
                .strip_suffix(".*")
                .unwrap_or_else(|| rest.split(" as ").next().unwrap_or(rest))
                .trim();
            if path_part.is_empty() {
                continue;
            }
            if !seen_imports.insert((cur_dir.to_path_buf(), path_part.to_string())) {
                continue;
            }
            let sdirs = std_dirs.get_or_insert_with(|| {
                let mut out = Vec::new();
                let mut seen_canon: FxHashSet<PathBuf> = FxHashSet::default();
                let mut cands = vec![
                    base_dir.join("std"),
                    base_dir.parent().unwrap_or(base_dir).join("std"),
                    PathBuf::from("std"),
                ];
                if let Ok(exe) = std::env::current_exe() {
                    let mut dir_opt = exe.parent();
                    for _ in 0..3 {
                        if let Some(d) = dir_opt {
                            cands.push(d.join("std"));
                            dir_opt = d.parent();
                        } else {
                            break;
                        }
                    }
                }
                for d in cands {
                    if let Ok(rd) = std::fs::read_dir(&d) {
                        let canon = d.canonicalize().unwrap_or_else(|_| d.clone());
                        if seen_canon.insert(canon) {
                            let mut map = FxHashMap::default();
                            for e in rd.flatten() {
                                if let Ok(ft) = e.file_type() {
                                    map.insert(e.file_name(), ft.is_dir());
                                }
                            }
                            dir_cache.insert(d.clone(), Some(map));
                            out.push(d);
                        }
                    }
                }
                out
            });

            let mut rel = PathBuf::new();
            for s in path_part.split('.') {
                let s = s.trim();
                if !s.is_empty() {
                    rel.push(s);
                }
            }
            if rel.as_os_str().is_empty() {
                continue;
            }
            let rel_neo = rel.with_extension("neo");
            let mut candidates = Vec::with_capacity(3 + sdirs.len());
            candidates.push(cur_dir.join(&rel_neo));
            if base_dir != cur_dir {
                candidates.push(base_dir.join(&rel_neo));
            }
            candidates.push(cur_dir.join(&rel));
            for sd in sdirs.iter() {
                candidates.push(sd.join(&rel_neo));
            }
            for cand in candidates {
                let (Some(parent), Some(name)) = (cand.parent(), cand.file_name()) else {
                    continue;
                };
                let parent = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
                match lookup_dir_entry(dir_cache, parent, name) {
                    Some(false) => {
                        if visited.insert(cand.clone()) {
                            next_wave.push(cand);
                        }
                        break;
                    }
                    Some(true) => {
                        let _ = lookup_dir_entry(dir_cache, &cand, std::ffi::OsStr::new(""));
                        if let Some(Some(map)) = dir_cache.get(&cand) {
                            let mut sub_files: Vec<PathBuf> = map
                                .iter()
                                .filter(|(k, is_dir)| {
                                    !**is_dir
                                        && Path::new(k).extension().and_then(|s| s.to_str())
                                            == Some("neo")
                                })
                                .map(|(k, _)| cand.join(k))
                                .collect();
                            sub_files.sort();
                            for sf in sub_files {
                                if visited.insert(sf.clone()) {
                                    next_wave.push(sf);
                                }
                            }
                        }
                        break;
                    }
                    None => {}
                }
            }
        }
    }

    let mut modules: Vec<(PathBuf, String)> = Vec::new();
    let mut wave: Vec<PathBuf> = Vec::new();
    collect_imports(
        entry_path,
        &entry_text,
        &base_dir,
        &mut std_dirs,
        &mut dir_cache,
        &mut visited,
        &mut seen_imports,
        &mut wave,
    );
    modules.push((entry_path.to_path_buf(), entry_text));

    let max_io_threads = std::thread::available_parallelism()
        .map(|n| n.get())
        .unwrap_or(4)
        .min(8);

    while !wave.is_empty() {
        let loaded: Vec<(PathBuf, std::io::Result<String>)> =
            if wave.len() < 4 || max_io_threads <= 1 {
                wave.into_iter()
                    .map(|p| {
                        let res = std::fs::read_to_string(&p);
                        (p, res)
                    })
                    .collect()
            } else {
                let n_threads = max_io_threads.min(wave.len());
                let chunk_size = wave.len().div_ceil(n_threads);
                let mut results: Vec<(PathBuf, std::io::Result<String>)> =
                    Vec::with_capacity(wave.len());
                std::thread::scope(|s| {
                    let mut chunks = wave.chunks(chunk_size);
                    let first_chunk = chunks.next().unwrap_or(&[]);
                    let handles: Vec<_> = chunks
                        .map(|ch| {
                            s.spawn(move || {
                                let mut out = Vec::with_capacity(ch.len());
                                for p in ch {
                                    out.push((p.clone(), std::fs::read_to_string(p)));
                                }
                                out
                            })
                        })
                        .collect();
                    for p in first_chunk {
                        results.push((p.clone(), std::fs::read_to_string(p)));
                    }
                    for h in handles {
                        results.extend(h.join().unwrap());
                    }
                });
                results
            };

        let mut next_wave: Vec<PathBuf> = Vec::new();
        for (p, res) in loaded {
            match res {
                Ok(text) => {
                    collect_imports(
                        &p,
                        &text,
                        &base_dir,
                        &mut std_dirs,
                        &mut dir_cache,
                        &mut visited,
                        &mut seen_imports,
                        &mut next_wave,
                    );
                    modules.push((p, text));
                }
                Err(_) => {
                    diags.error(
                        Span::DUMMY,
                        "items.use.package",
                        format!("cannot read `{}`", p.display()),
                    );
                }
            }
        }
        wave = next_wave;
    }

    if diags.has_errors() {
        return Err(CompileError::new(SourceMap::new(), diags));
    }
    if modules.len() == 1 {
        let (path, text) = modules.into_iter().next().unwrap();
        return compile_source(&path.display().to_string(), &text, opts);
    }

    // Multi-file flat compilation with exact per-file SourceMap spans.
    let mut sources = SourceMap::new();
    let mut interner = Interner::with_capacity(512);
    let mut all_items: Vec<TopItem> = Vec::new();

    let t_p1 = Instant::now();
    for (path, text) in modules {
        let fid = sources.add_file(path.display().to_string(), text);
        let src_ref = sources.files()[fid.0 as usize].text.as_str();
        let items = scan_top_level(src_ref, 0, src_ref.len(), fid, &mut interner, &mut diags);
        all_items.extend(items);
    }
    let pass1_scan = t_p1.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }

    let index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    compile_multi_files(
        sources,
        index,
        &all_items,
        opts,
        pass1_scan,
        diags,
    )
}

#[cfg(test)]
mod asm_tests {
    use super::*;

    const SAMPLE: &str = r#"
fn helper(a: i32, b: i32) -> i32:
    if a > b:
        return a - b
    return a + b

fn main() -> i32:
    x: i32 = helper(10, 3)
    return x + 1
"#;

    #[test]
    fn emit_asm_matches_bytes_and_resolves_symbols() {
        let mut opt = crate::config::OptConfig::default();
        opt.inline = false;
        for arch in [TargetArch::AArch64, TargetArch::X86_64] {
            let base_opts = CompileOptions {
                target: arch,
                opt,
                aot: true,
                emit_asm: false,
                ..CompileOptions::default()
            };
            let asm_opts = CompileOptions {
                emit_asm: true,
                ..base_opts
            };

            let p_plain = compile_source("test.neo", SAMPLE, base_opts).unwrap();
            let p_asm = compile_source("test.neo", SAMPLE, asm_opts).unwrap();

            assert!(p_plain.asm_funcs.is_empty());
            assert_eq!(p_plain.linked.code, p_asm.linked.code);
            assert_eq!(p_asm.asm_funcs.len(), 2);

            let (_, main_asm) = p_asm
                .asm_funcs
                .iter()
                .find(|(n, _)| n == "main")
                .expect("main asm missing");
            assert!(main_asm.contains(".L0:"));
            assert!(main_asm.contains("ret"));
            assert!(!main_asm.contains("@fn#"));
            match arch {
                TargetArch::AArch64 => assert!(main_asm.contains("bl helper")),
                TargetArch::X86_64 => assert!(main_asm.contains("call helper")),
            }

            let (_, helper_asm) = p_asm
                .asm_funcs
                .iter()
                .find(|(n, _)| n == "helper")
                .expect("helper asm missing");
            assert!(helper_asm.contains(".L0:"));
            assert!(helper_asm.contains("ret"));
        }
    }
}
