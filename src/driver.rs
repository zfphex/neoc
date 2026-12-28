//! Driver: parallel byte-range Pass 1 + lock-free multi-threaded Pass 1.5
//! with L1-hot reusable `WorkerScratch` arenas and `LocalInterner` overlays.

use crate::aarch64::{Arm64EmitScratch, Arm64Enc, Gpr as ArmGpr, emit_arm64_with_mode};
use crate::ast::{AstArena, TopItem, remap_top_item};
use crate::config::{CompileOptions, TargetArch};
use crate::diag::render_diagnostics;
use crate::ir::{IrFunc, VerifyScratch};
#[cfg(any(debug_assertions, test))]
use crate::ir::verify_ir_with;
use crate::lexer::{Tokens, split_top_level_chunks};
use crate::link::{
    CodeBuf, LineEntry, LinkedProgram, RelocKind, WORKER_THUNK_TAG, WorkerCodeChunk,
    jit::JitMemory, link_functions_full, link_worker_chunks,
};
use crate::lower::lower_fn_with_outlining;
use crate::lower::LowerScratch;
use crate::opt::{OptScratch, pass_inline_with, run_ir_opts};
use crate::parser::{ParserScratch, parse_body_with_scratch, scan_top_level};
use crate::regalloc::{
    FramePlan, RegAllocScratch, RegAllocation, TargetDesc, allocate_regs_with_loops,
    plan_frame_into,
};
use crate::sema::{
    FnId, ProgramIndex, SemaScratch, TypedBody, check_body_with_scratch, collect_used_fns_atomic,
    emit_unused_fn_warnings,
};
use crate::span::{DiagBag, FileId, Interner, LocalInterner, SourceMap, Span};
use crate::x86_64::{Gpr as X64Gpr, X64EmitScratch, X64Enc, emit_x64_with_mode};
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
    opt_scratch: &mut OptScratch,
    diags: &mut DiagBag,
) {
    if callees.is_empty() {
        return;
    }
    pass_inline_with(ir, callees, opt_scratch);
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
                    || scratch.ir.insts.iter().any(|i| {
                        matches!(
                            i.op,
                            crate::ir::Op::DataAddr(_)
                                | crate::ir::Op::ObjcSelRef(_)
                                | crate::ir::Op::ObjcClassRef(_)
                                | crate::ir::Op::ExternDataAddr(_)
                        )
                    }))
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
                    match inst.op {
                        crate::ir::Op::DataAddr(crate::ir::DataId(ref mut d))
                        | crate::ir::Op::ObjcSelRef(crate::ir::DataId(ref mut d))
                        | crate::ir::Op::ObjcClassRef(crate::ir::DataId(ref mut d))
                        | crate::ir::Op::ExternDataAddr(crate::ir::DataId(ref mut d)) => {
                            *d += ro_base;
                        }
                        _ => {}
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
    // Take each caller out of `out` temporarily so `pass_inline_with` reads callees in place
    // with zero `Vec<Option<IrFunc>>` snapshot allocations and zero `IrFunc` clones.
    let mut opt_scratch = OptScratch::new();
    for _ in 0..3 {
        let mut any = false;
        for &fi in &inline_fns {
            let calls_inline = out[fi].as_ref().is_some_and(|ir| {
                ir.insts.iter().any(|inst| {
                    matches!(
                        inst.op,
                        crate::ir::Op::Call { target_fn, .. }
                            if target_fn != fi as u32
                                && out.get(target_fn as usize).is_some_and(|s| s.is_some())
                    )
                })
            });
            if !calls_inline {
                continue;
            }
            if let Some(mut ir) = out[fi].take() {
                let before = ir.blocks.len() + ir.insts.len();
                pass_inline_with(&mut ir, &out, &mut opt_scratch);
                if ir.blocks.len() + ir.insts.len() != before {
                    run_ir_opts(&mut ir, &inline_opt, &mut opt_scratch);
                    any = true;
                }
                out[fi] = Some(ir);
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
    pub x64_emit: X64EmitScratch,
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

fn compile_source_multi(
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

    let index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    compile_multi_files(sources, index, &items, opts, pass1_scan, diags, keep_ir)
}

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
        let (prog, _) = compile_source_multi(name, src, opts, false)?;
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
    compile_source_multi(name, src, opts, true)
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
    let mut linked = link_worker_chunks(opts.target, &chunks, num_fns, entry_idx).map_err(|e| {
        diags.error(Span::DUMMY, "link", e);
        CompileError::from_source(name, src, diags.clone())
    })?;
    populate_link_metadata(&index, opts.target_os.mask(), &mut linked);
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
    let (all_items, master_interner) = if let Some((&(start0, end0), rest)) =
        byte_chunks.split_first()
    {
        let (items0, mut master_interner, diags0, rest_results) = if rest.is_empty() {
            let mut local_interner = Interner::with_capacity(1024);
            let mut local_diags = DiagBag::new();
            let items = scan_top_level(
                src,
                start0,
                end0,
                file_id,
                &mut local_interner,
                &mut local_diags,
            );
            (items, local_interner, local_diags, Vec::new())
        } else {
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(rest.len());
                for &(start, end) in rest {
                    handles.push(s.spawn(move || {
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
                    }));
                }
                let mut int0 = Interner::with_capacity(1024);
                let mut d0 = DiagBag::new();
                let items0 = scan_top_level(src, start0, end0, file_id, &mut int0, &mut d0);
                let mut rest_out = Vec::with_capacity(handles.len());
                for h in handles {
                    rest_out.push(h.join().unwrap());
                }
                (items0, int0, d0, rest_out)
            })
        };
        diags = diags0;
        let extra_items: usize = rest_results.iter().map(|(it, _, _)| it.len()).sum();
        let mut all_items = items0;
        all_items.reserve(extra_items);
        for (mut items, local_int, local_diags) in rest_results {
            diags.extend(local_diags);
            let remap = master_interner.merge_from(&local_int);
            for item in &mut items {
                remap_top_item(item, &remap);
            }
            all_items.extend(items);
        }
        (all_items, master_interner)
    } else {
        (Vec::new(), Interner::with_capacity(256))
    };
    let pass1_scan = t_p1.elapsed();
    if diags.has_errors() {
        return Err(diags);
    }

    // --- Pass 1 Sema: Immutable ProgramIndex (TypeMeta + FnSigs) ---
    let t_sema = Instant::now();
    let mut index = ProgramIndex::new(master_interner, opts.profile, opts.target_simd_bytes);
    index.set_target_os(opts.target_os);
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

    if !opts.aot {
        preload_jit_link_libs(&index, opts.target_os.mask());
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

    #[allow(clippy::too_many_arguments)]
    fn run_parallel_worker(
        w: usize,
        workers: usize,
        num_fns: usize,
        batch_size: usize,
        src: &str,
        opts: CompileOptions,
        index_ref: &ProgramIndex,
        inline_irs_ref: &[Option<IrFunc>],
        next_ref: &std::sync::atomic::AtomicUsize,
        used_ref: &[std::sync::atomic::AtomicBool],
    ) -> (WorkerCodeChunk, DiagBag, [Duration; 6], Vec<usize>) {
        let target = TargetDesc::for_arch_os(opts.target, opts.target_os);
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
            let b_start = next_ref.fetch_add(bs, std::sync::atomic::Ordering::Relaxed);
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
                    if (sig.os_mask & opts.target_os.mask()) == 0 {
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
                    chunk.fn_offsets.push((fi, chunk.code.len()));
                    if !opts.aot {
                        let sym_name = index_ref.extern_symbol_name(sig);
                        if !emit_jit_extern_trampoline(opts.target, sym_name, &mut scratch.code)
                            && opts.require_externs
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
                if !asm_target_matches_opts(sig.kind, opts)
                    || (sig.os_mask & opts.target_os.mask()) == 0
                {
                    continue;
                }
                worker_thunks.clear();
                let thunk_base_id = WORKER_THUNK_TAG | (chunk.thunk_offsets.len() as u32);
                scratch.lower.enable_avx2 = opts.use_avx2();
                scratch.lower.target_arch = Some(opts.target);
                scratch.ir.record_meta =
                    sig.contracts.needs_meta() || !scratch.ast.loop_requirements.is_empty();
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

                let emit_res = compile_ir_to_code(
                    &target,
                    &opts,
                    inline_irs_ref,
                    index_ref,
                    &mut scratch,
                    &mut w_diags,
                    if sample { Some(&mut sub) } else { None },
                    16,
                );
                chunk.total_spills += scratch.alloc.num_spills as usize;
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
                    chunk
                        .relocs
                        .push((fn_base + rel.offset as usize, rel.target_fn, rel.kind));
                }

                // Immediately compile any worker-local outlined concurrency thunks
                // (`spawn`, `parallel:`, `par loop`) right after the parent function so
                // PC-relative relocs stay local and Pass 1.5 remains 100% lock-free!
                for mut thunk_ir in worker_thunks.drain(..) {
                    std::mem::swap(&mut scratch.ir, &mut thunk_ir);
                    let t_emit = compile_ir_to_code(
                        &target,
                        &opts,
                        inline_irs_ref,
                        index_ref,
                        &mut scratch,
                        &mut w_diags,
                        None,
                        1,
                    );
                    chunk.total_spills += scratch.alloc.num_spills as usize;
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
                        chunk
                            .relocs
                            .push((t_base + rel.offset as usize, rel.target_fn, rel.kind));
                    }
                }
            }
        }

        (chunk, w_diags, sub, unresolved_externs)
    }

    let worker_outputs: Vec<(WorkerCodeChunk, DiagBag, [Duration; 6], Vec<usize>)> =
        if workers == 1 {
            vec![run_parallel_worker(
                0,
                1,
                num_fns,
                batch_size,
                src,
                opts,
                index_ref,
                inline_irs_ref,
                next_ref,
                used_ref,
            )]
        } else {
            std::thread::scope(|s| {
                let mut handles = Vec::with_capacity(workers - 1);
                for w in 1..workers {
                    handles.push(s.spawn(move || {
                        run_parallel_worker(
                            w,
                            workers,
                            num_fns,
                            batch_size,
                            src,
                            opts,
                            index_ref,
                            inline_irs_ref,
                            next_ref,
                            used_ref,
                        )
                    }));
                }
                let first = run_parallel_worker(
                    0,
                    workers,
                    num_fns,
                    batch_size,
                    src,
                    opts,
                    index_ref,
                    inline_irs_ref,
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
            let fid = sources.add_file(fpath.display().to_string(), text);
            file_pkgs.push(pid);
            file_imports.push(Vec::new());
            let src_ref = sources.files()[fid.0 as usize].text.as_str();
            let items = scan_top_level(src_ref, 0, src_ref.len(), fid, interner, diags);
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
        &mut all_items,
        &mut interner,
        &mut diags,
    );
    let pass1_scan = t_p1.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }

    let mut index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    index.set_target_os(opts.target_os);
    index.configure_packages(file_pkgs, &file_imports);
    let (prog, _) = compile_multi_files(sources, index, &all_items, opts, pass1_scan, diags, false)?;
    Ok(prog)
}

/// Runs mandatory inlining, IR verification (debug/test), IR optimizations,
/// register allocation, frame planning, and machine code emission into `scratch.code`.
#[allow(clippy::too_many_arguments)]
fn compile_ir_to_code(
    target: &TargetDesc,
    opts: &CompileOptions,
    inline_irs: &[Option<IrFunc>],
    index: &ProgramIndex,
    scratch: &mut WorkerScratch,
    diags: &mut DiagBag,
    mut sub: Option<&mut [Duration; 6]>,
    sample_mult: u32,
) -> Result<(), String> {
    let t3 = if sub.is_some() { Some(Instant::now()) } else { None };
    if opts.opt.inline {
        inline_required(&mut scratch.ir, inline_irs, index, &mut scratch.opt, diags);
    }
    #[cfg(any(debug_assertions, test))]
    if let Err(e) = verify_ir_with(&scratch.ir, &mut scratch.verify) {
        panic!("IR verifier failed: {e}\n{}", scratch.ir.dump());
    }
    run_ir_opts(&mut scratch.ir, &opts.opt, &mut scratch.opt);
    if let (Some(t), Some(s)) = (t3, sub.as_deref_mut()) {
        s[3] += t.elapsed() * sample_mult;
    }

    let t4 = if sub.is_some() { Some(Instant::now()) } else { None };
    allocate_regs_with_loops(
        &scratch.ir,
        target,
        &opts.opt,
        scratch.opt.loop_forest(),
        &mut scratch.ra_scratch,
        &mut scratch.alloc,
    );
    plan_frame_into(
        &scratch.ir,
        target,
        &scratch.alloc,
        &opts.opt,
        scratch.opt.loop_forest(),
        &mut scratch.ra_scratch,
        &mut scratch.frame,
    );
    if let (Some(t), Some(s)) = (t4, sub.as_deref_mut()) {
        s[4] += t.elapsed() * sample_mult;
    }

    let t5 = if sub.is_some() { Some(Instant::now()) } else { None };
    let res = match opts.target {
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
            &mut scratch.x64_emit,
            &mut scratch.code,
        ),
    };
    if let (Some(t), Some(s)) = (t5, sub) {
        s[5] += t.elapsed() * sample_mult;
    }
    res
}

fn remap_worker_relocs(buf: &mut CodeBuf, inline_ro_len: u32, ro_base: u32, thunk_base: u32) {
    for r in buf.relocs_mut() {
        if matches!(
            r.kind,
            RelocKind::Arm64DataAdr
                | RelocKind::X86DataRipRel32
                | RelocKind::Arm64ObjcSelRef
                | RelocKind::X86ObjcSelRef
                | RelocKind::Arm64ObjcClassRef
                | RelocKind::X86ObjcClassRef
                | RelocKind::Arm64ExternDataGot
                | RelocKind::X86ExternDataGot
        ) {
            if r.target_fn >= inline_ro_len {
                r.target_fn = ro_base + (r.target_fn - inline_ro_len);
            }
        } else if matches!(
            r.kind,
            RelocKind::X86Rel32
                | RelocKind::Arm64Branch26
                | RelocKind::Arm64FnAdr
                | RelocKind::X86FnRipRel32
        ) && (r.target_fn & WORKER_THUNK_TAG) != 0
        {
            r.target_fn = thunk_base + (r.target_fn & !WORKER_THUNK_TAG);
        }
    }
}

/// Shared Pass 1.5 + codegen + link pipeline for single-file and multi-file compilations
/// (`compile_source`, `compile_source_with_ir`, `compile_package`, and `compile_file`).
fn compile_multi_files(
    sources: SourceMap,
    mut index: ProgramIndex,
    all_items: &[TopItem],
    opts: CompileOptions,
    pass1_scan: Duration,
    mut diags: DiagBag,
    keep_ir: bool,
) -> Result<(CompiledProgram, Vec<IrFunc>), CompileError> {
    let file_srcs: Vec<&str> = sources.files().iter().map(|f| f.text.as_str()).collect();
    index.set_target_os(opts.target_os);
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
    if !opts.aot {
        preload_jit_link_libs(&index, opts.target_os.mask());
    }

    let t_cg = Instant::now();
    let num_fns = index.fns.len();
    let num_user_fns = num_fns as u32;
    let mut rodata: Vec<Vec<u8>> = Vec::new();
    let inline_irs = precompile_inline_irs(&index, &file_srcs, opts, &mut rodata, true);
    let inline_ro_len = rodata.len() as u32;

    let workers = if keep_ir || num_fns < 16 {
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
        keep_ir: bool,
        index_ref: &ProgramIndex,
        file_srcs_ref: &[&str],
        inline_irs_ref: &[Option<IrFunc>],
        fn_order_ref: &[usize],
        next_ref: &std::sync::atomic::AtomicUsize,
        used_ref: &[std::sync::atomic::AtomicBool],
    ) -> (
        Vec<(usize, CodeBuf, (u32, u16))>,
        Vec<CodeBuf>,
        Vec<(usize, IrFunc)>,
        Vec<IrFunc>,
        Vec<Vec<u8>>,
        DiagBag,
        Vec<crate::inspect::FnLoweringReport>,
        Vec<usize>,
        usize,
        [Duration; 6],
    ) {
        let target = TargetDesc::for_arch_os(opts.target, opts.target_os);
        let mut scratch = WorkerScratch::new();
        if opts.emit_asm {
            scratch.code.enable_asm();
        }
        if opts.inspect {
            scratch.code.enable_inspect();
        }
        let mut local_interner = LocalInterner::new(&index_ref.interner);
        let est_fns = num_fns.div_ceil(workers);
        let mut w_fns: Vec<(usize, CodeBuf, (u32, u16))> = Vec::with_capacity(est_fns);
        let mut w_thunk_bufs: Vec<CodeBuf> = Vec::new();
        let mut w_fn_irs: Vec<(usize, IrFunc)> = if keep_ir {
            Vec::with_capacity(est_fns)
        } else {
            Vec::new()
        };
        let mut w_thunk_irs: Vec<IrFunc> = Vec::new();
        let mut w_thunks: Vec<IrFunc> = Vec::new();
        let mut w_rodata: Vec<Vec<u8>> = Vec::new();
        let mut w_diags = DiagBag::new();
        let mut w_inspect = Vec::new();
        let mut w_unresolved: Vec<usize> = Vec::new();
        let mut w_spills = 0usize;
        let mut sub = [Duration::ZERO; 6];
        let sample_worker = w == 0;
        let sample_stride = num_fns >= 64;
        let sample_mult: u32 = if sample_stride { 16 } else { 1 };
        let mut w_fn_idx = 0usize;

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
                if !opts.aot && (sig.os_mask & opts.target_os.mask()) != 0 {
                    let sym_name = index_ref.extern_symbol_name(sig);
                    if !emit_jit_extern_trampoline(opts.target, sym_name, &mut ext_buf)
                        && opts.require_externs
                    {
                        w_unresolved.push(fi);
                    }
                }
                w_fns.push((fi, ext_buf, (0, 0)));
                continue;
            }

            scratch.clear();
            local_interner.clear();
            let sample = sample_worker && (!sample_stride || (w_fn_idx & 15) == 0);
            w_fn_idx += 1;

            let t0 = if sample { Some(Instant::now()) } else { None };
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
                sub[0] += t.elapsed() * sample_mult;
            }
            let parse_err = scratch.diags.has_errors();
            if !scratch.diags.items().is_empty() {
                w_diags.extend(std::mem::take(&mut scratch.diags));
            }
            if parse_err {
                continue;
            }

            let t1 = if sample { Some(Instant::now()) } else { None };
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
                sub[1] += t.elapsed() * sample_mult;
            }
            let sema_err = scratch.diags.has_errors();
            if !scratch.diags.items().is_empty() {
                w_diags.extend(std::mem::take(&mut scratch.diags));
            }
            if sema_err {
                continue;
            }
            if !asm_target_matches_opts(sig.kind, opts)
                || (sig.os_mask & opts.target_os.mask()) == 0
            {
                continue;
            }

            let contracts = sig.contracts;
            w_thunks.clear();
            let thunk_base_id = if keep_ir {
                (num_fns + w_thunk_bufs.len()) as u32
            } else {
                WORKER_THUNK_TAG | (w_thunk_bufs.len() as u32)
            };
            scratch.lower.enable_avx2 = opts.use_avx2();
            scratch.lower.target_arch = Some(opts.target);
            scratch.ir.record_meta = opts.inspect
                || contracts.needs_meta()
                || !scratch.ast.loop_requirements.is_empty();
            let t2 = if sample { Some(Instant::now()) } else { None };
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
            if inline_ro_len != 0 && !w_rodata.is_empty() {
                for inst in &mut scratch.ir.insts {
                    match inst.op {
                        crate::ir::Op::DataAddr(crate::ir::DataId(ref mut d))
                        | crate::ir::Op::ObjcSelRef(crate::ir::DataId(ref mut d))
                        | crate::ir::Op::ObjcClassRef(crate::ir::DataId(ref mut d))
                        | crate::ir::Op::ExternDataAddr(crate::ir::DataId(ref mut d)) => {
                            *d += inline_ro_len;
                        }
                        _ => {}
                    }
                }
                for t in &mut w_thunks {
                    for inst in &mut t.insts {
                        match inst.op {
                            crate::ir::Op::DataAddr(crate::ir::DataId(ref mut d))
                            | crate::ir::Op::ObjcSelRef(crate::ir::DataId(ref mut d))
                            | crate::ir::Op::ObjcClassRef(crate::ir::DataId(ref mut d))
                            | crate::ir::Op::ExternDataAddr(crate::ir::DataId(ref mut d)) => {
                                *d += inline_ro_len;
                            }
                            _ => {}
                        }
                    }
                }
            }
            if let Some(t) = t2 {
                sub[2] += t.elapsed() * sample_mult;
            }

            let emit_res = compile_ir_to_code(
                &target,
                &opts,
                inline_irs_ref,
                index_ref,
                &mut scratch,
                &mut w_diags,
                if sample { Some(&mut sub) } else { None },
                sample_mult,
            );
            match emit_res {
                Ok(()) => {
                    if keep_ir {
                        w_fn_irs.push((fi, scratch.ir.clone()));
                    }
                    w_spills += scratch.alloc.num_spills as usize;
                    let stat = (scratch.code.len() as u32, scratch.alloc.num_spills);
                    crate::inspect::check_loop_contracts(
                        &scratch.ast,
                        &scratch.ir,
                        &scratch.alloc,
                        &mut w_diags,
                    );
                    if opts.inspect {
                        let fname = index_ref.interner.resolve(sig.name).to_string();
                        let mut rep = crate::inspect::build_fn_report(
                            fname,
                            fi as u32,
                            sig.header_span,
                            &scratch.ir,
                            &target,
                            &scratch.alloc,
                            &scratch.frame,
                            &mut scratch.code,
                        );
                        rep.elisions = crate::inspect::collect_elision_summary(
                            index_ref,
                            &scratch.ast,
                            &scratch.typed,
                        );
                        crate::inspect::check_codegen_contracts(sig, &rep, &mut w_diags);
                        w_inspect.push(rep);
                    } else if contracts.needs_inspect() {
                        crate::inspect::check_codegen_contracts_fast(
                            sig,
                            index_ref.interner.resolve(sig.name),
                            &scratch.ir,
                            &scratch.alloc,
                            scratch.code.len() as u32,
                            &mut w_diags,
                        );
                    }
                    w_fns.push((fi, scratch.code.take_emitted(), stat));
                }
                Err(e) => w_diags.error(sig.header_span, "codegen.emit", e),
            }

            for mut thunk_ir in w_thunks.drain(..) {
                std::mem::swap(&mut scratch.ir, &mut thunk_ir);
                let t_emit = compile_ir_to_code(
                    &target,
                    &opts,
                    inline_irs_ref,
                    index_ref,
                    &mut scratch,
                    &mut w_diags,
                    None,
                    1,
                );
                if keep_ir {
                    w_thunk_irs.push(scratch.ir.clone());
                }
                match t_emit {
                    Ok(()) => {
                        w_spills += scratch.alloc.num_spills as usize;
                        w_thunk_bufs.push(scratch.code.take_emitted());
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
            w_fn_irs,
            w_thunk_irs,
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
            keep_ir,
            index_ref,
            file_srcs_ref,
            inline_irs_ref,
            fn_order_ref,
            next_ref,
            used_ref,
        )]
    } else {
        std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers - 1);
            for w in 1..workers {
                handles.push(s.spawn(move || {
                    run_multi_worker(
                        w,
                        workers,
                        num_fns,
                        inline_ro_len,
                        opts,
                        keep_ir,
                        index_ref,
                        file_srcs_ref,
                        inline_irs_ref,
                        fn_order_ref,
                        next_ref,
                        used_ref,
                    )
                }));
            }
            let first = run_multi_worker(
                0,
                workers,
                num_fns,
                inline_ro_len,
                opts,
                keep_ir,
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
    let mut ir_funcs: Vec<IrFunc> = if keep_ir {
        (0..num_fns).map(|_| IrFunc::new()).collect()
    } else {
        Vec::new()
    };
    let mut all_thunk_irs: Vec<IrFunc> = Vec::new();
    let mut inspect_reports = Vec::new();
    let mut fn_stats = vec![(0u32, 0u16); num_fns];
    let mut total_spills = 0usize;
    let mut unresolved_externs: Vec<usize> = Vec::new();
    let p15_sub = worker_outputs.first().map(|x| x.9).unwrap_or_default();

    for (
        w_fns,
        mut w_thunk_bufs,
        w_fn_irs,
        w_thunk_irs,
        w_rodata,
        w_diags,
        w_inspect,
        w_unresolved,
        w_spills,
        _,
    ) in worker_outputs
    {
        let ro_base = rodata.len() as u32;
        let thunk_base = num_user_fns + all_thunk_bufs.len() as u32;
        let need_remap = inline_ro_len != 0 || ro_base != 0 || !w_thunk_bufs.is_empty();
        for (fi, mut buf, stat) in w_fns {
            if need_remap {
                remap_worker_relocs(&mut buf, inline_ro_len, ro_base, thunk_base);
            }
            fn_bufs[fi] = buf;
            fn_stats[fi] = stat;
        }
        if need_remap {
            for buf in &mut w_thunk_bufs {
                remap_worker_relocs(buf, inline_ro_len, ro_base, thunk_base);
            }
        }
        rodata.extend(w_rodata);
        all_thunk_bufs.extend(w_thunk_bufs);
        if keep_ir {
            for (fi, ir) in w_fn_irs {
                ir_funcs[fi] = ir;
            }
            all_thunk_irs.extend(w_thunk_irs);
        }
        diags.extend(w_diags);
        inspect_reports.extend(w_inspect);
        unresolved_externs.extend(w_unresolved);
        total_spills += w_spills;
    }
    fn_bufs.extend(all_thunk_bufs);
    if keep_ir {
        ir_funcs.extend(all_thunk_irs);
    }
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
    let extern_fn_names: Vec<Option<&str>> = index
        .fns
        .iter()
        .map(|f| {
            if f.is_extern && (f.os_mask & opts.target_os.mask()) != 0 {
                Some(index.extern_symbol_name(f))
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
    populate_link_metadata(&index, opts.target_os.mask(), &mut linked);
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
                p15_sub,
            },
            diags,
        },
        ir_funcs,
    ))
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
        let bytes = text.as_bytes();
        let mut pos = if bytes.starts_with(&[0xEF, 0xBB, 0xBF]) {
            3usize
        } else {
            0usize
        };
        while pos < bytes.len() {
            let nl = crate::lexer::find_newline(bytes, pos);
            if !bytes[pos..nl].starts_with(b"use ") {
                pos = nl + 1;
                continue;
            }
            let rest = text[pos + 4..nl].trim();
            pos = nl + 1;
            let path_part = rest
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
            let mut valid_path = true;
            for seg in path_part.split('.') {
                let seg = seg.trim();
                let sb = seg.as_bytes();
                if sb.is_empty()
                    || !(sb[0].is_ascii_alphabetic() || sb[0] == b'_')
                    || !sb.iter().all(|&b| b.is_ascii_alphanumeric() || b == b'_')
                {
                    valid_path = false;
                    break;
                }
                rel.push(seg);
            }
            if !valid_path || rel.as_os_str().is_empty() {
                continue;
            }
            let rel_neo = rel.with_extension("neo");
            let mut candidates: Vec<(PathBuf, bool)> = Vec::with_capacity(3 + sdirs.len());
            candidates.push((cur_dir.join(&rel_neo), false));
            if base_dir != cur_dir {
                candidates.push((base_dir.join(&rel_neo), false));
            }
            candidates.push((cur_dir.join(&rel), true));
            for sd in sdirs.iter() {
                candidates.push((sd.join(&rel_neo), false));
            }
            for (cand, dir_only) in candidates {
                let (Some(parent), Some(name)) = (cand.parent(), cand.file_name()) else {
                    continue;
                };
                let parent = if parent.as_os_str().is_empty() {
                    Path::new(".")
                } else {
                    parent
                };
                match lookup_dir_entry(dir_cache, parent, name) {
                    Some(false) if !dir_only => {
                        if visited.insert(cand.clone()) {
                            next_wave.push(cand);
                        }
                        break;
                    }
                    Some(false) => {}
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
    for (path, text) in modules {
        sources.add_file(path.display().to_string(), text);
    }
    let num_files = sources.files().len();
    let total_bytes: usize = sources.files().iter().map(|f| f.text.len()).sum();

    let t_p1 = Instant::now();
    let (interner, all_items) = if num_files < 4 || total_bytes < 64 * 1024 {
        let mut interner = Interner::with_capacity(512);
        let mut all_items: Vec<TopItem> = Vec::new();
        for (i, sf) in sources.files().iter().enumerate() {
            let items = scan_top_level(
                sf.text.as_str(),
                0,
                sf.text.len(),
                FileId(i as u32),
                &mut interner,
                &mut diags,
            );
            all_items.extend(items);
        }
        (interner, all_items)
    } else {
        fn scan_file_range(
            files: &[crate::span::SourceFile],
            start: usize,
            end: usize,
        ) -> (Vec<TopItem>, Interner, DiagBag) {
            let mut local_int = Interner::with_capacity(512);
            let mut local_diags = DiagBag::new();
            let mut items = Vec::new();
            for (i, sf) in files[start..end].iter().enumerate() {
                let f_items = scan_top_level(
                    sf.text.as_str(),
                    0,
                    sf.text.len(),
                    FileId((start + i) as u32),
                    &mut local_int,
                    &mut local_diags,
                );
                items.extend(f_items);
            }
            (items, local_int, local_diags)
        }

        let files = sources.files();
        let workers = std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(4)
            .min(num_files);
        let chunk_size = num_files.div_ceil(workers);
        let (items0, mut master_int, diags0, rest) = std::thread::scope(|s| {
            let mut handles = Vec::with_capacity(workers - 1);
            let mut start = chunk_size;
            while start < num_files {
                let end = (start + chunk_size).min(num_files);
                handles.push(s.spawn(move || scan_file_range(files, start, end)));
                start = end;
            }
            let (items0, int0, d0) = scan_file_range(files, 0, chunk_size.min(num_files));
            let mut rest = Vec::with_capacity(handles.len());
            for h in handles {
                rest.push(h.join().unwrap());
            }
            (items0, int0, d0, rest)
        });
        diags.extend(diags0);
        let extra: usize = rest.iter().map(|(it, _, _)| it.len()).sum();
        let mut all_items = items0;
        all_items.reserve(extra);
        for (mut items, local_int, local_diags) in rest {
            diags.extend(local_diags);
            let remap = master_int.merge_from(&local_int);
            for item in &mut items {
                remap_top_item(item, &remap);
            }
            all_items.extend(items);
        }
        (master_int, all_items)
    };
    let pass1_scan = t_p1.elapsed();
    if diags.has_errors() {
        return Err(CompileError::new(sources, diags));
    }

    let index = ProgramIndex::new(interner, opts.profile, opts.target_simd_bytes);
    let (prog, _) = compile_multi_files(sources, index, &all_items, opts, pass1_scan, diags, false)?;
    Ok(prog)
}

fn c_type_for_abi(index: &ProgramIndex, tid: crate::sema::TypeId) -> Option<String> {
    let tid = index.peel_distinct(tid);
    Some(match tid {
        crate::sema::TypeId::VOID => "void".to_string(),
        crate::sema::TypeId::BOOL => "bool".to_string(),
        crate::sema::TypeId::I8 => "int8_t".to_string(),
        crate::sema::TypeId::U8 => "uint8_t".to_string(),
        crate::sema::TypeId::I16 => "int16_t".to_string(),
        crate::sema::TypeId::U16 => "uint16_t".to_string(),
        crate::sema::TypeId::I32 => "int32_t".to_string(),
        crate::sema::TypeId::U32 => "uint32_t".to_string(),
        crate::sema::TypeId::I64 => "int64_t".to_string(),
        crate::sema::TypeId::U64 => "uint64_t".to_string(),
        crate::sema::TypeId::F32 => "float".to_string(),
        crate::sema::TypeId::F64 => "double".to_string(),
        crate::sema::TypeId::CSTR => "const char*".to_string(),
        crate::sema::TypeId::WSTR => "const uint16_t*".to_string(),
        _ => match &index.type_meta(tid).kind {
            crate::sema::TypeKind::Ptr { elem, is_mut }
            | crate::sema::TypeKind::Slice { elem, is_mut } => {
                let inner = c_type_for_abi(index, *elem).unwrap_or_else(|| "void".to_string());
                if *is_mut {
                    format!("{inner}*")
                } else {
                    format!("const {inner}*")
                }
            }
            crate::sema::TypeKind::Option(inner) => c_type_for_abi(index, *inner)?,
            crate::sema::TypeKind::Result(_, err_ty) => c_type_for_abi(index, *err_ty)?,
            crate::sema::TypeKind::Struct(sm) => sm
                .abi_verify
                .as_ref()
                .and_then(|(_, cn)| cn.clone())
                .unwrap_or_else(|| index.interner.resolve(index.type_meta(tid).name).to_string()),
            crate::sema::TypeKind::Enum(em) => c_type_for_abi(index, em.repr_ty)?,
            crate::sema::TypeKind::Flags(fm) => c_type_for_abi(index, fm.repr_ty)?,
            crate::sema::TypeKind::Com(_) | crate::sema::TypeKind::ComRef(_) | crate::sema::TypeKind::Id(_) | crate::sema::TypeKind::Objc(_) => {
                "void*".to_string()
            }
            _ => return None,
        },
    })
}

/// Generates a single batched C++20 `static_assert` verification unit for all active-OS
/// `@abi_verify(...)` structs, `extern:` functions, and `vtable`s (`ffi.verify`).
pub fn generate_abi_verify_cpp(index: &ProgramIndex) -> (String, usize) {
    use std::fmt::Write as _;
    let active_os = index.target_os.mask();
    let mut headers: Vec<String> = Vec::new();
    let mut checks = String::new();
    let mut count = 0usize;

    let mut add_header = |h: &str| {
        if !headers.iter().any(|x| x == h) {
            headers.push(h.to_string());
        }
    };

    for tm in &index.types {
        match &tm.kind {
            crate::sema::TypeKind::Struct(sm) if (sm.os_mask & active_os) != 0 => {
                if let Some((hdr, cname_opt)) = &sm.abi_verify {
                    add_header(hdr);
                    let c_ty = cname_opt
                        .as_deref()
                        .unwrap_or_else(|| index.interner.resolve(tm.name));
                    let _ = writeln!(
                        checks,
                        "static_assert(sizeof({c_ty}) == {}, \"sizeof mismatch for {c_ty}\");",
                        tm.size
                    );
                    let _ = writeln!(
                        checks,
                        "static_assert(alignof({c_ty}) == {}, \"alignof mismatch for {c_ty}\");",
                        tm.align
                    );
                    for f in &sm.fields {
                        if f.flex_len_field.is_some() {
                            continue;
                        }
                        let fname = f
                            .cname
                            .as_deref()
                            .unwrap_or_else(|| index.interner.resolve(f.name));
                        let fsize = index.type_meta(f.ty).size;
                        let _ = writeln!(
                            checks,
                            "static_assert(offsetof({c_ty}, {fname}) == {}, \"offsetof mismatch for {c_ty}::{fname}\");",
                            f.offset
                        );
                        let _ = writeln!(
                            checks,
                            "static_assert(sizeof((({c_ty}*)0)->{fname}) == {}, \"field size mismatch for {c_ty}::{fname}\");",
                            fsize
                        );
                    }
                    count += 1;
                }
            }
            crate::sema::TypeKind::Vtable(vm) if (vm.os_mask & active_os) != 0 => {
                if let Some((hdr, cname_opt)) = &vm.abi_verify {
                    add_header(hdr);
                    let c_ty = cname_opt
                        .as_deref()
                        .unwrap_or_else(|| index.interner.resolve(tm.name));
                    let _ = writeln!(
                        checks,
                        "static_assert(sizeof({c_ty}*) == 8, \"vtable pointer size for {c_ty}\");"
                    );
                    if vm.mode == crate::sema::VtableMode::Inline {
                        let _ = writeln!(
                            checks,
                            "static_assert(sizeof({c_ty}) == {}, \"sizeof mismatch for inline vtable {c_ty}\");",
                            tm.size
                        );
                        for slot in &vm.slots {
                            let sname = slot
                                .fn_id
                                .and_then(|fid| index.fns[fid.0 as usize].cname.as_deref())
                                .unwrap_or_else(|| index.interner.resolve(slot.name));
                            let _ = writeln!(
                                checks,
                                "static_assert(offsetof({c_ty}, {sname}) == {}, \"slot offset mismatch for {c_ty}::{sname}\");",
                                slot.offset
                            );
                        }
                    } else {
                        for slot in &vm.slots {
                            if slot.is_field {
                                continue;
                            }
                            let sname = slot
                                .fn_id
                                .and_then(|fid| index.fns[fid.0 as usize].cname.as_deref())
                                .unwrap_or_else(|| index.interner.resolve(slot.name));
                            let _ = writeln!(
                                checks,
                                "static_assert(&{c_ty}::{sname} != nullptr, \"COM method {c_ty}::{sname} missing\");"
                            );
                        }
                    }
                    count += 1;
                }
            }
            _ => {}
        }
    }

    for sig in &index.fns {
        if sig.is_extern && sig.owner_type.is_none() && (sig.os_mask & active_os) != 0 {
            if let Some((hdr, _)) = &sig.abi_verify {
                add_header(hdr);
                let sym = index.extern_symbol_name(sig);
                let ret_c = c_type_for_abi(index, sig.ret_ty);
                let params_c: Option<Vec<String>> = sig
                    .params
                    .iter()
                    .map(|p| c_type_for_abi(index, p.ty))
                    .collect();
                if let (Some(rc), Some(pc)) = (ret_c, params_c) {
                    let plist = pc.join(", ");
                    let _ = writeln!(
                        checks,
                        "static_assert(std::is_invocable_r_v<{rc}, decltype(&{sym}){}{plist}>, \"extern signature mismatch for {sym}\");",
                        if plist.is_empty() { "" } else { ", " }
                    );
                } else {
                    let _ = writeln!(
                        checks,
                        "static_assert(&{sym} != nullptr, \"extern symbol {sym} missing in {hdr}\");"
                    );
                }
                count += 1;
            }
        }
    }

    let mut out = String::new();
    out.push_str("#include <cstddef>\n#include <cstdint>\n#include <type_traits>\n");
    for h in &headers {
        let _ = writeln!(out, "#include <{h}>");
    }
    out.push('\n');
    out.push_str(&checks);
    (out, count)
}

fn preload_jit_link_libs(index: &ProgramIndex, active_os: u8) {
    let mut seen: Vec<String> = Vec::new();
    let mut try_load = |raw: &str| {
        if seen.iter().any(|s| s == raw) {
            return;
        }
        seen.push(raw.to_string());
        #[cfg(target_os = "macos")]
        let resolved = crate::link::resolve_macho_link_path(raw);
        #[cfg(target_os = "windows")]
        let resolved = if raw.ends_with(".dll") || raw.ends_with(".DLL") {
            raw.to_string()
        } else {
            format!("{raw}.dll")
        };
        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        let resolved = raw.to_string();
        let _ = crate::runtime::load_dynamic_library(&resolved);
    };
    for sig in &index.fns {
        if (sig.os_mask & active_os) != 0 {
            for ls in &sig.link_libs {
                try_load(&ls.target);
            }
        }
    }
    for es in &index.extern_statics {
        if (es.os_mask & active_os) != 0 {
            for ls in &es.link_libs {
                try_load(&ls.target);
            }
        }
    }
    for tm in &index.types {
        if let crate::sema::TypeKind::ObjcClass(om) = &tm.kind
            && (om.os_mask & active_os) != 0
        {
            for ls in &om.link_libs {
                try_load(&ls.target);
            }
        }
    }
}

fn push_link_lib(link_libs: &mut Vec<(String, bool)>, target: &str, weak: bool) {
    if let Some(existing) = link_libs.iter_mut().find(|(t, _)| t == target) {
        existing.1 &= weak; // strong wins over weak
    } else {
        link_libs.push((target.to_string(), weak));
    }
}

fn populate_link_metadata(
    index: &ProgramIndex,
    active_os: u8,
    linked: &mut crate::link::LinkedProgram,
) {
    // Map extern symbol name -> first `@link("target")` on that active-OS extern fn.
    let mut sym_to_lib: std::collections::HashMap<String, String> = std::collections::HashMap::new();
    for sig in &index.fns {
        if (sig.os_mask & active_os) != 0 {
            for ls in &sig.link_libs {
                push_link_lib(&mut linked.link_libs, &ls.target, ls.weak);
            }
            if sig.is_extern
                && let Some(first_lib) = sig.link_libs.first()
            {
                let sym_name = index.extern_symbol_name(sig).to_string();
                sym_to_lib.insert(sym_name, first_lib.target.clone());
            }
            if let Some(sel) = &sig.objc_sel {
                if !linked.objc_selectors.contains(sel) {
                    linked.objc_selectors.push(sel.clone());
                }
            }
        }
    }
    for es in &index.extern_statics {
        if (es.os_mask & active_os) != 0 {
            for ls in &es.link_libs {
                push_link_lib(&mut linked.link_libs, &ls.target, ls.weak);
            }
            if let Some(first_lib) = es.link_libs.first() {
                let sym_name = es
                    .cname
                    .as_deref()
                    .unwrap_or_else(|| index.interner.resolve(es.name))
                    .to_string();
                sym_to_lib.insert(sym_name, first_lib.target.clone());
            }
        }
    }
    // Bind AOT `ImportEntry` items to their declared `@link(...)` library/framework/DLL.
    for imp in &mut linked.imports {
        if imp.lib == crate::link::ImportLib::System
            && let Some(target_lib) = sym_to_lib.get(&imp.name)
        {
            imp.lib = crate::link::ImportLib::Named(target_lib.clone());
        }
    }
    for (ti, tm) in index.types.iter().enumerate() {
        if let crate::sema::TypeKind::ObjcClass(om) = &tm.kind
            && (om.os_mask & active_os) != 0
        {
            for ls in &om.link_libs {
                push_link_lib(&mut linked.link_libs, &ls.target, ls.weak);
            }
            // Only foreign ObjC classes (not Neolang-defined subclasses with bodies or `@ivar`)
            // have external `_OBJC_CLASS_$_<Name>` symbols in `__DATA,__objc_classrefs`.
            let tid = crate::sema::TypeId(ti as u32);
            let is_subclass = om.ivar_ty.is_some()
                || index
                    .objc_impl_fns
                    .iter()
                    .any(|&fid| index.fns[fid.0 as usize].objc_owner == Some(tid));
            if !is_subclass {
                let cname = index.interner.resolve(tm.name).to_string();
                if !linked.objc_classes.iter().any(|(c, _)| c == &cname) {
                    linked
                        .objc_classes
                        .push((cname, om.link_libs.first().map(|l| l.target.clone())));
                }
            }
        }
    }
    if (!linked.objc_selectors.is_empty()
        || !linked.objc_classes.is_empty()
        || !linked.objc_selref_patches.is_empty()
        || !linked.objc_classref_patches.is_empty())
        && (active_os & crate::config::OS_MACOS) != 0
    {
        push_link_lib(&mut linked.link_libs, "libobjc.A.dylib", false);
    }
}

/// Runs sidecar C++ ABI verification (`neoc test --verify-abi`) in a single host compiler invocation.
pub fn run_abi_verify(index: &ProgramIndex, include_dirs: &[String]) -> Result<usize, String> {
    let (cpp_src, count) = generate_abi_verify_cpp(index);
    if count == 0 {
        return Ok(0);
    }
    #[cfg(windows)]
    {
        use std::sync::atomic::{AtomicU64, Ordering};
        static ABI_SEQ: AtomicU64 = AtomicU64::new(0);
        let seq = ABI_SEQ.fetch_add(1, Ordering::Relaxed);
        let tmp = std::env::temp_dir()
            .join(format!("neoc_abi_verify_{}_{seq}.cpp", std::process::id()));
        std::fs::write(&tmp, &cpp_src)
            .map_err(|e| format!("failed to write temp C++ file: {e}"))?;
        let candidates: &[(&str, bool)] = &[
            ("cl.exe", true),
            ("clang-cl.exe", true),
            ("clang++.exe", false),
            ("g++.exe", false),
        ];
        let mut out_res = None;
        for &(exe, is_msvc) in candidates {
            let mut cmd = std::process::Command::new(exe);
            if is_msvc {
                cmd.args(["/nologo", "/std:c++20", "/Zs", "/TP", "/D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"]);
                for dir in include_dirs {
                    cmd.arg(format!("/I{dir}"));
                }
            } else {
                cmd.args(["-x", "c++", "-std=c++20", "-fsyntax-only", "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH"]);
                for dir in include_dirs {
                    cmd.arg(format!("-I{dir}"));
                }
            }
            cmd.arg(&tmp);
            match cmd.output() {
                Ok(output) => {
                    out_res = Some(Ok(output));
                    break;
                }
                Err(e) if e.kind() == std::io::ErrorKind::NotFound => continue,
                Err(e) => {
                    out_res = Some(Err(format!("failed to invoke `{exe}` for `@abi_verify`: {e}")));
                    break;
                }
            }
        }
        let _ = std::fs::remove_file(&tmp);
        let output = match out_res {
            Some(Ok(o)) => o,
            Some(Err(e)) => return Err(e),
            None => {
                return Err(
                    "failed to invoke host C++ compiler for `@abi_verify`: tried `cl.exe`, `clang-cl.exe`, `clang++.exe`, `g++.exe`"
                        .to_string(),
                );
            }
        };
        if !output.status.success() {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("ABI verification failed:\n{stdout}{stderr}"));
        }
        return Ok(count);
    }
    #[cfg(not(windows))]
    {
        let mut cmd = std::process::Command::new("c++");
        cmd.args(["-x", "c++", "-std=c++20", "-fsyntax-only"]);
        for dir in include_dirs {
            cmd.arg(format!("-I{dir}"));
        }
        cmd.arg("-")
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped());
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to invoke host `c++` compiler: {e}"))?;
        if let Some(mut stdin) = child.stdin.take() {
            use std::io::Write;
            stdin
                .write_all(cpp_src.as_bytes())
                .map_err(|e| format!("failed to pipe C++ source to `c++`: {e}"))?;
        }
        let output = child
            .wait_with_output()
            .map_err(|e| format!("failed to wait for host `c++` compiler: {e}"))?;
        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!("ABI verification failed:\n{stderr}"));
        }
        Ok(count)
    }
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
