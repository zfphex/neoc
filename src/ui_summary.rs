//! Selective `collect_ui_summaries` Pre-Pass.
//!
//! Runs directly alongside `precompile_inline_irs` in `driver.rs`:
//! - Returns an empty `Vec` immediately (**0.00% cost**) when `!index.has_ui_fns`.
//! - Traverses a worklist starting at all `@ui` functions and following callees that accept
//!   `Ui`, `@state`, or `Table[T]`.
//! - Reuses a single `ParserScratch` / `AstArena` / `SemaScratch` / `TypedBody` (zero retained
//!   per-function ASTs or typed bodies!).
//! - Computes transitive `FnUiSummary` (24B per `FnId`) via iterative Tarjan SCC in O(V + E).

use crate::ast::{AstArena, ExprKind, IdRange, StmtKind};
use crate::lexer::Tokens;
use crate::parser::{ParserScratch, parse_body_with_scratch};
use crate::sema::{
    FnId, ProgramIndex, ResolvedCall, SemaScratch, TypeKind, TypedBody, UiFnKind,
    check_body_with_scratch,
};
use crate::span::{DiagBag, LocalInterner};

/// Summary flags packed into `FnUiSummary::flags`.
pub const UI_SUMMARY_IS_UI_FN: u32 = 1 << 0;
pub const UI_SUMMARY_ALWAYS: u32 = 1 << 1;
pub const UI_SUMMARY_CONTAIN_W: u32 = 1 << 2;
pub const UI_SUMMARY_CONTAIN_H: u32 = 1 << 3;
pub const UI_SUMMARY_LAYOUT_INVARIANT: u32 = 1 << 4;
pub const UI_SUMMARY_HAS_DYNAMIC_LOOPS: u32 = 1 << 5;
pub const UI_SUMMARY_USES_CALL_CONV_UI: u32 = 1 << 6;

/// Compact 24-byte per-function reactive UI summary indexed by `FnId.0`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FnUiSummary {
    /// Transitive 64-bit `@state` leaf-field read mask.
    pub state_read_mask: u64,
    /// Transitive 64-bit `Table[T]` column read mask.
    pub table_read_mask: u64,
    /// Static upper-bound box count emitted by this function + static callees.
    pub static_box_count: u32,
    /// Bitmask of `UI_SUMMARY_*` flags.
    pub flags: u32,
}

const _: () = assert!(std::mem::size_of::<FnUiSummary>() == 24);

/// Returns `true` if `fid` accepts a `Ui`, `@state`, or `Table[T]` parameter.
fn fn_touches_ui_or_state(index: &ProgramIndex, fid: FnId) -> bool {
    let sig = &index.fns[fid.0 as usize];
    if sig.ui_kind.is_some() {
        return true;
    }
    let ui_sym = index.interner.lookup("Ui");
    for p in &sig.params {
        let tm = index.type_meta(p.ty);
        if ui_sym.is_some_and(|s| tm.name == s) {
            return true;
        }
        match &tm.kind {
            TypeKind::Struct(sm) if sm.is_state => return true,
            TypeKind::Table(_) | TypeKind::View(_) => return true,
            _ => {}
        }
    }
    false
}

/// Extracts local read masks, direct UI box calls, dynamic loops, and callees from one checked body.
fn scan_body_local(
    index: &ProgramIndex,
    ast: &AstArena,
    typed: &TypedBody,
    stmts: IdRange,
    out_summary: &mut FnUiSummary,
    out_callees: &mut Vec<FnId>,
) {
    let mut stack: Vec<IdRange> = Vec::with_capacity(8);
    stack.push(stmts);
    let mut expr_stack: Vec<crate::ast::ExprId> = Vec::with_capacity(16);

    while let Some(range) = stack.pop() {
        let start = range.start as usize;
        let end = start + range.len as usize;
        for &sid in &ast.stmt_ids[start..end] {
            match &ast.stmts[sid.0 as usize].kind {
                StmtKind::VarDecl { init, .. } => expr_stack.push(*init),
                StmtKind::Assign { target, value, .. } => {
                    expr_stack.push(*target);
                    expr_stack.push(*value);
                }
                StmtKind::MultiAssign { values, .. } => {
                    let s = values.start as usize;
                    for &e in &ast.expr_ids[s..s + values.len as usize] {
                        expr_stack.push(e);
                    }
                }
                StmtKind::Return(vals) => {
                    let s = vals.start as usize;
                    for &e in &ast.expr_ids[s..s + vals.len as usize] {
                        expr_stack.push(e);
                    }
                }
                StmtKind::LoopInfinite { body } => {
                    out_summary.flags |= UI_SUMMARY_HAS_DYNAMIC_LOOPS;
                    stack.push(*body);
                }
                StmtKind::LoopCond { cond, body } => {
                    out_summary.flags |= UI_SUMMARY_HAS_DYNAMIC_LOOPS;
                    expr_stack.push(*cond);
                    stack.push(*body);
                }
                StmtKind::LoopFor { iter, filter, body, .. }
                | StmtKind::ParLoop { iter, filter, body, .. } => {
                    out_summary.flags |= UI_SUMMARY_HAS_DYNAMIC_LOOPS;
                    expr_stack.push(*iter);
                    if let Some(f) = filter {
                        expr_stack.push(*f);
                    }
                    stack.push(*body);
                }
                StmtKind::Parallel { body }
                | StmtKind::Unsafe { body }
                | StmtKind::Profile { body, .. } => stack.push(*body),
                StmtKind::With { expr, body, .. } => {
                    expr_stack.push(*expr);
                    stack.push(*body);
                }
                StmtKind::Defer(e) | StmtKind::Expr(e) => expr_stack.push(*e),
                StmtKind::Break | StmtKind::Continue => {}
            }
        }
    }

    while let Some(eid) = expr_stack.pop() {
        // Record `@state` field reads (bits 0..62 = field index, bit 63 = overflow).
        if let ExprKind::Field(base, fname) = ast.expr(eid).kind {
            if let Some(&bty) = typed.expr_types.get(base.0 as usize) {
                match &index.type_meta(bty).kind {
                    TypeKind::Struct(sm) if sm.is_state => {
                        let fidx = sm
                            .fields
                            .iter()
                            .position(|f| f.name == fname)
                            .unwrap_or(63)
                            .min(63);
                        out_summary.state_read_mask |= 1u64 << fidx;
                    }
                    TypeKind::Table(tm) => {
                        let fidx = tm
                            .cols
                            .iter()
                            .position(|c| c.path.last() == Some(&fname))
                            .unwrap_or(63)
                            .min(63);
                        out_summary.table_read_mask |= 1u64 << fidx;
                    }
                    TypeKind::View(vm) => {
                        let fidx = vm
                            .columns
                            .iter()
                            .position(|c| c.path.last() == Some(&fname))
                            .unwrap_or(63)
                            .min(63);
                        out_summary.table_read_mask |= 1u64 << fidx;
                    }
                    _ => {}
                }
            }
        }

        // Record direct callees & box-emitting primitives.
        if let Some(rc) = typed.call_targets.get(eid.0 as usize) {
            match *rc {
                ResolvedCall::DirectFn(fid) | ResolvedCall::UfcsFn { fid, .. } => {
                    let cname = index.interner.resolve(index.fns[fid.0 as usize].name);
                    if matches!(
                        cname,
                        "ui_begin" | "ui_rect" | "ui_text" | "ui_button" | "ui_checkbox"
                            | "ui_slider" | "ui_text_input" | "box" | "text" | "rect" | "button"
                    ) {
                        out_summary.static_box_count =
                            out_summary.static_box_count.saturating_add(1);
                    }
                    if fn_touches_ui_or_state(index, fid) && !out_callees.contains(&fid) {
                        out_callees.push(fid);
                    }
                }
                _ => {}
            }
        }

        match &ast.expr(eid).kind {
            ExprKind::Unary(_, a)
            | ExprKind::Paren(a)
            | ExprKind::Field(a, _)
            | ExprKind::Cast(a, _, _)
            | ExprKind::Try(a)
            | ExprKind::Spawn(a) => expr_stack.push(*a),
            ExprKind::Binary(_, a, b)
            | ExprKind::Index(a, b)
            | ExprKind::Coalesce(a, b) => {
                expr_stack.push(*a);
                expr_stack.push(*b);
            }
            ExprKind::Call { callee, args, spread } => {
                expr_stack.push(*callee);
                let s = args.start as usize;
                for a in &ast.call_args[s..s + args.len as usize] {
                    expr_stack.push(a.expr);
                }
                if let Some(crate::ast::StructSpread::Base(b)) = spread {
                    expr_stack.push(*b);
                }
            }
            ExprKind::GenericInit { args, .. } => {
                let s = args.start as usize;
                for a in &ast.call_args[s..s + args.len as usize] {
                    expr_stack.push(a.expr);
                }
            }
            ExprKind::CoalesceBlock(a, body) => {
                expr_stack.push(*a);
                let s = body.start as usize;
                for &sid in &ast.stmt_ids[s..s + body.len as usize] {
                    if let StmtKind::Expr(e) = ast.stmts[sid.0 as usize].kind {
                        expr_stack.push(e);
                    }
                }
            }
            ExprKind::Is { scrutinee, .. } => expr_stack.push(*scrutinee),
            ExprKind::Tuple(r) | ExprKind::ArrayLit(r) => {
                let s = r.start as usize;
                for &e in &ast.expr_ids[s..s + r.len as usize] {
                    expr_stack.push(e);
                }
            }
            ExprKind::If { cond, then_stmts, else_stmts, .. } => {
                expr_stack.push(*cond);
                // Recurse into branch statements inline.
                for r in [*then_stmts, *else_stmts] {
                    let s = r.start as usize;
                    for &sid in &ast.stmt_ids[s..s + r.len as usize] {
                        if let StmtKind::Expr(e) = ast.stmts[sid.0 as usize].kind {
                            expr_stack.push(e);
                        }
                    }
                }
            }
            ExprKind::Match { scrutinee, arms } => {
                expr_stack.push(*scrutinee);
                let s = arms.start as usize;
                for arm in &ast.match_arms[s..s + arms.len as usize] {
                    if let Some(g) = arm.guard {
                        expr_stack.push(g);
                    }
                    let bs = arm.body.start as usize;
                    for &sid in &ast.stmt_ids[bs..bs + arm.body.len as usize] {
                        if let StmtKind::Expr(e) = ast.stmts[sid.0 as usize].kind {
                            expr_stack.push(e);
                        }
                    }
                }
            }
            ExprKind::Unsafe { body } => {
                let s = body.start as usize;
                for &sid in &ast.stmt_ids[s..s + body.len as usize] {
                    if let StmtKind::Expr(e) = ast.stmts[sid.0 as usize].kind {
                        expr_stack.push(e);
                    }
                }
            }
            _ => {}
        }
    }
}

/// Selective UI summary pre-pass. Returns an empty `Vec` immediately when `!index.has_ui_fns`.
pub fn collect_ui_summaries(index: &ProgramIndex, file_srcs: &[&str]) -> Vec<FnUiSummary> {
    if !index.has_ui_fns {
        return Vec::new();
    }

    let nfns = index.fns.len();
    let mut summaries = vec![FnUiSummary::default(); nfns];
    let mut edges: Vec<Vec<FnId>> = vec![Vec::new(); nfns];
    let mut visited = vec![false; nfns];
    let mut worklist: Vec<FnId> = Vec::new();

    // Seed worklist with all `@ui` functions.
    for (fi, sig) in index.fns.iter().enumerate() {
        if let Some(kind) = sig.ui_kind {
            let mut flags = UI_SUMMARY_IS_UI_FN | UI_SUMMARY_LAYOUT_INVARIANT;
            if kind == UiFnKind::Always {
                flags |= UI_SUMMARY_ALWAYS;
            }
            summaries[fi].flags = flags;
            if !sig.is_extern && sig.gpu_stage.is_none() {
                visited[fi] = true;
                worklist.push(FnId(fi as u32));
            }
        }
    }

    // Single reused parse/sema scratch (zero retained TypedBody or AstArena!).
    let mut tokens = Tokens::new();
    let mut ast = AstArena::new();
    let mut parser = ParserScratch::new();
    let mut sema = SemaScratch::new();
    let mut typed = TypedBody::new();
    let mut diags = DiagBag::new();
    let mut local_interner = LocalInterner::new(&index.interner);

    let mut wi = 0usize;
    while wi < worklist.len() {
        let fid = worklist[wi];
        wi += 1;
        let fi = fid.0 as usize;
        let sig = &index.fns[fi];
        if sig.is_extern || sig.gpu_stage.is_some() {
            continue;
        }
        let fsrc = file_srcs
            .get(sig.header_span.file.0 as usize)
            .copied()
            .unwrap_or("");
        tokens.clear();
        ast.clear();
        parser.clear();
        sema.clear();
        typed.clear();
        diags.clear();
        local_interner.clear();

        let parsed = parse_body_with_scratch(
            fsrc,
            sig.body_span,
            &mut tokens,
            &mut ast,
            &mut parser,
            &mut local_interner,
            &mut diags,
        );
        if diags.has_errors() {
            continue;
        }
        check_body_with_scratch(
            fsrc,
            index,
            &local_interner,
            fid,
            &ast,
            parsed,
            &mut sema,
            &mut typed,
            &mut diags,
        );
        if diags.has_errors() {
            continue;
        }

        let mut callees = Vec::new();
        scan_body_local(
            index,
            &ast,
            &typed,
            parsed.stmts,
            &mut summaries[fi],
            &mut callees,
        );
        for &c in &callees {
            let ci = c.0 as usize;
            if !visited[ci] && !index.fns[ci].is_extern && index.fns[ci].gpu_stage.is_none() {
                visited[ci] = true;
                worklist.push(c);
            }
        }
        edges[fi] = callees;
    }

    // Iterative Tarjan SCC over visited UI subgraph in O(V + E) to propagate transitive summaries.
    let mut index_num = vec![u32::MAX; nfns];
    let mut lowlink = vec![0u32; nfns];
    let mut on_stack = vec![false; nfns];
    let mut tarjan_stack: Vec<usize> = Vec::new();
    let mut cur_index = 0u32;
    let mut sccs: Vec<Vec<usize>> = Vec::new();
    let mut dfs: Vec<(usize, usize)> = Vec::new();

    for &start_fid in &worklist {
        let start = start_fid.0 as usize;
        if index_num[start] != u32::MAX {
            continue;
        }
        index_num[start] = cur_index;
        lowlink[start] = cur_index;
        cur_index += 1;
        tarjan_stack.push(start);
        on_stack[start] = true;
        dfs.push((start, 0));

        while let Some((v, ei)) = dfs.last_mut() {
            let v_node = *v;
            if *ei < edges[v_node].len() {
                let w = edges[v_node][*ei].0 as usize;
                *ei += 1;
                if index_num[w] == u32::MAX {
                    index_num[w] = cur_index;
                    lowlink[w] = cur_index;
                    cur_index += 1;
                    tarjan_stack.push(w);
                    on_stack[w] = true;
                    dfs.push((w, 0));
                } else if on_stack[w] {
                    lowlink[v_node] = lowlink[v_node].min(index_num[w]);
                }
            } else {
                dfs.pop();
                if let Some(&(parent, _)) = dfs.last() {
                    lowlink[parent] = lowlink[parent].min(lowlink[v_node]);
                }
                if lowlink[v_node] == index_num[v_node] {
                    let mut comp = Vec::new();
                    while let Some(w) = tarjan_stack.pop() {
                        on_stack[w] = false;
                        comp.push(w);
                        if w == v_node {
                            break;
                        }
                    }
                    sccs.push(comp);
                }
            }
        }
    }

    // Tarjan emits SCCs in reverse topological order (callees before callers): propagate in one pass!
    for comp in &sccs {
        let mut s_mask = 0u64;
        let mut t_mask = 0u64;
        let mut boxes = 0u32;
        let mut extra_flags = 0u32;
        let is_cyclic = comp.len() > 1
            || (comp.len() == 1 && edges[comp[0]].contains(&FnId(comp[0] as u32)));
        for &v in comp {
            s_mask |= summaries[v].state_read_mask;
            t_mask |= summaries[v].table_read_mask;
            boxes = boxes.saturating_add(summaries[v].static_box_count);
            extra_flags |= summaries[v].flags & (UI_SUMMARY_ALWAYS | UI_SUMMARY_HAS_DYNAMIC_LOOPS);
            for &c in &edges[v] {
                let cs = summaries[c.0 as usize];
                s_mask |= cs.state_read_mask;
                t_mask |= cs.table_read_mask;
                if !comp.contains(&(c.0 as usize)) {
                    boxes = boxes.saturating_add(cs.static_box_count);
                }
                extra_flags |= cs.flags & (UI_SUMMARY_ALWAYS | UI_SUMMARY_HAS_DYNAMIC_LOOPS);
            }
        }
        if is_cyclic {
            extra_flags |= UI_SUMMARY_HAS_DYNAMIC_LOOPS;
        }
        for &v in comp {
            summaries[v].state_read_mask = s_mask;
            summaries[v].table_read_mask = t_mask;
            summaries[v].static_box_count = boxes;
            summaries[v].flags |= extra_flags;
            if boxes > 0 || (extra_flags & UI_SUMMARY_HAS_DYNAMIC_LOOPS) != 0 {
                summaries[v].flags &= !UI_SUMMARY_LAYOUT_INVARIANT;
            }
        }
    }

    summaries
}
