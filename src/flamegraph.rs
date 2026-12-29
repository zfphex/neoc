//! Safe post-run profiler analysis, terminal reporting, folded baseline diffing,
//! macOS `xctrace` XML ingestion, and self-contained interactive SVG flamegraph emission.

use crate::driver::CompiledProgram;
use crate::link::jit::{JitMemory, NativeSymbolizer, RawProfile};
use rustc_hash::FxHashMap;
use std::fmt::Write as _;
use std::io::{self, Write};
use std::path::Path;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameBucket {
    User = 0,
    Std = 1,
    Neort = 2,
    Alloc = 3,
    Native = 4,
}

impl FrameBucket {
    pub fn parse_filter(s: &str) -> Option<Self> {
        match s {
            "user" => Some(Self::User),
            "std" => Some(Self::Std),
            "neort" | "runtime" => Some(Self::Neort),
            "alloc" => Some(Self::Alloc),
            "native" | "os" | "ffi" => Some(Self::Native),
            _ => None,
        }
    }

    pub fn matches_filter(self, filter: Self) -> bool {
        match filter {
            Self::Neort => matches!(self, Self::Neort | Self::Alloc),
            other => self == other,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ProfileSort {
    SelfTime,
    TotalTime,
    AllocTime,
    Spills,
}

impl ProfileSort {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "self" => Some(Self::SelfTime),
            "total" | "inclusive" => Some(Self::TotalTime),
            "alloc" => Some(Self::AllocTime),
            "spills" => Some(Self::Spills),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct SymEntry {
    pub name: String,
    pub file: String,
    pub line: u32,
    pub bucket: FrameBucket,
    pub fn_id: Option<u32>,
    pub code_bytes: u32,
    pub num_spills: u16,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct FnSummary {
    pub sym_id: u32,
    pub self_weight: u64,
    pub total_weight: u64,
    pub alloc_weight: u64,
}

pub struct ProfileAnalysis {
    pub backend: String,
    pub wall_ns: u64,
    pub total_weight: u64,
    pub sample_count: u64,
    pub syms: Vec<SymEntry>,
    /// Folded stacks sorted lexicographically (root -> leaf).
    pub folded: Vec<(Vec<u32>, u64)>,
    pub fn_stats: Vec<FnSummary>,
    pub bucket_weights: [u64; 5],
    pub thread_names: Vec<String>,
    pub thread_weights: Vec<u64>,
    pub thread_self: Vec<Vec<(u32, u64)>>,
    /// Leaf self-weight per `(fn_id, file_idx, source_line)` for `--fn` hot-line drill-down.
    pub line_hits: FxHashMap<(u32, u32, u32), u64>,
}

fn is_rt_symbol(name: &str) -> bool {
    name.starts_with("rt_")
        || name.contains("neort::")
        || name.contains("neort\\")
        || name.contains("neort/")
}

fn is_alloc_symbol(name: &str) -> bool {
    let tail = name.rsplit(['!', ':']).next().unwrap_or(name);
    matches!(tail, "malloc" | "calloc" | "realloc" | "free" | "_aligned_malloc" | "_aligned_free")
        || name.contains("rt_vec_reserve")
        || name.contains("rt_vec_push")
        || name.contains("rt_vec_extend")
        || name.contains("rt_vec_resize")
        || name.contains("rt_vec_clone")
        || name.contains("rt_map_")
        || name.contains("rt_table_reserve")
        || name.contains("rt_table_push")
        || name.contains("rt_table_spawn")
        || name.contains("rt_string_push")
        || name.contains("rt_heap_alloc")
        || name.contains("rt_heap_free")
        || name.contains("rt_region_")
        || name.contains("RtlAllocateHeap")
        || name.contains("RtlReAllocateHeap")
        || name.contains("RtlFreeHeap")
        || name.contains("__rust_alloc")
        || name.contains("__rust_realloc")
        || name.contains("__rust_dealloc")
}

fn classify_native_name(name: &str) -> (FrameBucket, bool) {
    let is_rt = is_rt_symbol(name);
    if is_alloc_symbol(name) {
        return (FrameBucket::Alloc, is_rt);
    }
    if is_rt {
        return (FrameBucket::Neort, true);
    }
    (FrameBucket::Native, false)
}

fn is_std_file(path: &str) -> bool {
    path.starts_with("std/")
        || path.starts_with("std\\")
        || path.contains("/std/")
        || path.contains("\\std\\")
        || path.contains("/std\\")
        || path.contains("\\std/")
}

fn basename(path: &str) -> &str {
    path.rsplit(['/', '\\']).next().unwrap_or(path)
}

/// Resolves raw PC samples into symbolized, folded stacks and summary tables.
pub fn analyze_raw_profile(
    raw: &RawProfile,
    prog: &CompiledProgram,
    jit: &JitMemory,
) -> ProfileAnalysis {
    let base = jit.base_addr();
    let end = base.saturating_add(jit.code_len());

    // Sorted JIT function ranges: `(start_off, end_off, fn_id)`.
    let mut jit_ranges: Vec<(usize, usize, u32)> = Vec::with_capacity(prog.linked.fn_offsets.len());
    for (fi, &off) in prog.linked.fn_offsets.iter().enumerate() {
        let sz = prog.linked.fn_sizes.get(fi).copied().unwrap_or(0) as usize;
        if sz > 0 {
            jit_ranges.push((off, off + sz, fi as u32));
        }
    }
    jit_ranges.sort_unstable_by_key(|r| r.0);

    // Exact neort runtime entry addresses for fallback symbolization when native PDBs are absent.
    let mut rt_addrs = crate::runtime::runtime_symbol_addrs();
    rt_addrs.sort_unstable_by_key(|&(a, _)| a);

    let native_sym = NativeSymbolizer::new();

    let mut syms: Vec<SymEntry> = Vec::new();
    let mut fn_to_sym: Vec<u32> = vec![u32::MAX; prog.index.fns.len()];
    let mut native_pc_cache: FxHashMap<usize, u32> = FxHashMap::default();
    let mut native_name_to_sym: FxHashMap<String, u32> = FxHashMap::default();
    let mut thunk_sym: Option<u32> = None;

    // Fold directly into a map during ingestion so repeated stacks allocate zero Vecs.
    let mut stack_map: FxHashMap<Vec<u32>, u64> = FxHashMap::default();
    let mut line_hits: FxHashMap<(u32, u32, u32), u64> = FxHashMap::default();

    let n_threads = raw.thread_names.len().max(1);
    let mut thread_names = if raw.thread_names.is_empty() {
        vec!["main".to_string()]
    } else {
        raw.thread_names.clone()
    };
    let mut thread_weights = vec![0u64; n_threads];
    let mut thread_self_maps: Vec<FxHashMap<u32, u64>> =
        (0..n_threads).map(|_| FxHashMap::default()).collect();

    let mut total_weight = 0u64;
    let mut sample_count = 0u64;

    let mut cur = 0usize;
    let mut stack_buf: Vec<u32> = Vec::with_capacity(64);
    let mut is_jit_buf: Vec<bool> = Vec::with_capacity(64);

    while cur + 3 <= raw.records.len() {
        let tidx = raw.records[cur];
        let weight = raw.records[cur + 1] as u64;
        let depth = raw.records[cur + 2];
        cur += 3;
        if cur + depth > raw.records.len() {
            break;
        }
        let pcs = &raw.records[cur..cur + depth];
        cur += depth;
        if depth == 0 || weight == 0 {
            continue;
        }

        stack_buf.clear();
        is_jit_buf.clear();
        let mut leaf_jit_fn_line: Option<(u32, u32, u32)> = None;

        // `pcs` is leaf-first; walk root-first so `stack_buf` is ordered root -> leaf.
        for i in (0..depth).rev() {
            let pc = pcs[i];
            let is_leaf = i == 0;
            if pc >= base && pc < end {
                let rel = pc - base;
                let pos = jit_ranges.partition_point(|r| r.0 <= rel);
                let found_fn = if pos > 0 {
                    let (s, e, fid) = jit_ranges[pos - 1];
                    if rel >= s && rel < e { Some(fid) } else { None }
                } else {
                    None
                };

                let sym_id = if let Some(fid) = found_fn {
                    if is_leaf && !prog.linked.line_entries.is_empty() {
                        let lpos = prog.linked.line_entries.partition_point(|e| e.pc_offset <= rel);
                        if lpos > 0 {
                            let le = prog.linked.line_entries[lpos - 1];
                            if le.pc_offset >= jit_ranges[pos - 1].0 {
                                leaf_jit_fn_line = Some((fid, le.file_idx, le.line));
                            }
                        }
                    }
                    let existing = fn_to_sym[fid as usize];
                    if existing != u32::MAX {
                        existing
                    } else {
                        let sig = &prog.index.fns[fid as usize];
                        let name = prog.index.interner.resolve(sig.name).to_string();
                        let (file, line) = match prog.sources.line_col(sig.header_span) {
                            Some((f, lc)) => (f.to_string(), lc.line),
                            None => (String::new(), 0),
                        };
                        let bucket = if is_std_file(&file) {
                            FrameBucket::Std
                        } else {
                            FrameBucket::User
                        };
                        let (code_bytes, num_spills) = prog
                            .fn_stats
                            .get(fid as usize)
                            .copied()
                            .unwrap_or((prog.linked.fn_sizes[fid as usize], 0));
                        let sid = syms.len() as u32;
                        syms.push(SymEntry {
                            name,
                            file,
                            line,
                            bucket,
                            fn_id: Some(fid),
                            code_bytes,
                            num_spills,
                        });
                        fn_to_sym[fid as usize] = sid;
                        sid
                    }
                } else if let Some(sid) = thunk_sym {
                    sid
                } else {
                    let sid = syms.len() as u32;
                    syms.push(SymEntry {
                        name: "__thunk".to_string(),
                        file: String::new(),
                        line: 0,
                        bucket: FrameBucket::User,
                        fn_id: None,
                        code_bytes: 0,
                        num_spills: 0,
                    });
                    thunk_sym = Some(sid);
                    sid
                };
                stack_buf.push(sym_id);
                is_jit_buf.push(true);
            } else {
                let sym_id = if let Some(&cached) = native_pc_cache.get(&pc) {
                    cached
                } else {
                    let (mut name, module) = native_sym.resolve(pc);
                    // Only consult `rt_addrs` on exact match or when native symbols are missing.
                    let missing_native = name.contains("+0x") || name.starts_with("0x");
                    if let Ok(idx) = rt_addrs.binary_search_by_key(&pc, |&(a, _)| a) {
                        name = rt_addrs[idx].1.to_string();
                    } else if missing_native {
                        let p = rt_addrs.partition_point(|&(a, _)| a <= pc);
                        if p > 0 && pc.saturating_sub(rt_addrs[p - 1].0) < 64 {
                            name = rt_addrs[p - 1].1.to_string();
                        }
                    }
                    let (bucket, is_rt) = classify_native_name(&name);
                    let display = if is_rt && !name.starts_with("[neort] ") {
                        format!("[neort] {name}")
                    } else if !is_rt && !module.is_empty() && !name.starts_with(&module) {
                        format!("{module}!{name}")
                    } else {
                        name
                    };
                    let sid = if let Some(&existing) = native_name_to_sym.get(&display) {
                        existing
                    } else {
                        let id = syms.len() as u32;
                        syms.push(SymEntry {
                            name: display.clone(),
                            file: module,
                            line: 0,
                            bucket,
                            fn_id: None,
                            code_bytes: 0,
                            num_spills: 0,
                        });
                        native_name_to_sym.insert(display, id);
                        id
                    };
                    native_pc_cache.insert(pc, sid);
                    sid
                };
                stack_buf.push(sym_id);
                is_jit_buf.push(false);
            }
        }

        // Trim `neoc` host frames below the first JIT entry frame so user `main` is root.
        let mut first_jit = None;
        for (idx, &is_j) in is_jit_buf.iter().enumerate() {
            if is_j {
                first_jit = Some(idx);
                break;
            }
        }
        let slice = match first_jit {
            Some(start) => &stack_buf[start..],
            None => &stack_buf[..],
        };
        if slice.is_empty() {
            continue;
        }

        if let Some(key) = leaf_jit_fn_line {
            *line_hits.entry(key).or_insert(0) += weight;
        }
        let leaf_sid = *slice.last().unwrap();
        let ti = if tidx < thread_weights.len() {
            tidx
        } else {
            while thread_weights.len() <= tidx {
                thread_names.push(format!("thread-{}", thread_weights.len()));
                thread_weights.push(0);
                thread_self_maps.push(FxHashMap::default());
            }
            tidx
        };
        thread_weights[ti] += weight;
        *thread_self_maps[ti].entry(leaf_sid).or_insert(0) += weight;

        if let Some(acc) = stack_map.get_mut(slice) {
            *acc += weight;
        } else {
            stack_map.insert(slice.to_vec(), weight);
        }
        total_weight += weight;
        sample_count += 1;
    }

    finalize_analysis(
        raw.backend.to_string(),
        raw.wall_ns,
        total_weight,
        sample_count,
        syms,
        stack_map,
        thread_names,
        thread_weights,
        thread_self_maps,
        line_hits,
    )
}

#[allow(clippy::too_many_arguments)]
fn finalize_analysis(
    backend: String,
    wall_ns: u64,
    total_weight: u64,
    sample_count: u64,
    syms: Vec<SymEntry>,
    stack_map: FxHashMap<Vec<u32>, u64>,
    thread_names: Vec<String>,
    thread_weights: Vec<u64>,
    thread_self_maps: Vec<FxHashMap<u32, u64>>,
    line_hits: FxHashMap<(u32, u32, u32), u64>,
) -> ProfileAnalysis {
    let mut folded: Vec<(Vec<u32>, u64)> = stack_map.into_iter().collect();
    folded.sort_unstable_by(|a, b| a.0.cmp(&b.0));

    let mut fn_stats: Vec<FnSummary> = (0..syms.len())
        .map(|i| FnSummary {
            sym_id: i as u32,
            self_weight: 0,
            total_weight: 0,
            alloc_weight: 0,
        })
        .collect();
    let mut bucket_weights = [0u64; 5];
    let mut seen_stamp: Vec<u32> = vec![0; syms.len()];
    let mut stamp = 0u32;

    for (stack, weight) in &folded {
        if stack.is_empty() {
            continue;
        }
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            seen_stamp.fill(0);
            stamp = 1;
        }
        let leaf = *stack.last().unwrap() as usize;
        fn_stats[leaf].self_weight += *weight;

        let mut has_alloc_in_stack = syms[leaf].bucket == FrameBucket::Alloc;
        if !has_alloc_in_stack {
            for &s in stack {
                if syms[s as usize].bucket == FrameBucket::Alloc {
                    has_alloc_in_stack = true;
                    break;
                }
            }
        }
        let leaf_bucket = if has_alloc_in_stack && syms[leaf].bucket == FrameBucket::Native {
            FrameBucket::Alloc
        } else {
            syms[leaf].bucket
        };
        bucket_weights[leaf_bucket as usize] += *weight;

        for &sid in stack {
            let idx = sid as usize;
            if seen_stamp[idx] != stamp {
                seen_stamp[idx] = stamp;
                fn_stats[idx].total_weight += *weight;
                if has_alloc_in_stack {
                    fn_stats[idx].alloc_weight += *weight;
                }
            }
        }
    }

    let mut thread_self: Vec<Vec<(u32, u64)>> = Vec::with_capacity(thread_self_maps.len());
    for m in thread_self_maps {
        let mut pairs: Vec<(u32, u64)> = m.into_iter().collect();
        pairs.sort_unstable_by(|a, b| b.1.cmp(&a.1));
        pairs.truncate(5);
        thread_self.push(pairs);
    }

    ProfileAnalysis {
        backend,
        wall_ns,
        total_weight,
        sample_count,
        syms,
        folded,
        fn_stats,
        bucket_weights,
        thread_names,
        thread_weights,
        thread_self,
        line_hits,
    }
}

// ---------------------------------------------------------------------------
// macOS `xctrace` XML export parser (`--xctrace`)
// ---------------------------------------------------------------------------

fn xml_attr<'a>(tag: &'a str, key: &str) -> Option<&'a str> {
    let mut i = 0usize;
    let b = tag.as_bytes();
    let kb = key.as_bytes();
    while i + kb.len() + 2 < b.len() {
        if &b[i..i + kb.len()] == kb
            && (i == 0 || b[i - 1].is_ascii_whitespace())
            && b[i + kb.len()] == b'='
            && (b[i + kb.len() + 1] == b'"' || b[i + kb.len() + 1] == b'\'')
        {
            let q = b[i + kb.len() + 1];
            let start = i + kb.len() + 2;
            let mut end = start;
            while end < b.len() && b[end] != q {
                end += 1;
            }
            return Some(&tag[start..end]);
        }
        i += 1;
    }
    None
}

fn xml_tag_is(tag: &str, name: &str) -> bool {
    if !tag.starts_with(name) {
        return false;
    }
    match tag.as_bytes().get(name.len()) {
        None => true,
        Some(&b) => b.is_ascii_whitespace() || b == b'/',
    }
}

fn xml_unescape(s: &str) -> String {
    if !s.contains('&') {
        return s.to_string();
    }
    s.replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&apos;", "'")
        .replace("&amp;", "&")
}

/// Parses `xcrun xctrace export --xpath '/trace-toc/run[@number="1"]/data/table[@schema="time-profile"]'` XML.
pub fn parse_xctrace_xml(xml: &str, prog: &CompiledProgram, wall_ns: u64) -> ProfileAnalysis {
    let mut user_fn_map: FxHashMap<&str, u32> = FxHashMap::default();
    for (fi, sig) in prog.index.fns.iter().enumerate() {
        if !sig.is_extern {
            user_fn_map.insert(prog.index.interner.resolve(sig.name), fi as u32);
        }
    }

    let mut syms: Vec<SymEntry> = Vec::new();
    let mut name_to_sym: FxHashMap<String, u32> = FxHashMap::default();
    let mut frame_id_table: FxHashMap<String, u32> = FxHashMap::default();
    let mut bt_id_table: FxHashMap<String, Vec<u32>> = FxHashMap::default();
    let mut thread_id_table: FxHashMap<String, usize> = FxHashMap::default();
    let mut weight_id_table: FxHashMap<String, u64> = FxHashMap::default();

    let mut thread_names: Vec<String> = Vec::new();
    let mut thread_weights: Vec<u64> = Vec::new();
    let mut thread_self_maps: Vec<FxHashMap<u32, u64>> = Vec::new();
    let mut stack_map: FxHashMap<Vec<u32>, u64> = FxHashMap::default();
    let mut total_weight = 0u64;
    let mut sample_count = 0u64;

    let mut in_row = false;
    let mut cur_thread: usize = 0;
    let mut cur_weight: u64 = 1_000_000;
    let mut cur_bt: Vec<u32> = Vec::new();
    let mut in_bt = false;
    let mut cur_bt_id: Option<String> = None;

    let bytes = xml.as_bytes();
    let mut pos = 0usize;
    while pos < bytes.len() {
        let Some(lt) = xml[pos..].find('<') else {
            break;
        };
        let tag_start = pos + lt + 1;
        let Some(gt_rel) = xml[tag_start..].find('>') else {
            break;
        };
        let tag_end = tag_start + gt_rel;
        let tag = &xml[tag_start..tag_end];
        pos = tag_end + 1;

        if xml_tag_is(tag, "row") && !tag.ends_with('/') {
            in_row = true;
            cur_thread = 0;
            cur_weight = 1_000_000;
            cur_bt.clear();
            in_bt = false;
            cur_bt_id = None;
            continue;
        }
        if tag == "/row" {
            if in_row && !cur_bt.is_empty() {
                // `xctrace` lists frames leaf -> root; reverse to root -> leaf.
                cur_bt.reverse();
                let mut first_user = None;
                for (i, &sid) in cur_bt.iter().enumerate() {
                    if syms[sid as usize].fn_id.is_some() {
                        first_user = Some(i);
                        break;
                    }
                }
                let slice = match first_user {
                    Some(s) => &cur_bt[s..],
                    None => &cur_bt[..],
                };
                if !slice.is_empty() {
                    if thread_weights.is_empty() {
                        thread_names.push("main".to_string());
                        thread_weights.push(0);
                        thread_self_maps.push(FxHashMap::default());
                    }
                    let ti = cur_thread.min(thread_weights.len() - 1);
                    let leaf = *slice.last().unwrap();
                    thread_weights[ti] += cur_weight;
                    *thread_self_maps[ti].entry(leaf).or_insert(0) += cur_weight;
                    if let Some(acc) = stack_map.get_mut(slice) {
                        *acc += cur_weight;
                    } else {
                        stack_map.insert(slice.to_vec(), cur_weight);
                    }
                    total_weight += cur_weight;
                    sample_count += 1;
                }
            }
            in_row = false;
            continue;
        }
        if !in_row {
            continue;
        }

        if xml_tag_is(tag, "weight") {
            if let Some(r) = xml_attr(tag, "ref") {
                if let Some(&w) = weight_id_table.get(r) {
                    cur_weight = w;
                }
            } else if !tag.ends_with('/') {
                if let Some(end_w) = xml[pos..].find("</weight>") {
                    let txt = xml[pos..pos + end_w].trim();
                    if let Ok(v) = txt.parse::<u64>() {
                        cur_weight = v.max(1);
                        if let Some(id) = xml_attr(tag, "id") {
                            weight_id_table.insert(id.to_string(), cur_weight);
                        }
                    }
                    pos += end_w + 9;
                }
            }
            continue;
        }
        if xml_tag_is(tag, "thread") {
            if let Some(r) = xml_attr(tag, "ref") {
                if let Some(&ti) = thread_id_table.get(r) {
                    cur_thread = ti;
                }
            } else {
                let label = xml_attr(tag, "fmt")
                    .map(xml_unescape)
                    .unwrap_or_else(|| "main".to_string());
                let ti = thread_names.len();
                thread_names.push(label);
                thread_weights.push(0);
                thread_self_maps.push(FxHashMap::default());
                if let Some(id) = xml_attr(tag, "id") {
                    thread_id_table.insert(id.to_string(), ti);
                }
                cur_thread = ti;
            }
            continue;
        }
        if xml_tag_is(tag, "backtrace") {
            if let Some(r) = xml_attr(tag, "ref") {
                if let Some(saved) = bt_id_table.get(r) {
                    cur_bt.clear();
                    cur_bt.extend_from_slice(saved);
                }
            } else if !tag.ends_with('/') {
                in_bt = true;
                cur_bt.clear();
                cur_bt_id = xml_attr(tag, "id").map(|s| s.to_string());
            }
            continue;
        }
        if tag == "/backtrace" {
            if in_bt {
                if let Some(id) = cur_bt_id.take() {
                    bt_id_table.insert(id, cur_bt.clone());
                }
                in_bt = false;
            }
            continue;
        }
        if in_bt && xml_tag_is(tag, "frame") {
            let sid = if let Some(r) = xml_attr(tag, "ref") {
                frame_id_table.get(r).copied()
            } else {
                let raw_name = xml_attr(tag, "name")
                    .map(xml_unescape)
                    .unwrap_or_else(|| "<unknown>".to_string());
                let clean = raw_name.strip_prefix('_').unwrap_or(&raw_name);
                let id = if let Some(&existing) = name_to_sym.get(clean) {
                    existing
                } else {
                    let (fn_id, file, line, bucket, code_bytes, num_spills) =
                        if let Some(&fid) = user_fn_map.get(clean) {
                            let sig = &prog.index.fns[fid as usize];
                            let (f, l) = match prog.sources.line_col(sig.header_span) {
                                Some((sf, lc)) => (sf.to_string(), lc.line),
                                None => (String::new(), 0),
                            };
                            let b = if is_std_file(&f) {
                                FrameBucket::Std
                            } else {
                                FrameBucket::User
                            };
                            let (cb, sp) = prog
                                .fn_stats
                                .get(fid as usize)
                                .copied()
                                .unwrap_or((0, 0));
                            (Some(fid), f, l, b, cb, sp)
                        } else {
                            let (b, _) = classify_native_name(clean);
                            (None, String::new(), 0, b, 0, 0)
                        };
                    let new_id = syms.len() as u32;
                    syms.push(SymEntry {
                        name: clean.to_string(),
                        file,
                        line,
                        bucket,
                        fn_id,
                        code_bytes,
                        num_spills,
                    });
                    name_to_sym.insert(clean.to_string(), new_id);
                    new_id
                };
                if let Some(fid_attr) = xml_attr(tag, "id") {
                    frame_id_table.insert(fid_attr.to_string(), id);
                }
                Some(id)
            };
            if let Some(id) = sid {
                cur_bt.push(id);
            }
        }
    }

    finalize_analysis(
        "macos-xctrace".to_string(),
        wall_ns,
        total_weight,
        sample_count,
        syms,
        stack_map,
        thread_names,
        thread_weights,
        thread_self_maps,
        FxHashMap::default(),
    )
}

// ---------------------------------------------------------------------------
// Folded Stack Serialization & Baseline Diffing (`--folded`, `--save`, `--compare`)
// ---------------------------------------------------------------------------

pub fn serialize_folded(a: &ProfileAnalysis) -> String {
    let mut out = String::with_capacity(a.folded.len() * 64);
    let _ = writeln!(
        out,
        "# neoc-profile backend={} wall_ns={} total_weight={} samples={}",
        a.backend, a.wall_ns, a.total_weight, a.sample_count
    );
    for (stack, weight) in &a.folded {
        for (i, &sid) in stack.iter().enumerate() {
            if i > 0 {
                out.push(';');
            }
            let name = &a.syms[sid as usize].name;
            for ch in name.chars() {
                if ch == ';' || ch == '\n' || ch == '\r' {
                    out.push('_');
                } else {
                    out.push(ch);
                }
            }
        }
        let _ = writeln!(out, " {weight}");
    }
    out
}

pub struct ParsedFolded {
    pub total_weight: u64,
    pub wall_ns: u64,
    pub stacks: Vec<(Vec<String>, u64)>,
}

pub fn parse_folded(text: &str) -> Result<ParsedFolded, String> {
    let mut wall_ns = 0u64;
    let mut total_weight = 0u64;
    let mut stacks: Vec<(Vec<String>, u64)> = Vec::new();
    for (idx, raw) in text.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() {
            continue;
        }
        if let Some(meta) = line.strip_prefix('#') {
            for tok in meta.split_whitespace() {
                if let Some(v) = tok.strip_prefix("wall_ns=") {
                    if let Ok(ns) = v.parse::<u64>() {
                        wall_ns = ns;
                    }
                }
            }
            continue;
        }
        let Some((path, w_str)) = line.rsplit_once(' ') else {
            return Err(format!("folded profile line {}: expected `<stack> <weight>`", idx + 1));
        };
        let w: u64 = w_str
            .trim()
            .parse()
            .map_err(|_| format!("folded profile line {}: invalid weight `{w_str}`", idx + 1))?;
        if w == 0 {
            continue;
        }
        let frames: Vec<String> = path.split(';').map(|s| s.to_string()).collect();
        total_weight += w;
        stacks.push((frames, w));
    }
    Ok(ParsedFolded {
        total_weight,
        wall_ns,
        stacks,
    })
}

pub fn format_compare_table(cur: &ProfileAnalysis, base: &ParsedFolded, top_n: usize) -> String {
    const BOLD: &str = "\x1b[1m";
    const DIM: &str = "\x1b[2m";
    const RED: &str = "\x1b[1;31m";
    const GREEN: &str = "\x1b[1;32m";
    const CYAN: &str = "\x1b[1;36m";
    const RESET: &str = "\x1b[0m";

    let mut base_self: FxHashMap<&str, u64> = FxHashMap::default();
    for (frames, w) in &base.stacks {
        if let Some(leaf) = frames.last() {
            *base_self.entry(leaf.as_str()).or_insert(0) += *w;
        }
    }
    let mut cur_self: FxHashMap<&str, u64> = FxHashMap::default();
    for s in &cur.fn_stats {
        if s.self_weight > 0 {
            *cur_self
                .entry(cur.syms[s.sym_id as usize].name.as_str())
                .or_insert(0) += s.self_weight;
        }
    }

    let mut all_names: Vec<&str> = cur_self.keys().copied().collect();
    for &k in base_self.keys() {
        if !cur_self.contains_key(k) {
            all_names.push(k);
        }
    }

    let cur_tot = cur.total_weight.max(1) as f64;
    let base_tot = base.total_weight.max(1) as f64;
    let mut rows: Vec<(&str, f64, f64, f64)> = Vec::with_capacity(all_names.len());
    for name in all_names {
        let bp = base_self.get(name).copied().unwrap_or(0) as f64 / base_tot * 100.0;
        let cp = cur_self.get(name).copied().unwrap_or(0) as f64 / cur_tot * 100.0;
        let delta = cp - bp;
        if delta.abs() >= 0.05 || cp >= 1.0 || bp >= 1.0 {
            rows.push((name, bp, cp, delta));
        }
    }
    rows.sort_unstable_by(|a, b| {
        b.3.abs()
            .partial_cmp(&a.3.abs())
            .unwrap_or(std::cmp::Ordering::Equal)
    });

    let mut out = String::new();
    let _ = writeln!(out);
    if base.wall_ns > 0 && cur.wall_ns > 0 {
        let base_ms = base.wall_ns as f64 / 1e6;
        let cur_ms = cur.wall_ns as f64 / 1e6;
        let wall_pct = (cur_ms - base_ms) / base_ms * 100.0;
        let col = if wall_pct > 2.0 {
            RED
        } else if wall_pct < -2.0 {
            GREEN
        } else {
            CYAN
        };
        let _ = writeln!(
            out,
            "{BOLD}Compare vs baseline{RESET} {DIM}(wall {base_ms:.1}ms -> {cur_ms:.1}ms, {col}{wall_pct:+.1}%{RESET}{DIM}){RESET}"
        );
    } else {
        let _ = writeln!(out, "{BOLD}Compare vs baseline{RESET}");
    }
    let _ = writeln!(
        out,
        "  {DIM}{:>7}  {:>7}  {:>8}  Function{RESET}",
        "Base %", "Now %", "Delta"
    );
    for (name, bp, cp, delta) in rows.into_iter().take(top_n) {
        let col = if delta > 0.5 {
            RED
        } else if delta < -0.5 {
            GREEN
        } else {
            DIM
        };
        let _ = writeln!(
            out,
            "  {:>6.1}%  {:>6.1}%  {col}{:>+7.2}%{RESET}  {name}",
            bp, cp, delta
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Terminal Reports (Summary Bar, Sorted Hot Table, Top Paths, --fn, --threads)
// ---------------------------------------------------------------------------

fn format_bytes(b: u32) -> String {
    if b == 0 {
        "-".to_string()
    } else if b < 1024 {
        format!("{b}B")
    } else {
        format!("{:.1}K", b as f64 / 1024.0)
    }
}

fn bucket_color(b: FrameBucket) -> &'static str {
    match b {
        FrameBucket::User => "\x1b[1;33m",
        FrameBucket::Std => "\x1b[1;36m",
        FrameBucket::Neort => "\x1b[1;35m",
        FrameBucket::Alloc => "\x1b[1;95m",
        FrameBucket::Native => "\x1b[2m",
    }
}

pub fn format_terminal_report(
    a: &ProfileAnalysis,
    sort: ProfileSort,
    top_n: usize,
    filter: Option<FrameBucket>,
    input_label: &str,
) -> String {
    const BOLD: &str = "\x1b[1m";
    const DIM: &str = "\x1b[2m";
    const GREEN: &str = "\x1b[1;32m";
    const CYAN: &str = "\x1b[1;36m";
    const YELLOW: &str = "\x1b[1;33m";
    const MAGENTA: &str = "\x1b[1;35m";
    const BRIGHT_MAG: &str = "\x1b[1;95m";
    const RESET: &str = "\x1b[0m";

    let mut out = String::with_capacity(2048);
    let wall_ms = a.wall_ns as f64 / 1_000_000.0;
    let wall_str = if wall_ms < 1000.0 {
        format!("{wall_ms:.1}ms")
    } else {
        format!("{:.2}s", wall_ms / 1000.0)
    };
    let active_threads = a.thread_weights.iter().filter(|&&w| w > 0).count().max(1);

    let _ = writeln!(
        out,
        "{GREEN}{:>10}{RESET} {BOLD}{input_label}{RESET} in {CYAN}{wall_str}{RESET} {DIM}({} samples, {}, {} {}){RESET}",
        "Profiled",
        a.sample_count,
        a.backend,
        active_threads,
        if active_threads == 1 { "thread" } else { "threads" },
    );

    if a.total_weight == 0 {
        let _ = writeln!(
            out,
            "           {DIM}no CPU samples captured (program may have finished in <1ms or stayed idle){RESET}"
        );
        return out;
    }

    let tot = a.total_weight as f64;
    let p_user = a.bucket_weights[FrameBucket::User as usize] as f64 / tot * 100.0;
    let p_std = a.bucket_weights[FrameBucket::Std as usize] as f64 / tot * 100.0;
    let p_neort = a.bucket_weights[FrameBucket::Neort as usize] as f64 / tot * 100.0;
    let p_alloc = a.bucket_weights[FrameBucket::Alloc as usize] as f64 / tot * 100.0;
    let p_nat = a.bucket_weights[FrameBucket::Native as usize] as f64 / tot * 100.0;

    let w_user = ((p_user / 100.0) * 20.0).round() as usize;
    let w_std = ((p_std / 100.0) * 20.0).round() as usize;
    let w_neort = ((p_neort / 100.0) * 20.0).round() as usize;
    let w_alloc = ((p_alloc / 100.0) * 20.0).round() as usize;
    let used = (w_user + w_std + w_neort + w_alloc).min(20);
    let w_nat = 20 - used;

    let _ = write!(out, "{CYAN}{:>10}{RESET} [", "Breakdown");
    let c0 = w_user.min(20);
    let c1 = w_std.min(20 - c0);
    let c2 = w_neort.min(20 - c0 - c1);
    let c3 = w_alloc.min(20 - c0 - c1 - c2);
    let _ = write!(out, "{YELLOW}{}{RESET}", "#".repeat(c0));
    let _ = write!(out, "{CYAN}{}{RESET}", "#".repeat(c1));
    let _ = write!(out, "{MAGENTA}{}{RESET}", "#".repeat(c2));
    let _ = write!(out, "{BRIGHT_MAG}{}{RESET}", "#".repeat(c3));
    let _ = write!(out, "{DIM}{}{RESET}", ".".repeat(w_nat));
    if p_alloc >= 0.1 {
        let _ = writeln!(
            out,
            "] {YELLOW}user {p_user:.1}%{RESET}  {CYAN}std {p_std:.1}%{RESET}  {MAGENTA}neort {p_neort:.1}%{RESET}  {BRIGHT_MAG}alloc {p_alloc:.1}%{RESET}  {DIM}native {p_nat:.1}%{RESET}"
        );
    } else {
        let _ = writeln!(
            out,
            "] {YELLOW}user {p_user:.1}%{RESET}  {CYAN}std {p_std:.1}%{RESET}  {MAGENTA}neort {p_neort:.1}%{RESET}  {DIM}native {p_nat:.1}%{RESET}"
        );
    }

    let mut rows: Vec<FnSummary> = Vec::with_capacity(a.fn_stats.len());
    for &s in &a.fn_stats {
        let sym = &a.syms[s.sym_id as usize];
        if let Some(f) = filter {
            if !sym.bucket.matches_filter(f) {
                continue;
            }
        }
        let keep = match sort {
            ProfileSort::SelfTime => s.self_weight > 0,
            ProfileSort::TotalTime => s.total_weight > 0,
            ProfileSort::AllocTime => s.alloc_weight > 0,
            ProfileSort::Spills => s.self_weight > 0 && sym.num_spills > 0,
        };
        if keep {
            rows.push(s);
        }
    }

    rows.sort_unstable_by(|x, y| {
        let kx = match sort {
            ProfileSort::SelfTime => x.self_weight,
            ProfileSort::TotalTime => x.total_weight,
            ProfileSort::AllocTime => x.alloc_weight,
            ProfileSort::Spills => {
                x.self_weight.saturating_mul(a.syms[x.sym_id as usize].num_spills as u64)
            }
        };
        let ky = match sort {
            ProfileSort::SelfTime => y.self_weight,
            ProfileSort::TotalTime => y.total_weight,
            ProfileSort::AllocTime => y.alloc_weight,
            ProfileSort::Spills => {
                y.self_weight.saturating_mul(a.syms[y.sym_id as usize].num_spills as u64)
            }
        };
        ky.cmp(&kx).then_with(|| y.total_weight.cmp(&x.total_weight))
    });

    let sort_label = match sort {
        ProfileSort::SelfTime => "self time",
        ProfileSort::TotalTime => "total time",
        ProfileSort::AllocTime => "alloc time",
        ProfileSort::Spills => "self time * spills",
    };

    let _ = writeln!(out, "\n{BOLD}Hot functions{RESET} {DIM}(sorted by {sort_label}){RESET}");
    if sort == ProfileSort::AllocTime {
        let _ = writeln!(
            out,
            "  {DIM}{:>2}  {:>6}  {:10}  {:>6}  {:>8}  {:>6}  Function{RESET}",
            "#", "Alloc%", "Bar", "Total%", "Alloc ms", "Spills"
        );
    } else {
        let _ = writeln!(
            out,
            "  {DIM}{:>2}  {:>6}  {:10}  {:>6}  {:>8}  {:>6}  {:>6}  Function{RESET}",
            "#", "Self%", "Bar", "Total%", "Self ms", "Spills", "Size"
        );
    }

    for (rank, row) in rows.iter().take(top_n).enumerate() {
        let sym = &a.syms[row.sym_id as usize];
        let col = bucket_color(sym.bucket);
        let loc = if !sym.file.is_empty() && sym.line > 0 {
            format!(" {DIM}{}:{}{RESET}", basename(&sym.file), sym.line)
        } else {
            String::new()
        };
        let spills_str = if sym.fn_id.is_some() {
            format!("{}", sym.num_spills)
        } else {
            "-".to_string()
        };
        if sort == ProfileSort::AllocTime {
            let ap = row.alloc_weight as f64 / tot * 100.0;
            let tp = row.total_weight as f64 / tot * 100.0;
            let ams = wall_ms * (row.alloc_weight as f64 / tot);
            let filled = ((ap / 100.0) * 10.0).round() as usize;
            let bar = format!(
                "{BRIGHT_MAG}{}{RESET}{DIM}{}{RESET}",
                "#".repeat(filled.min(10)),
                ".".repeat(10 - filled.min(10))
            );
            let _ = writeln!(
                out,
                "  {:>2}  {:>5.1}%  {bar}  {:>5.1}%  {:>8.1}  {:>6}  {col}{}{RESET}{loc}",
                rank + 1,
                ap,
                tp,
                ams,
                spills_str,
                sym.name
            );
        } else {
            let sp = row.self_weight as f64 / tot * 100.0;
            let tp = row.total_weight as f64 / tot * 100.0;
            let sms = wall_ms * (row.self_weight as f64 / tot);
            let filled = ((sp / 100.0) * 10.0).round() as usize;
            let bar = format!(
                "{col}{}{RESET}{DIM}{}{RESET}",
                "#".repeat(filled.min(10)),
                ".".repeat(10 - filled.min(10))
            );
            let sz_str = format_bytes(sym.code_bytes);
            let _ = writeln!(
                out,
                "  {:>2}  {:>5.1}%  {bar}  {:>5.1}%  {:>8.1}  {:>6}  {:>6}  {col}{}{RESET}{loc}",
                rank + 1,
                sp,
                tp,
                sms,
                spills_str,
                sz_str,
                sym.name
            );
        }
    }

    let mut top_paths: Vec<(usize, u64)> = Vec::with_capacity(a.folded.len());
    for (i, (_, w)) in a.folded.iter().enumerate() {
        top_paths.push((i, *w));
    }
    top_paths.sort_unstable_by(|x, y| y.1.cmp(&x.1));
    if !top_paths.is_empty() {
        let _ = writeln!(out, "\n{BOLD}Top call paths{RESET}");
        for &(idx, w) in top_paths.iter().take(5) {
            let pct = w as f64 / tot * 100.0;
            if pct < 0.2 {
                break;
            }
            let stack = &a.folded[idx].0;
            let mut chain = String::new();
            let show_start = stack.len().saturating_sub(6);
            if show_start > 0 {
                chain.push_str("... -> ");
            }
            for (k, &sid) in stack[show_start..].iter().enumerate() {
                if k > 0 {
                    chain.push_str(" -> ");
                }
                chain.push_str(&a.syms[sid as usize].name);
            }
            let _ = writeln!(out, "  {CYAN}{:>5.1}%{RESET}  {chain}", pct);
        }
    }

    out
}

pub fn format_fn_drilldown(
    a: &ProfileAnalysis,
    fn_name: &str,
    prog: Option<&CompiledProgram>,
) -> String {
    const BOLD: &str = "\x1b[1m";
    const DIM: &str = "\x1b[2m";
    const CYAN: &str = "\x1b[1;36m";
    const YELLOW: &str = "\x1b[1;33m";
    const RESET: &str = "\x1b[0m";

    let target_sid = a
        .syms
        .iter()
        .position(|s| s.name == fn_name)
        .or_else(|| a.syms.iter().position(|s| s.name.ends_with(fn_name)));
    let Some(target_sid) = target_sid else {
        return format!("\n{DIM}no samples recorded for function `{fn_name}`{RESET}\n");
    };
    let target = target_sid as u32;
    let sym = &a.syms[target_sid];
    let stat = a.fn_stats[target_sid];
    let tot = a.total_weight.max(1) as f64;
    let wall_ms = a.wall_ns as f64 / 1e6;

    // Deduplicate caller/callee edges per stack so recursive functions never exceed 100%.
    let mut callers: FxHashMap<u32, u64> = FxHashMap::default();
    let mut callees: FxHashMap<u32, u64> = FxHashMap::default();
    let mut caller_seen: Vec<u32> = vec![0; a.syms.len()];
    let mut callee_seen: Vec<u32> = vec![0; a.syms.len()];
    let mut stamp = 0u32;
    for (stack, w) in &a.folded {
        stamp = stamp.wrapping_add(1);
        if stamp == 0 {
            caller_seen.fill(0);
            callee_seen.fill(0);
            stamp = 1;
        }
        for (i, &sid) in stack.iter().enumerate() {
            if sid == target {
                if i > 0 {
                    let c = stack[i - 1];
                    if caller_seen[c as usize] != stamp {
                        caller_seen[c as usize] = stamp;
                        *callers.entry(c).or_insert(0) += *w;
                    }
                }
                if i + 1 < stack.len() {
                    let c = stack[i + 1];
                    if callee_seen[c as usize] != stamp {
                        callee_seen[c as usize] = stamp;
                        *callees.entry(c).or_insert(0) += *w;
                    }
                }
            }
        }
    }

    let mut out = String::new();
    let _ = writeln!(
        out,
        "\n{BOLD}Function `{}`{RESET} {DIM}({}:{}, {} spills, {}){RESET}",
        sym.name,
        basename(&sym.file),
        sym.line,
        sym.num_spills,
        format_bytes(sym.code_bytes)
    );
    let _ = writeln!(
        out,
        "  self:  {YELLOW}{:>5.1}%{RESET} ({:.1}ms)   total: {CYAN}{:>5.1}%{RESET} ({:.1}ms)",
        stat.self_weight as f64 / tot * 100.0,
        wall_ms * (stat.self_weight as f64 / tot),
        stat.total_weight as f64 / tot * 100.0,
        wall_ms * (stat.total_weight as f64 / tot),
    );

    let mut caller_list: Vec<(u32, u64)> = callers.into_iter().collect();
    caller_list.sort_unstable_by(|x, y| y.1.cmp(&x.1));
    if !caller_list.is_empty() {
        let _ = writeln!(out, "  {BOLD}Callers:{RESET}");
        let fn_tot = stat.total_weight.max(1) as f64;
        for (csid, w) in caller_list.into_iter().take(8) {
            let _ = writeln!(
                out,
                "    {:>5.1}% of fn  ({:>5.1}% total)  <- {}",
                w as f64 / fn_tot * 100.0,
                w as f64 / tot * 100.0,
                a.syms[csid as usize].name
            );
        }
    }

    let mut callee_list: Vec<(u32, u64)> = callees.into_iter().collect();
    callee_list.sort_unstable_by(|x, y| y.1.cmp(&x.1));
    if !callee_list.is_empty() {
        let _ = writeln!(out, "  {BOLD}Callees:{RESET}");
        let fn_tot = stat.total_weight.max(1) as f64;
        for (csid, w) in callee_list.into_iter().take(8) {
            let _ = writeln!(
                out,
                "    {:>5.1}% of fn  ({:>5.1}% total)  -> {}",
                w as f64 / fn_tot * 100.0,
                w as f64 / tot * 100.0,
                a.syms[csid as usize].name
            );
        }
    }

    if let Some(fid) = sym.fn_id {
        let mut lines: Vec<(u32, u32, u64)> = Vec::new();
        for (&(f, file_idx, l), &w) in &a.line_hits {
            if f == fid {
                lines.push((file_idx, l, w));
            }
        }
        lines.sort_unstable_by(|x, y| y.2.cmp(&x.2));
        if !lines.is_empty() {
            let _ = writeln!(out, "  {BOLD}Hot lines:{RESET}");
            let fn_self = stat.self_weight.max(1) as f64;
            let fn_file_idx = prog
                .and_then(|p| p.index.fns.get(fid as usize))
                .map(|s| s.header_span.file.0);
            for (file_idx, lnum, w) in lines.into_iter().take(10) {
                let sf = prog.and_then(|p| p.sources.files().get(file_idx as usize));
                let src_line = sf
                    .and_then(|f| f.text.lines().nth(lnum.saturating_sub(1) as usize))
                    .map(|l| l.trim())
                    .unwrap_or("");
                if fn_file_idx != Some(file_idx) {
                    let fname = sf.map(|f| basename(&f.name)).unwrap_or("?");
                    let _ = writeln!(
                        out,
                        "    {:>5.1}%  {fname}:{lnum:<5}  {DIM}{src_line}{RESET}",
                        w as f64 / fn_self * 100.0
                    );
                } else {
                    let _ = writeln!(
                        out,
                        "    {:>5.1}%  line {:<5}  {DIM}{src_line}{RESET}",
                        w as f64 / fn_self * 100.0,
                        lnum
                    );
                }
            }
        }
    }

    out
}

pub fn format_threads_report(a: &ProfileAnalysis) -> String {
    const BOLD: &str = "\x1b[1m";
    const DIM: &str = "\x1b[2m";
    const CYAN: &str = "\x1b[1;36m";
    const RESET: &str = "\x1b[0m";

    let tot = a.total_weight.max(1) as f64;
    let mut order: Vec<usize> = (0..a.thread_weights.len())
        .filter(|&i| a.thread_weights[i] > 0)
        .collect();
    order.sort_unstable_by(|&x, &y| a.thread_weights[y].cmp(&a.thread_weights[x]));

    let mut out = String::new();
    let _ = writeln!(out, "\n{BOLD}Threads{RESET}");
    for ti in order {
        let tw = a.thread_weights[ti];
        let pct = tw as f64 / tot * 100.0;
        let mut top = String::new();
        for (k, &(sid, w)) in a.thread_self[ti].iter().take(3).enumerate() {
            if k > 0 {
                top.push_str(", ");
            }
            let _ = write!(
                top,
                "{} ({:.0}%)",
                a.syms[sid as usize].name,
                w as f64 / tw.max(1) as f64 * 100.0
            );
        }
        let _ = writeln!(
            out,
            "  {CYAN}{:>5.1}%{RESET}  {:<16} {DIM}{top}{RESET}",
            pct, a.thread_names[ti]
        );
    }
    out
}

// ---------------------------------------------------------------------------
// Self-Contained Interactive SVG Flamegraph & Differential SVG
// ---------------------------------------------------------------------------

struct SvgRect {
    depth: usize,
    x: f64,
    w: f64,
    sym_id: u32,
    weight: u64,
    diff_pct: Option<f64>,
}

/// Builds a map from frame prefix (`&[u32]` of symbol IDs) to baseline total percentage.
fn build_base_prefix_pct(
    a: &ProfileAnalysis,
    base: &ParsedFolded,
    invert: bool,
) -> FxHashMap<Vec<u32>, f64> {
    let mut name_to_sym: FxHashMap<&str, u32> = FxHashMap::default();
    for (i, s) in a.syms.iter().enumerate() {
        name_to_sym.insert(s.name.as_str(), i as u32);
    }
    let btot = base.total_weight.max(1) as f64;
    let mut map: FxHashMap<Vec<u32>, f64> = FxHashMap::default();
    let mut prefix: Vec<u32> = Vec::with_capacity(64);
    for (frames, w) in &base.stacks {
        let pct = *w as f64 / btot * 100.0;
        prefix.clear();
        if invert {
            for f in frames.iter().rev() {
                let Some(&sid) = name_to_sym.get(f.as_str()) else {
                    break;
                };
                prefix.push(sid);
                if let Some(slot) = map.get_mut(prefix.as_slice()) {
                    *slot += pct;
                } else {
                    map.insert(prefix.clone(), pct);
                }
            }
        } else {
            for f in frames {
                let Some(&sid) = name_to_sym.get(f.as_str()) else {
                    break;
                };
                prefix.push(sid);
                if let Some(slot) = map.get_mut(prefix.as_slice()) {
                    *slot += pct;
                } else {
                    map.insert(prefix.clone(), pct);
                }
            }
        }
    }
    map
}

fn build_rects(
    stacks: &[(Vec<u32>, u64)],
    total_weight: u64,
    inner_w: f64,
    invert: bool,
    base_prefix_pct: Option<&FxHashMap<Vec<u32>, f64>>,
) -> (Vec<SvgRect>, usize) {
    if total_weight == 0 || stacks.is_empty() {
        return (Vec::new(), 1);
    }

    let owned_inv: Vec<(Vec<u32>, u64)>;
    let ordered: &[(Vec<u32>, u64)] = if invert {
        let mut map: FxHashMap<Vec<u32>, u64> = FxHashMap::default();
        for (s, w) in stacks {
            let mut rev = s.clone();
            rev.reverse();
            *map.entry(rev).or_insert(0) += *w;
        }
        let mut v: Vec<(Vec<u32>, u64)> = map.into_iter().collect();
        v.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        owned_inv = v;
        &owned_inv
    } else {
        stacks
    };

    let tot_f = total_weight as f64;
    let scale = inner_w / tot_f;
    let mut max_depth = 1usize;
    for (st, _) in ordered {
        if st.len() > max_depth {
            max_depth = st.len();
        }
    }

    // Active open frames per depth: `(sym_id, start_weight, acc_weight)`.
    let mut open: Vec<Option<(u32, u64, u64)>> = vec![None; max_depth];
    let mut prefix_scratch: Vec<u32> = Vec::with_capacity(max_depth);
    let mut rects: Vec<SvgRect> = Vec::new();
    let mut x_weight = 0u64;

    for (st, w) in ordered {
        let mut common = 0usize;
        while common < st.len() && common < max_depth {
            match open[common] {
                Some((sid, _, _)) if sid == st[common] => common += 1,
                _ => break,
            }
        }
        for d in (common..max_depth).rev() {
            if let Some((sid, start_w, acc_w)) = open[d].take() {
                let px_w = acc_w as f64 * scale;
                if px_w >= 0.4 {
                    let diff_pct = base_prefix_pct.map(|bm| {
                        prefix_scratch.clear();
                        for od in &open[..d] {
                            if let Some((psid, _, _)) = *od {
                                prefix_scratch.push(psid);
                            }
                        }
                        prefix_scratch.push(sid);
                        let cur_pct = acc_w as f64 / tot_f * 100.0;
                        let base_pct = bm.get(prefix_scratch.as_slice()).copied().unwrap_or(0.0);
                        cur_pct - base_pct
                    });
                    rects.push(SvgRect {
                        depth: d,
                        x: start_w as f64 * scale,
                        w: px_w,
                        sym_id: sid,
                        weight: acc_w,
                        diff_pct,
                    });
                }
            }
        }
        for d in 0..common {
            if let Some(entry) = &mut open[d] {
                entry.2 += *w;
            }
        }
        for d in common..st.len() {
            open[d] = Some((st[d], x_weight, *w));
        }
        x_weight += *w;
    }
    for d in (0..max_depth).rev() {
        if let Some((sid, start_w, acc_w)) = open[d].take() {
            let px_w = acc_w as f64 * scale;
            if px_w >= 0.4 {
                let diff_pct = base_prefix_pct.map(|bm| {
                    prefix_scratch.clear();
                    for od in &open[..d] {
                        if let Some((psid, _, _)) = *od {
                            prefix_scratch.push(psid);
                        }
                    }
                    prefix_scratch.push(sid);
                    let cur_pct = acc_w as f64 / tot_f * 100.0;
                    let base_pct = bm.get(prefix_scratch.as_slice()).copied().unwrap_or(0.0);
                    cur_pct - base_pct
                });
                rects.push(SvgRect {
                    depth: d,
                    x: start_w as f64 * scale,
                    w: px_w,
                    sym_id: sid,
                    weight: acc_w,
                    diff_pct,
                });
            }
        }
    }

    (rects, max_depth)
}

fn name_hash_unit(name: &str) -> f64 {
    let mut h = 2166136261u32;
    for b in name.bytes() {
        h ^= b as u32;
        h = h.wrapping_mul(16777619);
    }
    (h % 1000) as f64 / 1000.0
}

fn frame_fill_rgb(sym: &SymEntry, diff_pct: Option<f64>) -> (u8, u8, u8) {
    if let Some(dp) = diff_pct {
        let mag = (dp.abs() / 10.0).min(1.0);
        if dp > 0.05 {
            let gb = (235.0 - mag * 175.0) as u8;
            return (245, gb, gb);
        } else if dp < -0.05 {
            let rg = (235.0 - mag * 175.0) as u8;
            return (rg, rg, 245);
        }
        return (232, 232, 232);
    }
    let v = name_hash_unit(&sym.name);
    match sym.bucket {
        FrameBucket::User => (
            (225.0 + v * 28.0) as u8,
            (125.0 + v * 85.0) as u8,
            (40.0 + v * 35.0) as u8,
        ),
        FrameBucket::Std => (
            (75.0 + v * 35.0) as u8,
            (165.0 + v * 45.0) as u8,
            (195.0 + v * 40.0) as u8,
        ),
        FrameBucket::Neort => (
            (155.0 + v * 40.0) as u8,
            (115.0 + v * 35.0) as u8,
            (210.0 + v * 35.0) as u8,
        ),
        FrameBucket::Alloc => (
            (220.0 + v * 30.0) as u8,
            (85.0 + v * 40.0) as u8,
            (175.0 + v * 45.0) as u8,
        ),
        FrameBucket::Native => {
            let c = (168.0 + v * 40.0) as u8;
            (c, c, c.saturating_add(8))
        }
    }
}

fn xml_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            _ => out.push(ch),
        }
    }
    out
}

pub fn write_flamegraph_svg(
    a: &ProfileAnalysis,
    title: &str,
    diff_base: Option<&ParsedFolded>,
    out_path: &Path,
) -> io::Result<()> {
    let file = std::fs::File::create(out_path)?;
    let mut w = io::BufWriter::with_capacity(64 * 1024, file);

    let width = 1600usize;
    let xpad = 12.0f64;
    let inner_w = width as f64 - xpad * 2.0;
    let row_h = 18.0f64;
    let top_pad = 58.0f64;
    let bot_pad = 36.0f64;

    let base_flame = diff_base.map(|b| build_base_prefix_pct(a, b, false));
    let base_icicle = diff_base.map(|b| build_base_prefix_pct(a, b, true));

    let (flame_rects, max_depth) = build_rects(
        &a.folded,
        a.total_weight,
        inner_w,
        false,
        base_flame.as_ref(),
    );
    let (icicle_rects, _) = build_rects(
        &a.folded,
        a.total_weight,
        inner_w,
        true,
        base_icicle.as_ref(),
    );

    // Pre-escape symbol names, file basenames, and base colors once per unique symbol.
    let mut esc_names: Vec<String> = Vec::with_capacity(a.syms.len());
    let mut esc_files: Vec<String> = Vec::with_capacity(a.syms.len());
    let mut char_counts: Vec<usize> = Vec::with_capacity(a.syms.len());
    let mut base_rgb: Vec<(u8, u8, u8)> = Vec::with_capacity(a.syms.len());
    for sym in &a.syms {
        esc_names.push(xml_escape(&sym.name));
        esc_files.push(xml_escape(basename(&sym.file)));
        char_counts.push(sym.name.chars().count());
        base_rgb.push(frame_fill_rgb(sym, None));
    }

    let height = (top_pad + bot_pad + (max_depth as f64 + 1.0) * row_h) as usize;
    let wall_ms = a.wall_ns as f64 / 1e6;
    let tot = a.total_weight.max(1) as f64;

    let subtitle = if diff_base.is_some() {
        format!(
            "Differential profile ({}, {} samples, {:.1}ms wall) | Red = slower, Blue = faster",
            a.backend, a.sample_count, wall_ms
        )
    } else {
        format!(
            "{} | {} samples | {:.1}ms wall | Orange=user  Teal=std  Purple=neort  Magenta=alloc  Gray=native",
            a.backend, a.sample_count, wall_ms
        )
    };

    writeln!(w, r#"<?xml version="1.0" standalone="no"?>"#)?;
    writeln!(
        w,
        r#"<svg version="1.1" width="{width}" height="{height}" onload="init(evt)" viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg">"#
    )?;
    writeln!(
        w,
        r##"<defs><linearGradient id="bg" y1="0" y2="1" x1="0" x2="0"><stop stop-color="#f8f8f5" offset="5%"/><stop stop-color="#eeeee8" offset="95%"/></linearGradient></defs>"##
    )?;
    writeln!(
        w,
        r#"<style type="text/css">
  text {{ font-family: "Segoe UI", Consolas, Menlo, monospace; font-size: 11px; fill: #1a1a1a; }}
  #title {{ font-size: 16px; font-weight: 600; text-anchor: middle; }}
  #subtitle {{ font-size: 11.5px; fill: #555; text-anchor: middle; }}
  #details {{ font-size: 12px; fill: #222; }}
  #matched {{ font-size: 12px; fill: #222; text-anchor: end; }}
  .btn {{ cursor: pointer; font-size: 12px; fill: #1a1a1a; font-weight: 600; }}
  #unzoom.hide {{ opacity: 0.0; pointer-events: none; }}
  .func_g:hover {{ stroke: #000; stroke-width: 0.7; cursor: pointer; }}
  .func_g text {{ pointer-events: none; }}
</style>"#
    )?;
    writeln!(
        w,
        r#"<script type="text/ecmascript"><![CDATA[
  var details, matchedtxt, searching = 0, inverted = 0;
  var xpad = {xpad:.1}, innerW = {inner_w:.1}, zoomX = 0, zoomW = {inner_w:.1};
  function init(evt) {{
    details = document.getElementById("details").firstChild;
    matchedtxt = document.getElementById("matched");
  }}
  function activeGroup() {{ return document.getElementById(inverted ? "view-icicle" : "view-flame"); }}
  window.addEventListener("keydown", function(e) {{
    if (e.keyCode === 114 || (e.ctrlKey && e.keyCode === 70)) {{ e.preventDefault(); search_prompt(); }}
    else if (e.keyCode === 27) {{ reset_search(); unzoom(); }}
  }});
  function s(g) {{ details.nodeValue = g.getElementsByTagName("title")[0].textContent; }}
  function c() {{ details.nodeValue = "Click frame to zoom | Invert for leaf-first view | Ctrl+F search | Esc reset"; }}
  function toggle_invert() {{
    reset_search(); unzoom();
    inverted = inverted ? 0 : 1;
    document.getElementById("view-flame").style.display = inverted ? "none" : "";
    document.getElementById("view-icicle").style.display = inverted ? "" : "none";
    document.getElementById("invert-btn").textContent = inverted ? "Normal View" : "Invert (Leaves)";
  }}
  function update_text(txt, x, w, name) {{
    txt.setAttribute("x", (x + 3).toFixed(1));
    var chars = Math.floor((w - 6) / 6.6);
    if (chars < 3) txt.textContent = "";
    else if (name.length <= chars) txt.textContent = name;
    else txt.textContent = name.substring(0, chars - 2) + "..";
  }}
  function zoom(g) {{
    var zx = parseFloat(g.getAttribute("data-x"));
    var zw = parseFloat(g.getAttribute("data-w"));
    var zd = parseInt(g.getAttribute("data-d"), 10);
    zoomX = zx; zoomW = zw;
    var scale = innerW / zw;
    document.getElementById("unzoom").classList.remove("hide");
    var els = activeGroup().getElementsByClassName("func_g");
    for (var i = 0; i < els.length; i++) {{
      var el = els[i];
      var ex = parseFloat(el.getAttribute("data-x"));
      var ew = parseFloat(el.getAttribute("data-w"));
      var ed = parseInt(el.getAttribute("data-d"), 10);
      var rect = el.getElementsByTagName("rect")[0];
      var txt = el.getElementsByTagName("text")[0];
      if (ed < zd) {{
        if (ex + ew <= zx || ex >= zx + zw) {{ el.style.display = "none"; }}
        else {{
          el.style.display = ""; el.style.opacity = "0.5";
          rect.setAttribute("x", xpad.toFixed(1));
          rect.setAttribute("width", innerW.toFixed(1));
          update_text(txt, xpad, innerW, el.getAttribute("data-name"));
        }}
      }} else {{
        if (ex + ew <= zx + 0.0001 || ex >= zx + zw - 0.0001) {{ el.style.display = "none"; }}
        else {{
          el.style.display = ""; el.style.opacity = "1.0";
          var nx = xpad + (ex - zx) * scale;
          var nw = ew * scale;
          if (nw < 0.5) {{ el.style.display = "none"; continue; }}
          rect.setAttribute("x", nx.toFixed(1));
          rect.setAttribute("width", Math.max(0.5, nw - 0.5).toFixed(1));
          update_text(txt, nx, nw, el.getAttribute("data-name"));
        }}
      }}
    }}
  }}
  function unzoom() {{
    zoomX = 0; zoomW = innerW;
    document.getElementById("unzoom").classList.add("hide");
    var els = activeGroup().getElementsByClassName("func_g");
    for (var i = 0; i < els.length; i++) {{
      var el = els[i];
      el.style.display = ""; el.style.opacity = "1.0";
      var ex = parseFloat(el.getAttribute("data-x"));
      var ew = parseFloat(el.getAttribute("data-w"));
      var rect = el.getElementsByTagName("rect")[0];
      var txt = el.getElementsByTagName("text")[0];
      rect.setAttribute("x", (xpad + ex).toFixed(1));
      rect.setAttribute("width", Math.max(0.5, ew - 0.5).toFixed(1));
      update_text(txt, xpad + ex, ew, el.getAttribute("data-name"));
    }}
  }}
  function reset_search() {{
    var groups = ["view-flame", "view-icicle"];
    for (var gi = 0; gi < groups.length; gi++) {{
      var els = document.getElementById(groups[gi]).getElementsByClassName("func_g");
      for (var i = 0; i < els.length; i++) {{
        els[i].getElementsByTagName("rect")[0].setAttribute("fill", els[i].getAttribute("data-orig-fill"));
      }}
    }}
    matchedtxt.textContent = "";
    searching = 0;
  }}
  function search_prompt() {{
    if (searching) {{ reset_search(); return; }}
    var term = prompt("Search regex (e.g. physics|rt_vec|alloc):", "");
    if (!term) return;
    var re;
    try {{ re = new RegExp(term, "i"); }} catch (e) {{ alert("Invalid regex: " + e.message); return; }}
    var els = activeGroup().getElementsByClassName("func_g");
    var ivs = [];
    for (var i = 0; i < els.length; i++) {{
      var el = els[i];
      var rect = el.getElementsByTagName("rect")[0];
      if (re.test(el.getAttribute("data-name"))) {{
        rect.setAttribute("fill", "rgb(230,0,230)");
        var ex = parseFloat(el.getAttribute("data-x"));
        var ee = ex + parseFloat(el.getAttribute("data-w"));
        var cl = Math.max(ex, zoomX), cr = Math.min(ee, zoomX + zoomW);
        if (cr > cl) ivs.push([cl, cr]);
      }} else {{
        rect.setAttribute("fill", el.getAttribute("data-orig-fill"));
      }}
    }}
    ivs.sort(function(a, b) {{ return a[0] - b[0]; }});
    var cov = 0, cs = -1, ce = -1;
    for (var j = 0; j < ivs.length; j++) {{
      if (ivs[j][0] > ce) {{ if (ce > cs) cov += (ce - cs); cs = ivs[j][0]; ce = ivs[j][1]; }}
      else if (ivs[j][1] > ce) {{ ce = ivs[j][1]; }}
    }}
    if (ce > cs) cov += (ce - cs);
    matchedtxt.textContent = "Matched: " + (cov / zoomW * 100.0).toFixed(1) + "%";
    searching = 1;
  }}
]]></script>"#
    )?;
    writeln!(w, r#"<rect x="0" y="0" width="{width}" height="{height}" fill="url(#bg)"/>"#)?;
    writeln!(w, r#"<text id="title" x="{}" y="22">{}</text>"#, width / 2, xml_escape(title))?;
    writeln!(w, r#"<text id="subtitle" x="{}" y="40">{}</text>"#, width / 2, xml_escape(&subtitle))?;
    writeln!(w, r#"<text id="unzoom" class="btn hide" x="14" y="22" onclick="unzoom()">Reset Zoom</text>"#)?;
    writeln!(w, r#"<text id="invert-btn" class="btn" x="{}" y="22" text-anchor="end" onclick="toggle_invert()">Invert (Leaves)</text>"#, width - 82)?;
    writeln!(w, r#"<text id="search" class="btn" x="{}" y="22" text-anchor="end" onclick="search_prompt()">Search</text>"#, width - 14)?;
    writeln!(w, r#"<text id="details" x="14" y="{}">Click frame to zoom | Invert for leaf-first view | Ctrl+F search | Esc reset</text>"#, height - 12)?;
    writeln!(w, r#"<text id="matched" x="{}" y="{}"></text>"#, width - 14, height - 12)?;

    let base_y = height as f64 - bot_pad - row_h;
    let views: [(&str, bool, &[SvgRect], bool); 2] = [
        ("view-flame", false, &flame_rects, false),
        ("view-icicle", true, &icicle_rects, true),
    ];
    let mut trunc_buf = String::with_capacity(64);
    for (id, hidden, rects, top_down) in views {
        if hidden {
            writeln!(w, r#"<g id="{id}" style="display:none">"#)?;
        } else {
            writeln!(w, r#"<g id="{id}">"#)?;
        }
        for r in rects {
            let sid = r.sym_id as usize;
            let sym = &a.syms[sid];
            let fstat = a.fn_stats[sid];
            let y = if top_down {
                top_pad + r.depth as f64 * row_h
            } else {
                base_y - r.depth as f64 * row_h
            };
            let (cr, cg, cb) = if r.diff_pct.is_some() {
                frame_fill_rgb(sym, r.diff_pct)
            } else {
                base_rgb[sid]
            };
            let pct = r.weight as f64 / tot * 100.0;
            let self_pct = fstat.self_weight as f64 / tot * 100.0;
            let ms = wall_ms * (r.weight as f64 / tot);
            let esc_name = &esc_names[sid];
            let rx = xpad + r.x;
            let rw = (r.w - 0.5).max(0.5);

            write!(
                w,
                r#"<g class="func_g" data-x="{:.2}" data-w="{:.2}" data-d="{}" data-name="{esc_name}" data-orig-fill="rgb({cr},{cg},{cb})" onmouseover="s(this)" onmouseout="c()" onclick="zoom(this)"><title>{esc_name}"#,
                r.x, r.w, r.depth
            )?;
            if !sym.file.is_empty() && sym.line > 0 {
                write!(w, " ({}:{})", esc_files[sid], sym.line)?;
            }
            write!(w, " | {pct:.2}% ({ms:.1}ms) | fn self {self_pct:.2}%")?;
            if sym.fn_id.is_some() {
                write!(w, " | {} spills, {}", sym.num_spills, format_bytes(sym.code_bytes))?;
            }
            if let Some(dp) = r.diff_pct {
                write!(w, " | delta {dp:+.2}%")?;
            }
            write!(
                w,
                r#"</title><rect x="{rx:.1}" y="{y:.1}" width="{rw:.1}" height="{:.1}" fill="rgb({cr},{cg},{cb})" rx="1.5" ry="1.5"/><text x="{:.1}" y="{:.1}">"#,
                row_h - 1.5,
                rx + 3.0,
                y + 12.5
            )?;
            let chars = ((r.w - 6.0) / 6.6).floor() as isize;
            if chars >= 3 {
                if (char_counts[sid] as isize) <= chars {
                    w.write_all(esc_name.as_bytes())?;
                } else {
                    let take = (chars - 2).max(1) as usize;
                    trunc_buf.clear();
                    for ch in sym.name.chars().take(take) {
                        match ch {
                            '&' => trunc_buf.push_str("&amp;"),
                            '<' => trunc_buf.push_str("&lt;"),
                            '>' => trunc_buf.push_str("&gt;"),
                            '"' => trunc_buf.push_str("&quot;"),
                            _ => trunc_buf.push(ch),
                        }
                    }
                    trunc_buf.push_str("..");
                    w.write_all(trunc_buf.as_bytes())?;
                }
            }
            writeln!(w, "</text></g>")?;
        }
        writeln!(w, "</g>")?;
    }

    writeln!(w, "</svg>")?;
    w.flush()
}
