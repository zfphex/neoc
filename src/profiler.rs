use std::cell::RefCell;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Mutex, OnceLock};

/// Serialized hardware counter read (sub-nanosecond tick resolution).
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn read_hardware_counter() -> u64 {
    let mut val: u64;
    unsafe {
        core::arch::asm!(
            "isb",
            "mrs {0}, cntvct_el0",
            out(reg) val,
            options(nostack, nomem),
        );
    }
    val
}

/// System counter frequency in Hz.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
pub fn read_hardware_frequency() -> u64 {
    let mut val: u64;
    unsafe {
        core::arch::asm!(
            "mrs {0}, cntfrq_el0",
            out(reg) val,
            options(nostack, nomem),
        );
    }
    val
}

/// Serialized x86_64 time-stamp counter read (LFENCE + RDTSC).
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn read_hardware_counter() -> u64 {
    let mut low: u32;
    let mut high: u32;
    unsafe {
        core::arch::asm!(
            "lfence",
            "rdtsc",
            out("eax") low,
            out("edx") high,
            options(nostack, nomem),
        );
    }
    ((high as u64) << 32) | (low as u64)
}

/// Calibrated counter frequency on x86_64.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
pub fn read_hardware_frequency() -> u64 {
    static FREQ: OnceLock<u64> = OnceLock::new();
    *FREQ.get_or_init(|| {
        let t0 = std::time::Instant::now();
        let c0 = read_hardware_counter();
        std::thread::sleep(std::time::Duration::from_millis(5));
        let elapsed = t0.elapsed().as_nanos();
        let c1 = read_hardware_counter();
        if elapsed > 0 {
            let f = ((c1.saturating_sub(c0) as u128 * 1_000_000_000) / elapsed) as u64;
            f.max(1_000_000)
        } else {
            1_000_000_000
        }
    })
}

/// Fallback for non-x86/ARM platforms.
#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
pub fn read_hardware_counter() -> u64 {
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    let start = START.get_or_init(std::time::Instant::now);
    start.elapsed().as_nanos() as u64
}

#[cfg(not(any(target_arch = "aarch64", target_arch = "x86_64")))]
#[inline(always)]
pub fn read_hardware_frequency() -> u64 {
    1_000_000_000
}

/// Calibrate the median probe read overhead in counter ticks.
pub fn calibrate_timer_overhead() -> u64 {
    static OVERHEAD: OnceLock<u64> = OnceLock::new();
    *OVERHEAD.get_or_init(|| {
        const SAMPLES: usize = 512;
        let mut deltas = [0u64; SAMPLES];
        for i in 0..SAMPLES {
            let t0 = read_hardware_counter();
            let t1 = read_hardware_counter();
            deltas[i] = t1.saturating_sub(t0);
        }
        deltas.sort_unstable();
        deltas[SAMPLES / 2]
    })
}

#[inline(always)]
pub fn ticks_to_nanos(ticks: u64) -> u64 {
    let freq = read_hardware_frequency();
    if freq == 0 {
        return ticks;
    }
    ((ticks as u128 * 1_000_000_000) / (freq as u128)) as u64
}

#[inline(always)]
pub fn nanos_to_ticks(nanos: u64) -> u64 {
    let freq = read_hardware_frequency();
    ((nanos as u128 * freq as u128) / 1_000_000_000) as u64
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u16)]
pub enum EventKind {
    Enter = 0,
    Exit = 1,
    Mark = 2,
    Alloc = 3,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ProfileEvent {
    pub timestamp: u64,
    pub span_id: u32,
    pub event_kind: u16,
    pub thread_id: u16,
    pub value: u64,
}

#[derive(Clone, Debug)]
pub struct SpanMetadata {
    pub id: u32,
    pub name: String,
    pub file: String,
    pub line: u32,
    pub col: u32,
}

pub struct SpanRegistry {
    spans: Mutex<Vec<SpanMetadata>>,
}

impl SpanRegistry {
    pub const fn new() -> Self {
        Self {
            spans: Mutex::new(Vec::new()),
        }
    }

    pub fn register(&self, name: String, file: String, line: u32, col: u32) -> u32 {
        let mut spans = self.spans.lock().unwrap();
        // Check if identical span already exists
        for (idx, s) in spans.iter().enumerate() {
            if s.name == name && s.file == file && s.line == line && s.col == col {
                return idx as u32;
            }
        }
        let id = spans.len() as u32;
        spans.push(SpanMetadata {
            id,
            name,
            file,
            line,
            col,
        });
        id
    }

    pub fn get(&self, id: u32) -> Option<SpanMetadata> {
        let spans = self.spans.lock().unwrap();
        spans.get(id as usize).cloned()
    }

    pub fn all(&self) -> Vec<SpanMetadata> {
        let spans = self.spans.lock().unwrap();
        spans.clone()
    }

    pub fn clear(&self) {
        let mut spans = self.spans.lock().unwrap();
        spans.clear();
    }
}

pub static GLOBAL_REGISTRY: SpanRegistry = SpanRegistry::new();

pub struct ThreadTraceRing {
    pub thread_id: u16,
    pub events: Vec<ProfileEvent>,
    pub max_events: usize,
}

impl ThreadTraceRing {
    pub fn new(thread_id: u16, max_events: usize) -> Self {
        Self {
            thread_id,
            events: Vec::with_capacity(max_events.min(1024)),
            max_events,
        }
    }

    #[inline(always)]
    pub fn record(&mut self, span_id: u32, kind: EventKind, value: u64) {
        if self.events.len() < self.max_events {
            let ts = read_hardware_counter();
            self.events.push(ProfileEvent {
                timestamp: ts,
                span_id,
                event_kind: kind as u16,
                thread_id: self.thread_id,
                value,
            });
        }
    }

    pub fn drain_events(&mut self) -> Vec<ProfileEvent> {
        std::mem::take(&mut self.events)
    }
}

static NEXT_THREAD_ID: AtomicU32 = AtomicU32::new(0);
static GLOBAL_ACTIVE: AtomicBool = AtomicBool::new(false);
static ACTIVE_SESSION_NAME: Mutex<Option<String>> = Mutex::new(None);
static COLLECTED_EVENTS: Mutex<Vec<ProfileEvent>> = Mutex::new(Vec::new());

thread_local! {
    static LOCAL_RING: RefCell<ThreadTraceRing> = RefCell::new(ThreadTraceRing::new(
        NEXT_THREAD_ID.fetch_add(1, Ordering::Relaxed) as u16,
        131_072, // 128k events per thread
    ));
}

/// Check if profiling session is currently recording.
#[inline(always)]
pub fn is_active() -> bool {
    GLOBAL_ACTIVE.load(Ordering::Acquire)
}

/// Begin a profiling recording session.
pub fn start_session(name: &str) {
    let mut session_name = ACTIVE_SESSION_NAME.lock().unwrap();
    *session_name = Some(name.to_string());
    {
        let mut collected = COLLECTED_EVENTS.lock().unwrap();
        collected.clear();
    }
    LOCAL_RING.with(|r| {
        r.borrow_mut().events.clear();
    });
    GLOBAL_ACTIVE.store(true, Ordering::Release);
}

/// Flush thread-local events to the global event collector.
pub fn flush_thread_events() {
    LOCAL_RING.with(|r| {
        let events = r.borrow_mut().drain_events();
        if !events.is_empty() {
            let mut collected = COLLECTED_EVENTS.lock().unwrap();
            collected.extend(events);
        }
    });
}

/// Stop the current profiling session and generate an aggregated report.
pub fn stop_session() -> ProfileReport {
    GLOBAL_ACTIVE.store(false, Ordering::Release);
    flush_thread_events();

    let session_name = ACTIVE_SESSION_NAME.lock().unwrap().clone().unwrap_or_else(|| "default".to_string());
    let mut events = {
        let mut collected = COLLECTED_EVENTS.lock().unwrap();
        std::mem::take(&mut *collected)
    };

    // Sort events strictly by timestamp to produce a coherent multi-thread timeline
    events.sort_by_key(|e| e.timestamp);

    ProfileReport::build(&session_name, events, GLOBAL_REGISTRY.all())
}

/// Record entering a profiled span.
#[inline(always)]
pub fn enter_span(span_id: u32) {
    if is_active() {
        LOCAL_RING.with(|r| {
            r.borrow_mut().record(span_id, EventKind::Enter, 0);
        });
    }
}

/// Record exiting a profiled span.
#[inline(always)]
pub fn exit_span(span_id: u32) {
    if is_active() {
        LOCAL_RING.with(|r| {
            r.borrow_mut().record(span_id, EventKind::Exit, 0);
        });
    }
}

/// Record an instantaneous mark event with an arbitrary metric value.
#[inline(always)]
pub fn mark_event(span_id: u32, value: u64) {
    if is_active() {
        LOCAL_RING.with(|r| {
            r.borrow_mut().record(span_id, EventKind::Mark, value);
        });
    }
}

/// Record a memory allocation event.
#[inline(always)]
pub fn record_alloc(bytes: usize) {
    if is_active() {
        LOCAL_RING.with(|r| {
            r.borrow_mut().record(0, EventKind::Alloc, bytes as u64);
        });
    }
}

#[derive(Clone, Debug)]
pub struct SpanStats {
    pub span_id: u32,
    pub name: String,
    pub file: String,
    pub line: u32,
    pub col: u32,
    pub call_count: u64,
    pub total_ticks: u64,
    pub self_ticks: u64,
    pub min_ticks: u64,
    pub max_ticks: u64,
    pub p50_ticks: u64,
    pub p90_ticks: u64,
    pub p99_ticks: u64,
    pub durations_ticks: Vec<u64>,
}

impl SpanStats {
    pub fn new(id: u32, name: String, file: String, line: u32, col: u32) -> Self {
        Self {
            span_id: id,
            name,
            file,
            line,
            col,
            call_count: 0,
            total_ticks: 0,
            self_ticks: 0,
            min_ticks: u64::MAX,
            max_ticks: 0,
            p50_ticks: 0,
            p90_ticks: 0,
            p99_ticks: 0,
            durations_ticks: Vec::new(),
        }
    }

    pub fn finalize(&mut self) {
        if self.durations_ticks.is_empty() {
            self.min_ticks = 0;
            return;
        }
        self.durations_ticks.sort_unstable();
        let len = self.durations_ticks.len();
        self.min_ticks = self.durations_ticks[0];
        self.max_ticks = self.durations_ticks[len - 1];
        self.p50_ticks = self.durations_ticks[(len * 50) / 100];
        self.p90_ticks = self.durations_ticks[(len * 90) / 100];
        self.p99_ticks = self.durations_ticks[(len * 99) / 100];
    }
}

#[derive(Clone, Debug)]
pub struct TimelineSpan {
    pub span_id: u32,
    pub thread_id: u16,
    pub name: String,
    pub start_ts: u64,
    pub end_ts: u64,
    pub depth: usize,
}

#[derive(Clone, Debug)]
pub struct ProfileReport {
    pub session_name: String,
    pub min_ts: u64,
    pub total_wall_ticks: u64,
    pub total_wall_nanos: u64,
    pub overhead_per_probe_ticks: u64,
    pub frequency_hz: u64,
    pub stats: Vec<SpanStats>,
    pub timeline_spans: Vec<TimelineSpan>,
    pub total_alloc_bytes: u64,
    pub alloc_count: u64,
}

impl ProfileReport {
    pub fn build(session_name: &str, events: Vec<ProfileEvent>, spans: Vec<SpanMetadata>) -> Self {
        let overhead = calibrate_timer_overhead();
        let freq = read_hardware_frequency();

        let mut span_map = std::collections::BTreeMap::<u32, SpanStats>::new();
        for s in &spans {
            span_map.insert(s.id, SpanStats::new(s.id, s.name.clone(), s.file.clone(), s.line, s.col));
        }

        let mut timeline_spans = Vec::new();
        let mut thread_stacks = std::collections::HashMap::<u16, Vec<(u32, u64, u64)>>::new(); // (span_id, start_ts, child_ticks)
        let mut min_ts = u64::MAX;
        let mut max_ts = 0u64;
        let mut total_alloc_bytes = 0u64;
        let mut alloc_count = 0u64;

        for ev in &events {
            min_ts = min_ts.min(ev.timestamp);
            max_ts = max_ts.max(ev.timestamp);

            match ev.event_kind {
                0 => {
                    // Enter
                    let stack = thread_stacks.entry(ev.thread_id).or_default();
                    stack.push((ev.span_id, ev.timestamp, 0));
                }
                1 => {
                    // Exit
                    let stack = thread_stacks.entry(ev.thread_id).or_default();
                    if let Some((s_id, start_ts, child_ticks)) = stack.pop() {
                        if s_id == ev.span_id && ev.timestamp >= start_ts {
                            let raw_dur = ev.timestamp - start_ts;
                            let dur = raw_dur.saturating_sub(overhead);
                            let self_dur = dur.saturating_sub(child_ticks);

                            if let Some(parent) = stack.last_mut() {
                                parent.2 += dur;
                            }

                            let name = spans.get(s_id as usize).map(|s| s.name.clone()).unwrap_or_else(|| format!("span_{}", s_id));
                            timeline_spans.push(TimelineSpan {
                                span_id: s_id,
                                thread_id: ev.thread_id,
                                name: name.clone(),
                                start_ts,
                                end_ts: ev.timestamp,
                                depth: stack.len(),
                            });

                            let entry = span_map.entry(s_id).or_insert_with(|| {
                                SpanStats::new(s_id, name, String::new(), 0, 0)
                            });
                            entry.call_count += 1;
                            entry.total_ticks += dur;
                            entry.self_ticks += self_dur;
                            entry.durations_ticks.push(dur);
                        }
                    }
                }
                3 => {
                    // Alloc
                    total_alloc_bytes += ev.value;
                    alloc_count += 1;
                }
                _ => {}
            }
        }

        let mut stats: Vec<SpanStats> = span_map.into_values().collect();
        for s in &mut stats {
            s.finalize();
        }
        // Sort descending by total duration
        stats.sort_by(|a, b| b.total_ticks.cmp(&a.total_ticks));

        let min_ts = if min_ts == u64::MAX { 0 } else { min_ts };
        let total_wall_ticks = if max_ts >= min_ts {
            max_ts - min_ts
        } else {
            0
        };
        let total_wall_nanos = ticks_to_nanos(total_wall_ticks);

        // Sort timeline spans chronologically by start timestamp, with outer spans preceding inner spans.
        // This is critical for Chrome Tracing and Perfetto slice tracker nesting invariants.
        timeline_spans.sort_by(|a, b| {
            a.thread_id
                .cmp(&b.thread_id)
                .then_with(|| a.start_ts.cmp(&b.start_ts))
                .then_with(|| b.end_ts.cmp(&a.end_ts))
                .then_with(|| a.depth.cmp(&b.depth))
        });

        // Sanitize timeline spans per thread to ensure strict nesting:
        // No child slice may start before or end after its enclosing parent slice.
        let mut sanitized_spans = Vec::with_capacity(timeline_spans.len());
        let mut thread_groups = std::collections::BTreeMap::<u16, Vec<TimelineSpan>>::new();
        for s in timeline_spans {
            thread_groups.entry(s.thread_id).or_default().push(s);
        }

        for (_tid, spans_in_thread) in thread_groups {
            let mut stack: Vec<(u64, u64)> = Vec::new(); // (start_ts, end_ts)
            let mut prev_sibling_end = 0u64;

            for mut s in spans_in_thread {
                while let Some(&(_, parent_end)) = stack.last() {
                    if s.start_ts >= parent_end {
                        prev_sibling_end = parent_end;
                        stack.pop();
                    } else {
                        break;
                    }
                }

                if let Some(&(parent_start, parent_end)) = stack.last() {
                    s.start_ts = s.start_ts.max(parent_start);
                    if s.end_ts > parent_end {
                        s.end_ts = parent_end;
                    }
                } else if s.start_ts < prev_sibling_end {
                    s.start_ts = prev_sibling_end;
                }

                if s.end_ts < s.start_ts {
                    s.end_ts = s.start_ts;
                }

                let cur_start = s.start_ts;
                let cur_end = s.end_ts;
                sanitized_spans.push(s);
                stack.push((cur_start, cur_end));
            }
        }

        Self {
            session_name: session_name.to_string(),
            min_ts,
            total_wall_ticks,
            total_wall_nanos,
            overhead_per_probe_ticks: overhead,
            frequency_hz: freq,
            stats,
            timeline_spans: sanitized_spans,
            total_alloc_bytes,
            alloc_count,
        }
    }

    /// Render human-readable ASCII summary table with timing and percentiles.
    pub fn render_summary_table(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "\n=== NeoLang Profile Summary: '{}' ===\n",
            self.session_name
        ));
        out.push_str(&format!(
            "Total Wall Time: {:.3} ms ({} ticks) | Timer Freq: {:.2} MHz | Probe Overhead: {} ticks\n",
            self.total_wall_nanos as f64 / 1_000_000.0,
            self.total_wall_ticks,
            self.frequency_hz as f64 / 1_000_000.0,
            self.overhead_per_probe_ticks,
        ));
        if self.alloc_count > 0 {
            out.push_str(&format!(
                "Allocations: {} calls, total {:.2} KB\n",
                self.alloc_count,
                self.total_alloc_bytes as f64 / 1024.0
            ));
        }
        out.push_str("-------------------------------------------------------------------------------------------------------------\n");
        out.push_str(&format!(
            "{:<32} {:>8} {:>12} {:>12} {:>10} {:>10} {:>10} {:>8}\n",
            "Span Name", "Calls", "Total (ms)", "Self (ms)", "p50 (us)", "p90 (us)", "p99 (us)", "Self %"
        ));
        out.push_str("-------------------------------------------------------------------------------------------------------------\n");

        for s in &self.stats {
            let total_ms = ticks_to_nanos(s.total_ticks) as f64 / 1_000_000.0;
            let self_ms = ticks_to_nanos(s.self_ticks) as f64 / 1_000_000.0;
            let p50_us = ticks_to_nanos(s.p50_ticks) as f64 / 1_000.0;
            let p90_us = ticks_to_nanos(s.p90_ticks) as f64 / 1_000.0;
            let p99_us = ticks_to_nanos(s.p99_ticks) as f64 / 1_000.0;
            let self_pct = if self.total_wall_ticks > 0 {
                (s.self_ticks as f64 / self.total_wall_ticks as f64) * 100.0
            } else {
                0.0
            };

            let name_display = if s.name.len() > 30 {
                format!("{}...", &s.name[..27])
            } else {
                s.name.clone()
            };

            out.push_str(&format!(
                "{:<32} {:>8} {:>12.3} {:>12.3} {:>10.2} {:>10.2} {:>10.2} {:>7.1}%\n",
                name_display, s.call_count, total_ms, self_ms, p50_us, p90_us, p99_us, self_pct
            ));
        }
        out.push_str("-------------------------------------------------------------------------------------------------------------\n");
        out
    }

    /// Render standard Google Chrome Trace Event Format JSON.
    /// Compatible with chrome://tracing and https://ui.perfetto.dev.
    pub fn render_chrome_trace_json(&self) -> String {
        let mut out = String::new();
        out.push_str("{\"traceEvents\":[\n");

        let mut first = true;
        for s in &self.timeline_spans {
            if !first {
                out.push_str(",\n");
            }
            first = false;

            let start_ns = ticks_to_nanos(s.start_ts.saturating_sub(self.min_ts));
            let end_ns = ticks_to_nanos(s.end_ts.saturating_sub(self.min_ts));
            let dur_ns = end_ns.saturating_sub(start_ns);

            let start_us = start_ns as f64 / 1000.0;
            let dur_us = dur_ns as f64 / 1000.0;

            out.push_str(&format!(
                "  {{\"name\": \"{}\", \"cat\": \"profile\", \"ph\": \"X\", \"ts\": {:.3}, \"dur\": {:.3}, \"pid\": 1, \"tid\": {}}}",
                escape_json_str(&s.name),
                start_us,
                dur_us,
                s.thread_id
            ));
        }

        out.push_str("\n],\n\"displayTimeUnit\": \"ms\"\n}\n");
        out
    }

    /// Render collapsed stack traces (folded format) for flame graph tools:
    /// e.g. "main;physics;broadphase 420"
    pub fn render_collapsed_stacks(&self) -> String {
        let mut out = String::new();
        for s in &self.stats {
            let samples = (ticks_to_nanos(s.self_ticks) / 10_000).max(1);
            out.push_str(&format!("{} {}\n", s.name.replace(';', "_"), samples));
        }
        out
    }

    /// Render self-contained, standalone interactive SVG Flame Graph.
    /// Pure Rust generation with zero external crates.
    pub fn render_flamegraph_svg(&self) -> String {
        let width = 1200usize;
        let row_height = 24usize;
        let mut max_depth = 0usize;

        for s in &self.timeline_spans {
            max_depth = max_depth.max(s.depth);
        }
        let total_rows = (max_depth + 1).max(1);
        let height = 80 + total_rows * (row_height + 4);

        let mut svg = String::new();
        svg.push_str(&format!(
            "<svg xmlns=\"http://www.w3.org/2000/svg\" viewBox=\"0 0 {} {}\" width=\"100%\" height=\"100%\" style=\"background: #1e1e2e; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif;\">\n",
            width, height
        ));
        svg.push_str("<defs>\n");
        svg.push_str("  <style>\n");
        svg.push_str("    .title { font-size: 16px; font-weight: bold; fill: #cdd6f4; }\n");
        svg.push_str("    .subtitle { font-size: 12px; fill: #a6adc8; }\n");
        svg.push_str("    .box { stroke: rgba(0, 0, 0, 0.3); stroke-width: 0.5px; transition: fill 0.1s; cursor: pointer; }\n");
        svg.push_str("    .box:hover { stroke: #ffffff; stroke-width: 1.5px; opacity: 0.9; }\n");
        svg.push_str("    .label { font-size: 11px; fill: #11111b; font-weight: 500; pointer-events: none; }\n");
        svg.push_str("  </style>\n");
        svg.push_str("</defs>\n");

        svg.push_str(&format!(
            "<text x=\"20\" y=\"30\" class=\"title\">NeoLang Flame Graph: {}</text>\n",
            escape_xml_str(&self.session_name)
        ));
        svg.push_str(&format!(
            "<text x=\"20\" y=\"48\" class=\"subtitle\">Total Wall: {:.2} ms | Spans: {} | Threads: {}</text>\n",
            self.total_wall_nanos as f64 / 1_000_000.0,
            self.timeline_spans.len(),
            self.timeline_spans.iter().map(|s| s.thread_id).max().unwrap_or(0) + 1
        ));

        let min_ts = self.timeline_spans.iter().map(|s| s.start_ts).min().unwrap_or(0);
        let max_ts = self.timeline_spans.iter().map(|s| s.end_ts).max().unwrap_or(min_ts + 1);
        let total_range = (max_ts - min_ts).max(1) as f64;
        let usable_width = (width - 40) as f64;

        for s in &self.timeline_spans {
            let rel_start = (s.start_ts.saturating_sub(min_ts)) as f64;
            let rel_end = (s.end_ts.saturating_sub(min_ts)) as f64;
            let x = 20.0 + (rel_start / total_range) * usable_width;
            let w = (((rel_end - rel_start) / total_range) * usable_width).max(2.0);
            let y = 60 + s.depth * (row_height + 4);

            let dur_ms = ticks_to_nanos(s.end_ts.saturating_sub(s.start_ts)) as f64 / 1_000_000.0;
            let color = compute_flame_color(&s.name);

            svg.push_str(&format!(
                "<g><rect class=\"box\" x=\"{:.1}\" y=\"{}\" width=\"{:.1}\" height=\"{}\" fill=\"{}\" rx=\"3\" ry=\"3\"><title>{} ({:.3} ms)</title></rect>",
                x, y, w, row_height, color, escape_xml_str(&s.name), dur_ms
            ));

            if w > 35.0 {
                let max_chars = ((w - 8.0) / 7.0) as usize;
                let text_label = if s.name.len() > max_chars && max_chars > 3 {
                    format!("{}...", &s.name[..max_chars - 3])
                } else if s.name.len() <= max_chars {
                    s.name.clone()
                } else {
                    String::new()
                };
                if !text_label.is_empty() {
                    svg.push_str(&format!(
                        "<text class=\"label\" x=\"{:.1}\" y=\"{}\">{}</text>",
                        x + 4.0, y + 16, escape_xml_str(&text_label)
                    ));
                }
            }
            svg.push_str("</g>\n");
        }

        svg.push_str("</svg>\n");
        svg
    }
}

fn compute_flame_color(name: &str) -> &'static str {
    // Warm flame graph color palette (red, amber, yellow, orange)
    const PALETTE: [&str; 8] = [
        "#f38ba8", // red
        "#fab387", // peach
        "#f9e2af", // yellow
        "#eeba8b", // soft orange
        "#eba0ac", // maroon
        "#f5c2e7", // pink
        "#a6e3a1", // soft green
        "#89dceb", // sky
    ];
    let mut hash = 5381u32;
    for &b in name.as_bytes() {
        hash = ((hash << 5).wrapping_add(hash)).wrapping_add(b as u32);
    }
    PALETTE[(hash as usize) % PALETTE.len()]
}

fn escape_json_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn escape_xml_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '&' => out.push_str("&amp;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&apos;"),
            other => out.push(other),
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hardware_counter_and_frequency() {
        let c1 = read_hardware_counter();
        let freq = read_hardware_frequency();
        let c2 = read_hardware_counter();

        assert!(c1 > 0);
        assert!(freq > 0);
        assert!(c2 >= c1);
    }

    #[test]
    fn test_calibration_overhead() {
        let overhead = calibrate_timer_overhead();
        // Overhead should be reasonable (e.g. 0 to 5000 ticks)
        assert!(overhead < 100_000);
    }

    #[test]
    fn test_profile_session_and_report() {
        GLOBAL_REGISTRY.clear();
        let span_work = GLOBAL_REGISTRY.register("heavy_work".to_string(), "test.neo".to_string(), 10, 1);
        let span_sub = GLOBAL_REGISTRY.register("sub_task".to_string(), "test.neo".to_string(), 15, 5);

        start_session("unit_test");

        enter_span(span_work);
        std::thread::sleep(std::time::Duration::from_millis(2));

        enter_span(span_sub);
        std::thread::sleep(std::time::Duration::from_millis(1));
        exit_span(span_sub);

        exit_span(span_work);

        let report = stop_session();
        assert_eq!(report.session_name, "unit_test");
        assert!(report.total_wall_nanos > 0);
        assert_eq!(report.timeline_spans.len(), 2);

        let summary = report.render_summary_table();
        assert!(summary.contains("heavy_work"));
        assert!(summary.contains("sub_task"));

        let trace_json = report.render_chrome_trace_json();
        assert!(trace_json.contains("\"traceEvents\""));
        assert!(trace_json.contains("heavy_work"));

        let flame_svg = report.render_flamegraph_svg();
        assert!(flame_svg.contains("<svg"));
        assert!(flame_svg.contains("heavy_work"));
    }
}
