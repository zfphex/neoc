//! Microbenchmark comparing JIT-compiled PTDI (DBSP Z-set Slab + 2-level bitmask + 2-pass SoA)
//! against an ID-hashed immediate-mode baseline at N = 10,000 widgets.

use neort::ptdi::*;
use std::collections::HashMap;
use std::hint::black_box;
use std::time::Instant;

const N: u32 = 10_000;
const ITERS_FAST: u32 = 100_000;
const ITERS_FULL: u32 = 500;

fn main() {
    // 1. Setup PTDI with N = 10,000 slab-bound widgets
    let slab = rt_slab_new(std::mem::size_of::<i32>() as u64);
    for i in 0..N {
        let v = i as i32;
        rt_slab_insert(slab, &v as *const i32 as *const u8);
    }

    let ui = rt_ptdi_new();
    let root = rt_ptdi_root(ui, 1280.0, 0.0, AXIS_COL as i32, 0.0, 0.0);
    let list = rt_ptdi_box(ui, root, 1280.0, 0.0, AXIS_COL as i32, 0.0, 2.0);
    let bind = rt_ptdi_bind_slab(ui, list, slab, AXIS_COL as i32, 1280.0, 24.0);
    rt_ptdi_sync_slab(ui, bind, slab);
    let init_laid = rt_ptdi_layout(ui);
    assert_eq!(init_laid, N + 2);

    // Benchmark A: Idle frame (k = 0)
    let t0 = Instant::now();
    let mut acc = 0u64;
    for _ in 0..ITERS_FAST {
        acc += rt_ptdi_sync_slab(ui, bind, slab) as u64;
        acc += rt_ptdi_layout(ui) as u64;
    }
    let idle_ns = t0.elapsed().as_nanos() as f64 / ITERS_FAST as f64;
    black_box(acc);

    // Benchmark B: Sparse 1-item update (k = 1 out of 10,000)
    let t0 = Instant::now();
    let mut acc = 0u64;
    for it in 0..ITERS_FAST {
        let slot = it % N;
        let v = it as i32;
        rt_slab_set(slab, slot, &v as *const i32 as *const u8);
        acc += rt_ptdi_sync_slab(ui, bind, slab) as u64;
        acc += rt_ptdi_layout(ui) as u64;
    }
    let sparse1_ns = t0.elapsed().as_nanos() as f64 / ITERS_FAST as f64;
    black_box(acc);

    // Benchmark C: Sparse 10-item update (k = 10 out of 10,000)
    let t0 = Instant::now();
    let mut acc = 0u64;
    for it in 0..ITERS_FAST {
        for j in 0..10u32 {
            let slot = (it + j * 997) % N;
            let v = (it + j) as i32;
            rt_slab_set(slab, slot, &v as *const i32 as *const u8);
        }
        acc += rt_ptdi_sync_slab(ui, bind, slab) as u64;
        acc += rt_ptdi_layout(ui) as u64;
    }
    let sparse10_ns = t0.elapsed().as_nanos() as f64 / ITERS_FAST as f64;
    black_box(acc);

    // Benchmark D: Full-window resize (all N = 10,000 widgets re-laid out)
    let t0 = Instant::now();
    let mut acc = 0u64;
    for it in 0..ITERS_FULL {
        let w = if (it & 1) == 0 { 1280.0 } else { 1200.0 };
        rt_ptdi_set_size(ui, root, w, 0.0);
        rt_ptdi_set_size(ui, list, w, 0.0);
        acc += rt_ptdi_layout(ui) as u64;
    }
    let resize_ns = t0.elapsed().as_nanos() as f64 / ITERS_FULL as f64;
    black_box(acc);

    // Benchmark E: Hit-test at N = 10,000 widgets (cursor near item 5,000)
    let hit_y = 5000.0 * 26.0 + 10.0;
    let t0 = Instant::now();
    let mut hit_acc = 0u64;
    for it in 0..ITERS_FULL {
        let py = hit_y + ((it & 7) as f32);
        hit_acc += rt_ptdi_hit_test(ui, 100.0, py) as u64;
    }
    let hit_ns = t0.elapsed().as_nanos() as f64 / ITERS_FULL as f64;
    black_box(hit_acc);

    // Benchmark F: ID-hashed Immediate-Mode baseline (N = 10,000 widgets per frame)
    let mut id_table: HashMap<u64, [f32; 4]> = HashMap::with_capacity(N as usize * 2);
    for i in 0..N as u64 {
        let h = i.wrapping_mul(0x9E3779B97F4A7C15);
        id_table.insert(h, [0.0, (i as f32) * 26.0, 1280.0, 24.0]);
    }
    let t0 = Instant::now();
    let mut im_acc = 0.0f32;
    for _ in 0..ITERS_FULL {
        let mut y = 0.0f32;
        for i in 0..N as u64 {
            let h = i.wrapping_mul(0x9E3779B97F4A7C15);
            if let Some(rect) = id_table.get_mut(&h) {
                rect[0] = 0.0;
                rect[1] = y;
                rect[2] = 1280.0;
                rect[3] = 24.0;
                im_acc += rect[1];
            }
            y += 26.0;
        }
    }
    let imgui_ns = t0.elapsed().as_nanos() as f64 / ITERS_FULL as f64;
    black_box(im_acc);

    println!("PTDI Benchmark (N = {} widgets, cache line = {}B)", N, CACHE_LINE);
    println!("  Idle frame (k = 0):         {:>10.1} ns/frame", idle_ns);
    println!("  Sparse update (k = 1):      {:>10.1} ns/frame", sparse1_ns);
    println!("  Sparse update (k = 10):     {:>10.1} ns/frame", sparse10_ns);
    println!("  Window resize (N = 10,000): {:>10.1} ns/frame", resize_ns);
    println!("  Hit-test (N = 10,000):      {:>10.1} ns/query", hit_ns);
    println!("  ID-hashed IMGUI baseline:   {:>10.1} ns/frame", imgui_ns);
    println!("  Speedup (idle vs IMGUI):    {:>10.1}x", imgui_ns / idle_ns.max(0.1));
    println!("  Speedup (k=1 vs IMGUI):     {:>10.1}x", imgui_ns / sparse1_ns.max(0.1));
    println!("  Speedup (k=10 vs IMGUI):    {:>10.1}x", imgui_ns / sparse10_ns.max(0.1));

    rt_ptdi_drop(ui);
    rt_slab_drop(slab);
}
