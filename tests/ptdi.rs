//! End-to-end JIT tests for PTDI (Provenance-Typed Data-Flow UI) and DBSP Z-set `Slab[T]`.

use neoc::config::{CompileOptions, CompileProfile};
use neoc::driver::compile_file;
use neoc::link::jit::JitMemory;
use std::fs;

fn run_neo(name: &str, src: &str) -> i32 {
    let tmp_dir = std::env::temp_dir().join("neolang_ptdi_test");
    let _ = fs::create_dir_all(&tmp_dir);
    let neo_path = tmp_dir.join(format!("{name}.neo"));
    fs::write(&neo_path, src).expect("write temp neo file");
    let opts = CompileOptions {
        profile: CompileProfile::Native,
        ..CompileOptions::default()
    };
    let prog = compile_file(&neo_path, opts).unwrap_or_else(|e| {
        panic!("compile failed for {name}:\n{}", e.render());
    });
    let entry = prog.linked.entry_offset.expect("missing main");
    let jit = JitMemory::from_code(&prog.linked.code).expect("load JIT");
    jit.call_i32(entry)
}

#[test]
fn slab_generational_and_zset_deltas() {
    let src = r#"struct Row:
    val: i32 = 0
    weight: f32 = 1.0

fn main() -> i32:
    mut s = Slab[Row]()
    assert(s.len() == 0)
    assert(s.dirty_count() == 0)

    a = s.insert(Row(val: 10, weight: 1.5))
    b = s.insert(Row(val: 20, weight: 2.5))
    c = s.insert(Row(val: 30, weight: 3.5))
    assert(s.len() == 3)
    assert(s.dirty_count() == 3)
    assert(s.is_alive(a))
    assert(s.is_alive(b))
    assert(s.is_alive(c))

    rb = s.get(b)
    assert(rb.val == 20)

    # In-place update emits weight=0 delta
    assert(s.set(b, Row(val: 99, weight: 9.0)))
    assert(s.get(b).val == 99)
    assert(s.dirty_count() == 4)

    s.clear_deltas()
    assert(s.dirty_count() == 0)

    # Remove middle slot and verify reuse
    assert(s.remove(b))
    assert(!s.is_alive(b))
    assert(s.len() == 2)
    assert(s.dirty_count() == 1)

    d = s.insert(Row(val: 40, weight: 4.0))
    assert(d == b)
    assert(s.len() == 3)
    assert(s.get(d).val == 40)
    return 0
"#;
    assert_eq!(run_neo("slab_zset", src), 0);
}

#[test]
fn ptdi_id_free_loop_focus_stability() {
    let src = r#"fn main() -> i32:
    mut items = Slab[i32]()
    s0 = items.insert(100)
    s1 = items.insert(200)
    s2 = items.insert(300)

    mut ui = PtdiUi()
    root = ui.root(400.0, 600.0, 0, 10.0, 4.0)
    list = ui.box(root, 380.0, 0.0, 0, 0.0, 6.0)
    bind = ui.bind_slab(list, items, 0, 380.0, 30.0)

    # Sync initial 3 inserts via DBSP Z-set deltas
    synced = ui.sync_slab(bind, items)
    assert(synced == 3)
    assert(items.dirty_count() == 0)

    n0 = ui.slot_node(bind, s0)
    n1 = ui.slot_node(bind, s1)
    n2 = ui.slot_node(bind, s2)
    assert(n0 != n1)
    assert(n1 != n2)

    # Focus item s2 (3rd item)
    ui.set_focus(n2)
    assert(ui.focused() == n2)

    ui.layout()
    assert(ui.rect_y(n0) == 10.0)
    assert(ui.rect_y(n1) == 46.0)
    assert(ui.rect_y(n2) == 82.0)

    # Remove first item s0 and update s2 in place:
    # With no widget IDs at all, s2 keeps its exact UI node & focus!
    items.remove(s0)
    items.set(s2, 301)
    synced2 = ui.sync_slab(bind, items)
    assert(synced2 == 2)
    assert(ui.focused() == n2)
    assert(ui.slot_node(bind, s2) == n2)

    ui.layout()
    # n1 shifts up to y=10.0, n2 shifts up to y=46.0
    assert(ui.rect_y(n1) == 10.0)
    assert(ui.rect_y(n2) == 46.0)
    return 0
"#;
    assert_eq!(run_neo("ptdi_focus", src), 0);
}

#[test]
fn ptdi_two_pass_layout_and_fixed_width_wrapping() {
    let src = r#"fn main() -> i32:
    mut ui = PtdiUi()
    # Root column: width=300, auto height (0), pad=10, gap=8
    root = ui.root(300.0, 0.0, 0, 10.0, 8.0)

    # Fixed-width wrapping text: fixed_w=100, line_h=20, chars=25, char_w=10
    # 100 / 10 = 10 chars per line -> ceil(25 / 10) = 3 lines -> h = 60
    txt = ui.fixed_text(root, 100.0, 20.0, 25, 10.0)
    footer = ui.box(root, 280.0, 40.0, 0, 0.0, 0.0)

    ui.layout()
    assert(ui.rect_w(txt) == 100.0)
    assert(ui.rect_h(txt) == 60.0)
    # footer starts at pad(10) + txt.h(60) + gap(8) = 78
    assert(ui.rect_y(footer) == 78.0)
    # root auto height = pad(10)*2 + 60 + 8 + 40 = 128
    assert(ui.rect_h(root) == 128.0)

    # Update text length to 45 chars -> 5 lines -> h = 100
    ui.set_text_len(txt, 45)
    ui.layout()
    assert(ui.rect_h(txt) == 100.0)
    assert(ui.rect_y(footer) == 118.0)
    assert(ui.rect_h(root) == 168.0)
    return 0
"#;
    assert_eq!(run_neo("ptdi_wrap", src), 0);
}

#[test]
fn ptdi_sparse_bitmask_and_zero_work_idle() {
    let src = r#"fn main() -> i32:
    mut items = Slab[i32]()
    mut i: i32 = 0
    loop i < 2000:
        items.insert(i)
        i += 1

    mut ui = PtdiUi()
    root = ui.root(800.0, 0.0, 0, 0.0, 0.0)
    list = ui.box(root, 800.0, 0.0, 0, 0.0, 2.0)
    bind = ui.bind_slab(list, items, 0, 800.0, 24.0)

    synced = ui.sync_slab(bind, items)
    assert(synced == 2000)
    initial = ui.layout()
    assert(initial == 2002)

    # Idle frame: 0 deltas, 0 nodes laid out, 0 GPU draw patches
    assert(ui.sync_slab(bind, items) == 0)
    assert(ui.layout() == 0)
    assert(ui.dirty_draws() == 0)

    # Sparse single-item update: only 1 dirty node (the mutated item itself, no sibling re-walk)!
    items.set(500, 9999)
    assert(ui.sync_slab(bind, items) == 1)
    sparse_laid_out = ui.layout()
    assert(sparse_laid_out == 1)
    assert(ui.dirty_draws() == 1)
    return 0
"#;
    assert_eq!(run_neo("ptdi_sparse", src), 0);
}

#[test]
fn ptdi_hit_test_and_analytical_animation() {
    let src = r#"fn main() -> i32:
    mut ui = PtdiUi()
    root = ui.root(400.0, 300.0, 0, 10.0, 10.0)
    b0 = ui.box(root, 100.0, 40.0, 0, 0.0, 0.0)
    b1 = ui.box(root, 100.0, 40.0, 0, 0.0, 0.0)
    ui.layout()

    # b0 is at (10, 10, 100, 40); b1 is at (10, 60, 100, 40)
    assert(ui.hit_test(20.0, 20.0) == b0)
    assert(ui.hit_test(20.0, 75.0) == b1)
    assert(ui.hit_test(350.0, 250.0) == root)

    # Analytical cubic-out animation from 0.0 to 100.0 over [1.0, 2.0]
    ui.animate(b0, 0.0, 100.0, 1.0, 1.0)
    assert(ui.eval_anim(b0, 1.0) == 0.0)
    # At t=0.5, 1 - (0.5)^3 = 0.875 -> 87.5
    v_mid = ui.eval_anim(b0, 1.5)
    assert(v_mid > 87.4 && v_mid < 87.6)
    assert(ui.eval_anim(b0, 2.0) == 100.0)

    # Evaluating animations does not dirty the CPU layout tree!
    assert(ui.layout() == 0)
    return 0
"#;
    assert_eq!(run_neo("ptdi_hit_anim", src), 0);
}

#[test]
fn ptdi_ring_overflow_and_slab_aabb_hit_test() {
    let src = r#"fn main() -> i32:
    # Insert 5000 items (> MUT_RING_CAP = 4096) to exercise ring overflow sweep
    mut items = Slab[i32]()
    mut i: i32 = 0
    loop i < 5000:
        items.insert(i)
        i += 1

    mut ui = PtdiUi()
    root = ui.root(800.0, 0.0, 0, 0.0, 0.0)
    list = ui.box(root, 800.0, 0.0, 0, 0.0, 2.0)
    bind = ui.bind_slab(list, items, 0, 800.0, 24.0)

    synced = ui.sync_slab(bind, items)
    assert(synced == 5000)
    assert(ui.layout() == 5002)

    # O(1) slab-list hit-test on item 2500: y = 2500 * 26 = 65000
    n2500 = ui.slot_node(bind, 2500)
    assert(ui.hit_test(100.0, 65010.0) == n2500)
    # Clicking inside the 2px gap between items returns the list container
    assert(ui.hit_test(100.0, 65025.0) == list)

    # Remove item 0 -> item 1 shifts to y=0, O(1) hit-test stays accurate
    items.remove(0)
    assert(ui.sync_slab(bind, items) == 1)
    ui.layout()
    n1 = ui.slot_node(bind, 1)
    assert(ui.hit_test(100.0, 10.0) == n1)
    return 0
"#;
    assert_eq!(run_neo("ptdi_ring_overflow_hit", src), 0);
}
