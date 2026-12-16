use std::sync::atomic::{AtomicU64, Ordering};

use neoc::config::{CompileOptions, OptConfig, TargetArch};
use neoc::driver::compile_file;
use neoc::ir::{IrFunc, IrType, Op, Term, verify_ir};
use neoc::link::{CodeBuf, jit::JitMemory, link_functions_full};
use neoc::opt::{OptScratch, run_ir_opts};
use neoc::regalloc::{RegAllocScratch, RegAllocation, TargetDesc, allocate_regs, plan_frame};
use neoc::runtime::{
    NeoTableHeader, TABLE_COL_PTRS_OFFSET, TABLE_DIRTY_COLS_OFFSET, TABLE_STRUCT_EPOCH_OFFSET,
    rt_table_clear, rt_table_drop, rt_table_new, rt_table_push_row, rt_triple_drop,
    rt_triple_front_ptr, rt_triple_new_table, rt_triple_publish, rt_triple_swap,
};

#[test]
fn test_table_dirty_header_and_triple_buffer_propagation() {
    assert_eq!(TABLE_DIRTY_COLS_OFFSET, 24);
    assert_eq!(TABLE_STRUCT_EPOCH_OFFSET, 32);
    assert_eq!(TABLE_COL_PTRS_OFFSET, 40);
    assert_eq!(std::mem::size_of::<NeoTableHeader>(), 40);

    let elem_sizes = [4u32, 4u32];
    let tbl = rt_table_new(2, elem_sizes.as_ptr(), 4);
    unsafe {
        let hdr = &mut *(tbl as *mut NeoTableHeader);
        assert_eq!(hdr.dirty_cols, !0u64);
        assert_eq!(hdr.struct_epoch, 1);

        hdr.dirty_cols = 0;

        let row = [1.0f32, 2.0f32];
        let offsets = [0u32, 4u32];
        rt_table_push_row(tbl, row.as_ptr() as *const u8, offsets.as_ptr());

        assert_eq!(hdr.struct_epoch, 2);
        assert_eq!(hdr.dirty_cols, !0u64);

        hdr.dirty_cols = 0;
        rt_table_clear(tbl);
        assert_eq!(hdr.struct_epoch, 3);
        assert_eq!(hdr.dirty_cols, !0u64);
    }
    rt_table_drop(tbl);

    // Verify TripleBuffer[Table[T]].swap() marks all columns dirty and bumps struct_epoch
    let t0 = rt_table_new(2, elem_sizes.as_ptr(), 4);
    let t1 = rt_table_new(2, elem_sizes.as_ptr(), 4);
    let t2 = rt_table_new(2, elem_sizes.as_ptr(), 4);
    let tb = rt_triple_new_table(t0, t1, t2);
    unsafe {
        rt_triple_publish(tb);
        let swapped = rt_triple_swap(tb);
        assert_eq!(swapped, 1);

        let new_front = rt_triple_front_ptr(tb);
        let nfh = &*(new_front as *const NeoTableHeader);
        assert_eq!(nfh.dirty_cols, !0u64);
    }
    rt_triple_drop(tb);
}

#[test]
fn test_inline_relaxed_atomic_ir_codegen_and_jit() {
    // Build `fn(ptr: Ptr, bits: i64) -> i64`:
    //   StoreRelaxed64 [ptr + 0], 0x10
    //   AtomicOrRelaxed64 [ptr + 0], bits
    //   return LoadRelaxed64 [ptr + 0]
    let mut f = IrFunc::new();
    f.param_types = vec![IrType::Ptr, IrType::I64];
    f.ret_types = vec![IrType::I64];
    let bb = f.create_block(&[IrType::Ptr, IrType::I64]);
    f.begin_block(bb);
    let p_ptr = f.block_params[0];
    let p_bits = f.block_params[1];
    let c16 = f.push_inst(bb, IrType::I64, Op::ConstInt(0x10));
    f.push_inst(
        bb,
        IrType::Void,
        Op::StoreRelaxed64 {
            ptr: p_ptr,
            offset: 0,
            val: c16,
        },
    );
    f.push_inst(
        bb,
        IrType::Void,
        Op::AtomicOrRelaxed64 {
            ptr: p_ptr,
            offset: 0,
            val: p_bits,
        },
    );
    let loaded = f.push_inst(
        bb,
        IrType::I64,
        Op::LoadRelaxed64 {
            ptr: p_ptr,
            offset: 0,
        },
    );
    let ret_args = f.push_args(&[loaded]);
    f.blocks[bb.0 as usize].term = Term::Ret(ret_args);

    verify_ir(&f).expect("IR verify failed");
    let cfg = OptConfig::default();
    let mut opt_scratch = OptScratch::default();
    run_ir_opts(&mut f, &cfg, &mut opt_scratch);
    verify_ir(&f).expect("IR verify after opt failed");

    let arch = TargetArch::host();
    let target = TargetDesc::for_arch(arch);
    let mut ra_scratch = RegAllocScratch::default();
    let mut alloc = RegAllocation::default();
    allocate_regs(&f, &target, &cfg, &mut ra_scratch, &mut alloc);
    let frame = plan_frame(&f, &target, &alloc, &cfg);
    let mut buf = CodeBuf::new();
    match arch {
        TargetArch::X86_64 => neoc::x86_64::emit_x64(&f, &target, &alloc, &frame, &cfg, &mut buf)
            .expect("x64 emit failed"),
        TargetArch::AArch64 => {
            let mut arm_scratch = neoc::aarch64::Arm64EmitScratch::default();
            neoc::aarch64::emit_arm64(&f, &target, &alloc, &frame, &cfg, &mut arm_scratch, &mut buf)
                .expect("arm64 emit failed");
        }
    }

    // Confirm `lock or` (0xF0) emitted on x86-64
    if arch == TargetArch::X86_64 {
        assert!(
            buf.bytes().contains(&0xF0),
            "expected LOCK prefix (0xF0) for AtomicOrRelaxed64"
        );
    }

    let linked = link_functions_full(arch, &[buf], &[], Some(0), &[None], false).expect("link failed");
    let jit = JitMemory::from_code(&linked.code).expect("jit failed");
    let func: extern "C" fn(*mut u64, i64) -> i64 =
        unsafe { std::mem::transmute(jit.fn_ptr(linked.entry_offset.expect("entry"))) };

    let slot = AtomicU64::new(0);
    let out = func(slot.as_ptr(), 0x05);
    assert_eq!(out, 0x15);
    assert_eq!(slot.load(Ordering::Relaxed), 0x15);
}

#[test]
fn test_std_ui_m1_layout_and_cpu_tile_renderer() {
    let src = r#"
use ui.schema
use ui.tiles
use ui.layout
use ui.render_cpu

fn main() -> i32:
    mut ui = ui_new(128, 128, 1.0)
    mut cpu = cpu_renderer_new(128, 128, UI_DARK_BG)

    # Frame 1: Flat LayoutBox centering (no primitives emitted until ui_end_frame)
    ui_begin_frame(mut ui, 128, 128, -1.0, -1.0, false, false)
    with ui.center():
        with ui.flow_right(8.0, 0.0):
            ui_rect(mut ui, 32.0, 32.0, UI_RED, 0.0)
            ui_rect(mut ui, 32.0, 32.0, UI_BLUE, 0.0)
    assert(ui.prims.count == 0)
    assert(ui.boxes.count == 5)
    ui_end_frame(mut ui)

    # Total centered width = 32 + 8 + 32 = 72 -> x0 = (128 - 72) / 2 = 28, y0 = (128 - 32) / 2 = 48
    assert(ui.prims.count == 2)
    assert(ui.prims.x[0] == 28.0)
    assert(ui.prims.y[0] == 48.0)
    assert(ui.prims.x[1] == 68.0)
    assert(ui.prims.y[1] == 48.0)

    rendered = cpu_render_dirty_tiles(mut cpu, ui.tiles, ui.prims)
    assert(rendered > 0)

    # Verify center pixel of left (red) rect at (44, 64) and right (blue) rect at (84, 64)
    assert(cpu.pixels[64 * 128 + 44] == UI_RED)
    assert(cpu.pixels[64 * 128 + 84] == UI_BLUE)
    # Verify untouched background corner pixel at (2, 2)
    assert(cpu.pixels[2 * 128 + 2] == UI_DARK_BG)

    # Idle frame: clearing dirty tiles must rasterize 0 tiles
    tile_grid_clear_dirty(mut ui.tiles)
    idle_rendered = cpu_render_dirty_tiles(mut cpu, ui.tiles, ui.prims)
    assert(idle_rendered == 0)

    # Frame 2: Large centered container (> 64 boxes) resolved in one reverse + forward pass
    ui_begin_frame(mut ui, 128, 128, -1.0, -1.0, false, false)
    with ui.center():
        mut k: u32 = 0
        loop k < 70:
            ui_rect(mut ui, 20.0, 1.0, UI_GREEN, 0.0)
            k += 1
    assert(ui.prims.count == 0)
    assert(ui.boxes.count == 72)
    ui_end_frame(mut ui)
    assert(ui.prims.count == 70)
    assert(ui.prims.x[0] == 54.0)
    assert(ui.prims.y[0] == 29.0)

    # First-frame interaction inside a centered group, without a previous layout.
    ui_begin_frame(mut ui, 128, 128, 68.0, 48.0, true, true)
    with ui.center():
        with ui.panel(LAYOUT_FLOW_RIGHT, 72.0, 32.0, 8.0, 0.0):
            assert(!ui_button(mut ui, 32.0, 32.0, UI_RED, UI_GREEN, 0.0))
            assert(ui_button(mut ui, 32.0, 32.0, UI_BLUE, UI_GREEN, 0.0))
    ui_end_frame(mut ui)
    assert(ui.prims.x[1] == 68.0 && ui.prims.y[1] == 48.0)

    # Uneven work, partial edge tiles, and an external persistent framebuffer.
    ui_begin_frame(mut ui, 527, 513, -1.0, -1.0, false, false)
    ui_rect(mut ui, 527.0, 67.0, UI_RED, 6.0)
    ui_end_frame(mut ui)
    mut dst = Vec[u32]()
    dst.resize(527 * 513 + 1, UI_BLUE)
    empty = Vec[u32]()
    assert(cpu_render_into(dst.as_mut_slice(), cpu.par_tiles.as_mut_slice(), cpu.bg, ui.tiles, ui.prims, empty.as_slice()) == 289)
    cpu_renderer_resize(mut cpu, 527, 513)
    cpu_render_tile_band(cpu.pixels.as_mut_slice(), cpu.par_tiles.as_mut_slice(), 527, 513, 0, 17, cpu.bg, false, ui.tiles, ui.prims, empty.as_slice())
    mut j: u64 = 0
    loop j < 527 * 513:
        assert(dst[j] == cpu.pixels[j])
        j += 1
    assert(dst[j] == UI_BLUE)

    # Every partial width, plus a one-row bottom edge and a guard pixel.
    mut w: u32 = 1
    loop w <= 32:
        mut grid = tile_grid_new(w, 33)
        tile_grid_mark_all_dirty(mut grid)
        _ = tile_grid_extract_dirty(mut grid)
        n = (w as u64) * 33
        dst[n] = UI_BLUE
        cpu.pixels[n] = UI_BLUE
        cpu_render_tile_band(dst.as_mut_slice(), cpu.par_tiles.as_mut_slice(), w, 33, 0, 2, UI_RED, false, grid, ui.prims, empty.as_slice())
        cpu_copy_dirty_tiles(cpu.pixels.as_mut_slice(), dst.as_slice(), grid)
        assert(dst[n] == UI_BLUE && cpu.pixels[n] == UI_BLUE)
        assert(cpu.pixels[0] == UI_RED && cpu.pixels[n - 1] == UI_RED)
        w += 1
    return 0
"#;

    let tmp_path = std::env::temp_dir().join("neolang_ui_m1_test.neo");
    std::fs::write(&tmp_path, src).expect("write temp neo file");
    // Ensure compile_file finds ./std/ by placing temp file in workspace or passing current_dir
    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_m1_test.neo");
    std::fs::write(&ws_tmp, src).expect("write ws temp neo file");

    let res = compile_file(&ws_tmp, CompileOptions::default());
    let _ = std::fs::remove_file(&ws_tmp);
    let _ = std::fs::remove_file(&tmp_path);

    let compiled = match res {
        Ok(c) => c,
        Err(e) => panic!("compile_file failed:\n{e}"),
    };
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let exit_code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(exit_code, 0);
}

#[test]
fn test_std_ui_per_tile_hash_damage_immunity() {
    let src = r#"
use ui.schema
use ui.tiles
use ui.layout

fn main() -> i32:
    mut ui = ui_new(128, 128, 1.0)

    # Frame 1: single rect in bottom-right tile (tile 15: x=96..120, y=96..120)
    ui_begin_frame(mut ui, 128, 128, -1.0, -1.0, false, false)
    ui_put_shape(mut ui, UiPrim(x: 96.0, y: 96.0, w: 24.0, h: 24.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_BLUE, ..default), 0, 0.0)
    ui_end_frame(mut ui)
    assert(ui.tiles.dirty_list.len == 16)
    tile_grid_clear_dirty(mut ui.tiles)

    # Frame 2: identical frame -> 0 dirty tiles
    ui_begin_frame(mut ui, 128, 128, -1.0, -1.0, false, false)
    ui_put_shape(mut ui, UiPrim(x: 96.0, y: 96.0, w: 24.0, h: 24.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_BLUE, ..default), 0, 0.0)
    ui_end_frame(mut ui)
    assert(ui.tiles.dirty_list.len == 0)

    # Frame 3: insert a tooltip rect in top-left tile (tile 0) BEFORE the bottom-right rect.
    # Primitive index of bottom-right rect shifts 0 -> 1, yet ONLY tile 0 should be dirty!
    ui_begin_frame(mut ui, 128, 128, -1.0, -1.0, false, false)
    ui_put_shape(mut ui, UiPrim(x: 4.0, y: 4.0, w: 20.0, h: 20.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_RED, ..default), 0, 0.0)
    ui_put_shape(mut ui, UiPrim(x: 96.0, y: 96.0, w: 24.0, h: 24.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_BLUE, ..default), 0, 0.0)
    ui_end_frame(mut ui)
    assert(ui.tiles.dirty_list.len == 1)
    assert(ui.tiles.dirty_list[0] == 0)
    tile_grid_clear_dirty(mut ui.tiles)

    # Frame 4: swap Z-order of two overlapping rects in tile 0 -> tile 0 must be dirty!
    ui_begin_frame(mut ui, 128, 128, -1.0, -1.0, false, false)
    ui_put_shape(mut ui, UiPrim(x: 4.0, y: 4.0, w: 20.0, h: 20.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_RED, ..default), 0, 0.0)
    ui_put_shape(mut ui, UiPrim(x: 8.0, y: 8.0, w: 16.0, h: 16.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_GREEN, ..default), 0, 0.0)
    ui_put_shape(mut ui, UiPrim(x: 96.0, y: 96.0, w: 24.0, h: 24.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_BLUE, ..default), 0, 0.0)
    ui_end_frame(mut ui)
    assert(ui.tiles.dirty_list.len == 1 && ui.tiles.dirty_list[0] == 0)
    tile_grid_clear_dirty(mut ui.tiles)

    ui_begin_frame(mut ui, 128, 128, -1.0, -1.0, false, false)
    ui_put_shape(mut ui, UiPrim(x: 8.0, y: 8.0, w: 16.0, h: 16.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_GREEN, ..default), 0, 0.0)
    ui_put_shape(mut ui, UiPrim(x: 4.0, y: 4.0, w: 20.0, h: 20.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_RED, ..default), 0, 0.0)
    ui_put_shape(mut ui, UiPrim(x: 96.0, y: 96.0, w: 24.0, h: 24.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_BLUE, ..default), 0, 0.0)
    ui_end_frame(mut ui)
    assert(ui.tiles.dirty_list.len == 1 && ui.tiles.dirty_list[0] == 0)
    tile_grid_clear_dirty(mut ui.tiles)

    # Frame 5: remove both top-left rects -> ONLY tile 0 dirty, tile 15 stays clean!
    ui_begin_frame(mut ui, 128, 128, -1.0, -1.0, false, false)
    ui_put_shape(mut ui, UiPrim(x: 96.0, y: 96.0, w: 24.0, h: 24.0, clip_min_x: 0.0, clip_min_y: 0.0, clip_max_x: 128.0, clip_max_y: 128.0, color: UI_BLUE, ..default), 0, 0.0)
    ui_end_frame(mut ui)
    assert(ui.tiles.dirty_list.len == 1 && ui.tiles.dirty_list[0] == 0)

    return 0
"#;
    let ws_tmp = std::path::PathBuf::from("examples/_tmp_ui_tile_hash_test.neo");
    std::fs::write(&ws_tmp, src).expect("write ws temp neo file");
    let res = compile_file(&ws_tmp, CompileOptions::default());
    let _ = std::fs::remove_file(&ws_tmp);
    let compiled = res.expect("compile_file failed");
    let jit = JitMemory::from_code(&compiled.linked.code).expect("jit failed");
    let exit_code = jit.call_i32(compiled.linked.entry_offset.expect("entry"));
    assert_eq!(exit_code, 0);
}
