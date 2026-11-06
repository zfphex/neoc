use std::fs::File;
use std::io::{self, BufWriter, Write};
use std::path::Path;

pub struct LineWriter<W: Write> {
    writer: W,
    pub lines: usize,
}

impl<W: Write> LineWriter<W> {
    pub fn new(writer: W) -> Self {
        Self { writer, lines: 0 }
    }

    #[inline(always)]
    pub fn emit(&mut self, line: &str) -> io::Result<()> {
        self.writer.write_all(line.as_bytes())?;
        self.writer.write_all(b"\n")?;
        self.lines += 1;
        Ok(())
    }

    pub fn flush(&mut self) -> io::Result<()> {
        self.writer.flush()
    }
}

pub fn generate_2m_benchmark(output_path: &Path) -> io::Result<usize> {
    if let Some(parent) = output_path.parent() {
        std::fs::create_dir_all(parent)?;
    }

    let file = File::create(output_path)?;
    let buf_writer = BufWriter::with_capacity(1024 * 1024, file);
    let mut lw = LineWriter::new(buf_writer);

    let domain_names = [
        "Linear Algebra & Matrix Kernels",
        "Physics Engine & Collision Detection",
        "Spatial ECS & Particle Systems",
        "Network Packet Protocol & Serialization",
        "Decision Trees & State Machines",
        "Audio DSP & Vector Synthesis",
        "High-Throughput Database Indexes",
        "Cryptographic Hashing & Compression",
        "Procedural Geometry & Ray Casting",
        "Master Dispatcher & Checksum Runner",
    ];

    for d in 1..=10 {
        let domain_target = d * 200_000;
        let d_name = domain_names[d - 1];

        // Domain Header
        lw.emit(&format!("# =============================================================================="))?;
        lw.emit(&format!("# DOMAIN {}: {}", d, d_name))?;
        lw.emit(&format!("# =============================================================================="))?;

        // 1. Structs: 250 structs per domain (total 2,500)
        // 125 StructScalar (exercises all scalar types: i8, u8, i16, u16, i32, u32, i64, u64, f32, f64, bool, str)
        for i in 0..125 {
            lw.emit(&format!("struct StructScalar_d{}_{}:", d, i))?;
            lw.emit("    v_i8: i8")?;
            lw.emit("    v_u8: u8")?;
            lw.emit("    v_i16: i16")?;
            lw.emit("    v_u16: u16")?;
            lw.emit("    v_i32: i32")?;
            lw.emit("    v_u32: u32")?;
            lw.emit("    v_i64: i64")?;
            lw.emit("    v_u64: u64")?;
            lw.emit("    v_f32: f32")?;
            lw.emit("    v_f64: f64")?;
            lw.emit("    active: bool")?;
            lw.emit("    tag: str")?;
        }

        // 125 StructNode (used by kernels, worker dispatchers, and JIT execution)
        for i in 0..125 {
            lw.emit(&format!("struct StructNode_d{}_{}:", d, i))?;
            lw.emit("    pos_x: i32")?;
            lw.emit("    pos_y: i32")?;
            lw.emit("    id: i32")?;
            lw.emit("    active: bool")?;
            lw.emit("    tag: str")?;
        }

        // 2. Enums: 150 enums per domain (total 1,500)
        // Exercises unit variants and tuple variants
        for i in 0..150 {
            lw.emit(&format!("enum State_d{}_{}:", d, i))?;
            lw.emit("    Idle")?;
            lw.emit("    Active(i32)")?;
            lw.emit("    Pending(i32)")?;
            lw.emit("    Completed(i32)")?;
        }

        // 3. Tables (SoA): 50 tables per domain (total 500)
        // Exercises SoA table storage with column types
        for i in 0..50 {
            lw.emit(&format!("table Table_d{}_{}(cap = 64):", d, i))?;
            lw.emit("    pos_x: f32")?;
            lw.emit("    pos_y: f32")?;
            lw.emit("    pos_z: f32")?;
            lw.emit("    vel_x: f32")?;
            lw.emit("    vel_y: f32")?;
            lw.emit("    vel_z: f32")?;
            lw.emit("    scale: f32")?;
            lw.emit("    active: f32")?;
        }

        // 4. Protos & Binds: 25 per domain (total 250)
        for i in 0..25 {
            lw.emit(&format!("proto Integrator_d{}_{}:", d, i))?;
            lw.emit(&format!("    step: sys(mut p: Table_d{}_{}, dt: f32) reads(pos_x, vel_x, active) writes(pos_x)", d, i))?;
            lw.emit(&format!("bind Physics_d{}_{} as Integrator_d{}_{}:", d, i, d, i))?;
            lw.emit(&format!("    step = sys_d{}_{}", d, i))?;
        }

        // 5. Systems: 100 per domain (total 1,000)
        // Vectorized data-oriented systems with where conditions
        for i in 0..100 {
            let tbl_idx = i % 50;
            lw.emit(&format!("sys sys_d{}_{}(mut p: Table_d{}_{}, dt: f32):", d, i, d, tbl_idx))?;
            lw.emit("    loop i in p.rows where p.active[i]:")?;
            lw.emit("        p.pos_x[i] += p.vel_x[i] * dt")?;
        }

        // 6. Domain Standard Helper Functions
        for i in 0..125 {
            lw.emit(&format!("fn worker_d{}_{}(s: StructNode_d{}_{}, d: i32):", d, i, d, i))?;
            lw.emit("    s.pos_x = 100")?;
        }

        lw.emit(&format!("fn double_d{}(x: i32) -> i32:", d))?;
        lw.emit("    return x * 2")?;

        lw.emit(&format!("fn builder_d{}(base: i32) -> i32:", d))?;
        lw.emit("    set factor: i32 = 2")?;
        lw.emit("    return base * factor")?;

        lw.emit(&format!("fn slice_sub_d{}(data: [i32], start: i32, count: i32) -> [i32] from data:", d))?;
        lw.emit("    data[start..start + count]")?;

        lw.emit(&format!("fn slice_sum_d{}(data: [i32]) -> i32:", d))?;
        lw.emit("    mut total: i32 = 0")?;
        lw.emit("    loop i in 0..data.len():")?;
        lw.emit("        total += data[i]")?;
        lw.emit("    return total")?;

        // 7. Domain Kernels: emit functions of ~78 lines until close to target
        let mut k = 0;
        while lw.lines + 120 < domain_target {
            let s_idx = k % 125;
            let e_idx = k % 150;
            emit_kernel_function(&mut lw, d, k, s_idx, e_idx)?;
            k += 1;
        }

        // 8. Concurrency Test & Domain Dispatcher
        lw.emit(&format!("fn concurrency_worker_d{}(s: StructNode_d{}_0, dummy: i32):", d, d))?;
        lw.emit("    s.pos_x = 100")?;
        lw.emit(&format!("fn test_concurrency_d{}(mut s: StructNode_d{}_0) -> i32:", d, d))?;
        lw.emit("    scope:")?;
        lw.emit(&format!("        spawn concurrency_worker_d{}(s, 0)", d))?;
        lw.emit("    parallel:")?;
        lw.emit(&format!("        concurrency_worker_d{}(s, 0)", d))?;
        lw.emit(&format!("        concurrency_worker_d{}(s, 0)", d))?;
        lw.emit("    return s.pos_x")?;

        lw.emit(&format!("fn domain{}_dispatch() -> i32:", d))?;
        lw.emit(&format!("    mut s0 = StructNode_d{}_0(pos_x: 10, pos_y: 20, id: 1, active: true, tag: \"init\")", d))?;
        lw.emit(&format!("    ref_s0 = StructNode_d{}_0(pos_x: 5, pos_y: 10, id: 2, active: false, tag: \"ref\")", d))?;
        lw.emit(&format!("    mut s10 = StructNode_d{}_10(pos_x: 10, pos_y: 20, id: 1, active: true, tag: \"init\")", d))?;
        lw.emit(&format!("    ref_s10 = StructNode_d{}_10(pos_x: 5, pos_y: 10, id: 2, active: false, tag: \"ref\")", d))?;
        lw.emit(&format!("    mut s50 = StructNode_d{}_50(pos_x: 10, pos_y: 20, id: 1, active: true, tag: \"init\")", d))?;
        lw.emit(&format!("    ref_s50 = StructNode_d{}_50(pos_x: 5, pos_y: 10, id: 2, active: false, tag: \"ref\")", d))?;
        lw.emit(&format!("    mut acc: i32 = {}", d))?;
        lw.emit(&format!("    acc += test_concurrency_d{}(s0)", d))?;
        if k > 0 {
            lw.emit(&format!("    acc += kernel_d{}_0(s0, 3, ref_s0)", d))?;
        }
        if k > 10 {
            lw.emit(&format!("    acc += kernel_d{}_10(s10, 2, ref_s10)", d))?;
        }
        if k > 50 {
            lw.emit(&format!("    acc += kernel_d{}_50(s50, 1, ref_s50)", d))?;
        }
        lw.emit(&format!("    acc += domain{}_calibrate(0)", d))?;
        lw.emit("    return acc")?;

        // 9. If Domain 10, emit main() before calibrator
        if d == 10 {
            lw.emit("fn main() -> i32:")?;
            lw.emit("    mut total: i32 = 0")?;
            for di in 1..=10 {
                lw.emit(&format!("    total += domain{}_dispatch()", di))?;
            }
            lw.emit("    return total")?;
        }

        // 10. Domain Line Calibrator: exactly hits domain_target
        let rem = domain_target.checked_sub(lw.lines).unwrap_or(0);
        assert!(rem >= 4, "Domain {} remaining lines too small: {}", d, rem);
        emit_calibrator(&mut lw, d, rem)?;

        assert_eq!(lw.lines, domain_target, "Domain {} failed to hit exact line target", d);
    }

    assert_eq!(lw.lines, 2_000_000, "Benchmark file failed to hit 2,000,000 lines");
    lw.flush()?;

    Ok(lw.lines)
}

fn emit_kernel_function<W: Write>(
    lw: &mut LineWriter<W>,
    domain: usize,
    k_idx: usize,
    s_idx: usize,
    e_idx: usize,
) -> io::Result<()> {
    // Exactly 76 lines per kernel function
    lw.emit(&format!("fn kernel_d{}_{}(mut node: StructNode_d{}_{}, own delta: i32, borrow ref_node: StructNode_d{}_{}) -> i32:", domain, k_idx, domain, s_idx, domain, s_idx))?;
    lw.emit("    set multiplier: i32 = 3")?;
    lw.emit("    node.id += delta")?;
    lw.emit("    with mut node:")?;
    lw.emit("        node.pos_x += delta")?;
    lw.emit("        node.pos_y += 1")?;
    lw.emit(&format!("    worker_d{}_{}(node, 0)", domain, s_idx))?;
    lw.emit("    node.pos_x += 1")?;
    lw.emit("    node.pos_y += 1")?;
    lw.emit("    node.pos_x -= 1")?;
    lw.emit("    node.pos_y -= 1")?;
    lw.emit(&format!("    st = State_d{}_{}.Active(node.id)", domain, e_idx))?;
    lw.emit("    mut acc: i32 = 0")?;
    lw.emit("    match st:")?;
    lw.emit(&format!("        State_d{}_{}.Idle:", domain, e_idx))?;
    lw.emit("            acc = 0")?;
    lw.emit(&format!("        State_d{}_{}.Active(v):", domain, e_idx))?;
    lw.emit("            acc = v + multiplier")?;
    lw.emit(&format!("        State_d{}_{}.Pending(v):", domain, e_idx))?;
    lw.emit("            acc = v * 2")?;
    lw.emit(&format!("        State_d{}_{}.Completed(v):", domain, e_idx))?;
    lw.emit("            acc = v + 1")?;
    lw.emit("    mut loop_sum: i32 = 0")?;
    lw.emit("    loop i in 0..10:")?;
    lw.emit("        if i == 5:")?;
    lw.emit("            continue")?;
    lw.emit("        loop_sum += i")?;
    lw.emit("    mut early_break: i32 = 0")?;
    lw.emit("    loop:")?;
    lw.emit("        early_break += 1")?;
    lw.emit("        if early_break > 3:")?;
    lw.emit("            break")?;
    lw.emit("    if acc > 10:")?;
    lw.emit("        acc += loop_sum")?;
    lw.emit("    else:")?;
    lw.emit("        acc -= loop_sum")?;
    lw.emit("    if acc < 0:")?;
    lw.emit("        acc = -acc")?;
    lw.emit("    else:")?;
    lw.emit("        acc += 1")?;
    lw.emit("    mut branch_val: i32 = 0")?;
    lw.emit("    if acc == 42:")?;
    lw.emit("        branch_val = 100")?;
    lw.emit("    else:")?;
    lw.emit("        branch_val = 50")?;
    lw.emit(&format!("    ufcs_val = delta.double_d{}()", domain))?;
    lw.emit(&format!("    build_val = builder_d{}(10).factor(4)", domain))?;
    lw.emit("    mut step1: i32 = acc + branch_val")?;
    lw.emit("    mut step2: i32 = step1 * 2")?;
    lw.emit("    mut step3: i32 = step2 / 2")?;
    lw.emit("    mut step4: i32 = step3 % 100")?;
    lw.emit("    mut step5: i32 = step4 + ufcs_val")?;
    lw.emit("    mut step6: i32 = step5 + build_val")?;
    lw.emit("    mut step7: i32 = step6 + early_break")?;
    lw.emit("    mut step8: i32 = step7 + node.pos_x")?;
    lw.emit("    mut step9: i32 = step8 + node.pos_y")?;
    lw.emit("    mut step10: i32 = step9 + ref_node.pos_x")?;
    lw.emit("    mut step11: i32 = step10 + ref_node.pos_y")?;
    lw.emit("    if step11 > 1000:")?;
    lw.emit("        step11 = step11 / 2")?;
    lw.emit("    else:")?;
    lw.emit("        step11 = step11 + 5")?;
    lw.emit("    if step11 == 0:")?;
    lw.emit("        return 1")?;
    lw.emit("    else:")?;
    lw.emit("        return step11")?;
    Ok(())
}

fn emit_calibrator<W: Write>(lw: &mut LineWriter<W>, domain: usize, rem: usize) -> io::Result<()> {
    // Emits a calibration function with EXACTLY `rem` lines
    lw.emit(&format!("fn domain{}_calibrate(x: i32) -> i32:", domain))?;
    lw.emit("    mut res: i32 = x")?;
    for _ in 0..(rem - 3) {
        lw.emit("    res += 1")?;
    }
    lw.emit("    return res")?;
    Ok(())
}
