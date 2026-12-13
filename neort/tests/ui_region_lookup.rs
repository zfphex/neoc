use neort::core::{rt_ui_region_begin, rt_ui_region_end, rt_ui_region_reset};
use std::time::Instant;

fn begin(function: u32, state: u64, dirty: bool) -> i64 {
    let epoch = 1u64;
    rt_ui_region_begin(
        function,
        state,
        &epoch,
        1,
        std::ptr::null(),
        0,
        dirty as u32,
    )
}

#[test]
fn stable_slots_across_growth_and_reset() {
    let keys = [(7, 0), (7, 1), (8, 1), (7, u64::MAX), (u32::MAX, 0)];
    for _ in 0..2 {
        rt_ui_region_reset();
        for (i, &(function, state)) in keys.iter().enumerate() {
            let slot = begin(function, state, false);
            assert_eq!(slot, i as i64);
            rt_ui_region_end(slot);
        }
        for id in 1..1024 {
            let slot = begin(9, id, false);
            assert!(slot >= 0);
            rt_ui_region_end(slot);
        }
        for (i, &(function, state)) in keys.iter().enumerate().rev() {
            assert_eq!(begin(function, state, false), -1);
            let slot = begin(function, state, true);
            assert_eq!(slot, i as i64);
            rt_ui_region_end(slot);
        }
    }
}

// cargo test -p neort --release --test ui_region_lookup -- --ignored --nocapture
#[test]
#[ignore = "release-mode timing benchmark"]
fn clean_region_lookup() {
    for stateful in [false, true] {
        for count in [1u32, 10, 100, 1_000, 10_000] {
            rt_ui_region_reset();
            let keys: Vec<_> = (1..=count)
                .map(|i| if stateful { (1, i as u64) } else { (i, 0) })
                .collect();
            for &(function, state) in &keys {
                rt_ui_region_end(begin(function, state, false));
            }
            let passes = (200_000 / count).max(1);
            let mut samples = [0.0; 7];
            for sample in &mut samples {
                let start = Instant::now();
                for _ in 0..passes {
                    for &(function, state) in &keys {
                        assert_eq!(begin(function, state, false), -1);
                    }
                }
                *sample = start.elapsed().as_secs_f64() * 1e9 / f64::from(count * passes);
            }
            samples.sort_by(f64::total_cmp);
            println!(
                "stateful={stateful} regions={count:5} median={:.2} ns/call",
                samples[3]
            );
        }
    }
}
