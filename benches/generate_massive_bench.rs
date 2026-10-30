use std::path::Path;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let default_path = "benchmark_codebase/benchmark_2m.neo";
    let target_path_str = args.get(0).map(|s| s.as_str()).unwrap_or(default_path);
    let target_path = Path::new(target_path_str);

    println!("============================================================");
    println!("NEOLANG MASSIVE 2M-LINE BENCHMARK GENERATOR");
    println!("Output Target: {}", target_path.display());
    println!("============================================================");

    let t0 = Instant::now();
    let lines = match neolang::bench_generator::generate_2m_benchmark(target_path) {
        Ok(l) => l,
        Err(e) => {
            eprintln!("Error generating benchmark: {}", e);
            std::process::exit(1);
        }
    };
    let elapsed = t0.elapsed();

    let metadata = std::fs::metadata(target_path).expect("Failed to read generated metadata");
    let file_size_mb = metadata.len() as f64 / (1024.0 * 1024.0);
    let throughput_lps = lines as f64 / elapsed.as_secs_f64();
    let throughput_mbps = file_size_mb / elapsed.as_secs_f64();

    println!("Generation completed successfully!");
    println!("Lines generated:      {}", lines);
    println!("File size:            {:.2} MB ({} bytes)", file_size_mb, metadata.len());
    println!("Elapsed time:         {:.2?}", elapsed);
    println!("Generation speed:     {:.2} million lines/sec ({:.2} MB/s)", throughput_lps / 1_000_000.0, throughput_mbps);
    println!("============================================================");

    assert_eq!(lines, 2_000_000, "Verification assertion failed: lines != 2,000,000");
}
