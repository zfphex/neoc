use std::path::Path;
use neolang::compiler::Compiler;
use neolang::jit::JitEngine;

#[test]
fn test_ui_all_five_deliverables_headless() {
    let path = Path::new("examples/run_tests.neo");
    let (module, sema, _arena, _src) = Compiler::compile_project_file(path)
        .expect("Failed to compile examples/run_tests.neo");

    assert!(sema.errors.is_empty(), "Semantic errors: {:?}", sema.errors);
    let entry = module.entry_point.expect("Expected entry point in run_tests.neo");
    let jit = JitEngine::new(&module.asm.code).expect("Failed to allocate JIT memory");
    let code = jit.exec_at_offset(entry);
    assert_eq!(code, 0, "Expected run_tests.neo to exit with code 0, got {}", code);
}

#[test]
fn test_ui_demo_compiles_cleanly() {
    let path = Path::new("examples/ui_demo.neo");
    let (module, sema, _arena, _src) = Compiler::compile_project_file(path)
        .expect("Failed to compile examples/ui_demo.neo");

    assert!(sema.errors.is_empty(), "Semantic errors in ui_demo: {:?}", sema.errors);
    assert!(module.errors.is_empty(), "Compiler errors in ui_demo: {:?}", module.errors);
    let entry = module.entry_point.expect("Expected entry point in ui_demo.neo");
    let jit = JitEngine::new(&module.asm.code).expect("Failed to allocate JIT memory");
    println!("Testing ui_demo JIT exec...");
    let code = jit.exec_at_offset(entry);
    println!("ui_demo code = {}", code);
}

#[test]
fn test_branch_parallel_emission_and_pipeline() {
    let path = Path::new("examples/test_branch_parallel.neo");
    let (module, sema, _arena, _src) = Compiler::compile_project_file(path)
        .expect("Failed to compile examples/test_branch_parallel.neo");

    assert!(sema.errors.is_empty(), "Semantic errors: {:?}", sema.errors);
    let entry = module.entry_point.expect("Expected entry point in test_branch_parallel.neo");
    let jit = JitEngine::new(&module.asm.code).expect("Failed to allocate JIT memory");
    let code = jit.exec_at_offset(entry);
    assert_eq!(code, 0, "Expected test_branch_parallel.neo to exit with code 0, got {}", code);
}

#[test]
fn test_ui_high_throughput_1000_widgets() {
    let path = Path::new("examples/test_ui_stress.neo");
    let (module, sema, _arena, _src) = Compiler::compile_project_file(path)
        .expect("Failed to compile examples/test_ui_stress.neo");

    assert!(sema.errors.is_empty(), "Semantic errors: {:?}", sema.errors);
    let entry = module.entry_point.expect("Expected entry point in test_ui_stress.neo");
    let jit = JitEngine::new(&module.asm.code).expect("Failed to allocate JIT memory");
    let code = jit.exec_at_offset(entry);
    assert_eq!(code, 0, "Expected test_ui_stress.neo to exit with code 0, got {}", code);
}
