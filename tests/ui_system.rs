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
