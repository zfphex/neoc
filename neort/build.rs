fn main() {
    println!("cargo:rerun-if-changed=build.rs");
    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() == Ok("windows")
        && std::env::var("CARGO_CFG_TARGET_ENV").as_deref() == Ok("msvc")
        && std::env::var_os("CARGO_FEATURE_AUDIO").is_some()
    {
        for dll in ["ole32.dll", "AVRT.dll", "MFReadWrite.dll", "MFPlat.DLL"] {
            println!("cargo:rustc-link-arg-bin=neort_stub=/DELAYLOAD:{dll}");
        }
        println!("cargo:rustc-link-arg-bin=neort_stub=delayimp.lib");
    }
}
