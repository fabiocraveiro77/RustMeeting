fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let target_os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "macos" {
        // ONNX Runtime's prebuilt CoreML execution provider uses Apple `@available(...)`
        // runtime checks (`___isPlatformVersionAtLeast`), which live in `libclang_rt.osx.a`.
        let cc = std::env::var("CC").unwrap_or_else(|_| "clang".to_string());
        if let Ok(output) = std::process::Command::new(&cc)
            .arg("--print-resource-dir")
            .output()
        {
            if output.status.success() {
                let res_dir = String::from_utf8_lossy(&output.stdout).trim().to_string();
                let darwin_dir = std::path::PathBuf::from(res_dir)
                    .join("lib")
                    .join("darwin");
                if darwin_dir.join("libclang_rt.osx.a").exists() {
                    println!("cargo:rustc-link-search=native={}", darwin_dir.display());
                    println!("cargo:rustc-link-lib=static=clang_rt.osx");
                }
            }
        }
    }
}
