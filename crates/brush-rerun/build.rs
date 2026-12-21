fn main() {
    // rerun is only built when explicitly enabled on desktop. Keep in sync with
    // the target-specific optional dependencies in Cargo.toml.
    println!("cargo::rustc-check-cfg=cfg(rerun)");
    let family = std::env::var("CARGO_CFG_TARGET_FAMILY").unwrap_or_default();
    let os = std::env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    let feature_enabled = std::env::var_os("CARGO_FEATURE_RERUN").is_some();
    if feature_enabled && !family.split(',').any(|f| f == "wasm") && os != "ios" && os != "android" {
        println!("cargo::rustc-cfg=rerun");
    }
}
