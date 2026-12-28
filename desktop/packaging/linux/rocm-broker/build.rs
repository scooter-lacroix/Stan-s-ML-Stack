fn main() {
    assert_eq!(std::env::var("CARGO_CFG_TARGET_OS").as_deref(), Ok("linux"));
    assert_eq!(
        std::env::var("CARGO_CFG_TARGET_ARCH").as_deref(),
        Ok("x86_64")
    );
    println!("cargo:rerun-if-changed=native/locked_plan.cc");
    println!("cargo:rerun-if-changed=native/pins.inc");
    println!("cargo:rerun-if-changed=native/verified_acquisition.inc");
    cc::Build::new()
        .cpp(true)
        .file("native/locked_plan.cc")
        .flag("-std=c++17")
        .warnings_into_errors(true)
        .compile("rusty_rocm_locked_plan");
    println!("cargo:rustc-link-lib=apt-pkg");
}
