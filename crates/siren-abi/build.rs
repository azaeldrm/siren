// Adapted from Roar (MIT)

use std::env;
use std::path::PathBuf;

fn main() {
    let target_os = env::var("CARGO_CFG_TARGET_OS").unwrap_or_default();
    if target_os == "linux" || target_os == "android" {
        let manifest_dir =
            PathBuf::from(env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR missing"));
        let map_path = manifest_dir
            .join("siren.map")
            .canonicalize()
            .expect("failed to locate crates/siren-abi/siren.map");
        println!("cargo:rerun-if-changed={}", map_path.display());
        println!(
            "cargo:rustc-cdylib-link-arg=-Wl,--version-script={}",
            map_path.display()
        );
        println!("cargo:rustc-cdylib-link-arg=-Wl,-Bsymbolic");
    }
}
