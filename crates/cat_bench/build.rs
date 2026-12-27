// crates/cat_bench/build.rs
use cuda_builder::{CudaBuilder, NvvmArch};
use std::env;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=../cat_kernels/src");
    println!("cargo:rerun-if-changed=../cat_common/src");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx_path = out_dir.join("cat_kernels.ptx");

    CudaBuilder::new("../cat_kernels")
        .copy_to(&ptx_path)
        .arch(NvvmArch::Compute86)
        .build()
        .expect("Не удалось скомпилировать cat_kernels в PTX");
}
