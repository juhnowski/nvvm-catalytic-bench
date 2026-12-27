// crates/cat_bench/build.rs
use cuda_builder::{CudaBuilder, NvvmArch};
use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-changed=../cat_kernels/src");
    println!("cargo:rerun-if-changed=../cat_common/src");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let ptx_path = out_dir.join("cat_kernels.ptx");

    CudaBuilder::new("../cat_kernels")
        .copy_to(&ptx_path)
        .arch(NvvmArch::Compute75)
        .build()
        .expect("Не удалось скомпилировать cat_kernels в PTX");

    // Понижаем версию PTX в заголовке до 7.0 для совместимости с драйвером GTX 1650
    let ptx = fs::read_to_string(&ptx_path).expect("Не удалось прочитать PTX");
    let patched_ptx = ptx
        .lines()
        .map(|line| {
            if line.trim_start().starts_with(".version ") {
                ".version 7.0"
            } else {
                line
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    fs::write(&ptx_path, patched_ptx).expect("Не удалось записать пропатченный PTX");
}
