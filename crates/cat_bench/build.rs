// crates/cat_bench/build.rs
use std::env;
use std::fs;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let cu_path = out_dir.join("cat_kernels.cu");
    let ptx_path = out_dir.join("cat_kernels.ptx");

    let cu_src = r#"
#include <stdint.h>

__device__ __forceinline__ uint64_t mix64(uint64_t h) {
    h ^= h >> 33;
    h *= 0xff51afd7ed558ccdULL;
    h ^= h >> 33;
    h *= 0xc4ceb9fe1a85ec53ULL;
    h ^= h >> 33;
    return h;
}

__device__ __forceinline__ uint64_t rotl64(uint64_t x, int r) {
    return (x << r) | (x >> (64 - r));
}

__device__ __forceinline__ uint64_t rotr64(uint64_t x, int r) {
    return (x >> r) | (x << (64 - r));
}

extern "C" __global__ void cat_dedup_compress_forward(
    uint64_t* __restrict__ pages,
    const uint64_t* __restrict__ catalyst,
    uint64_t* __restrict__ hashes,
    uint32_t num_pages,
    uint32_t catalyst_mask
) {
    uint32_t page_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (page_id >= num_pages) return;

    size_t page_offset = (size_t)page_id * 512;
    uint64_t acc_hash = 0;

    for (size_t i = 0; i < 512; ++i) {
        uint64_t* word_ptr = pages + page_offset + i;
        uint64_t val = *word_ptr;

        acc_hash = mix64(acc_hash ^ val ^ (uint64_t)i);

        uint32_t cat_idx = ((uint32_t)(page_offset + i)) & catalyst_mask;
        uint64_t cat_word = catalyst[cat_idx];

        *word_ptr = rotl64(val ^ cat_word, 13);
    }
    hashes[page_id] = acc_hash;
}

extern "C" __global__ void cat_dedup_decompress_inverse(
    uint64_t* __restrict__ pages,
    const uint64_t* __restrict__ catalyst,
    uint32_t num_pages,
    uint32_t catalyst_mask
) {
    uint32_t page_id = blockIdx.x * blockDim.x + threadIdx.x;
    if (page_id >= num_pages) return;

    size_t page_offset = (size_t)page_id * 512;

    for (size_t i = 0; i < 512; ++i) {
        uint64_t* word_ptr = pages + page_offset + i;
        uint64_t transformed = *word_ptr;
        uint64_t unrotated = rotr64(transformed, 13);

        uint32_t cat_idx = ((uint32_t)(page_offset + i)) & catalyst_mask;
        uint64_t cat_word = catalyst[cat_idx];

        *word_ptr = unrotated ^ cat_word;
    }
}
"#;

    fs::write(&cu_path, cu_src).expect("Не удалось записать временный .cu файл");

    let status = Command::new("nvcc")
        .args([
            "-O3",
            "--ptx",
            "-arch=sm_75",
            cu_path.to_str().unwrap(),
            "-o",
            ptx_path.to_str().unwrap(),
        ])
        .status()
        .expect("Не удалось запустить nvcc");

    assert!(status.success(), "Ошибка компиляции PTX через nvcc");
}
