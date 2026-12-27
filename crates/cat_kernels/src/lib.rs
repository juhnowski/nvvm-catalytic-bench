// crates/cat_kernels/src/lib.rs
#![cfg_attr(not(target_os = "cuda"), no_std)]

use cat_common::{mix64, WORDS_PER_PAGE};
use cuda_std::prelude::*;

/// Прямой проход: 1 поток обрабатывает одну 4K-страницу (512 слов u64) без shared memory и барьеров.
/// Конфигурация запуска: grid = (num_pages / 256, 1, 1), block = (256, 1, 1).
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn cat_dedup_compress_forward(
    pages: *mut u64,
    catalyst: *const u64,
    hashes: *mut u64,
    num_pages: u32,
    catalyst_mask: u32,
) {
    let page_id = thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x();
    if page_id >= num_pages {
        return;
    }

    let page_offset = (page_id as usize) * WORDS_PER_PAGE;
    let mut acc_hash = 0u64;

    for i in 0..WORDS_PER_PAGE {
        let word_ptr = pages.add(page_offset + i);
        let val = *word_ptr;

        // 1. Дедупликация: накапливаем 64-битный хеш страницы
        acc_hash = mix64(acc_hash ^ val ^ (i as u64));

        // 2. Каталитическая трансформация (обратимый XOR с катализатором + ротация)
        let cat_idx = ((page_offset + i) as u32) & catalyst_mask;
        let cat_word = *catalyst.add(cat_idx as usize);

        *word_ptr = (val ^ cat_word).rotate_left(13);
    }

    *hashes.add(page_id as usize) = acc_hash;
}

/// Обратный проход: 1 поток восстанавливает одну 4K-страницу с помощью катализатора.
#[kernel]
#[allow(improper_ctypes_definitions)]
pub unsafe fn cat_dedup_decompress_inverse(
    pages: *mut u64,
    catalyst: *const u64,
    num_pages: u32,
    catalyst_mask: u32,
) {
    let page_id = thread::block_idx_x() * thread::block_dim_x() + thread::thread_idx_x();
    if page_id >= num_pages {
        return;
    }

    let page_offset = (page_id as usize) * WORDS_PER_PAGE;

    for i in 0..WORDS_PER_PAGE {
        let word_ptr = pages.add(page_offset + i);
        let transformed = *word_ptr;
        let unrotated = transformed.rotate_right(13);

        let cat_idx = ((page_offset + i) as u32) & catalyst_mask;
        let cat_word = *catalyst.add(cat_idx as usize);

        *word_ptr = unrotated ^ cat_word;
    }
}
