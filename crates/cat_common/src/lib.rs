// crates/cat_common/src/lib.rs
#![cfg_attr(not(target_os = "cuda"), no_std)]

pub const PAGE_SIZE_BYTES: usize = 4096;
pub const WORDS_PER_PAGE: usize = PAGE_SIZE_BYTES / 8; // 512 u64 слов на 4K страницу

#[inline(always)]
pub fn mix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51afd7ed558ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ceb9fe1a85ec53);
    h ^= h >> 33;
    h
}
