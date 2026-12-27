// crates/cat_bench/src/main.rs
use cat_common::{PAGE_SIZE_BYTES, WORDS_PER_PAGE};
use cust::memory::AsyncCopyDestination;
use cust::prelude::*;
use std::error::Error;
use std::io::{self, Write};
use std::time::Instant;

static PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/cat_kernels.ptx"));

const NUM_PAGES: usize = 16_384; // Батч = 64 МБ (16384 * 4KB)
const CATALYST_WORDS: usize = 4 * 1024 * 1024; // 32 МБ каталитической памяти (степень двойки)

fn log_step(msg: &str) {
    print!("{}... ", msg);
    io::stdout().flush().ok();
}

fn main() -> Result<(), Box<dyn Error>> {
    let _ctx = cust::quick_init()?;
    let device = Device::get_device(0)?;
    println!("GPU для теста: {}", device.name()?);

    log_step("1. Загрузка PTX модуля (JIT-компиляция под драйвер)");
    let t0 = Instant::now();
    let module = Module::from_ptx(PTX, &[])?;
    let stream = Stream::new(StreamFlags::NON_BLOCKING, None)?;
    let fwd_kernel = module.get_function("cat_dedup_compress_forward")?;
    let inv_kernel = module.get_function("cat_dedup_decompress_inverse")?;
    println!("ОК ({:.2?})", t0.elapsed());

    log_step("2. Выделение буферов в VRAM (катализатор 32 МБ + батч 64 МБ)");
    let t0 = Instant::now();
    let host_catalyst: Vec<u64> = (0..CATALYST_WORDS)
        .map(|i| (i as u64).wrapping_mul(0x9e3779b97f4a7c15))
        .collect();
    let d_catalyst = host_catalyst.as_slice().as_dbuf()?;

    let total_words = NUM_PAGES * WORDS_PER_PAGE;
    let host_pages: Vec<u64> = (0..total_words)
        .map(|i| ((i / WORDS_PER_PAGE) as u64) ^ (i as u64))
        .collect();

    let mut d_pages = DeviceBuffer::<u64>::zeroed(total_words)?;
    let d_hashes = DeviceBuffer::<u64>::zeroed(NUM_PAGES)?;
    println!("ОК ({:.2?})", t0.elapsed());

    let threads_per_block = 256u32;
    let blocks = (NUM_PAGES as u32 + threads_per_block - 1) / threads_per_block;
    let grid = (blocks, 1, 1);
    let block = (threads_per_block, 1, 1);
    let mask = (CATALYST_WORDS - 1) as u32;

    log_step("3. Проверка инварианта обратимости (Forward -> Inverse)");
    let t0 = Instant::now();
    d_pages.copy_from(&host_pages)?;
    unsafe {
        launch!(
            fwd_kernel<<<grid, block, 0, stream>>>(
                d_pages.as_device_ptr(),
                d_catalyst.as_device_ptr(),
                d_hashes.as_device_ptr(),
                NUM_PAGES as u32,
                mask
            )
        )?;
        launch!(
            inv_kernel<<<grid, block, 0, stream>>>(
                d_pages.as_device_ptr(),
                d_catalyst.as_device_ptr(),
                NUM_PAGES as u32,
                mask
            )
        )?;
    }
    stream.synchronize()?;

    let mut verify_buf = vec![0u64; total_words];
    d_pages.copy_to(&mut verify_buf)?;
    assert_eq!(
        host_pages.as_slice(),
        verify_buf.as_slice(),
        "Ошибка инварианта: данные после обратного прохода не совпали!"
    );
    println!("ОК — 100% совпадение до бита ({:.2?})", t0.elapsed());

    log_step("4. Замер чистых вычислений в VRAM (50 итераций)");
    let iterations = 50;
    let t_compute = Instant::now();
    for _ in 0..iterations {
        unsafe {
            launch!(
                fwd_kernel<<<grid, block, 0, stream>>>(
                    d_pages.as_device_ptr(),
                    d_catalyst.as_device_ptr(),
                    d_hashes.as_device_ptr(),
                    NUM_PAGES as u32,
                    mask
                )
            )?;
        }
    }
    stream.synchronize()?;
    let compute_sec = t_compute.elapsed().as_secs_f64();
    println!("ОК ({:.2?})", t_compute.elapsed());

    let total_gb = (NUM_PAGES * PAGE_SIZE_BYTES * iterations) as f64 / 1e9;
    println!("\n=== РЕЗУЛЬТАТ №1: Чистые вычисления GPU (VRAM / аналог GDS) ===");
    println!("Пропускная способность: {:.2} ГБ/с", total_gb / compute_sec);
    println!(
        "Скорость 4K-блоков:      {:.0} IOPS",
        (NUM_PAGES * iterations) as f64 / compute_sec
    );

    log_step("\n5. Замер полного цикла с PCIe (Host <-> Device, 50 итераций)");
    let mut out_pages = vec![0u64; total_words];
    let mut out_hashes = vec![0u64; NUM_PAGES];

    let t_pcie = Instant::now();
    for _ in 0..iterations {
        unsafe {
            d_pages.async_copy_from(&host_pages, &stream)?;
            launch!(
                fwd_kernel<<<grid, block, 0, stream>>>(
                    d_pages.as_device_ptr(),
                    d_catalyst.as_device_ptr(),
                    d_hashes.as_device_ptr(),
                    NUM_PAGES as u32,
                    mask
                )
            )?;
            d_pages.async_copy_to(&mut out_pages, &stream)?;
            d_hashes.async_copy_to(&mut out_hashes, &stream)?;
        }
    }
    stream.synchronize()?;
    let pcie_sec = t_pcie.elapsed().as_secs_f64();
    println!("ОК ({:.2?})", t_pcie.elapsed());

    println!("\n=== РЕЗУЛЬТАТ №2: Полный цикл с PCIe (без GDS) ===");
    println!("Пропускная способность: {:.2} ГБ/с", total_gb / pcie_sec);
    println!(
        "Скорость 4K-блоков:      {:.0} IOPS",
        (NUM_PAGES * iterations) as f64 / pcie_sec
    );
    println!("Хеш страницы #0:         0x{:016x}", out_hashes[0]);
    println!("\nТриумф!");

    Ok(())
}
