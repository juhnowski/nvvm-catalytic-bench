// crates/cat_bench/src/main.rs
use cat_common::{PAGE_SIZE_BYTES, WORDS_PER_PAGE};
use cust::memory::AsyncCopyDestination;
use cust::prelude::*;
use std::error::Error;
use std::ffi::{c_char, c_int, c_void, CString};
use std::fs::OpenOptions;
use std::io::{self, Write};
use std::os::unix::fs::OpenOptionsExt;
use std::os::unix::io::AsRawFd;
use std::time::Instant;

static PTX: &str = include_str!(concat!(env!("OUT_DIR"), "/cat_kernels.ptx"));

const NUM_PAGES: usize = 16_384; // Батч = 64 МБ (16384 * 4KB)
const CATALYST_WORDS: usize = 4 * 1024 * 1024; // 32 МБ каталитической памяти (степень двойки)

// Минимальные FFI-биндинги к NVIDIA GPUDirect Storage (libcufile.so)
#[repr(C)]
#[derive(Copy, Clone)]
struct CUfileError {
    err: c_int,
    cu_err: c_int,
}

#[repr(C)]
union CUfileHandleUnion {
    fd: c_int,
    handle: *mut c_void,
}

#[repr(C)]
struct CUfileDescr {
    type_: c_int, // 1 = CU_FILE_HANDLE_TYPE_OPAQUE_FD
    handle: CUfileHandleUnion,
    fs_ops: *const c_void,
}

type FnCuFileDriverOpen = unsafe extern "C" fn() -> CUfileError;
type FnCuFileDriverClose = unsafe extern "C" fn() -> CUfileError;
type FnCuFileHandleRegister =
    unsafe extern "C" fn(fh: *mut *mut c_void, descr: *mut CUfileDescr) -> CUfileError;
type FnCuFileHandleDeregister = unsafe extern "C" fn(fh: *mut c_void);
type FnCuFileBufRegister =
    unsafe extern "C" fn(dev_ptr: *const c_void, length: usize, flags: c_int) -> CUfileError;
type FnCuFileBufDeregister = unsafe extern "C" fn(dev_ptr: *const c_void) -> CUfileError;
type FnCuFileRead = unsafe extern "C" fn(
    fh: *mut c_void,
    dev_ptr: *mut c_void,
    size: usize,
    file_offset: i64,
    dev_offset: i64,
) -> isize;
type FnCuFileWrite = unsafe extern "C" fn(
    fh: *mut c_void,
    dev_ptr: *const c_void,
    size: usize,
    file_offset: i64,
    dev_offset: i64,
) -> isize;

extern "C" {
    fn dlopen(filename: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
}

unsafe fn load_sym<T>(lib: *mut c_void, name: &str) -> Result<T, Box<dyn Error>> {
    let c_name = CString::new(name)?;
    let ptr = dlsym(lib, c_name.as_ptr());
    if ptr.is_null() {
        return Err(format!("Не найден символ {} в libcufile.so", name).into());
    }
    Ok(std::mem::transmute_copy(&ptr))
}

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

    let batch_bytes = NUM_PAGES * PAGE_SIZE_BYTES;
    let total_gb = (batch_bytes * iterations) as f64 / 1e9;
    println!("\n=== РЕЗУЛЬТАТ №1: Чистые вычисления GPU (VRAM / потолок ядра) ===");
    println!("Пропускная способность: {:.2} ГБ/с", total_gb / compute_sec);
    println!(
        "Скорость 4K-блоков:      {:.0} IOPS",
        (NUM_PAGES * iterations) as f64 / compute_sec
    );

    log_step("\n5. Замер полного цикла с PCIe через CPU RAM (Host <-> Device, 50 итераций)");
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

    println!("\n=== РЕЗУЛЬТАТ №2: Полный цикл через CPU RAM (без GDS) ===");
    println!("Пропускная способность: {:.2} ГБ/с", total_gb / pcie_sec);
    println!(
        "Скорость 4K-блоков:      {:.0} IOPS",
        (NUM_PAGES * iterations) as f64 / pcie_sec
    );
    println!("Хеш страницы #0:         0x{:016x}", out_hashes[0]);

    // 6. Замер реального цикла с GPUDirect Storage (/dev/nvme0n1 <-> VRAM)
    let nvme_path = "/dev/nvme0n1";
    match OpenOptions::new()
        .read(true)
        .write(true)
        .custom_flags(0o40000) // O_DIRECT на Linux x86_64
        .open(nvme_path)
    {
        Ok(file) => {
            log_step("\n6. Замер реального цикла с GPUDirect Storage (/dev/nvme0n1 <-> VRAM, 50 итераций)");
            unsafe {
                let lib_name = CString::new("libcufile.so.0")?;
                let lib = dlopen(lib_name.as_ptr(), 2); // RTLD_NOW
                if lib.is_null() {
                    return Err("Не удалось загрузить libcufile.so.0".into());
                }

                let cu_driver_open: FnCuFileDriverOpen = load_sym(lib, "cuFileDriverOpen")?;
                let cu_driver_close: FnCuFileDriverClose = load_sym(lib, "cuFileDriverClose")?;
                let cu_handle_reg: FnCuFileHandleRegister = load_sym(lib, "cuFileHandleRegister")?;
                let cu_handle_dereg: FnCuFileHandleDeregister = load_sym(lib, "cuFileHandleDeregister")?;
                let cu_buf_reg: FnCuFileBufRegister = load_sym(lib, "cuFileBufRegister")?;
                let cu_buf_dereg: FnCuFileBufDeregister = load_sym(lib, "cuFileBufDeregister")?;
                let cu_read: FnCuFileRead = load_sym(lib, "cuFileRead")?;
                let cu_write: FnCuFileWrite = load_sym(lib, "cuFileWrite")?;

                let status = cu_driver_open();
                if status.err != 0 {
                    return Err(format!("cuFileDriverOpen error: {}", status.err).into());
                }

                let mut descr = CUfileDescr {
                    type_: 1, // CU_FILE_HANDLE_TYPE_OPAQUE_FD
                    handle: CUfileHandleUnion { fd: file.as_raw_fd() },
                    fs_ops: std::ptr::null(),
                };
                let mut cf_handle: *mut c_void = std::ptr::null_mut();
                let status = cu_handle_reg(&mut cf_handle, &mut descr);
                if status.err != 0 {
                    return Err(format!("cuFileHandleRegister error: {}", status.err).into());
                }

                let dev_ptr = d_pages.as_device_ptr().as_raw() as *mut c_void;
                let status = cu_buf_reg(dev_ptr, batch_bytes, 0);
                if status.err != 0 {
                    return Err(format!("cuFileBufRegister error: {}", status.err).into());
                }

                // Предварительно записываем 64 МБ исходных страниц на /dev/nvme0n1 (смещение 0)
                d_pages.copy_from(&host_pages)?;
                let written = cu_write(cf_handle, dev_ptr, batch_bytes, 0, 0);
assert_eq!(written as usize, batch_bytes, "Ошибка начальной записи на NVMe");
let t_gds = Instant::now();
for _ in 0..iterations {
// 1) Прямое чтение с NVMe в VRAM (обход CPU!)
let r = cu_read(cf_handle, dev_ptr, batch_bytes, 0, 0);
assert_eq!(r as usize, batch_bytes, "Ошибка cuFileRead");
// 2) Каталитическая дедупликация и компрессия прямо в VRAM
launch!(
fwd_kernel<<<grid, block, 0, stream>>>(
d_pages.as_device_ptr(),
d_catalyst.as_device_ptr(),
d_hashes.as_device_ptr(),
NUM_PAGES as u32,
mask
)
)?;
stream.synchronize()?;
// 3) Прямая запись результата из VRAM обратно на NVMe (смещение 64 МБ)
let w = cu_write(cf_handle, dev_ptr, batch_bytes, batch_bytes as i64, 0);
assert_eq!(w as usize, batch_bytes, "Ошибка cuFileWrite");
}
let gds_sec = t_gds.elapsed().as_secs_f64();
println!("ОК ({:.2?})", t_gds.elapsed());
println!("\n=== РЕЗУЛЬТАТ №3: Полный цикл с GPUDirect Storage (NVMe <-> VRAM) ===");
println!("Пропускная способность: {:.2} ГБ/с", total_gb / gds_sec);
println!(
"Скорость 4K-блоков:      {:.0} IOPS",
(NUM_PAGES * iterations) as f64 / gds_sec
);
cu_buf_dereg(dev_ptr);
cu_handle_dereg(cf_handle);
cu_driver_close();
}
}
Err(e) => {
println!(
"\n[Пропуск этапа №6 GDS: не удалось открыть {} с O_DIRECT ({}). Запусти через sudo -E!]",
nvme_path, e
);
}
}
println!("\nТриумф!");
Ok(())
}
