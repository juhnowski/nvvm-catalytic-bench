# nvvm-catalytic-bench

Pure Rust CUDA/NVVM prototype and throughput benchmark for **4K block deduplication** and **reversible catalytic transformations** in high-performance storage systems (SAN/NVMe-oF).

Both host orchestration and GPU compute kernels are written entirely in Rust using `rustc_codegen_nvvm`, `cuda_std`, and `cust` without C/CUDA glue code.

---

## Architecture

The workspace separates shared storage primitives, NVVM device kernels, and host benchmarking logic:

```text
nvvm-catalytic-bench/
├── crates/
│   ├── cat_common/    # Shared no_std constants (4K page layout) and 64-bit hash mixers
│   ├── cat_kernels/   # GPU kernels compiled to PTX via rustc_codegen_nvvm
│   └── cat_bench/     # Host runner, reversibility invariant verifier, and throughput timer
├── Cargo.toml
└── rust-toolchain.toml
```

### How It Works
1. **Reversibility Invariant Verification:** Before running performance loops, the benchmark executes a `Forward -> Inverse` pass over a 64 MB batch of 4K pages using a pre-populated catalytic buffer in VRAM and asserts bit-exact restoration (`assert_eq!`).
2. **Benchmark #1 — Pure VRAM Compute (GPUDirect Storage Proxy):** Measures raw kernel throughput (GB/s and 4K IOPS) directly inside device memory, simulating zero-copy NVMe-to-GPU transfers via GPUDirect Storage (GDS).
3. **Benchmark #2 — Full PCIe Roundtrip (Host ↔ Device):** Measures end-to-end throughput including host-to-device and device-to-host memory transfers over PCIe to isolate bus bottlenecks from compute capacity.

---

## Prerequisites

* **NVIDIA GPU** (Compute Capability `7.5+` — Turing, Ampere, Ada, Hopper)
* **NVIDIA CUDA Toolkit** & up-to-date GPU drivers
* **Rust Nightly toolchain** compatible with your local `rust-cuda` / `rustc_codegen_nvvm` build (configured via `rust-toolchain.toml`)

> **Note on Dependencies:** Update the local paths to `cust`, `cuda_builder`, and `cuda_std` in the root `Cargo.toml` under `[workspace.dependencies]` to match your environment.

---

## Target GPU Architecture

Adjust `NvvmArch` in `crates/cat_bench/build.rs` according to the target hardware before building:

* **Ampere (RTX 3070, RTX A4000, A100):** `NvvmArch::Compute86` / `NvvmArch::Compute80`
* **Turing (Tesla T4, GTX 1650):** `NvvmArch::Compute75`

---

## Running the Benchmark

Always run in `--release` mode so host buffer initialization and bit-exact verification run at native speed:

```bash
cargo run --release
```

### Example Output Structure
```text
GPU для теста: NVIDIA GeForce RTX 3070
1. Загрузка PTX модуля (JIT-компиляция под драйвер)... ОК
2. Выделение буферов в VRAM (катализатор 32 МБ + батч 64 МБ)... ОК
3. Проверка инварианта обратимости (Forward -> Inverse)... ОК — 100% совпадение до бита
4. Замер чистых вычислений в VRAM (50 итераций)... ОК

=== РЕЗУЛЬТАТ №1: Чистые вычисления GPU (VRAM / аналог GDS) ===
Пропускная способность: XXX.XX ГБ/с
Скорость 4K-блоков:      XXXXXXX IOPS

=== РЕЗУЛЬТАТ №2: Полный цикл с PCIe (без GDS) ===
Пропускная способность: XX.XX ГБ/с
Скорость 4K-блоков:      XXXXXX IOPS
```

# RTX 3070
```bash
GPU для теста: NVIDIA GeForce RTX 3070
1. Загрузка PTX модуля (JIT-компиляция под драйвер)... ОК (1.13ms)
2. Выделение буферов в VRAM (катализатор 32 МБ + батч 64 МБ)... ОК (41.21ms)
3. Проверка инварианта обратимости (Forward -> Inverse)... ОК — 100% совпадение до бита (69.78ms)
4. Замер чистых вычислений в VRAM (50 итераций)... ОК (170.48ms)

=== РЕЗУЛЬТАТ №1: Чистые вычисления GPU (VRAM / аналог GDS) ===
Пропускная способность: 19.68 ГБ/с
Скорость 4K-блоков:      4805298 IOPS

5. Замер полного цикла с PCIe (Host <-> Device, 50 итераций)... ОК (1.64s)

=== РЕЗУЛЬТАТ №2: Полный цикл с PCIe (без GDS) ===
Пропускная способность: 2.04 ГБ/с
Скорость 4K-блоков:      499243 IOPS
Хеш страницы #0:         0x0000000000000000

Триумф!
```
## Вывод
```bash
1. Скриншот этого вывода — на нем сразу видно: чистая математика на Ampere выдает 4.8M IOPS, а перегон через RAM/PCIe режет скорость до 499K IOPS.
2. Вывод для архитектуры: Вычислительной мощности одного чипа GA104 (RTX 3070 / RTX A4000) хватает с огромным запасом даже для нескольких NVMe-массивов, но без GPUDirect Storage система упирается в шину.
```

# GTX 1650
Поскольку GTX 1650 построена на чипе TU117 (архитектура Turing, Compute Capability 7.5), в файле crates/cat_bench/build.rs нужно сменить целевую архитектуру компилятора NVVM с Ampere (Compute86) на Turing (Compute75), иначе драйвер откажется загружать PTX.
```rust
.arch(NvvmArch::Compute86)
```
заменить на
```rust
.arch(NvvmArch::Compute75)
```

```bash
GPU для теста: NVIDIA GeForce GTX 1650
1. Загрузка PTX модуля (JIT-компиляция под драйвер)... ОК (98.65ms)
2. Выделение буферов в VRAM (катализатор 32 МБ + батч 64 МБ)... ОК (38.34ms)
3. Проверка инварианта обратимости (Forward -> Inverse)... ОК — 100% совпадение до бита (103.00ms)
4. Замер чистых вычислений в VRAM (50 итераций)... ОК (1.46s)

=== РЕЗУЛЬТАТ №1: Чистые вычисления GPU (VRAM / аналог GDS) ===
Пропускная способность: 2.30 ГБ/с
Скорость 4K-блоков:      561000 IOPS

5. Замер полного цикла с PCIe (Host <-> Device, 50 итераций)... ОК (2.83s)

=== РЕЗУЛЬТАТ №2: Полный цикл с PCIe (без GDS) ===
Пропускная способность: 1.19 ГБ/с
Скорость 4K-блоков:      289756 IOPS
Хеш страницы #0:         0x0000000000000000

Триумф!
```

# Вывод
слабая GTX 1650 выдает 561 тыс. IOPS в VRAM и 290 тыс. IOPS через PCIe — этого с запасом хватит для холодного тира СХД, но для горячего слоя (1+ млн IOPS) нужен чип уровня Ampere (RTX 3070 / RTX A4000)


| Метрика | NVIDIA GeForce GTX 1650 (Turing) | NVIDIA GeForce RTX 3070 (Ampere) | Разница |
| :--- | :---: | :---: | :---: |
| **Чистые вычисления в VRAM (аналог GDS)** | **2.30 ГБ/с** (561 000 IOPS) | **19.68 ГБ/с** (4 805 298 IOPS) | **×8.56** |
| **Полный цикл с PCIe (через RAM)** | **1.19 ГБ/с** (289 756 IOPS) | **2.04 ГБ/с** (499 243 IOPS) | **×1.72** |
| **Потеря скорости из-за перегона по PCIe** | В **1.9 раза** | В **9.6 раза** | — |
