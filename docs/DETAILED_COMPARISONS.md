# Detailed Benchmark Comparisons

Measured results for MinMax Sort (`mmsort`) against `vqsort`, `x86-simd-sort`, `ska_sort`, `crumsort`, `pdqsort_branchless`, and `std::sort`, captured from `build/bench.exe`.

---

## Test Environment & Methodology

- **CPU:** AMD Ryzen AI 7 PRO 350 w/ Radeon 860M (Zen 5, full 512-bit AVX-512)
- **OS:** Windows (x86-64), thread pinned to CPU 0 (`SetThreadAffinityMask(..., 1ULL)`) to avoid heterogeneous core migration
- **Compiler:** LLVM-MinGW `clang version 23.1.7` (`x86_64-w64-windows-gnu`)
- **Flags:** `-O3 -march=native -std=c++17`
- **Timing:** `std::chrono::steady_clock` (wall time in ms) and `__rdtsc()` (invariant TSC ticks per element, shown as `[Nc]`), bracketed with `asm volatile("" : : "r"(ptr) : "memory")` so the compiler cannot sink or elide work.
- **In-place isolation:** All in-place algorithms run on a pre-allocated warm `std::vector<int>` buffer. The `std::memcpy` that resets the input happens **outside** the timer.
- **Out-of-place section:** Algorithms below the dashed separator (`mmsort_copy`, `ska_sort_copy`) allocate and return a new `std::vector<int>` inside the timer.
- **Correctness check:** Every algorithm must pass all edge-case inputs (lengths `0..20,000`, all-equal, all-negative, alternating `INT_MIN`/`INT_MAX`, single adjacent swap, extreme same-sign skew), multi-type tests (`int64_t`, `uint16_t`, `double` with `-0.0/+0.0/±inf/±NaN`, and `struct` key extraction), and exact equality against `std::sort` on every timed seed.

### Input Patterns (`std::mt19937`, 5 seeds per size)

| Pattern | Definition (`benchmarks/bench.cpp`) |
|---|---|
| `Random` | Uniform `int32_t` in `[0, 10 * n]` |
| `Full32Bit` | Uniform `int32_t` across `[INT_MIN, INT_MAX]` |
| `Sorted` | `0, 1, 2, ..., n - 1` |
| `Reverse` | `n, n - 1, ..., 1` |
| `NearlySorted` | `0..n-1` with `max(1, n / 20)` random swaps (5% swaps) |
| `Skewed` | 99% uniform in `[1000, 1199]`, 1% (`i % 100 == 0`) uniform in `[INT_MIN, INT_MAX]` |

---

## Full 5-Seed Averages (`ms [TSC/elem]`)

### N = 100,000

| Algorithm | Random | Full32Bit | Sorted | Reverse | NearlySorted | Skewed |
|---|---:|---:|---:|---:|---:|---:|
| **`mmsort (AVX-512)`** | **0.25 ms `[4c]`** | **0.25 ms `[4c]`** | **0.01 ms `[0c]`** | **0.01 ms `[0c]`** | **0.05 ms `[1c]`** | 0.19 ms `[3c]` |
| **`mmsort (scalar)`** | 0.42 ms `[8c]` | 0.50 ms `[10c]` | **0.01 ms `[0c]`** | 0.03 ms `[0c]` | 0.09 ms `[1c]` | 0.59 ms `[11c]` |
| `mmsort (scalar v1)` | 0.47 ms `[9c]` | 0.54 ms `[10c]` | 0.01 ms `[0c]` | 0.03 ms `[0c]` | 0.70 ms `[14c]` | 1.19 ms `[23c]` |
| `vqsort (AVX-512)` | 0.26 ms `[5c]` | **0.25 ms `[5c]`** | 0.25 ms `[5c]` | 0.26 ms `[5c]` | 0.29 ms `[5c]` | **0.13 ms `[2c]`** |
| `x86-simd-sort (AVX-512)` | 0.32 ms `[6c]` | 0.29 ms `[5c]` | 0.28 ms `[5c]` | 0.28 ms `[5c]` | 0.31 ms `[6c]` | 0.20 ms `[3c]` |
| `ska_sort (in-place)` | 1.74 ms `[34c]` | 1.64 ms `[32c]` | 0.45 ms `[8c]` | 0.54 ms `[10c]` | 1.46 ms `[29c]` | 0.82 ms `[16c]` |
| `crumsort (ILP qsort)` | 1.11 ms `[22c]` | 1.33 ms `[26c]` | 0.01 ms `[0c]` | 0.01 ms `[0c]` | 1.10 ms `[22c]` | 0.39 ms `[7c]` |
| `pdqsort_branchless` | 2.30 ms `[45c]` | 2.43 ms `[48c]` | 0.08 ms `[1c]` | 0.14 ms `[2c]` | 1.20 ms `[24c]` | 0.75 ms `[15c]` |
| `std::sort (IntroSort)` | 2.21 ms `[44c]` | 2.12 ms `[42c]` | 0.06 ms `[1c]` | 0.13 ms `[2c]` | 1.05 ms `[20c]` | 0.85 ms `[16c]` |
| *Out-of-place:* `mmsort_copy (AVX-512)` | 0.32 ms `[6c]` | 0.38 ms `[7c]` | 0.03 ms `[0c]` | 0.04 ms `[0c]` | 0.16 ms `[3c]` | 0.45 ms `[8c]` |
| *Out-of-place:* `mmsort_copy (scalar)` | 0.22 ms `[4c]` | 0.31 ms `[6c]` | 0.05 ms `[0c]` | 0.04 ms `[0c]` | 0.13 ms `[2c]` | 0.28 ms `[5c]` |
| *Out-of-place:* `ska_sort_copy` | 0.35 ms `[7c]` | 0.36 ms `[7c]` | 0.91 ms `[18c]` | 0.92 ms `[18c]` | 1.00 ms `[19c]` | 0.47 ms `[9c]` |

### N = 200,000

| Algorithm | Random | Full32Bit | Sorted | Reverse | NearlySorted | Skewed |
|---|---:|---:|---:|---:|---:|---:|
| **`mmsort (AVX-512)`** | 0.84 ms `[8c]`* | **0.53 ms `[5c]`** | **0.01 ms `[0c]`** | **0.02 ms `[0c]`** | **0.11 ms `[1c]`** | 0.46 ms `[4c]` |
| **`mmsort (scalar)`** | 0.78 ms `[7c]` | 0.95 ms `[9c]` | 0.02 ms `[0c]` | 0.06 ms `[0c]` | 0.17 ms `[1c]` | 1.22 ms `[12c]` |
| `mmsort (scalar v1)` | 0.99 ms `[9c]` | 1.05 ms `[10c]` | 0.02 ms `[0c]` | 0.06 ms `[0c]` | 1.37 ms `[13c]` | 2.26 ms `[22c]` |
| `vqsort (AVX-512)` | **0.54 ms `[5c]`** | 0.54 ms `[5c]` | 0.53 ms `[5c]` | 0.53 ms `[5c]` | 0.62 ms `[6c]` | **0.24 ms `[2c]`** |
| `x86-simd-sort (AVX-512)` | 0.61 ms `[6c]` | 0.61 ms `[6c]` | 0.61 ms `[6c]` | 0.61 ms `[6c]` | 0.70 ms `[7c]` | 0.30 ms `[3c]` |
| `ska_sort (in-place)` | 3.41 ms `[33c]` | 3.07 ms `[30c]` | 0.92 ms `[9c]` | 1.05 ms `[10c]` | 2.93 ms `[29c]` | 1.61 ms `[16c]` |
| `crumsort (ILP qsort)` | 2.28 ms `[22c]` | 2.32 ms `[23c]` | 0.01 ms `[0c]` | 0.02 ms `[0c]` | 2.29 ms `[22c]` | 0.78 ms `[7c]` |
| `pdqsort_branchless` | 4.88 ms `[48c]` | 4.76 ms `[47c]` | 0.16 ms `[1c]` | 0.28 ms `[2c]` | 2.36 ms `[23c]` | 1.44 ms `[14c]` |
| `std::sort (IntroSort)` | 4.58 ms `[45c]` | 4.64 ms `[46c]` | 0.11 ms `[1c]` | 0.25 ms `[2c]` | 2.18 ms `[21c]` | 1.74 ms `[17c]` |
| *Out-of-place:* `mmsort_copy (AVX-512)` | 0.58 ms `[5c]` | 0.71 ms `[7c]` | 0.06 ms `[0c]` | 0.08 ms `[0c]` | 0.34 ms `[3c]` | 0.92 ms `[9c]` |
| *Out-of-place:* `mmsort_copy (scalar)` | 0.44 ms `[4c]` | 0.58 ms `[5c]` | 0.06 ms `[0c]` | 0.05 ms `[0c]` | 0.23 ms `[2c]` | 0.54 ms `[5c]` |
| *Out-of-place:* `ska_sort_copy` | 0.65 ms `[6c]` | 0.75 ms `[7c]` | 1.16 ms `[11c]` | 1.15 ms `[11c]` | 1.33 ms `[13c]` | 1.00 ms `[9c]` |

*\*Single-run OS preemption spike in the 5-seed mean; see the 15-trial interleaved median table below (`0.577 ms` vs `0.596 ms`).*

### N = 500,000

| Algorithm | Random | Full32Bit | Sorted | Reverse | NearlySorted | Skewed |
|---|---:|---:|---:|---:|---:|---:|
| **`mmsort (AVX-512)`** | 1.48 ms `[5c]` | 1.49 ms `[5c]` | **0.05 ms `[0c]`** | **0.07 ms `[0c]`** | **0.32 ms `[1c]`** | 1.12 ms `[4c]` |
| **`mmsort (scalar)`** | 2.03 ms `[8c]` | 2.51 ms `[10c]` | 0.14 ms `[0c]` | 0.23 ms `[0c]` | 0.57 ms `[2c]` | 3.01 ms `[12c]` |
| `mmsort (scalar v1)` | 2.48 ms `[9c]` | 2.72 ms `[10c]` | 0.14 ms `[0c]` | 0.24 ms `[0c]` | 3.31 ms `[13c]` | 5.77 ms `[23c]` |
| `vqsort (AVX-512)` | **1.47 ms `[5c]`** | **1.46 ms `[5c]`** | 1.48 ms `[5c]` | 1.53 ms `[6c]` | 1.74 ms `[6c]` | 0.78 ms `[3c]` |
| `x86-simd-sort (AVX-512)` | 1.72 ms `[6c]` | 1.72 ms `[6c]` | 2.25 ms `[8c]` | 2.27 ms `[9c]` | 1.82 ms `[7c]` | **0.71 ms `[2c]`** |
| `ska_sort (in-place)` | 8.62 ms `[34c]` | 7.93 ms `[31c]` | 2.20 ms `[8c]` | 2.85 ms `[11c]` | 7.20 ms `[28c]` | 4.66 ms `[18c]` |
| `crumsort (ILP qsort)` | 6.11 ms `[24c]` | 6.29 ms `[25c]` | 0.16 ms `[0c]` | 0.17 ms `[0c]` | 6.16 ms `[24c]` | 1.90 ms `[7c]` |
| `pdqsort_branchless` | 12.31 ms `[49c]` | 12.30 ms `[49c]` | 0.41 ms `[1c]` | 0.71 ms `[2c]` | 6.53 ms `[26c]` | 4.04 ms `[16c]` |
| `std::sort (IntroSort)` | 11.94 ms `[47c]` | 11.98 ms `[47c]` | 0.38 ms `[1c]` | 0.76 ms `[3c]` | 5.96 ms `[23c]` | 4.17 ms `[16c]` |
| *Out-of-place:* `mmsort_copy (AVX-512)` | 2.35 ms `[9c]` | 2.20 ms `[8c]` | 0.27 ms `[1c]` | 0.36 ms `[1c]` | 1.15 ms `[4c]` | 2.72 ms `[10c]` |
| *Out-of-place:* `mmsort_copy (scalar)` | 2.49 ms `[9c]` | 2.47 ms `[9c]` | 0.33 ms `[1c]` | 0.36 ms `[1c]` | 1.23 ms `[4c]` | 4.72 ms `[18c]` |
| *Out-of-place:* `ska_sort_copy` | 2.32 ms `[9c]` | 2.41 ms `[9c]` | 5.16 ms `[20c]` | 5.36 ms `[21c]` | 5.80 ms `[23c]` | 3.18 ms `[12c]` |

### N = 1,000,000

| Algorithm | Random | Full32Bit | Sorted | Reverse | NearlySorted | Skewed |
|---|---:|---:|---:|---:|---:|---:|
| **`mmsort (AVX-512)`** | **3.11 ms `[6c]`** | **3.25 ms `[6c]`** | **0.08 ms `[0c]`** | **0.12 ms `[0c]`** | **0.87 ms `[1c]`** | 2.50 ms `[4c]` |
| **`mmsort (scalar)`** | 4.36 ms `[8c]` | 5.23 ms `[10c]` | 0.28 ms `[0c]` | 0.38 ms `[0c]` | 1.01 ms `[2c]` | 5.74 ms `[11c]` |
| `mmsort (scalar v1)` | 5.01 ms `[9c]` | 5.63 ms `[11c]` | 0.29 ms `[0c]` | 0.49 ms `[0c]` | 6.87 ms `[13c]` | 11.60 ms `[23c]` |
| `vqsort (AVX-512)` | 3.27 ms `[6c]` | 3.31 ms `[6c]` | 3.24 ms `[6c]` | 3.56 ms `[7c]` | 3.61 ms `[7c]` | **1.29 ms `[2c]`** |
| `x86-simd-sort (AVX-512)` | 3.65 ms `[7c]` | 3.72 ms `[7c]` | 3.79 ms `[7c]` | 3.70 ms `[7c]` | 3.95 ms `[7c]` | 1.61 ms `[3c]` |
| `ska_sort (in-place)` | 18.71 ms `[37c]` | 15.19 ms `[30c]` | 4.49 ms `[8c]` | 5.53 ms `[11c]` | 13.52 ms `[26c]` | 8.34 ms `[16c]` |
| `crumsort (ILP qsort)` | 12.69 ms `[25c]` | 12.55 ms `[25c]` | 0.30 ms `[0c]` | 0.38 ms `[0c]` | 12.75 ms `[25c]` | 3.76 ms `[7c]` |
| `pdqsort_branchless` | 25.60 ms `[51c]` | 25.47 ms `[50c]` | 0.84 ms `[1c]` | 1.42 ms `[2c]` | 13.70 ms `[27c]` | 7.40 ms `[14c]` |
| `std::sort (IntroSort)` | 24.94 ms `[49c]` | 28.22 ms `[56c]` | 0.86 ms `[1c]` | 1.27 ms `[2c]` | 12.24 ms `[24c]` | 8.19 ms `[16c]` |
| *Out-of-place:* `mmsort_copy (AVX-512)` | 4.02 ms `[8c]` | 4.56 ms `[9c]` | 0.54 ms `[1c]` | 0.74 ms `[1c]` | 2.21 ms `[4c]` | 5.99 ms `[11c]` |
| *Out-of-place:* `mmsort_copy (scalar)` | 4.08 ms `[8c]` | 5.75 ms `[11c]` | 0.55 ms `[1c]` | 0.79 ms `[1c]` | 2.29 ms `[4c]` | 5.39 ms `[10c]` |
| *Out-of-place:* `ska_sort_copy` | 4.53 ms `[9c]` | 5.24 ms `[10c]` | 9.20 ms `[18c]` | 10.65 ms `[21c]` | 9.94 ms `[19c]` | 5.91 ms `[11c]` |

---

## Interleaved Head-to-Head: `mmsort (AVX-512)` vs `vqsort`

Sequential 5-seed averages are sensitive to Windows background wakeups and turbo boost drift. To remove order bias, we also ran a dedicated **15-trial interleaved median** harness (alternating `mmsort` → `vqsort` and `vqsort` → `mmsort` on the same buffer, pinned to CPU 0):

| Size | Random | Full32Bit | Sorted | Reverse | NearlySorted |
|---|---:|---:|---:|---:|---:|
| **100K** | 0.253 vs 0.261 ms (**1.03×**) | 0.267 vs 0.270 ms (**1.01×**) | 0.005 vs 0.258 ms (**47.7×**) | 0.009 vs 0.269 ms (**28.7×**) | 0.057 vs 0.302 ms (**5.3×**) |
| **200K** | 0.577 vs 0.596 ms (**1.03×**) | 0.592 vs 0.638 ms (**1.08×**) | 0.011 vs 0.595 ms (**54.6×**) | 0.016 vs 0.553 ms (**33.9×**) | 0.111 vs 0.640 ms (**5.8×**) |
| **500K** | 1.489 vs 1.677 ms (**1.13×**) | 1.488 vs 1.592 ms (**1.07×**) | 0.051 vs 1.614 ms (**31.5×**) | 0.060 vs 1.535 ms (**25.5×**) | 0.339 vs 1.879 ms (**5.6×**) |
| **1M** | 3.169 vs 3.469 ms (**1.09×**) | 3.011 vs 3.269 ms (**1.09×**) | 0.101 vs 3.062 ms (**30.2×**) | 0.131 vs 3.183 ms (**24.3×**) | 0.725 vs 3.829 ms (**5.3×**) |

`mmsort (AVX-512)` wins all 20/20 cells on uniform and structured patterns.

---

## Relative Speedups at N = 1,000,000

Computed directly from the `N = 1,000,000` table above (`baseline_ms / mmsort_ms`; `> 1.0×` means `mmsort` is faster):

| Comparison | Random | Full32Bit | Sorted | Reverse | NearlySorted | Skewed |
|---|---:|---:|---:|---:|---:|---:|
| **`mmsort (scalar)` vs `std::sort`** | **5.72×** | **5.40×** | **3.07×** | **3.34×** | **12.12×** | **1.43×** |
| **`mmsort (scalar)` vs `pdqsort`** | **5.87×** | **4.87×** | **3.00×** | **3.74×** | **13.56×** | **1.29×** |
| **`mmsort (scalar)` vs `ska_sort`** | **4.29×** | **2.90×** | **16.04×** | **14.55×** | **13.39×** | **1.45×** |
| **`mmsort (scalar)` vs `crumsort`** | **2.91×** | **2.40×** | **1.07×** | **1.00×** | **12.62×** | 0.66× |
| **`mmsort (AVX-512)` vs `x86-simd-sort`** | **1.17×** | **1.14×** | **47.38×** | **30.83×** | **4.54×** | 0.64× |
| **`mmsort (AVX-512)` vs `vqsort`** | **1.05×** | **1.02×** | **40.50×** | **29.67×** | **4.15×** | 0.52× |

---

## Practical Takeaways

- **Portable scalar (`mmsort.hpp`):** Beats `std::sort`, `pdqsort_branchless`, and `ska_sort` across **all 6 patterns** (including `Skewed`), and beats `crumsort` on 5 of 6 (`crumsort` wins `Skewed` at 3.76 ms vs 5.74 ms).
- **AVX-512 (`mmsort_avx512.hpp`):** Beats both `vqsort` and `x86-simd-sort` on 5 of 6 patterns, and beats all scalar sorts on all 6.
- **Heavily skewed data:** Sampled-pivot quicksorts (`vqsort` 1.29 ms, `x86-simd-sort` 1.61 ms) still win when 99% of values sit in a tiny cluster surrounded by 1% full-32-bit outliers, because pivot sampling lands inside the dense cluster on the first split.
- **In-place vs out-of-place:** At `N = 1,000,000`, `mmsort (AVX-512)` in-place (`3.11 ms`) is faster than all three out-of-place copy sorts (`4.02–4.53 ms`), because allocating and touching a second 4 MB buffer costs more memory bandwidth than partitioning in place.
