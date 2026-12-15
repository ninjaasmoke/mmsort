# MinMax Sort (`mmsort`)

**The world's fastest single-header, single-threaded, in-place C++17 sorting library.**

MinMax Sort (`mmsort` in code) is a zero-dependency, `O(1)`-RAM in-place sort built around a Min/Max and monotonicity scan. Knowing `[min, max]` up front lets it skip already-sorted data, use `O(n)` fast paths for narrow or dense ranges, and skip leading identical radix bits without `O(n)` heap allocations.

- **`mmsort.hpp` (Portable scalar):** Works on any C++17 compiler and CPU. Sorts all signed/unsigned integers (`int8_t`–`int64_t`, `uint8_t`–`uint64_t`), IEEE-754 `float`/`double`, and trivially copyable structs via a key extractor. Runs **2.5×–6× faster** than `ska_sort`, `crumsort`, `pdqsort`, and `std::sort` on 1M 32-bit integers.
- **`mmsort_avx512.hpp` (AVX-512):** Specialized `int32_t` SIMD sort that beats Google Highway's `vqsort` and Intel's `x86-simd-sort` on random, full-32-bit, sorted, reverse, and nearly-sorted data on AMD Zen 5.

| Section | What's inside |
|---|---|
| [Quick Usage](#quick-usage) | Copy-paste C++17 examples for numbers, floats, and structs |
| [Benchmarks](#benchmarks) | 1M summary + [full lab-grade comparisons](docs/DETAILED_COMPARISONS.md) |
| [How It Works](#how-it-works) | Short overview + link to the full [algorithm deep dive](docs/HOW_IT_WORKS.md) |
| [Limitations](#limitations) | Supported types, skewed data, NaN ordering, and current SIMD support |
| [Building & Running Benchmarks](#building--running-benchmarks) | Cross-platform CMake and Make commands (Linux, macOS, Windows) |

<details>
<summary><strong>Project Layout</strong></summary>

```text
include/mmsort/
├── mmsort.hpp             # Portable general-purpose scalar in-place (int8..64, float/double, structs)
├── mmsort_avx512.hpp      # AVX-512 in-place (int32_t)
├── mmsort_scalar_v1.hpp   # Original int32 scalar in-place baseline
├── mmsort_copy.hpp        # Scalar out-of-place adaptive radix (int32_t)
└── mmsort_copy_avx512.hpp # AVX-512 out-of-place MSD radix (int32_t)
benchmarks/
├── bench.cpp              # Correctness tests (edge cases + multi-type) and benchmark runner
└── crum_wrap.c            # C wrapper for crumsort baseline
docs/
├── HOW_IT_WORKS.md        # Full algorithm walkthrough, complexity table, and SIMD notes
└── DETAILED_COMPARISONS.md # Full lab-grade results (100K–1M, TSC/elem, speedup ratios)
CMakeLists.txt             # Cross-platform CMake build (Linux, macOS, Windows)
Makefile                   # Minimal GNU Make build (make / mingw32-make)
```

</details>

## Quick Usage

Copy `include/mmsort/mmsort.hpp` into your project and include it.

```cpp
#include <vector>
#include "mmsort/mmsort.hpp"

// Integers or IEEE-754 float/double
std::vector<int32_t> nums{5, -2, 9, 1, 0};
mmsort::sort(nums.data(), nums.size());

// Structs sorted by any numeric key
struct Record { uint32_t id; uint64_t payload; };
std::vector<Record> rows{{42, 1}, {7, 2}, {19, 3}};
mmsort::sort_by(rows.data(), rows.size(), [](const Record& r) { return r.id; });
```

If you're targeting x86-64 with AVX-512 (`-mavx512f -mavx512bw -mavx512dq` or `-march=native`):

```cpp
#include "mmsort/mmsort_avx512.hpp"

mmsort::sort_avx512(nums.data(), nums.size());
```

## Benchmarks

**Machine:** AMD Ryzen AI 7 PRO 350 (Zen 5, pinned to CPU 0), LLVM-MinGW `clang++ -O3 -march=native -std=c++17`, Windows.
**Setup:** Every in-place sort runs on a pre-allocated warm buffer so no allocation or copy noise leaks into the timer. All edge-case tests and all 5 timed seeds are checked against `std::sort`.

### 1,000,000 `int32_t` elements (5-seed average, ms)

| Algorithm | Random | Full32Bit | Sorted | Reverse | NearlySorted | Skewed |
|---|---:|---:|---:|---:|---:|---:|
| **`mmsort::sort_avx512`** | **3.05 ms** | **3.11 ms** | **0.29 ms** | **0.39 ms** | **0.68 ms** | 2.50 ms |
| **`mmsort::sort` (scalar)** | **4.71 ms** | **5.28 ms** | **0.26 ms** | 0.57 ms | **1.04 ms** | 5.84 ms |
| `mmsort_scalar_v1` | 4.76 ms | 7.11 ms | 0.11 ms | 0.31 ms | 6.97 ms | 11.95 ms |
| `vqsort` (AVX-512) | 3.23 ms | 4.66 ms | 3.12 ms | 3.76 ms | 3.93 ms | **1.28 ms** |
| `x86-simd-sort` (AVX-512) | 4.09 ms | 3.68 ms | 3.81 ms | 3.76 ms | 3.94 ms | 1.90 ms |
| `ska_sort` (in-place) | 17.28 ms | 15.45 ms | 4.51 ms | 5.41 ms | 14.38 ms | 8.28 ms |
| `crumsort` (ILP qsort) | 12.77 ms | 12.97 ms | 0.29 ms | 0.37 ms | 13.17 ms | 3.76 ms |
| `pdqsort_branchless` | 25.67 ms | 25.19 ms | 0.90 ms | 1.44 ms | 13.41 ms | 7.51 ms |
| `std::sort` (IntroSort) | 24.65 ms | 23.99 ms | 0.62 ms | 1.29 ms | 16.58 ms | 8.30 ms |

### Head-to-Head: `mmsort::sort_avx512` vs `vqsort` (15-trial interleaved median)

| Size | Random | Full32Bit | Sorted | Reverse | NearlySorted |
|---|---:|---:|---:|---:|---:|
| **100K** | 0.253 vs 0.261 ms (**1.03×**) | 0.267 vs 0.270 ms (**1.01×**) | 0.005 vs 0.258 ms (**47.7×**) | 0.009 vs 0.269 ms (**28.7×**) | 0.057 vs 0.302 ms (**5.3×**) |
| **200K** | 0.577 vs 0.596 ms (**1.03×**) | 0.592 vs 0.638 ms (**1.08×**) | 0.011 vs 0.595 ms (**54.6×**) | 0.016 vs 0.553 ms (**33.9×**) | 0.111 vs 0.640 ms (**5.8×**) |
| **500K** | 1.489 vs 1.677 ms (**1.13×**) | 1.488 vs 1.592 ms (**1.07×**) | 0.051 vs 1.614 ms (**31.5×**) | 0.060 vs 1.535 ms (**25.5×**) | 0.339 vs 1.879 ms (**5.6×**) |
| **1M** | 3.169 vs 3.469 ms (**1.09×**) | 3.011 vs 3.269 ms (**1.09×**) | 0.101 vs 3.062 ms (**30.2×**) | 0.131 vs 3.183 ms (**24.3×**) | 0.725 vs 3.829 ms (**5.3×**) |

For all sizes (`100K`, `200K`, `500K`, `1M`), TSC/element counts, out-of-place baselines, dataset formulas, and speedup ratios, see **[docs/DETAILED_COMPARISONS.md](docs/DETAILED_COMPARISONS.md)**.

## How It Works

MinMax Sort runs one prefix-gated pass to find `[min, max]` and check monotonicity, dispatches structured data to `O(n)` fast paths (already sorted/reversed, small-range counting sort, dense permutation cycle repair), and sorts everything else in-place with either a block-buffered 8-bit MSD/LSB radix engine (`mmsort.hpp`) or register-form `vpcompressd` + column-first ZMM sorting networks (`mmsort_avx512.hpp`).

Read the full walkthrough, key-mapping rules, stack-bound proof, and complexity table in **[docs/HOW_IT_WORKS.md](docs/HOW_IT_WORKS.md)**.

## Limitations

- **Numeric and keyed types only:** Like `vqsort` and `x86-simd-sort`, `mmsort` does not take arbitrary custom comparators or `std::string`. Stick to `std::sort` or `pdqsort` when you need an opaque comparator.
- **Heavily skewed inputs:** When 99% of values sit in a tiny cluster and 1% are full-32-bit outliers, sampled-pivot sorts (`vqsort` at 1.28 ms, `x86-simd-sort` at 1.90 ms) still beat `mmsort::sort_avx512` (2.50 ms) and `mmsort::sort` (5.84 ms).
- **Float/double NaN ordering:** `RadixKey<float/double>` orders `-NaN < -inf < -finite < -0.0 < +0.0 < +finite < +inf < +NaN` by bit pattern.
- **SIMD architecture support:** The SIMD version currently only supports x86-64 AVX-512 (`vqsort` also covers ARM NEON/SVE, RISC-V, AVX2, and WASM). For everything else, use the portable `mmsort.hpp` header.

## Building & Running Benchmarks

Works on Linux, macOS, and Windows with CMake or GNU Make.

**CMake:**

```sh
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build
./build/mmsort_bench
```

**Make:**

```sh
make run              # Linux / macOS
mingw32-make run      # Windows (LLVM-MinGW)
```

Clone with `--recursive` (or run `git submodule update --init --recursive`) to pull the third-party benchmark baselines (`pdqsort`, `ska_sort`, `crumsort`, `highway`, `x86-simd-sort`). On CPUs without AVX-512, AVX-512 entries are skipped automatically.
