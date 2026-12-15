# How MinMax Sort (`mmsort`) Works

## Why Is It Called "MinMax Sort"?

Most sorting libraries throw away cheap information about the data before they start. MinMax Sort uses the live `[min, max]` bounds to drive **every stage** of the sort:

1. **Fast-path dispatch:** `max - min` tells us immediately if all values are equal (`0`), fit in a tiny counting sort (`<= 4095`), or form a dense permutation (`max - min + 1 == n`).
2. **Portable scalar (`mmsort.hpp`):** `min ^ max` gives the exact highest bit that actually varies, so radix passes skip all leading identical bits instead of running blind 4- or 8-byte passes. When a bucket is heavily skewed, we rescan `[min, max]` to collapse empty bit-space.
3. **AVX-512 (`mmsort_avx512.hpp`):** Unlike SIMD quicksorts (`vqsort`, `x86-simd-sort`), it does **not** sample pivots. Every partition splits directly at `min + ((max - min) >> 1)` and narrows `[min, max]` by 1 bit per level.

---

## High-Level Flow

```text
Input array
   │
   ▼
[1] Prefix-gated Min/Max + order scan (~0.1–0.2 ms for 1M ints)
   ├─ Already sorted?   ──▶ Done!  O(n)
   ├─ Reversed?         ──▶ Reverse in-place, Done!  O(n)
   ├─ span == 0?        ──▶ All equal, Done!  O(n)
   ├─ span <= 4095?     ──▶ Stack counting sort, Done!  O(n)
   └─ span + 1 == n?    ──▶ Duplicate-safe cycle repair (falls through on duplicate)
   │
   ▼  (span > 4095)
   ├── mmsort.hpp (Portable scalar):
   │     256-bucket block-buffered MSD radix ──▶ L1/L2-local LSB radix (<= 4096) ──▶ Insertion sort (<= 32)
   │
   └── mmsort_avx512.hpp (AVX-512):
         Midpoint split with register-form vpcompressd ──▶ Column-first ZMM register network (<= 256)
```

---

## Step 1: Prefix-Gated Min/Max + Monotonicity Scan

Checking `a[i] >= a[i - 1]` and `a[i] <= a[i - 1]` on every element slows down random data even though sortedness usually fails in the first few elements.

So we split the scan in two:
- **First 64 elements:** Track `min`, `max`, `isAscending`, and `isDescending`.
- **Rest of the array:**
  - If `isAscending || isDescending` is still true after 64 elements, keep checking order alongside `min`/`max`.
  - Otherwise, drop the order checks and run a tight branchless `min`/`max`-only loop (auto-vectorized in scalar, or explicit `vpminsd`/`vpmaxsd` in AVX-512).

If the array is already sorted, we return immediately. If reversed, we reverse it in-place and return.

---

## Step 2: Structured `O(n)` Fast Paths

Let `span = max - min` (computed in unsigned key space so signed extremes never overflow):

- **All equal (`span == 0`):** Done immediately.
- **Small range (`span <= 4095`):** Direct stack-allocated counting sort (`uint32_t counts[4096]`). No comparisons, no recursion.
- **Dense permutation (`span + 1 == n`):** If you have `n` numbers spanning `n` values (for example `0..99,999` shuffled), every value `v` already knows its final index: `v - min`.
  - Walk `i = 0..n-1`. While `a[i]` belongs at `target = a[i] - min != i`:
    - If `a[target] == a[i]`, there is a duplicate — stop immediately and fall through to Step 3 (the array is still a valid permutation of the input).
    - Otherwise, swap `a[i]` and `a[target]`.

*(In `mmsort::sort_by`, fast paths that reconstruct values from keys are turned off at compile time so struct payloads are never lost.)*

---

## Step 3A: Portable Scalar Engine (`include/mmsort/mmsort.hpp`)

When `span > 4095`, `mmsort.hpp` sorts in-place using a 256-bucket MSD radix split followed by cache-local LSB leaves:

1. **Skip useless top bits:** Compute `min ^ max` to find the highest differing bit, then take the top 8 bits from there down (256 buckets, `0..255`).
2. **Count bucket sizes:** One pass counts how many items go into each of the 256 buckets, giving each bucket's exact `[start, end)` slice in the array.
3. **Move items into their buckets in-place (in 16-item batches):**
   - Classic in-place radix sorts (like `ska_sort` or American Flag Sort) swap 1 item at a time across memory, causing constant cache misses.
   - Instead, we collect up to **16 items per bucket** in a small stack buffer (`buf[256][16]`) and flush 16 items sequentially into that bucket's slice.
   - Before overwriting unread items sitting in the target slice, we copy them into a small `pending` stack buffer and process them next.
   - **Provably bounded stack RAM:** With 256 buckets and 16-element blocks, `pending` can never hold more than `3,841 < 4,096` elements — zero heap allocation, guaranteed never to overflow.
4. **Finish each bucket:**
   - `<= 32` items → insertion sort.
   - `<= 4096` items → fits in L1/L2 cache! Run fast bottom-up (LSB) 8-bit radix passes over only the remaining lower bytes (`if constexpr` skips unneeded passes for 8/16-bit types).
   - `> 4096` items → repeat on the next 8 bits down. If all items landed in 1 bucket, skip scattering; if `> 95%` landed in 1 bucket (skewed outliers), rescan `[min, max]` first to jump past empty bits.

### Sorting Any Numeric Type (`RadixKey<T>`)

To run the same radix engine on every numeric type, `RadixKey<T>` maps values to unsigned integers of the same width while preserving order:

| Type | Key Mapping |
|---|---|
| Unsigned (`uint8_t`–`uint64_t`) | Identity |
| Signed (`int8_t`–`int64_t`) | Flip sign bit (`u ^ (1 << (bits - 1))`) |
| IEEE-754 `float` / `double` | If sign bit is 1, flip all bits; if 0, flip only sign bit |
| Structs (`mmsort::sort_by`) | Apply `RadixKey` to `keyFn(elem)` |

For `float`/`double`, this gives a clean total order:
`-NaN < -inf < -finite < -0.0 < +0.0 < +finite < +inf < +NaN`.

---

## Step 3B: AVX-512 Engine (`include/mmsort/mmsort_avx512.hpp`)

When `span > 4095`, `mmsort_avx512.hpp` splits `[min, max]` in half using AVX-512 until chunks fit inside ZMM registers:

1. **Split `[min, max]` in half:** `pivot = lo + ((hi - lo) >> 1)` — no random pivot sampling.
2. **Partition with register-form `vpcompressd`:**
   - On AMD Zen 5 (and recent Intel CPUs), memory-form `_mm512_mask_compressstoreu_epi32` takes 3 cycles / 8 µops, whereas register-form `_mm512_maskz_compress_epi32` takes **1 cycle / 2 µops**.
   - We load 32 ints (two ZMM vectors) at a time, compress `< pivot` and `>= pivot` into register buffers, and flush full 64-byte vector stores to the left and right ends of the slice.
3. **Recurse on both halves:** Left has range `[lo, pivot]`, right has `[pivot + 1, hi]`. If a split is `> 95%` lopsided, we rescan `[min, max]` on the heavy side to collapse empty bit-space and trigger counting sort if the tightened range is `<= 4095`.
4. **Leaf (`<= 256` items):** Load the whole chunk into up to 16 ZMM registers (padding unused lanes with `INT32_MAX`), run a **column-first Batcher odd-even sorting network** (`vpminsd`/`vpmaxsd` sorting 16 independent columns in parallel), transpose `16×16` (or `8×8`) in registers, and merge back to memory.

---

## What Makes It Different?

None of the individual primitives (Min/Max scan, counting sort, MSD/LSB radix, `vpcompressd`, Batcher networks) were invented from scratch. What makes `mmsort` fast and readable is how they fit together:

1. **Range-guided SIMD partitioning instead of pivot sampling:** `vqsort` and `x86-simd-sort` are SIMD quicksorts that sample pivots and ignore existing order. Replacing pivot sampling with live `[min, max]` midpoint splits + skew tightening removes sampling overhead on random data and makes sorted/reverse/nearly-sorted inputs **5×–50× faster**.
2. **Simple, provably bounded `O(1)`-stack block-buffered MSD:** `ska_sort` swaps 1 element at a time (cache misses); `IPS⁴o` uses a much more complex block-cycle permutation engine. `mmsort.hpp` gets sequential 16-element block writes with a single reused stack workspace (`pending` peak `3,841 < 4,096`) in ~550 lines of plain C++17.
3. **Single-header simplicity:** Combining register-form `vpcompressd` with column-first ZMM networks beats Google Highway's multi-file `vqsort` in one self-contained header.

---

## Complexity & Memory Summary

| Case | Time | Extra RAM |
|---|---|---|
| Already sorted / reversed | `O(n)` | `O(1)` stack |
| Small range (`span <= 4095`) | `O(n)` | `O(1)` stack (16 KB counts) |
| Dense permutation (`span + 1 == n`) | `O(n)` | `O(1)` stack |
| Uniform / general `k`-bit keys | `O(n · (k / 8))` | `O(1)` stack (reused workspace) |
| Worst-case skewed keys | `O(n · k)` (bit-bounded) | `O(1)` stack |

Zero `malloc`, `new`, or `std::vector` allocations happen during sorting.
