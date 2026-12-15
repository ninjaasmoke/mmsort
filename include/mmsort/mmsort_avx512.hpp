#pragma once

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <immintrin.h>
#include <limits>
#include <utility>

#define MM_ALWAYS_INLINE static inline __attribute__((always_inline))

namespace minmax_inplace_detail
{

// -----------------------------------------------------------------------------
// 1. AVX-512 MinMax + monotonicity scan & in-place reverse
// -----------------------------------------------------------------------------

struct ScanResult
{
    int mn;
    int mx;
    bool asc;
    bool desc;
};

static ScanResult ScanMinMaxOrder(const int* __restrict data, size_t n)
{
    int mn{data[0]};
    int mx{data[0]};
    bool asc{true};
    bool desc{true};

    size_t i{};
    if (n >= 17)
    {
        __m512i vMin{_mm512_loadu_si512(data)};
        __m512i vMax{vMin};
        __mmask16 notAscMask{};
        __mmask16 notDescMask{};

        while (i + 16 < n && (notAscMask == 0 || notDescMask == 0))
        {
            __m512i v0{_mm512_loadu_si512(data + i)};
            __m512i v1{_mm512_loadu_si512(data + i + 1)};
            vMin = _mm512_min_epi32(vMin, v0);
            vMax = _mm512_max_epi32(vMax, v0);
            notAscMask |= _mm512_cmpgt_epi32_mask(v0, v1);
            notDescMask |= _mm512_cmplt_epi32_mask(v0, v1);
            i += 16;
        }

        asc = (notAscMask == 0);
        desc = (notDescMask == 0);

        if (!asc && !desc)
        {
            __m512i vMin2{vMin};
            __m512i vMax2{vMax};
            while (i + 32 <= n)
            {
                __m512i a{_mm512_loadu_si512(data + i)};
                __m512i b{_mm512_loadu_si512(data + i + 16)};
                vMin = _mm512_min_epi32(vMin, a);
                vMax = _mm512_max_epi32(vMax, a);
                vMin2 = _mm512_min_epi32(vMin2, b);
                vMax2 = _mm512_max_epi32(vMax2, b);
                i += 32;
            }
            vMin = _mm512_min_epi32(vMin, vMin2);
            vMax = _mm512_max_epi32(vMax, vMax2);
            while (i + 16 <= n)
            {
                __m512i a{_mm512_loadu_si512(data + i)};
                vMin = _mm512_min_epi32(vMin, a);
                vMax = _mm512_max_epi32(vMax, a);
                i += 16;
            }
        }

        mn = _mm512_reduce_min_epi32(vMin);
        mx = _mm512_reduce_max_epi32(vMax);
    }

    for (; i < n; ++i)
    {
        int x{data[i]};
        if (x < mn) mn = x;
        if (x > mx) mx = x;
        if (i > 0)
        {
            if (data[i - 1] > x) asc = false;
            if (data[i - 1] < x) desc = false;
        }
    }

    return {mn, mx, asc, desc};
}

static inline void ScanMinMaxOnly(const int* __restrict data, size_t n, int& mnOut, int& mxOut)
{
    int mn{data[0]};
    int mx{data[0]};
    size_t i{};
    if (n >= 16)
    {
        __m512i vMin{_mm512_loadu_si512(data)};
        __m512i vMax{vMin};
        __m512i vMin2{vMin};
        __m512i vMax2{vMax};
        i = 16;
        while (i + 32 <= n)
        {
            __m512i a{_mm512_loadu_si512(data + i)};
            __m512i b{_mm512_loadu_si512(data + i + 16)};
            vMin = _mm512_min_epi32(vMin, a);
            vMax = _mm512_max_epi32(vMax, a);
            vMin2 = _mm512_min_epi32(vMin2, b);
            vMax2 = _mm512_max_epi32(vMax2, b);
            i += 32;
        }
        vMin = _mm512_min_epi32(vMin, vMin2);
        vMax = _mm512_max_epi32(vMax, vMax2);
        while (i + 16 <= n)
        {
            __m512i a{_mm512_loadu_si512(data + i)};
            vMin = _mm512_min_epi32(vMin, a);
            vMax = _mm512_max_epi32(vMax, a);
            i += 16;
        }
        mn = _mm512_reduce_min_epi32(vMin);
        mx = _mm512_reduce_max_epi32(vMax);
    }
    for (; i < n; ++i)
    {
        int x{data[i]};
        if (x < mn) mn = x;
        if (x > mx) mx = x;
    }
    mnOut = mn;
    mxOut = mx;
}

static void ReverseInPlaceAvx512(int* __restrict data, size_t n)
{
    const __m512i revIdx{_mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)};
    size_t lo{};
    size_t hi{n};
    while (lo + 32 <= hi)
    {
        __m512i vLo{_mm512_loadu_si512(data + lo)};
        __m512i vHi{_mm512_loadu_si512(data + hi - 16)};
        _mm512_storeu_si512(data + lo, _mm512_permutexvar_epi32(revIdx, vHi));
        _mm512_storeu_si512(data + hi - 16, _mm512_permutexvar_epi32(revIdx, vLo));
        lo += 16;
        hi -= 16;
    }
    while (lo + 1 < hi)
    {
        std::swap(data[lo], data[hi - 1]);
        ++lo;
        --hi;
    }
}

// -----------------------------------------------------------------------------
// 2. Exact duplicate-safe dense-permutation repair (crushes NearlySorted)
// -----------------------------------------------------------------------------

static bool LooksMostlyAtHome(const int* __restrict data, size_t n, uint32_t base)
{
    constexpr size_t kSamples{256};
    size_t step{n / kSamples};
    if (step == 0) step = 1;
    size_t matches{};
    size_t total{};
    for (size_t i{}; i < n; i += step)
    {
        if (static_cast<uint32_t>(data[i]) - base == static_cast<uint32_t>(i)) ++matches;
        ++total;
    }
    return matches * 10 >= total * 7;
}

static inline bool RepairCycleAt(int* __restrict data, size_t pos, uint32_t base, size_t& budget)
{
    for (;;)
    {
        int x{data[pos]};
        size_t dst{static_cast<uint32_t>(x) - base};
        if (dst == pos) return true;
        if (data[dst] == x || budget == 0) return false;
        --budget;
        std::swap(data[pos], data[dst]);
    }
}

static bool TryDensePermutationRepair(int* __restrict data, size_t n, int mn)
{
    uint32_t base{static_cast<uint32_t>(mn)};
    if (!LooksMostlyAtHome(data, n, base)) return false;

    size_t budget{n / 8 + 64};
    size_t i{};

    const __m512i vBase{_mm512_set1_epi32(mn)};
    const __m512i vStep{_mm512_set1_epi32(16)};
    __m512i vExp{_mm512_add_epi32(vBase, _mm512_set_epi32(15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0))};

    for (; i + 16 <= n; i += 16)
    {
        __m512i vAct{_mm512_loadu_si512(data + i)};
        uint32_t bad{static_cast<uint32_t>(_mm512_cmpneq_epi32_mask(vAct, vExp))};
        while (bad != 0u)
        {
            unsigned lane{static_cast<unsigned>(__builtin_ctz(bad))};
            bad &= bad - 1u;
            if (!RepairCycleAt(data, i + lane, base, budget)) return false;
        }
        vExp = _mm512_add_epi32(vExp, vStep);
    }

    for (; i < n; ++i)
    {
        if (!RepairCycleAt(data, i, base, budget)) return false;
    }
    return true;
}

static void CountingSortSmallRange(int* __restrict data, size_t n, uint32_t uMin, uint32_t span)
{
    alignas(64) uint32_t cnt[4096]{};
    for (size_t j{}; j < n; ++j)
    {
        ++cnt[static_cast<uint32_t>(data[j]) - uMin];
    }
    size_t pos{};
    for (uint32_t k{}; k <= span; ++k)
    {
        uint32_t c{cnt[k]};
        if (c == 0) continue;
        int val{static_cast<int>(uMin + k)};
        while (c--) data[pos++] = val;
    }
}

// -----------------------------------------------------------------------------
// 3. Pure AVX-512 ZMM Bitonic Sorting Networks (n <= 256, register-resident)
// -----------------------------------------------------------------------------

MM_ALWAYS_INLINE __m512i CmpSwap16(__m512i v, __m512i w, __mmask16 maxMask)
{
    __m512i lo{_mm512_min_epi32(v, w)};
    return _mm512_mask_max_epi32(lo, maxMask, v, w);
}

// Sorts a 16-element bitonic vector into ascending order in 4 fixed-shuffle stages.
MM_ALWAYS_INLINE __m512i BitonicMerge16(__m512i v)
{
    v = CmpSwap16(v, _mm512_shuffle_i32x4(v, v, _MM_PERM_BADC), 0xFF00);
    v = CmpSwap16(v, _mm512_shuffle_i32x4(v, v, _MM_PERM_CDAB), 0xF0F0);
    v = CmpSwap16(v, _mm512_shuffle_epi32(v, _MM_PERM_BADC), 0xCCCC);
    v = CmpSwap16(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB), 0xAAAA);
    return v;
}

// Sorts 16 int32s in 1 ZMM register in 10 fixed-shuffle stages (no permute tables).
MM_ALWAYS_INLINE __m512i Sort16(__m512i v)
{
    v = CmpSwap16(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB), 0x6666);
    v = CmpSwap16(v, _mm512_shuffle_epi32(v, _MM_PERM_BADC), 0x3C3C);
    v = CmpSwap16(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB), 0x5A5A);
    v = CmpSwap16(v, _mm512_shuffle_i32x4(v, v, _MM_PERM_CDAB), 0x0FF0);
    v = CmpSwap16(v, _mm512_shuffle_epi32(v, _MM_PERM_BADC), 0x33CC);
    v = CmpSwap16(v, _mm512_shuffle_epi32(v, _MM_PERM_CDAB), 0x55AA);
    return BitonicMerge16(v);
}

MM_ALWAYS_INLINE void VecMinMax(__m512i& a, __m512i& b)
{
    __m512i lo{_mm512_min_epi32(a, b)};
    __m512i hi{_mm512_max_epi32(a, b)};
    a = lo;
    b = hi;
}

// Cleanses a bitonic sequence of N vectors into fully sorted ascending order.
template <size_t N>
MM_ALWAYS_INLINE void BitonicCleanse(__m512i* v)
{
    if constexpr (N == 1)
    {
        v[0] = BitonicMerge16(v[0]);
    }
    else
    {
        constexpr size_t half{N / 2};
        #pragma unroll
        for (size_t i{}; i < half; ++i)
        {
            VecMinMax(v[i], v[i + half]);
        }
        BitonicCleanse<half>(v);
        BitonicCleanse<half>(v + half);
    }
}

// Merges two sorted halves of length N/2 vectors into N sorted vectors.
template <size_t N>
MM_ALWAYS_INLINE void MergeSortedVecs(__m512i* v, __m512i revIdx)
{
    constexpr size_t half{N / 2};
    #pragma unroll
    for (size_t i{}; i < half; ++i)
    {
        __m512i bRev{_mm512_permutexvar_epi32(revIdx, v[N - 1 - i])};
        __m512i lo{_mm512_min_epi32(v[i], bRev)};
        __m512i hi{_mm512_max_epi32(v[i], bRev)};
        v[i] = lo;
        v[N - 1 - i] = hi;
    }
    BitonicCleanse<half>(v);
    BitonicCleanse<half>(v + half);
}

// Batcher odd-even column sorting network (63 VecMinMax for 16 rows, zero shuffles/blends).
template <size_t Lo, size_t Len, size_t R>
MM_ALWAYS_INLINE void OddEvenMergeCols(__m512i* v)
{
    constexpr size_t step{R * 2};
    if constexpr (step < Len)
    {
        OddEvenMergeCols<Lo, Len, step>(v);
        OddEvenMergeCols<Lo + R, Len, step>(v);
        #pragma unroll
        for (size_t i{Lo + R}; i + R < Lo + Len; i += step)
        {
            VecMinMax(v[i], v[i + R]);
        }
    }
    else
    {
        VecMinMax(v[Lo], v[Lo + R]);
    }
}

template <size_t Lo, size_t Len>
MM_ALWAYS_INLINE void OddEvenSortCols(__m512i* v)
{
    if constexpr (Len > 1)
    {
        constexpr size_t m{Len / 2};
        OddEvenSortCols<Lo, m>(v);
        OddEvenSortCols<Lo + m, m>(v);
        OddEvenMergeCols<Lo, Len, 1>(v);
    }
}

// 16x16 in-register AVX-512 matrix transpose (64 single-cycle shuffles).
MM_ALWAYS_INLINE void Transpose16x16(__m512i* v)
{
    __m512i t[16];
    #pragma unroll
    for (size_t i{}; i < 16; i += 2)
    {
        t[i]     = _mm512_unpacklo_epi32(v[i], v[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(v[i], v[i + 1]);
    }

    __m512i u[16];
    #pragma unroll
    for (size_t i{}; i < 16; i += 4)
    {
        u[i + 0] = _mm512_unpacklo_epi64(t[i + 0], t[i + 2]);
        u[i + 1] = _mm512_unpackhi_epi64(t[i + 0], t[i + 2]);
        u[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
        u[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }

    __m512i w[16];
    #pragma unroll
    for (size_t k{}; k < 4; ++k)
    {
        w[k + 0]  = _mm512_shuffle_i32x4(u[k + 0], u[k + 4],  0x88);
        w[k + 4]  = _mm512_shuffle_i32x4(u[k + 0], u[k + 4],  0xDD);
        w[k + 8]  = _mm512_shuffle_i32x4(u[k + 8], u[k + 12], 0x88);
        w[k + 12] = _mm512_shuffle_i32x4(u[k + 8], u[k + 12], 0xDD);
    }

    #pragma unroll
    for (size_t k{}; k < 4; ++k)
    {
        v[k + 0]  = _mm512_shuffle_i32x4(w[k + 0], w[k + 8],  0x88);
        v[k + 4]  = _mm512_shuffle_i32x4(w[k + 4], w[k + 12], 0x88);
        v[k + 8]  = _mm512_shuffle_i32x4(w[k + 0], w[k + 8],  0xDD);
        v[k + 12] = _mm512_shuffle_i32x4(w[k + 4], w[k + 12], 0xDD);
    }
}

// 8x8 in-register transpose on both 256-bit halves simultaneously; produces 8 vectors
// each containing two sorted 8-element runs (lanes 0..7 and lanes 8..15).
MM_ALWAYS_INLINE void Transpose8x8Halves(__m512i* v)
{
    __m512i t[8];
    #pragma unroll
    for (size_t i{}; i < 8; i += 2)
    {
        t[i]     = _mm512_unpacklo_epi32(v[i], v[i + 1]);
        t[i + 1] = _mm512_unpackhi_epi32(v[i], v[i + 1]);
    }

    __m512i u[8];
    #pragma unroll
    for (size_t i{}; i < 8; i += 4)
    {
        u[i + 0] = _mm512_unpacklo_epi64(t[i + 0], t[i + 2]);
        u[i + 1] = _mm512_unpackhi_epi64(t[i + 0], t[i + 2]);
        u[i + 2] = _mm512_unpacklo_epi64(t[i + 1], t[i + 3]);
        u[i + 3] = _mm512_unpackhi_epi64(t[i + 1], t[i + 3]);
    }

    #pragma unroll
    for (size_t k{}; k < 4; ++k)
    {
        __m512i a{_mm512_shuffle_i32x4(u[k], u[k + 4], 0x88)};
        __m512i b{_mm512_shuffle_i32x4(u[k], u[k + 4], 0xDD)};
        v[k]     = _mm512_shuffle_i32x4(a, a, 0xD8);
        v[k + 4] = _mm512_shuffle_i32x4(b, b, 0xD8);
    }
}

// Sorts N vectors (16*N ints) completely in ZMM registers.
template <size_t N>
MM_ALWAYS_INLINE void SortVecs(__m512i* v, __m512i revIdx)
{
    if constexpr (N == 1)
    {
        v[0] = Sort16(v[0]);
    }
    else if constexpr (N == 8)
    {
        // Column-first: 19 VecMinMax sorts 16 columns of 8, transpose to 8 pairs of sorted 8s, merge.
        OddEvenSortCols<0, 8>(v);
        Transpose8x8Halves(v);
        const __m512i revHi8{_mm512_set_epi32(8, 9, 10, 11, 12, 13, 14, 15, 7, 6, 5, 4, 3, 2, 1, 0)};
        #pragma unroll
        for (size_t i{}; i < 8; ++i)
        {
            v[i] = BitonicMerge16(_mm512_permutexvar_epi32(revHi8, v[i]));
        }
        #pragma unroll
        for (size_t i{}; i < 8; i += 2) MergeSortedVecs<2>(v + i, revIdx);
        #pragma unroll
        for (size_t i{}; i < 8; i += 4) MergeSortedVecs<4>(v + i, revIdx);
        MergeSortedVecs<8>(v, revIdx);
    }
    else if constexpr (N == 16)
    {
        // Column-first: sort 16 columns in parallel (63 VecMinMax), transpose to 16 sorted rows, then merge.
        OddEvenSortCols<0, 16>(v);
        Transpose16x16(v);
        #pragma unroll
        for (size_t i{}; i < 16; i += 2) MergeSortedVecs<2>(v + i, revIdx);
        #pragma unroll
        for (size_t i{}; i < 16; i += 4) MergeSortedVecs<4>(v + i, revIdx);
        #pragma unroll
        for (size_t i{}; i < 16; i += 8) MergeSortedVecs<8>(v + i, revIdx);
        MergeSortedVecs<16>(v, revIdx);
    }
    else
    {
        constexpr size_t half{N / 2};
        SortVecs<half>(v, revIdx);
        SortVecs<half>(v + half, revIdx);
        MergeSortedVecs<N>(v, revIdx);
    }
}

template <size_t I>
MM_ALWAYS_INLINE __m512i LoadPadded(const int* __restrict data, size_t n, __m512i vMax)
{
    constexpr size_t offset{I * 16};
    if (n >= offset + 16) return _mm512_loadu_si512(data + offset);
    if (n <= offset) return vMax;
    __mmask16 mask{static_cast<__mmask16>((1u << static_cast<unsigned>(n - offset)) - 1u)};
    return _mm512_mask_loadu_epi32(vMax, mask, data + offset);
}

template <size_t I>
MM_ALWAYS_INLINE void StorePadded(int* __restrict data, size_t n, __m512i v)
{
    constexpr size_t offset{I * 16};
    if (n >= offset + 16)
    {
        _mm512_storeu_si512(data + offset, v);
        return;
    }
    if (n <= offset) return;
    __mmask16 mask{static_cast<__mmask16>((1u << static_cast<unsigned>(n - offset)) - 1u)};
    _mm512_mask_storeu_epi32(data + offset, mask, v);
}

template <size_t... I>
MM_ALWAYS_INLINE void NetworkImpl(int* __restrict data, size_t n, std::index_sequence<I...>)
{
    constexpr size_t N{sizeof...(I)};
    const __m512i vMax{_mm512_set1_epi32(INT_MAX)};
    const __m512i revIdx{_mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)};

    __m512i v[N]{LoadPadded<I>(data, n, vMax)...};
    SortVecs<N>(v, revIdx);
    (StorePadded<I>(data, n, v[I]), ...);
}

template <size_t NumVecs>
static __attribute__((noinline)) void LoadSortStore(int* __restrict data, size_t n)
{
    NetworkImpl(data, n, std::make_index_sequence<NumVecs>{});
}

static void NetworkSort(int* __restrict data, size_t n)
{
    if (n <= 1) return;
    if (n <= 16)
    {
        LoadSortStore<1>(data, n);
    }
    else if (n <= 32)
    {
        LoadSortStore<2>(data, n);
    }
    else if (n <= 64)
    {
        LoadSortStore<4>(data, n);
    }
    else if (n <= 128)
    {
        LoadSortStore<8>(data, n);
    }
    else
    {
        LoadSortStore<16>(data, n);
    }
}

// -----------------------------------------------------------------------------
// 4. Two-ended 4-vector AVX-512 register-compress in-place partition
// -----------------------------------------------------------------------------

// Exact-size memory compress (used only for the <64 tail and final saveR block).
MM_ALWAYS_INLINE void EmitVecExact(__m512i v, __m512i vPivot, int* __restrict a, size_t& writeL, size_t& writeR)
{
    __mmask16 mL{_mm512_cmple_epi32_mask(v, vPivot)};
    __mmask16 mR{static_cast<__mmask16>(~mL)};
    size_t kL{static_cast<size_t>(__builtin_popcount(static_cast<unsigned>(mL)))};
    writeR -= (16u - kL);
    _mm512_mask_compressstoreu_epi32(a + writeL, mL, v);
    _mm512_mask_compressstoreu_epi32(a + writeR, mR, v);
    writeL += kL;
}

// Register-form vpcompressd + two full-width stores (1 cycle/compress on Zen 5, zero mask spills).
// Precondition: at least 16 writable free slots exist at both writeL and writeR - 16.
MM_ALWAYS_INLINE void EmitVecFull(__m512i v, __m512i vPivot, __m512i revIdx,
                                  int* __restrict a, size_t& writeL, size_t& writeR)
{
    __mmask16 mL{_mm512_cmple_epi32_mask(v, vPivot)};
    __mmask16 mR{static_cast<__mmask16>(~mL)};
    size_t kL{static_cast<size_t>(__builtin_popcount(static_cast<unsigned>(mL)))};

    __m512i vL{_mm512_maskz_compress_epi32(mL, v)};
    __m512i vR{_mm512_permutexvar_epi32(revIdx, _mm512_maskz_compress_epi32(mR, v))};

    _mm512_storeu_si512(a + writeL, vL);
    _mm512_storeu_si512(a + writeR - 16, vR);

    writeL += kL;
    writeR -= (16u - kL);
}

// Emits 2 vectors at a time to keep live mask count <= 4 (zero mask-register spills).
MM_ALWAYS_INLINE void EmitPairFull(__m512i v0, __m512i v1, __m512i vPivot, __m512i revIdx,
                                   int* __restrict a, size_t& writeL, size_t& writeR)
{
    EmitVecFull(v0, vPivot, revIdx, a, writeL, writeR);
    EmitVecFull(v1, vPivot, revIdx, a, writeL, writeR);
}

// Precondition: n >= 128 (so left and right 64-int reserve blocks do not overlap).
static size_t PartitionAvx512(int* __restrict a, size_t n, int pivot)
{
    constexpr size_t B{64};
    const __m512i vPivot{_mm512_set1_epi32(pivot)};
    const __m512i revIdx{_mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)};

    // Reserve first and last 64-int blocks so gapL + gapR == 2*B at every step.
    __m512i saveL0{_mm512_loadu_si512(a + 0)};
    __m512i saveL1{_mm512_loadu_si512(a + 16)};
    __m512i saveL2{_mm512_loadu_si512(a + 32)};
    __m512i saveL3{_mm512_loadu_si512(a + 48)};

    __m512i saveR0{_mm512_loadu_si512(a + n - 64)};
    __m512i saveR1{_mm512_loadu_si512(a + n - 48)};
    __m512i saveR2{_mm512_loadu_si512(a + n - 32)};
    __m512i saveR3{_mm512_loadu_si512(a + n - 16)};

    size_t readL{B};
    size_t readR{n - B};
    size_t writeL{};
    size_t writeR{n};

    while (readR - readL >= B)
    {
        const int* src;
        if (readL - writeL < B)
        {
            src = a + readL;
            readL += B;
        }
        else
        {
            readR -= B;
            src = a + readR;
        }

        __m512i v0{_mm512_loadu_si512(src + 0)};
        __m512i v1{_mm512_loadu_si512(src + 16)};
        __m512i v2{_mm512_loadu_si512(src + 32)};
        __m512i v3{_mm512_loadu_si512(src + 48)};
        EmitPairFull(v0, v1, vPivot, revIdx, a, writeL, writeR);
        EmitPairFull(v2, v3, vPivot, revIdx, a, writeL, writeR);
    }

    // Load all remaining unread tail elements (< 64) before emitting any of them.
    size_t tail{readR - readL};
    size_t fullTail{tail >> 4};
    size_t remTail{tail & 15u};
    __mmask16 remMask{static_cast<__mmask16>((1u << remTail) - 1u)};

    __m512i tVec[4];
    for (size_t t{}; t < fullTail; ++t)
    {
        tVec[t] = _mm512_loadu_si512(a + readL + t * 16);
    }
    if (remTail > 0)
    {
        tVec[fullTail] = _mm512_maskz_loadu_epi32(remMask, a + readL + fullTail * 16);
    }

    for (size_t t{}; t < fullTail; ++t)
    {
        EmitVecExact(tVec[t], vPivot, a, writeL, writeR);
    }
    if (remTail > 0)
    {
        __m512i v{tVec[fullTail]};
        __mmask16 mL{static_cast<__mmask16>(_mm512_cmple_epi32_mask(v, vPivot) & remMask)};
        __mmask16 mR{static_cast<__mmask16>(remMask & ~mL)};
        size_t kL{static_cast<size_t>(__builtin_popcount(static_cast<unsigned>(mL)))};
        writeR -= (remTail - kL);
        _mm512_mask_compressstoreu_epi32(a + writeL, mL, v);
        _mm512_mask_compressstoreu_epi32(a + writeR, mR, v);
        writeL += kL;
    }

    // All unread elements are consumed and >= 128 output slots remain -> safe for full stores.
    EmitPairFull(saveL0, saveL1, vPivot, revIdx, a, writeL, writeR);
    EmitPairFull(saveL2, saveL3, vPivot, revIdx, a, writeL, writeR);

    // Final 64 elements: use exact-size compress stores so final vectors cannot overlap.
    EmitVecExact(saveR0, vPivot, a, writeL, writeR);
    EmitVecExact(saveR1, vPivot, a, writeL, writeR);
    EmitVecExact(saveR2, vPivot, a, writeL, writeR);
    EmitVecExact(saveR3, vPivot, a, writeL, writeR);

    return writeL;
}

static inline uint32_t ToOrdered(int x)
{
    return static_cast<uint32_t>(x) ^ 0x80000000u;
}

static inline int FromOrdered(uint32_t u)
{
    return static_cast<int>(u ^ 0x80000000u);
}

struct Task
{
    int* data;
    size_t n;
    uint32_t lo;
    uint32_t hi;
};

} // namespace minmax_inplace_detail

namespace mmsort
{

// AVX-512 in-place int32 sort: O(1) fixed stack RAM, zero O(n) copy.
// 1) AVX-512 MinMax + monotonicity scan (early exit on sorted/constant, AVX-512 in-place reverse)
// 2) Duplicate-safe AVX-512 dense-permutation repair (for NearlySorted)
// 3) Small-range stack counting sort (span <= 4095)
// 4) Iterative MinMax midpoint AVX-512 vpcompressd partition + ZMM column-first sorting networks (<= 256)
inline void sort_avx512(int* __restrict data, size_t n)
{
    using namespace minmax_inplace_detail;

    if (n <= 1) return;
    if (n <= 256)
    {
        NetworkSort(data, n);
        return;
    }

    ScanResult scan{ScanMinMaxOrder(data, n)};
    if (scan.asc || scan.mn == scan.mx) return;

    if (scan.desc)
    {
        ReverseInPlaceAvx512(data, n);
        return;
    }

    uint32_t lo{ToOrdered(scan.mn)};
    uint32_t hi{ToOrdered(scan.mx)};
    uint32_t span{hi - lo};

    if (static_cast<uint64_t>(span) + 1ULL == static_cast<uint64_t>(n))
    {
        if (TryDensePermutationRepair(data, n, scan.mn)) return;
    }

    if (span <= 4095u)
    {
        CountingSortSmallRange(data, n, static_cast<uint32_t>(scan.mn), span);
        return;
    }

    // At most 32 interval halvings are possible for 32-bit integers -> fixed O(1) stack.
    Task stack[40];
    size_t sp{};
    stack[sp++] = {data, n, lo, hi};

    while (sp > 0)
    {
        Task t{stack[--sp]};

        while (t.n > 256 && t.lo < t.hi)
        {
            uint32_t mid{t.lo + ((t.hi - t.lo) >> 1)};
            size_t k{PartitionAvx512(t.data, t.n, FromOrdered(mid))};

            Task left{t.data, k, t.lo, mid};
            Task right{t.data + k, t.n - k, mid + 1u, t.hi};

            // On extreme skew (clustered data), tighten the large partition's exact [min, max].
            if (k == 0 || k == t.n || (k * 8 < t.n) || ((t.n - k) * 8 < t.n))
            {
                Task& big{left.n >= right.n ? left : right};
                if (big.n > 256)
                {
                    int bMn{};
                    int bMx{};
                    ScanMinMaxOnly(big.data, big.n, bMn, bMx);
                    big.lo = ToOrdered(bMn);
                    big.hi = ToOrdered(bMx);
                    if (big.lo < big.hi && (big.hi - big.lo) <= 4095u && big.n >= 2048u)
                    {
                        CountingSortSmallRange(big.data, big.n, static_cast<uint32_t>(bMn), big.hi - big.lo);
                        big.hi = big.lo;
                    }
                }
            }

            if (left.n < right.n)
            {
                if (right.n > 1 && right.lo < right.hi) stack[sp++] = right;
                t = left;
            }
            else
            {
                if (left.n > 1 && left.lo < left.hi) stack[sp++] = left;
                t = right;
            }
        }

        if (t.n > 1 && t.lo < t.hi)
        {
            NetworkSort(t.data, t.n);
        }
    }
}

} // namespace mmsort
