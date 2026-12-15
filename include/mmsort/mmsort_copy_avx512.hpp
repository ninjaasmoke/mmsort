#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
#include <vector>

// Helper: insertion sort for tiny sub-buckets
static inline void SmallInsertionSort(int* arr, size_t len)
{
    for (size_t i{1}; i < len; ++i)
    {
        int x{arr[i]};
        size_t j{i};
        while (j > 0 && arr[j - 1] > x)
        {
            arr[j] = arr[j - 1];
            --j;
        }
        arr[j] = x;
    }
}

// Helper: L2-cache-local fused-histogram 8-bit LSD radix sort for a single MSD bucket
static void LocalLsbRadix8(int* data, size_t len, uint32_t uMin, unsigned remBits, int* scratch)
{
    if (len <= 32)
    {
        SmallInsertionSort(data, len);
        return;
    }
    if (remBits == 0) return;

    unsigned passes{(remBits + 7u) / 8u};
    alignas(64) uint32_t hist[3][256]{};

    if (passes == 1)
    {
        for (size_t i{}; i < len; ++i)
        {
            ++hist[0][(static_cast<uint32_t>(data[i]) - uMin) & 255u];
        }
    }
    else if (passes == 2)
    {
        for (size_t i{}; i < len; ++i)
        {
            uint32_t k{static_cast<uint32_t>(data[i]) - uMin};
            ++hist[0][k & 255u];
            ++hist[1][(k >> 8) & 255u];
        }
    }
    else
    {
        for (size_t i{}; i < len; ++i)
        {
            uint32_t k{static_cast<uint32_t>(data[i]) - uMin};
            ++hist[0][k & 255u];
            ++hist[1][(k >> 8) & 255u];
            ++hist[2][(k >> 16) & 255u];
        }
    }

    for (unsigned p{}; p < passes; ++p)
    {
        uint32_t sum{};
        for (size_t b{}; b < 256; ++b)
        {
            uint32_t c{hist[p][b]};
            hist[p][b] = sum;
            sum += c;
        }
    }

    int* src{data};
    int* dst{scratch};
    for (unsigned p{}; p < passes; ++p)
    {
        unsigned shift{p * 8u};
        uint32_t* h{hist[p]};
        for (size_t i{}; i < len; ++i)
        {
            int x{src[i]};
            dst[h[((static_cast<uint32_t>(x) - uMin) >> shift) & 255u]++] = x;
        }
        std::swap(src, dst);
    }

    if (src != data)
    {
        std::memcpy(data, src, len * sizeof(int));
    }
}

// MinMax AdaptiveSort (AVX-512 MSD v1): vectorized min/max/order scan, vectorized reverse,
// dense counting, and MSD 8-bit partition (direct or 64-byte AVX-512 buffered) + L2-local LSB radix.
template <bool UseBufferedScatter>
static std::vector<int> MinMaxAdaptiveSortSimdImpl(const std::vector<int>& input)
{
    size_t n{input.size()};
    if (n <= 1) return input;

    const int* in{input.data()};
    int mn{in[0]};
    int mx{in[0]};
    bool asc{true};
    bool desc{true};

    size_t i{};
    if (n >= 17)
    {
        __m512i vMin{_mm512_loadu_si512(in)};
        __m512i vMax{vMin};
        __mmask16 notAscMask{};
        __mmask16 notDescMask{};

        while (i + 16 < n && (notAscMask == 0 || notDescMask == 0))
        {
            __m512i v0{_mm512_loadu_si512(in + i)};
            __m512i v1{_mm512_loadu_si512(in + i + 1)};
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
                __m512i a{_mm512_loadu_si512(in + i)};
                __m512i b{_mm512_loadu_si512(in + i + 16)};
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
                __m512i a{_mm512_loadu_si512(in + i)};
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
        int x{in[i]};
        if (x < mn) mn = x;
        if (x > mx) mx = x;
        if (i > 0)
        {
            if (in[i - 1] > x) asc = false;
            if (in[i - 1] < x) desc = false;
        }
    }

    if (asc) return input;

    if (desc)
    {
        std::vector<int> out(n);
        int* dst{out.data()};
        const __m512i revIdx{_mm512_set_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15)};
        size_t j{};
        for (; j + 16 <= n; j += 16)
        {
            __m512i v{_mm512_loadu_si512(in + n - j - 16)};
            _mm512_storeu_si512(dst + j, _mm512_permutexvar_epi32(revIdx, v));
        }
        for (; j < n; ++j) dst[j] = in[n - 1 - j];
        return out;
    }

    uint32_t uMin{static_cast<uint32_t>(mn)};
    uint32_t span{static_cast<uint32_t>(mx) - uMin};
    if (span == 0) return input;

    uint64_t range{static_cast<uint64_t>(span) + 1ULL};

    if (range <= 2ULL * n && range <= 4'000'000ULL)
    {
        std::vector<uint32_t> counts(static_cast<size_t>(range), 0);
        uint32_t* cnt{counts.data()};
        for (size_t j{}; j < n; ++j)
        {
            ++cnt[static_cast<uint32_t>(in[j]) - uMin];
        }

        std::vector<int> out(n);
        int* dst{out.data()};
        size_t pos{};
        for (size_t k{}; k < static_cast<size_t>(range); ++k)
        {
            uint32_t c{cnt[k]};
            if (c == 0) continue;
            int val{static_cast<int>(uMin + static_cast<uint32_t>(k))};
            while (c--) dst[pos++] = val;
        }
        return out;
    }

    unsigned bits{32u - static_cast<unsigned>(__builtin_clz(span))};
    unsigned topShift{bits > 8u ? bits - 8u : 0u};

    alignas(64) uint32_t hBank[4][256]{};
    size_t j{};
    for (; j + 4 <= n; j += 4)
    {
        ++hBank[0][(static_cast<uint32_t>(in[j]) - uMin) >> topShift];
        ++hBank[1][(static_cast<uint32_t>(in[j + 1]) - uMin) >> topShift];
        ++hBank[2][(static_cast<uint32_t>(in[j + 2]) - uMin) >> topShift];
        ++hBank[3][(static_cast<uint32_t>(in[j + 3]) - uMin) >> topShift];
    }
    for (; j < n; ++j)
    {
        ++hBank[0][(static_cast<uint32_t>(in[j]) - uMin) >> topShift];
    }

    alignas(64) uint32_t bounds[257]{};
    alignas(64) uint32_t writePos[256]{};
    uint32_t sum{};
    uint32_t maxBucket{};
    for (size_t b{}; b < 256; ++b)
    {
        uint32_t c{hBank[0][b] + hBank[1][b] + hBank[2][b] + hBank[3][b]};
        bounds[b] = sum;
        writePos[b] = sum;
        if (c > maxBucket) maxBucket = c;
        sum += c;
    }
    bounds[256] = sum;

    std::vector<int> out(n);
    int* dst{out.data()};

    if constexpr (UseBufferedScatter)
    {
        alignas(64) int blockBuf[256][16];
        alignas(64) uint32_t fill[256]{};

        for (size_t k{}; k < n; ++k)
        {
            int x{in[k]};
            uint32_t b{(static_cast<uint32_t>(x) - uMin) >> topShift};
            uint32_t f{fill[b]};
            blockBuf[b][f++] = x;
            if (f == 16u)
            {
                __m512i v{_mm512_load_si512(blockBuf[b])};
                _mm512_storeu_si512(dst + writePos[b], v);
                writePos[b] += 16u;
                f = 0;
            }
            fill[b] = f;
        }

        for (size_t b{}; b < 256; ++b)
        {
            uint32_t f{fill[b]};
            if (f > 0)
            {
                std::memcpy(dst + writePos[b], blockBuf[b], static_cast<size_t>(f) * sizeof(int));
            }
        }
    }
    else
    {
        for (size_t k{}; k < n; ++k)
        {
            int x{in[k]};
            uint32_t b{(static_cast<uint32_t>(x) - uMin) >> topShift};
            dst[writePos[b]++] = x;
        }
    }

    if (topShift == 0u) return out;

    std::vector<int> scratch(static_cast<size_t>(maxBucket));
    int* scratchPtr{scratch.data()};

    for (size_t b{}; b < 256; ++b)
    {
        uint32_t start{bounds[b]};
        uint32_t len{bounds[b + 1] - start};
        if (len <= 1) continue;
        LocalLsbRadix8(dst + start, static_cast<size_t>(len), uMin, topShift, scratchPtr);
    }

    return out;
}

static std::vector<int> MinMaxSimdMsd(const std::vector<int>& input)
{
    return MinMaxAdaptiveSortSimdImpl<false>(input);
}

static std::vector<int> MinMaxSimdBuf(const std::vector<int>& input)
{
    return MinMaxAdaptiveSortSimdImpl<true>(input);
}
