#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace minmax_scalar_inplace_detail
{

static inline void InsertionSort(int* arr, size_t len)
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

static inline void PrefixSum256(uint32_t* h)
{
    uint32_t sum{};
    for (size_t b{}; b < 256; ++b)
    {
        uint32_t c{h[b]};
        h[b] = sum;
        sum += c;
    }
}

template <unsigned Shift, uint32_t XorMask = 0u>
static inline uint32_t ExtractByte(int x)
{
    return ((static_cast<uint32_t>(x) >> Shift) ^ XorMask) & 255u;
}

template <unsigned Shift, uint32_t XorMask = 0u>
static inline void ScatterByte(const int* __restrict src, int* __restrict dst, size_t len, uint32_t* __restrict h)
{
    for (size_t i{}; i < len; ++i)
    {
        int x{src[i]};
        dst[h[ExtractByte<Shift, XorMask>(x)]++] = x;
    }
}

// L1/L2-resident raw-byte LSB radix sort using a fixed O(1) caller-provided scratch buffer.
static void LocalLsbRaw(int* __restrict data, size_t len, unsigned remBits, int* __restrict scratch)
{
    if (len <= 32)
    {
        InsertionSort(data, len);
        return;
    }
    if (remBits == 0u) return;

    unsigned passes{(remBits + 7u) / 8u};
    alignas(64) uint32_t h[4][256]{};

    for (size_t i{}; i < len; ++i)
    {
        uint32_t k{static_cast<uint32_t>(data[i])};
        ++h[0][k & 255u];
        if (passes >= 2u) ++h[1][(k >> 8) & 255u];
        if (passes >= 3u) ++h[2][(k >> 16) & 255u];
        if (passes == 4u) ++h[3][(k >> 24) ^ 0x80u];
    }

    for (unsigned p{}; p < passes; ++p) PrefixSum256(h[p]);

    ScatterByte<0>(data, scratch, len, h[0]);
    if (passes == 1u)
    {
        std::memcpy(data, scratch, len * sizeof(int));
        return;
    }

    ScatterByte<8>(scratch, data, len, h[1]);
    if (passes == 2u) return;

    ScatterByte<16>(data, scratch, len, h[2]);
    if (passes == 3u)
    {
        std::memcpy(data, scratch, len * sizeof(int));
        return;
    }

    ScatterByte<24, 0x80u>(scratch, data, len, h[3]);
}

static void CountingSortLow8(int* __restrict data, size_t len)
{
    uint32_t base{static_cast<uint32_t>(data[0]) & ~255u};
    alignas(64) uint32_t cnt[256]{};
    for (size_t i{}; i < len; ++i)
    {
        ++cnt[static_cast<uint32_t>(data[i]) & 255u];
    }
    size_t pos{};
    for (uint32_t k{}; k < 256u; ++k)
    {
        uint32_t c{cnt[k]};
        if (c == 0) continue;
        int val{static_cast<int>(base | k)};
        while (c--) data[pos++] = val;
    }
}

static constexpr size_t kLocalScratchCap{16384};

// Pure scalar O(1)-space in-place 64-byte block-buffered 8-bit MSD partition + L1-local LSB sort.
static void MsdInPlace(int* __restrict data, size_t n, unsigned activeBits, int* __restrict localScratch)
{
    if (n <= kLocalScratchCap)
    {
        LocalLsbRaw(data, n, activeBits, localScratch);
        return;
    }
    if (activeBits <= 8u)
    {
        CountingSortLow8(data, n);
        return;
    }

    unsigned shift{activeBits - 8u};
    uint32_t xorMask{activeBits == 32u ? 0x80u : 0u};

    alignas(64) uint32_t hBank[4][256]{};
    size_t i{};
    for (; i + 4 <= n; i += 4)
    {
        ++hBank[0][((static_cast<uint32_t>(data[i]) >> shift) ^ xorMask) & 255u];
        ++hBank[1][((static_cast<uint32_t>(data[i + 1]) >> shift) ^ xorMask) & 255u];
        ++hBank[2][((static_cast<uint32_t>(data[i + 2]) >> shift) ^ xorMask) & 255u];
        ++hBank[3][((static_cast<uint32_t>(data[i + 3]) >> shift) ^ xorMask) & 255u];
    }
    for (; i < n; ++i)
    {
        ++hBank[0][((static_cast<uint32_t>(data[i]) >> shift) ^ xorMask) & 255u];
    }

    alignas(64) uint32_t bStart[256];
    alignas(64) uint32_t bEnd[256];
    alignas(64) uint32_t writePos[256];
    alignas(64) uint32_t readPos[256];
    uint32_t sum{};
    for (size_t b{}; b < 256; ++b)
    {
        uint32_t c{hBank[0][b] + hBank[1][b] + hBank[2][b] + hBank[3][b]};
        bStart[b] = sum;
        writePos[b] = sum;
        readPos[b] = sum;
        sum += c;
        bEnd[b] = sum;
    }

    alignas(64) int buf[256][16];
    alignas(64) uint32_t bufLen[256]{};
    alignas(64) int pending[4096];
    uint32_t pLen{};

    auto classify = [&](int x) __attribute__((always_inline))
    {
        uint32_t b{((static_cast<uint32_t>(x) >> shift) ^ xorMask) & 255u};
        uint32_t f{bufLen[b]};
        buf[b][f++] = x;
        if (__builtin_expect(f == 16u, 0))
        {
            uint32_t wp{writePos[b]};
            uint32_t rp{readPos[b]};
            uint32_t nextWp{wp + 16u};
            if (rp < nextWp)
            {
                uint32_t k{nextWp - rp};
                std::memcpy(pending + pLen, data + rp, static_cast<size_t>(k) * sizeof(int));
                pLen += k;
                readPos[b] = nextWp;
            }
            std::memcpy(data + wp, buf[b], 16 * sizeof(int));
            writePos[b] = nextWp;
            f = 0;
        }
        bufLen[b] = f;
    };

    for (size_t b{}; b < 256; ++b)
    {
        while (readPos[b] < bEnd[b])
        {
            uint32_t rp{readPos[b]};
            uint32_t avail{bEnd[b] - rp};
            uint32_t take{avail >= 16u ? 16u : avail};
            std::memcpy(pending + pLen, data + rp, static_cast<size_t>(take) * sizeof(int));
            pLen += take;
            readPos[b] = rp + take;

            while (pLen > 0)
            {
                classify(pending[--pLen]);
            }
        }
    }

    for (size_t b{}; b < 256; ++b)
    {
        uint32_t f{bufLen[b]};
        if (f > 0)
        {
            std::memcpy(data + writePos[b], buf[b], static_cast<size_t>(f) * sizeof(int));
        }
    }

    unsigned remBits{shift};
    if (remBits == 0u) return;

    for (size_t b{}; b < 256; ++b)
    {
        uint32_t start{bStart[b]};
        uint32_t len{bEnd[b] - start};
        if (len <= 1) continue;
        if (len <= kLocalScratchCap)
        {
            LocalLsbRaw(data + start, static_cast<size_t>(len), remBits, localScratch);
        }
        else
        {
            MsdInPlace(data + start, static_cast<size_t>(len), remBits, localScratch);
        }
    }
}

struct MinMaxScanResult
{
    int mn;
    int mx;
    bool asc;
    bool desc;
};

static MinMaxScanResult ScanMinMaxOrderScalar(const int* __restrict data, size_t n)
{
    int mn{data[0]};
    int mx{data[0]};
    unsigned asc{1};
    unsigned desc{1};

    for (size_t i{1}; i < n; ++i)
    {
        int x{data[i]};
        if (x < mn) mn = x;
        if (x > mx) mx = x;
        asc &= static_cast<unsigned>(data[i - 1] <= x);
        desc &= static_cast<unsigned>(data[i - 1] >= x);
    }

    return {mn, mx, asc != 0u, desc != 0u};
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

} // namespace minmax_scalar_inplace_detail

// MinMax Scalar In-Place Sort: pure scalar (no SIMD intrinsics), O(1) fixed stack RAM, zero O(n) copy.
static void MinMaxScalarInPlaceSort(int* __restrict data, size_t n)
{
    using namespace minmax_scalar_inplace_detail;

    if (n <= 1) return;
    if (n <= 32)
    {
        InsertionSort(data, n);
        return;
    }

    MinMaxScanResult scan{ScanMinMaxOrderScalar(data, n)};
    if (scan.asc || scan.mn == scan.mx) return;

    if (scan.desc)
    {
        std::reverse(data, data + n);
        return;
    }

    uint32_t uxMin{static_cast<uint32_t>(scan.mn) ^ 0x80000000u};
    uint32_t uxMax{static_cast<uint32_t>(scan.mx) ^ 0x80000000u};
    uint32_t span{uxMax - uxMin};

    if (span <= 4095u)
    {
        CountingSortSmallRange(data, n, static_cast<uint32_t>(scan.mn), span);
        return;
    }

    unsigned activeBits{32u - static_cast<unsigned>(__builtin_clz(uxMin ^ uxMax))};
    alignas(64) int localScratch[kLocalScratchCap];
    MsdInPlace(data, n, activeBits, localScratch);
}
