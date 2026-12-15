#pragma once

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <type_traits>

namespace mmsort
{
namespace detail
{

// Order-preserving unsigned radix key trait for signed/unsigned integers and IEEE-754 float/double.
// Note: for float/double, orders -NaN < -inf < -finite < -0.0 < +0.0 < +finite < +inf < +NaN.
template <typename T, typename Enable = void>
struct RadixKey;

template <typename T>
struct RadixKey<T, std::enable_if_t<std::is_integral_v<T> && !std::is_same_v<T, bool>>>
{
    using Key = std::make_unsigned_t<T>;
    static constexpr Key kSignBit{Key{1} << (std::numeric_limits<Key>::digits - 1)};

    static constexpr Key Encode(T x) noexcept
    {
        if constexpr (std::is_signed_v<T>)
            return static_cast<Key>(static_cast<Key>(x) ^ kSignBit);
        else
            return x;
    }

    static constexpr T Decode(Key k) noexcept
    {
        if constexpr (std::is_signed_v<T>)
            return static_cast<T>(static_cast<Key>(k ^ kSignBit));
        else
            return k;
    }
};

template <typename T>
struct RadixKey<T, std::enable_if_t<std::is_same_v<T, float> || std::is_same_v<T, double>>>
{
    using Key = std::conditional_t<std::is_same_v<T, float>, uint32_t, uint64_t>;
    static_assert(sizeof(T) == sizeof(Key));
    static_assert(std::numeric_limits<T>::is_iec559);
    static constexpr Key kSignBit{Key{1} << (std::numeric_limits<Key>::digits - 1)};

    static Key Encode(T x) noexcept
    {
        Key bits{};
        std::memcpy(&bits, &x, sizeof(bits));
        return (bits & kSignBit) ? static_cast<Key>(~bits) : static_cast<Key>(bits ^ kSignBit);
    }

    static T Decode(Key k) noexcept
    {
        Key bits{(k & kSignBit) ? static_cast<Key>(k ^ kSignBit) : static_cast<Key>(~k)};
        T out{};
        std::memcpy(&out, &bits, sizeof(out));
        return out;
    }
};

struct IdentityKey
{
    template <typename T>
    constexpr T operator()(const T& x) const noexcept { return x; }
};

template <typename Key>
static constexpr unsigned BitWidth(Key x) noexcept
{
    unsigned bits{};
    while (x != 0)
    {
        x = static_cast<Key>(x >> 1);
        ++bits;
    }
    return bits;
}

template <typename T, typename KeyFn>
using EncodedKeyT = typename RadixKey<std::decay_t<decltype(std::declval<KeyFn>()(std::declval<const T&>()))>>::Key;

template <typename T, typename KeyFn>
static inline EncodedKeyT<T, KeyFn> EncodeElem(const T& x, KeyFn keyFn) noexcept
{
    using RawKey = std::decay_t<decltype(keyFn(x))>;
    return RadixKey<RawKey>::Encode(keyFn(x));
}

template <typename T, typename KeyFn>
static inline void InsertionSort(T* arr, size_t len, KeyFn keyFn)
{
    for (size_t i{1}; i < len; ++i)
    {
        T x{arr[i]};
        auto kx{EncodeElem(x, keyFn)};
        size_t j{i};
        while (j > 0 && EncodeElem(arr[j - 1], keyFn) > kx)
        {
            arr[j] = arr[j - 1];
            --j;
        }
        arr[j] = x;
    }
}

template <typename Counter, size_t Bins>
static inline void PrefixSum(Counter (&h)[Bins]) noexcept
{
    size_t sum{};
    for (size_t b{}; b < Bins; ++b)
    {
        size_t c{static_cast<size_t>(h[b])};
        h[b] = static_cast<Counter>(sum);
        sum += c;
    }
}

template <typename T, typename KeyFn, typename Counter>
static inline void ScatterByte(const T* __restrict src, T* __restrict dst, size_t len, unsigned shift, Counter* __restrict h, KeyFn keyFn)
{
    for (size_t i{}; i < len; ++i)
    {
        T x{src[i]};
        size_t b{static_cast<size_t>((EncodeElem(x, keyFn) >> shift) & 255u)};
        dst[h[b]++] = x;
    }
}

// L1/L2-resident 8-bit LSB radix sort using a fixed O(1) caller-provided scratch buffer.
template <typename T, typename KeyFn>
static void LocalLsb(T* __restrict data, size_t len, unsigned remBits, T* __restrict scratch, KeyFn keyFn)
{
    if (len <= 32)
    {
        InsertionSort(data, len, keyFn);
        return;
    }
    if (remBits == 0u) return;

    using Key = EncodedKeyT<T, KeyFn>;
    constexpr unsigned kMaxPasses{sizeof(Key)};
    unsigned passes{(remBits + 7u) / 8u};
    alignas(64) uint32_t h[kMaxPasses][256]{};

    if (passes == 1u)
    {
        for (size_t i{}; i < len; ++i)
            ++h[0][static_cast<size_t>(EncodeElem(data[i], keyFn) & 255u)];
    }
    else if (passes == 2u)
    {
        if constexpr (kMaxPasses >= 2u)
        {
            for (size_t i{}; i < len; ++i)
            {
                Key k{EncodeElem(data[i], keyFn)};
                ++h[0][static_cast<size_t>(k & 255u)];
                ++h[1][static_cast<size_t>((k >> 8) & 255u)];
            }
        }
    }
    else if (passes == 3u)
    {
        if constexpr (kMaxPasses >= 3u)
        {
            for (size_t i{}; i < len; ++i)
            {
                Key k{EncodeElem(data[i], keyFn)};
                ++h[0][static_cast<size_t>(k & 255u)];
                ++h[1][static_cast<size_t>((k >> 8) & 255u)];
                ++h[2][static_cast<size_t>((k >> 16) & 255u)];
            }
        }
    }
    else
    {
        for (size_t i{}; i < len; ++i)
        {
            Key k{EncodeElem(data[i], keyFn)};
            for (unsigned p{}; p < passes; ++p)
                ++h[p][static_cast<size_t>((k >> (p * 8u)) & 255u)];
        }
    }

    for (unsigned p{}; p < passes; ++p) PrefixSum(h[p]);

    T* src{data};
    T* dst{scratch};
    for (unsigned p{}; p < passes; ++p)
    {
        ScatterByte(src, dst, len, p * 8u, h[p], keyFn);
        std::swap(src, dst);
    }

    if (src != data)
    {
        std::memcpy(data, src, len * sizeof(T));
    }
}

template <typename T>
static void CountingSortSmallRange(T* __restrict data, size_t n, typename RadixKey<T>::Key minKey, uint32_t span)
{
    using Key = typename RadixKey<T>::Key;
    alignas(64) size_t cnt[4096]{};
    for (size_t i{}; i < n; ++i)
    {
        ++cnt[static_cast<size_t>(RadixKey<T>::Encode(data[i]) - minKey)];
    }

    size_t pos{};
    for (uint32_t k{}; k <= span; ++k)
    {
        size_t c{cnt[k]};
        if (c == 0) continue;
        T val{RadixKey<T>::Decode(static_cast<Key>(minKey + static_cast<Key>(k)))};
        while (c--) data[pos++] = val;
    }
}

template <typename T>
static void CountingSortLow8(T* __restrict data, size_t n)
{
    using Key = typename RadixKey<T>::Key;
    Key base{static_cast<Key>(RadixKey<T>::Encode(data[0]) & ~Key{255})};
    alignas(64) size_t cnt[256]{};
    for (size_t i{}; i < n; ++i)
    {
        ++cnt[static_cast<size_t>(RadixKey<T>::Encode(data[i]) & Key{255})];
    }

    size_t pos{};
    for (uint32_t k{}; k < 256u; ++k)
    {
        size_t c{cnt[k]};
        if (c == 0) continue;
        T val{RadixKey<T>::Decode(static_cast<Key>(base | static_cast<Key>(k)))};
        while (c--) data[pos++] = val;
    }
}

template <typename Key>
struct MinMaxScanResult
{
    Key mn;
    Key mx;
    bool asc;
    bool desc;
};

// Prefix-gated MinMax scan: checks order on first 64 elements, then runs a fixed-trip loop.
template <typename T, typename KeyFn>
static MinMaxScanResult<EncodedKeyT<T, KeyFn>> ScanMinMaxOrderScalar(const T* __restrict data, size_t n, KeyFn keyFn)
{
    using Key = EncodedKeyT<T, KeyFn>;
    Key mn{EncodeElem(data[0], keyFn)};
    Key mx{mn};
    unsigned asc{1};
    unsigned desc{1};

    size_t probe{n < 64 ? n : 64};
    for (size_t i{1}; i < probe; ++i)
    {
        Key prev{EncodeElem(data[i - 1], keyFn)};
        Key k{EncodeElem(data[i], keyFn)};
        if (k < mn) mn = k;
        if (k > mx) mx = k;
        asc &= static_cast<unsigned>(prev <= k);
        desc &= static_cast<unsigned>(prev >= k);
    }

    if (asc | desc)
    {
        for (size_t i{probe}; i < n; ++i)
        {
            Key prev{EncodeElem(data[i - 1], keyFn)};
            Key k{EncodeElem(data[i], keyFn)};
            if (k < mn) mn = k;
            if (k > mx) mx = k;
            asc &= static_cast<unsigned>(prev <= k);
            desc &= static_cast<unsigned>(prev >= k);
        }
    }
    else
    {
        for (size_t i{probe}; i < n; ++i)
        {
            Key k{EncodeElem(data[i], keyFn)};
            if (k < mn) mn = k;
            if (k > mx) mx = k;
        }
    }

    return {mn, mx, asc != 0u, desc != 0u};
}

template <typename T, typename KeyFn>
static void ScanMinMaxOnly(const T* __restrict data, size_t n, KeyFn keyFn, EncodedKeyT<T, KeyFn>& outMn, EncodedKeyT<T, KeyFn>& outMx)
{
    using Key = EncodedKeyT<T, KeyFn>;
    Key mn{EncodeElem(data[0], keyFn)};
    Key mx{mn};
    for (size_t i{1}; i < n; ++i)
    {
        Key k{EncodeElem(data[i], keyFn)};
        if (k < mn) mn = k;
        if (k > mx) mx = k;
    }
    outMn = mn;
    outMx = mx;
}

template <typename T>
static bool LooksMostlyAtHome(const T* data, size_t n, typename RadixKey<T>::Key minKey)
{
    constexpr size_t kSamples{64};
    size_t step{n / kSamples};
    if (step == 0) step = 1;
    size_t atHome{};
    size_t total{};
    for (size_t idx{}; idx < n && total < kSamples; idx += step, ++total)
    {
        if (static_cast<size_t>(RadixKey<T>::Encode(data[idx]) - minKey) == idx) ++atHome;
    }
    return atHome * 4 >= total * 3;
}

// Duplicate-safe cycle repair for dense near-permutations (span + 1 == n).
template <typename T>
static bool TryDensePermutationRepair(T* data, size_t n, typename RadixKey<T>::Key minKey)
{
    if (!LooksMostlyAtHome(data, n, minKey)) return false;

    size_t budget{n / 8 + 64};
    for (size_t i{}; i < n; ++i)
    {
        for (;;)
        {
            T x{data[i]};
            size_t dst{static_cast<size_t>(RadixKey<T>::Encode(x) - minKey)};
            if (dst == i) break;
            if (budget == 0 || data[dst] == x) return false;
            --budget;
            std::swap(data[i], data[dst]);
        }
    }
    return true;
}

// Single reusable O(1) workspace shared across all MSD recursion levels.
template <typename T>
struct MsdWorkspace
{
    static constexpr size_t kBuckets{256};
    static constexpr size_t kBlock{sizeof(T) >= 64 ? 1 : (64 / sizeof(T))};
    static constexpr size_t kLocalCap{(65536 / sizeof(T)) < 64 ? 64 : ((65536 / sizeof(T)) > 65535 ? 65535 : (65536 / sizeof(T)))};

    alignas(64) T localScratch[kLocalCap];
    alignas(64) T buf[kBuckets][kBlock];
    // Provably bounded: P + F <= 256 * (kBlock - 1) + kBlock <= 256 * kBlock.
    alignas(64) T pending[kBuckets * kBlock];
};

// Pure scalar O(1)-space in-place block-buffered 8-bit MSD partition + L1-local LSB sort.
template <typename T, typename KeyFn>
static void MsdInPlace(T* __restrict data, size_t n, unsigned activeBits, MsdWorkspace<T>& ws, KeyFn keyFn)
{
    constexpr bool kCanReconstruct{std::is_same_v<KeyFn, IdentityKey>};

    if (n <= MsdWorkspace<T>::kLocalCap)
    {
        LocalLsb(data, n, activeBits, ws.localScratch, keyFn);
        return;
    }
    if (activeBits <= 8u)
    {
        if constexpr (kCanReconstruct)
        {
            CountingSortLow8(data, n);
            return;
        }
    }

    unsigned shift{activeBits > 8u ? (activeBits - 8u) : 0u};

    alignas(64) size_t hBank[4][256]{};
    size_t i{};
    for (; i + 4 <= n; i += 4)
    {
        ++hBank[0][static_cast<size_t>((EncodeElem(data[i], keyFn) >> shift) & 255u)];
        ++hBank[1][static_cast<size_t>((EncodeElem(data[i + 1], keyFn) >> shift) & 255u)];
        ++hBank[2][static_cast<size_t>((EncodeElem(data[i + 2], keyFn) >> shift) & 255u)];
        ++hBank[3][static_cast<size_t>((EncodeElem(data[i + 3], keyFn) >> shift) & 255u)];
    }
    for (; i < n; ++i)
    {
        ++hBank[0][static_cast<size_t>((EncodeElem(data[i], keyFn) >> shift) & 255u)];
    }

    alignas(64) size_t bStart[256];
    alignas(64) size_t bEnd[256];
    alignas(64) size_t writePos[256];
    alignas(64) size_t readPos[256];
    size_t sum{};
    size_t nonEmpty{};
    for (size_t b{}; b < 256; ++b)
    {
        size_t c{hBank[0][b] + hBank[1][b] + hBank[2][b] + hBank[3][b]};
        if (c > 0) ++nonEmpty;
        bStart[b] = sum;
        writePos[b] = sum;
        readPos[b] = sum;
        sum += c;
        bEnd[b] = sum;
    }

    // Skip redundant partition when all elements fall into a single bucket.
    if (nonEmpty <= 1)
    {
        if (shift > 0u) MsdInPlace(data, n, shift, ws, keyFn);
        return;
    }

    constexpr size_t kBlock{MsdWorkspace<T>::kBlock};
    alignas(64) uint32_t bufLen[256]{};
    size_t pLen{};

    auto classify = [&](const T& x) __attribute__((always_inline))
    {
        size_t b{static_cast<size_t>((EncodeElem(x, keyFn) >> shift) & 255u)};
        uint32_t f{bufLen[b]};
        ws.buf[b][f++] = x;
        if (__builtin_expect(f == kBlock, 0))
        {
            size_t wp{writePos[b]};
            size_t rp{readPos[b]};
            size_t nextWp{wp + kBlock};
            if (rp < nextWp)
            {
                size_t k{nextWp - rp};
                assert(pLen + k <= MsdWorkspace<T>::kBuckets * kBlock);
                std::memcpy(ws.pending + pLen, data + rp, k * sizeof(T));
                pLen += k;
                readPos[b] = nextWp;
            }
            std::memcpy(data + wp, ws.buf[b], kBlock * sizeof(T));
            writePos[b] = nextWp;
            f = 0;
        }
        bufLen[b] = f;
    };

    for (size_t b{}; b < 256; ++b)
    {
        while (readPos[b] < bEnd[b])
        {
            size_t rp{readPos[b]};
            size_t avail{bEnd[b] - rp};
            size_t take{avail >= kBlock ? kBlock : avail};
            assert(pLen + take <= MsdWorkspace<T>::kBuckets * kBlock);
            std::memcpy(ws.pending + pLen, data + rp, take * sizeof(T));
            pLen += take;
            readPos[b] = rp + take;

            while (pLen > 0)
            {
                classify(ws.pending[--pLen]);
            }
        }
    }

    for (size_t b{}; b < 256; ++b)
    {
        uint32_t f{bufLen[b]};
        if (f > 0)
        {
            std::memcpy(data + writePos[b], ws.buf[b], static_cast<size_t>(f) * sizeof(T));
        }
    }

    if (shift == 0u) return;

    for (size_t b{}; b < 256; ++b)
    {
        size_t start{bStart[b]};
        size_t len{bEnd[b] - start};
        if (len <= 1) continue;

        unsigned childBits{shift};
        if (len <= MsdWorkspace<T>::kLocalCap)
        {
            LocalLsb(data + start, len, childBits, ws.localScratch, keyFn);
            continue;
        }

        // Skew tightening: if one bucket holds > 7/8 of parent, rescan its true range.
        if (len > n - (n >> 3))
        {
            using Key = EncodedKeyT<T, KeyFn>;
            Key cMn{};
            Key cMx{};
            ScanMinMaxOnly(data + start, len, keyFn, cMn, cMx);
            if (cMn == cMx) continue;
            Key cSpan{static_cast<Key>(cMx - cMn)};
            if constexpr (kCanReconstruct)
            {
                if (cSpan <= 4095u)
                {
                    CountingSortSmallRange(data + start, len, cMn, static_cast<uint32_t>(cSpan));
                    continue;
                }
            }
            childBits = BitWidth(static_cast<Key>(cMn ^ cMx));
        }

        MsdInPlace(data + start, len, childBits, ws, keyFn);
    }
}

} // namespace detail

// General-purpose scalar in-place sort by key projection (structs/records with integer or float/double keys).
template <typename T, typename KeyFn>
inline void sort_by(T* __restrict data, size_t n, KeyFn keyFn)
{
    static_assert(std::is_trivially_copyable_v<T>, "mmsort::sort_by requires trivially copyable T");
    using namespace detail;
    using Key = EncodedKeyT<T, KeyFn>;
    constexpr bool kCanReconstruct{std::is_same_v<KeyFn, IdentityKey>};

    if (n <= 1) return;
    if (n <= 32)
    {
        InsertionSort(data, n, keyFn);
        return;
    }

    auto scan{ScanMinMaxOrderScalar(data, n, keyFn)};
    if (scan.asc || scan.mn == scan.mx) return;

    if (scan.desc)
    {
        std::reverse(data, data + n);
        return;
    }

    Key span{static_cast<Key>(scan.mx - scan.mn)};

    if constexpr (kCanReconstruct)
    {
        if (span <= 4095u)
        {
            CountingSortSmallRange(data, n, scan.mn, static_cast<uint32_t>(span));
            return;
        }
        if constexpr (std::is_integral_v<T>)
        {
            if (static_cast<uint64_t>(span) + 1ULL == n)
            {
                if (TryDensePermutationRepair(data, n, scan.mn)) return;
            }
        }
    }

    unsigned activeBits{BitWidth(static_cast<Key>(scan.mn ^ scan.mx))};
    MsdWorkspace<T> ws;
    MsdInPlace(data, n, activeBits, ws, keyFn);
}

// General-purpose scalar in-place sort for all signed/unsigned integers (8..64 bit) and IEEE-754 float/double.
template <typename T>
inline void sort(T* __restrict data, size_t n)
{
    sort_by(data, n, detail::IdentityKey{});
}

} // namespace mmsort
