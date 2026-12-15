#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

// MinMax AdaptiveSort (Scalar v1): uses min & max to detect order, counting-sort dense ranges,
// or range-normalized radix sort (11-bit for N < 500K, 8-bit for N >= 500K).
static std::vector<int> MinMaxAdaptiveSort(const std::vector<int>& input)
{
    size_t n{input.size()};
    if (n <= 1) return input;

    const int* in{input.data()};
    int mn{in[0]};
    int mx{in[0]};
    unsigned ascending{1};
    unsigned descending{1};

    for (size_t i{1}; i < n; ++i)
    {
        int x{in[i]};
        if (x < mn) mn = x;
        if (x > mx) mx = x;
        ascending &= static_cast<unsigned>(in[i - 1] <= x);
        descending &= static_cast<unsigned>(in[i - 1] >= x);
    }

    if (ascending) return input;

    if (descending)
    {
        std::vector<int> out(n);
        for (size_t i{}; i < n; ++i) out[i] = in[n - 1 - i];
        return out;
    }

    uint32_t uMin{static_cast<uint32_t>(mn)};
    uint32_t span{static_cast<uint32_t>(mx) - uMin};
    uint64_t range{static_cast<uint64_t>(span) + 1ULL};

    // Dense range: direct counting sort around min..max
    if (range <= 2ULL * n && range <= 4'000'000ULL)
    {
        std::vector<uint32_t> counts(static_cast<size_t>(range), 0);
        uint32_t* cnt{counts.data()};
        for (size_t i{}; i < n; ++i)
        {
            ++cnt[static_cast<uint32_t>(in[i]) - uMin];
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

    unsigned bits{span == 0 ? 0u : 32u - static_cast<unsigned>(__builtin_clz(span))};

    auto prefixSum = [](uint32_t* h, size_t len)
    {
        uint32_t sum{};
        for (size_t b{}; b < len; ++b)
        {
            uint32_t c{h[b]};
            h[b] = sum;
            sum += c;
        }
    };

    // Large N: 8-bit (256-bucket) radix stays inside L2 TLB (256 active pages vs 2048)
    if (n >= 500'000)
    {
        unsigned passes{(bits + 7u) / 8u};
        alignas(64) uint32_t hist[4][256]{};

        if (passes <= 3)
        {
            for (size_t i{}; i < n; ++i)
            {
                uint32_t k{static_cast<uint32_t>(in[i]) - uMin};
                ++hist[0][k & 255u];
                ++hist[1][(k >> 8) & 255u];
                ++hist[2][(k >> 16) & 255u];
            }
        }
        else
        {
            for (size_t i{}; i < n; ++i)
            {
                uint32_t k{static_cast<uint32_t>(in[i]) - uMin};
                ++hist[0][k & 255u];
                ++hist[1][(k >> 8) & 255u];
                ++hist[2][(k >> 16) & 255u];
                ++hist[3][k >> 24];
            }
        }

        for (unsigned p{}; p < passes; ++p) prefixSum(hist[p], 256);

        std::vector<int> bufA(n);
        {
            int* dst{bufA.data()};
            uint32_t* h{hist[0]};
            for (size_t i{}; i < n; ++i)
            {
                int x{in[i]};
                dst[h[(static_cast<uint32_t>(x) - uMin) & 255u]++] = x;
            }
        }
        if (passes == 1) return bufA;

        std::vector<int> bufB(n);
        const int* src{bufA.data()};
        int* dst{bufB.data()};
        bool inB{true};

        for (unsigned p{1}; p < passes; ++p)
        {
            unsigned shift{p * 8u};
            uint32_t* h{hist[p]};
            for (size_t i{}; i < n; ++i)
            {
                int x{src[i]};
                dst[h[((static_cast<uint32_t>(x) - uMin) >> shift) & 255u]++] = x;
            }
            if (p + 1 < passes)
            {
                inB = !inB;
                src = inB ? bufA.data() : bufB.data();
                dst = inB ? bufB.data() : bufA.data();
            }
        }
        if (inB) return bufB;
        return bufA;
    }

    // Medium/Small N: 11-bit radix (2 passes for <=22 bits, 3 passes for full 32 bits)
    unsigned passes{(bits + 10u) / 11u};

    alignas(64) uint32_t hist0[2048]{};
    alignas(64) uint32_t hist1[2048]{};
    alignas(64) uint32_t hist2[1024]{};

    if (passes == 1)
    {
        for (size_t i{}; i < n; ++i)
        {
            uint32_t k{static_cast<uint32_t>(in[i]) - uMin};
            ++hist0[k & 2047u];
        }
    }
    else if (passes == 2)
    {
        for (size_t i{}; i < n; ++i)
        {
            uint32_t k{static_cast<uint32_t>(in[i]) - uMin};
            ++hist0[k & 2047u];
            ++hist1[(k >> 11) & 2047u];
        }
    }
    else
    {
        for (size_t i{}; i < n; ++i)
        {
            uint32_t k{static_cast<uint32_t>(in[i]) - uMin};
            ++hist0[k & 2047u];
            ++hist1[(k >> 11) & 2047u];
            ++hist2[k >> 22];
        }
    }

    prefixSum(hist0, 2048);
    if (passes >= 2) prefixSum(hist1, 2048);
    if (passes >= 3) prefixSum(hist2, 1024);

    // Pass 0 reads directly from input into bufA (saves a full copy!)
    std::vector<int> bufA(n);
    {
        int* dst{bufA.data()};
        for (size_t i{}; i < n; ++i)
        {
            int x{in[i]};
            uint32_t b{(static_cast<uint32_t>(x) - uMin) & 2047u};
            dst[hist0[b]++] = x;
        }
    }
    if (passes == 1) return bufA;

    // Pass 1: bufA -> bufB
    std::vector<int> bufB(n);
    {
        const int* src{bufA.data()};
        int* dst{bufB.data()};
        for (size_t i{}; i < n; ++i)
        {
            int x{src[i]};
            uint32_t b{((static_cast<uint32_t>(x) - uMin) >> 11) & 2047u};
            dst[hist1[b]++] = x;
        }
    }
    if (passes == 2) return bufB;

    // Pass 2: bufB -> bufA
    {
        const int* src{bufB.data()};
        int* dst{bufA.data()};
        for (size_t i{}; i < n; ++i)
        {
            int x{src[i]};
            uint32_t b{(static_cast<uint32_t>(x) - uMin) >> 22};
            dst[hist2[b]++] = x;
        }
    }
    return bufA;
}
