#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#if defined(_WIN32)
#include <intrin.h>
#define NOMINMAX
#include <windows.h>
#elif defined(__x86_64__) || defined(_M_X64)
#include <x86intrin.h>
#endif
#if defined(__linux__)
#include <sched.h>
#endif

#include "ska_sort.hpp"
#include "pdqsort.h"
#define VQSORT_ONLY_STATIC 1
#include "hwy/contrib/sort/vqsort-inl.h"

#include "mmsort/mmsort.hpp"
#include "mmsort/mmsort_scalar_v1.hpp"
#include "mmsort/mmsort_copy.hpp"

#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512DQ__)
#define MMSORT_HAS_AVX512 1
#include "x86simdsort-static-incl.h"
#include "mmsort/mmsort_avx512.hpp"
#include "mmsort/mmsort_copy_avx512.hpp"
#else
#define MMSORT_HAS_AVX512 0
#endif

extern "C" void CrumSortInt32(int* data, size_t n);

static std::vector<int> GenerateData(int n, const std::string& pattern, uint32_t seed = 42)
{
    std::vector<int> data(static_cast<size_t>(n));
    std::mt19937 rng{seed};

    if (pattern == "Random")
    {
        std::uniform_int_distribution<int> dist{0, n * 10};
        for (int i{}; i < n; ++i) data[i] = dist(rng);
    }
    else if (pattern == "Full32Bit")
    {
        std::uniform_int_distribution<int> dist{std::numeric_limits<int>::min(), std::numeric_limits<int>::max()};
        for (int i{}; i < n; ++i) data[i] = dist(rng);
    }
    else if (pattern == "Sorted")
    {
        for (int i{}; i < n; ++i) data[i] = i;
    }
    else if (pattern == "Reverse")
    {
        for (int i{}; i < n; ++i) data[i] = n - i;
    }
    else if (pattern == "NearlySorted")
    {
        for (int i{}; i < n; ++i) data[i] = i;
        std::uniform_int_distribution<int> dist{0, n - 1};
        int swaps{std::max(1, n / 20)};
        for (int i{}; i < swaps; ++i)
        {
            int a{dist(rng)};
            int b{dist(rng)};
            std::swap(data[a], data[b]);
        }
    }
    else if (pattern == "Skewed")
    {
        // 99% clustered in [1000, 1199] + 1% full 32-bit outliers
        std::uniform_int_distribution<int> cluster{1000, 1199};
        std::uniform_int_distribution<int> outlier{std::numeric_limits<int>::min(), std::numeric_limits<int>::max()};
        for (int i{}; i < n; ++i)
        {
            data[i] = (i % 100 == 0) ? outlier(rng) : cluster(rng);
        }
    }
    return data;
}

// In-place reference wrappers
static void MmSortScalarInPlace(int* data, size_t n)
{
    mmsort::sort(data, n);
}

static void VqSortInPlace(int* data, size_t n)
{
    hwy::HWY_NAMESPACE::VQSortStatic(data, n, hwy::SortAscending{});
}

#if MMSORT_HAS_AVX512
static void MmSortAvx512InPlace(int* data, size_t n)
{
    mmsort::sort_avx512(data, n);
}

static void X86SimdSortInPlace(int* data, size_t n)
{
    x86simdsortStatic::qsort(data, n);
}
#endif

static void SkaSortInPlace(int* data, size_t n)
{
    ska_sort(data, data + n);
}

static void CrumSortInPlace(int* data, size_t n)
{
    CrumSortInt32(data, n);
}

static void PdqSortInPlace(int* data, size_t n)
{
    pdqsort_branchless(data, data + n);
}

static void StdSortInPlace(int* data, size_t n)
{
    std::sort(data, data + n);
}

static std::vector<int> SkaSortCopyVec(const std::vector<int>& input)
{
    std::vector<int> a{input};
    std::vector<int> b(input.size());
    bool inB{ska_sort_copy(a.begin(), a.end(), b.begin())};
    if (inB) return b;
    return a;
}

static std::vector<int> StdSortVec(const std::vector<int>& input)
{
    std::vector<int> arr{input};
    std::sort(arr.begin(), arr.end());
    return arr;
}

static std::vector<std::vector<int>> BuildEdgeCases()
{
    std::vector<std::vector<int>> cases;
    for (int len : {0, 1, 2, 15, 16, 17, 31, 32, 33, 64, 65, 1000, 20000})
    {
        cases.push_back(GenerateData(len, "Random", 123));
        cases.push_back(GenerateData(len, "Full32Bit", 456));
        cases.push_back(GenerateData(len, "Sorted", 1));
        cases.push_back(GenerateData(len, "Reverse", 1));
    }
    cases.push_back(std::vector<int>(1000, 42));
    {
        // All-negative values (tests raw-bit order preservation without sign flip)
        std::vector<int> neg(20000);
        std::mt19937 rng{77};
        for (int& v : neg) v = -static_cast<int>(rng() % 5'000'000) - 10;
        cases.push_back(neg);
    }
    {
        std::vector<int> alt(200);
        for (size_t i{}; i < alt.size(); ++i)
            alt[i] = (i & 1) ? std::numeric_limits<int>::max() : std::numeric_limits<int>::min();
        cases.push_back(alt);
    }
    {
        std::vector<int> inv(100);
        for (int i{}; i < 100; ++i) inv[i] = i;
        std::swap(inv[15], inv[16]);
        cases.push_back(inv);
    }
    {
        // Extreme same-sign skew: 25,000 elements in [1000, 1199] + 1 INT_MAX (forces deep MSD + skew tightening)
        std::vector<int> skew(25001);
        std::mt19937 rng{99};
        for (int i{}; i < 25000; ++i) skew[i] = 1000 + static_cast<int>(rng() % 200);
        skew[25000] = std::numeric_limits<int>::max();
        cases.push_back(skew);
    }
    return cases;
}

static bool RunMultiTypeTests()
{
    std::mt19937_64 rng{2026};

    // int64_t (exercises 8-byte keys + reused MSD workspace)
    {
        std::vector<int64_t> a(50000);
        std::uniform_int_distribution<int64_t> d{std::numeric_limits<int64_t>::min(), std::numeric_limits<int64_t>::max()};
        for (auto& x : a) x = d(rng);
        std::vector<int64_t> exp{a};
        std::sort(exp.begin(), exp.end());
        mmsort::sort(a.data(), a.size());
        if (a != exp) { std::cerr << "MULTITYPE FAILED: int64_t\n"; return false; }
    }

    // uint16_t
    {
        std::vector<uint16_t> a(50000);
        for (auto& x : a) x = static_cast<uint16_t>(rng());
        std::vector<uint16_t> exp{a};
        std::sort(exp.begin(), exp.end());
        mmsort::sort(a.data(), a.size());
        if (a != exp) { std::cerr << "MULTITYPE FAILED: uint16_t\n"; return false; }
    }

    // double (including -0.0, +0.0, -inf, +inf, NaN)
    {
        std::vector<double> a(50000);
        std::uniform_real_distribution<double> d{-1e9, 1e9};
        for (auto& x : a) x = d(rng);
        a[0] = -0.0; a[1] = +0.0;
        a[2] = -std::numeric_limits<double>::infinity();
        a[3] = std::numeric_limits<double>::infinity();
        a[4] = std::numeric_limits<double>::quiet_NaN();
        a[5] = -std::numeric_limits<double>::quiet_NaN();
        std::vector<double> exp{a};
        auto cmpKey = [](double x, double y) {
            return mmsort::detail::RadixKey<double>::Encode(x) <
                   mmsort::detail::RadixKey<double>::Encode(y);
        };
        std::sort(exp.begin(), exp.end(), cmpKey);
        mmsort::sort(a.data(), a.size());
        for (size_t i{}; i < a.size(); ++i)
        {
            if (mmsort::detail::RadixKey<double>::Encode(a[i]) !=
                mmsort::detail::RadixKey<double>::Encode(exp[i]))
            {
                std::cerr << "MULTITYPE FAILED: double at " << i << "\n";
                return false;
            }
        }
    }

    // Struct projection (mmsort::sort_by)
    {
        struct Record { uint32_t id; uint64_t payload; };
        std::vector<Record> a(40000);
        for (size_t i{}; i < a.size(); ++i)
        {
            a[i] = {static_cast<uint32_t>(rng()), i * 17ULL + 3ULL};
        }
        std::vector<Record> exp{a};
        std::stable_sort(exp.begin(), exp.end(), [](const Record& x, const Record& y) { return x.id < y.id; });
        mmsort::sort_by(a.data(), a.size(), [](const Record& r) { return r.id; });
        // Verify sorted by id and exact multiset of (id, payload) preserved
        for (size_t i{1}; i < a.size(); ++i)
        {
            if (a[i - 1].id > a[i].id) { std::cerr << "MULTITYPE FAILED: Record order\n"; return false; }
        }
        auto byBoth = [](const Record& x, const Record& y) {
            return (x.id != y.id) ? (x.id < y.id) : (x.payload < y.payload);
        };
        std::sort(a.begin(), a.end(), byBoth);
        std::sort(exp.begin(), exp.end(), byBoth);
        for (size_t i{}; i < a.size(); ++i)
        {
            if (a[i].id != exp[i].id || a[i].payload != exp[i].payload)
            {
                std::cerr << "MULTITYPE FAILED: Record payload lost\n";
                return false;
            }
        }
    }
    return true;
}

struct InPlaceAlgo
{
    std::string name;
    void (*fn)(int*, size_t);
};

struct CopyAlgo
{
    std::string name;
    std::vector<int> (*fn)(const std::vector<int>&);
};

static bool RunEdgeCaseTests(const std::vector<InPlaceAlgo>& inPlaceAlgos, const std::vector<CopyAlgo>& copyAlgos)
{
    std::vector<std::vector<int>> cases{BuildEdgeCases()};
    for (size_t ci{}; ci < cases.size(); ++ci)
    {
        std::vector<int> exp{StdSortVec(cases[ci])};
        for (const auto& algo : inPlaceAlgos)
        {
            std::vector<int> got{cases[ci]};
            algo.fn(got.data(), got.size());
            if (got != exp)
            {
                std::cerr << "EDGE CASE FAILED: " << algo.name << " on case " << ci << " (len=" << cases[ci].size() << ")\n";
                return false;
            }
        }
        for (const auto& algo : copyAlgos)
        {
            std::vector<int> got{algo.fn(cases[ci])};
            if (got != exp)
            {
                std::cerr << "EDGE CASE FAILED: " << algo.name << " on case " << ci << " (len=" << cases[ci].size() << ")\n";
                return false;
            }
        }
    }
    return true;
}

static uint64_t ReadTsc()
{
#if defined(_WIN32) || defined(__x86_64__) || defined(_M_X64)
    return __rdtsc();
#else
    return 0;
#endif
}

static void PinToCore0()
{
#if defined(_WIN32)
    SetThreadAffinityMask(GetCurrentThread(), 1ULL);
#elif defined(__linux__)
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(0, &set);
    sched_setaffinity(0, sizeof(set), &set);
#endif
}

int main()
{
    // Pin to CPU 0 so heterogeneous core migration does not skew timings.
    PinToCore0();

    std::vector<InPlaceAlgo> inPlaceAlgos{
#if MMSORT_HAS_AVX512
        {"mmsort (AVX-512)", MmSortAvx512InPlace},
#endif
        {"mmsort (scalar)", MmSortScalarInPlace},
        {"mmsort (scalar v1)", MinMaxScalarInPlaceSort},
#if MMSORT_HAS_AVX512
        {"vqsort (AVX-512)", VqSortInPlace},
        {"x86-simd-sort (AVX512)", X86SimdSortInPlace},
#else
        {"vqsort (SIMD)", VqSortInPlace},
#endif
        {"ska_sort (in-place)", SkaSortInPlace},
        {"crumsort (ILP qsort)", CrumSortInPlace},
        {"pdqsort_branchless", PdqSortInPlace},
        {"std::sort (IntroSort)", StdSortInPlace},
    };

    std::vector<CopyAlgo> copyAlgos{
#if MMSORT_HAS_AVX512
        {"mmsort_copy (AVX-512)", MinMaxSimdMsd},
#endif
        {"mmsort_copy (scalar)", MinMaxAdaptiveSort},
        {"ska_sort_copy", SkaSortCopyVec},
    };

    if (!RunEdgeCaseTests(inPlaceAlgos, copyAlgos) || !RunMultiTypeTests())
    {
        return 1;
    }

    std::vector<int> sizes{100000, 200000, 500000, 1000000};
    std::vector<std::string> patterns{"Random", "Full32Bit", "Sorted", "Reverse", "NearlySorted", "Skewed"};
    std::vector<uint32_t> seeds{42, 1337, 2026, 99991, 314159};

    for (int n : sizes)
    {
        std::cout << "\n=== N = " << n << " (average of " << seeds.size() << " datasets: ms [TSC/elem]) ===\n";
        std::cout << std::left << std::setw(24) << "Algorithm"
                  << std::right << std::setw(15) << "Random"
                  << std::setw(15) << "Full32Bit"
                  << std::setw(15) << "Sorted"
                  << std::setw(15) << "Reverse"
                  << std::setw(15) << "NearlySorted"
                  << std::setw(15) << "Skewed" << "\n";
        std::cout << std::string(114, '-') << "\n";

        std::vector<std::vector<std::vector<int>>> datasets(patterns.size());
        std::vector<std::vector<std::vector<int>>> expected(patterns.size());
        for (size_t pi{}; pi < patterns.size(); ++pi)
        {
            for (uint32_t s : seeds)
            {
                datasets[pi].push_back(GenerateData(n, patterns[pi], s));
                expected[pi].push_back(StdSortVec(datasets[pi].back()));
            }
        }

        // Pre-allocated warm buffer for pure in-place timing (zero allocation/memcpy inside timer)
        std::vector<int> work(static_cast<size_t>(n));

        for (const auto& algo : inPlaceAlgos)
        {
            std::cout << std::left << std::setw(24) << algo.name;
            for (size_t pi{}; pi < patterns.size(); ++pi)
            {
                std::memcpy(work.data(), datasets[pi][0].data(), static_cast<size_t>(n) * sizeof(int));
                algo.fn(work.data(), static_cast<size_t>(n));
                if (work != expected[pi][0])
                {
                    std::cerr << "\nERROR: " << algo.name << " failed on " << patterns[pi] << " N=" << n << "\n";
                    return 1;
                }

                double sumMs{};
                uint64_t sumCyc{};
                for (size_t si{}; si < seeds.size(); ++si)
                {
                    std::memcpy(work.data(), datasets[pi][si].data(), static_cast<size_t>(n) * sizeof(int));
                    auto t0{std::chrono::steady_clock::now()};
                    uint64_t c0{ReadTsc()};
                    algo.fn(work.data(), static_cast<size_t>(n));
                    asm volatile("" : : "r"(work.data()) : "memory");
                    uint64_t c1{ReadTsc()};
                    auto t1{std::chrono::steady_clock::now()};

                    sumMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    sumCyc += (c1 - c0);
                    if (work != expected[pi][si])
                    {
                        std::cerr << "\nERROR: " << algo.name << " failed on " << patterns[pi] << " seed=" << si << " N=" << n << "\n";
                        return 1;
                    }
                }

                double avgMs{sumMs / static_cast<double>(seeds.size())};
                uint64_t avgCyc{sumCyc / (static_cast<uint64_t>(seeds.size()) * static_cast<uint64_t>(n))};

                std::ostringstream oss;
                oss << std::fixed << std::setprecision(2) << avgMs << "ms [" << avgCyc << "c]";
                std::cout << std::right << std::setw(15) << oss.str();
            }
            std::cout << "\n";
        }

        std::cout << std::string(114, '.') << "\n";

        for (const auto& algo : copyAlgos)
        {
            std::cout << std::left << std::setw(24) << algo.name;
            for (size_t pi{}; pi < patterns.size(); ++pi)
            {
                std::vector<int> check{algo.fn(datasets[pi][0])};
                if (check != expected[pi][0])
                {
                    std::cerr << "\nERROR: " << algo.name << " failed on " << patterns[pi] << " N=" << n << "\n";
                    return 1;
                }

                double sumMs{};
                uint64_t sumCyc{};
                for (size_t si{}; si < seeds.size(); ++si)
                {
                    auto t0{std::chrono::steady_clock::now()};
                    uint64_t c0{ReadTsc()};
                    std::vector<int> res{algo.fn(datasets[pi][si])};
                    asm volatile("" : : "r"(res.data()), "r"(res.size()) : "memory");
                    uint64_t c1{ReadTsc()};
                    auto t1{std::chrono::steady_clock::now()};

                    sumMs += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    sumCyc += (c1 - c0);
                    if (res != expected[pi][si])
                    {
                        std::cerr << "\nERROR: " << algo.name << " failed on " << patterns[pi] << " seed=" << si << " N=" << n << "\n";
                        return 1;
                    }
                }

                double avgMs{sumMs / static_cast<double>(seeds.size())};
                uint64_t avgCyc{sumCyc / (static_cast<uint64_t>(seeds.size()) * static_cast<uint64_t>(n))};

                std::ostringstream oss;
                oss << std::fixed << std::setprecision(2) << avgMs << "ms [" << avgCyc << "c]";
                std::cout << std::right << std::setw(15) << oss.str();
            }
            std::cout << "\n";
        }
    }

    return 0;
}
