cmake_minimum_required(VERSION 3.16)
project(mmsort LANGUAGES C CXX)

add_library(mmsort INTERFACE)
target_include_directories(mmsort INTERFACE "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_features(mmsort INTERFACE cxx_std_17)

option(MMSORT_BUILD_BENCHMARKS "Build mmsort benchmark suite" ON)

if(MMSORT_BUILD_BENCHMARKS AND EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/third_party/highway")
    set(TP "${CMAKE_CURRENT_SOURCE_DIR}/benchmarks/third_party")
    set(HWY "${TP}/highway/hwy")

    add_executable(mmsort_bench
        benchmarks/bench.cpp
        benchmarks/crum_wrap.c
        "${HWY}/contrib/sort/vqsort.cc"
        "${HWY}/contrib/sort/vqsort_have.cc"
        "${HWY}/aligned_allocator.cc"
        "${HWY}/targets.cc"
        "${HWY}/abort.cc"
        "${HWY}/os_rng.cc"
    )
    target_link_libraries(mmsort_bench PRIVATE mmsort)
    target_include_directories(mmsort_bench PRIVATE
        "${TP}"
        "${TP}/pdqsort"
        "${TP}/ska_sort"
        "${TP}/crumsort/src"
        "${TP}/highway"
        "${TP}/x86-simd-sort/src"
    )
    target_compile_options(mmsort_bench PRIVATE -O3 -march=native -Wno-deprecated-declarations)
    if(WIN32)
        target_link_libraries(mmsort_bench PRIVATE bcrypt)
    endif()
endif()
