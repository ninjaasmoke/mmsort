CC      ?= clang
CXX     ?= clang++
CFLAGS  ?= -O3 -march=native
CXXFLAGS?= -O3 -march=native -std=c++17 -Wno-deprecated-declarations

TP  := benchmarks/third_party
HWY := $(TP)/highway/hwy

ifeq ($(OS),Windows_NT)
  EXE  := .exe
  LIBS := -lbcrypt
  MKDIR = if not exist build mkdir build
else
  EXE  :=
  LIBS :=
  MKDIR = mkdir -p build
endif

HWY_SRCS := \
	$(HWY)/contrib/sort/vqsort.cc \
	$(HWY)/contrib/sort/vqsort_have.cc \
	$(HWY)/aligned_allocator.cc \
	$(HWY)/targets.cc \
	$(HWY)/abort.cc \
	$(HWY)/os_rng.cc

.PHONY: all run clean

all: build/bench$(EXE)

build/crum_wrap.o: benchmarks/crum_wrap.c
	@$(MKDIR)
	$(CC) $(CFLAGS) -I$(TP)/crumsort/src -c $< -o $@

build/bench$(EXE): benchmarks/bench.cpp build/crum_wrap.o
	@$(MKDIR)
	$(CXX) $(CXXFLAGS) -Iinclude -I$(TP) -I$(TP)/pdqsort -I$(TP)/ska_sort -I$(TP)/highway -I$(TP)/x86-simd-sort/src \
		benchmarks/bench.cpp build/crum_wrap.o $(HWY_SRCS) $(LIBS) -o $@

run: all
	./build/bench$(EXE)

clean:
ifeq ($(OS),Windows_NT)
	if exist build rmdir /s /q build
else
	rm -rf build
endif
