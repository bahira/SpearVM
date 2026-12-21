# Makefile SpearVM (baseline AVX2, pas de -march=native)
CC      = gcc
CFLAGS  = -O3 -mavx2 -mfma
JITCFLAGS = -O2 -mavx2 -mfma -Iinclude -fPIC
LDLIBS  = -lm
# JIT : src/spur.c = Win64 (windows.h) ; src/spur_posix.c = Linux/macOS (System V)
ifeq ($(OS),Windows_NT)
KERNELSLIB = bin/spur_kernels.dll
KERNELSFLAGS = $(CFLAGS) -fopenmp -shared
JITSRC = src/spur.c
JITLIBS =
JITLIB = bin/spur.dll
ENCBIN = bin/test_encoding.exe
BENCHSRC = examples/bench_native_vs_jit.c
BENCHBIN = bin/bench_native_vs_jit.exe
else
KERNELSLIB = bin/libspur_kernels.so
KERNELSFLAGS = $(CFLAGS) -fPIC -fopenmp -shared
JITSRC = src/spur_posix.c
JITLIBS = -lpthread
JITLIB = bin/spur.so
ENCBIN = bin/test_encoding
BENCHSRC = examples/bench_native_vs_jit_posix.c
BENCHBIN = bin/bench_native_vs_jit
endif

.PHONY: all kernels jit encoding bench clean test

all: kernels jit encoding bench

kernels: $(KERNELSLIB)
jit: $(JITLIB)

$(KERNELSLIB): src/spur_kernels.c
	@mkdir -p bin
	$(CC) $(KERNELSFLAGS) -o $@ src/spur_kernels.c $(LDLIBS)

$(JITLIB): $(JITSRC) include/spur.h
	@mkdir -p bin
	$(CC) $(JITCFLAGS) -shared -o $@ $(JITSRC) $(LDLIBS) $(JITLIBS)

encoding: $(ENCBIN)

$(ENCBIN): tests/test_encoding.c
	@mkdir -p bin
	$(CC) -O2 -mavx2 -static -o $@ tests/test_encoding.c

bench: $(BENCHBIN)

$(BENCHBIN): $(BENCHSRC) $(JITLIB)
	@mkdir -p bin
	$(CC) -O3 -Iinclude $(BENCHSRC) $(JITLIB) -o $@ $(LDLIBS)

test: all
	./$(ENCBIN)
	PYTHONPATH=. python3 -m pytest tests/ -q

clean:
	rm -rf bin dist build *.egg-info spur_math/_native \
	       spur_math/spur_kernels.dll spur_math/spur_jit.dll \
	       nn_io.bin
