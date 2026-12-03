CC      ?= gcc
CFLAGS  ?= -O3 -march=native -fopenmp -Wall
# a CFLAGS from the environment (distro shells, makepkg) must not drop the CPU target or OpenMP:
# the kernels need AVX-512, and without OpenMP everything runs on one thread
ifeq ($(findstring -march,$(CFLAGS)),)
override CFLAGS += -march=native
endif
ifeq ($(findstring -fopenmp,$(CFLAGS)),)
override CFLAGS += -fopenmp
endif
# a failed recipe (e.g. python3 writing chat_html.h) must not leave a fresh, broken target
.DELETE_ON_ERROR:
LDLIBS  = -lm -lpthread
# tokenizer: libllama. A recent llama.cpp is needed for Inkling 2 (inkling2_loop);
# vendor/llama.cpp is used when it has been built, the system libllama otherwise.
LLAMA_DIR ?= ../vendor/llama.cpp
LLAMA_BUILD ?= build
LLAMA_BIN = $(LLAMA_DIR)/$(LLAMA_BUILD)/bin
ifneq ($(wildcard $(LLAMA_BIN)/libllama.so),)
LLAMA_FLAGS = -I$(LLAMA_DIR)/include -I$(LLAMA_DIR)/ggml/include -L$(LLAMA_BIN) -Wl,-rpath,$(abspath $(LLAMA_BIN))
endif
LLAMA_LIBS = $(LLAMA_FLAGS) -lllama -lggml -lggml-base
# every quant type without a kernel of Quarry's own (IQ*, Q2_K, TQ*, MXFP4, BF16, ...) runs
# through ggml-cpu's kernels
LLAMA_LIBS += -lggml-cpu -DQUARRY_GGML
# vision (Qwen3.5/3.6 images): llama.cpp's libmtmd, when it has been built
ifneq ($(wildcard $(LLAMA_BIN)/libmtmd.so),)
LLAMA_LIBS += -I$(LLAMA_DIR)/tools/mtmd -lmtmd -DQUARRY_VISION
endif
# GPU=1: the hottest experts run on the GPU through ggml (llama.cpp built with -DGGML_VULKAN=ON,
# -DGGML_CUDA=ON, ...). Without it gpu.c is a stub and everything runs on the CPU.
ifeq ($(GPU),1)
GPU_FLAGS = -DQUARRY_GPU -I$(LLAMA_DIR)/ggml/include
endif
CORE    = src/qgguf.c src/quants.c src/model.c src/experts.c src/inkling.c src/qwen35.c src/lfm2.c src/laguna.c src/gpu.c

all: build/quarry build/quarry-bench build/quarry-info

# the chat page embedded as a C array (what `xxd -i` writes; python3 is needed anyway, xxd often isn't)
src/chat_html.h: src/chat.html
	python3 -c 'import sys; d=open(sys.argv[1],"rb").read(); print("unsigned char src_chat_html[] = {\n" + ",\n".join(", ".join("0x%02x" % b for b in d[i:i+12]) for i in range(0, len(d), 12)) + "\n};\nunsigned int src_chat_html_len = %d;" % len(d))' $< > $@

build/quarry: $(CORE) src/main.c src/launch.c src/*.h src/chat_html.h
	@mkdir -p build
	$(CC) $(CFLAGS) $(GPU_FLAGS) $(CORE) src/launch.c src/main.c -o $@ $(LDLIBS) $(LLAMA_LIBS)

build/quarry-bench: $(CORE) tools/quarry_bench.c src/*.h
	@mkdir -p build
	$(CC) $(CFLAGS) $(CORE) tools/quarry_bench.c -o $@ $(LDLIBS)

build/quarry-info: src/qgguf.c tools/quarry_info.c src/qgguf.h
	@mkdir -p build
	$(CC) $(CFLAGS) src/qgguf.c tools/quarry_info.c -o $@

test: build/quarry
	$(CC) $(CFLAGS) $(CORE) tests/test_quants.c -o build/test_quants $(LDLIBS)
	$(CC) $(CFLAGS) $(CORE) tests/test_forward.c -o build/test_forward $(LDLIBS)
	$(CC) $(CFLAGS) $(CORE) tests/test_inkling.c -o build/test_inkling $(LDLIBS)
	$(CC) $(CFLAGS) src/qgguf.c src/quants.c tests/test_quants2.c -o build/test_quants2 $(LDLIBS)
	$(CC) $(CFLAGS) $(CORE) tests/test_q35_spec.c -o build/test_q35_spec $(LDLIBS)
	$(CC) $(CFLAGS) $(CORE) tests/test_q35.c -o build/test_q35 $(LDLIBS)
	$(CC) $(CFLAGS) $(CORE) tests/test_lfm.c -o build/test_lfm $(LDLIBS)
	$(CC) $(CFLAGS) $(CORE) tests/test_lag.c -o build/test_lag $(LDLIBS)
	$(CC) $(CFLAGS) src/qgguf.c src/quants.c tests/test_kquants.c -o build/test_kquants $(LDLIBS)
	./build/test_kquants
ifneq ($(wildcard $(LLAMA_BIN)/libggml-cpu.so),)
	$(CC) $(CFLAGS) src/qgguf.c src/quants.c tests/test_gq.c -o build/test_gq $(LDLIBS) $(LLAMA_LIBS)
	./build/test_gq
endif

ref: tests/ref_dump.c tests/ref_logits.c
	@mkdir -p build
	$(CC) -O2 -Wno-deprecated-declarations tests/ref_dump.c -o build/ref_dump $(LLAMA_LIBS)
	$(CC) -O2 -Wno-deprecated-declarations tests/ref_logits.c -o build/ref_logits $(LLAMA_LIBS)

clean:
	rm -rf build

.PHONY: all test clean ref
