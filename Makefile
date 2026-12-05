CC ?= cc
CXX ?= c++
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -D_XOPEN_SOURCE=700
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations
PYTHON ?= python3

# Everything the build produces goes here.
B := build

BACKEND_CPPFLAGS := -Iinclude
AUTOTUNE_CPPFLAGS := -DENGINE_TUNING_FLAGS='"$(CFLAGS)"'
BACKEND_LIBS := -ldl -lm -pthread
HEADERS := $(shell find include -type f -name '*.h')
HEADERS += src/llm_registry_internal.h

SENTENCEPIECE_AVAILABLE := $(shell pkg-config --exists sentencepiece 2>/dev/null && echo yes)
ICU_AVAILABLE := $(shell pkg-config --exists icu-uc 2>/dev/null && echo yes)
ifeq ($(SENTENCEPIECE_AVAILABLE),yes)
SENTENCEPIECE_OBJECT := $(B)/sentencepiece_tokenizer.o
SENTENCEPIECE_LIBS := $(shell pkg-config --libs --static sentencepiece) $(shell pkg-config --libs --static absl_status 2>/dev/null) -lstdc++
SENTENCEPIECE_CFLAGS := $(shell pkg-config --cflags sentencepiece)
SENTENCEPIECE_DEFINE := -DLLM_SENTENCEPIECE_AVAILABLE
else
SENTENCEPIECE_OBJECT := $(B)/sentencepiece_stub.o
SENTENCEPIECE_LIBS :=
SENTENCEPIECE_DEFINE :=
endif
ifeq ($(ICU_AVAILABLE),yes)
ICU_CFLAGS := $(shell pkg-config --cflags icu-uc)
ICU_LIBS := $(shell pkg-config --libs icu-uc)
ICU_DEFINE := -DLLM_HAVE_ICU
else
ICU_CFLAGS :=
ICU_LIBS :=
ICU_DEFINE :=
endif

# Source groups
CORE := src/backend.c src/tensor.c src/kernel/quant.c src/precision.c src/kernel/linear.c
KERNELS := src/kernel/layernorm.c src/kernel/rmsnorm.c src/kernel/attention.c src/kernel/softmax.c src/kernel/rope.c src/kernel/qkv.c
DIST := src/dist/protocol.c src/dist/transport.c src/dist/endpoint_local.c src/dist/endpoint_remote.c src/dist/worker.c \
	src/dist/planner.c src/dist/pipeline_executor.c src/dist/cluster.c
SOURCES := src/llm_cli.c src/native_tokenizer.c src/model.c src/model_loader.c src/generation.c \
	src/gpt2.c src/gpt2_forward.c src/llama.c src/kv_store.c src/gguf_loader.c src/hardware_report.c src/pipeline.c \
	src/llm_registry.c src/llm_discovery.c src/llm_builtins.c src/llm_builtin_partition.c src/llm_engine.c src/llm_plugins.c src/llm_runtime.c \
	src/gpt2_tokenizer.c src/kernel/autotune.c $(CORE) $(KERNELS) $(DIST)
ENGINE_SOURCES := $(filter-out src/llm_cli.c,$(SOURCES))

# Flags and libraries for anything linked against the whole engine
ENGINE_CFLAGS = $(CFLAGS) $(AUTOTUNE_CPPFLAGS) $(SENTENCEPIECE_DEFINE) $(ICU_DEFINE) $(ICU_CFLAGS) $(BACKEND_CPPFLAGS)
ENGINE_LIBS = $(SENTENCEPIECE_OBJECT) $(BACKEND_LIBS) $(LDFLAGS) $(SENTENCEPIECE_LIBS) $(ICU_LIBS)

UNIT_TESTS := test_rope test_precision test_model_loader test_model_shapes test_cache_bounds test_sampler test_backend \
	test_autotune_cache test_fp16_linear test_interface_contract test_registry test_runtime test_runtime_faults \
	test_session_concurrency test_benchmark_metrics test_quant_threads test_quant_prefill test_attention test_dist_protocol

PROGRAMS := llm_loader llm_worker llm_loader_bench engine_bench kernel_bench fp16_gemm_bench node_profile tensor_memory \
	forward_dump tokenizer_dump quant_dump test_gguf_mmap test_distributed test_plugin_loader $(UNIT_TESTS)

.PHONY: all clean bench benchmark-tools profile test converter-test fp16-bench test-distributed test-gguf-mmap \
	reference-test checkpoint-reference-test hardware-test sanitize-quant plugin-test-libs $(PROGRAMS)

all: $(B)/llm_loader $(B)/llm_worker

# `make llm_loader` is a shortcut for `make build/llm_loader`, and so on.
$(PROGRAMS): %: $(B)/%

$(B):
	mkdir -p $@

# Main programs

$(B)/llm_loader: $(SOURCES) $(SENTENCEPIECE_OBJECT) $(HEADERS) | $(B)
	$(CC) $(ENGINE_CFLAGS) $(SOURCES) $(ENGINE_LIBS) -o $@

$(B)/llm_worker: src/llm_worker.c $(ENGINE_SOURCES) $(SENTENCEPIECE_OBJECT) $(HEADERS) | $(B)
	$(CC) $(ENGINE_CFLAGS) src/llm_worker.c $(ENGINE_SOURCES) $(ENGINE_LIBS) -o $@

$(B)/sentencepiece_tokenizer.o: src/sentencepiece_tokenizer.cpp include/sentencepiece_bridge.h | $(B)
	$(CXX) $(CXXFLAGS) $(SENTENCEPIECE_CFLAGS) -c $< -o $@

$(B)/sentencepiece_stub.o: src/sentencepiece_stub.c include/sentencepiece_bridge.h | $(B)
	$(CC) $(CFLAGS) -Iinclude -c $< -o $@

# Benchmarks and tools

$(B)/llm_loader_bench: bench/engine_bench.c $(ENGINE_SOURCES) $(SENTENCEPIECE_OBJECT) $(HEADERS) | $(B)
	$(CC) $(ENGINE_CFLAGS) -DENGINE_BENCH_FLAGS='"$(CFLAGS)"' bench/engine_bench.c $(ENGINE_SOURCES) $(ENGINE_LIBS) -o $@

$(B)/engine_bench: bench/engine_bench.c $(ENGINE_SOURCES) $(SENTENCEPIECE_OBJECT) $(HEADERS) | $(B)
	$(CC) $(ENGINE_CFLAGS) -DENGINE_BENCH_FLAGS='"$(CFLAGS)"' -DENGINE_BENCH_DEFAULT_FORMAT='"json"' bench/engine_bench.c $(ENGINE_SOURCES) $(ENGINE_LIBS) -o $@

$(B)/kernel_bench: bench/kernel_bench.c $(CORE) $(KERNELS) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) bench/kernel_bench.c $(CORE) $(KERNELS) $(BACKEND_LIBS) -o $@

$(B)/fp16_gemm_bench: bench/fp16_gemm_bench.c $(CORE) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) bench/fp16_gemm_bench.c $(CORE) $(BACKEND_LIBS) -lm -o $@

$(B)/node_profile: tools/node_profile.c $(CORE) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) tools/node_profile.c $(CORE) $(BACKEND_LIBS) -o $@

$(B)/tensor_memory: tools/tensor_memory.c src/model_loader.c src/tensor.c src/kernel/quant.c src/precision.c $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tools/tensor_memory.c src/model_loader.c src/tensor.c src/kernel/quant.c src/precision.c -o $@

benchmark-tools: $(B)/kernel_bench $(B)/engine_bench $(B)/llm_loader_bench $(B)/fp16_gemm_bench

bench: $(B)/kernel_bench
	$(B)/kernel_bench

fp16-bench: $(B)/fp16_gemm_bench
	$(B)/fp16_gemm_bench

profile: $(B)/node_profile
	$(B)/node_profile

# Unit tests (no model files needed)

$(B)/test_rope: tests/test_rope.c src/kernel/rope.c include/kernel/rope.h | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_rope.c src/kernel/rope.c -lm -o $@

$(B)/test_precision: tests/test_precision.c src/precision.c include/llm/precision.h | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_precision.c src/precision.c -lm -o $@

$(B)/test_model_loader: tests/test_model_loader.c src/model_loader.c src/precision.c src/tensor.c src/kernel/quant.c $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_model_loader.c src/model_loader.c src/precision.c src/tensor.c src/kernel/quant.c -o $@

$(B)/test_model_shapes: tests/test_model_shapes.c src/gpt2.c src/tensor.c src/kernel/quant.c src/precision.c $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_model_shapes.c src/gpt2.c src/tensor.c src/kernel/quant.c src/precision.c -o $@

CACHE_BOUNDS_SOURCES := src/llama.c src/kv_store.c $(CORE) src/kernel/rmsnorm.c src/kernel/rope.c src/kernel/attention.c src/kernel/softmax.c
$(B)/test_cache_bounds: tests/test_cache_bounds.c $(CACHE_BOUNDS_SOURCES) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_cache_bounds.c $(CACHE_BOUNDS_SOURCES) $(BACKEND_LIBS) -o $@

$(B)/test_sampler: tests/test_sampler.c src/generation.c include/generation.h | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_sampler.c src/generation.c -lm -o $@

$(B)/test_backend: tests/test_backend.c $(CORE) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) tests/test_backend.c $(CORE) $(BACKEND_LIBS) -o $@

$(B)/test_autotune_cache: tests/test_autotune_cache.c $(CORE) src/kernel/autotune.c $(KERNELS) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) $(AUTOTUNE_CPPFLAGS) $(BACKEND_CPPFLAGS) tests/test_autotune_cache.c $(CORE) src/kernel/autotune.c $(KERNELS) $(BACKEND_LIBS) -o $@

$(B)/test_fp16_linear: tests/test_fp16_linear.c $(CORE) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) tests/test_fp16_linear.c $(CORE) $(BACKEND_LIBS) -o $@

$(B)/test_interface_contract: tests/interface_contract.c $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/interface_contract.c -o $@

$(B)/test_registry: tests/test_registry.c src/llm_registry.c src/llm_discovery.c $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_registry.c src/llm_registry.c src/llm_discovery.c $(BACKEND_LIBS) -o $@

$(B)/test_runtime: tests/test_runtime.c src/llm_runtime.c src/generation.c $(CORE) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_runtime.c src/llm_runtime.c src/generation.c $(CORE) $(BACKEND_LIBS) -o $@

# Same test with fault injection; test_runtime.c includes the runtime itself in this mode.
$(B)/test_runtime_faults: tests/test_runtime.c $(CORE) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -DLLM_RUNTIME_FAULT_INJECTION -Iinclude tests/test_runtime.c $(CORE) $(BACKEND_LIBS) -o $@

$(B)/test_session_concurrency: tests/test_session_concurrency.c src/llm_runtime.c src/generation.c $(CORE) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_session_concurrency.c src/llm_runtime.c src/generation.c $(CORE) $(BACKEND_LIBS) -o $@

$(B)/test_benchmark_metrics: tests/test_benchmark_metrics.c bench/engine_bench_metrics.h | $(B)
	$(CC) $(CFLAGS) tests/test_benchmark_metrics.c -lm -o $@

$(B)/test_quant_threads: tests/test_quant_threads.c src/kernel/quant.c src/precision.c include/kernel/quant.h | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_quant_threads.c src/kernel/quant.c src/precision.c -lm -pthread -o $@

$(B)/test_quant_prefill: tests/test_quant_prefill.c $(CORE) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_quant_prefill.c $(CORE) $(BACKEND_LIBS) -o $@

$(B)/test_attention: tests/test_attention.c src/kernel/attention.c src/kernel/softmax.c $(CORE) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_attention.c src/kernel/attention.c src/kernel/softmax.c $(CORE) $(BACKEND_LIBS) -o $@

$(B)/test_dist_protocol: tests/test_dist_protocol.c src/dist/protocol.c src/dist/transport.c src/dist/planner.c $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_dist_protocol.c src/dist/protocol.c src/dist/transport.c src/dist/planner.c -o $@

# Plugin loader test: builds a set of good and broken plugins, then runs.
PLUGIN_TEST_ROOT := $(B)/plugin_test
plugin-test-libs: | $(B)
	mkdir -p $(PLUGIN_TEST_ROOT)/valid $(PLUGIN_TEST_ROOT)/bad_abi $(PLUGIN_TEST_ROOT)/missing $(PLUGIN_TEST_ROOT)/bad_caps $(PLUGIN_TEST_ROOT)/bad_backend $(PLUGIN_TEST_ROOT)/init_fail $(PLUGIN_TEST_ROOT)/duplicate
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/valid/valid.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_DESCRIPTOR_ABI=2 tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/bad_abi/incompatible.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude tests/plugin_missing_query.c -o $(PLUGIN_TEST_ROOT)/missing/no_query.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_COMPONENT_MASK=LLM_PLUGIN_COMPONENT_BACKEND tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/bad_caps/wrong_mask.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude tests/plugin_bad_backend.c -o $(PLUGIN_TEST_ROOT)/bad_backend/invalid.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_INIT_STATUS=LLM_STATUS_BACKEND_ERROR tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/init_fail/fails_init.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_LABEL='"duplicate-a"' tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/duplicate/a.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_LABEL='"duplicate-b"' tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/duplicate/b.so

$(B)/test_plugin_loader: tests/test_plugin_loader.c src/llm_plugins.c src/llm_registry.c src/llm_discovery.c src/llm_registry_internal.h $(HEADERS) plugin-test-libs | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_plugin_loader.c src/llm_plugins.c src/llm_registry.c src/llm_discovery.c $(BACKEND_LIBS) -o $@
	$@ $(PLUGIN_TEST_ROOT)

test: $(addprefix $(B)/,$(UNIT_TESTS)) $(B)/test_plugin_loader
	$(B)/test_rope
	$(B)/test_precision
	$(B)/test_model_loader
	$(B)/test_model_shapes
	$(B)/test_cache_bounds
	$(B)/test_sampler
	$(B)/test_backend
	rm -f $(B)/tuning_test.cache
	$(B)/test_autotune_cache $(B)/tuning_test.cache
	$(B)/test_fp16_linear
	$(B)/test_interface_contract
	$(B)/test_registry
	$(B)/test_runtime
	$(B)/test_runtime_faults
	$(B)/test_session_concurrency
	$(B)/test_benchmark_metrics
	$(B)/test_quant_threads
	$(B)/test_quant_prefill
	$(B)/test_attention
	$(B)/test_dist_protocol

converter-test:
	$(PYTHON) tests/test_converter_common.py

# Tests that use local model files (missing models are skipped)

TEST_MODELS ?= .models/gguf/smollm2-135m/SmolLM2-135M.Q4_K_M.gguf .models/gguf/qwen2-0.5b-instruct/qwen2-0_5b-instruct-q4_k_m.gguf
DIST_TEST_MODELS ?= $(TEST_MODELS)
GGUF_MMAP_MODELS ?= $(TEST_MODELS)

$(B)/test_distributed: tests/test_distributed.c $(ENGINE_SOURCES) $(SENTENCEPIECE_OBJECT) $(HEADERS) | $(B)
	$(CC) $(ENGINE_CFLAGS) tests/test_distributed.c $(ENGINE_SOURCES) $(ENGINE_LIBS) -o $@

test-distributed: $(B)/test_distributed $(B)/llm_worker
	$(B)/test_distributed $(B)/llm_worker $(DIST_TEST_MODELS)

$(B)/test_gguf_mmap: tests/test_gguf_mmap.c src/gguf_loader.c src/tensor.c src/precision.c src/kernel/quant.c $(HEADERS) | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/test_gguf_mmap.c src/gguf_loader.c src/tensor.c src/precision.c src/kernel/quant.c -lm -pthread -o $@

test-gguf-mmap: $(B)/test_gguf_mmap
	$(B)/test_gguf_mmap $(GGUF_MMAP_MODELS)

HW_MODEL := $(wildcard .models/gguf/smollm2-135m/SmolLM2-135M.Q4_K_M.gguf)
hardware-test: $(B)/llm_loader
	LLM_LOADER=$(B)/llm_loader tests/test_hardware_detection.sh $(HW_MODEL) $(if $(HW_MODEL),.models/hf/smollm2-135m,)

# Reference tests against Hugging Face / gguf-py (need the Python venv)

FORWARD_DUMP_SOURCES := src/kv_store.c src/gguf_loader.c src/model.c src/model_loader.c src/generation.c src/gpt2.c src/gpt2_forward.c \
	src/llama.c src/kernel/autotune.c $(CORE) $(KERNELS)
$(B)/forward_dump: tests/forward_dump.c $(FORWARD_DUMP_SOURCES) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) tests/forward_dump.c $(FORWARD_DUMP_SOURCES) $(BACKEND_LIBS) -o $@

$(B)/tokenizer_dump: tests/tokenizer_dump.c src/native_tokenizer.c src/gpt2_tokenizer.c $(SENTENCEPIECE_OBJECT) $(HEADERS) | $(B)
	$(CC) $(CFLAGS) $(SENTENCEPIECE_DEFINE) $(ICU_DEFINE) $(ICU_CFLAGS) -Iinclude tests/tokenizer_dump.c src/native_tokenizer.c src/gpt2_tokenizer.c $(SENTENCEPIECE_OBJECT) $(LDFLAGS) -ldl $(SENTENCEPIECE_LIBS) $(ICU_LIBS) -o $@

$(B)/quant_dump: tests/quant_dump.c src/kernel/quant.c src/precision.c include/kernel/quant.h | $(B)
	$(CC) $(CFLAGS) -Iinclude tests/quant_dump.c src/kernel/quant.c src/precision.c -lm -pthread -o $@

reference-test: $(B)/llm_loader $(B)/forward_dump $(B)/tokenizer_dump $(B)/quant_dump $(B)/test_gguf_mmap
	$(B)/test_gguf_mmap $(GGUF_MMAP_MODELS)
	$(PYTHON) tests/reference_gpt2.py $(B)/forward_dump $(B)/llm_loader
	$(PYTHON) tests/reference_decoder.py $(B)/forward_dump $(B)/llm_loader
	$(PYTHON) tests/reference_tokenizer.py $(B)/tokenizer_dump ./gpt2.bin.tokenizer
	$(PYTHON) tests/reference_qwen_nfc.py $(B)/tokenizer_dump
	$(PYTHON) tests/test_quant_reference.py $(B)/quant_dump

checkpoint-reference-test: $(B)/forward_dump $(B)/tokenizer_dump
	$(PYTHON) tests/reference_gpt2_checkpoint.py ./gpt2.bin gpt2 ./gpt2.bin.tokenizer --prompt 'Hello there' --new-tokens 40

# Sanitizer builds of the threaded kernels (race and memory checks)

SAN_ADDR := -O1 -g -std=c11 -D_XOPEN_SOURCE=700 -fsanitize=address,undefined -fno-omit-frame-pointer -Iinclude
SAN_THREAD := -O1 -g -std=c11 -D_XOPEN_SOURCE=700 -fsanitize=thread -Iinclude
sanitize-quant: | $(B)
	$(CC) $(SAN_THREAD) tests/test_quant_threads.c src/kernel/quant.c src/precision.c -lm -pthread -o $(B)/test_quant_threads_tsan
	$(B)/test_quant_threads_tsan
	$(CC) $(SAN_ADDR) tests/test_quant_threads.c src/kernel/quant.c src/precision.c -lm -pthread -o $(B)/test_quant_threads_asan
	$(B)/test_quant_threads_asan
	$(CC) $(SAN_THREAD) tests/test_attention.c src/kernel/attention.c src/kernel/softmax.c $(CORE) $(BACKEND_LIBS) -o $(B)/test_attention_tsan
	LLM_DISABLE_BLIS=1 $(B)/test_attention_tsan
	$(CC) $(SAN_ADDR) tests/test_attention.c src/kernel/attention.c src/kernel/softmax.c $(CORE) $(BACKEND_LIBS) -o $(B)/test_attention_asan
	LLM_DISABLE_BLIS=1 $(B)/test_attention_asan
	$(CC) $(SAN_ADDR) tests/test_rope.c src/kernel/rope.c -lm -o $(B)/test_rope_asan
	$(B)/test_rope_asan
	$(CC) $(SAN_ADDR) tests/test_cache_bounds.c $(CACHE_BOUNDS_SOURCES) $(BACKEND_LIBS) -o $(B)/test_cache_bounds_asan
	LLM_DISABLE_BLIS=1 $(B)/test_cache_bounds_asan

clean:
	rm -rf $(B) __pycache__ tests/__pycache__ tools/__pycache__
