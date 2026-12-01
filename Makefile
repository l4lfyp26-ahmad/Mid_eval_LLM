CC ?= cc
CXX ?= c++
CFLAGS ?= -O3 -std=c11 -Wall -Wextra -D_XOPEN_SOURCE=700
CXXFLAGS ?= -O3 -std=c++17 -Wall -Wextra -Wno-deprecated-declarations
PYTHON ?= python3
BACKEND_CPPFLAGS := -Iinclude
AUTOTUNE_CPPFLAGS := -DENGINE_TUNING_FLAGS='"$(CFLAGS)"'
BACKEND_LIBS := -ldl -lm -pthread
HEADERS := $(shell find include -type f -name '*.h')
HEADERS += src/llm_registry_internal.h
SENTENCEPIECE_AVAILABLE := $(shell pkg-config --exists sentencepiece 2>/dev/null && echo yes)
ICU_AVAILABLE := $(shell pkg-config --exists icu-uc 2>/dev/null && echo yes)
ifeq ($(SENTENCEPIECE_AVAILABLE),yes)
SENTENCEPIECE_OBJECT := sentencepiece_tokenizer.o
SENTENCEPIECE_LIBS := $(shell pkg-config --libs --static sentencepiece) $(shell pkg-config --libs --static absl_status 2>/dev/null) -lstdc++
SENTENCEPIECE_CFLAGS := $(shell pkg-config --cflags sentencepiece)
SENTENCEPIECE_DEFINE := -DLLM_SENTENCEPIECE_AVAILABLE
else
SENTENCEPIECE_OBJECT := sentencepiece_stub.o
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
SOURCES := src/llm_cli.c src/native_tokenizer.c src/backend.c src/model.c src/model_loader.c src/precision.c src/generation.c src/tensor.c src/gpt2.c src/gpt2_forward.c src/llama.c src/pipeline.c \
	src/llm_registry.c src/llm_discovery.c src/llm_builtins.c src/llm_engine.c src/llm_plugins.c src/llm_runtime.c \
	src/gpt2_tokenizer.c src/kernel/autotune.c src/kernel/linear.c src/kernel/layernorm.c src/kernel/qkv.c \
	src/kernel/attention.c src/kernel/softmax.c src/kernel/rope.c src/kernel/rmsnorm.c
ENGINE_SOURCES := $(filter-out src/llm_cli.c,$(SOURCES))

.PHONY: all clean bench benchmark-tools profile test converter-test fp16-bench
all: llm_loader

llm_loader: $(SOURCES) $(SENTENCEPIECE_OBJECT) $(HEADERS)
	$(CC) $(CFLAGS) $(AUTOTUNE_CPPFLAGS) $(SENTENCEPIECE_DEFINE) $(ICU_DEFINE) $(ICU_CFLAGS) $(BACKEND_CPPFLAGS) $(SOURCES) $(SENTENCEPIECE_OBJECT) $(BACKEND_LIBS) $(LDFLAGS) $(SENTENCEPIECE_LIBS) $(ICU_LIBS) -o $@

sentencepiece_tokenizer.o: src/sentencepiece_tokenizer.cpp include/sentencepiece_bridge.h
	$(CXX) $(CXXFLAGS) $(SENTENCEPIECE_CFLAGS) -c $< -o $@

sentencepiece_stub.o: src/sentencepiece_stub.c include/sentencepiece_bridge.h
	$(CC) $(CFLAGS) -Iinclude -c $< -o $@

kernel_bench: bench/kernel_bench.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c src/kernel/layernorm.c src/kernel/rmsnorm.c src/kernel/attention.c src/kernel/softmax.c src/kernel/rope.c src/kernel/qkv.c $(HEADERS)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) bench/kernel_bench.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c src/kernel/layernorm.c src/kernel/rmsnorm.c src/kernel/attention.c src/kernel/softmax.c src/kernel/rope.c src/kernel/qkv.c $(BACKEND_LIBS) -o $@

engine_bench: bench/engine_bench.c $(ENGINE_SOURCES) $(SENTENCEPIECE_OBJECT) $(HEADERS)
	$(CC) $(CFLAGS) $(AUTOTUNE_CPPFLAGS) $(SENTENCEPIECE_DEFINE) $(ICU_DEFINE) $(ICU_CFLAGS) $(BACKEND_CPPFLAGS) -DENGINE_BENCH_FLAGS='"$(CFLAGS)"' -DENGINE_BENCH_DEFAULT_FORMAT='"json"' bench/engine_bench.c $(ENGINE_SOURCES) $(SENTENCEPIECE_OBJECT) $(BACKEND_LIBS) $(LDFLAGS) $(SENTENCEPIECE_LIBS) $(ICU_LIBS) -o $@

llm_loader_bench: bench/engine_bench.c $(ENGINE_SOURCES) $(SENTENCEPIECE_OBJECT) $(HEADERS)
	$(CC) $(CFLAGS) $(AUTOTUNE_CPPFLAGS) $(SENTENCEPIECE_DEFINE) $(ICU_DEFINE) $(ICU_CFLAGS) $(BACKEND_CPPFLAGS) -DENGINE_BENCH_FLAGS='"$(CFLAGS)"' bench/engine_bench.c $(ENGINE_SOURCES) $(SENTENCEPIECE_OBJECT) $(BACKEND_LIBS) $(LDFLAGS) $(SENTENCEPIECE_LIBS) $(ICU_LIBS) -o $@

benchmark-tools: kernel_bench engine_bench llm_loader_bench fp16_gemm_bench

bench: kernel_bench
	./kernel_bench

node_profile: tools/node_profile.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(HEADERS)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) tools/node_profile.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(BACKEND_LIBS) -o $@

profile: node_profile
	./node_profile

tensor_memory: tools/tensor_memory.c src/model_loader.c src/tensor.c src/precision.c $(HEADERS)
	$(CC) $(CFLAGS) -Iinclude tools/tensor_memory.c src/model_loader.c src/tensor.c src/precision.c -o $@

test_rope: tests/test_rope.c src/kernel/rope.c include/kernel/rope.h
	$(CC) $(CFLAGS) -Iinclude tests/test_rope.c src/kernel/rope.c -lm -o $@

test_model_loader: tests/test_model_loader.c src/model_loader.c src/precision.c src/tensor.c $(HEADERS)
	$(CC) $(CFLAGS) -Iinclude tests/test_model_loader.c src/model_loader.c src/precision.c src/tensor.c -o $@

test_precision: tests/test_precision.c src/precision.c include/llm/precision.h
	$(CC) $(CFLAGS) -Iinclude tests/test_precision.c src/precision.c -lm -o $@

test_sampler: tests/test_sampler.c src/generation.c include/generation.h
	$(CC) $(CFLAGS) -Iinclude tests/test_sampler.c src/generation.c -lm -o $@

test_backend: tests/test_backend.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(HEADERS)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) tests/test_backend.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(BACKEND_LIBS) -o $@

test_autotune_cache: tests/test_autotune_cache.c src/backend.c src/tensor.c src/precision.c src/kernel/autotune.c src/kernel/linear.c src/kernel/layernorm.c src/kernel/rmsnorm.c src/kernel/attention.c src/kernel/qkv.c src/kernel/softmax.c src/kernel/rope.c $(HEADERS)
	$(CC) $(CFLAGS) $(AUTOTUNE_CPPFLAGS) $(BACKEND_CPPFLAGS) tests/test_autotune_cache.c src/backend.c src/tensor.c src/precision.c src/kernel/autotune.c src/kernel/linear.c src/kernel/layernorm.c src/kernel/rmsnorm.c src/kernel/attention.c src/kernel/qkv.c src/kernel/softmax.c src/kernel/rope.c $(BACKEND_LIBS) -lm -o $@

test_fp16_linear: tests/test_fp16_linear.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(HEADERS)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) -Iinclude tests/test_fp16_linear.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(BACKEND_LIBS) -lm -o $@

fp16_gemm_bench: bench/fp16_gemm_bench.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(HEADERS)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) -Iinclude bench/fp16_gemm_bench.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(BACKEND_LIBS) -lm -o $@

fp16-bench: fp16_gemm_bench
	./fp16_gemm_bench

test_interface_contract: tests/interface_contract.c $(HEADERS)
	$(CC) $(CFLAGS) -Iinclude tests/interface_contract.c -o $@

test_registry: tests/test_registry.c src/llm_registry.c src/llm_discovery.c $(HEADERS)
	$(CC) $(CFLAGS) -Iinclude tests/test_registry.c src/llm_registry.c src/llm_discovery.c $(BACKEND_LIBS) -o $@

PLUGIN_TEST_ROOT := .plugin_test
.PHONY: plugin-test-libs
plugin-test-libs:
	mkdir -p $(PLUGIN_TEST_ROOT)/valid $(PLUGIN_TEST_ROOT)/bad_abi $(PLUGIN_TEST_ROOT)/missing $(PLUGIN_TEST_ROOT)/bad_caps $(PLUGIN_TEST_ROOT)/bad_backend $(PLUGIN_TEST_ROOT)/init_fail $(PLUGIN_TEST_ROOT)/duplicate
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/valid/valid.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_DESCRIPTOR_ABI=2 tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/bad_abi/incompatible.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude tests/plugin_missing_query.c -o $(PLUGIN_TEST_ROOT)/missing/no_query.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_COMPONENT_MASK=LLM_PLUGIN_COMPONENT_BACKEND tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/bad_caps/wrong_mask.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude tests/plugin_bad_backend.c -o $(PLUGIN_TEST_ROOT)/bad_backend/invalid.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_INIT_STATUS=LLM_STATUS_BACKEND_ERROR tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/init_fail/fails_init.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_LABEL='"duplicate-a"' tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/duplicate/a.so
	$(CC) $(CFLAGS) -fPIC -shared -Iinclude -DPLUGIN_LABEL='"duplicate-b"' tests/plugin_example_adapter.c -o $(PLUGIN_TEST_ROOT)/duplicate/b.so

test_plugin_loader: tests/test_plugin_loader.c src/llm_plugins.c src/llm_registry.c src/llm_discovery.c src/llm_registry_internal.h $(HEADERS) plugin-test-libs
	$(CC) $(CFLAGS) -Iinclude tests/test_plugin_loader.c src/llm_plugins.c src/llm_registry.c src/llm_discovery.c $(BACKEND_LIBS) -o $@
	./$@ $(PLUGIN_TEST_ROOT)

test_runtime: tests/test_runtime.c src/llm_runtime.c src/generation.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(HEADERS)
	$(CC) $(CFLAGS) -Iinclude tests/test_runtime.c src/llm_runtime.c src/generation.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(BACKEND_LIBS) -o $@

test_benchmark_metrics: tests/test_benchmark_metrics.c bench/engine_bench_metrics.h
	$(CC) $(CFLAGS) tests/test_benchmark_metrics.c -lm -o $@

test_runtime_faults: tests/test_runtime.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(HEADERS)
	$(CC) $(CFLAGS) -DLLM_RUNTIME_FAULT_INJECTION -Iinclude tests/test_runtime.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(BACKEND_LIBS) -o $@

test_session_concurrency: tests/test_session_concurrency.c src/llm_runtime.c src/generation.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(HEADERS)
	$(CC) $(CFLAGS) -Iinclude tests/test_session_concurrency.c src/llm_runtime.c src/generation.c src/backend.c src/tensor.c src/precision.c src/kernel/linear.c $(BACKEND_LIBS) -o $@

test_model_shapes: tests/test_model_shapes.c src/gpt2.c src/tensor.c src/precision.c $(HEADERS)
	$(CC) $(CFLAGS) -Iinclude tests/test_model_shapes.c src/gpt2.c src/tensor.c src/precision.c -o $@

test_cache_bounds: tests/test_cache_bounds.c src/llama.c src/tensor.c src/precision.c src/backend.c src/kernel/linear.c src/kernel/rmsnorm.c src/kernel/rope.c $(HEADERS)
	$(CC) $(CFLAGS) -Iinclude tests/test_cache_bounds.c src/llama.c src/tensor.c src/precision.c src/backend.c src/kernel/linear.c src/kernel/rmsnorm.c src/kernel/rope.c -ldl -lm -pthread -o $@

test: test_rope test_precision test_model_loader test_model_shapes test_cache_bounds test_sampler test_backend test_autotune_cache test_fp16_linear test_interface_contract test_registry test_plugin_loader test_runtime test_runtime_faults test_session_concurrency test_benchmark_metrics
	./test_rope
	./test_precision
	./test_model_loader
	./test_model_shapes
	./test_cache_bounds
	./test_sampler
	./test_backend
	rm -f /tmp/llm_loader_tuning_test.cache
	./test_autotune_cache /tmp/llm_loader_tuning_test.cache
	./test_fp16_linear
	./test_interface_contract
	./test_registry
	./test_runtime
	./test_runtime_faults
	./test_session_concurrency
	./test_benchmark_metrics

converter-test:
	$(PYTHON) tests/test_converter_common.py

forward_dump: tests/forward_dump.c src/backend.c src/model.c src/model_loader.c src/precision.c src/tensor.c src/generation.c src/gpt2.c src/gpt2_forward.c \
	src/llama.c src/kernel/autotune.c src/kernel/rope.c src/kernel/rmsnorm.c src/kernel/linear.c src/kernel/layernorm.c src/kernel/qkv.c src/kernel/attention.c src/kernel/softmax.c $(HEADERS)
	$(CC) $(CFLAGS) $(BACKEND_CPPFLAGS) tests/forward_dump.c src/backend.c src/model.c src/model_loader.c src/precision.c src/tensor.c src/generation.c src/gpt2.c src/gpt2_forward.c src/llama.c src/kernel/rope.c \
		src/kernel/autotune.c src/kernel/rmsnorm.c src/kernel/linear.c src/kernel/layernorm.c src/kernel/qkv.c src/kernel/attention.c src/kernel/softmax.c \
		$(BACKEND_LIBS) -o $@

.PHONY: reference-test
reference-test: llm_loader forward_dump tokenizer_dump
	$(PYTHON) tests/reference_gpt2.py ./forward_dump ./llm_loader
	$(PYTHON) tests/reference_decoder.py ./forward_dump ./llm_loader
	$(PYTHON) tests/reference_tokenizer.py ./tokenizer_dump ./gpt2.bin.tokenizer
	$(PYTHON) tests/reference_qwen_nfc.py ./tokenizer_dump

.PHONY: checkpoint-reference-test
checkpoint-reference-test: forward_dump tokenizer_dump
	$(PYTHON) tests/reference_gpt2_checkpoint.py ./gpt2.bin gpt2 ./gpt2.bin.tokenizer --prompt 'Hello there' --new-tokens 40

tokenizer_dump: tests/tokenizer_dump.c src/native_tokenizer.c src/gpt2_tokenizer.c $(SENTENCEPIECE_OBJECT) $(HEADERS)
	$(CC) $(CFLAGS) $(SENTENCEPIECE_DEFINE) $(ICU_DEFINE) $(ICU_CFLAGS) -Iinclude tests/tokenizer_dump.c src/native_tokenizer.c src/gpt2_tokenizer.c $(SENTENCEPIECE_OBJECT) $(LDFLAGS) -ldl $(SENTENCEPIECE_LIBS) $(ICU_LIBS) -o $@

clean:
	rm -f llm_loader llm_loader_bench kernel_bench engine_bench fp16_gemm_bench node_profile tensor_memory test_rope test_precision test_model_loader test_model_shapes test_cache_bounds test_sampler test_backend test_autotune_cache test_fp16_linear test_interface_contract test_registry test_plugin_loader test_runtime test_runtime_faults test_session_concurrency test_benchmark_metrics forward_dump tokenizer_dump sentencepiece_tokenizer.o sentencepiece_stub.o
	rm -rf $(PLUGIN_TEST_ROOT) __pycache__ tests/__pycache__
