#include "../include/llm/interfaces.h"

#include <stdio.h>
#include <string.h>

int main(void)
{
    LLM_ModelConfig config = {0};
    config.abi_version = LLM_API_VERSION;
    config.struct_size = sizeof(config);
    config.architecture_id = (LLM_StringView){"example.arch", 12};
    config.present = LLM_CONFIG_HAS_HIDDEN_SIZE | LLM_CONFIG_HAS_LAYER_COUNT;
    config.hidden_size = 128;
    config.layer_count = 4;

    LLM_TensorDesc tensor = {0};
    tensor.name = (LLM_StringView){"example.weight", 14};
    tensor.dtype = LLM_DTYPE_F16;
    tensor.rank = 2;
    const uint64_t tensor_shape[] = {128, 128};
    tensor.shape = tensor_shape;

    LLM_ArchitectureAdapterV1 adapter = {0};
    adapter.abi_version = LLM_API_VERSION;
    adapter.struct_size = sizeof(adapter);
    adapter.adapter_id = (LLM_StringView){"example.arch", 12};
    adapter.capabilities = LLM_CAP_FULL_FORWARD;

    LLM_TokenizerBackendV1 tokenizer = {0};
    tokenizer.abi_version = LLM_API_VERSION;
    tokenizer.struct_size = sizeof(tokenizer);
    tokenizer.backend_id = (LLM_StringView){"example.tokenizer", 17};

    LLM_ExecutionBackendV1 backend = {0};
    backend.abi_version = LLM_API_VERSION;
    backend.struct_size = sizeof(backend);
    backend.device_kind = LLM_DEVICE_CPU;

    if (config.struct_size != sizeof(config) ||
        adapter.struct_size != sizeof(adapter) ||
        tokenizer.struct_size != sizeof(tokenizer) ||
        backend.struct_size != sizeof(backend) || tensor.rank != 2 ||
        tensor.shape[0] != 128 ||
        strcmp(config.architecture_id.data, adapter.adapter_id.data) != 0)
        return 1;

    puts("architecture-neutral interface contracts: compile and ABI initialization ok");
    return 0;
}
