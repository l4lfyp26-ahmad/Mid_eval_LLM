#ifndef LLM_BACKEND_API_H
#define LLM_BACKEND_API_H

#include "tensor.h"

LLM_EXTERN_C_BEGIN

typedef enum LLM_DeviceKind
{
    LLM_DEVICE_CPU = 0,
    LLM_DEVICE_GPU,
    LLM_DEVICE_OTHER
} LLM_DeviceKind;

typedef enum LLM_Operation
{
    LLM_OP_MATMUL = 0,
    LLM_OP_ATTENTION,
    LLM_OP_LAYER_NORM,
    LLM_OP_RMS_NORM,
    LLM_OP_ROPE,
    LLM_OP_SOFTMAX,
    LLM_OP_COUNT
} LLM_Operation;

#define LLM_OPERATION_BIT(operation) (UINT64_C(1) << (unsigned)(operation))
#define LLM_DTYPE_BIT(dtype) (UINT64_C(1) << (unsigned)(dtype))

enum
{
    LLM_HW_FEATURE_SSE42 = UINT64_C(1) << 0,
    LLM_HW_FEATURE_AVX = UINT64_C(1) << 1,
    LLM_HW_FEATURE_AVX2 = UINT64_C(1) << 2,
    LLM_HW_FEATURE_FMA = UINT64_C(1) << 3,
    LLM_HW_FEATURE_AVX512F = UINT64_C(1) << 4,
    LLM_HW_FEATURE_NEON = UINT64_C(1) << 5,
    LLM_HW_FEATURE_F16C = UINT64_C(1) << 6,
    LLM_HW_FEATURE_SSE2 = UINT64_C(1) << 7
};

enum
{
    LLM_BACKEND_FLAG_PORTABLE = UINT32_C(1) << 0,
    LLM_BACKEND_FLAG_AVX2_FMA = UINT32_C(1) << 1
};

typedef struct LLM_HardwareCapabilities
{
    uint64_t operation_mask;
    /* Supported compute/result dtypes (legacy name retained for ABI clarity). */
    uint64_t dtype_mask;
    /* Storage formats consumed directly by at least one advertised operation. */
    uint64_t storage_dtype_mask;
    /* Arithmetic performed natively (not via conversion to another dtype). */
    uint64_t native_compute_dtype_mask;
    /* Supported accumulation/result arithmetic types. */
    uint64_t accumulation_dtype_mask;
    uint64_t hardware_feature_mask;
    uint32_t worker_count;
    uint32_t vector_bits;
    uint32_t flags;
} LLM_HardwareCapabilities;

typedef struct LLM_BackendRequirements
{
    uint64_t required_operation_mask;
    /* Required compute/result dtype; input storage dtype is in each tensor view. */
    uint64_t required_dtype_mask;
    /* Optional constraints; zero means the caller has no requirement. */
    uint64_t required_storage_dtype_mask;
    uint64_t required_native_compute_dtype_mask;
    uint64_t required_accumulation_dtype_mask;
    uint64_t required_hardware_feature_mask;
    uint64_t host_hardware_feature_mask;
    LLM_DeviceKind preferred_device;
    uint32_t flags;
} LLM_BackendRequirements;

typedef struct LLM_MatmulRequest
{
    /* left/right descriptors carry storage dtypes; output dtype is the compute
       result dtype. A backend must reject unsupported combinations. */
    LLM_TensorView left;
    LLM_TensorView right;
    LLM_TensorBuffer output;
    int transpose_left;
    int transpose_right;
    float alpha;
    float beta;
} LLM_MatmulRequest;

typedef struct LLM_OperationRequest
{
    LLM_Operation operation;
    const LLM_TensorView *inputs;
    size_t input_count;
    LLM_TensorBuffer *outputs;
    size_t output_count;
    /* Versioned operation-specific parameters. */
    LLM_ByteView parameters;
} LLM_OperationRequest;

typedef struct LLM_ExecutionBackendV1
{
    LLM_INTERFACE_HEADER;
    LLM_StringView backend_id;
    LLM_DeviceKind device_kind;
    int32_t selection_priority;
    uint32_t flags;
    LLM_Status (*capabilities)(const void *context,
                               LLM_HardwareCapabilities *capabilities);
    LLM_Status (*supports)(const void *context, LLM_Operation operation,
                           LLM_DataType dtype);
    LLM_Status (*matmul)(void *context, const LLM_MatmulRequest *request,
                         LLM_Error *error);
    LLM_Status (*run_operation)(void *context,
                                const LLM_OperationRequest *request,
                                LLM_Error *error);
    void *(*allocate)(void *context, size_t bytes, size_t alignment);
    void (*deallocate)(void *context, void *memory, size_t alignment);
    void *context;
} LLM_ExecutionBackendV1;

typedef struct LLM_ExecutionBackend
{
    const LLM_ExecutionBackendV1 *interface;
    void *state;
} LLM_ExecutionBackend;

typedef struct LLM_BackendRegistryV1
{
    LLM_INTERFACE_HEADER;
    void *context;
    LLM_Status (*register_backend)(void *context,
                                  const LLM_ExecutionBackendV1 *backend);
    LLM_Status (*select_backend)(void *context,
                                 const LLM_BackendRequirements *requirements,
                                 const LLM_ExecutionBackendV1 **backend,
                                 LLM_Error *error);
} LLM_BackendRegistryV1;

LLM_EXTERN_C_END

#endif
