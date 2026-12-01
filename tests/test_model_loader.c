#define _POSIX_C_SOURCE 200809L
#include "../include/model_loader.h"
#include "../include/llm/precision.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef struct __attribute__((packed))
{
    uint32_t magic, version, vocab_size, context_size, hidden_size;
    uint32_t num_layers, num_heads, num_tensor;
} HeaderV1;

static int write_fixture(char path[], uint64_t tensor_offset, uint64_t tensor_bytes)
{
    int fd = mkstemp(path);
    if (fd < 0)
        return -1;
    FILE *f = fdopen(fd, "wb");
    if (!f)
    {
        close(fd);
        return -1;
    }
    HeaderV1 h = {MODEL_MAGIC, 1, 16, 8, 4, 1, 1, 1};
    Tensor_Entry e = {0};
    memcpy(e.name, "test.weight", sizeof("test.weight"));
    e.dims = 1;
    e.shape[0] = 2;
    e.offset = tensor_offset;
    e.nbytes = tensor_bytes;
    const float values[] = {1.25f, -2.5f};
    int ok = fwrite(&h, sizeof(h), 1, f) == 1 &&
             fwrite(&e, sizeof(e), 1, f) == 1 &&
             fwrite(values, sizeof(values), 1, f) == 1;
    if (fclose(f) != 0)
        ok = 0;
    if (!ok)
        unlink(path);
    return ok ? 0 : -1;
}

static int write_unknown_arch_fixture(char path[])
{
    int fd = mkstemp(path);
    if (fd < 0)
        return -1;
    FILE *f = fdopen(fd, "wb");
    if (!f)
    {
        close(fd);
        return -1;
    }
    Model_Header h = {MODEL_MAGIC, 2, 16, 8, 4, 1, 1, 1, 73, 1, 4, 10000.f, 1e-5f, 0};
    Tensor_Entry e = {0};
    memcpy(e.name, "test.weight", sizeof("test.weight"));
    e.dims = 1;
    e.shape[0] = 2;
    e.offset = sizeof(h) + sizeof(e);
    e.nbytes = 2 * sizeof(float);
    const float values[] = {1.f, 2.f};
    int ok = fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(&e, sizeof(e), 1, f) == 1 &&
             fwrite(values, sizeof(values), 1, f) == 1;
    if (fclose(f) != 0)
        ok = 0;
    if (!ok)
        unlink(path);
    return ok ? 0 : -1;
}

static int write_fp16_fixture(char path[], int misalign)
{
    int fd = mkstemp(path);
    if (fd < 0) return -1;
    FILE *f = fdopen(fd, "wb");
    if (!f) { close(fd); return -1; }
    Model_Header h = {MODEL_MAGIC, 3, 16, 8, 4, 1, 1, 1, 0, 0, 0, 0.f, 0.f, 0};
    uint32_t dtype = MODEL_WEIGHT_FP16;
    Tensor_Entry e = {0};
    memcpy(e.name, "test.weight", sizeof("test.weight"));
    e.dims = 1; e.shape[0] = 2;
    e.offset = sizeof(h) + sizeof(dtype) + sizeof(e) + (misalign ? 1u : 0u);
    e.nbytes = 2 * sizeof(uint16_t);
    const uint16_t values[] = {0x3d00u, 0xc100u}; /* 1.25, -2.5 */
    int ok = fwrite(&h, sizeof(h), 1, f) == 1 && fwrite(&dtype, sizeof(dtype), 1, f) == 1 &&
             fwrite(&e, sizeof(e), 1, f) == 1 &&
             (!misalign || fputc(0, f) != EOF) && fwrite(values, sizeof(values), 1, f) == 1;
    if (fclose(f) != 0) ok = 0;
    if (!ok) unlink(path);
    return ok ? 0 : -1;
}

int main(void)
{
    char valid[] = "/tmp/llm-loader-valid-XXXXXX";
    const uint64_t data_offset = sizeof(HeaderV1) + sizeof(Tensor_Entry);
    if (write_fixture(valid, data_offset, 2 * sizeof(float)) != 0)
        return 1;
    ModelFile *m = gpt2_load(valid);
    TensorStore *s = m ? load_all_tensors(m) : NULL;
    Tensor *t = tensor_store_get(s, "test.weight");
    int ok = s && s->resident_bytes == 2 * sizeof(float) && t && t->ndim == 1 && t->shape[0] == 2 && t->element_count == 2 &&
             t->dtype == LLM_DTYPE_F32 && t->storage == t->data && t->nbytes == 2 * sizeof(float) &&
             ((float *)t->data)[0] == 1.25f && ((float *)t->data)[1] == -2.5f;
    tensor_store_destroy(s);
    model_file_destroy(m);
    if (!ok) {
        fprintf(stderr, "valid v1 model fixture did not load\n");
        unlink(valid);
        return 1;
    }

    char fp16[] = "/tmp/llm-loader-fp16-XXXXXX";
    if (write_fp16_fixture(fp16, 0) != 0) return 1;
    m = gpt2_load(fp16);
    s = m ? load_all_tensors(m) : NULL;
    t = tensor_store_get(s, "test.weight");
    ok = m && m->weight_dtype == MODEL_WEIGHT_FP16 && s && s->resident_bytes == 2 * sizeof(uint16_t) &&
         t && t->dtype == LLM_DTYPE_F16 && t->data == NULL && t->storage != NULL &&
         t->owns_storage && t->element_count == 2 && t->nbytes == 2 * sizeof(uint16_t) &&
         tensor_value_f32(t, 0) == 1.25f && tensor_value_f32(t, 1) == -2.5f;
    tensor_store_destroy(s);
    model_file_destroy(m);
    unlink(fp16);
    if (!ok) {
        fprintf(stderr, "FP16 v3 storage did not load to the FP32 adapter representation\n");
        return 1;
    }
    char misaligned[] = "/tmp/llm-loader-fp16-misaligned-XXXXXX";
    if (write_fp16_fixture(misaligned, 1) != 0) return 1;
    m = gpt2_load(misaligned);
    unlink(misaligned);
    if (m) {
        model_file_destroy(m);
        fprintf(stderr, "loader accepted misaligned FP16 tensor storage\n");
        return 1;
    }
    unlink(valid);

    char unknown_arch[] = "/tmp/llm-loader-unknown-arch-XXXXXX";
    if (write_unknown_arch_fixture(unknown_arch) != 0)
        return 1;
    m = gpt2_load(unknown_arch);
    unlink(unknown_arch);
    if (!m || m->header.architecture != 73)
    {
        model_file_destroy(m);
        fprintf(stderr, "container reader rejected an unknown architecture ID\n");
        return 1;
    }
    model_file_destroy(m);

    char bad_offset[] = "/tmp/llm-loader-bad-offset-XXXXXX";
    if (write_fixture(bad_offset, UINT64_MAX - 3, 2 * sizeof(float)) != 0)
        return 1;
    m = gpt2_load(bad_offset);
    unlink(bad_offset);
    if (m)
    {
        model_file_destroy(m);
        fprintf(stderr, "loader accepted out-of-file tensor data\n");
        return 1;
    }

    char bad_size[] = "/tmp/llm-loader-bad-size-XXXXXX";
    if (write_fixture(bad_size, data_offset, sizeof(float)) != 0)
        return 1;
    m = gpt2_load(bad_size);
    unlink(bad_size);
    if (m)
    {
        model_file_destroy(m);
        fprintf(stderr, "loader accepted a tensor byte-size/shape mismatch\n");
        return 1;
    }
    puts("model loader bounds and shape checks: ok");
    return 0;
}
