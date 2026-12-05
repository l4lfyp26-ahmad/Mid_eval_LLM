#define _POSIX_C_SOURCE 200809L
#include "../include/model_loader.h"

#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/types.h>

typedef struct __attribute__((packed))
{
    uint32_t magic, version, vocab_size, context_size, hidden_size;
    uint32_t num_layers, num_heads, num_tensor;
} Model_Header_V1;

static int validate_header(const Model_Header *h, uint32_t weight_dtype)
{
    if (h->magic != MODEL_MAGIC || (h->version < 1 || h->version > 3) ||
        !h->vocab_size || !h->context_size || !h->hidden_size || !h->num_layers ||
        !h->num_heads || h->hidden_size % h->num_heads || !h->num_tensor)
        return -1;
    if ((h->version < 3 && weight_dtype != MODEL_WEIGHT_FP32) ||
        (h->version == 3 && weight_dtype != MODEL_WEIGHT_FP16 &&
         weight_dtype != MODEL_WEIGHT_FP32))
        return -1;
    if (h->version == 1)
        return 0;
    /* The file reader validates the versioned container, not architecture
       support. Unknown architecture IDs are left for adapter discovery. */
    if (h->architecture == 1 &&
        (!h->num_kv_heads || h->num_heads % h->num_kv_heads ||
         !h->intermediate_size || !isfinite(h->rope_theta) || h->rope_theta <= 0.f ||
         !isfinite(h->norm_eps) || h->norm_eps <= 0.f))
        return -1;
    return 0;
}

static int validate_entry(const Tensor_Entry *e, uint64_t data_start,
                          uint64_t file_size, uint32_t weight_dtype)
{
    if (!memchr(e->name, '\0', sizeof(e->name)) || e->name[0] == '\0' ||
        e->dims == 0 || e->dims > MAX_DIMS || e->offset < data_start ||
        e->offset > file_size || e->nbytes > file_size - e->offset ||
        e->nbytes > SIZE_MAX)
        return -1;

    uint64_t elements = 1;
    for (uint32_t i = 0; i < e->dims; ++i)
    {
        if (!e->shape[i] || elements > UINT64_MAX / e->shape[i])
            return -1;
        elements *= e->shape[i];
    }
    const uint32_t element_bytes = weight_dtype == MODEL_WEIGHT_FP16 ? 2u : 4u;
    if ((e->offset % element_bytes) != 0 || elements > UINT64_MAX / element_bytes ||
        elements > SIZE_MAX / element_bytes ||
        e->nbytes != elements * element_bytes)
        return -1;
    return 0;
}

void *load_tensor(ModelFile *model, const Tensor_Entry *tensor)
{
    if (!model || !model->file || !tensor || tensor->nbytes > SIZE_MAX ||
        tensor->offset > model->file_size || tensor->nbytes > model->file_size - tensor->offset)
        return NULL;
    void *data = malloc((size_t)tensor->nbytes);
    if (!data)
        return NULL;
    if (fseeko(model->file, (off_t)tensor->offset, SEEK_SET) != 0) {
        fprintf(stderr, "Failed to seek to tensor %s: %s\n", tensor->name, strerror(errno));
        free(data);
        return NULL;
    }
    if (fread(data, 1, (size_t)tensor->nbytes, model->file) != (size_t)tensor->nbytes) {
        fprintf(stderr, "Failed to read tensor %s: %s\n", tensor->name, strerror(errno));
        free(data);
        return NULL;
    }
    return data;
}

TensorStore *load_all_tensors(ModelFile *model)
{
    if (!model || !model->entries)
        return NULL;
    TensorStore *store = calloc(1, sizeof(*store));
    if (!store)
        return NULL;
    store->count = model->header.num_tensor;
    store->tensors = calloc(store->count, sizeof(*store->tensors));
    if (!store->tensors)
    {
        free(store);
        return NULL;
    }
    /* Map the file once and point tensors at their bytes. Falls back to
       copying when LLM_MMAP=0 or mapping fails. */
    if (tensor_mmap_enabled() && model->file)
    {
        store->mapping = tensor_map_file(fileno(model->file), model->file_size);
        if (store->mapping) store->mapping_size = model->file_size;
    }
    for (uint32_t i = 0; i < store->count; ++i)
    {
        const Tensor_Entry *entry = &model->entries[i];
        Tensor *tensor = &store->tensors[i];
        memcpy(tensor->name, entry->name, sizeof(tensor->name));
        tensor->ndim = entry->dims;
        memcpy(tensor->shape, entry->shape, sizeof(tensor->shape));
        tensor->element_count = entry->shape[0];
        for (uint32_t d = 1; d < entry->dims; ++d)
            tensor->element_count *= entry->shape[d];
        tensor->dtype = model->weight_dtype == MODEL_WEIGHT_FP16 ? LLM_DTYPE_F16 : LLM_DTYPE_F32;
        tensor->nbytes = entry->nbytes;
        if (store->mapping)
        {
            /* gpt2_load already checked bounds and alignment. */
            tensor->storage = (unsigned char *)store->mapping + entry->offset;
            tensor->owns_storage = 0;
            store->mapped_bytes += entry->nbytes;
        }
        else
        {
            tensor->storage = load_tensor(model, entry);
            tensor->owns_storage = 1;
        }
        tensor->data = tensor->dtype == LLM_DTYPE_F32 ? tensor->storage : NULL;
        if (!tensor->storage || store->resident_bytes > UINT64_MAX - tensor->nbytes)
        {
            if (tensor->storage) { free(tensor->storage); tensor->storage = NULL; }
            tensor_store_destroy(store);
            return NULL;
        }
        store->resident_bytes += tensor->nbytes;
    }
    return store;
}

ModelFile *gpt2_load(const char *filename)
{
    if (!filename)
        return NULL;
    FILE *f = fopen(filename, "rb");
    if (!f)
    {
        fprintf(stderr, "Could not open model file '%s': %s\n", filename, strerror(errno));
        return NULL;
    }
    if (fseeko(f, 0, SEEK_END) != 0)
    {
        fclose(f);
        return NULL;
    }
    off_t length = ftello(f);
    if (length < (off_t)sizeof(Model_Header_V1) || fseeko(f, 0, SEEK_SET) != 0)
    {
        fprintf(stderr, "Model file is too short or not seekable: %s\n", filename);
        fclose(f);
        return NULL;
    }

    ModelFile *model = calloc(1, sizeof(*model));
    if (!model)
    {
        fclose(f);
        return NULL;
    }
    model->file = f;
    model->file_size = (uint64_t)length;

    Model_Header_V1 v1;
    if (fread(&v1, sizeof(v1), 1, f) != 1)
        goto invalid;
    model->header.magic = v1.magic;
    model->header.version = v1.version;
    model->header.vocab_size = v1.vocab_size;
    model->header.context_size = v1.context_size;
    model->header.hidden_size = v1.hidden_size;
    model->header.num_layers = v1.num_layers;
    model->header.num_heads = v1.num_heads;
    model->header.num_tensor = v1.num_tensor;
    model->header.architecture = 0;
    model->weight_dtype = MODEL_WEIGHT_FP32;

    if (model->header.version == 2 || model->header.version == 3)
    {
        const uint64_t v2_extra = sizeof(Model_Header) - sizeof(Model_Header_V1);
        if (model->file_size < sizeof(Model_Header) ||
            fread((char *)&model->header + sizeof(Model_Header_V1), 1, (size_t)v2_extra, f) != v2_extra)
            goto invalid;
    }
    if (model->header.version == 3 &&
        fread(&model->weight_dtype, sizeof(model->weight_dtype), 1, f) != 1)
        goto invalid;
    if (validate_header(&model->header, model->weight_dtype) != 0)
    {
        fprintf(stderr, "Invalid or unsupported model header in %s\n", filename);
        goto invalid;
    }

    const uint64_t header_size = model->header.version == 1 ? sizeof(Model_Header_V1) :
                                 model->header.version == MODEL_FORMAT_VERSION_FP16 ? sizeof(Model_Header_V3) : sizeof(Model_Header);
    const uint64_t count = model->header.num_tensor;
    if (count > (model->file_size - header_size) / sizeof(Tensor_Entry))
    {
        fprintf(stderr, "Tensor table is truncated in %s\n", filename);
        goto invalid;
    }
    const uint64_t data_start = header_size + count * sizeof(Tensor_Entry);
    model->entries = calloc(model->header.num_tensor, sizeof(*model->entries));
    if (!model->entries || fread(model->entries, sizeof(*model->entries), model->header.num_tensor, f) != model->header.num_tensor)
        goto invalid;

    for (uint32_t i = 0; i < model->header.num_tensor; ++i)
    {
        const Tensor_Entry *a = &model->entries[i];
        if (validate_entry(a, data_start, model->file_size, model->weight_dtype) != 0)
        {
            fprintf(stderr, "Invalid tensor metadata at table entry %u in %s\n", i, filename);
            goto invalid;
        }
        for (uint32_t j = 0; j < i; ++j)
        {
            const Tensor_Entry *b = &model->entries[j];
            if (strcmp(a->name, b->name) == 0 ||
                (a->offset < b->offset + b->nbytes && b->offset < a->offset + a->nbytes))
            {
                fprintf(stderr, "Duplicate tensor name or overlapping tensor data in %s\n", filename);
                goto invalid;
            }
        }
    }
    return model;

invalid:
    model_file_destroy(model);
    return NULL;
}

void model_file_destroy(ModelFile *model)
{
    if (!model)
        return;
    free(model->entries);
    if (model->file)
        fclose(model->file);
    free(model);
}

void tensor_store_destroy(TensorStore *store)
{
    if (!store)
        return;
    for (uint32_t i = 0; i < store->count; ++i)
        if (store->tensors[i].owns_storage)
            free(store->tensors[i].storage);
    free(store->tensors);
    tensor_store_release_mapping(store);
    free(store);
}
