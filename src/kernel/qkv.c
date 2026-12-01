#include "../../include/kernel/qkv.h"

void split_qkv(
    const float *input,
    float *q,
    float *k,
    float *v,
    size_t seq_len,
    size_t hidden_size
)
{
    for (size_t i = 0; i < seq_len; i++) {

        const float *row =
            input + i * 3 * hidden_size;

        float *q_row =
            q + i * hidden_size;

        float *k_row =
            k + i * hidden_size;

        float *v_row =
            v + i * hidden_size;

        for (size_t j = 0; j < hidden_size; j++) {
            q_row[j] = row[j];
            k_row[j] = row[hidden_size + j];
            v_row[j] = row[2 * hidden_size + j];
        }
    }
}