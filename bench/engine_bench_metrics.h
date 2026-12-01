#ifndef ENGINE_BENCH_METRICS_H
#define ENGINE_BENCH_METRICS_H

#include <stddef.h>

typedef struct
{
    size_t sampled_tokens; /* Includes EOS/stop tokens sampled by the model. */
    size_t output_tokens;  /* Excludes EOS/stop tokens omitted from output text. */
    double first_token_seconds;
    double last_token_seconds;
    int has_first_token;
    int stopped_by_token;
} EngineBenchTokenMetrics;

static inline void engine_bench_record_token(EngineBenchTokenMetrics *m,
                                             double timestamp, int is_stop)
{
    if (!m) return;
    if (!m->has_first_token) {
        m->first_token_seconds = timestamp;
        m->has_first_token = 1;
    }
    m->last_token_seconds = timestamp;
    ++m->sampled_tokens;
    if (is_stop) m->stopped_by_token = 1;
    else ++m->output_tokens;
}

static inline int engine_bench_decode_seconds(const EngineBenchTokenMetrics *m,
                                               double *seconds_per_token)
{
    if (!m || !seconds_per_token || m->sampled_tokens < 2) return 0;
    *seconds_per_token = (m->last_token_seconds - m->first_token_seconds) /
                         (double)(m->sampled_tokens - 1);
    return 1;
}

static inline double engine_bench_tokens_per_second(size_t sampled_tokens,
                                                     double wall_seconds)
{
    return wall_seconds > 0.0 ? (double)sampled_tokens / wall_seconds : 0.0;
}

#endif
