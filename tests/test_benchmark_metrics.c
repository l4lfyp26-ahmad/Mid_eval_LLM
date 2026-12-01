#include "../bench/engine_bench_metrics.h"

#include <math.h>
#include <stdio.h>

int main(void)
{
    EngineBenchTokenMetrics zero = {0};
    double decode = -1.0;
    if (zero.sampled_tokens || zero.output_tokens || zero.has_first_token ||
        engine_bench_decode_seconds(&zero, &decode) ||
        engine_bench_tokens_per_second(0, 0.5) != 0.0) {
        fputs("zero-token run metrics are not handled safely\n", stderr);
        return 1;
    }

    EngineBenchTokenMetrics eos = {0};
    engine_bench_record_token(&eos, 1.0, 1);
    if (eos.sampled_tokens != 1 || eos.output_tokens != 0 ||
        !eos.has_first_token || !eos.stopped_by_token ||
        engine_bench_decode_seconds(&eos, &decode) ||
        fabs(engine_bench_tokens_per_second(eos.sampled_tokens, 0.5) - 2.0) > 1e-12) {
        fputs("early-stop token metrics are incorrect\n", stderr);
        return 1;
    }

    EngineBenchTokenMetrics normal = {0};
    engine_bench_record_token(&normal, 2.0, 0);
    engine_bench_record_token(&normal, 2.2, 0);
    engine_bench_record_token(&normal, 2.4, 0);
    if (normal.sampled_tokens != 3 || normal.output_tokens != 3 ||
        normal.stopped_by_token || !engine_bench_decode_seconds(&normal, &decode) ||
        fabs(decode - 0.2) > 1e-12) {
        fputs("normal generation token metrics are incorrect\n", stderr);
        return 1;
    }

    puts("benchmark metrics: normal tokens, early EOS, and zero-token runs: ok");
    return 0;
}
