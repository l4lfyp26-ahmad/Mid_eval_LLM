#define _POSIX_C_SOURCE 200809L
#include "../../include/dist/planner.h"

#include <errno.h>
#include <float.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void set_err(char *err, size_t n, const char *m)
{
    if (err && n) snprintf(err, n, "%s", m);
}

/* Bytes and cost of stage s covering layers [b, e). */
static uint64_t range_bytes(const LLMD_PlanInput *in, const uint64_t *prefix, uint32_t b, uint32_t e)
{
    (void)in;
    return prefix[e] - prefix[b];
}

static double stage_time(const LLMD_PlanInput *in, const uint64_t *prefix, uint32_t s, uint32_t b,
                         uint32_t e)
{
    double cost = (double)range_bytes(in, prefix, b, e);
    if (s == in->stage_count - 1) cost += (double)in->head_bytes;
    const double cap = in->capacity && in->capacity[s] > 0 ? in->capacity[s] : 1.0;
    return cost / cap;
}

static uint64_t stage_mem(const LLMD_PlanInput *in, const uint64_t *prefix, uint32_t s, uint32_t b,
                          uint32_t e)
{
    uint64_t m = range_bytes(in, prefix, b, e) +
                 (uint64_t)(e - b) * in->kv_bytes_per_token_layer * in->context_tokens;
    const int first = s == 0, last = s == in->stage_count - 1;
    if (first) m += in->embedding_bytes;
    if (last) {
        m += in->head_bytes;
        if (in->head_shares_embedding && !first) m += in->embedding_bytes;
    }
    return m;
}

static int fits(const LLMD_PlanInput *in, const uint64_t *prefix, uint32_t s, uint32_t b, uint32_t e)
{
    const uint64_t limit = in->memory_limit ? in->memory_limit[s] : 0;
    return !limit || stage_mem(in, prefix, s, b, e) <= limit;
}

void llmd_plan_estimate(const LLMD_PlanInput *in, LLMD_PipelinePlan *plan)
{
    uint64_t *prefix = calloc((size_t)in->layer_count + 1, sizeof *prefix);
    if (!prefix) return;
    for (uint32_t l = 0; l < in->layer_count; ++l) prefix[l + 1] = prefix[l] + in->layer_bytes[l];
    for (uint32_t s = 0; s < plan->stage_count; ++s) {
        plan->stage_cost[s] = stage_time(in, prefix, s, plan->layer_begin[s], plan->layer_end[s]);
        plan->stage_memory[s] = stage_mem(in, prefix, s, plan->layer_begin[s], plan->layer_end[s]);
    }
    free(prefix);
}

int llmd_plan_pipeline(const LLMD_PlanInput *in, LLMD_PipelinePlan *plan, char *err, size_t n)
{
    const uint32_t L = in ? in->layer_count : 0, S = in ? in->stage_count : 0;
    if (!in || !plan || !L || !S || !in->layer_bytes) { set_err(err, n, "invalid plan input"); return -1; }
    if (S > LLMD_MAX_STAGES) { set_err(err, n, "too many pipeline stages"); return -1; }
    if (S > L) { set_err(err, n, "more pipeline stages than layers"); return -1; }
    uint64_t *prefix = calloc((size_t)L + 1, sizeof *prefix);
    double *best = malloc((size_t)(S + 1) * (L + 1) * sizeof *best);
    uint32_t *cut = calloc((size_t)(S + 1) * (L + 1), sizeof *cut);
    if (!prefix || !best || !cut) { free(prefix); free(best); free(cut); set_err(err, n, "out of memory"); return -1; }
    for (uint32_t l = 0; l < L; ++l) prefix[l + 1] = prefix[l] + in->layer_bytes[l];
#define BEST(s, j) best[(size_t)(s) * (L + 1) + (j)]
#define CUT(s, j) cut[(size_t)(s) * (L + 1) + (j)]
    for (size_t i = 0; i < (size_t)(S + 1) * (L + 1); ++i) best[i] = DBL_MAX;
    BEST(0, 0) = 0;
    /* BEST(s, j): smallest bottleneck placing layers [0, j) on stages [0, s). */
    for (uint32_t s = 1; s <= S; ++s)
        for (uint32_t j = s; j <= L - (S - s); ++j)
            for (uint32_t i = s - 1; i < j; ++i) {
                if (BEST(s - 1, i) == DBL_MAX || !fits(in, prefix, s - 1, i, j)) continue;
                double t = stage_time(in, prefix, s - 1, i, j);
                if (t < BEST(s - 1, i)) t = BEST(s - 1, i);
                if (t < BEST(s, j)) { BEST(s, j) = t; CUT(s, j) = i; }
            }
    int rc = 0;
    if (BEST(S, L) == DBL_MAX) {
        set_err(err, n, "no layer split fits the nodes' available memory");
        rc = -1;
    } else {
        plan->stage_count = S;
        uint32_t j = L;
        for (uint32_t s = S; s >= 1; --s) {
            plan->layer_end[s - 1] = j;
            plan->layer_begin[s - 1] = CUT(s, j);
            j = CUT(s, j);
        }
        llmd_plan_estimate(in, plan);
    }
#undef BEST
#undef CUT
    free(prefix);
    free(best);
    free(cut);
    return rc;
}

int llmd_plan_from_split(const char *text, uint32_t L, uint32_t S, LLMD_PipelinePlan *plan, char *err,
                         size_t n)
{
    if (!text || !plan || !S || S > LLMD_MAX_STAGES) { set_err(err, n, "invalid split"); return -1; }
    memset(plan, 0, sizeof *plan);
    const int ranges = strchr(text, ':') != NULL;
    const char *p = text;
    uint32_t s = 0, next = 0;
    while (*p) {
        if (s >= S) { set_err(err, n, "split has more entries than workers"); return -1; }
        char *end;
        errno = 0;
        unsigned long a = strtoul(p, &end, 10);
        if (errno || end == p) { set_err(err, n, "split entries must be numbers"); return -1; }
        unsigned long b;
        if (ranges) {
            if (*end != ':') { set_err(err, n, "use begin:end ranges for every stage"); return -1; }
            p = end + 1;
            b = strtoul(p, &end, 10);
            if (errno || end == p) { set_err(err, n, "split entries must be numbers"); return -1; }
        } else {
            b = a + next;
            a = next;
        }
        if (a != next || b <= a || b > L) {
            set_err(err, n, "split stages must be contiguous, non-empty and within the model's layers");
            return -1;
        }
        plan->layer_begin[s] = (uint32_t)a;
        plan->layer_end[s] = (uint32_t)b;
        next = (uint32_t)b;
        ++s;
        if (*end == ',') ++end;
        else if (*end) { set_err(err, n, "split entries are separated by commas"); return -1; }
        p = end;
    }
    if (s != S || next != L) { set_err(err, n, "split must give one stage per worker and cover every layer"); return -1; }
    plan->stage_count = S;
    return 0;
}
