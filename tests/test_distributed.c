/* Distributed pipeline tests on real models. Every split, in-process and over
   TCP, must give the same logits as a normal single-process run.

   Usage: test_distributed WORKER_BINARY MODEL [MODEL...]
   Missing models are skipped. */
#define _POSIX_C_SOURCE 200809L
#include "backend.h"
#include "dist/cluster.h"
#include "llm/engine.h"

#include <errno.h>
#include <math.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <time.h>
#include <unistd.h>

#define MAX_DECODE_STEPS 128
static int DECODE_STEPS = 12; /* LLMD_TEST_DECODE_STEPS overrides (timing runs) */

static int failures;
#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #c);   \
            ++failures;                                                              \
        }                                                                            \
    } while (0)

static const char *worker_binary;

static double now_ms(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static uint32_t argmax(const float *v, uint64_t n)
{
    uint32_t best = 0;
    for (uint64_t i = 1; i < n; ++i)
        if (v[i] > v[best]) best = (uint32_t)i;
    return best;
}

/* A run: prefill logits then DECODE_STEPS greedy steps, all kept. */
typedef struct
{
    float *logits; /* (DECODE_STEPS + 1) x vocab */
    uint32_t tokens[MAX_DECODE_STEPS];
    double prefill_ms, decode_ms;
} Run;

static const uint32_t prompt[] = {9, 100, 1000, 2000, 300, 42, 7, 123, 5000, 17};
#define PROMPT_N (sizeof prompt / sizeof prompt[0])

static LLM_Status run_sequence(const LLM_ArchitectureAdapterV1 *a, LLM_ArchitectureModel *m, uint64_t vocab,
                               void *exec_ctx, Run *r, LLM_Error *e)
{
    EngineExecutionScope scope = {0};
    if (exec_ctx) engine_execution_context_bind(exec_ctx, &scope);
    LLM_KVCache *cache = NULL;
    LLM_Status s = a->kv_cache->create(m, &cache, e);
    if (!s) {
        LLM_ForwardRequest req = {prompt, PROMPT_N, 1, 1, PROMPT_N, 0, 0};
        LLM_TensorBuffer out = {0};
        out.data = r->logits;
        double t0 = now_ms();
        s = a->kv_cache->prefill(m, cache, &req, &out, e);
        r->prefill_ms = now_ms() - t0;
        t0 = now_ms();
        for (int i = 0; !s && i < DECODE_STEPS; ++i) {
            r->tokens[i] = argmax(r->logits + (size_t)i * vocab, vocab);
            out.data = r->logits + (size_t)(i + 1) * vocab;
            s = a->kv_cache->decode(m, cache, r->tokens[i], PROMPT_N + i, &out, e);
        }
        r->decode_ms = now_ms() - t0;
        a->kv_cache->destroy(cache);
    }
    if (exec_ctx) engine_execution_context_restore(&scope);
    return s;
}

static int same_run(const Run *a, const Run *b, uint64_t vocab, double *max_diff)
{
    const size_t n = (size_t)(DECODE_STEPS + 1) * vocab;
    double d = 0;
    for (size_t i = 0; i < n; ++i) {
        double x = fabs((double)a->logits[i] - (double)b->logits[i]);
        if (x > d) d = x;
    }
    if (max_diff) *max_diff = d;
    return !memcmp(a->tokens, b->tokens, DECODE_STEPS * sizeof a->tokens[0]) && !memcmp(a->logits, b->logits, n * sizeof(float));
}

/* Starts llm_worker on an ephemeral port; returns its pid, port in *port. */
static pid_t start_worker(const char *model, const char *token, uint16_t *port)
{
    int fds[2];
    if (pipe(fds)) return -1;
    pid_t pid = fork();
    if (pid < 0) return -1;
    if (!pid) {
        dup2(fds[1], 2);
        close(fds[0]);
        close(fds[1]);
        if (token) execl(worker_binary, worker_binary, "--model", model, "--listen", "127.0.0.1:0", "--quiet",
                         "--timeout", "120", "--token", token, (char *)NULL);
        else execl(worker_binary, worker_binary, "--model", model, "--listen", "127.0.0.1:0", "--quiet",
                   "--timeout", "120", (char *)NULL);
        _exit(127);
    }
    close(fds[1]);
    FILE *f = fdopen(fds[0], "r");
    char line[1024];
    *port = 0;
    while (f && fgets(line, sizeof line, f)) {
        const char *at = strstr(line, " listening on ");
        if (at) {
            const char *colon = strrchr(at, ':');
            if (colon) *port = (uint16_t)atoi(colon + 1);
            break;
        }
    }
    if (f) fclose(f); /* the worker ignores SIGPIPE; --quiet keeps it from logging */
    if (!*port) {
        kill(pid, SIGTERM);
        waitpid(pid, NULL, 0);
        return -1;
    }
    return pid;
}

static void stop_worker(pid_t pid)
{
    if (pid <= 0) return;
    kill(pid, SIGTERM);
    int st;
    while (waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
}

static int open_engine(LLM_RegistrySet **regs, LLM_Engine *engine, const char *model, LLM_Error *e)
{
    *regs = llm_registry_set_create(e);
    if (!*regs || llm_register_builtin_components(*regs, e) || llm_registry_set_freeze(*regs, e)) return -1;
    LLM_DiscoveryRequest request = {LLM_API_VERSION, sizeof(request),
                                    {{model, strlen(model)}, {model, strlen(model)}, {0, 0}},
                                    {{0, 0}, {0, 0}, {0, 0}}, NULL, LLM_DISCOVERY_SKIP_TOKENIZER};
    if (llm_engine_open(*regs, &request, engine, e)) return -1;
    llm_engine_tune(engine);
    return 0;
}

/* Builds an in-process pipeline with one local endpoint per stage. */
static int local_pipeline(LLM_Engine *engine, const char *model, const char *split, uint32_t stages,
                          uint64_t vocab, uint32_t width, uint32_t layers, Run *r, Run *ref, int expect_ok)
{
    LLMD_Endpoint *eps[LLMD_MAX_STAGES] = {0};
    LLM_Error e = {0};
    LLMD_PipelinePlan plan;
    char err[200];
    int ok = 0;
    if (llmd_plan_from_split(split, layers, stages, &plan, err, sizeof err)) {
        fprintf(stderr, "split %s: %s\n", split, err);
        return -1;
    }
    for (uint32_t i = 0; i < stages; ++i)
        if (!(eps[i] = llmd_local_endpoint_create(engine, model, &e))) goto done;
    LLMD_Pipeline *p = NULL;
    if (llmd_pipeline_create(eps, &plan, vocab, width, &p, &e)) {
        fprintf(stderr, "pipeline %s: %s\n", split, e.message);
        goto done;
    }
    LLM_RuntimeSession session = llm_engine_session(engine);
    llmd_pipeline_bind_session(p, &session);
    if (run_sequence(session.adapter, session.model, vocab, NULL, r, &e) == LLM_STATUS_OK) {
        double d;
        const int same = same_run(ref, r, vocab, &d);
        printf("    split %-10s %s  decode %.2f ms/token (prefill %.1f ms)\n", split,
               same ? "bit-identical" : "DIFFERS", r->decode_ms / DECODE_STEPS, r->prefill_ms);
        if (!same) printf("      max |logit diff| %.3g\n", d);
        ok = same;
    } else {
        fprintf(stderr, "run %s: %s\n", split, e.message);
    }

    /* Reset reproduces the prefill; a decode at the wrong position is refused. */
    if (ok) {
        const LLM_KVCacheOpsV1 *kv = session.adapter->kv_cache;
        LLM_KVCache *c = NULL;
        float *tmp = malloc(vocab * sizeof(float));
        LLM_ForwardRequest req = {prompt, PROMPT_N, 1, 1, PROMPT_N, 0, 0};
        LLM_TensorBuffer out = {0};
        out.data = tmp;
        CHECK(tmp && kv->create(session.model, &c, &e) == LLM_STATUS_OK);
        if (tmp && c) {
            CHECK(kv->prefill(session.model, c, &req, &out, &e) == LLM_STATUS_OK);
            CHECK(kv->decode(session.model, c, 1, PROMPT_N + 5, &out, &e) != LLM_STATUS_OK);
            LLM_ForwardRequest late = req;
            late.position_offset = 3;
            CHECK(kv->prefill(session.model, c, &late, &out, &e) != LLM_STATUS_OK);
            CHECK(kv->reset(c) == LLM_STATUS_OK);
            CHECK(kv->prefill(session.model, c, &req, &out, &e) == LLM_STATUS_OK);
            CHECK(!memcmp(tmp, ref->logits, vocab * sizeof(float)));
            kv->destroy(c);
        }
        free(tmp);
    }
    llmd_pipeline_destroy(p);
done:
    for (uint32_t i = 0; i < stages; ++i) llmd_endpoint_destroy(eps[i]);
    return ok == expect_ok ? 0 : -1;
}

/* chunk > 0 sends the prefill in chunks. Different row counts may pick a
   different GEMM kernel, so chunked runs are checked within a tolerance. */
static int cluster_run_chunked(LLM_Engine *engine, const char *model, const char *workers, const char *token,
                               const char *split, uint64_t vocab, Run *r, Run *ref, const char *label,
                               size_t chunk)
{
    LLMD_ClusterOptions o = {workers, split, token, 60000, 0, 0};
    LLMD_Cluster *c = NULL;
    LLM_Error e = {0};
    if (llmd_cluster_open(engine, model, &o, &c, &e)) {
        fprintf(stderr, "%s: cluster open failed: %s\n", label, e.message);
        return -1;
    }
    LLM_RuntimeSession session = llm_engine_session(engine);
    llmd_cluster_bind_session(c, &session);
    if (chunk) llmd_pipeline_set_max_step_tokens(c->pipeline, chunk);
    int rc = -1;
    if (run_sequence(session.adapter, session.model, vocab, NULL, r, &e) == LLM_STATUS_OK) {
        double d;
        const int same = same_run(ref, r, vocab, &d);
        printf("    %-24s", label);
        for (uint32_t i = 0; i < c->plan.stage_count; ++i)
            printf(" [%u,%u)", c->plan.layer_begin[i], c->plan.layer_end[i]);
        printf("  %s  decode %.2f ms/token (prefill %.1f ms)\n", same ? "bit-identical" : "DIFFERS",
               r->decode_ms / DECODE_STEPS, r->prefill_ms);
        if (!same) printf("      max |logit diff| %.3g\n", d);
        rc = same || (chunk && d < 1e-2 && !memcmp(ref->tokens, r->tokens, DECODE_STEPS * sizeof r->tokens[0]))
                 ? 0 : -1;
    } else {
        fprintf(stderr, "%s: run failed: %s\n", label, e.message);
    }
    llmd_cluster_close(c);
    return rc;
}

static int cluster_run(LLM_Engine *engine, const char *model, const char *workers, const char *token,
                       const char *split, uint64_t vocab, Run *r, Run *ref, const char *label)
{
    return cluster_run_chunked(engine, model, workers, token, split, vocab, r, ref, label, 0);
}

static int expect_cluster_failure(LLM_Engine *engine, const char *model, const char *workers,
                                  const char *token, const char *needle)
{
    LLMD_ClusterOptions o = {workers, NULL, token, 60000, 0, 0};
    LLMD_Cluster *c = NULL;
    LLM_Error e = {0};
    LLM_Status s = llmd_cluster_open(engine, model, &o, &c, &e);
    if (!s) {
        llmd_cluster_close(c);
        return -1;
    }
    printf("    refused as expected: %s\n", e.message);
    return strstr(e.message, needle) ? 0 : -1;
}

static void test_model(const char *model, const char *other_model)
{
    LLM_RegistrySet *regs = NULL;
    LLM_Engine engine = {0};
    LLM_Error e = {0};
    printf("model %s\n", model);
    if (open_engine(&regs, &engine, model, &e)) {
        fprintf(stderr, "open failed: %s\n", e.message);
        ++failures;
        llm_registry_set_destroy(regs);
        return;
    }
    const LLM_ArchitectureAdapterV1 *a = engine.components.architecture;
    const LLM_PartitionOpsV1 *ops = llm_adapter_partition_ops(a);
    CHECK(ops != NULL);
    LLM_PartitionInfo info = {0};
    if (!ops || ops->describe(engine.model, &info, &e)) {
        ++failures;
        goto out;
    }
    const uint64_t vocab = info.vocabulary_size;
    const uint32_t layers = info.layer_count, width = info.activation_width;
    printf("  %u layers, width %u, vocab %llu\n", layers, width, (unsigned long long)vocab);

    /* tensor_size > 1 is reserved for tensor parallelism. */
    LLM_ShardSpec tp = {LLM_API_VERSION, sizeof tp, 0, layers, LLM_SHARD_INPUT_EMBEDDING | LLM_SHARD_OUTPUT_HEAD,
                        0, 2, NULL};
    LLM_ModelShard *shard = NULL;
    CHECK(ops->create_shard(engine.model, &tp, &shard, &e) == LLM_STATUS_UNSUPPORTED && !shard);
    LLM_ShardSpec bad = {LLM_API_VERSION, sizeof bad, 4, layers + 1, 0, 0, 1, NULL};
    CHECK(ops->create_shard(engine.model, &bad, &shard, &e) != LLM_STATUS_OK && !shard);

    Run ref = {0}, r = {0};
    ref.logits = malloc((size_t)(DECODE_STEPS + 1) * vocab * sizeof(float));
    r.logits = malloc((size_t)(DECODE_STEPS + 1) * vocab * sizeof(float));
    if (!ref.logits || !r.logits) { ++failures; goto free_runs; }
    CHECK(run_sequence(a, engine.model, vocab, engine.execution_context, &ref, &e) == LLM_STATUS_OK);
    printf("  reference (single process)       decode %.2f ms/token (prefill %.1f ms)\n",
           ref.decode_ms / DECODE_STEPS, ref.prefill_ms);

    printf("  in-process pipelines:\n");
    char split[64];
    snprintf(split, sizeof split, "%u", layers);
    CHECK(local_pipeline(&engine, model, split, 1, vocab, width, layers, &r, &ref, 1) == 0);
    snprintf(split, sizeof split, "%u,%u", layers / 2, layers - layers / 2);
    CHECK(local_pipeline(&engine, model, split, 2, vocab, width, layers, &r, &ref, 1) == 0);
    snprintf(split, sizeof split, "1,%u,1", layers - 2);
    CHECK(local_pipeline(&engine, model, split, 3, vocab, width, layers, &r, &ref, 1) == 0);
    snprintf(split, sizeof split, "%u,%u,%u", layers / 3, layers / 3 + 2, layers - 2 * (layers / 3) - 2);
    CHECK(local_pipeline(&engine, model, split, 3, vocab, width, layers, &r, &ref, 1) == 0);

    printf("  TCP workers on localhost:\n");
    uint16_t p1 = 0, p2 = 0, p3 = 0;
    pid_t w1 = start_worker(model, NULL, &p1), w2 = start_worker(model, NULL, &p2);
    pid_t w3 = start_worker(model, "s3cret", &p3);
    CHECK(w1 > 0 && w2 > 0 && w3 > 0);
    if (w1 > 0 && w2 > 0 && w3 > 0) {
        char list[128];
        snprintf(list, sizeof list, "127.0.0.1:%u,127.0.0.1:%u", p1, p2);
        CHECK(cluster_run(&engine, model, list, NULL, NULL, vocab, &r, &ref, "2 workers (planned)") == 0);
        CHECK(cluster_run_chunked(&engine, model, list, NULL, NULL, vocab, &r, &ref, "2 workers, prefill 4+4+2",
                                  4) == 0);
        snprintf(split, sizeof split, "1,%u", layers - 1);
        CHECK(cluster_run(&engine, model, list, NULL, split, vocab, &r, &ref, "2 workers (1-layer stage)") == 0);
        snprintf(list, sizeof list, "local,127.0.0.1:%u", p1);
        CHECK(cluster_run(&engine, model, list, NULL, NULL, vocab, &r, &ref, "local + 1 worker") == 0);
        snprintf(list, sizeof list, "127.0.0.1:%u,local,127.0.0.1:%u", p1, p2);
        CHECK(cluster_run(&engine, model, list, NULL, NULL, vocab, &r, &ref, "worker,local,worker") == 0);
        /* The same workers serve a new coordinator connection after the last one closed. */
        snprintf(list, sizeof list, "127.0.0.1:%u,127.0.0.1:%u", p2, p1);
        CHECK(cluster_run(&engine, model, list, NULL, NULL, vocab, &r, &ref, "workers reused") == 0);

        snprintf(list, sizeof list, "127.0.0.1:%u", p3);
        CHECK(expect_cluster_failure(&engine, model, list, NULL, "auth") == 0);
        CHECK(expect_cluster_failure(&engine, model, list, "wrong", "auth") == 0);
        CHECK(cluster_run(&engine, model, list, "s3cret", NULL, vocab, &r, &ref, "1 worker with token") == 0);
        snprintf(list, sizeof list, "local,local");
        CHECK(expect_cluster_failure(&engine, model, list, NULL, "once") == 0);
        CHECK(expect_cluster_failure(&engine, model, "127.0.0.1:1", NULL, "127.0.0.1:1") == 0);
    }
    if (other_model) {
        uint16_t po = 0;
        pid_t wo = start_worker(other_model, NULL, &po);
        CHECK(wo > 0);
        if (wo > 0) {
            char list[64];
            snprintf(list, sizeof list, "127.0.0.1:%u", po);
            CHECK(expect_cluster_failure(&engine, model, list, NULL, "different model") == 0);
        }
        stop_worker(wo);
    }
    stop_worker(w1);
    stop_worker(w2);
    stop_worker(w3);
free_runs:
    free(ref.logits);
    free(r.logits);
out:
    llm_engine_close(&engine);
    llm_registry_set_destroy(regs);
}

int main(int argc, char **argv)
{
    if (argc < 3) {
        fprintf(stderr, "usage: %s WORKER_BINARY MODEL [MODEL...]\n", argv[0]);
        return 2;
    }
    signal(SIGPIPE, SIG_IGN);
    worker_binary = argv[1];
    const char *steps = getenv("LLMD_TEST_DECODE_STEPS");
    if (steps && atoi(steps) > 0) DECODE_STEPS = atoi(steps) > MAX_DECODE_STEPS ? MAX_DECODE_STEPS : atoi(steps);
    const char *present[16];
    int n = 0;
    for (int i = 2; i < argc && n < 16; ++i) {
        struct stat st;
        if (stat(argv[i], &st) == 0) present[n++] = argv[i];
        else printf("skipping missing model %s\n", argv[i]);
    }
    for (int i = 0; i < n; ++i) test_model(present[i], n > 1 ? present[(i + 1) % n] : NULL);
    if (failures) {
        fprintf(stderr, "test_distributed: %d failure(s)\n", failures);
        return 1;
    }
    printf("test_distributed: ok (%d model(s))\n", n);
    return 0;
}
