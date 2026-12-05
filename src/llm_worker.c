/* llm_worker: hosts model shards for `llm_loader --workers`.

   Usage: llm_worker --model PATH --listen [HOST:]PORT [--token SECRET]
                     [--timeout SECONDS] [--once] [--quiet]
   The token can also come from LLM_DIST_TOKEN. HOST defaults to 127.0.0.1;
   use 0.0.0.0 to accept other machines, together with a token. */
#define _POSIX_C_SOURCE 200809L
#include "llm/engine.h"
#include "dist/endpoint.h"

#include <errno.h>
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static void usage(const char *p)
{
    fprintf(stderr,
            "Usage: %s --model PATH --listen [HOST:]PORT [--token SECRET] [--timeout SECONDS] [--once] [--quiet]\n"
            "  Hosts model shards for `llm_loader --workers HOST:PORT,...`.\n"
            "  HOST defaults to 127.0.0.1; use 0.0.0.0 to accept remote coordinators.\n"
            "  --token (or LLM_DIST_TOKEN) requires coordinators to present the same secret.\n"
            "  --timeout drops a coordinator that stays silent this long (default 600 s).\n"
            "  --once exits after the first coordinator disconnects.\n",
            p);
}

int main(int argc, char **argv)
{
    const char *model = NULL, *listen_at = NULL, *token = getenv("LLM_DIST_TOKEN");
    int once = 0, verbose = 1;
    long timeout_s = 600;
    for (int i = 1; i < argc; ++i) {
        const char *a = argv[i];
        if (!strcmp(a, "--model") && i + 1 < argc) model = argv[++i];
        else if (!strcmp(a, "--listen") && i + 1 < argc) listen_at = argv[++i];
        else if (!strcmp(a, "--token") && i + 1 < argc) token = argv[++i];
        else if (!strcmp(a, "--timeout") && i + 1 < argc) {
            char *end;
            errno = 0;
            timeout_s = strtol(argv[++i], &end, 10);
            if (errno || *end || timeout_s < 0 || timeout_s > 86400) { usage(argv[0]); return 2; }
        } else if (!strcmp(a, "--once")) once = 1;
        else if (!strcmp(a, "--quiet")) verbose = 0;
        else { usage(argv[0]); return !strcmp(a, "--help") ? 0 : 2; }
    }
    if (!model || !listen_at) { usage(argv[0]); return 2; }
    if (!llmd_host_little_endian()) { fprintf(stderr, "llm_worker requires a little-endian host\n"); return 1; }
    char host[256];
    uint16_t port;
    if (llmd_parse_address(listen_at, "127.0.0.1", host, sizeof host, &port)) {
        fprintf(stderr, "Invalid --listen address: %s\n", listen_at);
        return 2;
    }
    signal(SIGPIPE, SIG_IGN);

    LLM_Error error = {0};
    LLM_RegistrySet *registries = llm_registry_set_create(&error);
    if (!registries || llm_register_builtin_components(registries, &error) ||
        llm_registry_set_freeze(registries, &error)) {
        fprintf(stderr, "Component registration failed: %s\n", error.message);
        llm_registry_set_destroy(registries);
        return 1;
    }
    LLM_DiscoveryRequest request = {LLM_API_VERSION, sizeof(request),
                                    {{model, strlen(model)}, {model, strlen(model)}, {0, 0}},
                                    {{0, 0}, {0, 0}, {0, 0}}, NULL, LLM_DISCOVERY_SKIP_TOKENIZER};
    LLM_Engine engine = {0};
    if (llm_engine_open(registries, &request, &engine, &error)) {
        fprintf(stderr, "Model loading failed: %s\n", error.message);
        llm_registry_set_destroy(registries);
        return 1;
    }
    llm_engine_tune(&engine);
    LLMD_Endpoint *local = llmd_local_endpoint_create(&engine, model, &error);
    if (!local) {
        fprintf(stderr, "Cannot host shards of this model: %s\n", error.message);
        llm_engine_close(&engine);
        llm_registry_set_destroy(registries);
        return 1;
    }
    char err[200];
    uint16_t bound = 0;
    int lfd = llmd_listen(host, port, &bound, err, sizeof err);
    if (lfd < 0) {
        fprintf(stderr, "%s\n", err);
        llmd_endpoint_destroy(local);
        llm_engine_close(&engine);
        llm_registry_set_destroy(registries);
        return 1;
    }
    const int loopback = !strcmp(host, "127.0.0.1") || !strcmp(host, "::1") || !strcmp(host, "localhost");
    if (!loopback && (!token || !*token))
        fprintf(stderr, "warning: listening on %s without --token; anyone who can reach this port can use the worker\n", host);
    fprintf(stderr, "llm_worker: %s (%s, %u layers) listening on %s:%u\n", model, local->info.adapter,
            local->info.layer_count, host, bound);
    fflush(stderr);
    LLMD_WorkerOptions opt = {token, verbose, stderr};
    int shutdown = 0;
    while (!shutdown) {
        LLMD_Channel ch;
        if (llmd_accept(lfd, &ch, (int)(timeout_s * 1000))) {
            fprintf(stderr, "accept failed: %s\n", strerror(errno));
            break;
        }
        llmd_worker_serve(local, &ch, &opt, &shutdown);
        if (verbose) fprintf(stderr, "worker: %s disconnected\n", ch.peer);
        llmd_close(&ch);
        if (once) break;
    }
    close(lfd);
    llmd_endpoint_destroy(local);
    llm_engine_close(&engine);
    llm_registry_set_destroy(registries);
    return 0;
}
