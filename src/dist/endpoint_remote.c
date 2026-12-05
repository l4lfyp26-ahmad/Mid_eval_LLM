/* Remote endpoint: endpoint operations sent to a worker over an LLMD
   channel, one request at a time per connection. */
#define _POSIX_C_SOURCE 200809L
#include "../../include/dist/endpoint.h"

#include <stdlib.h>
#include <string.h>
#include <time.h>

typedef struct
{
    LLMD_Channel channel;
    void *buffer;
    size_t capacity;
    uint64_t next_request;
} RemoteImpl;

static void set_error(LLM_Error *e, LLM_Status s, const char *m)
{
    if (!e) return;
    e->code = s;
    snprintf(e->message, sizeof e->message, "%s", m ? m : "");
}

static double now_seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return (double)t.tv_sec + (double)t.tv_nsec * 1e-9;
}

/* ------------------------------------------------------------ text codecs */

void llmd_spec_to_text(const LLM_ShardSpec *s, uint64_t fingerprint, LLMD_Text *t)
{
    llmd_text_add(t, "layer_begin", "%u", s->layer_begin);
    llmd_text_add(t, "layer_end", "%u", s->layer_end);
    llmd_text_add(t, "roles", "%u", s->roles);
    llmd_text_add(t, "tensor_rank", "%u", s->tensor_rank);
    llmd_text_add(t, "tensor_size", "%u", s->tensor_size);
    llmd_text_add(t, "fingerprint", "%llu", (unsigned long long)fingerprint);
}

int llmd_spec_from_text(const char *text, size_t len, LLM_ShardSpec *s, uint64_t *fingerprint)
{
    uint64_t b, e, r, tr, ts, fp;
    if (llmd_text_get_u64(text, len, "layer_begin", &b) || llmd_text_get_u64(text, len, "layer_end", &e) ||
        llmd_text_get_u64(text, len, "roles", &r) || llmd_text_get_u64(text, len, "tensor_rank", &tr) ||
        llmd_text_get_u64(text, len, "tensor_size", &ts) ||
        llmd_text_get_u64(text, len, "fingerprint", &fp) || b > UINT32_MAX || e > UINT32_MAX ||
        r > UINT32_MAX || tr > UINT32_MAX || ts > UINT32_MAX)
        return -1;
    memset(s, 0, sizeof *s);
    s->abi_version = LLM_API_VERSION;
    s->struct_size = sizeof *s;
    s->layer_begin = (uint32_t)b;
    s->layer_end = (uint32_t)e;
    s->roles = (uint32_t)r;
    s->tensor_rank = (uint32_t)tr;
    s->tensor_size = (uint32_t)ts;
    *fingerprint = fp;
    return 0;
}

void llmd_info_to_text(const LLMD_NodeInfo *i, LLMD_Text *t)
{
    llmd_text_add(t, "adapter", "%s", i->adapter);
    llmd_text_add(t, "fingerprint", "%llu", (unsigned long long)i->fingerprint);
    llmd_text_add(t, "file_size", "%llu", (unsigned long long)i->file_size);
    llmd_text_add(t, "layer_count", "%u", i->layer_count);
    llmd_text_add(t, "activation_width", "%u", i->activation_width);
    llmd_text_add(t, "vocabulary_size", "%llu", (unsigned long long)i->vocabulary_size);
    llmd_text_add(t, "physical_cores", "%u", i->physical_cores);
    llmd_text_add(t, "logical_cpus", "%u", i->logical_cpus);
    llmd_text_add(t, "memory_available", "%llu", (unsigned long long)i->memory_available);
    llmd_text_add(t, "byte_order", "%s", llmd_host_little_endian() ? "little" : "big");
}

int llmd_info_from_text(const char *text, size_t len, LLMD_NodeInfo *i)
{
    uint64_t lc, w, cores, cpus;
    char order[16];
    if (llmd_text_get(text, len, "adapter", i->adapter, sizeof i->adapter) ||
        llmd_text_get_u64(text, len, "fingerprint", &i->fingerprint) ||
        llmd_text_get_u64(text, len, "file_size", &i->file_size) ||
        llmd_text_get_u64(text, len, "layer_count", &lc) ||
        llmd_text_get_u64(text, len, "activation_width", &w) ||
        llmd_text_get_u64(text, len, "vocabulary_size", &i->vocabulary_size) ||
        llmd_text_get_u64(text, len, "physical_cores", &cores) ||
        llmd_text_get_u64(text, len, "logical_cpus", &cpus) ||
        llmd_text_get_u64(text, len, "memory_available", &i->memory_available) ||
        llmd_text_get(text, len, "byte_order", order, sizeof order) || lc > UINT32_MAX ||
        w > UINT32_MAX || cores > UINT32_MAX || cpus > UINT32_MAX)
        return -1;
    i->layer_count = (uint32_t)lc;
    i->activation_width = (uint32_t)w;
    i->physical_cores = (uint32_t)cores;
    i->logical_cpus = (uint32_t)cpus;
    return strcmp(order, llmd_host_little_endian() ? "little" : "big") ? -2 : 0;
}

/* ------------------------------------------------------------- requests */

/* Sends one request and waits for the reply. */
static LLM_Status roundtrip(LLMD_Endpoint *ep, LLMD_Header *h, const void *payload,
                            LLMD_Header *reply, uint64_t max_payload, LLM_Error *e)
{
    RemoteImpl *r = ep->impl;
    char err[200];
    h->request = ++r->next_request;
    if (llmd_send(&r->channel, h, payload, err, sizeof err) ||
        llmd_recv(&r->channel, reply, &r->buffer, &r->capacity, max_payload, err, sizeof err)) {
        set_error(e, LLM_STATUS_IO_ERROR, err);
        return LLM_STATUS_IO_ERROR;
    }
    if (reply->type == LLMD_ERROR) {
        char msg[256];
        snprintf(msg, sizeof msg, "worker %s: %s", ep->info.name,
                 reply->payload_kind == LLMD_PAYLOAD_TEXT && reply->payload_bytes ? (char *)r->buffer
                                                                                  : "error");
        LLM_Status st = reply->status > 0 && reply->status <= LLM_STATUS_REGISTRY_FROZEN
                            ? (LLM_Status)reply->status : LLM_STATUS_INTERNAL_ERROR;
        set_error(e, st, msg);
        return st;
    }
    if (reply->request != h->request) {
        set_error(e, LLM_STATUS_IO_ERROR, "worker reply does not match the request");
        return LLM_STATUS_IO_ERROR;
    }
    return LLM_STATUS_OK;
}

static LLM_Status expect(const LLMD_Header *reply, uint16_t type, LLM_Error *e)
{
    if (reply->type == type) return LLM_STATUS_OK;
    char msg[96];
    snprintf(msg, sizeof msg, "unexpected %s reply from worker", llmd_message_name(reply->type));
    set_error(e, LLM_STATUS_IO_ERROR, msg);
    return LLM_STATUS_IO_ERROR;
}

static LLM_Status remote_load(LLMD_Endpoint *ep, const LLM_ShardSpec *spec, LLM_Error *e)
{
    LLMD_Text t = {0};
    llmd_spec_to_text(spec, ep->info.fingerprint, &t);
    if (t.failed) { llmd_text_free(&t); return LLM_STATUS_OUT_OF_MEMORY; }
    LLMD_Header h, reply;
    llmd_header_init(&h, LLMD_LOAD_SHARD);
    h.payload_kind = LLMD_PAYLOAD_TEXT;
    h.payload_bytes = t.length;
    ep->loaded = 0;
    LLM_Status s = roundtrip(ep, &h, t.data, &reply, LLMD_MAX_TEXT_PAYLOAD, e);
    llmd_text_free(&t);
    if (!s) s = expect(&reply, LLMD_SHARD_READY, e);
    if (!s) { ep->spec = *spec; ep->loaded = 1; }
    return s;
}

static LLM_Status simple(LLMD_Endpoint *ep, uint16_t type, uint64_t session, LLM_Error *e)
{
    LLMD_Header h, reply;
    llmd_header_init(&h, (LLMD_MessageType)type);
    h.session = session;
    LLM_Status s = roundtrip(ep, &h, NULL, &reply, LLMD_MAX_TEXT_PAYLOAD, e);
    return s ? s : expect(&reply, LLMD_OK, e);
}

static void remote_unload(LLMD_Endpoint *ep) { ep->loaded = 0; }
static LLM_Status remote_open(LLMD_Endpoint *ep, uint64_t s, LLM_Error *e) { return simple(ep, LLMD_SESSION_OPEN, s, e); }
static LLM_Status remote_reset(LLMD_Endpoint *ep, uint64_t s, LLM_Error *e) { return simple(ep, LLMD_SESSION_RESET, s, e); }
static LLM_Status remote_close(LLMD_Endpoint *ep, uint64_t s, LLM_Error *e) { return simple(ep, LLMD_SESSION_CLOSE, s, e); }

static LLM_Status remote_forward(LLMD_Endpoint *ep, uint64_t session, const LLM_ShardInput *in,
                                 LLM_ShardOutput *out, LLM_Error *e)
{
    RemoteImpl *r = ep->impl;
    if (!ep->loaded || !in || !out || !in->token_count || in->token_count > UINT32_MAX) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "invalid remote forward");
        return LLM_STATUS_INVALID_ARGUMENT;
    }
    LLMD_Header h, reply;
    llmd_header_init(&h, LLMD_FORWARD);
    h.session = session;
    h.position = in->position;
    h.count = (uint32_t)in->token_count;
    const void *payload;
    if (ep->spec.roles & LLM_SHARD_INPUT_EMBEDDING) {
        if (!in->token_ids) { set_error(e, LLM_STATUS_INVALID_ARGUMENT, "embedding shard needs token ids"); return LLM_STATUS_INVALID_ARGUMENT; }
        h.payload_kind = LLMD_PAYLOAD_TOKENS;
        h.payload_bytes = (uint64_t)in->token_count * 4u;
        payload = in->token_ids;   /* host is little-endian (checked at HELLO) */
    } else {
        const LLM_ActivationTensor *a = &in->activations;
        if (a->dtype != LLM_DTYPE_F32 || a->rows != in->token_count || !a->cols ||
            a->cols > UINT32_MAX || !a->data) {
            set_error(e, LLM_STATUS_INVALID_ARGUMENT, "invalid input activations");
            return LLM_STATUS_INVALID_ARGUMENT;
        }
        h.payload_kind = LLMD_PAYLOAD_TENSOR;
        h.dtype = LLM_DTYPE_F32;
        h.rows = (uint32_t)a->rows;
        h.cols = (uint32_t)a->cols;
        h.payload_bytes = a->rows * a->cols * sizeof(float);
        payload = a->data;
    }
    const int head = (ep->spec.roles & LLM_SHARD_OUTPUT_HEAD) != 0;
    const uint64_t expect_bytes = head ? ep->info.vocabulary_size * sizeof(float)
                                       : (uint64_t)in->token_count * ep->info.activation_width * sizeof(float);
    const double t0 = now_seconds();
    LLM_Status s = roundtrip(ep, &h, payload, &reply, expect_bytes, e);
    ep->stats.forward_seconds += now_seconds() - t0;
    ep->stats.forward_calls++;
    ep->stats.tokens += in->token_count;
    if (s) return s;
    if ((s = expect(&reply, LLMD_RESULT, e))) return s;
    if (reply.payload_kind != LLMD_PAYLOAD_TENSOR || reply.dtype != LLM_DTYPE_F32 ||
        reply.payload_bytes != expect_bytes) {
        set_error(e, LLM_STATUS_IO_ERROR, "worker result has an unexpected shape");
        return LLM_STATUS_IO_ERROR;
    }
    if (head) {
        if (!out->logits || out->logits_capacity < ep->info.vocabulary_size) {
            set_error(e, LLM_STATUS_INVALID_ARGUMENT, "logits buffer is too small");
            return LLM_STATUS_INVALID_ARGUMENT;
        }
        memcpy(out->logits, r->buffer, (size_t)expect_bytes);
    } else {
        LLM_ActivationTensor *a = &out->activations;
        if (!a->data || a->capacity_bytes < expect_bytes) {
            set_error(e, LLM_STATUS_INVALID_ARGUMENT, "activation buffer is too small");
            return LLM_STATUS_INVALID_ARGUMENT;
        }
        memcpy(a->data, r->buffer, (size_t)expect_bytes);
        a->dtype = LLM_DTYPE_F32;
        a->rows = reply.rows;
        a->cols = reply.cols;
    }
    return LLM_STATUS_OK;
}

static void remote_destroy(LLMD_Endpoint *ep)
{
    RemoteImpl *r = ep->impl;
    /* Closing the connection tells the worker to drop the shard. */
    llmd_close(&r->channel);
    free(r->buffer);
    free(r);
    free(ep);
}

static const LLMD_EndpointOps remote_ops = {remote_load, remote_unload, remote_open, remote_reset,
                                            remote_close, remote_forward, remote_destroy};

LLMD_Endpoint *llmd_remote_endpoint_connect(const char *address, const char *token, int timeout_ms,
                                            LLM_Error *e)
{
    char host[256], err[200];
    uint16_t port;
    if (llmd_parse_address(address, NULL, host, sizeof host, &port) || !port) {
        set_error(e, LLM_STATUS_INVALID_ARGUMENT, "worker address must be host:port");
        return NULL;
    }
    LLMD_Endpoint *ep = calloc(1, sizeof *ep);
    RemoteImpl *r = calloc(1, sizeof *r);
    if (!ep || !r) { free(ep); free(r); set_error(e, LLM_STATUS_OUT_OF_MEMORY, "out of memory"); return NULL; }
    r->channel.fd = -1;
    ep->ops = &remote_ops;
    ep->impl = r;
    ep->channel = &r->channel;
    snprintf(ep->info.name, sizeof ep->info.name, "%s", address);
    if (llmd_connect(host, port, timeout_ms, &r->channel, err, sizeof err)) {
        set_error(e, LLM_STATUS_IO_ERROR, err);
        remote_destroy(ep);
        return NULL;
    }
    LLMD_Text t = {0};
    llmd_text_add(&t, "protocol", "%u", LLMD_VERSION);
    llmd_text_add(&t, "byte_order", "%s", llmd_host_little_endian() ? "little" : "big");
    llmd_text_add(&t, "token", "%s", token ? token : "");
    LLMD_Header h, reply;
    llmd_header_init(&h, LLMD_HELLO);
    h.payload_kind = LLMD_PAYLOAD_TEXT;
    h.payload_bytes = t.length;
    LLM_Status s = t.failed ? LLM_STATUS_INVALID_ARGUMENT
                            : roundtrip(ep, &h, t.data, &reply, LLMD_MAX_TEXT_PAYLOAD, e);
    llmd_text_free(&t);
    if (!s) s = expect(&reply, LLMD_WELCOME, e);
    if (!s) {
        const int rc = llmd_info_from_text(r->buffer, (size_t)reply.payload_bytes, &ep->info);
        snprintf(ep->info.name, sizeof ep->info.name, "%s", address);
        if (rc) {
            set_error(e, LLM_STATUS_UNSUPPORTED, rc == -2 ? "worker has a different byte order"
                                                          : "malformed worker WELCOME message");
            s = LLM_STATUS_UNSUPPORTED;
        }
    }
    if (s) { remote_destroy(ep); return NULL; }
    return ep;
}
