/* Worker loop: serves a local endpoint over one LLMD channel. It loads
   whatever shard it is told to and knows nothing about other workers. */
#define _POSIX_C_SOURCE 200809L
#include "../../include/dist/endpoint.h"

#include <stdarg.h>
#include <stdlib.h>
#include <string.h>

static void logf_(const LLMD_WorkerOptions *o, const char *fmt, ...)
{
    if (!o || !o->verbose) return;
    FILE *f = o->log ? o->log : stderr;
    va_list ap;
    va_start(ap, fmt);
    fputs("worker: ", f);
    vfprintf(f, fmt, ap);
    fputc('\n', f);
    va_end(ap);
}

static int reply_simple(LLMD_Channel *ch, const LLMD_Header *req, uint16_t type)
{
    LLMD_Header h;
    char err[128];
    llmd_header_init(&h, (LLMD_MessageType)type);
    h.session = req->session;
    h.request = req->request;
    return llmd_send(ch, &h, NULL, err, sizeof err);
}

static int reply_text(LLMD_Channel *ch, const LLMD_Header *req, uint16_t type, const LLMD_Text *t)
{
    LLMD_Header h;
    char err[128];
    llmd_header_init(&h, (LLMD_MessageType)type);
    h.session = req->session;
    h.request = req->request;
    h.payload_kind = LLMD_PAYLOAD_TEXT;
    h.payload_bytes = t->length;
    return llmd_send(ch, &h, t->data, err, sizeof err);
}

static int reply_error(LLMD_Channel *ch, const LLMD_Header *req, LLM_Status status, const char *msg)
{
    LLMD_Header h;
    char err[128];
    llmd_header_init(&h, LLMD_ERROR);
    h.session = req->session;
    h.request = req->request;
    h.status = (int32_t)(status ? status : LLM_STATUS_INTERNAL_ERROR);
    h.payload_kind = LLMD_PAYLOAD_TEXT;
    const size_t len = msg ? strnlen(msg, 255) : 0;
    h.payload_bytes = len;
    return llmd_send(ch, &h, msg, err, sizeof err);
}

/* Constant-time comparison so a network peer cannot probe the token. */
static int token_equal(const char *a, const char *b)
{
    const size_t la = strlen(a), lb = strlen(b);
    unsigned char diff = (unsigned char)(la != lb);
    for (size_t i = 0; i < la; ++i) diff |= (unsigned char)(a[i] ^ b[i % (lb ? lb : 1)]);
    return diff == 0;
}

int llmd_worker_serve(LLMD_Endpoint *ep, LLMD_Channel *ch, const LLMD_WorkerOptions *opt,
                      int *shutdown)
{
    void *buf = NULL;
    size_t cap = 0;
    float *act_out = NULL, *logits = NULL;
    size_t act_cap = 0;
    int greeted = 0, rc = 0;
    char err[200];
    const uint64_t width = ep->info.activation_width, vocab = ep->info.vocabulary_size;
    /* Largest legal request, so a peer can't make the worker allocate more. */
    const uint64_t max_tokens = LLMD_MAX_STEP_TOKENS;
    const uint64_t max_payload = max_tokens * width * sizeof(float);
    logits = malloc((size_t)vocab * sizeof(float));
    if (!logits) return -1;
    for (;;) {
        LLMD_Header h;
        if (llmd_recv(ch, &h, &buf, &cap, greeted ? max_payload : LLMD_MAX_TEXT_PAYLOAD, err, sizeof err)) {
            logf_(opt, "%s: %s", ch->peer, err);
            break;
        }
        if (!greeted && h.type != LLMD_HELLO) {
            reply_error(ch, &h, LLM_STATUS_INVALID_ARGUMENT, "HELLO required first");
            rc = -1;
            break;
        }
        LLM_Error e = {0};
        LLM_Status st = LLM_STATUS_OK;
        switch (h.type) {
        case LLMD_HELLO: {
            char proto[16] = "", order[16] = "", token[256] = "";
            const size_t n = (size_t)h.payload_bytes;
            if (h.payload_kind != LLMD_PAYLOAD_TEXT || llmd_text_get(buf, n, "protocol", proto, sizeof proto) ||
                llmd_text_get(buf, n, "byte_order", order, sizeof order)) {
                reply_error(ch, &h, LLM_STATUS_INVALID_ARGUMENT, "malformed HELLO");
                rc = -1;
                goto done;
            }
            if (llmd_text_get(buf, n, "token", token, sizeof token)) token[0] = 0; /* optional */
            if (strtoul(proto, NULL, 10) != LLMD_VERSION ||
                strcmp(order, llmd_host_little_endian() ? "little" : "big")) {
                reply_error(ch, &h, LLM_STATUS_UNSUPPORTED, "protocol version or byte order mismatch");
                rc = -1;
                goto done;
            }
            if (opt && opt->auth_token && opt->auth_token[0] && !token_equal(token, opt->auth_token)) {
                logf_(opt, "%s: rejected (bad token)", ch->peer);
                reply_error(ch, &h, LLM_STATUS_INVALID_ARGUMENT, "authentication failed");
                rc = -1;
                goto done;
            }
            LLMD_Text t = {0};
            llmd_info_to_text(&ep->info, &t);
            int bad = t.failed || reply_text(ch, &h, LLMD_WELCOME, &t);
            llmd_text_free(&t);
            if (bad) goto done;
            greeted = 1;
            logf_(opt, "%s: connected", ch->peer);
            continue;
        }
        case LLMD_LOAD_SHARD: {
            LLM_ShardSpec spec;
            uint64_t fp;
            if (h.payload_kind != LLMD_PAYLOAD_TEXT ||
                llmd_spec_from_text(buf, (size_t)h.payload_bytes, &spec, &fp)) {
                st = LLM_STATUS_INVALID_ARGUMENT;
                snprintf(e.message, sizeof e.message, "malformed shard specification");
            } else if (fp != ep->info.fingerprint) {
                st = LLM_STATUS_INVALID_MODEL;
                snprintf(e.message, sizeof e.message, "coordinator and worker model files differ");
            } else {
                st = ep->ops->load(ep, &spec, &e);
            }
            if (st) break;
            logf_(opt, "loaded shard layers [%u,%u) roles %u", spec.layer_begin, spec.layer_end, spec.roles);
            LLMD_Text t = {0};
            llmd_text_add(&t, "layer_begin", "%u", spec.layer_begin);
            llmd_text_add(&t, "layer_end", "%u", spec.layer_end);
            int bad = t.failed || reply_text(ch, &h, LLMD_SHARD_READY, &t);
            llmd_text_free(&t);
            if (bad) goto done;
            continue;
        }
        case LLMD_SESSION_OPEN: st = ep->ops->session_open(ep, h.session, &e); break;
        case LLMD_SESSION_RESET: st = ep->ops->session_reset(ep, h.session, &e); break;
        case LLMD_SESSION_CLOSE: st = ep->ops->session_close(ep, h.session, &e); break;
        case LLMD_PING:
            if (reply_simple(ch, &h, LLMD_PONG)) goto done;
            continue;
        case LLMD_SHUTDOWN:
            if (shutdown) *shutdown = 1;
            reply_simple(ch, &h, LLMD_OK);
            goto done;
        case LLMD_FORWARD: {
            if (!ep->loaded) { st = LLM_STATUS_INVALID_ARGUMENT; snprintf(e.message, sizeof e.message, "no shard is loaded"); break; }
            const int embed = (ep->spec.roles & LLM_SHARD_INPUT_EMBEDDING) != 0;
            const int head = (ep->spec.roles & LLM_SHARD_OUTPUT_HEAD) != 0;
            const uint64_t n = h.count;
            LLM_ShardInput in = {0};
            in.position = h.position;
            in.token_count = (size_t)n;
            if (embed) {
                if (h.payload_kind != LLMD_PAYLOAD_TOKENS || !n || n > max_tokens) {
                    st = LLM_STATUS_INVALID_ARGUMENT;
                    snprintf(e.message, sizeof e.message, "embedding shard expects token ids");
                    break;
                }
                in.token_ids = buf;
            } else {
                if (h.payload_kind != LLMD_PAYLOAD_TENSOR || h.dtype != LLM_DTYPE_F32 || h.rows != n ||
                    h.cols != width || !n) {
                    st = LLM_STATUS_INVALID_ARGUMENT;
                    snprintf(e.message, sizeof e.message, "activations must be F32 [count x %llu]",
                             (unsigned long long)width);
                    break;
                }
                in.activations = (LLM_ActivationTensor){LLM_DTYPE_F32, n, width, buf, h.payload_bytes};
            }
            LLM_ShardOutput out = {0};
            if (head) {
                out.logits = logits;
                out.logits_capacity = (size_t)vocab;
            } else {
                if (n * width > act_cap) {
                    float *p = realloc(act_out, (size_t)(n * width) * sizeof(float));
                    if (!p) { st = LLM_STATUS_OUT_OF_MEMORY; snprintf(e.message, sizeof e.message, "out of memory"); break; }
                    act_out = p;
                    act_cap = (size_t)(n * width);
                }
                out.activations = (LLM_ActivationTensor){LLM_DTYPE_F32, 0, 0, act_out,
                                                         (uint64_t)act_cap * sizeof(float)};
            }
            st = ep->ops->forward(ep, h.session, &in, &out, &e);
            if (st) break;
            LLMD_Header r;
            llmd_header_init(&r, LLMD_RESULT);
            r.session = h.session;
            r.request = h.request;
            r.position = h.position;
            r.count = h.count;
            r.payload_kind = LLMD_PAYLOAD_TENSOR;
            r.dtype = LLM_DTYPE_F32;
            r.rows = head ? 1u : (uint32_t)n;
            r.cols = head ? (uint32_t)vocab : (uint32_t)width;
            r.payload_bytes = (uint64_t)r.rows * r.cols * sizeof(float);
            if (llmd_send(ch, &r, head ? (void *)logits : (void *)act_out, err, sizeof err)) {
                logf_(opt, "%s: %s", ch->peer, err);
                goto done;
            }
            continue;
        }
        default:
            st = LLM_STATUS_UNSUPPORTED;
            snprintf(e.message, sizeof e.message, "unsupported message %s", llmd_message_name(h.type));
            break;
        }
        if (st) {
            logf_(opt, "%s failed: %s", llmd_message_name(h.type), e.message);
            if (reply_error(ch, &h, st, e.message)) goto done;
        } else if (reply_simple(ch, &h, LLMD_OK)) {
            goto done;
        }
    }
done:
    ep->ops->unload(ep);
    free(buf);
    free(act_out);
    free(logits);
    return rc;
}
