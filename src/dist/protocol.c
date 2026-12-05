#define _POSIX_C_SOURCE 200809L
#include "../../include/dist/protocol.h"
#include "../../include/llm/tensor.h"

#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <unistd.h>

static void put16(unsigned char *p, uint16_t v) { p[0] = (unsigned char)v; p[1] = (unsigned char)(v >> 8); }
static void put32(unsigned char *p, uint32_t v) { for (int i = 0; i < 4; ++i) p[i] = (unsigned char)(v >> (8 * i)); }
static void put64(unsigned char *p, uint64_t v) { for (int i = 0; i < 8; ++i) p[i] = (unsigned char)(v >> (8 * i)); }
static uint16_t get16(const unsigned char *p) { return (uint16_t)(p[0] | (p[1] << 8)); }
static uint32_t get32(const unsigned char *p)
{
    uint32_t v = 0;
    for (int i = 3; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}
static uint64_t get64(const unsigned char *p)
{
    uint64_t v = 0;
    for (int i = 7; i >= 0; --i) v = (v << 8) | p[i];
    return v;
}

int llmd_host_little_endian(void)
{
    const uint32_t one = 1;
    unsigned char b;
    memcpy(&b, &one, 1);
    return b == 1;
}

void llmd_header_init(LLMD_Header *h, LLMD_MessageType type)
{
    memset(h, 0, sizeof *h);
    h->version = LLMD_VERSION;
    h->type = (uint16_t)type;
}

void llmd_encode_header(const LLMD_Header *h, unsigned char o[LLMD_HEADER_BYTES])
{
    put32(o + 0, LLMD_MAGIC);
    put16(o + 4, h->version);
    put16(o + 6, h->type);
    put16(o + 8, h->flags);
    put16(o + 10, h->payload_kind);
    put32(o + 12, (uint32_t)h->status);
    put64(o + 16, h->session);
    put64(o + 24, h->request);
    put64(o + 32, h->position);
    put32(o + 40, h->count);
    put16(o + 44, h->dtype);
    put16(o + 46, h->group);
    put32(o + 48, h->rows);
    put32(o + 52, h->cols);
    put64(o + 56, h->payload_bytes);
}

size_t llmd_dtype_size(uint16_t dtype)
{
    switch (dtype) {
    case LLM_DTYPE_F32: return 4;
    case LLM_DTYPE_F16: return 2;
    case LLM_DTYPE_BF16: return 2;
    default: return 0;
    }
}

static void fail(char *err, size_t n, const char *m)
{
    if (err && n) snprintf(err, n, "%s", m);
}

int llmd_decode_header(const unsigned char in[LLMD_HEADER_BYTES], LLMD_Header *h,
                       uint64_t max_payload, char *err, size_t n)
{
    if (get32(in) != LLMD_MAGIC) { fail(err, n, "bad magic (not an LLMD peer)"); return -1; }
    h->version = get16(in + 4);
    h->type = get16(in + 6);
    h->flags = get16(in + 8);
    h->payload_kind = get16(in + 10);
    h->status = (int32_t)get32(in + 12);
    h->session = get64(in + 16);
    h->request = get64(in + 24);
    h->position = get64(in + 32);
    h->count = get32(in + 40);
    h->dtype = get16(in + 44);
    h->group = get16(in + 46);
    h->rows = get32(in + 48);
    h->cols = get32(in + 52);
    h->payload_bytes = get64(in + 56);
    if (h->version != LLMD_VERSION) { fail(err, n, "unsupported protocol version"); return -1; }
    if (!h->type || h->type >= LLMD_MESSAGE_TYPE_END) { fail(err, n, "unknown message type"); return -1; }
    if (h->payload_kind >= LLMD_PAYLOAD_KIND_END) { fail(err, n, "unknown payload kind"); return -1; }
    if (h->payload_bytes > max_payload || h->payload_bytes > LLMD_MAX_PAYLOAD) {
        fail(err, n, "payload exceeds the size limit"); return -1;
    }
    switch (h->payload_kind) {
    case LLMD_PAYLOAD_NONE:
        if (h->payload_bytes) { fail(err, n, "unexpected payload"); return -1; }
        break;
    case LLMD_PAYLOAD_TEXT:
        if (h->payload_bytes > LLMD_MAX_TEXT_PAYLOAD) { fail(err, n, "text payload too large"); return -1; }
        break;
    case LLMD_PAYLOAD_TOKENS:
        if (!h->count || h->payload_bytes != (uint64_t)h->count * 4u) {
            fail(err, n, "token payload size does not match its count"); return -1;
        }
        break;
    case LLMD_PAYLOAD_TENSOR: {
        const size_t es = llmd_dtype_size(h->dtype);
        if (!es || !h->rows || !h->cols ||
            h->payload_bytes != (uint64_t)h->rows * h->cols * es) {
            fail(err, n, "tensor payload size does not match its shape and dtype"); return -1;
        }
        break;
    }
    }
    return 0;
}

const char *llmd_message_name(uint16_t t)
{
    static const char *names[] = {"?", "HELLO", "WELCOME", "LOAD_SHARD", "SHARD_READY",
                                  "SESSION_OPEN", "SESSION_RESET", "SESSION_CLOSE", "FORWARD",
                                  "RESULT", "OK", "ERROR", "PING", "PONG", "SHUTDOWN"};
    return t < LLMD_MESSAGE_TYPE_END ? names[t] : "?";
}

void llmd_text_add(LLMD_Text *t, const char *key, const char *fmt, ...)
{
    if (t->failed) return;
    char value[512];
    va_list ap;
    va_start(ap, fmt);
    int vn = vsnprintf(value, sizeof value, fmt, ap);
    va_end(ap);
    if (vn < 0 || (size_t)vn >= sizeof value || strchr(value, '\n') || strchr(key, '=') ||
        strchr(key, '\n')) { t->failed = 1; return; }
    const size_t need = strlen(key) + 1 + (size_t)vn + 1;
    if (t->length + need + 1 > t->capacity) {
        size_t cap = t->capacity ? t->capacity * 2 : 256;
        while (cap < t->length + need + 1) cap *= 2;
        char *p = realloc(t->data, cap);
        if (!p) { t->failed = 1; return; }
        t->data = p;
        t->capacity = cap;
    }
    t->length += (size_t)sprintf(t->data + t->length, "%s=%s\n", key, value);
}

void llmd_text_free(LLMD_Text *t)
{
    free(t->data);
    memset(t, 0, sizeof *t);
}

int llmd_text_get(const char *text, size_t length, const char *key, char *out, size_t out_size)
{
    const size_t klen = strlen(key);
    size_t i = 0;
    while (i < length) {
        size_t end = i;
        while (end < length && text[end] != '\n') ++end;
        if (end - i > klen && !memcmp(text + i, key, klen) && text[i + klen] == '=') {
            const size_t vlen = end - i - klen - 1;
            if (vlen + 1 > out_size) return -1;
            memcpy(out, text + i + klen + 1, vlen);
            out[vlen] = 0;
            return 0;
        }
        i = end + 1;
    }
    return -1;
}

int llmd_text_get_u64(const char *text, size_t length, const char *key, uint64_t *out)
{
    char buf[32], *end;
    if (llmd_text_get(text, length, key, buf, sizeof buf) || !buf[0] || buf[0] == '-') return -1;
    errno = 0;
    unsigned long long v = strtoull(buf, &end, 10);
    if (errno || *end) return -1;
    *out = v;
    return 0;
}

static uint64_t fnv1a(uint64_t h, const unsigned char *p, size_t n)
{
    for (size_t i = 0; i < n; ++i) { h ^= p[i]; h *= UINT64_C(1099511628211); }
    return h;
}

int llmd_file_fingerprint(const char *path, uint64_t *fingerprint, uint64_t *file_size)
{
    int fd = open(path, O_RDONLY);
    struct stat st;
    if (fd < 0) return -1;
    if (fstat(fd, &st) || st.st_size <= 0) { close(fd); return -1; }
    const uint64_t size = (uint64_t)st.st_size, window = UINT64_C(1) << 20;
    unsigned char *buf = malloc((size_t)window);
    if (!buf) { close(fd); return -1; }
    uint64_t h = fnv1a(UINT64_C(1469598103934665603), (const unsigned char *)&size, sizeof size);
    const uint64_t starts[2] = {0, size > window ? size - window : 0};
    int rc = 0;
    for (int part = 0; part < 2 && !rc; ++part) {
        uint64_t off = starts[part], left = size < window ? size : window;
        while (left) {
            ssize_t got = pread(fd, buf, (size_t)left, (off_t)off);
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) { rc = -1; break; }
            h = fnv1a(h, buf, (size_t)got);
            off += (uint64_t)got;
            left -= (uint64_t)got;
        }
    }
    free(buf);
    close(fd);
    if (rc) return -1;
    *fingerprint = h;
    if (file_size) *file_size = size;
    return 0;
}
