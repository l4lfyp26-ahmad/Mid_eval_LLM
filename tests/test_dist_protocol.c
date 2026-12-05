/* Distributed-layer tests that need no model: wire header, text payloads,
   socket channel, planner and split parser. */
#define _POSIX_C_SOURCE 200809L
#include "dist/planner.h"
#include "dist/protocol.h"
#include "dist/transport.h"
#include "llm/tensor.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

static int failures;
#define CHECK(c)                                                                     \
    do {                                                                             \
        if (!(c)) {                                                                  \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__, #c);   \
            ++failures;                                                              \
        }                                                                            \
    } while (0)

static void test_header(void)
{
    LLMD_Header h, d;
    unsigned char b[LLMD_HEADER_BYTES];
    char err[128];
    llmd_header_init(&h, LLMD_FORWARD);
    h.payload_kind = LLMD_PAYLOAD_TENSOR;
    h.dtype = LLM_DTYPE_F32;
    h.rows = 3;
    h.cols = 5;
    h.payload_bytes = 3 * 5 * 4;
    h.session = 0x1122334455667788u;
    h.request = 42;
    h.position = 7;
    h.group = 9;
    h.status = -3;
    llmd_encode_header(&h, b);
    CHECK(b[0] == 'L' && b[1] == 'L' && b[2] == 'M' && b[3] == 'D');
    CHECK(b[16] == 0x88 && b[23] == 0x11); /* little-endian session */
    CHECK(llmd_decode_header(b, &d, LLMD_MAX_PAYLOAD, err, sizeof err) == 0);
    CHECK(d.type == LLMD_FORWARD && d.session == h.session && d.request == 42 && d.position == 7 &&
          d.rows == 3 && d.cols == 5 && d.group == 9 && d.status == -3 && d.payload_bytes == 60);

    unsigned char bad[LLMD_HEADER_BYTES];
    memcpy(bad, b, sizeof bad);
    bad[0] = 'X';
    CHECK(llmd_decode_header(bad, &d, LLMD_MAX_PAYLOAD, err, sizeof err) != 0); /* magic */
    memcpy(bad, b, sizeof bad);
    bad[4] = 99;
    CHECK(llmd_decode_header(bad, &d, LLMD_MAX_PAYLOAD, err, sizeof err) != 0); /* version */
    memcpy(bad, b, sizeof bad);
    bad[6] = 200;
    CHECK(llmd_decode_header(bad, &d, LLMD_MAX_PAYLOAD, err, sizeof err) != 0); /* type */

    /* Tensor size inconsistent with rows x cols. */
    h.payload_bytes = 59;
    llmd_encode_header(&h, b);
    CHECK(llmd_decode_header(b, &d, LLMD_MAX_PAYLOAD, err, sizeof err) != 0);
    /* Over the receiver's limit. */
    h.payload_bytes = 60;
    llmd_encode_header(&h, b);
    CHECK(llmd_decode_header(b, &d, 32, err, sizeof err) != 0);
    /* rows*cols overflow must not wrap into a small valid size. */
    h.rows = 0x40000000u;
    h.cols = 0x40000000u;
    h.payload_bytes = 0;
    llmd_encode_header(&h, b);
    CHECK(llmd_decode_header(b, &d, LLMD_MAX_PAYLOAD, err, sizeof err) != 0);
    /* Token payloads: count * 4. */
    llmd_header_init(&h, LLMD_FORWARD);
    h.payload_kind = LLMD_PAYLOAD_TOKENS;
    h.count = 4;
    h.payload_bytes = 16;
    llmd_encode_header(&h, b);
    CHECK(llmd_decode_header(b, &d, LLMD_MAX_PAYLOAD, err, sizeof err) == 0);
    h.payload_bytes = 15;
    llmd_encode_header(&h, b);
    CHECK(llmd_decode_header(b, &d, LLMD_MAX_PAYLOAD, err, sizeof err) != 0);
    /* Text payloads are capped. */
    llmd_header_init(&h, LLMD_HELLO);
    h.payload_kind = LLMD_PAYLOAD_TEXT;
    h.payload_bytes = LLMD_MAX_TEXT_PAYLOAD + 1;
    llmd_encode_header(&h, b);
    CHECK(llmd_decode_header(b, &d, LLMD_MAX_PAYLOAD, err, sizeof err) != 0);
    CHECK(llmd_dtype_size(LLM_DTYPE_F32) == 4);
    CHECK(llmd_host_little_endian());
}

static void test_text(void)
{
    LLMD_Text t = {0};
    llmd_text_add(&t, "layer_begin", "%u", 3u);
    llmd_text_add(&t, "name", "%s", "node-a");
    llmd_text_add(&t, "big", "%llu", 18446744073709551615ull);
    CHECK(!t.failed);
    char v[32];
    uint64_t u;
    CHECK(llmd_text_get(t.data, t.length, "name", v, sizeof v) == 0 && !strcmp(v, "node-a"));
    CHECK(llmd_text_get_u64(t.data, t.length, "layer_begin", &u) == 0 && u == 3);
    CHECK(llmd_text_get_u64(t.data, t.length, "big", &u) == 0 && u == UINT64_MAX);
    CHECK(llmd_text_get(t.data, t.length, "missing", v, sizeof v) != 0);
    CHECK(llmd_text_get(t.data, t.length, "nam", v, sizeof v) != 0); /* no prefix matches */
    CHECK(llmd_text_get_u64(t.data, t.length, "name", &u) != 0);     /* not a number */
    llmd_text_add(&t, "evil", "%s", "a\ninjected=1");                /* newline rejected */
    CHECK(t.failed);
    llmd_text_free(&t);
}

static void test_channel(void)
{
    int sv[2];
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    LLMD_Channel a, b;
    llmd_channel_from_fd(&a, sv[0], 2000);
    llmd_channel_from_fd(&b, sv[1], 2000);
    char err[128];
    float data[6] = {1, -2, 3.5f, 0, 1e-30f, -0.0f};
    LLMD_Header h, r;
    llmd_header_init(&h, LLMD_RESULT);
    h.payload_kind = LLMD_PAYLOAD_TENSOR;
    h.dtype = LLM_DTYPE_F32;
    h.rows = 2;
    h.cols = 3;
    h.payload_bytes = sizeof data;
    CHECK(llmd_send(&a, &h, data, err, sizeof err) == 0);
    void *buf = NULL;
    size_t cap = 0;
    CHECK(llmd_recv(&b, &r, &buf, &cap, LLMD_MAX_PAYLOAD, err, sizeof err) == 0);
    CHECK(r.type == LLMD_RESULT && r.payload_bytes == sizeof data && !memcmp(buf, data, sizeof data));
    CHECK(a.bytes_sent == LLMD_HEADER_BYTES + sizeof data && b.bytes_received == a.bytes_sent);

    /* Payload over the receiver's limit is refused before it is read. */
    CHECK(llmd_send(&a, &h, data, err, sizeof err) == 0);
    CHECK(llmd_recv(&b, &r, &buf, &cap, 8, err, sizeof err) != 0);
    llmd_close(&b);
    llmd_close(&a);

    /* Truncated frame: header promises more than arrives before EOF. */
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    llmd_channel_from_fd(&b, sv[1], 2000);
    unsigned char raw[LLMD_HEADER_BYTES];
    llmd_encode_header(&h, raw);
    CHECK(write(sv[0], raw, sizeof raw) == (ssize_t)sizeof raw);
    CHECK(write(sv[0], data, 8) == 8);
    close(sv[0]);
    CHECK(llmd_recv(&b, &r, &buf, &cap, LLMD_MAX_PAYLOAD, err, sizeof err) != 0);
    llmd_close(&b);

    /* Garbage instead of a header. */
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    llmd_channel_from_fd(&b, sv[1], 2000);
    memset(raw, 0x5a, sizeof raw);
    CHECK(write(sv[0], raw, sizeof raw) == (ssize_t)sizeof raw);
    CHECK(llmd_recv(&b, &r, &buf, &cap, LLMD_MAX_PAYLOAD, err, sizeof err) != 0);
    close(sv[0]);
    llmd_close(&b);

    /* Receive timeout on a silent peer. */
    CHECK(socketpair(AF_UNIX, SOCK_STREAM, 0, sv) == 0);
    llmd_channel_from_fd(&b, sv[1], 100);
    CHECK(llmd_recv(&b, &r, &buf, &cap, LLMD_MAX_PAYLOAD, err, sizeof err) != 0);
    close(sv[0]);
    llmd_close(&b);
    free(buf);

    char host[64];
    uint16_t port;
    CHECK(llmd_parse_address("10.0.0.2:7000", "127.0.0.1", host, sizeof host, &port) == 0 &&
          !strcmp(host, "10.0.0.2") && port == 7000);
    CHECK(llmd_parse_address("7001", "127.0.0.1", host, sizeof host, &port) == 0 &&
          !strcmp(host, "127.0.0.1") && port == 7001);
    CHECK(llmd_parse_address("[::1]:7002", "127.0.0.1", host, sizeof host, &port) == 0 &&
          !strcmp(host, "::1") && port == 7002);
    CHECK(llmd_parse_address("host:99999", "127.0.0.1", host, sizeof host, &port) != 0);
    CHECK(llmd_parse_address("host:", "127.0.0.1", host, sizeof host, &port) != 0);
}

static void test_planner(void)
{
    uint64_t layers[12];
    for (int i = 0; i < 12; ++i) layers[i] = 100;
    LLMD_PlanInput in = {12, layers, 50, 0, 0, 0, 0, 3, NULL, NULL};
    LLMD_PipelinePlan p;
    char err[128];
    /* Uniform layers, equal nodes, no head cost: 4/4/4. */
    CHECK(llmd_plan_pipeline(&in, &p, err, sizeof err) == 0);
    CHECK(p.stage_count == 3 && p.layer_begin[0] == 0 && p.layer_end[0] == 4 && p.layer_end[1] == 8 &&
          p.layer_end[2] == 12);
    /* A head as expensive as 3 layers moves work off the last stage: 5/5/2. */
    in.head_bytes = 300;
    CHECK(llmd_plan_pipeline(&in, &p, err, sizeof err) == 0);
    CHECK(p.layer_end[2] - p.layer_begin[2] == 2 && p.stage_cost[2] == 500.0);
    /* A node twice as fast gets twice the layers. */
    in.head_bytes = 0;
    in.stage_count = 2;
    double cap[2] = {2.0, 1.0};
    in.capacity = cap;
    CHECK(llmd_plan_pipeline(&in, &p, err, sizeof err) == 0);
    CHECK(p.layer_end[0] == 8 && p.layer_end[1] == 12);
    /* Memory limits force the split even against capacity. */
    uint64_t mem[2] = {350, 0};
    in.memory_limit = mem;
    CHECK(llmd_plan_pipeline(&in, &p, err, sizeof err) == 0);
    CHECK(p.layer_end[0] == 3 && p.stage_memory[0] == 350);
    /* KV cache counts towards memory. */
    in.kv_bytes_per_token_layer = 1;
    in.context_tokens = 50;
    CHECK(llmd_plan_pipeline(&in, &p, err, sizeof err) == 0);
    CHECK(p.layer_end[0] == 2);
    /* Infeasible. */
    uint64_t tiny[2] = {100, 100};
    in.memory_limit = tiny;
    CHECK(llmd_plan_pipeline(&in, &p, err, sizeof err) != 0);
    /* More stages than layers. */
    in.memory_limit = NULL;
    in.layer_count = 1;
    CHECK(llmd_plan_pipeline(&in, &p, err, sizeof err) != 0);

    /* Explicit splits. */
    CHECK(llmd_plan_from_split("0:5,5:12", 12, 2, &p, err, sizeof err) == 0 && p.layer_end[0] == 5 &&
          p.layer_begin[1] == 5 && p.layer_end[1] == 12);
    CHECK(llmd_plan_from_split("3,4,5", 12, 3, &p, err, sizeof err) == 0 && p.layer_end[0] == 3 &&
          p.layer_end[1] == 7 && p.layer_end[2] == 12);
    CHECK(llmd_plan_from_split("0:5,6:12", 12, 2, &p, err, sizeof err) != 0); /* gap */
    CHECK(llmd_plan_from_split("0:5,4:12", 12, 2, &p, err, sizeof err) != 0); /* overlap */
    CHECK(llmd_plan_from_split("0:5,5:11", 12, 2, &p, err, sizeof err) != 0); /* short */
    CHECK(llmd_plan_from_split("0:5,5:13", 12, 2, &p, err, sizeof err) != 0); /* past end */
    CHECK(llmd_plan_from_split("6,6", 12, 3, &p, err, sizeof err) != 0);      /* worker count */
    CHECK(llmd_plan_from_split("0,12", 12, 2, &p, err, sizeof err) != 0);     /* empty stage */
    CHECK(llmd_plan_from_split("a,b", 12, 2, &p, err, sizeof err) != 0);
    CHECK(llmd_plan_from_split("6;6", 12, 2, &p, err, sizeof err) != 0);
}

int main(void)
{
    test_header();
    test_text();
    test_channel();
    test_planner();
    if (failures) {
        fprintf(stderr, "test_dist_protocol: %d failure(s)\n", failures);
        return 1;
    }
    puts("test_dist_protocol: ok");
    return 0;
}
