#ifndef LLMD_PROTOCOL_H
#define LLMD_PROTOCOL_H
/* LLMD wire protocol: a 64-byte little-endian header, then payload_bytes
   of payload.

     0 magic u32 "LLMD"   4 version u16   6 type u16
     8 flags u16         10 payload_kind u16   12 status i32
    16 session u64       24 request u64        32 position u64
    40 count u32         44 dtype u16          46 group u16
    48 rows u32          52 cols u32           56 payload_bytes u64      */
#include <stddef.h>
#include <stdint.h>

#define LLMD_MAGIC 0x444d4c4cu /* bytes "LLMD" */
#define LLMD_VERSION 1u
#define LLMD_HEADER_BYTES 64u
/* Upper bound for any payload; larger frames are rejected before allocation. */
#define LLMD_MAX_PAYLOAD (UINT64_C(1) << 31)
#define LLMD_MAX_TEXT_PAYLOAD (64u * 1024u)
/* Max tokens per FORWARD. Longer prefills are sent in chunks. */
#define LLMD_MAX_STEP_TOKENS 65536u

typedef enum LLMD_MessageType
{
    LLMD_HELLO = 1,          /* coordinator -> worker: protocol, auth (text) */
    LLMD_WELCOME = 2,        /* worker -> coordinator: node and model info (text) */
    LLMD_LOAD_SHARD = 3,     /* coordinator -> worker: shard spec (text) */
    LLMD_SHARD_READY = 4,    /* worker -> coordinator: shard loaded (text) */
    LLMD_SESSION_OPEN = 5,   /* header.session = new id */
    LLMD_SESSION_RESET = 6,
    LLMD_SESSION_CLOSE = 7,
    LLMD_FORWARD = 8,        /* tokens or tensor; header.position = first position */
    LLMD_RESULT = 9,         /* tensor (activations or logits) */
    LLMD_OK = 10,
    LLMD_ERROR = 11,         /* header.status = LLM_Status, payload = message text */
    LLMD_PING = 12,
    LLMD_PONG = 13,
    LLMD_SHUTDOWN = 14,
    LLMD_MESSAGE_TYPE_END
} LLMD_MessageType;

typedef enum LLMD_PayloadKind
{
    LLMD_PAYLOAD_NONE = 0,
    LLMD_PAYLOAD_TEXT = 1,   /* UTF-8 "key=value\n" lines */
    LLMD_PAYLOAD_TOKENS = 2, /* count x u32 little-endian */
    LLMD_PAYLOAD_TENSOR = 3, /* rows x cols of dtype, row-major, little-endian */
    LLMD_PAYLOAD_KIND_END
} LLMD_PayloadKind;

typedef struct LLMD_Header
{
    uint16_t version, type, flags, payload_kind;
    int32_t status;
    uint64_t session, request, position;
    uint32_t count;
    uint16_t dtype;   /* LLM_DataType for tensor payloads */
    uint16_t group;   /* reserved for tensor parallelism */
    uint32_t rows, cols;
    uint64_t payload_bytes;
} LLMD_Header;

void llmd_header_init(LLMD_Header *h, LLMD_MessageType type);
void llmd_encode_header(const LLMD_Header *h, unsigned char out[LLMD_HEADER_BYTES]);
/* Decodes and validates a header. Returns 0, or -1 with a reason in err. */
int llmd_decode_header(const unsigned char in[LLMD_HEADER_BYTES], LLMD_Header *h,
                       uint64_t max_payload, char *err, size_t err_size);
/* Bytes per element of a tensor dtype on the wire, 0 if unsupported. */
size_t llmd_dtype_size(uint16_t dtype);
const char *llmd_message_name(uint16_t type);

/* Text payloads: "key=value" lines. Values may not contain newlines. */
typedef struct LLMD_Text
{
    char *data;
    size_t length, capacity;
    int failed;
} LLMD_Text;
void llmd_text_add(LLMD_Text *t, const char *key, const char *fmt, ...)
    __attribute__((format(printf, 3, 4)));
void llmd_text_free(LLMD_Text *t);
/* Copies the value of `key` into out (NUL-terminated). Returns 0 if found. */
int llmd_text_get(const char *text, size_t length, const char *key, char *out, size_t out_size);
int llmd_text_get_u64(const char *text, size_t length, const char *key, uint64_t *out);

/* File size plus FNV-1a of the first and last MiB. */
int llmd_file_fingerprint(const char *path, uint64_t *fingerprint, uint64_t *file_size);

int llmd_host_little_endian(void);

#endif
