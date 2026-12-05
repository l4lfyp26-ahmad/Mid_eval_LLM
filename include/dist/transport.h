#ifndef LLMD_TRANSPORT_H
#define LLMD_TRANSPORT_H
/* Framed TCP channel with timeouts, size limits and byte counters. */
#include "protocol.h"

typedef struct LLMD_Channel
{
    int fd;
    int timeout_ms;          /* per send/recv call; 0 = blocking */
    uint64_t bytes_sent, bytes_received;
    uint64_t messages_sent, messages_received;
    char peer[96];
} LLMD_Channel;

/* Parses "host:port", "[v6]:port" or "port" (host defaults to `default_host`). */
int llmd_parse_address(const char *text, const char *default_host,
                       char *host, size_t host_size, uint16_t *port);
/* Returns a listening socket or -1. Port 0 picks a free port. */
int llmd_listen(const char *host, uint16_t port, uint16_t *bound_port, char *err, size_t err_size);
int llmd_accept(int listen_fd, LLMD_Channel *ch, int timeout_ms);
int llmd_connect(const char *host, uint16_t port, int timeout_ms, LLMD_Channel *ch,
                 char *err, size_t err_size);
/* Wraps an already connected stream socket (tests use socketpair). */
void llmd_channel_from_fd(LLMD_Channel *ch, int fd, int timeout_ms);

/* Sends header + payload (payload_bytes taken from the header). */
int llmd_send(LLMD_Channel *ch, const LLMD_Header *h, const void *payload,
              char *err, size_t err_size);
/* Receives one message into *buffer (grown as needed; caller frees). */
int llmd_recv(LLMD_Channel *ch, LLMD_Header *h, void **buffer, size_t *capacity,
              uint64_t max_payload, char *err, size_t err_size);
void llmd_close(LLMD_Channel *ch);

#endif
