#define _POSIX_C_SOURCE 200809L
#define _DEFAULT_SOURCE
#include "../../include/dist/transport.h"

#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <sys/uio.h>
#include <unistd.h>

static void set_err(char *err, size_t n, const char *fmt, const char *detail)
{
    if (err && n) snprintf(err, n, fmt, detail ? detail : "");
}

int llmd_parse_address(const char *text, const char *default_host, char *host, size_t hn,
                       uint16_t *port)
{
    if (!text || !*text || !host || !hn || !port) return -1;
    const char *colon = strrchr(text, ':');
    const char *port_text = colon ? colon + 1 : text;
    char *end;
    errno = 0;
    unsigned long p = strtoul(port_text, &end, 10);
    if (errno || end == port_text || *end || p > 65535) return -1;
    size_t len;
    const char *start = text;
    if (colon) {
        len = (size_t)(colon - text);
        if (len >= 2 && text[0] == '[' && text[len - 1] == ']') { start = text + 1; len -= 2; }
    } else {
        start = default_host ? default_host : "127.0.0.1";
        len = strlen(start);
    }
    if (!len || len >= hn) return -1;
    memcpy(host, start, len);
    host[len] = 0;
    *port = (uint16_t)p;
    return 0;
}

static void tune_socket(int fd, int timeout_ms)
{
    int one = 1;
    setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one); /* small decode frames */
    if (timeout_ms > 0) {
        struct timeval tv = {timeout_ms / 1000, (timeout_ms % 1000) * 1000};
        setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof tv);
        setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof tv);
    }
}

void llmd_channel_from_fd(LLMD_Channel *ch, int fd, int timeout_ms)
{
    memset(ch, 0, sizeof *ch);
    ch->fd = fd;
    ch->timeout_ms = timeout_ms;
    snprintf(ch->peer, sizeof ch->peer, "fd %d", fd);
    tune_socket(fd, timeout_ms);
}

int llmd_listen(const char *host, uint16_t port, uint16_t *bound_port, char *err, size_t n)
{
    char service[8];
    snprintf(service, sizeof service, "%u", port);
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    int rc = getaddrinfo(host, service, &hints, &res);
    if (rc) { set_err(err, n, "cannot resolve listen address: %s", gai_strerror(rc)); return -1; }
    int fd = -1;
    for (struct addrinfo *p = res; p; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) continue;
        int one = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
        if (!bind(fd, p->ai_addr, p->ai_addrlen) && !listen(fd, 4)) break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) { set_err(err, n, "cannot listen: %s", strerror(errno)); return -1; }
    if (bound_port) {
        struct sockaddr_storage ss;
        socklen_t sl = sizeof ss;
        *bound_port = port;
        if (!getsockname(fd, (struct sockaddr *)&ss, &sl))
            *bound_port = ntohs(ss.ss_family == AF_INET6 ? ((struct sockaddr_in6 *)&ss)->sin6_port
                                                         : ((struct sockaddr_in *)&ss)->sin_port);
    }
    return fd;
}

int llmd_accept(int listen_fd, LLMD_Channel *ch, int timeout_ms)
{
    struct sockaddr_storage ss;
    socklen_t sl = sizeof ss;
    int fd;
    do fd = accept(listen_fd, (struct sockaddr *)&ss, &sl);
    while (fd < 0 && errno == EINTR);
    if (fd < 0) return -1;
    llmd_channel_from_fd(ch, fd, timeout_ms);
    char host[64] = "?";
    if (ss.ss_family == AF_INET)
        inet_ntop(AF_INET, &((struct sockaddr_in *)&ss)->sin_addr, host, sizeof host);
    else if (ss.ss_family == AF_INET6)
        inet_ntop(AF_INET6, &((struct sockaddr_in6 *)&ss)->sin6_addr, host, sizeof host);
    snprintf(ch->peer, sizeof ch->peer, "%s", host);
    return 0;
}

int llmd_connect(const char *host, uint16_t port, int timeout_ms, LLMD_Channel *ch, char *err,
                 size_t n)
{
    char service[8];
    snprintf(service, sizeof service, "%u", port);
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    int rc = getaddrinfo(host, service, &hints, &res);
    if (rc) { set_err(err, n, "cannot resolve worker address: %s", gai_strerror(rc)); return -1; }
    int fd = -1, last_errno = 0;
    for (struct addrinfo *p = res; p; p = p->ai_next) {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0) { last_errno = errno; continue; }
        if (!connect(fd, p->ai_addr, p->ai_addrlen)) break;
        last_errno = errno;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    if (fd < 0) { set_err(err, n, "cannot connect to worker: %s", strerror(last_errno)); return -1; }
    llmd_channel_from_fd(ch, fd, timeout_ms);
    snprintf(ch->peer, sizeof ch->peer, "%s:%u", host, port);
    return 0;
}

int llmd_send(LLMD_Channel *ch, const LLMD_Header *h, const void *payload, char *err, size_t n)
{
    unsigned char head[LLMD_HEADER_BYTES];
    llmd_encode_header(h, head);
    struct iovec iov[2] = {{head, sizeof head}, {(void *)payload, (size_t)h->payload_bytes}};
    int count = h->payload_bytes ? 2 : 1, idx = 0;
    size_t total = sizeof head + (size_t)h->payload_bytes;
    while (total) {
        struct msghdr msg = {0};
        msg.msg_iov = iov + idx;
        msg.msg_iovlen = (size_t)(count - idx);
        ssize_t sent = sendmsg(ch->fd, &msg, MSG_NOSIGNAL);
        if (sent < 0 && errno == EINTR) continue;
        if (sent <= 0) {
            set_err(err, n, "send to %s failed", ch->peer);
            if (sent < 0 && err && n) {
                size_t l = strlen(err);
                snprintf(err + l, n - l, ": %s", errno == EAGAIN ? "timed out" : strerror(errno));
            }
            return -1;
        }
        total -= (size_t)sent;
        ch->bytes_sent += (uint64_t)sent;
        while (sent > 0 && idx < count) {
            if ((size_t)sent >= iov[idx].iov_len) { sent -= (ssize_t)iov[idx].iov_len; ++idx; }
            else { iov[idx].iov_base = (char *)iov[idx].iov_base + sent; iov[idx].iov_len -= (size_t)sent; sent = 0; }
        }
    }
    ch->messages_sent++;
    return 0;
}

static int read_full(LLMD_Channel *ch, void *dst, size_t bytes, char *err, size_t n)
{
    unsigned char *p = dst;
    while (bytes) {
        ssize_t got = recv(ch->fd, p, bytes, 0);
        if (got < 0 && errno == EINTR) continue;
        if (got == 0) { set_err(err, n, "connection to %s closed", ch->peer); return -1; }
        if (got < 0) {
            set_err(err, n, "receive from %s failed", ch->peer);
            if (err && n) {
                size_t l = strlen(err);
                snprintf(err + l, n - l, ": %s",
                         errno == EAGAIN || errno == EWOULDBLOCK ? "timed out" : strerror(errno));
            }
            return -1;
        }
        p += got;
        bytes -= (size_t)got;
        ch->bytes_received += (uint64_t)got;
    }
    return 0;
}

int llmd_recv(LLMD_Channel *ch, LLMD_Header *h, void **buffer, size_t *capacity,
              uint64_t max_payload, char *err, size_t n)
{
    unsigned char head[LLMD_HEADER_BYTES];
    if (read_full(ch, head, sizeof head, err, n)) return -1;
    if (llmd_decode_header(head, h, max_payload, err, n)) return -1;
    if (h->payload_bytes) {
        /* +1 keeps text payloads NUL-terminable. */
        if (h->payload_bytes + 1 > *capacity) {
            void *p = realloc(*buffer, (size_t)h->payload_bytes + 1);
            if (!p) { set_err(err, n, "out of memory receiving from %s", ch->peer); return -1; }
            *buffer = p;
            *capacity = (size_t)h->payload_bytes + 1;
        }
        if (read_full(ch, *buffer, (size_t)h->payload_bytes, err, n)) return -1;
        ((char *)*buffer)[h->payload_bytes] = 0;
    }
    ch->messages_received++;
    return 0;
}

void llmd_close(LLMD_Channel *ch)
{
    if (ch && ch->fd >= 0) {
        close(ch->fd);
        ch->fd = -1;
    }
}
