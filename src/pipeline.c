#define _POSIX_C_SOURCE 200112L
#include "../include/pipeline.h"
#include <arpa/inet.h>
#include <errno.h>
#include <netdb.h>
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <unistd.h>

#define PIPE_MAGIC 0x4c4c4d50u
typedef struct
{
    uint32_t magic, rows, width, reserved;
    uint64_t sequence;
} WireHeader;
_Static_assert(sizeof(WireHeader) == 24, "pipeline wire header layout changed");
static uint64_t hton64(uint64_t x)
{
    uint32_t hi = htonl((uint32_t)(x >> 32)), lo = htonl((uint32_t)x);
    return ((uint64_t)lo << 32) | hi;
}
static uint64_t ntoh64(uint64_t x)
{
    uint32_t hi = ntohl((uint32_t)x), lo = ntohl((uint32_t)(x >> 32));
    return ((uint64_t)hi << 32) | lo;
}
static int transfer(int fd, void *data, size_t bytes, int sending)
{
    unsigned char *p = data;
    while (bytes)
    {
        ssize_t n = sending ? send(fd, p, bytes, MSG_NOSIGNAL) : recv(fd, p, bytes, 0);
        if (n < 0)
        {
            if (errno == EINTR)
                continue;
            return -1;
        }
        if (n == 0)
            return -1;
        p += n;
        bytes -= (size_t)n;
    }
    return 0;
}
int pipeline_listen(const char *address, uint16_t port, int backlog)
{
    char service[16];
    snprintf(service, sizeof(service), "%u", port);
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    hints.ai_flags = AI_PASSIVE;
    if (getaddrinfo(address, service, &hints, &res))
        return -1;
    int fd = -1;
    for (struct addrinfo *p = res; p; p = p->ai_next)
    {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd < 0)
            continue;
        int yes = 1;
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, sizeof(yes));
        if (!bind(fd, p->ai_addr, p->ai_addrlen) && !listen(fd, backlog))
            break;
        close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}
int pipeline_connect(const char *host, uint16_t port)
{
    char service[16];
    snprintf(service, sizeof(service), "%u", port);
    struct addrinfo hints = {0}, *res = NULL;
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host, service, &hints, &res))
        return -1;
    int fd = -1;
    for (struct addrinfo *p = res; p; p = p->ai_next)
    {
        fd = socket(p->ai_family, p->ai_socktype, p->ai_protocol);
        if (fd >= 0 && !connect(fd, p->ai_addr, p->ai_addrlen))
            break;
        if (fd >= 0)
            close(fd);
        fd = -1;
    }
    freeaddrinfo(res);
    return fd;
}
int pipeline_send_activation(int fd, uint64_t seq, uint32_t rows, uint32_t width, const float *data)
{
    if (fd < 0 || !data || !rows || !width || (size_t)rows > SIZE_MAX / (size_t)width / sizeof(float))
        return -1;
    WireHeader h = {htonl(PIPE_MAGIC), htonl(rows), htonl(width), 0, hton64(seq)};
    if (transfer(fd, &h, sizeof(h), 1))
        return -1;
    size_t n = (size_t)rows * width;
    uint32_t scratch[1024];
    for (size_t off = 0; off < n;)
    {
        size_t count = n - off;
        if (count > 1024)
            count = 1024;
        for (size_t i = 0; i < count; i++)
        {
            uint32_t bits;
            memcpy(&bits, data + off + i, 4);
            scratch[i] = htonl(bits);
        }
        if (transfer(fd, scratch, count * 4, 1))
            return -1;
        off += count;
    }
    return 0;
}
int pipeline_recv_activation(int fd, uint64_t *seq, uint32_t *rows, uint32_t *width, float *data, size_t cap)
{
    if (fd < 0 || !seq || !rows || !width || !data)
        return -1;
    WireHeader h;
    if (transfer(fd, &h, sizeof(h), 0))
        return -1;
    uint32_t r = ntohl(h.rows), w = ntohl(h.width);
    if (ntohl(h.magic) != PIPE_MAGIC || !r || !w || (size_t)r > SIZE_MAX / (size_t)w / sizeof(float))
        return -1;
    size_t n = (size_t)r * w;
    if (n > cap)
        return -2;
    uint32_t scratch[1024];
    for (size_t off = 0; off < n;)
    {
        size_t count = n - off;
        if (count > 1024)
            count = 1024;
        if (transfer(fd, scratch, count * 4, 0))
            return -1;
        for (size_t i = 0; i < count; i++)
        {
            uint32_t bits = ntohl(scratch[i]);
            memcpy(data + off + i, &bits, 4);
        }
        off += count;
    }
    *seq = ntoh64(h.sequence);
    *rows = r;
    *width = w;
    return 0;
}
