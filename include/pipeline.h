#ifndef PIPELINE_H
#define PIPELINE_H
#include <stddef.h>
#include <stdint.h>

int pipeline_listen(const char *bind_address, uint16_t port, int backlog);
int pipeline_connect(const char *host, uint16_t port);
int pipeline_send_activation(int fd, uint64_t sequence, uint32_t rows,
                             uint32_t width, const float *data);
int pipeline_recv_activation(int fd, uint64_t *sequence, uint32_t *rows,
                             uint32_t *width, float *data, size_t capacity);
#endif
