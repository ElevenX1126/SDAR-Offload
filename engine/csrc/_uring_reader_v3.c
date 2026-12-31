#define _GNU_SOURCE
#include <errno.h>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/syscall.h>
#include <sys/uio.h>
#include <unistd.h>

typedef struct {
    int ring_fd;
    unsigned *sq_head, *sq_tail, *sq_mask, *sq_array, *sq_flags;
    struct io_uring_sqe *sqes;
    unsigned *cq_head, *cq_tail, *cq_mask;
    struct io_uring_cqe *cqes;
    void *sq_ptr, *cq_ptr;
    size_t sq_sz, cq_sz, sqe_sz;
    int inflight;
    int is_sqpoll;
} UringCtx;

UringCtx *uring_create_ex(unsigned entries, int sqpoll_ms) {
    UringCtx *u = (UringCtx *)calloc(1, sizeof(UringCtx));
    if (!u) return NULL;
    struct io_uring_params params;
    memset(&params, 0, sizeof(params));
    if (sqpoll_ms > 0) {
        params.flags = IORING_SETUP_SQPOLL;
        params.sq_thread_idle = (unsigned)sqpoll_ms;
    }
    int fd = (int)syscall(__NR_io_uring_setup, entries, &params);
    if (fd < 0) { free(u); return NULL; }
    u->ring_fd = fd;
    u->is_sqpoll = (sqpoll_ms > 0);
    u->sq_sz = params.sq_off.array + params.sq_entries * sizeof(unsigned);
    u->cq_sz = params.cq_off.cqes + params.cq_entries * sizeof(struct io_uring_cqe);
    u->sqe_sz = params.sq_entries * sizeof(struct io_uring_sqe);
    u->sq_ptr = mmap(0, u->sq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQ_RING);
    u->cq_ptr = mmap(0, u->cq_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_CQ_RING);
    u->sqes = mmap(0, u->sqe_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, fd, IORING_OFF_SQES);
    if (u->sq_ptr == MAP_FAILED || u->cq_ptr == MAP_FAILED || u->sqes == MAP_FAILED) {
        close(fd); free(u); return NULL;
    }
    u->sq_head = (unsigned *)((char *)u->sq_ptr + params.sq_off.head);
    u->sq_tail = (unsigned *)((char *)u->sq_ptr + params.sq_off.tail);
    u->sq_mask = (unsigned *)((char *)u->sq_ptr + params.sq_off.ring_mask);
    u->sq_array = (unsigned *)((char *)u->sq_ptr + params.sq_off.array);
    u->sq_flags = (unsigned *)((char *)u->sq_ptr + params.sq_off.flags);
    u->cq_head = (unsigned *)((char *)u->cq_ptr + params.cq_off.head);
    u->cq_tail = (unsigned *)((char *)u->cq_ptr + params.cq_off.tail);
    u->cq_mask = (unsigned *)((char *)u->cq_ptr + params.cq_off.ring_mask);
    u->cqes = (struct io_uring_cqe *)((char *)u->cq_ptr + params.cq_off.cqes);
    return u;
}

void uring_destroy(UringCtx *u) {
    if (!u) return;
    munmap(u->sq_ptr, u->sq_sz);
    munmap(u->cq_ptr, u->cq_sz);
    munmap(u->sqes, u->sqe_sz);
    close(u->ring_fd);
    free(u);
}

int uring_register_buffers(UringCtx *u, uint64_t *addrs, uint64_t *lens, int count) {
    struct iovec *iovs = (struct iovec *)calloc(count, sizeof(struct iovec));
    if (!iovs) return -ENOMEM;
    for (int i = 0; i < count; i++) {
        iovs[i].iov_base = (void *)(uintptr_t)addrs[i];
        iovs[i].iov_len = (size_t)lens[i];
    }
    int ret = (int)syscall(__NR_io_uring_register, u->ring_fd, IORING_REGISTER_BUFFERS, iovs, (unsigned)count);
    int err = (ret < 0) ? -errno : 0;
    free(iovs);
    return err;
}

int uring_register_files(UringCtx *u, int *fds, int count) {
    int ret = (int)syscall(__NR_io_uring_register, u->ring_fd, IORING_REGISTER_FILES, fds, (unsigned)count);
    return (ret < 0) ? -errno : 0;
}

int uring_prep_read_fixed(UringCtx *u, int fd, uint64_t addr, uint32_t len, uint64_t off,
                          uint16_t buf_index, int fixed_file, uint64_t tag) {
    unsigned tail = atomic_load_explicit((_Atomic unsigned *)u->sq_tail, memory_order_relaxed);
    unsigned mask = *u->sq_mask;
    unsigned idx = tail & mask;
    struct io_uring_sqe *sqe = &u->sqes[idx];
    memset(sqe, 0, sizeof(*sqe));
    sqe->opcode = IORING_OP_READ_FIXED;
    sqe->flags = fixed_file ? IOSQE_FIXED_FILE : 0;
    sqe->fd = fd;
    sqe->off = off;
    sqe->addr = addr;
    sqe->len = len;
    sqe->buf_index = buf_index;
    sqe->user_data = tag;
    u->sq_array[idx] = idx;
    atomic_store_explicit((_Atomic unsigned *)u->sq_tail, tail + 1, memory_order_release);
    u->inflight++;
    return 0;
}

int uring_submit(UringCtx *u, unsigned to_submit) {
    if (to_submit == 0) return 0;
    if (u->is_sqpoll) {
        // Only syscall if SQPOLL kernel thread went to sleep
        atomic_thread_fence(memory_order_seq_cst);
        unsigned flags = atomic_load_explicit((_Atomic unsigned *)u->sq_flags, memory_order_acquire);
        if (flags & IORING_SQ_NEED_WAKEUP) {
            int ret = (int)syscall(__NR_io_uring_enter, u->ring_fd, 0, 0, IORING_ENTER_SQ_WAKEUP, NULL, 0);
            if (ret < 0) return -errno;
        }
        return (int)to_submit;
    }
    int ret = (int)syscall(__NR_io_uring_enter, u->ring_fd, to_submit, 0, 0, NULL, 0);
    return ret < 0 ? -errno : ret;
}

int uring_wait_batch(UringCtx *u, uint64_t *out_tags, int32_t *out_res, int max_out, int min_complete) {
    unsigned head = atomic_load_explicit((_Atomic unsigned *)u->cq_head, memory_order_relaxed);
    unsigned mask = *u->cq_mask;
    int got = 0;
    while (got < min_complete) {
        unsigned tail = atomic_load_explicit((_Atomic unsigned *)u->cq_tail, memory_order_acquire);
        while (head != tail && got < max_out) {
            struct io_uring_cqe *cqe = &u->cqes[head & mask];
            out_tags[got] = cqe->user_data;
            out_res[got] = cqe->res;
            head++;
            got++;
            u->inflight--;
        }
        atomic_store_explicit((_Atomic unsigned *)u->cq_head, head, memory_order_release);
        if (got < min_complete) {
            int ret = (int)syscall(__NR_io_uring_enter, u->ring_fd, 0, (unsigned)(min_complete - got),
                                   IORING_ENTER_GETEVENTS, NULL, 0);
            if (ret < 0 && errno != EINTR) return -errno;
        }
    }
    return got;
}
