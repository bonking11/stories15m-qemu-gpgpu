#include "qproj_gpu.h"
#include "libgpgpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { BLOCK_THREADS = 32, KERNEL_LIMIT = 4096 };

typedef struct {
    uint32_t a_off, b_off, c_off, m, k, n;
} GemmArgs;

_Static_assert(sizeof(float) == 4, "GEMM expects FP32");
_Static_assert(sizeof(GemmArgs) == 24, "GEMM expects six 32-bit fields");

static struct {
    gpgpu_ctx *ctx;
    uint64_t kernel_off, args_off, input_off, output_off;
    size_t launches, verified;
    float max_error;
    int verify;
} gpu;

static size_t read_kernel(const char *path, unsigned char code[KERNEL_LIMIT])
{
    FILE *file = fopen(path, "rb");
    if (!file) {
        perror(path);
        return 0;
    }
    size_t bytes = fread(code, 1, KERNEL_LIMIT, file);
    int ok = bytes && bytes % 4 == 0 && fgetc(file) == EOF && !ferror(file);
    fclose(file);
    if (!ok)
        fprintf(stderr, "[qproj] invalid or oversized GEMM binary: %s\n", path);
    return ok ? bytes : 0;
}

int qproj_gpu_init(const float *weights, int dim, const char *kernel_path)
{
    if (gpu.ctx || !weights || dim != QPROJ_DIM) {
        fprintf(stderr, "[qproj] expected uninitialized Stories15M with dim=%d\n",
                QPROJ_DIM);
        return -1;
    }

    unsigned char code[KERNEL_LIMIT];
    size_t bytes = read_kernel(kernel_path, code);
    if (!bytes)
        return -1;

    gpgpu_ctx *ctx = malloc(sizeof(*ctx));
    if (!ctx || gpuInit(ctx, "/dev/gpgpu", 64ULL * 1024 * 1024) < 0) {
        fprintf(stderr, "[qproj] could not initialize /dev/gpgpu\n");
        free(ctx);
        return -1;
    }
    gpu.ctx = ctx;
    const char *verify = getenv("QPROJ_VERIFY");
    gpu.verify = verify && strcmp(verify, "1") == 0;

    const size_t vector_bytes = QPROJ_DIM * sizeof(float);
    const size_t weights_bytes = QPROJ_DIM * vector_bytes;
    gpu.kernel_off = gpuMalloc(ctx, bytes);
    gpu.args_off = gpuMalloc(ctx, sizeof(GemmArgs));
    gpu.input_off = gpuMalloc(ctx, vector_bytes);
    uint64_t weights_off = gpuMalloc(ctx, weights_bytes);
    gpu.output_off = gpuMalloc(ctx, vector_bytes);
    if (gpu.kernel_off == UINT64_MAX || gpu.args_off == UINT64_MAX ||
        gpu.input_off > UINT32_MAX || weights_off > UINT32_MAX ||
        gpu.output_off > UINT32_MAX) {
        fprintf(stderr, "[qproj] could not allocate GEMM buffers\n");
        goto fail;
    }

    float *transposed = malloc(weights_bytes);
    if (!transposed) {
        perror("[qproj] allocating transposed weights");
        goto fail;
    }
    /* llama2.c stores W[output][input]; GEMM reads B[input][output]. */
    for (size_t k = 0; k < QPROJ_DIM; ++k)
        for (size_t j = 0; j < QPROJ_DIM; ++j)
            transposed[k * QPROJ_DIM + j] = weights[j * QPROJ_DIM + k];

    const GemmArgs args = {
        (uint32_t)gpu.input_off, (uint32_t)weights_off, (uint32_t)gpu.output_off,
        1, QPROJ_DIM, QPROJ_DIM
    };
    int ok = gpuMemcpy(ctx, gpu.kernel_off, code, bytes, GPU_MEMCPY_H2D) >= 0 &&
             gpuMemcpy(ctx, weights_off, transposed, weights_bytes,
                       GPU_MEMCPY_H2D) >= 0 &&
             gpuMemcpy(ctx, gpu.args_off, &args, sizeof(args), GPU_MEMCPY_H2D) >= 0;
    free(transposed);
    if (!ok) {
        fprintf(stderr, "[qproj] could not upload kernel, weights or arguments\n");
        goto fail;
    }
    fprintf(stderr, "[qproj] layer 0 Q weights uploaded once (%zu bytes)\n",
            weights_bytes);
    return 0;

fail:
    qproj_gpu_destroy();
    return -1;
}

int qproj_gpu_run(const float *input, float *output)
{
    if (!gpu.ctx)
        return -1;
    const size_t bytes = QPROJ_DIM * sizeof(float);
    uint32_t grid[3] = {QPROJ_DIM / BLOCK_THREADS, 1, 1};
    uint32_t block[3] = {BLOCK_THREADS, 1, 1};

    for (size_t j = 0; j < QPROJ_DIM; ++j)
        output[j] = NAN; /* Detect output elements the kernel leaves untouched. */
    if (gpuMemcpy(gpu.ctx, gpu.input_off, input, bytes, GPU_MEMCPY_H2D) < 0 ||
        gpuMemcpy(gpu.ctx, gpu.output_off, output, bytes, GPU_MEMCPY_H2D) < 0 ||
        gpuLaunchKernel(gpu.ctx, gpu.kernel_off, gpu.args_off, grid, block, 0) < 0 ||
        gpuMemcpy(gpu.ctx, gpu.output_off, output, bytes, GPU_MEMCPY_D2H) < 0)
        return -1;

    for (size_t j = 0; j < QPROJ_DIM; ++j) {
        if (!isfinite(output[j])) {
            fprintf(stderr, "[qproj] missing or non-finite GPU output at Q[%zu]\n", j);
            return -1;
        }
    }
    ++gpu.launches;
    return 0;
}

int qproj_gpu_verification_enabled(void)
{
    return gpu.verify;
}

int qproj_gpu_check(const float *output, const float *reference, int pos)
{
    for (size_t j = 0; j < QPROJ_DIM; ++j) {
        float err = fabsf(output[j] - reference[j]);
        float limit = fmaxf(1e-4f, 1e-5f * fabsf(reference[j]));
        if (!isfinite(err) || err > limit) {
            fprintf(stderr, "[qproj] mismatch pos=%d Q[%zu]: GPU=%g CPU=%g\n",
                    pos, j, output[j], reference[j]);
            return -1;
        }
        gpu.max_error = fmaxf(gpu.max_error, err);
    }
    ++gpu.verified;
    return 0;
}

void qproj_gpu_destroy(void)
{
    if (!gpu.ctx)
        return;
    fprintf(stderr, "[qproj] GPU launches=%zu, CPU-verified=%zu", gpu.launches,
            gpu.verified);
    if (gpu.verified)
        fprintf(stderr, ", max abs error=%.8g", gpu.max_error);
    fputc('\n', stderr);
    gpuDestroy(gpu.ctx);
    free(gpu.ctx);
    memset(&gpu, 0, sizeof(gpu));
}
