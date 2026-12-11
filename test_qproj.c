#include "libgpgpu.h"

#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

enum { DIM = 288, BLOCK_THREADS = 32, KERNEL_LIMIT = 64 * 1024 };

typedef struct {
    uint32_t a_off, b_off, c_off;
    uint32_t m, k, n;
} GemmArgs;

_Static_assert(sizeof(float) == 4, "qproj_ref.bin stores 32-bit floats");
_Static_assert(sizeof(GemmArgs) == 24, "gemm.bin expects six 32-bit fields");

static float input[DIM], cpu_weights[DIM * DIM], gpu_weights[DIM * DIM];
static float reference[DIM], result[DIM];
static unsigned char kernel[KERNEL_LIMIT];

static int read_reference(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return -1;
    }

    int ok = fread(input, sizeof(float), DIM, f) == DIM &&
             fread(cpu_weights, sizeof(float), DIM * DIM, f) == DIM * DIM &&
             fread(reference, sizeof(float), DIM, f) == DIM &&
             fgetc(f) == EOF && !ferror(f);
    fclose(f);
    if (!ok)
        fprintf(stderr, "%s: expected exactly 334080 reference bytes\n", path);
    return ok ? 0 : -1;
}

static size_t read_kernel(const char *path)
{
    FILE *f = fopen(path, "rb");
    if (!f) {
        perror(path);
        return 0;
    }

    size_t n = fread(kernel, 1, sizeof(kernel), f);
    int ok = n > 0 && n % 4 == 0 && fgetc(f) == EOF && !ferror(f);
    fclose(f);
    if (!ok)
        fprintf(stderr, "%s: expected a nonempty RV32 binary up to %zu bytes\n",
                path, sizeof(kernel));
    return ok ? n : 0;
}

static int compare_result(void)
{
    unsigned mismatches = 0;
    float max_abs = 0.0f;
    unsigned max_index = 0;

    for (unsigned i = 0; i < DIM; ++i) {
        float err = fabsf(result[i] - reference[i]);
        float limit = fmaxf(1e-4f, 1e-5f * fabsf(reference[i]));
        if (isfinite(err) && err > max_abs) {
            max_abs = err;
            max_index = i;
        }
        if (!isfinite(result[i]) || !isfinite(reference[i]) || err > limit) {
            if (mismatches < 5)
                fprintf(stderr, "Q[%u]: GPU=%g CPU=%g abs_err=%g limit=%g\n",
                        i, result[i], reference[i], err, limit);
            ++mismatches;
        }
    }

    printf("%s: %u/%d Q elements within tolerance; "
           "max finite abs error=%.8g (index %u)\n",
           mismatches ? "FAIL" : "PASS", DIM - mismatches, DIM, max_abs,
           max_index);
    return mismatches ? EXIT_FAILURE : EXIT_SUCCESS;
}

int main(int argc, char **argv)
{
    if (argc != 3) {
        fprintf(stderr, "Usage: %s qproj_ref.bin gemm.bin\n", argv[0]);
        return EXIT_FAILURE;
    }
    if (read_reference(argv[1]) < 0)
        return EXIT_FAILURE;
    size_t kernel_bytes = read_kernel(argv[2]);
    if (!kernel_bytes)
        return EXIT_FAILURE;

    /* The CPU stores W[output][input]; GEMM reads B[input][output]. */
    for (size_t k = 0; k < DIM; ++k)
        for (size_t j = 0; j < DIM; ++j)
            gpu_weights[k * DIM + j] = cpu_weights[j * DIM + k];
    for (size_t j = 0; j < DIM; ++j)
        result[j] = NAN; /* Any output the kernel fails to write must fail. */

    gpgpu_ctx *ctx = malloc(sizeof(*ctx));
    if (!ctx) {
        perror("allocating GPU context");
        return EXIT_FAILURE;
    }
    if (gpuInit(ctx, "/dev/gpgpu", 64ULL * 1024 * 1024) < 0) {
        fprintf(stderr, "gpuInit failed: check /dev/gpgpu and the VRAM mapping\n");
        free(ctx);
        return EXIT_FAILURE;
    }

    int status = EXIT_FAILURE;
    uint64_t code_off = gpuMalloc(ctx, kernel_bytes);
    uint64_t args_off = gpuMalloc(ctx, sizeof(GemmArgs));
    uint64_t a_off = gpuMalloc(ctx, sizeof(input));
    uint64_t b_off = gpuMalloc(ctx, sizeof(gpu_weights));
    uint64_t c_off = gpuMalloc(ctx, sizeof(result));
    if (code_off == UINT64_MAX || args_off == UINT64_MAX ||
        a_off > UINT32_MAX || b_off > UINT32_MAX || c_off > UINT32_MAX) {
        fprintf(stderr, "GPU buffer allocation failed\n");
        goto done;
    }

    const GemmArgs args = {
        (uint32_t)a_off, (uint32_t)b_off, (uint32_t)c_off, 1, DIM, DIM
    };
    if (gpuMemcpy(ctx, code_off, kernel, kernel_bytes, GPU_MEMCPY_H2D) < 0 ||
        gpuMemcpy(ctx, args_off, &args, sizeof(args), GPU_MEMCPY_H2D) < 0 ||
        gpuMemcpy(ctx, a_off, input, sizeof(input), GPU_MEMCPY_H2D) < 0 ||
        gpuMemcpy(ctx, b_off, gpu_weights, sizeof(gpu_weights), GPU_MEMCPY_H2D) < 0 ||
        gpuMemcpy(ctx, c_off, result, sizeof(result), GPU_MEMCPY_H2D) < 0) {
        fprintf(stderr, "GPU upload failed\n");
        goto done;
    }

    uint32_t grid[3] = {(DIM + BLOCK_THREADS - 1) / BLOCK_THREADS, 1, 1};
    uint32_t block[3] = {BLOCK_THREADS, 1, 1};
    printf("Q projection: M=1 K=%d N=%d, %u blocks x %u threads\n",
           DIM, DIM, grid[0], block[0]);
    if (gpuLaunchKernel(ctx, code_off, args_off, grid, block, 0) < 0) {
        fprintf(stderr, "GPU kernel launch failed\n");
        goto done;
    }
    if (gpuMemcpy(ctx, c_off, result, sizeof(result), GPU_MEMCPY_D2H) < 0) {
        fprintf(stderr, "GPU result readback failed\n");
        goto done;
    }
    status = compare_result();

done:
    gpuDestroy(ctx);
    free(ctx);
    return status;
}
