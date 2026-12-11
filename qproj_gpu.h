#ifndef STORIES15M_QPROJ_GPU_H
#define STORIES15M_QPROJ_GPU_H

enum { QPROJ_DIM = 288 };

int qproj_gpu_init(const float *weights, int dim, const char *kernel_path);
int qproj_gpu_run(const float *input, float *output);
int qproj_gpu_verification_enabled(void);
int qproj_gpu_check(const float *output, const float *reference, int pos);
void qproj_gpu_destroy(void);

#endif
