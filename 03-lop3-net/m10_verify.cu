// Host check for the Maxwell port. Link with the generated lop3_*.cu.
// Reads meta.txt, x_packed.bin, pred_ref.bin from the working directory.
#include <cuda_runtime.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void ck(cudaError_t e, const char* what);

extern "C" __global__ void lop3_fashion_mnist_infer_u8(
    const uint32_t* x_bits,
    uint8_t* out_pred_u8,
    int num_words,
    int num_samples);
extern "C" __global__ void lop3_fashion_mnist_infer_fast(
    const uint32_t* x_bits,
    uint32_t* out_pred_bits,
    int num_words);

static void bench(const char* tag, int samples, int in_dim) {
    int num_words = (samples + 31) / 32;
    int num_warps = (num_words + 31) / 32;
    size_t x_bytes = (size_t)num_warps * (size_t)in_dim * 32u * sizeof(uint32_t);
    size_t y_bytes = (size_t)num_words * 32u;
    size_t bits_bytes = (size_t)4 * (size_t)num_words * sizeof(uint32_t);
    uint32_t* x = nullptr;
    uint8_t* y = nullptr;
    uint32_t* bits = nullptr;
    ck(cudaMalloc(&x, x_bytes), "bench x");
    ck(cudaMalloc(&y, y_bytes), "bench y");
    ck(cudaMalloc(&bits, bits_bytes), "bench bits");
    ck(cudaMemset(x, 0, x_bytes), "bench zero");
    int block = 128;
    int grid = (num_words + block - 1) / block;
    for (int i = 0; i < 3; ++i) {
        lop3_fashion_mnist_infer_u8<<<grid, block>>>(x, y, num_words, samples);
        lop3_fashion_mnist_infer_fast<<<grid, block>>>(x, bits, num_words);
    }
    ck(cudaDeviceSynchronize(), "bench warmup");
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    const int iters = 10;
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i)
        lop3_fashion_mnist_infer_u8<<<grid, block>>>(x, y, num_words, samples);
    cudaEventRecord(b);
    ck(cudaEventSynchronize(b), "bench u8");
    float ms_u8 = 0.f;
    cudaEventElapsedTime(&ms_u8, a, b);
    cudaEventRecord(a);
    for (int i = 0; i < iters; ++i)
        lop3_fashion_mnist_infer_fast<<<grid, block>>>(x, bits, num_words);
    cudaEventRecord(b);
    ck(cudaEventSynchronize(b), "bench fast");
    float ms_fast = 0.f;
    cudaEventElapsedTime(&ms_fast, a, b);
    double n = (double)samples * iters;
    printf("bench %s samples=%d u8_ms=%.3f u8_imgs_per_s=%.0f fast_ms=%.3f fast_imgs_per_s=%.0f\n",
           tag, samples, ms_u8 / iters, n / (ms_u8 / 1e3), ms_fast / iters, n / (ms_fast / 1e3));
    cudaFree(x);
    cudaFree(y);
    cudaFree(bits);
    cudaEventDestroy(a);
    cudaEventDestroy(b);
}

static void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        fprintf(stderr, "%s: %s\n", what, cudaGetErrorString(e));
        exit(1);
    }
}

static char* slurp(const char* path, size_t* n_out) {
    FILE* f = fopen(path, "rb");
    if (!f) { perror(path); exit(1); }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char* b = (char*)malloc((size_t)n + 1);
    if (fread(b, 1, (size_t)n, f) != (size_t)n) { perror("read"); exit(1); }
    fclose(f);
    b[n] = 0;
    *n_out = (size_t)n;
    return b;
}

int main(int argc, char** argv) {
    const char* dir = argc > 1 ? argv[1] : ".";
    char path[512];
    snprintf(path, sizeof(path), "%s/meta.txt", dir);
    size_t meta_n = 0;
    char* meta = slurp(path, &meta_n);
    int num_samples = 0, in_dim = 0;
    char prefix[64] = {0};
    if (sscanf(strstr(meta, "prefix="), "prefix=%63s", prefix) != 1) {
        fprintf(stderr, "bad meta\n");
        return 1;
    }
    sscanf(strstr(meta, "num_samples="), "num_samples=%d", &num_samples);
    sscanf(strstr(meta, "in_dim="), "in_dim=%d", &in_dim);
    free(meta);

    snprintf(path, sizeof(path), "%s/x_packed.bin", dir);
    size_t packed_bytes = 0;
    char* packed = slurp(path, &packed_bytes);
    snprintf(path, sizeof(path), "%s/pred_ref.bin", dir);
    size_t ref_bytes = 0;
    char* ref = slurp(path, &ref_bytes);
    if ((int)ref_bytes < num_samples) {
        fprintf(stderr, "short ref\n");
        return 1;
    }

    int num_words = (num_samples + 31) / 32;
    uint8_t* h_out = (uint8_t*)calloc((size_t)num_words * 32, 1);
    uint32_t* d_x = nullptr;
    uint8_t* d_y = nullptr;
    ck(cudaMalloc(&d_x, packed_bytes), "malloc x");
    ck(cudaMalloc(&d_y, (size_t)num_words * 32), "malloc y");
    ck(cudaMemcpy(d_x, packed, packed_bytes, cudaMemcpyHostToDevice), "copy x");

    int block = 128;
    int grid = (num_words + block - 1) / block;
    cudaEvent_t a, b;
    cudaEventCreate(&a);
    cudaEventCreate(&b);
    cudaEventRecord(a);
    lop3_fashion_mnist_infer_u8<<<grid, block>>>(d_x, d_y, num_words, num_samples);
    ck(cudaGetLastError(), "launch");
    cudaEventRecord(b);
    ck(cudaEventSynchronize(b), "sync");
    float ms = 0.f;
    cudaEventElapsedTime(&ms, a, b);
    ck(cudaMemcpy(h_out, d_y, (size_t)num_samples, cudaMemcpyDeviceToHost), "copy y");

    int match = 0;
    for (int i = 0; i < num_samples; ++i) if (h_out[i] == (uint8_t)ref[i]) match++;
    double imgs_per_s = (ms > 0.f) ? (num_samples / (ms / 1e3)) : 0.0;
    printf("arch_check samples=%d match=%d acc_vs_pytorch=%.4f%% kernel_ms=%.3f imgs/s=%.0f in_dim=%d\n",
           num_samples, match, 100.0 * match / num_samples, ms, imgs_per_s, in_dim);
    bench("4k", 4096, in_dim);
    bench("64k", 65536, in_dim);
    bench("256k", 262144, in_dim);
    return match == num_samples ? 0 : 2;
}
