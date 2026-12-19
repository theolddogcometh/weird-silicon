// Same MLP shapes as the 3090 table, for Tesla M10 (sm_50).
// Maxwell has no tensor cores and rejects CUBLAS_COMPUTE_16F. Inputs stay FP16.
// The GEMM accumulates in FP32 (CUBLAS_COMPUTE_32F), which this chip can run.
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

__global__ void bias_relu_fp16_kernel(__half* __restrict__ y, const __half* __restrict__ b, int rows, int cols) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = rows * cols;
    if (idx >= total) return;
    int c = idx % cols;
    float v = __half2float(y[idx]) + __half2float(b[c]);
    y[idx] = __float2half(v > 0.0f ? v : 0.0f);
}

__global__ void bias_argmax10_fp16_kernel(
    const __half* __restrict__ y, const __half* __restrict__ b, uint8_t* __restrict__ out_pred, int rows
) {
    int r = blockIdx.x * blockDim.x + threadIdx.x;
    if (r >= rows) return;
    const __half* row = y + (size_t)r * 10u;
    float best_v = __half2float(row[0]) + __half2float(b[0]);
    uint8_t best_c = 0;
    for (int c = 1; c < 10; ++c) {
        float v = __half2float(row[c]) + __half2float(b[c]);
        if (v > best_v) { best_v = v; best_c = (uint8_t)c; }
    }
    out_pred[r] = best_c;
}

struct Net {
    cublasHandle_t handle;
    int h1, h2;
    __half *w1, *b1, *w2, *b2, *w3, *b3;
    cublasGemmAlgo_t algo;
};

static int gemm_ok(cublasStatus_t s) { return s == CUBLAS_STATUS_SUCCESS; }

static void step(Net* m, const __half* x, __half* a1, __half* a2, __half* logits, uint8_t* pred, int batch) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    auto gemm = [&](int m_dim, int n, int k, const __half* A, int lda, const __half* B, int ldb, __half* C, int ldc) {
        cublasStatus_t st = cublasGemmEx(
            m->handle, CUBLAS_OP_T, CUBLAS_OP_N, m_dim, n, k,
            &alpha, A, CUDA_R_16F, lda, B, CUDA_R_16F, ldb, &beta, C, CUDA_R_16F, ldc,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT
        );
        if (!gemm_ok(st)) {
            fprintf(stderr, "cublas %d\n", (int)st);
            exit(2);
        }
    };
    gemm(m->h1, batch, 784, m->w1, 784, x, 784, a1, m->h1);
    bias_relu_fp16_kernel<<<(batch * m->h1 + 255) / 256, 256>>>(a1, m->b1, batch, m->h1);
    gemm(m->h2, batch, m->h1, m->w2, m->h1, a1, m->h1, a2, m->h2);
    bias_relu_fp16_kernel<<<(batch * m->h2 + 255) / 256, 256>>>(a2, m->b2, batch, m->h2);
    gemm(10, batch, m->h2, m->w3, m->h2, a2, m->h2, logits, 10);
    bias_argmax10_fp16_kernel<<<(batch + 255) / 256, 256>>>(logits, m->b3, pred, batch);
}

static float bench(Net* m, int batch, int warmup, int iters) {
    size_t x_n = (size_t)batch * 784u;
    __half *x, *a1, *a2, *logits;
    uint8_t* pred;
    cudaMalloc(&x, x_n * sizeof(__half));
    cudaMalloc(&a1, (size_t)batch * m->h1 * sizeof(__half));
    cudaMalloc(&a2, (size_t)batch * m->h2 * sizeof(__half));
    cudaMalloc(&logits, (size_t)batch * 10u * sizeof(__half));
    cudaMalloc(&pred, (size_t)batch);
    cudaMemset(x, 0, x_n * sizeof(__half));
    for (int i = 0; i < warmup; ++i) step(m, x, a1, a2, logits, pred, batch);
    cudaDeviceSynchronize();
    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    cudaEventRecord(e0);
    for (int i = 0; i < iters; ++i) step(m, x, a1, a2, logits, pred, batch);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaFree(x); cudaFree(a1); cudaFree(a2); cudaFree(logits); cudaFree(pred);
    cudaEventDestroy(e0); cudaEventDestroy(e1);
    return ms / (float)iters;
}

int main() {
    const int shapes[][2] = {{64, 32}, {128, 64}, {512, 256}};
    const int batches[] = {4096, 65536, 262144};
    for (int s = 0; s < 3; ++s) {
        int h1 = shapes[s][0], h2 = shapes[s][1];
        long params = (long)784 * h1 + h1 + (long)h1 * h2 + h2 + (long)h2 * 10 + 10;
        Net m{};
        cublasCreate(&m.handle);
        cublasSetMathMode(m.handle, CUBLAS_TENSOR_OP_MATH);
        m.h1 = h1; m.h2 = h2; m.algo = CUBLAS_GEMM_DEFAULT_TENSOR_OP;
        cudaMalloc(&m.w1, (size_t)784 * h1 * sizeof(__half));
        cudaMalloc(&m.b1, (size_t)h1 * sizeof(__half));
        cudaMalloc(&m.w2, (size_t)h1 * h2 * sizeof(__half));
        cudaMalloc(&m.b2, (size_t)h2 * sizeof(__half));
        cudaMalloc(&m.w3, (size_t)h2 * 10 * sizeof(__half));
        cudaMalloc(&m.b3, 10 * sizeof(__half));
        cudaMemset(m.w1, 0, (size_t)784 * h1 * sizeof(__half));
        cudaMemset(m.w2, 0, (size_t)h1 * h2 * sizeof(__half));
        cudaMemset(m.w3, 0, (size_t)h2 * 10 * sizeof(__half));
        cudaMemset(m.b1, 0, (size_t)h1 * sizeof(__half));
        cudaMemset(m.b2, 0, (size_t)h2 * sizeof(__half));
        cudaMemset(m.b3, 0, 10 * sizeof(__half));
        for (int b = 0; b < 3; ++b) {
            int batch = batches[b];
            float ms = bench(&m, batch, 3, 10);
            double rate = batch / (ms / 1e3);
            printf("mlp %d,%d params=%ld fp16_bytes=%ld batch=%d ms=%.3f imgs_per_s=%.0f compute=fp32\n",
                   h1, h2, params, params * 2, batch, ms, rate);
            fflush(stdout);
        }
        cudaFree(m.w1); cudaFree(m.b1); cudaFree(m.w2); cudaFree(m.b2); cudaFree(m.w3); cudaFree(m.b3);
        cublasDestroy(m.handle);
    }
    return 0;
}
