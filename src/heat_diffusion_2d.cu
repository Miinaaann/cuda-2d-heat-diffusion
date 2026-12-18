#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <chrono>
#include <algorithm>
#include <cuda_runtime.h>

// Parameter simulasi dan ukuran blok CUDA (16x16 = 256 thread per blok)
#define NX 512
#define NY 512
#define STEPS 10000
#define ALPHA 0.20f
#define SOURCE_RADIUS 30
#define BLOCK_SIZE 16

#define CUDA_CHECK(call) do {                                                  \
    cudaError_t err = (call);                                                  \
    if (err != cudaSuccess) {                                                  \
        fprintf(stderr, "CUDA Error (%s:%d): %s\n",                            \
                __FILE__, __LINE__, cudaGetErrorString(err));                  \
        exit(EXIT_FAILURE);                                                    \
    }                                                                          \
} while (0)

// Cek apakah sel berada di dalam lingkaran sumber panas pusat (konstan 100 C)
__host__ __device__ inline bool isHeatSource(int r, int c, int nx, int ny) {
    float dx = c - nx * 0.5f, dy = r - ny * 0.5f;
    return (dx * dx + dy * dy <= (float)(SOURCE_RADIUS * SOURCE_RADIUS));
}

// Inisialisasi kondisi awal pelat dan syarat batas Dirichlet di keempat tepi
void initGrid(float *grid, int nx, int ny) {
    for (int r = 0; r < ny; r++) {
        for (int c = 0; c < nx; c++) {
            float val = isHeatSource(r, c, nx, ny) ? 100.0f : 20.0f;
            if (r == 0 || r == ny - 1 || c == 0 || c == nx - 1) val = 20.0f;
            grid[r * nx + c] = val;
        }
    }
}

// 1. Komputasi serial di CPU (Host) dengan metode 5-Point Stencil
void heatDiffusionCPU(float *curr, float *next, int nx, int ny, int steps, float alpha) {
    for (int step = 0; step < steps; step++) {
        for (int r = 1; r < ny - 1; r++) {
            for (int c = 1; c < nx - 1; c++) {
                int idx = r * nx + c;
                if (isHeatSource(r, c, nx, ny)) {
                    next[idx] = 100.0f; // Pertahankan sumber panas pusat tetap 100 C
                } else {
                    float center = curr[idx];
                    float neighbors = curr[(r - 1) * nx + c] + curr[(r + 1) * nx + c]
                                    + curr[r * nx + (c - 1)] + curr[r * nx + (c + 1)];
                    next[idx] = center + alpha * (neighbors - 4.0f * center);
                }
            }
        }
        std::swap(curr, next); // Tukar buffer untuk langkah waktu berikutnya
    }
}

// 2. Kernel GPU Global Memory: tiap thread memproses 1 sel interior langsung dari VRAM
__global__ void heatDiffusionGPU_Global(const float * __restrict__ curr,
                                        float * __restrict__ next,
                                        int nx, int ny, float alpha) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int r = blockIdx.y * blockDim.y + threadIdx.y;

    if (r > 0 && r < ny - 1 && c > 0 && c < nx - 1) {
        int idx = r * nx + c;
        if (isHeatSource(r, c, nx, ny)) {
            next[idx] = 100.0f;
        } else {
            float center = curr[idx];
            float neighbors = curr[(r - 1) * nx + c] + curr[(r + 1) * nx + c]
                            + curr[r * nx + (c - 1)] + curr[r * nx + (c + 1)];
            next[idx] = center + alpha * (neighbors - 4.0f * center);
        }
    }
}

// 3. Kernel GPU Shared Memory: memuat blok 16x16 + halo 1 sel (18x18) ke memori on-chip
__global__ void heatDiffusionGPU_Shared(const float * __restrict__ curr,
                                        float * __restrict__ next,
                                        int nx, int ny, float alpha) {
    __shared__ float tile[BLOCK_SIZE + 2][BLOCK_SIZE + 2];

    const int tx = threadIdx.x, ty = threadIdx.y;
    const int c = blockIdx.x * BLOCK_SIZE + tx;
    const int r = blockIdx.y * BLOCK_SIZE + ty;
    const int tileW = BLOCK_SIZE + 2;
    const int tid = ty * BLOCK_SIZE + tx;

    // Isi seluruh tile 18x18 (324 sel) secara kooperatif oleh 256 thread dalam blok
    for (int i = tid; i < tileW * tileW; i += BLOCK_SIZE * BLOCK_SIZE) {
        int ly = i / tileW, lx = i % tileW;
        int gy = blockIdx.y * BLOCK_SIZE - 1 + ly;
        int gx = blockIdx.x * BLOCK_SIZE - 1 + lx;
        tile[ly][lx] = (gy >= 0 && gy < ny && gx >= 0 && gx < nx) ? curr[gy * nx + gx] : 0.0f;
    }
    __syncthreads(); // Pastikan seluruh tile terisi sebelum membaca sel tetangga

    if (r > 0 && r < ny - 1 && c > 0 && c < nx - 1) {
        if (isHeatSource(r, c, nx, ny)) {
            next[r * nx + c] = 100.0f;
        } else {
            int sr = ty + 1, sc = tx + 1;
            float center = tile[sr][sc];
            float neighbors = tile[sr - 1][sc] + tile[sr + 1][sc]
                            + tile[sr][sc - 1] + tile[sr][sc + 1];
            next[r * nx + c] = center + alpha * (neighbors - 4.0f * center);
        }
    }
}

// Helper eksekusi GPU dan pencatatan waktu Kernel & Total (H2D + Kernel + D2H)
void runGPU(bool useShared, const float *h_init, float *h_out,
            float *dev_curr, float *dev_next, int nx, int ny, int steps, float alpha,
            dim3 gridDim, dim3 blockDim, float &kernelMs, float &totalMs) {
    size_t bytes = (size_t)nx * ny * sizeof(float);
    cudaEvent_t startTotal, stopTotal, startKernel, stopKernel;
    CUDA_CHECK(cudaEventCreate(&startTotal));
    CUDA_CHECK(cudaEventCreate(&stopTotal));
    CUDA_CHECK(cudaEventCreate(&startKernel));
    CUDA_CHECK(cudaEventCreate(&stopKernel));

    CUDA_CHECK(cudaEventRecord(startTotal));
    CUDA_CHECK(cudaMemcpy(dev_curr, h_init, bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dev_next, h_init, bytes, cudaMemcpyHostToDevice));

    float *d_curr = dev_curr, *d_next = dev_next;
    CUDA_CHECK(cudaEventRecord(startKernel));
    for (int step = 0; step < steps; step++) {
        if (useShared) heatDiffusionGPU_Shared<<<gridDim, blockDim>>>(d_curr, d_next, nx, ny, alpha);
        else           heatDiffusionGPU_Global<<<gridDim, blockDim>>>(d_curr, d_next, nx, ny, alpha);
        std::swap(d_curr, d_next);
    }
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventRecord(stopKernel));
    CUDA_CHECK(cudaEventSynchronize(stopKernel));
    CUDA_CHECK(cudaEventElapsedTime(&kernelMs, startKernel, stopKernel));

    CUDA_CHECK(cudaMemcpy(h_out, d_curr, bytes, cudaMemcpyDeviceToHost));
    CUDA_CHECK(cudaEventRecord(stopTotal));
    CUDA_CHECK(cudaEventSynchronize(stopTotal));
    CUDA_CHECK(cudaEventElapsedTime(&totalMs, startTotal, stopTotal));

    CUDA_CHECK(cudaEventDestroy(startTotal));
    CUDA_CHECK(cudaEventDestroy(stopTotal));
    CUDA_CHECK(cudaEventDestroy(startKernel));
    CUDA_CHECK(cudaEventDestroy(stopKernel));
}

int validateResult(const float *ref, const float *test, int n, float tol, float *maxErr) {
    int errors = 0;
    *maxErr = 0.0f;
    for (int i = 0; i < n; i++) {
        float diff = fabsf(ref[i] - test[i]);
        if (diff > *maxErr) *maxErr = diff;
        if (diff > tol) errors++;
    }
    return errors;
}

void saveBinaryGrid(const char *filename, const float *grid, int n) {
    FILE *fp = fopen(filename, "wb");
    if (!fp) { fprintf(stderr, "Gagal menulis %s\n", filename); exit(EXIT_FAILURE); }
    fwrite(grid, sizeof(float), n, fp);
    fclose(fp);
}

int main() {
    const int totalCells = NX * NY;
    const size_t bytes = (size_t)totalCells * sizeof(float);

    int deviceId = 0;
    cudaDeviceProp prop;
    CUDA_CHECK(cudaGetDevice(&deviceId));
    CUDA_CHECK(cudaGetDeviceProperties(&prop, deviceId));

    dim3 blockDim(BLOCK_SIZE, BLOCK_SIZE);
    dim3 gridDim((NX + BLOCK_SIZE - 1) / BLOCK_SIZE, (NY + BLOCK_SIZE - 1) / BLOCK_SIZE);

    printf("Simulasi 2D Heat Diffusion (CPU vs GPU CUDA C)\n");
    printf("GPU: %s (SM %d.%d, %d SM, %.2f GB VRAM)\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount,
           (double)prop.totalGlobalMem / (1024.0 * 1024.0 * 1024.0));
    printf("Grid: %dx%d | Steps: %d | Alpha: %.2f | Block: %dx%d | GridDim: %dx%d\n\n",
           NX, NY, STEPS, ALPHA, blockDim.x, blockDim.y, gridDim.x, gridDim.y);

    float *h_init       = (float *)malloc(bytes);
    float *h_cpu_curr   = (float *)malloc(bytes);
    float *h_cpu_next   = (float *)malloc(bytes);
    float *h_gpu_global = (float *)malloc(bytes);
    float *h_gpu_shared = (float *)malloc(bytes);
    if (!h_init || !h_cpu_curr || !h_cpu_next || !h_gpu_global || !h_gpu_shared) return EXIT_FAILURE;

    initGrid(h_init, NX, NY);
    initGrid(h_cpu_curr, NX, NY);
    initGrid(h_cpu_next, NX, NY);
    saveBinaryGrid("heat_init.bin", h_init, totalCells);

    // 1. Jalankan simulasi di CPU dan ukur waktunya dengan std::chrono
    auto t0 = std::chrono::steady_clock::now();
    heatDiffusionCPU(h_cpu_curr, h_cpu_next, NX, NY, STEPS, ALPHA);
    auto t1 = std::chrono::steady_clock::now();
    double timeCPU = std::chrono::duration<double, std::milli>(t1 - t0).count();
    float *cpuResult = (STEPS % 2 == 0) ? h_cpu_curr : h_cpu_next;

    // 2. Warm-up CUDA context, alokasi memori GPU, lalu jalankan Global & Shared Memory
    CUDA_CHECK(cudaFree(0));
    float *dev_curr = nullptr, *dev_next = nullptr;
    CUDA_CHECK(cudaMalloc((void **)&dev_curr, bytes));
    CUDA_CHECK(cudaMalloc((void **)&dev_next, bytes));

    float gKernel = 0.0f, gTotal = 0.0f, sKernel = 0.0f, sTotal = 0.0f;
    runGPU(false, h_init, h_gpu_global, dev_curr, dev_next, NX, NY, STEPS, ALPHA, gridDim, blockDim, gKernel, gTotal);
    runGPU(true,  h_init, h_gpu_shared, dev_curr, dev_next, NX, NY, STEPS, ALPHA, gridDim, blockDim, sKernel, sTotal);

    saveBinaryGrid("heat_final.bin", h_gpu_shared, totalCells);

    // 3. Validasi hasil GPU terhadap CPU dan tampilkan ringkasan performa
    float maxErrG = 0.0f, maxErrS = 0.0f;
    int errG = validateResult(cpuResult, h_gpu_global, totalCells, 1e-3f, &maxErrG);
    int errS = validateResult(cpuResult, h_gpu_shared, totalCells, 1e-3f, &maxErrS);
    int centerIdx = (NY / 2) * NX + (NX / 2), outerIdx = (NY / 2) * NX + (NX / 2 + 50);

    printf("CPU Serial        : %.3f ms (Speedup 1.00x)\n", timeCPU);
    printf("GPU Global Memory : Kernel %.3f ms (%.2fx) | Total %.3f ms (%.2fx)\n",
           gKernel, timeCPU / gKernel, gTotal, timeCPU / gTotal);
    printf("GPU Shared Memory : Kernel %.3f ms (%.2fx) | Total %.3f ms (%.2fx)\n",
           sKernel, timeCPU / sKernel, sTotal, timeCPU / sTotal);
    printf("Shared vs Global  : %.2fx lebih cepat (Kernel)\n\n", gKernel / sKernel);

    printf("Validasi & Perubahan Suhu (Tol 1e-3):\n");
    printf("- Suhu Pusat (%d,%d)          : %.2f C -> %.4f C\n", NY / 2, NX / 2, h_init[centerIdx], h_gpu_shared[centerIdx]);
    printf("- Suhu Luar Lingkaran (%d,%d) : %.2f C -> %.4f C\n", NY / 2, NX / 2 + 50, h_init[outerIdx], h_gpu_shared[outerIdx]);
    printf("- GPU Global Errors           : %d (Max Error = %.6e)\n", errG, maxErrG);
    printf("- GPU Shared Errors           : %d (Max Error = %.6e)\n", errS, maxErrS);

    CUDA_CHECK(cudaFree(dev_curr));
    CUDA_CHECK(cudaFree(dev_next));
    free(h_init); free(h_cpu_curr); free(h_cpu_next); free(h_gpu_global); free(h_gpu_shared);
    return 0;
}
