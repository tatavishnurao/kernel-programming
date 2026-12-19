#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                              \
    do {                                                              \
        cudaError_t err = (call);                                       \
        if (err != cudaSuccess) {                                      \
            fprintf(stderr, "%s:%d CUDA error: %s\n",                  \
                    __FILE__, __LINE__, cudaGetErrorString(err));      \
            exit(EXIT_FAILURE);                                       \
        }                                                             \
    } while (0)

constexpr int THREADS = 256;

__device__ float block_sum(float value, float* shared)
{
    int tid = threadIdx.x;

    shared[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            shared[tid] += shared[tid + stride];

        __syncthreads();
    }

    float result = shared[0];
    __syncthreads();

    return result;
}

__device__ float block_max(float value, float* shared)
{
    int tid = threadIdx.x;

    shared[tid] = value;
    __syncthreads();

    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1)
    {
        if (tid < stride)
            shared[tid] = fmaxf(shared[tid], shared[tid + stride]);

        __syncthreads();
    }

    float result = shared[0];
    __syncthreads();

    return result;
}

// One CUDA block per row.
//
// x, residual, weight: FP32
// output: symmetric INT8
// scales: one FP32 dequantization scale per row.
//
// Assumes finite inputs and positive epsilon.

__global__ void fused_rmsnorm_quant(
    const float* __restrict__ x,
    const float* __restrict__ residual,
    const float* __restrict__ weight,
    int8_t* __restrict__ output,
    float* __restrict__ scales,
    int d,
    float eps)
{
    __shared__ float shared[THREADS];

    int row = blockIdx.x;
    int tid = threadIdx.x;

    size_t base = static_cast<size_t>(row) * d;

    // Step 1: Sum of squared residual activations.

    float sum_sq = 0.0f;

    for (int col = tid; col < d; col += blockDim.x)
    {
        float v = x[base + col] + residual[base + col];
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = block_sum(sum_sq, shared);

    float inv_rms = rsqrtf(sum_sq / static_cast<float>(d) + eps);

    // Step 2: Find maximum absolute normalized value.

    float local_max = 0.0f;

    for (int col = tid; col < d; col += blockDim.x)
    {
        float v = x[base + col] + residual[base + col];
        float normalized = v * inv_rms * weight[col];

        local_max = fmaxf(local_max, fabsf(normalized));
    }

    float max_abs = block_max(local_max, shared);

    // Zero rows use scale 1 and produce zero output.

    float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;

    if (tid == 0)
        scales[row] = scale;

    // Step 3: Quantize directly into the output buffer.

    for (int col = tid; col < d; col += blockDim.x)
    {
        float v = x[base + col] + residual[base + col];
        float normalized = v * inv_rms * weight[col];

        float q = normalized / scale;
        q = fminf(127.0f, fmaxf(-127.0f, q));

        output[base + col] =
            static_cast<int8_t>(__float2int_rn(q));
    }
}

// Separate baseline kernels.

__global__ void residual_add(
    const float* x,
    const float* residual,
    float* tmp,
    size_t n)
{
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x
               + threadIdx.x;

    if (i < n)
        tmp[i] = x[i] + residual[i];
}

__global__ void rmsnorm(
    const float* x,
    const float* weight,
    float* out,
    int d,
    float eps)
{
    __shared__ float shared[THREADS];

    int row = blockIdx.x;
    size_t base = static_cast<size_t>(row) * d;

    float sum_sq = 0.0f;

    for (int col = threadIdx.x; col < d; col += blockDim.x)
    {
        float v = x[base + col];
        sum_sq = fmaf(v, v, sum_sq);
    }

    sum_sq = block_sum(sum_sq, shared);

    float inv_rms = rsqrtf(sum_sq / static_cast<float>(d) + eps);

    for (int col = threadIdx.x; col < d; col += blockDim.x)
        out[base + col] = x[base + col] * inv_rms * weight[col];
}

__global__ void quantize_rows(
    const float* x,
    int8_t* out,
    float* scales,
    int d)
{
    __shared__ float shared[THREADS];

    int row = blockIdx.x;
    size_t base = static_cast<size_t>(row) * d;

    float local_max = 0.0f;

    for (int col = threadIdx.x; col < d; col += blockDim.x)
        local_max = fmaxf(local_max, fabsf(x[base + col]));

    float max_abs = block_max(local_max, shared);
    float scale = max_abs > 0.0f ? max_abs / 127.0f : 1.0f;

    if (threadIdx.x == 0)
        scales[row] = scale;

    for (int col = threadIdx.x; col < d; col += blockDim.x)
    {
        float q = x[base + col] / scale;
        q = fminf(127.0f, fmaxf(-127.0f, q));

        out[base + col] =
            static_cast<int8_t>(__float2int_rn(q));
    }
}

template<typename T>
T* allocate_device(size_t count)
{
    T* ptr = nullptr;

    CUDA_CHECK(cudaMalloc(
        reinterpret_cast<void**>(&ptr),
        count * sizeof(T)
    ));

    return ptr;
}

int main(int argc, char** argv)
{
    int rows = 1024;
    int d = 4096;
    int iters = 100;
    int repeats = 7;

    bool fused = true;
    bool profile = false;

    constexpr float eps = 1e-6f;

    for (int i = 1; i < argc; ++i)
    {
        if (!strcmp(argv[i], "--profile"))
            profile = true;
        else if (!strcmp(argv[i], "--mode") && i + 1 < argc)
        {
            const char* mode = argv[++i];

            if (!strcmp(mode, "fused"))
                fused = true;
            else if (!strcmp(mode, "unfused"))
                fused = false;
            else
            {
                fprintf(stderr, "Invalid mode\n");
                return EXIT_FAILURE;
            }
        }
        else if (i + 1 < argc && !strcmp(argv[i], "--rows"))
            rows = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--d"))
            d = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--iters"))
            iters = atoi(argv[++i]);
        else if (i + 1 < argc && !strcmp(argv[i], "--repeats"))
            repeats = atoi(argv[++i]);
        else
        {
            fprintf(stderr, "Unknown or incomplete argument: %s\n", argv[i]);
            return EXIT_FAILURE;
        }
    }

    if (rows <= 0 || d <= 0 || iters <= 0 || repeats <= 0)
    {
        fprintf(stderr, "Dimensions and iteration counts must be positive\n");
        return EXIT_FAILURE;
    }

    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    printf("GPU=%s SM=%d%d SMs=%d\n",
           prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    size_t n = static_cast<size_t>(rows) * d;

    std::vector<float> hx(n), hr(n), hw(d);
    std::vector<int8_t> hq(n);
    std::vector<float> hs(rows);

    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (size_t i = 0; i < n; ++i)
    {
        hx[i] = dist(rng);
        hr[i] = dist(rng);
    }

    for (int i = 0; i < d; ++i)
        hw[i] = 1.0f + 0.1f * dist(rng);

    float* dx = allocate_device<float>(n);
    float* dr = allocate_device<float>(n);
    float* dw = allocate_device<float>(d);
    float* tmp = allocate_device<float>(n);
    float* norm = allocate_device<float>(n);

    int8_t* dq = allocate_device<int8_t>(n);
    float* ds = allocate_device<float>(rows);

    CUDA_CHECK(cudaMemcpy(dx, hx.data(), n * sizeof(float),
                          cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(dr, hr.data(), n * sizeof(float),
                          cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(dw, hw.data(), d * sizeof(float),
                          cudaMemcpyHostToDevice));

    auto launch = [&]()
    {
        if (fused)
        {
            fused_rmsnorm_quant<<<rows, THREADS>>>(
                dx, dr, dw, dq, ds, d, eps
            );

            CUDA_CHECK(cudaGetLastError());
        }
        else
        {
            unsigned blocks = static_cast<unsigned>(
                (n + THREADS - 1) / THREADS
            );

            residual_add<<<blocks, THREADS>>>(dx, dr, tmp, n);
            CUDA_CHECK(cudaGetLastError());

            rmsnorm<<<rows, THREADS>>>(tmp, dw, norm, d, eps);
            CUDA_CHECK(cudaGetLastError());

            quantize_rows<<<rows, THREADS>>>(norm, dq, ds, d);
            CUDA_CHECK(cudaGetLastError());
        }
    };

    // Validate before timing.

    CUDA_CHECK(cudaMemset(dq, 0x80, n * sizeof(int8_t)));
    CUDA_CHECK(cudaMemset(ds, 0xff, rows * sizeof(float)));

    launch();

    CUDA_CHECK(cudaMemcpy(hq.data(), dq, n * sizeof(int8_t),
                          cudaMemcpyDeviceToHost));

    CUDA_CHECK(cudaMemcpy(hs.data(), ds, rows * sizeof(float),
                          cudaMemcpyDeviceToHost));

    double max_scale_error = 0.0;
    double error_sq = 0.0;
    double ref_sq = 0.0;
    int max_quant_difference = 0;

    for (int row = 0; row < rows; ++row)
    {
        size_t base = static_cast<size_t>(row) * d;

        double sum_sq = 0.0;

        for (int col = 0; col < d; ++col)
        {
            double v = static_cast<double>(hx[base + col])
                       + hr[base + col];

            sum_sq += v * v;
        }

        double inv_rms = 1.0 / sqrt(sum_sq / d + eps);
        double max_abs = 0.0;

        std::vector<double> normalized(d);

        for (int col = 0; col < d; ++col)
        {
            double v = static_cast<double>(hx[base + col])
                       + hr[base + col];

            normalized[col] = v * inv_rms * hw[col];

            max_abs = std::max(
                max_abs, fabs(normalized[col])
            );
        }

        double ref_scale = max_abs > 0.0 ? max_abs / 127.0 : 1.0;

        if (!std::isfinite(hs[row]) || hs[row] <= 0.0f)
        {
            fprintf(stderr, "FAIL invalid scale row=%d\n", row);
            return EXIT_FAILURE;
        }

        double scale_error = fabs(hs[row] - ref_scale);

        max_scale_error = std::max(max_scale_error, scale_error);

        if (scale_error > 1e-6 + 1e-4 * ref_scale)
        {
            fprintf(stderr, "FAIL scale row=%d\n", row);
            return EXIT_FAILURE;
        }

        for (int col = 0; col < d; ++col)
        {
            double scaled = normalized[col] / ref_scale;
            scaled = std::max(-127.0, std::min(127.0, scaled));

            int ref_q = static_cast<int>(nearbyint(scaled));
            int actual_q = static_cast<int>(hq[base + col]);

            int q_diff = abs(actual_q - ref_q);

            max_quant_difference = std::max(
                max_quant_difference, q_diff
            );

            // FP32 rounding can move a value across a quantization boundary.

            if (actual_q < -127 || q_diff > 1)
            {
                fprintf(stderr, "FAIL row=%d col=%d q=%d ref=%d\n",
                        row, col, actual_q, ref_q);

                return EXIT_FAILURE;
            }

            double reconstructed = actual_q * static_cast<double>(hs[row]);
            double error = reconstructed - normalized[col];

            error_sq += error * error;
            ref_sq += normalized[col] * normalized[col];
        }
    }

    printf("PASS mode=%s rows=%d d=%d "
           "max_scale_error=%.9g max_quant_difference=%d "
           "dequant_relative_L2=%.9g\n",
           fused ? "fused" : "unfused",
           rows, d, max_scale_error,
           max_quant_difference,
           sqrt(error_sq / std::max(ref_sq, 1e-30)));

    // Warmup.

    for (int i = 0; i < 10; ++i)
        launch();

    CUDA_CHECK(cudaDeviceSynchronize());

    if (profile)
    {
        CUDA_CHECK(cudaProfilerStart());

        launch();

        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());
    }
    else
    {
        cudaEvent_t start, stop;

        CUDA_CHECK(cudaEventCreate(&start));
        CUDA_CHECK(cudaEventCreate(&stop));

        std::vector<float> times;

        for (int r = 0; r < repeats; ++r)
        {
            CUDA_CHECK(cudaEventRecord(start));

            for (int i = 0; i < iters; ++i)
                launch();

            CUDA_CHECK(cudaEventRecord(stop));
            CUDA_CHECK(cudaEventSynchronize(stop));

            float ms = 0.0f;

            CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));

            times.push_back(ms / iters);

            printf("batch=%d mean_ms=%.9g\n", r, ms / iters);
        }

        std::sort(times.begin(), times.end());

        double median = times[times.size() / 2];

        if (times.size() % 2 == 0)
            median = 0.5 * (times[times.size() / 2 - 1] + median);

        printf("RESULT mode=%s rows=%d d=%d "
               "median_ms=%.9g min_ms=%.9g max_ms=%.9g\n",
               fused ? "fused" : "unfused",
               rows, d, median, times.front(), times.back());

        CUDA_CHECK(cudaEventDestroy(start));
        CUDA_CHECK(cudaEventDestroy(stop));
    }

    CUDA_CHECK(cudaFree(dx));
    CUDA_CHECK(cudaFree(dr));
    CUDA_CHECK(cudaFree(dw));
    CUDA_CHECK(cudaFree(tmp));
    CUDA_CHECK(cudaFree(norm));
    CUDA_CHECK(cudaFree(dq));
    CUDA_CHECK(cudaFree(ds));

    return EXIT_SUCCESS;
}