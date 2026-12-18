#include <cuda_runtime.h>
#include <cuda_profiler_api.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                  \
    do {                                                                  \
        cudaError_t status_ = (call);                                       \
        if (status_ != cudaSuccess) {                                      \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n",                 \
                         __FILE__, __LINE__, cudaGetErrorString(status_)); \
            std::exit(EXIT_FAILURE);                                      \
        }                                                                 \
    } while (0)

constexpr int TILE = 16;

// Tokens must be pre-grouped by expert; offsets has experts + 1 entries.

__global__ void grouped_gemm(
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C,
    const int* __restrict__ offsets,
    int N,
    int K)
{
    const int expert = blockIdx.z;
    const int start = offsets[expert];
    const int count = offsets[expert + 1] - start;

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;

    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    if (blockIdx.y * TILE >= count)
        return;

    __shared__ float a_tile[TILE][TILE];
    __shared__ float b_tile[TILE][TILE];

    const float* expert_b =
        B + static_cast<size_t>(expert) * K * N;

    float acc = 0.0f;

    for (int k = 0; k < K; k += TILE)
    {
        const int ak = k + tx;
        const int bk = k + ty;

        a_tile[ty][tx] =
            (row < count && ak < K)
            ? A[static_cast<size_t>(start + row) * K + ak]
            : 0.0f;

        b_tile[ty][tx] =
            (bk < K && col < N)
            ? expert_b[static_cast<size_t>(bk) * N + col]
            : 0.0f;

        __syncthreads();

        #pragma unroll
        for (int j = 0; j < TILE; ++j)
        {
            acc = fmaf(
                a_tile[ty][j],
                b_tile[j][tx],
                acc
            );
        }

        __syncthreads();
    }

    if (row < count && col < N)
    {
        C[static_cast<size_t>(start + row) * N + col] = acc;
    }
}

void launch_grouped_gemm(
    const float* A,
    const float* B,
    float* C,
    const int* offsets,
    int N,
    int K,
    int max_tokens_per_expert,
    int experts,
    cudaStream_t stream = nullptr)
{
    if (N <= 0 || K <= 0 ||
        max_tokens_per_expert <= 0 || experts <= 0)
        return;

    const dim3 block(TILE, TILE);

    const dim3 grid(
        (N - 1) / TILE + 1,
        (max_tokens_per_expert - 1) / TILE + 1,
        experts
    );

    grouped_gemm<<<grid, block, 0, stream>>>(
        A, B, C, offsets, N, K
    );

    CUDA_CHECK(cudaGetLastError());
}

struct Options
{
    int experts = 8;
    int tokens = 64;
    int n = 1024;
    int k = 1024;
    int iters = 100;
    int repeats = 7;
    int warmup = 10;

    bool skew = false;
    bool profile = false;
    bool self_test = false;
};

int parse_int(const char* text)
{
    char* end = nullptr;
    long value = std::strtol(text, &end, 10);

    if (!text[0] || *end != '\0' ||
        value <= 0 || value > 100000000)
    {
        std::fprintf(stderr, "Invalid positive integer: %s\n", text);
        std::exit(EXIT_FAILURE);
    }

    return static_cast<int>(value);
}

Options parse_options(int argc, char** argv)
{
    Options opt;

    for (int i = 1; i < argc; ++i)
    {
        if (!std::strcmp(argv[i], "--profile"))
            opt.profile = true;
        else if (!std::strcmp(argv[i], "--self-test"))
            opt.self_test = true;
        else if (!std::strcmp(argv[i], "--skew"))
            opt.skew = true;
        else
        {
            if (i + 1 >= argc)
            {
                std::fprintf(stderr, "Missing argument: %s\n", argv[i]);
                std::exit(EXIT_FAILURE);
            }

            const char* key = argv[i];
            int value = parse_int(argv[++i]);

            if (!std::strcmp(key, "--experts"))
                opt.experts = value;
            else if (!std::strcmp(key, "--tokens"))
                opt.tokens = value;
            else if (!std::strcmp(key, "--n"))
                opt.n = value;
            else if (!std::strcmp(key, "--k"))
                opt.k = value;
            else if (!std::strcmp(key, "--iters"))
                opt.iters = value;
            else if (!std::strcmp(key, "--repeats"))
                opt.repeats = value;
            else if (!std::strcmp(key, "--warmup"))
                opt.warmup = value;
            else
            {
                std::fprintf(stderr, "Unknown option: %s\n", key);
                std::exit(EXIT_FAILURE);
            }
        }
    }

    return opt;
}

// Skew: half the tokens go to expert 0.

std::vector<int> make_offsets(
    int experts,
    int tokens_per_expert,
    bool skew)
{
    const int64_t total64 =
        static_cast<int64_t>(experts) * tokens_per_expert;

    if (total64 > INT32_MAX)
    {
        std::fprintf(stderr, "Too many tokens for int offsets\n");
        std::exit(EXIT_FAILURE);
    }

    const int total = static_cast<int>(total64);

    std::vector<int> offsets(experts + 1, 0);

    if (!skew || experts == 1)
    {
        for (int e = 0; e <= experts; ++e)
            offsets[e] = e * tokens_per_expert;

        return offsets;
    }

    const int first = total / 2;
    const int remaining = total - first;

    offsets[1] = first;

    for (int e = 1; e < experts; ++e)
    {
        offsets[e + 1] =
            first + static_cast<int>(
                static_cast<int64_t>(remaining) * e /
                (experts - 1)
            );
    }

    return offsets;
}

void fill_random(std::vector<float>& data, uint32_t seed)
{
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    for (float& x : data)
        x = dist(rng);
}

struct DeviceBuffer
{
    void* ptr = nullptr;

    explicit DeviceBuffer(size_t bytes)
    {
        CUDA_CHECK(cudaMalloc(&ptr, bytes));
    }

    ~DeviceBuffer()
    {
        if (ptr)
            cudaFree(ptr);
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;

    template<typename T>
    T* as()
    {
        return static_cast<T*>(ptr);
    }
};

// Double-precision CPU reference; samples up to 4096 outputs.

bool validate(
    const std::vector<float>& A,
    const std::vector<float>& B,
    const std::vector<float>& C,
    const std::vector<int>& offsets,
    int N,
    int K)
{
    const int total_tokens = offsets.back();
    const int experts = static_cast<int>(offsets.size()) - 1;

    const size_t elements = C.size();
    const size_t checks = std::min<size_t>(elements, 4096);

    std::mt19937 rng(12345);

    double max_abs = 0.0;
    double error_sq = 0.0;
    double ref_sq = 0.0;

    for (size_t i = 0; i < checks; ++i)
    {
        size_t index =
            (checks == elements)
            ? i
            : static_cast<size_t>(rng()) % elements;

        const int row = static_cast<int>(index / N);
        const int col = static_cast<int>(index % N);

        if (row >= total_tokens)
            return false;

        const int expert = static_cast<int>(
            std::upper_bound(
                offsets.begin(), offsets.end(), row
            ) - offsets.begin()
        ) - 1;

        if (expert < 0 || expert >= experts)
            return false;

        const size_t a_base = static_cast<size_t>(row) * K;
        const size_t b_base =
            static_cast<size_t>(expert) * K * N;

        double ref = 0.0;

        for (int k = 0; k < K; ++k)
        {
            ref += static_cast<double>(A[a_base + k]) *
                   static_cast<double>(
                       B[b_base + static_cast<size_t>(k) * N + col]
                   );
        }

        const double actual = C[index];

        if (!std::isfinite(actual))
        {
            std::fprintf(stderr, "FAIL non-finite output at %zu\n", index);
            return false;
        }

        const double error = std::abs(actual - ref);

        max_abs = std::max(max_abs, error);
        error_sq += error * error;
        ref_sq += ref * ref;

        const double tolerance = 2e-4 + 2e-4 * std::abs(ref);

        if (error > tolerance)
        {
            std::fprintf(
                stderr,
                "FAIL index=%zu actual=%.9g ref=%.9g error=%.9g\n",
                index, actual, ref, error
            );

            return false;
        }
    }

    const double rel_l2 =
        std::sqrt(error_sq / std::max(ref_sq, 1e-30));

    std::printf(
        "PASS checks=%zu/%zu max_abs=%.9g relative_L2=%.9g\n",
        checks, elements, max_abs, rel_l2
    );

    return true;
}

int run(const Options& opt)
{
    if (opt.experts > 65535 ||
        (static_cast<int64_t>(opt.experts) * opt.tokens + TILE - 1)
            / TILE > 65535)
    {
        std::fprintf(stderr, "Shape exceeds supported grid limits\n");
        return EXIT_FAILURE;
    }

    const std::vector<int> offsets =
        make_offsets(opt.experts, opt.tokens, opt.skew);

    const int total_tokens = offsets.back();

    int max_tokens = 0;

    for (int e = 0; e < opt.experts; ++e)
    {
        max_tokens = std::max(
            max_tokens,
            offsets[e + 1] - offsets[e]
        );
    }

    const size_t a_count =
        static_cast<size_t>(total_tokens) * opt.k;

    const size_t b_count =
        static_cast<size_t>(opt.experts) * opt.k * opt.n;

    const size_t c_count =
        static_cast<size_t>(total_tokens) * opt.n;

    std::vector<float> A(a_count);
    std::vector<float> B(b_count);
    std::vector<float> C(c_count);

    fill_random(A, 42);
    fill_random(B, 123);

    DeviceBuffer d_A(a_count * sizeof(float));
    DeviceBuffer d_B(b_count * sizeof(float));
    DeviceBuffer d_C(c_count * sizeof(float));
    DeviceBuffer d_offsets(offsets.size() * sizeof(int));

    CUDA_CHECK(cudaMemcpy(
        d_A.ptr, A.data(),
        a_count * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_B.ptr, B.data(),
        b_count * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemcpy(
        d_offsets.ptr, offsets.data(),
        offsets.size() * sizeof(int),
        cudaMemcpyHostToDevice
    ));

    CUDA_CHECK(cudaMemset(
        d_C.ptr, 0xff,
        c_count * sizeof(float)
    ));

    auto launch = [&]()
    {
        launch_grouped_gemm(
            d_A.as<float>(),
            d_B.as<float>(),
            d_C.as<float>(),
            d_offsets.as<int>(),
            opt.n,
            opt.k,
            max_tokens,
            opt.experts
        );
    };

    std::printf(
        "CONFIG experts=%d tokens=%d total_tokens=%d "
        "max_tokens=%d N=%d K=%d distribution=%s\n",
        opt.experts, opt.tokens, total_tokens,
        max_tokens, opt.n, opt.k,
        opt.skew ? "skew" : "balanced"
    );

    launch();

    CUDA_CHECK(cudaMemcpy(
        C.data(), d_C.ptr,
        c_count * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    if (!validate(A, B, C, offsets, opt.n, opt.k))
        return EXIT_FAILURE;

    for (int i = 0; i < opt.warmup; ++i)
        launch();

    CUDA_CHECK(cudaDeviceSynchronize());

    if (opt.profile)
    {
        CUDA_CHECK(cudaProfilerStart());

        launch();

        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());

        return EXIT_SUCCESS;
    }

    cudaEvent_t start, stop;

    CUDA_CHECK(cudaEventCreate(&start));
    CUDA_CHECK(cudaEventCreate(&stop));

    std::vector<float> times;

    for (int r = 0; r < opt.repeats; ++r)
    {
        CUDA_CHECK(cudaEventRecord(start));

        for (int i = 0; i < opt.iters; ++i)
            launch();

        CUDA_CHECK(cudaEventRecord(stop));
        CUDA_CHECK(cudaEventSynchronize(stop));

        float elapsed_ms = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed_ms, start, stop
        ));

        const float mean_ms = elapsed_ms / static_cast<float>(opt.iters);

        times.push_back(mean_ms);

        std::printf(
            "batch=%d mean_ms=%.9g\n",
            r, mean_ms
        );
    }

    std::sort(times.begin(), times.end());

    double median_ms = times[times.size() / 2];

    if (times.size() % 2 == 0)
    {
        median_ms =
            0.5 * (times[times.size() / 2 - 1] +
                   times[times.size() / 2]);
    }

    const double flops =
        2.0 * total_tokens * opt.n * opt.k;

    const double tflops =
        flops / (median_ms * 1e9);

    const int64_t tiles_n =
        (static_cast<int64_t>(opt.n) + TILE - 1) / TILE;

    const int64_t tiles_m =
        (static_cast<int64_t>(max_tokens) + TILE - 1) / TILE;

    const int64_t launched_blocks =
        tiles_n * tiles_m * opt.experts;

    int64_t useful_blocks = 0;

    for (int e = 0; e < opt.experts; ++e)
    {
        const int count = offsets[e + 1] - offsets[e];

        useful_blocks +=
            ((static_cast<int64_t>(count) + TILE - 1) / TILE)
            * tiles_n;
    }

    std::printf(
        "RESULT experts=%d total_tokens=%d N=%d K=%d "
        "median_batch_mean_ms=%.9g min_ms=%.9g max_ms=%.9g "
        "TFLOPS=%.6g launched_blocks=%lld useful_blocks=%lld\n",
        opt.experts,
        total_tokens,
        opt.n,
        opt.k,
        median_ms,
        static_cast<double>(times.front()),
        static_cast<double>(times.back()),
        tflops,
        static_cast<long long>(launched_blocks),
        static_cast<long long>(useful_blocks)
    );

    std::puts(
        "CUDA-event timing reuses buffers and excludes allocation, "
        "transfers, routing and validation."
    );

    CUDA_CHECK(cudaEventDestroy(start));
    CUDA_CHECK(cudaEventDestroy(stop));

    return EXIT_SUCCESS;
}

int main(int argc, char** argv)
{
    Options opt = parse_options(argc, argv);

    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));

    std::printf(
        "GPU=%s SM=%d%d SMs=%d L2_bytes=%d\n",
        prop.name,
        prop.major,
        prop.minor,
        prop.multiProcessorCount,
        prop.l2CacheSize
    );

    if (opt.self_test)
    {
        for (int experts : {1, 3, 8})
        {
            for (int tokens : {1, 17})
            {
                for (int n : {7, 33})
                {
                    for (int k : {1, 19, 65})
                    {
                        for (bool skew : {false, true})
                        {
                            Options test;

                            test.experts = experts;
                            test.tokens = tokens;
                            test.n = n;
                            test.k = k;
                            test.skew = skew;
                            test.iters = 1;
                            test.repeats = 1;
                            test.warmup = 1;

                            if (run(test) != EXIT_SUCCESS)
                                return EXIT_FAILURE;
                        }
                    }
                }
            }
        }

        std::puts("GPU_SELF_TEST_PASS");
        return EXIT_SUCCESS;
    }

    return run(opt);
}