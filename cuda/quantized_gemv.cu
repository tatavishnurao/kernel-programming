// FP32 vs symmetric per-row INT8 weight-only GEMV (W [N,K], x [K], y [N]).
// One warp per output row.
//
// Build:
// nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo \
//   -Xptxas=-v quantized_gemv.cu -o quantized_gemv

#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                \
    do {                                                                \
        cudaError_t cuda_status_ = (expr);                               \
        if (cuda_status_ != cudaSuccess) {                               \
            std::fprintf(stderr, "%s:%d: %s failed: %s\n",               \
                         __FILE__, __LINE__, #expr,                      \
                         cudaGetErrorString(cuda_status_));               \
            std::exit(1);                                               \
        }                                                               \
    } while (0)

constexpr int WARP = 32;
constexpr int WARPS_PER_BLOCK = 4;
constexpr int THREADS = WARP * WARPS_PER_BLOCK;

__global__ void gemv_fp32(
    const float* __restrict__ weights,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K)
{
    int lane = int(threadIdx.x) & 31;
    int row = int(blockIdx.x) * WARPS_PER_BLOCK +
              int(threadIdx.x) / WARP;

    if (row >= N) return;

    float sum = 0.0f;

    for (int k = lane; k < K; k += WARP) {
        sum = fmaf(
            weights[size_t(row) * K + k],
            x[k],
            sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }

    if (lane == 0) {
        y[row] = sum;
    }
}

__global__ void gemv_int8(
    const int8_t* __restrict__ weights,
    const float* __restrict__ scales,
    const float* __restrict__ x,
    float* __restrict__ y,
    int N,
    int K)
{
    int lane = int(threadIdx.x) & 31;
    int row = int(blockIdx.x) * WARPS_PER_BLOCK +
              int(threadIdx.x) / WARP;

    if (row >= N) return;

    float sum = 0.0f;

    for (int k = lane; k < K; k += WARP) {
        float q = float(weights[size_t(row) * K + k]);
        sum = fmaf(q, x[k], sum);
    }

    for (int offset = 16; offset > 0; offset >>= 1) {
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    }

    if (lane == 0) {
        y[row] = sum * scales[row];
    }
}

struct Options {
    int N = 4096;
    int K = 4096;
    int iters = 100;
    int repeats = 7;
    int warmup = 10;

    std::string kernel = "int8";
    bool profile = false;
    bool self_test = false;
};

int positive(const char* text, int maximum) {
    char* end = nullptr;
    long value = std::strtol(text, &end, 10);

    if (text[0] == '\0' || *end != '\0' ||
        value < 1 || value > maximum) {
        std::fprintf(stderr, "Invalid integer: %s\n", text);
        std::exit(1);
    }

    return int(value);
}

Options parse(int argc, char** argv) {
    Options o;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--profile") {
            o.profile = true;
            continue;
        }

        if (arg == "--self-test") {
            o.self_test = true;
            continue;
        }

        if (arg == "--help") {
            std::printf(
                "Usage: %s [--n N] [--k K] "
                "[--kernel fp32|int8] "
                "[--iters N] [--repeats N] [--warmup N] "
                "[--profile] [--self-test]\n",
                argv[0]);
            std::exit(0);
        }

        if (i + 1 >= argc) {
            std::fprintf(stderr, "Missing value for %s\n", arg.c_str());
            std::exit(1);
        }

        const char* value = argv[++i];

        if (arg == "--n") {
            o.N = positive(value, 65535);
        } else if (arg == "--k") {
            o.K = positive(value, 1048576);
        } else if (arg == "--iters") {
            o.iters = positive(value, 1000000);
        } else if (arg == "--repeats") {
            o.repeats = positive(value, 101);
        } else if (arg == "--warmup") {
            o.warmup = positive(value, 100000);
        } else if (arg == "--kernel") {
            o.kernel = value;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            std::exit(1);
        }
    }

    if (o.kernel != "fp32" && o.kernel != "int8") {
        std::fprintf(stderr, "--kernel must be fp32 or int8\n");
        std::exit(1);
    }

    return o;
}

template <typename T>
struct Buffer {
    T* ptr = nullptr;

    explicit Buffer(size_t count) {
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    }

    ~Buffer() {
        if (ptr) cudaFree(ptr);
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Event {
    cudaEvent_t event{};

    Event() {
        CUDA_CHECK(cudaEventCreate(&event));
    }

    ~Event() {
        cudaEventDestroy(event);
    }
};

void run(const Options& o, bool benchmark) {
    const size_t weight_count = size_t(o.N) * size_t(o.K);

    const size_t gpu_bytes =
        weight_count * (sizeof(float) + sizeof(int8_t)) +
        size_t(o.K) * sizeof(float) +
        size_t(o.N) * sizeof(float) * 2;

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    if (gpu_bytes > free_bytes * 3 / 4) {
        std::fprintf(stderr, "Reduce shape: insufficient free VRAM\n");
        std::exit(1);
    }

    std::vector<float> weights(weight_count);
    std::vector<int8_t> quantized(weight_count);
    std::vector<float> scales(o.N);
    std::vector<float> x(o.K);
    std::vector<float> output(o.N);

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> distribution(-1.0f, 1.0f);

    for (float& value : weights) value = distribution(rng);
    for (float& value : x) value = distribution(rng);

    // All-zero row: scale 1, q 0.
    if (o.N > 1) {
        std::fill(weights.begin(), weights.begin() + o.K, 0.0f);
    }

    for (int row = 0; row < o.N; ++row) {
        float maximum = 0.0f;
        const size_t base = size_t(row) * o.K;

        for (int k = 0; k < o.K; ++k) {
            maximum = std::max(maximum, std::abs(weights[base + k]));
        }

        scales[row] = maximum == 0.0f ? 1.0f : maximum / 127.0f;

        for (int k = 0; k < o.K; ++k) {
            int q = int(std::round(weights[base + k] / scales[row]));
            q = std::max(-127, std::min(127, q));
            quantized[base + k] = static_cast<int8_t>(q);
        }
    }

    std::vector<double> ref_fp32(o.N, 0.0);
    std::vector<double> ref_int8(o.N, 0.0);

    for (int row = 0; row < o.N; ++row) {
        const size_t base = size_t(row) * o.K;

        for (int k = 0; k < o.K; ++k) {
            ref_fp32[row] +=
                double(weights[base + k]) * double(x[k]);

            ref_int8[row] +=
                double(quantized[base + k]) *
                double(scales[row]) *
                double(x[k]);
        }
    }

    Buffer<float> d_weights(weight_count);
    Buffer<int8_t> d_quantized(weight_count);
    Buffer<float> d_scales(o.N);
    Buffer<float> d_x(o.K);
    Buffer<float> d_y(o.N);

    CUDA_CHECK(cudaMemcpy(
        d_weights.ptr, weights.data(),
        weight_count * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_quantized.ptr, quantized.data(),
        weight_count * sizeof(int8_t),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_scales.ptr, scales.data(),
        size_t(o.N) * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_x.ptr, x.data(),
        size_t(o.K) * sizeof(float),
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(
        d_y.ptr, 0xff, size_t(o.N) * sizeof(float)));

    const int blocks = (o.N + WARPS_PER_BLOCK - 1) / WARPS_PER_BLOCK;

    auto launch = [&]() {
        if (o.kernel == "fp32") {
            gemv_fp32<<<blocks, THREADS>>>(
                d_weights.ptr, d_x.ptr, d_y.ptr, o.N, o.K);
        } else {
            gemv_int8<<<blocks, THREADS>>>(
                d_quantized.ptr, d_scales.ptr,
                d_x.ptr, d_y.ptr, o.N, o.K);
        }

        CUDA_CHECK(cudaGetLastError());
    };

    launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        output.data(), d_y.ptr,
        size_t(o.N) * sizeof(float),
        cudaMemcpyDeviceToHost));

    const std::vector<double>& selected =
        o.kernel == "fp32" ? ref_fp32 : ref_int8;

    double max_abs = 0.0;
    double error2 = 0.0;
    double ref2 = 0.0;

    double quant_error2 = 0.0;
    double original2 = 0.0;
    double quant_max_abs = 0.0;

    for (int row = 0; row < o.N; ++row) {
        double actual = output[row];
        double error = std::abs(actual - selected[row]);

        max_abs = std::max(max_abs, error);
        error2 += error * error;
        ref2 += selected[row] * selected[row];

        double tolerance =
            1e-4 + 2e-4 * std::abs(selected[row]);

        if (!std::isfinite(actual) || error > tolerance) {
            std::fprintf(
                stderr,
                "FAIL row=%d actual=%.9g reference=%.9g\n",
                row, actual, selected[row]);
            std::exit(2);
        }

        double qerror = ref_int8[row] - ref_fp32[row];
        quant_error2 += qerror * qerror;
        original2 += ref_fp32[row] * ref_fp32[row];
        quant_max_abs = std::max(quant_max_abs, std::abs(qerror));
    }

    double rel_l2 =
        std::sqrt(error2) / std::max(std::sqrt(ref2), 1e-30);

    double quant_rel_l2 =
        std::sqrt(quant_error2) /
        std::max(std::sqrt(original2), 1e-30);

    std::printf(
        "PASS kernel=%s N=%d K=%d "
        "reference_max_abs=%.9g reference_rel_L2=%.9g\n",
        o.kernel.c_str(), o.N, o.K, max_abs, rel_l2);

    std::printf(
        "QUANTIZATION_ERROR int8_vs_original "
        "max_abs=%.9g rel_L2=%.9g\n",
        quant_max_abs, quant_rel_l2);

    if (!benchmark) return;

    for (int i = 0; i < o.warmup; ++i) launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    if (o.profile) {
        std::puts("PROFILE_BEGIN");
        std::fflush(stdout);

        CUDA_CHECK(cudaProfilerStart());
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());

        std::puts("PROFILE_END");
        return;
    }

    Event start, stop;
    std::vector<double> times;

    for (int repeat = 0; repeat < o.repeats; ++repeat) {
        CUDA_CHECK(cudaEventRecord(start.event));

        for (int i = 0; i < o.iters; ++i) launch();

        CUDA_CHECK(cudaEventRecord(stop.event));
        CUDA_CHECK(cudaEventSynchronize(stop.event));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed_ms, start.event, stop.event));

        double mean_ms = double(elapsed_ms) / o.iters;
        times.push_back(mean_ms);

        std::printf("batch=%d mean_ms=%.9g\n", repeat, mean_ms);
    }

    std::sort(times.begin(), times.end());

    size_t count = times.size();
    double median = count % 2
        ? times[count / 2]
        : (times[count / 2 - 1] + times[count / 2]) / 2.0;

    // Logical bytes: weights (+ INT8 scales); excludes x and y.
    double logical_weight_bytes =
        o.kernel == "fp32"
            ? double(weight_count) * sizeof(float)
            : double(weight_count) * sizeof(int8_t) +
              double(o.N) * sizeof(float);

    double logical_weight_gbs =
        logical_weight_bytes / (median * 1e6);

    std::printf(
        "RESULT kernel=%s N=%d K=%d "
        "median_batch_mean_ms=%.9g min_ms=%.9g max_ms=%.9g "
        "logical_weight_bytes=%.0f logical_weight_GB_s=%.9g\n",
        o.kernel.c_str(), o.N, o.K,
        median, times.front(), times.back(),
        logical_weight_bytes, logical_weight_gbs);

    std::puts(
        "Logical weight GB/s excludes x and output; it is not "
        "measured DRAM bandwidth.");

    std::puts(
        "Repeated buffers; allocation, CPU quantization, transfers, "
        "and validation excluded from timings.");
}

int main(int argc, char** argv) {
    Options o = parse(argc, argv);

    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));

    int runtime = 0;
    int driver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));

    std::printf(
        "GPU=%s SM=%d%d SMs=%d L2_bytes=%d "
        "runtime=%d driver=%d threads=%d\n",
        properties.name,
        properties.major,
        properties.minor,
        properties.multiProcessorCount,
        properties.l2CacheSize,
        runtime,
        driver,
        THREADS);

    if (o.self_test) {
        const int rows[] = {1, 3, 4, 5, 33};
        const int widths[] = {1, 7, 31, 32, 33, 257};
        const char* kernels[] = {"fp32", "int8"};

        for (const char* kernel : kernels) {
            for (int N : rows) {
                for (int K : widths) {
                    Options test = o;
                    test.N = N;
                    test.K = K;
                    test.kernel = kernel;
                    test.profile = false;

                    run(test, false);
                }
            }
        }

        std::puts("GPU_SELF_TEST_PASS");
        return 0;
    }

    run(o, true);
    return 0;
}