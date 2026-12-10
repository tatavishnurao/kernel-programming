// FP32 bias + SiLU and bias + SwiGLU experiment.
// This is an experimental baseline. It does not include GEMM,
// vectorized loads, FP16/BF16, or in-place operation.
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

void check_cuda(cudaError_t status, const char* expression, const char* file, int line) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s:%d: %s failed: %s\n",
                     file, line, expression, cudaGetErrorString(status));
        std::exit(1);
    }
}

#define CUDA_CHECK(expr) check_cuda((expr), #expr, __FILE__, __LINE__)

constexpr int THREADS = 256;

// Stable formulation avoids expf(-x) overflow for large negative x
__device__ __forceinline__ float silu_device(float x) {
    if (x >= 0.0f) {
        return x / (1.0f + expf(-x));
    }

    float e = expf(x);
    return x * e / (1.0f + e);
}

__global__ void add_bias(
    const float* __restrict__ gate,
    const float* __restrict__ bias,
    float* __restrict__ tmp,
    size_t elements,
    int width)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < elements) {
        int col = int(i % size_t(width));
        tmp[i] = gate[i] + bias[col];
    }
}

__global__ void silu_kernel(
    const float* __restrict__ input,
    float* __restrict__ output,
    size_t elements)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < elements) {
        output[i] = silu_device(input[i]);
    }
}

__global__ void multiply_kernel(
    const float* __restrict__ a,
    const float* __restrict__ b,
    float* __restrict__ output,
    size_t elements)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < elements) {
        output[i] = a[i] * b[i];
    }
}

__global__ void fused_bias_silu(
    const float* __restrict__ gate,
    const float* __restrict__ bias,
    float* __restrict__ output,
    size_t elements,
    int width)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < elements) {
        int col = int(i % size_t(width));
        output[i] = silu_device(gate[i] + bias[col]);
    }
}

__global__ void fused_bias_swiglu(
    const float* __restrict__ gate,
    const float* __restrict__ bias,
    const float* __restrict__ up,
    float* __restrict__ output,
    size_t elements,
    int width)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;

    if (i < elements) {
        int col = int(i % size_t(width));

        float activated = silu_device(gate[i] + bias[col]);
        output[i] = activated * up[i];
    }
}

struct Options {
    int rows = 1024;
    int width = 4096;
    int iters = 100;
    int repeats = 7;
    int warmup = 10;

    std::string op = "swiglu";
    std::string mode = "fused";

    bool profile = false;
    bool self_test = false;
};

int positive(const char* value, int maximum) {
    char* end = nullptr;
    long number = std::strtol(value, &end, 10);

    if (value[0] == '\0' || *end != '\0' ||
        number < 1 || number > maximum) {
        std::fprintf(stderr, "Invalid integer: %s\n", value);
        std::exit(1);
    }

    return static_cast<int>(number);
}

Options parse_options(int argc, char** argv) {
    Options opt;

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];

        if (arg == "--profile") {
            opt.profile = true;
            continue;
        }

        if (arg == "--self-test") {
            opt.self_test = true;
            continue;
        }

        if (arg == "--help") {
            std::printf(
                "Usage: %s [--rows N] [--width N] "
                "[--op silu|swiglu] [--mode fused|unfused] "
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

        if (arg == "--rows") {
            opt.rows = positive(value, 65535);
        } else if (arg == "--width") {
            opt.width = positive(value, 1048576);
        } else if (arg == "--iters") {
            opt.iters = positive(value, 1000000);
        } else if (arg == "--repeats") {
            opt.repeats = positive(value, 101);
        } else if (arg == "--warmup") {
            opt.warmup = positive(value, 100000);
        } else if (arg == "--op") {
            opt.op = value;
        } else if (arg == "--mode") {
            opt.mode = value;
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            std::exit(1);
        }
    }

    if (opt.op != "silu" && opt.op != "swiglu") {
        std::fprintf(stderr, "--op must be silu or swiglu\n");
        std::exit(1);
    }

    if (opt.mode != "fused" && opt.mode != "unfused") {
        std::fprintf(stderr, "--mode must be fused or unfused\n");
        std::exit(1);
    }

    return opt;
}

template <typename T>
struct DeviceBuffer {
    T* ptr = nullptr;

    explicit DeviceBuffer(size_t count) {
        CUDA_CHECK(cudaMalloc(&ptr, count * sizeof(T)));
    }

    ~DeviceBuffer() {
        if (ptr != nullptr) {
            cudaFree(ptr);
        }
    }

    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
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

double silu_reference(double x) {
    if (x >= 0.0) {
        return x / (1.0 + std::exp(-x));
    }

    double e = std::exp(x);
    return x * e / (1.0 + e);
}

void fill_inputs(
    std::vector<float>& gate,
    std::vector<float>& up,
    std::vector<float>& bias)
{
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> distribution(-8.0f, 8.0f);

    for (size_t i = 0; i < gate.size(); ++i) {
        gate[i] = distribution(rng);
        up[i] = distribution(rng);
    }

    for (size_t i = 0; i < bias.size(); ++i) {
        bias[i] = distribution(rng) * 0.25f;
    }

    // Finite extremes exercise the stable SiLU formulation.
    if (!gate.empty()) gate[0] = -100.0f;
    if (gate.size() > 1) gate[1] = 100.0f;
    if (gate.size() > 2) gate[2] = 0.0f;
}

void validate(
    const Options& opt,
    const std::vector<float>& gate,
    const std::vector<float>& up,
    const std::vector<float>& bias,
    const std::vector<float>& output)
{
    double max_abs_error = 0.0;

    for (size_t i = 0; i < output.size(); ++i) {
        size_t col = i % size_t(opt.width);

        // Match the FP32 addition performed by the device.
        float biased = gate[i] + bias[col];

        double expected = silu_reference(double(biased));

        if (opt.op == "swiglu") {
            expected *= double(up[i]);
        }

        double actual = double(output[i]);
        double error = std::abs(actual - expected);

        max_abs_error = std::max(max_abs_error, error);

        const double tolerance =
            1e-5 + 2e-5 * std::abs(expected);

        if (!std::isfinite(actual) || error > tolerance) {
            std::fprintf(
                stderr,
                "FAIL op=%s mode=%s index=%zu "
                "actual=%.9g expected=%.9g error=%.9g\n",
                opt.op.c_str(),
                opt.mode.c_str(),
                i,
                actual,
                expected,
                error);
            std::exit(2);
        }
    }

    std::printf(
        "PASS op=%s mode=%s rows=%d width=%d "
        "elements=%zu max_abs_error=%.9g\n",
        opt.op.c_str(),
        opt.mode.c_str(),
        opt.rows,
        opt.width,
        output.size(),
        max_abs_error);
}

void run_case(const Options& opt, bool benchmark) {
    const size_t elements =
        size_t(opt.rows) * size_t(opt.width);

    const size_t matrix_bytes = elements * sizeof(float);
    const size_t bias_bytes = size_t(opt.width) * sizeof(float);

    size_t free_bytes = 0;
    size_t total_bytes = 0;

    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    // gate, up, output, tmp1, tmp2, plus bias.
    const size_t required_bytes =
        5 * matrix_bytes + bias_bytes;

    if (required_bytes > free_bytes * 3 / 4) {
        std::fprintf(
            stderr,
            "Requires over 75%% of free VRAM; reduce the shape.\n");
        std::exit(1);
    }

    std::vector<float> gate(elements);
    std::vector<float> up(elements);
    std::vector<float> bias(opt.width);
    std::vector<float> output(elements);

    fill_inputs(gate, up, bias);

    DeviceBuffer<float> d_gate(elements);
    DeviceBuffer<float> d_up(elements);
    DeviceBuffer<float> d_bias(opt.width);
    DeviceBuffer<float> d_output(elements);
    DeviceBuffer<float> d_tmp1(elements);
    DeviceBuffer<float> d_tmp2(elements);

    CUDA_CHECK(cudaMemcpy(
        d_gate.ptr, gate.data(), matrix_bytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_up.ptr, up.data(), matrix_bytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_bias.ptr, bias.data(), bias_bytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(d_output.ptr, 0xff, matrix_bytes));
    CUDA_CHECK(cudaMemset(d_tmp1.ptr, 0xff, matrix_bytes));
    CUDA_CHECK(cudaMemset(d_tmp2.ptr, 0xff, matrix_bytes));

    const size_t block_count =
        (elements + THREADS - 1) / THREADS;

    cudaDeviceProp properties{};
    CUDA_CHECK(cudaGetDeviceProperties(&properties, 0));

    if (block_count > size_t(properties.maxGridSize[0])) {
        std::fprintf(stderr, "Grid exceeds device limit.\n");
        std::exit(1);
    }

    const unsigned int blocks =
        static_cast<unsigned int>(block_count);

    auto launch = [&]() {
        if (opt.mode == "fused") {
            if (opt.op == "silu") {
                fused_bias_silu<<<blocks, THREADS>>>(
                    d_gate.ptr,
                    d_bias.ptr,
                    d_output.ptr,
                    elements,
                    opt.width);
                CUDA_CHECK(cudaGetLastError());
            } else {
                fused_bias_swiglu<<<blocks, THREADS>>>(
                    d_gate.ptr,
                    d_bias.ptr,
                    d_up.ptr,
                    d_output.ptr,
                    elements,
                    opt.width);
                CUDA_CHECK(cudaGetLastError());
            }
        } else {
            add_bias<<<blocks, THREADS>>>(
                d_gate.ptr,
                d_bias.ptr,
                d_tmp1.ptr,
                elements,
                opt.width);
            CUDA_CHECK(cudaGetLastError());

            if (opt.op == "silu") {
                silu_kernel<<<blocks, THREADS>>>(
                    d_tmp1.ptr,
                    d_output.ptr,
                    elements);
                CUDA_CHECK(cudaGetLastError());
            } else {
                silu_kernel<<<blocks, THREADS>>>(
                    d_tmp1.ptr,
                    d_tmp2.ptr,
                    elements);
                CUDA_CHECK(cudaGetLastError());

                multiply_kernel<<<blocks, THREADS>>>(
                    d_tmp2.ptr,
                    d_up.ptr,
                    d_output.ptr,
                    elements);
                CUDA_CHECK(cudaGetLastError());
            }
        }
    };

    // Correctness is checked before timings are accepted.
    launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        output.data(),
        d_output.ptr,
        matrix_bytes,
        cudaMemcpyDeviceToHost));

    validate(opt, gate, up, bias, output);

    if (!benchmark) {
        return;
    }

    for (int i = 0; i < opt.warmup; ++i) {
        launch();
    }

    CUDA_CHECK(cudaDeviceSynchronize());

    if (opt.profile) {
        std::puts("PROFILE_BEGIN");
        std::fflush(stdout);

        CUDA_CHECK(cudaProfilerStart());
        launch();
        CUDA_CHECK(cudaDeviceSynchronize());
        CUDA_CHECK(cudaProfilerStop());

        std::puts("PROFILE_END");
        return;
    }

    Event start;
    Event stop;

    std::vector<double> batch_means;
    batch_means.reserve(opt.repeats);

    for (int repeat = 0; repeat < opt.repeats; ++repeat) {
        CUDA_CHECK(cudaEventRecord(start.event));

        for (int i = 0; i < opt.iters; ++i) {
            launch();
        }

        CUDA_CHECK(cudaEventRecord(stop.event));
        CUDA_CHECK(cudaEventSynchronize(stop.event));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed_ms, start.event, stop.event));

        double mean_ms = double(elapsed_ms) / opt.iters;
        batch_means.push_back(mean_ms);

        std::printf(
            "batch=%d mean_ms=%.9g\n",
            repeat,
            mean_ms);
    }

    std::sort(batch_means.begin(), batch_means.end());

    size_t count = batch_means.size();

    double median = count % 2
        ? batch_means[count / 2]
        : (batch_means[count / 2 - 1] +
           batch_means[count / 2]) / 2.0;

    int launches = 1;

    if (opt.mode == "unfused") {
        launches = (opt.op == "silu") ? 2 : 3;
    }

    std::printf(
        "RESULT op=%s mode=%s rows=%d width=%d "
        "launches=%d median_batch_mean_ms=%.9g "
        "min_ms=%.9g max_ms=%.9g\n",
        opt.op.c_str(),
        opt.mode.c_str(),
        opt.rows,
        opt.width,
        launches,
        median,
        batch_means.front(),
        batch_means.back());

    std::puts(
        "Repeated buffers; CUDA events include the complete selected "
        "kernel chain.");

    std::puts(
        "Allocation, initialization, copies, and validation excluded.");
}

int main(int argc, char** argv) {
    Options opt = parse_options(argc, argv);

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

    if (opt.self_test) {
        const int widths[] = {
            1, 7, 31, 32, 33, 255, 256, 257, 1024, 4097
        };

        const char* operations[] = {
            "silu", "swiglu"
        };

        const char* modes[] = {
            "fused", "unfused"
        };

        for (const char* op : operations) {
            for (const char* mode : modes) {
                for (int width : widths) {
                    Options test = opt;

                    test.rows = 3;
                    test.width = width;
                    test.op = op;
                    test.mode = mode;
                    test.profile = false;

                    run_case(test, false);
                }
            }
        }

        std::puts("GPU_SELF_TEST_PASS");
        return 0;
    }

    run_case(opt, true);
    return 0;
}
