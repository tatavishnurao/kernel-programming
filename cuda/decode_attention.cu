// Single-token FP32 attention; Q/O: [heads, head_dim], K/V: [heads, context, head_dim].
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                 \
    do {                                                                 \
        cudaError_t cuda_status_ = (expr);                               \
        if (cuda_status_ != cudaSuccess) {                               \
            std::fprintf(                                                \
                stderr,                                                  \
                "%s:%d: %s failed: %s\n",                                \
                __FILE__,                                                \
                __LINE__,                                                \
                #expr,                                                   \
                cudaGetErrorString(cuda_status_));                       \
            std::exit(1);                                                \
        }                                                                \
    } while (0)

constexpr int THREADS = 256;

__global__ void decode_attention(
    const float* __restrict__ query,
    const float* __restrict__ key,
    const float* __restrict__ value,
    float* __restrict__ output,
    int context,
    int head_dim,
    float score_scale)
{
    const int head = int(blockIdx.x);
    const int tid = int(threadIdx.x);

    __shared__ float partial[THREADS];

    __shared__ float running_max;
    __shared__ float running_sum;
    __shared__ float old_scale;
    __shared__ float new_weight;

    const size_t query_base = size_t(head) * head_dim;
    const size_t cache_base =
        size_t(head) * size_t(context) * size_t(head_dim);

    float q = 0.0f;
    float accumulator = 0.0f;

    if (tid < head_dim) {
        q = query[query_base + tid];
    }

    if (tid == 0) {
        running_max = -CUDART_INF_F;
        running_sum = 0.0f;
    }

    __syncthreads();

    for (int token = 0; token < context; ++token) {
        const size_t token_base =
            cache_base + size_t(token) * head_dim;

        float product = 0.0f;

        if (tid < head_dim) {
            product = q * key[token_base + tid];
        }

        partial[tid] = product;
        __syncthreads();

        for (int stride = THREADS / 2;
             stride > 0;
             stride >>= 1) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }

            __syncthreads();
        }

        if (tid == 0) {
            float score = partial[0] * score_scale;

            float next_max = fmaxf(running_max, score);

            // The first token has no prior softmax state.
            float alpha = (running_sum == 0.0f)
                ? 0.0f
                : expf(running_max - next_max);

            float beta = expf(score - next_max);

            running_sum = running_sum * alpha + beta;
            running_max = next_max;

            old_scale = alpha;
            new_weight = beta;
        }

        __syncthreads();

        if (tid < head_dim) {
            accumulator =
                accumulator * old_scale +
                new_weight * value[token_base + tid];
        }

        __syncthreads();
    }

    if (tid < head_dim) {
        output[query_base + tid] =
            accumulator / running_sum;
    }
}

struct Options {
    int heads = 32;
    int context = 1024;
    int head_dim = 128;

    int iterations = 20;
    int repeats = 7;
    int warmup = 5;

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

    return static_cast<int>(value);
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
                "Usage: %s [--heads N] [--context N] "
                "[--dim N] [--iters N] [--repeats N] "
                "[--warmup N] [--profile] [--self-test]\n",
                argv[0]);
            std::exit(0);
        }

        if (i + 1 >= argc) {
            std::fprintf(
                stderr, "Missing value for %s\n", arg.c_str());
            std::exit(1);
        }

        const char* value = argv[++i];

        if (arg == "--heads") {
            opt.heads = positive(value, 65535);
        } else if (arg == "--context") {
            opt.context = positive(value, 1048576);
        } else if (arg == "--dim") {
            opt.head_dim = positive(value, THREADS);
        } else if (arg == "--iters") {
            opt.iterations = positive(value, 1000000);
        } else if (arg == "--repeats") {
            opt.repeats = positive(value, 101);
        } else if (arg == "--warmup") {
            opt.warmup = positive(value, 100000);
        } else {
            std::fprintf(
                stderr, "Unknown option: %s\n", arg.c_str());
            std::exit(1);
        }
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

void fill_inputs(
    std::vector<float>& query,
    std::vector<float>& key,
    std::vector<float>& value)
{
    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (float& x : query) {
        x = dist(rng);
    }

    for (float& x : key) {
        x = dist(rng);
    }

    for (float& x : value) {
        x = dist(rng);
    }
}

std::vector<double> cpu_reference(
    const std::vector<float>& query,
    const std::vector<float>& key,
    const std::vector<float>& value,
    const Options& opt,
    float score_scale)
{
    std::vector<double> reference(
        size_t(opt.heads) * opt.head_dim, 0.0);

    std::vector<double> scores(opt.context);
    std::vector<double> weights(opt.context);

    for (int head = 0; head < opt.heads; ++head) {
        const size_t query_base =
            size_t(head) * opt.head_dim;

        const size_t cache_base =
            size_t(head) * size_t(opt.context) * opt.head_dim;

        double maximum =
            -std::numeric_limits<double>::infinity();

        for (int token = 0; token < opt.context; ++token) {
            const size_t token_base =
                cache_base + size_t(token) * opt.head_dim;

            double dot = 0.0;

            for (int d = 0; d < opt.head_dim; ++d) {
                dot += double(query[query_base + d]) *
                       double(key[token_base + d]);
            }

            double score = dot * double(score_scale);
            scores[token] = score;
            maximum = std::max(maximum, score);
        }

        double denominator = 0.0;

        for (int token = 0; token < opt.context; ++token) {
            weights[token] = std::exp(scores[token] - maximum);
            denominator += weights[token];
        }

        for (int token = 0; token < opt.context; ++token) {
            const size_t token_base =
                cache_base + size_t(token) * opt.head_dim;

            const double weight = weights[token] / denominator;

            for (int d = 0; d < opt.head_dim; ++d) {
                reference[query_base + d] +=
                    weight * double(value[token_base + d]);
            }
        }
    }

    return reference;
}

void validate(
    const std::vector<float>& output,
    const std::vector<double>& reference)
{
    double max_abs_error = 0.0;
    double squared_error = 0.0;
    double squared_reference = 0.0;

    for (size_t i = 0; i < output.size(); ++i) {
        double actual = double(output[i]);
        double expected = reference[i];

        double error = std::abs(actual - expected);

        max_abs_error = std::max(max_abs_error, error);
        squared_error += error * error;
        squared_reference += expected * expected;

        double tolerance = 2e-4 + 2e-3 * std::abs(expected);

        if (!std::isfinite(actual) || error > tolerance) {
            std::fprintf(
                stderr,
                "FAIL index=%zu actual=%.9g expected=%.9g "
                "abs_error=%.9g tolerance=%.9g\n",
                i,
                actual,
                expected,
                error,
                tolerance);
            std::exit(2);
        }
    }

    double relative_l2 =
        std::sqrt(squared_error) /
        std::max(std::sqrt(squared_reference), 1e-30);

    std::printf(
        "PASS outputs=%zu max_abs_error=%.9g "
        "relative_L2=%.9g\n",
        output.size(),
        max_abs_error,
        relative_l2);
}

void run_case(const Options& opt, bool benchmark) {
    const size_t query_elements =
        size_t(opt.heads) * opt.head_dim;

    const size_t cache_elements =
        size_t(opt.heads) *
        size_t(opt.context) *
        size_t(opt.head_dim);

    const size_t query_bytes =
        query_elements * sizeof(float);

    const size_t cache_bytes =
        cache_elements * sizeof(float);

    const size_t required_bytes =
        2 * query_bytes + 2 * cache_bytes;

    size_t free_bytes = 0;
    size_t total_bytes = 0;

    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    if (required_bytes > free_bytes * 3 / 4) {
        std::fprintf(
            stderr,
            "Buffers require over 75%% of free VRAM; "
            "reduce the shape.\n");
        std::exit(1);
    }

    std::vector<float> query(query_elements);
    std::vector<float> key(cache_elements);
    std::vector<float> value(cache_elements);
    std::vector<float> output(query_elements);

    fill_inputs(query, key, value);

    const float score_scale =
        1.0f / std::sqrt(float(opt.head_dim));

    std::vector<double> reference =
        cpu_reference(query, key, value, opt, score_scale);

    DeviceBuffer<float> d_query(query_elements);
    DeviceBuffer<float> d_key(cache_elements);
    DeviceBuffer<float> d_value(cache_elements);
    DeviceBuffer<float> d_output(query_elements);

    CUDA_CHECK(cudaMemcpy(
        d_query.ptr, query.data(), query_bytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_key.ptr, key.data(), cache_bytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemcpy(
        d_value.ptr, value.data(), cache_bytes,
        cudaMemcpyHostToDevice));

    CUDA_CHECK(cudaMemset(
        d_output.ptr, 0xff, query_bytes));

    auto launch = [&]() {
        decode_attention<<<opt.heads, THREADS>>>(
            d_query.ptr,
            d_key.ptr,
            d_value.ptr,
            d_output.ptr,
            opt.context,
            opt.head_dim,
            score_scale);

        CUDA_CHECK(cudaGetLastError());
    };

    launch();
    CUDA_CHECK(cudaDeviceSynchronize());

    CUDA_CHECK(cudaMemcpy(
        output.data(), d_output.ptr, query_bytes,
        cudaMemcpyDeviceToHost));

    std::printf(
        "shape heads=%d context=%d dim=%d ",
        opt.heads,
        opt.context,
        opt.head_dim);

    validate(output, reference);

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

    std::vector<double> times;
    times.reserve(opt.repeats);

    for (int repeat = 0; repeat < opt.repeats; ++repeat) {
        CUDA_CHECK(cudaEventRecord(start.event));

        for (int i = 0; i < opt.iterations; ++i) {
            launch();
        }

        CUDA_CHECK(cudaEventRecord(stop.event));
        CUDA_CHECK(cudaEventSynchronize(stop.event));

        float elapsed_ms = 0.0f;

        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed_ms,
            start.event,
            stop.event));

        double mean_ms =
            double(elapsed_ms) / opt.iterations;

        times.push_back(mean_ms);

        std::printf(
            "batch=%d mean_ms=%.9g\n",
            repeat,
            mean_ms);
    }

    std::sort(times.begin(), times.end());

    const size_t count = times.size();

    const double median_ms = count % 2
        ? times[count / 2]
        : (times[count / 2 - 1] + times[count / 2]) / 2.0;

    // Logical K/V bandwidth, not measured DRAM throughput.
    const double logical_kv_bytes =
        2.0 * double(cache_bytes);

    const double logical_kv_gbs =
        logical_kv_bytes / (median_ms * 1e6);

    std::printf(
        "RESULT heads=%d context=%d dim=%d "
        "median_batch_mean_ms=%.9g "
        "min_ms=%.9g max_ms=%.9g "
        "logical_KV_bytes=%.0f logical_KV_GB_s=%.9g\n",
        opt.heads,
        opt.context,
        opt.head_dim,
        median_ms,
        times.front(),
        times.back(),
        logical_kv_bytes,
        logical_kv_gbs);

    std::puts(
        "Logical KV GB/s is KV bytes divided by event time; "
        "it is not measured DRAM bandwidth.");

    std::puts(
        "Repeated launches reuse the same buffers. "
        "Allocation, transfers, input generation, and CPU reference "
        "are excluded from timing.");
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
        "runtime=%d driver=%d threads_per_block=%d\n",
        properties.name,
        properties.major,
        properties.minor,
        properties.multiProcessorCount,
        properties.l2CacheSize,
        runtime,
        driver,
        THREADS);

    if (opt.self_test) {
        const int contexts[] = {1, 2, 7, 33, 257};
        const int dims[] = {1, 31, 32, 33, 128, 256};

        for (int context : contexts) {
            for (int dim : dims) {
                Options test = opt;

                test.heads = 3;
                test.context = context;
                test.head_dim = dim;
                test.profile = false;

                run_case(test, false);
            }
        }

        std::puts("GPU_SELF_TEST_PASS");
        return 0;
    }

    run_case(opt, true);
    return 0;
}
