// Causal FP32 prefill attention baseline.
//
// Q, K, V, O: contiguous row-major [heads, tokens, dim].
// Batch size = 1; each query has its own head and attends to keys <= query.
// No padding mask, KV paging, GQA, tensor cores, or dropout.
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <random>
#include <string>
#include <vector>

#define CUDA_CHECK(expr)                                                \
    do {                                                                \
        cudaError_t status_ = (expr);                                    \
        if (status_ != cudaSuccess) {                                    \
            std::fprintf(stderr, "%s:%d: %s: %s\n",                     \
                         __FILE__, __LINE__, #expr,                      \
                         cudaGetErrorString(status_));                   \
            std::exit(1);                                               \
        }                                                               \
    } while (0)

constexpr int THREADS = 256;

__global__ void prefill_causal(
    const float* __restrict__ q,
    const float* __restrict__ k,
    const float* __restrict__ v,
    float* __restrict__ out,
    int tokens,
    int dim,
    float scale)
{
    const int query_pos = int(blockIdx.x);
    const int head = int(blockIdx.y);
    const int tid = int(threadIdx.x);

    __shared__ float partial[THREADS];
    __shared__ float maximum;
    __shared__ float denominator;
    __shared__ float alpha_shared;
    __shared__ float beta_shared;

    const size_t head_base =
        size_t(head) * size_t(tokens) * size_t(dim);

    const size_t query_base =
        head_base + size_t(query_pos) * dim;

    float q_element = 0.0f;
    float weighted_value = 0.0f;

    if (tid < dim) {
        q_element = q[query_base + tid];
    }

    if (tid == 0) {
        maximum = -INFINITY;
        denominator = 0.0f;
    }

    __syncthreads();

    // Causal mask: no key after query_pos is read.
    for (int key_pos = 0; key_pos <= query_pos; ++key_pos) {
        const size_t key_base =
            head_base + size_t(key_pos) * dim;

        float product = 0.0f;

        if (tid < dim) {
            product = q_element * k[key_base + tid];
        }

        partial[tid] = product;
        __syncthreads();

        for (int stride = THREADS / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                partial[tid] += partial[tid + stride];
            }
            __syncthreads();
        }

        if (tid == 0) {
            float score = partial[0] * scale;
            float next_max = fmaxf(maximum, score);

            float alpha = denominator == 0.0f
                ? 0.0f
                : expf(maximum - next_max);

            float beta = expf(score - next_max);

            denominator = denominator * alpha + beta;
            maximum = next_max;

            alpha_shared = alpha;
            beta_shared = beta;
        }

        __syncthreads();

        if (tid < dim) {
            weighted_value =
                weighted_value * alpha_shared +
                beta_shared * v[key_base + tid];
        }

        // All threads must consume the current update before
        // thread 0 changes the shared values for the next key.
        __syncthreads();
    }

    if (tid < dim) {
        out[query_base + tid] = weighted_value / denominator;
    }
}

struct Options {
    int heads = 4;
    int tokens = 128;
    int dim = 64;
    int iters = 10;
    int repeats = 7;
    int warmup = 3;
    bool profile = false;
    bool self_test = false;
};

int positive(const char* value, int limit) {
    char* end = nullptr;
    long n = std::strtol(value, &end, 10);

    if (value[0] == '\0' || *end != '\0' || n < 1 || n > limit) {
        std::fprintf(stderr, "Invalid integer: %s\n", value);
        std::exit(1);
    }

    return int(n);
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
                "Usage: %s [--heads N] [--tokens N] [--dim N] "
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

        if (arg == "--heads") {
            o.heads = positive(value, 65535);
        } else if (arg == "--tokens") {
            o.tokens = positive(value, 65535);
        } else if (arg == "--dim") {
            o.dim = positive(value, THREADS);
        } else if (arg == "--iters") {
            o.iters = positive(value, 1000000);
        } else if (arg == "--repeats") {
            o.repeats = positive(value, 101);
        } else if (arg == "--warmup") {
            o.warmup = positive(value, 100000);
        } else {
            std::fprintf(stderr, "Unknown option: %s\n", arg.c_str());
            std::exit(1);
        }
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

std::vector<double> reference(
    const std::vector<float>& q,
    const std::vector<float>& k,
    const std::vector<float>& v,
    const Options& o,
    float scale)
{
    std::vector<double> result(q.size(), 0.0);
    std::vector<double> scores(o.tokens);
    std::vector<double> weights(o.tokens);

    for (int h = 0; h < o.heads; ++h) {
        size_t head_base =
            size_t(h) * size_t(o.tokens) * size_t(o.dim);

        for (int qi = 0; qi < o.tokens; ++qi) {
            size_t query_base = head_base + size_t(qi) * o.dim;
            double maximum = -std::numeric_limits<double>::infinity();

            for (int ki = 0; ki <= qi; ++ki) {
                size_t key_base = head_base + size_t(ki) * o.dim;
                double dot = 0.0;

                for (int d = 0; d < o.dim; ++d) {
                    dot += double(q[query_base + d]) *
                           double(k[key_base + d]);
                }

                scores[ki] = dot * double(scale);
                maximum = std::max(maximum, scores[ki]);
            }

            double denominator = 0.0;

            for (int ki = 0; ki <= qi; ++ki) {
                weights[ki] = std::exp(scores[ki] - maximum);
                denominator += weights[ki];
            }

            for (int ki = 0; ki <= qi; ++ki) {
                size_t value_base = head_base + size_t(ki) * o.dim;
                double weight = weights[ki] / denominator;

                for (int d = 0; d < o.dim; ++d) {
                    result[query_base + d] +=
                        weight * double(v[value_base + d]);
                }
            }
        }
    }

    return result;
}

void run(const Options& o, bool benchmark) {
    size_t elements =
        size_t(o.heads) * size_t(o.tokens) * size_t(o.dim);

    size_t bytes = elements * sizeof(float);

    size_t free_bytes = 0;
    size_t total_bytes = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_bytes, &total_bytes));

    if (4 * bytes > free_bytes * 3 / 4) {
        std::fprintf(stderr, "Reduce shape: insufficient free VRAM\n");
        std::exit(1);
    }

    std::vector<float> q(elements), k(elements), v(elements), out(elements);

    std::mt19937 rng(12345);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    for (float& x : q) x = dist(rng);
    for (float& x : k) x = dist(rng);
    for (float& x : v) x = dist(rng);

    const float scale = 1.0f / std::sqrt(float(o.dim));

    std::vector<double> expected = reference(q, k, v, o, scale);

    Buffer<float> dq(elements), dk(elements), dv(elements), dout(elements);

    CUDA_CHECK(cudaMemcpy(dq.ptr, q.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dk.ptr, k.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(dv.ptr, v.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(dout.ptr, 0xff, bytes));

    auto launch = [&]() {
        prefill_causal<<<dim3(o.tokens, o.heads), THREADS>>>(
            dq.ptr, dk.ptr, dv.ptr, dout.ptr,
            o.tokens, o.dim, scale);

        CUDA_CHECK(cudaGetLastError());
    };

    launch();
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(
        out.data(), dout.ptr, bytes, cudaMemcpyDeviceToHost));

    double max_abs = 0.0;
    double error2 = 0.0;
    double ref2 = 0.0;

    for (size_t i = 0; i < elements; ++i) {
        double actual = out[i];
        double error = std::abs(actual - expected[i]);

        max_abs = std::max(max_abs, error);
        error2 += error * error;
        ref2 += expected[i] * expected[i];

        double tolerance = 2e-4 + 2e-3 * std::abs(expected[i]);

        if (!std::isfinite(actual) || error > tolerance) {
            std::fprintf(
                stderr,
                "FAIL index=%zu actual=%.9g expected=%.9g\n",
                i, actual, expected[i]);
            std::exit(2);
        }
    }

    double relative_l2 =
        std::sqrt(error2) / std::max(std::sqrt(ref2), 1e-30);

    std::printf(
        "PASS heads=%d tokens=%d dim=%d "
        "max_abs=%.9g relative_L2=%.9g\n",
        o.heads, o.tokens, o.dim, max_abs, relative_l2);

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

    for (int r = 0; r < o.repeats; ++r) {
        CUDA_CHECK(cudaEventRecord(start.event));

        for (int i = 0; i < o.iters; ++i) launch();

        CUDA_CHECK(cudaEventRecord(stop.event));
        CUDA_CHECK(cudaEventSynchronize(stop.event));

        float elapsed_ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(
            &elapsed_ms, start.event, stop.event));

        double mean_ms = double(elapsed_ms) / o.iters;
        times.push_back(mean_ms);

        std::printf("batch=%d mean_ms=%.9g\n", r, mean_ms);
    }

    std::sort(times.begin(), times.end());

    size_t count = times.size();
    double median = count % 2
        ? times[count / 2]
        : (times[count / 2 - 1] + times[count / 2]) / 2.0;

    // Conventional useful-operation estimate:
    // QK dot and weighted V each use approximately 2*dim FLOPs
    // for each causal query-key pair. Softmax and scaling excluded.
    double causal_pairs =
        double(o.heads) * double(o.tokens) * (o.tokens + 1) / 2.0;

    double estimated_flops = 4.0 * causal_pairs * o.dim;

    std::printf(
        "RESULT heads=%d tokens=%d dim=%d "
        "median_batch_mean_ms=%.9g min_ms=%.9g max_ms=%.9g "
        "estimated_TFLOPS=%.9g\n",
        o.heads, o.tokens, o.dim,
        median, times.front(), times.back(),
        estimated_flops / (median * 1e9));

    std::puts(
        "FLOP estimate counts QK and weighted-V operations only; "
        "softmax, scaling, and address operations are excluded.");

    std::puts(
        "CUDA-event timing reuses buffers and excludes allocation, "
        "transfers, input generation, and CPU validation.");
}

int main(int argc, char** argv) {
    Options o = parse(argc, argv);

    CUDA_CHECK(cudaSetDevice(0));

    cudaDeviceProp p{};
    CUDA_CHECK(cudaGetDeviceProperties(&p, 0));

    int runtime = 0;
    int driver = 0;
    CUDA_CHECK(cudaRuntimeGetVersion(&runtime));
    CUDA_CHECK(cudaDriverGetVersion(&driver));

    std::printf(
        "GPU=%s SM=%d%d SMs=%d L2_bytes=%d "
        "runtime=%d driver=%d threads=%d\n",
        p.name, p.major, p.minor, p.multiProcessorCount,
        p.l2CacheSize, runtime, driver, THREADS);

    if (o.self_test) {
        const int token_cases[] = {1, 2, 7, 33};
        const int dim_cases[] = {1, 31, 32, 33, 64, 128, 256};

        for (int tokens : token_cases) {
            for (int dim : dim_cases) {
                Options test = o;
                test.heads = 2;
                test.tokens = tokens;
                test.dim = dim;
                test.profile = false;
                run(test, false);
            }
        }

        std::puts("GPU_SELF_TEST_PASS");
        return 0;
    }

    run(o, true);
    return 0;
}