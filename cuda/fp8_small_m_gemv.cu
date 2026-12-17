#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cuda_fp8.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) \
    throw std::runtime_error(std::string(#x) + ": " + cudaGetErrorString(e_)); \
} while (0)

using fp8 = __nv_fp8_e4m3;

constexpr int WAVE = 32;
constexpr int THREADS = 256;

// This example uses unit scale. Inputs are restricted to [-1, 1].
__global__ void quantize(
    const float* w,
    fp8* q,
    float* decoded,
    size_t size
) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;

    if (i < size) {
        q[i] = fp8(w[i]);
        decoded[i] = static_cast<float>(q[i]);
    }
}

// One warp computes one output column for all M input rows.
// W is [N,K], X is [M,K], Y is [M,N], all row-major.
__global__ void gemv_fp8(
    const fp8* w,
    const float* x,
    float* y,
    int M,
    int N,
    int K
) {
    int lane = threadIdx.x % WAVE;
    int n = blockIdx.x * (THREADS / WAVE) + threadIdx.x / WAVE;

    float acc[7] = {};

    if (n < N) {
        for (int k = lane; k < K; k += WAVE) {
            float weight = static_cast<float>(w[(size_t)n * K + k]);

            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(weight, x[(size_t)m * K + k], acc[m]);
            }
        }
    }

    for (int offset = WAVE / 2; offset; offset /= 2) {
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_down_sync(
                0xffffffffu,
                acc[m],
                offset,
                WAVE
            );
        }
    }

    if (lane == 0 && n < N) {
        for (int m = 0; m < M; ++m) {
            y[(size_t)m * N + n] = acc[m];
        }
    }
}

__global__ void gemv_fp32(
    const float* w,
    const float* x,
    float* y,
    int M,
    int N,
    int K
) {
    int lane = threadIdx.x % WAVE;
    int n = blockIdx.x * (THREADS / WAVE) + threadIdx.x / WAVE;

    float acc[7] = {};

    if (n < N) {
        for (int k = lane; k < K; k += WAVE) {
            float weight = w[(size_t)n * K + k];

            for (int m = 0; m < M; ++m) {
                acc[m] = fmaf(weight, x[(size_t)m * K + k], acc[m]);
            }
        }
    }

    for (int offset = WAVE / 2; offset; offset /= 2) {
        for (int m = 0; m < M; ++m) {
            acc[m] += __shfl_down_sync(
                0xffffffffu,
                acc[m],
                offset,
                WAVE
            );
        }
    }

    if (lane == 0 && n < N) {
        for (int m = 0; m < M; ++m) {
            y[(size_t)m * N + n] = acc[m];
        }
    }
}

template<class T>
struct Buffer {
    T* p = nullptr;

    explicit Buffer(size_t count) {
        CUDA(cudaMalloc((void**)&p, count * sizeof(T)));
    }

    ~Buffer() {
        if (p) cudaFree(p);
    }

    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

struct Opt {
    int m = 1;
    int n = 4096;
    int k = 4096;
    int iters = 50;
    int repeats = 7;
    int warmup = 10;

    std::string kernel = "fp8";

    bool selftest = false;
    bool profile = false;
};

int number(const char* s) {
    char* end = nullptr;
    long n = std::strtol(s, &end, 10);

    if (!*s || *end || n < 1 || n > 65536) {
        throw std::runtime_error("invalid positive integer");
    }

    return (int)n;
}

Opt parse(int argc, char** argv) {
    Opt o;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];

        if (a == "--self-test") {
            o.selftest = true;
            continue;
        }

        if (a == "--profile") {
            o.profile = true;
            continue;
        }

        if (++i >= argc) {
            throw std::runtime_error("missing value for " + a);
        }

        if (a == "--m") o.m = number(argv[i]);
        else if (a == "--n") o.n = number(argv[i]);
        else if (a == "--k") o.k = number(argv[i]);
        else if (a == "--iters") o.iters = number(argv[i]);
        else if (a == "--repeats") o.repeats = number(argv[i]);
        else if (a == "--warmup") o.warmup = number(argv[i]);
        else if (a == "--kernel") o.kernel = argv[i];
        else throw std::runtime_error("unknown option: " + a);
    }

    if (o.m > 7 || (o.kernel != "fp8" && o.kernel != "fp32")) {
        throw std::runtime_error(
            "M must be 1..7; kernel must be fp8 or fp32"
        );
    }

    if ((size_t)o.n * o.k > 100000000ULL) {
        throw std::runtime_error(
            "N*K exceeds this example's memory limit"
        );
    }

    return o;
}

void run(const Opt& o) {
    size_t weights = (size_t)o.n * o.k;
    size_t inputs = (size_t)o.m * o.k;
    size_t outputs = (size_t)o.m * o.n;

    std::vector<float> w(weights);
    std::vector<float> x(inputs);
    std::vector<float> decoded(weights);
    std::vector<float> result(outputs);

    // Deterministic bounded values; no scale calibration is needed.
    for (size_t i = 0; i < weights; ++i) {
        w[i] = ((int)((i * 73 + 19) % 2001) - 1000) / 1000.0f;
    }

    for (size_t i = 0; i < inputs; ++i) {
        x[i] = ((int)((i * 37 + 7) % 1999) - 999) / 999.0f;
    }

    Buffer<float> dw(weights);
    Buffer<float> dx(inputs);
    Buffer<float> dd(weights);
    Buffer<float> dy(outputs);
    Buffer<fp8> dq(weights);

    CUDA(cudaMemcpy(
        dw.p,
        w.data(),
        weights * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    CUDA(cudaMemcpy(
        dx.p,
        x.data(),
        inputs * sizeof(float),
        cudaMemcpyHostToDevice
    ));

    quantize<<<(weights + 255) / 256, 256>>>(
        dw.p,
        dq.p,
        dd.p,
        weights
    );
    CUDA(cudaGetLastError());

    CUDA(cudaMemcpy(
        decoded.data(),
        dd.p,
        weights * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    auto launch = [&]() {
        dim3 grid((o.n + THREADS / WAVE - 1) / (THREADS / WAVE));

        if (o.kernel == "fp8") {
            gemv_fp8<<<grid, THREADS>>>(
                dq.p, dx.p, dy.p, o.m, o.n, o.k
            );
        } else {
            gemv_fp32<<<grid, THREADS>>>(
                dw.p, dx.p, dy.p, o.m, o.n, o.k
            );
        }

        CUDA(cudaGetLastError());
    };

    CUDA(cudaMemset(dy.p, 0xff, outputs * sizeof(float)));

    launch();
    CUDA(cudaDeviceSynchronize());

    CUDA(cudaMemcpy(
        result.data(),
        dy.p,
        outputs * sizeof(float),
        cudaMemcpyDeviceToHost
    ));

    double err2 = 0;
    double ref2 = 0;
    double quant2 = 0;
    double orig2 = 0;
    double maxerr = 0;
    double maxquant = 0;

    for (int m = 0; m < o.m; ++m) {
        for (int n = 0; n < o.n; ++n) {
            double orig = 0;
            double quant = 0;

            for (int k = 0; k < o.k; ++k) {
                size_t wi = (size_t)n * o.k + k;

                orig += (double)w[wi] * x[(size_t)m * o.k + k];
                quant += (double)decoded[wi] * x[(size_t)m * o.k + k];
            }

            double ref = o.kernel == "fp8" ? quant : orig;

            double err = std::abs(
                (double)result[(size_t)m * o.n + n] - ref
            );

            if (!std::isfinite(result[(size_t)m * o.n + n]) ||
                err > 0.001 + 0.001 * std::abs(ref)) {
                throw std::runtime_error(
                    "CPU reference mismatch at m=" +
                    std::to_string(m) +
                    " n=" +
                    std::to_string(n)
                );
            }

            double qe = std::abs(quant - orig);

            err2 += err * err;
            ref2 += ref * ref;
            quant2 += qe * qe;
            orig2 += orig * orig;

            maxerr = std::max(maxerr, err);
            maxquant = std::max(maxquant, qe);
        }
    }

    std::printf(
        "PASS kernel=%s M=%d N=%d K=%d max_abs=%.8g rel_L2=%.8g\n",
        o.kernel.c_str(),
        o.m,
        o.n,
        o.k,
        maxerr,
        std::sqrt(err2 / std::max(ref2, 1e-300))
    );

    std::printf(
        "QUANT_ERROR decoded_fp8_vs_original max_abs=%.8g rel_L2=%.8g\n",
        maxquant,
        std::sqrt(quant2 / std::max(orig2, 1e-300))
    );

    if (o.selftest) return;

    for (int i = 0; i < o.warmup; ++i) {
        launch();
    }
    CUDA(cudaDeviceSynchronize());

    if (o.profile) {
        std::puts("PROFILE_BEGIN");
        CUDA(cudaProfilerStart());

        launch();
        CUDA(cudaDeviceSynchronize());

        CUDA(cudaProfilerStop());
        std::puts("PROFILE_END");
        return;
    }

    cudaEvent_t start, stop;

    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&stop));

    std::vector<float> times;

    for (int r = 0; r < o.repeats; ++r) {
        CUDA(cudaEventRecord(start));

        for (int i = 0; i < o.iters; ++i) {
            launch();
        }

        CUDA(cudaEventRecord(stop));
        CUDA(cudaEventSynchronize(stop));

        float ms;
        CUDA(cudaEventElapsedTime(&ms, start, stop));

        times.push_back(ms / o.iters);

        std::printf("batch=%d mean_ms=%.8g\n", r, times.back());
    }

    CUDA(cudaEventDestroy(start));
    CUDA(cudaEventDestroy(stop));

    std::sort(times.begin(), times.end());

    float med = times.size() % 2
        ? times[times.size() / 2]
        : (times[times.size() / 2 - 1] + times[times.size() / 2]) / 2;

    size_t bytes = weights *
        (o.kernel == "fp8" ? sizeof(fp8) : sizeof(float));

    std::printf(
        "RESULT kernel=%s M=%d N=%d K=%d "
        "median_batch_mean_ms=%.8g min_ms=%.8g max_ms=%.8g "
        "logical_weight_bytes=%zu logical_weight_GB_s=%.8g\n",
        o.kernel.c_str(),
        o.m,
        o.n,
        o.k,
        med,
        times.front(),
        times.back(),
        bytes,
        bytes / (med * 1e6)
    );

    std::puts(
        "Repeated buffers; excludes quantization, transfers, allocation "
        "and CPU validation. Logical bandwidth is not measured DRAM traffic."
    );
}

int main(int argc, char** argv) {
    try {
        Opt o = parse(argc, argv);

        int device = 0;
        CUDA(cudaGetDevice(&device));

        cudaDeviceProp prop{};
        CUDA(cudaGetDeviceProperties(&prop, device));

        std::printf(
            "GPU=%s SM=%d%d SMs=%d L2_bytes=%d warpSize=%d\n",
            prop.name,
            prop.major,
            prop.minor,
            prop.multiProcessorCount,
            prop.l2CacheSize,
            prop.warpSize
        );

        if (prop.warpSize != WAVE || prop.major < 8) {
            throw std::runtime_error(
                "requires warp32 and compute capability 8.0 or newer"
            );
        }

        if (o.selftest) {
            for (const char* mode : {"fp32", "fp8"}) {
                for (int m : {1, 2, 7}) {
                    for (int n : {1, 5, 33}) {
                        for (int k : {1, 63, 64, 65, 257}) {
                            Opt t;
                            t.m = m;
                            t.n = n;
                            t.k = k;
                            t.kernel = mode;
                            t.selftest = true;

                            run(t);
                        }
                    }
                }
            }

            std::puts("GPU_SELF_TEST_PASS");
        } else {
            run(o);
        }

        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "ERROR: %s\n", e.what());
        return 1;
    }
}