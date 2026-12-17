#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#define CUDA(call) do { cudaError_t err_ = (call); if (err_ != cudaSuccess) \
    throw std::runtime_error(std::string(#call) + ": " + cudaGetErrorString(err_)); \
} while (0)

constexpr int TILE = 16;

// Expert-major scratch is deliberately sized for the worst case: T rows/expert.
__global__ void route_tokens(const float* x, const int* expert, float* packed,
                             int* original, int* count, int T, int K) {
    int t = blockIdx.x;
    if (t >= T) return;
    __shared__ int slot;
    int e = expert[t];
    if (threadIdx.x == 0) slot = atomicAdd(&count[e], 1);
    __syncthreads();
    size_t row = (size_t)e * T + slot;
    if (threadIdx.x == 0) original[row] = t;
    for (int k = threadIdx.x; k < K; k += blockDim.x)
        packed[row * K + k] = x[(size_t)t * K + k];
}

// One shared-memory tile computes C_e = X_e W_e. All threads in a block
// take the same early exit; no thread skips a barrier in an active tile.
__global__ void expert_gemm(const float* packed, const float* weights,
                            const int* count, float* expert_out,
                            int T, int K, int N, int expert_base) {
    int e = expert_base + blockIdx.z;
    int row0 = blockIdx.y * TILE;
    if (row0 >= count[e]) return;
    int row = row0 + threadIdx.y;
    int col = blockIdx.x * TILE + threadIdx.x;
    __shared__ float a[TILE][TILE], b[TILE][TILE];
    float sum = 0.0f;
    for (int k0 = 0; k0 < K; k0 += TILE) {
        int ak = k0 + threadIdx.x;
        int bk = k0 + threadIdx.y;
        a[threadIdx.y][threadIdx.x] = (row < count[e] && ak < K)
            ? packed[((size_t)e * T + row) * K + ak] : 0.0f;
        b[threadIdx.y][threadIdx.x] = (bk < K && col < N)
            ? weights[((size_t)e * K + bk) * N + col] : 0.0f;
        __syncthreads();
        #pragma unroll
        for (int k = 0; k < TILE; ++k)
            sum = fmaf(a[threadIdx.y][k], b[k][threadIdx.x], sum);
        __syncthreads();
    }
    if (row < count[e] && col < N)
        expert_out[((size_t)e * T + row) * N + col] = sum;
}

__global__ void restore_order(const float* expert_out, const int* original,
                              const int* count, float* output, int T, int N) {
    int e = blockIdx.y;
    int row = blockIdx.x;
    if (row >= count[e]) return;
    size_t src = (size_t)e * T + row;
    int t = original[src];
    for (int n = threadIdx.x; n < N; n += blockDim.x)
        output[(size_t)t * N + n] = expert_out[src * N + n];
}

struct Options {
    int T = 256, K = 128, N = 128, E = 8;
    int iters = 20, repeats = 7, warmup = 5;
    std::string mode = "grouped", dist = "balanced";
    bool profile = false, selftest = false;
};

int positive(const char* s) {
    char* end = nullptr; long v = std::strtol(s, &end, 10);
    if (!*s || *end || v <= 0 || v > 65535)
        throw std::runtime_error("numeric arguments must be 1..65535");
    return (int)v;
}
Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--profile") { o.profile = true; continue; }
        if (a == "--self-test") { o.selftest = true; continue; }
        if (++i >= argc) throw std::runtime_error("missing argument for " + a);
        if (a == "--tokens") o.T = positive(argv[i]);
        else if (a == "--k") o.K = positive(argv[i]);
        else if (a == "--n") o.N = positive(argv[i]);
        else if (a == "--experts") o.E = positive(argv[i]);
        else if (a == "--iters") o.iters = positive(argv[i]);
        else if (a == "--repeats") o.repeats = positive(argv[i]);
        else if (a == "--warmup") o.warmup = positive(argv[i]);
        else if (a == "--mode") o.mode = argv[i];
        else if (a == "--distribution") o.dist = argv[i];
        else throw std::runtime_error("unknown argument: " + a);
    }
    if (o.mode != "grouped" && o.mode != "separate")
        throw std::runtime_error("mode must be grouped or separate");
    if (o.dist != "balanced" && o.dist != "skewed")
        throw std::runtime_error("distribution must be balanced or skewed");
    if (o.E > 65535 || o.T > 65535 || (o.N + 15) / 16 > 65535)
        throw std::runtime_error("dimensions exceed this example's grid limits");
    return o;
}

template<class T> struct Device {
    T* p = nullptr;
    explicit Device(size_t n) { CUDA(cudaMalloc((void**)&p, n * sizeof(T))); }
    ~Device() { if (p) cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
};

void run(const Options& o) {
    const int T=o.T, K=o.K, N=o.N, E=o.E;
    // Guard allocations and CPU-reference runtime against accidental huge inputs.
    size_t elements = (size_t)T*K + (size_t)E*K*N + (size_t)E*T*K
                    + (size_t)E*T*N + (size_t)T*N;
    if (elements > 200000000ULL || (double)T*K*N > 2e9)
        throw std::runtime_error("shape too large for this baseline's memory/CPU check");
    std::vector<float> x((size_t)T*K), w((size_t)E*K*N), out((size_t)T*N);
    std::vector<int> ids(T), expected(E, 0), counts(E);
    std::mt19937 rng(42); std::uniform_real_distribution<float> val(-0.5f, 0.5f);
    for (auto& v : x) v = val(rng);
    for (auto& v : w) v = val(rng);
    for (int t=0; t<T; ++t) {
        // Balanced round-robin; skewed sends 75% of tokens to expert 0.
        ids[t] = o.dist == "balanced" ? t%E : ((t%4 != 3) ? 0 : (t/4)%E);
        ++expected[ids[t]];
    }
    Device<float> dx(x.size()), dw(w.size()), packed((size_t)E*T*K),
                  tmp((size_t)E*T*N), dy(out.size());
    Device<int> de(T), counts_d(E), map((size_t)E*T);
    CUDA(cudaMemcpy(dx.p,x.data(),x.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(dw.p,w.data(),w.size()*sizeof(float),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(de.p,ids.data(),ids.size()*sizeof(int),cudaMemcpyHostToDevice));
    dim3 block(TILE,TILE), grid((N+TILE-1)/TILE,(T+TILE-1)/TILE,
                                o.mode=="grouped" ? E : 1);
    auto launch = [&]() {
        CUDA(cudaMemset(counts_d.p,0,E*sizeof(int)));
        route_tokens<<<T,128>>>(dx.p,de.p,packed.p,map.p,counts_d.p,T,K);
        CUDA(cudaGetLastError());
        if (o.mode == "grouped") {
            expert_gemm<<<grid,block>>>(packed.p,dw.p,counts_d.p,tmp.p,T,K,N,0);
            CUDA(cudaGetLastError());
        } else {
            for (int e=0; e<E; ++e) {
                expert_gemm<<<grid,block>>>(packed.p,dw.p,counts_d.p,tmp.p,T,K,N,e);
                CUDA(cudaGetLastError());
            }
        }
        restore_order<<<dim3(T,E),128>>>(tmp.p,map.p,counts_d.p,dy.p,T,N);
        CUDA(cudaGetLastError());
    };
    launch(); CUDA(cudaDeviceSynchronize());
    CUDA(cudaMemcpy(out.data(),dy.p,out.size()*sizeof(float),cudaMemcpyDeviceToHost));
    CUDA(cudaMemcpy(counts.data(),counts_d.p,E*sizeof(int),cudaMemcpyDeviceToHost));
    if (counts != expected) throw std::runtime_error("routing counts do not match CPU");
    double maxerr=0, squared=0, reference_sq=0;
    for (int t=0; t<T; ++t) for (int n=0; n<N; ++n) {
        double ref=0; int e=ids[t];
        for (int k=0; k<K; ++k) ref += (double)x[(size_t)t*K+k]*w[((size_t)e*K+k)*N+n];
        double diff=std::abs((double)out[(size_t)t*N+n]-ref);
        if (!std::isfinite(out[(size_t)t*N+n]) || diff > 1e-4 + 1e-4*std::abs(ref))
            throw std::runtime_error("output failed CPU reference at token="+std::to_string(t)+" column="+std::to_string(n));
        maxerr=std::max(maxerr,diff); squared+=diff*diff; reference_sq+=ref*ref;
    }
    std::printf("PASS mode=%s distribution=%s T=%d E=%d K=%d N=%d max_abs=%.8g rel_L2=%.8g\n",
        o.mode.c_str(),o.dist.c_str(),T,E,K,N,maxerr,std::sqrt(squared/std::max(reference_sq,1e-30)));
    std::printf("EXPERT_COUNTS"); for (int c:counts) std::printf(" %d",c); std::printf("\n");
    if (o.selftest) return;
    for (int i=0; i<o.warmup; ++i) launch();
    CUDA(cudaDeviceSynchronize());
    if (o.profile) {
        std::puts("PROFILE_BEGIN");
        CUDA(cudaProfilerStart()); launch(); CUDA(cudaDeviceSynchronize());
        CUDA(cudaProfilerStop()); std::puts("PROFILE_END"); return;
    }
    cudaEvent_t start, stop; CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&stop));
    std::vector<float> times;
    for (int r=0; r<o.repeats; ++r) {
        CUDA(cudaEventRecord(start));
        for (int i=0; i<o.iters; ++i) launch();
        CUDA(cudaEventRecord(stop)); CUDA(cudaEventSynchronize(stop));
        float ms; CUDA(cudaEventElapsedTime(&ms,start,stop));
        times.push_back(ms/o.iters);
        std::printf("batch=%d mean_ms=%.8g\n",r,times.back());
    }
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(stop));
    std::sort(times.begin(),times.end());
    float median = times.size()%2 ? times[times.size()/2] :
        (times[times.size()/2-1]+times[times.size()/2])*0.5f;
    std::printf("RESULT mode=%s distribution=%s T=%d E=%d K=%d N=%d median_batch_mean_ms=%.8g min_ms=%.8g max_ms=%.8g\n",
        o.mode.c_str(),o.dist.c_str(),T,E,K,N,median,times.front(),times.back());
    std::puts("CUDA events include count reset, routing, GEMM launch(es), and restore; repeated buffers; CPU and transfers excluded.");
}

int main(int argc, char** argv) {
    try {
        Options o=parse(argc,argv);
        cudaDeviceProp prop{}; CUDA(cudaGetDeviceProperties(&prop,0));
        std::printf("GPU=%s SM=%d%d SMs=%d\n",prop.name,prop.major,prop.minor,prop.multiProcessorCount);
        if (o.selftest) {
            for (const char* mode : {"grouped","separate"})
                for (const char* dist : {"balanced","skewed"})
                    for (int t : {1,7,17,33}) {
                        Options s; s.T=t; s.K=19; s.N=23; s.E=5;
                        s.mode=mode; s.dist=dist; s.selftest=true; run(s);
                    }
            std::puts("GPU_SELF_TEST_PASS");
        } else run(o);
        return 0;
    } catch (const std::exception& e) { std::fprintf(stderr,"ERROR: %s\n",e.what()); return 1; }
}