// FP16 inputs, FP32 accumulator/output; row-major C=A*B; M,N,K multiples of 16.
// Build: nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo cuda/tensor_gemm.cu -lcublas -o build/tensor_gemm
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <cublas_v2.h>
#include <mma.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
using namespace nvcuda;

void ck(cudaError_t s, const char* x) {
  if (s != cudaSuccess)
    throw std::runtime_error(std::string(x) + ": " + cudaGetErrorString(s));
}

void bk(cublasStatus_t s, const char* x) {
  if (s != CUBLAS_STATUS_SUCCESS)
    throw std::runtime_error(std::string(x) + ": cuBLAS status " + std::to_string(int(s)));
}

#define CUDA(x) ck((x), #x)
#define BLAS(x) bk((x), #x)

// One warp produces a 16x16 tile. Full tiles and aligned strides only
__global__ void wmma_gemm(const half* A, const half* B, float* C, int N, int K) {
  int row = int(blockIdx.y) * 16;
  int col = int(blockIdx.x) * 16;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
  wmma::fill_fragment(c, 0.0f);

  for (int k = 0; k < K; k += 16) {
    wmma::load_matrix_sync(a, A + size_t(row) * K + k, K);
    wmma::load_matrix_sync(b, B + size_t(k) * N + col, N);
    wmma::mma_sync(c, a, b, c);
  }
  wmma::store_matrix_sync(C + size_t(row) * N + col, c, N, wmma::mem_row_major);
}

template <class T>
struct Buf {
  T* p = nullptr;
  explicit Buf(size_t n) { CUDA(cudaMalloc(&p, n * sizeof(T))); }
  ~Buf() { if (p) cudaFree(p); }
  Buf(const Buf&) = delete;
};

struct Event {
  cudaEvent_t event;
  Event() { CUDA(cudaEventCreate(&event)); }
  ~Event() { cudaEventDestroy(event); }
};

struct Handle {
  cublasHandle_t h;
  Handle() { BLAS(cublasCreate(&h)); }
  ~Handle() { cublasDestroy(h); }
};

struct Options {
  int m = 1024, n = 1024, k = 1024, iters = 50, repeats = 7, warmup = 10;
  std::string kernel = "wmma", mode = "bench";
  bool self = false;
};

int number(const char* x, int max) {
  std::string s(x);
  size_t pos = 0;
  long long v = std::stoll(s, &pos);
  if (pos != s.size() || v < 1 || v > max)
    throw std::runtime_error("invalid integer: " + s);
  return int(v);
}

Options parse(int argc, char** argv) {
  Options o;
  for (int i = 1; i < argc; ++i) {
    std::string k = argv[i];
    if (k == "--self-test") {
      o.self = true;
      continue;
    }
    if (k == "--help") {
      std::puts("tensor_gemm [--m M --n N --k K] [--kernel wmma|cublas] "
                "[--mode bench|profile] [--iters N --repeats N --warmup N] [--self-test]");
      std::exit(0);
    }
    if (i + 1 == argc) throw std::runtime_error("missing value for " + k);
    const char* v = argv[++i];
    if (k == "--m") o.m = number(v, 65520);
    else if (k == "--n") o.n = number(v, 65520);
    else if (k == "--k") o.k = number(v, 1048560);
    else if (k == "--iters") o.iters = number(v, 1000000);
    else if (k == "--repeats") o.repeats = number(v, 101);
    else if (k == "--warmup") o.warmup = number(v, 100000);
    else if (k == "--kernel") o.kernel = v;
    else if (k == "--mode") o.mode = v;
    else throw std::runtime_error("unknown option: " + k);
  }
  if (o.m % 16 || o.n % 16 || o.k % 16)
    throw std::runtime_error("M, N, K must be multiples of 16; tail tiles are not supported");
  if (o.kernel != "wmma" && o.kernel != "cublas")
    throw std::runtime_error("invalid kernel");
  if (o.mode != "bench" && o.mode != "profile")
    throw std::runtime_error("invalid mode");
  return o;
}

void run(Options o) {
  size_t na = size_t(o.m) * o.k;
  size_t nb = size_t(o.k) * o.n;
  size_t nc = size_t(o.m) * o.n;
  size_t free = 0, total = 0;
  CUDA(cudaMemGetInfo(&free, &total));
  size_t bytes = (na + nb) * sizeof(half) + 2 * nc * sizeof(float);
  if (bytes > free * 0.75)
    throw std::runtime_error("requires more than 75% of free VRAM");

  std::vector<half> a(na), b(nb);
  std::vector<float> out(nc), ref(nc);
  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-1, 1);
  for (auto& x : a) x = __float2half(dist(rng));
  for (auto& x : b) x = __float2half(dist(rng));

  Buf<half> da(na), db(nb);
  Buf<float> dc(nc), dr(nc);
  Handle handle;
  CUDA(cudaMemcpy(da.p, a.data(), na * sizeof(half), cudaMemcpyHostToDevice));
  CUDA(cudaMemcpy(db.p, b.data(), nb * sizeof(half), cudaMemcpyHostToDevice));
  CUDA(cudaMemset(dc.p, 0xff, nc * sizeof(float)));
  CUDA(cudaMemset(dr.p, 0xff, nc * sizeof(float)));

  const float alpha = 1, beta = 0;
  auto vendor = [&](float* p) {
    BLAS(cublasGemmEx(handle.h, CUBLAS_OP_N, CUBLAS_OP_N, o.n, o.m, o.k,
                      &alpha, db.p, CUDA_R_16F, o.n, da.p, CUDA_R_16F, o.k,
                      &beta, p, CUDA_R_32F, o.n, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  };
  auto chosen = [&]() {
    if (o.kernel == "wmma")
      wmma_gemm<<<dim3(o.n / 16, o.m / 16), 32>>>(da.p, db.p, dc.p, o.n, o.k);
    else
      vendor(dc.p);
    CUDA(cudaGetLastError());
  };

  chosen();
  vendor(dr.p);
  CUDA(cudaDeviceSynchronize());
  CUDA(cudaMemcpy(out.data(), dc.p, nc * sizeof(float), cudaMemcpyDeviceToHost));
  CUDA(cudaMemcpy(ref.data(), dr.p, nc * sizeof(float), cudaMemcpyDeviceToHost));

  double e2 = 0, r2 = 0, maxabs = 0;
  for (size_t i = 0; i < nc; ++i) {
    if (!std::isfinite(out[i]) || !std::isfinite(ref[i]))
      throw std::runtime_error("non-finite output");
    double e = double(out[i]) - ref[i];
    e2 += e * e;
    r2 += double(ref[i]) * ref[i];
    maxabs = std::max(maxabs, std::abs(e));
  }
  double rel = std::sqrt(e2) / std::max(std::sqrt(r2), 1e-30);
  if (rel > 1e-3) throw std::runtime_error("cuBLAS relative L2 exceeds 1e-3");

  size_t samples = std::min(nc, size_t(128));
  for (size_t j = 0; j < samples; ++j) {
    size_t idx = j * (nc - 1) / std::max(size_t(1), samples - 1);
    int row = int(idx / o.n), col = int(idx % o.n);
    double v = 0;
    for (int k = 0; k < o.k; ++k)
      v += double(__half2float(a[size_t(row) * o.k + k])) *
           double(__half2float(b[size_t(k) * o.n + col]));
    double tol = 1e-3 + 1e-3 * std::abs(v);
    if (std::abs(out[idx] - v) > tol || std::abs(ref[idx] - v) > tol)
      throw std::runtime_error("sampled CPU double reference mismatch");
  }
  std::printf("PASS M=%d N=%d K=%d kernel=%s cublas_rel_L2=%.8g max_abs=%.8g "
              "cpu_double_samples=%zu\n",
              o.m, o.n, o.k, o.kernel.c_str(), rel, maxabs, samples);
  if (o.self) return;

  for (int i = 0; i < o.warmup; ++i) chosen();
  CUDA(cudaDeviceSynchronize());
  if (o.mode == "profile") {
    std::puts("PROFILE_BEGIN");
    std::fflush(stdout);
    CUDA(cudaProfilerStart());
    chosen();
    CUDA(cudaDeviceSynchronize());
    CUDA(cudaProfilerStop());
    std::puts("PROFILE_END");
    return;
  }

  Event start, stop;
  std::vector<double> ts;
  for (int r = 0; r < o.repeats; ++r) {
    CUDA(cudaEventRecord(start.event));
    for (int i = 0; i < o.iters; ++i) chosen();
    CUDA(cudaEventRecord(stop.event));
    CUDA(cudaEventSynchronize(stop.event));
    float ms = 0;
    CUDA(cudaEventElapsedTime(&ms, start.event, stop.event));
    double t = double(ms) / o.iters;
    ts.push_back(t);
    std::printf("batch=%d mean_ms=%.9g\n", r, t);
  }
  std::sort(ts.begin(), ts.end());
  size_t n = ts.size();
  double t = n % 2 ? ts[n / 2] : (ts[n / 2 - 1] + ts[n / 2]) / 2;
  double flops = 2.0 * o.m * o.n * o.k;
  std::printf("RESULT kernel=%s M=%d N=%d K=%d median_batch_mean_ms=%.9g "
              "min_ms=%.9g max_ms=%.9g TFLOPS=%.6g\n",
              o.kernel.c_str(), o.m, o.n, o.k, t, ts.front(), ts.back(),
              flops / (t * 1e9));
  std::puts("Repeated buffers, CUDA events; allocations, input conversion, copies, and "
            "validation excluded. Profiling is separate.");
}

int main(int argc, char** argv) {
  try {
    auto o = parse(argc, argv);
    CUDA(cudaSetDevice(0));
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p, 0));
    int rt = 0, driver = 0;
    CUDA(cudaRuntimeGetVersion(&rt));
    CUDA(cudaDriverGetVersion(&driver));
    Handle h;
    int bv = 0;
    BLAS(cublasGetVersion(h.h, &bv));
    std::printf("GPU=%s sm=%d%d SMs=%d L2=%d runtime=%d driver=%d cuBLAS=%d "
                "precision=FP16_FP32_FP32\n",
                p.name, p.major, p.minor, p.multiProcessorCount, p.l2CacheSize,
                rt, driver, bv);
    if (p.major < 7)
      throw std::runtime_error("WMMA requires compute capability >= 7.0 for this kernel");
    if (o.self) {
      for (int m : {16, 32, 48})
        for (int n : {16, 32, 48})
          for (int k : {16, 32, 48}) {
            o.m = m;
            o.n = n;
            o.k = k;
            o.kernel = "wmma";
            run(o);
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
