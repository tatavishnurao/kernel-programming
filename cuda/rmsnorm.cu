#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#define CHECK(x) do { \
  cudaError_t status_ = (x); \
  if (status_ != cudaSuccess) { \
    fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(status_)); \
    exit(1); \
  } \
} while (0)

constexpr int THREADS = 256;

__global__ void add(const float* x, const float* r, float* t, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) t[i] = x[i] + r[i];
}

template <bool FUSED>
__global__ void norm(const float* x, const float* r, const float* g,
                     float* y, int d, float eps) {
  __shared__ float sums[THREADS];
  int row = blockIdx.x;
  int t = threadIdx.x;
  size_t base = size_t(row) * d;
  float s = 0;

  for (int i = t; i < d; i += THREADS) {
    float v = x[base + i];
    if (FUSED) v += r[base + i];
    s = fmaf(v, v, s);
  }
  sums[t] = s;
  __syncthreads();

  for (int stride = THREADS / 2; stride; stride /= 2) {
    if (t < stride) sums[t] += sums[t + stride];
    __syncthreads();
  }

  float scale = rsqrtf(sums[0] / d + eps);
  for (int i = t; i < d; i += THREADS) {
    float v = x[base + i];
    if (FUSED) v += r[base + i];
    y[base + i] = v * scale * g[i];
  }
}

int main(int argc, char** argv) {
  int rows = 1024, d = 4096, iters = 100;
  std::string mode = "fused";
  bool profile = false;

  for (int i = 1; i < argc; i++) {
    std::string a = argv[i];
    if (a == "--profile") {
      profile = true;
      continue;
    }
    if (i + 1 >= argc) {
      fprintf(stderr, "missing argument\n");
      return 1;
    }
    const char* v = argv[++i];
    if (a == "--rows") rows = atoi(v);
    else if (a == "--d") d = atoi(v);
    else if (a == "--iters") iters = atoi(v);
    else if (a == "--mode") mode = v;
    else {
      fprintf(stderr, "unknown option\n");
      return 1;
    }
  }

  if (rows < 1 || rows > 65535 || d < 1 || d > 65536 ||
      iters < 1 || iters > 1000000 ||
      (mode != "norm" && mode != "fused" && mode != "unfused")) {
    fprintf(stderr, "invalid configuration\n");
    return 1;
  }

  size_t n = size_t(rows) * d;
  std::vector<float> x(n), r(n), g(d), out(n);
  for (size_t i = 0; i < n; i++) {
    x[i] = float(int(i % 29) - 14) / 16;
    r[i] = float(int(i % 19) - 9) / 16;
  }
  for (int i = 0; i < d; i++) g[i] = 1.f + float(i % 7) / 16;

  float *dx, *dr, *dg, *dy, *tmp;
  CHECK(cudaMalloc(&dx, n * 4));
  CHECK(cudaMalloc(&dr, n * 4));
  CHECK(cudaMalloc(&dg, size_t(d) * 4));
  CHECK(cudaMalloc(&dy, n * 4));
  CHECK(cudaMalloc(&tmp, n * 4));
  CHECK(cudaMemcpy(dx, x.data(), n * 4, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dr, r.data(), n * 4, cudaMemcpyHostToDevice));
  CHECK(cudaMemcpy(dg, g.data(), size_t(d) * 4, cudaMemcpyHostToDevice));

  auto launch = [&]() {
    if (mode == "unfused") {
      add<<<(n + 255) / 256, 256>>>(dx, dr, tmp, n);
      norm<false><<<rows, THREADS>>>(tmp, dr, dg, dy, d, 1e-5f);
    } else if (mode == "fused") {
      norm<true><<<rows, THREADS>>>(dx, dr, dg, dy, d, 1e-5f);
    } else {
      norm<false><<<rows, THREADS>>>(dx, dr, dg, dy, d, 1e-5f);
    }
    CHECK(cudaGetLastError());
  };

  launch();
  CHECK(cudaDeviceSynchronize());
  CHECK(cudaMemcpy(out.data(), dy, n * 4, cudaMemcpyDeviceToHost));

  double maxerr = 0;
  for (int row = 0; row < rows; row++) {
    double sum = 0;
    for (int i = 0; i < d; i++) {
      size_t idx = size_t(row) * d + i;
      float v = x[idx] + (mode == "norm" ? 0.f : r[idx]);
      sum += double(v) * v;
    }
    double scale = 1 / std::sqrt(sum / d + 1e-5);
    for (int i = 0; i < d; i++) {
      size_t idx = size_t(row) * d + i;
      float v = x[idx] + (mode == "norm" ? 0.f : r[idx]);
      double expected = v * scale * g[i];
      double e = std::abs(out[idx] - expected);
      maxerr = std::max(maxerr, e);
      if (!std::isfinite(out[idx]) || e > 1e-4 + 1e-4 * std::abs(expected)) {
        fprintf(stderr, "FAIL row=%d i=%d\n", row, i);
        return 2;
      }
    }
  }
  printf("PASS mode=%s rows=%d d=%d max_abs=%g\n", mode.c_str(), rows, d, maxerr);

  for (int i = 0; i < 10; i++) launch();
  CHECK(cudaDeviceSynchronize());
  if (profile) {
    CHECK(cudaProfilerStart());
    launch();
    CHECK(cudaDeviceSynchronize());
    CHECK(cudaProfilerStop());
  } else {
    cudaEvent_t a, b;
    CHECK(cudaEventCreate(&a));
    CHECK(cudaEventCreate(&b));
    std::vector<float> times;
    for (int r = 0; r < 7; r++) {
      CHECK(cudaEventRecord(a));
      for (int i = 0; i < iters; i++) launch();
      CHECK(cudaEventRecord(b));
      CHECK(cudaEventSynchronize(b));
      float ms;
      CHECK(cudaEventElapsedTime(&ms, a, b));
      times.push_back(ms / iters);
    }
    std::sort(times.begin(), times.end());
    printf("RESULT mode=%s median_ms=%.8g min=%.8g max=%.8g\n",
           mode.c_str(), times[3], times[0], times[6]);
    CHECK(cudaEventDestroy(a));
    CHECK(cudaEventDestroy(b));
  }

  CHECK(cudaFree(dx));
  CHECK(cudaFree(dr));
  CHECK(cudaFree(dg));
  CHECK(cudaFree(dy));
  CHECK(cudaFree(tmp));
  return 0;
}
