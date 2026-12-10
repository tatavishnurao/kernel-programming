// FP32 row-major GEMM for small M.
// Build: nvcc -O3 -std=c++17 -arch=sm_89 -lineinfo cuda/small_gemm.cu -lcublas -o build/small_gemm
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#ifdef GEMM_CPU_MODEL
#include <limits>
#endif
#include <random>
#include <stdexcept>
#include <string>
#include <vector>
#ifndef GEMM_CPU_MODEL
#include <cuda_runtime.h>
#include <cuda_profiler_api.h>
#include <cublas_v2.h>
#define HD __host__ __device__
#else
#define HD
#endif

namespace cfg {
constexpr int BM=64, BN=64, BK=16, TX=16, TY=16, TM=4, TN=4;
constexpr int THREADS=TX*TY;
static_assert(TY*TM==BM && TX*TN==BN);
HD inline int row(int t,int i) { return t/TX+i*TY; }
HD inline int col(int t,int j) { return t%TX+j*TX; }
}

struct Shape { int m,n,k; };
void fill(std::vector<float>& a,std::vector<float>& b,Shape s,int pattern) {
  std::mt19937 gen(42); std::uniform_real_distribution<float> dist(-1,1);
  for(float& x:a) x=dist(gen);
  for(float& x:b) x=dist(gen);
  if(pattern==1) std::fill(a.begin(),a.end(),0.0f);
  if(pattern==2) {
    std::fill(a.begin(),a.end(),0.0f);
    for(int i=0;i<std::min(s.m,s.k);++i) a[size_t(i)*s.k+i]=1.0f;
  }
  if(pattern==3) { std::fill(a.begin(),a.end(),1.0f); std::fill(b.begin(),b.end(),1.0f); }
  if(pattern==4) { // Alternating cancellation.
    std::fill(a.begin(),a.end(),1.0f);
    for(int k=0;k<s.k;++k) for(int n=0;n<s.n;++n)
      b[size_t(k)*s.n+n]=(k%2?-1.0f:1.0f)*(1.0f+float(n%7)*0.125f);
  }
}

// Full checks for small cases; sampled checks for large cases.
bool cpu_check(const std::vector<float>& a,const std::vector<float>& b,
               const std::vector<float>& c,Shape s,bool full) {
  const size_t count=size_t(s.m)*s.n;
  size_t samples=full?count:std::min<size_t>(count,128);
  std::mt19937 gen(123); double maxerr=0,maxratio=0; bool ok=true;
  for(size_t q=0;q<samples;++q) {
    size_t id=full?q:(q==0?0:(q==1?count-1:size_t(gen())%count));
    int r=int(id/s.n),n=int(id%s.n); double ref=0,scale=0;
    for(int k=0;k<s.k;++k) {
      double p=double(a[size_t(r)*s.k+k])*double(b[size_t(k)*s.n+n]);
      ref+=p; scale+=std::abs(p);
    }
    double err=std::abs(double(c[id])-ref),tol=1e-5+1e-5*scale;
    if(!std::isfinite(c[id]) || err>tol) ok=false;
    maxerr=std::max(maxerr,err); maxratio=std::max(maxratio,err/tol);
  }
  std::printf("CPU_double_%s=%s samples=%zu max_abs=%.6g max_error_over_tol=%.6g\n",
      full?"full":"sampled",ok?"PASS":"FAIL",samples,maxerr,maxratio);
  return ok;
}

#ifdef GEMM_CPU_MODEL
// CPU tile-mapping model.
std::vector<float> model(const std::vector<float>& a,const std::vector<float>& b,Shape s) {
  std::vector<float> c(size_t(s.m)*s.n,std::numeric_limits<float>::quiet_NaN());
  for(int br=0;br<s.m;br+=cfg::BM) for(int bc=0;bc<s.n;bc+=cfg::BN) {
    float acc[cfg::THREADS][cfg::TM][cfg::TN]={};
    for(int base=0;base<s.k;base+=cfg::BK) {
      float as[cfg::BM][cfg::BK+1]={},bs[cfg::BK][cfg::BN]={};
      for(int t=0;t<cfg::THREADS;++t) {
        for(int p=t;p<cfg::BM*cfg::BK;p+=cfg::THREADS) {
          int r=p/cfg::BK,k=p%cfg::BK;
          as[r][k]=(br+r<s.m && base+k<s.k)?a[size_t(br+r)*s.k+base+k]:0;
        }
        for(int p=t;p<cfg::BK*cfg::BN;p+=cfg::THREADS) {
          int k=p/cfg::BN,n=p%cfg::BN;
          bs[k][n]=(base+k<s.k && bc+n<s.n)?b[size_t(base+k)*s.n+bc+n]:0;
        }
      }
      for(int t=0;t<cfg::THREADS;++t) for(int k=0;k<cfg::BK;++k)
        for(int i=0;i<cfg::TM;++i) for(int j=0;j<cfg::TN;++j)
          acc[t][i][j]=std::fma(as[cfg::row(t,i)][k],bs[k][cfg::col(t,j)],acc[t][i][j]);
    }
    for(int t=0;t<cfg::THREADS;++t) for(int i=0;i<cfg::TM;++i) for(int j=0;j<cfg::TN;++j) {
      int r=br+cfg::row(t,i),n=bc+cfg::col(t,j);
      if(r<s.m && n<s.n) c[size_t(r)*s.n+n]=acc[t][i][j];
    }
  }
  return c;
}
int main() {
  int owners[cfg::BM][cfg::BN]={};
  for(int t=0;t<cfg::THREADS;++t) for(int i=0;i<cfg::TM;++i) for(int j=0;j<cfg::TN;++j)
    ++owners[cfg::row(t,i)][cfg::col(t,j)];
  for(auto& r:owners) for(int x:r) if(x!=1) return 2;
  const Shape cases[]={{1,1,1},{3,5,7},{31,33,17},{63,65,15},{65,67,19},{128,96,64}};
  for(auto s:cases) for(int p=0;p<5;++p) {
    std::vector<float>a(size_t(s.m)*s.k),b(size_t(s.k)*s.n); fill(a,b,s,p);
    auto c=model(a,b,s);
    std::printf("CPU_MODEL M=%d N=%d K=%d pattern=%d ",s.m,s.n,s.k,p);
    if(!cpu_check(a,b,c,s,true)) return 2;
  }
  std::puts("CPU tile-model checks passed; CUDA compilation/runtime/synchronization unverified.");
}
#else
#define CUDA(call) do { \
    auto cuda_status_ = (call); \
    if (cuda_status_ != cudaSuccess) \
        throw std::runtime_error(std::string(#call) + ": " + \
                                 cudaGetErrorString(cuda_status_)); \
} while (0)
#define BLAS(call) do { auto e=(call); if(e!=CUBLAS_STATUS_SUCCESS) throw std::runtime_error(std::string(#call)+": cuBLAS status "+std::to_string(int(e))); } while(0)

// One thread per output; adjacent lanes read adjacent columns of B.
__global__ void gemm_rows(const float* __restrict__ a,const float* __restrict__ b,
                          float* __restrict__ c,int M,int N,int K) {
  int n=int(blockIdx.x)*blockDim.x+threadIdx.x;
  int row=int(blockIdx.y);
  if(row>=M || n>=N) return;
  float sum=0.0f;
  for(int k=0;k<K;++k)
    sum=fmaf(a[size_t(row)*K+k],b[size_t(k)*N+n],sum);
  c[size_t(row)*N+n]=sum;
}

__global__ void gemm_naive(const float* __restrict__ a,const float* __restrict__ b,
                         float* __restrict__ c,int M,int N,int K) {
  int n=int(blockIdx.x)*16+threadIdx.x,r=int(blockIdx.y)*16+threadIdx.y;
  if(r>=M || n>=N) return;
  float sum=0;
  for(int k=0;k<K;++k) sum=fmaf(a[size_t(r)*K+k],b[size_t(k)*N+n],sum);
  c[size_t(r)*N+n]=sum;
}

__global__ void gemm_regtile(const float* __restrict__ a,const float* __restrict__ b,
                           float* __restrict__ c,int M,int N,int K) {
  __shared__ float as[cfg::BM][cfg::BK+1]; // Padded pitch.
  __shared__ float bs[cfg::BK][cfg::BN];
  int t=threadIdx.x,br=int(blockIdx.y)*cfg::BM,bc=int(blockIdx.x)*cfg::BN;
  float acc[cfg::TM][cfg::TN]={};
  for(int base=0;base<K;base+=cfg::BK) {
    // Zero-fill tile tails.
    for(int p=t;p<cfg::BM*cfg::BK;p+=cfg::THREADS) {
      int r=p/cfg::BK,k=p%cfg::BK;
      as[r][k]=(br+r<M && base+k<K)?a[size_t(br+r)*K+base+k]:0.0f;
    }
    for(int p=t;p<cfg::BK*cfg::BN;p+=cfg::THREADS) {
      int k=p/cfg::BN,n=p%cfg::BN;
      bs[k][n]=(base+k<K && bc+n<N)?b[size_t(base+k)*N+bc+n]:0.0f;
    }
    __syncthreads(); // Tile ready.
    #pragma unroll
    for(int k=0;k<cfg::BK;++k) {
      float ar[cfg::TM],bv[cfg::TN];
      #pragma unroll
      for(int i=0;i<cfg::TM;++i) ar[i]=as[cfg::row(t,i)][k];
      #pragma unroll
      for(int j=0;j<cfg::TN;++j) bv[j]=bs[k][cfg::col(t,j)];
      #pragma unroll
      for(int i=0;i<cfg::TM;++i) {
        #pragma unroll
        for(int j=0;j<cfg::TN;++j) acc[i][j]=fmaf(ar[i],bv[j],acc[i][j]);
      }
    }
    __syncthreads(); // Readers finished before reuse.
  }
  #pragma unroll
  for(int i=0;i<cfg::TM;++i) {
    #pragma unroll
    for(int j=0;j<cfg::TN;++j) {
      int r=br+cfg::row(t,i),n=bc+cfg::col(t,j);
      if(r<M && n<N) c[size_t(r)*N+n]=acc[i][j];
    }
  }
}

struct Buffer {
  float* p=nullptr;
  explicit Buffer(size_t n) { CUDA(cudaMalloc(&p,n*sizeof(float))); }
  ~Buffer() { if(p) cudaFree(p); }
  Buffer(const Buffer&)=delete; Buffer& operator=(const Buffer&)=delete;
};
struct Stream { cudaStream_t s{}; Stream(){CUDA(cudaStreamCreateWithFlags(&s,cudaStreamNonBlocking));} ~Stream(){cudaStreamDestroy(s);} };
struct Handle { cublasHandle_t h{}; Handle(){BLAS(cublasCreate(&h));} ~Handle(){cublasDestroy(h);} };
struct Event { cudaEvent_t e{}; Event(){CUDA(cudaEventCreate(&e));} ~Event(){cudaEventDestroy(e);} };
struct Opt { Shape s{1024,1024,1024}; int iters=20,repeats=7,warmup=10; std::string kernel="tiled",mode="bench"; bool self=false; };
int number(const std::string& x,int upper) {
  size_t pos=0; long long v=std::stoll(x,&pos);
  if(pos!=x.size() || v<1 || v>upper) throw std::runtime_error("invalid positive integer: "+x);
  return int(v);
}
Opt parse(int argc,char** argv) {
  Opt o;
  for(int i=1;i<argc;++i) {
    std::string key=argv[i];
    if(key=="--self-test") {o.self=true; continue;}
    if(key=="--help") {
      std::puts("gemm [--m M --n N --k K] [--kernel tiled|rows|naive|cublas] [--mode bench|profile] [--iters 20 --repeats 7 --warmup 10] [--self-test]");
      std::exit(0);
    }
    if(i+1>=argc) throw std::runtime_error("missing value: "+key);
    std::string v=argv[++i];
    if(key=="--m") o.s.m=number(v,65535);
    else if(key=="--n") o.s.n=number(v,65535);
    else if(key=="--k") o.s.k=number(v,1048576);
    else if(key=="--iters") o.iters=number(v,1000000);
    else if(key=="--repeats") o.repeats=number(v,101);
    else if(key=="--warmup") o.warmup=number(v,10000);
    else if(key=="--kernel") o.kernel=v;
    else if(key=="--mode") o.mode=v;
    else throw std::runtime_error("unknown option: "+key);
  }
  if(o.kernel!="tiled" && o.kernel!="rows" && o.kernel!="naive" && o.kernel!="cublas") throw std::runtime_error("invalid kernel");
  if(o.mode!="bench" && o.mode!="profile") throw std::runtime_error("invalid mode");
  return o;
}

void run(Opt o,int pattern=0,bool force_full=false) {
  Shape s=o.s; const size_t na=size_t(s.m)*s.k,nb=size_t(s.k)*s.n,nc=size_t(s.m)*s.n;
  size_t free=0,total=0; CUDA(cudaMemGetInfo(&free,&total));
  if((na+nb+2*nc)*sizeof(float)>free*0.8) throw std::runtime_error("requires >80% free GPU memory; reduce shape");
  std::vector<float>a(na),b(nb),out(nc),ref(nc); fill(a,b,s,pattern);
  Stream stream; Buffer da(na),db(nb),dc(nc),dr(nc); Handle handle;
  BLAS(cublasSetStream(handle.h,stream.s));
  BLAS(cublasSetPointerMode(handle.h,CUBLAS_POINTER_MODE_HOST));
  BLAS(cublasSetMathMode(handle.h,CUBLAS_PEDANTIC_MATH));
  CUDA(cudaMemcpyAsync(da.p,a.data(),na*sizeof(float),cudaMemcpyHostToDevice,stream.s));
  CUDA(cudaMemcpyAsync(db.p,b.data(),nb*sizeof(float),cudaMemcpyHostToDevice,stream.s));
  CUDA(cudaMemsetAsync(dc.p,0xff,nc*sizeof(float),stream.s)); // NaN sentinel.
  CUDA(cudaMemsetAsync(dr.p,0xff,nc*sizeof(float),stream.s));
  const float alpha=1,beta=0;
  auto vendor=[&](float* output) {
    // C_row^T = B_row^T * A_row^T, using column-major cuBLAS dimensions.
    BLAS(cublasSgemm(handle.h,CUBLAS_OP_N,CUBLAS_OP_N,s.n,s.m,s.k,
                    &alpha,db.p,s.n,da.p,s.k,&beta,output,s.n));
  };
  auto chosen=[&]() {
    if(o.kernel=="tiled") gemm_regtile<<<dim3((s.n+63)/64,(s.m+63)/64),cfg::THREADS,0,stream.s>>>(da.p,db.p,dc.p,s.m,s.n,s.k);
    else if(o.kernel=="rows") gemm_rows<<<dim3((s.n+255)/256,s.m),256,0,stream.s>>>(da.p,db.p,dc.p,s.m,s.n,s.k);
    else if(o.kernel=="naive") gemm_naive<<<dim3((s.n+15)/16,(s.m+15)/16),dim3(16,16),0,stream.s>>>(da.p,db.p,dc.p,s.m,s.n,s.k);
    else vendor(dc.p);
    CUDA(cudaGetLastError());
  };
  chosen(); vendor(dr.p);
  CUDA(cudaMemcpyAsync(out.data(),dc.p,nc*sizeof(float),cudaMemcpyDeviceToHost,stream.s));
  CUDA(cudaMemcpyAsync(ref.data(),dr.p,nc*sizeof(float),cudaMemcpyDeviceToHost,stream.s));
  CUDA(cudaStreamSynchronize(stream.s));
  double err2=0,ref2=0,maxerr=0; bool finite=true;
  for(size_t i=0;i<nc;++i) {
    finite &= std::isfinite(out[i]) && std::isfinite(ref[i]);
    double e=double(out[i])-ref[i]; err2+=e*e; ref2+=double(ref[i])*ref[i]; maxerr=std::max(maxerr,std::abs(e));
  }
  const double rel=std::sqrt(err2)/std::max(std::sqrt(ref2),1e-20);
  std::printf("shape=%dx%dx%d kernel=%s pattern=%d cuBLAS_rel_L2=%.6g max_abs=%.6g\n",s.m,s.n,s.k,o.kernel.c_str(),pattern,rel,maxerr);
  bool small=double(s.m)*s.n*s.k<=2000000.0;
  bool cpu_ok=cpu_check(a,b,out,s,force_full||small);
  bool ref_ok=cpu_check(a,b,ref,s,force_full||small);
  if(!finite || rel>5e-5 || !cpu_ok || !ref_ok) throw std::runtime_error("correctness failure; no timings accepted");
  std::puts("correctness=PASS (full cuBLAS L2 + CPU check as labeled; not bitwise)");
  if(o.self) return;
  for(int i=0;i<o.warmup;++i) {chosen(); vendor(dr.p);}
  CUDA(cudaStreamSynchronize(stream.s));
  if(o.mode=="profile") {
    std::printf("PROFILE_BEGIN kernel=%s launches=1\n",o.kernel.c_str()); std::fflush(stdout);
    CUDA(cudaProfilerStart()); chosen(); CUDA(cudaStreamSynchronize(stream.s)); CUDA(cudaProfilerStop());
    std::puts("PROFILE_END; profiler execution is not the benchmark timing"); return;
  }
  Event begin,end;
  auto measure=[&](auto launch) {
    CUDA(cudaEventRecord(begin.e,stream.s));
    for(int i=0;i<o.iters;++i) launch();
    CUDA(cudaEventRecord(end.e,stream.s)); CUDA(cudaEventSynchronize(end.e));
    float ms=0; CUDA(cudaEventElapsedTime(&ms,begin.e,end.e)); return double(ms)/o.iters;
  };
  std::vector<double> ts,vs;
  for(int r=0;r<o.repeats;++r) { // Alternate measurement order.
    double t,v;
    if(r%2==0) {t=measure(chosen);v=measure([&](){vendor(dr.p);});}
    else {v=measure([&](){vendor(dr.p);});t=measure(chosen);}
    ts.push_back(t);vs.push_back(v);
    std::printf("batch=%d custom_ms=%.9g cublas_ms=%.9g\n",r,t,v);
  }
  std::sort(ts.begin(),ts.end());std::sort(vs.begin(),vs.end());
  auto median=[](const std::vector<double>& x){size_t n=x.size();return n%2?x[n/2]:(x[n/2-1]+x[n/2])*0.5;};
  double t=median(ts),v=median(vs),flops=2.0*s.m*s.n*s.k;
  double compulsory=double(na+nb+nc)*sizeof(float);
  std::printf("RESULT M=%d N=%d K=%d kernel=%s median_batch_mean_ms=%.9g min=%.9g max=%.9g TFLOPs=%.6g cublas_ms=%.9g cublas_over_custom=%.6g\n",
      s.m,s.n,s.k,o.kernel.c_str(),t,ts.front(),ts.back(),flops/(t*1e9),v,v/t);
  std::printf("ideal_compulsory_bytes=%.0f ideal_AI=%.6g FLOP/byte; actual DRAM traffic requires profiling\n",compulsory,flops/compulsory);
  std::puts("Timing scope: steady-state stream execution, repeated same allocations; excludes allocation/copies/checks. No graph capture. Cache reuse and host launch starvation may affect small kernels.");
}

int main(int argc,char** argv) {
  try {
    Opt o=parse(argc,argv); CUDA(cudaSetDevice(0)); cudaDeviceProp p{}; CUDA(cudaGetDeviceProperties(&p,0));
    int runtime=0,driver=0; CUDA(cudaRuntimeGetVersion(&runtime)); CUDA(cudaDriverGetVersion(&driver));
    Handle h; int blasver=0; BLAS(cublasGetVersion(h.h,&blasver));
    std::printf("GPU=%s sm=%d%d SMs=%d L2_bytes=%d runtime=%d driver=%d cuBLAS=%d math=PEDANTIC_FP32\n",p.name,p.major,p.minor,p.multiProcessorCount,p.l2CacheSize,runtime,driver,blasver);
    std::printf("tile=%dx%dx%d threads=%d per_thread=%dx%d static_shared_bytes=%zu\n",cfg::BM,cfg::BN,cfg::BK,cfg::THREADS,cfg::TM,cfg::TN,size_t(cfg::BM*(cfg::BK+1)+cfg::BK*cfg::BN)*sizeof(float));
    if(o.self) {
      const Shape cases[]={{1,1,1},{3,5,7},{31,33,17},{63,65,15},{65,67,19},{128,96,64}};
      for(auto s:cases) for(int pattern=0;pattern<5;++pattern) for(const char* name:{"naive","tiled","rows"}) {
        o.s=s;o.kernel=name;run(o,pattern,true);
      }
      std::puts("GPU_SELF_TEST_PASS");
    } else run(o);
    return 0;
  } catch(const std::exception& e) {std::fprintf(stderr,"ERROR: %s\n",e.what());return 1;}
}
#endif
