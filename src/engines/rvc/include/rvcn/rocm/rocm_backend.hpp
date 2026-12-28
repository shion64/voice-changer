// rvc-native: ROCm (HIP + rocBLAS + MIOpen) backend for dml::Graph (experimental).
#pragma once
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <miopen/miopen.h>
#include <rocblas/rocblas.h>
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <map>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "../dml/ir.hpp"

namespace rvcn::rocm {

using dml::Act;
using dml::Graph;
using dml::Node;
using dml::Op;
using dml::X;
using dml::u32;

inline double wall_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}
inline void hip_chk(hipError_t e, const char* what) {
  if (e != hipSuccess) throw std::runtime_error(std::string("HIP: ") + what + ": " + hipGetErrorString(e));
}
inline void blas_chk(rocblas_status s, const char* what) {
  if (s != rocblas_status_success) throw std::runtime_error(std::string("rocBLAS: ") + what + " status=" + std::to_string(int(s)));
}
inline void mio_chk(miopenStatus_t s, const char* what) {
  if (s != miopenStatusSuccess) throw std::runtime_error(std::string("MIOpen: ") + what + ": " + miopenGetErrorString(s));
}

struct Context {
  int device = 0;
  hipStream_t stream = nullptr;
  rocblas_handle blas = nullptr;
  miopenHandle_t mio = nullptr;
  explicit Context(int dev = -1) {
    if (dev >= 0) { device = dev; hip_chk(hipSetDevice(device), "hipSetDevice"); }
    else { hip_chk(hipGetDevice(&device), "hipGetDevice"); }
    hip_chk(hipStreamCreate(&stream), "hipStreamCreate");
    blas_chk(rocblas_create_handle(&blas), "rocblas_create_handle");
    blas_chk(rocblas_set_stream(blas, stream), "rocblas_set_stream");
    mio_chk(miopenCreate(&mio), "miopenCreate");
    mio_chk(miopenSetStream(mio, stream), "miopenSetStream");
  }
  Context(const Context&) = delete;
  Context& operator=(const Context&) = delete;
  ~Context() {
    if (mio) miopenDestroy(mio);
    if (blas) rocblas_destroy_handle(blas);
    if (stream) (void)hipStreamDestroy(stream);
  }
  void sync() { hip_chk(hipStreamSynchronize(stream), "hipStreamSynchronize"); }
};

struct Options {
  bool fp16 = false;
  bool exhaustive = false;
};

struct DevBuf {
  float* ptr = nullptr;
  size_t elems = 0;
  DevBuf() = default;
  explicit DevBuf(size_t n) { alloc(n); }
  DevBuf(const DevBuf&) = delete;
  DevBuf& operator=(const DevBuf&) = delete;
  DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), elems(o.elems) { o.ptr = nullptr; o.elems = 0; }
  DevBuf& operator=(DevBuf&& o) noexcept {
    if (this != &o) { free(); ptr = o.ptr; elems = o.elems; o.ptr = nullptr; o.elems = 0; }
    return *this;
  }
  ~DevBuf() { free(); }
  void alloc(size_t n) {
    free();
    if (n == 0) return;
    hip_chk(hipMalloc(&ptr, n * sizeof(float)), "hipMalloc");
    elems = n;
  }
  void free() {
    if (ptr) { (void)hipFree(ptr); ptr = nullptr; elems = 0; }
  }
};

struct HalfBuf {
  __half* ptr = nullptr;
  size_t elems = 0;
  HalfBuf() = default;
  HalfBuf(const HalfBuf&) = delete;
  HalfBuf& operator=(const HalfBuf&) = delete;
  HalfBuf(HalfBuf&& o) noexcept : ptr(o.ptr), elems(o.elems) { o.ptr = nullptr; o.elems = 0; }
  HalfBuf& operator=(HalfBuf&& o) noexcept {
    if (this != &o) { free(); ptr = o.ptr; elems = o.elems; o.ptr = nullptr; o.elems = 0; }
    return *this;
  }
  ~HalfBuf() { free(); }
  void alloc(size_t n) {
    free();
    if (n == 0) return;
    hip_chk(hipMalloc(&ptr, n * sizeof(__half)), "hipMalloc half");
    elems = n;
  }
  void free() {
    if (ptr) { (void)hipFree(ptr); ptr = nullptr; elems = 0; }
  }
};

__device__ inline float dev_act(int a, float alpha, float v) {
  if (a == int(Act::LRelu)) return v >= 0.f ? v : v * alpha;
  if (a == int(Act::Tanh)) return tanhf(v);
  if (a == int(Act::Sigmoid)) return 1.f / (1.f + expf(-v));
  if (a == int(Act::Relu)) return v > 0.f ? v : 0.f;
  return v;
}

__global__ void k_f32_to_f16(const float* src, __half* dst, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  dst[i] = __float2half_rn(src[i]);
}

__global__ void k_f16_to_f32_bias_act(const __half* src, float* dst, const float* b, size_t total, u32 C, u32 HW, int has_bias, int act, float alpha) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  float v = __half2float(src[i]);
  if (has_bias) v += b[(i / HW) % C];
  if (act != int(Act::None)) v = dev_act(act, alpha, v);
  dst[i] = v;
}

__global__ void k_f16_to_f32_add_act(const __half* src, float* dst, const float* c, size_t n, int has_c, int act, float alpha) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = __half2float(src[i]) + (has_c ? c[i] : 0.f);
  if (act != int(Act::None)) v = dev_act(act, alpha, v);
  dst[i] = v;
}

__global__ void k_dense(const float* src, float* dst, u32 s0, u32 s1, u32 s2, u32 s3, u32 st0, u32 st1, u32 st2, u32 st3, size_t n) {
  (void)s0;
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (idx >= n) return;
  size_t t = idx;
  u32 w = u32(t % s3); t /= s3;
  u32 h = u32(t % s2); t /= s2;
  u32 c = u32(t % s1); t /= s1;
  u32 a = u32(t);
  dst[idx] = src[size_t(a) * st0 + size_t(c) * st1 + size_t(h) * st2 + size_t(w) * st3];
}

__global__ void k_bin(const float* a, const float* b, float* y, size_t n, int op) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float av = a[i], bv = b[i];
  y[i] = op == 0 ? (av + bv) : op == 1 ? (av - bv) : op == 2 ? (av * bv) : (av / bv);
}

__global__ void k_unary(const float* x, float* y, size_t n, int kind, float p0, float p1) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i];
  switch (kind) {
    case 0: v = v * p0 + p1; break;
    case 1: v = expf(v); break;
    case 2: v = fabsf(v); break;
    case 3: v = v > 0.f ? 1.f : (v < 0.f ? -1.f : 0.f); break;
    case 4: v = logf(v); break;
    case 5: v = floorf(v); break;
    case 6: v = sinf(v); break;
    case 7: v = nearbyintf(v); break;
    case 8: v = v < p0 ? p0 : (v > p1 ? p1 : v); break;
    case 9: v = v >= 0.f ? v : v * p0; break;
    case 10: v = float(0.5 * double(v) * (1.0 + erf(double(v) * 0.7071067811865475244))); break;
    default: break;
  }
  y[i] = v;
}

__global__ void k_bias_act(float* y, const float* b, size_t total, u32 C, u32 HW, int has_bias, int act, float alpha) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= total) return;
  float v = y[i];
  if (has_bias) v += b[(i / HW) % C];
  if (act != int(Act::None)) v = dev_act(act, alpha, v);
  y[i] = v;
}

__global__ void k_add_c_act(float* y, const float* c, size_t n, int has_c, int act, float alpha) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = y[i] + (has_c ? c[i] : 0.f);
  if (act != int(Act::None)) v = dev_act(act, alpha, v);
  y[i] = v;
}

__global__ void k_reduce_last(const float* x, float* y, size_t rows, u32 W, int is_max) {
  size_t r = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (r >= rows) return;
  const float* row = x + r * W;
  if (is_max) {
    float v = -INFINITY;
    for (u32 w = 0; w < W; ++w) v = row[w] > v ? row[w] : v;
    y[r] = v;
  } else {
    float v = 0.f;
    for (u32 w = 0; w < W; ++w) v += row[w];
    y[r] = v;
  }
}

__global__ void k_slice(const float* x, float* y, u32 s1, u32 s2, u32 s3, u32 o0, u32 o1, u32 o2, u32 o3, u32 d1, u32 d2, u32 d3, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  size_t t = i;
  u32 i3 = u32(t % d3); t /= d3;
  u32 i2 = u32(t % d2); t /= d2;
  u32 i1 = u32(t % d1); t /= d1;
  u32 i0 = u32(t);
  y[i] = x[((size_t(i0 + o0) * s1 + i1 + o1) * s2 + i2 + o2) * s3 + i3 + o3];
}

__global__ void k_join(const float* a, const float* b, float* y, u32 sa1, u32 sa2, u32 sa3, u32 sb1, u32 sb2, u32 sb3, u32 d1, u32 d2, u32 d3, u32 axis, u32 split, size_t n) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= n) return;
  size_t t = i;
  u32 id[4];
  id[3] = u32(t % d3); t /= d3;
  id[2] = u32(t % d2); t /= d2;
  id[1] = u32(t % d1); t /= d1;
  id[0] = u32(t);
  if (id[axis] < split) {
    y[i] = a[((size_t(id[0]) * sa1 + id[1]) * sa2 + id[2]) * sa3 + id[3]];
  } else {
    id[axis] -= split;
    y[i] = b[((size_t(id[0]) * sb1 + id[1]) * sb2 + id[2]) * sb3 + id[3]];
  }
}

__global__ void k_pad_last(const float* x, float* y, size_t rows, u32 W, u32 Wo, u32 before) {
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t n = rows * Wo;
  if (i >= n) return;
  size_t r = i / Wo;
  u32 w = u32(i % Wo);
  y[i] = (w >= before && w < before + W) ? x[r * W + (w - before)] : 0.f;
}

__global__ void k_pad2d(const float* x, float* y, int C, int Hi, int Ti, int pt, int pb, int pl, int pr) {
  int Ho = Hi + pt + pb, To = Ti + pl + pr;
  size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t n = size_t(C) * Ho * To;
  if (i >= n) return;
  int xo = int(i % To); size_t t = i / To;
  int yo = int(t % Ho); int c = int(t / Ho);
  int yi = yo - pt, xi = xo - pl;
  y[i] = (yi >= 0 && yi < Hi && xi >= 0 && xi < Ti) ? x[(size_t(c) * Hi + yi) * Ti + xi] : 0.f;
}

__global__ void k_norm(const float* x, const float* ga, const float* be, float* y, u32 C, u32 H, u32 W, u32 axis, float eps) {
  __shared__ float sm[256];
  u32 q = blockIdx.x;
  u32 tid = threadIdx.x;
  u32 inner = axis == 1 ? C : W;
  float lm = 0.f;
  for (u32 k = tid; k < inner; k += blockDim.x) {
    size_t ix = axis == 1 ? (size_t(k) * H * W + q) : (size_t(q) * W + k);
    lm += x[ix];
  }
  sm[tid] = lm; __syncthreads();
  for (u32 s = blockDim.x / 2; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
  float m = sm[0] / float(inner);
  float lv = 0.f;
  for (u32 k = tid; k < inner; k += blockDim.x) {
    size_t ix = axis == 1 ? (size_t(k) * H * W + q) : (size_t(q) * W + k);
    float d = x[ix] - m;
    lv = fmaf(d, d, lv);
  }
  sm[tid] = lv; __syncthreads();
  for (u32 s = blockDim.x / 2; s > 0; s >>= 1) { if (tid < s) sm[tid] += sm[tid + s]; __syncthreads(); }
  float inv = rsqrtf(sm[0] / float(inner) + eps);
  for (u32 k = tid; k < inner; k += blockDim.x) {
    size_t ix = axis == 1 ? (size_t(k) * H * W + q) : (size_t(q) * W + k);
    u32 c = axis == 1 ? k : (q / H);
    y[ix] = fmaf((x[ix] - m) * inv, ga[c], be[c]);
  }
}

__global__ void k_conv_fwd(const float* x, const float* w, const float* b, float* y, int I, int Hi, int Ti, int O, int Ho, int To, int KH, int K, int G, int sh, int s, int d, int pt, int pl, int has_b, int act, float alpha) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(O) * Ho * To;
  if (idx >= total) return;
  int to = int(idx % To); size_t tmp = idx / To;
  int ho = int(tmp % Ho); int o = int(tmp / Ho);
  int Og = O / G, Ig = I / G, g = o / Og;
  float sum = has_b ? b[o] : 0.f;
  for (int ic = 0; ic < Ig; ++ic) {
    int ci = g * Ig + ic;
    for (int ky = 0; ky < KH; ++ky) {
      int yi = ho * sh - pt + ky;
      if (yi < 0 || yi >= Hi) continue;
      for (int kx = 0; kx < K; ++kx) {
        int xi = to * s - pl + kx * d;
        if (xi < 0 || xi >= Ti) continue;
        sum = fmaf(w[((size_t(o) * Ig + ic) * KH + ky) * K + kx], x[(size_t(ci) * Hi + yi) * Ti + xi], sum);
      }
    }
  }
  float v = sum;
  if (act != int(Act::None)) v = dev_act(act, alpha, v);
  y[idx] = v;
}

__global__ void k_conv_tr(const float* x, const float* w, const float* b, float* y, int I, int Hi, int Ti, int O, int Ho, int To, int KH, int K, int G, int sh, int s, int d, int pt, int pl, int has_b, int act, float alpha) {
  size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  size_t total = size_t(O) * Ho * To;
  if (idx >= total) return;
  int u = int(idx % To); size_t tmp = idx / To;
  int yo = int(tmp % Ho); int o = int(tmp / Ho);
  int Og = O / G, Ig = I / G, g = o / Og, og = o % Og;
  float sum = has_b ? b[o] : 0.f;
  for (int ic = 0; ic < Ig; ++ic) {
    int ci = g * Ig + ic;
    for (int ky = 0; ky < KH; ++ky) {
      int ny = yo + pt - ky;
      if (ny < 0 || (ny % sh) != 0) continue;
      int yi = ny / sh;
      if (yi >= Hi) continue;
      for (int kx = 0; kx < K; ++kx) {
        int nx = u + pl - kx * d;
        if (nx < 0 || (nx % s) != 0) continue;
        int ti = nx / s;
        if (ti >= Ti) continue;
        sum = fmaf(w[((size_t(ci) * Og + og) * KH + ky) * K + kx], x[(size_t(ci) * Hi + yi) * Ti + ti], sum);
      }
    }
  }
  float v = sum;
  if (act != int(Act::None)) v = dev_act(act, alpha, v);
  y[idx] = v;
}

__global__ void k_gru_bidir(const float* gi_all, const float* R_all, const float* B_all, float* out, int T, int Hh) {
  int d = blockIdx.x;
  extern __shared__ float sh[];
  float* h = sh;
  const float* gi_d = gi_all + size_t(d) * T * 3 * Hh;
  const float* R = R_all + size_t(d) * 3 * Hh * Hh;
  const float* B = B_all + size_t(d) * 6 * Hh;
  for (int c = threadIdx.x; c < Hh; c += blockDim.x) h[c] = 0.f;
  __syncthreads();
  for (int st = 0; st < T; ++st) {
    int t = d ? (T - 1 - st) : st;
    const float* gi = gi_d + size_t(t) * 3 * Hh;
    float* y = out + (size_t(t) * 2 + d) * Hh;
    for (int c = threadIdx.x; c < Hh; c += blockDim.x) {
      float sz = 0.f, sr = 0.f, sn = 0.f;
      const float* Rz = R + size_t(c) * Hh;
      const float* Rr = R + size_t(Hh + c) * Hh;
      const float* Rn = R + size_t(2 * Hh + c) * Hh;
      for (int j = 0; j < Hh; ++j) {
        float hj = h[j];
        sz = fmaf(Rz[j], hj, sz);
        sr = fmaf(Rr[j], hj, sr);
        sn = fmaf(Rn[j], hj, sn);
      }
      float gz = gi[c] + B[c] + sz + B[3 * Hh + c];
      float gr = gi[Hh + c] + B[Hh + c] + sr + B[4 * Hh + c];
      float gn = gi[2 * Hh + c] + B[2 * Hh + c];
      float gh_n = sn + B[5 * Hh + c];
      float z = 1.f / (1.f + expf(-gz));
      float rr = 1.f / (1.f + expf(-gr));
      float nn = tanhf(gn + rr * gh_n);
      y[c] = (1.f - z) * nn + z * h[c];
    }
    __syncthreads();
    for (int c = threadIdx.x; c < Hh; c += blockDim.x) h[c] = y[c];
    __syncthreads();
  }
}

inline unsigned grid_for(size_t n, unsigned bs = 256) { return unsigned((n + bs - 1) / bs); }

class Engine {
 public:
  std::string name;
  int n_layers = 0;
  double build_ms = 0;
  size_t out_elems = 0;
  bool profile = false;
  std::map<std::string, std::pair<int, double>> prof;
  std::vector<std::pair<double, std::string>> slow_nodes;
  bool graph_ok() const { return graph_ready_; }
  bool graph_err() const { return graph_failed_; }

  Engine(Context& cx, const Graph& g, const Options& o, const std::string& nm) : name(nm), cx_(cx), g_(g), fp16_(o.fp16), exhaustive_(o.exhaustive) {
    const double t0 = wall_ms();
    n_layers = int(g_.nodes.size());
    in_bufs_.resize(g_.inputs.size());
    in_ext_.assign(g_.inputs.size(), nullptr);
    for (size_t i = 0; i < g_.inputs.size(); ++i) {
      const auto& in = g_.inputs[i];
      const size_t n = in.n();
      in_bufs_[i].alloc(n);
      if (in.owned || in.fixed) {
        hip_chk(hipMemcpyAsync(in_bufs_[i].ptr, g_.cdata.data() + in.offset, n * sizeof(float), hipMemcpyHostToDevice, cx_.stream), "upload const");
      } else {
        rt_inputs_.push_back(int(i));
      }
    }
    node_bufs_.resize(g_.nodes.size());
    for (size_t i = 0; i < g_.nodes.size(); ++i) {
      const auto& nd = g_.nodes[i];
      const size_t n = size_t(nd.osz[0]) * nd.osz[1] * nd.osz[2] * nd.osz[3];
      node_bufs_[i].alloc(n);
      if (nd.op == Op::Conv && (!nd.transposed || (nd.pad_t == nd.pad_b && nd.pad_l == nd.pad_r))) {
        prepare_miopen(i, nd);
      }
    }
    if (fp16_) {
      size_t max_in = 0, max_out = 0;
      for (size_t i = 0; i < g_.nodes.size(); ++i) {
        const auto& nd = g_.nodes[i];
        if (nd.op == Op::Conv || nd.op == Op::Gemm) {
          size_t e0 = nd.in[0].n();
          if (nd.op == Op::Conv) {
            auto itc = conv_plans_.find(i);
            if (itc != conv_plans_.end() && itc->second.asym_pad) e0 = std::max(e0, itc->second.pad_buf.elems);
          }
          max_in = std::max(max_in, e0);
          max_in = std::max(max_in, size_t(nd.in[1].n()));
          max_out = std::max(max_out, node_bufs_[i].elems);
        }
      }
      if (max_in) { ensure_hscratch(0, max_in); ensure_hscratch(1, max_in); }
      if (max_out) ensure_hscratch(2, max_out);
    }
    const int out_node = g_.outs.at(0).node;
    out_elems = node_bufs_[size_t(out_node)].elems;
    out_host_.assign(out_elems, 0.f);
    cx_.sync();
    build_ms = wall_ms() - t0;
  }

  ~Engine() {
    if (graph_exec_) (void)hipGraphExecDestroy(graph_exec_);
    if (graph_) (void)hipGraphDestroy(graph_);
    for (auto& kv : conv_plans_) {
      miopenDestroyTensorDescriptor(kv.second.xd);
      miopenDestroyTensorDescriptor(kv.second.yd);
      miopenDestroyTensorDescriptor(kv.second.wd);
      miopenDestroyConvolutionDescriptor(kv.second.cd);
    }
  }

  void upload(int rt_idx, const float* host) {
    const int i = rt_inputs_.at(size_t(rt_idx));
    float* p = in_ext_[size_t(i)] ? in_ext_[size_t(i)] : in_bufs_[size_t(i)].ptr;
    hip_chk(hipMemcpyAsync(p, host, in_bufs_[size_t(i)].elems * sizeof(float), hipMemcpyHostToDevice, cx_.stream), "upload");
  }
  void download() {
    const int out_node = g_.outs.at(0).node;
    hip_chk(hipMemcpyAsync(out_host_.data(), node_bufs_[size_t(out_node)].ptr, out_elems * sizeof(float), hipMemcpyDeviceToHost, cx_.stream), "download");
  }
  void download(size_t offset, size_t count) {
    const int out_node = g_.outs.at(0).node;
    hip_chk(hipMemcpyAsync(out_host_.data() + offset, node_bufs_[size_t(out_node)].ptr + offset, count * sizeof(float), hipMemcpyDeviceToHost, cx_.stream), "download slice");
  }
  void* out_dev() { return node_bufs_[size_t(g_.outs.at(0).node)].ptr; }
  void bind_input(int rt_idx, void* dev_ptr) {
    const int i = rt_inputs_.at(size_t(rt_idx));
    in_ext_[size_t(i)] = static_cast<float*>(dev_ptr);
  }
  void feedback(int rt_idx, size_t out_offset, size_t count) {
    const int i = rt_inputs_.at(size_t(rt_idx));
    float* dst = in_ext_[size_t(i)] ? in_ext_[size_t(i)] : in_bufs_[size_t(i)].ptr;
    const int out_node = g_.outs.at(0).node;
    hip_chk(hipMemcpyAsync(dst, node_bufs_[size_t(out_node)].ptr + out_offset, count * sizeof(float), hipMemcpyDeviceToDevice, cx_.stream), "feedback");
  }
  void zero_input(int rt_idx) {
    const int i = rt_inputs_.at(size_t(rt_idx));
    float* dst = in_ext_[size_t(i)] ? in_ext_[size_t(i)] : in_bufs_[size_t(i)].ptr;
    hip_chk(hipMemsetAsync(dst, 0, in_bufs_[size_t(i)].elems * sizeof(float), cx_.stream), "zero_input");
  }
  const float* out_host() const { return out_host_.data(); }
  float* out_host() { return out_host_.data(); }

  const char* op_tag(size_t i, const Node& nd) const {
    if (nd.op == Op::Conv) {
      if (conv_plans_.count(i)) return nd.transposed ? "conv_tr(miopen)" : "conv(miopen)";
      return nd.transposed ? "conv_tr(hip)" : "conv(hip)";
    }
    switch (nd.op) {
      case Op::Gemm: return "gemm";
      case Op::Norm: return "norm";
      case Op::Gru: return "gru";
      case Op::Add: case Op::Sub: case Op::Mul: case Op::Div: return "bin";
      case Op::Slice: case Op::Join: case Op::Pad: return "mem";
      case Op::ReduceMax: case Op::ReduceSum: return "reduce";
      default: return "unary";
    }
  }
  void enqueue() {
    if (!profile) {
      if (graph_ready_) {
        hip_chk(hipGraphLaunch(graph_exec_, cx_.stream), "hipGraphLaunch");
        return;
      }
      if (warmed_ && !graph_failed_) {
        hipError_t e1 = hipStreamBeginCapture(cx_.stream, hipStreamCaptureModeRelaxed);
        if (e1 == hipSuccess) {
          for (size_t i = 0; i < g_.nodes.size(); ++i) run_node(i, g_.nodes[i]);
          hipError_t e2 = hipStreamEndCapture(cx_.stream, &graph_);
          if (e2 == hipSuccess && graph_) {
            hipError_t e3 = hipGraphInstantiate(&graph_exec_, graph_, nullptr, nullptr, 0);
            if (e3 == hipSuccess && graph_exec_) {
              graph_ready_ = true;
              hip_chk(hipGraphLaunch(graph_exec_, cx_.stream), "hipGraphLaunch");
              return;
            }
          }
          if (graph_exec_) { (void)hipGraphExecDestroy(graph_exec_); graph_exec_ = nullptr; }
          if (graph_) { (void)hipGraphDestroy(graph_); graph_ = nullptr; }
        }
        graph_failed_ = true;
        for (size_t i = 0; i < g_.nodes.size(); ++i) run_node(i, g_.nodes[i]);
        return;
      }
      for (size_t i = 0; i < g_.nodes.size(); ++i) run_node(i, g_.nodes[i]);
      warmed_ = true;
      return;
    }
    prof.clear();
    slow_nodes.clear();
    for (size_t i = 0; i < g_.nodes.size(); ++i) {
      cx_.sync();
      const double t0 = wall_ms();
      run_node(i, g_.nodes[i]);
      cx_.sync();
      const double dt = wall_ms() - t0;
      const auto& nd = g_.nodes[i];
      const char* tag = op_tag(i, nd);
      auto& e = prof[tag];
      e.first += 1;
      e.second += dt;
      if (nd.op == Op::Conv) {
        char buf[160];
        auto itc = conv_plans_.find(i);
        int al = itc == conv_plans_.end() ? -1 : (itc->second.is_tr ? int(itc->second.bwd_algo) : int(itc->second.algo));
        std::snprintf(buf, sizeof buf, "%s I=%u O=%u T=%u->%u k=%ux%u s=%u d=%u g=%u algo=%d", tag, nd.in[0].sz[1], nd.osz[1], nd.in[0].sz[3], nd.osz[3], nd.in[1].sz[2], nd.in[1].sz[3], nd.stride, nd.dil, nd.groups, al);
        slow_nodes.push_back({dt, buf});
      } else if (nd.op == Op::Gemm || nd.op == Op::Gru) {
        char buf[120];
        std::snprintf(buf, sizeof buf, "%s out=%ux%ux%ux%u", tag, nd.osz[0], nd.osz[1], nd.osz[2], nd.osz[3]);
        slow_nodes.push_back({dt, buf});
      }
    }
  }

 private:
  struct ConvPlan {
    miopenTensorDescriptor_t xd = nullptr, yd = nullptr, wd = nullptr;
    miopenConvolutionDescriptor_t cd = nullptr;
    miopenConvFwdAlgorithm_t algo = miopenConvolutionFwdAlgoDirect;
    miopenConvBwdDataAlgorithm_t bwd_algo = miopenConvolutionBwdDataAlgoDirect;
    bool is_tr = false;
    bool asym_pad = false;
    DevBuf pad_buf;
    size_t ws_bytes = 0;
    bool ready = false;
  };

  Context& cx_;
  const Graph& g_;
  std::vector<int> rt_inputs_;
  std::vector<DevBuf> in_bufs_;
  std::vector<float*> in_ext_;
  std::vector<DevBuf> node_bufs_;
  std::vector<DevBuf> scratch_;
  std::vector<float> out_host_;
  std::map<size_t, ConvPlan> conv_plans_;
  DevBuf ws_;
  hipGraph_t graph_ = nullptr;
  hipGraphExec_t graph_exec_ = nullptr;
  bool fp16_ = false;
  bool exhaustive_ = false;
  std::vector<HalfBuf> h_scratch_;
  std::map<int, HalfBuf> const_half_;
  bool warmed_ = false, graph_ready_ = false, graph_failed_ = false;

  float* raw_ptr(const X& x) { return x.node < 0 ? (in_ext_[x.index] ? in_ext_[x.index] : in_bufs_[x.index].ptr) : node_bufs_[size_t(x.node)].ptr; }

  __half* ensure_hscratch(size_t slot, size_t n) {
    while (h_scratch_.size() <= slot) h_scratch_.emplace_back();
    if (h_scratch_[slot].elems < n) h_scratch_[slot].alloc(n);
    return h_scratch_[slot].ptr;
  }
  const __half* to_half(const X& x, const float* f32p, size_t slot) {
    const size_t n = x.n();
    if (x.node < 0 && !x.has_st && (g_.inputs[x.index].owned || g_.inputs[x.index].fixed)) {
      auto it = const_half_.find(x.index);
      if (it == const_half_.end()) {
        HalfBuf hb;
        hb.alloc(n);
        hipLaunchKernelGGL(k_f32_to_f16, grid_for(n), 256, 0, cx_.stream, f32p, hb.ptr, n);
        it = const_half_.emplace(x.index, std::move(hb)).first;
      }
      return it->second.ptr;
    }
    __half* hp = ensure_hscratch(slot, n);
    hipLaunchKernelGGL(k_f32_to_f16, grid_for(n), 256, 0, cx_.stream, f32p, hp, n);
    return hp;
  }
  float* ensure_scratch(size_t slot, size_t n) {
    while (scratch_.size() <= slot) scratch_.emplace_back();
    if (scratch_[slot].elems < n) scratch_[slot].alloc(n);
    return scratch_[slot].ptr;
  }

  const float* dense(const X& x, size_t slot) {
    const float* p = raw_ptr(x);
    if (!x.has_st) return p;
    const size_t n = x.n();
    float* dst = ensure_scratch(slot, n);
    hipLaunchKernelGGL(k_dense, grid_for(n), 256, 0, cx_.stream, p, dst, x.sz[0], x.sz[1], x.sz[2], x.sz[3], x.st[0], x.st[1], x.st[2], x.st[3], n);
    return dst;
  }

  void prepare_miopen(size_t idx, const Node& nd) {
    if (nd.in[0].sz[0] != 1) return;
    const int I = int(nd.in[0].sz[1]), Hi = int(nd.in[0].sz[2]), Ti = int(nd.in[0].sz[3]);
    const int O = int(nd.osz[1]), Ho = int(nd.osz[2]), To = int(nd.osz[3]);
    const int KH = int(nd.in[1].sz[2]), K = int(nd.in[1].sz[3]), G = int(nd.groups);
    const int sh = int(nd.stride_h), s = int(nd.stride), d = int(nd.dil), pt = int(nd.pad_t), pl = int(nd.pad_l);
    if (nd.transposed) {
      const int exp_h = (Hi - 1) * sh - 2 * pt + (KH - 1) + 1;
      const int exp_w = (Ti - 1) * s - 2 * pl + (K - 1) * d + 1;
      if (Ho != exp_h || To != exp_w) return;
    }
    const int pb = int(nd.pad_b), pr = int(nd.pad_r);
    ConvPlan cp;
    cp.is_tr = nd.transposed;
    cp.asym_pad = !nd.transposed && (pt != pb || pl != pr);
    const int xH = cp.asym_pad ? (Hi + pt + pb) : Hi;
    const int xW = cp.asym_pad ? (Ti + pl + pr) : Ti;
    const int c_pt = cp.asym_pad ? 0 : pt;
    const int c_pl = cp.asym_pad ? 0 : pl;
    if (cp.asym_pad) cp.pad_buf.alloc(size_t(I) * xH * xW);
    mio_chk(miopenCreateTensorDescriptor(&cp.xd), "xd");
    mio_chk(miopenCreateTensorDescriptor(&cp.yd), "yd");
    mio_chk(miopenCreateTensorDescriptor(&cp.wd), "wd");
    mio_chk(miopenCreateConvolutionDescriptor(&cp.cd), "cd");
    const miopenDataType_t dt = fp16_ ? miopenHalf : miopenFloat;
    mio_chk(miopenSet4dTensorDescriptor(cp.xd, dt, 1, I, xH, xW), "set xd");
    mio_chk(miopenSet4dTensorDescriptor(cp.yd, dt, 1, O, Ho, To), "set yd");
    mio_chk(miopenInitConvolutionDescriptor(cp.cd, miopenConvolution, c_pt, c_pl, sh, s, 1, d), "init cd");
    mio_chk(miopenSetConvolutionGroupCount(cp.cd, G), "set group");
    size_t wsb = 0;
    if (!cp.is_tr) {
      mio_chk(miopenSet4dTensorDescriptor(cp.wd, dt, O, I / G, KH, K), "set wd");
      mio_chk(miopenConvolutionForwardGetWorkSpaceSize(cx_.mio, cp.wd, cp.xd, cp.cd, cp.yd, &wsb), "ws size");
    } else {
      mio_chk(miopenSet4dTensorDescriptor(cp.wd, dt, I, O / G, KH, K), "set wd tr");
      mio_chk(miopenConvolutionBackwardDataGetWorkSpaceSize(cx_.mio, cp.xd, cp.wd, cp.cd, cp.yd, &wsb), "ws size tr");
    }
    const size_t min_ws = size_t(64) * 1024 * 1024;
    const size_t need = std::max<size_t>(wsb, min_ws);
    if (ws_.elems * sizeof(float) < need) ws_.alloc((need + 3) / 4);
    cp.ws_bytes = wsb;
    conv_plans_.emplace(idx, std::move(cp));
  }

  void run_node(size_t i, const Node& nd) {
    float* out = node_bufs_[i].ptr;
    const size_t N = node_bufs_[i].elems;
    if (N == 0) return;
    const float* a = dense(nd.in[0], 0);
    switch (nd.op) {
      case Op::Conv: {
        const float* w = dense(nd.in[1], 1);
        const float* b = nd.nin == 3 ? dense(nd.in[2], 2) : nullptr;
        const int I = int(nd.in[0].sz[1]), Hi = int(nd.in[0].sz[2]), Ti = int(nd.in[0].sz[3]);
        const int O = int(nd.osz[1]), Ho = int(nd.osz[2]), To = int(nd.osz[3]);
        const int KH = int(nd.in[1].sz[2]), K = int(nd.in[1].sz[3]), G = int(nd.groups);
        auto it = conv_plans_.find(i);
        if (it != conv_plans_.end()) {
          ConvPlan& cp = it->second;
          const float* x_in = a;
          if (cp.asym_pad) {
            const size_t pn = cp.pad_buf.elems;
            hipLaunchKernelGGL(k_pad2d, grid_for(pn), 256, 0, cx_.stream, a, cp.pad_buf.ptr, I, Hi, Ti, int(nd.pad_t), int(nd.pad_b), int(nd.pad_l), int(nd.pad_r));
            x_in = cp.pad_buf.ptr;
          }
          const size_t wsb_use = ws_.elems * sizeof(float);
          if (fp16_) {
            const size_t x_elems = cp.asym_pad ? cp.pad_buf.elems : nd.in[0].n();
            __half* xh = ensure_hscratch(0, x_elems);
            hipLaunchKernelGGL(k_f32_to_f16, grid_for(x_elems), 256, 0, cx_.stream, x_in, xh, x_elems);
            const __half* wh = to_half(nd.in[1], w, 1);
            __half* yh = ensure_hscratch(2, N);
            if (!cp.ready) {
              int ret = 0;
              miopenConvAlgoPerf_t perf[8]{};
              if (!cp.is_tr) {
                mio_chk(miopenFindConvolutionForwardAlgorithm(cx_.mio, cp.xd, xh, cp.wd, wh, cp.cd, cp.yd, yh, 8, &ret, perf, ws_.ptr, wsb_use, exhaustive_), "find conv h");
                if (ret < 1) throw std::runtime_error("MIOpen: no fp16 conv fwd algorithm found");
                cp.algo = perf[0].fwd_algo;
              } else {
                mio_chk(miopenFindConvolutionBackwardDataAlgorithm(cx_.mio, cp.xd, xh, cp.wd, wh, cp.cd, cp.yd, yh, 8, &ret, perf, ws_.ptr, wsb_use, exhaustive_), "find conv tr h");
                if (ret < 1) throw std::runtime_error("MIOpen: no fp16 conv bwd_data algorithm found");
                cp.bwd_algo = perf[0].bwd_data_algo;
              }
              cp.ready = true;
            }
            const float alpha = 1.f, beta = 0.f;
            if (!cp.is_tr) {
              mio_chk(miopenConvolutionForward(cx_.mio, &alpha, cp.xd, xh, cp.wd, wh, cp.cd, cp.algo, &beta, cp.yd, yh, ws_.ptr, wsb_use), "conv fwd h");
            } else {
              mio_chk(miopenConvolutionBackwardData(cx_.mio, &alpha, cp.xd, xh, cp.wd, wh, cp.cd, cp.bwd_algo, &beta, cp.yd, yh, ws_.ptr, wsb_use), "conv tr h");
            }
            hipLaunchKernelGGL(k_f16_to_f32_bias_act, grid_for(N), 256, 0, cx_.stream, yh, out, b, N, u32(O), u32(Ho * To), b != nullptr, int(nd.act), nd.alpha);
          } else {
            if (!cp.ready) {
              int ret = 0;
              miopenConvAlgoPerf_t perf[8]{};
              if (!cp.is_tr) {
                mio_chk(miopenFindConvolutionForwardAlgorithm(cx_.mio, cp.xd, x_in, cp.wd, w, cp.cd, cp.yd, out, 8, &ret, perf, ws_.ptr, wsb_use, exhaustive_), "find conv");
                if (ret < 1) throw std::runtime_error("MIOpen: no conv fwd algorithm found");
                cp.algo = perf[0].fwd_algo;
              } else {
                mio_chk(miopenFindConvolutionBackwardDataAlgorithm(cx_.mio, cp.xd, x_in, cp.wd, w, cp.cd, cp.yd, out, 8, &ret, perf, ws_.ptr, wsb_use, exhaustive_), "find conv tr");
                if (ret < 1) throw std::runtime_error("MIOpen: no conv bwd_data algorithm found");
                cp.bwd_algo = perf[0].bwd_data_algo;
              }
              cp.ready = true;
            }
            const float alpha = 1.f, beta = 0.f;
            if (!cp.is_tr) {
              mio_chk(miopenConvolutionForward(cx_.mio, &alpha, cp.xd, x_in, cp.wd, w, cp.cd, cp.algo, &beta, cp.yd, out, ws_.ptr, wsb_use), "conv fwd");
            } else {
              mio_chk(miopenConvolutionBackwardData(cx_.mio, &alpha, cp.xd, x_in, cp.wd, w, cp.cd, cp.bwd_algo, &beta, cp.yd, out, ws_.ptr, wsb_use), "conv tr");
            }
            if (b || nd.act != Act::None) {
              hipLaunchKernelGGL(k_bias_act, grid_for(N), 256, 0, cx_.stream, out, b, N, u32(O), u32(Ho * To), b != nullptr, int(nd.act), nd.alpha);
            }
          }
        } else if (!nd.transposed) {
          hipLaunchKernelGGL(k_conv_fwd, grid_for(N), 256, 0, cx_.stream, a, w, b, out, I, Hi, Ti, O, Ho, To, KH, K, G, int(nd.stride_h), int(nd.stride), int(nd.dil), int(nd.pad_t), int(nd.pad_l), b != nullptr, int(nd.act), nd.alpha);
        } else {
          hipLaunchKernelGGL(k_conv_tr, grid_for(N), 256, 0, cx_.stream, a, w, b, out, I, Hi, Ti, O, Ho, To, KH, K, G, int(nd.stride_h), int(nd.stride), int(nd.dil), int(nd.pad_t), int(nd.pad_l), b != nullptr, int(nd.act), nd.alpha);
        }
        break;
      }
      case Op::Add: case Op::Sub: case Op::Mul: case Op::Div: {
        const float* b = dense(nd.in[1], 1);
        int code = nd.op == Op::Add ? 0 : nd.op == Op::Sub ? 1 : nd.op == Op::Mul ? 2 : 3;
        hipLaunchKernelGGL(k_bin, grid_for(N), 256, 0, cx_.stream, a, b, out, N, code);
        break;
      }
      case Op::Scale: case Op::Exp: case Op::Abs: case Op::Sign: case Op::Log: case Op::Floor: case Op::Sin: case Op::Round: case Op::Clip: case Op::LRelu: case Op::Gelu: {
        int kind = 0; float p0 = 0.f, p1 = 0.f;
        switch (nd.op) {
          case Op::Scale: kind = 0; p0 = nd.s; p1 = nd.bias; break;
          case Op::Exp: kind = 1; break;
          case Op::Abs: kind = 2; break;
          case Op::Sign: kind = 3; break;
          case Op::Log: kind = 4; break;
          case Op::Floor: kind = 5; break;
          case Op::Sin: kind = 6; break;
          case Op::Round: kind = 7; break;
          case Op::Clip: kind = 8; p0 = nd.s; p1 = nd.bias; break;
          case Op::LRelu: kind = 9; p0 = nd.alpha; break;
          case Op::Gelu: kind = 10; break;
          default: break;
        }
        hipLaunchKernelGGL(k_unary, grid_for(N), 256, 0, cx_.stream, a, out, N, kind, p0, p1);
        break;
      }
      case Op::Gemm: {
        const float* b = dense(nd.in[1], 1);
        const float* c = nd.nin == 3 ? dense(nd.in[2], 2) : nullptr;
        const int B = int(nd.osz[0] * nd.osz[1]), M = int(nd.osz[2]), Nn = int(nd.osz[3]);
        const int ar = int(nd.in[0].sz[2]), ac = int(nd.in[0].sz[3]), br = int(nd.in[1].sz[2]), bc = int(nd.in[1].sz[3]);
        const int Kk = nd.ta ? ar : ac;
        const rocblas_operation tb = nd.tb ? rocblas_operation_transpose : rocblas_operation_none;
        const rocblas_operation ta = nd.ta ? rocblas_operation_transpose : rocblas_operation_none;
        const float alpha = nd.alpha, beta = 0.f;
        if (fp16_) {
          const __half* bh = to_half(nd.in[1], b, 1);
          const __half* ah = to_half(nd.in[0], a, 0);
          __half* yh = ensure_hscratch(2, N);
          blas_chk(rocblas_gemm_strided_batched_ex(cx_.blas, tb, ta, Nn, M, Kk, &alpha, bh, rocblas_datatype_f16_r, bc, rocblas_stride(br) * bc, ah, rocblas_datatype_f16_r, ac, rocblas_stride(ar) * ac, &beta, yh, rocblas_datatype_f16_r, Nn, rocblas_stride(M) * Nn, yh, rocblas_datatype_f16_r, Nn, rocblas_stride(M) * Nn, B, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0), "gemm_ex f16");
          hipLaunchKernelGGL(k_f16_to_f32_add_act, grid_for(N), 256, 0, cx_.stream, yh, out, c, N, c != nullptr, int(nd.act), 0.f);
        } else {
          blas_chk(rocblas_sgemm_strided_batched(cx_.blas, tb, ta, Nn, M, Kk, &alpha, b, bc, rocblas_stride(br) * bc, a, ac, rocblas_stride(ar) * ac, &beta, out, Nn, rocblas_stride(M) * Nn, B), "sgemm_strided_batched");
          if (c || nd.act != Act::None) {
            hipLaunchKernelGGL(k_add_c_act, grid_for(N), 256, 0, cx_.stream, out, c, N, c != nullptr, int(nd.act), 0.f);
          }
        }
        break;
      }
      case Op::ReduceMax: case Op::ReduceSum: {
        const u32 W = nd.in[0].sz[3];
        hipLaunchKernelGGL(k_reduce_last, grid_for(N), 256, 0, cx_.stream, a, out, N, W, nd.op == Op::ReduceMax ? 1 : 0);
        break;
      }
      case Op::Slice: {
        const u32* s = nd.in[0].sz;
        u32 off[4] = {0, 0, 0, 0};
        off[nd.axis] = nd.offset;
        hipLaunchKernelGGL(k_slice, grid_for(N), 256, 0, cx_.stream, a, out, s[1], s[2], s[3], off[0], off[1], off[2], off[3], nd.osz[1], nd.osz[2], nd.osz[3], N);
        break;
      }
      case Op::Join: {
        const float* b = dense(nd.in[1], 1);
        const u32* sa = nd.in[0].sz;
        const u32* sb = nd.in[1].sz;
        hipLaunchKernelGGL(k_join, grid_for(N), 256, 0, cx_.stream, a, b, out, sa[1], sa[2], sa[3], sb[1], sb[2], sb[3], nd.osz[1], nd.osz[2], nd.osz[3], nd.axis, sa[nd.axis], N);
        break;
      }
      case Op::Pad: {
        const u32 W = nd.in[0].sz[3], Wo = nd.osz[3];
        hipLaunchKernelGGL(k_pad_last, grid_for(N), 256, 0, cx_.stream, a, out, N / Wo, W, Wo, nd.before);
        break;
      }
      case Op::Norm: {
        const float* ga = dense(nd.in[1], 1);
        const float* be = dense(nd.in[2], 2);
        const u32 C = nd.osz[1], H = nd.osz[2], W = nd.osz[3];
        const u32 outer = nd.axis == 1 ? (H * W) : (C * H);
        hipLaunchKernelGGL(k_norm, outer, 256, 0, cx_.stream, a, ga, be, out, C, H, W, nd.axis, nd.eps);
        break;
      }
      case Op::Gru: {
        const float* w = dense(nd.in[1], 1);
        const float* r = dense(nd.in[2], 2);
        const float* b = dense(nd.in[3], 3);
        const int T = int(nd.in[0].sz[1]), I = int(nd.in[0].sz[3]), Hh = int(nd.osz[3]);
        float* gi_all = ensure_scratch(4, size_t(2) * T * 3 * Hh);
        const float alpha = 1.f, beta = 0.f;
        blas_chk(rocblas_sgemm_strided_batched(cx_.blas, rocblas_operation_transpose, rocblas_operation_none, 3 * Hh, T, I, &alpha, w, I, rocblas_stride(3 * Hh) * I, a, I, 0, &beta, gi_all, 3 * Hh, rocblas_stride(T) * 3 * Hh, 2), "gru sgemm");
        const unsigned th = unsigned(std::min(256, std::max(32, ((Hh + 31) / 32) * 32)));
        hipLaunchKernelGGL(k_gru_bidir, 2, th, size_t(Hh) * sizeof(float), cx_.stream, gi_all, r, b, out, T, Hh);
        break;
      }
    }
  }
};

}  // namespace rvcn::rocm
