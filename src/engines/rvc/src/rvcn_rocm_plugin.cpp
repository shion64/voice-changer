// rvc-native: ROCm window backend plugin (librvcn_rocm.so), loaded at run time by rvcn_stream.cpp.
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <mutex>
#include "rvcn/backend_iface.h"
#include "rvcn/rocm/rocm_single.hpp"
#include "rvcn/rvcn.h"

namespace {
using namespace rvcn;

struct Gpu {
  std::mutex m;
  ThreadPool pool{1};
  rocm::Context cx;
  explicit Gpu(int device) : cx(device) {}
};

std::mutex g_table_mutex;
std::map<int, std::weak_ptr<Gpu>> g_gpus;

std::shared_ptr<Gpu> gpu_for(int device) {
  std::lock_guard<std::mutex> lock(g_table_mutex);
  std::shared_ptr<Gpu> g = g_gpus[device].lock();
  if (!g) {
    g = std::make_shared<Gpu>(device);
    g_gpus[device] = g;
  } else if (device >= 0) {
    rocm::hip_chk(hipSetDevice(device), "hipSetDevice");
  }
  return g;
}

struct RocmBackend {
  std::shared_ptr<Gpu> gpu;
  std::unique_ptr<dml::DmlSinglePipeline> sp;
  std::unique_ptr<rocm::RocmSingle> be;
  ~RocmBackend() {
    if (gpu) {
      std::lock_guard<std::mutex> lock(gpu->m);
      be.reset();
      sp.reset();
    }
    gpu.reset();
  }
};

template <class F>
int guarded(int code, char* err, size_t errn, F&& f) noexcept {
  try {
    return f();
  } catch (const std::bad_alloc&) {
    std::snprintf(err, errn, "out of memory");
  } catch (const std::exception& e) {
    std::snprintf(err, errn, "%s", e.what());
  } catch (...) {
    std::snprintf(err, errn, "unknown exception");
  }
  return code;
}

int r_process(void* self, const float* window, float* out, double* times, char* err, size_t errn) {
  auto* b = static_cast<RocmBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    std::lock_guard<std::mutex> lock(b->gpu->m);
    b->sp->process_window(*b->be, window, out);
    times[0] = b->be->ms_h;
    times[1] = b->be->ms_a;
    times[2] = b->be->ms_c;
    times[3] = b->sp->index_mode ? b->sp->ms_index : 0;
    return int(RVCN_OK);
  });
}
int r_reset(void* self, char* err, size_t errn) {
  auto* b = static_cast<RocmBackend*>(self);
  return guarded(RVCN_ERR_RUNTIME, err, errn, [&] {
    std::lock_guard<std::mutex> lock(b->gpu->m);
    b->be->reset_state();
    return int(RVCN_OK);
  });
}
int r_set_pitch(void* self, float st) {
  static_cast<RocmBackend*>(self)->sp->opt.pitch = st;
  return RVCN_OK;
}
int r_set_speaker(void* self, int32_t sid, char* err, size_t errn) {
  auto* b = static_cast<RocmBackend*>(self);
  if (sid == b->sp->opt.speaker) return RVCN_OK;
  std::snprintf(err, errn, "rocm backend: the speaker is part of the compiled graph; create a new stream to change it");
  return RVCN_ERR_UNSUPPORTED;
}
int r_set_index(void* self, float ratio, float protect) {
  auto* b = static_cast<RocmBackend*>(self);
  b->sp->mixer.ratio = ratio;
  b->sp->mixer.protect = protect;
  return RVCN_OK;
}
void r_destroy(void* self) {
  try { delete static_cast<RocmBackend*>(self); } catch (...) {}
}
}  // namespace

extern "C" {

__attribute__((visibility("default"))) int rvcn_rocm_iface_version(void) { return RVCN_BACKEND_IFACE_VERSION; }

__attribute__((visibility("default"))) int rvcn_rocm_create(const rvcn_backend_params* p, rvcn_backend_instance* out, char* err, size_t errn) {
  if (!p || !out || p->struct_size != sizeof(rvcn_backend_params)) {
    std::snprintf(err, errn, "rvcn_rocm_create: interface mismatch");
    return RVCN_ERR_ARG;
  }
  return guarded(RVCN_ERR_LOAD, err, errn, [&] {
    const double t0 = rocm::wall_ms();
    auto b = std::make_unique<RocmBackend>();
    PipelineOptions po;
    po.window_samples = p->window_samples;
    po.block_samples = p->block_samples;
    po.skip_head = p->skip_head_frames;
    po.f0_mode = p->f0_mode == RVCN_F0_FULL ? F0Mode::Full : F0Mode::Rolling;
    po.speaker = p->speaker;
    po.pitch = p->pitch_semitones;
    if (p->seed) po.seed = p->seed;
    b->gpu = gpu_for(p->device);
    std::lock_guard<std::mutex> lock(b->gpu->m);
    const bool with_index = p->index_path && *p->index_path;
    std::shared_ptr<FeatureIndex> index;
    if (with_index) index = std::make_shared<FeatureIndex>(p->index_path);
    b->sp = std::make_unique<dml::DmlSinglePipeline>(p->synth_path, p->hubert_path, p->rmvpe_path ? p->rmvpe_path : "", po, b->gpu->pool, false, true, true, nullptr);
    dml::DmlSinglePipeline& sp = *b->sp;
    if (po.speaker < 0 || po.speaker >= sp.n_speakers) throw std::runtime_error("speaker id out of range for this model");
    if (with_index) {
      out->index_loaded = 1;
      out->index_vectors = int64_t(index->ntotal);
      out->index_lists = int64_t(index->nlist);
      out->index_bytes = int64_t(index->memory_bytes());
      out->index_load_ms = index->load_ms;
      sp.set_index(std::move(index));
      sp.mixer.ratio = p->index_ratio;
      sp.mixer.protect = p->protect;
      out->index_queries = sp.mixer.queries();
    }
    out->set_index = r_set_index;
    rocm::Options o;
    o.fp16 = (p->precision == RVCN_PRECISION_FP16);
    b->be = std::make_unique<rocm::RocmSingle>(b->gpu->cx, sp, o, with_index);
    {
      // warmup: MIOpen find + HIP graph capture before real audio starts
      std::vector<float> win(size_t(po.window_samples), 0.f), tmp(size_t(sp.out_samples));
      for (int i = 0; i < 3; ++i) sp.process_window(*b->be, win.data(), tmp.data());
      b->be->reset_state();
      sp.reseed();
    }
    // NOTE: do not call sp.release_graph(); rocm::Engine holds references to sp graphs.
    out->sample_rate = sp.sr;
    out->out_samples = sp.out_samples;
    out->frames = sp.T;
    out->has_f0 = sp.has_f0 ? 1 : 0;
    out->n_speakers = sp.n_speakers;
    out->samples_per_frame = sp.sr / 100;
    out->speaker_needs_rebuild = 1;
    out->build_ms = rocm::wall_ms() - t0;
    std::snprintf(out->description, sizeof out->description, "rocm %s%s hip-graph conv+gemm=%s gru=fp32", sp.has_f0 ? "4-graphs" : "2-graphs", with_index ? "+cpu-index" : "", o.fp16 ? "fp16" : "fp32");
    out->process_window = r_process;
    out->reset = r_reset;
    out->set_pitch = r_set_pitch;
    out->set_speaker = r_set_speaker;
    out->destroy = r_destroy;
    out->self = b.release();
    return int(RVCN_OK);
  });
}

}  // extern "C"
