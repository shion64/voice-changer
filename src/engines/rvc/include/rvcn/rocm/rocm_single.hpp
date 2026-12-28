// rvc-native: ROCm executor of DmlSinglePipeline (matches trt_single.hpp).
#pragma once
#include <cstring>
#include <memory>
#include "../dml/pipeline_dml.hpp"
#include "rocm_backend.hpp"

namespace rvcn::rocm {

struct RocmSingle : dml::SingleBackend {
  using P = dml::DmlSinglePipeline;
  Context& cx;
  P& p;
  std::unique_ptr<Engine> ea, eh, ec, er;
  bool sync_stages = false;
  const bool index_roundtrip;
  double ms_h = 0, ms_a = 0, ms_c = 0, ms_total = 0;

  RocmSingle(Context& c, P& pl, const Options& o, bool index_rt = false) : cx(c), p(pl), index_roundtrip(index_rt) {
    if (index_rt && !pl.split) throw std::runtime_error("rocm: the index needs the split form");
    const bool has_a = pl.has_f0 || !pl.split;
    if (pl.staged && pl.has_f0) er = std::make_unique<Engine>(c, pl.g_r, o, "rmvpe");
    if (has_a) ea = std::make_unique<Engine>(c, pl.g, o, pl.staged ? "f0" : pl.split ? "rmvpe+f0" : "single");
    if (er) ea->bind_input(pl.a_sal, er->out_dev());
    if (pl.split) {
      eh = std::make_unique<Engine>(c, pl.g_h, o, "hubert");
      ec = std::make_unique<Engine>(c, pl.g_c, o, "synth");
      if (!index_rt) ec->bind_input(pl.c_phone, eh->out_dev());
      if (ea) {
        ec->bind_input(pl.c_pemb, ea->out_dev());
        ec->bind_input(pl.c_har, static_cast<float*>(ea->out_dev()) + pl.a_har);
      }
    }
  }

  Engine& eng(int graph) { return graph == 0 ? *ea : graph == 1 ? *eh : graph == 2 ? *ec : *er; }

  void run(const float* const* in, float* out) override {
    const double t0 = wall_ms();
    for (int u = 0; u < P::U_COUNT; ++u)
      if (p.slot[u].graph >= 0 && u != P::U_STATE) eng(p.slot[u].graph).upload(p.slot[u].index, in[u]);
    const int st = p.slot[P::U_STATE].graph >= 0 ? p.slot[P::U_STATE].index : -1;
    if (!p.split) {
      ea->enqueue();
      ea->download();
      if (st >= 0) ea->feedback(st, size_t(p.off_pitchf), size_t(2 * p.T));
      cx.sync();
      ms_total = wall_ms() - t0;
      std::memcpy(out, ea->out_host(), size_t(p.out_total) * 4);
      return;
    }
    if (index_roundtrip) {
      eh->enqueue();
      eh->download();
      if (er) er->enqueue();
      if (ea) {
        ea->enqueue();
        ea->download(size_t(p.a_tail), size_t(2 * p.T + p.f0_frames));
      }
      cx.sync();
      const double t1 = wall_ms();
      p.edit_phone(eh->out_host(), ea ? ea->out_host() + p.a_tail : nullptr);
      const double t2 = wall_ms();
      ec->upload(p.c_phone, eh->out_host());
      ec->enqueue();
      ec->download();
      if (st >= 0) ea->feedback(st, size_t(p.a_tail), size_t(2 * p.T));
      cx.sync();
      const double t3 = wall_ms();
      ms_h = t1 - t0;
      ms_a = t2 - t1;
      ms_c = t3 - t2;
      ms_total = t3 - t0;
      std::memcpy(out, ec->out_host(), size_t(p.out_samples) * 4);
      if (ea) std::memcpy(out + p.out_samples, ea->out_host() + p.a_tail, sizeof(float) * size_t(2 * p.T + p.f0_frames));
      if (p.off_phone >= 0) std::memcpy(out + p.off_phone, eh->out_host(), eh->out_elems * 4);
      return;
    }
    double t1 = t0, t2 = t0;
    eh->enqueue();
    if (p.off_phone >= 0) eh->download();
    if (sync_stages) { cx.sync(); t1 = wall_ms(); }
    if (er) er->enqueue();
    if (ea) {
      ea->enqueue();
      ea->download(size_t(p.a_tail), size_t(2 * p.T + p.f0_frames));
    }
    if (sync_stages) { cx.sync(); t2 = wall_ms(); }
    ec->enqueue();
    ec->download();
    if (st >= 0) ea->feedback(st, size_t(p.a_tail), size_t(2 * p.T));
    cx.sync();
    const double t3 = wall_ms();
    ms_h = t1 - t0;
    ms_a = t2 - t1;
    ms_c = t3 - t2;
    ms_total = t3 - t0;
    std::memcpy(out, ec->out_host(), size_t(p.out_samples) * 4);
    if (ea) std::memcpy(out + p.out_samples, ea->out_host() + p.a_tail, sizeof(float) * size_t(2 * p.T + p.f0_frames));
    if (p.off_phone >= 0) std::memcpy(out + p.off_phone, eh->out_host(), eh->out_elems * 4);
  }

  void reset_state() override {
    if (ea && p.slot[P::U_STATE].graph >= 0) ea->zero_input(p.slot[P::U_STATE].index);
    cx.sync();
  }
};

}  // namespace rvcn::rocm
