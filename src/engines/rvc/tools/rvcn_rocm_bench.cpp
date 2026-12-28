// rvc-native: real-model timing benchmark for the ROCm backend (no server change needed).
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>
#include "rvcn/rocm/rocm_single.hpp"

using namespace rvcn;

static double med(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v.empty() ? 0.0 : v[v.size() / 2];
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <synth.pth> <hubert_base.pt> <rmvpe.pt> [runs]\n", argv[0]);
    return 2;
  }
  try {
    const int runs = (argc >= 5 && argv[4][0] != 45) ? std::max(3, std::atoi(argv[4])) : 10;
    rocm::Context cx;
    rocm::Options o;
    for (int i = 4; i < argc; ++i) {
      std::string a = argv[i];
      if (a == "--fp16") o.fp16 = true;
      else if (a == "--exhaustive") o.exhaustive = true;
    }
    hipDeviceProp_t prop{};
    rocm::hip_chk(hipGetDeviceProperties(&prop, cx.device), "hipGetDeviceProperties");
    std::printf("# ROCm device %d: %s (%s) | fp16=%d exhaustive=%d\n", cx.device, prop.name, prop.gcnArchName, int(o.fp16), int(o.exhaustive));
    ThreadPool pool{1};
    PipelineOptions po;
    po.block_samples = 1280;   // 80 ms @ 16 kHz
    po.window_samples = 16000; // 1.0 s @ 16 kHz
    po.skip_head = 40;         // 0.4 s context
    po.f0_mode = F0Mode::Rolling;
    const double tb0 = rocm::wall_ms();
    dml::DmlSinglePipeline sp(argv[1], argv[2], argv[3], po, pool, false, true, true, nullptr);
    const double tb1 = rocm::wall_ms();
    rocm::RocmSingle be(cx, sp, o);
    const double tb2 = rocm::wall_ms();
    std::printf("# model sr=%d has_f0=%d T=%d out=%d | graph=%.0f ms engine_init=%.0f ms\n", sp.sr, int(sp.has_f0), sp.T, sp.out_samples, tb1 - tb0, tb2 - tb1);
    std::mt19937 rng(42);
    std::normal_distribution<float> nd(0.f, 0.1f);
    std::vector<float> win(size_t(po.window_samples)), out(size_t(sp.out_samples));
    for (auto& x : win) x = nd(rng);
    // warmup (includes MIOpen find on first run)
    const double tw0 = rocm::wall_ms();
    for (int i = 0; i < 3; ++i) sp.process_window(be, win.data(), out.data());
    std::printf("# warmup (3 runs, incl MIOpen find) = %.0f ms\n", rocm::wall_ms() - tw0);
    std::vector<double> vt, vh, va, vc;
    for (int i = 0; i < runs; ++i) {
      sp.process_window(be, win.data(), out.data());
      vt.push_back(be.ms_total); vh.push_back(be.ms_h); va.push_back(be.ms_a); vc.push_back(be.ms_c);
    }
    std::printf("# per-block (%d runs, chunk=80ms): total median=%.2f ms max=%.2f ms | hubert=%.2f ms rmvpe+f0=%.2f ms synth=%.2f ms\n",
                runs, med(vt), *std::max_element(vt.begin(), vt.end()), med(vh), med(va), med(vc));
    for (auto* eng : {be.eh.get(), be.er.get(), be.ea.get(), be.ec.get()}) {
      if (!eng) continue;
      eng->profile = true;
    }
    sp.process_window(be, win.data(), out.data());
    for (auto* eng : {be.eh.get(), be.er.get(), be.ea.get(), be.ec.get()}) {
      if (!eng) continue;
      std::printf("# profile [%s] graph_ok=%d graph_err=%d:\n", eng->name.c_str(), int(eng->graph_ok()), int(eng->graph_err()));
      for (const auto& kv : eng->prof) {
        std::printf("#   %-18s n=%3d  %7.2f ms\n", kv.first.c_str(), kv.second.first, kv.second.second);
      }
      std::sort(eng->slow_nodes.begin(), eng->slow_nodes.end(), [](const auto& a, const auto& b){ return a.first > b.first; });
      const size_t topn = std::min<size_t>(10, eng->slow_nodes.size());
      for (size_t k = 0; k < topn; ++k) std::printf("#     top%zu: %6.3f ms  %s\n", k + 1, eng->slow_nodes[k].first, eng->slow_nodes[k].second.c_str());
    }
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
