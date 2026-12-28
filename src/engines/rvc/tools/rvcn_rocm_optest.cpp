// rvc-native: operator-level check of the ROCm backend against RefExec (CPU).
#include <cmath>
#include <cstdio>
#include <vector>
#include "op_cases.hpp"
#include "rvcn/dml/ref_exec.hpp"
#include "rvcn/rocm/rocm_backend.hpp"

using namespace rvcn;

int main(int argc, char** argv) {
  bool fp16 = false;
  for (int i = 1; i < argc; ++i) if (std::string(argv[i]) == "--fp16") fp16 = true;
  try {
    rocm::Context cx;
    rocm::Options o; o.fp16 = fp16;
    hipDeviceProp_t prop{};
    rocm::hip_chk(hipGetDeviceProperties(&prop, cx.device), "hipGetDeviceProperties");
    std::printf("# ROCm device %d: %s (%s) | fp16=%d\n", cx.device, prop.name, prop.gcnArchName, int(fp16));
    int fails = 0, n = 0;
    rvcn_tools::op_cases([&](const char* name, dml::Graph& g, const std::vector<std::vector<float>>& ins) {
      ++n;
      try {
        std::vector<const float*> ip;
        for (auto& v : ins) ip.push_back(v.data());
        dml::RefExec ex(g);
        const std::vector<float> want = ex.run(ip);
        rocm::Engine e(cx, g, o, "optest");
        for (int r = 0; r < 2; ++r) {
          for (size_t i = 0; i < ins.size(); ++i) e.upload(int(i), ins[i].data());
          e.enqueue();
          e.download();
          cx.sync();
        }
        double se = 0, ss = 0, mx = 0;
        for (size_t i = 0; i < want.size(); ++i) {
          const double d = double(want[i]) - double(e.out_host()[i]);
          se += d * d;
          ss += double(want[i]) * want[i];
          mx = std::max(mx, std::fabs(d));
        }
        const double snr = se > 0 ? 10.0 * std::log10(ss / se) : 200.0;
        const bool ok = snr > (fp16 ? 40.0 : 90.0) && std::isfinite(snr);
        fails += !ok;
        std::printf("op-test %-38s %s  SNR %7.2f dB  max abs err %.3e  (layers %d, build %.0f ms)\n", name, ok ? "ok  " : "FAIL", snr, mx, e.n_layers, e.build_ms);
      } catch (const std::exception& ex) {
        ++fails;
        std::printf("op-test %-38s ERROR %s\n", name, ex.what());
      }
      std::fflush(stdout);
    });
    std::printf("op-test: %d case(s), %d failure(s)\n", n, fails);
    return fails ? 1 : 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "error: %s\n", e.what());
    return 1;
  }
}
