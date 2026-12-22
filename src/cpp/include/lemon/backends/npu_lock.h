#pragma once

#include <mutex>

namespace lemon {
namespace backends {

// Process-wide lock serializing active NPU inference requests across coexisting
// NPU backends (e.g. FastFlowLM LLM + Irodori-TTS NPU) so both models remain
// resident in NPU memory simultaneously without concurrent XRT MCDM deadlocks.
inline std::mutex& npu_inference_mutex() {
    static std::mutex m;
    return m;
}

}  // namespace backends
}  // namespace lemon
