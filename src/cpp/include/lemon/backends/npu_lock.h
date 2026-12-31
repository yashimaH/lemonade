#pragma once

#include "lemon/utils/cancel_token.h"

#include <chrono>
#include <mutex>

namespace lemon {
namespace backends {

// Process-wide lock serializing active NPU inference requests across coexisting
// NPU backends (e.g. FastFlowLM LLM + Irodori-TTS NPU) so both models remain
// resident in NPU memory simultaneously without concurrent XRT MCDM deadlocks.
inline std::timed_mutex& npu_inference_mutex() {
    static std::timed_mutex m;
    return m;
}

inline std::unique_lock<std::timed_mutex> wait_for_npu(const utils::CancelToken& cancel) {
    std::unique_lock<std::timed_mutex> guard(npu_inference_mutex(), std::defer_lock);
    while (!cancel.cancelled()) {
        if (guard.try_lock_for(std::chrono::milliseconds(50))) {
            if (cancel.cancelled()) guard.unlock();
            break;
        }
    }
    return guard;
}

}  // namespace backends
}  // namespace lemon
