#pragma once

#include "lemon/utils/cancel_token.h"

#include <chrono>
#include <mutex>
#include <shared_mutex>

namespace lemon {
namespace backends {

// Process-wide arbitration between NPU backends that stay resident together.
// FastFlowLM requests share the NPU with each other. Irodori-TTS takes it
// exclusively, because running both at once can deadlock XRT MCDM.
inline std::shared_timed_mutex& npu_inference_mutex() {
    static std::shared_timed_mutex m;
    return m;
}

inline std::shared_lock<std::shared_timed_mutex> wait_for_shared_npu(const utils::CancelToken& cancel) {
    std::shared_lock<std::shared_timed_mutex> guard(npu_inference_mutex(), std::defer_lock);
    while (!cancel.cancelled()) {
        if (guard.try_lock_for(std::chrono::milliseconds(50))) {
            if (cancel.cancelled()) guard.unlock();
            break;
        }
    }
    return guard;
}

// Never waits: speech has a CPU fallback.
inline std::unique_lock<std::shared_timed_mutex> try_exclusive_npu() {
    return std::unique_lock<std::shared_timed_mutex>(npu_inference_mutex(), std::try_to_lock);
}

}  // namespace backends
}  // namespace lemon
