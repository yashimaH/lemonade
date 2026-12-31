#pragma once

#include <set>
#include <string>

#include "lemon/backends/backend_descriptor.h"

namespace lemon {
namespace backends {
namespace irodori {

inline const std::set<std::string>& reserved_custom_arg_flags() {
    static const std::set<std::string> flags = {
        "--api-key", "--api-key-file", "--codec-decoder", "--codec_decoder",
        "--cpu", "--host", "--npu", "--port", "--threads",
    };
    return flags;
}

// The irodori backend descriptor (plain data). Header-only `inline const` so it
// links into both the lemonade CLI and lemond without a separate source file.
inline const BackendDescriptor descriptor = {
    /*recipe*/          "irodori",
    /*display_name*/    "Irodori-TTS",
#ifdef _WIN32
    /*binary*/          "irodori-cpu.exe",
#else
    /*binary*/          "irodori-cpu",
#endif
    /*config_section*/  "",  // defaults to recipe
    /*default_device*/  DEVICE_NPU,
    /*slot_policy*/     SlotPolicy::CoexistByType,
    /*selectable_backend*/ true,
    /*uses_ctx_size*/   false,
    /*dynamic_models*/  false,
    /*options*/ {
        {"irodori_backend", "--irodori", "", "BACKEND",
         "Irodori-TTS backend to use (npu or cpu)", "Text-to-Speech Options"},
        {"irodori_args", "--irodori-args", "", "ARGS",
         "Custom arguments to pass to irodori-cpu serve", "Text-to-Speech Options"},
        {"codec_decoder", "", "fast-24k", "DECODER",
         "Default Irodori codec decoder (fast-24k, w384-48k, w768-48k, original)", "Text-to-Speech Options"},
        {"irodori_threads", "", 0, "SIZE",
         "CPU threads for irodori-cpu (0 uses 2 with NPU or automatic selection on CPU)", "Text-to-Speech Options"},
    },
    /*support*/ {
        {"npu", BackendTier::Experimental, BackendFormat::Native, {"windows"}, {{"amd_npu", {"XDNA2"}}}, "XDNA2 NPU"},
        {"cpu", BackendTier::Experimental, BackendFormat::Native, {"windows", "linux"}, {{"cpu", {"x86_64"}}}, "x86_64 CPU"},
    },
    /*about*/ {
        {"npu", {"Irodori-TTS v5 Japanese text-to-speech runtime with DiT GEMMs accelerated on AMD XDNA2 NPU.",
                 "nyosegawa (irodori-cpu)", "local build", "Apache-2.0", "https://github.com/nyosegawa/irodori-cpu"}},
        {"cpu", {"Irodori-TTS v5 Japanese text-to-speech runtime on AVX-512/AVX2 CPUs.",
                 "nyosegawa (irodori-cpu)", "local build", "Apache-2.0", "https://github.com/nyosegawa/irodori-cpu"}},
    },
    /*supported_modes*/ {"tts"},
    /*required_checkpoints*/ {"main"},
    /*optional_checkpoints*/ {"fast_decoder"},
    /*default_capabilities*/ {},
    /*web_display_name*/ "Irodori-TTS",
    /*rocm_channels*/   {},
    /*exposes_prometheus_metrics*/ false,
    /*rocm_requires_cwsr_fix*/ false,
    /*version_policy*/  VersionPolicy::Exact,
    /*self_manages_downloads*/ false,
    /*takes_args*/      true,
    /*arg_variants*/    {"npu", "cpu"},
    /*bin_variants*/    {"npu", "cpu"},
    /*config_extra*/    nlohmann::json::object(),
};

}  // namespace irodori
}  // namespace backends
}  // namespace lemon
