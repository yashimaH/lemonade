#include "lemon/backends/irodori/irodori_server.h"

#include "lemon/backend_manager.h"
#include "lemon/backends/backend_ops.h"
#include "lemon/backends/backend_registry.h"
#include "lemon/backends/backend_utils.h"
#include "lemon/backends/hf_cache_util.h"
#include "lemon/backends/irodori/irodori.h"
#include "lemon/backends/npu_lock.h"
#include "lemon/error_types.h"
#include "lemon/gguf_reader.h"
#include "lemon/model_manager.h"
#include "lemon/runtime_config.h"
#include "lemon/system_info.h"
#include "lemon/utils/aixlog.hpp"
#include "lemon/utils/custom_args.h"
#include "lemon/utils/path_utils.h"

#include <algorithm>
#include <cstdlib>
#include <filesystem>
#include <mutex>
#include <set>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace lemon {
namespace backends {

namespace {

// Clients send these as defaults without knowing the engine. "af_heart" is the
// Kokoro voice in the Omni text_to_speech tool definition.
bool is_placeholder_voice(const std::string& voice) {
    static const std::set<std::string> kPlaceholderVoices = {
        "af_heart", "alloy", "ash", "ballad", "coral", "echo", "fable",
        "nova", "onyx", "sage", "shimmer", "verse",
    };
    return kPlaceholderVoices.count(voice) != 0;
}

std::string find_installed_irodori_binary(const BackendSpec& spec, const std::string& backend) {
    std::string external = BackendUtils::find_external_backend_binary(spec.recipe, backend);
    if (!external.empty() && fs::exists(utils::path_from_utf8(external))) {
        return external;
    }

    try {
        std::string installed = BackendUtils::get_backend_binary_path(spec, backend);
        if (!installed.empty() && fs::exists(utils::path_from_utf8(installed))) {
            return installed;
        }
    } catch (...) {
        // Not installed in managed cache directory yet.
    }

    // Check beside the running lemond executable as a convenience for local builds.
    std::string exe_dir = utils::get_executable_dir();
    if (!exe_dir.empty()) {
        fs::path beside = utils::path_from_utf8(exe_dir) / spec.binary;
        std::error_code ec;
        if (fs::is_regular_file(beside, ec)) {
            return utils::path_to_utf8(beside);
        }
    }
    return "";
}

std::string install_instructions(const std::string& backend) {
    const auto& desc = irodori::descriptor;
    return "Place " + std::string(desc.binary) +
        (backend == "npu" ? " and audio_gemm.xclbin" : "") + " in " +
        BackendUtils::get_install_directory(desc.recipe, backend) +
        " or configure irodori." + backend + "_bin.";
}

std::string selected_backend(const RecipeOptions& options) {
    const std::string backend = options.get_option("irodori_backend");
    if (!backend.empty() && backend != "auto") return backend;
    const auto supported = SystemInfo::get_supported_backends("irodori");
    if (supported.backends.empty()) {
        throw UnsupportedOperationException(
            "Irodori-TTS", "this system: no supported NPU or CPU backend detected");
    }
    return supported.backends.front();
}

}  // namespace

IrodoriServer::IrodoriServer(const std::string& log_level,
                             ModelManager* model_manager,
                             BackendManager* backend_manager)
    : WrappedServer("irodori-server", log_level, model_manager, backend_manager) {}

DeviceType IrodoriServer::effective_device(const RecipeOptions& options) const {
    // "auto" can resolve differently once the config changes, so a running process
    // answers with the backend it was started on.
    const std::string backend = active_backend_.empty() ? selected_backend(options) : active_backend_;
    return backend == "cpu" ? DEVICE_CPU : DEVICE_NPU;
}

SlotPolicy IrodoriServer::effective_slot_policy(const RecipeOptions& options) const {
    return effective_device(options) == DEVICE_CPU ? SlotPolicy::Standard : SlotPolicy::CoexistByType;
}

std::string IrodoriServer::resolve_binary_path(const std::string& backend) {
    const BackendSpec* spec = irodori::spec();
    std::string found = find_installed_irodori_binary(*spec, backend);
    if (!found.empty()) {
        return found;
    }
    throw ConfigurationException(install_instructions(backend));
}

void IrodoriServer::load(const std::string& model_name,
                         const ModelInfo& model_info,
                         const RecipeOptions& options,
                         bool /*do_not_upgrade*/) {
    LOG(INFO, "IrodoriServer") << "Loading model: " << model_name << std::endl;

    const auto backend = selected_backend(options);
    RuntimeConfig::validate_backend_choice("irodori", backend);

    const std::string model_path = model_info.resolved_path();
    if (model_path.empty() || !fs::exists(utils::path_from_utf8(model_path))) {
        throw std::runtime_error("Model file not found for checkpoint: " + model_info.checkpoint());
    }

    const std::string exe_path = resolve_binary_path(backend);
    LOG(INFO, "IrodoriServer") << "Using irodori binary (" << backend << "): " << exe_path << std::endl;

    port_ = choose_port();
    if (port_ == 0) {
        throw std::runtime_error("Failed to find an available port");
    }

    std::vector<std::pair<std::string, std::string>> env_vars;
    std::string fast_decoder_path = model_info.resolved_path("fast_decoder");
    if (!fast_decoder_path.empty() && fs::exists(utils::path_from_utf8(fast_decoder_path))) {
        env_vars.push_back({"IRODORI_FAST_DECODER", fast_decoder_path});
    } else {
        fast_decoder_path.clear();
        fs::path sibling_fast = utils::path_from_utf8(model_path).parent_path() / "fast-24k.gguf";
        std::error_code ec;
        if (fs::is_regular_file(sibling_fast, ec)) {
            fast_decoder_path = utils::path_to_utf8(sibling_fast);
            env_vars.push_back({"IRODORI_FAST_DECODER", fast_decoder_path});
        }
    }

    std::vector<std::string> args = {
        "serve",
        model_path,
        "--host", "127.0.0.1",
        "--port", std::to_string(port_),
    };

    if (backend == "npu") {
        args.push_back("--npu");
    } else {
        args.push_back("--cpu");
    }

    int threads = options.int_option("irodori_threads").value_or(0);
    if (threads < 0) throw std::invalid_argument("irodori_threads must be non-negative");
    if (threads == 0 && backend == "npu") threads = 2;
    if (threads > 0) {
        args.push_back("--threads");
        args.push_back(std::to_string(threads));
    }

    std::string codec_decoder = options.get_option("codec_decoder");
    if (codec_decoder.empty()) {
        codec_decoder = fast_decoder_path.empty() ? "w384-48k" : "fast-24k";
    } else if (codec_decoder == "fast-24k" && fast_decoder_path.empty()) {
        LOG(WARNING, "IrodoriServer")
            << "fast-24k.gguf not found beside model; falling back to w384-48k decoder" << std::endl;
        codec_decoder = "w384-48k";
    }
    args.push_back("--codec-decoder");
    args.push_back(codec_decoder);

    const std::string custom_args_str = options.get_option("irodori_args");
    if (!custom_args_str.empty()) {
        const auto error = utils::validate_custom_args(custom_args_str, irodori::reserved_custom_arg_flags());
        if (!error.empty()) throw std::invalid_argument("Invalid irodori_args: " + error);
        auto custom_args = utils::parse_custom_args(custom_args_str);
        args.insert(args.end(), custom_args.begin(), custom_args.end());
    }

    active_backend_ = backend;
    device_type_ = (backend == "npu" ? DEVICE_NPU : DEVICE_CPU);

    ServerCommand command;
    command.program = exe_path;
    command.args = std::move(args);
    command.env = std::move(env_vars);
    command.port = port_;
    command.ready_endpoint = "/health";
    start_server(std::make_unique<NativeProcess>(ProcessOutput{log_level_ == "info" || is_debug(), false}), command);
}

json IrodoriServer::chat_completion(const json& /*request*/) {
    return json{
        {"error", {
            {"message", "Irodori-TTS does not support text completion. Use audio speech endpoints instead."},
            {"type", "unsupported_operation"},
            {"code", "model_not_applicable"}
        }}
    };
}

json IrodoriServer::completion(const json& /*request*/) {
    return json{
        {"error", {
            {"message", "Irodori-TTS does not support text completion. Use audio speech endpoints instead."},
            {"type", "unsupported_operation"},
            {"code", "model_not_applicable"}
        }}
    };
}

json IrodoriServer::responses(const json& /*request*/) {
    return json{
        {"error", {
            {"message", "Irodori-TTS does not support text completion. Use audio speech endpoints instead."},
            {"type", "unsupported_operation"},
            {"code", "model_not_applicable"}
        }}
    };
}

AudioFormatMetadata IrodoriServer::audio_format_metadata(const std::string& response_format) const {
    if (response_format != "pcm") {
        return {};
    }
    AudioFormatMetadata metadata;
    metadata.content_type = "audio/pcm";
    return metadata;
}

void IrodoriServer::audio_speech(const json& request, httplib::DataSink& sink) {
    json tts_request = json::object();
    if (request.contains("input")) {
        tts_request["input"] = request["input"];
    }
    if (request.contains("response_format")) {
        tts_request["response_format"] = request["response_format"];
    }

    // Default to "none" (and map placeholder voice names when no custom voice is specified).
    std::string voice = "none";
    if (request.contains("voice") && request["voice"].is_string()) {
        std::string req_voice = request["voice"].get<std::string>();
        if (!req_voice.empty() && !is_placeholder_voice(req_voice)) {
            voice = std::move(req_voice);
        }
    }
    tts_request["voice"] = voice;

    if (request.contains("stream_format") && request["stream_format"].is_string()) {
        tts_request["stream_format"] = request["stream_format"];
    }

    // Forward supported Irodori synthesis options only (irodori-cpu rejects unknown keys).
    for (const char* key : {"speed", "instructions", "voice_caption", "seed", "codec_decoder",
                            "language", "duration_scale", "seconds", "keep_tail",
                            "sample_rate", "original_text", "original_audio", "steps",
                            "tail_window_size", "tail_std_threshold", "tail_mean_threshold",
                            "cfg_scale_text", "cfg_scale_speaker", "cfg_guidance_mode",
                            "cfg_min_t", "cfg_max_t", "truncation_factor", "rescale_k",
                            "rescale_sigma", "speaker_uncond_mode", "sway_coeff",
                            "speaker_kv_scale", "speaker_kv_min_t", "speaker_kv_max_layers",
                            "cfg_scale_instructions", "cfg_min_t_instructions",
                            "cfg_scale_voice_caption", "cfg_min_t_voice_caption",
                            "cfg_scale_tag", "cfg_min_t_tag"}) {
        if (request.contains(key) && !request[key].is_null()) {
            tts_request[key] = request[key];
        }
    }

    std::unique_lock<std::shared_timed_mutex> npu_guard;
    if (active_backend_ == "npu") {
        npu_guard = try_exclusive_npu();
        if (!npu_guard) {
            tts_request["npu"] = false;
            LOG(INFO, "IrodoriServer") << "NPU busy, synthesizing this request on CPU" << std::endl;
        }
    }
    forward_streaming_request("/v1/audio/speech", tts_request.dump(), sink, false);
}

}  // namespace backends
}  // namespace lemon

namespace lemon {
namespace backends {
namespace irodori {

std::unique_ptr<WrappedServer> create(const BackendContext& ctx) {
    return make_server<IrodoriServer>(ctx);
}

namespace {
class IrodoriOps : public BackendOps {
public:
    std::string resolve_checkpoint_path(const ModelInfo& info,
                                        const CheckpointResolveContext& ctx) const override {
        // Support direct local .gguf paths as well as Hugging Face cache snapshots.
        if (!ctx.checkpoint.empty()) {
            fs::path direct = utils::path_from_utf8(ctx.checkpoint);
            std::error_code ec;
            if (direct.is_absolute() && fs::is_regular_file(direct, ec)) {
                return utils::path_to_utf8(direct);
            }
        }
        return BackendOps::resolve_checkpoint_path(info, ctx);
    }

    std::string find_imported_checkpoint(const std::string& import_dir) const override {
        fs::path dir = utils::path_from_utf8(import_dir);
        if (!hf_cache::exists(dir)) {
            return "";
        }
        std::vector<std::string> ggufs;
        for (const auto& entry :
             fs::recursive_directory_iterator(dir, hf_cache::dir_options())) {
            if (entry.is_regular_file() && entry.path().extension() == ".gguf") {
                if (entry.path().filename() != "fast-24k.gguf" &&
                    read_gguf_architecture(entry.path()) != "irodori-lfm") {
                    ggufs.push_back(utils::path_to_utf8(entry.path()));
                }
            }
        }
        if (ggufs.empty()) {
            return "";
        }
        std::sort(ggufs.begin(), ggufs.end());
        return ggufs[0];
    }

    std::string resolve_version(const std::string& /*backend*/,
                                const std::string& file_version) const override {
        return file_version.empty() || file_version == "unknown" ? "0.2.1-npu" : file_version;
    }

    InstallCheck check_install(const std::string& backend, bool binary_found) const override {
        if (binary_found) {
            return {true, ""};
        }
        std::string found = find_installed_irodori_binary(*spec(), backend);
        return {!found.empty(), found.empty() ? install_instructions(backend) : ""};
    }

    std::optional<UnavailableState> classify_unavailable(
        const std::string& backend, const std::string&, const std::string&) const override {
        return UnavailableState{"action_required", "Irodori requires a local build.",
                                install_instructions(backend)};
    }
};
}  // namespace

const BackendSpec* spec() {
    static const BackendSpec local = [] {
        BackendSpec value(descriptor.recipe, descriptor.binary);
        value.custom_install_fn = [](const std::string& backend, bool, DownloadProgressCallback) {
            if (find_installed_irodori_binary(*spec(), backend).empty()) {
                throw ConfigurationException(install_instructions(backend));
            }
        };
        return value;
    }();
    return &local;
}
const BackendOps* ops() { return single_ops<IrodoriOps>(); }

}  // namespace irodori
}  // namespace backends
}  // namespace lemon
