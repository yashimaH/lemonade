#pragma once

#include "lemon/backends/backend_registry.h"
#include "lemon/backends/backend_utils.h"
#include "lemon/server_capabilities.h"
#include "lemon/wrapped_server.h"

#include <string>
#include <vector>

namespace lemon {
namespace backends {

class IrodoriServer : public WrappedServer, public ITextToSpeechServer {
public:
    static InstallParams get_install_params(const std::string& backend, const std::string& version);

    explicit IrodoriServer(const std::string& log_level,
                           ModelManager* model_manager,
                           BackendManager* backend_manager);

    void load(const std::string& model_name,
              const ModelInfo& model_info,
              const RecipeOptions& options,
              bool do_not_upgrade = false) override;

    DeviceType effective_device(const RecipeOptions& options) const override;
    SlotPolicy effective_slot_policy(const RecipeOptions& options) const override;

    // ICompletionServer implementation (not supported - return errors)
    json chat_completion(const json& request) override;
    json completion(const json& request) override;
    json responses(const json& request) override;

    // ITextToSpeechServer implementation
    void audio_speech(const json& request, httplib::DataSink& sink) override;
    std::vector<std::string> supported_audio_formats() const override {
        return {"mp3", "wav", "pcm", "flac", "opus", "aac"};
    }
    std::vector<std::string> supported_streaming_audio_formats() const override {
        return {"pcm", "mp3", "opus", "aac", "flac"};
    }
    AudioFormatMetadata audio_format_metadata(const std::string& response_format) const override;

private:
    std::string resolve_binary_path(const std::string& backend);
};

namespace irodori {
std::unique_ptr<WrappedServer> create(const BackendContext& ctx);
const BackendSpec* spec();
const BackendOps* ops();
constexpr uint32_t capabilities() { return capability_mask_of<IrodoriServer>(); }
}  // namespace irodori
}  // namespace backends
}  // namespace lemon
