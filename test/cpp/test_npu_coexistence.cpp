// FastFlowLM and Irodori-TTS share one NPU: Router decides which models stay
// resident, and npu_lock.h decides which requests may run at the same time.

#include "lemon/backends/backend_registry.h"
#include "lemon/backends/fastflowlm/fastflowlm_server.h"
#include "lemon/backends/irodori/irodori_server.h"
#include "lemon/backends/npu_lock.h"
#include "lemon/config_file.h"
#include "lemon/model_manager.h"
#include "lemon/router.h"
#include "lemon/runtime_config.h"
#include "lemon/wrapped_server.h"

#include <httplib.h>
#include <nlohmann/json.hpp>

#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <shared_mutex>
#include <string>
#include <thread>
#include <utility>
#include <vector>

using namespace std::chrono_literals;
using nlohmann::json;

namespace lemon {

struct RoutingHelperTestHook {
    static void add_server(Router& router, std::unique_ptr<WrappedServer> server) {
        std::lock_guard<std::mutex> lock(router.load_mutex_);
        router.loaded_servers_.push_back(std::move(server));
    }

    static bool is_loaded(Router& router, const std::string& model_name) {
        std::lock_guard<std::mutex> lock(router.load_mutex_);
        for (const auto& server : router.loaded_servers_) {
            if (server->get_model_name() == model_name) return true;
        }
        return false;
    }

    static void clear(Router& router) {
        std::lock_guard<std::mutex> lock(router.load_mutex_);
        router.loaded_servers_.clear();
    }
};

}  // namespace lemon

namespace {

using lemon::DeviceType;
using lemon::ModelInfo;
using lemon::ModelType;
using lemon::RecipeOptions;
using lemon::Router;
using lemon::RoutingHelperTestHook;
using lemon::WrappedServer;
using lemon::backends::FastFlowLMServer;
using lemon::backends::IrodoriServer;
using lemon::backends::npu_inference_mutex;

int failures = 0;

void check(const std::string& what, bool ok) {
    std::printf("[%s] %s\n", ok ? "PASS" : "FAIL", what.c_str());
    if (!ok) ++failures;
}

class ResidentIrodori : public IrodoriServer {
public:
    ResidentIrodori(const std::string& name, const std::string& running_on, const json& options)
        : IrodoriServer("error", nullptr, nullptr) {
        set_descriptor(lemon::backends::descriptor_for("irodori"));
        active_backend_ = running_on;
        set_model_metadata(name, "", ModelType::TTS,
                           running_on == "npu" ? lemon::DEVICE_NPU : lemon::DEVICE_CPU,
                           RecipeOptions("irodori", options));
        set_state(lemon::ModelState::READY);
    }
    void unload() override {}
    bool is_backend_alive() const override { return true; }
};

class ResidentStub : public WrappedServer {
public:
    ResidentStub(const std::string& name, const std::string& recipe, ModelType type)
        : WrappedServer("stub", "error", nullptr, nullptr) {
        set_descriptor(lemon::backends::descriptor_for(recipe));
        set_model_metadata(name, "", type, lemon::DEVICE_NPU, RecipeOptions(recipe, json::object()));
        set_state(lemon::ModelState::READY);
    }
    void load(const std::string&, const ModelInfo&, const RecipeOptions&, bool) override {}
    void unload() override {}
    bool is_backend_alive() const override { return true; }
};

// Evictions happen before the backend starts, so a load that is bound to fail still
// shows them. The raised cancel flag keeps the failure from evicting everything else.
void attempt_load(Router& router, const std::string& recipe, ModelType type, const json& options) {
    ModelInfo info;
    info.model_name = "incoming";
    info.recipe = recipe;
    info.type = type;
    info.device = lemon::backends::descriptor_for(recipe)->default_device;
    std::atomic<bool> cancelled{true};
    bool failed = false;
    try {
        router.load_model("incoming", info, RecipeOptions(recipe, options), true, true,
                          std::nullopt, lemon::LoadPurpose::UserInference, &cancelled);
    } catch (const std::exception&) {
        failed = true;
    }
    check(recipe + " fixture load stops before starting a process", failed);
}

void test_router_residency() {
    const json irodori_npu = {{"irodori_backend", "npu"}};
    const json irodori_cpu = {{"irodori_backend", "cpu"}};
    const json flm = {{"ctx_size", 4096}, {"flm_args", "--not-a-flag"}};

    json defaults = lemon::ConfigFile::base_defaults();
    defaults["max_loaded_models"] = -1;
    lemon::RuntimeConfig config(defaults);
    lemon::RuntimeConfig::set_global(&config);
    lemon::ModelManager models{lemon::ModelManagerConfig{}};
    {
        Router router(&config, &models, nullptr);
        const auto loaded = [&](const std::string& name) {
            return RoutingHelperTestHook::is_loaded(router, name);
        };
        const auto add_stub = [&](const std::string& name, const std::string& recipe, ModelType type) {
            RoutingHelperTestHook::add_server(router, std::make_unique<ResidentStub>(name, recipe, type));
        };
        const auto add_irodori = [&](const std::string& name, const std::string& running_on,
                                     const json& options) {
            RoutingHelperTestHook::add_server(
                router, std::make_unique<ResidentIrodori>(name, running_on, options));
        };

        add_stub("flm-llm", "flm", ModelType::LLM);
        add_stub("flm-asr", "flm", ModelType::TRANSCRIPTION);
        add_irodori("tts-npu", "npu", irodori_npu);
        add_irodori("tts-cpu", "cpu", irodori_cpu);
        attempt_load(router, "irodori", ModelType::TTS, irodori_npu);
        check("NPU Irodori keeps FLM models resident", loaded("flm-llm") && loaded("flm-asr"));
        check("NPU Irodori replaces the NPU speech model", !loaded("tts-npu"));
        check("NPU Irodori leaves a CPU speech model alone", loaded("tts-cpu"));
        RoutingHelperTestHook::clear(router);

        add_irodori("tts-npu", "npu", irodori_npu);
        add_stub("flm-llm", "flm", ModelType::LLM);
        attempt_load(router, "flm", ModelType::LLM, flm);
        check("FLM keeps NPU Irodori resident", loaded("tts-npu"));
        check("FLM replaces the FLM model of the same type", !loaded("flm-llm"));
        RoutingHelperTestHook::clear(router);

        add_stub("ryzenai", "ryzenai-llm", ModelType::LLM);
        attempt_load(router, "irodori", ModelType::TTS, irodori_cpu);
        check("CPU Irodori leaves an exclusive NPU model resident", loaded("ryzenai"));
        attempt_load(router, "irodori", ModelType::TTS, irodori_npu);
        check("NPU Irodori evicts an exclusive NPU model", !loaded("ryzenai"));
        RoutingHelperTestHook::clear(router);

        // "auto" resolves to the CPU here once the config selects it.
        config.set({{"irodori", {{"backend", "cpu"}}}});
        add_irodori("tts-auto", "npu", json::object());
        attempt_load(router, "flm", ModelType::LLM, flm);
        check("a config change does not reclassify a running NPU speech model", loaded("tts-auto"));
        RoutingHelperTestHook::clear(router);
    }
    lemon::RuntimeConfig::set_global(nullptr);
}

class FakeBackend {
public:
    explicit FakeBackend(httplib::Server::Handler handler) {
        server_.Post(".*", std::move(handler));
        server_.set_keep_alive_max_count(1);
        port_ = server_.bind_to_any_port("127.0.0.1");
        thread_ = std::thread([this] { server_.listen_after_bind(); });
        server_.wait_until_ready();
    }
    ~FakeBackend() {
        server_.stop();
        thread_.join();
    }
    int port() const { return port_; }

private:
    httplib::Server server_;
    std::thread thread_;
    int port_ = 0;
};

class LiveFlm : public FastFlowLMServer {
public:
    LiveFlm(int port, ModelType type) : FastFlowLMServer("error") {
        port_ = port;
        model_type_ = type;
    }
    bool is_backend_alive() const override { return true; }
};

class LiveIrodori : public IrodoriServer {
public:
    explicit LiveIrodori(int port) : IrodoriServer("error", nullptr, nullptr) {
        port_ = port;
        active_backend_ = "npu";
    }
    bool is_backend_alive() const override { return true; }
};

struct DiscardSink : httplib::DataSink {
    DiscardSink() {
        write = [](const char*, size_t) { return true; };
        is_writable = [] { return true; };
        done = [] {};
    }
};

struct FlmPath {
    std::string name;
    ModelType type;
    std::function<void(LiveFlm&)> call;
};

std::vector<FlmPath> flm_paths() {
    return {
        {"chat", ModelType::LLM, [](LiveFlm& s) { s.chat_completion(json::object()); }},
        {"completion", ModelType::LLM, [](LiveFlm& s) { s.completion(json::object()); }},
        {"embeddings", ModelType::EMBEDDING, [](LiveFlm& s) { s.embeddings(json::object()); }},
        {"transcription", ModelType::TRANSCRIPTION,
         [](LiveFlm& s) { s.audio_transcriptions({{"file_data", "x"}}); }},
        {"decision", ModelType::CLASSIFICATION,
         [](LiveFlm& s) { s.systemone(nlohmann::ordered_json::object()); }},
        {"streaming chat", ModelType::LLM,
         [](LiveFlm& s) {
             DiscardSink sink;
             s.forward_streaming_request("/v1/chat/completions", "{}", sink);
         }},
    };
}

// Free for exclusive use. Probes from its own thread: try_lock on a mutex the
// caller owns is undefined.
bool npu_is_free() {
    return std::async(std::launch::async, [] {
        std::unique_lock<std::shared_timed_mutex> probe(npu_inference_mutex(), std::defer_lock);
        return probe.try_lock_for(200ms);
    }).get();
}

void test_flm_paths_hold_the_npu() {
    std::atomic<int> requests{0};
    std::atomic<int> unguarded{0};
    std::atomic<int> status{200};
    FakeBackend backend([&](const httplib::Request&, httplib::Response& res) {
        ++requests;
        if (npu_is_free()) ++unguarded;
        res.status = status;
        res.set_content("{}", "application/json");
    });
    for (const auto& path : flm_paths()) {
        for (const int code : {200, 500}) {
            requests = 0;
            unguarded = 0;
            status = code;
            LiveFlm server(backend.port(), path.type);
            path.call(server);
            const std::string label = "FLM " + path.name + " (backend " + std::to_string(code) + ")";
            check(label + " holds the NPU while the backend works", requests > 0 && unguarded == 0);
            check(label + " releases the NPU afterwards", npu_is_free());
        }
    }
}

void test_dead_backend_releases_the_npu() {
    int closed_port = 0;
    {
        FakeBackend backend([](const httplib::Request&, httplib::Response&) {});
        closed_port = backend.port();
    }
    for (const auto& path : flm_paths()) {
        LiveFlm server(closed_port, path.type);
        try {
            path.call(server);
        } catch (const std::exception&) {
        }
        check("FLM " + path.name + " releases the NPU when the backend is gone", npu_is_free());
    }
}

void test_flm_paths_stop_waiting_on_disconnect() {
    std::atomic<int> requests{0};
    FakeBackend backend([&](const httplib::Request&, httplib::Response& res) {
        ++requests;
        res.set_content("{}", "application/json");
    });
    for (const auto& path : flm_paths()) {
        LiveFlm server(backend.port(), path.type);
        requests = 0;
        std::unique_lock<std::shared_timed_mutex> busy(npu_inference_mutex());
        std::atomic<bool> disconnected{false};
        auto call = std::async(std::launch::async, [&] {
            WrappedServer::RequestCancelScope scope({&disconnected, nullptr});
            path.call(server);
        });
        const bool waited = call.wait_for(150ms) == std::future_status::timeout;
        disconnected = true;
        const bool stopped = call.wait_for(2s) == std::future_status::ready;
        busy.unlock();
        call.get();
        check("FLM " + path.name + " stops waiting for the NPU on disconnect",
              waited && stopped && requests == 0);
    }
}

void test_flm_requests_share_the_npu() {
    std::atomic<int> active{0};
    std::atomic<int> speech_on_npu{0};
    std::atomic<bool> finish{false};
    FakeBackend flm_backend([&](const httplib::Request&, httplib::Response& res) {
        ++active;
        for (int i = 0; i < 500 && !finish; ++i) std::this_thread::sleep_for(10ms);
        res.set_content("{}", "application/json");
    });
    FakeBackend speech_backend([&](const httplib::Request& req, httplib::Response& res) {
        if (json::parse(req.body).value("npu", true)) ++speech_on_npu;
        res.set_content("audio", "audio/mpeg");
    });
    const auto active_reaches = [&](int count) {
        for (int i = 0; i < 200 && active < count; ++i) std::this_thread::sleep_for(10ms);
        return active == count;
    };
    LiveIrodori speech(speech_backend.port());
    const auto speak = [&] {
        DiscardSink sink;
        speech.audio_speech({{"input", "test"}, {"response_format", "mp3"}}, sink);
    };

    std::vector<std::unique_ptr<LiveFlm>> servers;
    std::vector<std::future<void>> calls;
    for (const auto& path : flm_paths()) {
        servers.push_back(std::make_unique<LiveFlm>(flm_backend.port(), path.type));
        calls.push_back(std::async(std::launch::async,
                                   [call = path.call, server = servers.back().get()] { call(*server); }));
    }
    check("all FLM request kinds run at the same time", active_reaches(static_cast<int>(calls.size())));
    speak();
    check("speech stays off the NPU while FLM requests share it", speech_on_npu == 0);
    finish = true;
    for (auto& call : calls) call.get();
    speak();
    check("speech uses the NPU once every FLM request ends", speech_on_npu == 1);
}

void test_flm_waits_for_speech(bool disconnect) {
    std::promise<void> speaking;
    std::atomic<bool> finish{false};
    std::atomic<bool> disconnected{false};
    FakeBackend speech_backend([&](const httplib::Request&, httplib::Response& res) {
        speaking.set_value();
        for (int i = 0; i < 500 && !finish; ++i) std::this_thread::sleep_for(10ms);
        res.set_content("audio", "audio/mpeg");
    });
    std::atomic<int> chats{0};
    FakeBackend chat_backend([&](const httplib::Request&, httplib::Response& res) {
        ++chats;
        res.set_content("{}", "application/json");
    });
    LiveIrodori speech(speech_backend.port());
    LiveFlm chat(chat_backend.port(), ModelType::LLM);

    auto speech_call = std::async(std::launch::async, [&] {
        WrappedServer::RequestCancelScope scope({&disconnected, nullptr});
        DiscardSink sink;
        speech.audio_speech({{"input", "test"}, {"response_format", "mp3"}}, sink);
    });
    const bool started = speaking.get_future().wait_for(2s) == std::future_status::ready;
    auto chat_call = std::async(std::launch::async, [&] { chat.chat_completion(json::object()); });
    const bool waited = chat_call.wait_for(200ms) == std::future_status::timeout && chats == 0;
    (disconnect ? disconnected : finish) = true;
    const bool ran = chat_call.wait_for(3s) == std::future_status::ready && chats == 1;
    finish = true;
    speech_call.get();
    chat_call.get();
    check(std::string("FLM waits for NPU speech and runs once the ") +
              (disconnect ? "listener disconnects" : "speech ends"),
          started && waited && ran);
}

}  // namespace

int main() {
    test_router_residency();
    test_flm_paths_hold_the_npu();
    test_dead_backend_releases_the_npu();
    test_flm_paths_stop_waiting_on_disconnect();
    test_flm_requests_share_the_npu();
    test_flm_waits_for_speech(false);
    test_flm_waits_for_speech(true);
    std::printf("%s\n", failures == 0 ? "All tests passed" : "Some tests FAILED");
    return failures == 0 ? 0 : 1;
}
