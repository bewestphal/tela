#include "check.h"
#include "engine/cache.h"
#include "engine/request.h"
#include "engine/options.h"

#include <array>
#include "core/safetensors.h"

using namespace h3;

int main() {
  return check::run("engine_external_conditioning", [] {
    const auto preset_dir = std::filesystem::path(__FILE__).parent_path().parent_path().parent_path() / "presets";
    const std::string preset = "preset=" + (preset_dir / "pih3-4090-external.txt").string();
    const auto options = engine::parse(std::array<std::string_view, 1>{preset});
    check::require(options.text_encoder == "external" && options.steps == 2 &&
                   options.attention.variant == plan::Variant::spark && options.attention.dense_layers == 2 &&
                   options.attention.warmup == 0 && options.attention.topk == 0.2f, "unexpected 4090 preset");

    const auto path = check::scratch("external-conditioning.safetensors");
    std::vector<__nv_bfloat16> states(model::text_dim);
    std::uint8_t tag_value = 0;
    std::vector<std::pair<std::string, TensorView>> tensors = {
        {"states", {Dtype::bf16, {1, model::text_dim}, reinterpret_cast<const std::byte*>(states.data()),
                    states.size() * sizeof(states[0])}},
        {"tags", {Dtype::u8, {1}, reinterpret_cast<const std::byte*>(&tag_value), 1}},
    };
    write_safetensors(path, tensors);
    auto loaded = engine::read_conditioning(path);
    check::require(loaded.states.size() == states.size() && loaded.tags == std::vector<std::uint8_t>{0},
                   "external conditioning did not preserve rows and tags");
    tag_value = 2;
    write_safetensors(path, tensors);
    check::require(check::error_of([&] { engine::read_conditioning(path); }).find("tags") != std::string::npos,
                   "invalid token tag accepted");
    std::filesystem::remove(path);

    int calls = 0;
    engine::Encoders encoders{};
    encoders.prompt = [&](const h3_inputs&, const engine::Geometry&) {
      ++calls;
      return engine::Prompt{};
    };
    engine::Cache cache("external", std::move(encoders));
    h3_inputs inputs{};
    inputs.prompt = "scene";
    engine::Geometry geometry{};
    for (std::uint8_t tag : {0, 1}) {
      engine::Prompt supplied;
      supplied.tags = {tag};
      auto result = cache.refresh(inputs, geometry, false, nullptr, &supplied);
      check::require(result.encoded.prompt.tags == std::vector<std::uint8_t>{tag}, "stale external prompt");
      check::require(!result.is_hit && calls == 0, "external prompt used the native encoder cache");
    }
    cache.refresh(inputs, geometry);
    check::require(calls == 1, "switching back to native conditioning reused external states");
  });
}
