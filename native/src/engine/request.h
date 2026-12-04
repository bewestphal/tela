#pragma once

#include "models/h3/dit.h"

#include <filesystem>

namespace h3::engine {

struct Prompt;
Prompt read_conditioning(const std::filesystem::path& file);
model::Request read_request(const std::filesystem::path& file);
void write_request(const model::Request& request, const std::filesystem::path& file);

}
