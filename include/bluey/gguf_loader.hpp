#pragma once
#include "bluey/tensor_catalog.hpp"
#include <cstdint>
#include <filesystem>
#include <vector>

namespace bluey {
struct LoadOptions {
    bool strict_duplicate_tensor_names{true};
    std::uint64_t max_metadata_entries{1'000'000};
    std::uint64_t max_tensors{10'000'000};
    std::uint64_t max_string_bytes{64ULL * 1024 * 1024};
    std::uint64_t max_metadata_array_items{10'000'000};
    std::uint32_t max_tensor_dimensions{4};
};
class GgufLoader final {
public:
    explicit GgufLoader(LoadOptions options = {});
    // All shards must be supplied in their GGUF shard order.
    [[nodiscard]] LoadedModel load(const std::vector<std::filesystem::path>& shard_paths) const;
private:
    LoadOptions options_;
};
} // namespace bluey
