#pragma once
#include "edgeinfer/formats/gguf/gguf_reader.hpp"
#include <filesystem>
#include <vector>

namespace edgeinfer::gguf {
struct LoadOptions {
    bool strict_duplicate_tensor_names{true};
    std::uint64_t max_metadata_entries{1'000'000};
    std::uint64_t max_tensors{10'000'000};
    std::uint64_t max_string_bytes{64ULL * 1024 * 1024};
};
class GgufLoader final {
public:
    explicit GgufLoader(LoadOptions options = {});
    // Supply all shard paths in shard order. This avoids guessing filenames.
    [[nodiscard]] ModelInfo load(const std::vector<std::filesystem::path>& shard_paths) const;
private:
    LoadOptions options_;
};
}
