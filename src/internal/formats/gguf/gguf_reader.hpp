#pragma once
#include "internal/formats/gguf/gguf_types_internal.hpp"
#include <cstdint>
#include <string>
#include <vector>
namespace bluey::detail::gguf {
struct ParsedShard {
    std::uint32_t version{0};
    Metadata metadata;
    std::vector<TensorInfo> tensors;
    std::uint64_t data_offset{0};
    std::uint64_t alignment{32};
};
struct ReaderLimits { std::uint64_t max_metadata_entries, max_tensors, max_string_bytes, max_array_items; std::uint32_t max_tensor_dimensions; };
class GgufReader final {
public:
    explicit GgufReader(ReaderLimits limits) : limits_(limits) {}
    [[nodiscard]] ParsedShard read(const MappedFilePtr& file, std::uint32_t shard_index) const;
private: ReaderLimits limits_;
};
[[nodiscard]] std::string value_to_string(const MetadataValue& value);
}
