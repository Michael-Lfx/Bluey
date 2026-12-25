#pragma once
#include "edgeinfer/formats/gguf/gguf_types.hpp"
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace edgeinfer::gguf {
struct ParsedShard {
    std::uint32_t version{0};
    Metadata metadata;
    std::vector<TensorInfo> tensors;
    std::uint64_t data_offset{0};
    std::uint64_t alignment{32};
};
class GgufReader final {
public:
    // Parses one GGUF file. The returned tensor descriptors retain the mmap owner.
    [[nodiscard]] ParsedShard read(const MappedFilePtr& file, std::uint32_t shard_index) const;
};
[[nodiscard]] std::string value_to_string(const MetadataValue& value);
}
