#pragma once
#include <cstdint>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace bluey {
enum class MetadataType : std::uint32_t { uint8=0, int8=1, uint16=2, int16=3, uint32=4, int32=5, float32=6, boolean=7, string=8, array=9, uint64=10, int64=11, float64=12 };
using MetadataScalar = std::variant<std::uint64_t, std::int64_t, double, bool, std::string>;
struct MetadataValue { MetadataType type{}; MetadataScalar scalar{std::uint64_t{0}}; std::vector<MetadataValue> array; };
using Metadata = std::unordered_map<std::string, MetadataValue>;
struct TensorDescriptor {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint32_t ggml_type{0};
    std::uint64_t relative_offset{0};
    std::uint64_t absolute_offset{0};
    // Zero means the encoded size is unknown to this Bluey build, not zero bytes.
    std::uint64_t storage_bytes{0};
    std::uint32_t shard_index{0};
};
struct ShardInfo { std::string path; std::uint64_t data_section_offset{0}; std::uint64_t file_size{0}; std::uint64_t tensor_count{0}; };
struct ModelInfo {
    std::uint32_t gguf_version{0};
    std::uint64_t alignment{32};
    Metadata metadata;
    std::vector<TensorDescriptor> tensors;
    std::vector<ShardInfo> shards;
    std::string architecture;
};
} // namespace bluey
