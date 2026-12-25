#pragma once
#include "edgeinfer/platform/mapped_file.hpp"
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_map>
#include <variant>
#include <vector>

namespace edgeinfer::gguf {
enum class ValueType : std::uint32_t {
    uint8=0, int8=1, uint16=2, int16=3, uint32=4, int32=5,
    float32=6, bool_=7, string=8, array=9, uint64=10, int64=11, float64=12
};

using Scalar = std::variant<std::uint64_t, std::int64_t, double, bool, std::string>;
struct MetadataValue {
    ValueType type{};
    Scalar scalar{std::uint64_t{0}};
    std::vector<MetadataValue> array;
};
using Metadata = std::unordered_map<std::string, MetadataValue>;

struct TensorInfo {
    std::string name;
    std::vector<std::uint64_t> dimensions;
    std::uint32_t ggml_type{0}; // Preserve the on-disk ggml type ID; don't assume float.
    std::uint64_t relative_offset{0}; // Relative to this shard's tensor-data section.
    std::uint64_t absolute_offset{0}; // Absolute byte offset in the mapped file.
    std::uint64_t storage_bytes{0}; // 0 means type layout is not known by this loader version.
    std::uint32_t shard_index{0};
    MappedFilePtr backing_file; // Keeps mmap alive while tensor views exist.
};

struct ShardInfo {
    std::string path;
    std::uint64_t data_section_offset{0};
    std::uint64_t file_size{0};
    std::uint64_t tensor_count{0};
};

struct ModelInfo {
    std::uint32_t gguf_version{0};
    std::uint64_t alignment{32};
    Metadata metadata;
    std::vector<TensorInfo> tensors;
    std::vector<ShardInfo> shards;
    std::string architecture;
};
}
