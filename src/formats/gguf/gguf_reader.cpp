#include "internal/formats/gguf/gguf_reader.hpp"
#include "bluey/logging.hpp"
#include <algorithm>
#include <bit>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <type_traits>
#ifdef BLUEY_HAS_GGML
#include <ggml.h>
#endif

namespace bluey::detail::gguf {
namespace {

class Cursor {
public:
  Cursor(const MappedFilePtr &f, std::uint64_t start = 0)
      : file(f), pos(start) {}
  template <class T> T read() {
    static_assert(std::is_trivially_copyable_v<T>);
    require(sizeof(T));
    T v{};
    std::memcpy(&v, file->data() + static_cast<std::size_t>(pos), sizeof(T));
    pos += sizeof(T);
    if constexpr (std::endian::native == std::endian::big) {
      auto *p = reinterpret_cast<unsigned char *>(&v);
      std::reverse(p, p + sizeof(T));
    }
    return v;
  }
  std::string string(std::uint64_t max) {
    const auto n = read<std::uint64_t>();
    if (n > max || n > std::numeric_limits<std::size_t>::max())
      throw std::runtime_error("GGUF string exceeds configured limit");
    require(n);
    std::string s(reinterpret_cast<const char *>(file->data() +
                                                 static_cast<std::size_t>(pos)),
                  static_cast<std::size_t>(n));
    pos += n;
    return s;
  }
  void require(std::uint64_t n) const {
    if (!file->contains(pos, n))
      throw std::runtime_error("Truncated GGUF: read exceeds file bounds");
  }
  std::uint64_t position() const { return pos; }
  void seek(std::uint64_t p) {
    if (p > file->size())
      throw std::runtime_error("GGUF seek outside file");
    pos = p;
  }
  MappedFilePtr file;
  std::uint64_t pos;
};

MetadataValue read_value(Cursor &c, ValueType type, std::uint64_t max_string,
                         std::uint64_t max_array_items, unsigned depth = 0) {
  if (depth > 8)
    throw std::runtime_error("GGUF metadata array nesting too deep");
  MetadataValue v;
  v.type = type;
  switch (type) {
  case ValueType::uint8:
    v.scalar = static_cast<std::uint64_t>(c.read<std::uint8_t>());
    break;
  case ValueType::int8:
    v.scalar = static_cast<std::int64_t>(c.read<std::int8_t>());
    break;
  case ValueType::uint16:
    v.scalar = static_cast<std::uint64_t>(c.read<std::uint16_t>());
    break;
  case ValueType::int16:
    v.scalar = static_cast<std::int64_t>(c.read<std::int16_t>());
    break;
  case ValueType::uint32:
    v.scalar = static_cast<std::uint64_t>(c.read<std::uint32_t>());
    break;
  case ValueType::int32:
    v.scalar = static_cast<std::int64_t>(c.read<std::int32_t>());
    break;
  case ValueType::uint64:
    v.scalar = c.read<std::uint64_t>();
    break;
  case ValueType::int64:
    v.scalar = c.read<std::int64_t>();
    break;
  case ValueType::float32:
    v.scalar = static_cast<double>(c.read<float>());
    break;
  case ValueType::float64:
    v.scalar = c.read<double>();
    break;
  case ValueType::boolean: {
    const auto b = c.read<std::uint8_t>();
    if (b > 1)
      throw std::runtime_error("Invalid GGUF boolean");
    v.scalar = (b != 0);
    break;
  }
  case ValueType::string:
    v.scalar = c.string(max_string);
    break;
  case ValueType::array: {
    const auto element_type = c.read<std::uint32_t>();
    if (element_type > 12 || element_type == 9)
      throw std::runtime_error("Invalid/recursive GGUF array element type");
    const auto count = c.read<std::uint64_t>();
    if (count > max_array_items)
      throw std::runtime_error("GGUF metadata array too large");
    v.array.reserve(static_cast<std::size_t>(count));
    for (std::uint64_t i = 0; i < count; ++i)
      v.array.push_back(read_value(c, static_cast<ValueType>(element_type),
                                   max_string, max_array_items, depth + 1));
    break;
  }
  default:
    throw std::runtime_error("Unknown GGUF metadata value type");
  }
  return v;
}
std::uint64_t align_up(std::uint64_t n, std::uint64_t a) {
  if (a == 0 || (a & (a - 1)) != 0)
    throw std::runtime_error("GGUF alignment must be a power of two");
  if (n > std::numeric_limits<std::uint64_t>::max() - (a - 1))
    throw std::runtime_error("GGUF alignment overflow");
  return (n + a - 1) & ~(a - 1);
}
std::uint64_t known_storage_bytes(std::uint32_t type, std::uint64_t elements) {
#ifdef BLUEY_HAS_GGML
  // GGML is the authority for quantized block layouts when it is available.
  if (type < GGML_TYPE_COUNT) {
    const auto ggml_type = static_cast<enum ggml_type>(type);
    const auto block = static_cast<std::uint64_t>(ggml_blck_size(ggml_type));
    const auto bytes = static_cast<std::uint64_t>(ggml_type_size(ggml_type));
    if (block != 0 && bytes != 0) {
      if (elements % block != 0) throw std::runtime_error("Tensor element count is not divisible by GGML block size");
      if (elements / block > std::numeric_limits<std::uint64_t>::max() / bytes) throw std::runtime_error("Tensor byte size overflow");
      return (elements / block) * bytes;
    }
  }
#endif
  // GGML block formats store a fixed number of logical elements per encoded
  // block.
  struct Layout {
    std::uint32_t type, block, bytes;
  };
  static constexpr Layout layouts[] = {
      {0, 1, 4},      {1, 1, 2},      {2, 32, 18},    {3, 32, 20},
      {6, 32, 22},    {7, 32, 24},    {8, 32, 34},    {10, 256, 84},
      {11, 256, 110}, {12, 256, 144}, {13, 256, 176}, {14, 256, 210},
      {15, 256, 292}, {24, 1, 1},     {25, 1, 2},     {26, 1, 4},
      {27, 1, 8}};
  for (const auto &x : layouts)
    if (x.type == type) {
      if (elements % x.block != 0)
        throw std::runtime_error(
            "Tensor element count is not divisible by GGML block size");
      if (elements / x.block >
          std::numeric_limits<std::uint64_t>::max() / x.bytes)
        throw std::runtime_error("Tensor byte size overflow");
      return (elements / x.block) * x.bytes;
    }
  return 0; // Unknown/new quantization: preserve descriptor, defer exact sizing
            // to a backend/type registry.
}
} // namespace
ParsedShard GgufReader::read(const MappedFilePtr &file,
                             std::uint32_t shard_index) const {
  TraceScope scope("GGUF", "parse_shard");
  Cursor c(file);
  if (c.read<std::uint32_t>() != 0x46554747U)
    throw std::runtime_error("Not a GGUF file (bad magic)");
  ParsedShard out;
  out.version = c.read<std::uint32_t>();
  if (out.version < 2 || out.version > 3)
    throw std::runtime_error("Unsupported GGUF version: " +
                             std::to_string(out.version));
  const auto tensor_count = c.read<std::uint64_t>();
  const auto metadata_count = c.read<std::uint64_t>();
  if (tensor_count > limits_.max_tensors || metadata_count > limits_.max_metadata_entries)
    throw std::runtime_error("GGUF count exceeds safety limit");
  log(LogLevel::info, "GGUF",
      "version=" + std::to_string(out.version) +
          " tensors=" + std::to_string(tensor_count) +
          " metadata=" + std::to_string(metadata_count));
  for (std::uint64_t i = 0; i < metadata_count; ++i) {
    auto key = c.string(limits_.max_string_bytes);
    auto raw_type = c.read<std::uint32_t>();
    if (raw_type > 12)
      throw std::runtime_error("Invalid metadata type for key " + key);
    auto val =
        read_value(c, static_cast<ValueType>(raw_type), limits_.max_string_bytes, limits_.max_array_items);
    if (!out.metadata.emplace(std::move(key), std::move(val)).second)
      throw std::runtime_error("Duplicate GGUF metadata key");
  }
  out.tensors.reserve(static_cast<std::size_t>(tensor_count));
  for (std::uint64_t i = 0; i < tensor_count; ++i) {
    TensorInfo t;
    t.name = c.string(limits_.max_string_bytes);
    const auto nd = c.read<std::uint32_t>();
    if (nd == 0 || nd > limits_.max_tensor_dimensions)
      throw std::runtime_error("Invalid tensor dimension count: " + t.name);
    std::uint64_t elements = 1;
    for (std::uint32_t d = 0; d < nd; ++d) {
      const auto dim = c.read<std::uint64_t>();
      if (dim == 0 ||
          elements > std::numeric_limits<std::uint64_t>::max() / dim)
        throw std::runtime_error("Invalid/overflowing tensor shape: " + t.name);
      elements *= dim;
      t.dimensions.push_back(dim);
    }
    t.ggml_type = c.read<std::uint32_t>();
    t.relative_offset = c.read<std::uint64_t>();
    t.storage_bytes = known_storage_bytes(t.ggml_type, elements);
    t.shard_index = shard_index;
    out.tensors.push_back(std::move(t));
  }
  // GGUF tensor offsets are relative to the aligned start of the tensor-data
  // section.
  std::uint64_t alignment = 32;
  if (auto it = out.metadata.find("general.alignment");
      it != out.metadata.end()) {
    if (auto p = std::get_if<std::uint64_t>(&it->second.scalar))
      alignment = *p;
    else
      throw std::runtime_error("general.alignment must be an unsigned integer");
  }
  if (alignment == 0 || (alignment & (alignment - 1)) != 0 || alignment > 4096)
    throw std::runtime_error("Invalid GGUF alignment");
  out.alignment = alignment;
  out.data_offset = align_up(c.position(), alignment);
  if (out.data_offset > file->size())
    throw std::runtime_error("GGUF tensor data section starts beyond EOF");
  for (auto &t : out.tensors) {
    if (t.relative_offset % alignment != 0)
      throw std::runtime_error("Unaligned tensor offset: " + t.name);
    if (t.relative_offset >
        std::numeric_limits<std::uint64_t>::max() - out.data_offset)
      throw std::runtime_error("Tensor offset overflow");
    t.absolute_offset = out.data_offset + t.relative_offset;
    if (t.absolute_offset > file->size())
      throw std::runtime_error("Tensor starts beyond EOF: " + t.name);
    if (t.storage_bytes && !file->contains(t.absolute_offset, t.storage_bytes))
      throw std::runtime_error("Tensor data exceeds shard bounds: " + t.name);
    log(LogLevel::debug, "GGUF",
        "tensor=" + t.name + " type=" + std::to_string(t.ggml_type) +
            " offset=" + std::to_string(t.absolute_offset) +
            " bytes=" + std::to_string(t.storage_bytes));
  }
  // Validate known tensor ranges do not overlap. Unknown encodings are
  // bounded by the next tensor offset (or EOF) and remain zero-copy views.
  std::vector<const TensorInfo*> ordered;
  ordered.reserve(out.tensors.size());
  for (const auto& parsed : out.tensors) ordered.push_back(&parsed);
  std::sort(ordered.begin(), ordered.end(), [](auto* a, auto* b) { return a->absolute_offset < b->absolute_offset; });
  for (std::size_t i = 0; i < ordered.size(); ++i) {
    const auto* t = ordered[i];
    if (i > 0 && ordered[i - 1]->absolute_offset == t->absolute_offset)
      throw std::runtime_error("Multiple tensors share the same data offset: " + t->name);
    const auto end = t->storage_bytes ? t->absolute_offset + t->storage_bytes
        : (i + 1 < ordered.size() ? ordered[i + 1]->absolute_offset : file->size());
    if (end > file->size() || (i + 1 < ordered.size() && end > ordered[i + 1]->absolute_offset))
      throw std::runtime_error("Overlapping or out-of-bounds tensor range: " + t->name);
  }
  log(LogLevel::info, "GGUF",
      "data_offset=" + std::to_string(out.data_offset) +
          " alignment=" + std::to_string(alignment));
  return out;
}
std::string value_to_string(const MetadataValue &v) {
  if (v.type == ValueType::array)
    return "array[" + std::to_string(v.array.size()) + "]";
  if (auto p = std::get_if<std::string>(&v.scalar))
    return *p;
  if (auto p = std::get_if<bool>(&v.scalar))
    return *p ? "true" : "false";
  if (auto p = std::get_if<std::uint64_t>(&v.scalar))
    return std::to_string(*p);
  if (auto p = std::get_if<std::int64_t>(&v.scalar))
    return std::to_string(*p);
  if (auto p = std::get_if<double>(&v.scalar))
    return std::to_string(*p);
  return "?";
}
} // namespace bluey::detail::gguf
