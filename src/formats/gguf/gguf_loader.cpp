#include "bluey/gguf_loader.hpp"
#include "bluey/logging.hpp"
#include "internal/formats/gguf/gguf_reader.hpp"
#include "internal/platform/mapped_file.hpp"
#include <stdexcept>
#include <variant>
#include <limits>
#include <unordered_set>

namespace bluey {
namespace {
bool metadata_value_equal(const MetadataValue& a, const MetadataValue& b) {
    if (a.type != b.type || a.scalar != b.scalar || a.array.size() != b.array.size()) return false;
    for (std::size_t i=0; i<a.array.size(); ++i) if (!metadata_value_equal(a.array[i], b.array[i])) return false;
    return true;
}
bool metadata_equal(const Metadata& a, const Metadata& b) {
    if (a.size() != b.size()) return false;
    for (const auto& [key, value] : a) { auto it=b.find(key); if (it==b.end() || !metadata_value_equal(value, it->second)) return false; }
    return true;
}
}
GgufLoader::GgufLoader(LoadOptions options) : options_(options) {
    if (!options_.max_metadata_entries || !options_.max_tensors || !options_.max_string_bytes || !options_.max_metadata_array_items || !options_.max_tensor_dimensions)
        throw std::invalid_argument("GGUF load limits must be non-zero");
}
LoadedModel GgufLoader::load(const std::vector<std::filesystem::path>& paths) const {
    BLUEY_TRACE_SCOPE("GGUF", "load_model");
    if (paths.empty()) throw std::invalid_argument("At least one GGUF shard path is required");
    const detail::gguf::ReaderLimits limits{options_.max_metadata_entries, options_.max_tensors, options_.max_string_bytes, options_.max_metadata_array_items, options_.max_tensor_dimensions};
    detail::gguf::GgufReader reader(limits);
    LoadedModel loaded;
    auto catalog = std::make_shared<TensorCatalog>();
    std::unordered_set<std::string> names;
    for (std::size_t i=0; i<paths.size(); ++i) {
        BLUEY_LOG_INFO("GGUF", "Opening shard " + std::to_string(i) + ": " + paths[i].string());
        if (i > static_cast<std::size_t>(std::numeric_limits<std::uint32_t>::max()))
            throw std::runtime_error("Too many GGUF shards for the current descriptor format");
        auto file = std::make_shared<MappedFile>(paths[i]);
        auto parsed = reader.read(file, static_cast<std::uint32_t>(i));
        if (parsed.tensors.size() > options_.max_tensors - loaded.info.tensors.size())
            throw std::runtime_error("Total GGUF tensor count exceeds configured limit");
        if (i==0) {
            loaded.info.gguf_version = parsed.version;
            loaded.info.metadata = parsed.metadata;
            loaded.info.alignment = parsed.alignment;
            if (auto it=loaded.info.metadata.find("general.architecture"); it!=loaded.info.metadata.end())
                loaded.info.architecture = detail::gguf::value_to_string(it->second);
        } else {
            if (parsed.version != loaded.info.gguf_version || parsed.alignment != loaded.info.alignment)
                throw std::runtime_error("GGUF shard version/alignment mismatch");
            // Split GGUF shards must describe the same model, not merely share a version.
            if (!metadata_equal(loaded.info.metadata, parsed.metadata))
                throw std::runtime_error("GGUF shard metadata mismatch");
        }
        const auto count = parsed.tensors.size();
        for (auto& tensor : parsed.tensors) {
            if (options_.strict_duplicate_tensor_names && !names.insert(tensor.name).second)
                throw std::runtime_error("Duplicate tensor across GGUF shards: " + tensor.name);
            loaded.info.tensors.push_back(tensor);
            catalog->tensors_.push_back(std::move(tensor));
        }
        loaded.info.shards.push_back({paths[i].string(), parsed.data_offset, file->size(), count});
        catalog->mappings_.push_back(file);
        catalog->bases_.push_back(file->data());
        catalog->sizes_.push_back(file->size());
    }
    loaded.tensors = std::move(catalog);
    BLUEY_LOG_INFO("GGUF", "Loaded architecture=" + (loaded.info.architecture.empty()?"unknown":loaded.info.architecture) + " shards=" + std::to_string(loaded.info.shards.size()) + " tensors=" + std::to_string(loaded.info.tensors.size()));
    return loaded;
}
} // namespace bluey
