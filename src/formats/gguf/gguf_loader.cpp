#include "edgeinfer/formats/gguf/gguf_loader.hpp"
#include "edgeinfer/platform/trace.hpp"
#include <algorithm>
#include <stdexcept>
#include <unordered_set>

namespace edgeinfer::gguf {
GgufLoader::GgufLoader(LoadOptions options) : options_(options) {}

ModelInfo
GgufLoader::load(const std::vector<std::filesystem::path> &paths) const {
  TraceScope scope("GGUF", "load_model");
  if (paths.empty())
    throw std::invalid_argument("At least one GGUF shard path is required");
  ModelInfo model;
  GgufReader reader;
  std::unordered_set<std::string> names;
  for (std::size_t i = 0; i < paths.size(); ++i) {
    log(LogLevel::info, "GGUF",
        "opening shard " + std::to_string(i) + ": " + paths[i].string());
    auto file = std::make_shared<MappedFile>(paths[i]);
    auto parsed = reader.read(file, static_cast<std::uint32_t>(i));
    if (i == 0) {
      model.gguf_version = parsed.version;
      model.metadata = parsed.metadata;
      model.alignment = parsed.alignment;
      if (auto it = model.metadata.find("general.architecture");
          it != model.metadata.end())
        model.architecture = value_to_string(it->second);
    } else {
      if (parsed.version != model.gguf_version)
        throw std::runtime_error("GGUF shard version mismatch");
    }
    for (auto &tensor : parsed.tensors) {
      if (options_.strict_duplicate_tensor_names &&
          !names.insert(tensor.name).second)
        throw std::runtime_error("Duplicate tensor across GGUF shards: " +
                                 tensor.name);
      model.tensors.push_back(std::move(tensor));
    }
    model.shards.push_back({paths[i].string(), parsed.data_offset, file->size(),
                            parsed.tensors.size()});
  }
  log(LogLevel::info, "GGUF",
      "loaded architecture=" +
          (model.architecture.empty() ? "unknown" : model.architecture) +
          " shards=" + std::to_string(model.shards.size()) +
          " tensors=" + std::to_string(model.tensors.size()));
  return model;
}
} // namespace edgeinfer::gguf
