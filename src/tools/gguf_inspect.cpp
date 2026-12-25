#include "edgeinfer/formats/gguf/gguf_loader.hpp"
#include "edgeinfer/platform/trace.hpp"
#include <iostream>

int main(int argc, char **argv) {
  using namespace edgeinfer;
  using namespace edgeinfer::gguf;
  if (argc < 2) {
    std::cerr
        << "Usage: edgeinfer-inspect [--trace] shard1.gguf [shard2.gguf ...]\n";
    return 2;
  }
  int first = 1;
  if (std::string_view(argv[1]) == "--trace") {
    set_log_level(LogLevel::trace);
    first = 2;
  }
  try {
    std::vector<std::filesystem::path> paths;
    for (int i = first; i < argc; ++i)
      paths.emplace_back(argv[i]);
    auto model = GgufLoader{}.load(paths);
    std::cout << "GGUF v" << model.gguf_version
              << "\nArchitecture: " << model.architecture
              << "\nShards: " << model.shards.size()
              << "\nTensors: " << model.tensors.size()
              << "\nAlignment: " << model.alignment << "\n";
    for (const auto &t : model.tensors) {
      std::cout << t.name << " shape=[";
      for (std::size_t i = 0; i < t.dimensions.size(); ++i)
        std::cout << (i ? "," : "") << t.dimensions[i];
      std::cout << "] ggml_type=" << t.ggml_type << " shard=" << t.shard_index
                << " offset=" << t.absolute_offset
                << " bytes=" << t.storage_bytes << "\n";
    }
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "GGUF load failed: " << e.what() << "\n";
    return 1;
  }
}
