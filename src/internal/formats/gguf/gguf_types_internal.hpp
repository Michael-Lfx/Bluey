#pragma once
#include "bluey/model_info.hpp"
#include "internal/platform/mapped_file.hpp"
namespace bluey::detail::gguf {
using ValueType = MetadataType;
using MetadataValue = bluey::MetadataValue;
using Metadata = bluey::Metadata;
using TensorInfo = bluey::TensorDescriptor;
struct ParsedTensor { TensorInfo descriptor; MappedFilePtr backing_file; };
}
