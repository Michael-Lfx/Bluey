#include "bluey/tensor_catalog.hpp"
#include <algorithm>
#include <limits>
namespace bluey {
const TensorDescriptor* TensorCatalog::find(std::string_view name) const noexcept {
    auto it=std::find_if(tensors_.begin(), tensors_.end(), [&](const auto& t){return t.name==name;});
    return it==tensors_.end()?nullptr:&*it;
}
std::vector<const TensorDescriptor*> TensorCatalog::find_prefix(std::string_view prefix) const {
    std::vector<const TensorDescriptor*> result;
    for (const auto& t:tensors_) if (t.name.starts_with(prefix)) result.push_back(&t);
    return result;
}
TensorView TensorCatalog::view(std::string_view name) const {
    const auto* descriptor=find(name);
    return descriptor?view(*descriptor):TensorView{};
}
TensorView TensorCatalog::view(const TensorDescriptor& tensor) const {
    TensorView result;
    // Resolve against the catalog-owned descriptor rather than trusting a caller's
    // copy of a descriptor to supply an arbitrary mapped-file offset.
    const auto* stored = find(tensor.name);
    if (!stored || stored->shard_index != tensor.shard_index || stored->absolute_offset != tensor.absolute_offset) return result;
    const auto& descriptor = *stored;
    if (descriptor.shard_index>=mappings_.size() || descriptor.shard_index>=bases_.size() || descriptor.shard_index>=sizes_.size()) return result;
    const auto base=bases_[descriptor.shard_index];
    const auto size=sizes_[descriptor.shard_index];
    if (descriptor.absolute_offset>size) return result;
    std::uint64_t length=descriptor.storage_bytes;
    if (length==0) {
        std::uint64_t next=size;
        for (const auto& candidate:tensors_) if (candidate.shard_index==descriptor.shard_index && candidate.absolute_offset>descriptor.absolute_offset) next=std::min(next,candidate.absolute_offset);
        length=next-descriptor.absolute_offset;
    }
    if (length>size-descriptor.absolute_offset || length>static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) return result;
    result.owner_=mappings_[descriptor.shard_index];
    result.bytes_=std::span<const std::byte>(base+static_cast<std::size_t>(descriptor.absolute_offset), static_cast<std::size_t>(length));
    return result;
}
}
