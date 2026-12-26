#pragma once
#include "bluey/model_info.hpp"
#include <cstddef>
#include <memory>
#include <cstddef>
#include <span>
#include <string_view>
#include <vector>

namespace bluey {
class TensorView final {
public:
    TensorView() = default;
    [[nodiscard]] std::span<const std::byte> bytes() const noexcept { return bytes_; }
    [[nodiscard]] bool valid() const noexcept { return owner_ != nullptr; }
private:
    friend class TensorCatalog;
    std::shared_ptr<const void> owner_;
    std::span<const std::byte> bytes_{};
};
class TensorCatalog final {
public:
    TensorCatalog() = default;
    [[nodiscard]] std::size_t size() const noexcept { return tensors_.size(); }
    [[nodiscard]] const TensorDescriptor* find(std::string_view name) const noexcept;
    [[nodiscard]] std::vector<const TensorDescriptor*> find_prefix(std::string_view prefix) const;
    [[nodiscard]] TensorView view(std::string_view name) const;
    [[nodiscard]] TensorView view(const TensorDescriptor& tensor) const;
private:
    friend class GgufLoader;
    std::vector<TensorDescriptor> tensors_;
    std::vector<std::shared_ptr<const void>> mappings_;
    std::vector<const std::byte*> bases_;
    std::vector<std::uint64_t> sizes_;
};
struct LoadedModel {
    ModelInfo info;
    std::shared_ptr<const TensorCatalog> tensors;
};
} // namespace bluey
