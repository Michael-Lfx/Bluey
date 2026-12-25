#include "edgeinfer/platform/mapped_file.hpp"
#include <cerrno>
#include <stdexcept>
#include <system_error>
#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace edgeinfer {
MappedFile::MappedFile(const std::filesystem::path &path) : path_(path) {
#ifdef _WIN32
  HANDLE file =
      CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                  OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (file == INVALID_HANDLE_VALUE)
    throw std::runtime_error("CreateFile failed: " + path.string());
  file_handle_ = file;
  LARGE_INTEGER length{};
  if (!GetFileSizeEx(file, &length) || length.QuadPart <= 0) {
    CloseHandle(file);
    file_handle_ = nullptr;
    throw std::runtime_error("Cannot determine non-empty file size: " +
                             path.string());
  }
  size_ = static_cast<std::uint64_t>(length.QuadPart);
  HANDLE mapping =
      CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
  if (!mapping) {
    CloseHandle(file);
    file_handle_ = nullptr;
    throw std::runtime_error("CreateFileMapping failed");
  }
  mapping_handle_ = mapping;
  data_ = static_cast<const std::byte *>(
      MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0));
  if (!data_) {
    CloseHandle(mapping);
    CloseHandle(file);
    mapping_handle_ = nullptr;
    file_handle_ = nullptr;
    throw std::runtime_error("MapViewOfFile failed");
  }
#else
  fd_ = ::open(path.c_str(), O_RDONLY);
  if (fd_ < 0)
    throw std::system_error(errno, std::generic_category(),
                            "open " + path.string());
  struct stat st {};
  if (::fstat(fd_, &st) != 0 || st.st_size <= 0) {
    const int e = errno;
    ::close(fd_);
    fd_ = -1;
    throw std::system_error(e ? e : EINVAL, std::generic_category(),
                            "fstat/empty file " + path.string());
  }
  size_ = static_cast<std::uint64_t>(st.st_size);
  void *p = ::mmap(nullptr, static_cast<std::size_t>(size_), PROT_READ,
                   MAP_PRIVATE, fd_, 0);
  if (p == MAP_FAILED) {
    const int e = errno;
    ::close(fd_);
    fd_ = -1;
    throw std::system_error(e, std::generic_category(),
                            "mmap " + path.string());
  }
  data_ = static_cast<const std::byte *>(p);
#endif
}
MappedFile::~MappedFile() {
#ifdef _WIN32
  if (data_)
    UnmapViewOfFile(data_);
  if (mapping_handle_)
    CloseHandle(static_cast<HANDLE>(mapping_handle_));
  if (file_handle_)
    CloseHandle(static_cast<HANDLE>(file_handle_));
#else
  if (data_)
    ::munmap(const_cast<std::byte *>(data_), static_cast<std::size_t>(size_));
  if (fd_ >= 0)
    ::close(fd_);
#endif
}
bool MappedFile::contains(std::uint64_t offset,
                          std::uint64_t length) const noexcept {
  return offset <= size_ && length <= size_ - offset;
}
} // namespace edgeinfer
