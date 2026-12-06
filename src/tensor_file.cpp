#include "ct/tensor_file.h"

#include <cstdint>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>

namespace ct {
namespace {

constexpr char kMagic[4] = {'C', 'T', 'F', '1'};
constexpr uint32_t kMaxMetaBytes = 1u << 20;
constexpr uint32_t kMaxNameBytes = 256;
constexpr uint32_t kMaxTensors = 4096;
constexpr uint8_t kMaxRank = 8;

class Reader {
 public:
  explicit Reader(const std::string& path) : path_(path), in_(path, std::ios::binary) {
    if (!in_) throw std::runtime_error("cannot open tensor file: " + path);
  }

  void read_bytes(char* dst, size_t n) {
    in_.read(dst, static_cast<std::streamsize>(n));
    if (!in_ || static_cast<size_t>(in_.gcount()) != n) {
      throw std::runtime_error("truncated tensor file: " + path_);
    }
  }

  uint8_t u8() {
    uint8_t v = 0;
    read_bytes(reinterpret_cast<char*>(&v), 1);
    return v;
  }

  uint16_t u16() {
    uint8_t b[2];
    read_bytes(reinterpret_cast<char*>(b), 2);
    return static_cast<uint16_t>(b[0] | (static_cast<uint16_t>(b[1]) << 8));
  }

  uint32_t u32() {
    uint8_t b[4];
    read_bytes(reinterpret_cast<char*>(b), 4);
    return static_cast<uint32_t>(b[0]) | (static_cast<uint32_t>(b[1]) << 8) |
           (static_cast<uint32_t>(b[2]) << 16) | (static_cast<uint32_t>(b[3]) << 24);
  }

  uint64_t u64() {
    uint64_t v = 0;
    for (int i = 0; i < 8; ++i) v |= static_cast<uint64_t>(u8()) << (8 * i);
    return v;
  }

  float f32() {
    const uint32_t bits = u32();
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
  }

 private:
  std::string path_;
  std::ifstream in_;
};

void write_u16(std::ofstream& out, uint16_t v) {
  char b[2] = {static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff)};
  out.write(b, 2);
}

void write_u32(std::ofstream& out, uint32_t v) {
  char b[4] = {static_cast<char>(v & 0xff), static_cast<char>((v >> 8) & 0xff),
               static_cast<char>((v >> 16) & 0xff), static_cast<char>((v >> 24) & 0xff)};
  out.write(b, 4);
}

void write_u64(std::ofstream& out, uint64_t v) {
  for (int i = 0; i < 8; ++i) {
    const char b = static_cast<char>((v >> (8 * i)) & 0xff);
    out.write(&b, 1);
  }
}

void write_f32(std::ofstream& out, float v) {
  uint32_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  write_u32(out, bits);
}

uint64_t checked_numel(uint8_t rank, const uint64_t* dims, const std::string& name) {
  uint64_t total = 1;
  for (uint8_t i = 0; i < rank; ++i) {
    if (dims[i] > (UINT64_MAX / total)) throw std::runtime_error("tensor shape overflows: " + name);
    total *= dims[i];
  }
  return total;
}

}  // namespace

TensorFile read_tensor_file(const std::string& path) {
  Reader reader(path);
  char magic[4];
  reader.read_bytes(magic, 4);
  if (std::memcmp(magic, kMagic, 4) != 0) throw std::runtime_error("bad tensor file magic: " + path);

  const uint32_t meta_bytes = reader.u32();
  if (meta_bytes > kMaxMetaBytes) throw std::runtime_error("metadata too large: " + path);
  std::string meta(meta_bytes, '\0');
  if (meta_bytes != 0) reader.read_bytes(meta.data(), meta_bytes);

  TensorFile file;
  size_t pos = 0;
  while (pos < meta.size()) {
    const size_t end = meta.find('\n', pos);
    const std::string line = meta.substr(pos, end == std::string::npos ? std::string::npos : end - pos);
    pos = end == std::string::npos ? meta.size() : end + 1;
    if (line.empty()) continue;
    const size_t eq = line.find('=');
    if (eq == std::string::npos) throw std::runtime_error("malformed metadata line: " + line);
    file.meta[line.substr(0, eq)] = line.substr(eq + 1);
  }

  const uint32_t count = reader.u32();
  if (count > kMaxTensors) throw std::runtime_error("too many tensors: " + path);
  for (uint32_t i = 0; i < count; ++i) {
    const uint16_t name_bytes = reader.u16();
    if (name_bytes == 0 || name_bytes > kMaxNameBytes) throw std::runtime_error("invalid tensor name length");
    std::string name(name_bytes, '\0');
    reader.read_bytes(name.data(), name_bytes);
    const uint8_t rank = reader.u8();
    if (rank > kMaxRank) throw std::runtime_error("tensor rank too large: " + name);
    std::vector<int64_t> shape(rank);
    uint64_t dims[kMaxRank] = {0};
    for (uint8_t d = 0; d < rank; ++d) {
      const uint64_t extent = reader.u64();
      if (extent > static_cast<uint64_t>(std::numeric_limits<int64_t>::max())) {
        throw std::runtime_error("tensor dimension too large: " + name);
      }
      shape[d] = static_cast<int64_t>(extent);
      dims[d] = extent;
    }
    const uint64_t numel = checked_numel(rank, dims, name);
    if (numel > (1ull << 28)) throw std::runtime_error("tensor is unreasonably large: " + name);
    const uint32_t data_bytes = reader.u32();
    if (data_bytes != numel * sizeof(float)) throw std::runtime_error("tensor byte count mismatch: " + name);
    std::vector<float> values(static_cast<size_t>(numel));
    for (uint64_t v = 0; v < numel; ++v) values[static_cast<size_t>(v)] = reader.f32();
    if (!file.tensors.emplace(name, Tensor::from_data(std::move(shape), std::move(values))).second) {
      throw std::runtime_error("duplicate tensor name: " + name);
    }
  }
  return file;
}

void write_tensor_file(const std::string& path, const std::map<std::string, std::string>& meta,
                       const std::map<std::string, Tensor>& tensors) {
  std::string meta_block;
  for (const auto& [key, value] : meta) meta_block += key + "=" + value + "\n";
  if (meta_block.size() > kMaxMetaBytes) throw std::runtime_error("metadata too large");

  std::ofstream out(path, std::ios::binary | std::ios::trunc);
  if (!out) throw std::runtime_error("cannot write tensor file: " + path);
  out.write(kMagic, 4);
  write_u32(out, static_cast<uint32_t>(meta_block.size()));
  out.write(meta_block.data(), static_cast<std::streamsize>(meta_block.size()));
  write_u32(out, static_cast<uint32_t>(tensors.size()));
  for (const auto& [name, tensor] : tensors) {
    if (!tensor.is_contiguous()) throw std::runtime_error("cannot store non-contiguous tensor: " + name);
    if (name.size() > kMaxNameBytes) throw std::runtime_error("tensor name too long: " + name);
    write_u16(out, static_cast<uint16_t>(name.size()));
    out.write(name.data(), static_cast<std::streamsize>(name.size()));
    const uint8_t rank = static_cast<uint8_t>(tensor.rank());
    if (rank > kMaxRank) throw std::runtime_error("tensor rank too large: " + name);
    out.put(static_cast<char>(rank));
    for (int64_t d : tensor.shape()) write_u64(out, static_cast<uint64_t>(d));
    const uint64_t numel = static_cast<uint64_t>(tensor.size());
    if (numel > std::numeric_limits<uint32_t>::max() / sizeof(float)) {
      throw std::runtime_error("tensor too large to store: " + name);
    }
    write_u32(out, static_cast<uint32_t>(numel * sizeof(float)));
    for (uint64_t i = 0; i < numel; ++i) write_f32(out, tensor.data()[i]);
  }
  if (!out) throw std::runtime_error("failed while writing tensor file: " + path);
}

}  // namespace ct
