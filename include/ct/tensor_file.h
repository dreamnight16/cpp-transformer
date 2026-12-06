#pragma once

#include "ct/tensor.h"

#include <map>
#include <string>

namespace ct {

// Container for named float32 tensors plus string metadata, used for model
// weights and reference fixtures. Layout is little-endian; see docs/formats.md.
struct TensorFile {
  std::map<std::string, std::string> meta;
  std::map<std::string, Tensor> tensors;
};

TensorFile read_tensor_file(const std::string& path);
void write_tensor_file(const std::string& path, const std::map<std::string, std::string>& meta,
                       const std::map<std::string, Tensor>& tensors);

}  // namespace ct
