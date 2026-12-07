#include "ct/tensor.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace ct {

struct Tensor::Buffer {
  std::vector<float> values;
};

namespace {

std::string shape_to_string(const std::vector<int64_t>& shape) {
  std::string out = "[";
  for (size_t i = 0; i < shape.size(); ++i) {
    if (i != 0) out += ", ";
    out += std::to_string(shape[i]);
  }
  out += "]";
  return out;
}

}  // namespace

Tensor::~Tensor() = default;
Tensor::Tensor(const Tensor&) = default;
Tensor& Tensor::operator=(const Tensor&) = default;
Tensor::Tensor(Tensor&&) noexcept = default;
Tensor& Tensor::operator=(Tensor&&) noexcept = default;

int64_t Tensor::checked_numel(const std::vector<int64_t>& shape) {
  int64_t total = 1;
  for (int64_t d : shape) {
    if (d < 0) throw std::invalid_argument("tensor shape has a negative dimension");
    if (d != 0 && total > (INT64_MAX / d)) throw std::invalid_argument("tensor shape overflows int64");
    total *= d;
  }
  return total;
}

std::vector<int64_t> Tensor::contiguous_strides(const std::vector<int64_t>& shape) {
  std::vector<int64_t> strides(shape.size(), 1);
  int64_t acc = 1;
  for (int64_t i = static_cast<int64_t>(shape.size()) - 1; i >= 0; --i) {
    strides[static_cast<size_t>(i)] = acc;
    acc *= shape[static_cast<size_t>(i)];
  }
  return strides;
}

Tensor Tensor::from_data(std::vector<int64_t> shape, std::vector<float> data) {
  const int64_t numel = checked_numel(shape);
  if (static_cast<int64_t>(data.size()) != numel) {
    throw std::invalid_argument("from_data: got " + std::to_string(data.size()) + " values for shape " +
                                shape_to_string(shape));
  }
  Tensor t;
  t.buffer_ = std::make_shared<Buffer>();
  t.buffer_->values = std::move(data);
  t.shape_ = std::move(shape);
  t.strides_ = contiguous_strides(t.shape_);
  return t;
}

Tensor Tensor::zeros(std::vector<int64_t> shape) {
  const int64_t numel = checked_numel(shape);
  return from_data(std::move(shape), std::vector<float>(static_cast<size_t>(numel), 0.0f));
}

int64_t Tensor::size() const {
  if (!buffer_) return 0;
  int64_t total = 1;
  for (int64_t d : shape_) total *= d;
  return total;
}

int64_t Tensor::dim(int64_t axis) const {
  if (axis < 0) axis += rank();
  if (axis < 0 || axis >= rank()) throw std::out_of_range("tensor axis out of range");
  return shape_[static_cast<size_t>(axis)];
}

bool Tensor::is_contiguous() const {
  int64_t expected = 1;
  for (int64_t i = rank() - 1; i >= 0; --i) {
    if (shape_[static_cast<size_t>(i)] != 1 && strides_[static_cast<size_t>(i)] != expected) return false;
    expected *= shape_[static_cast<size_t>(i)];
  }
  return true;
}

float* Tensor::data() {
  if (!buffer_) return nullptr;
  return buffer_->values.data() + offset_;
}

const float* Tensor::data() const {
  if (!buffer_) return nullptr;
  return buffer_->values.data() + offset_;
}

float Tensor::at(const std::vector<int64_t>& index) const {
  if (static_cast<int64_t>(index.size()) != rank()) {
    throw std::invalid_argument("at(): index rank does not match tensor rank");
  }
  int64_t off = 0;
  for (size_t i = 0; i < index.size(); ++i) {
    const int64_t idx = index[i];
    if (idx < 0 || idx >= shape_[i]) throw std::out_of_range("at(): index out of range");
    off += idx * strides_[i];
  }
  return data()[off];
}

float& Tensor::at(const std::vector<int64_t>& index) {
  if (static_cast<int64_t>(index.size()) != rank()) {
    throw std::invalid_argument("at(): index rank does not match tensor rank");
  }
  int64_t off = 0;
  for (size_t i = 0; i < index.size(); ++i) {
    const int64_t idx = index[i];
    if (idx < 0 || idx >= shape_[i]) throw std::out_of_range("at(): index out of range");
    off += idx * strides_[i];
  }
  return data()[off];
}

float Tensor::at(std::initializer_list<int64_t> index) const {
  return at(std::vector<int64_t>(index));
}

float& Tensor::at(std::initializer_list<int64_t> index) {
  return at(std::vector<int64_t>(index));
}

void Tensor::init_view(std::vector<int64_t> shape, std::vector<int64_t> strides, int64_t offset) {
  shape_ = std::move(shape);
  strides_ = std::move(strides);
  offset_ = offset;
  view_ = true;
}

Tensor Tensor::reshape(std::vector<int64_t> shape) const {
  if (checked_numel(shape) != size()) {
    throw std::invalid_argument("reshape: element count mismatch");
  }
  if (!is_contiguous()) throw std::invalid_argument("reshape: tensor is not contiguous; clone first");
  Tensor view = *this;
  view.init_view(std::move(shape), contiguous_strides(shape), offset_);
  return view;
}

Tensor Tensor::transpose(int64_t axis0, int64_t axis1) const {
  if (axis0 < 0) axis0 += rank();
  if (axis1 < 0) axis1 += rank();
  if (axis0 < 0 || axis0 >= rank() || axis1 < 0 || axis1 >= rank()) {
    throw std::out_of_range("transpose: axis out of range");
  }
  Tensor view = *this;
  std::swap(view.shape_[static_cast<size_t>(axis0)], view.shape_[static_cast<size_t>(axis1)]);
  std::swap(view.strides_[static_cast<size_t>(axis0)], view.strides_[static_cast<size_t>(axis1)]);
  view.view_ = true;
  return view;
}

Tensor Tensor::slice(int64_t axis, int64_t begin, int64_t end) const {
  if (axis < 0) axis += rank();
  if (axis < 0 || axis >= rank()) throw std::out_of_range("slice: axis out of range");
  const int64_t extent = shape_[static_cast<size_t>(axis)];
  if (begin < 0 || end < begin || end > extent) throw std::out_of_range("slice: invalid range");
  Tensor view = *this;
  view.shape_[static_cast<size_t>(axis)] = end - begin;
  view.offset_ += begin * strides_[static_cast<size_t>(axis)];
  view.view_ = true;
  return view;
}

Tensor Tensor::clone() const {
  Tensor out = zeros(shape_);
  const int64_t total = size();
  for (int64_t flat = 0; flat < total; ++flat) {
    int64_t rem = flat;
    int64_t src_off = 0;
    for (int64_t d = rank() - 1; d >= 0; --d) {
      const int64_t idx = rem % shape_[static_cast<size_t>(d)];
      rem /= shape_[static_cast<size_t>(d)];
      src_off += idx * strides_[static_cast<size_t>(d)];
    }
    out.data()[flat] = data()[src_off];
  }
  return out;
}

Tensor Tensor::broadcast_to(const std::vector<int64_t>& shape) const {
  if (shape.size() < shape_.size()) {
    throw std::invalid_argument("broadcast_to: target rank is smaller than source rank");
  }
  const size_t lead = shape.size() - shape_.size();
  std::vector<int64_t> src_shape(shape.size(), 1);
  for (size_t i = 0; i < shape_.size(); ++i) src_shape[lead + i] = shape_[i];
  for (size_t i = 0; i < shape.size(); ++i) {
    if (src_shape[i] != shape[i] && src_shape[i] != 1) {
      throw std::invalid_argument("broadcast_to: dimension " + std::to_string(i) + " cannot expand from " +
                                  std::to_string(src_shape[i]) + " to " + std::to_string(shape[i]));
    }
  }
  Tensor out = zeros(shape);
  const int64_t total = out.size();
  for (int64_t flat = 0; flat < total; ++flat) {
    int64_t rem = flat;
    int64_t src_off = 0;
    for (int64_t d = static_cast<int64_t>(shape.size()) - 1; d >= 0; --d) {
      const size_t axis = static_cast<size_t>(d);
      const int64_t idx = rem % shape[axis];
      rem /= shape[axis];
      if (d >= static_cast<int64_t>(lead) && src_shape[axis] != 1) {
        src_off += idx * strides_[axis - lead];
      }
    }
    out.data()[flat] = data()[src_off];
  }
  return out;
}

}  // namespace ct
