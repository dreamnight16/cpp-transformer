#pragma once

#include <cstdint>
#include <initializer_list>
#include <memory>
#include <vector>

namespace ct {

// A strided multi-dimensional float tensor.
//
// A Tensor either owns a buffer or shares one with another Tensor. reshape(),
// transpose() and slice() return views: they alias the same storage and keep it
// alive, so the buffer outlives the Tensor it was created from. Views are
// writable; a write through a view is visible through every Tensor sharing that
// storage. clone() produces an independent contiguous copy.
class Tensor {
 public:
  Tensor() = default;
  ~Tensor();
  Tensor(const Tensor&);
  Tensor& operator=(const Tensor&);
  Tensor(Tensor&&) noexcept;
  Tensor& operator=(Tensor&&) noexcept;

  static Tensor from_data(std::vector<int64_t> shape, std::vector<float> data);
  static Tensor zeros(std::vector<int64_t> shape);

  int64_t rank() const { return static_cast<int64_t>(shape_.size()); }
  const std::vector<int64_t>& shape() const { return shape_; }
  const std::vector<int64_t>& strides() const { return strides_; }
  int64_t offset() const { return offset_; }
  int64_t size() const;
  int64_t dim(int64_t axis) const;
  bool is_contiguous() const;
  bool is_view() const { return view_; }
  bool empty() const { return buffer_ == nullptr; }

  // Pointer to the first logical element. The pointer stays valid while any
  // Tensor sharing the same storage is alive.
  float* data();
  const float* data() const;

  float at(std::initializer_list<int64_t> index) const;
  float& at(std::initializer_list<int64_t> index);
  float at(const std::vector<int64_t>& index) const;
  float& at(const std::vector<int64_t>& index);

  Tensor reshape(std::vector<int64_t> shape) const;
  Tensor transpose(int64_t axis0, int64_t axis1) const;
  Tensor slice(int64_t axis, int64_t begin, int64_t end) const;
  Tensor clone() const;

  // Expands singleton dimensions to `shape` following the usual right-aligned
  // broadcasting rule. The result is a contiguous, writable copy; this is not
  // a zero-stride view, so writing to it never aliases the source.
  Tensor broadcast_to(const std::vector<int64_t>& shape) const;

 private:
  struct Buffer;

  std::shared_ptr<Buffer> buffer_;
  std::vector<int64_t> shape_;
  std::vector<int64_t> strides_;
  int64_t offset_ = 0;
  bool view_ = false;

  void init_view(std::vector<int64_t> shape, std::vector<int64_t> strides, int64_t offset);
  static std::vector<int64_t> contiguous_strides(const std::vector<int64_t>& shape);
  static int64_t checked_numel(const std::vector<int64_t>& shape);
};

}  // namespace ct
