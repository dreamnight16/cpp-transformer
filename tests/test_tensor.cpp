#include "test_main.h"

#include "ct/ops.h"
#include "ct/tensor.h"

#include <stdexcept>
#include <vector>

using ct::Tensor;

CT_TEST(tensor_from_data_exposes_shape_and_values) {
  Tensor t = Tensor::from_data({2, 3}, {0, 1, 2, 3, 4, 5});
  CHECK(t.rank() == 2);
  CHECK(t.dim(0) == 2);
  CHECK(t.dim(1) == 3);
  CHECK(t.size() == 6);
  CHECK(t.is_contiguous());
  CHECK(!t.is_view());
  CHECK(t.strides() == std::vector<int64_t>({3, 1}));
  CHECK_NEAR(t.at({1, 2}), 5.0f, 0.0f);
}

CT_TEST(tensor_reshape_aliases_storage) {
  Tensor owner = Tensor::from_data({2, 3}, {0, 1, 2, 3, 4, 5});
  Tensor view = owner.reshape({3, 2});
  CHECK(view.is_view());
  CHECK(view.shape() == std::vector<int64_t>({3, 2}));
  CHECK_NEAR(view.at({1, 1}), 3.0f, 0.0f);
  owner.data()[3] = 42.0f;
  CHECK_NEAR(view.at({1, 1}), 42.0f, 0.0f);
  view.at({0, 0}) = 7.0f;
  CHECK_NEAR(owner.at({0, 0}), 7.0f, 0.0f);
}

CT_TEST(tensor_view_keeps_storage_alive) {
  Tensor view;
  {
    Tensor owner = Tensor::from_data({4}, {1, 2, 3, 4});
    view = owner.slice(0, 1, 3);
  }
  CHECK(view.is_view());
  CHECK(view.shape() == std::vector<int64_t>({2}));
  CHECK_NEAR(view.at({0}), 2.0f, 0.0f);
  CHECK_NEAR(view.at({1}), 3.0f, 0.0f);
}

CT_TEST(tensor_transpose_reports_strides) {
  Tensor t = Tensor::from_data({2, 3}, {0, 1, 2, 3, 4, 5});
  Tensor tt = t.transpose(0, 1);
  CHECK(tt.shape() == std::vector<int64_t>({3, 2}));
  CHECK(tt.strides() == std::vector<int64_t>({1, 3}));
  CHECK(!tt.is_contiguous());
  CHECK_NEAR(tt.at({2, 1}), 5.0f, 0.0f);
  CHECK_THROWS(tt.reshape({6}), std::invalid_argument);
}

CT_TEST(tensor_slice_tracks_offset) {
  Tensor t = Tensor::from_data({4, 4}, {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15});
  Tensor s = t.slice(1, 1, 3);
  CHECK(s.offset() == 1);
  CHECK(s.shape() == std::vector<int64_t>({4, 2}));
  CHECK_NEAR(s.at({2, 0}), 9.0f, 0.0f);
  CHECK_THROWS(t.slice(0, 2, 1), std::out_of_range);
}

CT_TEST(tensor_clone_is_contiguous_and_writable) {
  Tensor t = Tensor::from_data({2, 3}, {0, 1, 2, 3, 4, 5});
  Tensor tt = t.transpose(0, 1);
  Tensor copy = tt.clone();
  CHECK(copy.is_contiguous());
  CHECK(!copy.is_view());
  copy.data()[0] = 9.0f;
  CHECK_NEAR(copy.at({0, 0}), 9.0f, 0.0f);
  CHECK_NEAR(t.at({0, 0}), 0.0f, 0.0f);
}

CT_TEST(tensor_rejects_bad_shapes) {
  CHECK_THROWS(Tensor::from_data({2, 2}, {1, 2, 3}), std::invalid_argument);
  CHECK_THROWS(Tensor::zeros({-1, 2}), std::invalid_argument);
  Tensor t = Tensor::zeros({2, 2});
  CHECK_THROWS(t.at({2, 0}), std::out_of_range);
}
