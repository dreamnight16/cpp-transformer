#include "test_main.h"

#include "ct/model.h"
#include "ct/tensor_file.h"
#include "ct/tokenizer.h"

#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

std::vector<int64_t> parse_tokens(const std::string& text) {
  std::istringstream stream(text);
  std::vector<int64_t> tokens;
  int64_t value = 0;
  while (stream >> value) tokens.push_back(value);
  return tokens;
}

ct::Tensor fixture(const ct::TensorFile& file, const char* name) {
  const auto it = file.tensors.find(name);
  if (it == file.tensors.end()) throw std::runtime_error(std::string("missing golden tensor: ") + name);
  return it->second;
}

}  // namespace

CT_TEST(model_loads_expected_geometry) {
  ct::GPTModel model = ct::GPTModel::load(std::string(CT_SOURCE_DIR) + "/data/tiny.ctf");
  CHECK(model.config().vocab_size == 64);
  CHECK(model.config().block_size == 32);
  CHECK(model.config().n_layer == 2);
  CHECK(model.config().n_head == 2);
  CHECK(model.config().n_embd == 32);
  CHECK(model.parameter_count() > 0);
}

CT_TEST(model_matches_pytorch_reference) {
  ct::GPTModel model = ct::GPTModel::load(std::string(CT_SOURCE_DIR) + "/data/tiny.ctf");
  const ct::TensorFile golden = ct::read_tensor_file(std::string(CT_SOURCE_DIR) + "/data/golden/tiny.ctf");
  const std::vector<int64_t> tokens = parse_tokens(golden.meta.at("tokens"));
  CHECK(tokens.size() == 6);

  ct::ForwardTrace trace;
  const ct::Tensor logits = model.forward(tokens, 1, nullptr, &trace);
  CHECK(logits.shape() == std::vector<int64_t>({1, 6, 64}));
  ct::test::check_tensor_near(trace.embedding, fixture(golden, "embedding"), 2e-5f, 2e-5f, "embedding");
  ct::test::check_tensor_near(trace.layer_qkv.at(0), fixture(golden, "layer0.qkv"), 2e-4f, 2e-4f, "layer0.qkv");
  ct::test::check_tensor_near(trace.layer_attention.at(0), fixture(golden, "layer0.attention"), 2e-4f, 2e-4f,
                              "layer0.attention");
  ct::test::check_tensor_near(trace.layer_output.at(0), fixture(golden, "layer0.output"), 2e-4f, 2e-4f,
                              "layer0.output");
  ct::test::check_tensor_near(trace.layer_output.at(1), fixture(golden, "layer1.output"), 3e-4f, 3e-4f,
                              "layer1.output");
  ct::test::check_tensor_near(trace.final_normalized, fixture(golden, "final_norm"), 3e-4f, 3e-4f, "final_norm");
  ct::test::check_tensor_near(logits, fixture(golden, "logits"), 5e-4f, 5e-4f, "logits");
}

CT_TEST(tokenizer_roundtrips_utf8) {
  ct::CharTokenizer tokenizer(std::string(CT_SOURCE_DIR) + "/data/vocab.txt");
  CHECK(tokenizer.vocab_size() == 64);
  const std::string sample = "dream";
  const std::vector<int64_t> ids = tokenizer.encode(sample);
  CHECK(ids.size() == sample.size());
  CHECK(tokenizer.decode(ids) == sample);
  CHECK_THROWS(tokenizer.encode("\xC3\xA9"), std::invalid_argument);
}

CT_TEST(generate_greedy_is_deterministic_and_bounded) {
  ct::GPTModel model = ct::GPTModel::load(std::string(CT_SOURCE_DIR) + "/data/tiny.ctf");
  const std::vector<int64_t> prompt = {3, 17, 4, 0, 12};
  const std::vector<int64_t> first = ct::generate_greedy(model, prompt, 4);
  const std::vector<int64_t> second = ct::generate_greedy(model, prompt, 4);
  CHECK(first.size() == prompt.size() + 4);
  CHECK(first == second);
  for (int64_t token : first) CHECK(token >= 0 && token < model.config().vocab_size);
  CHECK(ct::generate_greedy(model, prompt, 0) == prompt);
  CHECK_THROWS(ct::generate_greedy(model, {}, 1), std::invalid_argument);
}
