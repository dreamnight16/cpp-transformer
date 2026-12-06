#include "ct/tokenizer.h"

#include <fstream>
#include <stdexcept>
#include <string>

namespace ct {
namespace {

size_t utf8_length(unsigned char first) {
  if ((first & 0x80) == 0) return 1;
  if ((first & 0xE0) == 0xC0) return 2;
  if ((first & 0xF0) == 0xE0) return 3;
  if ((first & 0xF8) == 0xF0) return 4;
  throw std::invalid_argument("text contains invalid UTF-8");
}

}  // namespace

CharTokenizer::CharTokenizer(const std::string& vocab_path) {
  std::ifstream in(vocab_path);
  if (!in) throw std::runtime_error("cannot open vocabulary: " + vocab_path);
  std::string line;
  while (std::getline(in, line)) {
    if (!line.empty() && line.back() == '\r') line.pop_back();
    if (line.empty()) throw std::runtime_error("empty token in vocabulary: " + vocab_path);
    const int64_t id = static_cast<int64_t>(id_to_token_.size());
    if (!token_to_id_.emplace(line, id).second) {
      throw std::runtime_error("duplicate token in vocabulary: " + line);
    }
    id_to_token_.push_back(line);
  }
  if (id_to_token_.empty()) throw std::runtime_error("vocabulary is empty: " + vocab_path);
}

std::vector<int64_t> CharTokenizer::encode(const std::string& text) const {
  std::vector<int64_t> ids;
  ids.reserve(text.size());
  size_t pos = 0;
  while (pos < text.size()) {
    const size_t length = utf8_length(static_cast<unsigned char>(text[pos]));
    if (pos + length > text.size()) throw std::invalid_argument("text ends inside a UTF-8 sequence");
    const std::string token = text.substr(pos, length);
    const auto it = token_to_id_.find(token);
    if (it == token_to_id_.end()) throw std::invalid_argument("token not in vocabulary: " + token);
    ids.push_back(it->second);
    pos += length;
  }
  return ids;
}

std::string CharTokenizer::decode(const std::vector<int64_t>& ids) const {
  std::string text;
  for (int64_t id : ids) {
    if (id < 0 || id >= vocab_size()) throw std::out_of_range("token id out of range");
    text += id_to_token_[static_cast<size_t>(id)];
  }
  return text;
}

}  // namespace ct
