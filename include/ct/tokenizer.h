#pragma once

#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace ct {

// Character-level tokenizer. The vocabulary file contains one UTF-8 token per
// line; ids follow line order. Unknown or malformed input is an error rather
// than a silent fallback.
class CharTokenizer {
 public:
  explicit CharTokenizer(const std::string& vocab_path);

  std::vector<int64_t> encode(const std::string& text) const;
  std::string decode(const std::vector<int64_t>& ids) const;
  int64_t vocab_size() const { return static_cast<int64_t>(id_to_token_.size()); }

 private:
  std::vector<std::string> id_to_token_;
  std::unordered_map<std::string, int64_t> token_to_id_;
};

}  // namespace ct
