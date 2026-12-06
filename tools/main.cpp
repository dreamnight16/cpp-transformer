#include "ct/model.h"
#include "ct/tokenizer.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

namespace {

int usage() {
  std::cerr << "usage:\n"
            << "  ct_cli info <model.ctf>\n"
            << "  ct_cli generate <model.ctf> <vocab.txt> <prompt> [max_new_tokens]\n"
            << "  ct_cli bench <model.ctf> [iterations]\n";
  return 2;
}

int64_t parse_int(const char* text, const char* what) {
  try {
    size_t used = 0;
    const long long value = std::stoll(text, &used);
    if (used != std::string(text).size()) throw std::invalid_argument("trailing characters");
    return value;
  } catch (const std::exception&) {
    throw std::invalid_argument(std::string("invalid ") + what + ": " + text);
  }
}

double seconds_since(std::chrono::steady_clock::time_point start) {
  const auto end = std::chrono::steady_clock::now();
  return std::chrono::duration<double>(end - start).count();
}

void report_times(std::vector<double> samples, const char* label) {
  std::sort(samples.begin(), samples.end());
  const double median = samples[samples.size() / 2];
  const double best = samples.front();
  std::cout << label << ": median " << std::fixed << std::setprecision(3) << median * 1000.0
            << " ms, best " << best * 1000.0 << " ms\n";
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2) return usage();
  const std::string command = argv[1];
  try {
    if (command == "info") {
      if (argc != 3) return usage();
      const ct::GPTModel model = ct::GPTModel::load(argv[2]);
      const ct::GPTConfig& config = model.config();
      std::cout << "vocab_size " << config.vocab_size << "\n"
                << "block_size " << config.block_size << "\n"
                << "n_layer " << config.n_layer << "\n"
                << "n_head " << config.n_head << "\n"
                << "n_embd " << config.n_embd << "\n"
                << "parameters " << model.parameter_count() << "\n";
      return 0;
    }
    if (command == "generate") {
      if (argc != 5 && argc != 6) return usage();
      const ct::GPTModel model = ct::GPTModel::load(argv[2]);
      const ct::CharTokenizer tokenizer(argv[3]);
      const int64_t max_new = argc == 6 ? parse_int(argv[5], "max_new_tokens") : 8;
      const std::vector<int64_t> prompt = tokenizer.encode(argv[4]);
      if (prompt.empty()) {
        std::cerr << "prompt must not be empty\n";
        return 2;
      }
      const std::vector<int64_t> output = ct::generate_greedy(model, prompt, max_new);
      std::cout << "tokens:";
      for (int64_t token : output) std::cout << ' ' << token;
      std::cout << "\ntext: " << tokenizer.decode(output) << "\n";
      return 0;
    }
    if (command == "bench") {
      if (argc != 3 && argc != 4) return usage();
      const int64_t iterations = argc == 4 ? parse_int(argv[3], "iterations") : 20;
      if (iterations < 3) throw std::invalid_argument("iterations must be at least 3");
      const ct::GPTModel model = ct::GPTModel::load(argv[2]);
      const int64_t size = 256;
      ct::Tensor a = ct::Tensor::zeros({size, size});
      ct::Tensor b = ct::Tensor::zeros({size, size});
      for (int64_t i = 0; i < size * size; ++i) {
        a.data()[i] = static_cast<float>((i * 37) % 101) / 101.0f;
        b.data()[i] = static_cast<float>((i * 53) % 97) / 97.0f;
      }
      volatile float checksum = 0.0f;
      for (int warmup = 0; warmup < 3; ++warmup) checksum += ct::matmul(a, b).data()[0];
      std::vector<double> matmul_samples;
      for (int64_t i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        ct::Tensor out = ct::matmul(a, b);
        matmul_samples.push_back(seconds_since(start));
        checksum += out.data()[0];
      }
      const double gflops = 2.0 * static_cast<double>(size) * static_cast<double>(size) * static_cast<double>(size) /
                            1e9;
      std::sort(matmul_samples.begin(), matmul_samples.end());
      const double median_matmul = matmul_samples[matmul_samples.size() / 2];
      std::cout << "matmul " << size << "x" << size << "x" << size << ": median " << std::fixed
                << std::setprecision(3) << median_matmul * 1000.0 << " ms, " << gflops / median_matmul << " GFLOP/s\n";

      const int64_t context = model.config().block_size;
      std::vector<int64_t> tokens(static_cast<size_t>(context), 1);
      for (int warmup = 0; warmup < 3; ++warmup) checksum += model.forward(tokens, 1).data()[0];
      std::vector<double> forward_samples;
      for (int64_t i = 0; i < iterations; ++i) {
        const auto start = std::chrono::steady_clock::now();
        ct::Tensor logits = model.forward(tokens, 1);
        forward_samples.push_back(seconds_since(start));
        checksum += logits.data()[0];
      }
      std::sort(forward_samples.begin(), forward_samples.end());
      const double median_forward = forward_samples[forward_samples.size() / 2];
      std::cout << "forward " << context << " tokens: median " << std::fixed << std::setprecision(3)
                << median_forward * 1000.0 << " ms, " << static_cast<double>(context) / median_forward
                << " tokens/s\n";
      std::cout << "threads " << std::thread::hardware_concurrency() << ", checksum " << checksum << "\n";
      return 0;
    }
    return usage();
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
