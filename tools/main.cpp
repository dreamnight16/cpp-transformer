#include "ct/model.h"
#include "ct/ops.h"
#include "ct/tensor_file.h"
#include "ct/tokenizer.h"
#include "ct/train.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <string>
#include <sstream>
#include <thread>
#include <vector>

namespace {

int usage() {
  std::cerr << "usage:\n"
            << "  ct_cli info <model.ctf>\n"
            << "  ct_cli generate <model.ctf> <vocab.txt> <prompt> [max_new_tokens]\n"
            << "  ct_cli bench <model.ctf> [iterations] [--env]\n"
            << "  ct_cli bench-shapes [iterations] [--env]\n"
            << "  ct_cli train <model.ctf> <vocab.txt> <text_file> [steps] [learning_rate] [out.ctf]\n";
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

std::string read_text(const char* path) {
  std::ifstream input(path, std::ios::binary);
  if (!input) throw std::runtime_error(std::string("cannot open text file: ") + path);
  std::ostringstream buffer;
  buffer << input.rdbuf();
  return buffer.str();
}

std::map<std::string, ct::Tensor> flatten_weights(const ct::GPTWeights& weights) {
  std::map<std::string, ct::Tensor> tensors;
  tensors["tok_emb.weight"] = weights.token_embedding;
  tensors["pos_emb.weight"] = weights.position_embedding;
  for (size_t i = 0; i < weights.layers.size(); ++i) {
    const std::string prefix = "layers." + std::to_string(i) + ".";
    const ct::GPTLayerWeights& layer = weights.layers[i];
    tensors[prefix + "ln1.weight"] = layer.ln1_weight;
    tensors[prefix + "ln1.bias"] = layer.ln1_bias;
    tensors[prefix + "attn.wqkv.weight"] = layer.attn_qkv_weight;
    tensors[prefix + "attn.wqkv.bias"] = layer.attn_qkv_bias;
    tensors[prefix + "attn.proj.weight"] = layer.attn_proj_weight;
    tensors[prefix + "attn.proj.bias"] = layer.attn_proj_bias;
    tensors[prefix + "ln2.weight"] = layer.ln2_weight;
    tensors[prefix + "ln2.bias"] = layer.ln2_bias;
    tensors[prefix + "mlp.fc.weight"] = layer.mlp_fc_weight;
    tensors[prefix + "mlp.fc.bias"] = layer.mlp_fc_bias;
    tensors[prefix + "mlp.proj.weight"] = layer.mlp_proj_weight;
    tensors[prefix + "mlp.proj.bias"] = layer.mlp_proj_bias;
  }
  tensors["ln_f.weight"] = weights.ln_f_weight;
  tensors["ln_f.bias"] = weights.ln_f_bias;
  tensors["lm_head.weight"] = weights.lm_head_weight;
  tensors["lm_head.bias"] = weights.lm_head_bias;
  return tensors;
}

double parse_double(const char* text, const char* what) {
  try {
    size_t used = 0;
    const double value = std::stod(text, &used);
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

struct BenchShape {
  int64_t m;
  int64_t n;
  int64_t k;
};

std::vector<BenchShape> bench_shapes() {
  return {{64, 64, 64}, {128, 128, 128}, {256, 256, 256}, {512, 512, 512}};
}

void fill_bench_tensor(ct::Tensor& tensor, int64_t multiplier, int64_t modulus) {
  const int64_t count = tensor.size();
  for (int64_t i = 0; i < count; ++i) {
    tensor.data()[i] = static_cast<float>((i * multiplier) % modulus) / static_cast<float>(modulus);
  }
}

// Full double-precision reference for one contiguous 2D matmul. It shares no
// code with ct::matmul, so a matching sum exercises the benchmark's operands
// rather than only the timing path.
double naive_matmul_sum(const ct::Tensor& a, const ct::Tensor& b, int64_t m, int64_t n, int64_t k) {
  const float* ad = a.data();
  const float* bd = b.data();
  double sum = 0.0;
  for (int64_t i = 0; i < m; ++i) {
    for (int64_t j = 0; j < n; ++j) {
      double acc = 0.0;
      for (int64_t p = 0; p < k; ++p) {
        acc += static_cast<double>(ad[i * k + p]) * static_cast<double>(bd[p * n + j]);
      }
      sum += acc;
    }
  }
  return sum;
}

void print_bench_environment() {
  std::cout << "environment: compiler " << __VERSION__ << ", c++ " << __cplusplus
#ifdef _OPENMP
            << ", openmp on"
#else
            << ", openmp off"
#endif
            << ", hardware_threads " << std::thread::hardware_concurrency() << "\n"
            << "matmul: blas_supported " << (ct::matmul_blas_supported() ? "yes" : "no")
            << ", fallback kernel " << ct::matmul_kernel_name() << ", avx2_supported "
            << (ct::matmul_avx2_supported() ? "yes" : "no") << "\n";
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
      if (argc < 3) return usage();
      int64_t iterations = 20;
      bool have_iterations = false;
      bool show_environment = false;
      for (int i = 3; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--env") {
          show_environment = true;
          continue;
        }
        if (have_iterations) return usage();
        iterations = parse_int(argv[i], "iterations");
        have_iterations = true;
      }
      if (iterations < 3) throw std::invalid_argument("iterations must be at least 3");
      const ct::GPTModel model = ct::GPTModel::load(argv[2]);
      if (show_environment) print_bench_environment();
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
    if (command == "bench-shapes") {
      int64_t iterations = 20;
      bool have_iterations = false;
      bool show_environment = false;
      for (int i = 2; i < argc; ++i) {
        const std::string option = argv[i];
        if (option == "--env") {
          show_environment = true;
          continue;
        }
        if (have_iterations) return usage();
        iterations = parse_int(argv[i], "iterations");
        have_iterations = true;
      }
      if (iterations < 3) throw std::invalid_argument("iterations must be at least 3");
      if (show_environment) print_bench_environment();
      const std::vector<BenchShape> shapes = bench_shapes();
      std::cout << "matmul shapes: " << shapes.size() << " shapes, " << iterations
                << " measured iterations, 3 warmups, threads " << std::thread::hardware_concurrency() << "\n";
      for (const BenchShape& shape : shapes) {
        const int64_t m = shape.m;
        const int64_t n = shape.n;
        const int64_t k = shape.k;
        ct::Tensor a = ct::Tensor::zeros({m, k});
        ct::Tensor b = ct::Tensor::zeros({k, n});
        fill_bench_tensor(a, 37, 101);
        fill_bench_tensor(b, 53, 97);
        const bool blas_path = ct::matmul_blas_supported() && ct::matmul_blas_eligible(a, b);
        const std::string path = blas_path ? "blas" : std::string("fallback:") + ct::matmul_kernel_name();
        volatile float checksum = 0.0f;
        for (int warmup = 0; warmup < 3; ++warmup) checksum += ct::matmul(a, b).data()[0];
        std::vector<double> samples;
        ct::Tensor out;
        for (int64_t i = 0; i < iterations; ++i) {
          const auto start = std::chrono::steady_clock::now();
          out = ct::matmul(a, b);
          samples.push_back(seconds_since(start));
          checksum += out.data()[0];
        }
        std::sort(samples.begin(), samples.end());
        const double best = samples.front();
        const size_t mid = samples.size() / 2;
        const double median = samples.size() % 2 == 0 ? (samples[mid - 1] + samples[mid]) * 0.5 : samples[mid];
        double actual_sum = 0.0;
        for (int64_t i = 0; i < out.size(); ++i) actual_sum += static_cast<double>(out.data()[i]);
        const double reference_sum = naive_matmul_sum(a, b, m, n, k);
        const double reference_delta = std::abs(actual_sum - reference_sum);
        const double reference_relative = reference_delta / std::max(1.0, std::abs(reference_sum));
        const double gflops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k) / 1e9;
        std::cout << "matmul " << m << "x" << n << "x" << k << ": min " << std::fixed << std::setprecision(4)
                  << best * 1000.0 << " ms, median " << median * 1000.0 << " ms, " << std::setprecision(2)
                  << gflops / median << " GFLOP/s, path " << path << ", checksum "
                  << std::setprecision(6) << static_cast<float>(checksum) << ", full_sum " << actual_sum
                  << ", ref_delta " << std::scientific << std::setprecision(3) << reference_delta
                  << ", ref_rel " << reference_relative << "\n";
        if (reference_relative > 1e-4) {
          std::cerr << "reference check failed for " << m << "x" << n << "x" << k << "\n";
          return 1;
        }
      }
      return 0;
    }
    if (command == "train") {
      if (argc < 5 || argc > 8) return usage();
      const ct::GPTModel base = ct::GPTModel::load(argv[2]);
      const ct::CharTokenizer tokenizer(argv[3]);
      std::vector<int64_t> tokens = tokenizer.encode(read_text(argv[4]));
      if (tokens.size() < 2) throw std::invalid_argument("training text must encode to at least two tokens");
      if (static_cast<int64_t>(tokens.size()) > base.config().block_size) {
        tokens.resize(static_cast<size_t>(base.config().block_size));
      }
      const int64_t steps = argc >= 6 ? parse_int(argv[5], "steps") : 100;
      if (steps < 1) throw std::invalid_argument("steps must be positive");
      const double learning_rate = argc >= 7 ? parse_double(argv[6], "learning_rate") : 0.01;
      if (learning_rate <= 0.0) throw std::invalid_argument("learning_rate must be positive");

      ct::TrainableGPT model = ct::TrainableGPT::from_weights(base.config(), base.weights());
      ct::Adam optimizer(model.parameters(), static_cast<float>(learning_rate));
      float first = 0.0f;
      float last = 0.0f;
      const int64_t report_every = std::max<int64_t>(1, steps / 10);
      for (int64_t step = 1; step <= steps; ++step) {
        optimizer.zero_grad();
        ct::NodePtr loss = model.lm_loss(tokens, 1);
        last = loss->value.at({0});
        if (step == 1) first = last;
        ct::backward(loss);
        optimizer.step();
        if (step % report_every == 0 || step == steps) {
          std::cout << "step " << step << " loss " << std::fixed << std::setprecision(5) << last << "\n";
        }
      }
      std::cout << "trained " << steps << " steps on " << tokens.size() << " tokens; loss " << std::fixed
                << std::setprecision(5) << first << " -> " << last << "\n";
      if (argc == 8) {
        const ct::GPTWeights weights = model.to_weights();
        const ct::GPTConfig& config = model.config();
        std::map<std::string, std::string> meta;
        meta["dtype"] = "f32";
        meta["vocab_size"] = std::to_string(config.vocab_size);
        meta["block_size"] = std::to_string(config.block_size);
        meta["n_layer"] = std::to_string(config.n_layer);
        meta["n_head"] = std::to_string(config.n_head);
        meta["n_embd"] = std::to_string(config.n_embd);
        meta["layer_norm_eps"] = std::to_string(config.layer_norm_eps);
        ct::write_tensor_file(argv[7], meta, flatten_weights(weights));
        std::cout << "saved " << argv[7] << "\n";
      }
      return 0;
    }
    return usage();
  } catch (const std::exception& error) {
    std::cerr << "error: " << error.what() << "\n";
    return 1;
  }
}
