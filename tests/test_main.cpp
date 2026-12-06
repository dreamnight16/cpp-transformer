#include "test_main.h"

#include <functional>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ct::test {

std::vector<Case>& registry() {
  static std::vector<Case> cases;
  return cases;
}

Registrar::Registrar(const char* name, std::function<void()> fn) { registry().push_back({name, std::move(fn)}); }

}  // namespace ct::test

int main(int argc, char** argv) {
  const std::string filter = argc > 1 ? argv[1] : "";
  int failed = 0;
  int ran = 0;
  for (const auto& test_case : ct::test::registry()) {
    if (!filter.empty() && test_case.name.find(filter) == std::string::npos) continue;
    ++ran;
    try {
      test_case.fn();
      std::cout << "[PASS] " << test_case.name << "\n";
    } catch (const std::exception& error) {
      ++failed;
      std::cout << "[FAIL] " << test_case.name << ": " << error.what() << "\n";
    }
  }
  std::cout << ran << " tests, " << failed << " failed\n";
  return failed == 0 && ran > 0 ? 0 : 1;
}
