#pragma once

#include "test_util.h"

#include <functional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace ct::test {

struct Case {
  std::string name;
  std::function<void()> fn;
};

std::vector<Case>& registry();

struct Registrar {
  Registrar(const char* name, std::function<void()> fn);
};

inline void fail(const std::string& message) { throw std::runtime_error(message); }

}  // namespace ct::test

#define CT_TEST(name)                                              \
  static void name();                                              \
  static ::ct::test::Registrar registrar_##name(#name, name);     \
  static void name()

#define CHECK(cond)                                                                          \
  do {                                                                                       \
    if (!(cond)) {                                                                           \
      ::ct::test::fail(std::string(__FILE__) + ":" + std::to_string(__LINE__) +              \
                       ": CHECK failed: " #cond);                                            \
    }                                                                                        \
  } while (false)

#define CHECK_NEAR(a, b, tol)                                                                    \
  do {                                                                                           \
    const double check_a = static_cast<double>(a);                                               \
    const double check_b = static_cast<double>(b);                                               \
    if (!(std::fabs(check_a - check_b) <= static_cast<double>(tol))) {                            \
      std::ostringstream check_msg;                                                              \
      check_msg << __FILE__ << ":" << __LINE__ << ": CHECK_NEAR failed: " << check_a << " vs "    \
                << check_b << " (tol " << tol << ")";                                            \
      ::ct::test::fail(check_msg.str());                                                          \
    }                                                                                            \
  } while (false)

#define CHECK_THROWS(expr, exception_type)                                                       \
  do {                                                                                           \
    bool check_caught = false;                                                                   \
    try {                                                                                        \
      expr;                                                                                      \
    } catch (const exception_type&) {                                                            \
      check_caught = true;                                                                       \
    } catch (...) {                                                                              \
    }                                                                                            \
    if (!check_caught) {                                                                         \
      ::ct::test::fail(std::string(__FILE__) + ":" + std::to_string(__LINE__) +                  \
                       ": expected " #exception_type " from " #expr);                            \
    }                                                                                            \
  } while (false)
