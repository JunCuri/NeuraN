#include <cmath>
#include <format>
#include <iostream>
#include <string>
#include "../include/approximation/FunctionApproximator.h"

namespace {

constexpr std::size_t ERROR_POINTS = 2000;

bool approximates(const std::string& name, const TargetFunction& function, const Domain& domain, Scalar allowed_mean_error) {
    FunctionApproximator approximator(function, domain);
    approximator.train();

    auto error = approximator.measureError(ERROR_POINTS);
    bool passed = error._mean < allowed_mean_error;

    std::cout << std::format("{} | {:<14} | Mean: {:.5f} | Maximum: {:.5f} | Allowed mean: {}\n",
        passed ? "PASS" : "FAIL", name, error._mean, error._maximum, allowed_mean_error);

    return passed;
}

}

int main() {
    bool passed { true };

    passed &= approximates("sine",
        [](const Vector& in) { return Vector { std::sin(in[0]) }; },
        Domain { { -6 }, { 6 } }, 0.01);

    passed &= approximates("cubic",
        [](const Vector& in) { return Vector { in[0] * in[0] * in[0] - 4 * in[0] }; },
        Domain { { -3 }, { 3 } }, 0.02);

    passed &= approximates("large values",
        [](const Vector& in) { return Vector { in[0] * in[0] }; },
        Domain { { -100 }, { 100 } }, 50);

    passed &= approximates("constant",
        [](const Vector&) { return Vector { 3 }; },
        Domain { { 0 }, { 1 } }, 0.01);

    passed &= approximates("two inputs",
        [](const Vector& in) { return Vector { std::sin(in[0]) * std::cos(in[1]) }; },
        Domain { { -3, -3 }, { 3, 3 } }, 0.02);

    passed &= approximates("two outputs",
        [](const Vector& in) { return Vector { std::cos(in[0]), std::sin(in[0]) }; },
        Domain { { 0 }, { 6 } }, 0.01);

    return passed ? 0 : 1;
}
