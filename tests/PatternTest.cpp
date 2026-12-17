#include <cmath>
#include <format>
#include <iostream>
#include <string>
#include "../include/patterns/PatternGenerator.h"
#include "../include/patterns/PatternPredictor.h"

namespace {

constexpr std::size_t ERROR_PATTERNS = 2000;
constexpr Scalar ALLOWED_MEAN_ERROR = 0.02;

bool report(const std::string& name, Scalar error, Scalar allowed_error) {
    bool passed = error < allowed_error;

    std::cout << std::format("{} | {:<16} | Error: {:.5f} | Allowed: {}\n",
        passed ? "PASS" : "FAIL", name, error, allowed_error);

    return passed;
}

bool guesses(const PatternPredictor& predictor, const std::string& name, const Vector& sequence, Scalar next, Scalar allowed_error) {
    return report(name, std::abs(predictor.guessNext(sequence) - next), allowed_error);
}

}

int main() {
    PatternPredictor predictor;
    predictor.train();

    bool passed { true };

    for (auto type : allPatternTypes())
        passed &= report(string(type), predictor.measureError(type, ERROR_PATTERNS), ALLOWED_MEAN_ERROR);

    passed &= guesses(predictor, "even numbers", { 2, 4, 6, 8, 10, 12 }, 14, 0.5);
    passed &= guesses(predictor, "powers of two", { 1, 2, 4, 8, 16, 32 }, 64, 0.5);
    passed &= guesses(predictor, "squares", { 1, 4, 9, 16, 25, 36 }, 49, 0.5);
    passed &= guesses(predictor, "Fibonacci", { 1, 1, 2, 3, 5, 8 }, 13, 0.5);
    passed &= guesses(predictor, "alternating", { 1, 5, 1, 5, 1, 5 }, 1, 0.5);

    passed &= guesses(predictor, "large values", { 1e6, 2e6, 3e6, 4e6, 5e6, 6e6 }, 7e6, 5e4);

    passed &= guesses(predictor, "constant", { 7, 7, 7, 7, 7, 7 }, 7, 1e-9);

    passed &= guesses(predictor, "long sequence", { 90, -3, 2, 4, 6, 8, 10, 12 }, 14, 0.5);

    return passed ? 0 : 1;
}
