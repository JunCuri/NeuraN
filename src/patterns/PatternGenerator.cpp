#include "../../include/patterns/PatternGenerator.h"

#include <cmath>

namespace {

constexpr Scalar LARGEST_VALUE = 10.0;
constexpr Scalar LARGEST_RATIO = 3.0;
constexpr std::size_t SHORTEST_CYCLE = 2;
constexpr std::size_t LONGEST_CYCLE = 4;

Scalar randomValue(std::mt19937& generator) {
    return std::uniform_real_distribution<Scalar>(-LARGEST_VALUE, LARGEST_VALUE)(generator);
}

Scalar randomRatio(std::mt19937& generator) {
    auto exponent = std::uniform_real_distribution<Scalar>(-1.0, 1.0)(generator);
    auto is_negative = std::bernoulli_distribution(0.5)(generator);
    auto ratio = std::pow(LARGEST_RATIO, exponent);

    return is_negative ? -ratio : ratio;
}

}

const std::vector<PatternType>& allPatternTypes() {
    static const std::vector<PatternType> types {
        PatternType::ARITHMETIC,
        PatternType::GEOMETRIC,
        PatternType::QUADRATIC,
        PatternType::FIBONACCI,
        PatternType::REPEATING
    };

    return types;
}

Vector randomPattern(PatternType type, std::size_t length, std::mt19937& generator) {
    auto first = randomValue(generator);
    auto second = randomValue(generator);
    auto ratio = randomRatio(generator);
    auto curvature = randomValue(generator);

    Vector cycle(std::uniform_int_distribution<std::size_t>(SHORTEST_CYCLE, LONGEST_CYCLE)(generator));

    for (auto& value : cycle)
        value = randomValue(generator);

    Vector pattern;

    for (std::size_t i = 0; i < length; ++i) {
        auto position = static_cast<Scalar>(i);

        switch(type) {
            case PatternType::ARITHMETIC:
                pattern.push_back(first + second * position);
                break;
            case PatternType::GEOMETRIC:
                pattern.push_back(first * std::pow(ratio, position));
                break;
            case PatternType::QUADRATIC:
                pattern.push_back(first + second * position + curvature * position * position);
                break;
            case PatternType::FIBONACCI:
                pattern.push_back(i == 0 ? first : i == 1 ? second : pattern[i - 1] + pattern[i - 2]);
                break;
            case PatternType::REPEATING:
                pattern.push_back(cycle[i % cycle.size()]);
                break;
        }
    }

    return pattern;
}
