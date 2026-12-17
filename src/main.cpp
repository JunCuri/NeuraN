#include <algorithm>
#include <cmath>
#include <cstddef>
#include <exception>
#include <format>
#include <iostream>
#include <numbers>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>
#include "../include/approximation/Domain.h"
#include "../include/approximation/FunctionApproximator.h"
#include "../include/patterns/PatternGenerator.h"
#include "../include/patterns/PatternPredictor.h"
#include "../include/types/PatternType.h"
#include "../include/types/TargetFunction.h"
#include "../include/types/Vector.h"

namespace {

constexpr int EXIT_TRAINING_FAILURE = 1;
constexpr int EXIT_USAGE_ERROR = 2;

constexpr std::size_t REPORTED_EPOCHS = 10;
constexpr std::size_t TABLE_ROWS = 9;
constexpr std::size_t ERROR_POINTS = 2000;
constexpr std::size_t ERROR_PATTERNS = 2000;

const std::string PATTERN_COMMAND = "pattern";

struct Example {
    std::string _name;
    std::string _description;
    TargetFunction _function;
    Domain _domain;
};

std::vector<Example> createExamples() {
    constexpr Scalar PI = std::numbers::pi;

    return {
        {
            "sine", "sin(x) on [-2pi, 2pi]",
            [](const Vector& in) { return Vector { std::sin(in[0]) }; },
            Domain { { -2 * PI }, { 2 * PI } }
        },
        {
            "cubic", "x^3 - 4x on [-3, 3]",
            [](const Vector& in) { return Vector { in[0] * in[0] * in[0] - 4 * in[0] }; },
            Domain { { -3 }, { 3 } }
        },
        {
            "absolute", "|x| on [-5, 5]",
            [](const Vector& in) { return Vector { std::abs(in[0]) }; },
            Domain { { -5 }, { 5 } }
        },
        {
            "surface", "sin(x) * cos(y) on [-3, 3] x [-3, 3]",
            [](const Vector& in) { return Vector { std::sin(in[0]) * std::cos(in[1]) }; },
            Domain { { -3, -3 }, { 3, 3 } }
        },
        {
            "circle", "t -> (cos(t), sin(t)) on [0, 2pi]",
            [](const Vector& in) { return Vector { std::cos(in[0]), std::sin(in[0]) }; },
            Domain { { 0 }, { 2 * PI } }
        }
    };
}

void printUsage(const char* program, const std::vector<Example>& examples) {
    std::cerr << "Usage: " << program << " <function>\n";

    for (const auto& example : examples)
        std::cerr << std::format("  {:<10} {}\n", example._name, example._description);

    std::cerr << "\nUsage: " << program << " " << PATTERN_COMMAND << " [numbers...]\n"
              << "  Guesses the next number, or shows a few examples when no numbers are given.\n";
}

std::string format(const Vector& vector) {
    std::string result {};

    for (auto value : vector)
        result += std::format("{:>10.4f}", value);

    return result;
}

void printTable(const Example& example, const FunctionApproximator& approximator) {
    std::cout << "\nInput | Expected | Approximated\n";

    for (std::size_t i = 0; i < TABLE_ROWS; ++i) {
        auto position = static_cast<Scalar>(i) / static_cast<Scalar>(TABLE_ROWS - 1);
        auto input = example._domain.diagonalPoint(position);

        std::cout << format(input)
                  << " |" << format(example._function(input))
                  << " |" << format(approximator.evaluate(input)) << "\n";
    }
}

void run(const Example& example) {
    ApproximatorSettings settings {};
    FunctionApproximator approximator(example._function, example._domain, settings);

    auto report_interval = settings._training._epochs / REPORTED_EPOCHS;

    std::cout << "Approximating " << example._description << "\n\n";

    approximator.train([&](std::size_t epoch, Scalar loss) {
        if (epoch == 1 || epoch % report_interval == 0)
            std::cout << std::format("Epoch {:>5} | Loss: {:.8f}\n", epoch, loss);
    });

    printTable(example, approximator);

    auto error = approximator.measureError(ERROR_POINTS);

    std::cout << std::format("\nError on {} new points | Mean: {:.5f} | Maximum: {:.5f}\n",
        ERROR_POINTS, error._mean, error._maximum);
}

struct KnownSequence {
    std::string _name;
    Vector _numbers;
    Scalar _next;
};

std::vector<KnownSequence> createKnownSequences() {
    return {
        { "even numbers", { 2, 4, 6, 8, 10, 12 }, 14 },
        { "countdown", { 50, 45, 40, 35, 30, 25 }, 20 },
        { "powers of two", { 1, 2, 4, 8, 16, 32 }, 64 },
        { "halving", { 80, 40, 20, 10, 5, 2.5 }, 1.25 },
        { "squares", { 1, 4, 9, 16, 25, 36 }, 49 },
        { "Fibonacci", { 1, 1, 2, 3, 5, 8 }, 13 },
        { "repeating", { 4, 9, 2, 4, 9, 2 }, 4 }
    };
}

std::optional<Scalar> parseNumber(const std::string& text) {
    try {
        std::size_t parsed_length {};
        auto number = std::stod(text, &parsed_length);

        if (parsed_length == text.size() && std::isfinite(number))
            return number;
    }

    catch (const std::logic_error&) {}

    return std::nullopt;
}

bool isWhole(Scalar number) {
    return number == std::round(number);
}

void trainPredictor(PatternPredictor& predictor, const PredictorSettings& settings) {
    auto report_interval = settings._training._epochs / REPORTED_EPOCHS;

    std::cout << "Learning from " << settings._sample_count << " random patterns\n\n";

    predictor.train([&](std::size_t epoch, Scalar loss) {
        if (epoch == 1 || epoch % report_interval == 0)
            std::cout << std::format("Epoch {:>5} | Loss: {:.8f}\n", epoch, loss);
    });
}

void showKnownSequences(const PatternPredictor& predictor) {
    std::cout << "\nSequence                                 |   Next |    Guess\n";

    for (const auto& known : createKnownSequences()) {
        std::string numbers {};

        for (auto number : known._numbers)
            numbers += std::format("{:g} ", number);

        std::cout << std::format("{:<15}{:<25} | {:>6g} | {:>8.2f}\n",
            known._name, numbers, known._next, predictor.guessNext(known._numbers));
    }
}

void showPatternErrors(PatternPredictor& predictor) {
    std::cout << std::format("\nMean error on {} new patterns of each kind, relative to the largest step\n", ERROR_PATTERNS);

    for (auto type : allPatternTypes())
        std::cout << std::format("{:<10} | {:.2f}%\n", string(type), 100 * predictor.measureError(type, ERROR_PATTERNS));
}

void showGuess(const PatternPredictor& predictor, const Vector& sequence) {
    auto guess = predictor.guessNext(sequence);

    std::cout << std::format("\nNext number: {:.4f}", guess);

    if (std::ranges::all_of(sequence, isWhole))
        std::cout << std::format(" | Nearest whole number: {:.0f}", guess);

    std::cout << "\n";
}

int runPattern(const std::vector<std::string>& arguments) {
    Vector sequence;

    for (const auto& argument : arguments) {
        auto number = parseNumber(argument);

        if (!number) {
            std::cerr << "neuralnet: not a number: " << argument << "\n";
            return EXIT_USAGE_ERROR;
        }

        sequence.push_back(*number);
    }

    PredictorSettings settings {};
    PatternPredictor predictor(settings);

    if (!sequence.empty() && sequence.size() < predictor.getWindowSize()) {
        std::cerr << std::format("neuralnet: at least {} numbers are needed\n", predictor.getWindowSize());
        return EXIT_USAGE_ERROR;
    }

    trainPredictor(predictor, settings);

    if (sequence.empty()) {
        showKnownSequences(predictor);
        showPatternErrors(predictor);
    } else {
        showGuess(predictor, sequence);
    }

    return 0;
}

}

int main(int argc, char** argv) {
    const char* program = argc > 0 ? argv[0] : "neuralnet";
    const auto examples = createExamples();

    if (argc >= 2 && argv[1] == PATTERN_COMMAND) {
        try {
            return runPattern({ argv + 2, argv + argc });
        }

        catch (const std::exception& e) {
            std::cerr << "neuralnet: " << e.what() << "\n";
            return EXIT_TRAINING_FAILURE;
        }
    }

    if (argc != 2) {
        printUsage(program, examples);
        return EXIT_USAGE_ERROR;
    }

    const std::string requested { argv[1] };

    if (requested == "-h" || requested == "--help") {
        printUsage(program, examples);
        return 0;
    }

    for (const auto& example : examples) {
        if (example._name != requested)
            continue;

        try {
            run(example);
        }

        catch (const std::exception& e) {
            std::cerr << "neuralnet: " << e.what() << "\n";
            return EXIT_TRAINING_FAILURE;
        }

        return 0;
    }

    std::cerr << "neuralnet: unknown function: " << requested << "\n";
    printUsage(program, examples);

    return EXIT_USAGE_ERROR;
}
