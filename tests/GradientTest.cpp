#include <algorithm>
#include <cmath>
#include <format>
#include <iostream>
#include <random>
#include "../include/network/NeuralNetwork.h"
#include "../include/training/MeanSquaredError.h"

namespace {

constexpr Scalar STEP = 1e-5;
constexpr Scalar TOLERANCE = 1e-7;

Scalar largestGradientError(ActivationType activation) {
    std::mt19937 generator(7);

    NeuralNetwork network(3);
    network.addLayer(5, activation, generator);
    network.addLayer(4, activation, generator);
    network.addLayer(2, ActivationType::IDENTITY, generator);

    const Vector input { 0.3, -0.8, 0.5 };
    const Vector target { 0.7, -0.2 };

    network.backward(meanSquaredErrorGradient(network.forward(input), target));

    Scalar largest_error {};

    for (auto* block : network.getParameterBlocks()) {
        for (std::size_t i = 0; i < block->_values.size(); ++i) {
            auto original = block->_values[i];

            block->_values[i] = original + STEP;
            auto loss_above = meanSquaredError(network.predict(input), target);

            block->_values[i] = original - STEP;
            auto loss_below = meanSquaredError(network.predict(input), target);

            block->_values[i] = original;

            auto measured = (loss_above - loss_below) / (2 * STEP);
            largest_error = std::max(largest_error, std::abs(measured - block->_gradients[i]));
        }
    }

    return largest_error;
}

}

int main() {
    bool failed { false };

    for (auto activation : { ActivationType::IDENTITY, ActivationType::SIGMOID, ActivationType::TANH, ActivationType::RELU }) {
        auto error = largestGradientError(activation);
        bool passed = error < TOLERANCE;

        std::cout << std::format("{} | {:<8} | Largest error: {:.2e}\n", passed ? "PASS" : "FAIL", string(activation), error);

        if (!passed)
            failed = true;
    }

    return failed ? 1 : 0;
}
