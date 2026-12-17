#include "../../include/training/AdamOptimizer.h"

#include <cmath>

namespace {

constexpr Scalar FIRST_DECAY = 0.9;
constexpr Scalar SECOND_DECAY = 0.999;
constexpr Scalar EPSILON = 1e-8;

}

AdamOptimizer::AdamOptimizer(NeuralNetwork& network)
: _network(network)
{
    for (const auto* block : _network.getParameterBlocks()) {
        auto count = block->_values.size();

        _moments.push_back(Moments { Vector(count), Vector(count) });
    }
}

void AdamOptimizer::step(Scalar learning_rate, std::size_t batch_size) {
    ++_step_count;

    auto first_correction = 1.0 - std::pow(FIRST_DECAY, _step_count);
    auto second_correction = 1.0 - std::pow(SECOND_DECAY, _step_count);

    auto blocks = _network.getParameterBlocks();

    for (std::size_t i = 0; i < blocks.size(); ++i) {
        auto& values = blocks.at(i)->_values;
        auto& gradients = blocks.at(i)->_gradients;
        auto& first = _moments.at(i)._first;
        auto& second = _moments.at(i)._second;

        for (std::size_t j = 0; j < values.size(); ++j) {
            auto gradient = gradients[j] / static_cast<Scalar>(batch_size);

            first[j] = FIRST_DECAY * first[j] + (1.0 - FIRST_DECAY) * gradient;
            second[j] = SECOND_DECAY * second[j] + (1.0 - SECOND_DECAY) * gradient * gradient;

            auto corrected_first = first[j] / first_correction;
            auto corrected_second = second[j] / second_correction;

            values[j] -= learning_rate * corrected_first / (std::sqrt(corrected_second) + EPSILON);
        }
    }

    _network.resetGradients();
}
