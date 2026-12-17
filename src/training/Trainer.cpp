#include "../../include/training/Trainer.h"

#include <algorithm>
#include <cmath>
#include <numeric>
#include <vector>
#include "../../include/exceptions/TrainingException.h"
#include "../../include/training/AdamOptimizer.h"
#include "../../include/training/MeanSquaredError.h"

Trainer::Trainer(const TrainingSettings& settings)
: _settings(settings)
{
    if (settings._epochs == 0)
        throw InvalidSettingsException("epoch count is zero");

    if (settings._batch_size == 0)
        throw InvalidSettingsException("batch size is zero");

    if (!(settings._initial_learning_rate > 0.0) || !(settings._final_learning_rate > 0.0))
        throw InvalidSettingsException("learning rates must be positive");
}

void Trainer::train(
    NeuralNetwork& network,
    const Dataset& dataset,
    std::mt19937& generator,
    const ProgressCallback& on_epoch
) const {
    if (dataset.sampleCount() == 0)
        throw EmptyDatasetException();

    AdamOptimizer optimizer(network);
    network.resetGradients();

    std::vector<std::size_t> order(dataset.sampleCount());
    std::iota(order.begin(), order.end(), 0);

    for (std::size_t epoch = 1; epoch <= _settings._epochs; ++epoch) {
        std::ranges::shuffle(order, generator);

        auto learning_rate = learningRateAt(epoch);
        Scalar total_loss {};

        for (std::size_t start = 0; start < order.size(); start += _settings._batch_size) {
            auto end = std::min(start + _settings._batch_size, order.size());

            for (std::size_t i = start; i < end; ++i) {
                const auto& sample = dataset.get(order[i]);
                auto prediction = network.forward(sample._input);

                total_loss += meanSquaredError(prediction, sample._target);
                network.backward(meanSquaredErrorGradient(prediction, sample._target));
            }

            optimizer.step(learning_rate, end - start);
        }

        if (on_epoch)
            on_epoch(epoch, total_loss / static_cast<Scalar>(order.size()));
    }
}

Scalar Trainer::learningRateAt(std::size_t epoch) const {
    auto progress = static_cast<Scalar>(epoch - 1) / static_cast<Scalar>(_settings._epochs);
    auto ratio = _settings._final_learning_rate / _settings._initial_learning_rate;

    return _settings._initial_learning_rate * std::pow(ratio, progress);
}
