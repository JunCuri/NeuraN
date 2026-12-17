#include "../../include/patterns/PatternPredictor.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include "../../include/exceptions/TrainingException.h"
#include "../../include/patterns/PatternGenerator.h"

namespace {

struct ScaledSteps {
    Vector _steps;
    Scalar _scale;
};

ScaledSteps scaleSteps(const Vector& sequence, std::size_t start, std::size_t window_size) {
    Vector steps;
    Scalar scale {};

    for (std::size_t i = start + 1; i < start + window_size; ++i) {
        steps.push_back(sequence[i] - sequence[i - 1]);
        scale = std::max(scale, std::abs(steps.back()));
    }

    if (scale > 0.0) {
        for (auto& step : steps)
            step /= scale;
    }

    return ScaledSteps { std::move(steps), scale };
}

}

PatternPredictor::PatternPredictor(PredictorSettings settings)
: _settings(std::move(settings))
, _generator(_settings._seed)
{
    if (_settings._window_size < 2)
        throw InvalidSettingsException("window needs at least two numbers");
}

void PatternPredictor::train(const ProgressCallback& on_epoch) {
    Trainer trainer(_settings._training);

    auto dataset = prepareDataset();
    auto network = buildNetwork();

    trainer.train(network, dataset, _generator, on_epoch);

    _network = std::move(network);
}

Scalar PatternPredictor::guessNext(const Vector& sequence) const {
    if (!_network)
        throw NotTrainedException();

    if (sequence.size() < _settings._window_size)
        throw SequenceTooShortException(_settings._window_size, sequence.size());

    for (auto value : sequence) {
        if (!std::isfinite(value))
            throw InvalidSequenceException();
    }

    auto window = scaleSteps(sequence, sequence.size() - _settings._window_size, _settings._window_size);

    return sequence.back() + _network->predict(window._steps).front() * window._scale;
}

Scalar PatternPredictor::measureError(PatternType type, std::size_t pattern_count) {
    Scalar total {};

    for (std::size_t i = 0; i < pattern_count; ++i) {
        auto sequence = randomPattern(type, _settings._window_size + 1, _generator);
        auto expected = sequence.back();
        sequence.pop_back();

        total += std::abs(guessNext(sequence) - expected) / scaleSteps(sequence, 0, sequence.size())._scale;
    }

    return pattern_count > 0 ? total / static_cast<Scalar>(pattern_count) : 0.0;
}

std::size_t PatternPredictor::getWindowSize() const {
    return _settings._window_size;
}

Dataset PatternPredictor::prepareDataset() {
    const auto& types = allPatternTypes();
    Dataset dataset;

    for (std::size_t i = 0; i < _settings._sample_count; ++i) {
        auto sequence = randomPattern(types[i % types.size()], _settings._window_size + 1, _generator);
        auto window = scaleSteps(sequence, 0, _settings._window_size);
        auto next_step = (sequence.back() - sequence[_settings._window_size - 1]) / window._scale;

        dataset.insert(Sample { std::move(window._steps), Vector { next_step } });
    }

    return dataset;
}

NeuralNetwork PatternPredictor::buildNetwork() {
    NeuralNetwork network(_settings._window_size - 1);

    for (auto neuron_count : _settings._hidden_layers)
        network.addLayer(neuron_count, _settings._activation, _generator);

    network.addLayer(1, ActivationType::IDENTITY, _generator);

    return network;
}
