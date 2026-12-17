#include "../../include/approximation/FunctionApproximator.h"

#include <algorithm>
#include <cmath>
#include <utility>
#include "../../include/exceptions/TrainingException.h"

FunctionApproximator::FunctionApproximator(TargetFunction function, Domain domain, ApproximatorSettings settings)
: _function(std::move(function))
, _domain(std::move(domain))
, _settings(std::move(settings))
, _generator(_settings._seed)
{}

void FunctionApproximator::train(const ProgressCallback& on_epoch) {
    Trainer trainer(_settings._training);

    auto dataset = prepareDataset();
    auto network = buildNetwork(dataset.get(0)._target.size());

    trainer.train(network, dataset, _generator, on_epoch);

    _network = std::move(network);
}

Vector FunctionApproximator::evaluate(const Vector& input) const {
    if (!_network)
        throw NotTrainedException();

    auto output = _network->predict(_input_normalizer.normalize(input));

    return _output_normalizer.denormalize(output);
}

ApproximationError FunctionApproximator::measureError(std::size_t point_count) {
    ApproximationError error {};
    std::size_t value_count {};

    for (std::size_t i = 0; i < point_count; ++i) {
        auto input = _domain.randomPoint(_generator);
        auto expected = computeTarget(input);
        auto approximated = evaluate(input);

        for (std::size_t j = 0; j < expected.size(); ++j) {
            auto difference = std::abs(expected[j] - approximated[j]);

            error._mean += difference;
            error._maximum = std::max(error._maximum, difference);
            ++value_count;
        }
    }

    if (value_count > 0)
        error._mean /= static_cast<Scalar>(value_count);

    return error;
}

Vector FunctionApproximator::computeTarget(const Vector& input) const {
    auto target = _function(input);

    for (auto value : target) {
        if (!std::isfinite(value))
            throw UndefinedTargetException();
    }

    return target;
}

Dataset FunctionApproximator::prepareDataset() {
    std::vector<Vector> inputs;
    std::vector<Vector> targets;

    for (std::size_t i = 0; i < _settings._sample_count; ++i) {
        inputs.push_back(_domain.randomPoint(_generator));
        targets.push_back(computeTarget(inputs.back()));
    }

    _input_normalizer.fit(inputs);
    _output_normalizer.fit(targets);

    Dataset dataset;

    for (std::size_t i = 0; i < inputs.size(); ++i) {
        dataset.insert(Sample {
            _input_normalizer.normalize(inputs[i]),
            _output_normalizer.normalize(targets[i])
        });
    }

    return dataset;
}

NeuralNetwork FunctionApproximator::buildNetwork(NeuronCount output_size) {
    NeuralNetwork network(_domain.dimensionCount());

    for (auto neuron_count : _settings._hidden_layers)
        network.addLayer(neuron_count, _settings._activation, _generator);

    network.addLayer(output_size, ActivationType::IDENTITY, _generator);

    return network;
}
